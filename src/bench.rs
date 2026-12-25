//! Run the same deterministic stream through the model worker in both modes.
use super::*;
use axum::http::HeaderMap;
use control::Control;

const PROMPT:&str="List the integers from 1 to 300 in order, separated by commas. No introduction, no omissions, no code.";
fn request(model:&str,limit:u64,warm:bool)->Value{
    json!({"model":model,"messages":[{"role":"user","content":if warm{"Reply with the word ready."}else{PROMPT}}],
        "temperature":0.0,"seed":1,"max_tokens":limit,"stream":true,"stream_options":{"include_usage":true},
        "chat_template_kwargs":{"enable_thinking":false}})
}
fn tokens(body:&Value)->Option<u64>{
    let n=body.get("tokens").map_or(Some(64),Value::as_u64)?;
    (64..=128).contains(&n).then_some(n)
}
fn ms(start:Instant)->f64{start.elapsed().as_secs_f64()*1000.}
async fn stream<F:Future<Output=Response>>(call:F)->Result<Value,&'static str>{
    let start=Instant::now();
    let response=call.await;
    if !response.status().is_success(){return Err("Generation failed. Check model and context.")}
    let mut events=response.into_body().into_data_stream().eventsource();
    let mut first=None;
    let mut timing=Value::Null;
    let mut done=false;
    let mut generated=0;
    while let Some(event)=events.next().await{
        let data=event.map_err(|_|"Stream interrupted")?.data;
        if data.trim()=="[DONE]"{done=true;break}
        let frame:Value=serde_json::from_str(&data).map_err(|_|"Invalid stream")?;
        if frame.get("error").is_some(){return Err("Generation failed")}
        let delta=&frame["choices"][0]["delta"];
        if first.is_none() && ["content","reasoning_content","reasoning"].iter().any(|key|delta[*key].as_str().is_some_and(|s|!s.is_empty())){
            first=Some(ms(start));
        }
        if frame["timings"].is_object(){
            timing=frame["timings"].clone();
            generated=frame["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        }
    }
    if !done || first.is_none() || generated==0 || !timing["predicted_n"].is_number(){return Err("Missing usage or incomplete stream")}
    Ok(json!({"ttft_ms":first,"e2e_seconds":start.elapsed().as_secs_f64(),"generated":generated,
        "cache_n":timing["cache_n"],"prefill_tokens":timing["prompt_n"],"prefill_ms":timing["prompt_ms"],
        "prefill_tok_s":timing["prompt_per_second"],"decode_tokens":timing["predicted_n"],
        "decode_ms":timing["predicted_ms"],"decode_ms_token":timing["predicted_per_token_ms"],
        "decode_tok_s":timing["predicted_per_second"]}))
}
fn render(mut out:Value,start:&Value,limit:u64)->Value{
    let model=match start["architecture"].as_str(){
        Some("qwen35") if start["fitness"]["variant"]=="Qwen3.5-9B"=>"Qwen3.5-9B",
        Some("qwen35")=>"Qwen3.8-27B",Some("qwen35moe")=>"Qwen3.6-35B-A3B",
        Some("qwen4exp")=>"Qwen4-35B-A3B",Some("inkling2_loop")=>"Inkling-2-Mini",Some("muse-glimmer")=>"Muse-Glimmer-1.5-30B",_=>"Other GGUF"
    };
    let gpu=&start["gpu"];
    let wmma=if gpu["wmma_supported"]==false{"disabled"}else if model=="Inkling-2-Mini"{
        if ["INKLING_PREFILL_NVFP4_GATE_WMMA","INKLING_PREFILL_NVFP4_DOWN_WMMA","INKLING_PREFILL_Q_GATE_WMMA","INKLING_PREFILL_O_WMMA"].iter().any(|k|std::env::var(k).as_deref()==Ok("1")){"enabled"}else{"off"}
    }else if start["architecture"]=="qwen35"{
        match std::env::var("QWEN35_DENSE_WMMA").as_deref(){Ok("auto")=>"auto",Ok("all")=>"all",Ok("ffn")=>"ffn",_=>"off"}
    }else{"n/a"};
    let sys=doctor::system();
    let quant=doctor::quant(start["quant"].as_str().unwrap_or(""));
    let gib=|v:&Value|v.as_u64().map(|b|((b as f64/1073741824.)*100.).round()/100.);
    let fields=json!({"version":env!("CARGO_PKG_VERSION"),"gpu":gpu["name"],"gfx":gpu["gfx"],
        "vram_gib":gib(&gpu["vram_bytes"]),"ram_gib":gib(&sys["ram_bytes"]),"model_id":model,"quant":quant,
        "context":start["context"],"mtp":start["mtp"],"dflash2":start["dflash2"],"wmma":wmma,"startup_ms":start["startup_total_ms"],
        "token_limit":limit,"temperature":0,"protocol":"count-v1"});
    out.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
    if let Some(mode @ ("standard" | "fast")) = start["prefill_mode"].as_str() {
        out["prefill_mode"] = json!(mode);
    }
    let mut md=String::from("## OmegaHIP benchmark\n\n| Metric | Value |\n|---|---:|\n");
    for (key,v) in out.as_object().unwrap(){
        let text=if v.is_null(){"n/a".into()}else if v.is_f64(){format!("{:.3}",v.as_f64().unwrap())}
            else if let Some(s)=v.as_str(){s.to_owned()}else{v.to_string()};
        md.push_str(&format!("| {key} | {text} |\n"));
    }
    out["markdown"]=json!(md);
    out
}
async fn measure<F,Fut>(model:&str,limit:u64,call:F)->Result<Value,&'static str>
where F:Fn(Value)->Fut,Fut:Future<Output=Response>{
    #[cfg(windows)]
    let (sender,monitor)={
        let (tx,rx)=std::sync::mpsc::channel();
        (tx,tokio::task::spawn_blocking(move||crate::bench_memory::monitor(rx)))
    };
    stream(call(request(model,4,true))).await?;
    let mut result=stream(call(request(model,limit,false))).await?;
    #[cfg(windows)]
    { drop(sender); result["peak_vram_mib"]=json!(monitor.await.ok().flatten()); }
    Ok(render(result,&startup::snapshot(),limit))
}

async fn exclusive(c:&Control,task:impl Future<Output=Result<Value,&'static str>>)->Response{
    let mut cancel=c.bench_cancel.subscribe();
    let mut generation=c.generation();
    let Ok(_guard)=c.workload.try_write() else{return error(StatusCode::CONFLICT,"Worker busy")};
    if c.blocked(){return error(StatusCode::CONFLICT,"Stopping")}
    let cancelled=||error(StatusCode::CONFLICT,"Benchmark cancelled");
    tokio::select!{
        biased;
        _=cancel.changed()=>cancelled(),
        _=generation.changed()=>cancelled(),
        result=tokio::time::timeout(Duration::from_secs(600),task)=>match result{
            Ok(Ok(value))=>Json(value).into_response(),
            Ok(Err(message))=>error(StatusCode::BAD_GATEWAY,message),
            Err(_)=>error(StatusCode::GATEWAY_TIMEOUT,"Benchmark timeout")
        }
    }
}
pub fn standalone<F,Fut>(addr:SocketAddr,c:Arc<Control>,id:Arc<str>,call:F)->Router
where F:Fn(Value)->Fut+Send+Sync+Clone+'static,Fut:Future<Output=Response>+Send+'static{
    Router::new().route("/api/system/bench",post(move |headers:HeaderMap,Json(body):Json<Value>|{
        let (owner,model,call)=(c.clone(),id.clone(),call.clone());
        async move{
            if !control::allowed(&headers,addr){return error(StatusCode::FORBIDDEN,"Local origin required")}
            let Some(n)=tokens(&body) else{return error(StatusCode::BAD_REQUEST,"Expected 64 to 128 tokens")};
            if body["model"].as_str()!=Some(&model){return error(StatusCode::BAD_REQUEST,"Select the loaded model")}
            exclusive(&owner,measure(&model,n,call)).await
        }
    }))
}

// Dropping a client mid-startup must also reap an unready child.
struct Pending(tokio::sync::OwnedMutexGuard<Manager>);
impl Drop for Pending {fn drop(&mut self){self.0.cancel_pending();}}
pub fn router(app:Router,state:Shared,addr:SocketAddr)->Router{
    if !addr.ip().is_loopback(){return app}
    app.route("/api/system/bench",post(move |headers:HeaderMap,Json(body):Json<Value>|{
        let state=state.clone();
        async move{
            if !control::allowed(&headers,addr){return error(StatusCode::FORBIDDEN,"Local origin required")}
            let Some(n)=tokens(&body) else{return error(StatusCode::BAD_REQUEST,"Expected 64 to 128 tokens")};
            let cat=state.control.catalog();
            let Some(model)=cat.models.iter().find(|m|m.automatic && Some(m.id.as_str())==body["model"].as_str())
                else{return error(StatusCode::BAD_REQUEST,"Select a local model")};
            let Ok(guard)=state.control.manager.clone().try_lock_owned() else{return error(StatusCode::CONFLICT,"Router busy")};
            exclusive(&state.control,async {
                let mut lease=Pending(guard);
                let url=lease.0.prepare(&state,&model.id,None,false,None).await.map_err(|_|"Model load failed")?;
                let target=format!("{}/api/system/bench",url.trim_end_matches("/v1"));
                state.client.post(target).json(&json!({"model":model.upstream_model,"tokens":n})).send().await
                    .and_then(|r|r.error_for_status()).map_err(|_|"Benchmark interrupted")?.json().await.map_err(|_|"Invalid result")
            }).await
        }
    }))
}
pub async fn cli()->Result<(),Box<dyn Error>>{
    let mut args=std::env::args().skip(2);
    let (mut url,mut model,mut limit,mut json_mode)=("http://127.0.0.1:19488".to_owned(),String::new(),64u64,false);
    while let Some(key)=args.next(){
        match key.as_str(){
            "--url"=>url=args.next().ok_or("Missing URL")?,
            "--model"=>model=args.next().ok_or("Missing model ID")?,
            "--tokens"=>limit=args.next().ok_or("Missing tokens")?.parse()?,
            "--json"=>json_mode=true,"--markdown"=>{},
            _=>return Err("bench --url http://127.0.0.1:19488 --model ID [--tokens 64..128] [--json | --markdown]".into())
        }
    }
    let mut url=reqwest::Url::parse(&url)?;
    if url.scheme()!="http" || !matches!(url.host_str(),Some("127.0.0.1"|"[::1]"|"localhost"))
        || !url.username().is_empty() || url.password().is_some()
        || url.query().is_some() || url.fragment().is_some() || model.is_empty() || !(64..=128).contains(&limit){
        return Err("Use loopback HTTP, --model ID and 64..128 tokens".into())
    }
    if url.host_str()==Some("localhost"){url.set_host(Some("127.0.0.1"))?;}
    url.set_path("/api/system/bench");
    let response=reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(610)).build()?.post(url).json(&json!({"model":model,"tokens":limit})).send().await?;
    if !response.status().is_success(){return Err(format!("Benchmark failed ({}). Check model ID and server availability.",response.status()).into())}
    let value:Value=response.json().await?;
    if json_mode{println!("{}",serde_json::to_string_pretty(&value)?)}else{print!("{}",value["markdown"].as_str().ok_or("Missing report")?)}
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn benchmark_preserves_actual_prefill_mode() {
        for mode in ["standard", "fast"] {
            let report = render(json!({}), &json!({"architecture":"qwen4exp","prefill_mode":mode}), 64);
            assert_eq!(report["prefill_mode"],mode);
            assert!(report["markdown"].as_str().unwrap().contains(&format!("| prefill_mode | {mode} |")));
        }
    }
    #[tokio::test]
    async fn mock_stream_and_privacy(){
        let r=measure(concat!("C:",r"\Users",r"\private-host\secret.gguf"),64,|request|async move{
            assert_eq!(request["temperature"],0.0);
            let data=json!({"choices":[{"delta":{"content":"never print"}}],"usage":{"completion_tokens":64},
                "timings":{"prompt_n":12,"prompt_ms":6.,"predicted_n":63,"predicted_per_second":42.}});
            format!("data: {data}\n\ndata: [DONE]\n\n").into_response()
        }).await.unwrap();
        assert_eq!(r["decode_tokens"],63);
        assert!(r["markdown"].as_str().unwrap().contains("42.000"));
        assert!(!r.to_string().contains("secret") && !r.to_string().contains("private-host"));
    }
    #[tokio::test]
    async fn cancel_and_exclude(){
        let c=Control::default();
        let task=exclusive(&c,std::future::pending());
        let cancel=async {
            assert_eq!(exclusive(&c,std::future::pending()).await.status(),409);
            c.bench_cancel.send_replace(());
        };
        let (response,_)=tokio::join!(biased;task,cancel);
        assert_eq!(response.status(),409);
        assert!(c.workload.try_write().is_ok());
    }
}
