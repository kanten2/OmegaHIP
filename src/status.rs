//! Read-only snapshots remain available while the model manager is leased.
use super::*;
use std::sync::Mutex;

#[derive(Default,Clone)]
pub struct Live{
    pub state:&'static str,
    pub model:String,
    pub child:Option<String>,
    pub boot:Value,
}
pub type SharedStatus=Arc<Mutex<Live>>;
pub static LAST:Mutex<Value>=Mutex::new(Value::Null);

pub fn save(t:Value,ttft:Option<f64>,used:usize){
    *LAST.lock().unwrap()=json!({"prefill":t["prompt_per_second"],"decode":t["predicted_per_second"],
        "ttft":ttft,"used":used});
}

pub fn route(app:Router,c:Arc<control::Control>,addr:SocketAddr)->Router{
    let client=reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2)).build().unwrap();
    app.route("/api/status",get(move |headers:axum::http::HeaderMap|{
        let c=c.clone();
        let client=client.clone();
        async move{
            if !control::allowed_or_key(&headers,addr,&c){return error(StatusCode::FORBIDDEN,"Local origin required")}
            let live=c.live.lock().unwrap().clone();
            let mut state=if live.state.is_empty(){"idle"}else{live.state};
            let system=doctor::system();
            let mut latest=LAST.lock().unwrap().clone();
            let mut prefix_cache=crate::prefix_budget::snapshot_stats();
            let mut memory=None;
            if let Some(base)=live.child{
                let url=format!("{}/api/status",base.trim_end_matches("/v1"));
                match client.get(url).send().await{
                    Ok(r)=>if let Ok(child)=r.json::<Value>().await{
                        latest=child["last"].clone();
                        prefix_cache=child["prefix_cache"].clone();
                        memory=child["vram_mib"].as_f64();
                    },
                    Err(_)=>state="error",
                }
            }else if state=="ready" {
                #[cfg(windows)]
                {memory=tokio::task::spawn_blocking(crate::bench_memory::current).await.ok().flatten();}
            }
            if c.blocked(){state="stopping"}
            let cat=c.catalog();
            let gpu=if live.boot["gpu"].is_null(){&cat.summary["gpu"]}else{&live.boot["gpu"]};
            let body=json!({"version":env!("CARGO_PKG_VERSION"),"state":state,"model":live.model,
                "gpu":gpu,"prefill_mode":live.boot["prefill_mode"],"fitness":live.boot["fitness"],"catalog":cat.summary,"context":live.boot["context"],"mtp":live.boot["mtp"],"dflash2":live.boot["dflash2"],
                "system":system,"vram_mib":memory,"last":latest,"prefix_cache":prefix_cache});
            ([(axum::http::header::CACHE_CONTROL,"no-store")],Json(body)).into_response()
        }
    }))
}
