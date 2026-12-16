//! Atomic discovery snapshots. Never hold the catalog lock across GPU work.
use super::*;
use std::path::Path;
#[derive(Default)]
pub struct Catalog {
    pub models: Vec<Model>,
    pub summary:Value,
}

pub fn refusal(plan:&Value)->Option<String>{
    if plan["status"]!="insufficient_vram"{return None}
    let gib=|key:&str|plan[key].as_u64().unwrap_or_default() as f64/1073741824.;
    Some(format!("insufficient_vram: estimated {:.2} GiB including reserve, detected {:.2} GiB, budget {:.2} GiB. Choose a smaller supported GGUF or lighter quantization.",gib("required_bytes"),gib("vram_bytes"),gib("budget_bytes")))
}

pub fn fitness(m:&Model,gpu:&Value,sys:&Value)->Value{
    #[cfg(windows)]
    if let Some(Management::LocalServer{args,..})=&m.management {
        let draft=args.windows(2).find(|a|a[0]=="--draft").map(|a|Path::new(&a[1]));
        if let Some(file)=args.get(1){
            if let Ok(gguf)=crate::gguf::Model::open_any(Path::new(file)){
                if let Ok(p)=crate::autoconfig::estimate(&gguf,draft,gpu,sys,None,None){return p}
            }
        }
    }
    json!({"status":"unknown"})
}

pub fn snapshot(models:Vec<Model>,dir:&Path,runtime:Option<&Path>,revision:u64)->Catalog{
    let gpu=doctor::device(runtime);
    let sys=doctor::system();
    let rows:Vec<_>=models.iter().map(|m|json!({"id":m.id,"fitness":fitness(m,&gpu,&sys),
        "paired":matches!(&m.management,Some(Management::LocalServer{args,..}) if args.iter().any(|s|s=="--draft"))})).collect();
    let summary=json!({"gpu":gpu,"system":sys,"models":rows,"missing":discovery::missing(dir),"revision":revision});
    Catalog{models,summary}
}

impl control::Control{
    pub fn catalog(&self)->Arc<Catalog>{self.catalog.read().unwrap().clone()}
}

pub fn route(app:Router,c:Arc<control::Control>,addr:SocketAddr)->Router{
    app.route("/api/models/rescan",post(move|h:axum::http::HeaderMap,Json(body):Json<Value>|{
        let c=c.clone();
        async move{
            if !control::allowed(&h,addr){return error(StatusCode::FORBIDDEN,"Local origin required")}
            if !body.is_object() || h.get(CONTENT_TYPE).and_then(|v|v.to_str().ok()).and_then(|v|v.split(';').next()).is_none_or(|v|!v.trim().eq_ignore_ascii_case("application/json")){
                return error(StatusCode::BAD_REQUEST,"JSON object required")
            }
            let Ok(_work)=c.workload.try_write() else{return error(StatusCode::CONFLICT,"Busy")};
            let Ok(_lease)=c.manager.try_lock() else{return error(StatusCode::CONFLICT,"Busy")};
            if c.blocked() || c.live.lock().unwrap().state=="ready"{return error(StatusCode::CONFLICT,"Unload before rescan")}
            let Some(rev)=c.catalog().summary["revision"].as_u64() else{return error(StatusCode::CONFLICT,"Automatic router required")};
            match tokio::task::spawn_blocking(move||discovery::refresh(rev+1)).await{
                Ok(Some(snapshot))=>{
                    *c.catalog.write().unwrap()=Arc::new(snapshot);
                    Json(json!({"revision":rev+1})).into_response()
                }
                _=>error(StatusCode::INTERNAL_SERVER_ERROR,"Cannot read models directory"),
            }
        }
    }))
}
