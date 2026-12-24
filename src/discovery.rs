use super::{Config, Management, Model};
use std::{collections::HashSet, error::Error, fs, net::SocketAddr, path::{Path, PathBuf}};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Options {
    dir: PathBuf,
    runtime: Option<PathBuf>,
    listen: SocketAddr,
    open: bool,
}

fn parse(args: impl Iterator<Item=String>) -> Result<Options> {
    let mut args = args;
    let (mut dir, mut runtime, mut open) = (None, None, false);
    let mut listen: SocketAddr = "127.0.0.1:19486".parse()?;
    while let Some(arg) = args.next() {
        let mut value = || args.next().filter(|s| !s.starts_with("--") && !s.is_empty())
            .ok_or_else(|| format!("{arg} requires a value"));
        match arg.as_str() {
            "--models-dir" => dir = Some(PathBuf::from(value()?)),
            "--runtime-bin" => runtime = Some(std::path::absolute(value()?)?),
            "--listen" => listen = value()?.parse()?,
            "--open" => open = true,
            _ => return Err(format!("Unknown router option: {arg}").into()),
        }
    }
    if !listen.ip().is_loopback() { return Err("router requires a loopback address".into()); }
    Ok(Options {dir:dir.ok_or("router --models-dir <folder> [--runtime-bin <folder>] [--listen IP:port] [--open]")?, runtime, listen, open})
}

fn files(dir: &Path, nested: bool, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if nested && entry.file_type()?.is_dir() {
            if let Err(e) = files(&path, false, out) { eprintln!("Skipping {}: {e}",path.display()); }
        } else if path.extension().is_some_and(|s| s.eq_ignore_ascii_case("gguf")) && path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

fn first(path: &Path, quiet:bool) -> Option<&str> {
    let stem = path.file_stem()?.to_str()?;
    let Some((left, total)) = stem.rsplit_once("-of-") else {return Some(stem)};
    let Some((name, index)) = left.rsplit_once('-') else {return Some(stem)};
    if index.len()!=5 || !index.bytes().all(|c| c.is_ascii_digit()) || !total.bytes().all(|c| c.is_ascii_digit()) {return Some(stem)}
    if index!="00001" {return None}
    let count:usize=total.parse().ok()?;
    if !(1..=99999).contains(&count) {return None}
    for i in 2..=count {
        let shard=path.with_file_name(format!("{name}-{i:05}-of-{total}.gguf"));
        if !shard.is_file() {if !quiet{eprintln!("分割 GGUF が不足しているためスキップ: {}", shard.display());}return None}
    }
    Some(name)
}

fn family(name:&str)->Option<&'static str>{
    let normalized=name.replace(['_', ' '], "-");
    let stripped=normalized
        .strip_prefix("dflash2-")
        .or_else(|| normalized.strip_prefix("dflash-"))
        .unwrap_or(&normalized);
    ["qwen4-35b-a3b","qwen4-35b","qwen3.8-27b","inkling-2-mini","inkling2-mini","inkling2mini","muse-glimmer-1.5","muse-glimmer"].into_iter()
        .find(|prefix|stripped.strip_prefix(prefix).is_some_and(|s|s.is_empty()||s.starts_with(['-','.'])))
}

fn draft(name:&str)->bool{
    let n=name.replace(['_', ' ', '.'], "-").replace("dflash-2","dflash2");
    n.split('-').any(|part|part=="dflash2" || part=="dflash")
}

fn scan(opts:Options,quiet:bool)->Result<Config>{
    let mut paths=vec![];
    files(&std::path::absolute(&opts.dir)?,true,&mut paths)
        .map_err(|e|format!("{} に本体 GGUF を配置してください: {e}",opts.dir.display()))?;
    paths.sort();
    let mut targets=vec![];
    let mut drafts=vec![];
    for path in &paths {
        let Some(stem)=first(path,quiet) else {continue};
        let lower=stem.to_ascii_lowercase();
        if lower.contains("dflash") || lower.contains("draft") {
            if draft(&lower) {drafts.push((path,family(&lower)));}
        } else if !lower.starts_with("mmproj") && !stem.is_empty() {
            targets.push((path,stem,family(&lower)));
        }
    }
    let mut used=HashSet::new();
    let mut models=vec![];
    for (path,stem,key) in targets {
        let mut id=stem.to_owned();
        let mut suffix=2;
        while !used.insert(id.to_ascii_lowercase()) {
            id=format!("{stem}-{suffix}"); suffix+=1;
        }
        let mut args=vec!["serve".into(),path.display().to_string(),"--model-id".into(),id.clone(),
            "--listen".into(),"127.0.0.1:0".into()];
        // With no override, serve resolves runtime/bin next to this same executable.
        if let Some(dir)=&opts.runtime {args.extend(["--runtime-bin".into(),dir.display().to_string()]);}
        let mut env=std::collections::BTreeMap::new();
        let mut matching=drafts.iter().filter(|(p,k)|key.is_some() && *k==key && p.parent()==path.parent());
        let paired=matching.next().map(|(p,_)|p.display().to_string());
        if !quiet && matching.next().is_some(){eprintln!("{id}: 複数の対応ドラフトから名前順で選択");}
        if let Some(d)=&paired {args.extend(["--draft".into(),d.clone()]);}
        else {env.insert("INKLING_SPEC_DFLASH2".into(),"0".into());}
        if !quiet {eprintln!("Model: {id}  Draft: {}",paired.as_deref().unwrap_or("-"));}
        models.push(Model{upstream_model:id.clone(),id,base_url:"http://127.0.0.1:0/v1".into(),
            management:Some(Management::LocalServer{executable:None,args,env}),capabilities:None,automatic:true});
    }
    models.sort_by_key(|m|m.id.to_ascii_lowercase());
    Ok(Config{listen:opts.listen,models})
}

pub(super) fn load(args: impl Iterator<Item=String>)->Result<(Config,bool)>{
    let opts=parse(args)?;
    let open=opts.open;
    Ok((scan(opts,false)?,open))
}

pub fn initial(models:Vec<Model>)->Result<crate::catalog::Catalog>{
    let opts=parse(std::env::args().skip(2))?;
    Ok(crate::catalog::snapshot(models,&opts.dir,opts.runtime.as_deref(),1))
}

pub fn refresh(revision:u64)->Option<crate::catalog::Catalog>{
    let opts=parse(std::env::args().skip(2)).ok()?;
    let dir=opts.dir.clone();
    let runtime=opts.runtime.clone();
    Some(crate::catalog::snapshot(scan(opts,true).ok()?.models,&dir,runtime.as_deref(),revision))
}

pub fn missing(dir:&Path)->Vec<String>{
    let mut paths=vec![];
    let _=files(dir,true,&mut paths);
    let mut missing=std::collections::BTreeSet::new();
    let mut seen=HashSet::new();
    for p in paths{
        let Some((left,total))=p.file_stem().and_then(|s|s.to_str()).and_then(|s|s.rsplit_once("-of-")) else{continue};
        let Some((name,index))=left.rsplit_once('-') else{continue};
        let Ok(count)=total.parse::<usize>() else{continue};
        if index.len()!=5 || index.parse::<usize>().is_err() || !(2..=99999).contains(&count)
            || !seen.insert((p.with_file_name(name),count)){continue}
        for i in 1..=count{
            let file=format!("{name}-{i:05}-of-{total}.gguf");
            if !p.with_file_name(&file).is_file(){missing.insert(file);}
            if missing.len()>=64{break}
        }
    }
    missing.into_iter().collect()
}

pub(crate) fn inventory(dir:PathBuf)->(Vec<Model>,usize){
    let mut paths=Vec::new();
    let _=files(&dir,true,&mut paths);
    let incomplete=paths.iter().filter(|p|{
        let Some((left,total))=p.file_stem().and_then(|s|s.to_str()).and_then(|s|s.rsplit_once("-of-")) else{return false};
        let Some((name,index))=left.rsplit_once('-') else{return false};
        index.len()==5 && index.parse::<usize>().is_ok() &&
            (if index=="00001"{first(p,true).is_none()}else{!p.with_file_name(format!("{name}-00001-of-{total}.gguf")).exists()})
    }).count();
    let opts=Options{dir,runtime:None,listen:"127.0.0.1:0".parse().unwrap(),open:false};
    (scan(opts,true).map(|c|c.models).unwrap_or_default(),incomplete)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json,Router,routing::post};
    use serde_json::{json,Value};
    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self){fs::remove_dir_all(&self.0).unwrap();}
    }
    impl Fixture {
        fn new()->Self {
            let path=std::env::temp_dir().join(format!("router-test-{}-{:?}",std::process::id(),std::thread::current().id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn add(&self,name:&str){
            let path=self.0.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path,[]).unwrap();
        }
        fn config(&self)->Result<(Config,bool)>{
            load(["--open".into(),"--models-dir".into(),self.0.display().to_string()].into_iter())
        }
    }
    #[test]
    fn q3km_has_no_automatic_draft() {
        assert_eq!(family("qwen3.5-27b-q3_k_m.gguf"), None);
    }
    #[test]
    fn pairs_qwen4_dflash2() {
        let f = Fixture::new();
        f.add("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
        f.add("Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf");
        f.add("Qwen4-35B-A3B-DFlash2-Q8_0.gguf");
        let (config, _) = f.config().unwrap();
        assert_eq!(config.models.len(), 1);
        assert_eq!(config.models[0].id, "Qwen4-35B-A3B-UD-IQ4_XS");
        let Some(Management::LocalServer { args, .. }) = &config.models[0].management else { panic!() };
        assert!(args.contains(&"--draft".to_string()));
        assert!(args.last().unwrap().ends_with("Qwen4-35B-A3B-DFlash2-Q8_0.gguf"));
    }
    #[test]
    fn pairs_muse_glimmer_dflash_and_skips_mmproj() {
        let f = Fixture::new();
        f.add("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        f.add("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        f.add("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        let (config, _) = f.config().unwrap();
        assert_eq!(config.models.len(), 1);
        assert_eq!(config.models[0].id, "Muse-Glimmer-1.5-30B-INT4-Q4_K");
        let Some(Management::LocalServer { args, .. }) = &config.models[0].management else { panic!() };
        assert!(args.contains(&"--draft".to_string()));
        assert!(args.last().unwrap().ends_with("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"));
    }
    #[test]
    fn filters_shards_and_pairs_matching_draft(){
        let f=Fixture::new();
        assert!(f.config().unwrap().0.models.is_empty());
        f.add("Broken-00001-of-00003.gguf");
        f.add("Broken-00003-of-00003.gguf");
        f.add("Qwen3.8-27B-DFlash2-Q4_K_M.gguf");
        f.add("Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf");
        assert!(f.config().unwrap().0.models.is_empty());
        assert_eq!(missing(&f.0),["Broken-00002-of-00003.gguf"]);
        f.add("Qwen3.8-27B-UD.gguf");
        f.add("Qwen4-00001-of-00002.gguf");
        f.add("Qwen4-00002-of-00002.gguf");
        f.add("a/Test.GGUF");
        f.add("b/Test.gguf");
        let (config,open)=f.config().unwrap();
        assert!(open);
        assert_eq!(config.models.iter().map(|m|m.id.as_str()).collect::<Vec<_>>(),["Qwen3.8-27B-UD","Qwen4","Test","Test-2"]);
        for m in config.models {
            let Some(Management::LocalServer{args,..})=m.management else {panic!()};
            assert_eq!(args.contains(&"--draft".to_string()),m.id.starts_with("Qwen3"));
            if m.id.starts_with("Qwen3"){assert!(args.last().unwrap().ends_with("Qwen3.8-27B-DFlash2-Q4_K_M.gguf"));}
        }
        assert!(parse(["--models-dir","--open"].map(String::from).into_iter()).is_err());
    }
    async fn start(app: Router)->String {
        let socket=tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr=socket.local_addr().unwrap();
        tokio::spawn(async move {axum::serve(socket,app).await.unwrap()});
        format!("http://{addr}")
    }
    #[tokio::test]
    async fn discovered_routes_forward_to_selected_backend(){
        let f=Fixture::new();
        f.add("A.gguf");
        f.add("B.gguf");
        let (mut config,_)=f.config().unwrap();
        for m in &mut config.models {
            let id=m.id.clone();
            let mock=Router::new().route("/chat/completions",post(move |Json(v):Json<Value>| async move {
                Json(json!({"backend":id,"received":v}))
            }));
            m.base_url=start(mock).await;
            m.management=None;
        }
        let url=start(crate::router(config).unwrap()).await;
        let c=reqwest::Client::builder().no_proxy().build().unwrap();
        assert!(c.get(&url).send().await.unwrap().text().await.unwrap().contains("chat.js"));
        let response=c.get(format!("{url}/v1/models")).send().await.unwrap();
        assert_eq!(response.headers()["x-rocm-model-load"],"1");
        let list:Value=response.json().await.unwrap();
        for (body, status) in [(json!({}),400),(json!({"model":"missing"}),404)] {
            assert_eq!(c.post(format!("{url}/api/models/load")).json(&body).send().await.unwrap().status(),status);
        }
        assert_eq!(list["data"].as_array().unwrap().len(),2);
        for id in ["A","B","A"] {
            let ready:Value=c.post(format!("{url}/api/models/load")).json(&json!({"model":id})).send().await.unwrap().json().await.unwrap();
            assert_eq!(ready,json!({"model":id,"status":"ready"}));
            let v:Value=c.post(format!("{url}/v1/chat/completions")).json(&json!({"model":id,"messages":[]})).send().await.unwrap().json().await.unwrap();
            assert_eq!(v["backend"],id);
            assert!(v["received"].get("max_tokens").is_none());
        }
    }
}
