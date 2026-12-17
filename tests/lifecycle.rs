#![cfg(windows)]
use std::{net::TcpListener,path::PathBuf,process::{Command,Child},time::Duration};
use serde_json::json;
use axum::{Router,Json,routing::{get,post}};
const BIN:&str=env!("CARGO_BIN_EXE_omega-hip");

#[tokio::test]
async fn mock_backend(){
    let Ok(folder)=std::env::var("OMEGA_TEST_BACKEND") else{return};
    let dir=PathBuf::from(folder);
    if dir.join("fail").exists(){return}
    let listener=tokio::net::TcpListener::bind(std::env::var("MOCK_ADDR").unwrap()).await.unwrap();
    std::fs::write(dir.join("pid"),std::process::id().to_string()).unwrap();
    let health=dir.clone();
    let app=Router::new()
        .route("/health",get(move ||async move{
            if !health.join("ready").exists(){std::future::pending::<()>().await}
            Json(json!({"status":"ok"}))
        }))
        .route("/v1/models",get(||async{Json(json!({"data":[{"id":"mock"}]}))}))
        .route("/v1/chat/completions",post(move |Json(body):Json<serde_json::Value>|async move{
            use axum::response::IntoResponse;
            if body["tools"].is_array(){
                let mut response=json!({"model":"mock","echo":body,"choices":[{"finish_reason":"tool_calls"}]});
                let calls=&body["messages"][1]["tool_calls"];
                if body["stream"]==true{
                    response["choices"][0]["delta"]=json!({"tool_calls":calls});
                    return ([("content-type","text/event-stream")],format!("data: {response}\n\ndata: [DONE]\n\n")).into_response()
                }
                response["choices"][0]["message"]=json!({"tool_calls":calls});
                return Json(response).into_response()
            }
            std::fs::write(dir.join("generation"),"").unwrap();
            std::future::pending::<axum::response::Response>().await
        }));
    axum::serve(listener,app).await.unwrap();
}
struct Fixture{child:Child,dir:PathBuf,base:String,port:u16,client:reqwest::Client}
impl Drop for Fixture{
    fn drop(&mut self){
        let _=self.child.kill();
        let _=self.child.wait();
        let _=std::fs::remove_dir_all(&self.dir);
    }
}
async fn until(mut check:impl FnMut()->bool){
    tokio::time::timeout(Duration::from_secs(10),async{
        while !check(){tokio::time::sleep(Duration::from_millis(20)).await}
    }).await.expect("condition timed out")
}
impl Fixture{
    async fn start()->Self{
        let sock=TcpListener::bind("127.0.0.1:0").unwrap();
        let addr=sock.local_addr().unwrap();
        let port=addr.port();
        let backend=TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let dir=std::env::temp_dir().join(format!("omegahip-{}-{port}",std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path=dir.join("router.json");
        let cfg=json!({"listen":addr,"models":[{"id":"mock","upstream_model":"mock","base_url":format!("http://{backend}/v1"),
            "management":{"kind":"local_server","executable":std::env::current_exe().unwrap(),
            "args":["--exact","mock_backend"],"env":{"OMEGA_TEST_BACKEND":dir,"MOCK_ADDR":backend.to_string()}}}]});
        std::fs::write(&path,cfg.to_string()).unwrap();
        drop(sock);
        let log=dir.join("stderr");
        let child=Command::new(BIN).arg(path)
            .stderr(std::fs::File::create(&log).unwrap()).spawn().unwrap();
        let f=Self{child,dir,base:format!("http://{addr}"),port,client:reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(15)).build().unwrap()};
        until(||std::fs::read_to_string(&log).is_ok_and(|s|s.contains(&format!("Web UI: {}/",f.base)))).await;
        f
    }
    fn post(&self,path:&str)->reqwest::RequestBuilder{
        self.client.post(format!("{}{path}",self.base)).json(&json!({"model":"mock"}))
    }
    async fn action(&self,path:&str){
        self.post(path).send().await.unwrap().error_for_status().unwrap();
    }
    async fn pid(&self)->u32{
        let file=self.dir.join("pid");
        until(||std::fs::read_to_string(&file).is_ok_and(|s|!s.is_empty())).await;
        std::fs::read_to_string(file).unwrap().parse().unwrap()
    }
    async fn exited(&mut self){
        until(||self.child.try_wait().unwrap().is_some()).await;
        assert!(self.child.wait().unwrap().success());
        TcpListener::bind(("127.0.0.1",self.port)).unwrap();
    }
}
fn alive(pid:u32)->bool{
    use windows_sys::Win32::{Foundation::CloseHandle,System::Threading::*};
    unsafe{
        let h=OpenProcess(PROCESS_SYNCHRONIZE,0,pid);
        if h.is_null(){return false}
        let running=WaitForSingleObject(h,0)==258;
        CloseHandle(h);
        running
    }
}
#[tokio::test]
async fn cancel_reload_stop_unload_shutdown(){
    let mut f=Fixture::start().await;
    let path="/api/system/shutdown";
    assert_eq!(f.client.post(format!("{}{path}",f.base)).send().await.unwrap().status(),415);
    assert_eq!(f.post(path).header("origin","http://evil.invalid").send().await.unwrap().status(),403);
    let first=tokio::spawn(f.post("/v1/chat/completions").send());
    let pid=f.pid().await;
    assert!(alive(pid));
    f.action("/api/models/cancel").await;
    assert!(!first.await.unwrap().unwrap().status().is_success());
    until(||!alive(pid)).await;
    std::fs::write(f.dir.join("ready"),"").unwrap();
    let chat=tokio::spawn(f.post("/v1/chat/completions").send());
    until(||f.dir.join("generation").exists()).await;
    let pid=f.pid().await;
    f.action("/api/generation/stop").await;
    assert_eq!(chat.await.unwrap().unwrap().status(),409);
    assert!(alive(pid));
    f.action("/api/models/unload").await;
    assert!(!alive(pid));
    let log=std::fs::read_to_string(f.dir.join("stderr")).unwrap();
    let timing=log.lines().find_map(|s|serde_json::from_str::<serde_json::Value>(s).ok()).unwrap();
    for key in ["stop_prev_ms","spawn_to_ready_ms","total_switch_ms"] {
        assert!(timing[key].is_u64());
    }
    std::fs::remove_file(f.dir.join("generation")).unwrap();
    let during_exit=tokio::spawn(f.post("/v1/chat/completions").send());
    until(||f.dir.join("generation").exists()).await;
    let pid=f.pid().await;
    f.action(path).await;
    f.exited().await;
    assert!(!alive(pid));
    during_exit.abort();
}
#[tokio::test]
async fn failed_load_then_reopen_and_release_worker(){
    let mut f=Fixture::start().await;
    let fail=f.dir.join("fail");
    std::fs::write(&fail,[]).unwrap();
    assert!(f.post("/v1/chat/completions").send().await.unwrap().status().is_server_error());
    std::fs::remove_file(fail).unwrap();
    std::fs::write(f.dir.join("ready"),[]).unwrap();
    let chat=tokio::spawn(f.post("/v1/chat/completions").send());
    until(||f.dir.join("generation").exists()).await;
    let pid=f.pid().await;
    f.action("/api/models/unload").await;
    assert!(!chat.await.unwrap().unwrap().status().is_success());
    assert!(!alive(pid));
    f.action("/api/system/shutdown").await;
    f.exited().await;
}

#[tokio::test]
async fn diagnostics_require_local_origin_and_json(){
    let mut f=Fixture::start().await;
    let doctor=format!("{}/api/system/doctor",f.base);
    assert_eq!(f.client.get(&doctor).header("host","invalid.example").send().await.unwrap().status(),403);
    assert_eq!(f.client.get(&doctor).header("origin","https://invalid.example").send().await.unwrap().status(),403);
    let status=format!("{}/api/status",f.base);
    assert_eq!(f.client.get(&status).send().await.unwrap().json::<serde_json::Value>().await.unwrap()["state"],"idle");
    assert_eq!(f.client.get(&status).header("host","invalid.example").send().await.unwrap().status(),403);
    assert_eq!(f.client.get(&status).header("origin","https://invalid.example").send().await.unwrap().status(),403);
    let status=format!("{}/api/system/setup/progress",f.base);
    assert_eq!(f.client.get(&status).send().await.unwrap().json::<serde_json::Value>().await.unwrap()["stage"],"idle");
    assert_eq!(f.client.get(&status).header("host","invalid.example").send().await.unwrap().status(),403);
    assert_eq!(f.client.get(&status).header("origin","https://invalid.example").send().await.unwrap().status(),403);
    assert_eq!(f.client.post(format!("{}/api/system/setup",f.base)).json(&json!({"apply":true,"download_hip":true})).send().await.unwrap().status(),400);
    for path in ["/api/system/bench","/api/system/bench/cancel","/api/system/setup","/api/models/rescan"]{
        assert_eq!(f.client.post(format!("{}{path}",f.base)).send().await.unwrap().status(),415);
        let post=||f.client.post(format!("{}{path}",f.base)).json(&json!({}));
        assert_eq!(post().header("origin","https://invalid.example").send().await.unwrap().status(),403);
        assert_eq!(post().header("host","invalid.example").send().await.unwrap().status(),403);
    }
    f.action("/api/system/shutdown").await;
    f.exited().await;
}
#[tokio::test]
async fn duplicate_and_cli_stop(){
    let mut f=Fixture::start().await;
    let out=Command::new(BIN).arg(f.dir.join("router.json")).output().unwrap();
    let msg=String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && msg.contains(&f.base) && msg.contains("stop --port"),"{msg}");
    assert!(Command::new(BIN).args(["stop","--port",&f.port.to_string()]).status().unwrap().success());
    f.exited().await;
}
#[tokio::test]
async fn job_reaps_child_during_load(){
    let mut f=Fixture::start().await;
    let chat=tokio::spawn(f.post("/v1/chat/completions").send());
    let pid=f.pid().await;
    assert!(alive(pid));
    f.child.kill().unwrap();
    f.child.wait().unwrap();
    until(||!alive(pid)).await;
    chat.abort();
}

#[tokio::test]
async fn router_forwards_tool_history_and_calls(){
    let mut f=Fixture::start().await;
    std::fs::write(f.dir.join("ready"),"").unwrap();
    for stream in [false,true] {
        let body=json!({"model":"mock","stream":stream,"tool_choice":"auto","parallel_tool_calls":false,
            "tools":[{"type":"function","function":{"name":"get_time"}}],
            "messages":[{"role":"user","content":"time"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_a","type":"function","function":{"name":"get_time","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_a","content":"11"}]});
        let raw=f.client.post(format!("{}/v1/chat/completions",f.base)).json(&body)
            .send().await.unwrap().error_for_status().unwrap().text().await.unwrap();
        let data=if stream {
            assert!(raw.contains("data: [DONE]"));
            raw.lines().find_map(|l|l.strip_prefix("data: {").map(|_|&l[6..])).unwrap()
        } else {&raw};
        let v:serde_json::Value=serde_json::from_str(data).unwrap();
        assert_eq!(v["echo"],body);
        let c=&v["choices"][0];
        assert_eq!(c["finish_reason"],"tool_calls");
        assert_eq!(c[if stream{"delta"}else{"message"}]["tool_calls"],body["messages"][1]["tool_calls"]);
    }
    f.action("/api/system/shutdown").await;
    f.exited().await;
}
