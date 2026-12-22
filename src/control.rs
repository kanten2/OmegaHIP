use super::*;
use axum::{extract::Request, http::HeaderMap, middleware::{self,Next}};
use tokio::{net::TcpListener, sync::{watch,Mutex}};
use std::sync::atomic::AtomicBool;

#[derive(Default)]
pub struct Control {
    pub catalog:std::sync::RwLock<Arc<catalog::Catalog>>,
    pub live:status::SharedStatus,
    pub workload: Arc<tokio::sync::RwLock<()>>,
    pub bench_cancel: watch::Sender<()>,
    diagnostics: Mutex<()>,
    pub manager: Arc<Mutex<Manager>>,
    pub loading: watch::Sender<Option<String>>,
    generation: watch::Sender<()>,
    pub release: watch::Sender<()>,
    shutdown: watch::Sender<bool>,
    draining: AtomicBool,
}

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
#[tokio::test]
async fn standalone_refuses_unload_but_supports_shutdown() {
    let listener = bind("127.0.0.1:0".parse().unwrap()).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(run(listener, Router::new(), Default::default(), true));
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for (action, status) in [("models/unload", 409), ("generation/stop", 200), ("system/shutdown", 200)] {
        let response = client.post(format!("http://{addr}/api/{action}"))
            .json(&json!({})).send().await.unwrap();
        assert_eq!(response.status(), status);
    }
    task.await.unwrap().unwrap();
    bind(addr).await.unwrap();
}

pub fn install() {
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        use std::io::Write;
        let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
        let _ = std::fs::create_dir_all("logs");
        if let Ok(mut f) = std::fs::File::create(format!("logs/crash-{ms}-{}.log",std::process::id())) {
            // Panic payloads can contain prompts or request bodies.
            let _ = writeln!(f,"unix_ms={ms} OmegaHIP {} panic at {:?}\n{}",env!("CARGO_PKG_VERSION"),info.location(),std::backtrace::Backtrace::force_capture());
        }
        old(info);
    }));
}

#[cfg(windows)]
fn console() -> std::io::Result<()> {
    #[link(name="kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: extern "system" fn(u32)->i32, add:i32)->i32;
    }
    extern "system" fn handle(code:u32)->i32 {
        if code > 1 {return 0}
        INTERRUPTED.store(true, Ordering::Release);
        1
    }
    if unsafe { SetConsoleCtrlHandler(handle,1) } == 0 {return Err(std::io::Error::last_os_error())}
    Ok(())
}

pub async fn bind(addr:SocketAddr)->std::io::Result<TcpListener>{
    TcpListener::bind(addr).await.map_err(|e| {
        if e.kind()==std::io::ErrorKind::AddrInUse || e.raw_os_error()==Some(10013) {
            std::io::Error::new(e.kind(),format!("http://{addr}/ ポート使用中。OmegaHIP の既存インスタンス稼働中なら Ctrl+C または omega-hip.exe stop --port {} で終了してください ({e})",addr.port()))
        } else {e}
    })
}

pub async fn stop()->Result<(),Box<dyn Error>>{
    let args:Vec<_>=std::env::args().skip(2).collect();
    if args.len()!=2 || args[0]!="--port" {return Err("stop --port <port>".into())}
    let port=args[1].parse::<std::num::NonZeroU16>()?;
    let client=reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).timeout(Duration::from_secs(10)).build()?;
    let result:Value=client.post(format!("http://127.0.0.1:{port}/api/system/shutdown")).json(&json!({})).send().await?.error_for_status()?.json().await?;
    if result["status"]!="shutting_down" {return Err("Unexpected shutdown response".into())}
    println!("OmegaHIP shutdown requested on port {port}");
    Ok(())
}

// Pump independently so a stalled downstream socket cannot keep a GPU lease alive.
pub async fn cancellable(cancel:watch::Receiver<()>, request:impl Future<Output=Response>)->Response{
    guarded(cancel,request,None).await
}
async fn guarded(mut cancel:watch::Receiver<()>, request:impl Future<Output=Response>, permit:Option<tokio::sync::OwnedRwLockReadGuard<()>>)->Response{
    let response=tokio::select! {
        biased;
        _=cancel.changed()=>return error(StatusCode::CONFLICT,"Generation stopped"),
        r=request=>r,
    };
    let (head,body)=response.into_parts();
    let (tx,rx)=tokio::sync::mpsc::channel(1);
    tokio::spawn(async move {
        let mut bytes=body.into_data_stream();
        let _permit=permit;
        tokio::select! {
            _=cancel.changed()=>{},
            _=tx.closed()=>{},
            _=async {
                while let Some(chunk)=bytes.next().await {
                    if tx.send(chunk).await.is_err(){break}
                }
            }=>{}
        }
    });
    Response::from_parts(head,Body::from_stream(futures_util::stream::unfold(rx,|mut rx|async move{rx.recv().await.map(|v|(v,rx))})))
}

impl Control {
    pub fn blocked(&self)->bool {
        self.draining.load(Ordering::Acquire) || *self.shutdown.borrow()
    }
    pub fn generation(&self)->watch::Receiver<()> {self.generation.subscribe()}
    fn cancel(&self) {
        self.release.send_replace(());
        self.loading.send_replace(None);
        self.generation.send_replace(());
    }
    pub(crate) fn exit(&self) {
        self.shutdown.send_replace(true);
        self.cancel();
    }
}

pub fn allowed(headers:&HeaderMap,addr:SocketAddr)->bool{
    let host=headers.get("host").and_then(|s|s.to_str().ok()).unwrap_or("");
    addr.ip().is_loopback() && (host==addr.to_string() || host==format!("localhost:{}",addr.port()))
        && !headers.get("origin").is_some_and(|o| *o!=format!("http://{host}"))
        && !headers.get("sec-fetch-site").is_some_and(|s|s!="same-origin" && s!="none")
}
pub fn routes(app:Router,c:Arc<Control>,addr:SocketAddr,local:bool)->Router {
    if !addr.ip().is_loopback(){return app}
    let doctor=c.clone();
    let mut admin=Router::new().route("/api/system/doctor", get(move |headers:HeaderMap|{
        let owner=doctor.clone();
        async move {
            if !allowed(&headers,addr){return error(StatusCode::FORBIDDEN,"Local origin required")}
            let Ok(_lock)=owner.diagnostics.try_lock() else{return error(StatusCode::CONFLICT,"Diagnostics running")};
            let Ok(_work)=owner.workload.try_read() else{return error(StatusCode::CONFLICT,"Benchmark running")};
            match tokio::task::spawn_blocking(doctor::from_server).await{
                Ok(v)=>([("cache-control","no-store")],Json(v)).into_response(),
                Err(_)=>error(StatusCode::INTERNAL_SERVER_ERROR,"Diagnostic failed")
            }
        }
    }));
    for action in ["models/unload","models/cancel","system/shutdown","generation/stop","system/bench/cancel"] {
        let c=c.clone();
        admin=admin.route(&format!("/api/{action}"),post(move |headers:HeaderMap, Json(_):Json<Value>|{
            let c=c.clone();
            async move {
                if !allowed(&headers,addr) {
                    return error(StatusCode::FORBIDDEN,"Local origin required")
                }
                let status=match action {
                    "system/bench/cancel"=>{c.bench_cancel.send_replace(());"cancelled"}
                    "system/shutdown"=>{c.exit();"shutting_down"}
                    "generation/stop"=>{c.generation.send_replace(());"stopped"}
                    "models/cancel"=>{c.loading.send_replace(None);"cancelled"}
                    _=>{
                        if !local {return error(StatusCode::CONFLICT,"単体 serve・外部モデルは解放できません。単体 serve は OmegaHIP 終了を使用してください。")}
                        if c.draining.swap(true,Ordering::AcqRel){return error(StatusCode::CONFLICT,"Unloading")}
                        let owner=c.clone();
                        let task=tokio::spawn(async move {
                            owner.cancel();
                            owner.manager.lock().await.unload();
                            *owner.live.lock().unwrap()=Default::default();
                            owner.draining.store(false,Ordering::Release);
                        });
                        if task.await.is_err(){return error(StatusCode::INTERNAL_SERVER_ERROR,"Unload failed")}
                        "unloaded"
                    }
                };
                Json(json!({"status":status})).into_response()
            }
        }));
    }
    let admin=catalog::route(admin,c.clone(),addr);
    let admin=status::route(admin,c.clone(),addr);
    #[cfg(windows)]
    let admin=setup::route(admin,addr,c);
    app.merge(admin)
}

pub async fn run(listener:TcpListener,app:Router,c:Arc<Control>,standalone:bool)->std::io::Result<()>{
    #[cfg(windows)]
    {
        static INSTALLED:AtomicBool=AtomicBool::new(false);
        if !INSTALLED.swap(true,Ordering::AcqRel){console()?;}
    }
    let app=if standalone {
        let owner=c.clone();
        let app=app.layer(middleware::from_fn(move |req:Request,next:Next|{
            let owner=owner.clone();
            async move {
                if req.uri().path()=="/v1/chat/completions" {
                    let Ok(permit)=owner.workload.clone().try_read_owned() else{return error(StatusCode::CONFLICT,"Benchmark running")};
                    return guarded(owner.generation(),next.run(req),Some(permit)).await
                }
                next.run(req).await
            }
        }));
        routes(app,c.clone(),listener.local_addr()?,false)
    } else {app};
    let mut signal=c.shutdown.subscribe();
    let (done,wait)=tokio::sync::oneshot::channel();
    let server=axum::serve(listener,app).with_graceful_shutdown(async move{let _=wait.await;});
    let mut task=tokio::spawn(async move{server.await});
    loop {
        if *signal.borrow() || INTERRUPTED.load(Ordering::Acquire){break}
        tokio::select!{
            r=&mut task=>return r?,
            _=signal.changed()=>{},
            _=tokio::time::sleep(Duration::from_millis(50))=>{}
        }
    }
    c.exit();
    let _=done.send(());
    c.manager.lock().await.unload();
    if let Ok(result)=tokio::time::timeout(Duration::from_secs(2),&mut task).await {result??}
    else {task.abort()}
    Ok(())
}
