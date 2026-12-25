use crate::{App, Model};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, io, path::PathBuf, process::{Child, Command, Stdio}, time::Duration};
use tokio::time::{sleep, timeout};
#[cfg(windows)]
use std::os::windows::process::CommandExt;

const PROBE: Duration = Duration::from_secs(4);
const TRANSITION: Duration = Duration::from_secs(240);
const POLL: Duration = Duration::from_millis(300);
const LOCAL_POLL: Duration = Duration::from_millis(25);

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Management {
    Strata { startup_task: Option<String> },
    #[serde(alias = "llama")]
    LocalServer { executable: Option<PathBuf>, args: Vec<String>, #[serde(default)] env: BTreeMap<String,String> },
}

#[derive(Default)]
pub struct Manager {
    live:crate::status::SharedStatus,
    local: Option<OwnedServer>,
}

// None on chat/bench means keep the child's current setting. A load
// request can explicitly return to standard even with a fast parent env.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefill(&'static str, &'static str);

fn wmma_prefill_gpu(gpu: &Value) -> bool {
    if gpu["has_wmma"] == true || gpu["verified_xtx"] == true {
        return true;
    }
    gpu["gfx"]
        .as_str()
        .is_some_and(|g| g.starts_with("gfx11"))
}

pub fn prefill_mode(catalog: &Value, id: &str, mode: Option<&Value>) -> Result<Option<Prefill>, &'static str> {
    let fast = match mode {
        None => return Ok(None),
        Some(v) if v == "standard" => false,
        Some(v) if v == "fast" => true,
        _ => return Err("Expected standard or fast prefill_mode"),
    };
    let gpu = &catalog["gpu"];
    let arch = catalog["models"].as_array()
        .and_then(|rows| rows.iter().find(|r| r["id"] == id))
        .and_then(|r| r["fitness"]["architecture"].as_str());
    let key = match arch {
        Some("qwen4exp") if wmma_prefill_gpu(gpu) => "QWEN4_PREFILL_FAST_WMMA",
        Some("muse-glimmer") if wmma_prefill_gpu(gpu) => "MUSE_WMMA",
        _ => return Err("Prefill mode unavailable for this model or GPU"),
    };
    let verify = key == "MUSE_WMMA" && matches!(std::env::var(key).as_deref(), Ok("verify" | "all"));
    Ok(Some(Prefill(key, match (fast, verify) {
        (true, true) => "all", (false, true) => "verify",
        (true, false) => "1", (false, false) => "0",
    })))
}

pub fn fast_prefill_env(catalog: &Value, id: &str) -> Option<Prefill> {
    prefill_mode(catalog, id, Some(&Value::from("fast"))).ok().flatten()
}

pub fn standard_prefill_env(catalog: &Value, id: &str) -> Option<Prefill> {
    prefill_mode(catalog, id, Some(&Value::from("standard"))).ok().flatten()
}

pub fn parse_context_override(val: Option<&Value>) -> Result<Option<usize>, &'static str> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.eq_ignore_ascii_case("auto") || s.trim().is_empty() => Ok(None),
        Some(Value::Number(n)) => {
            let c = n.as_u64().ok_or("Expected positive integer context")? as usize;
            if !(512..=131072).contains(&c) {
                return Err("Context must be between 512 and 131072");
            }
            Ok(Some(c))
        }
        _ => Err("Expected integer context or \"auto\""),
    }
}

#[test]
fn prefill_mode_is_scoped_to_supported_devices_and_models() {
    let mut cat = serde_json::json!({"gpu":{"verified_xtx":true,"gfx":"gfx1100"},
        "models":[{"id":"q","fitness":{"architecture":"qwen4exp"}},
                  {"id":"m","fitness":{"architecture":"muse-glimmer"}}]});
    let fast = serde_json::json!("fast");
    assert_eq!(prefill_mode(&cat,"q",None), Ok(None));
    assert_eq!(prefill_mode(&cat,"q",Some(&fast)), Ok(Some(Prefill("QWEN4_PREFILL_FAST_WMMA","1"))));
    assert_eq!(prefill_mode(&cat,"q",Some(&Value::from("standard"))), Ok(Some(Prefill("QWEN4_PREFILL_FAST_WMMA","0"))));
    assert_eq!(prefill_mode(&cat,"m",Some(&fast)).unwrap().unwrap().0, "MUSE_WMMA");
    assert!(prefill_mode(&cat,"q",Some(&Value::Null)).is_err());
    assert!(prefill_mode(&cat,"other",Some(&fast)).is_err());
    // All RDNA3 GPUs (gfx1101/1102) also support Fast prefill mode.
    for gfx in ["gfx1101", "gfx1102"] {
        cat["gpu"] = serde_json::json!({"gfx": gfx, "verified_xtx": false});
        assert!(fast_prefill_env(&cat, "q").is_some());
        assert!(fast_prefill_env(&cat, "m").is_some());
    }
    // RDNA4 (gfx1201) stays safely gated off.
    cat["gpu"]=serde_json::json!({"gfx":"gfx1201","verified_xtx":false,"has_wmma":false});
    for id in ["m","q"] { assert!(prefill_mode(&cat,id,Some(&fast)).is_err()); }
    assert_eq!(parse_context_override(None), Ok(None));
    assert_eq!(parse_context_override(Some(&json!("auto"))), Ok(None));
    assert_eq!(parse_context_override(Some(&json!(32768))), Ok(Some(32768)));
    assert!(parse_context_override(Some(&json!(128))).is_err());
}

struct OwnedServer {
    prefill: Option<Prefill>,
    via_alias: bool,
    ctx_override: Option<usize>,
    ready: bool,
    model: String,
    child: Child,
    base: String,
    #[cfg(windows)]
    _job: std::os::windows::io::OwnedHandle,
}

fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    command.creation_flags(0x08000000);
    command
}

impl Drop for OwnedServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(windows)]
fn lifetime_job(process: windows_sys::Win32::Foundation::HANDLE) -> io::Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::JobObjects::*;
    // Own the job handle until the server is released. Windows closes it on router exit.
    unsafe {
        let raw = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if raw.is_null() { return Err(io::Error::last_os_error()); }
        let job = OwnedHandle::from_raw_handle(raw);
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(raw, JobObjectExtendedLimitInformation, std::ptr::from_ref(&limits).cast(), std::mem::size_of_val(&limits) as u32) == 0
            || AssignProcessToJobObject(raw, process) == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }
}

// Windows inherits job membership at process creation. This outer job covers
// even a router killed between CreateProcess and assignment to the per-model job.
#[cfg(windows)]
fn inherit_router_job() -> io::Result<()> {
    static JOB: std::sync::OnceLock<io::Result<std::os::windows::io::OwnedHandle>> = std::sync::OnceLock::new();
    JOB.get_or_init(|| lifetime_job(unsafe { windows_sys::Win32::System::Threading::GetCurrentProcess() }))
        .as_ref().map(|_| ()).map_err(|e| io::Error::other(e.to_string()))
}

fn root(model: &Model) -> &str {
    model.base_url.trim_end_matches('/').trim_end_matches("/v1")
}

async fn read(app: &App, url: String) -> Result<Value, reqwest::Error> {
    app.client.get(url).timeout(PROBE).send().await?.error_for_status()?.json().await
}

async fn strata(app: &App, model: &Model, load: bool, task: Option<&str>) -> Result<(), String> {
    let base = root(model);
    let health = format!("{base}/health");
    let mut started = false;
    let mut requested = false;
    loop {
        let state = match read(app, health.clone()).await {
            Ok(value) => value,
            Err(e) if e.is_connect() => {
                if !load { return Ok(()); }
                if !started {
                    let name = task.ok_or_else(|| format!("Strata controller unavailable: {e}"))?;
                    let status = hidden(Command::new("schtasks.exe").args(["/Run", "/TN", name])).status().map_err(|e| e.to_string())?;
                    if !status.success() { return Err(format!("Strata startup task failed: {status}")); }
                    started = true;
                }
                sleep(POLL).await;
                continue;
            }
            Err(e) => return Err(format!("Strata health: {e}")),
        };
        let loaded = state["loaded"].as_bool().ok_or("Invalid Strata health response")?;
        if state["service"] != "strata" || (loaded && state["model"] != model.upstream_model) {
            return Err(format!("Unexpected service or model at {base}"));
        }
        if loaded == load { return Ok(()); }
        if !requested {
            if !load {
                let metrics = read(app, format!("{base}/metrics")).await.map_err(|e| e.to_string())?;
                if metrics["live"]["state"] != "idle" || metrics["live"]["queued"].as_u64() != Some(0) {
                    sleep(POLL).await;
                    continue;
                }
            }
            let action = if load { "load" } else { "unload" };
            eprintln!("model={} action={action}", model.id);
            app.client.post(format!("{base}/{action}")).header("Origin", base).json(&json!({})).timeout(TRANSITION)
                .send().await.and_then(|r| r.error_for_status()).map_err(|e| format!("Strata {action}: {e}"))?;
            requested = true;
        }
        sleep(POLL).await;
    }
}

impl Manager {
    pub fn cancel_pending(&mut self) {
        if matches!(self.live.lock().unwrap().state,"starting"|"loading"|"checking"){
            *self.live.lock().unwrap()=Default::default();
        }
        if self.local.as_ref().is_some_and(|s| !s.ready) {
            self.unload();
        }
    }

    pub fn unload(&mut self) {
        self.local.take();
    }

    pub async fn prepare(
        &mut self,
        app: &App,
        id: &str,
        mode: Option<Prefill>,
        via_alias: bool,
        ctx_override: Option<usize>,
    ) -> Result<String, String> {
        let cat=app.control.catalog();
        if let Some(row)=cat.summary["models"].as_array().and_then(|rows|rows.iter().find(|r|r["id"]==id))
            && let Some(msg)=crate::catalog::refusal(&row["fitness"]){return Err(msg)}
        self.live=app.control.live.clone();
        let result = timeout(TRANSITION, self.switch(app, id, mode, via_alias, ctx_override)).await
            .unwrap_or_else(|_| Err(format!("Timed out preparing {id}")));
        if result.is_err() && self.local.as_ref().is_some_and(|s| s.model == id) {
            self.local.take();
        }
        if result.is_err(){
            *self.live.lock().unwrap()=crate::status::Live{state:"error",model:id.into(),..Default::default()};
        }
        result
    }

    async fn switch(
        &mut self,
        app: &App,
        id: &str,
        mode: Option<Prefill>,
        via_alias: bool,
        ctx_override: Option<usize>,
    ) -> Result<String, String> {
        let started = std::time::Instant::now();
        let mut timings = None;
        let mut startup=Value::Null;
        let cat=app.control.catalog();
        let model = cat.models.iter().find(|m| m.id == id).ok_or("Unknown model")?;
        let reuse=model.automatic && crate::weight_io::fast() && std::env::var("OMEGA_REUSE_WORKER").as_deref()!=Ok("0");
        // If the previous worker was started via a `-Fast` alias and the client now requests
        // the base model ID with `mode == None`, explicitly return to Standard mode.
        let effective_mode = if mode.is_none()
            && !via_alias
            && self.local.as_ref().is_some_and(|s| s.model == id && s.via_alias)
        {
            standard_prefill_env(&cat.summary, id)
        } else {
            mode
        };
        // Worker recycling passes argv only. Never recycle across different
        // environment overrides, including between two Qwen4 quantizations.
        let prefill = match effective_mode {
            Some(Prefill(key, "0")) if std::env::var_os(key).is_none() => None,
            Some(setting) => Some(setting),
            None => self.local.as_ref().filter(|s| s.model == id).and_then(|s| s.prefill),
        };
        let effective_ctx = ctx_override.or_else(|| {
            self.local.as_ref().filter(|s| s.model == id).and_then(|s| s.ctx_override)
        });
        if self.local.as_ref().is_some_and(|s| s.prefill != prefill || (s.model == id && s.ctx_override != effective_ctx)) {
            self.local.take();
        }
        let apply_ctx = |base_args: &[String]| -> Vec<String> {
            let mut out = Vec::with_capacity(base_args.len() + 2);
            let mut skip_next = false;
            for a in base_args {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if effective_ctx.is_some() && a == "--ctx" {
                    skip_next = true;
                    continue;
                }
                out.push(a.clone());
            }
            if let Some(c) = effective_ctx {
                out.push("--ctx".into());
                out.push(c.to_string());
            }
            out
        };
        let mut recycled=false;
        if let Some(server) = &mut self.local {
            if reuse && server.model!=id && server.ready && server.child.stdin.is_some()
                && server.child.try_wait().map_err(|e|e.to_string())?.is_none(){
                if let Some(Management::LocalServer{args,..})=&model.management{
                    server.ready=false;
                    server.model=id.to_owned();
                    server.via_alias=via_alias;
                    server.ctx_override=effective_ctx;
                    *self.live.lock().unwrap()=crate::status::Live{state:"loading",model:id.into(),..Default::default()};
                    let mut input=server.child.stdin.take().ok_or("Missing input pipe")?;
                    let output=server.child.stdout.take().ok_or("Missing output pipe")?;
                    let final_args = apply_ctx(args);
                    let command=serde_json::to_string(&final_args[1..]).map_err(|e|e.to_string())?;
                    let (input,output,elapsed,port)=tokio::task::spawn_blocking(move||->io::Result<_>{
                        use std::io::{BufRead,BufReader,Write};
                        writeln!(input,"{command}")?;
                        let mut lines=BufReader::new(output);
                        let mut line=String::new();
                        lines.read_line(&mut line)?;
                        if line.trim()!="released"{return Err(io::Error::other("Worker cleanup failed"))}
                        let elapsed=started.elapsed();
                        line.clear();
                        lines.read_line(&mut line)?;
                        let port=line.trim().parse::<std::num::NonZeroU16>().map_err(|_|io::Error::other("Worker port missing"))?;
                        Ok((input,lines.into_inner(),elapsed,port))
                    }).await.map_err(|e|e.to_string())?.map_err(|e|e.to_string())?;
                    timings=Some(started+elapsed);
                    server.child.stdin=Some(input);
                    server.child.stdout=Some(output);
                    server.base=format!("http://127.0.0.1:{port}/v1");
                    eprintln!("model={id} action=start pid={}",server.child.id());
                    recycled=true;
                }
            }
            if server.model != id || server.child.try_wait().map_err(|e| e.to_string())?.is_some() {
                eprintln!("model={} action=release pid={}", server.model, server.child.id());
                self.local.take();
            }
        }
        let stopped = timings.map_or_else(||started.elapsed(),|t|t.duration_since(started));
        let mut base = model.base_url.clone();
        match model.management.as_ref().ok_or("Missing management settings")? {
            Management::Strata { startup_task } => {
                strata(app, model, true, startup_task.as_deref()).await?;
            }
            Management::LocalServer { executable, args, env } => {
                if self.local.is_none() {
                    *self.live.lock().unwrap()=crate::status::Live{state:"starting",model:id.into(),..Default::default()};
                    let url = reqwest::Url::parse(&model.base_url).map_err(|e| e.to_string())?;
                    let address = (url.host_str().ok_or("Missing server host")?, url.port_or_known_default().ok_or("Missing port")?);
                    if !model.automatic && timeout(PROBE, tokio::net::TcpStream::connect(address)).await.map_err(|_| "Port probe timed out")?.is_ok() {
                        return Err(format!("Port {} is occupied by an unmanaged server", address.1));
                    }
                    let executable = match executable {
                        Some(path) => path.canonicalize().map_err(|e| format!("Missing executable {}: {e}", path.display()))?,
                        None if args.first().is_some_and(|arg| arg == "serve-inkling" || arg == "serve") => std::env::current_exe().map_err(|e| format!("Finding router executable: {e}"))?,
                        None => return Err("Missing executable for local model server".into()),
                    };
                    if !executable.is_file() { return Err(format!("Missing executable {}", executable.display())); }
                    for other in &cat.models {
                        if matches!(other.management, Some(Management::Strata { .. })) {
                            strata(app, other, false, None).await?;
                        }
                    }
                    let mut command = Command::new(&executable);
                    let final_args = apply_ctx(args);
                    command.args(&final_args).envs(env).current_dir(executable.parent().ok_or("Missing executable directory")?)
                        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::inherit());
                    if model.automatic {
                        if let Some(Prefill(key, value)) = prefill { command.env(key, value); }
                        command.env_remove("OMEGA_WORKER_PIPE");
                        if reuse{
                            // On Windows, retaining HIP's resource cache across different
                            // weight banks can push the next model into shared memory.
                            command.stdin(Stdio::piped()).env("OMEGA_WORKER_PIPE","1")
                                .env("GPU_RESOURCE_CACHE_SIZE","0").env("GPU_MAX_RESOURCE_CACHE_SIZE","0");
                            if env.contains_key("INKLING_SPEC_DFLASH2"){
                                command.env_remove("INKLING_SPEC_DFLASH2");
                                if let Some(value)=std::env::var_os("INKLING_SPEC_DFLASH2"){command.env("INKLING_SPEC_DFLASH2",value);}
                            }
                        }
                        command.stdout(Stdio::piped()).env("ROCM_ROUTER_REPORT_PORT", "1")
                            .env_remove("INKLING_SPEC_DRAFT_GGUF");
                    }
                    #[cfg(windows)]
                    inherit_router_job().map_err(|e| format!("Router job: {e}"))?;
                    timings = Some(std::time::Instant::now());
                    let mut child = hidden(&mut command).spawn().map_err(|e| format!("Starting model server: {e}"))?;
                    #[cfg(windows)]
                    let job = lifetime_job(std::os::windows::io::AsRawHandle::as_raw_handle(&child)).map_err(|e| {
                        let _ = child.kill(); let _ = child.wait(); e.to_string()
                    })?;
                    eprintln!("model={id} action=start pid={}", child.id());
                    self.local = Some(OwnedServer { prefill, via_alias, ctx_override: effective_ctx, ready:false, base: base.clone(), model: id.to_owned(), child, #[cfg(windows)] _job: job });
                    self.live.lock().unwrap().state="loading";
                    if model.automatic {
                        // The OS reserves the port in the child itself. Keep ownership in
                        // self.local while awaiting the pipe so timeout also kills the child.
                        let server = self.local.as_mut().unwrap();
                        let pipe = server.child.stdout.take().ok_or("Missing child pipe")?;
                        let (port,pipe) = tokio::task::spawn_blocking(move || {
                            use std::io::{BufRead, BufReader};
                            let mut line = String::new();
                            let mut reader=BufReader::new(pipe);
                            reader.read_line(&mut line).map_err(|e|e.to_string())?;
                            line.trim().parse::<std::num::NonZeroU16>()
                                .map(|port|(port,reader.into_inner()))
                                .map_err(|_| "Child did not report a listening port".to_string())
                        }).await.map_err(|e|e.to_string())??;
                        server.child.stdout=Some(pipe);
                        server.base = format!("http://127.0.0.1:{port}/v1");
                    }
                }
                let server = self.local.as_mut().unwrap();
                base.clone_from(&server.base);
                let child = &mut server.child;
                loop {
                    if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                        return Err(format!("Model server exited with {status}"));
                    }
                    if let Ok(value) = read(app, format!("{}/health", base.trim_end_matches('/').trim_end_matches("/v1"))).await {
                        if value["status"] == "ok" {
                            if timings.is_some(){self.live.lock().unwrap().state="checking";}
                            startup=value["startup"].clone();
                            break;
                        }
                    }
                    sleep(LOCAL_POLL).await;
                }
            }
        }
        let ready = std::time::Instant::now();
        let models = read(app, format!("{}/models", base.trim_end_matches('/'))).await.map_err(|e| e.to_string())?;
        if !models["data"].as_array().is_some_and(|rows| rows.iter().any(|r| r["id"] == model.upstream_model)) {
            return Err(format!("Upstream did not advertise {}", model.upstream_model));
        }
        if let Some(spawn) = timings {
            if let Some(server) = &mut self.local { server.ready = true; }
            *self.live.lock().unwrap()=crate::status::Live{state:"ready",model:id.into(),
                child:model.automatic.then(||base.clone()),boot:startup.clone()};
            eprintln!("{}", json!({"event":"model_ready","worker_reused":recycled,"model":id,"startup":startup,
                "stop_prev_ms":stopped.as_millis(),
                "spawn_to_ready_ms":ready.duration_since(spawn).as_millis(),
                "total_switch_ms":started.elapsed().as_millis()}));
        }
        Ok(base)
    }
}
