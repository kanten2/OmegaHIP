mod anthropic;
mod api_guard;
mod ollama;
mod prefix_budget;
mod radix_prefix;
mod suffix_cache;
#[cfg(windows)]
mod embeddings;
#[cfg(not(windows))]
mod embeddings {
    use crate::{Shared, error};
    use axum::{Json, extract::State, http::StatusCode, response::Response};
    use serde_json::Value;
    pub async fn openai_embeddings(State(_): State<Shared>, Json(_): Json<Value>) -> Response {
        error(StatusCode::NOT_IMPLEMENTED, "Embeddings require Windows GGUF backend")
    }
    pub async fn ollama_embed(State(_): State<Shared>, Json(_): Json<Value>) -> Response {
        error(StatusCode::NOT_IMPLEMENTED, "Embeddings require Windows GGUF backend")
    }
    pub async fn ollama_embeddings_legacy(State(_): State<Shared>, Json(_): Json<Value>) -> Response {
        error(StatusCode::NOT_IMPLEMENTED, "Embeddings require Windows GGUF backend")
    }
}
mod startup;
mod weight_io;
#[path="qwen4/forward_mem.rs"]
mod forward_mem;
mod bench;
#[cfg(windows)]
mod bench_memory;
mod doctor;
mod control;
mod status;
mod catalog;
#[cfg(windows)]
mod setup;
mod discovery;
mod i18n_cli;
mod lifecycle;
mod web_ui;
#[cfg(windows)]
mod qwen35;
#[cfg(windows)]
mod std_transformer;
#[cfg(windows)]
mod compat;
#[cfg(windows)]
mod arch;
#[cfg(windows)]
mod gguf;
#[cfg(windows)]
mod kv_disk_cache;
#[cfg(windows)]
mod qwen4;
#[cfg(windows)]
mod muse_glimmer;
#[cfg(windows)]
mod vision;
#[cfg(windows)]
mod hip_core;
#[cfg(windows)]
mod autoconfig;
#[cfg(windows)]
mod inkling;
#[cfg(windows)]
mod hip;
use std::{collections::HashSet, error::Error, net::SocketAddr, sync::{Arc, atomic::{AtomicU64, Ordering}}, time::{Duration, Instant}};
use lifecycle::{Management, Manager};

use axum::{
    Json, Router, body::Body, extract::State,
    http::{StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Model {
    #[serde(skip)]
    automatic: bool,
    id: String,
    base_url: String,
    upstream_model: String,
    management: Option<Management>,
    capabilities: Option<serde_json::Map<String, Value>>,
}

#[derive(Deserialize)]
struct Config {
    listen: SocketAddr,
    models: Vec<Model>,
}

struct App {
    client: reqwest::Client,
    control: Arc<control::Control>,
    request_id: AtomicU64,
}

type Shared = Arc<App>;

fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"error": {"message": message, "code": status.as_u16()}}))).into_response()
}

fn fast_aliases_enabled() -> bool {
    std::env::var("OMEGA_FAST_ALIASES").as_deref() != Ok("0")
}

fn resolve_model<'a>(cat: &'a catalog::Catalog, id: &str) -> Option<(&'a Model, Option<lifecycle::Prefill>, bool)> {
    let clean = id.strip_suffix(":latest")
        .or_else(|| id.strip_suffix(":LATEST"))
        .unwrap_or(id);
    if let Some(m) = cat.models.iter().find(|m| m.id == clean) {
        return Some((m, None, false));
    }
    if fast_aliases_enabled()
        && let Some(base_id) = clean.strip_suffix("-Fast")
        && let Some(m) = cat.models.iter().find(|m| m.automatic && m.id == base_id)
        && let Some(fast) = lifecycle::fast_prefill_env(&cat.summary, &m.id)
    {
        return Some((m, Some(fast), true));
    }
    None
}

async fn list(State(app): State<Shared>) -> Response {
    let cat=app.control.catalog();
    let existing: HashSet<String> = cat.models.iter().map(|m| m.id.to_ascii_lowercase()).collect();
    let emit_fast = fast_aliases_enabled();
    let mut data = Vec::with_capacity(cat.models.len() * 2);
    for (i, m) in cat.models.iter().enumerate() {
        let mut model = json!({"id": m.id, "object": "model", "created": 0, "owned_by": "local"});
        if !cat.summary.is_null(){model["fitness"]=cat.summary["models"][i]["fitness"].clone()}
        if let Some(capabilities) = &m.capabilities {
            model["info"] = json!({"meta":{"capabilities":capabilities}});
        }
        data.push(model);
        if emit_fast
            && m.automatic
            && lifecycle::fast_prefill_env(&cat.summary, &m.id).is_some()
        {
            let alias_id = format!("{}-Fast", m.id);
            if !existing.contains(&alias_id.to_ascii_lowercase()) {
                let mut alias = json!({
                    "id": alias_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "local",
                    "variant": "fast",
                    "base_model": m.id,
                });
                if !cat.summary.is_null() { alias["fitness"] = cat.summary["models"][i]["fitness"].clone(); }
                if let Some(capabilities) = &m.capabilities {
                    alias["info"] = json!({"meta":{"capabilities":capabilities}});
                }
                data.push(alias);
            }
        }
    }
    let mut body=json!({"object":"list", "data":data});
    if !cat.summary.is_null(){body["catalog"]=cat.summary.clone()}
    let mut response = Json(body).into_response();
    if !cat.summary.is_null() || cat.models.iter().any(|m| m.automatic) {
        response.headers_mut().insert("x-rocm-model-load", "1".parse().unwrap());
    }
    response
}

fn public_model(value: &mut Value, id: &str) {
    if let Some(field) = value.get_mut("model") {
        *field = Value::String(id.to_owned());
    }
}

// Chat holds the lease until the response ends. A UI load only waits for readiness.
async fn acquire(app: &Shared, model: &Model, mode: Option<lifecycle::Prefill>, via_alias: bool, ctx_override: Option<usize>) -> Result<(
    Option<tokio::sync::OwnedMutexGuard<Manager>>, String, u64, Instant
), Response> {
    let request = app.request_id.fetch_add(1, Ordering::Relaxed);
    let started = Instant::now();
    eprintln!("request={request} model={} queued", model.id);
    let mut base = model.base_url.clone();
    let lease = if model.management.is_some() {
        let c=&app.control;
        if c.blocked(){return Err(error(StatusCode::SERVICE_UNAVAILABLE,"Stopping"))}
        c.loading.send_if_modified(|current|{
            if current.as_deref()==Some(&model.id){return false}
            *current=Some(model.id.clone());
            true
        });
        let mut cancel=c.loading.subscribe();
        if cancel.borrow().as_ref()!=Some(&model.id) || c.blocked(){return Err(error(StatusCode::CONFLICT,"Load cancelled"))}
        let guard = tokio::select! {
            biased;
            _ = cancel.changed() => return Err(error(StatusCode::CONFLICT, "Load cancelled")),
            guard = c.manager.clone().lock_owned() => guard,
            _ = tokio::time::sleep(Duration::from_secs(600)) =>
                return Err(error(StatusCode::SERVICE_UNAVAILABLE, "GPU queue timed out")),
        };
        eprintln!("request={request} acquired wait_ms={}", started.elapsed().as_millis());
        // Finish any in-flight load/unload even if the waiting client disconnects.
        let owner = app.clone();
        let id = model.id.clone();
        if cancel.has_changed().unwrap_or(true) || c.blocked(){return Err(error(StatusCode::CONFLICT,"Load cancelled"))}
        let transition = tokio::spawn(async move {
            let mut guard = guard;
            let url = tokio::select!{
                biased;
                _=cancel.changed()=>{
                    guard.cancel_pending();
                    return Err("Load cancelled".to_owned())
                },
                r=guard.prepare(&owner,&id,mode,via_alias,ctx_override)=>r?,
            };
            Ok::<_, String>((guard, url))
        });
        match transition.await {
            Ok(Ok((guard, url))) => { base = url; Some(guard) },
            Ok(Err(msg)) => return Err(error(StatusCode::SERVICE_UNAVAILABLE, &msg)),
            Err(_) => return Err(error(StatusCode::INTERNAL_SERVER_ERROR, "GPU transition failed")),
        }
    } else { None };
    Ok((lease, base, request, started))
}

async fn load_model(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let _activity = app.control.begin_activity();
    let Some(id) = body["model"].as_str() else {
        return error(StatusCode::BAD_REQUEST, "A model ID is required");
    };
    let cat=app.control.catalog();
    let Some((model, alias_mode, via_alias)) = resolve_model(&cat, id) else {
        return error(StatusCode::NOT_FOUND, "Unknown local model ID");
    };
    if !model.automatic {
        return error(StatusCode::NOT_FOUND, "Unknown local model ID");
    }
    let mode = if let Some(m) = alias_mode {
        Some(m)
    } else {
        match lifecycle::prefill_mode(&cat.summary, &model.id, body.get("prefill_mode")) {
            Ok(mode) => mode,
            Err(message) => return error(StatusCode::BAD_REQUEST, message),
        }
    };
    let ctx_override = match lifecycle::parse_context_override(body.get("context")) {
        Ok(c) => c,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    match acquire(&app, model, mode, via_alias, ctx_override).await {
        Ok((_lease, ..)) => {
            let actual = app.control.live.lock().unwrap().boot["prefill_mode"].clone();
            let mut result = json!({"model":id, "status":"ready"});
            if !actual.is_null() { result["prefill_mode"] = actual; }
            Json(result).into_response()
        },
        Err(response) => response,
    }
}

async fn chat(State(app): State<Shared>, Json(mut body): Json<Value>) -> Response {
    let Some(id) = body["model"].as_str().map(str::to_owned) else {
        return error(StatusCode::BAD_REQUEST, "A model ID is required");
    };
    let cat=app.control.catalog();
    let Some((model, alias_mode, via_alias)) = resolve_model(&cat, &id) else {
        return error(StatusCode::NOT_FOUND, "Unknown model ID");
    };
    if model.capabilities.as_ref().is_some_and(|c| c.get("embedding") == Some(&Value::Bool(true))) {
        return error(StatusCode::BAD_REQUEST, "Model is an embedding model; use /v1/embeddings");
    }
    let _activity = app.control.begin_activity();
    body["model"] = json!(model.upstream_model);
    let released = app.control.release.subscribe();
    let (lease, base, request, started) = match acquire(&app, model, alias_mode, via_alias, None).await {
        Ok(ready) => ready,
        Err(response) => return response,
    };
    let cancel=app.control.generation();
    if app.control.blocked() || released.has_changed().unwrap_or(true) {
        return error(StatusCode::SERVICE_UNAVAILABLE,"Stopping")
    }
    control::cancellable(cancel,async move {
    let _activity = _activity;
    eprintln!("request={request} model={} forward elapsed_ms={}", model.id, started.elapsed().as_millis());
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    let upstream = match app.client.post(url).json(&body).send().await {
        Ok(response) => response,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "Cannot connect to the selected model server"),
    };
    let status = upstream.status();
    if !status.is_success() {
        let content_type = upstream.headers().get(CONTENT_TYPE).cloned();
        let stream = upstream.bytes_stream().map(move |item| { let _held = (&lease, &_activity); item });
        let mut response = (status, Body::from_stream(stream)).into_response();
        if let Some(value) = content_type {
            response.headers_mut().insert(CONTENT_TYPE, value);
        }
        return response;
    }
    if body["stream"] == true {
        let mime = upstream.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
        if mime.split(';').next() != Some("text/event-stream") {
            return error(StatusCode::BAD_GATEWAY, "Expected an upstream SSE response");
        }
        let public_id = id.clone();
        let events = upstream.bytes_stream().eventsource().map(move |item| -> Result<Event, std::io::Error> {
            let _held = (&lease, &_activity);
            let message = item.map_err(std::io::Error::other)?;
            let mut event = Event::default();
            if !message.event.is_empty() && message.event != "message" {
                event = event.event(message.event);
            }
            if message.data.trim() == "[DONE]" {
                return Ok(event.data("[DONE]"));
            }
            let mut value: Value = serde_json::from_str(&message.data)?;
            public_model(&mut value, &public_id);
            Ok(event.data(value.to_string()))
        });
        return Sse::new(events)
            .keep_alive(axum::response::sse::KeepAlive::new().interval(Duration::from_millis(200)))
            .into_response();
    }
    match upstream.json::<Value>().await {
        Ok(mut value) => {
            public_model(&mut value, &id);
            Json(value).into_response()
        }
        Err(_) => error(StatusCode::BAD_GATEWAY, "Invalid JSON from model server"),
    }
    }).await
}

fn main() -> Result<(),Box<dyn Error>> {
    startup::begin();
    run()
}

#[tokio::main]
async fn run() -> Result<(), Box<dyn Error>> {
    control::install();
    match std::env::args_os().nth(1).as_deref().and_then(std::ffi::OsStr::to_str){
        #[cfg(windows)]
        Some("setup") => return setup::cli(),
        Some("--version" | "-V") => {
            println!("{}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("doctor") => return doctor::cli(),
        Some("bench") => return bench::cli().await,
        _=>{}
    }
    if std::env::args_os().nth(1).is_some_and(|a|a=="stop"){return control::stop().await}
    if matches!(std::env::args_os().nth(1).as_deref().and_then(std::ffi::OsStr::to_str), Some("--help" | "-h")) {
        println!("OmegaHIP v{} - local chat and OpenAI-compatible API

Usage:
  omega-hip.exe setup [--detect-hip|--offline|--managed-only|--download-hip] [--hip-only] [--skip-inkling] [--dry-run|--apply [--yes]]
  omega-hip.exe doctor [--runtime-bin <folder>] [--models-dir <folder>] [--json|--report]
  omega-hip.exe inspect-compat <model.gguf> [--json]
  omega-hip.exe bench --url http://127.0.0.1:19488 --model <id> [--tokens 64..128] [--json|--markdown]
  omega-hip.exe stop --port <port>
  omega-hip.exe serve <model.gguf> [--draft <draft.gguf>] [--ctx <n|auto>] [--model-id <id>]
  omega-hip.exe router --models-dir <folder>
  omega-hip.exe <router.json> [--open]

Options for serve and router:
  --runtime-bin <folder>    HIP runtime DLL directory
  --listen <IP:port>        Loopback by default (serve 127.0.0.1:19488, router 127.0.0.1:19486)
  --ollama-port             Shortcut for --listen 127.0.0.1:11434 (drop-in Ollama port)
  --idle-unload <seconds>   Auto-unload GPU model after N idle seconds (or OMEGA_IDLE_UNLOAD_SEC)
  --api-key <secret>        Require Bearer API key for API calls (or OMEGA_API_KEY; enables LAN --listen)
  --cors-origin <origin>    Additional allowed CORS origin(s) or * (or OMEGA_CORS_ORIGIN)
  --open                    Open the Web UI in your default browser

Example: omega-hip.exe router --models-dir models --open", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    #[cfg(windows)]
    match std::env::args_os().nth(1).as_deref().and_then(std::ffi::OsStr::to_str) {
        Some("first-logits") => return inkling::run(false),
        Some("forward-tokens") => return inkling::run_forward(),
        Some("inspect-qwen4-iq3") => return qwen4::iq3::inspect(),
        Some("generate-qwen4") => return qwen4::forward::run(),
        Some("generate-muse-glimmer") => return muse_glimmer::run(),
        Some("inspect-qwen4") => return qwen4::inspect(),
        Some("inspect-compat") => return compat::cli(),
        Some("std-selftest") => {
            let dir = std::env::args_os().nth(2).ok_or("Usage: omega-hip.exe std-selftest <runtime-bin>")?;
            return std_transformer::run_selftest(std::path::Path::new(&dir));
        }
        Some("inspect-dflash") => return inkling::dflash::inspect(),
        Some("generate") => return inkling::run(true),
        Some("serve") => return inkling::serve_auto().await,
        Some("serve-inkling") => return inkling::serve().await,
        _ => {}
    }
    #[cfg(windows)]
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("check-hip")) {
        let dir = std::env::args_os().nth(2).ok_or("Usage: omega-hip.exe check-hip <runtime-bin>")?;
        return hip::check(std::path::Path::new(&dir));
    }
    let (config, opts) = if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("router")) {
        discovery::load(std::env::args().skip(2))?
    } else {
        let path = std::env::args_os().nth(1).unwrap_or_else(|| "router.json".into());
        let open = std::env::args_os().skip(2).any(|a| a == "--open");
        let idle = std::env::var("OMEGA_IDLE_UNLOAD_SEC").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        (
            serde_json::from_slice(&std::fs::read(path)?)?,
            discovery::RouterOptions { open, idle_unload_secs: idle, api_key: None, cors_origin: None },
        )
    };
    let listener = control::bind(config.listen).await?;
    let c=Arc::new(control::Control::default());
    c.set_api_guard(Arc::new(api_guard::ApiGuard::from_opts(opts.api_key, opts.cors_origin)));
    if opts.idle_unload_secs > 0 {
        c.set_idle_unload_secs(opts.idle_unload_secs);
        eprintln!("Auto idle-unload enabled: {}s", opts.idle_unload_secs);
    }
    if c.api_guard().has_api_key() {
        eprintln!("Bearer API key authentication enabled");
    }
    let app = build_router(config,c.clone(),listener.local_addr()?)?;
    eprintln!("Listening on http://{}/v1 (OpenAI + Anthropic + Ollama API)", listener.local_addr()?);
    web_ui::announce(listener.local_addr()?, opts.open);
    control::run(listener,app,c,false).await?;
    Ok(())
}

#[cfg(test)]
fn router(config: Config) -> Result<Router, Box<dyn Error>> {
    let addr=config.listen;
    build_router(config,Default::default(),addr)
}

fn build_router(config:Config,c:Arc<control::Control>,addr:SocketAddr)->Result<Router,Box<dyn Error>>{
    let automatic=std::env::args_os().nth(1).as_deref()==Some(std::ffi::OsStr::new("router"));
    let local=automatic || config.models.iter().any(|m|matches!(m.management,Some(Management::LocalServer{..})));
    let mut ids = HashSet::new();
    for model in &config.models {
        if model.id.is_empty() || model.upstream_model.is_empty() || !ids.insert(&model.id) {
            return Err("Model IDs must be nonempty and public IDs unique".into());
        }
        reqwest::Url::parse(&model.base_url)?;
    }
    let client = reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(5)).build()?;
    let catalog=if automatic{discovery::initial(config.models)?}else{catalog::Catalog{models:config.models,summary:Value::Null}};
    *c.catalog.write().unwrap()=Arc::new(catalog);
    let state=Arc::new(App { client, control:c.clone(), request_id: AtomicU64::new(1) });
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .route("/v1/models", get(list))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/embeddings", post(embeddings::openai_embeddings))
        .route("/api/models/load", post(load_model))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state.clone())
        .merge(anthropic::router(state.clone()))
        .merge(ollama::router(state.clone()))
        .merge(web_ui::routes());
    let app=bench::router(app,state,addr);
    let app=control::routes(app,c.clone(),addr,local);
    let guard = c.api_guard();
    Ok(app.layer(axum::middleware::from_fn_with_state(guard, api_guard::middleware)))
}
