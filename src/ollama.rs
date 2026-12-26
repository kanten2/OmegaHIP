//! Minimal Ollama-compatible HTTP API adapter for Open WebUI.
//! Exposes `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`,
//! `/api/generate`, `/api/embed`, and `/api/embeddings` directly on top of
//! OmegaHIP's router, model lifecycle, and embeddings engine.
use crate::{Shared, error, resolve_model};
use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{HeaderValue, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::HashSet;

const NDJSON: &str = "application/x-ndjson";

fn iso_now() -> String {
    // Simple RFC3339 UTC timestamp without external chrono crate.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (y, m, d, hh, mm, ss) = unix_to_utc(secs);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn unix_to_utc(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let ss = (secs % 60) as u32;
    let mm = ((secs / 60) % 60) as u32;
    let hh = ((secs / 3600) % 24) as u32;
    let z = (secs / 86400) as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d, hh, mm, ss)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeepAlive {
    Zero,
    Seconds(u64),
    Forever,
}

fn parse_duration_str(raw: &str) -> Option<KeepAlive> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() { return None; }
    if s.starts_with('-') { return Some(KeepAlive::Forever); }
    if let Ok(n) = s.parse::<f64>() {
        return Some(if n <= 0.0 { KeepAlive::Zero } else { KeepAlive::Seconds(n.round() as u64) });
    }
    let mut total = 0.0f64;
    let mut num = String::new();
    let mut unit = String::new();
    let flush = |num: &mut String, unit: &mut String, total: &mut f64| -> bool {
        if num.is_empty() { return true; }
        let Ok(v) = num.parse::<f64>() else { return false };
        let mult = match unit.as_str() {
            "ms" => 0.001,
            "" | "s" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            _ => return false,
        };
        *total += v * mult;
        num.clear();
        unit.clear();
        true
    };
    for ch in s.chars() {
        if ch.is_ascii_digit() || ch == '.' {
            if !unit.is_empty() && !flush(&mut num, &mut unit, &mut total) {
                return None;
            }
            num.push(ch);
        } else if ch.is_ascii_alphabetic() {
            unit.push(ch);
        } else {
            return None;
        }
    }
    if !flush(&mut num, &mut unit, &mut total) { return None; }
    if total <= 0.0 { Some(KeepAlive::Zero) } else { Some(KeepAlive::Seconds(total.ceil() as u64)) }
}

fn parse_keep_alive(v: Option<&Value>) -> Option<KeepAlive> {
    match v? {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i < 0 { Some(KeepAlive::Forever) }
                else if i == 0 { Some(KeepAlive::Zero) }
                else { Some(KeepAlive::Seconds(i as u64)) }
            } else if let Some(f) = n.as_f64() {
                if f < 0.0 { Some(KeepAlive::Forever) }
                else if f == 0.0 { Some(KeepAlive::Zero) }
                else { Some(KeepAlive::Seconds(f.ceil() as u64)) }
            } else { None }
        }
        Value::String(s) => parse_duration_str(s),
        _ => None,
    }
}

fn convert_openai_tool_calls(tc: &Value) -> Option<Value> {
    let arr = tc.as_array()?;
    if arr.is_empty() { return None; }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = &item["function"];
        let name = f["name"].as_str().unwrap_or("");
        let args = match &f["arguments"] {
            Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
            Value::Object(_) => f["arguments"].clone(),
            _ => json!({}),
        };
        out.push(json!({ "function": { "name": name, "arguments": args } }));
    }
    Some(Value::Array(out))
}

fn model_size_bytes(summary: &Value, idx: usize) -> u64 {
    summary["models"][idx]["fitness"]["weights_bytes"]
        .as_u64()
        .or_else(|| summary["models"][idx]["fitness"]["required_bytes"].as_u64())
        .unwrap_or(0)
}

fn model_arch(summary: &Value, idx: usize) -> &str {
    summary["models"][idx]["fitness"]["architecture"]
        .as_str()
        .unwrap_or("gguf")
}

fn stable_digest(id: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in id.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}{:016x}", h.rotate_left(31) ^ 0x9e3779b97f4a7c15)
}

async fn version() -> Response {
    Json(json!({ "version": format!("{}-omegahip", env!("CARGO_PKG_VERSION")) })).into_response()
}

async fn tags(State(app): State<Shared>) -> Response {
    let cat = app.control.catalog();
    let existing: HashSet<String> = cat.models.iter().map(|m| m.id.to_ascii_lowercase()).collect();
    let emit_fast = crate::fast_aliases_enabled();
    let now = iso_now();
    let mut models = Vec::with_capacity(cat.models.len() * 2);
    for (i, m) in cat.models.iter().enumerate() {
        let size = model_size_bytes(&cat.summary, i);
        let fam = model_arch(&cat.summary, i);
        let mk = |name: &str| {
            json!({
                "name": name,
                "model": name,
                "modified_at": now,
                "size": size,
                "digest": stable_digest(name),
                "details": {
                    "parent_model": "",
                    "format": "gguf",
                    "family": fam,
                    "families": [fam],
                    "parameter_size": "",
                    "quantization_level": ""
                }
            })
        };
        models.push(mk(&m.id));
        if emit_fast
            && m.automatic
            && crate::lifecycle::fast_prefill_env(&cat.summary, &m.id).is_some()
        {
            let alias_id = format!("{}-Fast", m.id);
            if !existing.contains(&alias_id.to_ascii_lowercase()) {
                models.push(mk(&alias_id));
            }
        }
    }
    Json(json!({ "models": models })).into_response()
}

async fn ps(State(app): State<Shared>) -> Response {
    let live = app.control.live.lock().unwrap().clone();
    if live.state != "ready" || live.model.is_empty() {
        return Json(json!({ "models": [] })).into_response();
    }
    let mut vram_bytes: u64 = 0;
    if let Some(base) = live.child.as_deref() {
        let url = format!("{}/api/status", base.trim_end_matches("/v1"));
        if let Ok(r) = app.client.get(url).timeout(std::time::Duration::from_secs(2)).send().await
            && let Ok(v) = r.json::<Value>().await
            && let Some(mib) = v["vram_mib"].as_f64()
        {
            vram_bytes = (mib * 1024.0 * 1024.0) as u64;
        }
    }
    let arch = live.boot["fitness"]["architecture"].as_str().unwrap_or("gguf");
    let ctx = live.boot["context"].as_u64().unwrap_or(4096);
    Json(json!({
        "models": [{
            "name": live.model,
            "model": live.model,
            "size": vram_bytes,
            "size_vram": vram_bytes,
            "digest": stable_digest(&live.model),
            "context_length": ctx,
            "details": {
                "format": "gguf",
                "family": arch,
                "families": [arch],
                "parameter_size": "",
                "quantization_level": ""
            },
            "expires_at": "2099-01-01T00:00:00Z"
        }]
    }))
    .into_response()
}

async fn show(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(id) = body["name"].as_str().or_else(|| body["model"].as_str()) else {
        return error(StatusCode::BAD_REQUEST, "model or name is required");
    };
    let cat = app.control.catalog();
    let Some((m, _, _)) = resolve_model(&cat, id) else {
        return error(StatusCode::NOT_FOUND, "Unknown model ID");
    };
    let idx = cat.models.iter().position(|x| x.id == m.id).unwrap_or(0);
    let fam = model_arch(&cat.summary, idx);
    let ctx = cat.summary["models"][idx]["fitness"]["context"].as_u64().unwrap_or(8192);
    let is_embed = m.capabilities.as_ref().is_some_and(|c| c.get("embedding") == Some(&Value::Bool(true)));
    let is_vision = m.capabilities.as_ref().is_some_and(|c| c.get("vision") == Some(&Value::Bool(true)));
    let mut caps = Vec::new();
    if is_embed {
        caps.push("embedding");
    } else {
        caps.push("completion");
        caps.push("tools");
        if is_vision {
            caps.push("vision");
        }
    }
    Json(json!({
        "modelfile": format!("FROM {}", m.id),
        "parameters": "",
        "template": "",
        "capabilities": caps,
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": fam,
            "families": [fam],
            "parameter_size": "",
            "quantization_level": ""
        },
        "model_info": {
            "general.architecture": fam,
            format!("{fam}.context_length"): ctx
        }
    }))
    .into_response()
}

// Ollama omits the OpenAI type field and may identify results by name only.
// Keep explicit IDs authoritative. Leave ambiguous/malformed histories for
// the common validator rather than attaching results to the wrong call.
fn normalize_ollama_history(messages: &mut [Value]) {
    let mut pending: Vec<(String, String)> = Vec::new();
    for (turn, m) in messages.iter_mut().enumerate() {
        if m["role"] == "assistant" {
            if let Some(calls) = m["tool_calls"].as_array_mut() {
                for (index, call) in calls.iter_mut().enumerate() {
                    if !call.is_object() { continue; }
                    if call.get("type").is_none() { call["type"] = json!("function"); }
                    if call["id"].is_null() {
                        call["id"] = json!(format!("ollama_{turn}_{index}"));
                    }
                    if let (Some(id), Some(name)) =
                        (call["id"].as_str(), call["function"]["name"].as_str())
                    {
                        pending.push((id.to_owned(), name.to_owned()));
                    }
                }
            }
        } else if m["role"] == "tool" {
            if m["tool_call_id"].is_null() {
                let name = m["tool_name"].as_str().or_else(|| m["name"].as_str());
                let mut matches = pending.iter().filter(|(_, n)| name.is_none_or(|s| s == n));
                if let Some((id, _)) = matches.next() && matches.next().is_none() {
                    m["tool_call_id"] = json!(id);
                }
            }
            pending.retain(|(id, _)| m["tool_call_id"] != id.as_str());
        }
    }
}

fn translate_ollama_messages(body: &Value, is_generate: bool) -> Vec<Value> {
    let mut out = Vec::new();
    if is_generate {
        if let Some(sys) = body["system"].as_str().filter(|s| !s.is_empty()) {
            out.push(json!({"role": "system", "content": sys}));
        }
        let prompt = body["prompt"].as_str().unwrap_or("");
        let images = body["images"].as_array();
        if let Some(imgs) = images.filter(|a| !a.is_empty()) {
            let mut parts = Vec::with_capacity(imgs.len() + 1);
            for img in imgs {
                if let Some(b64) = img.as_str() {
                    let url = if b64.starts_with("data:") {
                        b64.to_owned()
                    } else {
                        format!("data:image/png;base64,{b64}")
                    };
                    parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                }
            }
            if !prompt.is_empty() {
                parts.push(json!({"type": "text", "text": prompt}));
            }
            out.push(json!({"role": "user", "content": parts}));
        } else if !prompt.is_empty() {
            out.push(json!({"role": "user", "content": prompt}));
        }
        return out;
    }
    if let Some(msgs) = body["messages"].as_array() {
        for m in msgs {
            let role = m["role"].as_str().unwrap_or("user");
            let content = m["content"].as_str().unwrap_or("");
            if let Some(imgs) = m["images"].as_array().filter(|a| !a.is_empty()) {
                let mut parts = Vec::with_capacity(imgs.len() + 1);
                for img in imgs {
                    if let Some(b64) = img.as_str() {
                        let url = if b64.starts_with("data:") {
                            b64.to_owned()
                        } else {
                            format!("data:image/png;base64,{b64}")
                        };
                        parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                    }
                }
                if !content.is_empty() {
                    parts.push(json!({"type": "text", "text": content}));
                }
                let mut message = m.clone();
                message["role"] = json!(role);
                message["content"] = Value::Array(parts);
                message.as_object_mut().unwrap().remove("images");
                out.push(message);
            } else {
                out.push(m.clone());
            }
        }
    }
    normalize_ollama_history(&mut out);
    out
}

fn build_openai_from_ollama(body: &Value, upstream_model: &str, stream: bool, is_generate: bool) -> Value {
    let mut req = json!({
        "model": upstream_model,
        "messages": translate_ollama_messages(body, is_generate),
        "stream": stream,
    });
    if stream {
        req["stream_options"] = json!({"include_usage": true});
    }
    if let Some(opts) = body["options"].as_object() {
        if let Some(v) = opts.get("temperature") { req["temperature"] = v.clone(); }
        if let Some(v) = opts.get("top_p") { req["top_p"] = v.clone(); }
        if let Some(v) = opts.get("top_k") { req["top_k"] = v.clone(); }
        if let Some(v) = opts.get("min_p") { req["min_p"] = v.clone(); }
        if let Some(v) = opts.get("seed") { req["seed"] = v.clone(); }
        if let Some(v) = opts.get("stop") { req["stop"] = v.clone(); }
        if let Some(v) = opts.get("repeat_penalty") { req["repeat_penalty"] = v.clone(); }
        if let Some(v) = opts.get("presence_penalty") { req["presence_penalty"] = v.clone(); }
        if let Some(v) = opts.get("frequency_penalty") { req["frequency_penalty"] = v.clone(); }
        if let Some(n) = opts.get("num_predict").and_then(|x| x.as_i64())
            && n > 0
        {
            req["max_tokens"] = json!(n);
        }
    }
    if let Some(think) = body.get("think").and_then(|v| v.as_bool()) {
        req["chat_template_kwargs"] = json!({"enable_thinking": think});
    }
    if body["format"] == "json" {
        req["response_format"] = json!({"type": "json_object"});
    } else if body["format"].is_object() {
        req["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "ollama", "schema": body["format"]}});
    }
    if let Some(tools) = body.get("tools") {
        req["tools"] = tools.clone();
    }
    req
}

async fn handle_chat_or_generate(app: Shared, body: Value, is_generate: bool) -> Response {
    let keep_alive = parse_keep_alive(body.get("keep_alive"));
    let keep_alive_zero = keep_alive == Some(KeepAlive::Zero);
    if let Some(KeepAlive::Seconds(secs)) = keep_alive {
        app.control.set_idle_unload_secs(secs);
    } else if keep_alive == Some(KeepAlive::Forever) {
        app.control.set_idle_unload_secs(0);
    }
    let messages = translate_ollama_messages(&body, is_generate);
    let model_id = body["model"].as_str().unwrap_or("").to_owned();

    // Open WebUI one-click unload: keep_alive: 0 with empty prompt/messages.
    if keep_alive_zero && messages.is_empty() {
        match app.control.unload_now().await {
            Ok(()) => {
                let mut payload = json!({
                    "model": model_id,
                    "created_at": iso_now(),
                    "done": true,
                    "done_reason": "unload",
                });
                if is_generate {
                    payload["response"] = json!("");
                } else {
                    payload["message"] = json!({"role": "assistant", "content": ""});
                }
                return Json(payload).into_response();
            }
            Err("Unloading") => return error(StatusCode::CONFLICT, "Unloading"),
            Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "Unload failed"),
        }
    }

    if model_id.is_empty() {
        return error(StatusCode::BAD_REQUEST, "model is required");
    }
    let cat = app.control.catalog();
    let Some((model, alias_mode, via_alias)) = resolve_model(&cat, &model_id) else {
        return error(StatusCode::NOT_FOUND, "Unknown model ID");
    };
    if model.capabilities.as_ref().is_some_and(|c| c.get("embedding") == Some(&Value::Bool(true))) {
        return error(StatusCode::BAD_REQUEST, "Model is an embedding model; use /api/embed or /v1/embeddings");
    }

    let ctx_override = match crate::lifecycle::parse_context_override(body["options"].get("num_ctx")) {
        Ok(c) => c,
        Err(msg) => return error(StatusCode::BAD_REQUEST, msg),
    };

    // Empty prompt/messages without keep_alive=0 -> Ollama model preload (warmup).
    if messages.is_empty() {
        let _activity = app.control.begin_activity();
        match crate::acquire(&app, model, alias_mode, via_alias, ctx_override).await {
            Ok((_lease, ..)) => {
                let mut payload = json!({
                    "model": model_id,
                    "created_at": iso_now(),
                    "done": true,
                    "done_reason": "load",
                });
                if is_generate {
                    payload["response"] = json!("");
                } else {
                    payload["message"] = json!({"role": "assistant", "content": ""});
                }
                return Json(payload).into_response();
            }
            Err(resp) => return resp,
        }
    }

    let _activity = app.control.begin_activity();
    let stream = body["stream"].as_bool().unwrap_or(true);
    let oai_body = build_openai_from_ollama(&body, &model.upstream_model, stream, is_generate);
    let released = app.control.release.subscribe();
    let (lease, base, _request, _started) = match crate::acquire(&app, model, alias_mode, via_alias, ctx_override).await {
        Ok(ready) => ready,
        Err(response) => return response,
    };
    let cancel = app.control.generation();
    if app.control.blocked() || released.has_changed().unwrap_or(true) {
        return error(StatusCode::SERVICE_UNAVAILABLE, "Stopping");
    }

    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    let app_for_unload = app.clone();
    crate::control::cancellable(cancel, async move {
        let _activity = _activity;
        let upstream = match app.client.post(url).json(&oai_body).send().await {
            Ok(r) => r,
            Err(_) => return error(StatusCode::BAD_GATEWAY, "Cannot connect to the selected model server"),
        };
        let status = upstream.status();
        if !status.is_success() {
            let text = upstream.text().await.unwrap_or_default();
            return error(status, if text.is_empty() { "Upstream model error" } else { &text });
        }
        if stream {
            let public_id = model_id.clone();
            let mut events = upstream.bytes_stream().eventsource();
            let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, std::io::Error>>(16);
            tokio::spawn(async move {
                let _held = lease;
                let _act = _activity;
                let mut sent_done = false;
                let mut eval_count: u64 = 0;
                let mut eval_ns: u64 = 0;
                let mut prompt_count: u64 = 0;
                let mut prompt_ns: u64 = 0;
                let mut pending_tools: std::collections::BTreeMap<usize, (String, String)> = Default::default();
                while let Some(item) = events.next().await {
                    let Ok(msg) = item else { break };
                    if msg.data.trim() == "[DONE]" {
                        break;
                    }
                    let Ok(v) = serde_json::from_str::<Value>(&msg.data) else { continue };
                    if let Some(tm) = v.get("timings") {
                        if let Some(n) = tm["predicted_n"].as_u64() { eval_count = n; }
                        if let Some(ms) = tm["predicted_ms"].as_f64() { eval_ns = (ms * 1_000_000.0) as u64; }
                        if let Some(n) = tm["prompt_n"].as_u64() { prompt_count = n; }
                        if let Some(ms) = tm["prompt_ms"].as_f64() { prompt_ns = (ms * 1_000_000.0) as u64; }
                    }
                    if let Some(u) = v.get("usage") {
                        if eval_count == 0 { eval_count = u["completion_tokens"].as_u64().unwrap_or(0); }
                        if prompt_count == 0 { prompt_count = u["prompt_tokens"].as_u64().unwrap_or(0); }
                    }
                    let delta = &v["choices"][0]["delta"];
                    if let Some(tcs) = delta["tool_calls"].as_array() {
                        for tc in tcs {
                            let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                            let entry = pending_tools.entry(idx).or_default();
                            if let Some(n) = tc["function"]["name"].as_str() { entry.0.push_str(n); }
                            if let Some(a) = tc["function"]["arguments"].as_str() { entry.1.push_str(a); }
                        }
                    }
                    let content = delta["content"].as_str().unwrap_or("");
                    let thinking = delta["reasoning_content"]
                        .as_str()
                        .or_else(|| delta["reasoning"].as_str())
                        .unwrap_or("");
                    if !content.is_empty() || !thinking.is_empty() {
                        let line = if is_generate {
                            let mut obj = json!({
                                "model": public_id,
                                "created_at": iso_now(),
                                "response": content,
                                "done": false
                            });
                            if !thinking.is_empty() { obj["thinking"] = json!(thinking); }
                            obj
                        } else {
                            let mut msg_obj = json!({"role": "assistant", "content": content});
                            if !thinking.is_empty() { msg_obj["thinking"] = json!(thinking); }
                            json!({
                                "model": public_id,
                                "created_at": iso_now(),
                                "message": msg_obj,
                                "done": false
                            })
                        };
                        if tx.send(Ok(format!("{line}\n"))).await.is_err() {
                            return;
                        }
                    }
                    if v["choices"][0]["finish_reason"].is_string() {
                        if !is_generate && !pending_tools.is_empty() {
                            let tcs: Vec<Value> = pending_tools
                                .values()
                                .map(|(name, args)| {
                                    let parsed = serde_json::from_str::<Value>(args).unwrap_or_else(|_| json!({}));
                                    json!({"function": {"name": name, "arguments": parsed}})
                                })
                                .collect();
                            pending_tools.clear();
                            let tc_line = json!({
                                "model": public_id,
                                "created_at": iso_now(),
                                "message": {"role": "assistant", "content": "", "tool_calls": tcs},
                                "done": false
                            });
                            if tx.send(Ok(format!("{tc_line}\n"))).await.is_err() {
                                return;
                            }
                        }
                        sent_done = true;
                        let mut done_obj = json!({
                            "model": public_id,
                            "created_at": iso_now(),
                            "done": true,
                            "done_reason": v["choices"][0]["finish_reason"].as_str().unwrap_or("stop"),
                            "total_duration": prompt_ns.saturating_add(eval_ns),
                            "prompt_eval_count": prompt_count,
                            "prompt_eval_duration": prompt_ns,
                            "eval_count": eval_count,
                            "eval_duration": eval_ns
                        });
                        if is_generate {
                            done_obj["response"] = json!("");
                        } else {
                            done_obj["message"] = json!({"role": "assistant", "content": ""});
                        }
                        let _ = tx.send(Ok(format!("{done_obj}\n"))).await;
                    }
                }
                if !sent_done {
                    let mut done_obj = json!({
                        "model": public_id,
                        "created_at": iso_now(),
                        "done": true,
                        "done_reason": "stop",
                        "total_duration": prompt_ns.saturating_add(eval_ns),
                        "prompt_eval_count": prompt_count,
                        "prompt_eval_duration": prompt_ns,
                        "eval_count": eval_count,
                        "eval_duration": eval_ns
                    });
                    if is_generate {
                        done_obj["response"] = json!("");
                    } else {
                        done_obj["message"] = json!({"role": "assistant", "content": ""});
                    }
                    let _ = tx.send(Ok(format!("{done_obj}\n"))).await;
                }
                drop(_held);
                if keep_alive_zero {
                    let _ = app_for_unload.control.unload_now().await;
                }
            });
            let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            });
            let mut resp = Response::new(Body::from_stream(stream));
            resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(NDJSON));
            return resp;
        }

        let v = match upstream.json::<Value>().await {
            Ok(v) => v,
            Err(_) => return error(StatusCode::BAD_GATEWAY, "Invalid JSON from model server"),
        };
        drop(lease);
        if keep_alive_zero {
            let _ = app_for_unload.control.unload_now().await;
        }
        let msg = &v["choices"][0]["message"];
        let content = msg["content"].as_str().unwrap_or("");
        let thinking = msg["reasoning_content"].as_str().unwrap_or("");
        let tm = &v["timings"];
        let eval_count = tm["predicted_n"].as_u64().or_else(|| v["usage"]["completion_tokens"].as_u64()).unwrap_or(0);
        let eval_ns = (tm["predicted_ms"].as_f64().unwrap_or(0.0) * 1_000_000.0) as u64;
        let prompt_count = tm["prompt_n"].as_u64().or_else(|| v["usage"]["prompt_tokens"].as_u64()).unwrap_or(0);
        let prompt_ns = (tm["prompt_ms"].as_f64().unwrap_or(0.0) * 1_000_000.0) as u64;
        let mut out = json!({
            "model": model_id,
            "created_at": iso_now(),
            "done": true,
            "done_reason": v["choices"][0]["finish_reason"].as_str().unwrap_or("stop"),
            "total_duration": prompt_ns.saturating_add(eval_ns),
            "prompt_eval_count": prompt_count,
            "prompt_eval_duration": prompt_ns,
            "eval_count": eval_count,
            "eval_duration": eval_ns
        });
        if is_generate {
            out["response"] = json!(content);
            if !thinking.is_empty() { out["thinking"] = json!(thinking); }
        } else {
            let mut m = json!({"role": "assistant", "content": content});
            if !thinking.is_empty() { m["thinking"] = json!(thinking); }
            if let Some(tcs) = convert_openai_tool_calls(&msg["tool_calls"]) {
                m["tool_calls"] = tcs;
            }
            out["message"] = m;
        }
        Json(out).into_response()
    })
    .await
}

async fn ollama_chat(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    handle_chat_or_generate(app, body, false).await
}

async fn ollama_generate(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    handle_chat_or_generate(app, body, true).await
}

pub fn router(state: Shared) -> Router {
    Router::new()
        .route("/api/version", get(version))
        .route("/api/tags", get(tags))
        .route("/api/ps", get(ps))
        .route("/api/show", post(show))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .route("/api/embed", post(crate::embeddings::ollama_embed))
        .route("/api/embeddings", post(crate::embeddings::ollama_embeddings_legacy))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_webui_continuation_and_native_ollama_history() {
        let body = json!({"messages":[
            {"role":"assistant","content":"","tool_calls":[
                {"index":0,"id":"abc","function":{"name":"status","arguments":{}}},
                {"function":{"name":"list","arguments":{"n":2}}}]},
            {"role":"tool","tool_name":"list","content":"一覧"},
            {"role":"tool","tool_call_id":"abc","content":"OK"}
        ]});
        for stream in [true,false] {
            let req = build_openai_from_ollama(&body,"m",stream,false);
            let m = &req["messages"];
            let calls = &m[0]["tool_calls"];
            assert_eq!(calls[0]["type"], "function");
            assert_eq!(calls[0]["id"], "abc");
            assert_eq!(calls[1]["function"]["arguments"]["n"], 2);
            assert_eq!(m[1]["tool_call_id"], "ollama_0_1");
            assert_eq!(m[2]["tool_call_id"], "abc");
        }
    }

    #[test]
    fn ambiguous_or_invalid_calls_are_not_silently_repaired() {
        let mut m = vec![json!({"role":"assistant","tool_calls":[null,
            {"id":"a","type":"invalid","function":{"name":"x"}},
            {"id":"b","function":{"name":"x"}}]}),
            json!({"role":"tool","tool_name":"x"}),
            json!({"role":"tool","tool_call_id":"wrong"})];
        normalize_ollama_history(&mut m);
        assert_eq!(m[0]["tool_calls"][1]["type"], "invalid");
        assert!(m[1]["tool_call_id"].is_null());
        assert_eq!(m[2]["tool_call_id"], "wrong");
    }
    use axum::http::Method;

    #[tokio::test]
    async fn ollama_api_cors_bearer_and_unload_end_to_end() {
        // Mock upstream OpenAI chat server
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(|Json(_body): Json<Value>| async move {
                Json(json!({
                    "id": "mock-1",
                    "object": "chat.completion",
                    "model": "mock-m",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "42"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                    "timings": {"prompt_n": 5, "prompt_ms": 10.0, "predicted_n": 1, "predicted_ms": 5.0}
                }))
            }),
        );
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_task = tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

        let cfg = crate::Config {
            listen: "127.0.0.1:0".parse().unwrap(),
            models: vec![crate::Model {
                automatic: false,
                id: "demo-chat".into(),
                base_url: format!("http://{mock_addr}/v1"),
                upstream_model: "mock-m".into(),
                management: None,
                capabilities: serde_json::json!({"vision": true}).as_object().cloned(),
            }],
        };
        let c = std::sync::Arc::new(crate::control::Control::default());
        c.set_api_guard(std::sync::Arc::new(crate::api_guard::ApiGuard::from_opts(
            Some("test-token".into()),
            Some("http://192.168.1.9:3000".into()),
        )));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = crate::build_router(cfg, c.clone(), addr).unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. CORS preflight OPTIONS -> 204 + headers
        let opt = client
            .request(Method::OPTIONS, format!("{base}/api/tags"))
            .header("Origin", "http://192.168.1.9:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(opt.status(), 204);
        assert_eq!(
            opt.headers().get("access-control-allow-origin").and_then(|v| v.to_str().ok()),
            Some("http://192.168.1.9:3000")
        );

        // 2. Missing Bearer key -> 401
        let unauth = client.get(format!("{base}/api/tags")).send().await.unwrap();
        assert_eq!(unauth.status(), 401);

        // 3. Valid Bearer key -> /api/version, /api/tags, /api/ps, /api/show
        let ver: Value = client
            .get(format!("{base}/api/version"))
            .bearer_auth("test-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(ver["version"].as_str().unwrap().contains("omegahip"));

        let tags: Value = client
            .get(format!("{base}/api/tags"))
            .bearer_auth("test-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(tags["models"][0]["name"], "demo-chat");

        let show: Value = client
            .post(format!("{base}/api/show"))
            .bearer_auth("test-token")
            .json(&json!({"name": "demo-chat"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(show["capabilities"].as_array().unwrap().iter().any(|v| v == "vision"));

        // 4. /api/chat non-streaming -> translates & returns Ollama response
        let chat: Value = client
            .post(format!("{base}/api/chat"))
            .bearer_auth("test-token")
            .json(&json!({
                "model": "demo-chat",
                "messages": [{"role": "user", "content": "6*7?"}],
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(chat["done"], true);
        assert_eq!(chat["message"]["content"], "42");
        assert_eq!(chat["eval_count"], 1);

        // 5. /api/chat :latest suffix + keep_alive: "5m" warmup preload + tool_calls object conversion
        assert_eq!(parse_keep_alive(Some(&json!("5m"))), Some(KeepAlive::Seconds(300)));
        assert_eq!(parse_keep_alive(Some(&json!("2m30s"))), Some(KeepAlive::Seconds(150)));
        assert_eq!(parse_keep_alive(Some(&json!(-1))), Some(KeepAlive::Forever));
        let converted = convert_openai_tool_calls(&json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
        }])).unwrap();
        assert_eq!(converted[0]["function"]["name"], "get_weather");
        assert_eq!(converted[0]["function"]["arguments"]["city"], "Tokyo");

        let warm: Value = client
            .post(format!("{base}/api/chat"))
            .bearer_auth("test-token")
            .json(&json!({"model": "demo-chat:latest", "keep_alive": "5m"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(warm["done_reason"], "load");
        assert_eq!(c.idle_unload_secs.load(std::sync::atomic::Ordering::Acquire), 300);

        // 6. /api/chat keep_alive: 0 unload
        let unl: Value = client
            .post(format!("{base}/api/chat"))
            .bearer_auth("test-token")
            .json(&json!({"model": "demo-chat:latest", "keep_alive": 0}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(unl["done_reason"], "unload");

        srv.abort();
        mock_task.abort();
    }
}
