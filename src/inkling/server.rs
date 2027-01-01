#[path = "tool_calls.rs"]
mod calls;
use crate::startup::{self,timed};
use super::{
    Engine, PromptCachePool, Result,
    tokenizer::{Message, Vocabulary},
};
use crate::{
    autoconfig::{RuntimeProfile, ServeOptions, apply_inkling2_env_defaults, autoconfig_enabled},
    gguf::Model as GgufModel,
    hip_core::{probe_device, resolve_runtime_bin},
};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use futures_util::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::sync::{mpsc, oneshot};

const DEFAULT_INKLING_MODEL_ID: &str = "inkling-rust-ud-q4km";
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct ServerState {
    dense: bool,
    queue: mpsc::Sender<Job>,
    model_id: Arc<str>,
}

#[derive(Deserialize)]
struct Request {
    #[serde(skip)]
    benchmark: bool,
    model: String,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    stream: bool,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<usize>,
    min_p: Option<f64>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
    repeat_penalty: Option<f64>,
    seed: Option<i64>,
    n: Option<usize>,
    stop: Option<Value>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Clone, Debug)]
pub(super) enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { name: String, schema: Value },
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

struct Job {
    req_seq: u64,
    plan: calls::Plan,
    tool_choice: ToolChoice,
    response_format: ResponseFormat,
    request: Request,
    ready: oneshot::Sender<std::result::Result<usize, String>>,
    parts: mpsc::Sender<Part>,
    stops: Vec<String>,
}

fn ordinary(request:&Request)->Result<Vec<Message>> {
    Ok(request.messages.iter().map(|v| Message::deserialize(v)).collect::<std::result::Result<_,_>>()?)
}

enum Part {
    Text(String),
    Reasoning(String),
    Call(usize, Value),
    Arguments(usize, Value),
    Finished { reason: &'static str, count: usize, timings: GenerationTimings },
    Usage { count: usize, timings: GenerationTimings },
    Done,
    Error(String),
}

fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":message,"code":status.as_u16()}})),
    )
        .into_response()
}

fn usage(prompt: usize, generated: usize) -> Value {
    json!({"prompt_tokens":prompt,"completion_tokens":generated,"total_tokens":prompt+generated})
}

#[derive(Clone, Copy, Default)]
pub(super) struct GenerationTimings {
    pub(super) cache_n: usize,
    pub(super) prompt: Duration,
    pub(super) predicted: Duration,
    pub(super) first_in_prompt: bool,
}

impl GenerationTimings {
    fn to_json(self, input: usize, generated: usize) -> Value {
        let mut result = json!({"cache_n": self.cache_n});
        for (phase, count, elapsed) in [
            ("prompt", input - self.cache_n, self.prompt),
            ("predicted", generated.saturating_sub(usize::from(self.first_in_prompt)), self.predicted),
        ] {
            let seconds = elapsed.as_secs_f64();
            let ms = seconds * 1000.0;
            result[format!("{phase}_n")] = json!(count);
            result[format!("{phase}_ms")] = json!(ms);
            if count > 0 && seconds > 0.0 {
                result[format!("{phase}_per_token_ms")] = json!(ms / count as f64);
                result[format!("{phase}_per_second")] = json!(count as f64 / seconds);
            }
        }
        result
    }
}

async fn models(State(state): State<ServerState>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":state.model_id.as_ref(),"object":"model","created":0,"owned_by":"local",
             "info":{"meta":{"capabilities":{"builtin_tools":false,"usage":true}}}}]}),
    )
}

async fn chat(State(state): State<ServerState>, Json(mut request): Json<Request>) -> Response {
    if request.model != state.model_id.as_ref() {
        return error(StatusCode::NOT_FOUND, "Unknown model ID");
    }
    let queue = &state.queue;
    let model_id = state.model_id.clone();
    if request.temperature.is_some_and(|v| !(0.0..=2.0).contains(&v))
        || request.top_p.is_some_and(|v| !(0.0..=1.0).contains(&v))
        || request.min_p.is_some_and(|v| !(0.0..=1.0).contains(&v))
        || request.presence_penalty.is_some_and(|v| !(-2.0..=2.0).contains(&v))
        || request.frequency_penalty.is_some_and(|v| !(-2.0..=2.0).contains(&v))
        || request.repeat_penalty.is_some_and(|v| !(v > 0.0 && v <= 10.0))
        || request.n.is_some_and(|v| v != 1)
    {
        return error(
            StatusCode::BAD_REQUEST,
            "Invalid sampling parameter range (expected temperature in [0,2], top_p/min_p in [0,1], presence/frequency_penalty in [-2,2], repeat_penalty in (0,10], n=1)",
        );
    }
    if request.max_tokens == Some(0) {
        return error(StatusCode::BAD_REQUEST, "max_tokens must be positive");
    }
    let tool_choice = match request.tool_choice.as_ref() {
        None => ToolChoice::Auto,
        Some(Value::String(s)) if s == "auto" => ToolChoice::Auto,
        Some(Value::String(s)) if s == "none" => ToolChoice::None,
        Some(Value::String(s)) if s == "required" => ToolChoice::Required,
        Some(Value::Object(obj))
            if obj.get("type").and_then(Value::as_str) == Some("function") =>
        {
            match obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                Some(name) => ToolChoice::Named(name.to_owned()),
                None => {
                    return error(
                        StatusCode::BAD_REQUEST,
                        "Named tool_choice requires function.name",
                    );
                }
            }
        }
        Some(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "tool_choice must be auto, none, required, or {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
            );
        }
    };
    let response_format = match request.response_format.as_ref() {
        None => ResponseFormat::Text,
        Some(Value::Object(obj)) => match obj.get("type").and_then(Value::as_str) {
            Some("text") => ResponseFormat::Text,
            Some("json_object") => ResponseFormat::JsonObject,
            Some("json_schema") => {
                let Some(js) = obj.get("json_schema").and_then(Value::as_object) else {
                    return error(
                        StatusCode::BAD_REQUEST,
                        "response_format json_schema requires a json_schema object",
                    );
                };
                let name = js
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("response")
                    .to_owned();
                let Some(schema) = js.get("schema").filter(|s| s.is_object()).cloned() else {
                    return error(
                        StatusCode::BAD_REQUEST,
                        "response_format json_schema requires a schema object",
                    );
                };
                ResponseFormat::JsonSchema { name, schema }
            }
            _ => {
                return error(
                    StatusCode::BAD_REQUEST,
                    "Unsupported response_format type; expected text, json_object, or json_schema",
                );
            }
        },
        Some(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "response_format must be an object with a type field",
            );
        }
    };
    let tools = if tool_choice == ToolChoice::None {
        Vec::new()
    } else {
        request.tools.take().unwrap_or_default()
    };
    let plan = match calls::Plan::new(tools, request.parallel_tool_calls.unwrap_or(true), &request.messages) {
        Ok(plan) => plan,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    match &tool_choice {
        ToolChoice::Required if plan.tools.is_empty() => {
            return error(
                StatusCode::BAD_REQUEST,
                "tool_choice 'required' requires at least one tool",
            );
        }
        ToolChoice::Named(name)
            if !plan
                .tools
                .iter()
                .any(|t| t["function"]["name"].as_str() == Some(name.as_str())) =>
        {
            return error(
                StatusCode::BAD_REQUEST,
                "Named tool_choice does not match any declared tool",
            );
        }
        _ => {}
    }
    let stops: Vec<String> = match &request.stop {
        None => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) if items.iter().all(Value::is_string) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "stop must be a string or an array of strings",
            );
        }
    }
    .into_iter()
    .filter(|s| !s.is_empty())
    .collect();
    let streaming = request.stream;
    let usage_chunk = request.stream_options.as_ref().is_some_and(|v| v.include_usage);
    let req_seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let id = format!("chatcmpl-inkling-{req_seq}");
    let begin=std::time::Instant::now();
    let benchmark=request.benchmark;
    let mut ttft=None;
    let (ready, prepared) = oneshot::channel();
    let (parts, mut receiver) = mpsc::channel(8);
    if queue
        .try_send(Job {
            req_seq,
            plan,
            tool_choice,
            response_format,
            request,
            ready,
            parts,
            stops,
        })
        .is_err()
    {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Inference queue is full or unavailable",
        );
    }
    let prompt_count = match prepared.await {
        Ok(Ok(count)) => count,
        Ok(Err(message)) => return error(StatusCode::BAD_REQUEST, &message),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "Inference worker stopped"),
    };

    if streaming {
        let start = chunk(
            &id,
            &model_id,
            json!([{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]),
        );
        let events =
            stream::once(
                async move { Ok::<_, Infallible>(Event::default().data(start.to_string())) },
            )
            .chain(
                stream::unfold(receiver, |mut rx| async {
                    rx.recv().await.map(|part| (part, rx))
                })
                .map(move |part| {
                    if matches!(&part,Part::Text(s)|Part::Reasoning(s) if !s.is_empty()) && ttft.is_none(){ttft=Some(begin.elapsed().as_secs_f64()*1000.)}
                    if let Part::Finished{count,timings,..}=&part{
                        if !benchmark{crate::status::save(timings.to_json(prompt_count,*count),ttft,prompt_count+count)}
                    }
                    let data = match part {
                        Part::Reasoning(s) => chunk(&id,&model_id,json!([{"index":0,"delta":{"reasoning_content":s},"finish_reason":null}])),
                        Part::Call(index,mut call) => {
                            call["index"]=json!(index);
                            chunk(&id,&model_id,json!([{"index":0,"delta":{"tool_calls":[call]},"finish_reason":null}]))
                        }
                        Part::Arguments(index,args) => chunk(&id,&model_id,json!([{"index":0,"delta":{"tool_calls":[{"index":index,"function":{"arguments":args}}]},"finish_reason":null}])),
                        Part::Text(text) => chunk(
                            &id,
                            &model_id,
                            json!([{"index":0,"delta":{"content":text},"finish_reason":null}]),
                        ),
                        Part::Finished { reason, count, timings } => {
                            let mut data = chunk(
                                &id,
                                &model_id,
                                json!([{"index":0,"delta":{},"finish_reason":reason}]),
                            );
                            if !usage_chunk {
                                data["timings"] = timings.to_json(prompt_count, count);
                            }
                            data
                        }
                        Part::Usage { count, timings } => {
                            let mut data = chunk(&id, &model_id, json!([]));
                            data["usage"] = usage(prompt_count, count);
                            data["timings"] = timings.to_json(prompt_count, count);
                            data
                        }
                        Part::Done => return Ok(Event::default().data("[DONE]")),
                        Part::Error(message) => json!({"error":{"message":message,"code":500}}),
                    };
                    Ok(Event::default().data(data.to_string()))
                }),
            );
        // An idle HTTP/1 SSE response may not notice RST until the next write.
        // Keep comments out of the token stream and poll closure between batches
        // across all models so client disconnects abort long prefills within <= 200 ms.
        let heartbeat = axum::response::sse::KeepAlive::new().interval(Duration::from_millis(
            if state.dense { 150 } else { 200 },
        ));
        return Sse::new(events)
            .keep_alive(heartbeat)
            .into_response();
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut functions = Vec::new();
    while let Some(part) = receiver.recv().await {
        match part {
            Part::Reasoning(s) => {
                ttft.get_or_insert_with(||begin.elapsed().as_secs_f64()*1000.);
                reasoning.push_str(&s)
            }
            Part::Call(_,call) => functions.push(call),
            Part::Text(text) => {
                if !text.is_empty() && ttft.is_none(){ttft=Some(begin.elapsed().as_secs_f64()*1000.)}
                content.push_str(&text)
            },
            Part::Finished { reason, count, timings } => {
                if !benchmark{crate::status::save(timings.to_json(prompt_count,count),ttft,prompt_count+count)}
                let mut message=json!({"role":"assistant","content":content});
                if !functions.is_empty() {
                    if content.trim().is_empty(){message["content"]=Value::Null}
                    message["tool_calls"]=Value::Array(functions);
                }
                if !reasoning.is_empty(){message["reasoning_content"]=Value::String(reasoning)}
                return Json(json!({
                    "id":id,"object":"chat.completion","created":0,"model":model_id.as_ref(),
                    "choices":[{"index":0,"message":message,"finish_reason":reason}],
                    "usage":usage(prompt_count,count),"timings":timings.to_json(prompt_count,count)
                }))
                .into_response();
            }
            Part::Error(message) => return error(StatusCode::INTERNAL_SERVER_ERROR, &message),
            _ => {}
        }
    }
    error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "Inference ended before the completion",
    )
}

fn chunk(id: &str, model_id: &str, choices: Value) -> Value {
    json!({"id":id,"object":"chat.completion.chunk","created":0,"model":model_id,"choices":choices})
}

// Keep incomplete UTF-8 sequences for the next token. Replace invalid complete sequences.
fn take_text(pending: &mut Vec<u8>, finished: bool) -> String {
    let mut end = 0;
    while end < pending.len() {
        match std::str::from_utf8(&pending[end..]) {
            Ok(_) => {
                end = pending.len();
                break;
            }
            Err(e) => {
                end += e.valid_up_to();
                match e.error_len() {
                    Some(len) => end += len,
                    None if finished => {
                        end = pending.len();
                        break;
                    }
                    None => break,
                }
            }
        }
    }
    let text = String::from_utf8_lossy(&pending[..end]).into_owned();
    pending.drain(..end);
    text
}

// Emit only text that cannot become part of a stop string on the next token.
fn filter_stop(buffer: &mut String, stops: &[String], text: String, finished: bool) -> (String, bool) {
    if stops.is_empty() {
        return (text, false);
    }
    buffer.push_str(&text);
    if let Some(pos) = stops.iter().filter_map(|stop| buffer.find(stop)).min() {
        buffer.truncate(pos);
        return (std::mem::take(buffer), true);
    }
    let keep = if finished {
        0
    } else {
        stops
            .iter()
            .flat_map(|s| s.char_indices().skip(1).map(move |(i, _)| &s[..i]))
            .filter(|prefix| buffer.ends_with(prefix))
            .map(str::len)
            .max()
            .unwrap_or(0)
    };
    let safe = buffer.len() - keep;
    (buffer.drain(..safe).collect(), false)
}

#[cfg(test)]
mod tests {
    use super::{filter_stop, take_text};

    #[test]
    fn stop_spans_thinking_echo_and_split_japanese() {
        let mut pending = Vec::new();
        let mut held = String::new();
        let stops = vec!["<think>富士".to_owned()];
        assert_eq!(filter_stop(&mut held, &stops, "<think>".into(), false), (String::new(), false));
        for (i, &b) in "富士".as_bytes().iter().enumerate() {
            pending.push(b);
            let text = take_text(&mut pending, false);
            assert_eq!(filter_stop(&mut held, &stops, text, false), (String::new(), i==5));
        }
    }

    #[tokio::test]
    async fn serves_embedded_chat_and_existing_endpoints() {
        use super::*;
        let (tx, _rx) = mpsc::channel::<Job>(1);
        let app = routes(ServerState { dense: false, queue: tx, model_id: Arc::from("test") });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for (path, mime) in [("/", "text/html"), ("/assets/chat.css", "text/css"),
                             ("/assets/i18n.js", "text/javascript"),
                             ("/assets/chat.js", "text/javascript")] {
            let response = client.get(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["content-type"], format!("{mime}; charset=utf-8"));
            assert!(response.headers()["content-security-policy"].to_str().unwrap().contains("connect-src 'self'"));
            let source = response.text().await.unwrap();
            // Only explicit anchor navigation to the guide repository is external.
            let local=source.replace(r#"link.href="https://huggingface.co/"+repo;"#,"");
            assert!(!local.contains("https://") && !source.contains("http://"));
            assert!(!source.contains("innerHTML") && !source.contains("insertAdjacentHTML"));
            if path == "/" {
                assert!(source.contains("/assets/chat.js") && source.contains("/assets/chat.css"));
            }
        }
        let health: Value = client.get(format!("{base}/health")).send().await.unwrap().json().await.unwrap();
        assert_eq!(health, json!({"status":"ok"}));
        let list: Value = client.get(format!("{base}/v1/models")).send().await.unwrap().json().await.unwrap();
        assert_eq!(list["data"][0]["id"], "test");
        server.abort();
    }

    #[tokio::test]
    async fn returns_timings_in_json_and_requested_usage_chunk() {
        use super::*;
        for (stream, include_usage) in [(false, false), (true, true), (true, false)] {
            let (tx, mut rx) = mpsc::channel::<Job>(1);
            let request = json!({
                "model": DEFAULT_INKLING_MODEL_ID, "messages": [], "stream": stream,
                "stream_options": {"include_usage": include_usage}
            });
            tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                let timings = GenerationTimings {
                    first_in_prompt: false,
                    cache_n: 8,
                    prompt: Duration::from_millis(10),
                    predicted: Duration::from_millis(100),
                };
                job.ready.send(Ok(10)).unwrap();
                job.parts.send(Part::Text("応答".into())).await.unwrap();
                job.parts
                    .send(Part::Finished {
                        reason: "length",
                        count: 4,
                        timings,
                    })
                    .await
                    .unwrap();
                if stream {
                    if include_usage {
                        job.parts.send(Part::Usage { count: 4, timings }).await.unwrap();
                    }
                    job.parts.send(Part::Done).await.unwrap();
                }
            });
            let state = ServerState {
                dense: false,
                queue: tx,
                model_id: Arc::from(DEFAULT_INKLING_MODEL_ID),
            };
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, routes(state)).await.unwrap() });
            let response = reqwest::Client::builder().no_proxy().build().unwrap()
                .post(url).json(&request).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = response.bytes().await.unwrap();
            server.abort();
            let frame: Value = if stream {
                let lines = std::str::from_utf8(&body).unwrap();
                assert!(lines.contains("応答"));
                let mut events = lines.lines().filter_map(|line| line.strip_prefix("data: "));
                assert_eq!(events.next_back(), Some("[DONE]"));
                let final_frame: Value = serde_json::from_str(events.last().unwrap()).unwrap();
                if !include_usage {
                    assert!(final_frame.get("usage").is_none());
                    assert_eq!(final_frame["choices"][0]["finish_reason"], "length");
                } else {
                    assert_eq!(final_frame["choices"], json!([]));
                }
                final_frame
            } else {
                let data: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(data["choices"][0]["message"]["content"], "応答");
                data
            };
            if !stream || include_usage {
                assert_eq!(frame["usage"], json!({"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}));
            }
            assert_eq!(
                frame["timings"],
                json!({"cache_n":8, "prompt_n":2, "prompt_ms":10.0,
                "prompt_per_second":200.0, "prompt_per_token_ms":5.0, "predicted_n":4,
                "predicted_ms":100.0, "predicted_per_second":40.0, "predicted_per_token_ms":25.0})
            );
        }
    }

    #[test]
    fn holds_partial_stops_and_releases_unmatched_text() {
        let stops = ["東京駅".to_owned(), "東京都".to_owned()];
        let mut buffer = String::new();
        for (text, finished, want, matched) in [
            ("行先は東", false, "行先は", false),
            ("北か東京", false, "東北か", false),
            ("駅です", false, "", true),
            ("東京", true, "東京", false),
        ] {
            assert_eq!(
                super::filter_stop(&mut buffer, &stops, text.to_owned(), finished),
                (want.to_owned(), matched)
            );
        }
    }

    #[test]
    fn emits_only_complete_utf8_until_generation_ends() {
        let mut pending = vec![b'A', 0xe7, 0x8c];
        assert_eq!(take_text(&mut pending, false), "A");
        pending.extend_from_slice(&[0xab, 0xff, 0xe7]);
        assert_eq!(take_text(&mut pending, false), "猫\u{FFFD}");
        assert_eq!(take_text(&mut pending, true), "\u{FFFD}");
        assert!(pending.is_empty());
    }

    #[test]
    fn parse_atem_resolves_tool_name_from_tool_call_id_and_empty_args() {
        use super::*;
        let raw = vec![
            json!({"role": "developer", "content": "Follow instructions."}),
            json!({"role": "user", "content": "Check status"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_mg_9_0",
                    "type": "function",
                    "function": {"name": "get_omegahip_status", "arguments": ""}
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_mg_9_0",
                "content": "{\"gpu\":\"RX 7900 XTX\"}"
            }),
        ];
        let (msgs, imgs) = parse_atem_messages(&raw).unwrap();
        assert!(imgs.is_empty());
        assert_eq!(msgs[2].tool_calls[0].arguments, json!({}));
        // `name` omitted on wire, resolved automatically from `call_mg_9_0`!
        assert_eq!(msgs[3].name.as_deref(), Some("get_omegahip_status"));
        let prompt = crate::muse_glimmer::atem::render_prompt(
            &msgs,
            &crate::muse_glimmer::atem::RenderOptions::default(),
        );
        assert!(prompt.contains("<tool_output name=\"get_omegahip_status\">"));
    }

    #[tokio::test]
    async fn sse_client_disconnect_closes_job_parts_promptly() {
        use super::*;
        let (tx, mut rx) = mpsc::channel::<Job>(1);
        let state = ServerState {
            dense: false,
            queue: tx,
            model_id: Arc::from("qwen4"),
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, routes(state)).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let req_fut = tokio::spawn(async move {
            let resp = client
                .post(url)
                .json(&json!({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"stream":true}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            // Drop response stream immediately to simulate client disconnect during long prefill!
            drop(resp);
        });
        let job = rx.recv().await.unwrap();
        job.ready.send(Ok(16)).unwrap();
        req_fut.await.unwrap();
        // With 200 ms SSE keep-alive, `job.parts.is_closed()` must trigger well under 1.5 s (previously 15 s!).
        let t0 = std::time::Instant::now();
        while !job.parts.is_closed() && t0.elapsed() < Duration::from_secs(2) {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            job.parts.is_closed(),
            "SSE client disconnect was not detected promptly (elapsed={:?})",
            t0.elapsed()
        );
        server.abort();
    }
}

fn generation_limit(context: usize, prompt: usize, requested: Option<usize>, strict: bool) -> std::result::Result<usize, String> {
    if prompt >= context {
        return Err(format!("chat prompt ({prompt} tokens) exceeds the {context}-token context"));
    }
    let room = context - prompt;
    if strict && requested.is_some_and(|n| n > room) {
        return Err(format!("chat prompt and max_tokens exceed the {context}-token context ({room} tokens available)"));
    }
    Ok(requested.unwrap_or(room).min(room))
}

#[test]
fn generation_uses_remaining_context() {
    for (ctx, strict) in [(4096, false), (2048, false), (4096, true)] {
        assert_eq!(generation_limit(ctx, 30, None, strict), Ok(ctx - 30));
        assert_eq!(generation_limit(ctx, ctx - 1, None, strict), Ok(1));
        assert!(generation_limit(ctx, ctx, None, strict).is_err());
        assert_eq!(generation_limit(ctx, 30, Some(16), strict), Ok(16));
        assert_eq!(generation_limit(ctx, ctx - 1, Some(512), strict).is_err(), strict);
    }
}

fn infer(
    engine: &mut Engine,
    cache: &mut PromptCachePool,
    vocab: &Vocabulary,
    end_tokens: &[usize],
    piece_table: &mut Option<Arc<super::json_constraint::PieceTable>>,
    job: Job,
) -> Result<()> {
    let tool_mode = job.plan.history || !job.plan.tools.is_empty();
    let encode_inkling_images = |image_urls: &[String]| -> std::result::Result<(Vec<crate::vision::qwen3vl::EncodedImage>, Vec<(u64, u64)>, usize), String> {
        let Some(vision) = engine.vision.as_ref() else {
            return Err("Image input requires a paired mmproj GGUF placed beside the Inkling 2 Mini model".into());
        };
        let mut encoded_images = Vec::with_capacity(image_urls.len());
        let mut img_hashes = Vec::with_capacity(image_urls.len());
        for url in image_urls {
            let raw = crate::vision::image::decode_data_url(url).map_err(|e| e.to_string())?;
            img_hashes.push(crate::vision::cache::hash_bytes("inkling2v:2304", &raw));
            let enc = crate::vision::cache::get_or_encode("inkling2v:2304", &raw, || {
                let rgb = crate::vision::image::decode_image_bytes(&raw)?;
                vision.encode_with_runtime(&engine.runtime_bin, &rgb)
            })
            .map_err(|e| e.to_string())?;
            encoded_images.push(enc);
        }
        Ok((encoded_images, img_hashes, vision.projection_dim))
    };
    let build_embeds_and_key = |encoded_images: &[crate::vision::qwen3vl::EncodedImage],
                                img_hashes: &[(u64, u64)],
                                counts: &[usize],
                                proj_dim: usize,
                                inject: Vec<(usize, usize, usize)>| {
        let mut map = std::collections::HashMap::with_capacity(inject.len());
        let mut first_pos = vec![usize::MAX; encoded_images.len()];
        for (pos, img_i, tok_i) in inject {
            if first_pos[img_i] == usize::MAX {
                first_pos[img_i] = pos;
            }
            let off = tok_i * proj_dim;
            map.insert(pos, encoded_images[img_i].embeds[off..off + proj_dim].to_vec());
        }
        let entries: Vec<(usize, usize, (u64, u64))> = (0..encoded_images.len())
            .map(|i| (first_pos[i], counts[i], img_hashes[i]))
            .collect();
        let mmk = crate::vision::cache::mm_key(&entries);
        (map, mmk)
    };
    let (mut prompt, image_embeds_map, mm_key) = if tool_mode {
        let image_urls = match Vocabulary::extract_wire_image_urls(&job.request.messages) {
            Ok(urls) => urls,
            Err(e) => {
                let _ = job.ready.send(Err(e.to_string()));
                return Ok(());
            }
        };
        if image_urls.is_empty() {
            match vocab.chat_prompt_inkling_tools(&job.request.messages, &job.plan.tools, &[]) {
                Ok((prompt, _)) => (prompt, None, 0u64),
                Err(e) => {
                    let _ = job.ready.send(Err(e.to_string()));
                    return Ok(());
                }
            }
        } else {
            let (encoded_images, img_hashes, proj_dim) = match encode_inkling_images(&image_urls) {
                Ok(v) => v,
                Err(msg) => {
                    let _ = job.ready.send(Err(msg));
                    return Ok(());
                }
            };
            let counts: Vec<usize> = encoded_images.iter().map(|i| i.grid_h * i.grid_w).collect();
            let (prompt, inject) = match vocab.chat_prompt_inkling_tools(&job.request.messages, &job.plan.tools, &counts) {
                Ok(v) => v,
                Err(e) => {
                    let _ = job.ready.send(Err(e.to_string()));
                    return Ok(());
                }
            };
            let (map, mmk) = build_embeds_and_key(&encoded_images, &img_hashes, &counts, proj_dim, inject);
            (prompt, Some(map), mmk)
        }
    } else {
        let mut messages = match ordinary(&job.request) {
            Ok(m) => m,
            Err(e) => {
                let _ = job.ready.send(Err(e.to_string()));
                return Ok(());
            }
        };
        if let ResponseFormat::JsonSchema { name, schema } = &job.response_format {
            let note = format!(
                "Respond ONLY with a valid JSON value strictly matching the '{name}' JSON Schema:\n{schema}"
            );
            messages.insert(
                0,
                Message {
                    role: super::tokenizer::Role::System,
                    content: note,
                    reasoning_content: None,
                    images: Vec::new(),
                },
            );
        }
        let image_urls: Vec<String> = messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
        if !image_urls.is_empty() {
            let (encoded_images, img_hashes, proj_dim) = match encode_inkling_images(&image_urls) {
                Ok(v) => v,
                Err(msg) => {
                    let _ = job.ready.send(Err(msg));
                    return Ok(());
                }
            };
            let counts: Vec<usize> = encoded_images.iter().map(|i| i.grid_h * i.grid_w).collect();
            let (prompt, inject) = match vocab.chat_prompt_inkling_multimodal(&messages, &counts) {
                Ok(v) => v,
                Err(e) => {
                    let _ = job.ready.send(Err(e.to_string()));
                    return Ok(());
                }
            };
            let (map, mmk) = build_embeds_and_key(&encoded_images, &img_hashes, &counts, proj_dim, inject);
            (prompt, Some(map), mmk)
        } else {
            match vocab.chat_prompt(&messages) {
                Ok(prompt) => (prompt, None, 0u64),
                Err(e) => {
                    let _ = job.ready.send(Err(e.to_string()));
                    return Ok(());
                }
            }
        }
    };
    let forced_tool = matches!(job.tool_choice, ToolChoice::Required | ToolChoice::Named(_));
    let mut forced_tool_prefill: Option<Vec<u8>> = None;
    let mut multi_tool_names: Option<Vec<String>> = None;
    if forced_tool {
        let single_name: Option<String> = match &job.tool_choice {
            ToolChoice::Named(name) => Some(name.clone()),
            ToolChoice::Required if job.plan.tools.len() == 1 => job.plan.tools[0]["function"]["name"]
                .as_str()
                .map(str::to_owned),
            _ => None,
        };
        if let Some(name) = single_name {
            let name_json = match serde_json::to_string(&name) {
                Ok(s) => s,
                Err(e) => {
                    let _ = job.ready.send(Err(e.to_string()));
                    return Ok(());
                }
            };
            let json_prefix = format!("{{\"name\":{name_json},\"args\":");
            if let Err(e) = vocab
                .append(&mut prompt, &name, false, false)
                .and_then(|()| vocab.append(&mut prompt, "<|content_invoke_tool_json|>", false, true))
                .and_then(|()| vocab.append(&mut prompt, &json_prefix, false, false))
            {
                let _ = job.ready.send(Err(e.to_string()));
                return Ok(());
            }
            forced_tool_prefill = Some(json_prefix.into_bytes());
        } else {
            let names: Vec<String> = job
                .plan
                .tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                .collect();
            let json_prefix = "{\"name\":\"";
            if let Err(e) = vocab
                .append(&mut prompt, "<|content_invoke_tool_json|>", false, true)
                .and_then(|()| vocab.append(&mut prompt, json_prefix, false, false))
            {
                let _ = job.ready.send(Err(e.to_string()));
                return Ok(());
            }
            forced_tool_prefill = Some(json_prefix.as_bytes().to_vec());
            multi_tool_names = Some(names);
        }
    }
    let max = match generation_limit(engine.context, prompt.len(), job.request.max_tokens, false) {
        Ok(n) => n,
        Err(message) => {
            let _ = job.ready.send(Err(message));
            return Ok(());
        }
    };
    if job.ready.send(Ok(prompt.len())).is_err() {
        return Ok(());
    }
    let mut pending = Vec::new();
    let mut count = 0;
    let mut withheld = String::new();
    let mut matched = false;
    let mut sampler = super::Sampler::with_config(super::SamplingConfig {
        temperature: job.request.temperature.unwrap_or(0.),
        top_p: job.request.top_p.unwrap_or(1.),
        top_k: job.request.top_k.unwrap_or(0),
        min_p: job.request.min_p.unwrap_or(0.),
        presence_penalty: job.request.presence_penalty.unwrap_or(0.),
        frequency_penalty: job.request.frequency_penalty.unwrap_or(0.),
        repeat_penalty: job.request.repeat_penalty.unwrap_or(1.),
        seed: job.request.seed,
    });
    let need_json = !forced_tool
        && matches!(
            job.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. }
        );
    if multi_tool_names.is_some() || need_json {
        let table = piece_table
            .get_or_insert_with(|| {
                super::json_constraint::PieceTable::build_with_controls(
                    vocab.vocab_size(),
                    end_tokens.to_vec(),
                    |id, buf| vocab.decode_for_constraint(id, buf, &[]),
                )
            })
            .clone();
        if let Some(names) = multi_tool_names {
            sampler.set_constraint(super::json_constraint::TokenConstraint::tool_name_with_suffix(
                table, &names, "\"",
            ));
        } else if let ResponseFormat::JsonSchema { schema, .. } = &job.response_format {
            sampler.set_constraint(super::json_constraint::TokenConstraint::json_schema_with_marker(
                table, schema, None,
            ));
        } else {
            sampler.set_constraint(super::json_constraint::TokenConstraint::json_object_with_marker(
                table, None,
            ));
        }
    }
    let emit = |part| job.parts.blocking_send(part).is_ok();
    let mut timings = GenerationTimings::default();
    if job.request.benchmark {
        cache.forget_benchmark(&prompt);
    }

    let mut emitted_calls: usize = 0;
    let use_tool_parser = tool_mode && !job.plan.tools.is_empty();
    let finish = if use_tool_parser {
        let tok_text = vocab.special_token_id("<|content_text|>");
        let tok_think = vocab.special_token_id("<|content_thinking|>");
        let tok_tool = vocab.special_token_id("<|content_invoke_tool_json|>");
        let tok_end = vocab.special_token_id("<|end_message|>");
        let tok_model = vocab.special_token_id("<|message_model|>");
        let tok_stop = vocab.special_token_id("<|content_model_end_sampling|>");
        let mut active_end: Vec<usize> = end_tokens
            .iter()
            .copied()
            .filter(|&id| Some(id) != tok_end)
            .collect();
        if let Some(s) = tok_stop
            && !active_end.contains(&s)
        {
            active_end.push(s);
        }
        if active_end.is_empty() {
            active_end.extend_from_slice(end_tokens);
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum InkState { Header, Text, Thinking, ToolJson }
        let (mut st, mut tool_buf) = match forced_tool_prefill {
            Some(buf) => (InkState::ToolJson, buf),
            None => (InkState::Header, Vec::new()),
        };
        let allowed_names: Vec<String> = match &job.tool_choice {
            ToolChoice::Named(name) => vec![name.clone()],
            _ => job
                .plan
                .tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                .collect(),
        };
        let on_tool_tok = |id: usize| -> Result<bool> {
            count += 1;
            if active_end.contains(&id) {
                return Ok(true);
            }
            if Some(id) == tok_text {
                st = InkState::Text;
                pending.clear();
                return Ok(true);
            }
            if Some(id) == tok_think {
                st = InkState::Thinking;
                pending.clear();
                return Ok(true);
            }
            if Some(id) == tok_tool {
                st = InkState::ToolJson;
                tool_buf.clear();
                return Ok(true);
            }
            if Some(id) == tok_model {
                st = InkState::Header;
                pending.clear();
                return Ok(true);
            }
            if Some(id) == tok_end {
                match st {
                    InkState::Text => {
                        let tail = take_text(&mut pending, true);
                        if !tail.is_empty() && !emit(Part::Text(tail)) {
                            return Ok(false);
                        }
                    }
                    InkState::Thinking => {
                        let tail = take_text(&mut pending, true);
                        if !tail.is_empty() && !emit(Part::Reasoning(tail)) {
                            return Ok(false);
                        }
                    }
                    InkState::ToolJson => {
                        let raw = String::from_utf8_lossy(&tool_buf);
                        if (job.plan.parallel || emitted_calls == 0)
                            && let Ok(v) = serde_json::from_str::<Value>(raw.trim())
                            && let Some(name) = v["name"].as_str()
                            && allowed_names.iter().any(|a| a == name)
                        {
                            let args_val = match v.get("args") {
                                None => Some(json!({})),
                                Some(a) if a.is_object() => Some(a.clone()),
                                Some(_) => None,
                            };
                            if let Some(args_obj) = args_val {
                                let args_str = serde_json::to_string(&args_obj).unwrap_or_else(|_| "{}".into());
                                let idx = emitted_calls;
                                emitted_calls += 1;
                                let call = json!({
                                    "id": format!("call_ink_{}_{idx}", job.req_seq),
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": if job.request.stream { "" } else { &args_str }
                                    }
                                });
                                if !emit(Part::Call(idx, call)) {
                                    return Ok(false);
                                }
                                if job.request.stream && !emit(Part::Arguments(idx, json!(args_str))) {
                                    return Ok(false);
                                }
                            }
                        }
                        tool_buf.clear();
                    }
                    InkState::Header => {}
                }
                st = InkState::Header;
                return Ok(true);
            }
            match st {
                InkState::Header => Ok(true),
                InkState::Text => {
                    vocab.append_piece(id, &mut pending)?;
                    let text = take_text(&mut pending, false);
                    let (safe, stop) = filter_stop(&mut withheld, &job.stops, text, false);
                    matched = stop;
                    Ok((safe.is_empty() || emit(Part::Text(safe))) && !stop)
                }
                InkState::Thinking => {
                    vocab.append_piece(id, &mut pending)?;
                    let text = take_text(&mut pending, false);
                    Ok(text.is_empty() || emit(Part::Reasoning(text)))
                }
                InkState::ToolJson => {
                    vocab.append_piece(id, &mut tool_buf)?;
                    Ok(true)
                }
            }
        };
        if let Some(embeds_map) = image_embeds_map {
            engine.generate_chat_multimodal(
                cache,
                prompt,
                mm_key,
                embeds_map,
                max,
                &active_end,
                &mut sampler,
                &mut timings,
                || job.parts.is_closed(),
                on_tool_tok,
            )?
        } else {
            engine.generate_chat(
                cache,
                prompt,
                max,
                &active_end,
                &mut sampler,
                &mut timings,
                || job.parts.is_closed(),
                on_tool_tok,
            )?
        }
    } else if let Some(embeds_map) = image_embeds_map {
        engine.generate_chat_multimodal(
            cache,
            prompt,
            mm_key,
            embeds_map,
            max,
            end_tokens,
            &mut sampler,
            &mut timings,
            || job.parts.is_closed(),
            |id| {
                count += 1;
                if !end_tokens.contains(&id) {
                    vocab.append_piece(id, &mut pending)?;
                }
                let text = take_text(&mut pending, false);
                let (safe, stop) = filter_stop(&mut withheld, &job.stops, text, false);
                matched = stop;
                Ok((safe.is_empty() || emit(Part::Text(safe))) && !stop)
            },
        )?
    } else {
        engine.generate_chat(
            cache,
            prompt,
            max,
            end_tokens,
            &mut sampler,
            &mut timings,
            || job.parts.is_closed(),
            |id| {
                count += 1;
                if !end_tokens.contains(&id) {
                    vocab.append_piece(id, &mut pending)?;
                }
                let text = take_text(&mut pending, false);
                let (safe, stop) = filter_stop(&mut withheld, &job.stops, text, false);
                matched = stop;
                Ok((safe.is_empty() || emit(Part::Text(safe))) && !stop)
            },
        )?
    };
    if finish.is_some() || matched {
        let (text, last_stop) = if matched || emitted_calls > 0 {
            (String::new(), false)
        } else {
            filter_stop(
                &mut withheld,
                &job.stops,
                take_text(&mut pending, true),
                true,
            )
        };
        if !text.is_empty() && !emit(Part::Text(text)) {
            return Ok(());
        }
        let reason = if emitted_calls > 0 {
            "tool_calls"
        } else if finish == Some("eog") || matched || last_stop {
            "stop"
        } else {
            "length"
        };
        if emit(Part::Finished { reason, count, timings }) && job.request.stream {
            if job.request.stream_options.is_some_and(|v| v.include_usage) {
                emit(Part::Usage { count, timings });
            }
            emit(Part::Done);
        }
    }
    Ok(())
}

pub async fn serve_auto() -> Result<()> {
    let mut args = std::env::args_os().skip(2).collect::<Vec<_>>();
    if !managed_worker(){
        let (opts,address,open)=parse_serve(&args)?;
        return serve_with_options(opts,address,true,open).await;
    }
    let original:Vec<_>=std::env::vars_os().filter(|(k,_)|model_setting(k)).collect();
    let mut keepalive=None;
    loop{
        let (opts,address,open)=parse_serve(&args)?;
        if open || !address.ip().is_loopback() || address.port()!=0 || opts.cpu_only{
            return Err("Invalid local worker options".into());
        }
        if keepalive.is_none(){
            keepalive=Some(crate::hip_core::load_hip_library(&resolve_runtime_bin(opts.runtime_bin.as_deref())?)?);
        }
        if opts.draft_path.is_none(){
            unsafe{std::env::set_var("INKLING_SPEC_DFLASH2","0");}
        }
        serve_with_options(opts,address,true,false).await?;
        let Some(next)=NEXT_MODEL.lock().unwrap().take() else{return Ok(())};
        // Windows only. The listener, vocabulary and inference thread have
        // exited. Do not leak auto-configuration into a different model.
        let keys:Vec<_>=std::env::vars_os().map(|(k,_)|k).filter(|k|model_setting(k)).collect();
        unsafe{
            for key in keys{std::env::remove_var(key);}
            for (key,value) in &original{std::env::set_var(key,value);}
        }
        *crate::status::LAST.lock().unwrap()=Value::Null;
        crate::prefix_budget::clear_stats();
        args=next.into_iter().map(Into::into).collect();
        println!("released");
        startup::begin();
        startup::set("worker_reused",true);
    }
}

static NEXT_MODEL:std::sync::Mutex<Option<Vec<String>>>=std::sync::Mutex::new(None);
fn managed_worker()->bool{
    std::env::var_os("ROCM_ROUTER_REPORT_PORT").is_some() && std::env::var_os("OMEGA_WORKER_PIPE").is_some()
}
fn model_setting(key:&std::ffi::OsStr)->bool{
    let k=key.to_string_lossy().to_ascii_uppercase();
    k.starts_with("INKLING_") || k.starts_with("QWEN")
}
fn parse_serve(args: &[std::ffi::OsString]) -> Result<(ServeOptions, SocketAddr, bool)> {
    let mut open = false;
    if args.is_empty() {
        return Err("Usage: omega-hip.exe serve <model.gguf> [--listen 127.0.0.1:19488] [--model-id <id>] [--ctx <n|auto>] [--draft <draft.gguf>] [--runtime-bin <dir>] [--cpu] [--open]".into());
    }
    let mut model_path: Option<PathBuf> = None;
    let mut runtime_bin: Option<PathBuf> = None;
    let mut draft_path: Option<PathBuf> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut context_override: Option<usize> = None;
    let mut model_id: Option<String> = None;
    let mut address: SocketAddr = "127.0.0.1:19488".parse()?;
    let mut cpu_only = false;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].to_string_lossy();
        match arg.as_ref() {
            "--open" => { open = true; i += 1; }
            "--cpu" => {
                cpu_only = true;
                i += 1;
            }
            "--listen" => {
                i += 1;
                let v = args
                    .get(i)
                    .and_then(|s| s.to_str())
                    .ok_or("--listen requires host:port")?;
                address = v.parse()?;
                i += 1;
            }
            "--model-id" => {
                i += 1;
                let v = args
                    .get(i)
                    .and_then(|s| s.to_str())
                    .ok_or("--model-id requires a value")?;
                model_id = Some(v.to_owned());
                i += 1;
            }
            "--ctx" => {
                i += 1;
                let v = args
                    .get(i)
                    .and_then(|s| s.to_str())
                    .ok_or("--ctx requires a number or auto")?;
                if v != "auto" {
                    context_override = Some(v.parse()?);
                }
                i += 1;
            }
            "--draft" => {
                i += 1;
                let v = args.get(i).ok_or("--draft requires a GGUF path")?;
                draft_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--mmproj" => {
                i += 1;
                let v = args.get(i).ok_or("--mmproj requires a GGUF path")?;
                mmproj_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--runtime-bin" => {
                i += 1;
                let v = args.get(i).ok_or("--runtime-bin requires a directory")?;
                runtime_bin = Some(PathBuf::from(v));
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(format!("Unknown serve option: {other}").into());
            }
            _ => {
                if model_path.is_some() {
                    return Err("Only one <model.gguf> positional argument is expected".into());
                }
                model_path = Some(PathBuf::from(&args[i]));
                i += 1;
            }
        }
    }
    let model_path = model_path.ok_or("Missing <model.gguf> path")?;
    let opts = ServeOptions {
        model_path,
        runtime_bin,
        draft_path,
        mmproj_path,
        context_override,
        model_id,
        cpu_only,
    };
    Ok((opts, address, open))
}

#[test]
fn serve_open_is_opt_in() {
    let parse = |args: &[&str]| parse_serve(&args.iter().map(std::ffi::OsString::from).collect::<Vec<_>>());
    assert!(!parse(&["a.gguf"]).unwrap().2);
    let (opts, addr, open) = parse(&["--open", "a b.gguf", "--listen", "[::1]:0", "--draft", "d.gguf"]).unwrap();
    assert!(open && addr.port() == 0);
    assert_eq!(opts.draft_path, Some(PathBuf::from("d.gguf")));
    assert!(parse(&["--open"]).is_err());
    assert!(parse(&["a.gguf", "--open=true"]).is_err());
    assert!(!parse(&["a.gguf", "--model-id", "--open"]).unwrap().2);
}

pub async fn serve() -> Result<()> {
    let mut args = std::env::args_os().skip(2).collect::<Vec<_>>();
    let cpu_only = args.first().is_some_and(|a| a == "--cpu");
    if cpu_only {
        args.remove(0);
    }
    let [bin, model, address] = args.as_slice() else {
        return Err("serve-inkling [--cpu] <runtime-bin> <GGUF> <loopback-host:port>".into());
    };
    let address: SocketAddr = address.to_str().ok_or("invalid listen address")?.parse()?;
    let opts = ServeOptions {
        model_path: PathBuf::from(model),
        runtime_bin: Some(PathBuf::from(bin)),
        draft_path: None,
        mmproj_path: None,
        context_override: None,
        model_id: Some(DEFAULT_INKLING_MODEL_ID.to_owned()),
        cpu_only,
    };
    let run_autoconfig = std::env::var("INKLING_AUTOCONFIG").as_deref() == Ok("1");
    serve_with_options(opts, address, run_autoconfig, false).await
}

async fn serve_with_options(
    mut opts: ServeOptions,
    address: SocketAddr,
    enable_autoconfig: bool,
    open: bool,
) -> Result<()> {
    if !address.ip().is_loopback() {
        return Err("serve requires a loopback address".into());
    }
    let listener = crate::control::bind(address).await?;
    if address.port() == 0 && std::env::var_os("ROCM_ROUTER_REPORT_PORT").is_some() {
        println!("{}", listener.local_addr()?.port());
    }
    let bin = resolve_runtime_bin(opts.runtime_bin.as_deref())?;
    let model = opts.model_path.clone();
    let hip = !opts.cpu_only;
    let (model_id, vocab_size, architecture, chat_template, qwen_context, _hip_keepalive): (
        Arc<str>,
        usize,
        String,
        Option<String>,
        usize,
        Option<libloading::os::windows::Library>,
    ) = {
        startup::track_volume(&model);
        let gguf = timed("gguf_open_ms",||GgufModel::open_any(&model))?;
        let vocab_size = gguf.vocab_size();
        let architecture = gguf.architecture().to_owned();
        let chat_template = gguf.chat_template().map(str::to_owned);
        let mut hip_keepalive = None;
        let mut qwen_context = opts.context_override.unwrap_or(if architecture=="qwen4exp" {4096} else {8192});
        let model_id = if enable_autoconfig && autoconfig_enabled() {
            let device = if hip {
                let (info, lib) = timed("hip_init_ms",||probe_device(&bin))?;
                startup::set("gpu",crate::doctor::gpu(&info));
                startup::set("free_before_load_bytes",info.vram_free_bytes);
                crate::autoconfig::apply_safety(&info);
                hip_keepalive = Some(lib);
                Some(info)
            } else {
                None
            };
            let profile = RuntimeProfile::detect(device.as_ref(), &gguf, &opts)?;
            match profile.architecture.as_str() {
                "inkling2_loop" => {
                    if let Some(dev) = device.as_ref() {
                        qwen_context=profile.context_length;
                        apply_inkling2_env_defaults(&profile, dev);
                    }
                }
                "qwen4exp" => {
                    qwen_context=profile.context_length;
                    opts.draft_path=profile.draft_path;
                }
                "muse-glimmer" => {
                    if !hip {
                        return Err("Muse Glimmer requires a HIP GPU (--cpu is not supported)".into());
                    }
                    qwen_context = profile.context_length;
                    opts.draft_path = profile.draft_path;
                    if let Some(dev) = device.as_ref() {
                        eprintln!(
                            "AUTOCONFIG arch=muse-glimmer gpu=\"{}\" (gfx{}.{}) ctx={} dflash={}",
                            dev.name, dev.major, dev.minor, qwen_context, usize::from(opts.draft_path.is_some())
                        );
                    }
                }
                "qwen35moe" | "qwen35" => {
                    if !hip {
                        return Err("Qwen requires a HIP GPU (--cpu is not supported)".into());
                    }
                    qwen_context = profile.context_length;
                    if architecture == "qwen35" {
                        opts.draft_path=profile.draft_path;
                        if let Some(dev)=device.as_ref().filter(|d| d.name.eq_ignore_ascii_case("AMD Radeon RX 7900 XTX")) {
                            crate::autoconfig::apply_qwen_dense_defaults(dev);
                            eprintln!("QWEN35_DENSE_WMMA={}", std::env::var("QWEN35_DENSE_WMMA").unwrap_or_default());
                        }
                    }
                    if let Some(dev) = device.as_ref() {
                        eprintln!(
                            "AUTOCONFIG arch={architecture} gpu=\"{}\" (gfx{}.{}) ctx={} cache_slots={} gpu_sample=1 graph=1",
                            dev.name, dev.major, dev.minor, qwen_context, if std::env::var("QWEN35_COMPACT").as_deref()==Ok("1"){1}else{4}
                        );
                    }
                }
                other if crate::std_transformer::is_std_arch(other) => {
                    if !hip {
                        return Err(format!("{architecture} requires a HIP GPU (--cpu is not supported)").into());
                    }
                    qwen_context = profile.context_length;
                    if let Some(dev) = device.as_ref() {
                        eprintln!(
                            "AUTOCONFIG arch={architecture} gpu=\"{}\" (gfx{}.{}) ctx={}",
                            dev.name, dev.major, dev.minor, qwen_context
                        );
                    }
                }
                other => {
                    return Err(format!(
                        "Architecture '{}' is parsed by GGUF loader (vocab={}), but execution kernels are not implemented yet",
                        other, vocab_size
                    )
                    .into());
                }
            }
            Arc::from(profile.model_id)
        } else {
            Arc::from(
                opts.model_id
                    .unwrap_or_else(|| if architecture.starts_with("qwen") { architecture.clone() } else { DEFAULT_INKLING_MODEL_ID.to_owned() }),
            )
        };
        (model_id, vocab_size, architecture, chat_template, qwen_context, hip_keepalive)
    };
    startup::set("architecture",architecture.clone());
    if architecture == "qwen4exp" { startup::set("prefill_mode", "standard"); }
    startup::set("context",qwen_context);
    startup::set("dflash2",false);
    startup::set("quant",crate::doctor::quant(&model.to_string_lossy().rsplit(['/', '\\']).next().unwrap_or("")));
    let (sender, mut receiver) = mpsc::channel::<Job>(8);
    let (ready, loaded) = oneshot::channel();
    if architecture == "qwen35" && (!hip || qwen_context < 2) {
        return Err("Qwen Dense requires HIP and --ctx >= 2".into());
    }
    if architecture == "qwen4exp" {
        if !hip {
            return Err("qwen4exp requires HIP (--cpu is not supported)".into());
        }
        if !(2..=131072).contains(&qwen_context) {
            return Err("Qwen4 currently supports --ctx 2..131072".into());
        }
    }
    if architecture == "muse-glimmer" {
        if !hip {
            return Err("muse-glimmer requires HIP (--cpu is not supported)".into());
        }
        if !(2..=131072).contains(&qwen_context) {
            return Err("Muse Glimmer currently supports --ctx 2..131072".into());
        }
        let draft_path = opts.draft_path.clone();
        let worker = std::thread::Builder::new()
            .name("muse-glimmer-inference".into())
            .spawn(move || run_muse_glimmer_worker(bin, model, draft_path, opts.mmproj_path, qwen_context, vocab_size, receiver, ready))?;
        loaded
            .await?
            .map_err(|message: String| std::io::Error::other(message))?;
        let state = ServerState { dense: false, queue: sender, model_id };
        let result = listen(listener, state, open).await;
        if managed_worker() { worker.join().map_err(|_| "Muse Glimmer worker panic")?; }
        return result;
    }
    if crate::std_transformer::is_std_arch(architecture.as_str()) {
        if !hip {
            return Err(format!("{architecture} requires HIP (--cpu is not supported)").into());
        }
        if !(2..=131072).contains(&qwen_context) {
            return Err(format!("{architecture} currently supports --ctx 2..131072").into());
        }
        let worker = std::thread::Builder::new()
            .name("std-transformer-inference".into())
            .spawn(move || {
                run_std_transformer_worker(bin, model, qwen_context, vocab_size, architecture, chat_template, receiver, ready)
            })?;
        loaded
            .await?
            .map_err(|message: String| std::io::Error::other(message))?;
        let state = ServerState { dense: false, queue: sender, model_id };
        let result = listen(listener, state, open).await;
        if managed_worker() { worker.join().map_err(|_| "StdTransformer worker panic")?; }
        return result;
    }
    if matches!(architecture.as_str(), "qwen35moe" | "qwen35" | "qwen4exp") {
        let dense = architecture == "qwen35";
        let worker=std::thread::Builder::new()
            .name("qwen-inference".into())
            .spawn(move || {
                if architecture == "qwen4exp" {
                    run_qwen4_worker(bin, model, opts.draft_path, opts.mmproj_path, qwen_context, receiver, ready)
                } else {
                    run_qwen_worker(bin, model, opts.draft_path, opts.mmproj_path, qwen_context, vocab_size, architecture, chat_template, receiver, ready)
                }
            })?;
        loaded
            .await?
            .map_err(|message: String| std::io::Error::other(message))?;
        let state = ServerState { dense, queue: sender, model_id };
        let result=listen(listener,state,open).await;
        if managed_worker(){worker.join().map_err(|_|"Qwen worker panic")?;}
        return result;
    }
    let worker=std::thread::Builder::new()
        .name("inkling-inference".into())
        .spawn(move || {
            let startup = || -> Result<_> {
                let t0 = std::time::Instant::now();
                let timing = std::env::var_os("INKLING_STARTUP_TIMING").is_some();
                let fast = crate::hip::fast_startup_enabled();
                let vocab_bg = if fast {
                    let ctx = super::configured_context()?;
                    let v_bin = bin.clone();
                    let v_model = model.clone();
                    let v_arch = architecture.clone();
                    let v_tmpl = chat_template.clone();
                    Some(std::thread::spawn(move || {
                        let vt0 = std::time::Instant::now();
                        let res = Vocabulary::load(&v_bin, &v_model, ctx, vocab_size, v_arch, v_tmpl)
                            .map_err(|e| e.to_string());
                        (res, vt0.elapsed())
                    }))
                } else {
                    None
                };
                let mut engine = Engine::load(&bin, &model, hip)?;
                if let Some(path) = opts.mmproj_path {
                    engine.load_vision(&path)?;
                    startup::set("vision", true);
                }
                let t_engine = t0.elapsed();
                let t_draft0 = std::time::Instant::now();
                if fast {
                    startup::draft(||engine.preload_draft())?;
                }
                let t_draft = t_draft0.elapsed();
                startup::set("context",engine.context);
                if engine.draft.is_some(){ startup::add("draft_load_ms",t_draft); startup::set("dflash2",true); }
                engine.decode_logits_dump = std::env::var_os("INKLING_DECODE_LOGITS_DUMP")
                    .map(std::fs::File::create)
                    .transpose()?;
                let end_tokens = engine.m.end_tokens()?;
                let t_vocab0 = std::time::Instant::now();
                let (vocab, vocab_bg_ms) = if let Some(handle) = vocab_bg {
                    let (res, bg_elapsed) =
                        handle.join().map_err(|_| "vocabulary loader thread panicked")?;
                    (
                        res.map_err(std::io::Error::other)?,
                        bg_elapsed.as_secs_f64() * 1000.0,
                    )
                } else {
                    let v = Vocabulary::load(
                        &bin,
                        &model,
                        engine.context,
                        vocab_size,
                        architecture,
                        chat_template,
                    )?;
                    (v, t_vocab0.elapsed().as_secs_f64() * 1000.0)
                };
                let t_vocab_wait = t_vocab0.elapsed();
                startup::set("vocab_ms",vocab_bg_ms);
                startup::add("vocab_wait_ms",t_vocab_wait);
                if timing {
                    eprintln!(
                        "STARTUP_SERVER engine_ms={:.2} draft_ms={:.2} vocab_wait_ms={:.2} vocab_bg_ms={:.2} total_ms={:.2}",
                        t_engine.as_secs_f64() * 1000.0,
                        t_draft.as_secs_f64() * 1000.0,
                        t_vocab_wait.as_secs_f64() * 1000.0,
                        vocab_bg_ms,
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                let cache_pool = PromptCachePool::configured()?;
                Ok((engine, end_tokens, vocab, cache_pool))
            };
            let (mut engine, end_tokens, vocab, mut cache) = match startup() {
                Ok(state) => state,
                Err(e) => {
                    let _ = ready.send(Err(e.to_string()));
                    return;
                }
            };
            if ready.send(Ok(())).is_err() {
                return;
            }
            let mut piece_table: Option<Arc<super::json_constraint::PieceTable>> = None;
            while let Some(job) = receiver.blocking_recv() {
                if job.parts.is_closed() {
                    continue;
                }
                let parts = job.parts.clone();
                if let Err(e) = infer(&mut engine, &mut cache, &vocab, &end_tokens, &mut piece_table, job) {
                    eprintln!("Inkling inference failed: {e}");
                    let _ = parts.blocking_send(Part::Error(e.to_string()));
                }
            }
        })?;
    loaded
        .await?
        .map_err(|message: String| std::io::Error::other(message))?;
    let state = ServerState {
        dense: false,
        queue: sender,
        model_id,
    };
    let result=listen(listener,state,open).await;
    if managed_worker(){worker.join().map_err(|_|"Inkling worker panic")?;}
    result
}

async fn anthropic_messages(State(state): State<ServerState>, Json(body): Json<Value>) -> Response {
    let public_model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| state.model_id.to_string());
    let oai_body = match crate::anthropic::anthropic_to_openai(&body, &state.model_id) {
        Ok(v) => v,
        Err(msg) => {
            return crate::anthropic::anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                msg,
            );
        }
    };
    let is_stream = oai_body["stream"] == true;
    let request: Request = match serde_json::from_value(oai_body) {
        Ok(r) => r,
        Err(e) => {
            return crate::anthropic::anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };
    let resp = chat(State(state), Json(request)).await;
    crate::anthropic::convert_local_response(resp, public_model, is_stream).await
}

fn routes(state: ServerState) -> Router {
    Router::new()
        .route("/health", get(|| async {
            let mut health=json!({"status":"ok"});
            let boot=startup::snapshot();
            if !boot.is_null(){health["startup"]=boot}
            Json(health)
        }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/messages", post(anthropic_messages))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
        .merge(crate::web_ui::routes())
}

async fn listen(listener: tokio::net::TcpListener, state: ServerState, open: bool) -> Result<()> {
    startup::finish();
    eprintln!("OmegaHIP listening on http://{}/v1", listener.local_addr()?);
    let addr = listener.local_addr()?;
    crate::web_ui::announce(addr, open);
    let control=Arc::new(crate::control::Control::default());
    *control.live.lock().unwrap()=crate::status::Live{state:"ready",model:state.model_id.to_string(),
        boot:startup::snapshot(),child:None};
    let bench=crate::bench::standalone(addr,control.clone(),state.model_id.clone(),{
        let state=state.clone();
        move |body| {
            let state=state.clone();
            async move {
                let mut request: Request = serde_json::from_value(body).unwrap();
                request.benchmark = true;
                chat(State(state), Json(request)).await
            }
        }
    });
    if managed_worker(){
        // Only the parent owns the pipe. No HTTP request can select a local file.
        let owner=control.clone();
        std::thread::Builder::new().name("switch-command".into()).spawn(move||{
            let mut line=String::new();
            if std::io::stdin().read_line(&mut line).is_ok(){
                *NEXT_MODEL.lock().unwrap()=serde_json::from_str(&line).ok();
            }
            owner.exit();
        })?;
    }
    let mut app = routes(state).merge(bench);
    if !managed_worker() {
        let guard = Arc::new(crate::api_guard::ApiGuard::from_opts(None, None));
        control.set_api_guard(guard.clone());
        app = app.layer(axum::middleware::from_fn_with_state(
            guard,
            crate::api_guard::middleware,
        ));
    }
    crate::control::run(listener, app, control, true).await?;
    Ok(())
}

enum QwenWorker<'a,'b,'c> {
    Q35(&'a mut crate::qwen35::Qwen35Engine),
    Q4(&'a mut crate::qwen4::forward::Generate<'b>, Option<&'a mut crate::qwen4::forward::EncodeImage<'c>>, usize),
    Std(&'a mut crate::std_transformer::StdEngine),
}

fn infer_qwen(
    mut engine: QwenWorker<'_, '_, '_>,
    vocab: &Vocabulary,
    end_tokens: &[usize],
    piece_table: &mut Option<Arc<super::json_constraint::PieceTable>>,
    job: Job,
) -> Result<()> {
    let (context, q4) = match &engine {
        QwenWorker::Q35(e) => (e.context, false),
        QwenWorker::Q4(_, _, limit) => (*limit, true),
        QwenWorker::Std(e) => (e.max_pos, false),
    };
    if q4 && job.request.chat_template_kwargs.as_ref().is_some_and(|v| {
        !v.is_object() || v.get("enable_thinking").is_some_and(|x| !x.is_boolean() && !x.is_null())
    }) {
        let _ = job.ready.send(Err("chat_template_kwargs.enable_thinking must be boolean or null".into()));
        return Ok(());
    }
    let effort_think = match job
        .request
        .reasoning_effort
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            job.request
                .chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        }) {
        None => None,
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "disabled" => Some(false),
            "minimal" | "low" | "medium" | "high" | "xhigh" => Some(true),
            _ => {
                let _ = job.ready.send(Err(
                    "reasoning_effort must be none, low, medium, high, or xhigh".into(),
                ));
                return Ok(());
            }
        },
    };
    let forced_tool = matches!(job.tool_choice, ToolChoice::Required | ToolChoice::Named(_));
    let explicit_think = job
        .request
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool)
        .or(effort_think);
    // Forced tool calls skip `<think>` so `<tool_call>` opens immediately at the assistant turn.
    let think_req = if forced_tool {
        Some(false)
    } else {
        explicit_think
    };
    let active = !job.plan.tools.is_empty();
    let mut messages_wire = job.request.messages.clone();
    if let ResponseFormat::JsonSchema { name, schema } = &job.response_format {
        let note = format!(
            "Respond ONLY with a valid JSON object strictly matching the '{name}' JSON Schema:\n{schema}"
        );
        messages_wire.insert(0, json!({"role": "system", "content": note}));
    }
    let parsed_messages: Vec<Message> = if active || job.plan.history {
        match job.plan.prepare(&messages_wire, q4) {
            Ok((m, _, _, _)) => m,
            Err(e) => { let _ = job.ready.send(Err(e.to_string())); return Ok(()); }
        }
    } else {
        match messages_wire.iter().map(|v| Message::deserialize(v).map_err(Into::into)).collect::<Result<Vec<Message>>>() {
            Ok(m) => m,
            Err(e) => { let _ = job.ready.send(Err(e.to_string())); return Ok(()); }
        }
    };
    let image_urls: Vec<String> = parsed_messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
    let has_images = !image_urls.is_empty();
    let mut encoded_images: Vec<crate::vision::qwen3vl::EncodedImage> = Vec::new();
    let mut mm_pos_3d: Vec<[i32; 4]> = Vec::new();
    let mut mm_inject: Vec<(usize, usize, usize)> = Vec::new();
    let mut mm_delta: i32 = 0;
    let mut mm_key: u64 = 0;
    let mut mm_vision_end_pos: usize = 0;

    let (mut prompt, checkpoint) = if has_images {
        let mut img_hashes: Vec<(u64, u64)> = Vec::with_capacity(image_urls.len());
        for url in &image_urls {
            let raw = match crate::vision::image::decode_data_url(url) {
                Ok(b) => b,
                Err(err) => { let _ = job.ready.send(Err(err.to_string())); return Ok(()); }
            };
            let (enc, h128) = match &mut engine {
                QwenWorker::Q35(e) => {
                    let Some(vis) = e.vision.as_ref() else {
                        let _ = job.ready.send(Err("Image input requires a paired mmproj GGUF placed beside the model".into()));
                        return Ok(());
                    };
                    let tag = format!("qwen3vl:{}", vis.projection_dim);
                    let h = crate::vision::cache::hash_bytes(&tag, &raw);
                    match crate::vision::cache::get_or_encode(&tag, &raw, || {
                        let rgb = crate::vision::image::decode_image_bytes(&raw)?;
                        e.encode_image(&rgb).map_err(|err| err.to_string().into())
                    }) {
                        Ok(v) => (v, h),
                        Err(err) => { let _ = job.ready.send(Err(err.to_string())); return Ok(()); }
                    }
                }
                QwenWorker::Q4(_, Some(encode_img), _) => {
                    let h = crate::vision::cache::hash_bytes("qwen4:2048", &raw);
                    match crate::vision::cache::get_or_encode("qwen4:2048", &raw, || {
                        let rgb = crate::vision::image::decode_image_bytes(&raw)?;
                        encode_img(&rgb).map_err(|err| err.to_string().into())
                    }) {
                        Ok(v) => (v, h),
                        Err(err) => { let _ = job.ready.send(Err(err.to_string())); return Ok(()); }
                    }
                }
                QwenWorker::Q4(_, None, _) => {
                    let _ = job.ready.send(Err("Image input requires a paired mmproj GGUF placed beside the Qwen4 model".into()));
                    return Ok(());
                }
                QwenWorker::Std(_) => {
                    let _ = job.ready.send(Err("Image input is not yet supported for standard Transformer models".into()));
                    return Ok(());
                }
            };
            img_hashes.push(h128);
            encoded_images.push(enc);
        }
        let grids: Vec<(usize, usize)> = encoded_images.iter().map(|i| (i.grid_h, i.grid_w)).collect();
        let mm_res = if q4 {
            let think = think_req.unwrap_or_else(|| std::env::var("INKLING_DEFAULT_THINKING").as_deref() != Ok("0"));
            vocab.qwen4_multimodal(&parsed_messages, think, &grids)
        } else {
            vocab.chat_prompt_multimodal(&parsed_messages, think_req, &grids)
        };
        match mm_res {
            Ok((p, p3, inj, delta)) => {
                let mut first_pos = vec![usize::MAX; encoded_images.len()];
                let mut last_img_pos = 0usize;
                for &(kv, img_i, _) in &inj {
                    if first_pos[img_i] == usize::MAX {
                        first_pos[img_i] = kv;
                    }
                    if kv > last_img_pos {
                        last_img_pos = kv;
                    }
                }
                let entries: Vec<(usize, usize, (u64, u64))> = (0..encoded_images.len())
                    .map(|i| (first_pos[i], grids[i].0 * grids[i].1, img_hashes[i]))
                    .collect();
                mm_key = crate::vision::cache::mm_key(&entries);
                // Token right after `<|vision_end|>` (which immediately follows the last image token).
                mm_vision_end_pos = (last_img_pos + 2).min(p.len().saturating_sub(1));
                mm_pos_3d = p3;
                mm_inject = inj;
                mm_delta = delta;
                (p, None)
            }
            Err(err) => { let _ = job.ready.send(Err(err.to_string())); return Ok(()); }
        }
    } else {
        let prompt_result = if active || job.plan.history {
            job.plan.prepare(&messages_wire, q4).map_err(Into::into).and_then(|(messages, system, indices, calls)| {
                if q4 {
                    let think = think_req.unwrap_or_else(|| std::env::var("INKLING_DEFAULT_THINKING").as_deref() != Ok("0"));
                    vocab.qwen4_tools(&messages, think, &system, &indices, &calls)
                } else {
                    vocab.chat_prompt_ex(&messages, think_req)
                }
            })
        } else {
            vocab.chat_prompt_ex(&parsed_messages, think_req)
        };
        match prompt_result {
            Ok(p) => p,
            Err(e) => {
                let _ = job.ready.send(Err(e.to_string()));
                return Ok(());
            }
        }
    };
    // Phase 2-C: Forced tool-call prefix injection on Qwen4.
    let mut forced_tool_echo: Option<String> = None;
    let mut multi_tool_names: Option<Vec<String>> = None;
    if forced_tool {
        let single_name: Option<String> = match &job.tool_choice {
            ToolChoice::Named(name) => Some(name.clone()),
            ToolChoice::Required if job.plan.tools.len() == 1 => job.plan.tools[0]["function"]["name"]
                .as_str()
                .map(str::to_owned),
            _ => None,
        };
        let prefix = if let Some(name) = single_name {
            format!("<tool_call>\n<function={name}>\n")
        } else {
            let names: Vec<String> = job
                .plan
                .tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                .collect();
            multi_tool_names = Some(names);
            "<tool_call>\n<function=".to_owned()
        };
        if let Err(e) = vocab.append(&mut prompt, &prefix, false, true) {
            let _ = job.ready.send(Err(e.to_string()));
            return Ok(());
        }
        forced_tool_echo = Some(prefix);
    }
    let max = match generation_limit(context, prompt.len(), job.request.max_tokens, q4) {
        Ok(n) => n,
        Err(message) => {
            let _ = job.ready.send(Err(message));
            return Ok(());
        }
    };
    if job.ready.send(Ok(prompt.len())).is_err() {
        return Ok(());
    }
    let mut decoder=calls::Decoder::default();
    let send=|part| job.parts.blocking_send(part).is_ok();
    let mut emit=|part| {
        if !active {return send(part)}
        decoder.forward(&job.plan,part,job.request.stream,send)
    };
    // The prompt already opens `<think>\n`; echo it so OpenAI-style UIs render the reasoning block.
    let thinking_on = checkpoint.is_some()
        && think_req.unwrap_or(std::env::var("INKLING_DEFAULT_THINKING").as_deref() != Ok("0"));
    let mut pending = Vec::new();
    let mut count = 0;
    let mut withheld = String::new();
    let mut matched = false;
    if thinking_on {
        // The opening tag belongs to the prompt, not the generated token count.
        // Hold a partial stop even if it straddles the tag and the first token.
        if q4 {
            let (safe, stop) = filter_stop(&mut withheld, &job.stops, "<think>".into(), false);
            if !safe.is_empty() && !emit(Part::Text(safe)) { return Ok(()); }
            if stop {
                let timings = GenerationTimings::default();
                if emit(Part::Finished { reason: "stop", count, timings }) && job.request.stream {
                    if job.request.stream_options.as_ref().is_some_and(|v| v.include_usage) {
                        emit(Part::Usage { count, timings });
                    }
                    emit(Part::Done);
                }
                return Ok(());
            }
        } else if !emit(Part::Text("<think>\n".into())) {
            return Ok(());
        }
    }
    if let Some(prefix) = forced_tool_echo {
        if !emit(Part::Text(prefix)) {
            return Ok(());
        }
    }
    let mut sampler = super::Sampler::with_config(super::SamplingConfig {
        temperature: job.request.temperature.unwrap_or(0.),
        top_p: job.request.top_p.unwrap_or(1.),
        top_k: job.request.top_k.unwrap_or(0),
        min_p: job.request.min_p.unwrap_or(0.),
        presence_penalty: job.request.presence_penalty.unwrap_or(0.),
        frequency_penalty: job.request.frequency_penalty.unwrap_or(0.),
        repeat_penalty: job.request.repeat_penalty.unwrap_or(1.),
        seed: job.request.seed,
    });
    let need_json = !forced_tool
        && matches!(
            job.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. }
        );
    if need_json || multi_tool_names.is_some() {
        let table = piece_table
            .get_or_insert_with(|| {
                super::json_constraint::PieceTable::build_with_controls(
                    vocab.vocab_size(),
                    end_tokens.to_vec(),
                    |id, buf| vocab.decode_for_constraint(id, buf, &[b"</think>"]),
                )
            })
            .clone();
        if let Some(names) = multi_tool_names {
            sampler.set_constraint(super::json_constraint::TokenConstraint::tool_name(
                table, &names,
            ));
        } else if let ResponseFormat::JsonSchema { schema, .. } = &job.response_format {
            sampler.set_constraint(
                super::json_constraint::TokenConstraint::json_schema_with_marker(
                    table,
                    schema,
                    thinking_on.then_some(b"</think>".as_slice()),
                ),
            );
        } else {
            sampler.set_constraint(
                super::json_constraint::TokenConstraint::json_object_with_marker(
                    table,
                    thinking_on.then_some(b"</think>".as_slice()),
                ),
            );
        }
    }
    let mut stats = crate::qwen35::GenStats {
        cache_n: 0,
        prompt: Duration::ZERO,
        predicted: Duration::ZERO,
    };
    let is_gpt_oss = matches!(&engine, QwenWorker::Std(e) if e.cfg.arch == "gpt-oss");
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HarmonyChan {
        Header,
        Analysis,
        Final,
    }
    let mut harmony_state = HarmonyChan::Header;
    let mut harmony_buf = String::new();
    let mut trace=std::env::var("QWEN_SAMPLE_TRACE").ok().filter(|v|v=="1").map(|_| Vec::new());
    let mut emit_id = |id: usize| -> Result<bool> {
            count += 1;
            if let Some(ids)=&mut trace { ids.push(id); }
            if !end_tokens.contains(&id) {
                vocab.piece_bytes(id, &mut pending, active || is_gpt_oss)?;
            }
            let text = take_text(&mut pending, false);
            if is_gpt_oss {
                if !text.is_empty() {
                    harmony_buf.push_str(&text);
                }
                loop {
                    match harmony_state {
                        HarmonyChan::Header => {
                            if let Some(idx) = harmony_buf.find("<|message|>") {
                                let header = &harmony_buf[..idx];
                                harmony_state = if header.contains("final") {
                                    HarmonyChan::Final
                                } else {
                                    HarmonyChan::Analysis
                                };
                                harmony_buf.drain(..idx + "<|message|>".len());
                            } else {
                                break;
                            }
                        }
                        HarmonyChan::Analysis | HarmonyChan::Final => {
                            let is_final = harmony_state == HarmonyChan::Final;
                            if let Some(idx) = harmony_buf.find("<|end|>") {
                                let body: String = harmony_buf.drain(..idx).collect();
                                harmony_buf.drain(.."<|end|>".len());
                                harmony_state = HarmonyChan::Header;
                                if !body.is_empty() {
                                    if is_final {
                                        let (safe, stop) = filter_stop(&mut withheld, &job.stops, body, false);
                                        matched = stop;
                                        if (!safe.is_empty() && !emit(Part::Text(safe))) || stop {
                                            return Ok(false);
                                        }
                                    } else if !emit(Part::Reasoning(body)) {
                                        return Ok(false);
                                    }
                                }
                            } else {
                                // Keep a short tail in case `<|end|>` is split across tokens.
                                let keep = if harmony_buf.contains('<') {
                                    harmony_buf.len() - harmony_buf.rfind('<').unwrap_or(0)
                                } else {
                                    0
                                };
                                let flush_len = harmony_buf.len().saturating_sub(keep.min(16));
                                if flush_len > 0 && harmony_buf.is_char_boundary(flush_len) {
                                    let chunk: String = harmony_buf.drain(..flush_len).collect();
                                    if is_final {
                                        let (safe, stop) = filter_stop(&mut withheld, &job.stops, chunk, false);
                                        matched = stop;
                                        if (!safe.is_empty() && !emit(Part::Text(safe))) || stop {
                                            return Ok(false);
                                        }
                                    } else if !emit(Part::Reasoning(chunk)) {
                                        return Ok(false);
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                return Ok(true);
            }
            let (safe, stop) = filter_stop(&mut withheld, &job.stops, text, false);
            matched = stop;
            Ok((safe.is_empty() || emit(Part::Text(safe))) && !stop)
    };
    let finish = match engine {
        QwenWorker::Q35(e) if has_images => {
            let proj_dim = e.vision.as_ref().map(|v| v.projection_dim).unwrap_or(0);
            let embeds_ref: Vec<(usize, &[f32])> = mm_inject
                .iter()
                .map(|&(kv, img_i, tok_i)| {
                    let off = tok_i * proj_dim;
                    (kv, &encoded_images[img_i].embeds[off..off + proj_dim])
                })
                .collect();
            e.generate_multimodal(
                &prompt, &embeds_ref, &mm_pos_3d, mm_delta, mm_key, mm_vision_end_pos, max, end_tokens, &mut sampler, &mut stats,
                || job.parts.is_closed(), emit_id,
            )?
        }
        QwenWorker::Q35(e) => e.generate(
            &prompt, checkpoint, max, end_tokens, &mut sampler, &mut stats,
            || job.parts.is_closed(), emit_id,
        )?,
        QwenWorker::Q4(generate, _, _) => {
            let ids = prompt.iter().map(|&v| u32::try_from(v)).collect::<std::result::Result<Vec<_>,_>>()?;
            let mm_embeds_owned: Vec<(usize, &[f32])> = if has_images {
                let proj_dim = encoded_images.first().map_or(2048, |e| e.embeds.len() / (e.grid_h * e.grid_w).max(1));
                mm_inject.iter().map(|&(kv, img_i, tok_i)| {
                    let off = tok_i * proj_dim;
                    (kv, &encoded_images[img_i].embeds[off..off + proj_dim])
                }).collect()
            } else { Vec::new() };
            let mm_input = has_images.then(|| crate::qwen4::forward::MultimodalInput {
                pos_3d: &mm_pos_3d,
                embeds: &mm_embeds_owned,
                mrope_delta: mm_delta,
                mm_key,
                vision_end_pos: mm_vision_end_pos,
            });
            let result = generate(ids, checkpoint, mm_input, max, &mut sampler, &mut |token| {
                if job.parts.is_closed() { return Ok(false); }
                if let Some(id) = token { emit_id(id) } else { Ok(true) }
            })?;
            if result.finish == "cancelled" && !matched {
                eprintln!("QWEN4_DISCONNECT emitted={count} prompt_ms={:.2} decode_ms={:.2}",
                          result.prompt.as_secs_f64()*1000., result.decode.as_secs_f64()*1000.);
            }
            stats.cache_n = result.cache_n;
            stats.prompt = result.prompt;
            stats.predicted = result.decode;
            (result.finish != "cancelled").then_some(result.finish)
        }
        QwenWorker::Std(e) => {
            let (generated, s) = e.generate(
                &prompt,
                max,
                end_tokens,
                &mut sampler,
                || job.parts.is_closed(),
                emit_id,
            )?;
            stats = s;
            if job.parts.is_closed() {
                None
            } else if generated.len() < max && !matched {
                Some("eog")
            } else {
                Some("length")
            }
        }
    };
    if let Some(ids)=trace {
        eprintln!("QWEN_SAMPLE_IDS {ids:?}");
        if std::env::var("QWEN_TRACE_PROMPT_IDS").as_deref()==Ok("1") {
            eprintln!("QWEN_PROMPT_IDS {prompt:?}");
        }
    }
    let timings = GenerationTimings {
        // Both Qwen engines select the first ID before starting the decode timer.
        first_in_prompt: true,
        cache_n: stats.cache_n,
        prompt: stats.prompt,
        predicted: stats.predicted,
    };
    if finish.is_some() || matched {
        if is_gpt_oss && !matched {
            let tail = take_text(&mut pending, true);
            if !tail.is_empty() {
                harmony_buf.push_str(&tail);
            }
            if !harmony_buf.is_empty() {
                match harmony_state {
                    HarmonyChan::Final => {
                        let (safe, _) = filter_stop(&mut withheld, &job.stops, std::mem::take(&mut harmony_buf), true);
                        if !safe.is_empty() && !emit(Part::Text(safe)) {
                            return Ok(());
                        }
                    }
                    HarmonyChan::Analysis => {
                        if !emit(Part::Reasoning(std::mem::take(&mut harmony_buf))) {
                            return Ok(());
                        }
                    }
                    HarmonyChan::Header => {}
                }
            }
        }
        let (text, last_stop) = if matched || is_gpt_oss {
            (String::new(), false)
        } else {
            filter_stop(&mut withheld, &job.stops, take_text(&mut pending, true), true)
        };
        if !text.is_empty() && !emit(Part::Text(text)) {
            return Ok(());
        }
        let reason = if finish == Some("eog") || matched || last_stop { "stop" } else { "length" };
        if emit(Part::Finished { reason, count, timings }) && job.request.stream {
            if job.request.stream_options.is_some_and(|v| v.include_usage) {
                emit(Part::Usage { count, timings });
            }
            emit(Part::Done);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_std_transformer_worker(
    bin: PathBuf,
    model: PathBuf,
    context: usize,
    vocab_size: usize,
    architecture: String,
    chat_template: Option<String>,
    mut receiver: mpsc::Receiver<Job>,
    ready: oneshot::Sender<std::result::Result<(), String>>,
) {
    let startup = || -> Result<_> {
        let t0 = std::time::Instant::now();
        let v_bin = bin.clone();
        let v_model = model.clone();
        let arch_bg = architecture.clone();
        let vocab_bg = std::thread::spawn(move || {
            timed("vocab_ms", || {
                Vocabulary::load(&v_bin, &v_model, context, vocab_size, arch_bg, chat_template)
            })
            .map_err(|e| e.to_string())
        });
        let engine = crate::std_transformer::StdEngine::load(&bin, &model, context)?;
        let end_tokens = timed("gguf_open_ms", || GgufModel::open_any(&model))?.end_tokens()?;
        let wait = std::time::Instant::now();
        let vocab = vocab_bg
            .join()
            .map_err(|_| "vocabulary loader thread panicked")?
            .map_err(std::io::Error::other)?;
        startup::add("vocab_wait_ms", wait.elapsed());
        eprintln!(
            "STARTUP_STD_TRANSFORMER arch={} engine_ms={:.1} total_ms={:.1}",
            architecture,
            engine.load_ms,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok((engine, end_tokens, vocab))
    };
    let (mut engine, end_tokens, vocab) = match startup() {
        Ok(s) => s,
        Err(e) => {
            let _ = ready.send(Err(e.to_string()));
            return;
        }
    };
    let shard_paths = crate::compat::resolve_shard_paths_pub(&model)
        .unwrap_or_else(|| vec![model.clone()]);
    let std_fp = crate::kv_disk_cache::compute_fingerprint(
        &architecture,
        &shard_paths,
        None,
        &format!("std-v1-ctx{context}"),
    );
    engine.set_disk_cache(crate::kv_disk_cache::KvDiskCache::from_env(std_fp));
    if ready.send(Ok(())).is_err() {
        return;
    }
    let mut piece_table = None;
    while let Some(job) = receiver.blocking_recv() {
        if job.parts.is_closed() {
            continue;
        }
        let parts = job.parts.clone();
        match infer_qwen(QwenWorker::Std(&mut engine), &vocab, &end_tokens, &mut piece_table, job) {
            Ok(()) => engine.maybe_persist_active(),
            Err(e) => {
                engine.invalidate_active_cache();
                eprintln!("StdTransformer inference failed: {e}");
                let _ = parts.blocking_send(Part::Error(e.to_string()));
            }
        }
    }
    engine.maybe_persist_active();
}

/// Inference worker loop for Qwen Dense and MoE GGUFs (native HIP engine + llama.dll vocabulary).
#[allow(clippy::too_many_arguments)]
fn run_qwen_worker(
    bin: PathBuf,
    model: PathBuf,
    draft: Option<PathBuf>,
    mmproj: Option<PathBuf>,
    context: usize,
    vocab_size: usize,
    architecture: String,
    chat_template: Option<String>,
    mut receiver: mpsc::Receiver<Job>,
    ready: oneshot::Sender<std::result::Result<(), String>>,
) {
    let startup = || -> Result<_> {
        let t0 = std::time::Instant::now();
        let v_bin = bin.clone();
        let v_model = model.clone();
        let vocab_bg = std::thread::spawn(move || {
            timed("vocab_ms",||Vocabulary::load(&v_bin, &v_model, context, vocab_size, architecture, chat_template))
                .map_err(|e| e.to_string())
        });
        let mut engine = crate::qwen35::Qwen35Engine::load(&bin, &model, context, 4)?;
        if let Some(path)=draft.as_ref() { timed("draft_load_ms",||startup::draft(||engine.preload_dflash(&model,path)))?; startup::set("dflash2",true); }
        if let Some(path)=mmproj { timed("vision_load_ms",||engine.load_vision(&path))?; startup::set("vision",true); }
        let q35_fp = crate::kv_disk_cache::compute_fingerprint(
            "qwen35",
            std::slice::from_ref(&model),
            draft.as_deref(),
            &engine.mode_tag(),
        );
        engine.set_disk_cache(crate::kv_disk_cache::KvDiskCache::from_env(q35_fp));
        if std::env::var("QWEN_SAMPLE_CHECK").as_deref()==Ok("1"){engine.check_sampling()?;}
        let end_tokens = timed("gguf_open_ms",||GgufModel::open_any(&model))?.end_tokens()?;
        let wait=std::time::Instant::now();
        let vocab = vocab_bg
            .join()
            .map_err(|_| "vocabulary loader thread panicked")?
            .map_err(std::io::Error::other)?;
        startup::add("vocab_wait_ms",wait.elapsed());
        eprintln!(
            "STARTUP_QWEN35 engine_ms={:.1} total_ms={:.1}",
            engine.load_ms,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok((engine, end_tokens, vocab))
    };
    let (mut engine, end_tokens, vocab) = match startup() {
        Ok(s) => s,
        Err(e) => {
            let _ = ready.send(Err(e.to_string()));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    let mut piece_table = None;
    while let Some(job) = receiver.blocking_recv() {
        if job.parts.is_closed() {
            continue;
        }
        let parts = job.parts.clone();
        if let Err(e) = infer_qwen(QwenWorker::Q35(&mut engine), &vocab, &end_tokens, &mut piece_table, job) {
            engine.invalidate_session();
            eprintln!("Qwen35 inference failed: {e}");
            let _ = parts.blocking_send(Part::Error(e.to_string()));
        } else {
            engine.maybe_persist_active();
        }
    }
    engine.flush_active_to_disk();
}


fn run_qwen4_worker(
    bin: PathBuf,
    model: PathBuf,
    draft: Option<PathBuf>,
    mmproj: Option<PathBuf>,
    context: usize,
    mut receiver: mpsc::Receiver<Job>,
    ready: oneshot::Sender<std::result::Result<(), String>>,
) {
    let mut ready = Some(ready);
    let run = || -> Result<()> {
        let boot = std::time::Instant::now();
        let name = model.file_name().and_then(|v| v.to_str())
            .and_then(|s| s.strip_suffix("-00001-of-00002.gguf"))
            .ok_or("Qwen4 requires the first -00001-of-00002.gguf shard")?;
        let second = model.with_file_name(format!("{name}-00002-of-00002.gguf"));
        let first = timed("gguf_open_ms",||GgufModel::open_any(&model))?;
        let ends = first.end_tokens()?;
        let vocab = timed("vocab_ms",||Vocabulary::load(&bin, &model, context, first.vocab_size(),
            first.architecture().to_owned(), first.chat_template().map(str::to_owned)))?;
        drop(first);
        crate::qwen4::forward::with_engine(bin, &[model, second], context, true, draft, mmproj, boot, |generate, mut encode_img| {
            eprintln!("STARTUP_QWEN4 ctx={context} total_ms={:.1}", boot.elapsed().as_secs_f64()*1000.);
            if ready.take().unwrap().send(Ok(())).is_err() { return Ok(()); }
            let mut piece_table = None;
            while let Some(job) = receiver.blocking_recv() {
                if job.parts.is_closed() { continue; }
                let parts = job.parts.clone();
                if let Err(e) = infer_qwen(QwenWorker::Q4(generate, encode_img.as_deref_mut(), context), &vocab, &ends, &mut piece_table, job) {
                    eprintln!("Qwen4 inference failed: {e}");
                    let _ = parts.blocking_send(Part::Error(e.to_string()));
                }
            }
            Ok(())
        })
    };
    if let Err(e) = run() {
        if let Some(tx) = ready { let _ = tx.send(Err(e.to_string())); }
        else { eprintln!("Qwen4 worker failed: {e}"); }
    }
}

fn parse_atem_messages(raw: &[Value]) -> Result<(Vec<crate::muse_glimmer::atem::AtemMessage>, Vec<String>)> {
    use crate::muse_glimmer::atem::{AtemMessage, AtemToolCall};
    let mut out = Vec::with_capacity(raw.len());
    let mut all_images = Vec::new();
    let mut id_to_name: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for v in raw {
        let role = v.get("role").and_then(Value::as_str).ok_or("message missing role")?.to_owned();
        let (content, mut imgs) = match v.get("content") {
            Some(val) => super::tokenizer::parse_content_value(val).map_err(std::io::Error::other)?,
            None => (String::new(), Vec::new()),
        };
        all_images.append(&mut imgs);
        let reasoning = v.get("reasoning_content").and_then(Value::as_str).map(str::to_owned);
        let mut name = v.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned);
        let tool_call_id = v.get("tool_call_id").and_then(Value::as_str).map(str::to_owned);
        if role == "tool" && name.is_none() {
            if let Some(tid) = tool_call_id.as_deref() {
                if let Some(resolved) = id_to_name.get(tid) {
                    name = Some(resolved.clone());
                }
            }
        }
        let mut tool_calls = Vec::new();
        if let Some(arr) = v.get("tool_calls").and_then(Value::as_array) {
            for tc in arr {
                let func = tc.get("function").ok_or("tool_call missing function")?;
                let fname = func.get("name").and_then(Value::as_str).ok_or("tool_call missing name")?.to_owned();
                if let Some(cid) = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    id_to_name.insert(cid.to_owned(), fname.clone());
                }
                let args = match func.get("arguments") {
                    Some(Value::String(s)) if s.trim().is_empty() => json!({}),
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone())),
                    Some(Value::Null) | None => json!({}),
                    Some(other) => other.clone(),
                };
                tool_calls.push(AtemToolCall { name: fname, arguments: args });
            }
        }
        out.push(AtemMessage { role, content, reasoning, name, tool_call_id, tool_calls });
    }
    Ok((out, all_images))
}

fn infer_muse_glimmer(
    engine: &crate::muse_glimmer::MuseEngine,
    bpe: &super::tokenizer::qwen4_text::Text,
    prefix_pool: &mut crate::muse_glimmer::MusePrefixPool,
    piece_table: &mut Option<Arc<super::json_constraint::PieceTable>>,
    job: Job,
) -> Result<bool> {
    use crate::muse_glimmer::atem::{
        AtemEvent, AtemMessage, AtemStreamParser, EOS_ID, EOT_ID, ReasoningEffort, RenderOptions,
        forced_named_call_prefix, render_prompt,
    };
    let effort_raw = job
        .request
        .reasoning_effort
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            job.request
                .chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        });
    let explicit_no_think = effort_raw.is_some_and(|r| {
        matches!(r.trim().to_ascii_lowercase().as_str(), "none" | "off" | "disabled")
    }) || job
        .request
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool)
        == Some(false);
    let effort = match effort_raw {
        Some(raw) => match ReasoningEffort::parse(raw) {
            Ok(e) => e,
            Err(msg) => {
                let _ = job.ready.send(Err(msg));
                return Ok(false);
            }
        },
        None => {
            if explicit_no_think { ReasoningEffort::Low } else { ReasoningEffort::XHigh }
        }
    };
    let (mut messages, image_urls) = match parse_atem_messages(&job.request.messages) {
        Ok(m) => m,
        Err(e) => {
            let _ = job.ready.send(Err(e.to_string()));
            return Ok(false);
        }
    };
    let forced_tool = matches!(job.tool_choice, ToolChoice::Required | ToolChoice::Named(_));
    let need_json = !forced_tool
        && matches!(
            job.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. }
        );
    if !forced_tool {
        if let ResponseFormat::JsonSchema { name, schema } = &job.response_format {
            let note = format!(
                "Respond ONLY with a valid JSON value strictly matching the '{name}' JSON Schema:\n{schema}"
            );
            if let Some(first) = messages
                .first_mut()
                .filter(|m| m.role == "system" || m.role == "developer")
            {
                if !first.content.is_empty() {
                    first.content.push_str("\n\n");
                }
                first.content.push_str(&note);
            } else {
                messages.insert(
                    0,
                    AtemMessage {
                        role: "system".into(),
                        content: note,
                        reasoning: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: Vec::new(),
                    },
                );
            }
        }
    }
    let has_images = !image_urls.is_empty();
    let tools = job.plan.tools.as_slice();
    let opts = RenderOptions {
        effort,
        tools,
        add_generation_prompt: true,
        ..RenderOptions::default()
    };
    let mut prompt_text = render_prompt(&messages, &opts);
    let mut parser_prefill: Option<String> = None;
    let mut multi_tool_names: Option<Vec<String>> = None;
    let mut json_wait_marker: Option<&'static [u8]> = Some(b"to=user<|message|>");
    if forced_tool {
        let single_name: Option<String> = match &job.tool_choice {
            ToolChoice::Named(name) => Some(name.clone()),
            ToolChoice::Required if job.plan.tools.len() == 1 => job.plan.tools[0]["function"]["name"]
                .as_str()
                .map(str::to_owned),
            _ => None,
        };
        if let Some(name) = single_name {
            let prefix = forced_named_call_prefix(&name);
            prompt_text.push_str(&prefix);
            parser_prefill = Some(prefix);
        } else {
            let names: Vec<String> = job
                .plan
                .tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
                .collect();
            prompt_text.push_str(" to=");
            parser_prefill = Some(" to=".to_owned());
            multi_tool_names = Some(names);
        }
    } else if need_json && explicit_no_think {
        let direct = " to=user<|message|>";
        prompt_text.push_str(direct);
        parser_prefill = Some(direct.to_owned());
        json_wait_marker = None;
    }

    let mut mm_embeds: std::collections::HashMap<usize, Vec<f32>> = std::collections::HashMap::new();
    let (prompt_usize, mm_key) = if has_images {
        if engine.vision.is_none() {
            let _ = job.ready.send(Err("Image input requires a paired mmproj GGUF placed beside the Muse Glimmer model".into()));
            return Ok(false);
        }
        let mut encoded = Vec::with_capacity(image_urls.len());
        let mut img_hashes = Vec::with_capacity(image_urls.len());
        for url in &image_urls {
            let raw = match crate::vision::image::decode_data_url(url) {
                Ok(b) => b,
                Err(e) => { let _ = job.ready.send(Err(e.to_string())); return Ok(false); }
            };
            img_hashes.push(crate::vision::cache::hash_bytes("muse_glimmer:6656", &raw));
            let enc = match crate::vision::cache::get_or_encode("muse_glimmer:6656", &raw, || {
                let rgb = crate::vision::image::decode_image_bytes(&raw)?;
                engine.encode_image(&rgb).map_err(|err| err.to_string().into())
            }) {
                Ok(v) => v,
                Err(e) => { let _ = job.ready.send(Err(e.to_string())); return Ok(false); }
            };
            encoded.push(enc);
        }
        let segments: Vec<&str> = prompt_text.split(super::tokenizer::IMAGE_MARKER).collect();
        if segments.len() != encoded.len() + 1 {
            let _ = job.ready.send(Err("image marker mismatch in Muse Glimmer prompt".into()));
            return Ok(false);
        }
        let mut ids = Vec::new();
        let mut mm_entries = Vec::with_capacity(encoded.len());
        for (seg_idx, seg) in segments.iter().enumerate() {
            let tok_res = if seg_idx == 0 {
                bpe.encode_with_bos(seg, true).map(|v| ids.extend(v))
            } else {
                bpe.append(&mut ids, seg, true)
            };
            if let Err(e) = tok_res {
                let _ = job.ready.send(Err(e.to_string()));
                return Ok(false);
            }
            if seg_idx < encoded.len() {
                if let Err(e) = bpe.append(&mut ids, "<|image_start|>", true) {
                    let _ = job.ready.send(Err(e.to_string()));
                    return Ok(false);
                }
                let enc = &encoded[seg_idx];
                let n_out = enc.grid_h * enc.grid_w;
                let start_pos = ids.len();
                mm_entries.push((start_pos, n_out, img_hashes[seg_idx]));
                let proj_dim = engine.dims.d;
                for t in 0..n_out {
                    let pos = ids.len();
                    let off = t * proj_dim;
                    mm_embeds.insert(pos, enc.embeds[off..off + proj_dim].to_vec());
                    ids.push(0); // overwritten by visual embedding
                }
                if let Err(e) = bpe.append(&mut ids, "<|image_end|>", true) {
                    let _ = job.ready.send(Err(e.to_string()));
                    return Ok(false);
                }
            }
        }
        (ids, crate::vision::cache::mm_key(&mm_entries))
    } else {
        match bpe.encode_with_bos(&prompt_text, true) {
            Ok(ids) => (ids, 0u64),
            Err(e) => {
                let _ = job.ready.send(Err(e.to_string()));
                return Ok(false);
            }
        }
    };
    let prompt_ids: Vec<u32> = prompt_usize
        .iter()
        .map(|&v| u32::try_from(v))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let max = match generation_limit(engine.dims.max_pos, prompt_ids.len(), job.request.max_tokens, true) {
        Ok(n) => n,
        Err(msg) => {
            let _ = job.ready.send(Err(msg));
            return Ok(false);
        }
    };
    if job.ready.send(Ok(prompt_ids.len())).is_err() {
        return Ok(false);
    }

    // Multi-slot Host RAM Prefix KV cache reuse (0 extra GPU VRAM, SWA & DFlash ring safe).
    let t_prompt = std::time::Instant::now();
    let mut sampler = super::Sampler::with_config(super::SamplingConfig {
        temperature: job.request.temperature.unwrap_or(0.0),
        top_p: job.request.top_p.unwrap_or(1.0),
        top_k: job.request.top_k.unwrap_or(0),
        min_p: job.request.min_p.unwrap_or(0.0),
        presence_penalty: job.request.presence_penalty.unwrap_or(0.0),
        frequency_penalty: job.request.frequency_penalty.unwrap_or(0.0),
        repeat_penalty: job.request.repeat_penalty.unwrap_or(1.0),
        seed: job.request.seed,
    });
    if multi_tool_names.is_some() || need_json {
        let table = piece_table
            .get_or_insert_with(|| {
                super::json_constraint::PieceTable::build_with_controls(
                    bpe.vocab_size(),
                    vec![EOT_ID as usize, EOS_ID as usize],
                    |id, buf| {
                        bpe.decode_for_constraint(
                            id,
                            buf,
                            &[b"<|message|>", b"<|eom|>", b"<|start|>"],
                        )
                    },
                )
            })
            .clone();
        if let Some(names) = multi_tool_names {
            sampler.set_constraint(super::json_constraint::TokenConstraint::tool_name_with_suffix(
                table,
                &names,
                "<|message|>",
            ));
        } else if let ResponseFormat::JsonSchema { schema, .. } = &job.response_format {
            sampler.set_constraint(
                super::json_constraint::TokenConstraint::json_schema_with_marker(
                    table,
                    schema,
                    json_wait_marker,
                ),
            );
        } else {
            sampler.set_constraint(
                super::json_constraint::TokenConstraint::json_object_with_marker(
                    table,
                    json_wait_marker,
                ),
            );
        }
    }
    let cache_n = prefix_pool.checkout(engine, &prompt_ids, mm_key)?;
    let prefill_ok = if has_images {
        engine.prefill_multimodal_checked(&prompt_ids[cache_n..], cache_n, &mm_embeds, || {
            job.parts.is_closed()
        })?
    } else {
        let r_stride = if mm_key == 0 { prefix_pool.radix_stride() } else { 0 };
        engine.prefill_checked_with_radix(
            &prompt_ids[cache_n..],
            cache_n,
            true,
            r_stride,
            &mut |pos_end| prefix_pool.capture_radix_block(engine, &prompt_ids[..pos_end]),
            || job.parts.is_closed(),
        )?
    };
    if !prefill_ok || job.parts.is_closed() {
        engine.sync_hip()?;
        prefix_pool.invalidate_active();
        eprintln!(
            "MUSE_DISCONNECT prefill cache_n={cache_n} prompt_ms={:.2}",
            t_prompt.elapsed().as_secs_f64() * 1000.0
        );
        return Ok(false);
    }
    let mut cur = engine.sample(&mut sampler)?;
    let prompt_elapsed = t_prompt.elapsed();

    {
        let cached_tokens = prefix_pool.active_tokens_mut();
        cached_tokens.truncate(cache_n);
        cached_tokens.extend_from_slice(&prompt_ids[cache_n..]);
    }

    let send = |part: Part| job.parts.blocking_send(part).is_ok();
    let mut parser = AtemStreamParser::default();
    if let Some(prefill) = parser_prefill {
        let _ = parser.push(&prefill);
    }
    let allowed_names: Vec<String> = match &job.tool_choice {
        ToolChoice::Named(name) => vec![name.clone()],
        _ => job
            .plan
            .tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
            .collect(),
    };
    let mut pending = Vec::new();
    let mut withheld = String::new();
    let mut matched_stop = false;
    let mut tool_idx = 0usize;
    let mut count = 0usize;
    let mut finished_eog = false;

    let dispatch_events = |events: Vec<AtemEvent>,
                           withheld: &mut String,
                           matched_stop: &mut bool,
                           tool_idx: &mut usize|
     -> bool {
        for ev in events {
            match ev {
                AtemEvent::Reasoning(r) => {
                    if !r.is_empty() && !send(Part::Reasoning(r)) {
                        return false;
                    }
                }
                AtemEvent::Content(c) => {
                    let (safe, stop) = filter_stop(withheld, &job.stops, c, false);
                    *matched_stop = stop;
                    if !safe.is_empty() && !send(Part::Text(safe)) {
                        return false;
                    }
                    if stop {
                        return false;
                    }
                }
                AtemEvent::ToolCall(tc) => {
                    if !allowed_names.is_empty() && !allowed_names.iter().any(|a| a == &tc.name) {
                        continue;
                    }
                    if !job.plan.parallel && *tool_idx >= 1 {
                        continue;
                    }
                    let idx = *tool_idx;
                    *tool_idx += 1;
                    let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                    let call = json!({
                        "id": format!("call_mg_{}_{idx}", job.req_seq),
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": if job.request.stream { "" } else { &args_str }
                        }
                    });
                    if !send(Part::Call(idx, call)) {
                        return false;
                    }
                    if job.request.stream && !send(Part::Arguments(idx, json!(args_str))) {
                        return false;
                    }
                }
            }
        }
        true
    };

    let emit_tok = |tok: u32,
                        pending: &mut Vec<u8>,
                        parser: &mut AtemStreamParser,
                        withheld: &mut String,
                        matched_stop: &mut bool,
                        tool_idx: &mut usize,
                        count: &mut usize,
                        finished_eog: &mut bool|
     -> Result<bool> {
        *count += 1;
        if tok == EOS_ID || tok == EOT_ID {
            *finished_eog = true;
            return Ok(false);
        }
        bpe.decode(tok as usize, pending, true)?;
        let piece = take_text(pending, false);
        if !piece.is_empty() {
            let events = parser.push(&piece);
            if !dispatch_events(events, withheld, matched_stop, tool_idx) {
                return Ok(false);
            }
        }
        Ok(true)
    };

    let end_tokens = [EOS_ID, EOT_ID];
    let t_dec = std::time::Instant::now();
    {
        let cached_tokens = prefix_pool.active_tokens_mut();
        if !job.parts.is_closed()
            && emit_tok(
                cur,
                &mut pending,
                &mut parser,
                &mut withheld,
                &mut matched_stop,
                &mut tool_idx,
                &mut count,
                &mut finished_eog,
            )?
        {
            let mut pos = prompt_ids.len();
            let gen_start_idx = cached_tokens.len();
            if engine.phase29b_suffix && !has_images {
                let mut sc = engine.suffix_cache.borrow_mut();
                sc.push_boundary();
                sc.push_slice(&prompt_ids);
            }
            let dflash_sample = std::env::var("MUSE_DFLASH_SAMPLE").as_deref() != Ok("0");
            if engine.draft.is_some() && (sampler.zero_temperature() || dflash_sample) {
                let df = engine.draft.as_ref().unwrap();
                let fb_enabled = std::env::var("MUSE_DFLASH_FALLBACK").as_deref() != Ok("0");
                let lookup_enabled = !has_images && std::env::var("MUSE_LOOKUP").as_deref() == Ok("1");
                let p26e_lookup = !has_images && engine.phase26e_lookup;
                let p29b_suffix = !has_images && engine.phase29b_suffix;
                let p31_adapt_temp = engine.phase31_adapt_temp;
                let p31_tts = !has_images && engine.phase31_tts;
                let p31_saguaro = !has_images && engine.phase31_saguaro;
                let mut temp_ctrl = crate::suffix_cache::AdaptiveTempCtrl::new(engine.p29a_temp_scale);
                let mut suffix_guard = crate::suffix_cache::SuffixGuard::new();
                let tree_enabled = std::env::var("MUSE_TREE").as_deref() == Ok("1");
                let adaptive_blk = std::env::var("MUSE_ADAPTIVE_BLOCK").as_deref() != Ok("0");
                let df_stats = std::env::var("MUSE_DFLASH_STATS").as_deref() == Ok("1");
                let mut df_rounds = 0usize;
                let mut df_accepted = 0usize;
                let mut df_standalone = 0usize;
                let mut df_round_ms = 0.0f64;
                let mut df_lookup_hits = 0usize;
                let mut df_lookup_accepted = 0usize;
                let mut df_tree_splits = 0usize;
                let mut df_branch_b_wins = 0usize;
                let mut df_branch_b_accepted = 0usize;
                let mut pl_cooldown = 0usize;
                let mut pl_next_cooldown = 4usize;
                let mut df_used_seq: Vec<usize> = Vec::new();
                let mut fallback = crate::muse_glimmer::dflash::MuseFallback::new_for_mode(fb_enabled, engine.phase27_fa_wmma);
                while count < max && !finished_eog && !matched_stop && !job.parts.is_closed() {
                    let remaining = max - count;
                    let cpu_filtered = sampler.has_cpu_filters();
                    if cpu_filtered
                        || fallback.in_cooldown()
                        || remaining == 1
                        || pos + df.block > engine.dims.max_pos
                    {
                        engine.forward_token(cur, pos, true)?;
                        cached_tokens.push(cur);
                        cur = engine.sample(&mut sampler)?;
                        let keep_going = emit_tok(cur, &mut pending, &mut parser, &mut withheld, &mut matched_stop, &mut tool_idx, &mut count, &mut finished_eog)?;
                        if keep_going && count < max && pos + 1 < engine.dims.max_pos {
                            df.inject(engine, pos, 1)?;
                        }
                        pos += 1;
                        df_standalone += 1;
                        if !cpu_filtered {
                            fallback.step_standalone();
                        }
                        if !keep_going {
                            break;
                        }
                        continue;
                    }
                    let r_start = std::time::Instant::now();
                    let _ = engine.take_graph_captured();
                    let vm = if sampler.greedy() && !tree_enabled {
                        engine.ddtree_verify_width(pos, remaining, &fallback, adaptive_blk)
                    } else {
                        let raw_vm = fallback.verify_block(pos, df.block, remaining, adaptive_blk);
                        if engine.need_512_split() && pos < 512 && pos + raw_vm > 512 {
                            512 - pos
                        } else {
                            raw_vm
                        }
                    };
                    let mut lookup_used = false;
                    let mut suffix_used = false;
                    let (committed, used) = if sampler.greedy() && !tree_enabled {
                        // Phase 29-B Cross-Turn SuffixDecoding (zero-VRAM session ring + exponential backoff)
                        // and opt-in Prompt Lookup: on hit (m=8 or m=16), skip DFlash2 draft (-3.5 ms) and
                        // verify directly via Verify HIP Graph (100% 0-bit exact).
                        let suffix_hit = if p29b_suffix && !lookup_enabled && suffix_guard.ready() && vm >= 8 {
                            let max_c = vm.min(crate::muse_glimmer::dflash::DRAFT_BLOCK_MAX).saturating_sub(1);
                            engine
                                .suffix_cache
                                .borrow()
                                .query(cached_tokens, cur, engine.p29b_suffix_min, 7, max_c)
                                .map(|m| {
                                    let snap = if max_c >= 15 && m.cont.len() >= 15 { 15 } else { 7 };
                                    m.cont[..snap].to_vec()
                                })
                        } else {
                            None
                        };
                        let lookup_hit = if suffix_hit.is_some() {
                            suffix_used = true;
                            suffix_hit
                        } else if (lookup_enabled || p26e_lookup) && pl_cooldown == 0 && vm >= 8 {
                            let lu_max = vm.min(crate::muse_glimmer::dflash::DRAFT_BLOCK_MAX).saturating_sub(1);
                            if lookup_enabled {
                                crate::muse_glimmer::dflash::prompt_lookup_propose(
                                    cached_tokens,
                                    cur,
                                    lu_max,
                                )
                            } else {
                                crate::muse_glimmer::dflash::prompt_lookup_propose_strict(
                                    cached_tokens,
                                    cur,
                                    lu_max,
                                )
                            }
                        } else {
                            None
                        };
                        if let Some(lu) = lookup_hit {
                            lookup_used = true;
                            let mut inputs = Vec::with_capacity(1 + lu.len());
                            inputs.push(cur);
                            inputs.extend_from_slice(&lu);
                            let verified = engine.verify_batch(&inputs, pos)?;
                            let used = crate::muse_glimmer::dflash::committed_count(&inputs, &verified, &end_tokens);
                            cached_tokens.extend_from_slice(&inputs[..used]);
                            (verified[..used].to_vec(), used)
                        } else if engine.phase29a_ddtree {
                            let dyn_temp = if p31_adapt_temp {
                                temp_ctrl.current_temp()
                            } else {
                                engine.p29a_temp_scale
                            };
                            let sag_hint = if p31_saguaro && vm >= 8 {
                                let mut h = engine.suffix_cache.borrow().query_saguaro_short(cached_tokens, cur, 5, 5);
                                if h.match_len >= 5 {
                                    h.len = h.len.min(h.match_len.saturating_sub(2)).min(5);
                                } else {
                                    h.len = 0;
                                }
                                h
                            } else {
                                crate::suffix_cache::SaguaroHint::default()
                            };
                            let tts_hint = if p31_tts {
                                engine.tts_table.borrow().query(cached_tokens.last().copied(), cur)
                            } else {
                                crate::suffix_cache::TtsHint::default()
                            };
                            let (tokens, parents, verified, is_tree) =
                                engine.propose_and_verify_ddtree_p31(df, vm, pos, cur, dyn_temp, sag_hint, tts_hint)?;
                            if is_tree {
                                df_tree_splits += 1;
                            }
                            let (committed, path_nodes, needs_compact) =
                                crate::muse_glimmer::dflash::commit_ddtree(
                                    &tokens,
                                    &parents,
                                    &verified,
                                    &end_tokens,
                                    remaining,
                                );
                            let used = committed.len();
                            if p31_adapt_temp {
                                temp_ctrl.observe(used);
                            }
                            if p31_tts && used > 0 {
                                let mut tts_tbl = engine.tts_table.borrow_mut();
                                let mut prev_tok = cached_tokens.last().copied();
                                for step in 0..used {
                                    let node = path_nodes[step];
                                    let anc = tokens[node];
                                    let tgt = committed[step];
                                    let rej = if step + 1 == used {
                                        // First child of `node` in DDTree was the highest-priority draft guess that missed.
                                        parents
                                            .iter()
                                            .enumerate()
                                            .skip(node + 1)
                                            .find_map(|(c, &p)| (p == node as i32 && tokens[c] != tgt).then_some(tokens[c]))
                                    } else {
                                        None
                                    };
                                    tts_tbl.observe(prev_tok, anc, tgt, rej);
                                    prev_tok = Some(anc);
                                }
                            }
                            if needs_compact {
                                df_branch_b_wins += 1;
                                df_branch_b_accepted += used.saturating_sub(1);
                                engine.compact_tree_state(pos, &path_nodes)?;
                            }
                            for &pn in &path_nodes {
                                cached_tokens.push(tokens[pn]);
                            }
                            (committed, used)
                        } else {
                            let (proposals, verified, cur_split) = engine.propose_and_verify_from_dev(df, vm, pos, cur)?;
                            if cur_split > 0 {
                                df_tree_splits += 1;
                            }
                            let (committed, path_nodes, branch_b_won) =
                                crate::muse_glimmer::dflash::commit_split_tree(
                                    &proposals,
                                    &verified,
                                    cur_split,
                                    &end_tokens,
                                    vm,
                                );
                            let used = committed.len();
                            if branch_b_won {
                                df_branch_b_wins += 1;
                                df_branch_b_accepted += used.saturating_sub(1);
                                engine.compact_tree_state(pos, &path_nodes)?;
                            }
                            for &pn in &path_nodes {
                                cached_tokens.push(if pn == 0 { cur } else { proposals[pn - 1] });
                            }
                            (committed, used)
                        }
                    } else if sampler.greedy() {
                        let tree = if lookup_enabled && pl_cooldown == 0 && vm >= 8 {
                            if let Some(lu) = crate::muse_glimmer::dflash::prompt_lookup_propose(cached_tokens, cur, vm.saturating_sub(1)) {
                                lookup_used = true;
                                crate::muse_glimmer::dflash::DraftTree::linear(cur, &lu, vm)
                            } else if tree_enabled && fallback.prefer_tree() {
                                df.propose_tree(engine, pos, cur, vm)?
                            } else {
                                let proposals = df.propose(engine, pos, cur)?;
                                crate::muse_glimmer::dflash::DraftTree::linear(cur, &proposals, vm)
                            }
                        } else if tree_enabled && fallback.prefer_tree() {
                            df.propose_tree(engine, pos, cur, vm)?
                        } else {
                            let proposals = df.propose(engine, pos, cur)?;
                            crate::muse_glimmer::dflash::DraftTree::linear(cur, &proposals, vm)
                        };
                        let verified = engine.verify_tree(&tree, pos)?;
                        let (committed, path_nodes) = tree.commit(&verified, &end_tokens, vm);
                        let used = committed.len();
                        if !tree.is_linear {
                            engine.compact_tree_state(pos, &path_nodes)?;
                        }
                        for &pn in &path_nodes {
                            cached_tokens.push(tree.tokens[pn]);
                        }
                        (committed, used)
                    } else {
                        // Phase 23-A: Fused Propose+Verify Sample HIP Graph + GPU certified 0-TVD sampling.
                        let (inputs, committed) = engine.propose_and_verify_sample_from_dev(
                            df,
                            vm,
                            pos,
                            cur,
                            &mut sampler,
                            &end_tokens,
                        )?;
                        let used = committed.len();
                        cached_tokens.extend_from_slice(&inputs[..used]);
                        (committed, used)
                    };
                    if suffix_used {
                        df_lookup_hits += 1;
                        df_lookup_accepted += used.saturating_sub(1);
                        suffix_guard.observe_suffix(used, 3, 7);
                    } else {
                        suffix_guard.step_non_suffix();
                        if lookup_used {
                            df_lookup_hits += 1;
                            df_lookup_accepted += used.saturating_sub(1);
                            let min_useful = if p26e_lookup && !lookup_enabled {
                                4usize
                            } else {
                                (fallback.ema_used() * 0.65).floor().max(2.0) as usize
                            };
                            if used <= min_useful {
                                pl_cooldown = pl_next_cooldown;
                                pl_next_cooldown = (pl_next_cooldown * 2).min(16);
                            } else if used >= 8 || (!p26e_lookup && used >= 5) {
                                pl_next_cooldown = 4;
                            }
                        } else if pl_cooldown > 0 {
                            pl_cooldown -= 1;
                        }
                    }
                    let mut keep_going = true;
                    for &tok in &committed {
                        cur = tok;
                        if !emit_tok(tok, &mut pending, &mut parser, &mut withheld, &mut matched_stop, &mut tool_idx, &mut count, &mut finished_eog)? {
                            keep_going = false;
                            break;
                        }
                    }
                    df.inject(engine, pos, used)?;
                    pos += used;
                    let r_ms = r_start.elapsed().as_secs_f64() * 1000.0;
                    df_rounds += 1;
                    df_accepted += used.saturating_sub(1);
                    df_round_ms += r_ms;
                    if df_stats {
                        df_used_seq.push(used);
                    }
                    if !keep_going {
                        break;
                    }
                    if !engine.take_graph_captured() {
                        let _ = fallback.observe(used, r_ms, pos);
                    }
                }
                if df_stats {
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "event": "muse_dflash",
                            "prompt_n": prompt_ids.len(),
                            "cache_n": cache_n,
                            "rounds": df_rounds,
                            "accepted": df_accepted,
                            "standalone": df_standalone,
                            "lookup_hits": df_lookup_hits,
                            "lookup_accepted": df_lookup_accepted,
                            "tree_splits": df_tree_splits,
                            "branch_b_wins": df_branch_b_wins,
                            "branch_b_accepted": df_branch_b_accepted,
                            "round_ms": (df_round_ms * 100.0).round() / 100.0,
                            "ms_per_round": if df_rounds > 0 { ((df_round_ms / df_rounds as f64) * 100.0).round() / 100.0 } else { 0.0 },
                            "mean_used": if df_rounds > 0 { (((df_accepted + df_rounds) as f64 / df_rounds as f64) * 1000.0).round() / 1000.0 } else { 0.0 },
                            "fallback": fallback.ever_triggered(),
                            "used_seq": df_used_seq,
                        })
                    );
                }
                if p29b_suffix && cached_tokens.len() > gen_start_idx {
                    let mut sc = engine.suffix_cache.borrow_mut();
                    sc.push_slice(&cached_tokens[gen_start_idx..]);
                    sc.push_boundary();
                }
            } else {
                while count < max && !finished_eog && !matched_stop && !job.parts.is_closed() {
                    engine.forward_token(cur, pos, true)?;
                    cached_tokens.push(cur);
                    cur = engine.sample(&mut sampler)?;
                    pos += 1;
                    if !emit_tok(cur, &mut pending, &mut parser, &mut withheld, &mut matched_stop, &mut tool_idx, &mut count, &mut finished_eog)? {
                        break;
                    }
                }
            }
        }
    }
    let decode_elapsed = t_dec.elapsed();

    if job.parts.is_closed() {
        engine.sync_hip()?;
        prefix_pool.invalidate_active();
        eprintln!(
            "MUSE_DISCONNECT decode emitted={count} prompt_ms={:.2} decode_ms={:.2}",
            prompt_elapsed.as_secs_f64() * 1000.0,
            decode_elapsed.as_secs_f64() * 1000.0
        );
        return Ok(false);
    }

    let tail_utf8 = take_text(&mut pending, true);
    if !tail_utf8.is_empty() && !matched_stop {
        let events = parser.push(&tail_utf8);
        let _ = dispatch_events(events, &mut withheld, &mut matched_stop, &mut tool_idx);
    }
    if !matched_stop {
        let events = parser.finish();
        let _ = dispatch_events(events, &mut withheld, &mut matched_stop, &mut tool_idx);
    }
    let (final_text, last_stop) = if matched_stop {
        (String::new(), false)
    } else {
        filter_stop(&mut withheld, &job.stops, String::new(), true)
    };
    if !final_text.is_empty() {
        let _ = send(Part::Text(final_text));
    }
    let reason = if tool_idx > 0 {
        "tool_calls"
    } else if finished_eog || matched_stop || last_stop {
        "stop"
    } else {
        "length"
    };
    let timings = GenerationTimings {
        first_in_prompt: true,
        cache_n,
        prompt: prompt_elapsed,
        predicted: decode_elapsed,
    };
    if send(Part::Finished { reason, count, timings }) && job.request.stream {
        if job.request.stream_options.as_ref().is_some_and(|v| v.include_usage) {
            let _ = send(Part::Usage { count, timings });
        }
        let _ = send(Part::Done);
    }
    Ok(true)
}

fn run_muse_glimmer_worker(
    bin: PathBuf,
    model: PathBuf,
    draft: Option<PathBuf>,
    mmproj: Option<PathBuf>,
    context: usize,
    vocab_size: usize,
    mut receiver: mpsc::Receiver<Job>,
    ready: oneshot::Sender<std::result::Result<(), String>>,
) {
    let mut ready = Some(ready);
    let run = || -> Result<()> {
        let boot = std::time::Instant::now();
        let m_bg = model.clone();
        let bpe_bg = std::thread::spawn(move || {
            timed("vocab_ms", || {
                super::tokenizer::qwen4_text::Text::load_muse_glimmer(&m_bg, vocab_size)
            })
            .map_err(|e| e.to_string())
        });
        let mut engine = crate::muse_glimmer::MuseEngine::load_with_draft(&bin, &model, draft.as_deref(), context)?;
        if let Some(path) = mmproj {
            timed("vision_load_ms", || engine.load_vision(&path))?;
            startup::set("vision", true);
        }
        startup::set("prefill_mode", if engine.wmma_prefill { "fast" } else { "standard" });
        if engine.draft.is_some() {
            startup::set("dflash2", true);
        }
        let bpe = bpe_bg
            .join()
            .map_err(|_| "Muse Glimmer tokenizer thread panicked")?
            .map_err(std::io::Error::other)?;
        eprintln!(
            "STARTUP_MUSE_GLIMMER ctx={context} dflash={} total_ms={:.1}",
            usize::from(engine.draft.is_some()),
            boot.elapsed().as_secs_f64() * 1000.0
        );
        if ready.take().unwrap().send(Ok(())).is_err() {
            return Ok(());
        }
        let muse_mode_tag = format!(
            "wmma={}|df={}|swa={}",
            engine.wmma_prefill,
            engine.draft.is_some(),
            engine.dims.swa_window
        );
        let muse_fp = crate::kv_disk_cache::compute_fingerprint(
            "muse-glimmer",
            std::slice::from_ref(&model),
            draft.as_deref(),
            &muse_mode_tag,
        );
        let mut prefix_pool = crate::muse_glimmer::MusePrefixPool::from_env_with_disk(
            crate::kv_disk_cache::KvDiskCache::from_env(muse_fp),
            engine.prefill_chunk,
        );
        let mut piece_table = None;
        while let Some(job) = receiver.blocking_recv() {
            if job.parts.is_closed() {
                continue;
            }
            let parts = job.parts.clone();
            match infer_muse_glimmer(&engine, &bpe, &mut prefix_pool, &mut piece_table, job) {
                Ok(true) => prefix_pool.maybe_persist_active(&engine),
                Ok(false) => {}
                Err(e) => {
                    prefix_pool.invalidate_active();
                    eprintln!("Muse Glimmer inference failed: {e}");
                    let _ = parts.blocking_send(Part::Error(e.to_string()));
                }
            }
        }
        prefix_pool.flush_active_to_disk(&engine);
        Ok(())
    };
    if let Err(e) = run() {
        if let Some(tx) = ready {
            let _ = tx.send(Err(e.to_string()));
        } else {
            eprintln!("Muse Glimmer worker failed: {e}");
        }
    }
}
