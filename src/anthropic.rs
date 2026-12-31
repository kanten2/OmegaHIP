//! Anthropic Messages API (`/v1/messages`) compatibility adapter.
//! Translates Anthropic Messages requests/responses/SSE streams directly on top of
//! OmegaHIP's OpenAI-compatible router and standalone server without touching inference kernels.
use crate::{Shared, acquire, control, resolve_model};
use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::post,
};
use eventsource_stream::Eventsource;
use futures_util::{Stream, StreamExt, stream};
use serde_json::{Map, Value, json};
use std::{
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

static MSG_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

fn error_type_for_status(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ => "api_error",
    }
}

fn next_msg_id(raw: Option<&str>) -> String {
    if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        if s.starts_with("msg_") {
            return s.to_owned();
        }
        return format!("msg_{s}");
    }
    let seq = MSG_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("msg_omega_{seq}")
}

fn map_stop_reason(reason: Option<&str>) -> &'static str {
    match reason {
        Some("length") => "max_tokens",
        Some("tool_calls") | Some("function_call") => "tool_use",
        Some("stop_sequence") => "stop_sequence",
        _ => "end_turn",
    }
}

fn extract_text_blocks(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if item.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(t) = item.get("text").and_then(Value::as_str)
                {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn convert_image_block(block: &Value) -> Result<Value, String> {
    let source = block
        .get("source")
        .ok_or_else(|| "image block requires source".to_owned())?;
    let stype = source.get("type").and_then(Value::as_str).unwrap_or("");
    if stype == "base64" {
        let media = source
            .get("media_type")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "base64 image source requires media_type".to_owned())?;
        let data = source
            .get("data")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "base64 image source requires data".to_owned())?;
        return Ok(json!({
            "type": "image_url",
            "image_url": { "url": format!("data:{media};base64,{data}") }
        }));
    }
    if stype == "url" {
        let url = source
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "url image source requires url".to_owned())?;
        return Ok(json!({
            "type": "image_url",
            "image_url": { "url": url }
        }));
    }
    Err(format!("Unsupported image source type: {stype}"))
}

/// Translate an Anthropic `/v1/messages` request JSON into an OpenAI `/v1/chat/completions` JSON.
pub fn anthropic_to_openai(body: &Value, upstream_model: &str) -> Result<Value, String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "Request body must be a JSON object".to_owned())?;

    let raw_msgs = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| "messages must be a non-empty array".to_owned())?;

    let mut out_msgs: Vec<Value> = Vec::with_capacity(raw_msgs.len() + 1);

    if let Some(sys) = obj.get("system") {
        let sys_text = extract_text_blocks(sys);
        if !sys_text.is_empty() {
            out_msgs.push(json!({"role": "system", "content": sys_text}));
        }
    }

    for (msg_idx, msg) in raw_msgs.iter().enumerate() {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("messages[{msg_idx}].role is required"))?;
        let content = msg.get("content");

        match (role, content) {
            ("user", Some(Value::String(s))) => {
                out_msgs.push(json!({"role": "user", "content": s}));
            }
            ("user", Some(Value::Array(blocks))) => {
                let mut tool_msgs = Vec::new();
                let mut user_parts = Vec::new();
                let mut has_image = false;
                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "tool_result" => {
                            let call_id = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .ok_or_else(|| format!("messages[{msg_idx}] tool_result requires tool_use_id"))?;
                            let result_text = block
                                .get("content")
                                .map(extract_text_blocks)
                                .unwrap_or_default();
                            tool_msgs.push(json!({
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": result_text,
                            }));
                        }
                        "text" => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                user_parts.push(json!({"type": "text", "text": t}));
                            }
                        }
                        "image" => {
                            has_image = true;
                            user_parts.push(convert_image_block(block)?);
                        }
                        _ => {}
                    }
                }
                out_msgs.extend(tool_msgs);
                if !user_parts.is_empty() {
                    if has_image {
                        out_msgs.push(json!({"role": "user", "content": user_parts}));
                    } else {
                        let joined: String = user_parts
                            .iter()
                            .filter_map(|p| p.get("text").and_then(Value::as_str))
                            .collect::<Vec<_>>()
                            .join("\n");
                        out_msgs.push(json!({"role": "user", "content": joined}));
                    }
                }
            }
            ("assistant", Some(Value::String(s))) => {
                out_msgs.push(json!({"role": "assistant", "content": s}));
            }
            ("assistant", Some(Value::Array(blocks))) => {
                let mut text_buf = String::new();
                let mut tool_calls = Vec::new();
                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                text_buf.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(Value::as_str)
                                .ok_or_else(|| format!("messages[{msg_idx}] tool_use requires id"))?;
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .ok_or_else(|| format!("messages[{msg_idx}] tool_use requires name"))?;
                            let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                            let args_str = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": args_str,
                                }
                            }));
                        }
                        "thinking" | "redacted_thinking" => {
                            // Omit historical thinking blocks from OpenAI assistant content.
                        }
                        _ => {}
                    }
                }
                let mut msg_obj = Map::new();
                msg_obj.insert("role".into(), json!("assistant"));
                if !tool_calls.is_empty() {
                    msg_obj.insert(
                        "content".into(),
                        if text_buf.is_empty() { Value::Null } else { json!(text_buf) },
                    );
                    msg_obj.insert("tool_calls".into(), Value::Array(tool_calls));
                } else {
                    msg_obj.insert("content".into(), json!(text_buf));
                }
                out_msgs.push(Value::Object(msg_obj));
            }
            ("system", Some(v)) => {
                let s = extract_text_blocks(v);
                if !s.is_empty() {
                    out_msgs.push(json!({"role": "system", "content": s}));
                }
            }
            _ => {
                return Err(format!("Unsupported role or content at messages[{msg_idx}]"));
            }
        }
    }

    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut out = Map::new();
    out.insert("model".into(), json!(upstream_model));
    out.insert("messages".into(), Value::Array(out_msgs));
    out.insert("stream".into(), json!(stream));
    if stream {
        out.insert("stream_options".into(), json!({"include_usage": true}));
    }

    if let Some(mt) = obj.get("max_tokens") {
        let Some(n) = mt.as_u64() else {
            return Err("max_tokens must be a positive integer".to_owned());
        };
        if n == 0 {
            return Err("max_tokens must be >= 1".to_owned());
        }
        out.insert("max_tokens".into(), json!(n));
    }

    for key in ["temperature", "top_p", "top_k"] {
        if let Some(v) = obj.get(key)
            && !v.is_null()
        {
            out.insert(key.into(), v.clone());
        }
    }

    if let Some(stops) = obj.get("stop_sequences")
        && !stops.is_null()
    {
        out.insert("stop".into(), stops.clone());
    }

    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let mut oai_tools = Vec::with_capacity(tools.len());
        for t in tools {
            let Some(name) = t.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let mut func = Map::new();
            func.insert("name".into(), json!(name));
            if let Some(desc) = t.get("description").and_then(Value::as_str) {
                func.insert("description".into(), json!(desc));
            }
            let params = t
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            func.insert("parameters".into(), params);
            oai_tools.push(json!({"type": "function", "function": func}));
        }
        if !oai_tools.is_empty() {
            out.insert("tools".into(), Value::Array(oai_tools));
        }
    }

    if let Some(tc) = obj.get("tool_choice")
        && !tc.is_null()
    {
        if let Some(tc_obj) = tc.as_object() {
            if tc_obj
                .get("disable_parallel_tool_use")
                .and_then(Value::as_bool)
                == Some(true)
            {
                out.insert("parallel_tool_calls".into(), json!(false));
            }
            match tc_obj.get("type").and_then(Value::as_str) {
                Some("auto") => {
                    out.insert("tool_choice".into(), json!("auto"));
                }
                Some("any") => {
                    out.insert("tool_choice".into(), json!("required"));
                }
                Some("none") => {
                    out.insert("tool_choice".into(), json!("none"));
                }
                Some("tool") => {
                    let name = tc_obj
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "tool_choice of type 'tool' requires name".to_owned())?;
                    out.insert(
                        "tool_choice".into(),
                        json!({"type": "function", "function": {"name": name}}),
                    );
                }
                Some(other) => {
                    return Err(format!("Unsupported tool_choice type: {other}"));
                }
                None => {}
            }
        }
    }

    if let Some(thinking) = obj.get("thinking").and_then(Value::as_object) {
        if thinking.get("type").and_then(Value::as_str) == Some("disabled") {
            out.insert("reasoning_effort".into(), json!("none"));
        }
    }

    Ok(Value::Object(out))
}

/// Translate a non-streaming OpenAI `/v1/chat/completions` JSON response into an Anthropic Message.
pub fn openai_to_anthropic_response(oai: &Value, public_model: &str) -> Value {
    let msg_id = next_msg_id(oai.get("id").and_then(Value::as_str));
    let choice = oai.get("choices").and_then(Value::as_array).and_then(|a| a.first());
    let message = choice.and_then(|c| c.get("message"));
    let finish_reason = choice.and_then(|c| c.get("finish_reason")).and_then(Value::as_str);

    let mut content: Vec<Value> = Vec::new();
    if let Some(msg) = message {
        if let Some(reasoning) = msg
            .get("reasoning_content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            content.push(json!({
                "type": "thinking",
                "thinking": reasoning,
                "signature": "",
            }));
        }
        if let Some(text) = msg
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            content.push(json!({
                "type": "text",
                "text": text,
            }));
        }
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for (idx, call) in calls.iter().enumerate() {
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("toolu_omega_{idx}"));
                let func = call.get("function");
                let name = func
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let input = match func.and_then(|f| f.get("arguments")) {
                    Some(Value::String(s)) => {
                        serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}))
                    }
                    Some(v @ Value::Object(_)) => v.clone(),
                    _ => json!({}),
                };
                content.push(json!({
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": input,
                }));
            }
        }
    }

    let in_tok = oai
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let out_tok = oai
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": public_model,
        "content": content,
        "stop_reason": map_stop_reason(finish_reason),
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }
    })
}

fn extract_upstream_error(v: &Value) -> Option<(&'static str, String)> {
    let err = v.get("error").filter(|e| !e.is_null())?;
    let err_type = err
        .get("code")
        .and_then(Value::as_u64)
        .and_then(|c| u16::try_from(c).ok())
        .and_then(|c| StatusCode::from_u16(c).ok())
        .map(error_type_for_status)
        .unwrap_or_else(|| match err.get("type").and_then(Value::as_str) {
            Some("invalid_request_error") => "invalid_request_error",
            Some("authentication_error") => "authentication_error",
            Some("permission_error") => "permission_error",
            Some("not_found_error") => "not_found_error",
            Some("rate_limit_error") => "rate_limit_error",
            Some("overloaded_error") => "overloaded_error",
            _ => "api_error",
        });
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| err.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| "Upstream model server error".to_owned());
    Some((err_type, msg))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveBlock {
    Thinking(usize),
    Text(usize),
    ToolUse { block_idx: usize, oai_tool_idx: usize },
}

/// Stateful OpenAI SSE chunk -> Anthropic SSE event sequence translator.
pub struct AnthropicStreamTranslator {
    public_model: String,
    msg_id: Option<String>,
    started: bool,
    finished: bool,
    failed: bool,
    next_block_idx: usize,
    active: Option<ActiveBlock>,
    tool_blocks: HashMap<usize, usize>,
    stop_reason: Option<&'static str>,
    input_tokens: u64,
    output_tokens: u64,
}

impl AnthropicStreamTranslator {
    pub fn new(public_model: impl Into<String>) -> Self {
        Self {
            public_model: public_model.into(),
            msg_id: None,
            started: false,
            finished: false,
            failed: false,
            next_block_idx: 0,
            active: None,
            tool_blocks: HashMap::new(),
            stop_reason: None,
            input_tokens: 0,
            output_tokens: 0,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    fn sse(event_name: &str, data: Value) -> Result<Event, std::io::Error> {
        Ok(Event::default().event(event_name).data(data.to_string()))
    }

    fn emit_error(
        &mut self,
        err_type: &str,
        message: impl Into<String>,
        out: &mut Vec<Result<Event, std::io::Error>>,
    ) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.failed = true;
        out.push(Self::sse(
            "error",
            json!({
                "type": "error",
                "error": {
                    "type": err_type,
                    "message": message.into(),
                }
            }),
        ));
    }

    fn ensure_started(&mut self, raw_id: Option<&str>, out: &mut Vec<Result<Event, std::io::Error>>) {
        if self.started {
            return;
        }
        self.started = true;
        let id = self
            .msg_id
            .get_or_insert_with(|| next_msg_id(raw_id))
            .clone();
        out.push(Self::sse(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.public_model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": self.input_tokens,
                        "output_tokens": 0,
                    }
                }
            }),
        ));
    }

    fn close_active(&mut self, out: &mut Vec<Result<Event, std::io::Error>>) {
        if let Some(active) = self.active.take() {
            let idx = match active {
                ActiveBlock::Thinking(i) | ActiveBlock::Text(i) | ActiveBlock::ToolUse { block_idx: i, .. } => i,
            };
            out.push(Self::sse(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": idx}),
            ));
        }
    }

    pub fn feed_event(&mut self, event_name: &str, raw_data: &str) -> Vec<Result<Event, std::io::Error>> {
        if self.finished {
            return Vec::new();
        }
        if event_name.eq_ignore_ascii_case("error") {
            let mut out = Vec::new();
            let (err_type, msg) = serde_json::from_str::<Value>(raw_data.trim())
                .ok()
                .and_then(|v| extract_upstream_error(&v))
                .unwrap_or_else(|| {
                    let trimmed = raw_data.trim();
                    let m = if trimmed.is_empty() {
                        "Upstream SSE error event".to_owned()
                    } else {
                        trimmed.to_owned()
                    };
                    ("api_error", m)
                });
            self.emit_error(err_type, msg, &mut out);
            return out;
        }
        self.feed_data(raw_data)
    }

    pub fn feed_data(&mut self, raw_data: &str) -> Vec<Result<Event, std::io::Error>> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        let trimmed = raw_data.trim();
        if trimmed.is_empty() {
            return out;
        }
        if trimmed == "[DONE]" {
            if let Some(reason) = self.stop_reason {
                self.finish_normal(reason, &mut out);
            } else {
                self.emit_error(
                    "api_error",
                    "Upstream stream ended with [DONE] before receiving finish_reason",
                    &mut out,
                );
            }
            return out;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(trimmed) else {
            self.emit_error(
                "api_error",
                "Invalid JSON chunk from upstream model server",
                &mut out,
            );
            return out;
        };

        if let Some((err_type, msg)) = extract_upstream_error(&chunk) {
            self.emit_error(err_type, msg, &mut out);
            return out;
        }

        if let Some(u) = chunk.get("usage").and_then(Value::as_object) {
            if let Some(i) = u.get("prompt_tokens").and_then(Value::as_u64) {
                self.input_tokens = i;
            }
            if let Some(o) = u.get("completion_tokens").and_then(Value::as_u64) {
                self.output_tokens = o;
            }
        }

        self.ensure_started(chunk.get("id").and_then(Value::as_str), &mut out);

        if let Some(choice) = chunk.get("choices").and_then(Value::as_array).and_then(|a| a.first()) {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                self.stop_reason = Some(map_stop_reason(Some(fr)));
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(thinking) = delta
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let idx = match self.active {
                        Some(ActiveBlock::Thinking(i)) => i,
                        _ => {
                            self.close_active(&mut out);
                            let i = self.next_block_idx;
                            self.next_block_idx += 1;
                            self.active = Some(ActiveBlock::Thinking(i));
                            out.push(Self::sse(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {"type": "thinking", "thinking": ""}
                                }),
                            ));
                            i
                        }
                    };
                    out.push(Self::sse(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": thinking}
                        }),
                    ));
                }

                if let Some(text) = delta
                    .get("content")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let idx = match self.active {
                        Some(ActiveBlock::Text(i)) => i,
                        _ => {
                            self.close_active(&mut out);
                            let i = self.next_block_idx;
                            self.next_block_idx += 1;
                            self.active = Some(ActiveBlock::Text(i));
                            out.push(Self::sse(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {"type": "text", "text": ""}
                                }),
                            ));
                            i
                        }
                    };
                    out.push(Self::sse(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": text}
                        }),
                    ));
                }

                if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        let oai_idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let block_idx = if let Some(&bi) = self.tool_blocks.get(&oai_idx) {
                            bi
                        } else {
                            self.close_active(&mut out);
                            let bi = self.next_block_idx;
                            self.next_block_idx += 1;
                            self.tool_blocks.insert(oai_idx, bi);
                            self.active = Some(ActiveBlock::ToolUse {
                                block_idx: bi,
                                oai_tool_idx: oai_idx,
                            });
                            let id = call
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_owned)
                                .unwrap_or_else(|| format!("toolu_omega_{oai_idx}"));
                            let name = call
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            out.push(Self::sse(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": bi,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": id,
                                        "name": name,
                                        "input": {}
                                    }
                                }),
                            ));
                            bi
                        };
                        if let Some(args) = call
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            out.push(Self::sse(
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": args
                                    }
                                }),
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    pub fn on_transport_error(&mut self, message: impl Into<String>) -> Vec<Result<Event, std::io::Error>> {
        let mut out = Vec::new();
        self.emit_error("api_error", format!("Upstream stream error: {}", message.into()), &mut out);
        out
    }

    pub fn finish_eof(&mut self) -> Vec<Result<Event, std::io::Error>> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        if let Some(reason) = self.stop_reason {
            self.finish_normal(reason, &mut out);
        } else {
            self.emit_error(
                "api_error",
                "Upstream stream closed unexpectedly before completion",
                &mut out,
            );
        }
        out
    }

    fn finish_normal(&mut self, stop_reason: &'static str, out: &mut Vec<Result<Event, std::io::Error>>) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.ensure_started(None, out);
        self.close_active(out);
        out.push(Self::sse(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": Value::Null,
                },
                "usage": {
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                }
            }),
        ));
        out.push(Self::sse("message_stop", json!({"type": "message_stop"})));
    }
}

/// Convert any OpenAI SSE byte stream into an Anthropic SSE Response while keeping `hold` alive.
fn build_anthropic_sse<S, B, E, H>(byte_stream: S, public_model: String, hold: H) -> Response
where
    S: Stream<Item = Result<B, E>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
    E: std::error::Error + Send + Sync + 'static,
    H: Send + 'static,
{
    let es = Box::pin(byte_stream.eventsource());
    let translator = AnthropicStreamTranslator::new(public_model);
    let event_stream = stream::unfold(
        (es, translator, Some(hold), false),
        |(mut es, mut tr, hold, done)| async move {
            if done {
                return None;
            }
            match es.next().await {
                Some(Ok(msg)) => {
                    let events = tr.feed_event(&msg.event, &msg.data);
                    let next_done = tr.is_finished();
                    Some((stream::iter(events), (es, tr, hold, next_done)))
                }
                Some(Err(e)) => {
                    let events = tr.on_transport_error(e.to_string());
                    Some((stream::iter(events), (es, tr, hold, true)))
                }
                None => {
                    let events = tr.finish_eof();
                    Some((stream::iter(events), (es, tr, hold, true)))
                }
            }
        },
    )
    .flatten();

    Sse::new(event_stream)
        .keep_alive(axum::response::sse::KeepAlive::new().interval(Duration::from_millis(200)))
        .into_response()
}

/// Router handler for `POST /v1/messages`.
pub async fn messages(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(id) = body.get("model").and_then(Value::as_str).map(str::to_owned) else {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", "model is required");
    };
    let cat = app.control.catalog();
    let Some((model, alias_mode, via_alias)) = resolve_model(&cat, &id) else {
        return anthropic_error(StatusCode::NOT_FOUND, "not_found_error", format!("Unknown model ID: {id}"));
    };
    if model
        .capabilities
        .as_ref()
        .is_some_and(|c| c.get("embedding") == Some(&Value::Bool(true)))
    {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Model is an embedding model; use /v1/embeddings",
        );
    }

    let oai_body = match anthropic_to_openai(&body, &model.upstream_model) {
        Ok(v) => v,
        Err(msg) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let is_stream = oai_body["stream"] == true;

    let _activity = app.control.begin_activity();
    let released = app.control.release.subscribe();
    let (lease, base, request, started) = match acquire(&app, model, alias_mode, via_alias, None).await {
        Ok(ready) => ready,
        Err(resp) => {
            let status = resp.status();
            return anthropic_error(status, error_type_for_status(status), "Failed to acquire model server");
        }
    };
    let cancel = app.control.generation();
    if app.control.blocked() || released.has_changed().unwrap_or(true) {
        return anthropic_error(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", "Stopping");
    }

    control::cancellable(cancel, async move {
        let _activity = _activity;
        eprintln!(
            "request={request} model={} anthropic forward elapsed_ms={}",
            model.id,
            started.elapsed().as_millis()
        );
        let url = format!("{}/chat/completions", base.trim_end_matches('/'));
        let upstream = match app.client.post(url).json(&oai_body).send().await {
            Ok(response) => response,
            Err(_) => {
                return anthropic_error(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    "Cannot connect to the selected model server",
                );
            }
        };
        let status = upstream.status();
        if !status.is_success() {
            let msg = upstream
                .json::<Value>()
                .await
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
                .unwrap_or_else(|| format!("Upstream model server returned HTTP {}", status.as_u16()));
            return anthropic_error(status, error_type_for_status(status), msg);
        }
        if is_stream {
            let mime = upstream
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if mime.split(';').next() != Some("text/event-stream") {
                return anthropic_error(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    "Expected an upstream SSE response",
                );
            }
            return build_anthropic_sse(upstream.bytes_stream(), id, (lease, _activity));
        }
        match upstream.json::<Value>().await {
            Ok(value) => {
                if let Some((err_type, msg)) = extract_upstream_error(&value) {
                    return anthropic_error(StatusCode::BAD_GATEWAY, err_type, msg);
                }
                Json(openai_to_anthropic_response(&value, &id)).into_response()
            }
            Err(_) => anthropic_error(
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Invalid JSON from model server",
            ),
        }
    })
    .await
}

/// Convert an in-process standalone server OpenAI `Response` into an Anthropic `Response`.
#[cfg(windows)]
pub async fn convert_local_response(resp: Response, public_model: String, is_stream: bool) -> Response {
    let status = resp.status();
    if !status.is_success() {
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap_or_default();
        let msg = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("Server returned HTTP {}", status.as_u16()));
        return anthropic_error(status, error_type_for_status(status), msg);
    }
    if is_stream {
        return build_anthropic_sse(resp.into_body().into_data_stream(), public_model, ());
    }
    let Ok(bytes) = axum::body::to_bytes(resp.into_body(), 64 * 1024 * 1024).await else {
        return anthropic_error(StatusCode::BAD_GATEWAY, "api_error", "Failed to read response body");
    };
    match serde_json::from_slice::<Value>(&bytes) {
        Ok(value) => {
            if let Some((err_type, msg)) = extract_upstream_error(&value) {
                return anthropic_error(StatusCode::BAD_GATEWAY, err_type, msg);
            }
            Json(openai_to_anthropic_response(&value, &public_model)).into_response()
        }
        Err(_) => anthropic_error(StatusCode::BAD_GATEWAY, "api_error", "Invalid JSON from server"),
    }
}

pub fn router(state: Shared) -> Router {
    Router::new()
        .route("/v1/messages", post(messages))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Method;

    #[test]
    fn request_translation_system_tools_tool_results_and_thinking() {
        let req = json!({
            "model": "qwen4",
            "max_tokens": 256,
            "temperature": 0.0,
            "stop_sequences": ["END"],
            "system": [{"type": "text", "text": "Be concise."}],
            "thinking": {"type": "disabled"},
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }],
            "tool_choice": {"type": "any", "disable_parallel_tool_use": true},
            "messages": [
                {"role": "user", "content": "Open Cargo.toml"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "internal"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "Cargo.toml"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "[package]\nname=\"omega-hip\""},
                    {"type": "text", "text": "What is the crate name?"}
                ]}
            ]
        });

        let oai = anthropic_to_openai(&req, "qwen4-up").unwrap();
        assert_eq!(oai["model"], "qwen4-up");
        assert_eq!(oai["max_tokens"], 256);
        assert_eq!(oai["stop"], json!(["END"]));
        assert_eq!(oai["reasoning_effort"], "none");
        assert_eq!(oai["tool_choice"], "required");
        assert_eq!(oai["parallel_tool_calls"], false);
        assert_eq!(oai["tools"][0]["type"], "function");
        assert_eq!(oai["tools"][0]["function"]["name"], "read_file");

        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0], json!({"role": "system", "content": "Be concise."}));
        assert_eq!(msgs[1], json!({"role": "user", "content": "Open Cargo.toml"}));
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "toolu_1");
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(msgs[3], json!({"role": "tool", "tool_call_id": "toolu_1", "content": "[package]\nname=\"omega-hip\""}));
        assert_eq!(msgs[4], json!({"role": "user", "content": "What is the crate name?"}));
    }

    #[test]
    fn response_translation_thinking_text_and_tool_use() {
        let oai = json!({
            "id": "chatcmpl-99",
            "model": "up",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "step 1",
                    "content": "Calling tool.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 34}
        });
        let ant = openai_to_anthropic_response(&oai, "qwen4-public");
        assert_eq!(ant["id"], "msg_chatcmpl-99");
        assert_eq!(ant["type"], "message");
        assert_eq!(ant["model"], "qwen4-public");
        assert_eq!(ant["stop_reason"], "tool_use");
        assert_eq!(ant["usage"]["input_tokens"], 12);
        assert_eq!(ant["usage"]["output_tokens"], 34);
        assert_eq!(ant["content"][0]["type"], "thinking");
        assert_eq!(ant["content"][0]["thinking"], "step 1");
        assert_eq!(ant["content"][1]["type"], "text");
        assert_eq!(ant["content"][1]["text"], "Calling tool.");
        assert_eq!(ant["content"][2]["type"], "tool_use");
        assert_eq!(ant["content"][2]["id"], "call_1");
        assert_eq!(ant["content"][2]["name"], "get_weather");
        assert_eq!(ant["content"][2]["input"], json!({"city": "Tokyo"}));
    }

    #[test]
    fn stream_translator_emits_valid_anthropic_lifecycle() {
        let mut tr = AnthropicStreamTranslator::new("qwen4");
        let chunks = [
            json!({"id":"c1","choices":[{"delta":{"reasoning_content":"hmm"},"finish_reason":null}]}).to_string(),
            json!({"id":"c1","choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}).to_string(),
            json!({"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"t1","function":{"name":"ls","arguments":"{\"dir\":"}}]},"finish_reason":null}]}).to_string(),
            json!({"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\".\"}"}}]},"finish_reason":"tool_calls"}]}).to_string(),
            json!({"id":"c1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":7}}).to_string(),
            "[DONE]".to_owned(),
        ];
        let mut count = 0usize;
        for c in &chunks {
            count += tr.feed_data(c).len();
        }
        // message_start(1) + thinking(start+delta+stop=3) + text(start+delta+stop=3)
        // + tool_use(start+delta+delta+stop=4) + message_delta(1) + message_stop(1) = 13
        assert_eq!(count, 13);
        assert_eq!(tr.stop_reason, Some("tool_use"));
        assert!(!tr.failed);
        assert_eq!(tr.input_tokens, 10);
        assert_eq!(tr.output_tokens, 7);
    }

    #[test]
    fn stream_translator_reports_midstream_error_and_premature_eof() {
        // 1. Mid-stream upstream error JSON (e.g. server.rs Part::Error)
        let mut tr = AnthropicStreamTranslator::new("qwen4");
        let e1 = tr.feed_data(&json!({"id":"c1","choices":[{"delta":{"content":"part"},"finish_reason":null}]}).to_string());
        assert_eq!(e1.len(), 3); // message_start, content_block_start, content_block_delta
        let e2 = tr.feed_data(&json!({"error":{"message":"HIP OOM","code":500}}).to_string());
        assert_eq!(e2.len(), 1);
        assert!(tr.failed);
        assert!(tr.is_finished());
        // Trailing [DONE] or EOF must NOT emit end_turn / message_stop after error
        assert!(tr.feed_data("[DONE]").is_empty());
        assert!(tr.finish_eof().is_empty());

        // 2. Premature EOF without finish_reason -> must emit error, not end_turn
        let mut tr_eof = AnthropicStreamTranslator::new("qwen4");
        let _ = tr_eof.feed_data(&json!({"id":"c2","choices":[{"delta":{"content":"cut"},"finish_reason":null}]}).to_string());
        let eof_ev = tr_eof.finish_eof();
        assert_eq!(eof_ev.len(), 1);
        assert!(tr_eof.failed);
        assert!(tr_eof.is_finished());

        // 3. [DONE] without ever receiving finish_reason -> error
        let mut tr_done = AnthropicStreamTranslator::new("qwen4");
        let _ = tr_done.feed_data(&json!({"id":"c3","choices":[{"delta":{"content":"cut"},"finish_reason":null}]}).to_string());
        let done_ev = tr_done.feed_data("[DONE]");
        assert_eq!(done_ev.len(), 1);
        assert!(tr_done.failed);

        // 4. Malformed JSON chunk -> error
        let mut tr_bad = AnthropicStreamTranslator::new("qwen4");
        let bad_ev = tr_bad.feed_data("{not-json");
        assert_eq!(bad_ev.len(), 1);
        assert!(tr_bad.failed);
    }

    #[tokio::test]
    async fn anthropic_messages_e2e_midstream_error_and_truncation() {
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                let prompt = body["messages"][0]["content"].as_str().unwrap_or("");
                if prompt == "err" {
                    let events = vec![
                        Ok::<_, std::io::Error>(Event::default().data(
                            json!({"id":"e1","choices":[{"delta":{"content":"partial "},"finish_reason":null}]}).to_string(),
                        )),
                        Ok(Event::default().data(
                            json!({"error":{"message":"backend kernel failure","code":500}}).to_string(),
                        )),
                    ];
                    Sse::new(stream::iter(events)).into_response()
                } else {
                    // Premature EOF after partial token (no finish_reason, no [DONE])
                    let events = vec![Ok::<_, std::io::Error>(Event::default().data(
                        json!({"id":"e2","choices":[{"delta":{"content":"truncated"},"finish_reason":null}]}).to_string(),
                    ))];
                    Sse::new(stream::iter(events)).into_response()
                }
            }),
        );
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_task = tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

        let cfg = crate::Config {
            listen: "127.0.0.1:0".parse().unwrap(),
            models: vec![crate::Model {
                automatic: false,
                id: "demo-err".into(),
                base_url: format!("http://{mock_addr}/v1"),
                upstream_model: "mock-m".into(),
                management: None,
                capabilities: None,
            }],
        };
        let c = std::sync::Arc::new(crate::control::Control::default());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = crate::build_router(cfg, c, addr).unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. Mid-stream upstream error JSON -> emits Anthropic `event: error`, never `end_turn` or `message_stop`
        let r_err = client
            .post(format!("{base}/v1/messages"))
            .json(&json!({"model": "demo-err", "max_tokens": 16, "stream": true, "messages": [{"role": "user", "content": "err"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(r_err.status(), 200);
        let body_err = r_err.text().await.unwrap();
        assert!(body_err.contains("event: error"), "body={body_err}");
        assert!(body_err.contains("backend kernel failure"), "body={body_err}");
        assert!(!body_err.contains("end_turn"), "must not emit end_turn: {body_err}");
        assert!(!body_err.contains("event: message_stop"), "must not emit message_stop: {body_err}");

        // 2. Premature stream truncation -> emits Anthropic `event: error`, never `end_turn` or `message_stop`
        let r_eof = client
            .post(format!("{base}/v1/messages"))
            .json(&json!({"model": "demo-err", "max_tokens": 16, "stream": true, "messages": [{"role": "user", "content": "eof"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(r_eof.status(), 200);
        let body_eof = r_eof.text().await.unwrap();
        assert!(body_eof.contains("event: error"), "body={body_eof}");
        assert!(body_eof.contains("closed unexpectedly"), "body={body_eof}");
        assert!(!body_eof.contains("end_turn"), "must not emit end_turn: {body_eof}");
        assert!(!body_eof.contains("event: message_stop"), "must not emit message_stop: {body_eof}");

        srv.abort();
        mock_task.abort();
    }

    #[tokio::test]
    async fn anthropic_messages_e2e_nonstream_stream_and_x_api_key() {
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                if body["stream"] == true {
                    let events = vec![
                        Ok::<_, std::io::Error>(Event::default().data(
                            json!({"id":"s1","choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}).to_string()
                        )),
                        Ok(Event::default().data(
                            json!({"id":"s1","choices":[{"delta":{"content":"world"},"finish_reason":"stop"}]}).to_string()
                        )),
                        Ok(Event::default().data(
                            json!({"id":"s1","choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2}}).to_string()
                        )),
                        Ok(Event::default().data("[DONE]")),
                    ];
                    Sse::new(stream::iter(events)).into_response()
                } else {
                    Json(json!({
                        "id": "m1",
                        "object": "chat.completion",
                        "model": "mock-m",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "42"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
                    }))
                    .into_response()
                }
            }),
        );
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_task = tokio::spawn(async move { axum::serve(mock_listener, mock_app).await.unwrap() });

        let cfg = crate::Config {
            listen: "127.0.0.1:0".parse().unwrap(),
            models: vec![crate::Model {
                automatic: false,
                id: "demo-claude".into(),
                base_url: format!("http://{mock_addr}/v1"),
                upstream_model: "mock-m".into(),
                management: None,
                capabilities: None,
            }],
        };
        let c = std::sync::Arc::new(crate::control::Control::default());
        c.set_api_guard(std::sync::Arc::new(crate::api_guard::ApiGuard::from_opts(
            Some("ant-secret".into()),
            Some("http://localhost:3000".into()),
        )));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = crate::build_router(cfg, c, addr).unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. CORS preflight allows x-api-key and anthropic-version
        let opt = client
            .request(Method::OPTIONS, format!("{base}/v1/messages"))
            .header("Origin", "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(opt.status(), 204);
        let allow_hdrs = opt
            .headers()
            .get("access-control-allow-headers")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(allow_hdrs.contains("x-api-key"));
        assert!(allow_hdrs.contains("anthropic-version"));

        // 2. Missing key -> 401
        let unauth = client
            .post(format!("{base}/v1/messages"))
            .json(&json!({"model": "demo-claude", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), 401);

        // 3. Non-streaming with x-api-key
        let resp = client
            .post(format!("{base}/v1/messages"))
            .header("x-api-key", "ant-secret")
            .header("anthropic-version", "2023-06-01")
            .json(&json!({"model": "demo-claude", "max_tokens": 16, "messages": [{"role": "user", "content": "6*7?"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["type"], "message");
        assert_eq!(body["model"], "demo-claude");
        assert_eq!(body["content"][0]["text"], "42");
        assert_eq!(body["stop_reason"], "end_turn");
        assert_eq!(body["usage"]["input_tokens"], 5);
        assert_eq!(body["usage"]["output_tokens"], 1);

        // 4. Streaming SSE with x-api-key
        let sresp = client
            .post(format!("{base}/v1/messages"))
            .header("x-api-key", "ant-secret")
            .header("anthropic-version", "2023-06-01")
            .json(&json!({"model": "demo-claude", "max_tokens": 16, "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(sresp.status(), 200);
        let text = sresp.text().await.unwrap();
        assert!(text.contains("event: message_start"));
        assert!(text.contains("event: content_block_start"));
        assert!(text.contains("event: content_block_delta"));
        assert!(text.contains("Hello "));
        assert!(text.contains("world"));
        assert!(text.contains("event: content_block_stop"));
        assert!(text.contains("event: message_delta"));
        assert!(text.contains("event: message_stop"));

        srv.abort();
        mock_task.abort();
    }
}
