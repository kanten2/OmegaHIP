//! Shared vocabulary interface for native Qwen4 text and llama.dll vocabularies.
#[path = "qwen4_text.rs"]
pub(crate) mod qwen4_text;
use super::Result;
use libloading::os::windows::Library;
use serde::Deserialize;
use std::{
    ffi::{CString, c_char, c_void},
    path::Path,
    ptr::NonNull,
};

#[repr(C)]
struct ModelParams {
    devices: *mut c_void,
    tensor_buft_overrides: *const c_void,
    n_gpu_layers: i32,
    split_mode: i32,
    load_mode: i32,
    lazy_mode: i32,
    main_gpu: i32,
    tensor_split: *const f32,
    progress_callback: Option<unsafe extern "C" fn(f32, *mut c_void) -> bool>,
    progress_callback_user_data: *mut c_void,
    kv_overrides: *const c_void,
    vocab_only: bool,
    check_tensors: bool,
    use_extra_bufts: bool,
    no_host: bool,
    no_alloc: bool,
    load_mtp: bool,
}

#[repr(C)]
struct LlamaChatMessage {
    role: *const c_char,
    content: *const c_char,
}

type Tokenize =
    unsafe extern "C" fn(*const c_void, *const c_char, i32, *mut i32, i32, bool, bool) -> i32;
type Piece = unsafe extern "C" fn(*const c_void, i32, *mut c_char, i32, i32, bool) -> i32;
type Free = unsafe extern "C" fn(*mut c_void);
type ApplyChatTemplate = unsafe extern "C" fn(
    *const c_char,
    *const LlamaChatMessage,
    usize,
    bool,
    *mut c_char,
    i32,
) -> i32;

pub(crate) struct Vocabulary {
    context: usize,
    vocab_size: usize,
    architecture: String,
    chat_template: Option<String>,
    backend: Backend,
}

enum Backend {
    Native(qwen4_text::Text),
    Llama(LlamaVocabulary),
}

struct LlamaVocabulary {
    model: NonNull<c_void>,
    vocab: NonNull<c_void>,
    tokenize: Tokenize,
    piece: Piece,
    free: Free,
    apply_template: Option<ApplyChatTemplate>,
    _dll: Library,
}
// Move read-only llama.cpp handles or immutable BPE tables to the inference thread.
// Native ICU matchers are local to each encoding call.
unsafe impl Send for Vocabulary {}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Role {
    #[serde(alias = "developer")]
    System,
    User,
    Assistant,
}

impl Role {
    fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

pub(crate) const IMAGE_MARKER: &str = "\u{E000}OMEGA_IMG\u{E001}";

pub(crate) fn parse_content_value(
    v: &serde_json::Value,
) -> std::result::Result<(String, Vec<String>), String> {
    if let Some(s) = v.as_str() {
        return Ok((s.to_owned(), Vec::new()));
    }
    if v.is_null() {
        return Ok((String::new(), Vec::new()));
    }
    if let Some(parts) = v.as_array() {
        let mut out = String::new();
        let mut images = Vec::new();
        for part in parts {
            if let Some(s) = part.as_str() {
                out.push_str(s);
            } else {
                match part.get("type").and_then(serde_json::Value::as_str) {
                    Some("text" | "input_text" | "output_text") => {
                        let text = part
                            .get("text")
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| "text content part requires a string 'text' field".to_owned())?;
                        out.push_str(text);
                    }
                    Some("image_url") => {
                        let url = part
                            .get("image_url")
                            .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(serde_json::Value::as_str)))
                            .ok_or_else(|| "image_url content part requires a 'url' string".to_owned())?;
                        let trimmed = url.trim();
                        if !trimmed.to_ascii_lowercase().starts_with("data:image/") {
                            return Err("Only data:image/...;base64,... URLs are supported for image_url".to_owned());
                        }
                        images.push(trimmed.to_owned());
                        out.push_str(IMAGE_MARKER);
                    }
                    other => {
                        let kind = other.unwrap_or("unknown");
                        return Err(format!(
                            "unsupported content part type '{kind}'; supported types are text and image_url"
                        ));
                    }
                }
            }
        }
        return Ok((out, images));
    }
    Err("message content must be a string, null, or array of content parts".to_owned())
}

pub(crate) struct Message {
    pub role: Role,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub images: Vec<String>,
}

impl<'de> Deserialize<'de> for Message {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawMessage {
            role: Role,
            #[serde(default)]
            content: serde_json::Value,
            #[serde(default)]
            reasoning_content: Option<String>,
        }
        let raw = RawMessage::deserialize(deserializer)?;
        let (content, images) = parse_content_value(&raw.content).map_err(serde::de::Error::custom)?;
        Ok(Message {
            role: raw.role,
            content,
            reasoning_content: raw.reasoning_content,
            images,
        })
    }
}

/// Fallback ChatML formatter (used by Qwen 2/3 and ChatML-compatible models when
/// `llama_chat_apply_template` is unavailable or fails).
/// Faithful evaluation of Qwen 3.5 / Qwen 3.6 Jinja2 ChatML + `<think>` template.
/// Returns `(full_formatted_prompt, optional_pre_think_char_offset)` where `pre_think_char_offset`
/// marks the boundary right after `<|im_start|>assistant\n` before `<think>...` so multi-turn
/// recurrent caches can checkpoint the exact prefix that survives `<think>` stripping on Turn 2+.
fn format_qwen_thinking_chatml(
    messages: &[Message],
    enable_thinking: bool,
) -> Result<(String, Option<usize>)> {
    let last_role = messages.last().map(|m| m.role);
    if !matches!(last_role, Some(Role::User | Role::Assistant)) {
        return Err("chat messages must end with a user or assistant message".into());
    }
    let mut out = String::new();
    let mut num_sys = 0usize;
    let mut merged_sys = String::new();
    while num_sys < messages.len() && messages[num_sys].role == Role::System {
        let trimmed = messages[num_sys].content.trim();
        if !trimmed.is_empty() {
            if !merged_sys.is_empty() {
                merged_sys.push_str("\n\n");
            }
            merged_sys.push_str(trimmed);
        }
        num_sys += 1;
    }
    if !merged_sys.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(&merged_sys);
        out.push_str("<|im_end|>\n");
    }

    let last_query_index = messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| {
            if m.role != Role::User {
                return false;
            }
            let c = m.content.trim();
            !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
        })
        .map(|(i, _)| i)
        .unwrap_or(messages.len().saturating_sub(1));

    let last_idx = messages.len() - 1;
    for (idx, msg) in messages.iter().enumerate() {
        if idx < num_sys || msg.role == Role::System {
            continue;
        }
        let raw = msg.content.trim();
        match msg.role {
            Role::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(raw);
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                if idx == last_idx {
                    // Open assistant prefix (Continue mode)
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(&msg.content);
                    return Ok((out, None));
                }
                let (reasoning, body) = if let Some(r) = msg.reasoning_content.as_deref() {
                    (r.trim(), raw)
                } else if let Some((before_close, after_close)) = raw.split_once("</think>") {
                    let r = before_close
                        .trim_end_matches('\n')
                        .rsplit_once("<think>")
                        .map_or(before_close, |(_, r)| r)
                        .trim_start_matches('\n')
                        .trim();
                    let b = after_close.trim_start_matches('\n');
                    (r, b)
                } else {
                    ("", raw)
                };
                out.push_str("<|im_start|>assistant\n");
                if idx > last_query_index {
                    out.push_str("<think>\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                    out.push_str(body);
                } else {
                    out.push_str(body);
                }
                out.push_str("<|im_end|>\n");
            }
            Role::System => {}
        }
    }
    out.push_str("<|im_start|>assistant\n");
    let pre_think_offset = out.len();
    if enable_thinking {
        out.push_str("<think>\n");
    } else {
        out.push_str("<think>\n\n</think>\n\n");
    }
    Ok((out, Some(pre_think_offset)))
}

fn is_qwen_thinking_template(chat_template: Option<&str>) -> bool {
    chat_template.is_some_and(|t| {
        t.contains("<|im_start|>") && t.contains("<think>") && t.contains("enable_thinking")
    })
}
fn format_chatml(messages: &[Message]) -> Result<String> {
    let last_role = messages.last().map(|m| m.role);
    if !matches!(last_role, Some(Role::User | Role::Assistant)) {
        return Err("chat messages must end with a user or assistant message".into());
    }
    let mut out = String::new();
    let last_idx = messages.len() - 1;
    for (idx, msg) in messages.iter().enumerate() {
        out.push_str("<|im_start|>");
        out.push_str(msg.role.as_str());
        out.push('\n');
        out.push_str(&msg.content);
        if idx == last_idx && msg.role == Role::Assistant {
            return Ok(out);
        }
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    Ok(out)
}

impl Vocabulary {
    pub fn load(
        bin: &Path,
        model_path: &Path,
        context: usize,
        vocab_size: usize,
        architecture: String,
        chat_template: Option<String>,
    ) -> Result<Self> {
        if architecture == "qwen4exp" {
            let text = qwen4_text::Text::load(model_path, chat_template.as_deref(), vocab_size)?;
            return Ok(Self {context, vocab_size, architecture, chat_template, backend: Backend::Native(text)});
        }
        let path = std::path::absolute(model_path)?;
        let path = CString::new(path.to_str().ok_or("model path must be UTF-8")?)?;
        // This struct is passed by value. Use the exact v0.2.3 runtime distributed with Inkling.
        unsafe {
            let dll = Library::load_with_flags(bin.canonicalize()?.join("llama.dll"), 0x1100)?;
            let defaults =
                dll.get::<unsafe extern "C" fn() -> ModelParams>(b"llama_model_default_params")?;
            let load = dll.get::<unsafe extern "C" fn(*const c_char, ModelParams) -> *mut c_void>(
                b"llama_model_load_from_file",
            )?;
            let get_vocab = dll.get::<unsafe extern "C" fn(*const c_void) -> *mut c_void>(
                b"llama_model_get_vocab",
            )?;
            let tokenize = *dll.get::<Tokenize>(b"llama_tokenize")?;
            let piece = *dll.get::<Piece>(b"llama_token_to_piece")?;
            let free = *dll.get::<Free>(b"llama_model_free")?;
            let apply_template = dll
                .get::<ApplyChatTemplate>(b"llama_chat_apply_template")
                .ok()
                .map(|f| *f);
            let mut params = defaults();
            params.vocab_only = true;
            params.n_gpu_layers = 0;
            let model = NonNull::new(load(path.as_ptr(), params))
                .ok_or("failed to load GGUF vocabulary")?;
            let Some(vocab) = NonNull::new(get_vocab(model.as_ptr())) else {
                free(model.as_ptr());
                return Err("missing GGUF vocabulary".into());
            };
            Ok(Self {
                context,
                vocab_size,
                architecture,
                chat_template,
                backend: Backend::Llama(LlamaVocabulary {
                    model, vocab, tokenize, piece, free, apply_template, _dll: dll,
                }),
            })
        }
    }

    pub(super) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub(super) fn append(
        &self,
        prompt: &mut Vec<usize>,
        text: &str,
        add_bos: bool,
        special: bool,
    ) -> Result<()> {
        let dll = match &self.backend {
            Backend::Native(q) => {
                q.append(prompt, text, special)?;
                if prompt.len() >= self.context { return Err("Qwen4 prompt exceeds context".into()); }
                return Ok(());
            }
            Backend::Llama(dll) => dll,
        };
        let mut ids = vec![0i32; self.context];
        let count = unsafe {
            (dll.tokenize)(
                dll.vocab.as_ptr(),
                text.as_ptr().cast(),
                i32::try_from(text.len())?,
                ids.as_mut_ptr(),
                ids.len() as i32,
                add_bos,
                special,
            )
        };
        let count = usize::try_from(count)
            .map_err(|_| format!("chat prompt exceeds the {}-token context", self.context))?;
        if count > ids.len() || prompt.len() + count >= self.context {
            return Err(format!("chat prompt exceeds the {}-token context", self.context).into());
        }
        for &id in &ids[..count] {
            let id = usize::try_from(id)?;
            if id >= self.vocab_size {
                return Err("invalid vocabulary token ID".into());
            }
            prompt.push(id);
        }
        Ok(())
    }

    fn try_llama_chat_template(&self, messages: &[Message], add_assistant: bool) -> Option<String> {
        let Backend::Llama(dll) = &self.backend else { return None };
        let apply = dll.apply_template?;
        let tmpl_c = self
            .chat_template
            .as_deref()
            .and_then(|s| CString::new(s).ok());
        let roles: Vec<CString> = messages
            .iter()
            .map(|m| CString::new(m.role.as_str()).ok())
            .collect::<Option<_>>()?;
        let contents: Vec<CString> = messages
            .iter()
            .map(|m| CString::new(m.content.as_str()).ok())
            .collect::<Option<_>>()?;
        let c_msgs: Vec<LlamaChatMessage> = roles
            .iter()
            .zip(&contents)
            .map(|(r, c)| LlamaChatMessage {
                role: r.as_ptr(),
                content: c.as_ptr(),
            })
            .collect();
        let tmpl_ptr = tmpl_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let mut buf = vec![0u8; 4096];
        let needed = unsafe {
            apply(
                tmpl_ptr,
                c_msgs.as_ptr(),
                c_msgs.len(),
                add_assistant,
                buf.as_mut_ptr().cast(),
                buf.len() as i32,
            )
        };
        if needed < 0 {
            return None;
        }
        let needed = needed as usize;
        if needed > buf.len() {
            buf.resize(needed + 1, 0);
            let n2 = unsafe {
                apply(
                    tmpl_ptr,
                    c_msgs.as_ptr(),
                    c_msgs.len(),
                    add_assistant,
                    buf.as_mut_ptr().cast(),
                    buf.len() as i32,
                )
            };
            if n2 < 0 || (n2 as usize) > buf.len() {
                return None;
            }
        }
        buf.truncate(needed);
        String::from_utf8(buf).ok()
    }

    pub fn chat_prompt(&self, messages: &[Message]) -> Result<Vec<usize>> {
        Ok(self.chat_prompt_ex(messages, None)?.0)
    }

    /// Format and tokenize chat messages, also returning an optional `pre_think_len` token boundary
    /// right before `<think>...` for Qwen 3.5/3.6/4 thinking templates so recurrent multi-turn
    /// caches can checkpoint the prefix that survives `<think>` stripping on subsequent turns.
    pub fn chat_prompt_ex(
        &self,
        messages: &[Message],
        enable_thinking: Option<bool>,
    ) -> Result<(Vec<usize>, Option<usize>)> {
        let last_role = messages.last().map(|m| m.role);
        if !matches!(last_role, Some(Role::User | Role::Assistant)) {
            return Err("chat messages must end with a user or assistant message".into());
        }
        if self.architecture != "inkling2_loop" {
            if self.architecture == "qwen4exp" {
                let think = enable_thinking.unwrap_or_else(|| std::env::var("INKLING_DEFAULT_THINKING").as_deref() != Ok("0"));
                return self.qwen4_prompt(messages, think);
            }
            if is_qwen_thinking_template(self.chat_template.as_deref()) {
                let default_think = std::env::var("INKLING_DEFAULT_THINKING").as_deref() != Ok("0");
                let think = enable_thinking.unwrap_or(default_think);
                let (formatted, split) = format_qwen_thinking_chatml(messages, think)?;
                let mut prompt = Vec::new();
                if let Some(off) = split {
                    self.append(&mut prompt, &formatted[..off], true, true)?;
                    let pre_think_len = prompt.len();
                    self.append(&mut prompt, &formatted[off..], false, true)?;
                    return Ok((prompt, Some(pre_think_len)));
                }
                self.append(&mut prompt, &formatted, true, true)?;
                return Ok((prompt, None));
            }
            if self.architecture == "gpt-oss" {
                let mut formatted = String::new();
                let mut sys_extra = String::new();
                for m in messages {
                    if m.role == Role::System && !m.content.is_empty() {
                        if !sys_extra.is_empty() {
                            sys_extra.push('\n');
                        }
                        sys_extra.push_str(&m.content);
                    }
                }
                let effort = match enable_thinking {
                    Some(false) => "low",
                    _ => "low",
                };
                formatted.push_str("<|start|>system<|message|>Reasoning: ");
                formatted.push_str(effort);
                formatted.push_str("\n<|end|>");
                if !sys_extra.is_empty() {
                    formatted.push_str("<|start|>developer<|message|>");
                    formatted.push_str(&sys_extra);
                    formatted.push_str("<|end|>");
                }
                for m in messages {
                    match m.role {
                        Role::System => {}
                        Role::User => {
                            formatted.push_str("<|start|>user<|message|>");
                            formatted.push_str(&m.content);
                            formatted.push_str("<|end|>");
                        }
                        Role::Assistant => {
                            formatted.push_str("<|start|>assistant<|channel|>final<|message|>");
                            formatted.push_str(&m.content);
                            formatted.push_str("<|end|>");
                        }
                    }
                }
                if last_role == Some(Role::User) {
                    formatted.push_str("<|start|>assistant");
                }
                let mut prompt = Vec::new();
                self.append(&mut prompt, &formatted, false, true)?;
                return Ok((prompt, None));
            }
            let add_assistant = last_role == Some(Role::User);
            let formatted = if add_assistant {
                self.try_llama_chat_template(messages, true).unwrap_or_else(|| {
                    if self.architecture == "phi3" {
                        let mut out = String::new();
                        for m in messages {
                            let tag = match m.role {
                                Role::System => "<|system|>",
                                Role::User => "<|user|>",
                                Role::Assistant => "<|assistant|>",
                            };
                            out.push_str(tag);
                            out.push_str(&m.content);
                            out.push_str("<|end|>");
                        }
                        out.push_str("<|assistant|>");
                        out
                    } else if self.architecture == "deepseek2" {
                        let is_glm4 = self
                            .chat_template
                            .as_deref()
                            .is_some_and(|t| t.contains("[gMASK]<sop>") || t.contains("<|user|>"));
                        let mut out = String::new();
                        if is_glm4 {
                            out.push_str("[gMASK]<sop>");
                            for m in messages {
                                let tag = match m.role {
                                    Role::System => "<|system|>",
                                    Role::User => "<|user|>",
                                    Role::Assistant => "<|assistant|>",
                                };
                                out.push_str(tag);
                                out.push('\n');
                                out.push_str(&m.content);
                            }
                            out.push_str("<|assistant|>\n");
                        } else {
                            for m in messages {
                                match m.role {
                                    Role::System => {
                                        out.push_str(&m.content);
                                        out.push_str("\n\n");
                                    }
                                    Role::User => {
                                        out.push_str("User: ");
                                        out.push_str(&m.content);
                                        out.push_str("\n\n");
                                    }
                                    Role::Assistant => {
                                        out.push_str("Assistant: ");
                                        out.push_str(&m.content);
                                        out.push_str("\n\n");
                                    }
                                }
                            }
                            out.push_str("Assistant:");
                        }
                        out
                    } else {
                        format_chatml(messages).unwrap_or_default()
                    }
                })
            } else {
                format_chatml(messages)?
            };
            let mut prompt = Vec::new();
            let add_bos = !(formatted.starts_with("<|begin_of_text|>")
                || formatted.starts_with("<s>")
                || formatted.starts_with("[gMASK]<sop>")
                || formatted.starts_with("<｜begin▁of▁sentence｜>"));
            self.append(&mut prompt, &formatted, add_bos, true)?;
            return Ok((prompt, None));
        }
        const EFFORT: &str =
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>";
        let mut prompt = Vec::new();
        let mut effort_written = false;
        let last_idx = messages.len() - 1;
        for (idx, message) in messages.iter().enumerate() {
            if !effort_written && message.role != Role::System {
                let add_bos = prompt.is_empty();
                self.append(&mut prompt, EFFORT, add_bos, true)?;
                effort_written = true;
            }
            let header = match message.role {
                Role::System => "<|message_system|><|content_text|>",
                Role::User => "<|message_user|><|content_text|>",
                Role::Assistant => "<|message_model|><|content_text|>",
            };
            let add_bos = prompt.is_empty();
            self.append(&mut prompt, header, add_bos, true)?;
            self.append(&mut prompt, &message.content, false, false)?;
            // When the final message is an assistant prefix (Continue / prefill),
            // leave the model turn open so generation resumes directly after it.
            if idx == last_idx && message.role == Role::Assistant {
                return Ok((prompt, None));
            }
            let end = if message.role == Role::Assistant {
                "<|end_message|><|content_model_end_sampling|>"
            } else {
                "<|end_message|>"
            };
            self.append(&mut prompt, end, false, true)?;
        }
        self.append(
            &mut prompt,
            "<|message_model|><|content_text|>",
            false,
            true,
        )?;
        Ok((prompt, None))
    }

    pub(crate) fn special_token_id(&self, piece: &str) -> Option<usize> {
        let mut ids = Vec::new();
        self.append(&mut ids, piece, false, true).ok()?;
        (ids.len() == 1).then(|| ids[0])
    }

    /// Extract `data:` image URLs from raw OpenAI wire messages in exact appearance order,
    /// rejecting non-`data:` remote URLs so Vision + Tool Calling matches `Message` safety rules.
    pub(crate) fn extract_wire_image_urls(wire: &[serde_json::Value]) -> Result<Vec<String>> {
        use serde_json::Value;
        let mut urls = Vec::new();
        for msg in wire {
            if let Some(parts) = msg["content"].as_array() {
                for p in parts {
                    let is_img = p.get("type").and_then(Value::as_str) == Some("image_url")
                        || p.get("image_url").is_some();
                    if is_img {
                        let url = p["image_url"]["url"]
                            .as_str()
                            .or_else(|| p["image_url"].as_str())
                            .ok_or("image_url part requires a url string")?;
                        if !url.starts_with("data:") {
                            return Err("Only data: URLs are supported for image_url inputs".into());
                        }
                        urls.push(url.to_owned());
                    }
                }
            }
        }
        Ok(urls)
    }

    /// Build token IDs (and optional multimodal image-injection offsets) for Inkling 2 Mini
    /// native JSON tool calling, matching its GGUF chat_template.
    pub(crate) fn chat_prompt_inkling_tools(
        &self,
        wire: &[serde_json::Value],
        tools: &[serde_json::Value],
        token_counts: &[usize],
    ) -> Result<(Vec<usize>, Vec<(usize, usize, usize)>)> {
        use serde_json::{Value, json};
        const EFFORT: &str =
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>";
        let mut prompt = Vec::new();
        let mut inject = Vec::new();
        let mut img_cursor = 0usize;

        if !tools.is_empty() {
            let mut specs = Vec::with_capacity(tools.len());
            for tool in tools {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let name = fn_obj["name"].as_str().unwrap_or("");
                let desc = fn_obj["description"].as_str().unwrap_or("");
                let params = fn_obj.get("parameters").cloned().unwrap_or_else(|| json!({}));
                let ty = tool["type"].as_str().unwrap_or("function");
                // Sorted keys: description, name, parameters, type (matches GGUF template tojson(sort_keys=true))
                let mut m = serde_json::Map::new();
                m.insert("description".into(), json!(desc));
                m.insert("name".into(), json!(name));
                m.insert("parameters".into(), params);
                m.insert("type".into(), json!(ty));
                specs.push(Value::Object(m));
            }
            let spec_json = serde_json::to_string(&specs)?;
            self.append(&mut prompt, "<|message_system|>tool_declare<|content_xml|>", true, true)?;
            self.append(&mut prompt, &spec_json, false, false)?;
            self.append(&mut prompt, "<|end_message|>", false, true)?;
        }

        // Map tool_call_id -> function.name from prior assistant messages for tool results.
        // Reject conflicting duplicate tool_call_ids so tool results can never be misattributed.
        let mut id_to_name: std::collections::HashMap<String, String> = Default::default();
        let mut ambiguous_ids: std::collections::HashSet<String> = Default::default();
        for msg in wire {
            if msg["role"] == "assistant"
                && let Some(tcs) = msg["tool_calls"].as_array()
            {
                for tc in tcs {
                    if let (Some(id), Some(name)) = (tc["id"].as_str(), tc["function"]["name"].as_str()) {
                        if let Some(prev) = id_to_name.get(id) {
                            if prev != name {
                                ambiguous_ids.insert(id.to_owned());
                            }
                        } else {
                            id_to_name.insert(id.to_owned(), name.to_owned());
                        }
                    }
                }
            }
        }

        let mut effort_written = false;
        for msg in wire {
            let role = msg["role"].as_str().unwrap_or("user");
            if !effort_written && !matches!(role, "system" | "developer") {
                let add_bos = prompt.is_empty();
                self.append(&mut prompt, EFFORT, add_bos, true)?;
                effort_written = true;
            }
            let role_tok = match role {
                "system" | "developer" => "<|message_system|>",
                "user" => "<|message_user|>",
                "assistant" => "<|message_model|>",
                "tool" => "<|message_tool|>",
                other => return Err(format!("Unknown message role: {other}").into()),
            };
            let mut header_name = String::new();
            if role == "tool" {
                if let Some(n) = msg["name"].as_str().or_else(|| msg["tool_name"].as_str()).filter(|s| !s.is_empty()) {
                    header_name.push_str(n);
                } else if let Some(id) = msg["tool_call_id"].as_str().filter(|s| !s.is_empty()) {
                    if ambiguous_ids.contains(id) {
                        return Err(format!("Ambiguous duplicate tool_call_id '{id}' in Inkling tool history").into());
                    }
                    let Some(n) = id_to_name.get(id) else {
                        return Err(format!("Unknown tool_call_id '{id}' in Inkling tool history").into());
                    };
                    header_name.push_str(n);
                } else {
                    return Err("Tool message requires a matching tool_call_id or name".into());
                }
            } else if role == "assistant"
                && let Some(n) = msg["name"].as_str().filter(|s| !s.is_empty())
            {
                header_name.push_str(n);
            }

            if role == "assistant"
                && let Some(rc) = msg["reasoning_content"].as_str().filter(|s| !s.is_empty())
            {
                let add_bos = prompt.is_empty();
                self.append(&mut prompt, role_tok, add_bos, true)?;
                if !header_name.is_empty() {
                    self.append(&mut prompt, &header_name, false, false)?;
                }
                self.append(&mut prompt, "<|content_thinking|>", false, true)?;
                self.append(&mut prompt, rc, false, false)?;
                self.append(&mut prompt, "<|end_message|>", false, true)?;
            }

            let has_tc = role == "assistant" && msg["tool_calls"].as_array().is_some_and(|a| !a.is_empty());
            let has_rc = role == "assistant" && msg["reasoning_content"].as_str().is_some_and(|s| !s.is_empty());
            match &msg["content"] {
                Value::String(txt) => {
                    if !txt.is_empty() || !(role == "assistant" && (has_tc || has_rc)) {
                        let add_bos = prompt.is_empty();
                        self.append(&mut prompt, role_tok, add_bos, true)?;
                        if !header_name.is_empty() {
                            self.append(&mut prompt, &header_name, false, false)?;
                        }
                        self.append(&mut prompt, "<|content_text|>", false, true)?;
                        self.append(&mut prompt, txt, false, false)?;
                        self.append(&mut prompt, "<|end_message|>", false, true)?;
                    }
                }
                Value::Array(parts) => {
                    let mut text_buf = String::new();
                    let mut emitted_any = false;
                    let flush_text = |prompt: &mut Vec<usize>, buf: &mut String, emitted: &mut bool| -> Result<()> {
                        if !buf.is_empty() {
                            let add_bos = prompt.is_empty();
                            self.append(prompt, role_tok, add_bos, true)?;
                            if !header_name.is_empty() {
                                self.append(prompt, &header_name, false, false)?;
                            }
                            self.append(prompt, "<|content_text|>", false, true)?;
                            self.append(prompt, buf, false, false)?;
                            self.append(prompt, "<|end_message|>", false, true)?;
                            buf.clear();
                            *emitted = true;
                        }
                        Ok(())
                    };
                    for p in parts {
                        if p.get("type").and_then(Value::as_str) == Some("image_url")
                            || p.get("image_url").is_some()
                        {
                            flush_text(&mut prompt, &mut text_buf, &mut emitted_any)?;
                            if img_cursor >= token_counts.len() {
                                return Err("image count mismatch in Inkling tool prompt".into());
                            }
                            let n_toks = token_counts[img_cursor];
                            let add_bos = prompt.is_empty();
                            self.append(&mut prompt, &format!("{role_tok}<|content_image|>"), add_bos, true)?;
                            if prompt.len() + n_toks + 8 >= self.context {
                                return Err(format!(
                                    "multimodal prompt ({} tokens) exceeds the {}-token context",
                                    prompt.len() + n_toks,
                                    self.context
                                ).into());
                            }
                            for t in 0..n_toks {
                                inject.push((prompt.len(), img_cursor, t));
                                prompt.push(0);
                            }
                            self.append(&mut prompt, "<|end_message|>", false, true)?;
                            img_cursor += 1;
                            emitted_any = true;
                        } else if let Some(s) = p.as_str() {
                            text_buf.push_str(s);
                        } else if let Some(s) = p["text"].as_str() {
                            text_buf.push_str(s);
                        }
                    }
                    flush_text(&mut prompt, &mut text_buf, &mut emitted_any)?;
                    if !emitted_any && !(role == "assistant" && (has_tc || has_rc)) {
                        let add_bos = prompt.is_empty();
                        self.append(&mut prompt, role_tok, add_bos, true)?;
                        if !header_name.is_empty() {
                            self.append(&mut prompt, &header_name, false, false)?;
                        }
                        self.append(&mut prompt, "<|content_text|><|end_message|>", false, true)?;
                    }
                }
                _ => {}
            }

            if role == "assistant"
                && let Some(tcs) = msg["tool_calls"].as_array()
            {
                for tc in tcs {
                    let fn_obj = &tc["function"];
                    let Some(fname) = fn_obj["name"].as_str() else { continue };
                    let args_val = match &fn_obj["arguments"] {
                        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
                        Value::Object(_) => fn_obj["arguments"].clone(),
                        _ => json!({}),
                    };
                    let mut sorted_args = serde_json::Map::new();
                    if let Some(obj) = args_val.as_object() {
                        let mut keys: Vec<&String> = obj.keys().collect();
                        keys.sort();
                        for k in keys {
                            sorted_args.insert(k.clone(), obj[k].clone());
                        }
                    }
                    let call_json = format!(
                        "{{\"name\":{},\"args\":{}}}",
                        serde_json::to_string(fname)?,
                        serde_json::to_string(&Value::Object(sorted_args))?
                    );
                    let add_bos = prompt.is_empty();
                    self.append(&mut prompt, "<|message_model|>", add_bos, true)?;
                    self.append(&mut prompt, fname, false, false)?;
                    self.append(&mut prompt, "<|content_invoke_tool_json|>", false, true)?;
                    self.append(&mut prompt, &call_json, false, false)?;
                    self.append(&mut prompt, "<|end_message|>", false, true)?;
                }
            }

            if role == "assistant" {
                self.append(&mut prompt, "<|content_model_end_sampling|>", false, true)?;
            }
        }

        if !effort_written {
            let add_bos = prompt.is_empty();
            self.append(&mut prompt, EFFORT, add_bos, true)?;
        }
        if img_cursor != token_counts.len() {
            return Err("unused encoded images in Inkling tool prompt".into());
        }
        // Leave block header open when tools are active so Inkling chooses text vs invoke_tool_json.
        let open_tok = if tools.is_empty() {
            "<|message_model|><|content_text|>"
        } else {
            "<|message_model|>"
        };
        self.append(&mut prompt, open_tok, false, true)?;
        Ok((prompt, inject))
    }

    /// Build token IDs, 3D Interleaved M-RoPE positions `[kv_pos, t, h, w]`,
    /// image-embedding injection offsets `(kv_pos, img_idx, token_in_img)`, and `mrope_delta`
    /// for Qwen3-VL / Qwen3.5 / Qwen3.6 / Qwen3.8 multimodal prompts.
    pub(crate) fn chat_prompt_multimodal(
        &self,
        messages: &[Message],
        enable_thinking: Option<bool>,
        grids: &[(usize, usize)],
    ) -> Result<(Vec<usize>, Vec<[i32; 4]>, Vec<(usize, usize, usize)>, i32)> {
        let last_role = messages.last().map(|m| m.role);
        if !matches!(last_role, Some(Role::User | Role::Assistant)) {
            return Err("chat messages must end with a user or assistant message".into());
        }
        let formatted = if is_qwen_thinking_template(self.chat_template.as_deref()) {
            let default_think = std::env::var("INKLING_DEFAULT_THINKING").as_deref() != Ok("0");
            let think = enable_thinking.unwrap_or(default_think);
            format_qwen_thinking_chatml(messages, think)?.0
        } else {
            format_chatml(messages)?
        };

        let single_id = |tag: &str| -> Result<usize> {
            let mut v = Vec::new();
            self.append(&mut v, tag, false, true)?;
            v.into_iter().next().ok_or_else(|| format!("missing special token {tag}").into())
        };
        let tok_vs = single_id("<|vision_start|>")?;
        let tok_pad = single_id("<|image_pad|>")?;
        let tok_ve = single_id("<|vision_end|>")?;

        let segments: Vec<&str> = formatted.split(IMAGE_MARKER).collect();
        if segments.len() != grids.len() + 1 {
            return Err(format!(
                "image count mismatch: {} markers vs {} encoded images",
                segments.len().saturating_sub(1),
                grids.len()
            ).into());
        }

        let mut prompt = Vec::new();
        let mut pos_3d: Vec<[i32; 4]> = Vec::new();
        let mut inject: Vec<(usize, usize, usize)> = Vec::new();
        let mut text_pos: i32 = 0;

        for (seg_idx, seg) in segments.iter().enumerate() {
            if !seg.is_empty() {
                let before = prompt.len();
                self.append(&mut prompt, seg, seg_idx == 0, true)?;
                for kv in before..prompt.len() {
                    pos_3d.push([kv as i32, text_pos, text_pos, text_pos]);
                    text_pos += 1;
                }
            }
            if seg_idx < grids.len() {
                let (gh, gw) = grids[seg_idx];
                // <|vision_start|>
                pos_3d.push([prompt.len() as i32, text_pos, text_pos, text_pos]);
                prompt.push(tok_vs);
                text_pos += 1;
                // gh * gw visual tokens
                for y in 0..gh {
                    for x in 0..gw {
                        let kv = prompt.len();
                        pos_3d.push([kv as i32, text_pos, text_pos + y as i32, text_pos + x as i32]);
                        prompt.push(tok_pad);
                        inject.push((kv, seg_idx, y * gw + x));
                    }
                }
                text_pos += gh.max(gw) as i32;
                // <|vision_end|>
                pos_3d.push([prompt.len() as i32, text_pos, text_pos, text_pos]);
                prompt.push(tok_ve);
                text_pos += 1;
            }
        }
        let mrope_delta = (prompt.len() as i32) - text_pos;
        Ok((prompt, pos_3d, inject, mrope_delta))
    }

    /// Build token IDs and image-embedding injection offsets `(prompt_pos, img_idx, token_in_img)`
    /// for Inkling 2 Mini (`inkling2v`) multimodal prompts.
    /// Each image gets its own `<|message_user|><|content_image|>...<|end_message|>` block,
    /// matching the official Inkling 2 chat template.
    pub(crate) fn chat_prompt_inkling_multimodal(
        &self,
        messages: &[Message],
        token_counts: &[usize],
    ) -> Result<(Vec<usize>, Vec<(usize, usize, usize)>)> {
        let last_role = messages.last().map(|m| m.role);
        if !matches!(last_role, Some(Role::User | Role::Assistant)) {
            return Err("chat messages must end with a user or assistant message".into());
        }
        const EFFORT: &str =
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>";
        let mut prompt = Vec::new();
        let mut inject = Vec::new();
        let mut effort_written = false;
        let mut img_cursor = 0usize;
        let last_idx = messages.len() - 1;

        for (idx, message) in messages.iter().enumerate() {
            if !effort_written && message.role != Role::System {
                let add_bos = prompt.is_empty();
                self.append(&mut prompt, EFFORT, add_bos, true)?;
                effort_written = true;
            }
            let role_tok = match message.role {
                Role::System => "<|message_system|>",
                Role::User => "<|message_user|>",
                Role::Assistant => "<|message_model|>",
            };
            let segments: Vec<&str> = message.content.split(IMAGE_MARKER).collect();
            let n_imgs = segments.len().saturating_sub(1);
            if n_imgs == 0 {
                let add_bos = prompt.is_empty();
                self.append(&mut prompt, &format!("{role_tok}<|content_text|>"), add_bos, true)?;
                self.append(&mut prompt, &message.content, false, false)?;
                if idx == last_idx && message.role == Role::Assistant {
                    return Ok((prompt, inject));
                }
                let end = if message.role == Role::Assistant {
                    "<|end_message|><|content_model_end_sampling|>"
                } else {
                    "<|end_message|>"
                };
                self.append(&mut prompt, end, false, true)?;
            } else {
                for (seg_idx, seg) in segments.iter().enumerate() {
                    if !seg.is_empty() {
                        let add_bos = prompt.is_empty();
                        self.append(&mut prompt, &format!("{role_tok}<|content_text|>"), add_bos, true)?;
                        self.append(&mut prompt, seg, false, false)?;
                        self.append(&mut prompt, "<|end_message|>", false, true)?;
                    }
                    if seg_idx < n_imgs {
                        if img_cursor >= token_counts.len() {
                            return Err("image count mismatch in Inkling prompt".into());
                        }
                        let n_toks = token_counts[img_cursor];
                        let add_bos = prompt.is_empty();
                        self.append(&mut prompt, &format!("{role_tok}<|content_image|>"), add_bos, true)?;
                        if prompt.len() + n_toks + 8 >= self.context {
                            return Err(format!(
                                "multimodal prompt ({} tokens) exceeds the {}-token context",
                                prompt.len() + n_toks,
                                self.context
                            ).into());
                        }
                        for t in 0..n_toks {
                            inject.push((prompt.len(), img_cursor, t));
                            prompt.push(0); // overwritten raw by image_embeds
                        }
                        self.append(&mut prompt, "<|end_message|>", false, true)?;
                        img_cursor += 1;
                    }
                }
            }
        }
        if img_cursor != token_counts.len() {
            return Err("unused encoded images in Inkling prompt".into());
        }
        self.append(&mut prompt, "<|message_model|><|content_text|>", false, true)?;
        Ok((prompt, inject))
    }

    pub fn append_piece(&self, token: usize, pending: &mut Vec<u8>) -> Result<()> {
        self.piece_bytes(token, pending, false)
    }

    pub(super) fn decode_for_constraint(
        &self,
        token: usize,
        out: &mut Vec<u8>,
        allowed_controls: &[&[u8]],
    ) -> bool {
        if let Backend::Native(q) = &self.backend {
            return q.decode_for_constraint(token, out, allowed_controls);
        }
        let start = out.len();
        if self.piece_bytes(token, out, false).is_ok() && out.len() > start {
            let emitted = &out[start..];
            if allowed_controls.contains(&emitted) {
                return true;
            }
            return false;
        }
        out.truncate(start);
        let mut tmp = Vec::new();
        if self.piece_bytes(token, &mut tmp, true).is_ok()
            && !tmp.is_empty()
            && allowed_controls.iter().any(|c| *c == tmp.as_slice())
        {
            out.extend_from_slice(&tmp);
        }
        true
    }

    pub(super) fn piece_bytes(&self, token: usize, pending: &mut Vec<u8>, special: bool) -> Result<()> {
        let dll = match &self.backend {
            Backend::Native(q) => return q.decode(token, pending, special),
            Backend::Llama(dll) => dll,
        };
        let start = pending.len();
        let mut capacity = 64i32;
        loop {
            pending.resize(start + capacity as usize, 0);
            let size = unsafe {
                (dll.piece)(
                    dll.vocab.as_ptr(),
                    token as i32,
                    pending[start..].as_mut_ptr().cast(),
                    capacity,
                    0,
                    special,
                )
            };
            if size >= 0 {
                if size > capacity {
                    return Err("invalid vocabulary piece length".into());
                }
                pending.truncate(start + size as usize);
                return Ok(());
            }
            let needed = size
                .checked_neg()
                .ok_or("invalid vocabulary piece length")?;
            if needed <= capacity {
                return Err("failed to decode vocabulary piece".into());
            }
            capacity = needed;
        }
    }
}

impl Drop for LlamaVocabulary {
    fn drop(&mut self) {
        unsafe { (self.free)(self.model.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_formats_multiturn_and_assistant_continue_prefix() {
        let msgs = vec![
            Message { role: Role::System, content: "You are helpful.".into(), reasoning_content: None, images: vec![] },
            Message { role: Role::User, content: "Hi".into(), reasoning_content: None, images: vec![] },
        ];
        assert_eq!(
            format_chatml(&msgs).unwrap(),
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        let cont = vec![
            Message { role: Role::User, content: "Count".into(), reasoning_content: None, images: vec![] },
            Message { role: Role::Assistant, content: "1, 2, ".into(), reasoning_content: None, images: vec![] },
        ];
        assert_eq!(
            format_chatml(&cont).unwrap(),
            "<|im_start|>user\nCount<|im_end|>\n<|im_start|>assistant\n1, 2, "
        );
    }

    #[test]
    fn qwen_thinking_template_matches_jinja2_single_and_multiturn() {
        let msgs = vec![
            Message { role: Role::User, content: "Hello".into(), reasoning_content: None, images: vec![] },
        ];
        let (s_think, split1) = format_qwen_thinking_chatml(&msgs, true).unwrap();
        assert_eq!(s_think, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n");
        assert_eq!(&s_think[..split1.unwrap()], "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");

        let (s_nothink, split2) = format_qwen_thinking_chatml(&msgs, false).unwrap();
        assert_eq!(s_nothink, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        assert_eq!(&s_nothink[..split2.unwrap()], "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");

        let turn2 = vec![
            Message { role: Role::User, content: "Hello".into(), reasoning_content: None, images: vec![] },
            Message { role: Role::Assistant, content: "<think>\nhmm\n</think>\n\nHi there!".into(), reasoning_content: None, images: vec![] },
            Message { role: Role::User, content: "Next".into(), reasoning_content: None, images: vec![] },
        ];
        let (s_t2, _) = format_qwen_thinking_chatml(&turn2, false).unwrap();
        assert_eq!(
            s_t2,
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there!<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        // Turn 2 starts with Turn 1's pre-think prefix!
        assert!(s_t2.starts_with(&s_nothink[..split2.unwrap()]));
    }

    #[test]
    fn message_deserializes_string_null_and_multipart_text_arrays() {
        let plain: Message = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": "hello"
        }))
        .unwrap();
        assert_eq!(plain.content, "hello");

        let null_msg: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": null
        }))
        .unwrap();
        assert_eq!(null_msg.content, "");

        let multi: Message = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Part 1. "},
                {"type": "input_text", "text": "Part 2."}
            ]
        }))
        .unwrap();
        assert_eq!(multi.content, "Part 1. Part 2.");

        let img_msg: Message = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]
        }))
        .unwrap();
        assert_eq!(img_msg.images.len(), 1);
        assert!(img_msg.content.contains(IMAGE_MARKER));

        let remote_err = serde_json::from_value::<Message>(serde_json::json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
        }));
        assert!(remote_err.is_err());

        let wire_ok = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]
        })];
        assert_eq!(Vocabulary::extract_wire_image_urls(&wire_ok).unwrap().len(), 1);
        let wire_remote = vec![serde_json::json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
        })];
        assert!(Vocabulary::extract_wire_image_urls(&wire_remote).is_err());
    }
}
