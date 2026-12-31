//! Qwen function protocol. Execution and schema enforcement belong to the client.
use super::{Message, Part};
use super::super::tokenizer::Role;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const EXAMPLE: &str = "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>";

fn name(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn text(v: &Value) -> Option<String> {
    if v.is_null() {
        return Some(String::new());
    }
    if let Some(s) = v.as_str() { return Some(s.into()); }
    v.as_array()?.iter().map(|p| match p["type"].as_str() {
        Some("text"|"input_text"|"output_text") => p["text"].as_str(),
        _ => p.as_str(),
    }).collect()
}

fn arguments(v: &Value) -> Option<Value> {
    if v.is_null() {
        return Some(json!({}));
    }
    let a = if let Some(s) = v.as_str() {
        if s.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(s).ok()?
        }
    } else {
        v.clone()
    };
    a.as_object()?;
    Some(a)
}

fn schema_has_type(prop: &Value, target: &str) -> bool {
    let ty = &prop["type"];
    if ty == target || ty.as_array().is_some_and(|a| a.iter().any(|s| s == target)) {
        return true;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = prop[key].as_array() {
            if arr.iter().any(|sub| schema_has_type(sub, target)) {
                return true;
            }
        }
    }
    false
}

// Match Jinja's default tojson separators, ASCII and HTML escaping. Never
// replace separators inside a quoted string or promote data to control tokens.
fn template_json(v: &Value) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let (mut quoted, mut escaped) = (false, false);
    for ch in v.to_string().chars() {
        if escaped {
            escaped = false;
            out.push(ch);
            continue;
        }
        match ch {
            '"' => quoted = !quoted,
            '\\' => escaped = true,
            ':' | ',' if !quoted => {
                out.push(ch);
                out.push(' ');
                continue;
            }
            '<' | '>' | '&' | '\'' | '\x7f'.. => {
                for unit in ch.encode_utf16(&mut [0; 2]) {
                    write!(out, "\\u{unit:04x}").unwrap();
                }
                continue;
            }
            _ => {}
        }
        out.push(ch);
    }
    out
}

pub(super) struct Plan {
    pub tools: Vec<Value>,
    pub parallel: bool,
    pub history: bool,
}

impl Plan {
    pub fn new(tools: Vec<Value>, parallel: bool, wire: &[Value]) -> Result<Self, &'static str> {
        let mut names = std::collections::HashSet::new();
        for tool in &tools {
            let f=&tool["function"];
            let n=f["name"].as_str().unwrap_or("");
            if tool["type"]!="function" || !name(n) || !names.insert(n)
                || !(f["parameters"].is_null() || f["parameters"].is_object())
                || !(f["strict"].is_null() || f["strict"].is_boolean()) {
                return Err("Expected unique function tools with valid names and object parameters");
            }
        }
        let history=wire.iter().any(|m| m["role"]=="tool" || !m["tool_calls"].is_null() && m["tool_calls"].as_array().is_none_or(|a|!a.is_empty()));
        Ok(Self{tools,parallel,history})
    }

    fn instructions(&self, q4:bool) -> String {
        if self.tools.is_empty() { return String::new() }
        let defs=self.tools.iter().map(|v| if q4 {template_json(v)} else {v.to_string()}).collect::<Vec<_>>().join("\n");
        if q4 {
            format!("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{defs}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={{function-name}}>\n<parameter={{parameter-name}}>\n{{parameter-value}}\n</parameter>\n</function>\n</tool_call>")
        } else {
            format!("# Tools\n\nYou have access to the following functions:\n\n<tools>\n{defs}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n{EXAMPLE}\n\nSpecify all required parameters. If no function is needed, answer normally.")
        }
    }

    pub fn prepare(&self, wire:&[Value], q4:bool) -> Result<(Vec<Message>,String,Vec<usize>,Vec<(usize,String)>), &'static str> {
        let mut out=Vec::new();
        let mut indices=Vec::new();
        let mut calls = Vec::new();
        let mut system=self.instructions(q4);
        // Generic zero-argument guidance for XML tool-calling models (helps all parameterless tools).
        let has_zero_arg = self.tools.iter().any(|t| {
            let p = &t["function"]["parameters"];
            p["type"] == "object"
                && p["properties"] == json!({})
                && (p["required"].is_null() || p["required"] == json!([]))
        });
        if !q4 && has_zero_arg {
            system.push_str("\nFor functions without arguments, omit all <parameter> tags:\n<tool_call>\n<function=function_name>\n</function>\n</tool_call>");
        }
        // Scope the live-data policy to requests with the OmegaHIP manager (bilingual EN/JA).
        let has = |name: &str| self.tools.iter().any(|t| t["function"]["name"] == name);
        if has("get_omegahip_status") && has("list_omegahip_models") {
            let policy = "\nOmegaHIP 管理ツールを利用できます。現在のGPU・VRAM・メモリ・速度は get_omegahip_status、ローカルモデル一覧・画像認識対応は list_omegahip_models を呼び出して確認してください。結果が届いたら再実行せず、その値だけに基づき質問に答えてください。取得に失敗した場合は未確認と明記し、推測しないでください。状態変更はユーザーが明示的に依頼した場合のみ行ってください。 (For live GPU/VRAM/RAM/speed call get_omegahip_status; for local models/Vision call list_omegahip_models; only call load/unload/rescan on explicit request.)";
            if q4 {
                // Qwen4 encodes the terminal example with special control IDs.
                let pos = system.rfind("</tools>").ok_or("missing tool definitions")? + "</tools>".len();
                system.insert_str(pos, policy);
            } else {
                system.push_str(policy);
            }
        }
        if !q4 && !system.is_empty() && !self.parallel { system.push_str("\nCall at most one function."); }
        if !q4 && !system.is_empty() {
            out.push(Message{role:Role::System,content:std::mem::take(&mut system),reasoning_content:None,images:vec![]});
        }
        let mut pending=Vec::new();
        let mut results=std::collections::HashMap::new();
        for m in wire {
            if m["role"]=="tool" {
                let id=m["tool_call_id"].as_str().ok_or("Missing tool_call_id")?;
                if !pending.contains(&id) || results.insert(id,text(&m["content"]).ok_or("Expected text tool result")?).is_some() {
                    return Err("Unknown or duplicate tool_call_id");
                }
                if results.len()==pending.len() {
                    let mut group=Vec::new();
                    for key in pending.drain(..) {
                        let s=results.remove(key).unwrap();
                        if q4 {
                            indices.push(out.len());
                            out.push(Message{role:Role::User,content:format!("{s}\n"),reasoning_content:None,images:vec![]});
                        } else { group.push(format!("<tool_response>\n{s}\n</tool_response>")); }
                    }
                    if !q4 { out.push(Message{role:Role::User,content:group.join("\n"),reasoning_content:None,images:vec![]}); }
                }
                continue;
            }
            if !pending.is_empty() { return Err("Missing tool results"); }
            let role:Role=serde_json::from_value(m["role"].clone()).map_err(|_|"Invalid role")?;
            let (mut content, images) = if m["content"].is_null() && role==Role::Assistant && m["tool_calls"].is_array() {
                (String::new(), Vec::new())
            } else {
                super::super::tokenizer::parse_content_value(&m["content"]).map_err(|_| "Expected text or image_url content")?
            };
            if !m["tool_calls"].is_null() {
                for call in m["tool_calls"].as_array().ok_or("Expected tool_calls array")? {
                    let f=&call["function"];
                    let n=f["name"].as_str().ok_or("Missing function name")?;
                    let id=call["id"].as_str().ok_or("Missing call ID")?;
                    if role!=Role::Assistant || call["type"]!="function" || !name(n) || id.is_empty() || pending.contains(&id) {
                        return Err("Invalid assistant tool call");
                    }
                    if !q4 && !content.is_empty() { content.push_str(if pending.is_empty() {"\n\n"} else {"\n"}); }
                    pending.push(id);
                    let mut body = format!("\n<function={n}>\n");
                    let args=arguments(&f["arguments"]).ok_or("Expected JSON object arguments")?;
                    for (k,v) in args.as_object().unwrap() {
                        if !valid_key(k) { return Err("Invalid parameter name"); }
                        let value=v.as_str().map(str::to_owned).unwrap_or_else(|| if q4 {template_json(v)} else {v.to_string()});
                        body.push_str(&format!("<parameter={k}>\n{value}\n</parameter>\n"));
                    }
                    body.push_str("</function>\n");
                    if q4 {
                        calls.push((out.len(),body));
                    } else {
                        content.push_str(&format!("{OPEN}{body}{CLOSE}"));
                    }
                }
            }
            out.push(Message{role,content,reasoning_content:m["reasoning_content"].as_str().map(str::to_owned),images});
        }
        if !pending.is_empty() { return Err("Missing tool results"); }
        Ok((out,system,indices,calls))
    }

    fn parse(&self, body:&str) -> Option<Value> {
        let (n,args)=if let Some(xml)=body.trim().strip_prefix("<function=") {
            let (n,rest)=xml.split_once('>')?;
            let mut tail=rest.strip_suffix("</function>")?.trim();
            let f=&self.tools.iter().find(|t| t["function"]["name"]==n)?["function"];
            // Qwen3.5-27B sometimes emits one orphan closing tag for a
            // parameterless query. Never discard actual arguments or repair
            // state-changing calls, unknown tools or non-empty schemas.
            if tail == "</parameter>"
                && matches!(n, "get_omegahip_status" | "list_omegahip_models")
                && f["parameters"]["type"] == "object"
                && f["parameters"]["properties"] == json!({})
                && (f["parameters"]["required"].is_null() || f["parameters"]["required"] == json!([]))
            {
                tail = "";
            }
            let mut args=json!({});
            while !tail.is_empty() {
                let (k,rest)=tail.strip_prefix("<parameter=")?.split_once('>')?;
                if !valid_key(k) || args.get(k).is_some() { return None }
                let (raw,next)=rest.split_once("</parameter>")?;
                let raw=raw.strip_prefix('\n').unwrap_or(raw);
                let raw=raw.strip_suffix('\n').unwrap_or(raw);
                let prop = &f["parameters"]["properties"][k];
                let ty = &prop["type"];
                let value = if raw == "null" && schema_has_type(prop, "null") {
                    Value::Null
                } else if schema_has_type(prop, "string") {
                    Value::String(raw.into())
                } else {
                    match serde_json::from_str(raw) {
                        Ok(v) => v,
                        Err(_) if ty.is_null() && prop["anyOf"].is_null() && prop["oneOf"].is_null() => {
                            Value::String(raw.into())
                        }
                        _ => return None,
                    }
                };
                args[k]=value;
                tail=next.trim();
            }
            (n.to_owned(),args)
        } else {
            let v:Value=serde_json::from_str(body).ok()?;
            (v["name"].as_str()?.to_owned(),arguments(&v["arguments"])?)
        };
        if !self.tools.iter().any(|t| t["function"]["name"]==n) { return None }
        static NEXT:AtomicU64=AtomicU64::new(1);
        let id=format!("call_{}_{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed));
        Some(json!({"id":id,"type":"function","function":{"name":n,"arguments":args.to_string()}}))
    }
}

fn valid_key(k:&str)->bool { !k.is_empty() && !k.contains(['<','>','\r','\n']) }

#[derive(Default)]
pub(super) struct Decoder {
    pending:String,
    leading:String,
    visible:bool,
    thinking:bool,
    call:bool,
    calls:Vec<Value>,
    invalid:bool,
}

impl Decoder {
    // JSON maps whitespace-only content to null only when calls commit.
    // Hold just the ambiguous prefix, never the first visible character.
    fn text(&mut self, mut s:String, send:&impl Fn(Part)->bool)->bool {
        if self.thinking { return send(Part::Reasoning(s)) }
        if !self.visible {
            if s.trim().is_empty() {
                self.leading.push_str(&s);
                return true
            }
            self.visible=true;
            if !self.leading.is_empty() {
                self.leading.push_str(&s);
                s=std::mem::take(&mut self.leading);
            }
        }
        send(Part::Text(s))
    }

    pub fn forward(&mut self, plan:&Plan, part:Part, stream:bool, send:impl Fn(Part)->bool)->bool {
        self.send(plan,part,|p| match p {
            Part::Call(i,mut c) if stream => {
                let args=std::mem::replace(&mut c["function"]["arguments"],json!(""));
                send(Part::Call(i,c)) && send(Part::Arguments(i,args))
            }
            p=>send(p)
        })
    }

    // Only ordinary text and reasoning stream immediately. Commit the call set together
    // after a clean end so a truncated second call cannot execute a partial transaction.
    fn send(&mut self, plan:&Plan, part:Part, send:impl Fn(Part)->bool)->bool {
        match part {
            Part::Text(s)=>{
                self.pending.push_str(&s);
                loop {
                    if self.call {
                        let Some(end)=self.pending.find(CLOSE) else { return true };
                        if let Some(c)=plan.parse(&self.pending[..end]) { self.calls.push(c); }
                        else { self.invalid=true; }
                        self.pending.drain(..end+CLOSE.len());
                        self.call=false;
                        continue;
                    }
                    let tags:&[&str]=if self.thinking { &["</think>"] } else { &[OPEN,"<think>","</think>"] };
                    if let Some(tag)=tags.iter().find(|t|self.pending.starts_with(**t)) {
                        self.call=*tag==OPEN;
                        self.thinking=*tag=="<think>";
                        self.pending.drain(..tag.len());
                        continue;
                    }
                    let end=self.pending.match_indices('<').find(|(i,_)|{
                        let suffix=&self.pending[*i..];
                        tags.iter().any(|t|t.starts_with(suffix)||suffix.starts_with(t))
                    }).map_or(self.pending.len(),|(i,_)|i);
                    if end==0 { return true }
                    let s=self.pending.drain(..end).collect();
                    if !self.text(s,&send) {return false}
                }
            }
            Part::Finished{mut reason,count,timings}=>{
                if self.call || self.invalid || (!plan.parallel && self.calls.len()>1) || (!self.pending.is_empty() && self.pending.len()>1) {
                    reason="length";
                } else {
                    if !self.pending.is_empty() {
                        let s=std::mem::take(&mut self.pending);
                        if !self.text(s,&send) {return false}
                    }
                    if reason=="stop" && !self.calls.is_empty() {
                        reason="tool_calls";
                        for (i,c) in self.calls.drain(..).enumerate() {
                            if !send(Part::Call(i,c)) {return false}
                        }
                    }
                }
                if reason!="tool_calls" && !self.leading.is_empty() && !send(Part::Text(std::mem::take(&mut self.leading))) {
                    return false
                }
                send(Part::Finished{reason,count,timings})
            }
            other=>send(other),
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn manager_empty_argument_recovery_is_read_only() {
        for name in ["list_omegahip_models", "get_omegahip_status", "unload_omegahip_model", "other"] {
            let mut tool = json!({"type":"function","function":{"name":name,
                "parameters":{"type":"object","properties":{}}}});
            let body = format!("<function={name}>\n</parameter>\n</function>");
            let plan = Plan::new(vec![tool.clone()],true,&[]).unwrap();
            let parsed = plan.parse(&body);
            if name.starts_with("get_") || name.starts_with("list_") {
                assert_eq!(parsed.unwrap()["function"]["arguments"], "{}");
            } else {
                assert!(parsed.is_none());
            }
            assert!(plan.parse(&body.replace("</parameter>", "value</parameter>")).is_none());
            tool["function"]["parameters"]["properties"] = json!({"model":{"type":"string"}});
            assert!(Plan::new(vec![tool],true,&[]).unwrap().parse(&body).is_none());
        }
    }

    #[test]
    fn manager_policy_only_for_paired_tools() {
        let mut tools = Vec::new();
        for (i, name) in ["get_omegahip_status", "list_omegahip_models"].iter().enumerate() {
            tools.push(serde_json::json!({"type":"function","function":{"name":name,"parameters":{"type":"object","properties":{}}}}));
            let plan = Plan::new(tools.clone(),true,&[]).unwrap();
            for q4 in [true,false] {
                let (messages,system,_,_) = plan.prepare(&[],q4).unwrap();
                let text = if q4 { &system } else { &messages[0].content };
                assert_eq!(text.contains("OmegaHIP 管理ツール"), i == 1);
                if q4 {
                    let original = plan.instructions(true);
                    let (_, suffix) = original.rsplit_once("</tools>").unwrap();
                    assert!(text.ends_with(suffix) && text.ends_with(CLOSE));
                }
                assert_eq!(text.contains("<function=function_name>\n</function>"), !q4);
            }
        }
    }

    #[test]
    fn qwen4_gguf_tools_reference() -> super::super::Result<()> {
        use super::super::Vocabulary;
        use std::path::{Path,PathBuf};
        let Some(file)=std::env::var_os("Q4_TOOL_CASES") else {return Ok(())};
        let cases:Vec<Value>=serde_json::from_slice(&std::fs::read(file)?)?;
        let paths=[PathBuf::from(std::env::var_os("Q4_FIRST").unwrap()),PathBuf::from(std::env::var_os("Q4_SECOND").unwrap())];
        let files=crate::gguf::Shards::open(&paths)?;
        let m=&files.files[0];
        let vocab=Vocabulary::load(Path::new("no-dll-required"),&paths[0],4096,
            m.vocab_size(),m.architecture().to_owned(),m.chat_template().map(String::from))?;
        let mut actual=vec![];
        for case in &cases {
            let req=&case["request"];
            let wire=req["messages"].as_array().unwrap();
            let p=Plan::new(req["tools"].as_array().unwrap().clone(),req["parallel_tool_calls"].as_bool().unwrap(),wire)?;
            let (messages,system,indices,calls)=p.prepare(wire,true)?;
            let think=req["chat_template_kwargs"]["enable_thinking"].as_bool().unwrap();
            let (ids,boundary)=vocab.qwen4_tools(&messages,think,&system,&indices,&calls)?;
            let mut bytes=vec![];
            for &id in &ids {vocab.piece_bytes(id,&mut bytes,true)?;}
            let text=String::from_utf8(bytes)?;
            assert_eq!(boundary,Some(ids.len()-if think {1}else{2}));
            actual.push(json!({"text":text,"ids":ids}));
        }
        for (case,row) in cases.iter().zip(actual) {
            assert_eq!(row["text"],case["expected"]);
            assert_eq!(row["ids"],case["expected_ids"]);
        }
        Ok(())
    }

    fn plan() -> Plan {
        Plan::new(vec![json!({"type":"function","function":{"name":"test","strict":true,
            "parameters":{"type":"object","properties":{"s":{"type":"string"},"x":{"type":"integer"}}}}})],true,&[]).unwrap()
    }

    #[tokio::test]
    async fn chat_http_choices_json_and_sse() {
        use super::super::*;
        let (tx,mut rx)=mpsc::channel::<Job>(1);
        let state=ServerState{dense:true,queue:tx,model_id:Arc::from("q")};
        let socket=tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url=format!("http://{}/v1/chat/completions",socket.local_addr().unwrap());
        let server=tokio::spawn(async move{axum::serve(socket,routes(state)).await.unwrap()});
        let client=reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(5)).build().unwrap();
        let post=|choice:Value,stream:bool| client.post(&url).json(&json!({
            "model":"q","messages":[{"role":"user","content":"question"}],"tools":plan().tools,
            "tool_choice":choice,"stream":stream,"stream_options":{"include_usage":true}
        })).send();
        for choice in [json!("bogus"), json!({"type":"function","function":{"name":"missing"}})] {
            assert_eq!(post(choice,false).await.unwrap().status(),StatusCode::BAD_REQUEST);
        }
        let worker=tokio::task::spawn_blocking(move||{
            for n in [0,1,1,2,2] {
                let active=n>0;
                let job=rx.blocking_recv().unwrap();
                assert_eq!(!job.plan.tools.is_empty(),active);
                job.ready.send(Ok(8)).unwrap();
                let mut d=Decoder::default();
                let mut emit=|part| d.forward(&job.plan,part,job.request.stream,|p|job.parts.blocking_send(p).is_ok());
                let text=if active {format!("<think>考</think>\n\n{}",vec![CALL;n].join("\n\n"))} else {"ok".into()};
                for c in text.chars(){assert!(emit(Part::Text(c.into())))}
                assert!(emit(Part::Finished{reason:"stop",count:3,timings:Default::default()}));
                if job.request.stream {
                    assert!(emit(Part::Usage{count:3,timings:Default::default()}));
                    assert!(emit(Part::Done));
                }
            }
        });
        let none:Value=post(json!("none"),false).await.unwrap().json().await.unwrap();
        assert_eq!(none["choices"][0]["message"]["content"],"ok");
        for n in 1..=2 {
            let reply:Value=post(json!("auto"),false).await.unwrap().json().await.unwrap();
            let choice=&reply["choices"][0];
            assert_eq!(choice["finish_reason"],"tool_calls");
            let message=&choice["message"];
            assert_eq!(message["reasoning_content"],"考");
            assert_eq!(message["content"],Value::Null);
            assert_eq!(message["tool_calls"][0]["function"]["arguments"],"{}");
            let s=post(json!("auto"),true).await.unwrap().text().await.unwrap();
            assert!(s.trim_end().ends_with("[DONE]"));
            let events:Vec<Value>=s.lines().filter_map(|l|l.strip_prefix("data: "))
                .filter(|l|*l!="[DONE]").map(|l|serde_json::from_str(l).unwrap()).collect();
            assert_eq!(events[1]["choices"][0]["delta"],json!({"reasoning_content":"考"}));
            assert_eq!(message["tool_calls"].as_array().unwrap().len(),n);
            assert!(events.iter().all(|e|e["choices"][0]["delta"]["content"].as_str().unwrap_or("").is_empty()));
            for i in 0..n {
                let call=&events[2+2*i]["choices"][0]["delta"]["tool_calls"][0];
                assert_eq!(call["index"],i);
                assert_eq!(call["function"]["name"],"test");
                assert_eq!(call["function"]["arguments"],"");
                assert_eq!(events[3+2*i]["choices"][0]["delta"]["tool_calls"][0],json!({"index":i,"function":{"arguments":message["tool_calls"][i]["function"]["arguments"]}}));
                assert_eq!(call["function"]["name"],message["tool_calls"][i]["function"]["name"]);
            }
            assert_eq!(events[2+2*n]["choices"][0]["finish_reason"],"tool_calls");
            assert_eq!(events[3+2*n]["usage"]["completion_tokens"],3);
            assert!(events[3+2*n]["timings"].is_object());
        }
        worker.await.unwrap();
        server.abort();
    }

    #[test]
    fn render_history() {
        let r: super::super::Request=serde_json::from_value(json!({"model":"q","messages":[
            {"role":"user","content":"question"},
            {"role":"assistant","content":null,"tool_calls":[
                {"type":"function","id":"a","function":{"name":"test","arguments":"{\"x\":2}"}},
                {"type":"function","id":"b","function":{"name":"test","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"b","content":[{"type":"text","text":"two"}]},
            {"role":"tool","tool_call_id":"a","content":"one"}],
            "tools":plan().tools,"parallel_tool_calls":true,"tool_choice":"auto"})).unwrap();
        let p=Plan::new(r.tools.unwrap(),r.parallel_tool_calls.unwrap(),&r.messages).unwrap();
        let (q,system,roles,calls)=p.prepare(&r.messages,true).unwrap();
        assert!(system.contains("<tools>"));
        assert_eq!(roles,[2,3]);
        assert_eq!(q[2].content,"one\n");
        assert!(q[1].content.is_empty());
        assert!(calls[0].1.contains("<function=test>\n<parameter=x>\n2\n</parameter>"));
        let (m,_,_,_)=p.prepare(&r.messages,false).unwrap();
        assert!(m[0].content.contains("</tools>"));
        assert_eq!(m[3].content,"<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response>");
        assert!(p.prepare(&r.messages[..3],true).is_err());
    }

    fn decode(input:&str,parallel:bool,reason:&'static str)->Vec<Part> {
        let mut d=Decoder::default();
        let mut p=plan();
        p.parallel=parallel;
        let out=RefCell::new(Vec::new());
        let send=|x| {out.borrow_mut().push(x);true};
        for c in input.chars(){assert!(d.send(&p,Part::Text(c.to_string()),send));}
        d.send(&p,Part::Finished{count:1,timings:Default::default(),reason},send);
        out.into_inner()
    }

    #[test]
    fn tool_only_whitespace_at_character_boundaries() {
        for n in 1..=2 {
            let input=format!("<think>考</think>\n\n{} \n",vec![CALL;n].join("\n\n"));
            let parts=decode(&input,true,"stop");
            assert_eq!(parts.len(),n+2);
            assert!(matches!(&parts[0],Part::Reasoning(s) if s=="考"));
            for i in 0..n {
                assert!(matches!(&parts[i+1],Part::Call(j,v) if *j==i && v["function"]==json!({"name":"test","arguments":"{}"})));
            }
            assert!(matches!(parts.last(),Some(Part::Finished{reason:"tool_calls",..})));
        }
    }

    #[test]
    fn first_visible_text_flushes_prefix_immediately() {
        for suffix in ["",CALL] {
            let parts=decode(&format!("</think>\n\nこんにちは{suffix}"),true,"stop");
            assert!(matches!(&parts[0],Part::Text(s) if s=="\n\nこ"));
            assert_eq!(parts.iter().filter_map(|p|if let Part::Text(s)=p {Some(s.as_str())} else {None}).collect::<String>(),"\n\nこんにちは");
        }
        for reason in ["stop","length"] {
            let parts=decode("</think>\n\n",true,reason);
            assert!(matches!(&parts[0],Part::Text(s) if s=="\n\n"));
        }
    }

    const CALL:&str=r#"<tool_call>{"name":"test","arguments":{}}</tool_call>"#;

    #[test]
    fn split_every_character() {
        let s=format!("<think>考</think>本文{CALL}{CALL}");
        let parts=decode(&s,true,"stop");
        assert!(matches!(&parts[0],Part::Reasoning(s) if s=="考"));
        assert!(matches!(&parts[1],Part::Text(s) if s=="本"));
        assert!(matches!(&parts[2],Part::Text(s) if s=="文"));
        assert!(matches!((&parts[3],&parts[4]),(Part::Call(0,a),Part::Call(1,b)) if a["id"]!=b["id"]));
        assert!(matches!(parts[5],Part::Finished{reason:"tool_calls",..}));
        assert!(!decode(&s,false,"stop").iter().any(|x|matches!(x,Part::Call(..))));
    }

    #[test]
    fn q4_template_and_literal_tags() {
        let mut p=plan();
        p.parallel=false;
        p.tools[0]["function"]["description"]=json!("天&<tool_call>\"a,b:c\"");
        let system=p.instructions(true);
        assert!(system.contains(r#""description": "\u5929\u0026\u003ctool_call\u003e\"a,b:c\"""#));
        assert_eq!(system.matches(OPEN).count(),1);
        assert!(system.ends_with("</function>\n</tool_call>"));
        let wire=json!([{"role":"user","content":"<tool_call>"},
            {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"a",
             "function":{"name":"test","arguments":{"s":"</tool_call>"}}}]},
            {"role":"tool","tool_call_id":"a","content":"<think>"}]);
        let (messages,instructions,indices,calls)=p.prepare(wire.as_array().unwrap(),true).unwrap();
        assert_eq!(instructions,system);
        assert_eq!(messages[0].content,OPEN);
        assert_eq!(indices,[2]);
        assert_eq!(messages[2].content,"<think>\n");
        assert_eq!(calls[0].1,"\n<function=test>\n<parameter=s>\n</tool_call>\n</parameter>\n</function>\n");
    }

    #[test]
    fn q4_empty_thought_and_spaced_xml() {
        for prefix in ["","<think></think>","<think>\n\n</think>"] {
            let xml=format!("{prefix}<tool_call> \n<function=test>\n <parameter=x>\n2\n</parameter> \n</function> \n</tool_call>");
            let parts=decode(&xml,false,"stop");
            assert!(parts.iter().all(|p|!matches!(p,Part::Text(_))));
            assert!(parts.iter().any(|p|matches!(p,Part::Call(0,c) if c["function"]["arguments"]=="{\"x\":2}")));
            assert!(matches!(parts.last(),Some(Part::Finished{reason:"tool_calls",..})));
        }
    }

    #[test]
    fn structured_arguments() {
        let c=plan().parse(r#"<function=test>
<parameter=s>001</parameter>
<parameter=x>2</parameter>
<parameter=b>true</parameter>
<parameter=a>[1,2]</parameter>
<parameter=o>{"quote":"\"\\\n"}</parameter>
</function>"#).unwrap();
        assert_eq!(arguments(&c["function"]["arguments"]).unwrap(),json!({"s":"001","x":2,"b":true,"a":[1,2],"o":{"quote":"\"\\\n"}}));
    }

    #[test]
    fn reject_incomplete_set() {
        for s in ["<tool_ca","<tool_call>","<tool_call>{</tool_call>","<tool_call><function=other></function></tool_call>"] {
            let events=decode(&format!("{CALL}{s}"),true,"stop");
            assert!(matches!(events.as_slice(),[Part::Finished{reason:"length",..}]));
        }
        assert!(matches!(decode(CALL,true,"length").as_slice(),[Part::Finished{reason:"length",..}]));
    }

    #[test]
    fn opencode_vscode_byok_edge_cases_in_tool_protocol() {
        let tool = json!({
            "type": "function",
            "function": {
                "name": "mcp.fs.read_file_with_extended_identifier_name",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "encoding": { "anyOf": [{"type": "string"}, {"type": "null"}] }
                    },
                    "required": ["path"]
                }
            }
        });
        let wire = json!([
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "Read Cargo.toml"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"type": "function", "id": "call_1", "function": {"name": "mcp.fs.read_file_with_extended_identifier_name", "arguments": ""}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": null}
        ]);
        let p = Plan::new(vec![tool], true, wire.as_array().unwrap()).unwrap();
        let (msgs, _, _, _) = p.prepare(wire.as_array().unwrap(), true).unwrap();
        assert_eq!(msgs[0].role, Role::System);
        assert_eq!(msgs[3].content, "\n");
        // Nullable anyOf parameter parses "null" as JSON null and "001" as string.
        let c1 = p.parse("<function=mcp.fs.read_file_with_extended_identifier_name>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=encoding>\nnull\n</parameter>\n</function>").unwrap();
        assert_eq!(arguments(&c1["function"]["arguments"]).unwrap(), json!({"path": "Cargo.toml", "encoding": null}));
        let c2 = p.parse("<function=mcp.fs.read_file_with_extended_identifier_name>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=encoding>\n001\n</parameter>\n</function>").unwrap();
        assert_eq!(arguments(&c2["function"]["arguments"]).unwrap(), json!({"path": "Cargo.toml", "encoding": "001"}));
    }
}
