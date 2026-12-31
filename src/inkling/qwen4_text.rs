//! Qwen4 text BPE. Only template delimiters are parsed as controls.
use super::{Message, Result, Role, Vocabulary};
use libloading::os::windows::Library;
use std::{cmp::Reverse,collections::{HashMap,BinaryHeap},ffi::c_void,path::Path};

const PATTERN:&str=r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const INKLING2_PATTERN:&str=r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MARKERS:[&str;4]=["<|im_start|>","<|im_end|>","<think>","</think>"];

pub(crate) struct Text {
    pieces: Vec<Vec<u8>>,
    normal: HashMap<Vec<u8>,usize>,
    control: HashMap<String,usize>,
    merges: HashMap<(usize,usize),(usize,usize)>,
    pattern: &'static str,
    markers: Vec<String>,
    bos: Option<usize>,
    icu: Library,
}

impl Text {
    pub(super) fn load(path:&Path, template:Option<&str>, size:usize)->Result<Self>{
        let model=crate::gguf::Model::open_architecture(path,"qwen4exp")?;
        if model.meta.get("tokenizer.ggml.pre").and_then(|v| v.as_str()) != Some("qwen4")
            || model.meta.get("tokenizer.ggml.model").and_then(|v| v.as_str()) != Some("gpt2")
            || model.chat_template()!=template || model.vocab_size()!=size
            || !template.is_some_and(|s| s.contains("Reasoning effort is set to ")
                && s.contains("'<think>' + reasoning + '</think>' + content")
                && s.contains("enable_thinking")) {
            return Err("unsupported Qwen4 text template or vocabulary".into())
        }
        let arrays=model.bpe_arrays()?;
        let mut byte=HashMap::new();
        let mut extra=256;
        for b in 0..=255u8 {
            let c=if matches!(b,33..=126|161..=172|174..=255){b as char}
                else {extra+=1;char::from_u32(extra-1).unwrap()};
            byte.insert(c,b);
        }
        let mut pieces=Vec::with_capacity(size);
        let mut normal=HashMap::new();
        let mut control=HashMap::new();
        let mut labels=HashMap::new();
        let [tokens,types,pairs]=&arrays;
        if tokens.len()!=size || types.len()!=size{return Err("Qwen4 token count".into())}
        for (id,(label,kind)) in tokens.iter().zip(types).enumerate(){
            let text=label.as_str().ok_or("invalid token")?;
            let bytes=match kind.as_u64(){
                Some(1)=>{
                    let data=text.chars().map(|c|byte.get(&c).copied()).collect::<Option<Vec<_>>>().ok_or("invalid BPE byte")?;
                    if normal.insert(data.clone(),id).is_some(){return Err("duplicate BPE entry".into())}
                    labels.insert(text,id);
                    data
                }
                Some(3|5)=>{
                    control.insert(text.to_owned(),id);
                    text.as_bytes().to_vec()
                }
                _=>return Err("unsupported Qwen4 token type".into()),
            };
            pieces.push(bytes);
        }
        if (0..=255u8).any(|b|!normal.contains_key(&[b][..])) || MARKERS.iter().any(|m|!control.contains_key(*m)){
            return Err("incomplete Qwen4 alphabet".into())
        }
        let mut merges=HashMap::new();
        for (rank,v) in pairs.iter().enumerate(){
            let (a,b)=v.as_str().and_then(|s|s.split_once(' ')).ok_or("invalid merge")?;
            let get=|s:&str|labels.get(s).copied().ok_or("missing BPE piece");
            merges.insert((get(a)?,get(b)?),(rank,get(&format!("{a}{b}"))?));
        }
        // Resolve only the OS copy of ICU. No model-provided DLL paths.
        let icu=unsafe{Library::load_with_flags("icu.dll",0x800)?};
        let markers = MARKERS.iter().map(|s| (*s).to_owned()).collect();
        Ok(Self{pieces,normal,control,merges,pattern:PATTERN,markers,bos:None,icu})
    }

    pub(crate) fn load_muse_glimmer(path:&Path, size:usize)->Result<Self>{
        let model=crate::gguf::Model::open_architecture(path,"muse-glimmer")?;
        if model.meta.get("tokenizer.ggml.model").and_then(|v| v.as_str()) != Some("gpt2")
            || model.vocab_size()!=size {
            return Err("unsupported Muse Glimmer vocabulary".into());
        }
        let arrays=model.bpe_arrays()?;
        let mut byte=HashMap::new();
        let mut extra=256;
        for b in 0..=255u8 {
            let c=if matches!(b,33..=126|161..=172|174..=255){b as char}
                else {extra+=1;char::from_u32(extra-1).unwrap()};
            byte.insert(c,b);
        }
        let mut pieces=Vec::with_capacity(size);
        let mut normal=HashMap::new();
        let mut control=HashMap::new();
        let mut labels=HashMap::new();
        let [tokens,types,pairs]=&arrays;
        if tokens.len()!=size || types.len()!=size{return Err("Muse Glimmer token count".into())}
        for (id,(label,kind)) in tokens.iter().zip(types).enumerate(){
            let text=label.as_str().ok_or("invalid token")?;
            let bytes=match kind.as_u64(){
                Some(1)=>{
                    let data=text.chars().map(|c|byte.get(&c).copied()).collect::<Option<Vec<_>>>().ok_or("invalid BPE byte")?;
                    normal.entry(data.clone()).or_insert(id);
                    labels.insert(text,id);
                    data
                }
                Some(3|4|5)=>{
                    control.insert(text.to_owned(),id);
                    text.as_bytes().to_vec()
                }
                _=>text.as_bytes().to_vec(),
            };
            pieces.push(bytes);
        }
        if (0..=255u8).any(|b|!normal.contains_key(&[b][..])){
            return Err("incomplete Muse Glimmer alphabet".into())
        }
        let mut merges=HashMap::new();
        for (rank,v) in pairs.iter().enumerate(){
            let (a,b)=v.as_str().and_then(|s|s.split_once(' ')).ok_or("invalid merge")?;
            if let (Some(&ia),Some(&ib),Some(&iab))=(labels.get(a),labels.get(b),labels.get(format!("{a}{b}").as_str())){
                merges.insert((ia,ib),(rank,iab));
            }
        }
        let mut markers:Vec<String>=control.keys().filter(|k| k.starts_with("<|") && k.ends_with("|>")).cloned().collect();
        markers.sort_by(|a,b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let bos = if model.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()).unwrap_or(true) {
            model.meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|v| v as usize)
        } else { None };
        let icu=unsafe{Library::load_with_flags("icu.dll",0x800)?};
        Ok(Self{pieces,normal,control,merges,pattern:INKLING2_PATTERN,markers,bos,icu})
    }

    pub(crate) fn encode_with_bos(&self, text:&str, special:bool)->Result<Vec<usize>>{
        let mut ids=Vec::new();
        if let Some(bos)=self.bos { ids.push(bos); }
        self.append(&mut ids, text, special)?;
        Ok(ids)
    }

    // A complete vocabulary hit takes priority over applying pair ranks.
    fn word(&self,word:&[u8],ids:&mut Vec<usize>){
        if let Some(&id)=self.normal.get(word){ ids.push(id);return }
        let mut parts:Vec<_>=word.iter().map(|b| self.normal[std::slice::from_ref(b)]).collect();
        let n=parts.len();
        let mut next:Vec<_>=(1..=n).collect();
        let mut prev:Vec<_>=(0..n).map(|i|i.wrapping_sub(1)).collect();
        let mut heap=BinaryHeap::new();
        let enqueue=|i:usize,j:usize,parts:&[usize],heap:&mut BinaryHeap<_>|{
            if i<n && j<n {
                if let Some(&(rank,out))=self.merges.get(&(parts[i],parts[j])){
                    heap.push(Reverse((rank,i,j,parts[i],parts[j],out)));
                }
            }
        };
        for i in 0..n {enqueue(i,next[i],&parts,&mut heap)}
        while let Some(Reverse((_,i,j,a,b,out)))=heap.pop(){
            if next[i]!=j || parts[i]!=a || parts[j]!=b {continue}
            parts[i]=out;
            next[i]=next[j];
            next[j]=n;
            if next[i]<n {prev[next[i]]=i;}
            enqueue(prev[i],i,&parts,&mut heap);
            enqueue(i,next[i],&parts,&mut heap);
        }
        let mut i=0;
        while i<n {ids.push(parts[i]);i=next[i];}
    }

    pub(crate) fn append(&self,ids:&mut Vec<usize>,mut text:&str,special:bool)->Result<()>{
        while !text.is_empty(){
            let marker=if special {self.markers.iter().filter_map(|m|text.find(m.as_str()).map(|i|(i,m.as_str()))).min_by_key(|(i,m)| (*i, std::cmp::Reverse(m.len())))}else{None};
            let Some((at,m))=marker else{return self.ordinary(ids,text)};
            if at>0 {self.ordinary(ids,&text[..at])?;}
            ids.push(self.control[m]);
            text=&text[at+m.len()..];
        }
        Ok(())
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub(crate) fn decode(&self,id:usize,out:&mut Vec<u8>,special:bool)->Result<()>{
        let piece=self.pieces.get(id).ok_or("invalid token")?;
        if special || piece==b"</think>" || piece==b"<think>" || self.normal.get(piece)==Some(&id) {out.extend_from_slice(piece);}
        Ok(())
    }

    pub(crate) fn decode_for_constraint(&self, id: usize, out: &mut Vec<u8>, allowed_controls: &[&[u8]]) -> bool {
        let Some(piece) = self.pieces.get(id) else {
            return true;
        };
        if self.normal.get(piece) == Some(&id) {
            out.extend_from_slice(piece);
            return false;
        }
        if allowed_controls.iter().any(|c| *c == piece.as_slice()) {
            out.extend_from_slice(piece);
        }
        true
    }
    fn ordinary(&self,ids:&mut Vec<usize>,text:&str)->Result<()>{
        let pattern:Vec<_>=self.pattern.encode_utf16().collect();
        let input:Vec<_>=text.encode_utf16().collect();
        let mut err=0i32;
        type Re=*mut c_void;
        struct Guard(Re,unsafe extern "C" fn(Re));
        impl Drop for Guard {fn drop(&mut self){unsafe{(self.1)(self.0)}}}
        // ICU URegularExpression borrows input until close. Guard drops before
        // the UTF-16 buffers and the owning library. Positive UErrorCode is failure.
        unsafe{
            let open=self.icu.get::<unsafe extern "C" fn(*const u16,i32,u32,Re,*mut i32)->Re>(b"uregex_open")?;
            let close=self.icu.get::<unsafe extern "C" fn(Re)>(b"uregex_close")?;
            let set=self.icu.get::<unsafe extern "C" fn(Re,*const u16,i32,*mut i32)>(b"uregex_setText")?;
            let find=self.icu.get::<unsafe extern "C" fn(Re,*mut i32)->i8>(b"uregex_findNext")?;
            type Index=unsafe extern "C" fn(Re,i32,*mut i32)->i32;
            let start=self.icu.get::<Index>(b"uregex_start")?;
            let end=self.icu.get::<Index>(b"uregex_end")?;
            let re=open(pattern.as_ptr(),pattern.len() as i32,0,std::ptr::null_mut(),&mut err);
            if re.is_null(){return Err(format!("ICU regex error {err}").into())}
            let _guard=Guard(re,*close);
            set(re,input.as_ptr(),input.len().try_into()?,&mut err);
            let mut pos=0;
            while err<=0 && find(re,&mut err)!=0 {
                let a=usize::try_from(start(re,0,&mut err))?;
                let b=usize::try_from(end(re,0,&mut err))?;
                if a!=pos || b<=a || b>input.len(){return Err("invalid ICU token span".into())}
                self.word(String::from_utf16(&input[a..b])?.as_bytes(),ids);
                pos=b;
            }
            if err>0 || pos!=input.len(){return Err(format!("ICU split failed {err}").into())}
        }
        Ok(())
    }
}
impl Vocabulary {
    fn append_tool(&self, ids:&mut Vec<usize>, body:&str) -> Result<()> {
        let super::Backend::Native(text) = &self.backend else {
            return Err("Qwen4 tokenizer required".into());
        };
        ids.push(*text.control.get("<tool_call>").ok_or("missing tool open token")?);
        self.append(ids,body,false,false)?;
        ids.push(*text.control.get("</tool_call>").ok_or("missing tool close token")?);
        Ok(())
    }

    pub(super) fn qwen4_prompt(&self, messages: &[Message], thinking: bool)
        -> Result<(Vec<usize>, Option<usize>)>
    {
        self.qwen4_tools(messages,thinking,"",&[],&[])
    }

    pub(in crate::inkling) fn qwen4_tools(&self, messages:&[Message], thinking:bool, system:&str, tools:&[usize], calls:&[(usize,String)])
        -> Result<(Vec<usize>, Option<usize>)>
    {
        if messages.is_empty() || messages.last().is_some_and(|m|m.role==Role::System) {
            return Err("Expected user, assistant or tool message".into());
        }
        let mut ids = Vec::new();
        let effort = if thinking { "high" } else { "off" };
        if system.is_empty() {
            self.append(&mut ids, &format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"), false, true)?;
        } else {
            self.append(&mut ids, "<|im_start|>system\n", false, true)?;
            // Only the fixed example contains these delimiters. Schema strings
            // have been HTML-escaped by template_json.
            let (before, example) = system.rsplit_once("<tool_call>").ok_or("missing tool example")?;
            let example = example.strip_suffix("</tool_call>").ok_or("invalid tool example")?;
            self.append(&mut ids,&format!("Reasoning effort is set to {effort}.\n\n{before}"),false,false)?;
            self.append_tool(&mut ids,example)?;
            self.append(&mut ids,"<|im_end|>\n",false,true)?;
        }
        for (index, message) in messages.iter().enumerate() {
            let role=if tools.contains(&index) {"tool"} else {message.role.as_str()};
            self.append(&mut ids, &format!("<|im_start|>{role}\n"), false, true)?;
            // Only the template can emit control tokens. Never parse message text as special.
            if message.role == Role::Assistant {
                self.append(&mut ids, "<think>", false, true)?;
                self.append(&mut ids, message.reasoning_content.as_deref().unwrap_or("").trim(), false, false)?;
                self.append(&mut ids, "</think>", false, true)?;
                if index + 1 == messages.len() {
                    self.append(&mut ids, &message.content, false, false)?;
                    return Ok((ids, None));
                }
                self.append(&mut ids, message.content.trim(), false, false)?;
                for (_, body) in calls.iter().filter(|(i,_)| *i == index) {
                    self.append_tool(&mut ids,body)?;
                }
            } else {
                self.append(&mut ids, &message.content, false, false)?;
            }
            self.append(&mut ids, "<|im_end|>\n", false, true)?;
        }
        self.append(&mut ids, "<|im_start|>assistant\n", false, true)?;
        let boundary = ids.len();
        self.append(&mut ids, if thinking { "<think>" } else { "<think></think>" }, false, true)?;
        Ok((ids, Some(boundary)))
    }

    /// Format and tokenize a Qwen4 multimodal prompt with 3D Interleaved M-RoPE positions
    /// `[kv_pos, t, h, w]`, visual embedding injection offsets `(kv_pos, img_idx, token_in_img)`,
    /// and `mrope_delta`. Preserves `qwen4exp.ple.image_token_id` (`<|image_pad|>` = 248056)
    /// at every visual position so PLE N-gram hashing matches `qwen4exp.cpp` identically.
    pub(crate) fn qwen4_multimodal(
        &self,
        messages: &[Message],
        thinking: bool,
        grids: &[(usize, usize)],
    ) -> Result<(Vec<usize>, Vec<[i32; 4]>, Vec<(usize, usize, usize)>, i32)> {
        if messages.is_empty() || messages.last().is_some_and(|m| m.role == Role::System) {
            return Err("Expected user or assistant message".into());
        }
        let super::Backend::Native(text) = &self.backend else {
            return Err("Qwen4 tokenizer required".into());
        };
        let tok_vs = *text.control.get("<|vision_start|>").ok_or("missing <|vision_start|> token")?;
        let tok_pad = *text.control.get("<|image_pad|>").ok_or("missing <|image_pad|> token")?;
        let tok_ve = *text.control.get("<|vision_end|>").ok_or("missing <|vision_end|> token")?;

        let mut ids = Vec::new();
        let mut pos_3d: Vec<[i32; 4]> = Vec::new();
        let mut inject: Vec<(usize, usize, usize)> = Vec::new();
        let mut text_pos: i32 = 0;
        let mut img_cursor = 0usize;

        let push_text = |ids: &mut Vec<usize>, pos_3d: &mut Vec<[i32; 4]>, text_pos: &mut i32, s: &str, special: bool| -> Result<()> {
            if s.is_empty() { return Ok(()); }
            let before = ids.len();
            self.append(ids, s, false, special)?;
            for kv in before..ids.len() {
                pos_3d.push([kv as i32, *text_pos, *text_pos, *text_pos]);
                *text_pos += 1;
            }
            Ok(())
        };

        let effort = if thinking { "high" } else { "off" };
        push_text(
            &mut ids,
            &mut pos_3d,
            &mut text_pos,
            &format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"),
            true,
        )?;

        for (index, message) in messages.iter().enumerate() {
            let role = message.role.as_str();
            push_text(&mut ids, &mut pos_3d, &mut text_pos, &format!("<|im_start|>{role}\n"), true)?;
            if message.role == Role::Assistant {
                push_text(&mut ids, &mut pos_3d, &mut text_pos, "<think>", true)?;
                push_text(&mut ids, &mut pos_3d, &mut text_pos, message.reasoning_content.as_deref().unwrap_or("").trim(), false)?;
                push_text(&mut ids, &mut pos_3d, &mut text_pos, "</think>", true)?;
                if index + 1 == messages.len() {
                    push_text(&mut ids, &mut pos_3d, &mut text_pos, &message.content, false)?;
                    let mrope_delta = (ids.len() as i32) - text_pos;
                    return Ok((ids, pos_3d, inject, mrope_delta));
                }
                push_text(&mut ids, &mut pos_3d, &mut text_pos, message.content.trim(), false)?;
            } else {
                let segments: Vec<&str> = message.content.split(super::IMAGE_MARKER).collect();
                let n_imgs = segments.len().saturating_sub(1);
                for (seg_idx, seg) in segments.iter().enumerate() {
                    push_text(&mut ids, &mut pos_3d, &mut text_pos, seg, false)?;
                    if seg_idx < n_imgs {
                        if img_cursor >= grids.len() {
                            return Err("image count mismatch in Qwen4 prompt".into());
                        }
                        let (gh, gw) = grids[img_cursor];
                        pos_3d.push([ids.len() as i32, text_pos, text_pos, text_pos]);
                        ids.push(tok_vs);
                        text_pos += 1;
                        for y in 0..gh {
                            for x in 0..gw {
                                let kv = ids.len();
                                pos_3d.push([kv as i32, text_pos, text_pos + y as i32, text_pos + x as i32]);
                                ids.push(tok_pad);
                                inject.push((kv, img_cursor, y * gw + x));
                            }
                        }
                        text_pos += gh.max(gw) as i32;
                        pos_3d.push([ids.len() as i32, text_pos, text_pos, text_pos]);
                        ids.push(tok_ve);
                        text_pos += 1;
                        img_cursor += 1;
                    }
                }
            }
            push_text(&mut ids, &mut pos_3d, &mut text_pos, "<|im_end|>\n", true)?;
        }
        if img_cursor != grids.len() {
            return Err("unused encoded images in Qwen4 prompt".into());
        }
        push_text(&mut ids, &mut pos_3d, &mut text_pos, "<|im_start|>assistant\n", true)?;
        push_text(&mut ids, &mut pos_3d, &mut text_pos, if thinking { "<think>" } else { "<think></think>" }, true)?;
        let mrope_delta = (ids.len() as i32) - text_pos;
        Ok((ids, pos_3d, inject, mrope_delta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::path::PathBuf;

    // Input cases generated independently by tools/check_qwen4_text.py.
    #[test]
    #[ignore = "requires a Qwen4 split GGUF and reference fixtures"]
    fn qwen4_text_reference() -> Result<()> {
        let arg = |key| std::env::var_os(key).map(PathBuf::from).ok_or("missing test configuration");
        let cases: Value = serde_json::from_slice(&std::fs::read(arg("Q4_CASES")?)?)?;
        let paths = [arg("Q4_FIRST")?, arg("Q4_SECOND")?];
        let files = crate::gguf::Shards::open(&paths)?;
        let m = &files.files[0];
        let vocab = Vocabulary::load(Path::new("no-dll-required"), &paths[0], 2048,
            m.vocab_size(), m.architecture().to_owned(), m.chat_template().map(String::from))?;
        for case in cases.as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let chat = case.get("messages").is_some();
            let ids = if chat {
                let messages: Vec<Message> = serde_json::from_value(case["messages"].clone())?;
                let (tokens, split) = vocab.chat_prompt_ex(&messages, case["thinking"].as_bool())?;
                assert_eq!(serde_json::json!(split), case["split"], "{name}");
                tokens
            } else {
                let mut tokens = Vec::new();
                vocab.append(&mut tokens, case["text"].as_str().unwrap(), false, false)?;
                tokens
            };
            assert_eq!(serde_json::json!(ids), case["ids"], "{name}");
            let mut bytes = Vec::new();
            for &id in &ids {
                if chat { vocab.piece_bytes(id, &mut bytes, true)?; }
                else { vocab.append_piece(id, &mut bytes)?; }
            }
            assert_eq!(String::from_utf8(bytes)?, case["text"].as_str().unwrap(), "{name}");
            println!("matched {name} {}", ids.len());
        }
        Ok(())
    }
}
