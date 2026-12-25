//! Native GGUF Embeddings Engine (`POST /v1/embeddings`, `/api/embed`, `/api/embeddings`).
//!
//! Design contract (Phase 13-B):
//! - Zero external crate additions (`--locked`).
//! - Never evicts an active chat worker from GPU VRAM (runs in-process with 0 B permanent VRAM).
//! - Supports Encoder (`bert`, `nomic-bert`, `jina-bert-v2`, `xlm-roberta`) and Decoder
//!   (`qwen3`, `qwen2`, `llama`) GGUF embedding models, F32/F16/BF16/Q8_0 weights,
//!   WordPiece + BPE/greedy tokenizers, Mean/CLS/Last pooling, Matryoshka `dimensions`,
//!   and OpenAI `float` + `base64` encoding formats.
use crate::{Shared, error, resolve_model};
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pooling {
    Mean,
    Cls,
    Last,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArchKind {
    Encoder,
    Decoder,
}

struct SimpleTokenizer {
    vocab: HashMap<String, u32>,
    is_wordpiece: bool,
    gguf_word_start: bool,
    lowercase: bool,
    cls_id: Option<u32>,
    sep_id: Option<u32>,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    unk_id: u32,
}

impl SimpleTokenizer {
    fn from_gguf(gguf: &crate::gguf::Model, kind: ArchKind) -> Result<Self, String> {
        let tokens = read_gguf_string_array(gguf.raw_bytes(), "tokenizer.ggml.tokens")
            .filter(|v| !v.is_empty())
            .ok_or("missing embedding tokenizer vocabulary")?;
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut has_upper = false;
        for (i, t) in tokens.iter().enumerate() {
            if !t.starts_with('[') && t.chars().any(|c| c.is_ascii_uppercase()) {
                has_upper = true;
            }
            vocab.insert(t.clone(), i as u32);
        }
        let model_type = gguf
            .meta_raw("tokenizer.ggml.model")
            .and_then(Value::as_str)
            .unwrap_or("");
        let is_wordpiece = model_type == "bert"
            || (kind == ArchKind::Encoder && vocab.contains_key("[CLS]") && vocab.contains_key("[SEP]"));
        let meta_id = |k: &str| gguf.meta_raw(k).and_then(Value::as_u64).map(|v| v as u32);
        let cls_id = meta_id("tokenizer.ggml.cls_token_id")
            .or_else(|| vocab.get("[CLS]").copied())
            .or_else(|| vocab.get("<s>").copied());
        let sep_id = meta_id("tokenizer.ggml.sep_token_id")
            .or_else(|| vocab.get("[SEP]").copied())
            .or_else(|| vocab.get("</s>").copied());
        let bos_id = meta_id("tokenizer.ggml.bos_token_id");
        let eos_id = meta_id("tokenizer.ggml.eos_token_id");
        let unk_id = meta_id("tokenizer.ggml.unk_token_id")
            .or_else(|| vocab.get("[UNK]").copied())
            .or_else(|| vocab.get("<unk>").copied())
            .unwrap_or(0);
        // Converted BERT GGUFs mark initial pieces with ▁ and leave suffixes bare.
        let gguf_word_start = is_wordpiece && vocab.keys().any(|k| k.starts_with('▁'))
            && !vocab.keys().any(|k| k.starts_with("##"));
        Ok(Self {
            vocab,
            is_wordpiece,
            gguf_word_start,
            lowercase: is_wordpiece && !has_upper,
            cls_id,
            sep_id,
            bos_id,
            eos_id,
            unk_id,
        })
    }

    fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.is_wordpiece {
            if let Some(c) = self.cls_id {
                ids.push(c);
            }
            let src = if self.lowercase { text.to_lowercase() } else { text.to_owned() };
            for word in split_basic_tokens(&src) {
                if !self.gguf_word_start && self.vocab.contains_key(&word) {
                    ids.push(self.vocab[&word]);
                    continue;
                }
                let chars: Vec<char> = word.chars().collect();
                let mut start = 0usize;
                let mut sub_ids = Vec::new();
                let mut ok = true;
                while start < chars.len() {
                    let mut end = chars.len();
                    let mut found = None;
                    while start < end {
                        let piece: String = chars[start..end].iter().collect();
                        let cand = match (self.gguf_word_start, start == 0) {
                            (true, true) => format!("▁{piece}"),
                            (false, false) => format!("##{piece}"),
                            _ => piece,
                        };
                        if let Some(&id) = self.vocab.get(&cand) {
                            found = Some(id);
                            break;
                        }
                        end -= 1;
                    }
                    if let Some(id) = found {
                        sub_ids.push(id);
                        start = end;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && !sub_ids.is_empty() {
                    ids.extend(sub_ids);
                } else {
                    ids.push(self.unk_id);
                }
            }
            if max_len > 1 && ids.len() >= max_len {
                ids.truncate(max_len - 1);
            }
            if let Some(s) = self.sep_id {
                ids.push(s);
            }
        } else {
            if let Some(b) = self.bos_id {
                ids.push(b);
            }
            // Longest-match greedy tokenizer across UTF-8 / SentencePiece / BPE vocab.
            let norm = if self.vocab.keys().any(|k| k.starts_with('\u{2581}')) {
                format!("\u{2581}{}", text.replace(' ', "\u{2581}"))
            } else if self.vocab.keys().any(|k| k.starts_with('\u{0120}')) {
                text.replace(' ', "\u{0120}")
            } else {
                text.to_owned()
            };
            let chars: Vec<char> = norm.chars().collect();
            let mut i = 0usize;
            while i < chars.len() {
                let mut end = (i + 32).min(chars.len());
                let mut matched = None;
                while end > i {
                    let s: String = chars[i..end].iter().collect();
                    if let Some(&id) = self.vocab.get(&s) {
                        matched = Some((id, end));
                        break;
                    }
                    end -= 1;
                }
                if let Some((id, next_i)) = matched {
                    ids.push(id);
                    i = next_i;
                } else {
                    ids.push(self.unk_id);
                    i += 1;
                }
                if max_len > 1 && ids.len() >= max_len - 1 {
                    break;
                }
            }
            if let Some(e) = self.eos_id {
                ids.push(e);
            }
        }
        if ids.is_empty() {
            ids.push(self.unk_id);
        }
        ids
    }
}

fn split_basic_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if ch.is_ascii_punctuation() || is_cjk(ch) {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
}

fn read_gguf_string_array(data: &[u8], target_key: &str) -> Option<Vec<String>> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Option<&[u8]> {
        let s = data.get(*pos..*pos + n)?;
        *pos += n;
        Some(s)
    };
    let u32le = |pos: &mut usize| -> Option<u32> {
        Some(u32::from_le_bytes(take(pos, 4)?.try_into().ok()?))
    };
    let u64le = |pos: &mut usize| -> Option<u64> {
        Some(u64::from_le_bytes(take(pos, 8)?.try_into().ok()?))
    };
    let read_str = |pos: &mut usize| -> Option<String> {
        let n = usize::try_from(u64le(pos)?).ok()?;
        let b = take(pos, n)?;
        Some(String::from_utf8_lossy(b).into_owned())
    };
    fn skip_val(data: &[u8], pos: &mut usize, ty: u32) -> Option<()> {
        let sz = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4 | 5 | 6 => 4,
            10 | 11 | 12 => 8,
            8 => {
                let b = data.get(*pos..*pos + 8)?;
                *pos += 8;
                let n = usize::try_from(u64::from_le_bytes(b.try_into().ok()?)).ok()?;
                if *pos + n > data.len() { return None; }
                *pos += n;
                return Some(());
            }
            9 => {
                let et = u32::from_le_bytes(data.get(*pos..*pos + 4)?.try_into().ok()?);
                *pos += 4;
                let n = usize::try_from(u64::from_le_bytes(data.get(*pos..*pos + 8)?.try_into().ok()?)).ok()?;
                *pos += 8;
                for _ in 0..n {
                    skip_val(data, pos, et)?;
                }
                return Some(());
            }
            _ => return None,
        };
        if *pos + sz > data.len() { return None; }
        *pos += sz;
        Some(())
    }

    if take(&mut pos, 4)? != b"GGUF" || u32le(&mut pos)? != 3 {
        return None;
    }
    let _tensors = u64le(&mut pos)?;
    let kv = u64le(&mut pos)?;
    for _ in 0..kv {
        let key = read_str(&mut pos)?;
        let ty = u32le(&mut pos)?;
        if key == target_key && ty == 9 {
            let et = u32le(&mut pos)?;
            let n = usize::try_from(u64le(&mut pos)?).ok()?;
            if et != 8 || n > 1_000_000 {
                return None;
            }
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(read_str(&mut pos)?);
            }
            return Some(out);
        }
        skip_val(data, &mut pos, ty)?;
    }
    None
}

// --- Lightweight F32/F16/BF16/Q8_0 tensor row reader ---

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn decode_row_into(format: u32, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match format {
        0 => {
            for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok(())
        }
        1 => {
            for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(())
        }
        30 => {
            for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(())
        }
        8 => {
            // Q8_0: 32 elements per 34-byte block (f16 scale + 32 i8)
            for (blk_out, blk) in out.chunks_mut(32).zip(raw.chunks_exact(34)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for (o, &q) in blk_out.iter_mut().zip(&blk[2..34]) {
                    *o = d * (q as i8 as f32);
                }
            }
            Ok(())
        }
        other => Err(format!("Unsupported embedding tensor quantization format {other}")),
    }
}

fn read_vec(gguf: &crate::gguf::Model, name: &str) -> Result<Vec<f32>, String> {
    let info = gguf.info(name).map_err(|e| e.to_string())?;
    let n = info.dims.iter().product::<usize>();
    let raw = gguf.rows(name, 0, info.dims[1..].iter().product::<usize>().max(1))
        .map_err(|e| e.to_string())?;
    let mut out = vec![0.0f32; n];
    decode_row_into(info.format, raw, &mut out)?;
    Ok(out)
}

fn try_read_vec(gguf: &crate::gguf::Model, name: &str) -> Option<Vec<f32>> {
    read_vec(gguf, name).ok()
}

fn matmul_gguf(
    gguf: &crate::gguf::Model,
    w_name: &str,
    bias_name: Option<&str>,
    x: &[f32],
    seq: usize,
    in_dim: usize,
) -> Result<(Vec<f32>, usize), String> {
    let info = gguf.info(w_name).map_err(|e| e.to_string())?;
    let k = info.dims[0];
    let n = info.dims.get(1).copied().unwrap_or(1);
    if k != in_dim {
        return Err(format!("{w_name}: expected in_dim={in_dim}, got {k}"));
    }
    let raw = gguf.rows(w_name, 0, n).map_err(|e| e.to_string())?;
    let bias = bias_name.and_then(|b| try_read_vec(gguf, b));
    let fmt = info.format;
    let row_bytes = info.row_bytes;
    let mut out = vec![0.0f32; seq * n];

    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).min(16).min(n.max(1));
    let chunk = (n + threads - 1) / threads;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(n);
            if r0 >= r1 { break; }
            let bias_ref = bias.as_deref();
            handles.push(s.spawn(move || -> Result<Vec<(usize, Vec<f32>)>, String> {
                let mut w_row = vec![0.0f32; k];
                let mut local = Vec::with_capacity(r1 - r0);
                for r in r0..r1 {
                    let rb = &raw[r * row_bytes..(r + 1) * row_bytes];
                    decode_row_into(fmt, rb, &mut w_row)?;
                    let b = bias_ref.and_then(|bv| bv.get(r).copied()).unwrap_or(0.0);
                    let mut col = vec![b; seq];
                    for pos in 0..seq {
                        let xr = &x[pos * k..(pos + 1) * k];
                        let mut acc = 0.0f32;
                        for j in 0..k {
                            acc += xr[j] * w_row[j];
                        }
                        col[pos] += acc;
                    }
                    local.push((r, col));
                }
                Ok(local)
            }));
        }
        for h in handles {
            let rows = h.join().map_err(|_| "embed worker panic".to_owned())??;
            for (r, col) in rows {
                for pos in 0..seq {
                    out[pos * n + r] = col[pos];
                }
            }
        }
        Ok::<(), String>(())
    })?;
    Ok((out, n))
}

fn layer_norm_inplace(x: &mut [f32], seq: usize, dim: usize, w: &[f32], b: Option<&[f32]>, eps: f32) {
    for pos in 0..seq {
        let row = &mut x[pos * dim..(pos + 1) * dim];
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|&v| { let d = v - mean; d * d }).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..dim {
            let bv = b.and_then(|bv| bv.get(i).copied()).unwrap_or(0.0);
            row[i] = (row[i] - mean) * inv * w[i] + bv;
        }
    }
}

fn rms_norm_out(x: &[f32], seq: usize, dim: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; seq * dim];
    for pos in 0..seq {
        let xr = &x[pos * dim..(pos + 1) * dim];
        let yr = &mut out[pos * dim..(pos + 1) * dim];
        let ss = xr.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        for i in 0..dim {
            yr[i] = xr[i] * inv * w[i];
        }
    }
    out
}

fn rms_norm_heads_inplace(x: &mut [f32], seq: usize, n_heads: usize, head_dim: usize, w: &[f32], eps: f32) {
    let stride = n_heads * head_dim;
    for pos in 0..seq {
        for h in 0..n_heads {
            let off = pos * stride + h * head_dim;
            let slice = &mut x[off..off + head_dim];
            let ss = slice.iter().map(|&v| v * v).sum::<f32>() / head_dim as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            for i in 0..head_dim {
                slice[i] = slice[i] * inv * w[i];
            }
        }
    }
}

fn apply_rope_inplace(x: &mut [f32], seq: usize, n_heads: usize, head_dim: usize, freq_base: f32) {
    let stride = n_heads * head_dim;
    let half = head_dim / 2;
    for pos in 0..seq {
        for h in 0..n_heads {
            let off = pos * stride + h * head_dim;
            for i in 0..half {
                let freq = 1.0 / freq_base.powf((2 * i) as f32 / head_dim as f32);
                let angle = pos as f32 * freq;
                let (s, c) = angle.sin_cos();
                let x0 = x[off + i];
                let x1 = x[off + i + half];
                x[off + i] = x0 * c - x1 * s;
                x[off + i + half] = x0 * s + x1 * c;
            }
        }
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    causal: bool,
) -> Vec<f32> {
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq * q_stride];
    let group = (n_heads / n_kv_heads).max(1);
    let mut scores = vec![0.0f32; seq];
    for h in 0..n_heads {
        let kh = h / group;
        for i in 0..seq {
            let max_j = if causal { i + 1 } else { seq };
            let qi = &q[i * q_stride + h * head_dim..i * q_stride + (h + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..max_j {
                let kj = &k[j * kv_stride + kh * head_dim..j * kv_stride + (kh + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qi[d] * kj[d];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_s { max_s = s; }
            }
            let mut sum = 0.0f32;
            for j in 0..max_j {
                let e = (scores[j] - max_s).exp();
                scores[j] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let oi = &mut out[i * q_stride + h * head_dim..i * q_stride + (h + 1) * head_dim];
            for j in 0..max_j {
                let p = scores[j] * inv;
                let vj = &v[j * kv_stride + kh * head_dim..j * kv_stride + (kh + 1) * head_dim];
                for d in 0..head_dim {
                    oi[d] += p * vj[d];
                }
            }
        }
    }
    out
}

pub struct Embedder {
    gguf: crate::gguf::Model,
    tokenizer: SimpleTokenizer,
    kind: ArchKind,
    pooling: Pooling,
    dim: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    eps: f32,
    rope_base: f32,
    use_rope: bool,
}

// SAFETY: `crate::gguf::Model` wraps an immutable read-only Windows file mapping;
// `Embedder` only performs concurrent immutable reads across threads.
unsafe impl Send for Embedder {}
unsafe impl Sync for Embedder {}

impl Embedder {
    pub fn load(path: &Path) -> Result<Self, String> {
        let gguf = crate::gguf::Model::open_any(path).map_err(|e| e.to_string())?;
        let arch = gguf.architecture().to_owned();
        let kind = match arch.as_str() {
            "bert" | "nomic-bert" | "jina-bert-v2" | "xlm-roberta" => ArchKind::Encoder,
            "qwen3" | "qwen2" | "llama" => ArchKind::Decoder,
            other => return Err(format!("Unsupported embedding architecture: {other}")),
        };
        let dim = gguf
            .meta_u64("embedding_length")
            .or_else(|| gguf.info("token_embd.weight").ok().map(|t| t.dims[0] as u64))
            .ok_or("missing embedding_length")? as usize;
        let n_layers = gguf.meta_u64("block_count").ok_or("missing block_count")? as usize;
        let n_heads = gguf.meta_u64("attention.head_count").ok_or("missing attention.head_count")? as usize;
        let n_kv_heads = gguf.meta_u64("attention.head_count_kv").unwrap_or(n_heads as u64) as usize;
        let head_dim = gguf
            .meta_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| (dim / n_heads).max(1));
        let max_ctx = gguf.meta_u64("context_length").unwrap_or(512).min(8192) as usize;
        let eps = gguf
            .meta_f32("attention.layer_norm_rms_epsilon")
            .or_else(|| gguf.meta_f32("attention.layer_norm_epsilon"))
            .unwrap_or(if kind == ArchKind::Encoder { 1e-12 } else { 1e-6 });
        let rope_base = gguf.meta_f32("rope.freq_base").unwrap_or(10000.0);
        let has_pos_embd = gguf.info("position_embd.weight").is_ok();
        let use_rope = kind == ArchKind::Decoder || !has_pos_embd || gguf.meta_f32("rope.freq_base").is_some();
        let pooling = match gguf.meta_u64("pooling_type") {
            Some(1) => Pooling::Mean,
            Some(2) => Pooling::Cls,
            Some(3) => Pooling::Last,
            _ => match arch.as_str() {
                "xlm-roberta" => Pooling::Cls,
                "qwen3" | "qwen2" | "llama" => Pooling::Last,
                _ => Pooling::Mean,
            },
        };
        let tokenizer = SimpleTokenizer::from_gguf(&gguf, kind)?;
        Ok(Self {
            gguf,
            tokenizer,
            kind,
            pooling,
            dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            eps,
            rope_base,
            use_rope,
        })
    }

    pub fn embed_tokens(&self, tokens: &[u32], dimensions: Option<usize>) -> Result<Vec<f32>, String> {
        let seq = tokens.len().min(self.max_ctx).max(1);
        let tokens = &tokens[..seq];
        let tok_info = self.gguf.info("token_embd.weight").map_err(|e| e.to_string())?;
        let vocab_rows = tok_info.dims.get(1).copied().unwrap_or(1);
        let mut h = vec![0.0f32; seq * self.dim];
        for (pos, &tid) in tokens.iter().enumerate() {
            let row_idx = (tid as usize).min(vocab_rows.saturating_sub(1));
            let raw = self.gguf.rows("token_embd.weight", row_idx, 1).map_err(|e| e.to_string())?;
            decode_row_into(tok_info.format, raw, &mut h[pos * self.dim..(pos + 1) * self.dim])?;
        }

        if self.kind == ArchKind::Encoder {
            if let Ok(pos_info) = self.gguf.info("position_embd.weight") {
                let mut prow = vec![0.0f32; self.dim];
                let pos_rows = pos_info.dims.get(1).copied().unwrap_or(1);
                for pos in 0..seq {
                    let raw = self.gguf.rows("position_embd.weight", pos.min(pos_rows - 1), 1).map_err(|e| e.to_string())?;
                    decode_row_into(pos_info.format, raw, &mut prow)?;
                    for d in 0..self.dim {
                        h[pos * self.dim + d] += prow[d];
                    }
                }
            }
            if let Ok(tt_info) = self.gguf.info("token_types.weight") {
                let mut trow = vec![0.0f32; self.dim];
                let raw = self.gguf.rows("token_types.weight", 0, 1).map_err(|e| e.to_string())?;
                decode_row_into(tt_info.format, raw, &mut trow)?;
                for pos in 0..seq {
                    for d in 0..self.dim {
                        h[pos * self.dim + d] += trow[d];
                    }
                }
            }
            if let Some(nw) = try_read_vec(&self.gguf, "token_embd_norm.weight") {
                let nb = try_read_vec(&self.gguf, "token_embd_norm.bias");
                layer_norm_inplace(&mut h, seq, self.dim, &nw, nb.as_deref(), self.eps);
            }

            for i in 0..self.n_layers {
                let qkv_name = format!("blk.{i}.attn_qkv.weight");
                let (mut q, mut k, v) = if self.gguf.info(&qkv_name).is_ok() {
                    let b = format!("blk.{i}.attn_qkv.bias");
                    let (qkv, tot) = matmul_gguf(&self.gguf, &qkv_name, Some(&b), &h, seq, self.dim)?;
                    let qd = self.n_heads * self.head_dim;
                    let kvd = self.n_kv_heads * self.head_dim;
                    if tot < qd + 2 * kvd {
                        return Err(format!("{qkv_name}: unexpected qkv dim {tot}"));
                    }
                    let mut q = vec![0.0f32; seq * qd];
                    let mut k = vec![0.0f32; seq * kvd];
                    let mut v = vec![0.0f32; seq * kvd];
                    for pos in 0..seq {
                        let base = pos * tot;
                        q[pos * qd..(pos + 1) * qd].copy_from_slice(&qkv[base..base + qd]);
                        k[pos * kvd..(pos + 1) * kvd].copy_from_slice(&qkv[base + qd..base + qd + kvd]);
                        v[pos * kvd..(pos + 1) * kvd].copy_from_slice(&qkv[base + qd + kvd..base + qd + 2 * kvd]);
                    }
                    (q, k, v)
                } else {
                    let (q, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.attn_q.weight"), Some(&format!("blk.{i}.attn_q.bias")), &h, seq, self.dim)?;
                    let (k, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.attn_k.weight"), Some(&format!("blk.{i}.attn_k.bias")), &h, seq, self.dim)?;
                    let (v, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.attn_v.weight"), Some(&format!("blk.{i}.attn_v.bias")), &h, seq, self.dim)?;
                    (q, k, v)
                };
                if self.use_rope {
                    apply_rope_inplace(&mut q, seq, self.n_heads, self.head_dim, self.rope_base);
                    apply_rope_inplace(&mut k, seq, self.n_kv_heads, self.head_dim, self.rope_base);
                }
                let attn = attention(&q, &k, &v, seq, self.n_heads, self.n_kv_heads, self.head_dim, false);
                let (proj, _) = matmul_gguf(
                    &self.gguf,
                    &format!("blk.{i}.attn_output.weight"),
                    Some(&format!("blk.{i}.attn_output.bias")),
                    &attn,
                    seq,
                    self.n_heads * self.head_dim,
                )?;
                for j in 0..h.len() {
                    h[j] += proj[j];
                }
                if let Some(nw) = try_read_vec(&self.gguf, &format!("blk.{i}.attn_output_norm.weight")) {
                    let nb = try_read_vec(&self.gguf, &format!("blk.{i}.attn_output_norm.bias"));
                    layer_norm_inplace(&mut h, seq, self.dim, &nw, nb.as_deref(), self.eps);
                }

                let gate_name = format!("blk.{i}.ffn_gate.weight");
                let ffn_in = if self.gguf.info(&gate_name).is_ok() {
                    let (mut gate, inter) = matmul_gguf(&self.gguf, &gate_name, Some(&format!("blk.{i}.ffn_gate.bias")), &h, seq, self.dim)?;
                    let (up, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.ffn_up.weight"), Some(&format!("blk.{i}.ffn_up.bias")), &h, seq, self.dim)?;
                    for j in 0..gate.len() {
                        gate[j] = silu(gate[j]) * up[j];
                    }
                    (gate, inter)
                } else {
                    let (mut up, inter) = matmul_gguf(&self.gguf, &format!("blk.{i}.ffn_up.weight"), Some(&format!("blk.{i}.ffn_up.bias")), &h, seq, self.dim)?;
                    for v in &mut up {
                        *v = gelu(*v);
                    }
                    (up, inter)
                };
                let (down, _) = matmul_gguf(
                    &self.gguf,
                    &format!("blk.{i}.ffn_down.weight"),
                    Some(&format!("blk.{i}.ffn_down.bias")),
                    &ffn_in.0,
                    seq,
                    ffn_in.1,
                )?;
                for j in 0..h.len() {
                    h[j] += down[j];
                }
                if let Some(nw) = try_read_vec(&self.gguf, &format!("blk.{i}.layer_output_norm.weight")) {
                    let nb = try_read_vec(&self.gguf, &format!("blk.{i}.layer_output_norm.bias"));
                    layer_norm_inplace(&mut h, seq, self.dim, &nw, nb.as_deref(), self.eps);
                }
            }
        } else {
            // Decoder-based embedding model (Qwen3-Embedding / Qwen2 / Llama)
            for i in 0..self.n_layers {
                let anw = read_vec(&self.gguf, &format!("blk.{i}.attn_norm.weight"))?;
                let xn = rms_norm_out(&h, seq, self.dim, &anw, self.eps);
                let (mut q, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.attn_q.weight"), Some(&format!("blk.{i}.attn_q.bias")), &xn, seq, self.dim)?;
                let (mut k, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.attn_k.weight"), Some(&format!("blk.{i}.attn_k.bias")), &xn, seq, self.dim)?;
                let (v, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.attn_v.weight"), Some(&format!("blk.{i}.attn_v.bias")), &xn, seq, self.dim)?;
                if let Some(qn) = try_read_vec(&self.gguf, &format!("blk.{i}.attn_q_norm.weight")) {
                    rms_norm_heads_inplace(&mut q, seq, self.n_heads, self.head_dim, &qn, self.eps);
                }
                if let Some(kn) = try_read_vec(&self.gguf, &format!("blk.{i}.attn_k_norm.weight")) {
                    rms_norm_heads_inplace(&mut k, seq, self.n_kv_heads, self.head_dim, &kn, self.eps);
                }
                apply_rope_inplace(&mut q, seq, self.n_heads, self.head_dim, self.rope_base);
                apply_rope_inplace(&mut k, seq, self.n_kv_heads, self.head_dim, self.rope_base);
                let attn = attention(&q, &k, &v, seq, self.n_heads, self.n_kv_heads, self.head_dim, true);
                let (proj, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.attn_output.weight"), Some(&format!("blk.{i}.attn_output.bias")), &attn, seq, self.n_heads * self.head_dim)?;
                for j in 0..h.len() {
                    h[j] += proj[j];
                }

                let fnw = read_vec(&self.gguf, &format!("blk.{i}.ffn_norm.weight"))?;
                let fn_in = rms_norm_out(&h, seq, self.dim, &fnw, self.eps);
                let (mut gate, inter) = matmul_gguf(&self.gguf, &format!("blk.{i}.ffn_gate.weight"), None, &fn_in, seq, self.dim)?;
                let (up, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.ffn_up.weight"), None, &fn_in, seq, self.dim)?;
                for j in 0..gate.len() {
                    gate[j] = silu(gate[j]) * up[j];
                }
                let (down, _) = matmul_gguf(&self.gguf, &format!("blk.{i}.ffn_down.weight"), None, &gate, seq, inter)?;
                for j in 0..h.len() {
                    h[j] += down[j];
                }
            }
            if let Some(onw) = try_read_vec(&self.gguf, "output_norm.weight") {
                h = rms_norm_out(&h, seq, self.dim, &onw, self.eps);
            }
        }

        // Pooling
        let mut pooled = vec![0.0f32; self.dim];
        match self.pooling {
            Pooling::Cls => pooled.copy_from_slice(&h[..self.dim]),
            Pooling::Last => pooled.copy_from_slice(&h[(seq - 1) * self.dim..seq * self.dim]),
            Pooling::Mean => {
                let inv = 1.0 / seq as f32;
                for pos in 0..seq {
                    for d in 0..self.dim {
                        pooled[d] += h[pos * self.dim + d] * inv;
                    }
                }
            }
        }
        // Optional Matryoshka truncation
        if let Some(d) = dimensions
            && d >= 1
            && d < pooled.len()
        {
            pooled.truncate(d);
        }
        // L2 normalization
        let norm = pooled.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 && norm.is_finite() {
            for v in &mut pooled {
                *v /= norm;
            }
        }
        Ok(pooled)
    }

    pub fn embed_text(&self, text: &str, dimensions: Option<usize>) -> Result<(Vec<f32>, usize), String> {
        let ids = self.tokenizer.encode(text, self.max_ctx);
        let n = ids.len();
        let emb = self.embed_tokens(&ids, dimensions)?;
        Ok((emb, n))
    }
}

fn cache() -> &'static Mutex<HashMap<PathBuf, Arc<Embedder>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Embedder>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_embedder(path: &Path) -> Result<Arc<Embedder>, String> {
    if let Some(e) = cache().lock().unwrap().get(path).cloned() {
        return Ok(e);
    }
    let loaded = Arc::new(Embedder::load(path)?);
    let mut map = cache().lock().unwrap();
    if map.len() >= 4 {
        map.clear();
    }
    map.insert(path.to_owned(), loaded.clone());
    Ok(loaded)
}

fn encode_base64_f32(vals: &[f32]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { LUT[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { LUT[(n & 63) as usize] as char } else { '=' });
    }
    out
}

enum EmbedInput {
    Text(String),
    Tokens(Vec<u32>),
}

fn parse_inputs(val: &Value) -> Result<Vec<EmbedInput>, &'static str> {
    if let Some(s) = val.as_str() {
        return Ok(vec![EmbedInput::Text(s.to_owned())]);
    }
    if let Some(arr) = val.as_array() {
        if arr.is_empty() {
            return Err("input array must not be empty");
        }
        if arr.iter().all(Value::is_string) {
            return Ok(arr.iter().map(|v| EmbedInput::Text(v.as_str().unwrap_or("").to_owned())).collect());
        }
        if arr.iter().all(Value::is_u64) {
            return Ok(vec![EmbedInput::Tokens(arr.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect())]);
        }
        if arr.iter().all(Value::is_array) {
            let mut out = Vec::with_capacity(arr.len());
            for sub in arr {
                let ids: Vec<u32> = sub
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().ok_or("invalid token id").map(|n| n as u32))
                    .collect::<Result<_, _>>()?;
                out.push(EmbedInput::Tokens(ids));
            }
            return Ok(out);
        }
    }
    Err("input must be a string, array of strings, or token ID array")
}

fn resolve_embedding_path(app: &Shared, model_id: &str) -> Result<PathBuf, Response> {
    let cat = app.control.catalog();
    let Some((m, _, _)) = resolve_model(&cat, model_id) else {
        return Err(error(StatusCode::NOT_FOUND, "Unknown model ID"));
    };
    let is_embed = m
        .capabilities
        .as_ref()
        .is_some_and(|c| c.get("embedding") == Some(&Value::Bool(true)));
    if !is_embed {
        return Err(error(StatusCode::BAD_REQUEST, "Model does not support /v1/embeddings"));
    }
    if let Some(crate::lifecycle::Management::LocalServer { args, .. }) = &m.management
        && let Some(p) = args.get(1)
    {
        return Ok(PathBuf::from(p));
    }
    Err(error(StatusCode::BAD_REQUEST, "Embedding model file path unavailable"))
}

async fn run_embed_batch(
    path: PathBuf,
    inputs: Vec<EmbedInput>,
    dimensions: Option<usize>,
) -> Result<(Vec<Vec<f32>>, usize), Response> {
    tokio::task::spawn_blocking(move || {
        let embedder = get_embedder(&path)?;
        let mut vecs = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0usize;
        for inp in inputs {
            match inp {
                EmbedInput::Text(t) => {
                    let (v, n) = embedder.embed_text(&t, dimensions)?;
                    total_tokens += n;
                    vecs.push(v);
                }
                EmbedInput::Tokens(ids) => {
                    total_tokens += ids.len();
                    let v = embedder.embed_tokens(&ids, dimensions)?;
                    vecs.push(v);
                }
            }
        }
        Ok::<_, String>((vecs, total_tokens))
    })
    .await
    .map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "Embedding task panicked"))?
    .map_err(|msg| error(StatusCode::INTERNAL_SERVER_ERROR, &msg))
}

/// OpenAI-compatible `POST /v1/embeddings`.
pub async fn openai_embeddings(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(model_id) = body["model"].as_str() else {
        return error(StatusCode::BAD_REQUEST, "A model ID is required");
    };
    let inputs = match parse_inputs(&body["input"]) {
        Ok(i) => i,
        Err(msg) => return error(StatusCode::BAD_REQUEST, msg),
    };
    let dimensions = body["dimensions"].as_u64().map(|n| n as usize);
    let as_base64 = body["encoding_format"].as_str() == Some("base64");
    let path = match resolve_embedding_path(&app, model_id) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let _activity = app.control.begin_activity();
    let (vecs, prompt_tokens) = match run_embed_batch(path, inputs, dimensions).await {
        Ok(r) => r,
        Err(r) => return r,
    };
    let data: Vec<Value> = vecs
        .into_iter()
        .enumerate()
        .map(|(index, v)| {
            let emb = if as_base64 { Value::String(encode_base64_f32(&v)) } else { json!(v) };
            json!({ "object": "embedding", "index": index, "embedding": emb })
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": data,
        "model": model_id,
        "usage": { "prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens }
    }))
    .into_response()
}

/// Ollama-compatible `POST /api/embed`.
pub async fn ollama_embed(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(model_id) = body["model"].as_str() else {
        return error(StatusCode::BAD_REQUEST, "model is required");
    };
    let inputs = match parse_inputs(&body["input"]) {
        Ok(i) => i,
        Err(msg) => return error(StatusCode::BAD_REQUEST, msg),
    };
    let dimensions = body["dimensions"].as_u64().map(|n| n as usize);
    let path = match resolve_embedding_path(&app, model_id) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let _activity = app.control.begin_activity();
    let (vecs, prompt_tokens) = match run_embed_batch(path, inputs, dimensions).await {
        Ok(r) => r,
        Err(r) => return r,
    };
    Json(json!({
        "model": model_id,
        "embeddings": vecs,
        "prompt_eval_count": prompt_tokens
    }))
    .into_response()
}

/// Legacy Ollama-compatible `POST /api/embeddings` (`{"model": ..., "prompt": "..."}`).
pub async fn ollama_embeddings_legacy(State(app): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(model_id) = body["model"].as_str() else {
        return error(StatusCode::BAD_REQUEST, "model is required");
    };
    let Some(prompt) = body["prompt"].as_str() else {
        return error(StatusCode::BAD_REQUEST, "prompt is required");
    };
    let path = match resolve_embedding_path(&app, model_id) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let _activity = app.control.begin_activity();
    let (mut vecs, _) = match run_embed_batch(path, vec![EmbedInput::Text(prompt.to_owned())], None).await {
        Ok(r) => r,
        Err(r) => return r,
    };
    Json(json!({ "embedding": vecs.pop().unwrap_or_default() })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf(arch: &str, tokens: &[&str], tensors: &[(&str, &[u64], &[f32])]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kvs: usize = 8;
        buf.extend_from_slice(&(kvs as u64).to_le_bytes());

        // 1. general.architecture
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, arch);
        // 2. embedding_length = 4
        write_str(&mut buf, &format!("{arch}.embedding_length"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        // 3. block_count = 1
        write_str(&mut buf, &format!("{arch}.block_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        // 4. attention.head_count = 2
        write_str(&mut buf, &format!("{arch}.attention.head_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        // 5. context_length = 64
        write_str(&mut buf, &format!("{arch}.context_length"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&64u32.to_le_bytes());
        // 6. pooling_type = 1 (Mean) for bert, 3 (Last) for qwen3
        write_str(&mut buf, &format!("{arch}.pooling_type"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&(if arch == "bert" { 1u32 } else { 3u32 }).to_le_bytes());
        // 7. tokenizer.ggml.model
        write_str(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, if arch == "bert" { "bert" } else { "gpt2" });
        // 8. tokenizer.ggml.tokens
        write_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in tokens {
            write_str(&mut buf, t);
        }

        // Tensor infos (all F32 = format 0)
        let mut offset = 0u64;
        for (name, dims, data) in tensors {
            write_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&offset.to_le_bytes());
            let byte_len = (data.len() * 4) as u64;
            offset += (byte_len + 31) & !31;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for (_, _, data) in tensors {
            for &f in *data {
                buf.extend_from_slice(&f.to_le_bytes());
            }
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        buf
    }

    #[test]
    fn bert_and_qwen3_synthetic_embeddings_produce_unit_vectors() {
        let dir = std::env::temp_dir().join(format!("omega-embed-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let id4 = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let ones4 = [1.0f32; 4];
        let tok_emb = [
            0.1, 0.2, 0.3, 0.4, // 0: [UNK]
            0.5, 0.1, -0.2, 0.3, // 1: [CLS]
            -0.1, 0.4, 0.2, -0.3, // 2: [SEP]
            0.8, -0.2, 0.5, 0.1, // 3: hello
            -0.3, 0.9, 0.1, 0.4, // 4: world
        ];

        // 1. BERT encoder
        let bert_path = dir.join("mini-bert-embed.gguf");
        let bert_bytes = build_synthetic_gguf(
            "bert",
            &["[UNK]", "[CLS]", "[SEP]", "hello", "world"],
            &[
                ("token_embd.weight", &[4, 5], &tok_emb),
                ("token_embd_norm.weight", &[4], &ones4),
                ("blk.0.attn_q.weight", &[4, 4], &id4),
                ("blk.0.attn_k.weight", &[4, 4], &id4),
                ("blk.0.attn_v.weight", &[4, 4], &id4),
                ("blk.0.attn_output.weight", &[4, 4], &id4),
                ("blk.0.attn_output_norm.weight", &[4], &ones4),
                ("blk.0.ffn_up.weight", &[4, 4], &id4),
                ("blk.0.ffn_down.weight", &[4, 4], &id4),
                ("blk.0.layer_output_norm.weight", &[4], &ones4),
            ],
        );
        std::fs::write(&bert_path, &bert_bytes).unwrap();
        let bert = Embedder::load(&bert_path).unwrap();
        assert_eq!(bert.tokenizer.encode("Hello world", 16), [1,3,4,2]);
        let converted = dir.join("converted-bert-embed.gguf");
        std::fs::write(&converted, build_synthetic_gguf(
            "bert", &["[UNK]", "[CLS]", "[SEP]", "▁read", "ing"],
            &[("token_embd.weight", &[4, 5], &tok_emb)],
        )).unwrap();
        let model = crate::gguf::Model::open_any(&converted).unwrap();
        let wp = SimpleTokenizer::from_gguf(&model, ArchKind::Encoder).unwrap();
        assert_eq!(wp.encode("Reading ing", 16), [1,3,4,0,2]);
        let (v1, n1) = bert.embed_text("hello world", None).unwrap();
        assert_eq!(n1, 4); // [CLS] hello world [SEP]
        assert_eq!(v1.len(), 4);
        let norm1: f32 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm1 - 1.0).abs() < 1e-5, "norm={norm1}");
        // Matryoshka truncation + re-normalization
        let (v2, _) = bert.embed_text("hello world", Some(2)).unwrap();
        assert_eq!(v2.len(), 2);
        let norm2: f32 = v2.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm2 - 1.0).abs() < 1e-5);
        assert!(!encode_base64_f32(&v2).is_empty());

        // 2. Qwen3 decoder embedding
        let q3_path = dir.join("mini-qwen3-embed.gguf");
        let ones2 = [1.0f32; 2];
        let q3_bytes = build_synthetic_gguf(
            "qwen3",
            &["<unk>", "hello", "world"],
            &[
                ("token_embd.weight", &[4, 3], &tok_emb[..12]),
                ("blk.0.attn_norm.weight", &[4], &ones4),
                ("blk.0.attn_q.weight", &[4, 4], &id4),
                ("blk.0.attn_k.weight", &[4, 4], &id4),
                ("blk.0.attn_v.weight", &[4, 4], &id4),
                ("blk.0.attn_q_norm.weight", &[2], &ones2),
                ("blk.0.attn_k_norm.weight", &[2], &ones2),
                ("blk.0.attn_output.weight", &[4, 4], &id4),
                ("blk.0.ffn_norm.weight", &[4], &ones4),
                ("blk.0.ffn_gate.weight", &[4, 4], &id4),
                ("blk.0.ffn_up.weight", &[4, 4], &id4),
                ("blk.0.ffn_down.weight", &[4, 4], &id4),
                ("output_norm.weight", &[4], &ones4),
            ],
        );
        std::fs::write(&q3_path, &q3_bytes).unwrap();
        let q3 = Embedder::load(&q3_path).unwrap();
        let (qv, qn) = q3.embed_text("hello", None).unwrap();
        assert_eq!(qn, 1);
        assert_eq!(qv.len(), 4);
        let qnorm: f32 = qv.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((qnorm - 1.0).abs() < 1e-5, "qnorm={qnorm}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
