//! Generic GGUF v3 index with read-only, file-backed tensor rows.
use serde_json::Value;
use std::{
    borrow::Cow,
    collections::BTreeMap,
    error::Error,
    fs::{File, OpenOptions},
    io,
    os::windows::{
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    path::{Path, PathBuf},
    ptr, slice,
    sync::atomic::{AtomicU64, Ordering},
};
use windows_sys::Win32::{
    Storage::FileSystem::FILE_SHARE_READ,
    System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READONLY, UnmapViewOfFile,
    },
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// GGML tensor quantization block geometry: `(elements_per_block, bytes_per_block)`.
pub(crate) fn quant_block_layout(format: u32) -> Option<(usize, usize)> {
    match format {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        2 => Some((32, 18)),    // Q4_0
        3 => Some((32, 20)),    // Q4_1
        6 => Some((32, 22)),    // Q5_0
        7 => Some((32, 24)),    // Q5_1
        8 => Some((32, 34)),    // Q8_0
        9 => Some((32, 36)),    // Q8_1
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        15 => Some((256, 292)), // Q8_K
        16 => Some((256, 66)),  // IQ2_XXS
        17 => Some((256, 74)),  // IQ2_XS
        18 => Some((256, 98)),  // IQ3_XXS
        19 => Some((256, 50)),  // IQ1_S
        20 => Some((32, 18)),   // IQ4_NL
        21 => Some((256, 110)), // IQ3_S
        22 => Some((256, 82)),  // IQ2_S
        23 => Some((256, 136)), // IQ4_XS
        24 => Some((1, 1)),     // I8
        25 => Some((1, 2)),     // I16
        26 => Some((1, 4)),     // I32
        27 => Some((1, 8)),     // I64
        28 => Some((1, 8)),     // F64
        29 => Some((256, 56)),  // IQ1_M
        30 => Some((1, 2)),     // BF16
        34 => Some((256, 54)),  // TQ1_0
        35 => Some((256, 66)),  // TQ2_0
        39 => Some((32, 17)),   // MXFP4
        40 => Some((64, 36)),   // NVFP4
        _ => None,
    }
}

/// Human-readable GGML quantization type name.
pub(crate) fn quant_name(format: u32) -> &'static str {
    match format {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        _ => "UNKNOWN",
    }
}

struct Mapping {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    _file: File,
}

impl Mapping {
    fn new(file: File, size: u64) -> Result<Self> {
        let len = usize::try_from(size)?;
        if len == 0 || len > isize::MAX as usize {
            return Err("GGUF mapping size is out of range".into());
        }
        unsafe {
            let handle = CreateFileMappingW(
                file.as_raw_handle(),
                ptr::null(),
                PAGE_READONLY,
                0,
                0,
                ptr::null(),
            );
            if handle.is_null() {
                return Err(io::Error::last_os_error().into());
            }
            let handle = OwnedHandle::from_raw_handle(handle);
            let view = MapViewOfFile(handle.as_raw_handle(), FILE_MAP_READ, 0, 0, len);
            if view.Value.is_null() {
                return Err(io::Error::last_os_error().into());
            }
            Ok(Self {
                view,
                len,
                _file: file,
            })
        }
    }

    fn bytes(&self) -> &[u8] {
        // The map is valid for len bytes. Holding the file open read-shared
        // prevents other file opens for writing while these slices are live.
        unsafe { slice::from_raw_parts(self.view.Value.cast(), self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { UnmapViewOfFile(self.view) };
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("GGUF offset overflow")?;
        let slice = self.data.get(self.pos..end).ok_or("unexpected EOF in GGUF")?;
        self.pos = end;
        Ok(slice)
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        let end = self.pos.checked_add(n).ok_or("GGUF offset overflow")?;
        if end > self.data.len() {
            return Err("unexpected EOF in GGUF".into());
        }
        self.pos = end;
        Ok(())
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u32le(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64le(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn str_bytes(&mut self) -> Result<&'a [u8]> {
        let len = usize::try_from(self.u64le()?)?;
        if len > 16 << 20 {
            return Err("oversized GGUF string".into());
        }
        self.take(len)
    }
    fn string(&mut self) -> Result<String> {
        Ok(std::str::from_utf8(self.str_bytes()?)?.to_owned())
    }
    fn skip_string(&mut self) -> Result<()> {
        let len = usize::try_from(self.u64le()?)?;
        if len > 16 << 20 {
            return Err("oversized GGUF string".into());
        }
        self.skip(len)
    }
}
fn scalar_size(t: u32) -> Option<usize> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}
fn mix_hash(h: &mut [u64; 2], bytes: &[u8]) {
    let mut a = h[0] ^ (bytes.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    let mut b = h[1] ^ (bytes.len() as u64).wrapping_mul(0xbf58476d1ce4e5b9);
    for &byte in bytes {
        a = (a ^ byte as u64).wrapping_mul(0x100000001b3);
        b = b.rotate_left(13) ^ (byte as u64).wrapping_mul(0x94d049bb133111eb);
    }
    a ^= a >> 30;
    a = a.wrapping_mul(0xbf58476d1ce4e5b9);
    b ^= b >> 27;
    b = b.wrapping_mul(0x94d049bb133111eb);
    h[0] = a;
    h[1] = b;
}
fn value(r: &mut Cursor<'_>, t: u32, keep: bool) -> Result<Value> {
    if !keep {
        match t {
            8 => r.skip_string()?,
            9 => {
                let element = r.u32le()?;
                let count = usize::try_from(r.u64le()?)?;
                if count > 16_777_216 || element == 9 {
                    return Err("invalid GGUF array".into());
                }
                if let Some(sz) = scalar_size(element) {
                    r.skip(count.checked_mul(sz).ok_or("GGUF array overflow")?)?;
                } else if element == 8 {
                    for _ in 0..count {
                        r.skip_string()?;
                    }
                } else {
                    return Err(format!("unknown GGUF metadata type {element}").into());
                }
            }
            _ => {
                let sz = scalar_size(t).ok_or_else(|| format!("unknown GGUF metadata type {t}"))?;
                r.skip(sz)?;
            }
        }
        return Ok(Value::Null);
    }
    Ok(match t {
        0 => r.bytes::<1>()?[0].into(),
        1 => (r.bytes::<1>()?[0] as i8).into(),
        2 => u16::from_le_bytes(r.bytes()?).into(),
        3 => i16::from_le_bytes(r.bytes()?).into(),
        4 => r.u32le()?.into(),
        5 => i32::from_le_bytes(r.bytes()?).into(),
        6 => f32::from_le_bytes(r.bytes()?).into(),
        7 => (r.bytes::<1>()?[0] != 0).into(),
        8 => r.string()?.into(),
        9 => {
            let element = r.u32le()?;
            let count = r.u64le()?;
            if count > 16_777_216 || element == 9 {
                return Err("invalid GGUF array".into());
            }
            let mut values = Vec::with_capacity(count as usize);
            for _ in 0..count {
                values.push(value(r, element, true)?);
            }
            values.into()
        }
        10 => r.u64le()?.into(),
        11 => i64::from_le_bytes(r.bytes()?).into(),
        12 => f64::from_le_bytes(r.bytes()?).into(),
        _ => return Err(format!("unknown GGUF metadata type {t}").into()),
    })
}

#[derive(Clone, serde::Serialize)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub format: u32,
    pub offset: u64,
    pub row_bytes: usize,
}

impl Tensor {
    pub fn byte_len(&self) -> Result<usize> {
        self.dims[1..]
            .iter()
            .try_fold(self.row_bytes, |a, b| a.checked_mul(*b))
            .ok_or_else(|| "tensor overflow".into())
    }
}

// A cache entry owns parsed metadata only. A fresh read-only mapping and
// cache_id are mandatory on every open, even on a hit. Header comparison
// catches in-place replacements that preserve file size and timestamps.
#[derive(Clone)]
struct Index {
    stamp:(PathBuf,u64,std::time::SystemTime,bool,Option<String>),
    header:Vec<u8>,
    tensors:BTreeMap<String,Tensor>,
    meta:BTreeMap<String,Value>,
    architecture:String,
    vocab_len:usize,
    vocab_hash:[u64;2],
    endoftext_id:Option<usize>,
    extra_eog_ids:Vec<usize>,
}
static INDEX:std::sync::Mutex<Vec<Index>>=std::sync::Mutex::new(Vec::new());
pub struct Model {
    pub tensors: BTreeMap<String, Tensor>,
    pub meta: BTreeMap<String, Value>,
    mapping: Mapping,
    path: PathBuf,
    architecture: String,
    pub(crate) vocab_len: usize,
    pub(crate) vocab_hash: [u64; 2],
    endoftext_id: Option<usize>,
    extra_eog_ids: Vec<usize>,
    pub(crate) cache_id: u64,
}
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(0);

impl Model {
    #[allow(dead_code)]
    pub(crate) fn tensor_region(&self) -> Result<&[u8]> {
        let first = self.tensors.values().map(|t| t.offset).min().ok_or("empty GGUF")?;
        Ok(&self.mapping.bytes()[usize::try_from(first)?..])
    }

    pub(crate) fn tensor_region_source(&self) -> Result<(&Path, u64, &[u8])> {
        let first = self.tensors.values().map(|t| t.offset).min().ok_or("empty GGUF")?;
        Ok((&self.path, first, &self.mapping.bytes()[usize::try_from(first)?..]))
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::open_architecture(path, "inkling2_loop")
    }

    /// Re-read only the BPE tables when a native tokenizer is requested.
    pub(crate) fn bpe_arrays(&self) -> Result<[Vec<Value>;3]> {
        let mut r = Cursor { data: self.mapping.bytes(), pos: 16 };
        let mut arrays = std::array::from_fn(|_| Vec::new());
        for _ in 0..r.u64le()? {
            let key = r.string()?;
            let ty = r.u32le()?;
            let index = ["tokenizer.ggml.tokens","tokenizer.ggml.token_type","tokenizer.ggml.merges"]
                .iter().position(|k| *k == key);
            let field = value(&mut r, ty, index.is_some())?;
            if let Some(i) = index {
                let Value::Array(entries) = field else { return Err("expected BPE array".into()) };
                arrays[i] = entries;
            }
        }
        if arrays.iter().any(Vec::is_empty) { return Err("incomplete BPE tables".into()) }
        Ok(arrays)
    }

    pub fn open_any(path: &Path) -> Result<Self> {
        Self::open_internal(path, None)
    }

    pub(crate) fn open_architecture(path: &Path, architecture: &str) -> Result<Self> {
        Self::open_internal(path, Some(architecture))
    }

    fn open_internal(path: &Path, expected_arch: Option<&str>) -> Result<Self> {
        Self::open_shard(path, expected_arch, false)
    }

    fn open_shard(path: &Path, expected_arch: Option<&str>, secondary: bool) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)?;
        let attrs=file.metadata()?;
        let size = attrs.len();
        let mapping = Mapping::new(file, size)?;
        let stamp=attrs.modified().ok().filter(|_|crate::weight_io::fast())
            .map(|mtime|(path.to_owned(),size,mtime,secondary,expected_arch.map(str::to_owned)));
        if let Some(stamp)=&stamp{
            let index=INDEX.lock().unwrap();
            if let Some(i)=index.iter().find(|i|&i.stamp==stamp && mapping.bytes().starts_with(&i.header)){
                crate::startup::hit();
                return Ok(Self{mapping,path:path.to_owned(),architecture:i.architecture.clone(),
                    vocab_len:i.vocab_len,vocab_hash:i.vocab_hash,endoftext_id:i.endoftext_id,
                    extra_eog_ids:i.extra_eog_ids.clone(),cache_id:NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
                    tensors:i.tensors.clone(),meta:i.meta.clone()});
            }
        }
        let mut r = Cursor { data: mapping.bytes(), pos: 0 };
        if &r.bytes::<4>()? != b"GGUF" || r.u32le()? != 3 {
            return Err("expected GGUF v3".into());
        }
        let count = r.u64le()?;
        let kv = r.u64le()?;
        if count > 100_000 || kv > 100_000 {
            return Err("invalid GGUF counts".into());
        }
        let mut meta = BTreeMap::new();
        let mut vocab_len = 0usize;
        let mut vocab_hash = [0xcbf29ce484222325u64, 0x243f6a8885a308d3u64];
        let mut endoftext_id = None;
        let mut extra_eog_ids = Vec::new();
        let mut detected_arch: Option<String> = expected_arch.map(str::to_owned);
        for _ in 0..kv {
            let key = r.string()?;
            let ty = r.u32le()?;
            if key == "tokenizer.ggml.tokens" && ty == 9 {
                let element = r.u32le()?;
                let n = usize::try_from(r.u64le()?)?;
                if element != 8 || n > 16_777_216 {
                    return Err("invalid GGUF vocabulary array".into());
                }
                vocab_len = n;
                for i in 0..n {
                    let tok = r.str_bytes()?;
                    mix_hash(&mut vocab_hash, tok);
                    if endoftext_id.is_none() && tok == b"<|endoftext|>" {
                        endoftext_id = Some(i);
                    } else if matches!(tok, b"<|fim_pad|>" | b"<|repo_name|>" | b"<|file_sep|>")
                        && !extra_eog_ids.contains(&i)
                    {
                        extra_eog_ids.push(i);
                    } else if detected_arch
                        .as_deref()
                        .is_some_and(crate::std_transformer::config::is_std_arch)
                        && (matches!(tok, b"<|eot_id|>" | b"<|end_of_text|>" | b"<|im_end|>" | b"<end_of_turn>")
                            || (detected_arch.as_deref() == Some("phi3") && tok == b"<|end|>")
                            || (detected_arch.as_deref() == Some("gpt-oss")
                                && matches!(tok, b"<|return|>" | b"<|call|>")))
                        && !extra_eog_ids.contains(&i)
                    {
                        extra_eog_ids.push(i);
                    }
                }
                continue;
            }
            let keep = key.split_once('.').is_some_and(|(prefix, _)| {
                detected_arch.as_deref().is_none_or(|arch| prefix == arch)
                    && !matches!(prefix, "tokenizer" | "general" | "quantize")
            }) || matches!(
                key.as_str(),
                "general.architecture"
                    | "split.no" | "split.count" | "split.tensors.count"
                    | "general.name"
                    | "general.alignment"
                    | "tokenizer.ggml.pre" | "tokenizer.ggml.model"
                    | "tokenizer.chat_template"
                    | "tokenizer.ggml.bos_token_id"
                    | "tokenizer.ggml.add_bos_token"
                    | "tokenizer.ggml.eos_token_id"
                    | "tokenizer.ggml.eot_token_id"
                    | "tokenizer.ggml.eom_token_id"
                    | "tokenizer.ggml.mask_token_id"
                    | "tokenizer.ggml.cls_token_id"
                    | "tokenizer.ggml.sep_token_id"
                    | "tokenizer.ggml.unk_token_id"
                    | "tokenizer.ggml.pad_token_id"
            );
            let v = value(&mut r, ty, keep)?;
            if keep {
                if key == "general.architecture" {
                    if let Some(arch) = v.as_str() {
                        detected_arch = Some(arch.to_owned());
                    }
                }
                meta.insert(key, v);
            }
        }
        let architecture = meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .or_else(|| if secondary && !meta.contains_key("general.architecture") {expected_arch} else {None})
            .ok_or("missing general.architecture")?
            .to_owned();
        if let Some(expected) = expected_arch {
            if architecture != expected {
                return Err(format!("expected {expected} architecture, found {architecture}").into());
            }
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..count {
            let name = r.string()?;
            let nd = r.u32le()?;
            if !(1..=4).contains(&nd) {
                return Err("invalid dimensions".into());
            }
            let dims = (0..nd)
                .map(|_| Ok(usize::try_from(r.u64le()?)?))
                .collect::<Result<Vec<_>>>()?;
            let format = r.u32le()?;
            let offset = r.u64le()?;
            let (block, b) = quant_block_layout(format)
                .ok_or_else(|| format!("{name}: unsupported type {format}"))?;
            if dims.contains(&0) || dims[0] % block != 0 {
                return Err(format!("{name}: invalid block dimensions").into());
            }
            let row_bytes = (dims[0] / block).checked_mul(b).ok_or("row overflow")?;
            if tensors
                .insert(
                    name,
                    Tensor {
                        dims,
                        format,
                        offset,
                        row_bytes,
                    },
                )
                .is_some()
            {
                return Err("duplicate tensor".into());
            }
        }
        let align = meta
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32);
        if !align.is_power_of_two() {
            return Err("invalid alignment".into());
        }
        let start = (r.pos as u64)
            .checked_next_multiple_of(align)
            .ok_or("GGUF alignment overflow")?;
        for t in tensors.values_mut() {
            t.offset = t.offset.checked_add(start).ok_or("offset overflow")?;
            let len = t.byte_len()?;
            if t.offset
                .checked_add(len as u64)
                .is_none_or(|end| end > size)
            {
                return Err("truncated weights".into());
            }
        }
        if let Some(stamp)=stamp.filter(|_|r.pos<=16<<20){
            let mut index=INDEX.lock().unwrap();
            index.retain(|i|i.stamp.0!=stamp.0 || i.stamp.3!=secondary || i.stamp.4!=stamp.4);
            if index.len()>=10{index.remove(0);}
            index.push(Index{stamp,header:mapping.bytes()[..r.pos].to_vec(),tensors:tensors.clone(),
                meta:meta.clone(),architecture:architecture.clone(),vocab_len,vocab_hash,endoftext_id,
                extra_eog_ids:extra_eog_ids.clone()});
        }
        Ok(Self {
            mapping,
            path: path.to_path_buf(),
            architecture,
            vocab_len,
            vocab_hash,
            endoftext_id,
            extra_eog_ids,
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            meta,
            tensors,
        })
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    #[allow(dead_code)]
    pub fn model_name(&self) -> Option<&str> {
        self.meta.get("general.name").and_then(Value::as_str)
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.meta.get("tokenizer.chat_template").and_then(Value::as_str)
    }

    #[allow(dead_code)]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.mapping.bytes()
    }

    pub fn meta_raw(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }

    pub fn vocab_size(&self) -> usize {
        self.meta
            .get(&format!("{}.vocab_size_unpadded", self.architecture))
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(self.vocab_len)
    }

    #[allow(dead_code)]
    pub fn has_format(&self, format: u32) -> bool {
        self.tensors.values().any(|t| t.format == format)
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors
            .values()
            .filter_map(|t| t.byte_len().ok())
            .map(|n| n as u64)
            .sum()
    }

    /// Total bytes of active trunk tensors (excluding MTP `blk.{il}.*` where `il >= active_layers`).
    pub fn trunk_tensor_bytes(&self, active_layers: usize) -> u64 {
        self.tensors
            .iter()
            .filter(|(name, _)| !is_mtp_block_tensor(name, active_layers))
            .filter_map(|(_, t)| t.byte_len().ok())
            .map(|n| n as u64)
            .sum()
    }

    /// Contiguous file region `(path, start_offset, byte_len)` covering all active trunk tensors.
    pub(crate) fn trunk_region_source(&self, active_layers: usize) -> Result<(&Path, u64, usize)> {
        let mut first = u64::MAX;
        let mut end = 0u64;
        for (name, t) in &self.tensors {
            if is_mtp_block_tensor(name, active_layers) {
                continue;
            }
            first = first.min(t.offset);
            let t_end = t
                .offset
                .checked_add(t.byte_len()? as u64)
                .ok_or("trunk offset overflow")?;
            end = end.max(t_end);
        }
        if first >= end {
            return Err("empty trunk tensor region".into());
        }
        let len = usize::try_from(end - first)?;
        Ok((&self.path, first, len))
    }

    pub fn meta_u64(&self, suffix: &str) -> Option<u64> {
        self.meta
            .get(&format!("{}.{suffix}", self.architecture))
            .and_then(Value::as_u64)
    }

    pub fn meta_f32(&self, suffix: &str) -> Option<f32> {
        self.meta
            .get(&format!("{}.{suffix}", self.architecture))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
    }

    pub fn info(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing {name}").into())
    }

    pub fn end_tokens(&self) -> Result<Vec<usize>> {
        let vocab_limit = self.vocab_size();
        if vocab_limit == 0 {
            return Err("missing GGUF vocabulary".into());
        }
        let mut end = vec![];
        for suffix in ["eos_token_id", "eot_token_id", "eom_token_id"] {
            if let Some(value) = self.meta.get(&format!("tokenizer.ggml.{suffix}")) {
                let id = value.as_u64().ok_or("invalid GGUF end token ID")?;
                let id = usize::try_from(id)?;
                if id >= vocab_limit {
                    return Err("end token outside unpadded vocabulary".into());
                }
                if !end.contains(&id) {
                    end.push(id);
                }
            }
        }
        if let Some(id) = self.endoftext_id {
            if id < vocab_limit && !end.contains(&id) {
                end.push(id);
            }
        }
        for &id in &self.extra_eog_ids {
            if id < vocab_limit && !end.contains(&id) {
                end.push(id);
            }
        }
        if end.is_empty() {
            return Err("missing GGUF end tokens".into());
        }
        Ok(end)
    }

    pub fn rows(&self, name: &str, first: usize, count: usize) -> Result<&[u8]> {
        let t = self.info(name)?;
        let rows = t.dims[1..].iter().product();
        if first.checked_add(count).is_none_or(|end| end > rows) {
            return Err(format!("{name}: row out of bounds").into());
        }
        let start = usize::try_from(t.offset)? + first * t.row_bytes;
        let end = start + count * t.row_bytes;
        self.mapping
            .bytes()
            .get(start..end)
            .ok_or_else(|| "GGUF rows outside mapping".into())
    }

    pub fn floats(&self, name: &str) -> Result<Cow<'_, [f32]>> {
        let t = self.info(name)?;
        if t.format != 0 {
            return Err(format!("{name}: expected F32").into());
        }
        let data = self.rows(name, 0, t.dims[1..].iter().product())?;
        #[cfg(target_endian = "little")]
        {
            // The read-only mapping outlives the result, and every bit pattern
            // is valid for f32. Borrow only when the whole range is aligned.
            let (prefix, floats, suffix) = unsafe { data.align_to::<f32>() };
            if prefix.is_empty() && suffix.is_empty() {
                return Ok(Cow::Borrowed(floats));
            }
        }
        Ok(Cow::Owned(
            data.chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
        ))
    }
}

pub(crate) fn is_mtp_block_tensor(name: &str, active_layers: usize) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((idx_str, _)) = rest.split_once('.') else {
        return false;
    };
    idx_str.parse::<usize>().is_ok_and(|il| il >= active_layers)
}

#[cfg(test)]
mod tests {
    use super::quant_block_layout;

    #[test]
    fn cached_index_reopens_mapping_and_invalidates_changed_header(){
        let path=std::env::temp_dir().join(format!("omega-index-{}.gguf",std::process::id()));
        let mut bytes=b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(20u64.to_le_bytes());
        bytes.extend(b"general.architecture");
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        bytes.extend(b"abc");
        bytes.resize(96,0);
        std::fs::write(&path,&bytes).unwrap();
        let a=super::Model::open_any(&path).unwrap();
        let b=super::Model::open_any(&path).unwrap();
        assert_ne!(a.cache_id,b.cache_id);
        assert_eq!(b.architecture(),"abc");
        if crate::weight_io::fast(){
            assert_eq!(super::INDEX.lock().unwrap().iter().filter(|i|i.stamp.0==path).count(),1);
        }
        drop((a,b));
        bytes[64]=b'z';
        std::fs::write(&path,&bytes).unwrap();
        assert_eq!(super::Model::open_any(&path).unwrap().architecture(),"zbc");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn supports_all_standard_and_inkling_quant_layouts() {
        let cases = [
            (0, (1, 4)),     // F32
            (1, (1, 2)),     // F16
            (2, (32, 18)),   // Q4_0
            (8, (32, 34)),   // Q8_0
            (12, (256, 144)), // Q4_K
            (13, (256, 176)), // Q5_K
            (14, (256, 210)), // Q6_K
            (11, (256, 110)), // Q3_K
            (18, (256, 98)), // IQ3_XXS
            (20, (32, 18)), // IQ4_NL
            (21, (256, 110)), // IQ3_S
            (23, (256, 136)), // IQ4_XS
            (30, (1, 2)),    // BF16
            (39, (32, 17)),  // MXFP4
            (40, (64, 36)),  // NVFP4
        ];
        for (fmt, expected) in cases {
            assert_eq!(quant_block_layout(fmt), Some(expected));
        }
        assert_eq!(quant_block_layout(999), None);
    }
}

/// Keep offsets local to their own mapping. The caller chooses residency per tensor.
pub(crate) struct Shards {
    pub files: Vec<Model>,
    owners: BTreeMap<String, usize>,
}

impl Shards {
    pub fn open(paths: &[PathBuf]) -> Result<Self> {
        let first = Model::open_any(paths.first().ok_or("missing GGUF paths")?)?;
        let total = first.meta.get("split.tensors.count").and_then(Value::as_u64)
            .ok_or("missing split tensor count")?;
        if first.meta.get("split.count").and_then(Value::as_u64) != Some(paths.len() as u64) {
            return Err("incomplete GGUF set".into());
        }
        let mut files = vec![first];
        for path in &paths[1..] {
            let shard = Model::open_shard(path, Some(files[0].architecture()), true)?;
            files.push(shard);
        }
        let mut owners = BTreeMap::new();
        for (i, file) in files.iter().enumerate() {
            for (key, expected) in [("split.no", i as u64), ("split.count", files.len() as u64),
                                    ("split.tensors.count", total)] {
                if file.meta.get(key).and_then(Value::as_u64) != Some(expected) {
                    return Err(format!("shard {i}: inconsistent {key}").into());
                }
            }
            let mut end = 0;
            let mut tensors: Vec<_> = file.tensors.iter().collect();
            tensors.sort_unstable_by_key(|(_,t)| t.offset);
            for (name,t) in tensors {
                if t.offset < end || owners.insert(name.clone(),i).is_some() {
                    return Err(format!("duplicate or overlapping tensor {name}").into());
                }
                end = t.offset.checked_add(t.byte_len()? as u64).ok_or("offset overflow")?;
            }
        }
        if owners.len() as u64 != total { return Err("split tensor count mismatch".into()); }
        Ok(Self { files, owners })
    }

    pub fn owner(&self, name: &str) -> Result<&Model> {
        self.owners.get(name).map(|i| &self.files[*i]).ok_or_else(|| format!("missing {name}").into())
    }
}
