//! GGUF v3 index with read-only, file-backed tensor rows.
use super::Result;
use serde_json::Value;
use std::{
    borrow::Cow,
    collections::BTreeMap,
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
pub struct Model {
    pub tensors: BTreeMap<String, Tensor>,
    pub meta: BTreeMap<String, Value>,
    mapping: Mapping,
    path: PathBuf,
    pub(super) vocab_len: usize,
    pub(super) vocab_hash: [u64; 2],
    endoftext_id: Option<usize>,
    pub(super) cache_id: u64,
}
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(0);
impl Model {
    pub(super) fn tensor_region(&self) -> Result<&[u8]> {
        let first = self.tensors.values().map(|t| t.offset).min().ok_or("empty GGUF")?;
        Ok(&self.mapping.bytes()[usize::try_from(first)?..])
    }

    pub(crate) fn tensor_region_source(&self) -> Result<(&Path, u64, &[u8])> {
        let first = self.tensors.values().map(|t| t.offset).min().ok_or("empty GGUF")?;
        Ok((&self.path, first, &self.mapping.bytes()[usize::try_from(first)?..]))
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::open_architecture(path,"inkling2_loop")
    }

    pub(super) fn open_architecture(path: &Path, architecture: &str) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)?;
        let size = file.metadata()?.len();
        let mapping = Mapping::new(file, size)?;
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
                    if i < super::VOCAB_SIZE && endoftext_id.is_none() && tok == b"<|endoftext|>" {
                        endoftext_id = Some(i);
                    }
                }
                continue;
            }
            let keep = key.split_once('.').is_some_and(|(prefix,_)| prefix==architecture)
                || (architecture=="dflash" && key=="tokenizer.ggml.mask_token_id")
                || matches!(
                    key.as_str(),
                    "general.architecture"
                        | "general.alignment"
                        | "tokenizer.ggml.eos_token_id"
                        | "tokenizer.ggml.eot_token_id"
                        | "tokenizer.ggml.eom_token_id"
                );
            let v = value(&mut r, ty, keep)?;
            if keep {
                meta.insert(key, v);
            }
        }
        if meta.get("general.architecture").and_then(Value::as_str) != Some(architecture) {
            return Err(format!("expected {architecture} architecture").into());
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
            let (block, b) = match format {
                0 => (1, 4),
                8 => (32, 34),
                13 => (256, 176),
                30 => (1, 2),
                40 => (64, 36),
                _ => return Err(format!("{name}: unsupported type {format}").into()),
            };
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
            let len = t.dims[1..]
                .iter()
                .try_fold(t.row_bytes, |a, b| a.checked_mul(*b))
                .ok_or("tensor overflow")?;
            if t.offset
                .checked_add(len as u64)
                .is_none_or(|end| end > size)
            {
                return Err("truncated weights".into());
            }
        }
        Ok(Self {
            mapping,
            path: path.to_path_buf(),
            vocab_len,
            vocab_hash,
            endoftext_id,
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            meta,
            tensors,
        })
    }
    pub fn info(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing {name}").into())
    }
    pub fn end_tokens(&self) -> Result<Vec<usize>> {
        if self.vocab_len == 0 {
            return Err("missing GGUF vocabulary".into());
        }
        let mut end = vec![];
        for suffix in ["eos_token_id", "eot_token_id", "eom_token_id"] {
            if let Some(value) = self.meta.get(&format!("tokenizer.ggml.{suffix}")) {
                let id = value.as_u64().ok_or("invalid GGUF end token ID")?;
                let id = usize::try_from(id)?;
                if id >= super::VOCAB_SIZE {
                    return Err("end token outside unpadded vocabulary".into());
                }
                end.push(id);
            }
        }
        if let Some(id) = self.endoftext_id {
            end.push(id);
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
