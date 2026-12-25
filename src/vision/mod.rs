//! Native Vision (multimodal image) support: zero-dependency WIC image decoding,
//! preprocessing, and native HIP ViT encoders (Qwen3-VL `qwen3vl_merger`, Inkling 2 Mini `inkling2v`, Muse Glimmer 1.5).
#![allow(dead_code)]

pub mod cache;
pub mod image;
pub mod inkling2v;
pub mod muse_glimmer;
pub mod qwen3vl;

use crate::gguf::Model as GgufModel;
use crate::qwen35::hip_ctx::{DeviceBuffer, PinnedBytes, QwenHip};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

/// Packs all 1D `f32` ViT tensors (`ln_w`, `ln_b`, `bias`, `ls`) once at `load()` time
/// so `encode_on_hip()` uploads them in a single H2D copy instead of 300-400 sync stalls.
pub(crate) struct Packed1D {
    data: Vec<f32>,
    offsets: HashMap<String, usize>,
}

impl Packed1D {
    pub fn from_gguf(gguf: &GgufModel) -> Self {
        let mut data = Vec::new();
        let mut offsets = HashMap::new();
        let mut names: Vec<&String> = gguf
            .tensors
            .iter()
            .filter(|(name, info)| {
                info.dims.len() == 1
                    && !name.contains("position_embd")
                    && !name.contains("class_embd")
            })
            .map(|(name, _)| name)
            .collect();
        names.sort_unstable();
        for name in names {
            if let Ok(vals) = gguf.floats(name) {
                let byte_off = data.len() * 4;
                data.extend_from_slice(&vals);
                // Keep 16-byte alignment for every 1D vector
                while (data.len() * 4) % 16 != 0 {
                    data.push(0.0);
                }
                offsets.insert(name.clone(), byte_off);
            }
        }
        Self { data, offsets }
    }

    pub fn upload(&self, hip: &QwenHip) -> image::Result<DeviceBuffer> {
        let byte_len = (self.data.len() * 4).max(16);
        let buf = hip.alloc(byte_len).map_err(|e| e.to_string())?;
        if !self.data.is_empty() {
            let raw = unsafe {
                std::slice::from_raw_parts(self.data.as_ptr().cast::<u8>(), self.data.len() * 4)
            };
            hip.copy_h2d_sync(buf.ptr(), raw).map_err(|e| e.to_string())?;
        }
        Ok(buf)
    }

    #[inline]
    pub fn ptr(&self, buf: &DeviceBuffer, name: &str) -> Option<*mut c_void> {
        self.offsets.get(name).map(|&off| buf.offset(off))
    }
}

/// Double-buffered pinned async H2D weight streamer (transient GPU buffers, 0 B permanent VRAM).
pub(crate) struct WeightStreamer {
    dev: [DeviceBuffer; 2],
    pinned: [PinnedBytes; 2],
    events: [*mut c_void; 2],
    in_flight: [bool; 2],
    slot: usize,
    api: std::rc::Rc<crate::qwen35::hip_ctx::HipApi>,
}

impl WeightStreamer {
    pub fn new(hip: &QwenHip, max_bytes: usize) -> image::Result<Self> {
        let d0 = hip.alloc(max_bytes).map_err(|e| e.to_string())?;
        let d1 = hip.alloc(max_bytes).map_err(|e| e.to_string())?;
        let p0 = hip.pinned_bytes(max_bytes).map_err(|e| e.to_string())?;
        let p1 = hip.pinned_bytes(max_bytes).map_err(|e| e.to_string())?;
        let mut e0 = std::ptr::null_mut();
        let mut e1 = std::ptr::null_mut();
        unsafe {
            let rc0 = (hip.api.event_create)(&mut e0, 2);
            let rc1 = (hip.api.event_create)(&mut e1, 2);
            if rc0 != 0 || rc1 != 0 {
                if !e0.is_null() { let _ = (hip.api.event_destroy)(e0); }
                if !e1.is_null() { let _ = (hip.api.event_destroy)(e1); }
                return Err(format!("hipEventCreateWithFlags failed: {rc0}/{rc1}").into());
            }
        }
        Ok(Self {
            dev: [d0, d1],
            pinned: [p0, p1],
            events: [e0, e1],
            in_flight: [false, false],
            slot: 0,
            api: std::rc::Rc::clone(&hip.api),
        })
    }

    /// Stage `raw` into pinned host memory and enqueue an async H2D DMA on `hip.stream`.
    /// Call `mark_done(hip, slot)` right after launching the kernel that consumes the returned pointer.
    pub fn stage_async(&mut self, hip: &QwenHip, raw: &[u8]) -> image::Result<(*mut c_void, usize)> {
        let s = self.slot;
        self.slot ^= 1;
        if self.in_flight[s] {
            unsafe {
                let rc = (self.api.event_sync)(self.events[s]);
                if rc != 0 {
                    return Err(format!("hipEventSynchronize failed: {rc}").into());
                }
            }
            self.in_flight[s] = false;
        }
        self.pinned[s].as_mut_slice()[..raw.len()].copy_from_slice(raw);
        hip.copy_h2d_async(self.dev[s].ptr(), self.pinned[s].ptr(), raw.len())
            .map_err(|e| e.to_string())?;
        Ok((self.dev[s].ptr(), s))
    }

    pub fn mark_done(&mut self, hip: &QwenHip, slot: usize) -> image::Result<()> {
        unsafe {
            let rc = (self.api.event_record)(self.events[slot], hip.stream);
            if rc != 0 {
                return Err(format!("hipEventRecord failed: {rc}").into());
            }
        }
        self.in_flight[slot] = true;
        Ok(())
    }
}

impl Drop for WeightStreamer {
    fn drop(&mut self) {
        for &e in &self.events {
            if !e.is_null() {
                unsafe {
                    let _ = (self.api.event_destroy)(e);
                }
            }
        }
    }
}

/// Spawn a low-overhead background thread to warm the OS page cache for `mmproj`
/// so the first image request does not suffer a cold page-fault spike (+0 ms startup, 0 B VRAM).
pub(crate) fn spawn_prefetch(path: &Path) {
    if std::env::var("OMEGA_VISION_PREFETCH").as_deref() == Ok("0") {
        return;
    }
    let p = path.to_path_buf();
    let _ = std::thread::Builder::new()
        .name("mmproj-prefetch".into())
        .spawn(move || {
            use std::io::Read;
            if let Ok(mut f) = std::fs::File::open(&p) {
                let mut buf = vec![0u8; 4 * 1024 * 1024];
                while let Ok(n) = f.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                }
            }
        });
}
