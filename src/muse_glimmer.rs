//! Muse Glimmer 1.5 30B (INT4-Q4_K) pure HIP inference engine.
//! Architecture: 52-layer dense transformer with [SWA(2048)+RoPE x 3, Global+NoPE x 1],
//! unweighted embedding RMSNorm, QK-Norm, sigmoid attention output gate,
//! post-attn/post-FFN RMSNorm (eps=1e-8), and final logit scale + tanh softcap.
pub(crate) mod atem;
pub(crate) mod dflash;
use crate::gguf::Model;
use crate::qwen35::hip_ctx::{CapturedGraph, DeviceBuffer, LoadedModule, QwenHip};
use serde_json::json;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    error::Error,
    ffi::{CString, c_void},
    path::{Path, PathBuf},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Ptr = *mut c_void;

const Q8_BLOCK_BYTES: usize = 40;
const MAX_SPLITS: usize = 64;
pub(crate) const PREFILL_CHUNK: usize = 128;

static PROF_QKVG_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_ROPE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_ATTN_SWA_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_ATTN_GLOB_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_O_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_FFN_GU_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_FFN_DOWN_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_INJECT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_DEQUANT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_FP16_GEMM_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn choose_splits(len: usize) -> i32 {
    if len <= 256 {
        1
    } else if len <= 2048 {
        12
    } else if len <= 16384 {
        32
    } else {
        MAX_SPLITS as i32
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MuseDims {
    pub layers: usize,
    pub d: usize,
    pub ff: usize,
    pub heads: usize,
    pub kv: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>,
    pub eps: f32,
    pub rope_base: f32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub max_pos: usize,
}

impl MuseDims {
    pub(crate) fn read(m: &Model, max_pos: usize) -> Result<Self> {
        let u = |k: &str| -> Result<usize> {
            Ok(usize::try_from(
                m.meta_u64(k).ok_or_else(|| format!("missing muse-glimmer.{k}"))?,
            )?)
        };
        let f = |k: &str| -> Result<f32> {
            m.meta_f32(k).ok_or_else(|| format!("missing muse-glimmer.{k}").into())
        };
        let layers = u("block_count")?;
        let d = u("embedding_length")?;
        let ff = u("feed_forward_length")?;
        let heads = u("attention.head_count")?;
        let kv = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length")?;
        let swa_window = u("attention.sliding_window")?;
        let vocab = m.vocab_size();
        if head_dim != 128 || d % 256 != 0 || ff % 256 != 0 || (heads * head_dim) % 256 != 0 {
            return Err("unsupported Muse Glimmer dimensions".into());
        }
        if heads % kv != 0 || swa_window == 0 || max_pos == 0 {
            return Err("invalid Muse Glimmer head/window geometry".into());
        }
        let pattern_key = format!("{}.attention.sliding_window_pattern", m.architecture());
        let swa_pattern: Vec<bool> = if let Some(arr) = m.meta.get(&pattern_key).and_then(|v| v.as_array()) {
            arr.iter()
                .map(|v| v.as_bool().ok_or_else(|| "invalid swa pattern entry".into()))
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..layers).map(|i| i % 4 != 3).collect()
        };
        if swa_pattern.len() != layers {
            return Err("sliding_window_pattern length mismatch".into());
        }
        let eps = f("attention.layer_norm_rms_epsilon")?;
        let rope_base = m.meta_f32("rope.freq_base_swa").or_else(|| m.meta_f32("rope.freq_base")).unwrap_or(500_000.0);
        let logit_scale = f("logit_scale")?;
        let softcap = m.meta_f32("final_logit_softcapping").unwrap_or(0.0);
        Ok(Self {
            layers,
            d,
            ff,
            heads,
            kv,
            head_dim,
            vocab,
            swa_window,
            swa_pattern,
            eps,
            rope_base,
            logit_scale,
            softcap,
            max_pos,
        })
    }
}

struct Layer {
    is_swa: bool,
    attn_norm: Ptr,
    attn_post_norm: Ptr,
    attn_q: Ptr,
    attn_k: Ptr,
    attn_v: Ptr,
    attn_gate: Ptr,
    attn_out: Ptr,
    attn_q_norm: Ptr,
    attn_k_norm: Ptr,
    ffn_norm: Ptr,
    ffn_post_norm: Ptr,
    ffn_gate: Ptr,
    ffn_up: Ptr,
    ffn_down: Ptr,
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
}

pub(super) struct Scratch {
    pub(super) tokens_dev: DeviceBuffer,
    decode_params: DeviceBuffer,
    tree_depth: DeviceBuffer,
    tree_mask: DeviceBuffer,
    path_nodes: DeviceBuffer,
    residual: DeviceBuffer,
    branch: DeviceBuffer,
    packed: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    gate: DeviceBuffer,
    attn_out: DeviceBuffer,
    ffn_gate: DeviceBuffer,
    pub(super) ffn_up: DeviceBuffer,
    pub(super) x_f16: Option<DeviceBuffer>,
    pub(super) w_f16: Option<DeviceBuffer>,
    logits: DeviceBuffer,
    part_m: DeviceBuffer,
    part_l: DeviceBuffer,
    part_o: DeviceBuffer,
    blk_val: DeviceBuffer,
    blk_id: DeviceBuffer,
    out_id: DeviceBuffer,
}

macro_rules! launch {
    ($hip:expr, $funcs:expr, $name:expr, $grid:expr, $block:expr; $($arg:expr),* $(,)?) => {{
        let func = *$funcs.get($name).ok_or_else(|| format!("missing kernel {}", $name))?;
        let mut args: [*mut c_void; _] = [$(&mut { $arg } as *mut _ as *mut c_void),*];
        unsafe { $hip.launch(func, $grid, ($block, 1, 1), 0, $hip.stream, &mut args)?; }
    }};
}

struct MusePinnedIo {
    api: std::rc::Rc<crate::qwen35::hip_ctx::HipApi>,
    decode_params: crate::qwen35::hip_ctx::PinnedBox<[i32; 2]>,
    tokens: crate::qwen35::hip_ctx::PinnedBox<[u32; dflash::DRAFT_BLOCK_MAX]>,
    out_id: crate::qwen35::hip_ctx::PinnedBox<[i32; dflash::DRAFT_BLOCK_MAX]>,
    h2d_done: *mut c_void,
    h2d_pending: bool,
}

impl MusePinnedIo {
    fn new(hip: &QwenHip) -> Result<Self> {
        let mut h2d_done = std::ptr::null_mut();
        // HIP_EVENT_DISABLE_TIMING = 2
        let rc = unsafe { (hip.api.event_create)(&mut h2d_done, 2) };
        if rc != 0 {
            return Err(format!("MusePinnedIo hipEventCreateWithFlags returned HIP error {rc}").into());
        }
        Ok(Self {
            api: hip.api.clone(),
            decode_params: hip.pinned([0i32; 2])?,
            tokens: hip.pinned([0u32; dflash::DRAFT_BLOCK_MAX])?,
            out_id: hip.pinned([0i32; dflash::DRAFT_BLOCK_MAX])?,
            h2d_done,
            h2d_pending: false,
        })
    }

    /// Wait until any prior async H2D copy reading `decode_params`/`tokens` has finished
    /// before the CPU overwrites the pinned source memory.
    fn wait_h2d_ready(&mut self) -> Result<()> {
        if self.h2d_pending {
            let rc = unsafe { (self.api.event_sync)(self.h2d_done) };
            self.h2d_pending = false;
            if rc != 0 {
                return Err(format!("MusePinnedIo hipEventSynchronize returned HIP error {rc}").into());
            }
        }
        Ok(())
    }

    fn mark_h2d_in_flight(&mut self, stream: *mut c_void) -> Result<()> {
        let rc = unsafe { (self.api.event_record)(self.h2d_done, stream) };
        if rc != 0 {
            let _ = unsafe { (self.api.stream_sync)(stream) };
            return Err(format!("MusePinnedIo hipEventRecord returned HIP error {rc}").into());
        }
        self.h2d_pending = true;
        Ok(())
    }
}

impl Drop for MusePinnedIo {
    fn drop(&mut self) {
        if self.h2d_pending && !self.h2d_done.is_null() {
            unsafe {
                let _ = (self.api.event_sync)(self.h2d_done);
            }
            self.h2d_pending = false;
        }
        if !self.h2d_done.is_null() {
            unsafe {
                let _ = (self.api.event_destroy)(self.h2d_done);
            }
            self.h2d_done = std::ptr::null_mut();
        }
    }
}

pub(crate) struct MuseEngine {
    pub dims: MuseDims,
    pub(super) hip: QwenHip,
    _module: LoadedModule,
    _wmma_module: Option<LoadedModule>,
    _gemm_module: Option<LoadedModule>,
    pub(super) funcs: BTreeMap<&'static str, Ptr>,
    _weights: DeviceBuffer,
    pub(super) tok_embd: Ptr,
    output_norm: Ptr,
    pub(super) output: Ptr,
    layers: Vec<Layer>,
    pub(super) scratch: Scratch,
    swa_slots: usize,
    prefill_chunk: usize,
    decode_fast: bool,
    decode_graph_enabled: bool,
    decode_graphs: RefCell<BTreeMap<(i32, i32, bool), CapturedGraph>>,
    verify_graph_enabled: bool,
    verify_graphs: RefCell<BTreeMap<(usize, i32, i32), CapturedGraph>>,
    pinned_params_enabled: bool,
    pinned_io: RefCell<MusePinnedIo>,
    prefill_batch: bool,
    pub(super) wmma_prefill: bool,
    pub(super) wmma_verify: bool,
    pub(super) i8_wmma: bool,
    pub(super) repack_q4k: bool,
    pub(crate) draft: Option<dflash::MuseDraft>,
    pub(crate) vision: Option<crate::vision::muse_glimmer::MuseGlimmerVision>,
    _vision_module: Option<LoadedModule>,
}

impl MuseEngine {
    #[allow(dead_code)]
    pub(crate) fn load(runtime: &Path, model_path: &Path, max_pos: usize) -> Result<Self> {
        Self::load_with_draft(runtime, model_path, None, max_pos)
    }

    pub(crate) fn load_with_draft(
        runtime: &Path,
        model_path: &Path,
        draft_path: Option<&Path>,
        max_pos: usize,
    ) -> Result<Self> {
        let m = Model::open_architecture(model_path, "muse-glimmer")?;
        let dims = MuseDims::read(&m, max_pos)?;
        let hip = QwenHip::new(runtime, true)?;
        let (caps, _lib) = crate::hip_core::probe_device(runtime)?;
        if caps.wave_size != 32 || !caps.has_dp4a {
            return Err("Muse Glimmer requires RDNA3/4 Wave32 and dp4a".into());
        }

        let (file, base_off, region) = m.tensor_region_source()?;
        let weights = hip.upload_file_region(file, base_off, region.len())?;

        let ptr_of = |name: &str, expect_fmt: u32, expect_dims: &[usize]| -> Result<Ptr> {
            let t = m.info(name)?;
            if t.format != expect_fmt || t.dims != expect_dims {
                return Err(format!(
                    "unexpected tensor {name}: fmt={} dims={:?} (expected fmt={expect_fmt} dims={expect_dims:?})",
                    t.format, t.dims
                )
                .into());
            }
            let rel = usize::try_from(t.offset - base_off)?;
            if expect_fmt == 12 && rel % 16 != 0 {
                return Err(format!("Q4_K tensor {name} not 16-byte aligned (offset {rel})").into());
            }
            Ok(weights.offset(rel))
        };

        let d = dims.d;
        let q_dim = dims.heads * dims.head_dim;
        let kv_dim = dims.kv * dims.head_dim;
        let tok_embd = ptr_of("token_embd.weight", 12, &[d, dims.vocab])?;
        let output_norm = ptr_of("output_norm.weight", 0, &[d])?;
        let output = ptr_of("output.weight", 12, &[d, dims.vocab])?;

        let is_gfx1100 = caps.gcn_arch_name.starts_with("gfx1100");
        let wmma_prefill_env = is_gfx1100 && matches!(std::env::var("MUSE_WMMA").as_deref(), Ok("1") | Ok("all") | Ok("prefill"));
        let vram_lim_gib: usize = std::env::var("OMEGA_VRAM_LIMIT_GIB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(24);
        let prefill_chunk = if wmma_prefill_env || (is_gfx1100 && vram_lim_gib >= 20) {
            512usize
        } else {
            PREFILL_CHUNK
        };
        let swa_slots = dims.swa_window + prefill_chunk;
        let mut layers = Vec::with_capacity(dims.layers);
        for i in 0..dims.layers {
            let is_swa = dims.swa_pattern[i];
            let slots = if is_swa { swa_slots } else { dims.max_pos };
            let kv_bytes = slots * kv_dim * 2; // FP16
            let k_cache = hip.alloc(kv_bytes)?;
            let v_cache = hip.alloc(kv_bytes)?;
            layers.push(Layer {
                is_swa,
                attn_norm: ptr_of(&format!("blk.{i}.attn_norm.weight"), 0, &[d])?,
                attn_post_norm: ptr_of(&format!("blk.{i}.post_attention_norm.weight"), 0, &[d])?,
                attn_q: ptr_of(&format!("blk.{i}.attn_q.weight"), 12, &[d, q_dim])?,
                attn_k: ptr_of(&format!("blk.{i}.attn_k.weight"), 12, &[d, kv_dim])?,
                attn_v: ptr_of(&format!("blk.{i}.attn_v.weight"), 12, &[d, kv_dim])?,
                attn_gate: ptr_of(&format!("blk.{i}.attn_gate.weight"), 12, &[d, q_dim])?,
                attn_out: ptr_of(&format!("blk.{i}.attn_output.weight"), 12, &[q_dim, d])?,
                attn_q_norm: ptr_of(&format!("blk.{i}.attn_q_norm.weight"), 0, &[dims.head_dim])?,
                attn_k_norm: ptr_of(&format!("blk.{i}.attn_k_norm.weight"), 0, &[dims.head_dim])?,
                ffn_norm: ptr_of(&format!("blk.{i}.ffn_norm.weight"), 0, &[d])?,
                ffn_post_norm: ptr_of(&format!("blk.{i}.post_ffw_norm.weight"), 0, &[d])?,
                ffn_gate: ptr_of(&format!("blk.{i}.ffn_gate.weight"), 12, &[d, dims.ff])?,
                ffn_up: ptr_of(&format!("blk.{i}.ffn_up.weight"), 12, &[d, dims.ff])?,
                ffn_down: ptr_of(&format!("blk.{i}.ffn_down.weight"), 12, &[dims.ff, d])?,
                k_cache,
                v_cache,
            });
        }

        let image = crate::hip_core::hip_images!("muse-glimmer");
        let module = LoadedModule::from_image(&hip.api, image)?;
        let mut funcs = BTreeMap::new();
        for name in [
            "mg_embed_q4k_norm",
            "mg_rms_norm_pack",
            "mg_pack_q8",
            "mg_swiglu_pack",
            "mg_q4k_gemv",
            "mg_qkvg_q4k",
            "mg_ffn_gu_swiglu_q4k",
            "mg_qk_norm_rope_kv",
            "mg_gqa_attn_gated",
            "mg_gqa_split_kv",
            "mg_gqa_split_combine_gated",
            "mg_post_norm_add",
            "mg_logit_scale_softcap",
            "mg_argmax_pass1",
            "mg_argmax_pass2",
            "mg_embed_q4k_norm_batch",
            "mg_rms_norm_pack_batch",
            "mg_pack_q8_batch",
            "mg_rms_norm_pack_batch_t16",
            "mg_pack_q8_batch_t16",
            "mg_q4k_gemm_bm8",
            "mg_qkvg_q4k_bm8",
            "mg_ffn_gu_swiglu_q4k_bm8",
            "mg_qk_norm_rope_kv_batch",
            "mg_gqa_prefill_gated",
            "mg_gqa_batch_q4_split4",
            "mg_gqa_batch_g4_split2",
            "mg_gqa_batch_g4_q8",
            "mg_gqa_m16_split_kv",
            "mg_gqa_m16_split_combine",
            "mg_draft_attention_fast",
            "mg_post_norm_add_rms_pack",
            "mg_q4k_gemv_2row",
            "mg_qkvg_q4k_2row",
            "mg_ffn_gu_swiglu_q4k_2row",
            "mg_post_norm_add_batch",
            "mg_tap_feature",
            "mg_embed_q4k_raw_batch",
            "mg_bf16_gemm_bm16",
            "mg_dflash_lattice_bf16",
            "mg_q4k_gemm_bm16",
            "mg_qkvg_q4k_bm16",
            "mg_ffn_gu_swiglu_q4k_bm16",
            "mg_argmax_batch_pass1",
            "mg_argmax_batch_pass2",
            "mg_embed_q4k_norm_dev",
            "mg_qk_norm_rope_kv_dev",
            "mg_gqa_split_kv_dev",
            "mg_ffn_gu_swiglu_pack_q4k",
            "mg_qk_norm_rope_kv_tree",
            "mg_gqa_m16_tree_split_kv",
            "mg_compact_kv_slots",
            "mg_compact_features",
            "mg_repack_q4k_16row",
            "mg_q4k_gemv_rp",
            "mg_qkvg_q4k_rp",
            "mg_ffn_gu_swiglu_q4k_rp",
            "mg_qk_norm_rope_kv_batch_dev",
            "mg_gqa_batch_q4_split4_dev",
            "mg_gqa_m16_split_kv_dev",
            "mg_prepare_verify_tokens",
            "mg_post_norm_add_rms_pack_batch_t16",
        ] {
            funcs.insert(name, module.func(&CString::new(name)?)?);
        }

        let (wmma_prefill, wmma_verify) = if !is_gfx1100 {
            (false, false)
        } else {
            match std::env::var("MUSE_WMMA").as_deref() {
                Ok("1") | Ok("prefill") => (true, false),
                Ok("all") => (true, true),
                Ok("verify") => (false, true),
                _ => (false, false),
            }
        };
        let i8_wmma = is_gfx1100 && std::env::var("MUSE_I8_WMMA").as_deref() != Ok("0");
        let wmma_module = if wmma_prefill || wmma_verify || i8_wmma {
            let wm = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("muse-glimmer-wmma"))?;
            for name in [
                "mg_rms_norm_f16_batch",
                "mg_f32_to_f16_batch",
                "mg_swiglu_f16_batch",
                "mg_q4k_wmma_m16",
                "mg_q4k_wmma_m64",
                "mg_q4k_i8_exact_m16",
                "mg_q4k_i8_exact_m32",
                "mg_qkvg_i8_exact_m16",
                "mg_qkvg_i8_exact_m32",
                "mg_ffn_gu_swiglu_i8_exact_m16",
                "mg_ffn_gu_swiglu_i8_exact_m32",
                "mg_q4k_i8_tiled_m64",
                "mg_gqa_flash_wmma",
                "mg_q4k_i8_exact_m16_rp",
                "mg_q4k_i8_exact_m32_rp",
                "mg_q4k_i8_exact_m64_rp",
                "mg_qkvg_i8_exact_m16_rp",
                "mg_qkvg_i8_exact_m32_rp",
                "mg_qkvg_i8_exact_m64_rp",
                "mg_ffn_gu_swiglu_i8_exact_m16_rp",
                "mg_ffn_gu_swiglu_i8_exact_m32_rp",
                "mg_ffn_gu_swiglu_i8_exact_m64_rp",
                "mg_qkv_i8_exact_m16_rp",
                "mg_q4k_i8_exact_m32n32_rp",
                "mg_qkvg_i8_exact_m32n32_rp",
                "mg_ffn_gu_swiglu_i8_exact_m32_fused_rp",
                "mg_dequant_q4k_rp_f16",
            ] {
                funcs.insert(name, wm.func(&CString::new(name)?)?);
            }
            Some(wm)
        } else {
            None
        };

        let wmma_active = wmma_prefill || wmma_verify;
        let gemm_module = if wmma_active {
            let gm = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("rdna3-fp16-gemm"))?;
            for name in ["dequant_12", "gemm_128x128", "gemm_64x128", "gemm_64x64"] {
                funcs.insert(name, gm.func(&CString::new(name)?)?);
            }
            Some(gm)
        } else {
            None
        };

        let dflash_enabled = std::env::var("MUSE_DFLASH").as_deref() != Ok("0");
        let draft = match (draft_path, dflash_enabled) {
            (Some(dp), true) => Some(dflash::MuseDraft::load(&hip, &m, dp, prefill_chunk)?),
            _ => None,
        };
        let logit_rows = if draft.is_some() { dflash::DRAFT_BLOCK_MAX } else { 1 };

        let max_q8_blocks = dims.ff.max(d).max(q_dim) / 32;
        let max_f16_dim = dims.ff.max(d).max(q_dim);
        let stripe_rows = 4096usize;
        let part_slots = (dims.heads * MAX_SPLITS).max(logit_rows * dims.heads * 16);
        let scratch = Scratch {
            tokens_dev: hip.alloc(prefill_chunk * 4)?,
            decode_params: hip.alloc(8)?,
            tree_depth: hip.alloc(dflash::DRAFT_BLOCK_MAX * 4)?,
            tree_mask: hip.alloc(dflash::DRAFT_BLOCK_MAX * 4)?,
            path_nodes: hip.alloc(dflash::DRAFT_BLOCK_MAX * 4)?,
            residual: hip.alloc(prefill_chunk * d * 4)?,
            branch: hip.alloc(prefill_chunk * d * 4)?,
            packed: hip.alloc(prefill_chunk * max_q8_blocks * Q8_BLOCK_BYTES)?,
            q: hip.alloc(prefill_chunk * q_dim * 4)?,
            k: hip.alloc(prefill_chunk * kv_dim * 4)?,
            v: hip.alloc(prefill_chunk * kv_dim * 4)?,
            gate: hip.alloc(prefill_chunk * q_dim * 4)?,
            attn_out: hip.alloc(prefill_chunk * q_dim * 4)?,
            ffn_gate: hip.alloc(prefill_chunk * dims.ff * 4)?,
            ffn_up: hip.alloc((if wmma_active { prefill_chunk } else { 1 }) * dims.ff * 4)?,
            x_f16: if wmma_active { Some(hip.alloc(prefill_chunk * max_f16_dim * 2)?) } else { None },
            w_f16: if wmma_active { Some(hip.alloc(stripe_rows * max_f16_dim * 2)?) } else { None },
            logits: hip.alloc(logit_rows * dims.vocab * 4)?,
            part_m: hip.alloc(part_slots * 4)?,
            part_l: hip.alloc(part_slots * 4)?,
            part_o: hip.alloc(part_slots * dims.head_dim * 4)?,
            blk_val: hip.alloc(logit_rows * 128 * 4)?,
            blk_id: hip.alloc(logit_rows * 128 * 4)?,
            out_id: hip.alloc(logit_rows * 4)?,
        };

        let decode_fast = match std::env::var("MUSE_DECODE_FAST").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => is_gfx1100,
        };
        let repack_q4k = is_gfx1100
            && !wmma_verify
            && i8_wmma
            && decode_fast
            && dims.vocab % 16 == 0
            && std::env::var("MUSE_REPACK").as_deref() != Ok("0");
        if repack_q4k {
            // In-place 16-row coalesced repack using a single 36 MiB temporary buffer (freed immediately).
            let chunk_rows = 16_384usize;
            let max_chunk_bytes = (chunk_rows * (d / 256) * 144)
                .max(dims.ff * (d / 256) * 144)
                .max(d * (dims.ff / 256) * 144);
            let tmp = hip.alloc(max_chunk_bytes)?;
            let f_rp = funcs["mg_repack_q4k_16row"];
            let repack_matrix = |w_ptr: Ptr, k: usize, n: usize| -> Result<()> {
                let nb_super = k / 256;
                let row_bytes = nb_super * 144;
                let mut off_rows = 0usize;
                while off_rows < n {
                    let cur_rows = (n - off_rows).min(chunk_rows);
                    let cur_bytes = cur_rows * row_bytes;
                    let src_ptr = unsafe { w_ptr.cast::<u8>().add(off_rows * row_bytes).cast::<c_void>() };
                    let mut args: [*mut c_void; 3] = [
                        &mut { src_ptr } as *mut _ as *mut c_void,
                        &mut { tmp.ptr() } as *mut _ as *mut c_void,
                        &mut { nb_super as i32 } as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        hip.launch(f_rp, ((cur_rows / 16) as u32, nb_super as u32, 1), (256, 1, 1), 0, hip.stream, &mut args)?;
                        let code = (hip.api.memcpy_async)(src_ptr, tmp.ptr(), cur_bytes, 3, hip.stream);
                        if code != 0 {
                            return Err(format!("hipMemcpyAsync D2D repack failed: {code}").into());
                        }
                    }
                    off_rows += cur_rows;
                }
                Ok(())
            };
            for layer in &layers {
                repack_matrix(layer.attn_q, d, q_dim)?;
                repack_matrix(layer.attn_k, d, kv_dim)?;
                repack_matrix(layer.attn_v, d, kv_dim)?;
                repack_matrix(layer.attn_gate, d, q_dim)?;
                repack_matrix(layer.attn_out, q_dim, d)?;
                repack_matrix(layer.ffn_gate, d, dims.ff)?;
                repack_matrix(layer.ffn_up, d, dims.ff)?;
                repack_matrix(layer.ffn_down, dims.ff, d)?;
            }
            repack_matrix(output, d, dims.vocab)?;
            if let Some(df) = &draft {
                let df_q = df.heads * df.head_dim;
                let df_kv = df.kv * df.head_dim;
                for dl in &df.layers {
                    repack_matrix(dl.attn_q, df.width, df_q)?;
                    repack_matrix(dl.attn_k, df.width, df_kv)?;
                    repack_matrix(dl.attn_v, df.width, df_kv)?;
                    repack_matrix(dl.attn_out, df_q, df.width)?;
                    repack_matrix(dl.ffn_gate, df.width, df.ff)?;
                    repack_matrix(dl.ffn_up, df.width, df.ff)?;
                    repack_matrix(dl.ffn_down, df.ff, df.width)?;
                }
            }
            hip.sync()?;
            drop(tmp);
        }
        let decode_graph_enabled = decode_fast
            && matches!(std::env::var("MUSE_DECODE_GRAPH").as_deref(), Ok("1"));
        let verify_graph_enabled = is_gfx1100
            && i8_wmma
            && !wmma_verify
            && match std::env::var("MUSE_VERIFY_GRAPH").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => true,
            };
        let prefill_batch = match std::env::var("MUSE_PREFILL_BATCH").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => true,
        };

        let pinned_params_enabled = std::env::var("MUSE_PINNED_PARAMS").as_deref() != Ok("0");
        let pinned_io = MusePinnedIo::new(&hip)?;

        hip.sync()?;
        Ok(Self {
            dims,
            hip,
            _module: module,
            _wmma_module: wmma_module,
            _gemm_module: gemm_module,
            funcs,
            _weights: weights,
            tok_embd,
            output_norm,
            output,
            layers,
            scratch,
            swa_slots,
            prefill_chunk,
            decode_fast,
            decode_graph_enabled,
            decode_graphs: RefCell::new(BTreeMap::new()),
            verify_graph_enabled,
            verify_graphs: RefCell::new(BTreeMap::new()),
            pinned_params_enabled,
            pinned_io: RefCell::new(pinned_io),
            prefill_batch,
            wmma_prefill,
            wmma_verify,
            i8_wmma,
            repack_q4k,
            draft,
            vision: None,
            _vision_module: None,
        })
    }

    pub(crate) fn load_vision(&mut self, path: &Path) -> Result<()> {
        let vis = crate::vision::muse_glimmer::MuseGlimmerVision::load(path, self.dims.d)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let vm = self.hip.load_vision_module()?;
        let f_rms = vm.func(c"vit_rmsnorm_unweighted_f32")?;
        self.funcs.insert("vit_rmsnorm_unweighted_f32", f_rms);
        self._vision_module = Some(vm);
        self.vision = Some(vis);
        Ok(())
    }

    pub(crate) fn encode_image(
        &self,
        img: &crate::vision::image::RgbImage,
    ) -> Result<crate::vision::qwen3vl::EncodedImage> {
        let vis = self.vision.as_ref().ok_or("Muse Glimmer vision mmproj not loaded")?;
        vis.encode_on_hip(&self.hip, img)
            .map_err(|e| std::io::Error::other(e.to_string()).into())
    }

    fn record_forward_token_dev(
        &self,
        swa_splits: i32,
        global_splits: i32,
        compute_logits: bool,
    ) -> Result<()> {
        let d = self.dims.d as i32;
        let ff = self.dims.ff as i32;
        let q_dim = (self.dims.heads * self.dims.head_dim) as i32;
        let kv_dim = (self.dims.kv * self.dims.head_dim) as i32;
        let n_head = self.dims.heads as i32;
        let n_kv = self.dims.kv as i32;
        let kq_scale = 1.0f32 / (self.dims.head_dim as f32).sqrt();
        let s = &self.scratch;
        let n_layers = self.layers.len();
        let total_qkvg = (2 * q_dim + 2 * kv_dim) as u32;

        launch!(self.hip, self.funcs, "mg_embed_q4k_norm_dev", (1, 1, 1), 256;
            self.tok_embd, s.residual.ptr(), s.decode_params.ptr(), d, self.dims.eps);
        if n_layers > 0 {
            launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                s.residual.ptr(), self.layers[0].attn_norm, s.packed.ptr(), d, self.dims.eps);
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(df) = &self.draft {
                df.tap(self, layer_idx, s.residual.ptr(), 1)?;
            }
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_qkvg_q4k_rp", (total_qkvg / 16, 1, 1), 256;
                    layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                    s.packed.ptr(), s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                    d, q_dim, kv_dim);
            } else {
                launch!(self.hip, self.funcs, "mg_qkvg_q4k", ((total_qkvg + 3) / 4, 1, 1), 128;
                    layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                    s.packed.ptr(), s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                    d, q_dim, kv_dim);
            }

            let swa_win = if layer.is_swa { self.dims.swa_window as i32 } else { 0 };
            let swa_slots = if layer.is_swa { self.swa_slots as i32 } else { 0 };
            let apply_rope = if layer.is_swa { 1i32 } else { 0i32 };
            launch!(self.hip, self.funcs, "mg_qk_norm_rope_kv_dev", ((n_head + n_kv) as u32, 1, 1), 128;
                s.q.ptr(), s.k.ptr(), s.v.ptr(), layer.attn_q_norm, layer.attn_k_norm,
                layer.k_cache.ptr(), layer.v_cache.ptr(),
                n_head, n_kv, s.decode_params.ptr(), swa_slots, apply_rope, self.dims.eps, self.dims.rope_base);

            let n_splits = if layer.is_swa { swa_splits } else { global_splits };
            launch!(self.hip, self.funcs, "mg_gqa_split_kv_dev", (n_splits as u32, (n_head as u32) / 4, 1), 128;
                s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale);
            if n_splits > 1 {
                launch!(self.hip, self.funcs, "mg_gqa_split_combine_gated", (n_head as u32, 1, 1), 128;
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_splits);
            }

            launch!(self.hip, self.funcs, "mg_pack_q8", ((q_dim as u32) / 256, 1, 1), 256;
                s.attn_out.ptr(), s.packed.ptr(), q_dim);
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_q4k_gemv_rp", ((d as u32) / 16, 1, 1), 256;
                    layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d);
            } else {
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((d as u32) + 3) / 4, 1, 1), 128;
                    layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d);
            }
            launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack", (1, 1, 1), 256;
                s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), d, self.dims.eps);
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_q4k_rp", ((ff as u32) / 16, 1, 1), 256;
                    layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff);
            } else {
                launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_q4k", (((ff as u32) + 3) / 4, 1, 1), 128;
                    layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff);
            }
            launch!(self.hip, self.funcs, "mg_pack_q8", ((ff as u32) / 256, 1, 1), 256;
                s.ffn_gate.ptr(), s.packed.ptr(), ff);
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_q4k_gemv_rp", ((d as u32) / 16, 1, 1), 256;
                    layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d);
            } else {
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((d as u32) + 3) / 4, 1, 1), 128;
                    layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d);
            }
            if layer_idx + 1 < n_layers {
                launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack", (1, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), self.layers[layer_idx + 1].attn_norm, s.packed.ptr(), d, self.dims.eps);
            } else if compute_logits {
                launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack", (1, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), self.output_norm, s.packed.ptr(), d, self.dims.eps);
            } else {
                launch!(self.hip, self.funcs, "mg_post_norm_add", (1, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), d);
            }
        }

        if compute_logits {
            let vocab = self.dims.vocab as i32;
            if n_layers == 0 {
                launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                    s.residual.ptr(), self.output_norm, s.packed.ptr(), d, self.dims.eps);
            }
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_q4k_gemv_rp", ((vocab as u32) / 16, 1, 1), 256;
                    self.output, s.packed.ptr(), s.logits.ptr(), d, vocab);
            } else {
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((vocab as u32) + 3) / 4, 1, 1), 128;
                    self.output, s.packed.ptr(), s.logits.ptr(), d, vocab);
            }
            launch!(self.hip, self.funcs, "mg_logit_scale_softcap", (((vocab as u32) + 255) / 256, 1, 1), 256;
                s.logits.ptr(), vocab, self.dims.logit_scale, self.dims.softcap);
        }
        Ok(())
    }

    pub(crate) fn forward_token(&self, token: u32, pos: usize, compute_logits: bool) -> Result<()> {
        if pos >= self.dims.max_pos || token as usize >= self.dims.vocab {
            return Err(format!("token {token} or pos {pos} out of range").into());
        }
        if self.decode_graph_enabled {
            let swa_splits = choose_splits((pos + 1).min(self.dims.swa_window));
            let global_splits = choose_splits(pos + 1);
            let key = (swa_splits, global_splits, compute_logits);
            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                pio.decode_params.set([token as i32, pos as i32]);
                self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    8,
                )?;
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let mut params = [0u8; 8];
                params[0..4].copy_from_slice(&(token as i32).to_le_bytes());
                params[4..8].copy_from_slice(&(pos as i32).to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }
            let mut graphs = self.decode_graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                    self.record_forward_token_dev(swa_splits, global_splits, compute_logits)
                })?;
                graphs.insert(key, g);
            }
            return graphs[&key].launch(self.hip.stream);
        }
        let d = self.dims.d as i32;
        let s = &self.scratch;

        // Embedding + unweighted RMSNorm
        launch!(self.hip, self.funcs, "mg_embed_q4k_norm", (1, 1, 1), 256;
            self.tok_embd, s.residual.ptr(), token as i32, d, self.dims.eps);
        self.forward_token_body(pos, compute_logits)
    }

    pub(crate) fn forward_token_embed(&self, emb_f32: &[f32], pos: usize, compute_logits: bool) -> Result<()> {
        if pos >= self.dims.max_pos || emb_f32.len() != self.dims.d {
            return Err(format!("visual embed dim {} or pos {pos} out of range", emb_f32.len()).into());
        }
        let d = self.dims.d as i32;
        let bytes = unsafe { std::slice::from_raw_parts(emb_f32.as_ptr().cast::<u8>(), std::mem::size_of_val(emb_f32)) };
        self.hip.copy_h2d_sync(self.scratch.residual.ptr(), bytes)?;
        // Muse Glimmer spec (muse-glimmer.cpp:70): unweighted RMSNorm applies to both text and image embeddings.
        launch!(self.hip, self.funcs, "vit_rmsnorm_unweighted_f32", (1, 1, 1), 256;
            self.scratch.residual.ptr(), d, self.dims.eps);
        self.forward_token_body(pos, compute_logits)
    }

    pub(crate) fn prefill_multimodal(
        &self,
        tokens: &[u32],
        pos0: usize,
        embeds: &std::collections::HashMap<usize, Vec<f32>>,
    ) -> Result<()> {
        let total_end = pos0 + tokens.len();
        let mut rel = 0usize;
        while rel < tokens.len() {
            let rel_end = (rel + self.prefill_chunk).min(tokens.len());
            let off = pos0 + rel;
            let end = pos0 + rel_end;
            let chunk = &tokens[rel..rel_end];
            let is_last = rel_end == tokens.len();
            if chunk.len() == 1 || !self.prefill_batch {
                for (i, &tok) in chunk.iter().enumerate() {
                    let pos = off + i;
                    let last = is_last && i + 1 == chunk.len();
                    if let Some(vec) = embeds.get(&pos) {
                        self.forward_token_embed(vec, pos, last)?;
                    } else {
                        self.forward_token(tok, pos, last)?;
                    }
                }
            } else {
                self.forward_chunk_core(Some(chunk), chunk.len(), off, is_last, false, false, None, Some(embeds))?;
            }
            if let Some(df) = &self.draft {
                if end > total_end.saturating_sub(df.window) {
                    df.inject(self, off, end - off)?;
                }
            }
            rel = rel_end;
        }
        Ok(())
    }

    fn forward_token_body(&self, pos: usize, compute_logits: bool) -> Result<()> {
        let d = self.dims.d as i32;
        let ff = self.dims.ff as i32;
        let q_dim = (self.dims.heads * self.dims.head_dim) as i32;
        let kv_dim = (self.dims.kv * self.dims.head_dim) as i32;
        let n_head = self.dims.heads as i32;
        let n_kv = self.dims.kv as i32;
        let kq_scale = 1.0f32 / (self.dims.head_dim as f32).sqrt();
        let s = &self.scratch;

        let n_layers = self.layers.len();
        if self.decode_fast && n_layers > 0 {
            launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                s.residual.ptr(), self.layers[0].attn_norm, s.packed.ptr(), d, self.dims.eps);
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(df) = &self.draft {
                df.tap(self, layer_idx, s.residual.ptr(), 1)?;
            }
            // Pre-attention RMSNorm + Q8 pack (already fused by previous layer when decode_fast)
            if !self.decode_fast {
                launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                    s.residual.ptr(), layer.attn_norm, s.packed.ptr(), d, self.dims.eps);
            }

            // Q, K, V, Gate projections (all share s.packed)
            if self.decode_fast {
                let total_qkvg = (2 * q_dim + 2 * kv_dim) as u32;
                if self.repack_q4k {
                    launch!(self.hip, self.funcs, "mg_qkvg_q4k_rp", (total_qkvg / 16, 1, 1), 256;
                        layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                        s.packed.ptr(), s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                        d, q_dim, kv_dim);
                } else {
                    launch!(self.hip, self.funcs, "mg_qkvg_q4k", ((total_qkvg + 3) / 4, 1, 1), 128;
                        layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                        s.packed.ptr(), s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                        d, q_dim, kv_dim);
                }
            } else {
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((q_dim as u32) + 3) / 4, 1, 1), 128;
                    layer.attn_q, s.packed.ptr(), s.q.ptr(), d, q_dim);
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((kv_dim as u32) + 3) / 4, 1, 1), 128;
                    layer.attn_k, s.packed.ptr(), s.k.ptr(), d, kv_dim);
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((kv_dim as u32) + 3) / 4, 1, 1), 128;
                    layer.attn_v, s.packed.ptr(), s.v.ptr(), d, kv_dim);
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((q_dim as u32) + 3) / 4, 1, 1), 128;
                    layer.attn_gate, s.packed.ptr(), s.gate.ptr(), d, q_dim);
            }

            // QK-Norm + NORM RoPE (SWA only) + FP16 KV store
            let swa_win = if layer.is_swa { self.dims.swa_window as i32 } else { 0 };
            let swa_slots = if layer.is_swa { self.swa_slots as i32 } else { 0 };
            let kv_slot = if layer.is_swa { (pos % self.swa_slots) as i32 } else { pos as i32 };
            let apply_rope = if layer.is_swa { 1i32 } else { 0i32 };
            launch!(self.hip, self.funcs, "mg_qk_norm_rope_kv", ((n_head + n_kv) as u32, 1, 1), 128;
                s.q.ptr(), s.k.ptr(), s.v.ptr(), layer.attn_q_norm, layer.attn_k_norm,
                layer.k_cache.ptr(), layer.v_cache.ptr(),
                n_head, n_kv, pos as i32, kv_slot, apply_rope, self.dims.eps, self.dims.rope_base);

            // GQA Attention + sigmoid output gate
            if self.decode_fast {
                let active_len = if layer.is_swa { (pos + 1).min(self.dims.swa_window) } else { pos + 1 };
                let n_splits = choose_splits(active_len);
                launch!(self.hip, self.funcs, "mg_gqa_split_kv", (n_splits as u32, (n_head as u32) / 4, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                    n_head, n_kv, pos as i32, swa_win, swa_slots, n_splits, kq_scale);
                if n_splits > 1 {
                    launch!(self.hip, self.funcs, "mg_gqa_split_combine_gated", (n_head as u32, 1, 1), 128;
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_splits);
                }
            } else {
                launch!(self.hip, self.funcs, "mg_gqa_attn_gated", (n_head as u32, 1, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_kv, pos as i32, swa_win, swa_slots, kq_scale);
            }

            // Pack attn_out -> O projection -> Post-Attn RMSNorm (1e-8) + residual add + Pre-FFN RMSNorm
            launch!(self.hip, self.funcs, "mg_pack_q8", ((q_dim as u32) / 256, 1, 1), 256;
                s.attn_out.ptr(), s.packed.ptr(), q_dim);
            if self.decode_fast {
                if self.repack_q4k {
                    launch!(self.hip, self.funcs, "mg_q4k_gemv_rp", ((d as u32) / 16, 1, 1), 256;
                        layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d);
                } else {
                    launch!(self.hip, self.funcs, "mg_q4k_gemv", (((d as u32) + 3) / 4, 1, 1), 128;
                        layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d);
                }
                launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack", (1, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), d, self.dims.eps);
                if self.repack_q4k {
                    launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_q4k_rp", ((ff as u32) / 16, 1, 1), 256;
                        layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff);
                } else {
                    launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_q4k", (((ff as u32) + 3) / 4, 1, 1), 128;
                        layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff);
                }
                launch!(self.hip, self.funcs, "mg_pack_q8", ((ff as u32) / 256, 1, 1), 256;
                    s.ffn_gate.ptr(), s.packed.ptr(), ff);
                if self.repack_q4k {
                    launch!(self.hip, self.funcs, "mg_q4k_gemv_rp", ((d as u32) / 16, 1, 1), 256;
                        layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d);
                } else {
                    launch!(self.hip, self.funcs, "mg_q4k_gemv", (((d as u32) + 3) / 4, 1, 1), 128;
                        layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d);
                }
                if layer_idx + 1 < n_layers {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack", (1, 1, 1), 256;
                        s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), self.layers[layer_idx + 1].attn_norm, s.packed.ptr(), d, self.dims.eps);
                } else if compute_logits {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack", (1, 1, 1), 256;
                        s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), self.output_norm, s.packed.ptr(), d, self.dims.eps);
                } else {
                    launch!(self.hip, self.funcs, "mg_post_norm_add", (1, 1, 1), 256;
                        s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), d);
                }
            } else {
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((d as u32) + 3) / 4, 1, 1), 128;
                    layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d);
                launch!(self.hip, self.funcs, "mg_post_norm_add", (1, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), d);
                launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                    s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), d, self.dims.eps);
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((ff as u32) + 3) / 4, 1, 1), 128;
                    layer.ffn_gate, s.packed.ptr(), s.ffn_gate.ptr(), d, ff);
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((ff as u32) + 3) / 4, 1, 1), 128;
                    layer.ffn_up, s.packed.ptr(), s.ffn_up.ptr(), d, ff);
                launch!(self.hip, self.funcs, "mg_swiglu_pack", ((ff as u32) / 256, 1, 1), 256;
                    s.ffn_gate.ptr(), s.ffn_up.ptr(), s.packed.ptr(), ff);
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((d as u32) + 3) / 4, 1, 1), 128;
                    layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d);
                launch!(self.hip, self.funcs, "mg_post_norm_add", (1, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), d);
            }
        }

        if compute_logits {
            let vocab = self.dims.vocab as i32;
            if self.decode_fast {
                if n_layers == 0 {
                    launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                        s.residual.ptr(), self.output_norm, s.packed.ptr(), d, self.dims.eps);
                }
                if self.repack_q4k {
                    launch!(self.hip, self.funcs, "mg_q4k_gemv_rp", ((vocab as u32) / 16, 1, 1), 256;
                        self.output, s.packed.ptr(), s.logits.ptr(), d, vocab);
                } else {
                    launch!(self.hip, self.funcs, "mg_q4k_gemv", (((vocab as u32) + 3) / 4, 1, 1), 128;
                        self.output, s.packed.ptr(), s.logits.ptr(), d, vocab);
                }
            } else {
                launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                    s.residual.ptr(), self.output_norm, s.packed.ptr(), d, self.dims.eps);
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((vocab as u32) + 3) / 4, 1, 1), 128;
                    self.output, s.packed.ptr(), s.logits.ptr(), d, vocab);
            }
            launch!(self.hip, self.funcs, "mg_logit_scale_softcap", (((vocab as u32) + 255) / 256, 1, 1), 256;
                s.logits.ptr(), vocab, self.dims.logit_scale, self.dims.softcap);
        }
        Ok(())
    }

    pub(super) fn launch_wmma_q4k(&self, w: Ptr, x_f16: Ptr, y: Ptr, k: i32, n: i32, m: i32) -> Result<()> {
        let n_grid = ((n as u32) + 63) / 64;
        if m <= 16 {
            launch!(self.hip, self.funcs, "mg_q4k_wmma_m16", (n_grid, 1, 1), 128;
                w, x_f16, y, k, n, m);
        } else {
            let m_grid = ((m as u32) + 63) / 64;
            launch!(self.hip, self.funcs, "mg_q4k_wmma_m64", (n_grid, m_grid, 1), 128;
                w, x_f16, y, k, n, m);
        }
        Ok(())
    }

    fn launch_rdna3_gemm_q4k(&self, w: Ptr, x_f16: Ptr, y: Ptr, k: i32, n: i32, m: i32) -> Result<()> {
        let b_f16 = self.scratch.w_f16.as_ref().ok_or("missing w_f16")?.ptr();
        let stripe = 4096i32;
        let prof = std::env::var("MUSE_PROFILE_PREFILL").ok().as_deref() == Some("1");
        let mut first = 0i32;
        while first < n {
            let cur_n = (n - first).min(stripe);
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_dequant_q4k_rp_f16", ((cur_n as u32) / 16, (k as u32) / 256, 1), 128;
                    w, b_f16, k, first, cur_n);
            } else {
                let total_packs = ((cur_n as u32) * ((k as u32) / 8) + 127) / 128;
                launch!(self.hip, self.funcs, "dequant_12", (total_packs, 1, 1), 128;
                    w, b_f16, k, first, cur_n);
            }
            if let Some(t) = t0 {
                self.hip.sync()?;
                PROF_DEQUANT_US.fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let t1 = if prof { Some(std::time::Instant::now()) } else { None };
            if cur_n <= 1024 {
                let gx = ((cur_n as u32) + 63) / 64;
                let gy = ((m as u32) + 63) / 64;
                launch!(self.hip, self.funcs, "gemm_64x64", (gx, gy, 1), 128;
                    x_f16, b_f16, y, m, cur_n, k, n, first);
            } else if m >= 128 {
                let gx = ((cur_n as u32) + 127) / 128;
                let gy = ((m as u32) + 127) / 128;
                launch!(self.hip, self.funcs, "gemm_128x128", (gx, gy, 1), 128;
                    x_f16, b_f16, y, m, cur_n, k, n, first);
            } else {
                let gx = ((cur_n as u32) + 127) / 128;
                let gy = ((m as u32) + 63) / 64;
                launch!(self.hip, self.funcs, "gemm_64x128", (gx, gy, 1), 128;
                    x_f16, b_f16, y, m, cur_n, k, n, first);
            }
            if let Some(t) = t1 {
                self.hip.sync()?;
                PROF_FP16_GEMM_US.fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            first += cur_n;
        }
        Ok(())
    }

    #[allow(dead_code)]
    fn launch_i8_tiled_q4k(&self, w: Ptr, packed: Ptr, y: Ptr, k: i32, n: i32, m: i32) -> Result<()> {
        let n_grid = ((n as u32) + 63) / 64;
        let m_grid = ((m as u32) + 63) / 64;
        launch!(self.hip, self.funcs, "mg_q4k_i8_tiled_m64", (n_grid, m_grid, 1), 128;
            w, packed, y, k, n, m);
        Ok(())
    }

    pub(super) fn launch_i8_q4k_target(&self, w: Ptr, packed: Ptr, y: Ptr, k: i32, n: i32, m: i32) -> Result<()> {
        if !self.repack_q4k {
            return self.launch_i8_q4k(w, packed, y, k, n, m);
        }
        if m <= 16 {
            let n_grid = ((n as u32) + 15) / 16;
            launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m16_rp", (n_grid, 1, 1), 256;
                w, packed, y, k, n, m);
        } else {
            let n_grid = ((n as u32) + 31) / 32;
            let m_grid = ((m as u32) + 31) / 32;
            launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m32n32_rp", (n_grid, m_grid, 1), 256;
                w, packed, y, k, n, m);
        }
        Ok(())
    }

    pub(super) fn launch_i8_q4k(&self, w: Ptr, packed: Ptr, y: Ptr, k: i32, n: i32, m: i32) -> Result<()> {
        let n_grid = ((n as u32) + 15) / 16;
        if m <= 16 {
            launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m16", (n_grid, 1, 1), 256;
                w, packed, y, k, n, m);
        } else {
            let m_grid = ((m as u32) + 31) / 32;
            launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m32", (n_grid, m_grid, 1), 256;
                w, packed, y, k, n, m);
        }
        Ok(())
    }

    pub(super) fn launch_i8_qkv_draft(
        &self,
        wq: Ptr,
        wk: Ptr,
        wv: Ptr,
        packed: Ptr,
        yq: Ptr,
        yk: Ptr,
        yv: Ptr,
        k: i32,
        q_dim: i32,
        kv_dim: i32,
        m: i32,
    ) -> Result<()> {
        let n_grid = ((q_dim + 2 * kv_dim) as u32) / 16;
        launch!(self.hip, self.funcs, "mg_qkv_i8_exact_m16_rp", (n_grid, 1, 1), 256;
            wq, wk, wv, packed, yq, yk, yv, k, q_dim, kv_dim, m);
        Ok(())
    }

    fn launch_i8_qkvg(
        &self,
        wq: Ptr,
        wg: Ptr,
        wk: Ptr,
        wv: Ptr,
        packed: Ptr,
        yq: Ptr,
        yg: Ptr,
        yk: Ptr,
        yv: Ptr,
        k: i32,
        q_dim: i32,
        kv_dim: i32,
        m: i32,
    ) -> Result<()> {
        let n_grid = ((2 * q_dim + 2 * kv_dim) as u32) / 16;
        if m <= 16 {
            let kname = if self.repack_q4k { "mg_qkvg_i8_exact_m16_rp" } else { "mg_qkvg_i8_exact_m16" };
            launch!(self.hip, self.funcs, kname, (n_grid, 1, 1), 256;
                wq, wg, wk, wv, packed, yq, yg, yk, yv, k, q_dim, kv_dim, m);
        } else if self.repack_q4k && q_dim % 32 == 0 && kv_dim % 32 == 0 {
            let n_grid32 = ((2 * q_dim + 2 * kv_dim) as u32) / 32;
            let m_grid = ((m as u32) + 31) / 32;
            launch!(self.hip, self.funcs, "mg_qkvg_i8_exact_m32n32_rp", (n_grid32, m_grid, 1), 256;
                wq, wg, wk, wv, packed, yq, yg, yk, yv, k, q_dim, kv_dim, m);
        } else {
            let m_grid = ((m as u32) + 31) / 32;
            let kname = if self.repack_q4k { "mg_qkvg_i8_exact_m32_rp" } else { "mg_qkvg_i8_exact_m32" };
            launch!(self.hip, self.funcs, kname, (n_grid, m_grid, 1), 256;
                wq, wg, wk, wv, packed, yq, yg, yk, yv, k, q_dim, kv_dim, m);
        }
        Ok(())
    }

    pub(super) fn launch_i8_ffn_gu_swiglu_target(
        &self,
        wg: Ptr,
        wu: Ptr,
        packed: Ptr,
        out_act: Ptr,
        k: i32,
        n: i32,
        m: i32,
    ) -> Result<()> {
        if !self.repack_q4k {
            return self.launch_i8_ffn_gu_swiglu(wg, wu, packed, out_act, k, n, m);
        }
        let n_grid = ((n as u32) + 15) / 16;
        if m <= 16 {
            launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_i8_exact_m16_rp", (n_grid, 1, 1), 256;
                wg, wu, packed, out_act, k, n, m);
        } else {
            let m_grid = ((m as u32) + 31) / 32;
            launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_i8_exact_m32_fused_rp", (n_grid, m_grid, 1), 256;
                wg, wu, packed, out_act, k, n, m);
        }
        Ok(())
    }

    pub(super) fn launch_i8_ffn_gu_swiglu(
        &self,
        wg: Ptr,
        wu: Ptr,
        packed: Ptr,
        out_act: Ptr,
        k: i32,
        n: i32,
        m: i32,
    ) -> Result<()> {
        let n_grid = ((n as u32) + 15) / 16;
        if m <= 16 {
            launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_i8_exact_m16", (n_grid, 1, 1), 256;
                wg, wu, packed, out_act, k, n, m);
        } else {
            let m_grid = ((m as u32) + 31) / 32;
            launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_i8_exact_m32", (n_grid, m_grid, 1), 256;
                wg, wu, packed, out_act, k, n, m);
        }
        Ok(())
    }

    fn forward_chunk_core(
        &self,
        tokens: Option<&[u32]>,
        m: usize,
        pos0: usize,
        compute_last_logits: bool,
        compute_all_logits: bool,
        skip_softcap: bool,
        tree: Option<&dflash::DraftTree>,
        mm_embeds: Option<&std::collections::HashMap<usize, Vec<f32>>>,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if let Some(toks) = tokens {
            if m == 1 || (!self.prefill_batch && !compute_all_logits) {
                for (i, &tok) in toks.iter().enumerate() {
                    self.forward_token(tok, pos0 + i, (compute_last_logits && i + 1 == m) || compute_all_logits)?;
                }
                return Ok(());
            }
            for &tok in toks {
                if tok as usize >= self.dims.vocab {
                    return Err(format!("token {tok} out of vocab range").into());
                }
            }
        }
        if m > self.prefill_chunk || pos0 + m > self.dims.max_pos {
            return Err(format!("chunk m={m} pos0={pos0} exceeds limits").into());
        }
        let d = self.dims.d as i32;
        let ff = self.dims.ff as i32;
        let q_dim = (self.dims.heads * self.dims.head_dim) as i32;
        let kv_dim = (self.dims.kv * self.dims.head_dim) as i32;
        let n_head = self.dims.heads as i32;
        let n_kv = self.dims.kv as i32;
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let bm_grid = (m_u32 + 15) / 16;
        let kq_scale = 1.0f32 / (self.dims.head_dim as f32).sqrt();
        let s = &self.scratch;
        let use_wmma = s.x_f16.is_some()
            && ((compute_all_logits && self.wmma_verify) || (!compute_all_logits && self.wmma_prefill));
        let use_i8_tiled = use_wmma && m > 16;

        if let Some(toks) = tokens {
            let tok_bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            self.hip.copy_h2d_sync(s.tokens_dev.ptr(), &tok_bytes)?;
        }
        if let Some(tr) = tree {
            let depth_bytes: Vec<u8> = tr.depth.iter().flat_map(|d| d.to_le_bytes()).collect();
            let mask_bytes: Vec<u8> = tr.mask.iter().flat_map(|mk| mk.to_le_bytes()).collect();
            self.hip.copy_h2d_sync(s.tree_depth.ptr(), &depth_bytes)?;
            self.hip.copy_h2d_sync(s.tree_mask.ptr(), &mask_bytes)?;
        }

        // Batched Embedding + unweighted RMSNorm
        launch!(self.hip, self.funcs, "mg_embed_q4k_norm_batch", (m_u32, 1, 1), 256;
            self.tok_embd, s.residual.ptr(), s.tokens_dev.ptr(), m_i32, d, self.dims.eps);

        // Overwrite visual token rows with RMSNorm'd visual embeddings (0 overhead for text-only).
        if let Some(map) = mm_embeds {
            let row_bytes = self.dims.d * 4;
            for local_i in 0..m {
                if let Some(vec) = map.get(&(pos0 + local_i)) {
                    let row_ptr = s.residual.ptr().wrapping_byte_add(local_i * row_bytes);
                    let bytes = unsafe {
                        std::slice::from_raw_parts(vec.as_ptr().cast::<u8>(), std::mem::size_of_val(vec.as_slice()))
                    };
                    self.hip.copy_h2d_sync(row_ptr, bytes)?;
                    launch!(self.hip, self.funcs, "vit_rmsnorm_unweighted_f32", (1, 1, 1), 256;
                        row_ptr, d, self.dims.eps);
                }
            }
        }

        let total_qkvg = (2 * q_dim + 2 * kv_dim) as u32;
        let prof = !compute_all_logits && std::env::var("MUSE_PROFILE_PREFILL").ok().as_deref() == Some("1");
        let sync_add = |slot: &std::sync::atomic::AtomicU64, t: std::time::Instant| -> Result<()> {
            if prof {
                self.hip.sync()?;
                slot.fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        };
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(df) = &self.draft {
                df.tap(self, layer_idx, s.residual.ptr(), m)?;
            }
            let t_qkv = std::time::Instant::now();
            if use_i8_tiled {
                let xf = s.x_f16.as_ref().unwrap().ptr();
                launch!(self.hip, self.funcs, "mg_rms_norm_f16_batch", (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.attn_norm, xf, m_i32, d, self.dims.eps);
                self.launch_rdna3_gemm_q4k(layer.attn_q, xf, s.q.ptr(), d, q_dim, m_i32)?;
                self.launch_rdna3_gemm_q4k(layer.attn_gate, xf, s.gate.ptr(), d, q_dim, m_i32)?;
                self.launch_rdna3_gemm_q4k(layer.attn_k, xf, s.k.ptr(), d, kv_dim, m_i32)?;
                self.launch_rdna3_gemm_q4k(layer.attn_v, xf, s.v.ptr(), d, kv_dim, m_i32)?;
            } else if self.i8_wmma {
                let f_rms_p = if self.repack_q4k { "mg_rms_norm_pack_batch_t16" } else { "mg_rms_norm_pack_batch" };
                launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.attn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                self.launch_i8_qkvg(
                    layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                    s.packed.ptr(), s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                    d, q_dim, kv_dim, m_i32)?;
            } else {
                launch!(self.hip, self.funcs, "mg_rms_norm_pack_batch", (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.attn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                launch!(self.hip, self.funcs, "mg_qkvg_q4k_bm16", ((total_qkvg + 3) / 4, bm_grid, 1), 128;
                    layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                    s.packed.ptr(), s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                    d, q_dim, kv_dim, m_i32);
            }
            sync_add(&PROF_QKVG_US, t_qkv)?;

            let t_rope = std::time::Instant::now();
            let swa_win = if layer.is_swa { self.dims.swa_window as i32 } else { 0 };
            let swa_slots = if layer.is_swa { self.swa_slots as i32 } else { 0 };
            let apply_rope = if layer.is_swa { 1i32 } else { 0i32 };
            if tree.is_some() {
                launch!(self.hip, self.funcs, "mg_qk_norm_rope_kv_tree", ((n_head + n_kv) as u32, m_u32, 1), 128;
                    s.q.ptr(), s.k.ptr(), s.v.ptr(), layer.attn_q_norm, layer.attn_k_norm,
                    layer.k_cache.ptr(), layer.v_cache.ptr(), s.tree_depth.ptr(),
                    n_head, n_kv, pos0 as i32, swa_slots, apply_rope, self.dims.eps, self.dims.rope_base, m_i32);
            } else {
                launch!(self.hip, self.funcs, "mg_qk_norm_rope_kv_batch", ((n_head + n_kv) as u32, m_u32, 1), 128;
                    s.q.ptr(), s.k.ptr(), s.v.ptr(), layer.attn_q_norm, layer.attn_k_norm,
                    layer.k_cache.ptr(), layer.v_cache.ptr(),
                    n_head, n_kv, pos0 as i32, swa_slots, apply_rope, self.dims.eps, self.dims.rope_base, m_i32);
            }
            sync_add(&PROF_ROPE_US, t_rope)?;

            let t_attn = std::time::Instant::now();
            let active_len = if layer.is_swa { (pos0 + m).min(self.dims.swa_window) } else { pos0 + m };
            if tree.is_some() {
                let n_splits: i32 = if active_len >= 1024 { 16 } else if active_len >= 512 { 8 } else { 1 };
                launch!(self.hip, self.funcs, "mg_gqa_m16_tree_split_kv", (n_splits as u32, (n_head as u32) / 4, (m_u32 + 3) / 4), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                    s.tree_depth.ptr(), s.tree_mask.ptr(),
                    n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                launch!(self.hip, self.funcs, "mg_gqa_m16_split_combine", (n_head as u32, m_u32, 1), 128;
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_splits, m_i32);
            } else if use_wmma && m >= 32 {
                launch!(self.hip, self.funcs, "mg_gqa_flash_wmma", ((n_head as u32) / 4, (m_u32 + 15) / 16, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_kv, pos0 as i32, swa_win, swa_slots, kq_scale, m_i32);
            } else if m <= 16 && active_len >= 512 && self.draft.is_some() {
                let n_splits: i32 = if active_len >= 1024 { 16 } else { 8 };
                launch!(self.hip, self.funcs, "mg_gqa_m16_split_kv", (n_splits as u32, (n_head as u32) / 4, (m_u32 + 3) / 4), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                    n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                launch!(self.hip, self.funcs, "mg_gqa_m16_split_combine", (n_head as u32, m_u32, 1), 128;
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_splits, m_i32);
            } else if m >= 16 && pos0 + m >= 512 {
                launch!(self.hip, self.funcs, "mg_gqa_batch_g4_q8", ((n_head as u32) / 4, (m_u32 + 3) / 4, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_kv, pos0 as i32, swa_win, swa_slots, kq_scale, m_i32);
            } else if m >= 4 {
                launch!(self.hip, self.funcs, "mg_gqa_batch_q4_split4", (n_head as u32, (m_u32 + 3) / 4, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_kv, pos0 as i32, swa_win, swa_slots, kq_scale, m_i32);
            } else {
                launch!(self.hip, self.funcs, "mg_gqa_prefill_gated", ((n_head as u32) / 4, m_u32, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_kv, pos0 as i32, swa_win, swa_slots, kq_scale, m_i32);
            }
            if layer.is_swa {
                sync_add(&PROF_ATTN_SWA_US, t_attn)?;
            } else {
                sync_add(&PROF_ATTN_GLOB_US, t_attn)?;
            }

            let t_o = std::time::Instant::now();
            if use_i8_tiled {
                let xf = s.x_f16.as_ref().unwrap().ptr();
                let n_q = (m * (q_dim as usize)) as i32;
                launch!(self.hip, self.funcs, "mg_f32_to_f16_batch", ((((n_q as u32) / 8) + 255) / 256, 1, 1), 256;
                    s.attn_out.ptr(), xf, n_q);
                self.launch_rdna3_gemm_q4k(layer.attn_out, xf, s.branch.ptr(), q_dim, d, m_i32)?;
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), m_i32, d);
                sync_add(&PROF_O_US, t_o)?;

                let t_gu = std::time::Instant::now();
                launch!(self.hip, self.funcs, "mg_rms_norm_f16_batch", (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.ffn_norm, xf, m_i32, d, self.dims.eps);
                self.launch_rdna3_gemm_q4k(layer.ffn_gate, xf, s.ffn_gate.ptr(), d, ff, m_i32)?;
                self.launch_rdna3_gemm_q4k(layer.ffn_up, xf, s.ffn_up.ptr(), d, ff, m_i32)?;
                let n_ff = (m * (ff as usize)) as i32;
                launch!(self.hip, self.funcs, "mg_swiglu_f16_batch", (((n_ff as u32) + 255) / 256, 1, 1), 256;
                    s.ffn_gate.ptr(), s.ffn_up.ptr(), xf, n_ff);
                sync_add(&PROF_FFN_GU_US, t_gu)?;

                let t_dn = std::time::Instant::now();
                self.launch_rdna3_gemm_q4k(layer.ffn_down, xf, s.branch.ptr(), ff, d, m_i32)?;
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), m_i32, d);
                sync_add(&PROF_FFN_DOWN_US, t_dn)?;
            } else if self.i8_wmma {
                let f_rms_p = if self.repack_q4k { "mg_rms_norm_pack_batch_t16" } else { "mg_rms_norm_pack_batch" };
                let f_pack_q = if self.repack_q4k { "mg_pack_q8_batch_t16" } else { "mg_pack_q8_batch" };
                launch!(self.hip, self.funcs, f_pack_q, ((q_dim as u32) / 256, m_u32, 1), 256;
                    s.attn_out.ptr(), s.packed.ptr(), m_i32, q_dim);
                self.launch_i8_q4k_target(layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d, m_i32)?;
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), m_i32, d);
                sync_add(&PROF_O_US, t_o)?;

                let t_gu = std::time::Instant::now();
                launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                self.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32)?;
                sync_add(&PROF_FFN_GU_US, t_gu)?;

                let t_dn = std::time::Instant::now();
                launch!(self.hip, self.funcs, f_pack_q, ((ff as u32) / 256, m_u32, 1), 256;
                    s.ffn_gate.ptr(), s.packed.ptr(), m_i32, ff);
                self.launch_i8_q4k_target(layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d, m_i32)?;
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), m_i32, d);
                sync_add(&PROF_FFN_DOWN_US, t_dn)?;
            } else {
                launch!(self.hip, self.funcs, "mg_pack_q8_batch", ((q_dim as u32) / 256, m_u32, 1), 256;
                    s.attn_out.ptr(), s.packed.ptr(), m_i32, q_dim);
                launch!(self.hip, self.funcs, "mg_q4k_gemm_bm16", (((d as u32) + 3) / 4, bm_grid, 1), 128;
                    layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d, m_i32);
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), m_i32, d);
                sync_add(&PROF_O_US, t_o)?;

                let t_gu = std::time::Instant::now();
                launch!(self.hip, self.funcs, "mg_rms_norm_pack_batch", (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_q4k_bm16", (((ff as u32) + 3) / 4, bm_grid, 1), 128;
                    layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32);
                sync_add(&PROF_FFN_GU_US, t_gu)?;

                let t_dn = std::time::Instant::now();
                launch!(self.hip, self.funcs, "mg_pack_q8_batch", ((ff as u32) / 256, m_u32, 1), 256;
                    s.ffn_gate.ptr(), s.packed.ptr(), m_i32, ff);
                launch!(self.hip, self.funcs, "mg_q4k_gemm_bm16", (((d as u32) + 3) / 4, bm_grid, 1), 128;
                    layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d, m_i32);
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), m_i32, d);
                sync_add(&PROF_FFN_DOWN_US, t_dn)?;
            }
        }

        if compute_all_logits {
            let vocab = self.dims.vocab as i32;
            if use_wmma && !self.repack_q4k {
                let xf = s.x_f16.as_ref().unwrap().ptr();
                launch!(self.hip, self.funcs, "mg_rms_norm_f16_batch", (m_u32, 1, 1), 256;
                    s.residual.ptr(), self.output_norm, xf, m_i32, d, self.dims.eps);
                self.launch_wmma_q4k(self.output, xf, s.logits.ptr(), d, vocab, m_i32)?;
            } else if self.i8_wmma {
                let f_rms_p = if self.repack_q4k { "mg_rms_norm_pack_batch_t16" } else { "mg_rms_norm_pack_batch" };
                launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                    s.residual.ptr(), self.output_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                self.launch_i8_q4k_target(self.output, s.packed.ptr(), s.logits.ptr(), d, vocab, m_i32)?;
            } else {
                launch!(self.hip, self.funcs, "mg_rms_norm_pack_batch", (m_u32, 1, 1), 256;
                    s.residual.ptr(), self.output_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                launch!(self.hip, self.funcs, "mg_q4k_gemm_bm16", (((vocab as u32) + 3) / 4, bm_grid, 1), 128;
                    self.output, s.packed.ptr(), s.logits.ptr(), d, vocab, m_i32);
            }
            if !skip_softcap {
                let total_logits = m * self.dims.vocab;
                launch!(self.hip, self.funcs, "mg_logit_scale_softcap", (((total_logits as u32) + 255) / 256, 1, 1), 256;
                    s.logits.ptr(), total_logits as i32, self.dims.logit_scale, self.dims.softcap);
            }
        } else if compute_last_logits {
            let vocab = self.dims.vocab as i32;
            let last_res = s.residual.offset((m - 1) * self.dims.d * 4);
            launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                last_res, self.output_norm, s.packed.ptr(), d, self.dims.eps);
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_q4k_gemv_rp", ((vocab as u32) / 16, 1, 1), 256;
                    self.output, s.packed.ptr(), s.logits.ptr(), d, vocab);
            } else {
                launch!(self.hip, self.funcs, "mg_q4k_gemv", (((vocab as u32) + 3) / 4, 1, 1), 128;
                    self.output, s.packed.ptr(), s.logits.ptr(), d, vocab);
            }
            launch!(self.hip, self.funcs, "mg_logit_scale_softcap", (((vocab as u32) + 255) / 256, 1, 1), 256;
                s.logits.ptr(), vocab, self.dims.logit_scale, self.dims.softcap);
        }
        Ok(())
    }

    pub(crate) fn forward_chunk(&self, tokens: &[u32], pos0: usize, compute_last_logits: bool) -> Result<()> {
        self.forward_chunk_core(Some(tokens), tokens.len(), pos0, compute_last_logits, false, false, None, None)
    }

    /// Zero-sync greedy verify: `s.tokens_dev[0..m]` was already populated on GPU by `df.propose_gpu_only`.
    pub(crate) fn verify_batch_from_dev(&self, m: usize, pos0: usize) -> Result<Vec<u32>> {
        if m == 0 || m > dflash::DRAFT_BLOCK_MAX {
            return Err(format!("invalid verify_batch_from_dev len {m}").into());
        }
        if self.verify_graph_enabled && m >= 4 && pos0 + m <= self.dims.max_pos {
            let swa_active = (pos0 + m).min(self.dims.swa_window);
            let glob_active = pos0 + m;
            let split_mode = |active: usize| -> i32 {
                if active >= 1024 { 16 } else if active >= 512 { 8 } else { 0 }
            };
            let swa_splits = split_mode(swa_active);
            let global_splits = split_mode(glob_active);
            let key = (m, swa_splits, global_splits);

            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                pio.decode_params.set([0i32, pos0 as i32]);
                if let Err(e) = self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    8,
                ) {
                    let _ = self.hip.sync();
                    return Err(e);
                }
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let mut params = [0u8; 8];
                params[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }

            let mut graphs = self.verify_graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                    self.record_verify_batch_graph(m, swa_splits, global_splits)
                })?;
                graphs.insert(key, g);
            }
            graphs[&key].launch(self.hip.stream)?;

            let mut out = Vec::with_capacity(m);
            if self.pinned_params_enabled {
                let pio = self.pinned_io.borrow();
                self.hip.copy_d2h_async(pio.out_id.ptr(), self.scratch.out_id.ptr(), m * 4)?;
                self.hip.sync()?;
                let ids = pio.out_id.get();
                for &id in &ids[..m] {
                    if id < 0 || (id as usize) >= self.dims.vocab {
                        return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                    }
                    out.push(id as u32);
                }
            } else {
                let mut raw = vec![0u8; m * 4];
                self.hip.copy_d2h_sync(&mut raw, self.scratch.out_id.ptr())?;
                for c in raw.chunks_exact(4) {
                    let id = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if id < 0 || (id as usize) >= self.dims.vocab {
                        return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                    }
                    out.push(id as u32);
                }
            }
            return Ok(out);
        }
        self.forward_chunk_core(None, m, pos0, false, true, true, None, None)?;
        self.argmax_batch(m)
    }

    fn record_verify_batch_graph(&self, m: usize, swa_splits: i32, global_splits: i32) -> Result<()> {
        let d = self.dims.d as i32;
        let ff = self.dims.ff as i32;
        let q_dim = (self.dims.heads * self.dims.head_dim) as i32;
        let kv_dim = (self.dims.kv * self.dims.head_dim) as i32;
        let n_head = self.dims.heads as i32;
        let n_kv = self.dims.kv as i32;
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let kq_scale = 1.0f32 / (self.dims.head_dim as f32).sqrt();
        let s = &self.scratch;

        launch!(self.hip, self.funcs, "mg_embed_q4k_norm_batch", (m_u32, 1, 1), 256;
            self.tok_embd, s.residual.ptr(), s.tokens_dev.ptr(), m_i32, d, self.dims.eps);

        let f_rms_p = if self.repack_q4k { "mg_rms_norm_pack_batch_t16" } else { "mg_rms_norm_pack_batch" };
        let f_pack_q = if self.repack_q4k { "mg_pack_q8_batch_t16" } else { "mg_pack_q8_batch" };
        let n_layers = self.layers.len();
        if self.repack_q4k && n_layers > 0 {
            launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                s.residual.ptr(), self.layers[0].attn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(df) = &self.draft {
                df.tap(self, layer_idx, s.residual.ptr(), m)?;
            }
            if !self.repack_q4k {
                launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.attn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
            }
            self.launch_i8_qkvg(
                layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                s.packed.ptr(), s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                d, q_dim, kv_dim, m_i32)?;

            let swa_win = if layer.is_swa { self.dims.swa_window as i32 } else { 0 };
            let swa_slots = if layer.is_swa { self.swa_slots as i32 } else { 0 };
            let apply_rope = if layer.is_swa { 1i32 } else { 0i32 };
            launch!(self.hip, self.funcs, "mg_qk_norm_rope_kv_batch_dev", ((n_head + n_kv) as u32, m_u32, 1), 128;
                s.q.ptr(), s.k.ptr(), s.v.ptr(), layer.attn_q_norm, layer.attn_k_norm,
                layer.k_cache.ptr(), layer.v_cache.ptr(),
                n_head, n_kv, s.decode_params.ptr(), swa_slots, apply_rope, self.dims.eps, self.dims.rope_base, m_i32);

            let n_splits = if layer.is_swa { swa_splits } else { global_splits };
            if n_splits > 0 {
                launch!(self.hip, self.funcs, "mg_gqa_m16_split_kv_dev", (n_splits as u32, (n_head as u32) / 4, (m_u32 + 3) / 4), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                    n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale, m_i32);
                launch!(self.hip, self.funcs, "mg_gqa_m16_split_combine", (n_head as u32, m_u32, 1), 128;
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_splits, m_i32);
            } else {
                launch!(self.hip, self.funcs, "mg_gqa_batch_q4_split4_dev", (n_head as u32, (m_u32 + 3) / 4, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, kq_scale, m_i32);
            }

            launch!(self.hip, self.funcs, f_pack_q, ((q_dim as u32) / 256, m_u32, 1), 256;
                s.attn_out.ptr(), s.packed.ptr(), m_i32, q_dim);
            self.launch_i8_q4k_target(layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d, m_i32)?;
            if self.repack_q4k {
                launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack_batch_t16", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
            } else {
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), m_i32, d);
                launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                    s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
            }
            self.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32)?;
            launch!(self.hip, self.funcs, f_pack_q, ((ff as u32) / 256, m_u32, 1), 256;
                s.ffn_gate.ptr(), s.packed.ptr(), m_i32, ff);
            self.launch_i8_q4k_target(layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d, m_i32)?;
            if self.repack_q4k {
                let next_norm = if layer_idx + 1 < n_layers {
                    self.layers[layer_idx + 1].attn_norm
                } else {
                    self.output_norm
                };
                launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack_batch_t16", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), next_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
            } else {
                launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                    s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), m_i32, d);
            }
        }

        // Greedy verify: skip strictly-monotonic logit_scale_softcap and run argmax directly inside graph!
        let vocab = self.dims.vocab as i32;
        if !self.repack_q4k || n_layers == 0 {
            launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                s.residual.ptr(), self.output_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
        }
        self.launch_i8_q4k_target(self.output, s.packed.ptr(), s.logits.ptr(), d, vocab, m_i32)?;
        launch!(self.hip, self.funcs, "mg_argmax_batch_pass1", (128, m_u32, 1), 256;
            s.logits.ptr(), vocab, s.blk_val.ptr(), s.blk_id.ptr(), m_i32);
        launch!(self.hip, self.funcs, "mg_argmax_batch_pass2", (1, m_u32, 1), 128;
            s.blk_val.ptr(), s.blk_id.ptr(), 128i32, s.out_id.ptr(), m_i32);
        Ok(())
    }

    pub(crate) fn verify_batch(&self, tokens: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = tokens.len();
        if m == 0 || m > dflash::DRAFT_BLOCK_MAX {
            return Err(format!("invalid verify batch len {m}").into());
        }
        if m == 1 {
            self.forward_token(tokens[0], pos0, true)?;
            return Ok(vec![self.argmax()?]);
        }
        if self.verify_graph_enabled && m >= 4 && pos0 + m <= self.dims.max_pos {
            for &tok in tokens {
                if tok as usize >= self.dims.vocab {
                    return Err(format!("token {tok} out of vocab range").into());
                }
            }
            let swa_active = (pos0 + m).min(self.dims.swa_window);
            let glob_active = pos0 + m;
            let split_mode = |active: usize| -> i32 {
                if active >= 1024 { 16 } else if active >= 512 { 8 } else { 0 }
            };
            let swa_splits = split_mode(swa_active);
            let global_splits = split_mode(glob_active);
            let key = (m, swa_splits, global_splits);

            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                let mut tok_arr = [0u32; dflash::DRAFT_BLOCK_MAX];
                tok_arr[..m].copy_from_slice(tokens);
                pio.tokens.set(tok_arr);
                pio.decode_params.set([0i32, pos0 as i32]);
                self.hip.copy_h2d_async(
                    self.scratch.tokens_dev.ptr(),
                    pio.tokens.ptr(),
                    m * 4,
                )?;
                if let Err(e) = self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    8,
                ) {
                    let _ = self.hip.sync();
                    return Err(e);
                }
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let tok_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                self.hip.copy_h2d_sync(self.scratch.tokens_dev.ptr(), &tok_bytes)?;
                let mut params = [0u8; 8];
                params[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }

            let mut graphs = self.verify_graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                    self.record_verify_batch_graph(m, swa_splits, global_splits)
                })?;
                graphs.insert(key, g);
            }
            graphs[&key].launch(self.hip.stream)?;

            let mut out = Vec::with_capacity(m);
            if self.pinned_params_enabled {
                let pio = self.pinned_io.borrow();
                self.hip.copy_d2h_async(pio.out_id.ptr(), self.scratch.out_id.ptr(), m * 4)?;
                self.hip.sync()?;
                let ids = pio.out_id.get();
                for &id in &ids[..m] {
                    if id < 0 || (id as usize) >= self.dims.vocab {
                        return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                    }
                    out.push(id as u32);
                }
            } else {
                let mut raw = vec![0u8; m * 4];
                self.hip.copy_d2h_sync(&mut raw, self.scratch.out_id.ptr())?;
                for c in raw.chunks_exact(4) {
                    let id = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if id < 0 || (id as usize) >= self.dims.vocab {
                        return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                    }
                    out.push(id as u32);
                }
            }
            return Ok(out);
        }
        self.forward_chunk_core(Some(tokens), m, pos0, false, true, true, None, None)?;
        self.argmax_batch(m)
    }

    /// Phase 1-G3c: Exact full-vocabulary speculative sampling for `temperature > 0`.
    /// Evaluates `M` rows on GPU, then lazily reads & verifies rows `0..m` on CPU until the first
    /// rejection or EOG (preserving the exact target distribution with 0 TVD).
    pub(crate) fn verify_batch_sample(
        &self,
        tokens: &[u32],
        pos0: usize,
        sampler: &mut crate::inkling::Sampler,
        end_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        let m = tokens.len();
        if m == 0 || m > dflash::DRAFT_BLOCK_MAX {
            return Err(format!("invalid verify_batch_sample len {m}").into());
        }
        if m == 1 {
            self.forward_token(tokens[0], pos0, true)?;
            return Ok(vec![self.sample(sampler)?]);
        }
        self.forward_chunk_core(Some(tokens), m, pos0, false, true, false, None, None)?;
        let vocab = self.dims.vocab;
        let row_bytes = vocab * 4;
        let mut raw = vec![0u8; row_bytes];
        let mut logits = vec![0.0f32; vocab];
        let mut committed = Vec::with_capacity(m);
        for i in 0..m {
            self.hip.copy_d2h_sync(&mut raw, self.scratch.logits.offset(i * row_bytes))?;
            for (dst, c) in logits.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            if i + 1 < m {
                let (tok, accepted) = sampler.verify_exact_proposal(&logits, tokens[i + 1] as usize);
                let tok_u32 = tok as u32;
                committed.push(tok_u32);
                if !accepted || end_tokens.contains(&tok_u32) {
                    break;
                }
            } else {
                let tok_u32 = sampler.select(&logits) as u32;
                committed.push(tok_u32);
            }
        }
        Ok(committed)
    }

    pub(crate) fn verify_tree(&self, tree: &dflash::DraftTree, pos0: usize) -> Result<Vec<u32>> {
        let m = tree.tokens.len();
        if m == 0 || m > dflash::DRAFT_BLOCK_MAX {
            return Err(format!("invalid verify tree len {m}").into());
        }
        if tree.is_linear {
            return self.verify_batch(&tree.tokens, pos0);
        }
        self.forward_chunk_core(Some(&tree.tokens), m, pos0, false, true, true, Some(tree), None)?;
        self.argmax_batch(m)
    }

    pub(crate) fn compact_tree_state(&self, pos0: usize, path_nodes: &[usize]) -> Result<()> {
        let count = path_nodes.len();
        if count <= 1 || path_nodes.iter().enumerate().all(|(i, &n)| i == n) {
            return Ok(());
        }
        let s = &self.scratch;
        let path_bytes: Vec<u8> = path_nodes.iter().flat_map(|&n| (n as i32).to_le_bytes()).collect();
        self.hip.copy_h2d_sync(s.path_nodes.ptr(), &path_bytes)?;
        let n_kv = self.dims.kv as i32;
        for layer in &self.layers {
            let swa_slots = if layer.is_swa { self.swa_slots as i32 } else { 0 };
            launch!(self.hip, self.funcs, "mg_compact_kv_slots", (n_kv as u32, 1, 1), 128;
                layer.k_cache.ptr(), layer.v_cache.ptr(), s.path_nodes.ptr(),
                n_kv, pos0 as i32, swa_slots, count as i32);
        }
        if let Some(df) = &self.draft {
            let feat_cols = (self.dims.d * df.taps.len()) as i32;
            launch!(self.hip, self.funcs, "mg_compact_features", (((feat_cols as u32) + 255) / 256, 1, 1), 256;
                df.features.ptr(), s.path_nodes.ptr(), feat_cols, count as i32);
        }
        Ok(())
    }

    fn argmax_batch(&self, m: usize) -> Result<Vec<u32>> {
        let vocab = self.dims.vocab as i32;
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let s = &self.scratch;
        launch!(self.hip, self.funcs, "mg_argmax_batch_pass1", (128, m_u32, 1), 256;
            s.logits.ptr(), vocab, s.blk_val.ptr(), s.blk_id.ptr(), m_i32);
        launch!(self.hip, self.funcs, "mg_argmax_batch_pass2", (1, m_u32, 1), 128;
            s.blk_val.ptr(), s.blk_id.ptr(), 128i32, s.out_id.ptr(), m_i32);
        let mut out = Vec::with_capacity(m);
        if self.pinned_params_enabled && m <= dflash::DRAFT_BLOCK_MAX {
            let pio = self.pinned_io.borrow();
            self.hip.copy_d2h_async(pio.out_id.ptr(), s.out_id.ptr(), m * 4)?;
            self.hip.sync()?;
            let ids = pio.out_id.get();
            for &id in &ids[..m] {
                if id < 0 || (id as usize) >= self.dims.vocab {
                    return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                }
                out.push(id as u32);
            }
        } else {
            let mut raw = vec![0u8; m * 4];
            self.hip.copy_d2h_sync(&mut raw, s.out_id.ptr())?;
            for c in raw.chunks_exact(4) {
                let id = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if id < 0 || (id as usize) >= self.dims.vocab {
                    return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                }
                out.push(id as u32);
            }
        }
        Ok(out)
    }

    pub(crate) fn prefill(&self, tokens: &[u32], pos0: usize, compute_last_logits: bool) -> Result<()> {
        let prof = std::env::var("MUSE_PROFILE_PREFILL").ok().as_deref() == Some("1");
        if prof {
            for a in [
                &PROF_QKVG_US, &PROF_ROPE_US, &PROF_ATTN_SWA_US, &PROF_ATTN_GLOB_US,
                &PROF_O_US, &PROF_FFN_GU_US, &PROF_FFN_DOWN_US, &PROF_INJECT_US,
                &PROF_DEQUANT_US, &PROF_FP16_GEMM_US,
            ] {
                a.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let t_all = std::time::Instant::now();
        let total_end = pos0 + tokens.len();
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + self.prefill_chunk).min(tokens.len());
            self.forward_chunk(&tokens[off..end], pos0 + off, compute_last_logits && end == tokens.len())?;
            if let Some(df) = &self.draft {
                if pos0 + end > total_end.saturating_sub(df.window) {
                    let t_inj = std::time::Instant::now();
                    df.inject(self, pos0 + off, end - off)?;
                    if prof {
                        self.hip.sync()?;
                        PROF_INJECT_US.fetch_add(t_inj.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            off = end;
        }
        if prof {
            self.hip.sync()?;
            let ms = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
            eprintln!(
                "MUSE_PREFILL_PROFILE n={} chunk={} wmma={} repack={} total={:.1}ms | qkvg={:.1} rope={:.1} attn_swa={:.1} attn_glob={:.1} o={:.1} ffn_gu={:.1} ffn_down={:.1} inject={:.1} | dequant12={:.1} fp16_gemm={:.1}",
                tokens.len(), self.prefill_chunk, usize::from(self.wmma_prefill), usize::from(self.repack_q4k),
                t_all.elapsed().as_secs_f64() * 1000.0,
                ms(&PROF_QKVG_US), ms(&PROF_ROPE_US), ms(&PROF_ATTN_SWA_US), ms(&PROF_ATTN_GLOB_US),
                ms(&PROF_O_US), ms(&PROF_FFN_GU_US), ms(&PROF_FFN_DOWN_US), ms(&PROF_INJECT_US),
                ms(&PROF_DEQUANT_US), ms(&PROF_FP16_GEMM_US)
            );
        }
        Ok(())
    }

    pub(crate) fn sample(&self, sampler: &mut crate::inkling::Sampler) -> Result<u32> {
        if sampler.greedy() {
            return self.argmax();
        }
        let mut raw = vec![0u8; self.dims.vocab * 4];
        self.read_logits(&mut raw)?;
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(sampler.select(&logits) as u32)
    }

    pub(crate) fn argmax(&self) -> Result<u32> {
        let vocab = self.dims.vocab as i32;
        let s = &self.scratch;
        launch!(self.hip, self.funcs, "mg_argmax_pass1", (128, 1, 1), 256;
            s.logits.ptr(), vocab, s.blk_val.ptr(), s.blk_id.ptr());
        launch!(self.hip, self.funcs, "mg_argmax_pass2", (1, 1, 1), 128;
            s.blk_val.ptr(), s.blk_id.ptr(), 128i32, s.out_id.ptr());
        let id = if self.pinned_params_enabled {
            let pio = self.pinned_io.borrow();
            self.hip.copy_d2h_async(pio.out_id.ptr(), s.out_id.ptr(), 4)?;
            self.hip.sync()?;
            pio.out_id.get()[0]
        } else {
            let mut raw = [0u8; 4];
            self.hip.copy_d2h_sync(&mut raw, s.out_id.ptr())?;
            i32::from_le_bytes(raw)
        };
        if id < 0 || (id as usize) >= self.dims.vocab {
            return Err(format!("invalid Muse Glimmer argmax {id}").into());
        }
        Ok(id as u32)
    }

    pub(crate) fn read_logits(&self, dst: &mut [u8]) -> Result<()> {
        self.hip.copy_d2h_sync(dst, self.scratch.logits.ptr())
    }
}

/// CLI parity harness:
/// `omega-hip.exe generate-muse-glimmer <runtime-bin> <model.gguf> <gen_count> <id0,id1,...>`
pub fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(2);
    let runtime = PathBuf::from(args.next().ok_or("usage: generate-muse-glimmer <runtime-bin> <model.gguf> <gen_count> <id0,id1,...>")?);
    let model = PathBuf::from(args.next().ok_or("missing model.gguf")?);
    let gen_count: usize = args
        .next()
        .ok_or("missing gen_count")?
        .to_string_lossy()
        .parse()?;
    let prompt_str = args.next().ok_or("missing prompt token IDs")?.to_string_lossy().into_owned();
    let prompt: Vec<u32> = prompt_str
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().parse::<u32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if prompt.is_empty() || gen_count == 0 {
        return Err("prompt and gen_count must be non-empty".into());
    }

    let draft_path = std::env::var_os("MUSE_DRAFT_GGUF").map(PathBuf::from);
    let max_pos = prompt.len() + gen_count + dflash::DRAFT_BLOCK_MAX;
    let t_load = Instant::now();
    let engine = MuseEngine::load_with_draft(&runtime, &model, draft_path.as_deref(), max_pos)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_prompt = Instant::now();
    engine.prefill(&prompt, 0, true)?;
    let first = engine.argmax()?;
    let prompt_ms = t_prompt.elapsed().as_secs_f64() * 1000.0;
    let prompt_tps = if prompt_ms > 0.0 {
        prompt.len() as f64 / (prompt_ms / 1000.0)
    } else {
        0.0
    };

    if let Some(dump_path) = std::env::var_os("MUSE_LOGITS") {
        let mut buf = vec![0u8; engine.dims.vocab * 4];
        engine.read_logits(&mut buf)?;
        std::fs::write(dump_path, &buf)?;
    }

    let end_tokens = [atem::EOS_ID, atem::EOT_ID];
    let mut generated = Vec::with_capacity(gen_count);
    generated.push(first);
    let t_dec = Instant::now();
    let mut cur = first;
    let mut pos = prompt.len();
    let mut rounds = 0usize;
    let mut total_accepted = 0usize;
    let mut total_propose_ms = 0.0f64;
    let mut total_verify_ms = 0.0f64;
    let mut total_inject_ms = 0.0f64;
    let mut fallback_triggered = false;

    if let Some(df) = &engine.draft {
        let fb_enabled = std::env::var("MUSE_DFLASH_FALLBACK").as_deref() != Ok("0");
        let lookup_enabled = std::env::var("MUSE_LOOKUP").as_deref() == Ok("1");
        let tree_enabled = std::env::var("MUSE_TREE").as_deref() == Ok("1");
        let mut fallback = dflash::MuseFallback::new(fb_enabled);
        let mut history: Vec<u32> = prompt.clone();
        while generated.len() < gen_count && !end_tokens.contains(&cur) {
            let remaining = gen_count - generated.len();
            if fallback.in_cooldown() || remaining == 1 {
                engine.forward_token(cur, pos, true)?;
                history.push(cur);
                cur = engine.argmax()?;
                generated.push(cur);
                if !end_tokens.contains(&cur) && generated.len() < gen_count {
                    df.inject(&engine, pos, 1)?;
                }
                pos += 1;
                fallback.step_standalone();
                continue;
            }
            let r_start = Instant::now();
            let t0 = Instant::now();
            let tree = if lookup_enabled {
                if let Some(lu) = dflash::prompt_lookup_propose(&history, cur, df.block.saturating_sub(1)) {
                    dflash::DraftTree::linear(cur, &lu, remaining)
                } else if tree_enabled && fallback.prefer_tree() {
                    df.propose_tree(&engine, pos, cur, remaining)?
                } else {
                    let proposals = df.propose(&engine, pos, cur)?;
                    dflash::DraftTree::linear(cur, &proposals, remaining)
                }
            } else if tree_enabled && fallback.prefer_tree() {
                df.propose_tree(&engine, pos, cur, remaining)?
            } else {
                let proposals = df.propose(&engine, pos, cur)?;
                dflash::DraftTree::linear(cur, &proposals, remaining)
            };
            total_propose_ms += t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let verified = engine.verify_tree(&tree, pos)?;
            let (committed, path_nodes) = tree.commit(&verified, &end_tokens, remaining);
            let used = committed.len();
            if !tree.is_linear {
                engine.compact_tree_state(pos, &path_nodes)?;
            }
            total_verify_ms += t1.elapsed().as_secs_f64() * 1000.0;

            for &pn in &path_nodes {
                history.push(tree.tokens[pn]);
            }
            generated.extend_from_slice(&committed);
            cur = committed[used - 1];
            total_accepted += used - 1;
            rounds += 1;

            let finished = end_tokens.contains(&cur) || generated.len() >= gen_count;
            if !finished {
                let t2 = Instant::now();
                df.inject(&engine, pos, used)?;
                total_inject_ms += t2.elapsed().as_secs_f64() * 1000.0;
            }
            pos += used;
            if !finished {
                let _ = fallback.observe(used, r_start.elapsed().as_secs_f64() * 1000.0, pos);
            }
        }
        fallback_triggered = fallback.ever_triggered();
    } else {
        while generated.len() < gen_count && !end_tokens.contains(&cur) {
            engine.forward_token(cur, pos, true)?;
            cur = engine.argmax()?;
            generated.push(cur);
            pos += 1;
        }
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let dec_n = generated.len().saturating_sub(1);
    let dec_tps = if decode_ms > 0.0 && dec_n > 0 {
        dec_n as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };

    println!(
        "{}",
        json!({
            "load_ms": load_ms,
            "prompt_n": prompt.len(),
            "prompt_ms": prompt_ms,
            "prompt_tok_s": prompt_tps,
            "generated_n": generated.len(),
            "decode_ms": decode_ms,
            "decode_tok_s": dec_tps,
            "dflash": engine.draft.is_some(),
            "rounds": rounds,
            "accepted": total_accepted,
            "propose_ms": total_propose_ms,
            "verify_ms": total_verify_ms,
            "inject_ms": total_inject_ms,
            "fallback": fallback_triggered,
            "generated": generated,
        })
    );
    Ok(())
}

impl MuseEngine {
    pub(crate) fn snapshot_kv(&self, tokens: &[u32]) -> Result<MuseKvSnapshot> {
        let t0 = Instant::now();
        let len = tokens.len();
        let kv_row_bytes = self.dims.kv * self.dims.head_dim * 2;
        let swa_copy_slots = if len <= self.dims.swa_window { len } else { self.swa_slots };
        let swa_bytes = swa_copy_slots * kv_row_bytes;
        let global_bytes = len * kv_row_bytes;
        let n_swa = self.layers.iter().filter(|l| l.is_swa).count();
        let n_glob = self.layers.len() - n_swa;
        let mut swa_layers: Vec<(Vec<u8>, Vec<u8>)> = (0..n_swa)
            .map(|_| (vec![0u8; swa_bytes], vec![0u8; swa_bytes]))
            .collect();
        let mut global_layers: Vec<(Vec<u8>, Vec<u8>)> = (0..n_glob)
            .map(|_| (vec![0u8; global_bytes], vec![0u8; global_bytes]))
            .collect();
        {
            let mut ops: Vec<(*mut c_void, &mut [u8])> = Vec::with_capacity(self.layers.len() * 2);
            let mut swa_it = swa_layers.iter_mut();
            let mut glob_it = global_layers.iter_mut();
            for layer in &self.layers {
                let (kb, vb) = if layer.is_swa {
                    swa_it.next().unwrap()
                } else {
                    glob_it.next().unwrap()
                };
                if !kb.is_empty() {
                    ops.push((layer.k_cache.ptr(), kb.as_mut_slice()));
                    ops.push((layer.v_cache.ptr(), vb.as_mut_slice()));
                }
            }
            self.hip.copy_d2h_batched(&mut ops)?;
        }
        let draft_ring = match &self.draft {
            Some(df) => Some(df.snapshot_ring(&self.hip, len)?),
            None => None,
        };
        let snap = MuseKvSnapshot {
            tokens: tokens.to_vec(),
            swa_layers,
            global_layers,
            draft_ring,
        };
        if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "KV_TIMING muse park tokens={} bytes={} pinned={} ms={:.3}",
                snap.tokens.len(),
                snap.bytes(),
                usize::from(QwenHip::pinned_kv_enabled()),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(snap)
    }

    pub(crate) fn restore_kv(&self, snap: &MuseKvSnapshot) -> Result<()> {
        let t0 = Instant::now();
        let mut ops: Vec<(*mut c_void, &[u8])> = Vec::with_capacity(self.layers.len() * 2);
        let mut si = 0usize;
        let mut gi = 0usize;
        for layer in &self.layers {
            let (kb, vb) = if layer.is_swa {
                let pair = &snap.swa_layers[si];
                si += 1;
                pair
            } else {
                let pair = &snap.global_layers[gi];
                gi += 1;
                pair
            };
            if !kb.is_empty() {
                ops.push((layer.k_cache.ptr(), kb.as_slice()));
                ops.push((layer.v_cache.ptr(), vb.as_slice()));
            }
        }
        self.hip.copy_h2d_batched(&ops)?;
        if let (Some(df), Some(ring)) = (&self.draft, &snap.draft_ring) {
            df.restore_ring(&self.hip, ring)?;
        }
        if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "KV_TIMING muse restore tokens={} bytes={} pinned={} ms={:.3}",
                snap.tokens.len(),
                snap.bytes(),
                usize::from(QwenHip::pinned_kv_enabled()),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }

    pub(crate) fn prefix_snapshot_bytes(&self, len: usize) -> usize {
        let kv_row_bytes = self.dims.kv * self.dims.head_dim * 2;
        let swa_slots = if len <= self.dims.swa_window { len } else { self.swa_slots };
        let n_swa = self.layers.iter().filter(|l| l.is_swa).count();
        let n_glob = self.layers.len() - n_swa;
        let mut total = n_swa * 2 * swa_slots * kv_row_bytes + n_glob * 2 * len * kv_row_bytes;
        if let Some(df) = &self.draft {
            let d_slots = len.min(df.window);
            total += df.layers.len() * 2 * d_slots * df.kv * df.head_dim * 2;
        }
        total
    }
}

pub(crate) struct MuseKvSnapshot {
    pub(crate) tokens: Vec<u32>,
    swa_layers: Vec<(Vec<u8>, Vec<u8>)>,
    global_layers: Vec<(Vec<u8>, Vec<u8>)>,
    draft_ring: Option<Vec<(Vec<u8>, Vec<u8>)>>,
}

impl MuseKvSnapshot {
    fn bytes(&self) -> usize {
        let sum = |v: &[(Vec<u8>, Vec<u8>)]| v.iter().map(|(k, vv)| k.len() + vv.len()).sum::<usize>();
        sum(&self.swa_layers)
            + sum(&self.global_layers)
            + self.draft_ring.as_ref().map_or(0, |r| sum(r))
    }
}

struct ParkedMuseSlot {
    snap: MuseKvSnapshot,
    mm_key: u64,
    hits: u64,
    last_used: u64,
}

/// Phase 1-H5: Multi-slot Host RAM Prefix Cache for Muse Glimmer 1.5 (0 extra GPU VRAM).
/// Preserves SWA & DFlash2 ring safety and enables instant TTFT across interleaved sessions
/// and shared system-prompt / tool-definition prefixes.
pub(crate) struct MusePrefixPool {
    max_slots: usize,
    ram_budget_bytes: usize,
    clock: u64,
    active_tokens: Vec<u32>,
    active_mm_key: u64,
    active_hits: u64,
    parked: Vec<ParkedMuseSlot>,
    disk: Option<crate::kv_disk_cache::KvDiskCache>,
    last_disk_tokens: Vec<u32>,
}

impl MusePrefixPool {
    #[allow(dead_code)]
    pub(crate) fn from_env() -> Self {
        Self::from_env_with_disk(None)
    }

    pub(crate) fn from_env_with_disk(disk: Option<crate::kv_disk_cache::KvDiskCache>) -> Self {
        let max_slots = std::env::var("MUSE_PREFIX_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        let ram_mib = std::env::var("MUSE_PREFIX_RAM_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2048)
            .clamp(128, 16384);
        Self {
            max_slots,
            ram_budget_bytes: ram_mib * 1024 * 1024,
            clock: 0,
            active_tokens: Vec::new(),
            active_mm_key: 0,
            active_hits: 0,
            parked: Vec::new(),
            disk,
            last_disk_tokens: Vec::new(),
        }
    }

    pub(crate) fn usable_prefix(
        cached: &[u32],
        prompt: &[u32],
        swa_window: usize,
        draft_window: Option<usize>,
    ) -> usize {
        let lcp = cached
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        if lcp == 0 {
            return 0;
        }
        let swa_safe = cached.len() <= swa_window
            || cached.len().saturating_sub(lcp) <= PREFILL_CHUNK;
        let draft_safe = draft_window.is_none_or(|dw| cached.len() == lcp || cached.len() <= dw);
        if swa_safe && draft_safe {
            lcp.min(prompt.len().saturating_sub(1))
        } else {
            0
        }
    }

    pub(crate) fn active_tokens_mut(&mut self) -> &mut Vec<u32> {
        &mut self.active_tokens
    }

    pub(crate) fn invalidate_active(&mut self) {
        self.active_tokens.clear();
        self.active_hits = 0;
    }

    fn parked_bytes(&self) -> usize {
        self.parked.iter().map(|p| p.snap.bytes()).sum()
    }

    fn encode_muse_disk(snap: &MuseKvSnapshot) -> crate::kv_disk_cache::DiskKvEntry {
        let mut live_mutable = Vec::with_capacity(12);
        live_mutable.extend_from_slice(&(snap.swa_layers.len() as u32).to_le_bytes());
        live_mutable.extend_from_slice(&(snap.global_layers.len() as u32).to_le_bytes());
        let d_count = snap.draft_ring.as_ref().map_or(0u32, |r| r.len() as u32);
        live_mutable.extend_from_slice(&d_count.to_le_bytes());
        let mut kv_slices = Vec::with_capacity(
            (snap.swa_layers.len() + snap.global_layers.len() + d_count as usize) * 2,
        );
        for (k, v) in &snap.swa_layers {
            kv_slices.push(k.clone());
            kv_slices.push(v.clone());
        }
        for (k, v) in &snap.global_layers {
            kv_slices.push(k.clone());
            kv_slices.push(v.clone());
        }
        if let Some(ring) = &snap.draft_ring {
            for (k, v) in ring {
                kv_slices.push(k.clone());
                kv_slices.push(v.clone());
            }
        }
        crate::kv_disk_cache::DiskKvEntry {
            tokens: snap.tokens.clone(),
            checkpoint: 0,
            live_mutable,
            checkpoint_mutable: None,
            kv_slices,
            live_dflash: None,
        }
    }

    fn decode_muse_disk(entry: crate::kv_disk_cache::DiskKvEntry) -> Option<MuseKvSnapshot> {
        if entry.live_mutable.len() != 12 {
            return None;
        }
        let n_swa = u32::from_le_bytes(entry.live_mutable[0..4].try_into().ok()?) as usize;
        let n_glob = u32::from_le_bytes(entry.live_mutable[4..8].try_into().ok()?) as usize;
        let n_df = u32::from_le_bytes(entry.live_mutable[8..12].try_into().ok()?) as usize;
        if entry.kv_slices.len() != (n_swa + n_glob + n_df) * 2 {
            return None;
        }
        let mut it = entry.kv_slices.into_iter();
        let mut take_pairs = |n: usize| -> Option<Vec<(Vec<u8>, Vec<u8>)>> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push((it.next()?, it.next()?));
            }
            Some(out)
        };
        let swa_layers = take_pairs(n_swa)?;
        let global_layers = take_pairs(n_glob)?;
        let draft_ring = if n_df > 0 { Some(take_pairs(n_df)?) } else { None };
        Some(MuseKvSnapshot {
            tokens: entry.tokens,
            swa_layers,
            global_layers,
            draft_ring,
        })
    }

    fn persist_snap_to_disk(&self, snap: &MuseKvSnapshot) {
        let Some(disk) = &self.disk else { return };
        if snap.tokens.len() < disk.min_tokens() {
            return;
        }
        let t0 = std::time::Instant::now();
        let entry = Self::encode_muse_disk(snap);
        match disk.save(&entry) {
            Ok(()) => eprintln!(
                "Muse disk KV saved: {} tokens ({:.1} MiB) in {:.1} ms",
                snap.tokens.len(),
                snap.bytes() as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64() * 1000.0
            ),
            Err(e) => eprintln!("Muse disk KV save skipped: {e}"),
        }
    }

    pub(crate) fn maybe_persist_active(&mut self, engine: &MuseEngine) {
        if self.active_mm_key != 0 {
            return;
        }
        let Some(disk) = &self.disk else { return };
        let n = self.active_tokens.len();
        if n < disk.min_tokens() {
            return;
        }
        let same_prefix = !self.last_disk_tokens.is_empty()
            && self.active_tokens.starts_with(&self.last_disk_tokens);
        if same_prefix && n.saturating_sub(self.last_disk_tokens.len()) < disk.min_tokens() {
            return;
        }
        match engine.snapshot_kv(&self.active_tokens) {
            Ok(snap) => {
                self.persist_snap_to_disk(&snap);
                self.last_disk_tokens = self.active_tokens.clone();
            }
            Err(e) => eprintln!("Muse disk KV persist skipped: {e}"),
        }
    }

    pub(crate) fn flush_active_to_disk(&self, engine: &MuseEngine) {
        if self.active_mm_key != 0 {
            return;
        }
        let Some(disk) = &self.disk else { return };
        if self.active_tokens.len() < disk.min_tokens() {
            return;
        }
        match engine.snapshot_kv(&self.active_tokens) {
            Ok(snap) => self.persist_snap_to_disk(&snap),
            Err(e) => eprintln!("Muse disk KV flush skipped: {e}"),
        }
    }

    fn park_active(&mut self, engine: &MuseEngine) -> Result<()> {
        let want_disk = self.active_mm_key == 0
            && self
                .disk
                .as_ref()
                .is_some_and(|d| self.active_tokens.len() >= d.min_tokens());
        if (self.max_slots <= 1 && !want_disk) || self.active_tokens.len() < 32 {
            return Ok(());
        }
        if self
            .parked
            .iter()
            .any(|p| p.mm_key == self.active_mm_key && p.snap.tokens == self.active_tokens)
        {
            return Ok(());
        }
        let est_bytes = engine.prefix_snapshot_bytes(self.active_tokens.len());
        let fits_ram = self.max_slots > 1 && est_bytes > 0 && est_bytes <= self.ram_budget_bytes;
        if !fits_ram && !want_disk {
            return Ok(());
        }
        let snap = engine.snapshot_kv(&self.active_tokens)?;
        if want_disk {
            self.persist_snap_to_disk(&snap);
        }
        if !fits_ram {
            return Ok(());
        }
        let snap_bytes = snap.bytes();
        // Replace any shorter parked entry that is a strict prefix of this one (when within SWA window).
        if self.active_tokens.len() <= engine.dims.swa_window {
            let mmk = self.active_mm_key;
            self.parked.retain(|p| {
                !(p.mm_key == mmk
                    && self.active_tokens.len() > p.snap.tokens.len()
                    && self.active_tokens.starts_with(&p.snap.tokens))
            });
        }
        let max_parked = self.max_slots.saturating_sub(1);
        while !self.parked.is_empty()
            && (self.parked.len() >= max_parked || self.parked_bytes() + snap_bytes > self.ram_budget_bytes)
        {
            let victim = self
                .parked
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.hits > 1, e.snap.tokens.len() >= 128, e.last_used))
                .map(|(i, _)| i)
                .unwrap();
            self.parked.remove(victim);
        }
        if self.parked.len() < max_parked && self.parked_bytes() + snap_bytes <= self.ram_budget_bytes {
            self.clock += 1;
            self.parked.push(ParkedMuseSlot {
                snap,
                mm_key: self.active_mm_key,
                hits: self.active_hits,
                last_used: self.clock,
            });
        }
        Ok(())
    }

    /// Prepare GPU KV for `prompt_ids`, parking the active session if needed and restoring
    /// the best matching parked Host RAM snapshot when it yields a longer reusable prefix.
    /// Returns `cache_n` (number of prompt tokens already resident in GPU KV).
    pub(crate) fn checkout(&mut self, engine: &MuseEngine, prompt_ids: &[u32], mm_key: u64) -> Result<usize> {
        self.clock += 1;
        let swa_win = engine.dims.swa_window;
        let df_win = engine.draft.as_ref().map(|d| d.window);
        let active_usable = if self.active_mm_key == mm_key {
            Self::usable_prefix(&self.active_tokens, prompt_ids, swa_win, df_win)
        } else {
            0
        };
        let parked_best = self
            .parked
            .iter()
            .enumerate()
            .filter(|(_, e)| e.mm_key == mm_key)
            .map(|(i, e)| (i, Self::usable_prefix(&e.snap.tokens, prompt_ids, swa_win, df_win)))
            .filter(|&(_, u)| u > 0)
            .max_by_key(|&(_, u)| u);

        if let Some((idx, p_usable)) = parked_best {
            if p_usable > active_usable {
                self.park_active(engine)?;
                // Re-locate in case park_active modified indices (or find best again)
                let best_now = self
                    .parked
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.mm_key == mm_key)
                    .map(|(i, e)| (i, Self::usable_prefix(&e.snap.tokens, prompt_ids, swa_win, df_win)))
                    .max_by_key(|&(_, u)| u);
                if let Some((bi, bu)) = best_now {
                    if bu > 0 {
                        let _ = idx;
                        let snap_tokens = self.parked[bi].snap.tokens.clone();
                        let snap_hits = self.parked[bi].hits;
                        engine.restore_kv(&self.parked[bi].snap)?;
                        self.parked[bi].hits += 1;
                        self.parked[bi].last_used = self.clock;
                        self.active_tokens = snap_tokens;
                        self.active_mm_key = mm_key;
                        self.active_hits = snap_hits + 1;
                        return Ok(bu);
                    }
                }
            }
        }

        // Active GPU slot won over RAM (or RAM missed). Check Tier-3 NVMe disk cache if it beats active!
        if mm_key == 0 {
        if let Some(disk) = &self.disk {
            let t0 = std::time::Instant::now();
            if let Some((entry, d_usable, _)) = disk.load_best(|toks, _, _| {
                let u = Self::usable_prefix(toks, prompt_ids, swa_win, df_win);
                (u > active_usable).then_some((u, false))
            }) {
                if let Some(snap) = Self::decode_muse_disk(entry) {
                    if self.active_tokens.len().saturating_sub(active_usable) >= 32 {
                        self.park_active(engine)?;
                    }
                    let snap_tokens = snap.tokens.clone();
                    engine.restore_kv(&snap)?;
                    self.active_tokens = snap_tokens.clone();
                    self.active_mm_key = 0;
                    self.last_disk_tokens = snap_tokens;
                    self.active_hits = 1;
                    eprintln!(
                        "Muse disk KV hit: restored {d_usable} tokens in {:.1} ms",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                    return Ok(d_usable);
                }
            }
        }
        }

        // Active GPU slot won (or no parked slot beat it). If this request diverges significantly
        // from the active session, park the active session first so its KV isn't destroyed!
        if self.active_tokens.len().saturating_sub(active_usable) >= 32 {
            self.park_active(engine)?;
        }
        self.active_mm_key = mm_key;
        if active_usable > 0 {
            self.active_hits += 1;
        } else {
            self.active_hits = 0;
        }
        Ok(active_usable)
    }
}

#[cfg(test)]
mod tests {
    use super::MusePrefixPool;

    #[test]
    fn muse_swa_ring_slot_wraps_after_2048() {
        let win = 2048usize;
        assert_eq!(0 % win, 0);
        assert_eq!(2047 % win, 2047);
        assert_eq!(2048 % win, 0);
        assert_eq!(2050 % win, 2);
        let start = |pos: usize| if pos >= win { pos - win + 1 } else { 0 };
        assert_eq!(start(2047), 0);
        assert_eq!(start(2048), 1);
        assert_eq!(start(2050), 3);
    }

    #[test]
    fn muse_prefix_pool_usable_respects_swa_and_draft_windows() {
        let sys: Vec<u32> = (1..=500).collect();
        let mut sess_a = sys.clone();
        sess_a.extend(1000..1200);
        let mut sess_b = sys.clone();
        sess_b.extend(2000..2050);
        // Within SWA & draft window (2048): Session B reuses all 500 shared system tokens!
        assert_eq!(MusePrefixPool::usable_prefix(&sess_a, &sess_b, 2048, Some(2048)), 500);
        // Exact match leaves 1 token to evaluate for next-token logits.
        assert_eq!(MusePrefixPool::usable_prefix(&sess_a, &sess_a, 2048, Some(2048)), sess_a.len() - 1);
        // Beyond draft window with divergence is unsafe -> 0.
        let long_a: Vec<u32> = (1..=2500).collect();
        let mut long_b: Vec<u32> = (1..=2400).collect();
        long_b.extend(9000..9050);
        assert_eq!(MusePrefixPool::usable_prefix(&long_a, &long_b, 2048, Some(2048)), 0);
        // Beyond draft window with exact prefix continuation (lcp == cached.len()) is safe!
        let mut long_cont = long_a.clone();
        long_cont.extend(9000..9010);
        assert_eq!(MusePrefixPool::usable_prefix(&long_a, &long_cont, 2048, Some(2048)), 2500);
    }
}
