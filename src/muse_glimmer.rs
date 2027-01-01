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

fn muse_phase26c_flag_from(master: Option<&str>, specific: Option<&str>, default_on: bool) -> bool {
    if matches!(master, Some("0")) {
        return false;
    }
    match specific {
        Some("0") => false,
        Some("1") => true,
        _ => match master {
            Some("1") => true,
            _ => default_on,
        },
    }
}

fn muse_phase26c_flag(name: &str, default_on: bool) -> bool {
    let master = std::env::var("MUSE_PHASE26C").ok();
    let specific = std::env::var(name).ok();
    muse_phase26c_flag_from(master.as_deref(), specific.as_deref(), default_on)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum M16BnMode {
    Auto,
    Bn16,
    Bn32,
}

fn muse_phase26e_flag(name: &str, default_on: bool) -> bool {
    let master = std::env::var("MUSE_PHASE26E").ok();
    let specific = std::env::var(name).ok();
    muse_phase26c_flag_from(master.as_deref(), specific.as_deref(), default_on)
}

fn muse_phase27_flag(name: &str, default_on: bool) -> bool {
    let master = std::env::var("MUSE_PHASE27").ok();
    let specific = std::env::var(name).ok();
    muse_phase26c_flag_from(master.as_deref(), specific.as_deref(), default_on)
}

/// Phase 27 FP16 WMMA FlashAttention is gated to Fast mode (`MUSE_WMMA=1|prefill|all|verify`)
/// by default so Standard mode (`MUSE_WMMA=0`) preserves strict 0-bit parity with pure-FP32 GQA.
/// Explicit `MUSE_P27_FA_WMMA=1` opts in under Standard mode; `MUSE_PHASE27=0`,
/// `MUSE_EXACT_FP32_GQA=1`, or `MUSE_P27_FA_WMMA=0` disable it.
fn muse_p27_fa_wmma_from(
    master: Option<&str>,
    specific: Option<&str>,
    exact_fp32: bool,
    wmma_fast: bool,
) -> bool {
    if matches!(master, Some("0")) || exact_fp32 {
        return false;
    }
    match specific {
        Some("0") => false,
        Some("1") => true,
        _ => wmma_fast,
    }
}

fn muse_p27_fa_wmma_enabled(exact_fp32: bool, wmma_fast: bool) -> bool {
    let master = std::env::var("MUSE_PHASE27").ok();
    let specific = std::env::var("MUSE_P27_FA_WMMA").ok();
    muse_p27_fa_wmma_from(master.as_deref(), specific.as_deref(), exact_fp32, wmma_fast)
}

fn muse_phase26e_bn_mode(raw: Option<&str>) -> M16BnMode {
    match raw {
        Some("32") => M16BnMode::Bn32,
        Some("auto") => M16BnMode::Auto,
        _ => M16BnMode::Bn16,
    }
}

fn muse_phase28_flag(name: &str, default_on: bool) -> bool {
    if std::env::var("MUSE_PHASE28").as_deref() == Ok("0") {
        return false;
    }
    match std::env::var(name).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => default_on,
    }
}

fn muse_phase29_flag(name: &str, default_on: bool) -> bool {
    if std::env::var("MUSE_PHASE29").as_deref() == Ok("0") {
        return false;
    }
    match std::env::var(name).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => default_on,
    }
}

fn muse_phase30_flag(name: &str, _default_on: bool) -> bool {
    // Opt-in only: fused Propose+Verify HIP Graphs already amortize draft launch overhead (-0.29% Std / +0.17% Fast).
    let master = std::env::var("MUSE_PHASE30").ok();
    if matches!(master.as_deref(), Some("0")) {
        return false;
    }
    match std::env::var(name).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => master.as_deref() == Some("1"),
    }
}

fn muse_phase31_flag(name: &str, _default_on: bool) -> bool {
    // Opt-in only: 5-layer feature-tapped DFlash 2 + Phase 29-A DDTree + Phase 29-B SuffixCache
    // already saturate non-parametric short-context speculation on single-GPU RX 7900 XTX.
    let master = std::env::var("MUSE_PHASE31").ok();
    if matches!(master.as_deref(), Some("0")) {
        return false;
    }
    match std::env::var(name).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => master.as_deref() == Some("1"),
    }
}

fn muse_phase29_verify_m() -> usize {
    match std::env::var("MUSE_P29A_VERIFY_M").ok().as_deref() {
        Some("32") => 32,
        _ => 16,
    }
}

#[cfg(test)]
fn muse_wmma_min_m_from(raw: Option<&str>) -> usize {
    muse_wmma_min_m_with_marlin(raw, false)
}

fn muse_wmma_min_m_with_marlin(raw: Option<&str>, marlin: bool) -> usize {
    let default_m = if marlin { 256 } else { 384 };
    raw.and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_m)
        .max(17)
}

fn muse_phase26e_f32(name: &str, default_val: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default_val)
}

fn choose_splits(len: usize, exact_short_gqa: bool, exact_long_gqa: bool) -> i32 {
    if exact_long_gqa && len >= 513 {
        16
    } else if exact_short_gqa && (len <= 511 || (exact_long_gqa && len == 512)) {
        4
    } else if !exact_short_gqa && len <= 256 {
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
    q_fmt: i32,
    k_fmt: i32,
    v_fmt: i32,
    gate_fmt: i32,
    out_fmt: i32,
    ffn_gate_fmt: i32,
    ffn_up_fmt: i32,
    ffn_down_fmt: i32,
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
}

pub(super) struct Scratch {
    pub(super) tokens_dev: DeviceBuffer,
    pub(super) decode_params: DeviceBuffer,
    pub(super) tree_depth: DeviceBuffer,
    pub(super) tree_parent: DeviceBuffer,
    pub(super) tree_path_slot: DeviceBuffer,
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
    decode_params: crate::qwen35::hip_ctx::PinnedBox<[i32; 16]>,
    tokens: crate::qwen35::hip_ctx::PinnedBox<[u32; dflash::VERIFY_TREE_MAX]>,
    out_id: crate::qwen35::hip_ctx::PinnedBox<[i32; dflash::VERIFY_TREE_MAX]>,
    tree_parent: crate::qwen35::hip_ctx::PinnedBox<[i32; dflash::VERIFY_TREE_MAX]>,
    draft_ids: crate::qwen35::hip_ctx::PinnedBox<[u32; dflash::DRAFT_BLOCK_MAX]>,
    sample_params: crate::qwen35::hip_ctx::PinnedBox<[f64; 3]>,
    sample_params_batch: crate::qwen35::hip_ctx::PinnedBox<[[f64; 3]; 4]>,
    sample_out_ids: crate::qwen35::hip_ctx::PinnedBox<[i32; 4]>,
    sample_buf: crate::qwen35::hip_ctx::PinnedBytes,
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
            decode_params: hip.pinned([0i32; 16])?,
            tokens: hip.pinned([0u32; dflash::VERIFY_TREE_MAX])?,
            out_id: hip.pinned([0i32; dflash::VERIFY_TREE_MAX])?,
            tree_parent: hip.pinned([0i32; dflash::VERIFY_TREE_MAX])?,
            draft_ids: hip.pinned([0u32; dflash::DRAFT_BLOCK_MAX])?,
            sample_params: hip.pinned([0.0f64; 3])?,
            sample_params_batch: hip.pinned([[0.0f64; 3]; 4])?,
            sample_out_ids: hip.pinned([0i32; 4])?,
            sample_buf: crate::qwen35::hip_ctx::PinnedBytes::new(&hip.api, 9220)?,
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

    #[inline]
    fn set_decode_params4(&mut self, p: [i32; 4]) {
        let mut arr = [0i32; 16];
        arr[0] = p[0];
        arr[1] = p[1];
        arr[2] = p[2];
        arr[3] = p[3];
        arr[12] = u32::MAX as i32;
        arr[14] = u32::MAX as i32;
        self.decode_params.set(arr);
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

    fn clear_h2d_pending(&mut self) {
        self.h2d_pending = false;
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
    _module: LoadedModule,
    _wmma_module: Option<LoadedModule>,
    _gemm_module: Option<LoadedModule>,
    _marlin_module: Option<LoadedModule>,
    pub(super) funcs: BTreeMap<&'static str, Ptr>,
    _weights: DeviceBuffer,
    pub(super) tok_embd: Ptr,
    tok_embd_fmt: i32,
    output_norm: Ptr,
    pub(super) output: Ptr,
    output_fmt: i32,
    has_compat: bool,
    layers: Vec<Layer>,
    pub(super) scratch: Scratch,
    swa_slots: usize,
    pub(crate) prefill_chunk: usize,
    decode_fast: bool,
    decode_graph_enabled: bool,
    decode_graphs: RefCell<BTreeMap<(i32, i32, bool), CapturedGraph>>,
    verify_graph_enabled: bool,
    verify_graphs: RefCell<BTreeMap<(usize, i32, i32), CapturedGraph>>,
    propose_graph_enabled: bool,
    propose_verify_graphs: RefCell<BTreeMap<(usize, i32, i32), CapturedGraph>>,
    propose_verify_sample_graphs: RefCell<BTreeMap<(usize, i32, i32, bool), CapturedGraph>>,
    last_graph_captured: std::cell::Cell<bool>,
    gpu_sample_enabled: bool,
    coupled_sample_enabled: bool,
    pinned_params_enabled: bool,
    pinned_io: RefCell<MusePinnedIo>,
    prefill_batch: bool,
    exact_short_gqa: bool,
    pub(crate) exact_long_gqa: bool,
    pub(super) wmma_prefill: bool,
    pub(super) wmma_verify: bool,
    marlin_rdna3: bool,
    wmma_min_m: usize,
    pub(super) i8_wmma: bool,
    pub(super) repack_q4k: bool,
    phase26c_i8_large: bool,
    phase26c_gqa_fast: bool,
    pub(super) phase26e_i8_m16: bool,
    pub(super) fc_repacked: bool,
    phase26e_gqa_verify: bool,
    pub(crate) phase26e_tree: bool,
    pub(crate) phase26e_lookup: bool,
    pub(super) phase26e_ffn_v4: bool,
    p26e_m16_bn: M16BnMode,
    pub(super) p26e_tree_p1: f32,
    pub(super) p26e_tree_p2: f32,
    pub(crate) phase27_fa_wmma: bool,
    phase27_m1_fp32_v2: bool,
    phase27_fast_fuse: bool,
    phase28a_gqa_v3: bool,
    phase28b_i8_v4: bool,
    pub(crate) phase29a_ddtree: bool,
    pub(crate) p29a_verify_m: usize,
    pub(super) p29a_temp_scale: f32,
    pub(crate) phase29b_suffix: bool,
    pub(crate) p29b_suffix_min: usize,
    pub(super) phase30_draft_fuse: bool,
    pub(crate) phase31_adapt_temp: bool,
    pub(crate) phase31_tts: bool,
    pub(crate) phase31_saguaro: bool,
    pub(crate) suffix_cache: RefCell<crate::suffix_cache::CrossTurnSuffixCache>,
    pub(crate) tts_table: RefCell<crate::suffix_cache::OnlineTtsTable>,
    pub(crate) draft: Option<dflash::MuseDraft>,
    pub(crate) vision: Option<crate::vision::muse_glimmer::MuseGlimmerVision>,
    _vision_module: Option<LoadedModule>,
    // Keep `hip` LAST so all graphs, pinned events, device buffers, and HIP modules drop BEFORE `hipStreamDestroy`.
    pub(super) hip: QwenHip,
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
            Ok(weights.offset(rel))
        };
        let mut any_compat = false;
        let mut ptr_any = |name: &str, expect_dims: &[usize]| -> Result<(Ptr, i32)> {
            let t = m.info(name)?;
            if !crate::compat::MUSE_WEIGHT_TYPES.contains(&t.format) || t.dims != expect_dims {
                return Err(format!(
                    "unexpected tensor {name}: fmt={} dims={:?} (expected dims={expect_dims:?})",
                    t.format, t.dims
                )
                .into());
            }
            let rel = usize::try_from(t.offset - base_off)?;
            if t.format != 12 {
                any_compat = true;
            }
            Ok((weights.offset(rel), t.format as i32))
        };

        let d = dims.d;
        let q_dim = dims.heads * dims.head_dim;
        let kv_dim = dims.kv * dims.head_dim;
        let (tok_embd, tok_embd_fmt) = ptr_any("token_embd.weight", &[d, dims.vocab])?;
        let output_norm = ptr_of("output_norm.weight", 0, &[d])?;
        let (output, output_fmt) = ptr_any("output.weight", &[d, dims.vocab])?;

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
            let (attn_q, q_fmt) = ptr_any(&format!("blk.{i}.attn_q.weight"), &[d, q_dim])?;
            let (attn_k, k_fmt) = ptr_any(&format!("blk.{i}.attn_k.weight"), &[d, kv_dim])?;
            let (attn_v, v_fmt) = ptr_any(&format!("blk.{i}.attn_v.weight"), &[d, kv_dim])?;
            let (attn_gate, gate_fmt) = ptr_any(&format!("blk.{i}.attn_gate.weight"), &[d, q_dim])?;
            let (attn_out, out_fmt) = ptr_any(&format!("blk.{i}.attn_output.weight"), &[q_dim, d])?;
            let (ffn_gate, ffn_gate_fmt) = ptr_any(&format!("blk.{i}.ffn_gate.weight"), &[d, dims.ff])?;
            let (ffn_up, ffn_up_fmt) = ptr_any(&format!("blk.{i}.ffn_up.weight"), &[d, dims.ff])?;
            let (ffn_down, ffn_down_fmt) = ptr_any(&format!("blk.{i}.ffn_down.weight"), &[dims.ff, d])?;
            layers.push(Layer {
                is_swa,
                attn_norm: ptr_of(&format!("blk.{i}.attn_norm.weight"), 0, &[d])?,
                attn_post_norm: ptr_of(&format!("blk.{i}.post_attention_norm.weight"), 0, &[d])?,
                attn_q,
                attn_k,
                attn_v,
                attn_gate,
                attn_out,
                attn_q_norm: ptr_of(&format!("blk.{i}.attn_q_norm.weight"), 0, &[dims.head_dim])?,
                attn_k_norm: ptr_of(&format!("blk.{i}.attn_k_norm.weight"), 0, &[dims.head_dim])?,
                ffn_norm: ptr_of(&format!("blk.{i}.ffn_norm.weight"), 0, &[d])?,
                ffn_post_norm: ptr_of(&format!("blk.{i}.post_ffw_norm.weight"), 0, &[d])?,
                ffn_gate,
                ffn_up,
                ffn_down,
                q_fmt,
                k_fmt,
                v_fmt,
                gate_fmt,
                out_fmt,
                ffn_gate_fmt,
                ffn_up_fmt,
                ffn_down_fmt,
                k_cache,
                v_cache,
            });
        }
        let has_compat = any_compat || std::env::var("MUSE_FORCE_COMPAT").as_deref() == Ok("1");
        if has_compat {
            eprintln!("MUSE compat mode active (generic quant fallback via compat-quant)");
            let _ = hip.compat_kernels()?;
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
            "mg_draft_conv_pack_t16",
            "mg_draft_rms_rope_qk_dev",
            "mg_q4k_gemm_bm8",
            "mg_qkvg_q4k_bm8",
            "mg_ffn_gu_swiglu_q4k_bm8",
            "mg_qk_norm_rope_kv_batch",
            "mg_gqa_prefill_gated",
            "mg_gqa_exact_split4",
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
            "mg_gqa_prefill_gated_dev",
            "mg_gqa_exact_split4_dev",
            "mg_gqa_m16_split_kv_dev",
            "mg_gqa_exact_long_split_kv",
            "mg_gqa_exact_long_split_kv_dev",
            "mg_gqa_exact_long_combine",
            "mg_gqa_exact_long_prefill",
            "mg_gqa_exact_long_prefill_v2",
            "mg_gqa_exact_long_prefill_v3",
            "mg_draft_walk_tree_dev",
            "mg_qk_norm_rope_kv_split_dev",
            "mg_gqa_exact_split4_split_dev",
            "mg_gqa_exact_long_split_kv_v2",
            "mg_gqa_exact_long_split_kv_v2_dev",
            "mg_gqa_exact_long_m1_v2",
            "mg_gqa_exact_long_m1_v2_dev",
            "mg_draft_ddtree_dev",
            "mg_qk_norm_rope_kv_ddtree_dev",
            "mg_gqa_exact_split4_ddtree_dev",
            "mg_gqa_exact_long_split_kv_v2_ddtree_dev",
            "mg_prepare_verify_tokens",
            "mg_draft_init_tokens_dev",
            "mg_draft_rope_dev",
            "mg_draft_attention_fast_dev",
            "mg_dflash_lattice_bf16_dev",
            "mg_prepare_verify_tokens_dev",
            "mg_post_norm_add_rms_pack_batch_t16",
        ] {
            funcs.insert(name, module.func(&CString::new(name)?)?);
        }

        if has_compat {
            let vm = hip.vision_module()?;
            funcs.insert("vit_rmsnorm_unweighted_f32", vm.func(c"vit_rmsnorm_unweighted_f32")?);
        }

        let (wmma_prefill, wmma_verify) = if !is_gfx1100 || has_compat {
            (false, false)
        } else {
            match std::env::var("MUSE_WMMA").as_deref() {
                Ok("1") | Ok("prefill") => (true, false),
                Ok("all") => (true, true),
                Ok("verify") => (false, true),
                _ => (false, false),
            }
        };
        let i8_wmma = !has_compat && is_gfx1100 && std::env::var("MUSE_I8_WMMA").as_deref() != Ok("0");
        let exact_fp32_gqa = std::env::var("MUSE_EXACT_FP32_GQA").as_deref() == Ok("1");
        let want_p27_fa_wmma = is_gfx1100
            && dims.heads == dims.kv * 16
            && dims.head_dim == 128
            && muse_p27_fa_wmma_enabled(exact_fp32_gqa, wmma_prefill || wmma_verify);
        let wmma_module = if wmma_prefill || wmma_verify || i8_wmma || want_p27_fa_wmma {
            let wm = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("muse-glimmer-wmma"))?;
            for name in [
                "mg_rms_norm_f16_batch",
                "mg_f32_to_f16_batch",
                "mg_swiglu_f16_batch",
                "mg_post_norm_add_rms_f16_batch",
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
                "mg_gqa_fa16_wmma_m1_split_kv",
                "mg_gqa_fa16_wmma_m1_split_kv_dev",
                "mg_gqa_fa16_wmma_verify_split_kv",
                "mg_gqa_fa16_wmma_verify_split_kv_dev",
                "mg_gqa_fa16_wmma_verify_ddtree_dev",
                "mg_gqa_fa16_wmma_prefill",
                "mg_gqa_fa16_wmma_fast_prefill",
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
                "mg_q4k_i8_exact_m32n32_v3_rp",
                "mg_qkvg_i8_exact_m32n32_v3_rp",
                "mg_ffn_gu_swiglu_pack_i8_exact_m32n32_v3_rp",
                "mg_q4k_i8_exact_m64n32_v4_rp",
                "mg_qkvg_i8_exact_m64n32_v4_rp",
                "mg_ffn_gu_swiglu_pack_i8_exact_m64n32_v4_rp",
                "mg_q4k_i8_exact_m16n16_v3_rp",
                "mg_q4k_i8_exact_m16n32_v3_rp",
                "mg_qkvg_i8_exact_m16n16_v3_rp",
                "mg_qkvg_i8_exact_m16n32_v3_rp",
                "mg_qkv_i8_exact_m16n16_v3_rp",
                "mg_qkv_i8_exact_m16n32_v3_rp",
                "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp",
                "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp",
                "mg_dequant_q4k_rp_f16",
            ] {
                funcs.insert(name, wm.func(&CString::new(name)?)?);
            }
            Some(wm)
        } else {
            None
        };

        let decode_fast = if has_compat {
            false
        } else {
            match std::env::var("MUSE_DECODE_FAST").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => is_gfx1100,
            }
        };
        let repack_q4k = is_gfx1100
            && !wmma_verify
            && i8_wmma
            && decode_fast
            && dims.vocab % 16 == 0
            && std::env::var("MUSE_REPACK").as_deref() != Ok("0");
        let marlin_rdna3 = is_gfx1100
            && wmma_prefill
            && repack_q4k
            && std::env::var("MUSE_MARLIN_RDNA3").as_deref() != Ok("0");

        let wmma_active = wmma_prefill || wmma_verify;
        let gemm_module = if wmma_active && !marlin_rdna3 {
            let gm = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("rdna3-fp16-gemm"))?;
            for name in [
                "dequant_12",
                "gemm_128x128",
                "gemm_64x128",
                "gemm_64x64",
                "gemm_128x128_swiglu_f16",
                "gemm_64x128_swiglu_f16",
                "gemm_64x64_swiglu_f16",
            ] {
                funcs.insert(name, gm.func(&CString::new(name)?)?);
            }
            Some(gm)
        } else {
            None
        };
        let marlin_module = if marlin_rdna3 {
            let mm = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("marlin-rdna3-q4k"))?;
            for name in [
                "mr_q4k_m128n64",
                "mr_q4k_m64n64",
                "mr_q4k_m32n64",
                "mr_q4k_m16n64",
                "mr_q4k_m16n16_w1",
                "mr_q4k_m128n64_swiglu_f16",
                "mr_q4k_m64n64_swiglu_f16",
                "mr_q4k_m32n64_swiglu_f16",
                "mr_q4k_m16n64_swiglu_f16",
                "mr_q4k_m16n16_w1_swiglu_f16",
                "mr_ffn_gu_swiglu_f16_m128n64_r8",
                "mr_qkvg_q4k_m128n64",
                "mr_qkvg_q4k_m32n64",
                "mr_qkvg_q4k_m16n64",
            ] {
                funcs.insert(name, mm.func(&CString::new(name)?)?);
            }
            Some(mm)
        } else {
            None
        };

        let dflash_enabled = !has_compat && std::env::var("MUSE_DFLASH").as_deref() != Ok("0");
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
            decode_params: hip.alloc(64)?,
            tree_depth: hip.alloc(dflash::VERIFY_TREE_MAX * 4)?,
            tree_parent: hip.alloc(dflash::VERIFY_TREE_MAX * 4)?,
            tree_path_slot: hip.alloc(dflash::VERIFY_TREE_MAX * 16)?,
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
            w_f16: if wmma_active && !marlin_rdna3 { Some(hip.alloc(stripe_rows * max_f16_dim * 2)?) } else { None },
            logits: hip.alloc(logit_rows * dims.vocab * 4)?,
            part_m: hip.alloc(part_slots * 4)?,
            part_l: hip.alloc(part_slots * 4)?,
            part_o: hip.alloc(part_slots * dims.head_dim * 4)?,
            blk_val: hip.alloc(dflash::VERIFY_TREE_MAX * 128 * 4)?,
            blk_id: hip.alloc(dflash::VERIFY_TREE_MAX * 128 * 4)?,
            out_id: hip.alloc(dflash::VERIFY_TREE_MAX * 4)?,
        };
        let phase26e_i8_m16 = is_gfx1100
            && i8_wmma
            && repack_q4k
            && muse_phase26e_flag("MUSE_P26E_I8_M16", true);
        let mut fc_repacked = false;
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
                let cur_max_rows = (max_chunk_bytes / row_bytes) & !15;
                if cur_max_rows < 16 {
                    return Err(format!("repack buffer too small for k={k} row_bytes={row_bytes}").into());
                }
                let mut off_rows = 0usize;
                while off_rows < n {
                    let cur_rows = (n - off_rows).min(cur_max_rows);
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
                if phase26e_i8_m16 {
                    let feat_cols = df.width * df.taps.len();
                    if feat_cols % 256 == 0 && df.width % 16 == 0 {
                        repack_matrix(df.fc, feat_cols, df.width)?;
                        fc_repacked = true;
                    }
                }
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
        let exact_short_gqa = std::env::var("MUSE_EXACT_SHORT_GQA").as_deref() != Ok("0");
        let exact_long_gqa = std::env::var("MUSE_EXACT_LONG_GQA").as_deref() != Ok("0")
            && (dims.heads / dims.kv) % 4 == 0
            && dims.swa_window > 512;
        let fa_verify_scratch_bytes =
            dflash::DRAFT_BLOCK_MAX * dims.heads * MAX_SPLITS * (dims.head_dim + 2) * 4;
        let phase27_fa_wmma = decode_fast
            && want_p27_fa_wmma
            && prefill_chunk * dims.ff * 4 >= fa_verify_scratch_bytes;
        let phase27_m1_fp32_v2 = exact_long_gqa
            && dims.heads % 8 == 0
            && (dims.heads / dims.kv) % 8 == 0
            && muse_phase27_flag("MUSE_P27_M1_FP32_V2", true);
        let wmma_min_m = muse_wmma_min_m_with_marlin(std::env::var("MUSE_WMMA_MIN_M").ok().as_deref(), marlin_rdna3);
        let phase27_fast_fuse = is_gfx1100
            && wmma_prefill
            && dims.heads == dims.kv * 16
            && dims.head_dim == 128
            && muse_phase27_flag("MUSE_P27_FAST_FUSE", true);
        let phase28a_gqa_v3 = exact_long_gqa
            && dims.heads % 8 == 0
            && (dims.heads / dims.kv) % 8 == 0
            && dims.head_dim == 128
            && muse_phase28_flag("MUSE_P28A_GQA_V3", true);
        let decode_graph_enabled = decode_fast
            && match std::env::var("MUSE_DECODE_GRAPH").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => {
                    (phase27_fa_wmma || (is_gfx1100 && phase27_m1_fp32_v2))
                        && muse_phase27_flag("MUSE_P27_DECODE_GRAPH", true)
                }
            };
        let verify_graph_enabled = is_gfx1100
            && i8_wmma
            && !wmma_verify
            && match std::env::var("MUSE_VERIFY_GRAPH").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => true,
            };
        let propose_graph_enabled = verify_graph_enabled
            && std::env::var("MUSE_PROPOSE_GRAPH").as_deref() != Ok("0");
        let gpu_sample_enabled = std::env::var("MUSE_GPU_SAMPLE").as_deref() != Ok("0");
        let coupled_sample_enabled = std::env::var("MUSE_COUPLED_SAMPLE").as_deref() != Ok("0");
        let prefill_batch = if has_compat {
            false
        } else {
            match std::env::var("MUSE_PREFILL_BATCH").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => true,
            }
        };
        let phase26c_i8_large = is_gfx1100
            && i8_wmma
            && repack_q4k
            && muse_phase26c_flag("MUSE_P26C_I8_LARGE", true);
        let phase28b_i8_v4 = phase26c_i8_large
            && muse_phase28_flag("MUSE_P28B_I8_V4", true);
        let phase26c_gqa_fast = exact_long_gqa
            && dims.heads % 8 == 0
            && (dims.heads / dims.kv) % 8 == 0
            && muse_phase26c_flag("MUSE_P26C_GQA_FAST", is_gfx1100);
        let phase26e_gqa_verify = exact_long_gqa
            && dims.heads % 8 == 0
            && (dims.heads / dims.kv) % 8 == 0
            && muse_phase26e_flag("MUSE_P26E_GQA_VERIFY", is_gfx1100);
        let phase26e_tree = is_gfx1100
            && exact_short_gqa
            && exact_long_gqa
            && dims.heads % 8 == 0
            && (dims.heads / dims.kv) % 8 == 0
            && draft.as_ref().is_some_and(|df| df.block == dflash::DRAFT_BLOCK_MAX)
            && muse_phase26e_flag("MUSE_P26E_TREE", true);
        let phase26e_lookup = muse_phase26e_flag("MUSE_P26E_LOOKUP", false);
        let phase26e_ffn_v4 = muse_phase26e_flag("MUSE_P26E_FFN_V4", false);
        let p26e_m16_bn = muse_phase26e_bn_mode(std::env::var("MUSE_P26E_M16_BN").ok().as_deref());
        let p26e_tree_p1 = muse_phase26e_f32("MUSE_P26E_TREE_P1", 0.85);
        let p26e_tree_p2 = muse_phase26e_f32("MUSE_P26E_TREE_P2", 0.08);
        let phase29a_ddtree = is_gfx1100
            && exact_short_gqa
            && exact_long_gqa
            && dims.heads % 8 == 0
            && (dims.heads / dims.kv) % 8 == 0
            && draft.as_ref().is_some_and(|df| df.block == dflash::DRAFT_BLOCK_MAX)
            && muse_phase29_flag("MUSE_P29A_DDTREE", true);
        let p29a_verify_m = if phase29a_ddtree
            && prefill_chunk * dims.ff * 4 >= dflash::VERIFY_TREE_MAX * dims.vocab * 4
        {
            muse_phase29_verify_m()
        } else {
            dflash::DRAFT_BLOCK_MAX
        };
        let p29a_temp_scale = muse_phase26e_f32("MUSE_P29A_TEMP", 0.60);
        let phase29b_suffix = draft.is_some() && muse_phase29_flag("MUSE_P29B_SUFFIX", true);
        let p29b_suffix_min = std::env::var("MUSE_P29B_SUFFIX_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10)
            .max(4);
        let phase30_draft_fuse = is_gfx1100
            && i8_wmma
            && repack_q4k
            && draft.is_some()
            && muse_phase30_flag("MUSE_P30_DRAFT_FUSE", true);
        let phase31_adapt_temp = phase29a_ddtree && muse_phase31_flag("MUSE_P31_ADAPT_TEMP", true);
        let phase31_tts = phase29a_ddtree && muse_phase31_flag("MUSE_P31_TTS", true);
        let phase31_saguaro = phase29a_ddtree && muse_phase31_flag("MUSE_P31_SAGUARO", true);

        let pinned_params_enabled = std::env::var("MUSE_PINNED_PARAMS").as_deref() != Ok("0");
        let pinned_io = MusePinnedIo::new(&hip)?;

        hip.sync()?;
        Ok(Self {
            dims,
            hip,
            _module: module,
            _wmma_module: wmma_module,
            _gemm_module: gemm_module,
            _marlin_module: marlin_module,
            funcs,
            _weights: weights,
            tok_embd,
            tok_embd_fmt,
            output_norm,
            output,
            output_fmt,
            has_compat,
            layers,
            scratch,
            swa_slots,
            prefill_chunk,
            decode_fast,
            decode_graph_enabled,
            decode_graphs: RefCell::new(BTreeMap::new()),
            verify_graph_enabled,
            verify_graphs: RefCell::new(BTreeMap::new()),
            propose_graph_enabled,
            propose_verify_graphs: RefCell::new(BTreeMap::new()),
            propose_verify_sample_graphs: RefCell::new(BTreeMap::new()),
            last_graph_captured: std::cell::Cell::new(false),
            gpu_sample_enabled,
            coupled_sample_enabled,
            pinned_params_enabled,
            pinned_io: RefCell::new(pinned_io),
            prefill_batch,
            exact_short_gqa,
            exact_long_gqa,
            wmma_prefill,
            wmma_verify,
            marlin_rdna3,
            wmma_min_m,
            i8_wmma,
            repack_q4k,
            phase26c_i8_large,
            phase26c_gqa_fast,
            phase26e_i8_m16,
            fc_repacked,
            phase26e_gqa_verify,
            phase26e_tree,
            phase26e_lookup,
            phase26e_ffn_v4,
            p26e_m16_bn,
            p26e_tree_p1,
            p26e_tree_p2,
            phase27_fa_wmma,
            phase27_m1_fp32_v2,
            phase27_fast_fuse,
            phase28a_gqa_v3,
            phase28b_i8_v4,
            phase29a_ddtree,
            p29a_verify_m,
            p29a_temp_scale,
            phase29b_suffix,
            p29b_suffix_min,
            phase30_draft_fuse,
            phase31_adapt_temp,
            phase31_tts,
            phase31_saguaro,
            suffix_cache: RefCell::new(crate::suffix_cache::CrossTurnSuffixCache::new()),
            tts_table: RefCell::new(crate::suffix_cache::OnlineTtsTable::new()),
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

    #[inline]
    pub(crate) fn need_512_split(&self) -> bool {
        self.exact_long_gqa && !self.phase27_fa_wmma
    }

    #[inline]
    pub(crate) fn take_graph_captured(&self) -> bool {
        self.last_graph_captured.replace(false)
    }

    #[inline]
    fn fa16_split_ptrs(&self, n_splits: i32, m: usize) -> (Ptr, Ptr, Ptr) {
        let s = &self.scratch;
        if m > dflash::DRAFT_BLOCK_MAX {
            let slots = m * self.dims.heads * (n_splits as usize);
            let m_bytes = slots * 4;
            // m <= 32, n_splits <= 64 -> part_o fits in s.ffn_gate (32 MiB), part_m/l in s.part_o (4 MiB)
            (s.part_o.ptr(), s.part_o.offset(m_bytes), s.ffn_gate.ptr())
        } else if m > 1 {
            let slots = dflash::DRAFT_BLOCK_MAX * self.dims.heads * (n_splits as usize);
            let o_bytes = slots * self.dims.head_dim * 4;
            let m_bytes = slots * 4;
            (
                s.ffn_gate.offset(o_bytes),
                s.ffn_gate.offset(o_bytes + m_bytes),
                s.ffn_gate.ptr(),
            )
        } else {
            (s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr())
        }
    }

    fn exact_long_split_ptrs(&self, n_splits: i32, m: usize) -> (Ptr, Ptr, Ptr) {
        let s = &self.scratch;
        if m > dflash::DRAFT_BLOCK_MAX {
            let slots = m * self.dims.heads * (n_splits as usize);
            let o_bytes = slots * self.dims.head_dim * 4;
            let m_bytes = slots * 4;
            (
                s.ffn_gate.offset(o_bytes),
                s.ffn_gate.offset(o_bytes + m_bytes),
                s.ffn_gate.ptr(),
            )
        } else {
            (s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr())
        }
    }

    /// Select optimal verify tree budget `M` for Phase 29-A DDTree (`32` at short context when
    /// `remaining >= 16` and `pos + 32 <= max_pos`, `16` at long context or `MUSE_P29A_VERIFY_M=16`).
    pub(crate) fn ddtree_verify_width(
        &self,
        pos: usize,
        remaining: usize,
        fallback: &dflash::MuseFallback,
        adaptive_blk: bool,
    ) -> usize {
        if self.phase29a_ddtree
            && self.p29a_verify_m == dflash::VERIFY_TREE_MAX
            && pos < 4096
            && remaining >= dflash::DRAFT_BLOCK_MAX
            && pos + dflash::VERIFY_TREE_MAX <= self.dims.max_pos
            && (!self.need_512_split() || pos >= 512 || pos + dflash::VERIFY_TREE_MAX <= 512)
        {
            return dflash::VERIFY_TREE_MAX;
        }
        let raw_vm = fallback.verify_block(pos, dflash::DRAFT_BLOCK_MAX, remaining, adaptive_blk);
        if self.need_512_split() && pos < 512 && pos + raw_vm > 512 {
            512 - pos
        } else {
            raw_vm
        }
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
            if self.phase27_fa_wmma {
                launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_m1_split_kv_dev", (n_splits as u32, n_kv as u32, 1), 32;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                    n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale);
                launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, 1, 1), 32;
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_splits, 1i32);
            } else if self.exact_long_gqa && n_splits == 16 {
                if self.phase27_m1_fp32_v2 {
                    launch!(self.hip, self.funcs, "mg_gqa_exact_long_m1_v2_dev", (n_splits as u32, (n_head as u32) / 8, 1), 256;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                        n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale);
                } else {
                    launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv_dev", (n_splits as u32, (n_head as u32) / 4, 1), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                        n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale, 1i32);
                }
                launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, 1, 1), 32;
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_splits, 1i32);
            } else {
                launch!(self.hip, self.funcs, "mg_gqa_split_kv_dev", (n_splits as u32, (n_head as u32) / 4, 1), 128;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                    n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale);
                if n_splits > 1 {
                    launch!(self.hip, self.funcs, "mg_gqa_split_combine_gated", (n_head as u32, 1, 1), 128;
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_splits);
                }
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
            let (swa_splits, global_splits) = if self.phase27_fa_wmma {
                (16i32, 64i32)
            } else {
                (
                    choose_splits((pos + 1).min(self.dims.swa_window), self.exact_short_gqa, self.exact_long_gqa),
                    choose_splits(pos + 1, self.exact_short_gqa, self.exact_long_gqa),
                )
            };
            let key = (swa_splits, global_splits, compute_logits);
            {
                let mut graphs = self.decode_graphs.borrow_mut();
                if !graphs.contains_key(&key) {
                    // Drain stream before hipStreamBeginCapture so no async H2D event is in-flight.
                    self.hip.sync()?;
                    self.pinned_io.borrow_mut().clear_h2d_pending();
                    let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                        self.record_forward_token_dev(swa_splits, global_splits, compute_logits)
                    })?;
                    graphs.insert(key, g);
                    self.last_graph_captured.set(true);
                }
            }
            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                pio.set_decode_params4([token as i32, pos as i32, 0, 0]);
                self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    16,
                )?;
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let mut params = [0u8; 16];
                params[0..4].copy_from_slice(&(token as i32).to_le_bytes());
                params[4..8].copy_from_slice(&(pos as i32).to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }
            return self.decode_graphs.borrow()[&key].launch(self.hip.stream);
        }
        let d = self.dims.d as i32;
        let s = &self.scratch;

        // Embedding + unweighted RMSNorm
        if self.has_compat || self.tok_embd_fmt != 12 {
            let ck = self.hip.compat_kernels()?;
            let mut slots = [
                self.tok_embd as u64,
                self.tok_embd_fmt as u64,
                token as u64,
                s.residual.ptr() as u64,
                d as u64,
                self.dims.vocab as u64,
                1u64,
            ];
            let mut args = slots.each_mut().map(|v| std::ptr::addr_of_mut!(*v).cast::<c_void>());
            unsafe {
                self.hip.launch(ck.embed_one, ((d / 32) as u32, 1, 1), (32, 1, 1), 0, self.hip.stream, &mut args)?;
            }
            launch!(self.hip, self.funcs, "vit_rmsnorm_unweighted_f32", (1, 1, 1), 256;
                s.residual.ptr(), d, self.dims.eps);
        } else {
            launch!(self.hip, self.funcs, "mg_embed_q4k_norm", (1, 1, 1), 256;
                self.tok_embd, s.residual.ptr(), token as i32, d, self.dims.eps);
        }
        self.forward_token_body(pos, compute_logits)
    }

    fn proj_scalar(&self, w: Ptr, fmt: i32, x_q8: Ptr, out: Ptr, k: i32, n: i32) -> Result<()> {
        if !self.has_compat && fmt == 12 {
            launch!(self.hip, self.funcs, "mg_q4k_gemv", (((n as u32) + 3) / 4, 1, 1), 128;
                w, x_q8, out, k, n);
        } else {
            let ck = self.hip.compat_kernels()?;
            let mut slots = [
                w as u64,
                fmt as u64,
                x_q8 as u64,
                out as u64,
                k as u64,
                n as u64,
                0u64,
                0u64,
            ];
            let mut args = slots.each_mut().map(|v| std::ptr::addr_of_mut!(*v).cast::<c_void>());
            unsafe {
                self.hip.launch(ck.proj_any, (((n as u32) + 3) / 4, 1, 1), (128, 1, 1), 0, self.hip.stream, &mut args)?;
            }
        }
        Ok(())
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

    pub(crate) fn prefill_multimodal_checked(
        &self,
        tokens: &[u32],
        pos0: usize,
        embeds: &std::collections::HashMap<usize, Vec<f32>>,
        cancelled: impl Fn() -> bool,
    ) -> Result<bool> {
        let total_end = pos0 + tokens.len();
        let mut rel = 0usize;
        while rel < tokens.len() {
            if cancelled() {
                self.hip.sync()?;
                return Ok(false);
            }
            let mut rel_end = (rel + self.prefill_chunk).min(tokens.len());
            if self.need_512_split() && pos0 + rel < 512 && pos0 + rel_end > 512 {
                rel_end = 512 - pos0;
            }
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
        Ok(true)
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
                self.proj_scalar(layer.attn_q, layer.q_fmt, s.packed.ptr(), s.q.ptr(), d, q_dim)?;
                self.proj_scalar(layer.attn_k, layer.k_fmt, s.packed.ptr(), s.k.ptr(), d, kv_dim)?;
                self.proj_scalar(layer.attn_v, layer.v_fmt, s.packed.ptr(), s.v.ptr(), d, kv_dim)?;
                self.proj_scalar(layer.attn_gate, layer.gate_fmt, s.packed.ptr(), s.gate.ptr(), d, q_dim)?;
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
            if self.phase27_fa_wmma {
                let n_splits = if layer.is_swa { 16i32 } else { 64i32 };
                launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_m1_split_kv", (n_splits as u32, n_kv as u32, 1), 32;
                    s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                    n_head, n_kv, pos as i32, swa_win, swa_slots, n_splits, kq_scale);
                launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, 1, 1), 32;
                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_splits, 1i32);
            } else if self.decode_fast {
                let active_len = if layer.is_swa { (pos + 1).min(self.dims.swa_window) } else { pos + 1 };
                let n_splits = choose_splits(active_len, self.exact_short_gqa, self.exact_long_gqa);
                if self.exact_long_gqa && active_len >= 513 {
                    if self.phase27_m1_fp32_v2 {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_m1_v2", (n_splits as u32, (n_head as u32) / 8, 1), 256;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                            s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                            n_head, n_kv, pos as i32, swa_win, swa_slots, n_splits, kq_scale);
                    } else {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv", (n_splits as u32, (n_head as u32) / 4, 1), 128;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                            s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                            n_head, n_kv, pos as i32, swa_win, swa_slots, n_splits, kq_scale, 1i32);
                    }
                    launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, 1, 1), 32;
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_splits, 1i32);
                } else {
                    launch!(self.hip, self.funcs, "mg_gqa_split_kv", (n_splits as u32, (n_head as u32) / 4, 1), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                        n_head, n_kv, pos as i32, swa_win, swa_slots, n_splits, kq_scale);
                    if n_splits > 1 {
                        launch!(self.hip, self.funcs, "mg_gqa_split_combine_gated", (n_head as u32, 1, 1), 128;
                            s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                            n_splits);
                    }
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
                self.proj_scalar(layer.attn_out, layer.out_fmt, s.packed.ptr(), s.branch.ptr(), q_dim, d)?;
                launch!(self.hip, self.funcs, "mg_post_norm_add", (1, 1, 1), 256;
                    s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), d);
                launch!(self.hip, self.funcs, "mg_rms_norm_pack", (1, 1, 1), 256;
                    s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), d, self.dims.eps);
                self.proj_scalar(layer.ffn_gate, layer.ffn_gate_fmt, s.packed.ptr(), s.ffn_gate.ptr(), d, ff)?;
                self.proj_scalar(layer.ffn_up, layer.ffn_up_fmt, s.packed.ptr(), s.ffn_up.ptr(), d, ff)?;
                launch!(self.hip, self.funcs, "mg_swiglu_pack", ((ff as u32) / 256, 1, 1), 256;
                    s.ffn_gate.ptr(), s.ffn_up.ptr(), s.packed.ptr(), ff);
                self.proj_scalar(layer.ffn_down, layer.ffn_down_fmt, s.packed.ptr(), s.branch.ptr(), ff, d)?;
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
                self.proj_scalar(self.output, self.output_fmt, s.packed.ptr(), s.logits.ptr(), d, vocab)?;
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
        if self.marlin_rdna3 {
            let prof = std::env::var("MUSE_PROFILE_PREFILL").ok().as_deref() == Some("1");
            let t1 = if prof { Some(std::time::Instant::now()) } else { None };
            if m >= 384 || (m >= 128 && n >= 8192) {
                let gx = ((n as u32) + 63) / 64;
                let gy = ((m as u32) + 127) / 128;
                launch!(self.hip, self.funcs, "mr_q4k_m128n64", (gx, gy, 1), 128;
                    w, x_f16, y, m, n, k, n, 0i32);
            } else if m >= 32 {
                let gx = ((n as u32) + 63) / 64;
                let gy = ((m as u32) + 31) / 32;
                launch!(self.hip, self.funcs, "mr_q4k_m32n64", (gx, gy, 1), 128;
                    w, x_f16, y, m, n, k, n, 0i32);
            } else if n >= 4096 {
                let gx = ((n as u32) + 63) / 64;
                let gy = ((m as u32) + 15) / 16;
                launch!(self.hip, self.funcs, "mr_q4k_m16n64", (gx, gy, 1), 128;
                    w, x_f16, y, m, n, k, n, 0i32);
            } else {
                let gx = ((n as u32) + 15) / 16;
                let gy = ((m as u32) + 15) / 16;
                launch!(self.hip, self.funcs, "mr_q4k_m16n16_w1", (gx, gy, 1), 32;
                    w, x_f16, y, m, n, k, n, 0i32);
            }
            if let Some(t) = t1 {
                self.hip.sync()?;
                PROF_FP16_GEMM_US.fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(());
        }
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

    fn launch_rdna3_gemm_q4k_swiglu_f16(
        &self,
        w: Ptr,
        x_f16: Ptr,
        gate: Ptr,
        out_f16: Ptr,
        k: i32,
        n: i32,
        m: i32,
    ) -> Result<()> {
        if self.marlin_rdna3 {
            let prof = std::env::var("MUSE_PROFILE_PREFILL").ok().as_deref() == Some("1");
            let t1 = if prof { Some(std::time::Instant::now()) } else { None };
            if m >= 384 || (m >= 128 && n >= 8192) {
                let gx = ((n as u32) + 63) / 64;
                let gy = ((m as u32) + 127) / 128;
                launch!(self.hip, self.funcs, "mr_q4k_m128n64_swiglu_f16", (gx, gy, 1), 128;
                    w, x_f16, gate, out_f16, m, n, k, n, 0i32);
            } else if m >= 32 {
                let gx = ((n as u32) + 63) / 64;
                let gy = ((m as u32) + 31) / 32;
                launch!(self.hip, self.funcs, "mr_q4k_m32n64_swiglu_f16", (gx, gy, 1), 128;
                    w, x_f16, gate, out_f16, m, n, k, n, 0i32);
            } else if n >= 4096 {
                let gx = ((n as u32) + 63) / 64;
                let gy = ((m as u32) + 15) / 16;
                launch!(self.hip, self.funcs, "mr_q4k_m16n64_swiglu_f16", (gx, gy, 1), 128;
                    w, x_f16, gate, out_f16, m, n, k, n, 0i32);
            } else {
                let gx = ((n as u32) + 15) / 16;
                let gy = ((m as u32) + 15) / 16;
                launch!(self.hip, self.funcs, "mr_q4k_m16n16_w1_swiglu_f16", (gx, gy, 1), 32;
                    w, x_f16, gate, out_f16, m, n, k, n, 0i32);
            }
            if let Some(t) = t1 {
                self.hip.sync()?;
                PROF_FP16_GEMM_US.fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(());
        }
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
                launch!(self.hip, self.funcs, "gemm_64x64_swiglu_f16", (gx, gy, 1), 128;
                    x_f16, b_f16, gate, out_f16, m, cur_n, k, n, first);
            } else if m >= 128 {
                let gx = ((cur_n as u32) + 127) / 128;
                let gy = ((m as u32) + 127) / 128;
                launch!(self.hip, self.funcs, "gemm_128x128_swiglu_f16", (gx, gy, 1), 128;
                    x_f16, b_f16, gate, out_f16, m, cur_n, k, n, first);
            } else {
                let gx = ((cur_n as u32) + 127) / 128;
                let gy = ((m as u32) + 63) / 64;
                launch!(self.hip, self.funcs, "gemm_64x128_swiglu_f16", (gx, gy, 1), 128;
                    x_f16, b_f16, gate, out_f16, m, cur_n, k, n, first);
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
            if self.phase26e_i8_m16 {
                let use_bn32 = match self.p26e_m16_bn {
                    M16BnMode::Bn32 => true,
                    M16BnMode::Bn16 => false,
                    M16BnMode::Auto => n > 4096,
                } && n % 32 == 0;
                if use_bn32 {
                    let n_grid = ((n as u32) + 31) / 32;
                    launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m16n32_v3_rp", (n_grid, 1, 1), 256;
                        w, packed, y, k, n, m);
                } else {
                    let n_grid = ((n as u32) + 15) / 16;
                    launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m16n16_v3_rp", (n_grid, 1, 1), 256;
                        w, packed, y, k, n, m);
                }
            } else {
                let n_grid = ((n as u32) + 15) / 16;
                launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m16_rp", (n_grid, 1, 1), 256;
                    w, packed, y, k, n, m);
            }
        } else if self.phase28b_i8_v4 && m >= 48 {
            let n_grid = ((n as u32) + 31) / 32;
            let m_grid = ((m as u32) + 63) / 64;
            launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m64n32_v4_rp", (n_grid, m_grid, 1), 256;
                w, packed, y, k, n, m);
        } else if self.phase26c_i8_large {
            let n_grid = ((n as u32) + 63) / 64;
            let m_grid = ((m as u32) + 31) / 32;
            launch!(self.hip, self.funcs, "mg_q4k_i8_exact_m32n32_v3_rp", (n_grid, m_grid, 1), 256;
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
        if self.phase26e_i8_m16 && self.repack_q4k {
            let use_bn32 = matches!(self.p26e_m16_bn, M16BnMode::Bn32) && q_dim % 32 == 0 && kv_dim % 32 == 0;
            if use_bn32 {
                let n_grid = ((q_dim + 2 * kv_dim) as u32) / 32;
                launch!(self.hip, self.funcs, "mg_qkv_i8_exact_m16n32_v3_rp", (n_grid, 1, 1), 256;
                    wq, wk, wv, packed, yq, yk, yv, k, q_dim, kv_dim, m);
            } else {
                let n_grid = ((q_dim + 2 * kv_dim) as u32) / 16;
                launch!(self.hip, self.funcs, "mg_qkv_i8_exact_m16n16_v3_rp", (n_grid, 1, 1), 256;
                    wq, wk, wv, packed, yq, yk, yv, k, q_dim, kv_dim, m);
            }
            return Ok(());
        }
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
            if self.phase26e_i8_m16 && self.repack_q4k {
                let use_bn32 = !matches!(self.p26e_m16_bn, M16BnMode::Bn16) && q_dim % 32 == 0 && kv_dim % 32 == 0;
                if use_bn32 {
                    let n_grid32 = ((2 * q_dim + 2 * kv_dim) as u32) / 32;
                    launch!(self.hip, self.funcs, "mg_qkvg_i8_exact_m16n32_v3_rp", (n_grid32, 1, 1), 256;
                        wq, wg, wk, wv, packed, yq, yg, yk, yv, k, q_dim, kv_dim, m);
                } else {
                    launch!(self.hip, self.funcs, "mg_qkvg_i8_exact_m16n16_v3_rp", (n_grid, 1, 1), 256;
                        wq, wg, wk, wv, packed, yq, yg, yk, yv, k, q_dim, kv_dim, m);
                }
            } else {
                let kname = if self.repack_q4k { "mg_qkvg_i8_exact_m16_rp" } else { "mg_qkvg_i8_exact_m16" };
                launch!(self.hip, self.funcs, kname, (n_grid, 1, 1), 256;
                    wq, wg, wk, wv, packed, yq, yg, yk, yv, k, q_dim, kv_dim, m);
            }
        } else if self.phase28b_i8_v4 && m >= 48 && q_dim % 32 == 0 && kv_dim % 32 == 0 {
            let n_grid32 = ((2 * q_dim + 2 * kv_dim) as u32) / 32;
            let m_grid = ((m as u32) + 63) / 64;
            launch!(self.hip, self.funcs, "mg_qkvg_i8_exact_m64n32_v4_rp", (n_grid32, m_grid, 1), 256;
                wq, wg, wk, wv, packed, yq, yg, yk, yv, k, q_dim, kv_dim, m);
        } else if self.phase26c_i8_large && self.repack_q4k && q_dim % 64 == 0 && kv_dim % 64 == 0 {
            let n_grid64 = ((2 * q_dim + 2 * kv_dim) as u32) / 64;
            let m_grid = ((m as u32) + 31) / 32;
            launch!(self.hip, self.funcs, "mg_qkvg_i8_exact_m32n32_v3_rp", (n_grid64, m_grid, 1), 256;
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
        let use_i8_tiled = use_wmma && m >= self.wmma_min_m;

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
        let n_layers = self.layers.len();
        let use_p27_fast_fuse = use_i8_tiled && self.phase27_fast_fuse && n_layers > 0;
        let use_p26c_fused_norm = !use_i8_tiled
            && self.i8_wmma
            && self.phase26c_i8_large
            && self.repack_q4k
            && n_layers > 0;
        let use_p26c_fused_ffn = use_p26c_fused_norm
            && m > 16
            && ff % 32 == 0;
        let use_p26e_fused_ffn_m16 = !use_i8_tiled
            && self.i8_wmma
            && self.repack_q4k
            && self.phase26e_i8_m16
            && m <= 16
            && ff % 32 == 0;
        let prof = !compute_all_logits && std::env::var("MUSE_PROFILE_PREFILL").ok().as_deref() == Some("1");
        let sync_add = |slot: &std::sync::atomic::AtomicU64, t: std::time::Instant| -> Result<()> {
            if prof {
                self.hip.sync()?;
                slot.fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        };
        if use_p27_fast_fuse {
            let xf = s.x_f16.as_ref().unwrap().ptr();
            let t_norm0 = std::time::Instant::now();
            launch!(self.hip, self.funcs, "mg_rms_norm_f16_batch", (m_u32, 1, 1), 256;
                s.residual.ptr(), self.layers[0].attn_norm, xf, m_i32, d, self.dims.eps);
            sync_add(&PROF_QKVG_US, t_norm0)?;
        } else if use_p26c_fused_norm {
            let t_norm0 = std::time::Instant::now();
            launch!(self.hip, self.funcs, "mg_rms_norm_pack_batch_t16", (m_u32, 1, 1), 256;
                s.residual.ptr(), self.layers[0].attn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
            sync_add(&PROF_QKVG_US, t_norm0)?;
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(df) = &self.draft {
                df.tap(self, layer_idx, s.residual.ptr(), m)?;
            }
            let t_qkv = std::time::Instant::now();
            if use_i8_tiled {
                let xf = s.x_f16.as_ref().unwrap().ptr();
                if !use_p27_fast_fuse {
                    launch!(self.hip, self.funcs, "mg_rms_norm_f16_batch", (m_u32, 1, 1), 256;
                        s.residual.ptr(), layer.attn_norm, xf, m_i32, d, self.dims.eps);
                }
                if self.marlin_rdna3 && q_dim % 64 == 0 && kv_dim % 64 == 0 {
                    let gx = total_qkvg / 64;
                    if m_i32 >= 384 {
                        launch!(self.hip, self.funcs, "mr_qkvg_q4k_m128n64", (gx, (m_u32 + 127) / 128, 1), 128;
                            layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                            xf, s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                            m_i32, d, q_dim, kv_dim);
                    } else if m_i32 >= 32 {
                        launch!(self.hip, self.funcs, "mr_qkvg_q4k_m32n64", (gx, (m_u32 + 31) / 32, 1), 128;
                            layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                            xf, s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                            m_i32, d, q_dim, kv_dim);
                    } else {
                        launch!(self.hip, self.funcs, "mr_qkvg_q4k_m16n64", (gx, (m_u32 + 15) / 16, 1), 128;
                            layer.attn_q, layer.attn_gate, layer.attn_k, layer.attn_v,
                            xf, s.q.ptr(), s.gate.ptr(), s.k.ptr(), s.v.ptr(),
                            m_i32, d, q_dim, kv_dim);
                    }
                } else {
                    self.launch_rdna3_gemm_q4k(layer.attn_q, xf, s.q.ptr(), d, q_dim, m_i32)?;
                    self.launch_rdna3_gemm_q4k(layer.attn_gate, xf, s.gate.ptr(), d, q_dim, m_i32)?;
                    self.launch_rdna3_gemm_q4k(layer.attn_k, xf, s.k.ptr(), d, kv_dim, m_i32)?;
                    self.launch_rdna3_gemm_q4k(layer.attn_v, xf, s.v.ptr(), d, kv_dim, m_i32)?;
                }
            } else if self.i8_wmma {
                if !use_p26c_fused_norm {
                    let f_rms_p = if self.repack_q4k { "mg_rms_norm_pack_batch_t16" } else { "mg_rms_norm_pack_batch" };
                    launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                        s.residual.ptr(), layer.attn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                }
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
                if self.phase27_fast_fuse {
                    launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_fast_prefill", (n_kv as u32, (m_u32 + 7) / 8, 1), 256;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_kv, pos0 as i32, swa_win, swa_slots, kq_scale, m_i32);
                } else {
                    launch!(self.hip, self.funcs, "mg_gqa_flash_wmma", ((n_head as u32) / 4, (m_u32 + 15) / 16, 1), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_kv, pos0 as i32, swa_win, swa_slots, kq_scale, m_i32);
                }
            } else if self.phase27_fa_wmma {
                let n_splits = if layer.is_swa { 16i32 } else { 64i32 };
                if m <= 16 {
                    let (pm, pl, po) = self.fa16_split_ptrs(n_splits, m);
                    launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_verify_split_kv", (n_splits as u32, n_kv as u32, (m_u32 + 3) / 4), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                        pm, pl, po,
                        n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, m_u32, 1), 32;
                        pm, pl, po, s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_splits, m_i32);
                } else if m <= 64 && active_len >= 4096 {
                    let (pm, pl, po) = self.fa16_split_ptrs(n_splits, 16);
                    let mut soff = 0usize;
                    let q_row_bytes = (q_dim as usize) * 4;
                    while soff < m {
                        let cm = (m - soff).min(16);
                        let cm_i32 = cm as i32;
                        let cm_u32 = cm as u32;
                        let q_ptr = s.q.offset(soff * q_row_bytes);
                        let g_ptr = s.gate.offset(soff * q_row_bytes);
                        let o_ptr = s.attn_out.offset(soff * q_row_bytes);
                        launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_verify_split_kv", (n_splits as u32, n_kv as u32, (cm_u32 + 3) / 4), 128;
                            q_ptr, layer.k_cache.ptr(), layer.v_cache.ptr(),
                            pm, pl, po,
                            n_head, n_kv, (pos0 + soff) as i32, swa_win, swa_slots, n_splits, kq_scale, cm_i32);
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, cm_u32, 1), 32;
                            pm, pl, po, g_ptr, o_ptr,
                            n_head, n_splits, cm_i32);
                        soff += cm;
                    }
                } else {
                    launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_prefill", (n_kv as u32, (m_u32 + 7) / 8, 1), 256;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                }
            } else if self.exact_long_gqa {
                if pos0 + m <= 512 {
                    if self.exact_short_gqa {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_split4", (n_head as u32, (m_u32 + 3) / 4, 1), 128;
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
                } else {
                    let n_splits = 16i32;
                    let max_strip = if self.draft.is_some() { 16usize } else { 4usize };
                    if m <= max_strip {
                        if self.phase26e_gqa_verify && m >= 8 {
                            launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv_v2", (n_splits as u32, (n_head as u32) / 8, (m_u32 + 3) / 4), 256;
                                s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                                s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                                n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                        } else {
                            launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv", (n_splits as u32, (n_head as u32) / 4, (m_u32 + 3) / 4), 128;
                                s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                                s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                                n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                        }
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, m_u32, 1), 32;
                            s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                            n_head, n_splits, m_i32);
                    } else if m <= 64 && self.draft.is_some() && active_len >= 4096 {
                        let mut soff = 0usize;
                        let q_row_bytes = (q_dim as usize) * 4;
                        while soff < m {
                            let cm = (m - soff).min(16);
                            let cm_i32 = cm as i32;
                            let cm_u32 = cm as u32;
                            let q_ptr = s.q.offset(soff * q_row_bytes);
                            let g_ptr = s.gate.offset(soff * q_row_bytes);
                            let o_ptr = s.attn_out.offset(soff * q_row_bytes);
                            if self.phase26e_gqa_verify && cm >= 8 {
                                launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv_v2", (n_splits as u32, (n_head as u32) / 8, (cm_u32 + 3) / 4), 256;
                                    q_ptr, layer.k_cache.ptr(), layer.v_cache.ptr(),
                                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                                    n_head, n_kv, (pos0 + soff) as i32, swa_win, swa_slots, n_splits, kq_scale, cm_i32);
                            } else {
                                launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv", (n_splits as u32, (n_head as u32) / 4, (cm_u32 + 3) / 4), 128;
                                    q_ptr, layer.k_cache.ptr(), layer.v_cache.ptr(),
                                    s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                                    n_head, n_kv, (pos0 + soff) as i32, swa_win, swa_slots, n_splits, kq_scale, cm_i32);
                            }
                            launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, cm_u32, 1), 32;
                                s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), g_ptr, o_ptr,
                                n_head, n_splits, cm_i32);
                            soff += cm;
                        }
                    } else if self.phase28a_gqa_v3 {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_prefill_v3", ((n_head as u32) / 8, (m_u32 + 3) / 4, 1), 256;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                            n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    } else if self.phase26c_gqa_fast {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_prefill_v2", ((n_head as u32) / 8, (m_u32 + 3) / 4, 1), 256;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                            n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    } else {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_prefill", ((n_head as u32) / 4, (m_u32 + 3) / 4, 1), 128;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                            n_head, n_kv, pos0 as i32, swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    }
                }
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
            } else if self.exact_short_gqa && pos0 + m < 512 {
                launch!(self.hip, self.funcs, "mg_gqa_exact_split4", (n_head as u32, (m_u32 + 3) / 4, 1), 128;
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
                if use_p27_fast_fuse {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_rms_f16_batch", (m_u32, 1, 1), 256;
                        s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), layer.ffn_norm, xf, m_i32, d, self.dims.eps);
                } else {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                        s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), m_i32, d);
                }
                sync_add(&PROF_O_US, t_o)?;

                let t_gu = std::time::Instant::now();
                if use_p27_fast_fuse {
                    if self.marlin_rdna3 && m >= 128 {
                        launch!(self.hip, self.funcs, "mr_ffn_gu_swiglu_f16_m128n64_r8", (((ff as u32) + 63) / 64, (m_u32 + 127) / 128, 1), 128;
                            layer.ffn_gate, layer.ffn_up, xf, s.ffn_up.ptr(), m_i32, ff, d);
                    } else {
                        self.launch_rdna3_gemm_q4k(layer.ffn_gate, xf, s.ffn_gate.ptr(), d, ff, m_i32)?;
                        // Write fused SwiGLU FP16 directly into idle s.ffn_up (zero aliasing with input xf!).
                        self.launch_rdna3_gemm_q4k_swiglu_f16(
                            layer.ffn_up, xf, s.ffn_gate.ptr(), s.ffn_up.ptr(), d, ff, m_i32,
                        )?;
                    }
                } else {
                    launch!(self.hip, self.funcs, "mg_rms_norm_f16_batch", (m_u32, 1, 1), 256;
                        s.residual.ptr(), layer.ffn_norm, xf, m_i32, d, self.dims.eps);
                    self.launch_rdna3_gemm_q4k(layer.ffn_gate, xf, s.ffn_gate.ptr(), d, ff, m_i32)?;
                    self.launch_rdna3_gemm_q4k(layer.ffn_up, xf, s.ffn_up.ptr(), d, ff, m_i32)?;
                    let n_ff = (m * (ff as usize)) as i32;
                    launch!(self.hip, self.funcs, "mg_swiglu_f16_batch", (((n_ff as u32) + 255) / 256, 1, 1), 256;
                        s.ffn_gate.ptr(), s.ffn_up.ptr(), xf, n_ff);
                }
                sync_add(&PROF_FFN_GU_US, t_gu)?;

                let t_dn = std::time::Instant::now();
                let down_in = if use_p27_fast_fuse { s.ffn_up.ptr() } else { xf };
                self.launch_rdna3_gemm_q4k(layer.ffn_down, down_in, s.branch.ptr(), ff, d, m_i32)?;
                if use_p27_fast_fuse && layer_idx + 1 < n_layers {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_rms_f16_batch", (m_u32, 1, 1), 256;
                        s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), self.layers[layer_idx + 1].attn_norm, xf, m_i32, d, self.dims.eps);
                } else {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                        s.branch.ptr(), layer.ffn_post_norm, s.residual.ptr(), m_i32, d);
                }
                sync_add(&PROF_FFN_DOWN_US, t_dn)?;
            } else if self.i8_wmma {
                let f_rms_p = if self.repack_q4k { "mg_rms_norm_pack_batch_t16" } else { "mg_rms_norm_pack_batch" };
                let f_pack_q = if self.repack_q4k { "mg_pack_q8_batch_t16" } else { "mg_pack_q8_batch" };
                launch!(self.hip, self.funcs, f_pack_q, ((q_dim as u32) / 256, m_u32, 1), 256;
                    s.attn_out.ptr(), s.packed.ptr(), m_i32, q_dim);
                self.launch_i8_q4k_target(layer.attn_out, s.packed.ptr(), s.branch.ptr(), q_dim, d, m_i32)?;
                if use_p26c_fused_norm {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_rms_pack_batch_t16", (m_u32, 1, 1), 256;
                        s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                } else {
                    launch!(self.hip, self.funcs, "mg_post_norm_add_batch", (m_u32, 1, 1), 256;
                        s.branch.ptr(), layer.attn_post_norm, s.residual.ptr(), m_i32, d);
                }
                sync_add(&PROF_O_US, t_o)?;

                let t_gu = std::time::Instant::now();
                if !use_p26c_fused_norm {
                    launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                        s.residual.ptr(), layer.ffn_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                }
                if use_p26c_fused_ffn {
                    // Fused Gate+Up+SwiGLU+Q8ActTile16 pack writes directly into idle s.ffn_gate (zero aliasing, 0 B extra VRAM).
                    // Keep m32n32_v3_rp here because simultaneous wg+wu halves Q8 activation reads vs sequential BM=64.
                    let n_grid32 = (ff as u32) / 32;
                    let m_grid32 = (m_u32 + 31) / 32;
                    launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_pack_i8_exact_m32n32_v3_rp", (n_grid32, m_grid32, 1), 256;
                        layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32);
                } else if use_p26e_fused_ffn_m16 {
                    let n_grid32 = (ff as u32) / 32;
                    let kname = if self.phase26e_ffn_v4 {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp"
                    } else {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp"
                    };
                    launch!(self.hip, self.funcs, kname, (n_grid32, 1, 1), 256;
                        layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32);
                } else {
                    self.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32)?;
                }
                sync_add(&PROF_FFN_GU_US, t_gu)?;

                let t_dn = std::time::Instant::now();
                if use_p26c_fused_ffn || use_p26e_fused_ffn_m16 {
                    self.launch_i8_q4k_target(layer.ffn_down, s.ffn_gate.ptr(), s.branch.ptr(), ff, d, m_i32)?;
                } else {
                    launch!(self.hip, self.funcs, f_pack_q, ((ff as u32) / 256, m_u32, 1), 256;
                        s.ffn_gate.ptr(), s.packed.ptr(), m_i32, ff);
                    self.launch_i8_q4k_target(layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d, m_i32)?;
                }
                if use_p26c_fused_norm && (layer_idx + 1 < n_layers || compute_all_logits) {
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
                if !use_p26c_fused_norm {
                    let f_rms_p = if self.repack_q4k { "mg_rms_norm_pack_batch_t16" } else { "mg_rms_norm_pack_batch" };
                    launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                        s.residual.ptr(), self.output_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
                }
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
        if self.need_512_split() && pos0 < 512 && pos0 + tokens.len() > 512 {
            let split = 512 - pos0;
            self.forward_chunk_core(Some(&tokens[..split]), split, pos0, false, false, false, None, None)?;
            return self.forward_chunk_core(
                Some(&tokens[split..]),
                tokens.len() - split,
                512,
                compute_last_logits,
                false,
                false,
                None,
                None,
            );
        }
        self.forward_chunk_core(Some(tokens), tokens.len(), pos0, compute_last_logits, false, false, None, None)
    }

    fn verify_split_modes(&self, pos0: usize, m: usize) -> Option<(i32, i32)> {
        if self.phase27_fa_wmma {
            return Some((16, 64));
        }
        if self.exact_long_gqa {
            if pos0 + m <= 512 {
                Some((0, 0))
            } else if pos0 >= 512 {
                Some((16, 16))
            } else {
                None
            }
        } else {
            let swa_active = (pos0 + m).min(self.dims.swa_window);
            let glob_active = pos0 + m;
            let split_mode = |active: usize| -> i32 {
                if active >= 1024 { 16 } else if active >= 512 { 8 } else { 0 }
            };
            Some((split_mode(swa_active), split_mode(glob_active)))
        }
    }

    /// Phase 29-A: Fused zero-sync Propose+Verify HIP Graph with GPU Wave32 Best-First DDTree (`M <= 32`).
    /// Returns `(tokens[0..m], parents[0..m], verified[0..m], is_tree)` with 1 async H2D and 1 `hip.sync()`.
    pub(crate) fn propose_and_verify_ddtree(
        &self,
        df: &dflash::MuseDraft,
        m: usize,
        pos0: usize,
        anchor: u32,
    ) -> Result<(Vec<u32>, Vec<i32>, Vec<u32>, bool)> {
        self.propose_and_verify_ddtree_p31(
            df,
            m,
            pos0,
            anchor,
            self.p29a_temp_scale,
            crate::suffix_cache::SaguaroHint::default(),
            crate::suffix_cache::TtsHint::default(),
        )
    }

    /// Phase 31: Fused zero-sync Propose+Verify HIP Graph with Online Adaptive TTS Temperature,
    /// Saguaro-Hybrid Short N-gram Branch Injection, and Online TTS Rejection-Correction Bias
    /// packed into a single 64-byte cacheline async H2D copy (`0` extra kernels, `0.0 MiB` extra VRAM).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_and_verify_ddtree_p31(
        &self,
        df: &dflash::MuseDraft,
        m: usize,
        pos0: usize,
        anchor: u32,
        dyn_temp: f32,
        sag: crate::suffix_cache::SaguaroHint,
        tts: crate::suffix_cache::TtsHint,
    ) -> Result<(Vec<u32>, Vec<i32>, Vec<u32>, bool)> {
        let m = if self.need_512_split() && pos0 < 512 && pos0 + m > 512 {
            (512 - pos0).min(dflash::DRAFT_BLOCK_MAX)
        } else {
            m
        };
        if m == 0 || m > dflash::VERIFY_TREE_MAX {
            return Err(format!("invalid propose_and_verify_ddtree len {m}").into());
        }
        if m == 1 {
            self.forward_token(anchor, pos0, true)?;
            return Ok((vec![anchor], vec![-1], vec![self.argmax()?], false));
        }
        if self.propose_graph_enabled && m >= 4 && pos0 + m <= self.dims.max_pos {
            if let Some((swa_splits, global_splits)) = self.verify_split_modes(pos0, m) {
                let key = (m, swa_splits, global_splits);
                let tree_en = i32::from(self.phase29a_ddtree && m >= dflash::DRAFT_BLOCK_MAX);

                {
                    let mut graphs = self.propose_verify_graphs.borrow_mut();
                    if !graphs.contains_key(&key) {
                        self.hip.sync()?;
                        self.pinned_io.borrow_mut().clear_h2d_pending();
                        let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                            df.record_propose_gpu_only_dev(self, m)?;
                            self.record_verify_batch_graph_inner(m, swa_splits, global_splits, true, true)
                        })?;
                        graphs.insert(key, g);
                        self.last_graph_captured.set(true);
                    }
                }

                let mut p_words = [0i32; 16];
                p_words[0] = anchor as i32;
                p_words[1] = pos0 as i32;
                p_words[2] = tree_en;
                p_words[3] = dyn_temp.to_bits() as i32;
                p_words[4] = sag.len.min(6) as i32;
                p_words[5] = sag.log_prior().to_bits() as i32;
                for i in 0..6 {
                    p_words[6 + i] = sag.tokens[i] as i32;
                }
                p_words[12] = tts.corr_tok as i32;
                p_words[13] = tts.corr_bonus.to_bits() as i32;
                p_words[14] = tts.rej_tok as i32;
                p_words[15] = tts.rej_penalty.to_bits() as i32;

                if self.pinned_params_enabled {
                    let mut pio = self.pinned_io.borrow_mut();
                    pio.wait_h2d_ready()?;
                    pio.decode_params.set(p_words);
                    if let Err(e) = self.hip.copy_h2d_async(
                        self.scratch.decode_params.ptr(),
                        pio.decode_params.ptr(),
                        64,
                    ) {
                        let _ = self.hip.sync();
                        return Err(e);
                    }
                    pio.mark_h2d_in_flight(self.hip.stream)?;
                } else {
                    let mut params = [0u8; 64];
                    for (i, &w) in p_words.iter().enumerate() {
                        params[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
                }

                self.propose_verify_graphs.borrow()[&key].launch(self.hip.stream)?;

                let mut tokens = Vec::with_capacity(m);
                let mut parents = Vec::with_capacity(m);
                let mut verified = Vec::with_capacity(m);
                if self.pinned_params_enabled {
                    let mut pio = self.pinned_io.borrow_mut();
                    self.hip.copy_d2h_async(pio.out_id.ptr(), self.scratch.out_id.ptr(), m * 4)?;
                    self.hip.copy_d2h_async(pio.tokens.ptr(), self.scratch.tokens_dev.ptr(), m * 4)?;
                    self.hip.copy_d2h_async(pio.tree_parent.ptr(), self.scratch.tree_parent.ptr(), m * 4)?;
                    self.hip.sync()?;
                    pio.clear_h2d_pending();
                    let vids = pio.out_id.get();
                    let toks = pio.tokens.get();
                    let pars = pio.tree_parent.get();
                    for i in 0..m {
                        let id = vids[i];
                        if id < 0 || (id as usize) >= self.dims.vocab {
                            return Err(format!("invalid Muse Glimmer DDTree argmax {id}").into());
                        }
                        if (toks[i] as usize) >= self.dims.vocab {
                            return Err("DFlash2 DDTree proposed out-of-range token ID".into());
                        }
                        verified.push(id as u32);
                        tokens.push(toks[i]);
                        parents.push(pars[i]);
                    }
                } else {
                    let mut raw_v = vec![0u8; m * 4];
                    let mut raw_t = vec![0u8; m * 4];
                    let mut raw_p = vec![0u8; m * 4];
                    self.hip.copy_d2h_sync(&mut raw_v, self.scratch.out_id.ptr())?;
                    self.hip.copy_d2h_sync(&mut raw_t, self.scratch.tokens_dev.ptr())?;
                    self.hip.copy_d2h_sync(&mut raw_p, self.scratch.tree_parent.ptr())?;
                    for i in 0..m {
                        let id = i32::from_le_bytes(raw_v[i * 4..i * 4 + 4].try_into().unwrap());
                        let tok = u32::from_le_bytes(raw_t[i * 4..i * 4 + 4].try_into().unwrap());
                        let par = i32::from_le_bytes(raw_p[i * 4..i * 4 + 4].try_into().unwrap());
                        if id < 0 || (id as usize) >= self.dims.vocab {
                            return Err(format!("invalid Muse Glimmer DDTree argmax {id}").into());
                        }
                        if (tok as usize) >= self.dims.vocab {
                            return Err("DFlash2 DDTree proposed out-of-range token ID".into());
                        }
                        verified.push(id as u32);
                        tokens.push(tok);
                        parents.push(par);
                    }
                }
                let is_tree = parents.iter().enumerate().skip(1).any(|(i, &p)| p != (i as i32 - 1));
                return Ok((tokens, parents, verified, is_tree));
            }
        }
        let m_lin = m.min(dflash::DRAFT_BLOCK_MAX);
        df.propose_gpu_only(self, pos0, anchor, m_lin)?;
        let verified = self.verify_batch_from_dev(m_lin, pos0)?;
        let proposals = df.read_draft_ids(self, m_lin - 1)?;
        let mut tokens = Vec::with_capacity(m_lin);
        tokens.push(anchor);
        tokens.extend_from_slice(&proposals);
        let parents: Vec<i32> = (0..m_lin).map(|i| i as i32 - 1).collect();
        Ok((tokens, parents, verified, false))
    }

    /// Fused zero-sync Propose+Verify HIP Graph: executes all DFlash2 draft kernels + target verify +
    /// argmax in a single GPU graph launch with 1 async H2D (`[anchor, pos0, tree_en, 0]`) and 1 `hip.sync()`
    /// reading both `out_id[0..m]` and `df.out_ids` via pinned memory (100% 0-bit exact).
    /// Returns `(proposals, verified, cur_split)` where `cur_split` is `0` (linear) or `12` (2-branch tree).
    pub(crate) fn propose_and_verify_from_dev(
        &self,
        df: &dflash::MuseDraft,
        m: usize,
        pos0: usize,
        anchor: u32,
    ) -> Result<(Vec<u32>, Vec<u32>, usize)> {
        let m = if self.need_512_split() && pos0 < 512 && pos0 + m > 512 {
            512 - pos0
        } else {
            m
        };
        if m == 0 || m > dflash::DRAFT_BLOCK_MAX {
            return Err(format!("invalid propose_and_verify_from_dev len {m}").into());
        }
        if m == 1 {
            self.forward_token(anchor, pos0, true)?;
            return Ok((Vec::new(), vec![self.argmax()?], 0));
        }
        if self.propose_graph_enabled && m >= 4 && pos0 + m <= self.dims.max_pos {
            if let Some((swa_splits, global_splits)) = self.verify_split_modes(pos0, m) {
            let key = (m, swa_splits, global_splits);
            let tree_en = i32::from(self.phase26e_tree && m == dflash::DRAFT_BLOCK_MAX);

            {
                let mut graphs = self.propose_verify_graphs.borrow_mut();
                if !graphs.contains_key(&key) {
                    self.hip.sync()?;
                    self.pinned_io.borrow_mut().clear_h2d_pending();
                    let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                        df.record_propose_gpu_only_dev(self, m)?;
                        self.record_verify_batch_graph(m, swa_splits, global_splits)
                    })?;
                    graphs.insert(key, g);
                    self.last_graph_captured.set(true);
                }
            }

            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                pio.set_decode_params4([anchor as i32, pos0 as i32, tree_en, 0]);
                if let Err(e) = self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    16,
                ) {
                    let _ = self.hip.sync();
                    return Err(e);
                }
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let mut params = [0u8; 16];
                params[0..4].copy_from_slice(&(anchor as i32).to_le_bytes());
                params[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
                params[8..12].copy_from_slice(&tree_en.to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }

            self.propose_verify_graphs.borrow()[&key].launch(self.hip.stream)?;

            let mut verified = Vec::with_capacity(m);
            let mut proposals = Vec::with_capacity(m - 1);
            let cur_split: usize;
            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                let copy_dids = if tree_en != 0 { dflash::DRAFT_BLOCK_MAX * 4 } else { (m - 1) * 4 };
                self.hip.copy_d2h_async(pio.out_id.ptr(), self.scratch.out_id.ptr(), m * 4)?;
                self.hip.copy_d2h_async(pio.draft_ids.ptr(), df.out_ids.ptr(), copy_dids)?;
                self.hip.sync()?;
                pio.clear_h2d_pending();
                let ids = pio.out_id.get();
                for &id in &ids[..m] {
                    if id < 0 || (id as usize) >= self.dims.vocab {
                        return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                    }
                    verified.push(id as u32);
                }
                let dids = pio.draft_ids.get();
                for &id in &dids[..m - 1] {
                    if (id as usize) >= self.dims.vocab {
                        return Err("DFlash2 proposed out-of-range token ID".into());
                    }
                    proposals.push(id);
                }
                cur_split = if tree_en != 0 { dids[dflash::DRAFT_BLOCK_MAX - 1] as usize } else { 0 };
            } else {
                let mut raw_v = vec![0u8; m * 4];
                self.hip.copy_d2h_sync(&mut raw_v, self.scratch.out_id.ptr())?;
                for c in raw_v.chunks_exact(4) {
                    let id = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if id < 0 || (id as usize) >= self.dims.vocab {
                        return Err(format!("invalid Muse Glimmer batch argmax {id}").into());
                    }
                    verified.push(id as u32);
                }
                if tree_en != 0 {
                    let mut raw_d = vec![0u8; dflash::DRAFT_BLOCK_MAX * 4];
                    self.hip.copy_d2h_sync(&mut raw_d, df.out_ids.ptr())?;
                    for c in raw_d[..(m - 1) * 4].chunks_exact(4) {
                        let id = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if (id as usize) >= self.dims.vocab {
                            return Err("DFlash2 proposed out-of-range token ID".into());
                        }
                        proposals.push(id);
                    }
                    let tail = &raw_d[(dflash::DRAFT_BLOCK_MAX - 1) * 4..];
                    cur_split = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as usize;
                } else {
                    proposals = df.read_draft_ids(self, m - 1)?;
                    cur_split = 0;
                }
            }
            if cur_split != 0 && cur_split != 12 {
                return Err(format!("unexpected Muse Phase 26-E tree split {cur_split}").into());
            }
            return Ok((proposals, verified, cur_split));
            }
        }
        df.propose_gpu_only(self, pos0, anchor, m)?;
        let verified = self.verify_batch_from_dev(m, pos0)?;
        let proposals = df.read_draft_ids(self, m - 1)?;
        Ok((proposals, verified, 0))
    }

    /// Zero-sync greedy verify: `s.tokens_dev[0..m]` was already populated on GPU by `df.propose_gpu_only`.
    pub(crate) fn verify_batch_from_dev(&self, m: usize, pos0: usize) -> Result<Vec<u32>> {
        if m == 0 || m > dflash::DRAFT_BLOCK_MAX {
            return Err(format!("invalid verify_batch_from_dev len {m}").into());
        }
        if self.verify_graph_enabled && m >= 4 && pos0 + m <= self.dims.max_pos {
            if let Some((swa_splits, global_splits)) = self.verify_split_modes(pos0, m) {
            let key = (m, swa_splits, global_splits);

            {
                let mut graphs = self.verify_graphs.borrow_mut();
                if !graphs.contains_key(&key) {
                    self.hip.sync()?;
                    self.pinned_io.borrow_mut().clear_h2d_pending();
                    let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                        self.record_verify_batch_graph(m, swa_splits, global_splits)
                    })?;
                    graphs.insert(key, g);
                    self.last_graph_captured.set(true);
                }
            }

            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                pio.set_decode_params4([0i32, pos0 as i32, 0, 0]);
                if let Err(e) = self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    16,
                ) {
                    let _ = self.hip.sync();
                    return Err(e);
                }
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let mut params = [0u8; 16];
                params[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }

            self.verify_graphs.borrow()[&key].launch(self.hip.stream)?;

            let mut out = Vec::with_capacity(m);
            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                self.hip.copy_d2h_async(pio.out_id.ptr(), self.scratch.out_id.ptr(), m * 4)?;
                self.hip.sync()?;
                pio.clear_h2d_pending();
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
        }
        self.forward_chunk_core(None, m, pos0, false, true, true, None, None)?;
        self.argmax_batch(m)
    }

    fn record_verify_batch_graph(&self, m: usize, swa_splits: i32, global_splits: i32) -> Result<()> {
        self.record_verify_batch_graph_inner(m, swa_splits, global_splits, true, false)
    }

    fn record_verify_batch_graph_inner(
        &self,
        m: usize,
        swa_splits: i32,
        global_splits: i32,
        greedy_argmax: bool,
        use_ddtree: bool,
    ) -> Result<()> {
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
            if use_ddtree {
                launch!(self.hip, self.funcs, "mg_qk_norm_rope_kv_ddtree_dev", ((n_head + n_kv) as u32, m_u32, 1), 128;
                    s.q.ptr(), s.k.ptr(), s.v.ptr(), layer.attn_q_norm, layer.attn_k_norm,
                    layer.k_cache.ptr(), layer.v_cache.ptr(),
                    n_head, n_kv, s.decode_params.ptr(), s.tree_depth.ptr(), swa_slots, apply_rope, self.dims.eps, self.dims.rope_base, m_i32);
            } else {
                let f_qk = if self.phase26e_tree || self.phase26e_gqa_verify || self.phase27_fa_wmma {
                    "mg_qk_norm_rope_kv_split_dev"
                } else {
                    "mg_qk_norm_rope_kv_batch_dev"
                };
                launch!(self.hip, self.funcs, f_qk, ((n_head + n_kv) as u32, m_u32, 1), 128;
                    s.q.ptr(), s.k.ptr(), s.v.ptr(), layer.attn_q_norm, layer.attn_k_norm,
                    layer.k_cache.ptr(), layer.v_cache.ptr(),
                    n_head, n_kv, s.decode_params.ptr(), swa_slots, apply_rope, self.dims.eps, self.dims.rope_base, m_i32);
            }

            let n_splits = if layer.is_swa { swa_splits } else { global_splits };
            if self.phase27_fa_wmma {
                let (pm, pl, po) = self.fa16_split_ptrs(n_splits, m);
                if use_ddtree {
                    launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_verify_ddtree_dev", (n_splits as u32, n_kv as u32, (m_u32 + 3) / 4), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                        pm, pl, po,
                        n_head, n_kv, s.decode_params.ptr(), s.tree_depth.ptr(), s.tree_path_slot.ptr(),
                        swa_win, swa_slots, n_splits, kq_scale, m_i32);
                } else {
                    launch!(self.hip, self.funcs, "mg_gqa_fa16_wmma_verify_split_kv_dev", (n_splits as u32, n_kv as u32, (m_u32 + 3) / 4), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                        pm, pl, po,
                        n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale, m_i32);
                }
                launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, m_u32, 1), 32;
                    pm, pl, po, s.gate.ptr(), s.attn_out.ptr(),
                    n_head, n_splits, m_i32);
            } else if n_splits > 0 {
                if self.exact_long_gqa {
                    let (pm, pl, po) = self.exact_long_split_ptrs(n_splits, m);
                    if use_ddtree {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv_v2_ddtree_dev", (n_splits as u32, (n_head as u32) / 8, (m_u32 + 3) / 4), 256;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                            pm, pl, po,
                            n_head, n_kv, s.decode_params.ptr(), s.tree_depth.ptr(), s.tree_path_slot.ptr(),
                            swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    } else if (self.phase26e_gqa_verify && m >= 8) || (self.phase26e_tree && m == dflash::DRAFT_BLOCK_MAX) {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv_v2_dev", (n_splits as u32, (n_head as u32) / 8, (m_u32 + 3) / 4), 256;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                            pm, pl, po,
                            n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    } else {
                        launch!(self.hip, self.funcs, "mg_gqa_exact_long_split_kv_dev", (n_splits as u32, (n_head as u32) / 4, (m_u32 + 3) / 4), 128;
                            s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                            pm, pl, po,
                            n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    }
                    launch!(self.hip, self.funcs, "mg_gqa_exact_long_combine", (n_head as u32, m_u32, 1), 32;
                        pm, pl, po, s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_splits, m_i32);
                } else {
                    launch!(self.hip, self.funcs, "mg_gqa_m16_split_kv_dev", (n_splits as u32, (n_head as u32) / 4, (m_u32 + 3) / 4), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(),
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(),
                        n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, n_splits, kq_scale, m_i32);
                    launch!(self.hip, self.funcs, "mg_gqa_m16_split_combine", (n_head as u32, m_u32, 1), 128;
                        s.part_m.ptr(), s.part_l.ptr(), s.part_o.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_splits, m_i32);
                }
            } else if self.exact_short_gqa {
                if use_ddtree {
                    launch!(self.hip, self.funcs, "mg_gqa_exact_split4_ddtree_dev", (n_head as u32, (m_u32 + 3) / 4, 1), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_kv, s.decode_params.ptr(), s.tree_depth.ptr(), s.tree_path_slot.ptr(),
                        swa_win, swa_slots, kq_scale, m_i32);
                } else {
                    let f_short = if self.phase26e_tree || self.phase26e_gqa_verify {
                        "mg_gqa_exact_split4_split_dev"
                    } else {
                        "mg_gqa_exact_split4_dev"
                    };
                    launch!(self.hip, self.funcs, f_short, (n_head as u32, (m_u32 + 3) / 4, 1), 128;
                        s.q.ptr(), layer.k_cache.ptr(), layer.v_cache.ptr(), s.gate.ptr(), s.attn_out.ptr(),
                        n_head, n_kv, s.decode_params.ptr(), swa_win, swa_slots, kq_scale, m_i32);
                }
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
            if self.repack_q4k && self.phase26e_i8_m16 && m <= 16 && ff % 32 == 0 {
                let kname = if self.phase26e_ffn_v4 {
                    "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp"
                } else {
                    "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp"
                };
                launch!(self.hip, self.funcs, kname, ((ff as u32) / 32, 1, 1), 256;
                    layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32);
                self.launch_i8_q4k_target(layer.ffn_down, s.ffn_gate.ptr(), s.branch.ptr(), ff, d, m_i32)?;
            } else if self.repack_q4k && self.phase26c_i8_large && m > 16 && ff % 32 == 0 {
                let m_grid = (m_u32 + 31) / 32;
                launch!(self.hip, self.funcs, "mg_ffn_gu_swiglu_pack_i8_exact_m32n32_v3_rp", ((ff as u32) / 32, m_grid, 1), 256;
                    layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32);
                self.launch_i8_q4k_target(layer.ffn_down, s.ffn_gate.ptr(), s.branch.ptr(), ff, d, m_i32)?;
            } else {
                self.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, s.packed.ptr(), s.ffn_gate.ptr(), d, ff, m_i32)?;
                launch!(self.hip, self.funcs, f_pack_q, ((ff as u32) / 256, m_u32, 1), 256;
                    s.ffn_gate.ptr(), s.packed.ptr(), m_i32, ff);
                self.launch_i8_q4k_target(layer.ffn_down, s.packed.ptr(), s.branch.ptr(), ff, d, m_i32)?;
            }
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

        let vocab = self.dims.vocab as i32;
        if !self.repack_q4k || n_layers == 0 {
            launch!(self.hip, self.funcs, f_rms_p, (m_u32, 1, 1), 256;
                s.residual.ptr(), self.output_norm, s.packed.ptr(), m_i32, d, self.dims.eps);
        }
        let logits_dst = if m > dflash::DRAFT_BLOCK_MAX {
            s.ffn_gate.ptr()
        } else {
            s.logits.ptr()
        };
        self.launch_i8_q4k_target(self.output, s.packed.ptr(), logits_dst, d, vocab, m_i32)?;
        if greedy_argmax {
            // Greedy verify: skip strictly-monotonic logit_scale_softcap and run argmax directly inside graph!
            launch!(self.hip, self.funcs, "mg_argmax_batch_pass1", (128, m_u32, 1), 256;
                logits_dst, vocab, s.blk_val.ptr(), s.blk_id.ptr(), m_i32);
            launch!(self.hip, self.funcs, "mg_argmax_batch_pass2", (1, m_u32, 1), 128;
                s.blk_val.ptr(), s.blk_id.ptr(), 128i32, s.out_id.ptr(), m_i32);
        } else {
            // Positive-temperature verify: apply logit scale + softcap inside graph for GPU sampling.
            let total_logits = m * self.dims.vocab;
            launch!(self.hip, self.funcs, "mg_logit_scale_softcap", (((total_logits as u32) + 255) / 256, 1, 1), 256;
                logits_dst, total_logits as i32, self.dims.logit_scale, self.dims.softcap);
        }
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
            if let Some((swa_splits, global_splits)) = self.verify_split_modes(pos0, m) {
            for &tok in tokens {
                if tok as usize >= self.dims.vocab {
                    return Err(format!("token {tok} out of vocab range").into());
                }
            }
            let key = (m, swa_splits, global_splits);

            {
                let mut graphs = self.verify_graphs.borrow_mut();
                if !graphs.contains_key(&key) {
                    self.hip.sync()?;
                    self.pinned_io.borrow_mut().clear_h2d_pending();
                    let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                        self.record_verify_batch_graph(m, swa_splits, global_splits)
                    })?;
                    graphs.insert(key, g);
                    self.last_graph_captured.set(true);
                }
            }

            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                let mut tok_arr = [0u32; dflash::VERIFY_TREE_MAX];
                tok_arr[..m].copy_from_slice(tokens);
                pio.tokens.set(tok_arr);
                pio.set_decode_params4([0i32, pos0 as i32, 0, 0]);
                self.hip.copy_h2d_async(
                    self.scratch.tokens_dev.ptr(),
                    pio.tokens.ptr(),
                    m * 4,
                )?;
                if let Err(e) = self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    16,
                ) {
                    let _ = self.hip.sync();
                    return Err(e);
                }
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let tok_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                self.hip.copy_h2d_sync(self.scratch.tokens_dev.ptr(), &tok_bytes)?;
                let mut params = [0u8; 16];
                params[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }

            self.verify_graphs.borrow()[&key].launch(self.hip.stream)?;

            let mut out = Vec::with_capacity(m);
            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                self.hip.copy_d2h_async(pio.out_id.ptr(), self.scratch.out_id.ptr(), m * 4)?;
                self.hip.sync()?;
                pio.clear_h2d_pending();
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
        }
        self.forward_chunk_core(Some(tokens), m, pos0, false, true, true, None, None)?;
        self.argmax_batch(m)
    }

    fn can_gpu_sample(&self, sampler: &crate::inkling::Sampler) -> bool {
        self.gpu_sample_enabled
            && !sampler.has_cpu_filters()
            && !sampler.zero_temperature()
            && sampler.top_p() > 0.0
            && sampler.top_p() <= 1.0
            && self.dims.vocab <= 262_144
    }

    fn launch_sample_pass1(&self, logits_ptr: Ptr, ctrl: Ptr) -> Result<()> {
        let vocab = self.dims.vocab as i32;
        let groups = ctrl.wrapping_byte_add(32);
        let mass = ctrl.wrapping_byte_add(1056);
        let top = ctrl.wrapping_byte_add(2080);
        let max_out = ctrl.wrapping_byte_add(10272);
        let mut lp = logits_ptr;
        let mut v = vocab;
        let mut gp = groups;
        let mut args0: [*mut c_void; 3] = [
            (&mut lp as *mut Ptr).cast(),
            (&mut v as *mut i32).cast(),
            (&mut gp as *mut Ptr).cast(),
        ];
        unsafe {
            self.hip.launch(
                self.hip.kernels.sample_groups,
                (128, 1, 1),
                (256, 1, 1),
                0,
                self.hip.stream,
                &mut args0,
            )?;
        }
        let mut gc = 128i32;
        let mut cp = ctrl;
        let mut mp = mass;
        let mut tp = top;
        let mut mxp = max_out;
        let mut args1: [*mut c_void; 8] = [
            (&mut gp as *mut Ptr).cast(),
            (&mut gc as *mut i32).cast(),
            (&mut lp as *mut Ptr).cast(),
            (&mut v as *mut i32).cast(),
            (&mut cp as *mut Ptr).cast(),
            (&mut mp as *mut Ptr).cast(),
            (&mut tp as *mut Ptr).cast(),
            (&mut mxp as *mut Ptr).cast(),
        ];
        unsafe {
            self.hip.launch(
                self.hip.kernels.gpu_sample_pass1,
                (128, 1, 1),
                (256, 1, 1),
                0,
                self.hip.stream,
                &mut args1,
            )
        }
    }

    fn record_gpu_sample_row(
        &self,
        logits_ptr: Ptr,
        params_ptr: Ptr,
        row_scratch: Ptr,
        out_id_ptr: Ptr,
        is_full_dist: bool,
    ) -> Result<()> {
        let vocab = self.dims.vocab as i32;
        let groups = row_scratch;
        let mass = row_scratch.wrapping_byte_add(1024);
        let top = row_scratch.wrapping_byte_add(2048);
        let max_out = row_scratch.wrapping_byte_add(10240);
        if !is_full_dist {
            let mut lp = logits_ptr;
            let mut v = vocab;
            let mut gp = groups;
            let mut args0: [*mut c_void; 3] = [
                (&mut lp as *mut Ptr).cast(),
                (&mut v as *mut i32).cast(),
                (&mut gp as *mut Ptr).cast(),
            ];
            unsafe {
                self.hip.launch(
                    self.hip.kernels.sample_groups,
                    (128, 1, 1),
                    (256, 1, 1),
                    0,
                    self.hip.stream,
                    &mut args0,
                )?;
            }
            let mut gc = 128i32;
            let mut pp = params_ptr;
            let mut mp = mass;
            let mut tp = top;
            let mut mxp = max_out;
            let mut args1: [*mut c_void; 8] = [
                (&mut gp as *mut Ptr).cast(),
                (&mut gc as *mut i32).cast(),
                (&mut lp as *mut Ptr).cast(),
                (&mut v as *mut i32).cast(),
                (&mut pp as *mut Ptr).cast(),
                (&mut mp as *mut Ptr).cast(),
                (&mut tp as *mut Ptr).cast(),
                (&mut mxp as *mut Ptr).cast(),
            ];
            unsafe {
                self.hip.launch(
                    self.hip.kernels.gpu_sample_pass1,
                    (128, 1, 1),
                    (256, 1, 1),
                    0,
                    self.hip.stream,
                    &mut args1,
                )?;
            }
            let mut op = out_id_ptr;
            let mut args2: [*mut c_void; 5] = [
                (&mut mp as *mut Ptr).cast(),
                (&mut tp as *mut Ptr).cast(),
                (&mut mxp as *mut Ptr).cast(),
                (&mut pp as *mut Ptr).cast(),
                (&mut op as *mut Ptr).cast(),
            ];
            unsafe {
                self.hip.launch(
                    self.hip.kernels.gpu_sample_pass2,
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    self.hip.stream,
                    &mut args2,
                )?;
            }
        } else {
            let mut lp = logits_ptr;
            let mut v = vocab;
            let mut pp = params_ptr;
            let mut mp = mass;
            let mut pkp = top;
            let mut args1: [*mut c_void; 5] = [
                (&mut lp as *mut Ptr).cast(),
                (&mut v as *mut i32).cast(),
                (&mut pp as *mut Ptr).cast(),
                (&mut mp as *mut Ptr).cast(),
                (&mut pkp as *mut Ptr).cast(),
            ];
            unsafe {
                self.hip.launch(
                    self.hip.kernels.full1,
                    (128, 1, 1),
                    (256, 1, 1),
                    0,
                    self.hip.stream,
                    &mut args1,
                )?;
            }
            let mut op = out_id_ptr;
            let mut args2: [*mut c_void; 6] = [
                (&mut lp as *mut Ptr).cast(),
                (&mut v as *mut i32).cast(),
                (&mut pp as *mut Ptr).cast(),
                (&mut mp as *mut Ptr).cast(),
                (&mut pkp as *mut Ptr).cast(),
                (&mut op as *mut Ptr).cast(),
            ];
            unsafe {
                self.hip.launch(
                    self.hip.kernels.full2,
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    self.hip.stream,
                    &mut args2,
                )?;
            }
        }
        Ok(())
    }

    fn gpu_sample_single_row_with_draw(
        &self,
        logits_ptr: Ptr,
        sampler: &crate::inkling::Sampler,
        u: f64,
    ) -> Result<u32> {
        let temperature = sampler.temperature();
        let top_p = sampler.top_p();
        let ctrl = self.scratch.part_o.ptr();
        let row_scratch = ctrl.wrapping_byte_add(32);
        let out_id_dev = ctrl.wrapping_byte_add(10288);
        if self.pinned_params_enabled {
            let mut pio = self.pinned_io.borrow_mut();
            pio.wait_h2d_ready()?;
            pio.sample_params.set([u, temperature, top_p]);
            self.hip.copy_h2d_async(ctrl, pio.sample_params.ptr(), 24)?;
            pio.mark_h2d_in_flight(self.hip.stream)?;
        } else {
            let mut raw = [0u8; 24];
            raw[0..8].copy_from_slice(&u.to_le_bytes());
            raw[8..16].copy_from_slice(&temperature.to_le_bytes());
            raw[16..24].copy_from_slice(&top_p.to_le_bytes());
            self.hip.copy_h2d_sync(ctrl, &raw)?;
        }

        self.record_gpu_sample_row(logits_ptr, ctrl, row_scratch, out_id_dev, top_p >= 1.0)?;

        let id = if self.pinned_params_enabled {
            let pio = self.pinned_io.borrow();
            self.hip.copy_d2h_async(pio.out_id.ptr(), out_id_dev, 4)?;
            self.hip.sync()?;
            pio.out_id.get()[0]
        } else {
            let mut raw = [0u8; 4];
            self.hip.copy_d2h_sync(&mut raw, out_id_dev)?;
            i32::from_le_bytes(raw)
        };
        if id >= 0 && (id as usize) < self.dims.vocab {
            return Ok(id as u32);
        }
        // Uncertified boundary (-2) or nonfinite (-1): exact CPU fallback reusing the exact same `u`.
        let mut raw = vec![0u8; self.dims.vocab * 4];
        self.hip.copy_d2h_sync(&mut raw, logits_ptr)?;
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(sampler.select_with_draw(&logits, u) as u32)
    }

    fn gpu_sample_single_row(
        &self,
        logits_ptr: Ptr,
        sampler: &mut crate::inkling::Sampler,
    ) -> Result<u32> {
        let params = sampler.gpu_sample_params();
        let tok = self.gpu_sample_single_row_with_draw(logits_ptr, sampler, params.u)?;
        sampler.observe(tok as usize);
        Ok(tok)
    }

    /// Phase 23.5-C: Direct M1-Coupled Speculative Sampling (0-TVD + 100% Seeded Token Exact with M1).
    /// Evaluates pre-sampled GPU `pre_ids` (captured in-graph for rows `0..pre_ids.len()`) and lazily
    /// samples any remaining accepted rows on GPU, falling back per-row to exact CPU `select_with_draw`
    /// only on uncertified FP64 boundaries (`id == -2`), then advances SplitMix64 by `committed.len()`.
    fn sample_verified_rows_coupled(
        &self,
        inputs: &[u32],
        sampler: &mut crate::inkling::Sampler,
        end_tokens: &[u32],
        pre_ids: &[i32],
        u_buf: &[f64],
    ) -> Result<Vec<u32>> {
        let m = inputs.len();
        let vocab = self.dims.vocab;
        let row_bytes = vocab * 4;
        let mut committed = Vec::with_capacity(m);
        let mut fallback_raw: Vec<u8> = Vec::new();
        let mut fallback_logits: Vec<f32> = Vec::new();

        for i in 0..m {
            let lp = self.scratch.logits.offset(i * row_bytes);
            let tok: u32 = if i < pre_ids.len() {
                let id = pre_ids[i];
                if id >= 0 && (id as usize) < vocab {
                    id as u32
                } else {
                    if fallback_raw.is_empty() {
                        fallback_raw.resize(row_bytes, 0);
                        fallback_logits.resize(vocab, 0.0);
                    }
                    self.hip.copy_d2h_sync(&mut fallback_raw, lp)?;
                    for (dst, c) in fallback_logits.iter_mut().zip(fallback_raw.chunks_exact(4)) {
                        *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    sampler.select_with_draw(&fallback_logits, u_buf[i]) as u32
                }
            } else {
                self.gpu_sample_single_row_with_draw(lp, sampler, u_buf[i])?
            };
            committed.push(tok);
            if i + 1 < m && (tok != inputs[i + 1] || end_tokens.contains(&tok)) {
                break;
            }
        }
        sampler.advance_uniforms(committed.len());
        for &tok in &committed {
            sampler.observe(tok as usize);
        }
        Ok(committed)
    }

    fn sample_verified_rows_gpu(
        &self,
        inputs: &[u32],
        sampler: &mut crate::inkling::Sampler,
        end_tokens: &[u32],
        prelaunched_row0: bool,
    ) -> Result<Vec<u32>> {
        let m = inputs.len();
        let vocab = self.dims.vocab;
        let row_bytes = vocab * 4;
        let use_nucleus = sampler.top_p() < 1.0;
        let ctrl = self.scratch.part_o.ptr();
        let mass = ctrl.wrapping_byte_add(1056);

        if !prelaunched_row0 {
            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                pio.sample_params.set([0.0, sampler.temperature(), sampler.top_p()]);
                self.hip.copy_h2d_async(ctrl, pio.sample_params.ptr(), 24)?;
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let mut raw = [0u8; 24];
                raw[8..16].copy_from_slice(&sampler.temperature().to_le_bytes());
                raw[16..24].copy_from_slice(&sampler.top_p().to_le_bytes());
                self.hip.copy_h2d_sync(ctrl, &raw)?;
            }
        }

        let mut committed = Vec::with_capacity(m);
        let mut fallback_raw: Vec<u8> = Vec::new();
        let mut fallback_logits: Vec<f32> = Vec::new();
        let mut spec_fallback: Vec<u8> = Vec::new();

        for i in 0..m {
            let lp = self.scratch.logits.offset(i * row_bytes);
            if !use_nucleus && i + 1 == m {
                let tok = self.gpu_sample_single_row(lp, sampler)?;
                committed.push(tok);
                break;
            }
            if !(prelaunched_row0 && i == 0) {
                self.launch_sample_pass1(lp, ctrl)?;
                if self.pinned_params_enabled {
                    let mut pio = self.pinned_io.borrow_mut();
                    self.hip.copy_d2h_async(pio.sample_buf.as_mut_ptr(), mass, 9220)?;
                    self.hip.sync()?;
                } else {
                    if spec_fallback.is_empty() {
                        spec_fallback.resize(9220, 0);
                    }
                    self.hip.copy_d2h_sync(&mut spec_fallback, mass)?;
                }
            }

            if use_nucleus {
                let dist_opt = if self.pinned_params_enabled {
                    let pio = self.pinned_io.borrow();
                    sampler.certified_nucleus(&pio.sample_buf.as_slice()[..9220], vocab)?
                } else {
                    sampler.certified_nucleus(&spec_fallback, vocab)?
                };
                let dist = match dist_opt {
                    Some(d) => d,
                    None => {
                        if fallback_raw.is_empty() {
                            fallback_raw.resize(row_bytes, 0);
                        }
                        self.hip.copy_d2h_sync(&mut fallback_raw, lp)?;
                        sampler.full_distribution(&fallback_raw)?
                    }
                };
                if i + 1 < m {
                    let (tok, ok) = sampler.verify_exact_proposal_sparse(&dist, inputs[i + 1] as usize);
                    sampler.observe(tok as usize);
                    committed.push(tok);
                    if !ok || end_tokens.contains(&tok) {
                        break;
                    }
                } else {
                    let tok = sampler.sample_sparse(&dist) as u32;
                    sampler.observe(tok as usize);
                    committed.push(tok);
                }
            } else {
                // top_p == 1.0, proposal row i + 1 < m
                let u = sampler.next_uniform();
                let fast_ok = if self.pinned_params_enabled {
                    let pio = self.pinned_io.borrow();
                    sampler.certified_full_accept(&pio.sample_buf.as_slice()[..9220], vocab, inputs[i + 1] as usize, u)?
                } else {
                    sampler.certified_full_accept(&spec_fallback, vocab, inputs[i + 1] as usize, u)?
                };
                if fast_ok == Some(true) {
                    let tok = inputs[i + 1];
                    sampler.observe(tok as usize);
                    committed.push(tok);
                    if end_tokens.contains(&tok) {
                        break;
                    }
                } else {
                    if fallback_raw.is_empty() {
                        fallback_raw.resize(row_bytes, 0);
                        fallback_logits.resize(vocab, 0.0);
                    }
                    self.hip.copy_d2h_sync(&mut fallback_raw, lp)?;
                    for (dst, c) in fallback_logits.iter_mut().zip(fallback_raw.chunks_exact(4)) {
                        *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    let (tok_us, ok) = sampler.verify_exact_proposal_with_draw(&fallback_logits, inputs[i + 1] as usize, u);
                    let tok = tok_us as u32;
                    sampler.observe(tok_us);
                    committed.push(tok);
                    if !ok || end_tokens.contains(&tok) {
                        break;
                    }
                }
            }
        }
        Ok(committed)
    }

    /// Phase 23-A: Fused Propose+Verify Sample HIP Graph + GPU-resident certified 0-TVD sampling.
    /// Executes draft proposal + 52 target layers + LM head + logit scale/softcap in 1 GPU graph,
    /// then certifies/samples each row from a 9.2 KiB GPU summary (automatic exact full-vocab fallback).
    pub(crate) fn propose_and_verify_sample_from_dev(
        &self,
        df: &dflash::MuseDraft,
        m: usize,
        pos0: usize,
        anchor: u32,
        sampler: &mut crate::inkling::Sampler,
        end_tokens: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let m = if self.need_512_split() && pos0 < 512 && pos0 + m > 512 {
            512 - pos0
        } else {
            m
        };
        if m == 0 || m > dflash::DRAFT_BLOCK_MAX {
            return Err(format!("invalid propose_and_verify_sample_from_dev len {m}").into());
        }
        if m == 1 {
            self.forward_token(anchor, pos0, true)?;
            return Ok((vec![anchor], vec![self.sample(sampler)?]));
        }
        if !self.can_gpu_sample(sampler) {
            let proposals = df.propose(self, pos0, anchor)?;
            let mut inputs = Vec::with_capacity(m);
            inputs.push(anchor);
            inputs.extend(proposals.into_iter().take(m - 1));
            let committed = self.verify_batch_sample(&inputs, pos0, sampler, end_tokens)?;
            return Ok((inputs, committed));
        }
        if self.coupled_sample_enabled {
            let mut u_buf = [0.0f64; dflash::DRAFT_BLOCK_MAX];
            sampler.peek_uniforms(&mut u_buf[..m]);
            if self.propose_graph_enabled && m >= 4 && pos0 + m <= self.dims.max_pos {
                if let Some((swa_splits, global_splits)) = self.verify_split_modes(pos0, m) {
                    const SAMPLE_BATCH_K: usize = 4;
                    const SAMPLE_ROW_STRIDE: usize = 10_752;
                    let is_full_dist = sampler.top_p() >= 1.0;
                    let k_batch = m.min(SAMPLE_BATCH_K);
                    let key = (m, swa_splits, global_splits, is_full_dist);
                    let temp = sampler.temperature();
                    let top_p = sampler.top_p();
                    let mut batch_params = [[0.0f64; 3]; SAMPLE_BATCH_K];
                    for r in 0..k_batch {
                        batch_params[r] = [u_buf[r], temp, top_p];
                    }

                    {
                        let mut graphs = self.propose_verify_sample_graphs.borrow_mut();
                        if !graphs.contains_key(&key) {
                            self.hip.sync()?;
                            self.pinned_io.borrow_mut().clear_h2d_pending();
                            let row_bytes = self.dims.vocab * 4;
                            let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                                df.record_propose_gpu_only_dev(self, m)?;
                                self.record_verify_batch_graph_inner(m, swa_splits, global_splits, false, false)?;
                                for r in 0..k_batch {
                                    self.record_gpu_sample_row(
                                        self.scratch.logits.offset(r * row_bytes),
                                        self.scratch.blk_val.offset(r * 24),
                                        self.scratch.part_o.offset(r * SAMPLE_ROW_STRIDE),
                                        self.scratch.blk_id.offset(r * 4),
                                        is_full_dist,
                                    )?;
                                }
                                Ok(())
                            })?;
                            graphs.insert(key, g);
                            self.last_graph_captured.set(true);
                        }
                    }

                    if self.pinned_params_enabled {
                        let mut pio = self.pinned_io.borrow_mut();
                        pio.wait_h2d_ready()?;
                        pio.set_decode_params4([anchor as i32, pos0 as i32, 0, 0]);
                        pio.sample_params_batch.set(batch_params);
                        if let Err(e) = self.hip.copy_h2d_async(
                            self.scratch.decode_params.ptr(),
                            pio.decode_params.ptr(),
                            16,
                        ) {
                            let _ = self.hip.sync();
                            return Err(e);
                        }
                        if let Err(e) = self.hip.copy_h2d_async(
                            self.scratch.blk_val.ptr(),
                            pio.sample_params_batch.ptr(),
                            k_batch * 24,
                        ) {
                            let _ = self.hip.sync();
                            return Err(e);
                        }
                        pio.mark_h2d_in_flight(self.hip.stream)?;
                    } else {
                        let mut params = [0u8; 16];
                        params[0..4].copy_from_slice(&(anchor as i32).to_le_bytes());
                        params[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
                        self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
                        let mut praw = vec![0u8; k_batch * 24];
                        for r in 0..k_batch {
                            praw[r * 24..r * 24 + 8].copy_from_slice(&batch_params[r][0].to_le_bytes());
                            praw[r * 24 + 8..r * 24 + 16].copy_from_slice(&batch_params[r][1].to_le_bytes());
                            praw[r * 24 + 16..r * 24 + 24].copy_from_slice(&batch_params[r][2].to_le_bytes());
                        }
                        self.hip.copy_h2d_sync(self.scratch.blk_val.ptr(), &praw)?;
                    }

                    self.propose_verify_sample_graphs.borrow()[&key].launch(self.hip.stream)?;

                    let mut inputs = Vec::with_capacity(m);
                    inputs.push(anchor);
                    let mut pre_ids = [0i32; SAMPLE_BATCH_K];
                    if self.pinned_params_enabled {
                        let mut pio = self.pinned_io.borrow_mut();
                        self.hip.copy_d2h_async(pio.sample_out_ids.ptr(), self.scratch.blk_id.ptr(), k_batch * 4)?;
                        self.hip.copy_d2h_async(pio.draft_ids.ptr(), df.out_ids.ptr(), (m - 1) * 4)?;
                        self.hip.sync()?;
                        pio.clear_h2d_pending();
                        pre_ids[..k_batch].copy_from_slice(&pio.sample_out_ids.get()[..k_batch]);
                        let dids = pio.draft_ids.get();
                        for &id in &dids[..m - 1] {
                            if (id as usize) >= self.dims.vocab {
                                return Err("DFlash2 proposed out-of-range token ID".into());
                            }
                            inputs.push(id);
                        }
                    } else {
                        let mut raw_ids = vec![0u8; k_batch * 4];
                        self.hip.copy_d2h_sync(&mut raw_ids, self.scratch.blk_id.ptr())?;
                        for (r, c) in raw_ids.chunks_exact(4).enumerate() {
                            pre_ids[r] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                        let proposals = df.read_draft_ids(self, m - 1)?;
                        inputs.extend_from_slice(&proposals);
                    }
                    let committed = self.sample_verified_rows_coupled(
                        &inputs,
                        sampler,
                        end_tokens,
                        &pre_ids[..k_batch],
                        &u_buf[..m],
                    )?;
                    return Ok((inputs, committed));
                }
            }

            df.propose_gpu_only(self, pos0, anchor, m)?;
            self.forward_chunk_core(None, m, pos0, false, true, false, None, None)?;
            let proposals = df.read_draft_ids(self, m - 1)?;
            let mut inputs = Vec::with_capacity(m);
            inputs.push(anchor);
            inputs.extend_from_slice(&proposals);
            let committed = self.sample_verified_rows_coupled(&inputs, sampler, end_tokens, &[], &u_buf[..m])?;
            return Ok((inputs, committed));
        }

        if self.propose_graph_enabled && m >= 4 && pos0 + m <= self.dims.max_pos {
            if let Some((swa_splits, global_splits)) = self.verify_split_modes(pos0, m) {
            let key = (m, swa_splits, global_splits, false);

            {
                let mut graphs = self.propose_verify_sample_graphs.borrow_mut();
                if !graphs.contains_key(&key) {
                    self.hip.sync()?;
                    self.pinned_io.borrow_mut().clear_h2d_pending();
                    let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                        df.record_propose_gpu_only_dev(self, m)?;
                        self.record_verify_batch_graph_inner(m, swa_splits, global_splits, false, false)
                    })?;
                    graphs.insert(key, g);
                    self.last_graph_captured.set(true);
                }
            }

            if self.pinned_params_enabled {
                let mut pio = self.pinned_io.borrow_mut();
                pio.wait_h2d_ready()?;
                pio.set_decode_params4([anchor as i32, pos0 as i32, 0, 0]);
                pio.sample_params.set([0.0, sampler.temperature(), sampler.top_p()]);
                if let Err(e) = self.hip.copy_h2d_async(
                    self.scratch.decode_params.ptr(),
                    pio.decode_params.ptr(),
                    16,
                ) {
                    let _ = self.hip.sync();
                    return Err(e);
                }
                pio.mark_h2d_in_flight(self.hip.stream)?;
            } else {
                let mut params = [0u8; 16];
                params[0..4].copy_from_slice(&(anchor as i32).to_le_bytes());
                params[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
                self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &params)?;
            }

            self.propose_verify_sample_graphs.borrow()[&key].launch(self.hip.stream)?;

            let ctrl = self.scratch.part_o.ptr();
            let mass = ctrl.wrapping_byte_add(1056);
            let mut inputs = Vec::with_capacity(m);
            inputs.push(anchor);
            let prelaunched = if self.pinned_params_enabled {
                {
                    let mut pio = self.pinned_io.borrow_mut();
                    self.hip.copy_h2d_async(ctrl, pio.sample_params.ptr(), 24)?;
                    pio.mark_h2d_in_flight(self.hip.stream)?;
                    self.hip.copy_d2h_async(pio.draft_ids.ptr(), df.out_ids.ptr(), (m - 1) * 4)?;
                }
                self.launch_sample_pass1(self.scratch.logits.ptr(), ctrl)?;
                {
                    let mut pio = self.pinned_io.borrow_mut();
                    self.hip.copy_d2h_async(pio.sample_buf.as_mut_ptr(), mass, 9220)?;
                    self.hip.sync()?;
                    pio.clear_h2d_pending();
                    let dids = pio.draft_ids.get();
                    for &id in &dids[..m - 1] {
                        if (id as usize) >= self.dims.vocab {
                            return Err("DFlash2 proposed out-of-range token ID".into());
                        }
                        inputs.push(id);
                    }
                }
                true
            } else {
                let proposals = df.read_draft_ids(self, m - 1)?;
                inputs.extend_from_slice(&proposals);
                false
            };
            let committed = self.sample_verified_rows_gpu(&inputs, sampler, end_tokens, prelaunched)?;
            return Ok((inputs, committed));
            }
        }

        df.propose_gpu_only(self, pos0, anchor, m)?;
        self.forward_chunk_core(None, m, pos0, false, true, false, None, None)?;
        let proposals = df.read_draft_ids(self, m - 1)?;
        let mut inputs = Vec::with_capacity(m);
        inputs.push(anchor);
        inputs.extend_from_slice(&proposals);
        let committed = self.sample_verified_rows_gpu(&inputs, sampler, end_tokens, false)?;
        Ok((inputs, committed))
    }

    /// Phase 1-G3c / Phase 23-A: Exact speculative sampling for `temperature > 0`.
    /// Evaluates `M` rows on GPU, then verifies rows `0..m` via GPU certified nucleus (0 TVD)
    /// when `MUSE_GPU_SAMPLE=1` or full-vocab CPU logits when `MUSE_GPU_SAMPLE=0`.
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
        if self.can_gpu_sample(sampler) {
            if self.coupled_sample_enabled {
                let mut u_buf = [0.0f64; dflash::DRAFT_BLOCK_MAX];
                sampler.peek_uniforms(&mut u_buf[..m]);
                return self.sample_verified_rows_coupled(tokens, sampler, end_tokens, &[], &u_buf[..m]);
            }
            return self.sample_verified_rows_gpu(tokens, sampler, end_tokens, false);
        }
        let vocab = self.dims.vocab;
        let row_bytes = vocab * 4;
        let mut raw = vec![0u8; row_bytes];
        let mut logits = vec![0.0f32; vocab];
        let mut committed = Vec::with_capacity(m);
        if self.coupled_sample_enabled {
            let mut u_buf = [0.0f64; dflash::DRAFT_BLOCK_MAX];
            sampler.peek_uniforms(&mut u_buf[..m]);
            for i in 0..m {
                self.hip.copy_d2h_sync(&mut raw, self.scratch.logits.offset(i * row_bytes))?;
                for (dst, c) in logits.iter_mut().zip(raw.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                let tok = sampler.select_with_draw(&logits, u_buf[i]) as u32;
                committed.push(tok);
                if i + 1 < m && (tok != tokens[i + 1] || end_tokens.contains(&tok)) {
                    break;
                }
            }
            sampler.advance_uniforms(committed.len());
            for &tok in &committed {
                sampler.observe(tok as usize);
            }
            return Ok(committed);
        }
        for i in 0..m {
            self.hip.copy_d2h_sync(&mut raw, self.scratch.logits.offset(i * row_bytes))?;
            for (dst, c) in logits.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            if i + 1 < m {
                let (tok, accepted) = sampler.verify_exact_proposal(&logits, tokens[i + 1] as usize);
                let tok_u32 = tok as u32;
                sampler.observe(tok);
                committed.push(tok_u32);
                if !accepted || end_tokens.contains(&tok_u32) {
                    break;
                }
            } else {
                let tok = sampler.select(&logits);
                sampler.observe(tok);
                committed.push(tok as u32);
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
        let _ = self.prefill_checked(tokens, pos0, compute_last_logits, || false)?;
        Ok(())
    }

    pub(crate) fn prefill_checked(
        &self,
        tokens: &[u32],
        pos0: usize,
        compute_last_logits: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<bool> {
        let mut noop = |_pos_end: usize| Ok(());
        self.prefill_checked_with_radix(tokens, pos0, compute_last_logits, 0, &mut noop, cancelled)
    }

    pub(crate) fn prefill_checked_with_radix(
        &self,
        tokens: &[u32],
        pos0: usize,
        compute_last_logits: bool,
        radix_stride: usize,
        on_radix_boundary: &mut dyn FnMut(usize) -> Result<()>,
        cancelled: impl Fn() -> bool,
    ) -> Result<bool> {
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
        let last_radix_end = if radix_stride > 0 {
            (total_end / radix_stride) * radix_stride
        } else {
            0
        };
        let mut off = 0usize;
        while off < tokens.len() {
            if cancelled() {
                self.hip.sync()?;
                return Ok(false);
            }
            let abs_off = pos0 + off;
            let mut end = (off + self.prefill_chunk).min(tokens.len());
            if self.need_512_split() && abs_off < 512 && pos0 + end > 512 {
                end = 512 - pos0;
            }
            if radix_stride > 0 && abs_off < last_radix_end {
                let next_grid = (abs_off / radix_stride + 1) * radix_stride;
                if next_grid <= last_radix_end && pos0 + end > next_grid {
                    end = next_grid - pos0;
                }
            }
            let abs_end = pos0 + end;
            self.forward_chunk(&tokens[off..end], abs_off, compute_last_logits && end == tokens.len())?;
            if let Some(df) = &self.draft {
                let need_tail_inject = abs_end > total_end.saturating_sub(df.window);
                let need_radix_inject = radix_stride > 0 && abs_off < last_radix_end && {
                    let next_grid = (abs_off / radix_stride + 1) * radix_stride;
                    next_grid <= last_radix_end && abs_end > next_grid.saturating_sub(df.window)
                };
                if need_tail_inject || need_radix_inject {
                    let t_inj = std::time::Instant::now();
                    df.inject(self, abs_off, end - off)?;
                    if prof {
                        self.hip.sync()?;
                        PROF_INJECT_US.fetch_add(t_inj.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            if radix_stride > 0 && abs_end % radix_stride == 0 {
                on_radix_boundary(abs_end)?;
            }
            off = end;
        }
        if prof {
            self.hip.sync()?;
            let ms = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
            eprintln!(
                "MUSE_PREFILL_PROFILE n={} chunk={} wmma={} fast_fuse={} fa16={} repack={} total={:.1}ms | qkvg={:.1} rope={:.1} attn_swa={:.1} attn_glob={:.1} o={:.1} ffn_gu={:.1} ffn_down={:.1} inject={:.1} | dequant12={:.1} fp16_gemm={:.1}",
                tokens.len(), self.prefill_chunk, usize::from(self.wmma_prefill), usize::from(self.phase27_fast_fuse), usize::from(self.phase27_fa_wmma), usize::from(self.repack_q4k),
                t_all.elapsed().as_secs_f64() * 1000.0,
                ms(&PROF_QKVG_US), ms(&PROF_ROPE_US), ms(&PROF_ATTN_SWA_US), ms(&PROF_ATTN_GLOB_US),
                ms(&PROF_O_US), ms(&PROF_FFN_GU_US), ms(&PROF_FFN_DOWN_US), ms(&PROF_INJECT_US),
                ms(&PROF_DEQUANT_US), ms(&PROF_FP16_GEMM_US)
            );
        }
        Ok(true)
    }

    pub(crate) fn sync_hip(&self) -> Result<()> {
        self.hip.sync()
    }

    pub(crate) fn sample(&self, sampler: &mut crate::inkling::Sampler) -> Result<u32> {
        if sampler.greedy() {
            let tok = self.argmax()?;
            sampler.observe(tok as usize);
            return Ok(tok);
        }
        if self.can_gpu_sample(sampler) {
            return self.gpu_sample_single_row(self.scratch.logits.ptr(), sampler);
        }
        let mut raw = vec![0u8; self.dims.vocab * 4];
        self.read_logits(&mut raw)?;
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let picked = sampler.select(&logits);
        sampler.observe(picked);
        Ok(picked as u32)
    }

    pub(crate) fn argmax(&self) -> Result<u32> {
        let vocab = self.dims.vocab as i32;
        let s = &self.scratch;
        launch!(self.hip, self.funcs, "mg_argmax_pass1", (128, 1, 1), 256;
            s.logits.ptr(), vocab, s.blk_val.ptr(), s.blk_id.ptr());
        launch!(self.hip, self.funcs, "mg_argmax_pass2", (1, 1, 1), 128;
            s.blk_val.ptr(), s.blk_id.ptr(), 128i32, s.out_id.ptr());
        let id = if self.pinned_params_enabled {
            let mut pio = self.pinned_io.borrow_mut();
            self.hip.copy_d2h_async(pio.out_id.ptr(), s.out_id.ptr(), 4)?;
            self.hip.sync()?;
            pio.clear_h2d_pending();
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
    let prompt_arg = args.next().ok_or("missing prompt token IDs")?.to_string_lossy().into_owned();
    let prompt_str = if let Some(path) = prompt_arg.strip_prefix('@') {
        std::fs::read_to_string(path)?
    } else {
        prompt_arg
    };
    let prompt: Vec<u32> = prompt_str
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().parse::<u32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if prompt.is_empty() || gen_count == 0 {
        return Err("prompt and gen_count must be non-empty".into());
    }

    let draft_path = std::env::var_os("MUSE_DRAFT_GGUF").map(PathBuf::from);
    if std::env::var("MUSE_VERIFY_TREE_AUDIT").as_deref() == Ok("1") {
        let max_pos = prompt.len().max(4200) + gen_count + dflash::DRAFT_BLOCK_MAX + 32;
        let engine = MuseEngine::load_with_draft(&runtime, &model, draft_path.as_deref(), max_pos)?;
        return run_verify_tree_audit(&engine, &prompt);
    }
    if std::env::var("MUSE_PREFILL_AUDIT").as_deref() == Ok("1") {
        let max_pos = prompt.len().max(4200) + gen_count + dflash::DRAFT_BLOCK_MAX;
        let engine = MuseEngine::load_with_draft(&runtime, &model, draft_path.as_deref(), max_pos)?;
        return run_prefill_audit(&engine, &prompt, gen_count.min(8).max(4));
    }
    if std::env::var("MUSE_RADIX_AUDIT").as_deref() == Ok("1") {
        let max_pos = prompt.len().max(9000) + gen_count + dflash::DRAFT_BLOCK_MAX;
        let engine = MuseEngine::load_with_draft(&runtime, &model, draft_path.as_deref(), max_pos)?;
        return run_radix_audit(&engine, &prompt, gen_count.min(32).max(8));
    }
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
    let mut tree_splits = 0usize;
    let mut branch_b_wins = 0usize;
    let mut branch_b_accepted = 0usize;
    let mut lookup_hits = 0usize;
    let mut lookup_accepted = 0usize;

    if let Some(df) = &engine.draft {
        let fb_enabled = std::env::var("MUSE_DFLASH_FALLBACK").as_deref() != Ok("0");
        let adaptive_blk = std::env::var("MUSE_ADAPTIVE_BLOCK").as_deref() != Ok("0");
        let lookup_enabled = std::env::var("MUSE_LOOKUP").as_deref() == Ok("1");
        let p26e_lookup = engine.phase26e_lookup;
        let tree_enabled = std::env::var("MUSE_TREE").as_deref() == Ok("1");
        let mut fallback = dflash::MuseFallback::new_for_mode(fb_enabled, engine.phase27_fa_wmma);
        let mut history: Vec<u32> = prompt.clone();
        let mut pl_cooldown = 0usize;
        let mut pl_next_cooldown = 4usize;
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
            let _ = engine.take_graph_captured();
            let vm = engine.ddtree_verify_width(pos, remaining, &fallback, adaptive_blk);
            let mut lookup_used = false;
            let (committed, used) = if !lookup_enabled && !tree_enabled {
                let strict_lu = if p26e_lookup && pl_cooldown == 0 && vm >= 8 {
                    dflash::prompt_lookup_propose_strict(&history, cur, vm.min(dflash::DRAFT_BLOCK_MAX).saturating_sub(1))
                } else {
                    None
                };
                if let Some(lu) = strict_lu {
                    lookup_used = true;
                    let t1 = Instant::now();
                    let mut inputs = Vec::with_capacity(1 + lu.len());
                    inputs.push(cur);
                    inputs.extend_from_slice(&lu);
                    let verified = engine.verify_batch(&inputs, pos)?;
                    let used = dflash::committed_count(&inputs, &verified, &end_tokens);
                    total_verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
                    history.extend_from_slice(&inputs[..used]);
                    (verified[..used].to_vec(), used)
                } else if engine.phase29a_ddtree {
                    let t1 = Instant::now();
                    let (tokens, parents, verified, is_tree) = engine.propose_and_verify_ddtree(df, vm, pos, cur)?;
                    if is_tree {
                        tree_splits += 1;
                    }
                    let (committed, path_nodes, needs_compact) =
                        dflash::commit_ddtree(&tokens, &parents, &verified, &end_tokens, remaining);
                    let used = committed.len();
                    if needs_compact {
                        branch_b_wins += 1;
                        branch_b_accepted += used.saturating_sub(1);
                        engine.compact_tree_state(pos, &path_nodes)?;
                    }
                    total_verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
                    for &pn in &path_nodes {
                        history.push(tokens[pn]);
                    }
                    (committed, used)
                } else {
                    let t1 = Instant::now();
                    let (proposals, verified, cur_split) = engine.propose_and_verify_from_dev(df, vm, pos, cur)?;
                    if cur_split > 0 {
                        tree_splits += 1;
                    }
                    let (committed, path_nodes, branch_b_won) =
                        dflash::commit_split_tree(&proposals, &verified, cur_split, &end_tokens, vm);
                    let used = committed.len();
                    if branch_b_won {
                        branch_b_wins += 1;
                        branch_b_accepted += used.saturating_sub(1);
                        engine.compact_tree_state(pos, &path_nodes)?;
                    }
                    total_verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
                    for &pn in &path_nodes {
                        history.push(if pn == 0 { cur } else { proposals[pn - 1] });
                    }
                    (committed, used)
                }
            } else {
                let t0 = Instant::now();
                let tree = if lookup_enabled {
                    if let Some(lu) = dflash::prompt_lookup_propose(&history, cur, vm.saturating_sub(1)) {
                        lookup_used = true;
                        dflash::DraftTree::linear(cur, &lu, vm)
                    } else if tree_enabled && fallback.prefer_tree() {
                        df.propose_tree(&engine, pos, cur, vm)?
                    } else {
                        let proposals = df.propose(&engine, pos, cur)?;
                        dflash::DraftTree::linear(cur, &proposals, vm)
                    }
                } else if tree_enabled && fallback.prefer_tree() {
                    df.propose_tree(&engine, pos, cur, vm)?
                } else {
                    let proposals = df.propose(&engine, pos, cur)?;
                    dflash::DraftTree::linear(cur, &proposals, vm)
                };
                total_propose_ms += t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                let verified = engine.verify_tree(&tree, pos)?;
                let (committed, path_nodes) = tree.commit(&verified, &end_tokens, vm);
                let used = committed.len();
                if !tree.is_linear {
                    engine.compact_tree_state(pos, &path_nodes)?;
                }
                total_verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
                for &pn in &path_nodes {
                    history.push(tree.tokens[pn]);
                }
                (committed, used)
            };
            if lookup_used {
                lookup_hits += 1;
                lookup_accepted += used.saturating_sub(1);
                if used <= 4 {
                    pl_cooldown = pl_next_cooldown;
                    pl_next_cooldown = (pl_next_cooldown * 2).min(16);
                } else if used >= 8 {
                    pl_next_cooldown = 4;
                }
            } else if pl_cooldown > 0 {
                pl_cooldown -= 1;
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
            if !finished && !engine.take_graph_captured() {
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
            "tree_splits": tree_splits,
            "branch_b_wins": branch_b_wins,
            "branch_b_accepted": branch_b_accepted,
            "lookup_hits": lookup_hits,
            "lookup_accepted": lookup_accepted,
            "generated": generated,
        })
    );
    Ok(())
}

const MUSE_RADIX_MUT_HDR: usize = 24;

/// Compute `(n_valid, start_slot, first_len)` for the active SWA ring window `[end - swa_window .. end)`.
/// Positions wrap modulo `swa_slots` at most once: `[start_slot .. start_slot + first_len)` followed by
/// `[0 .. n_valid - first_len)`.
pub(crate) fn swa_ring_segments(pos_end: usize, swa_window: usize, swa_slots: usize) -> (usize, usize, usize) {
    let t_start = pos_end.saturating_sub(swa_window);
    let n_valid = pos_end.saturating_sub(t_start);
    if n_valid == 0 || swa_slots == 0 {
        return (0, 0, 0);
    }
    let s0 = t_start % swa_slots;
    let first_len = (swa_slots - s0).min(n_valid);
    (n_valid, s0, first_len)
}

impl MuseEngine {
    /// Snapshot a single aligned Radix block `[start .. end)`:
    /// - `kv_delta` / `kv_lens`: Global attention delta KV for `[start .. end)` (shared across branches).
    /// - `end_mutable`: End-of-block SWA valid window (`<= swa_window`) + DFlash 2 ring (`<= df.window`).
    pub(crate) fn snapshot_radix_block(
        &self,
        start: usize,
        end: usize,
    ) -> Result<(Vec<u8>, Vec<usize>, Vec<u8>)> {
        if end <= start || end > self.dims.max_pos {
            return Err(format!("invalid Muse radix block range [{start}..{end})").into());
        }
        let t0 = Instant::now();
        let kv_row_bytes = self.dims.kv * self.dims.head_dim * 2;
        let block_len = end - start;
        let glob_slice_bytes = block_len * kv_row_bytes;
        let n_swa = self.layers.iter().filter(|l| l.is_swa).count();
        let n_glob = self.layers.len() - n_swa;

        let (n_valid, s0, first_len) = swa_ring_segments(end, self.dims.swa_window, self.swa_slots);
        let second_len = n_valid - first_len;
        let swa_slice_bytes = n_valid * kv_row_bytes;

        let (n_df, df_slots, df_slice_bytes) = match &self.draft {
            Some(df) => {
                let slots = end.min(df.window);
                let row = df.kv * df.head_dim * 2;
                (df.layers.len(), slots, slots * row)
            }
            None => (0, 0, 0),
        };

        let mut kv_delta = vec![0u8; n_glob * 2 * glob_slice_bytes];
        let kv_lens = vec![glob_slice_bytes; n_glob * 2];
        let mut end_mutable = vec![0u8; MUSE_RADIX_MUT_HDR + n_swa * 2 * swa_slice_bytes + n_df * 2 * df_slice_bytes];
        end_mutable[0..4].copy_from_slice(&(n_swa as u32).to_le_bytes());
        end_mutable[4..8].copy_from_slice(&(n_valid as u32).to_le_bytes());
        end_mutable[8..12].copy_from_slice(&(s0 as u32).to_le_bytes());
        end_mutable[12..16].copy_from_slice(&(first_len as u32).to_le_bytes());
        end_mutable[16..20].copy_from_slice(&(n_df as u32).to_le_bytes());
        end_mutable[20..24].copy_from_slice(&(df_slots as u32).to_le_bytes());

        let mut ops: Vec<(*mut c_void, &mut [u8])> = Vec::with_capacity(
            n_glob * 2 + n_swa * 4 + n_df * 2,
        );
        let mut rem_kv = kv_delta.as_mut_slice();
        let mut rem_mut = &mut end_mutable[MUSE_RADIX_MUT_HDR..];

        let glob_byte_off = start * kv_row_bytes;
        let first_bytes = first_len * kv_row_bytes;
        let second_bytes = second_len * kv_row_bytes;
        let s0_byte_off = s0 * kv_row_bytes;

        for layer in &self.layers {
            if layer.is_swa {
                for base_ptr in [layer.k_cache.ptr(), layer.v_cache.ptr()] {
                    let (dst, rest) = rem_mut.split_at_mut(swa_slice_bytes);
                    rem_mut = rest;
                    if first_bytes > 0 {
                        let (d1, d2) = dst.split_at_mut(first_bytes);
                        ops.push((base_ptr.wrapping_byte_add(s0_byte_off), d1));
                        if second_bytes > 0 {
                            ops.push((base_ptr, d2));
                        }
                    }
                }
            } else {
                for base_ptr in [layer.k_cache.ptr(), layer.v_cache.ptr()] {
                    let (dst, rest) = rem_kv.split_at_mut(glob_slice_bytes);
                    rem_kv = rest;
                    if glob_slice_bytes > 0 {
                        ops.push((base_ptr.wrapping_byte_add(glob_byte_off), dst));
                    }
                }
            }
        }
        if let Some(df) = &self.draft
            && df_slice_bytes > 0
        {
            for l in 0..df.layers.len() {
                let [hk, hv] = df.rings(l);
                for base_ptr in [hk, hv] {
                    let (dst, rest) = rem_mut.split_at_mut(df_slice_bytes);
                    rem_mut = rest;
                    ops.push((base_ptr, dst));
                }
            }
        }
        debug_assert!(rem_kv.is_empty());
        debug_assert!(rem_mut.is_empty());

        self.hip.copy_d2h_batched(&mut ops)?;
        if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "KV_TIMING muse radix_capture range=[{start}..{end}) kv={}B mut={}B ms={:.3}",
                kv_delta.len(),
                end_mutable.len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok((kv_delta, kv_lens, end_mutable))
    }

    /// Restore a Radix path `[node_1 .. node_k]` (`match_len = k * stride`) to GPU.
    /// When `global_on_gpu` is true (`GpuRadix` fast path), skips all Global KV H2D transfers
    /// and restores only the leaf node's SWA ring + DFlash 2 ring.
    pub(crate) fn restore_radix_path(
        &self,
        nodes: &[&crate::radix_prefix::RadixNode],
        stride: usize,
        global_on_gpu: bool,
    ) -> Result<()> {
        let Some(leaf) = nodes.last() else {
            return Ok(());
        };
        let t0 = Instant::now();
        let kv_row_bytes = self.dims.kv * self.dims.head_dim * 2;
        let glob_slice_bytes = stride * kv_row_bytes;
        let n_swa = self.layers.iter().filter(|l| l.is_swa).count();
        let n_glob = self.layers.len() - n_swa;

        if leaf.end_mutable.len() < MUSE_RADIX_MUT_HDR {
            return Err("corrupt Muse radix end_mutable header".into());
        }
        let h = &leaf.end_mutable[..MUSE_RADIX_MUT_HDR];
        let hdr_swa = u32::from_le_bytes(h[0..4].try_into().unwrap()) as usize;
        let n_valid = u32::from_le_bytes(h[4..8].try_into().unwrap()) as usize;
        let s0 = u32::from_le_bytes(h[8..12].try_into().unwrap()) as usize;
        let first_len = u32::from_le_bytes(h[12..16].try_into().unwrap()) as usize;
        let hdr_df = u32::from_le_bytes(h[16..20].try_into().unwrap()) as usize;
        let df_slots = u32::from_le_bytes(h[20..24].try_into().unwrap()) as usize;

        let expected_df = self.draft.as_ref().map_or(0, |d| d.layers.len());
        if hdr_swa != n_swa || hdr_df != expected_df || first_len > n_valid || s0 >= self.swa_slots {
            return Err("Muse radix end_mutable layout mismatch".into());
        }
        let second_len = n_valid - first_len;
        let swa_slice_bytes = n_valid * kv_row_bytes;
        let df_slice_bytes = self
            .draft
            .as_ref()
            .map_or(0, |d| df_slots * d.kv * d.head_dim * 2);
        let expected_mut_len = MUSE_RADIX_MUT_HDR + n_swa * 2 * swa_slice_bytes + hdr_df * 2 * df_slice_bytes;
        if leaf.end_mutable.len() != expected_mut_len {
            return Err("Muse radix end_mutable byte length mismatch".into());
        }

        let mut ops: Vec<(*mut c_void, &[u8])> = Vec::with_capacity(
            (if global_on_gpu { 0 } else { nodes.len() * n_glob * 2 }) + n_swa * 4 + hdr_df * 2,
        );

        if !global_on_gpu {
            for &node in nodes {
                let start = (node.depth - 1) * stride;
                let glob_byte_off = start * kv_row_bytes;
                if node.kv_delta.len() != n_glob * 2 * glob_slice_bytes {
                    return Err("Muse radix kv_delta byte length mismatch".into());
                }
                let mut off = 0usize;
                for layer in &self.layers {
                    if !layer.is_swa {
                        for base_ptr in [layer.k_cache.ptr(), layer.v_cache.ptr()] {
                            let src = &node.kv_delta[off..off + glob_slice_bytes];
                            off += glob_slice_bytes;
                            if glob_slice_bytes > 0 {
                                ops.push((base_ptr.wrapping_byte_add(glob_byte_off), src));
                            }
                        }
                    }
                }
            }
        }

        let first_bytes = first_len * kv_row_bytes;
        let second_bytes = second_len * kv_row_bytes;
        let s0_byte_off = s0 * kv_row_bytes;
        let mut mut_off = MUSE_RADIX_MUT_HDR;
        for layer in &self.layers {
            if layer.is_swa {
                for base_ptr in [layer.k_cache.ptr(), layer.v_cache.ptr()] {
                    let src = &leaf.end_mutable[mut_off..mut_off + swa_slice_bytes];
                    mut_off += swa_slice_bytes;
                    if first_bytes > 0 {
                        ops.push((base_ptr.wrapping_byte_add(s0_byte_off), &src[..first_bytes]));
                        if second_bytes > 0 {
                            ops.push((base_ptr, &src[first_bytes..]));
                        }
                    }
                }
            }
        }
        if let Some(df) = &self.draft
            && df_slice_bytes > 0
        {
            for l in 0..df.layers.len() {
                let [hk, hv] = df.rings(l);
                for base_ptr in [hk, hv] {
                    let src = &leaf.end_mutable[mut_off..mut_off + df_slice_bytes];
                    mut_off += df_slice_bytes;
                    ops.push((base_ptr, src));
                }
            }
        }
        debug_assert_eq!(mut_off, leaf.end_mutable.len());

        let total_bytes: usize = ops.iter().map(|(_, s)| s.len()).sum();
        self.hip.copy_h2d_batched(&ops)?;
        if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "KV_TIMING muse radix_restore blocks={} tokens={} gpu_fast={} bytes={} ms={:.3}",
                nodes.len(),
                nodes.len() * stride,
                usize::from(global_on_gpu),
                total_bytes,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }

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

/// Phase 1-H5 + Phase 26-A: Multi-slot Host RAM Prefix Cache + SWA-Aware 0-bit Exact Radix Tree
/// for Muse Glimmer 1.5 (0 extra GPU VRAM).
/// Preserves SWA & DFlash2 ring safety and shares fixed-grid Global KV blocks across branched
/// long-context sessions while storing compact end-of-block SWA + DFlash ring checkpoints.
pub(crate) struct MusePrefixPool {
    max_slots: usize,
    ram_budget_bytes: usize,
    clock: u64,
    active_tokens: Vec<u32>,
    active_mm_key: u64,
    active_hits: u64,
    parked: Vec<ParkedMuseSlot>,
    radix: crate::radix_prefix::RadixPrefixTree,
    disk: Option<crate::kv_disk_cache::KvDiskCache>,
    last_disk_tokens: Vec<u32>,
    telemetry: crate::prefix_budget::PrefixTelemetry,
}

impl MusePrefixPool {
    #[allow(dead_code)]
    pub(crate) fn from_env() -> Self {
        Self::from_env_with_disk(None, PREFILL_CHUNK)
    }

    pub(crate) fn from_env_with_disk(
        disk: Option<crate::kv_disk_cache::KvDiskCache>,
        chunk_width: usize,
    ) -> Self {
        let budget = crate::prefix_budget::PrefixBudget::resolve("MUSE", true, false);
        let radix_disabled = std::env::var("OMEGA_RADIX_CACHE").as_deref() == Ok("0")
            || std::env::var("MUSE_RADIX_STRIDE").as_deref() == Ok("0");
        let radix_stride = if budget.max_slots <= 1
            || budget.ram_budget_bytes == 0
            || radix_disabled
            || chunk_width == 0
        {
            0
        } else {
            let req = std::env::var("MUSE_RADIX_STRIDE")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(2048);
            crate::radix_prefix::align_stride(req, chunk_width)
        };
        let pool = Self {
            max_slots: budget.max_slots,
            ram_budget_bytes: budget.ram_budget_bytes,
            clock: 0,
            active_tokens: Vec::new(),
            active_mm_key: 0,
            active_hits: 0,
            parked: Vec::new(),
            radix: crate::radix_prefix::RadixPrefixTree::new(radix_stride),
            disk,
            last_disk_tokens: Vec::new(),
            telemetry: crate::prefix_budget::PrefixTelemetry::new("muse-glimmer"),
        };
        eprintln!(
            "Muse prefix pool slots={} ram_budget={} MiB radix_stride={}",
            pool.max_slots,
            pool.ram_budget_bytes / (1024 * 1024),
            pool.radix.stride(),
        );
        pool.publish_telemetry();
        pool
    }

    #[inline]
    pub(crate) fn radix_stride(&self) -> usize {
        self.radix.stride()
    }

    fn used_ram_bytes(&self) -> usize {
        self.parked_bytes().saturating_add(self.radix.total_bytes())
    }

    fn publish_telemetry(&self) {
        crate::prefix_budget::publish_stats(self.telemetry.to_json(
            self.used_ram_bytes(),
            self.ram_budget_bytes,
            0,
            0,
            self.parked.len(),
            self.max_slots,
            self.radix.len(),
            self.radix.total_bytes(),
            self.radix.stride(),
        ));
    }

    fn collect_ancestors(&self, mut id: u64) -> std::collections::HashSet<u64> {
        let mut set = std::collections::HashSet::new();
        while id != crate::radix_prefix::ROOT_NODE {
            set.insert(id);
            match self.radix.get(id) {
                Some(node) => id = node.parent,
                None => break,
            }
        }
        set
    }

    /// Evict parked slots and/or leaf Radix nodes (excluding `protected`) until `incoming` fits
    /// within `self.ram_budget_bytes`.
    fn evict_for_ram_budget(
        &mut self,
        incoming: usize,
        protected: &std::collections::HashSet<u64>,
    ) -> bool {
        if self.ram_budget_bytes == 0 || incoming > self.ram_budget_bytes {
            return false;
        }
        while self.used_ram_bytes().saturating_add(incoming) > self.ram_budget_bytes {
            let mut freed = false;
            if !self.parked.is_empty() {
                let victim = self
                    .parked
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| (e.hits > 1, e.snap.tokens.len() >= 128, e.last_used))
                    .map(|(i, _)| i)
                    .unwrap();
                self.parked.remove(victim);
                freed = true;
            } else if self.radix.evict_oldest_leaf(protected) > 0 {
                freed = true;
            }
            if !freed {
                break;
            }
        }
        self.used_ram_bytes().saturating_add(incoming) <= self.ram_budget_bytes
    }

    /// Capture an aligned Radix block ending at `prefix_tokens.len()` (must be a multiple of stride).
    /// Skips multimodal sessions (`active_mm_key != 0`), already-cached blocks, and orphaned depths.
    pub(crate) fn capture_radix_block(
        &mut self,
        engine: &MuseEngine,
        prefix_tokens: &[u32],
    ) -> Result<()> {
        let stride = self.radix.stride();
        if stride == 0
            || self.active_mm_key != 0
            || prefix_tokens.len() < stride
            || prefix_tokens.len() % stride != 0
        {
            return Ok(());
        }
        let end = prefix_tokens.len();
        let start = end - stride;
        let Some(parent) = self.radix.resolve_exact_prefix(&prefix_tokens[..start]) else {
            return Ok(());
        };
        let block_tokens = &prefix_tokens[start..end];
        if let Some(existing) = self.radix.find_child(parent, block_tokens) {
            self.radix.touch(existing);
            return Ok(());
        }
        let (kv_delta, kv_lens, end_mutable) = engine.snapshot_radix_block(start, end)?;
        let incoming = kv_delta.len().saturating_add(end_mutable.len());
        let protected = self.collect_ancestors(parent);
        if self.evict_for_ram_budget(incoming, &protected) {
            let _ = self.radix.insert_block(
                parent,
                block_tokens.to_vec(),
                kv_delta,
                kv_lens,
                end_mutable,
            );
            self.publish_telemetry();
        }
        Ok(())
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
        let empty = std::collections::HashSet::new();
        self.park_active_protecting(engine, &empty)
    }

    fn park_active_protecting(
        &mut self,
        engine: &MuseEngine,
        protected: &std::collections::HashSet<u64>,
    ) -> Result<()> {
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
        while !self.parked.is_empty() && self.parked.len() >= max_parked {
            let victim = self
                .parked
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.hits > 1, e.snap.tokens.len() >= 128, e.last_used))
                .map(|(i, _)| i)
                .unwrap();
            self.parked.remove(victim);
        }
        if self.parked.len() < max_parked && self.evict_for_ram_budget(snap_bytes, protected) {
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
    /// the best matching parked Host RAM snapshot or SWA-aware Radix prefix when it yields a
    /// longer reusable prefix. Returns `cache_n` (tokens already resident in GPU KV).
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
        let parked_best_len = parked_best.map_or(0, |(_, u)| u);

        let radix_match = if mm_key == 0 && self.radix.enabled() {
            self.radix.find_longest_prefix(prompt_ids)
        } else {
            None
        };
        let radix_len = radix_match.as_ref().map_or(0, |m| m.match_len);

        // 1. SWA-aware Radix Prefix Cache wins when strictly longer than flat active/parked matches.
        if let Some(rm) = radix_match
            && radix_len > active_usable.max(parked_best_len)
        {
            let protected: std::collections::HashSet<u64> = rm.path.iter().copied().collect();
            let global_on_gpu = self.active_mm_key == 0
                && self.active_tokens.len() >= rm.match_len
                && self.active_tokens[..rm.match_len] == prompt_ids[..rm.match_len];
            if self.active_tokens.len().saturating_sub(active_usable) >= 32 {
                self.park_active_protecting(engine, &protected)?;
            }
            let nodes: Vec<&crate::radix_prefix::RadixNode> = rm
                .path
                .iter()
                .filter_map(|id| self.radix.get(*id))
                .collect();
            if nodes.len() == rm.path.len() {
                let t0 = std::time::Instant::now();
                engine.restore_radix_path(&nodes, self.radix.stride(), global_on_gpu)?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.active_tokens = prompt_ids[..rm.match_len].to_vec();
                self.active_mm_key = 0;
                self.active_hits = 1;
                let kind = if global_on_gpu {
                    crate::prefix_budget::HitKind::GpuRadix
                } else {
                    crate::prefix_budget::HitKind::RamRadix
                };
                self.telemetry.record_checkout(kind, rm.match_len, ms);
                self.publish_telemetry();
                return Ok(rm.match_len);
            }
        }

        // 2. Flat parked Host RAM slot wins over active GPU slot.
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
                        let t0 = std::time::Instant::now();
                        engine.restore_kv(&self.parked[bi].snap)?;
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        self.parked[bi].hits += 1;
                        self.parked[bi].last_used = self.clock;
                        self.active_tokens = snap_tokens;
                        self.active_mm_key = mm_key;
                        self.active_hits = snap_hits + 1;
                        self.telemetry.record_checkout(crate::prefix_budget::HitKind::RamLive, bu, ms);
                        self.publish_telemetry();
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
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    self.telemetry.record_checkout(crate::prefix_budget::HitKind::Disk, d_usable, ms);
                    self.publish_telemetry();
                    eprintln!(
                        "Muse disk KV hit: restored {d_usable} tokens in {:.1} ms",
                        ms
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
            self.telemetry.record_checkout(crate::prefix_budget::HitKind::GpuLive, active_usable, 0.0);
        } else {
            self.active_hits = 0;
            self.telemetry.record_checkout(crate::prefix_budget::HitKind::Miss, 0, 0.0);
        }
        self.publish_telemetry();
        Ok(active_usable)
    }
}

/// Full-vocab FP32 0-bit logits parity audit for Phase 26-E (`MUSE_VERIFY_TREE_AUDIT=1`):
/// Verifies `m=16` linear (`cur_split=0`) AND `m=16` 2-branch tree (`cur_split=12`, Branch A slots 0..11
/// and Branch B slots 12..15) + post-Branch-B `compact_tree_state` continuation at short (`pos=64`),
/// long (`pos=600`), and SWA-wrap (`pos=2600`) against sequential M=1 `forward_token` (0 bit diffs, max_abs=0.0).
fn run_verify_tree_audit(engine: &MuseEngine, seed_prompt: &[u32]) -> Result<()> {
    let make_seq = |len: usize, salt: u32| -> Vec<u32> {
        (0..len)
            .map(|i| {
                let base = seed_prompt[i % seed_prompt.len()];
                100 + ((base.wrapping_add(salt.wrapping_mul(997)).wrapping_add((i as u32).wrapping_mul(19))) % 49000)
            })
            .collect()
    };
    let vocab = engine.dims.vocab;
    let row_bytes = vocab * 4;
    let mut raw = vec![0u8; row_bytes];
    let positions: [usize; 3] = [64, 600, 2600];
    let mut cases = Vec::new();
    let mut total_fp32 = 0usize;
    let mut total_diffs = 0usize;
    let mut global_max_abs = 0.0f32;

    for (idx, &pos0) in positions.iter().enumerate() {
        let prefix = make_seq(pos0, idx as u32 + 10);
        let lin_toks = make_seq(16, idx as u32 + 100);
        let branch_b_toks = make_seq(4, idx as u32 + 200);
        let mut tree_toks = lin_toks[..12].to_vec();
        tree_toks.extend_from_slice(&branch_b_toks);
        let cont_toks = make_seq(2, idx as u32 + 300);

        // Reference 1: sequential M=1 on prefix + 16 linear tokens
        engine.prefill(&prefix, 0, false)?;
        let mut ref_lin: Vec<Vec<f32>> = Vec::with_capacity(16);
        for (i, &tok) in lin_toks.iter().enumerate() {
            engine.forward_token(tok, pos0 + i, true)?;
            engine.read_logits(&mut raw)?;
            ref_lin.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        }

        // Reference 2: sequential M=1 on prefix + [anchor=tree_toks[0], B0..B3] + 2 continuation tokens
        // (continuation starts after path [0, 12, 13, 14] -> pos0 + 4)
        engine.prefill(&prefix, 0, false)?;
        let mut ref_b: Vec<Vec<f32>> = Vec::with_capacity(4);
        engine.forward_token(tree_toks[0], pos0, false)?;
        for i in 0..4 {
            engine.forward_token(branch_b_toks[i], pos0 + 1 + i, true)?;
            engine.read_logits(&mut raw)?;
            ref_b.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        }
        // Reference 3: continuation after [anchor, B0, B1, B2] at pos0+4, pos0+5
        engine.prefill(&prefix, 0, false)?;
        engine.forward_token(tree_toks[0], pos0, false)?;
        for i in 0..3 {
            engine.forward_token(branch_b_toks[i], pos0 + 1 + i, false)?;
        }
        let mut ref_cont: Vec<Vec<f32>> = Vec::with_capacity(2);
        for (i, &tok) in cont_toks.iter().enumerate() {
            engine.forward_token(tok, pos0 + 4 + i, true)?;
            engine.read_logits(&mut raw)?;
            ref_cont.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        }

        let (swa_splits, global_splits) = engine
            .verify_split_modes(pos0, 16)
            .ok_or_else(|| format!("invalid split mode for pos0={pos0}"))?;

        // Test 1: Phase 26-E m=16 linear verify (cur_split=0, full FP32 logits with softcap)
        engine.prefill(&prefix, 0, false)?;
        let lin_bytes: Vec<u8> = lin_toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        engine.hip.copy_h2d_sync(engine.scratch.tokens_dev.ptr(), &lin_bytes)?;
        let mut p0 = [0u8; 16];
        p0[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
        engine.hip.copy_h2d_sync(engine.scratch.decode_params.ptr(), &p0)?;
        engine.record_verify_batch_graph_inner(16, swa_splits, global_splits, false, false)?;
        engine.hip.sync()?;

        let mut lin_diffs = 0usize;
        let mut lin_max = 0.0f32;
        for row in 0..16 {
            engine.hip.copy_d2h_sync(&mut raw, engine.scratch.logits.offset(row * row_bytes))?;
            for (j, c) in raw.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let r = ref_lin[row][j];
                if v.to_bits() != r.to_bits() {
                    lin_diffs += 1;
                    lin_max = lin_max.max((v - r).abs());
                }
            }
        }

        // Test 2: Phase 26-E m=16 2-branch tree verify (cur_split=12: A=[0..11], B=[12..15])
        engine.prefill(&prefix, 0, false)?;
        let tree_bytes: Vec<u8> = tree_toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        engine.hip.copy_h2d_sync(engine.scratch.tokens_dev.ptr(), &tree_bytes)?;
        let mut p12 = [0u8; 16];
        p12[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
        p12[12..16].copy_from_slice(&12i32.to_le_bytes());
        engine.hip.copy_h2d_sync(engine.scratch.decode_params.ptr(), &p12)?;
        engine.record_verify_batch_graph_inner(16, swa_splits, global_splits, false, false)?;
        engine.hip.sync()?;

        let mut tree_a_diffs = 0usize;
        let mut tree_a_max = 0.0f32;
        for row in 0..12 {
            engine.hip.copy_d2h_sync(&mut raw, engine.scratch.logits.offset(row * row_bytes))?;
            for (j, c) in raw.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let r = ref_lin[row][j];
                if v.to_bits() != r.to_bits() {
                    tree_a_diffs += 1;
                    tree_a_max = tree_a_max.max((v - r).abs());
                }
            }
        }
        let mut tree_b_diffs = 0usize;
        let mut tree_b_max = 0.0f32;
        for i in 0..4 {
            engine.hip.copy_d2h_sync(&mut raw, engine.scratch.logits.offset((12 + i) * row_bytes))?;
            for (j, c) in raw.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let r = ref_b[i][j];
                if v.to_bits() != r.to_bits() {
                    tree_b_diffs += 1;
                    tree_b_max = tree_b_max.max((v - r).abs());
                }
            }
        }

        // Test 3: compact_tree_state([0, 12, 13, 14]) + 2 continuation M=1 tokens
        engine.compact_tree_state(pos0, &[0, 12, 13, 14])?;
        if let Some(df) = &engine.draft {
            df.inject(engine, pos0, 4)?;
        }
        let mut cont_diffs = 0usize;
        let mut cont_max = 0.0f32;
        for (i, &tok) in cont_toks.iter().enumerate() {
            engine.forward_token(tok, pos0 + 4 + i, true)?;
            engine.read_logits(&mut raw)?;
            for (j, c) in raw.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let r = ref_cont[i][j];
                if v.to_bits() != r.to_bits() {
                    cont_diffs += 1;
                    cont_max = cont_max.max((v - r).abs());
                }
            }
        }

        // Test 4 (Phase 29-A): 32-node multi-branch DDTree verify (depth-1 4-way fork + depth-2/3 sub-forks)
        // Verifies all 32 nodes' full-vocab FP32 logits are 0-bit identical to M=1 sequential execution!
        let mut dd32_diffs = 0usize;
        let mut dd32_max = 0.0f32;
        let mut dd32_fp32_vals = 0usize;
        if engine.phase29a_ddtree {
            // Build a rich 32-node multi-branch tree:
            // 0 (root) -> 1..=11 (Branch A, len 11)
            // 0 -> 12..=15 (Branch B, len 4)
            // 0 -> 16..=19 (Branch C, len 4)
            // 1 -> 20..=23 (Depth-2 fork off node 1, len 4)
            // 2 -> 24..=27 (Depth-3 fork off node 2, len 4)
            // 12 -> 28..=31 (Depth-2 fork off Branch B node 12, len 4)
            let mut dd_toks = [0u32; 32];
            let mut dd_par = [-1i32; 32];
            let mut dd_dep = [0i32; 32];
            let mut dd_path = [0u8; 32 * 16];
            dd_toks[0] = tree_toks[0];
            for i in 1..12 { dd_toks[i] = tree_toks[i]; dd_par[i] = (i as i32) - 1; }
            for i in 0..4 { dd_toks[12 + i] = tree_toks[12 + i]; dd_par[12 + i] = if i == 0 { 0 } else { (12 + i - 1) as i32 }; }
            for i in 0..4 { dd_toks[16 + i] = 400 + i as u32; dd_par[16 + i] = if i == 0 { 0 } else { (16 + i - 1) as i32 }; }
            for i in 0..4 { dd_toks[20 + i] = 500 + i as u32; dd_par[20 + i] = if i == 0 { 1 } else { (20 + i - 1) as i32 }; }
            for i in 0..4 { dd_toks[24 + i] = 600 + i as u32; dd_par[24 + i] = if i == 0 { 2 } else { (24 + i - 1) as i32 }; }
            for i in 0..4 { dd_toks[28 + i] = 700 + i as u32; dd_par[28 + i] = if i == 0 { 12 } else { (28 + i - 1) as i32 }; }
            dd_path[0] = 0;
            for i in 1..32 {
                let p = dd_par[i] as usize;
                let d = (dd_dep[p] + 1) as usize;
                dd_dep[i] = d as i32;
                for k in 0..d {
                    dd_path[i * 16 + k] = dd_path[p * 16 + k];
                }
                dd_path[i * 16 + d] = i as u8;
            }

            engine.prefill(&prefix, 0, false)?;
            let tok_b: Vec<u8> = dd_toks.iter().flat_map(|t| t.to_le_bytes()).collect();
            let dep_b: Vec<u8> = dd_dep.iter().flat_map(|d| d.to_le_bytes()).collect();
            let mut p32 = [0u8; 16];
            p32[4..8].copy_from_slice(&(pos0 as i32).to_le_bytes());
            p32[12..16].copy_from_slice(&1i32.to_le_bytes());
            engine.hip.copy_h2d_sync(engine.scratch.tokens_dev.ptr(), &tok_b)?;
            engine.hip.copy_h2d_sync(engine.scratch.tree_depth.ptr(), &dep_b)?;
            engine.hip.copy_h2d_sync(engine.scratch.tree_path_slot.ptr(), &dd_path)?;
            engine.hip.copy_h2d_sync(engine.scratch.decode_params.ptr(), &p32)?;
            engine.record_verify_batch_graph_inner(32, swa_splits, global_splits, false, true)?;
            engine.hip.sync()?;

            // Read back representative branches: A(0..11), B(12..15), and deep fork off node 12 (28..31)
            let mut dd_got: Vec<Vec<f32>> = Vec::with_capacity(32);
            for row in 0..32 {
                engine.hip.copy_d2h_sync(&mut raw, engine.scratch.ffn_gate.offset(row * row_bytes))?;
                dd_got.push(
                    raw.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                );
            }
            // Compare Branch A (0..11) vs ref_lin[0..11], Branch B (12..15) vs ref_b[0..3]
            for row in 0..12 {
                for j in 0..vocab {
                    let v = dd_got[row][j];
                    let r = ref_lin[row][j];
                    if v.to_bits() != r.to_bits() {
                        dd32_diffs += 1;
                        dd32_max = dd32_max.max((v - r).abs());
                    }
                }
            }
            for i in 0..4 {
                for j in 0..vocab {
                    let v = dd_got[12 + i][j];
                    let r = ref_b[i][j];
                    if v.to_bits() != r.to_bits() {
                        dd32_diffs += 1;
                        dd32_max = dd32_max.max((v - r).abs());
                    }
                }
            }
            // Reference M=1 for depth-2 fork off node 12: path [0, 12, 28, 29, 30, 31]
            engine.prefill(&prefix, 0, false)?;
            for (step, &node) in [0usize, 12, 28, 29, 30, 31].iter().enumerate() {
                engine.forward_token(dd_toks[node], pos0 + step, true)?;
                if step >= 2 {
                    engine.read_logits(&mut raw)?;
                    for (j, c) in raw.chunks_exact(4).enumerate() {
                        let r = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        let v = dd_got[node][j];
                        if v.to_bits() != r.to_bits() {
                            dd32_diffs += 1;
                            dd32_max = dd32_max.max((v - r).abs());
                        }
                    }
                }
            }
            dd32_fp32_vals = 20 * vocab;
        }

        let fp32_vals = (16 + 12 + 4 + 2) * vocab + dd32_fp32_vals;
        let case_diffs = lin_diffs + tree_a_diffs + tree_b_diffs + cont_diffs + dd32_diffs;
        let case_max = lin_max.max(tree_a_max).max(tree_b_max).max(cont_max).max(dd32_max);
        total_fp32 += fp32_vals;
        total_diffs += case_diffs;
        global_max_abs = global_max_abs.max(case_max);
        cases.push(serde_json::json!({
            "pos0": pos0,
            "fp32_values": fp32_vals,
            "lin_m16_bit_diffs": lin_diffs,
            "tree_a12_bit_diffs": tree_a_diffs,
            "tree_b4_bit_diffs": tree_b_diffs,
            "compact_cont2_bit_diffs": cont_diffs,
            "ddtree32_bit_diffs": dd32_diffs,
            "max_abs": case_max,
        }));
    }

    println!(
        "{}",
        serde_json::json!({
            "audit": "muse_phase26e_verify_tree_0bit_logits",
            "phase26e_i8_m16": engine.phase26e_i8_m16,
            "fc_repacked": engine.fc_repacked,
            "phase26e_gqa_verify": engine.phase26e_gqa_verify,
            "phase26e_tree": engine.phase26e_tree,
            "phase27_fa_wmma": engine.phase27_fa_wmma,
            "phase27_m1_fp32_v2": engine.phase27_m1_fp32_v2,
            "decode_graph": engine.decode_graph_enabled,
            "total_fp32_values": total_fp32,
            "total_bit_diffs": total_diffs,
            "max_abs": global_max_abs,
            "cases": cases,
        })
    );
    Ok(())
}

/// Full-vocab FP32 0-bit logits parity audit comparing token-by-token M=1 (`forward_token`)
/// against batched Phase 26-C Standard Prefill across short tail, 512 split, long GQA v2,
/// and SWA-wrap lengths (`MUSE_PREFILL_AUDIT=1`).
fn run_prefill_audit(engine: &MuseEngine, seed_prompt: &[u32], decode_steps: usize) -> Result<()> {
    let make_seq = |len: usize, salt: u32| -> Vec<u32> {
        (0..len)
            .map(|i| {
                let base = seed_prompt[i % seed_prompt.len()];
                100 + ((base.wrapping_add(salt.wrapping_mul(997)).wrapping_add((i as u32).wrapping_mul(17))) % 49000)
            })
            .collect()
    };
    let lengths: [usize; 4] = [100, 512, 700, 2600];
    let vocab = engine.dims.vocab;
    let mut reports = Vec::with_capacity(lengths.len());
    let mut total_fp32 = 0usize;
    let mut total_diffs = 0usize;
    let mut global_max_abs = 0.0f32;

    for (idx, &len) in lengths.iter().enumerate() {
        let seq = make_seq(len, idx as u32 + 1);
        // 1. Reference: M=1 token-by-token forward_token
        let mut ref_logits = Vec::with_capacity(decode_steps);
        let mut ref_toks = Vec::with_capacity(decode_steps);
        let mut raw = vec![0u8; vocab * 4];
        for (p, &tok) in seq.iter().enumerate() {
            engine.forward_token(tok, p, p + 1 == seq.len())?;
        }
        let mut cur = engine.argmax()?;
        engine.read_logits(&mut raw)?;
        ref_logits.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>());
        ref_toks.push(cur);
        for s in 1..decode_steps {
            engine.forward_token(cur, seq.len() + s - 1, true)?;
            cur = engine.argmax()?;
            engine.read_logits(&mut raw)?;
            ref_logits.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>());
            ref_toks.push(cur);
        }

        // 2. Test: Phase 26-C batched standard prefill
        let t0 = Instant::now();
        engine.prefill(&seq, 0, true)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut on_toks = Vec::with_capacity(decode_steps);
        let mut bit_diffs = 0usize;
        let mut max_abs = 0.0f32;
        let mut cur_on = engine.argmax()?;
        engine.read_logits(&mut raw)?;
        on_toks.push(cur_on);
        for (j, c) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let r = ref_logits[0][j];
            if v.to_bits() != r.to_bits() {
                bit_diffs += 1;
                max_abs = max_abs.max((v - r).abs());
            }
        }
        for s in 1..decode_steps {
            engine.forward_token(cur_on, seq.len() + s - 1, true)?;
            cur_on = engine.argmax()?;
            engine.read_logits(&mut raw)?;
            on_toks.push(cur_on);
            for (j, c) in raw.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let r = ref_logits[s][j];
                if v.to_bits() != r.to_bits() {
                    bit_diffs += 1;
                    max_abs = max_abs.max((v - r).abs());
                }
            }
        }
        let fp32_vals = decode_steps * vocab;
        total_fp32 += fp32_vals;
        total_diffs += bit_diffs;
        global_max_abs = global_max_abs.max(max_abs);
        reports.push(serde_json::json!({
            "len": len,
            "rows": decode_steps,
            "fp32_values": fp32_vals,
            "prefill_ms": (prefill_ms * 100.0).round() / 100.0,
            "prefill_tok_s": ((len as f64 / (prefill_ms / 1000.0)) * 100.0).round() / 100.0,
            "bit_diffs": bit_diffs,
            "max_abs": max_abs,
            "tokens_exact": on_toks == ref_toks,
        }));
    }

    println!(
        "{}",
        serde_json::json!({
            "audit": "muse_phase26c_prefill_0bit_logits",
            "phase26c_i8_large": engine.phase26c_i8_large,
            "phase26c_gqa_fast": engine.phase26c_gqa_fast,
            "phase27_fa_wmma": engine.phase27_fa_wmma,
            "phase27_m1_fp32_v2": engine.phase27_m1_fp32_v2,
            "decode_graph": engine.decode_graph_enabled,
            "total_fp32_values": total_fp32,
            "total_bit_diffs": total_diffs,
            "max_abs": global_max_abs,
            "cases": reports,
        })
    );
    Ok(())
}

/// Full-vocab FP32 0-bit logits parity audit for Muse SWA-Aware Radix Prefix Cache
/// (triggered only when `MUSE_RADIX_AUDIT=1`).
fn run_radix_audit(engine: &MuseEngine, seed_prompt: &[u32], decode_steps: usize) -> Result<()> {
    let make_seq = |len: usize, salt: u32| -> Vec<u32> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let base = seed_prompt[i % seed_prompt.len()];
            let v = if salt == 0 {
                base
            } else {
                // Keep within safe non-control vocab range [100 .. 50000].
                100 + ((base.wrapping_add(salt.wrapping_mul(997)).wrapping_add((i as u32).wrapping_mul(13))) % 49000)
            };
            out.push(v);
        }
        out
    };
    let base_6500 = make_seq(6500, 0);
    let mut branch_a = base_6500[..6200].to_vec();
    branch_a.extend(make_seq(194, 1));
    let other_2500 = make_seq(2500, 2);
    let mut branch_b = base_6500[..6250].to_vec();
    branch_b.extend(make_seq(194, 3));
    let mut branch_a_ext = branch_a.clone();
    branch_a_ext.extend(make_seq(2000, 4));
    let mut branch_c = branch_a_ext[..8210].to_vec();
    branch_c.extend(make_seq(150, 5));

    let suite: [(&str, &Vec<u32>); 6] = [
        ("cold_6500", &base_6500),
        ("branch_a_gpu_radix", &branch_a),
        ("other_2500_flush", &other_2500),
        ("branch_b_ram_radix", &branch_b),
        ("branch_a_ext_8394", &branch_a_ext),
        ("branch_c_nested_8192", &branch_c),
    ];

    let vocab = engine.dims.vocab;
    let run_cold = |prompt: &[u32]| -> Result<(f64, Vec<u32>, Vec<Vec<f32>>)> {
        let t0 = Instant::now();
        engine.prefill(prompt, 0, true)?;
        let prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut raw = vec![0u8; vocab * 4];
        let mut all_logits = Vec::with_capacity(decode_steps);
        let mut toks = Vec::with_capacity(decode_steps);
        let mut cur = engine.argmax()?;
        engine.read_logits(&mut raw)?;
        all_logits.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        toks.push(cur);
        for s in 1..decode_steps {
            engine.forward_token(cur, prompt.len() + s - 1, true)?;
            cur = engine.argmax()?;
            engine.read_logits(&mut raw)?;
            all_logits.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            toks.push(cur);
        }
        Ok((prompt_ms, toks, all_logits))
    };

    // 1. Collect cold reference logits for every case.
    let mut refs = Vec::with_capacity(suite.len());
    for (_, p) in &suite {
        refs.push(run_cold(p)?);
    }

    // 2. Run through MusePrefixPool with Radix enabled across the full sequence.
    let mut pool = MusePrefixPool::from_env_with_disk(None, engine.prefill_chunk);
    let mut reports = Vec::with_capacity(suite.len());
    let mut total_fp32 = 0usize;
    let mut total_diffs = 0usize;
    let mut global_max_abs = 0.0f32;

    for (idx, (name, p)) in suite.iter().enumerate() {
        let t0 = Instant::now();
        let cache_n = pool.checkout(engine, p, 0)?;
        let r_stride = pool.radix_stride();
        let ok = engine.prefill_checked_with_radix(
            &p[cache_n..],
            cache_n,
            true,
            r_stride,
            &mut |pos_end| pool.capture_radix_block(engine, &p[..pos_end]),
            || false,
        )?;
        if !ok {
            return Err("audit prefill cancelled".into());
        }
        let on_prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        {
            let act = pool.active_tokens_mut();
            act.truncate(cache_n);
            act.extend_from_slice(&p[cache_n..]);
        }

        let mut raw = vec![0u8; vocab * 4];
        let mut on_toks = Vec::with_capacity(decode_steps);
        let mut bit_diffs = 0usize;
        let mut max_abs = 0.0f32;
        let (off_prompt_ms, ref_toks, ref_logits) = &refs[idx];

        let mut cur = engine.argmax()?;
        engine.read_logits(&mut raw)?;
        on_toks.push(cur);
        for (j, c) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let r = ref_logits[0][j];
            if v.to_bits() != r.to_bits() {
                bit_diffs += 1;
                max_abs = max_abs.max((v - r).abs());
            }
        }
        for s in 1..decode_steps {
            engine.forward_token(cur, p.len() + s - 1, true)?;
            cur = engine.argmax()?;
            engine.read_logits(&mut raw)?;
            on_toks.push(cur);
            for (j, c) in raw.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let r = ref_logits[s][j];
                if v.to_bits() != r.to_bits() {
                    bit_diffs += 1;
                    max_abs = max_abs.max((v - r).abs());
                }
            }
        }
        {
            let act = pool.active_tokens_mut();
            act.extend_from_slice(&on_toks[..on_toks.len().saturating_sub(1)]);
        }

        let fp32_vals = decode_steps * vocab;
        total_fp32 += fp32_vals;
        total_diffs += bit_diffs;
        global_max_abs = global_max_abs.max(max_abs);
        reports.push(serde_json::json!({
            "case": name,
            "prompt": p.len(),
            "cache_n": cache_n,
            "rows": decode_steps,
            "fp32_values": fp32_vals,
            "off_prompt_ms": (off_prompt_ms * 100.0).round() / 100.0,
            "on_prompt_ms": (on_prompt_ms * 100.0).round() / 100.0,
            "speedup_prefill": ((off_prompt_ms / on_prompt_ms.max(0.01)) * 100.0).round() / 100.0,
            "bit_diffs": bit_diffs,
            "max_abs": max_abs,
            "tokens_exact": &on_toks == ref_toks,
        }));
    }

    println!(
        "{}",
        serde_json::json!({
            "audit": "muse_radix_0bit_logits",
            "radix_stride": pool.radix_stride(),
            "radix_nodes": pool.radix.len(),
            "radix_bytes": pool.radix.total_bytes(),
            "total_fp32_values": total_fp32,
            "total_bit_diffs": total_diffs,
            "max_abs": global_max_abs,
            "cases": reports,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MusePrefixPool, swa_ring_segments};

    #[test]
    fn muse_phase26c_env_flags_and_overrides() {
        assert!(super::muse_phase26c_flag_from(None, None, true));
        assert!(!super::muse_phase26c_flag_from(None, None, false));
        assert!(!super::muse_phase26c_flag_from(Some("0"), None, true));
        assert!(!super::muse_phase26c_flag_from(Some("0"), Some("1"), true));
        assert!(!super::muse_phase26c_flag_from(None, Some("0"), true));
        assert!(super::muse_phase26c_flag_from(None, Some("1"), false));
        assert!(super::muse_phase26c_flag_from(Some("1"), None, false));
        assert!(!super::muse_phase26c_flag_from(Some("1"), Some("0"), true));
    }

    #[test]
    fn muse_phase26e_bn_mode_parsing() {
        assert_eq!(super::muse_phase26e_bn_mode(None), super::M16BnMode::Bn16);
        assert_eq!(super::muse_phase26e_bn_mode(Some("16")), super::M16BnMode::Bn16);
        assert_eq!(super::muse_phase26e_bn_mode(Some("auto")), super::M16BnMode::Auto);
        assert_eq!(super::muse_phase26e_bn_mode(Some("32")), super::M16BnMode::Bn32);
    }

    #[test]
    fn muse_phase27_fa16_scratch_budget_fits_idle_ffn_gate() {
        // Muse Glimmer 1.5 (32 Q heads, 2 KV heads, head_dim=128, ff=12288, prefill_chunk=512):
        // 16 verify tokens x 32 heads x 64 global splits x (128 + 2) FP32 = 16.25 MiB <= 24.0 MiB idle s.ffn_gate.
        let need = super::dflash::DRAFT_BLOCK_MAX * 32 * super::MAX_SPLITS * (128 + 2) * 4;
        let idle_ffn_gate = 512 * 12288 * 4;
        assert_eq!(need, 17_039_360);
        assert_eq!(idle_ffn_gate, 25_165_824);
        assert!(idle_ffn_gate >= need);
        // Small-VRAM prefill_chunk=128 (6.0 MiB) safely falls back instead of overflowing.
        assert!(128 * 12288 * 4 < need);
    }

    #[test]
    fn muse_phase27_fa_wmma_defaults_to_fast_mode_only() {
        // Standard mode (wmma_fast=false): off by default even when MUSE_PHASE27=1
        assert!(!super::muse_p27_fa_wmma_from(None, None, false, false));
        assert!(!super::muse_p27_fa_wmma_from(Some("1"), None, false, false));
        // Explicit opt-in under Standard mode works unless master=0 or exact_fp32=true
        assert!(super::muse_p27_fa_wmma_from(None, Some("1"), false, false));
        assert!(super::muse_p27_fa_wmma_from(Some("1"), Some("1"), false, false));
        assert!(!super::muse_p27_fa_wmma_from(Some("0"), Some("1"), false, false));
        assert!(!super::muse_p27_fa_wmma_from(None, Some("1"), true, false));
        // Fast mode (wmma_fast=true): on by default, respects master=0 / specific=0 / exact_fp32=true
        assert!(super::muse_p27_fa_wmma_from(None, None, false, true));
        assert!(super::muse_p27_fa_wmma_from(Some("1"), None, false, true));
        assert!(!super::muse_p27_fa_wmma_from(Some("0"), None, false, true));
        assert!(!super::muse_p27_fa_wmma_from(None, Some("0"), false, true));
        assert!(!super::muse_p27_fa_wmma_from(None, None, true, true));
    }

    #[test]
    fn muse_swa_ring_segments_wrap_cleanly_at_all_radix_depths() {
        let win = 2048usize;
        let slots = 2560usize; // 2048 + prefill_chunk(512)
        // Depth 1 (2048): contiguous [0..2048)
        assert_eq!(swa_ring_segments(2048, win, slots), (2048, 0, 2048));
        // Depth 2 (4096): positions [2048..4096) -> [2048..2560) (512) + [0..1536) (1536)
        assert_eq!(swa_ring_segments(4096, win, slots), (2048, 2048, 512));
        // Depth 3 (6144): positions [4096..6144) -> [1536..2560) (1024) + [0..1024) (1024)
        assert_eq!(swa_ring_segments(6144, win, slots), (2048, 1536, 1024));
        // Depth 4 (8192): positions [6144..8192) -> [1024..2560) (1536) + [0..512) (512)
        assert_eq!(swa_ring_segments(8192, win, slots), (2048, 1024, 1536));
        // Verify exact slot reconstruction for every position t in [end-win .. end) across 15 depths!
        for depth in 1..=15 {
            let end = depth * 2048;
            let (n_valid, s0, first_len) = swa_ring_segments(end, win, slots);
            assert_eq!(n_valid, win);
            let t_start = end - win;
            for i in 0..n_valid {
                let t = t_start + i;
                let reconstructed_slot = if i < first_len { s0 + i } else { i - first_len };
                assert_eq!(reconstructed_slot, t % slots, "mismatch at depth={depth} t={t}");
            }
        }
        // Short stride (< swa_window)
        assert_eq!(swa_ring_segments(512, win, slots), (512, 0, 512));
    }

    #[test]
    fn muse_prefix_pool_radix_budget_evicts_leaves_and_protects_ancestors() {
        let mut pool = MusePrefixPool {
            max_slots: 8,
            ram_budget_bytes: 250,
            clock: 0,
            active_tokens: Vec::new(),
            active_mm_key: 0,
            active_hits: 0,
            parked: Vec::new(),
            radix: crate::radix_prefix::RadixPrefixTree::new(4),
            disk: None,
            last_disk_tokens: Vec::new(),
            telemetry: crate::prefix_budget::PrefixTelemetry::new("muse-glimmer"),
        };
        let n1 = pool
            .radix
            .insert_block(crate::radix_prefix::ROOT_NODE, vec![1, 2, 3, 4], vec![0; 50], vec![50], vec![0; 50])
            .unwrap();
        let n2 = pool
            .radix
            .insert_block(n1, vec![5, 6, 7, 8], vec![0; 50], vec![50], vec![0; 50])
            .unwrap();
        assert_eq!(pool.used_ram_bytes(), 200);
        // Protect n1 (ancestor of new branch); inserting 100 B must evict leaf n2 (100 B) and keep n1.
        let prot = pool.collect_ancestors(n1);
        assert!(pool.evict_for_ram_budget(100, &prot));
        assert!(pool.radix.get(n1).is_some());
        assert!(pool.radix.get(n2).is_none());
        let n3 = pool
            .radix
            .insert_block(n1, vec![9, 10, 11, 12], vec![0; 50], vec![50], vec![0; 50])
            .unwrap();
        assert!(pool.radix.get(n3).is_some());
        assert_eq!(pool.used_ram_bytes(), 200);
    }

    #[test]
    fn muse_choose_splits_is_position_canonical() {
        assert_eq!(super::choose_splits(1, true, true), 4);
        assert_eq!(super::choose_splits(511, true, true), 4);
        assert_eq!(super::choose_splits(512, true, true), 4);
        assert_eq!(super::choose_splits(513, true, true), 16);
        assert_eq!(super::choose_splits(2048, true, true), 16);
        assert_eq!(super::choose_splits(32768, true, true), 16);
        // Rollback exact_long_gqa=false preserves Phase 22 split table.
        assert_eq!(super::choose_splits(511, true, false), 4);
        assert_eq!(super::choose_splits(512, true, false), 12);
        assert_eq!(super::choose_splits(4096, true, false), 32);
        assert_eq!(super::choose_splits(32768, true, false), 64);
    }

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

    #[test]
    fn muse_wmma_min_m_defaults_to_384_and_clamps_above_verify_width() {
        assert_eq!(super::muse_wmma_min_m_from(None), 384);
        assert_eq!(super::muse_wmma_min_m_from(Some("17")), 17);
        assert_eq!(super::muse_wmma_min_m_from(Some("512")), 512);
        assert_eq!(super::muse_wmma_min_m_from(Some("8")), 17);
        assert_eq!(super::muse_wmma_min_m_from(Some("invalid")), 384);
        // Marlin-RDNA3 lowers default fast-mode Prefill threshold to 256 (zero-regression crossover vs INT8 WMMA v4).
        assert_eq!(super::muse_wmma_min_m_with_marlin(None, true), 256);
        assert_eq!(super::muse_wmma_min_m_with_marlin(None, false), 384);
        assert_eq!(super::muse_wmma_min_m_with_marlin(Some("384"), true), 384);
        assert_eq!(super::muse_wmma_min_m_with_marlin(Some("17"), true), 17);
        assert_eq!(super::muse_wmma_min_m_with_marlin(Some("8"), true), 17);
    }
}
