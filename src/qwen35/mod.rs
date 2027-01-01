//! Native RDNA3 HIP inference for Qwen 3.5 / 3.6 hybrid MoE GGUFs (`general.architecture = qwen35moe`).
//!
//! Layer schedule: `(il + 1) % full_attention_interval != 0` → Gated DeltaNet, otherwise Gated full GQA.
//! Every layer is followed by a 256-expert top-8 MoE plus a sigmoid-gated shared expert.
pub(crate) mod hip_ctx;

use crate::gguf::Model as GgufModel;
use hip_ctx::{CapturedGraph, DecodeControl, DeviceBuffer, PinnedBox, QwenHip, Result};
use std::{
    ffi::c_void,
    path::Path,
    time::{Duration, Instant},
};

const MAX_BATCH: usize = 64;
const DECODE_SPLITS: u32 = 16;
const SAMPLE_BLOCKS: usize = 128;
const SAMPLE_TOP: usize = SAMPLE_BLOCKS * 8;
const Q8_BLOCK_BYTES: usize = 40;

#[derive(Clone, Copy)]
struct Dims {
    n_embd: usize,
    vocab: usize,
    n_layer: usize,
    interval: usize,
    eps: f32,
    // DeltaNet
    h_k: usize,
    h_v: usize,
    s: usize,
    key_dim: usize,
    val_dim: usize,
    conv_dim: usize,
    // GQA
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_dim: usize,
    freq_base: f32,
    // MoE
    n_expert: usize,
    top_k: usize,
    ffn: usize,
    ffn_sh: usize,
}

impl Dims {
    fn from_gguf(m: &GgufModel) -> Result<Self> {
        let get = |k: &str| -> Result<usize> {
            m.meta_u64(k)
                .map(|v| v as usize)
                .ok_or_else(|| format!("qwen35moe: missing metadata {k}").into())
        };
        let dense = m.architecture() == "qwen35";
        let block_count = get("block_count")?;
        let nextn = m.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
        let n_embd = get("embedding_length")?;
        let s = get("ssm.state_size")?;
        let h_k = get("ssm.group_count")?;
        let h_v = get("ssm.time_step_rank")?;
        let inner = get("ssm.inner_size")?;
        let d = Self {
            n_embd,
            vocab: m.vocab_size(),
            n_layer: block_count.checked_sub(nextn).ok_or("invalid NextN count")?,
            interval: m.meta_u64("full_attention_interval").unwrap_or(4) as usize,
            eps: m.meta_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            h_k,
            h_v,
            s,
            key_dim: h_k * s,
            val_dim: inner,
            conv_dim: 2 * h_k * s + inner,
            n_head: get("attention.head_count")?,
            n_head_kv: get("attention.head_count_kv")?,
            head_dim: get("attention.key_length")?,
            rope_dim: get("rope.dimension_count")?,
            freq_base: m.meta_f32("rope.freq_base").unwrap_or(1e7),
            n_expert: if dense { 0 } else { get("expert_count")? },
            top_k: if dense { 0 } else { get("expert_used_count")? },
            ffn: if dense { get("feed_forward_length")? } else { get("expert_feed_forward_length")? },
            ffn_sh: m
                .meta_u64("expert_shared_feed_forward_length")
                .unwrap_or(512) as usize,
        };
        // The compiled RDNA kernels are specialized for these shapes.
        let ok = if dense {
            // Both dense layouts use the same head dimensions and DeltaNet kernels.
            matches!((d.n_layer,d.n_embd,d.ffn,d.h_v,d.n_head),
                (64,5120,17408,48,24) | (32,4096,12288,32,16))
                && d.h_k == 16 && d.s == 128 && d.val_dim == d.h_v*d.s
                && d.n_head_kv == 4 && d.head_dim == 256 && d.rope_dim == 64
                && d.interval == 4 && d.vocab == 248320
        } else { d.n_embd == 2048 && d.h_k > 0 && d.n_head_kv > 0 && d.interval > 0
            && d.s == 128
            && d.h_v % d.h_k == 0
            && d.h_v == 32
            && d.val_dim == d.h_v * d.s
            && d.head_dim == 256
            && d.rope_dim <= d.head_dim
            && d.n_head % d.n_head_kv == 0
            && d.n_expert == 256
            && d.top_k == 8
            && d.ffn == 512
            && d.ffn_sh == 512
            && d.conv_dim % 128 == 0 };
        if !ok {
            return Err(format!(
                "Qwen35 shape not supported by RDNA kernels (n_embd={}, S={}, H_k={}, H_v={}, head_dim={}, experts={}x{}, ffn={})",
                d.n_embd, d.s, d.h_k, d.h_v, d.head_dim, d.n_expert, d.top_k, d.ffn
            )
            .into());
        }
        Ok(d)
    }

    fn is_recurrent(&self, il: usize) -> bool {
        (il + 1) % self.interval != 0
    }
}

pub(crate) fn validate_small(m:&GgufModel)->Result<()>{
    let d=Dims::from_gguf(m)?;
    if d.n_layer!=32{return Err("Expected Qwen3.5-9B layout".into())}
    validate_dense(m,&d)
}

fn dense_embedding_types(layers: usize) -> &'static [u32] {
    crate::compat::qwen35_dense_embedding_types(layers)
}

#[test]
fn q3k_embedding_is_27b_only() {
    assert!(crate::compat::qwen35_dense_embedding_fast_types(64).contains(&11));
    assert!(!crate::compat::qwen35_dense_embedding_fast_types(32).contains(&11));
    assert!(dense_embedding_types(64).contains(&12));
    assert!(dense_embedding_types(32).contains(&12));
    assert!(dense_embedding_types(64).contains(&8));
    assert!(dense_embedding_types(32).contains(&8));
}

pub(crate) fn validate_q3k(m: &GgufModel) -> Result<()> {
    validate_dense(m, &Dims::from_gguf(m)?)
}

fn validate_dense(m: &GgufModel, _d: &Dims) -> Result<()> {
    let report = crate::compat::check_gguf(m);
    if !report.is_supported() {
        return Err(report.error_summary().into());
    }
    Ok(())
}

enum Mixer {
    Delta {
        qkv: *mut c_void,
        gate: *mut c_void,
        alpha: *mut c_void,
        beta: *mut c_void,
        dt_bias: *mut c_void,
        ssm_a: *mut c_void,
        conv_w: *mut c_void,
        ssm_norm: *mut c_void,
        ssm_out: *mut c_void,
        slot: usize,
    },
    Attn {
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        q_norm: *mut c_void,
        k_norm: *mut c_void,
        out: *mut c_void,
        slot: usize,
    },
}

struct MoeCompatLayer {
    mix_fmts: [i32; 5],
    sh_fmts: [i32; 3],
    gate_stride: i32,
    up_stride: i32,
    down_stride: i32,
}

struct Layer {
    dense_formats: Option<[i32; 5]>,
    moe_compat: Option<MoeCompatLayer>,
    attn_norm: *mut c_void,
    post_norm: *mut c_void,
    mixer: Mixer,
    router: *mut c_void,
    sh_gate_inp: *mut c_void,
    gate_exps: *mut c_void,
    gate_fmt: i32,
    up_exps: *mut c_void,
    up_fmt: i32,
    down_exps: *mut c_void,
    down_fmt: i32,
    gate_sh: *mut c_void,
    up_sh: *mut c_void,
    down_sh: *mut c_void,
}

/// Recurrent + KV state for one conversation (device resident).
pub(crate) struct Qwen35State {
    conv: DeviceBuffer,
    ssm: DeviceBuffer,
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
    recurrent_bytes: [usize; 2],
    kv_layer_bytes: usize,
    n_attn: usize,
    pub tokens: Vec<usize>,
    pub mm_key: u64,
}

/// Backing host memory for a parked Qwen3.5/3.6/3.8 state: either a single contiguous
/// pinned slab (zero-copy direct async DMA) or pageable host RAM (for overflow / demoted / disk slots).
enum Q35Storage {
    Pinned { buf: hip_ctx::PinnedBytes, len: usize },
    Pageable(Vec<u8>),
    #[cfg(test)]
    MockPinned(Vec<u8>),
}

impl Q35Storage {
    fn len(&self) -> usize {
        match self {
            Self::Pinned { len, .. } => *len,
            Self::Pageable(v) => v.len(),
            #[cfg(test)]
            Self::MockPinned(v) => v.len(),
        }
    }

    fn is_pinned(&self) -> bool {
        match self {
            Self::Pinned { .. } => true,
            Self::Pageable(_) => false,
            #[cfg(test)]
            Self::MockPinned(_) => true,
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned { buf, len } => &buf.as_slice()[..*len],
            Self::Pageable(v) => v.as_slice(),
            #[cfg(test)]
            Self::MockPinned(v) => v.as_slice(),
        }
    }

    fn demote_to_pageable(&mut self) {
        if !self.is_pinned() {
            return;
        }
        let copied = self.as_slice().to_vec();
        *self = Self::Pageable(copied);
    }
}

/// Host-RAM parked copy of a conversation (contiguous `conv || ssm || kv` slab).
struct ParkedState {
    storage: Q35Storage,
    conv_len: usize,
    ssm_len: usize,
    kv_len: usize,
    tokens: Vec<usize>,
}

impl ParkedState {
    fn bytes(&self) -> usize {
        self.storage.len()
    }

    fn is_pinned(&self) -> bool {
        self.storage.is_pinned()
    }

    fn conv_slice(&self) -> &[u8] {
        &self.storage.as_slice()[..self.conv_len]
    }

    fn ssm_slice(&self) -> &[u8] {
        &self.storage.as_slice()[self.conv_len..self.conv_len + self.ssm_len]
    }

    fn kv_slice(&self) -> &[u8] {
        let off = self.conv_len + self.ssm_len;
        &self.storage.as_slice()[off..off + self.kv_len]
    }
}

/// Device snapshot of recurrent state at a token boundary (KV cache is append-only and shared).
struct Snapshot {
    ring: Vec<u8>,
    conv: DeviceBuffer,
    ssm: DeviceBuffer,
    len: usize,
}

struct CacheEntry {
    ring: Vec<u8>,
    tokens: Vec<usize>,
    mm_key: u64,
    parked: ParkedState,
    hits: u64,
    last_used: u64,
}

struct Scratch {
    split_batch: bool,
    tokens: DeviceBuffer,
    hidden: DeviceBuffer,
    hidden_attn: DeviceBuffer,
    xnorm: DeviceBuffer,
    xq8: DeviceBuffer,
    qkv: DeviceBuffer,
    qkv_conv: DeviceBuffer,
    z: DeviceBuffer,
    g: DeviceBuffer,
    beta: DeviceBuffer,
    raw: DeviceBuffer,
    mix_q8: DeviceBuffer,
    qg: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    q: DeviceBuffer,
    gate: DeviceBuffer,
    split_meta: DeviceBuffer,
    split_acc: DeviceBuffer,
    half_input: Option<DeviceBuffer>,
    scores_moe: DeviceBuffer,
    top_ids: DeviceBuffer,
    top_w: DeviceBuffer,
    inter_q8: DeviceBuffer,
    final_q8: DeviceBuffer,
    logits: DeviceBuffer,
    groups: DeviceBuffer,
    out_id: DeviceBuffer,
    ctrl: DeviceBuffer,
    block_mass: DeviceBuffer,
    sample_top: DeviceBuffer,
    sample_max: DeviceBuffer,
}

#[derive(Default)]
pub(crate) struct GenStats {
    pub cache_n: usize,
    pub prompt: Duration,
    pub predicted: Duration,
}

pub(crate) struct Qwen35Engine {
    hip: QwenHip,
    d: Dims,
    _weights: DeviceBuffer,
    token_embd: *mut c_void,
    token_embd_fmt: i32,
    output_norm: *mut c_void,
    output: *mut c_void,
    output_fmt: i32,
    layers: Vec<Layer>,
    pub context: usize,
    scratch: Scratch,
    active: Option<Qwen35State>,
    parked: Vec<CacheEntry>,
    max_slots: usize,
    ram_budget_bytes: usize,
    pinned_budget_bytes: usize,
    telemetry: crate::prefix_budget::PrefixTelemetry,
    pub vision: Option<crate::vision::qwen3vl::Qwen3VlVision>,
    pos_3d_buf: Option<DeviceBuffer>,
    decode_fast: u8,
    decode_attn_v2: bool,
    moe_compat: bool,
    moe_compat_buf: Option<DeviceBuffer>,
    gemm: Option<DenseGemm>,
    prefill_width: usize,
    clock: u64,
    ctrl_host: PinnedBox<DecodeControl>,
    out_host: PinnedBox<i32>,
    graph_greedy: Option<CapturedGraph>,
    graph_sample: Option<CapturedGraph>,
    graph_full: Option<CapturedGraph>,
    draft: Option<draft::Draft>,
    disk: Option<crate::kv_disk_cache::KvDiskCache>,
    last_disk_tokens: Vec<usize>,
    pub load_ms: f64,
}

fn ptr_arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast()
}

/// Kernel argument packed into an 8-byte slot (HIP reads `sizeof(param)` bytes, little-endian).
trait KArg {
    fn bits(self) -> u64;
}
impl KArg for *mut c_void {
    fn bits(self) -> u64 {
        self as usize as u64
    }
}
impl KArg for i32 {
    fn bits(self) -> u64 {
        self as u32 as u64
    }
}
impl KArg for f32 {
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
}

macro_rules! launch {
    ($hip:expr, $f:expr, $grid:expr, $block:expr, $lds:expr, $stream:expr; $($arg:expr),* $(,)?) => {{
        let mut slots: Vec<u64> = vec![$(KArg::bits($arg)),*];
        let mut args: Vec<*mut c_void> = slots.iter_mut().map(|v| ptr_arg(v)).collect();
        unsafe { $hip.launch($f, $grid, $block, $lds, $stream, &mut args) }
    }};
}

mod draft;

// 89 and 128 rows lose to the original tail path. 192 wins on all 14 shapes.
const GEMM_MIN: usize = 192;
const GEMM_ROWS: usize = 512;

fn chunk_len(n: usize, width: usize) -> usize {
    if width >= GEMM_MIN && n >= GEMM_MIN { n.min(width) } else { n.min(width).min(MAX_BATCH) }
}

#[test]
fn gemm_preserves_decode_and_partial_chunks() {
    for n in 1..GEMM_MIN { assert_eq!(chunk_len(n,512),n.min(64)); }
    for n in [192,193,256,269,270,274,511,512] { assert_eq!(chunk_len(n,512),n); }
    assert_eq!(chunk_len(1298,512),512);
    assert_eq!(chunk_len(512,64),64);
    assert_eq!(chunk_len(512,32),32);
    for n in 1..=4096 {
        let mut left=n;
        while left>0 {
            let m=chunk_len(left,512);
            assert!(m<=64 || (GEMM_MIN..=GEMM_ROWS).contains(&m));
            assert!(m>0 && m<=left);
            left-=m;
        }
    }
}

// Diagnostics can isolate projection families without changing the chunk plan.
const FFN_GEMM:u8=1;
const DELTA_GEMM:u8=2;
const FULL_GEMM:u8=4;

fn attention_mode(setting:Option<&str>,m:usize,dim:u32)->u8 {
    if !(GEMM_MIN..=GEMM_ROWS).contains(&m) || dim!=256 {return 0}
    match setting {Some("1")=>2,Some("tail")=>1,_=>0}
}

#[test]
fn attention_groups_own_each_row_once(){
    for m in [1,4,8,28,64,89,191,192,193,268,270,271,511,512] {
        assert_eq!(attention_mode(Some("0"),m,256),0);
        assert_eq!(attention_mode(Some("1"),m,128),0);
        assert_eq!(attention_mode(Some("1"),m,256),if m>=192{2}else{0});
        if m<192 {continue}
        let mut owners=vec![0;m];
        for start in (0..m).step_by(4) {
            let first=start.min(m-4);
            for i in first..first+4 { if i>=start {owners[i]+=1;} }
        }
        assert!(owners.iter().all(|&n|n==1));
    }
}

struct DenseGemm {
    parts:u8,
    attention:u8,
    tile_m:usize,
    b_cap_bytes:usize,
    _module: hip_ctx::LoadedModule,
    _marlin_mod: Option<hip_ctx::LoadedModule>,
    marlin_q4k: Option<[*mut c_void; 3]>,
    marlin_q6k: Option<[*mut c_void; 3]>,
    input: *mut c_void,
    product: *mut c_void,
    product_res: *mut c_void,
    product_swiglu: *mut c_void,
    expand: [*mut c_void;24],
}

fn qwen35_marlin_eligible(fmt: i32, m: usize) -> bool {
    fmt == 12 || (fmt == 14 && m <= 384)
}

impl DenseGemm {
    fn new(hip:&QwenHip) -> Result<Self> {
        let module=hip_ctx::LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("rdna3-fp16-gemm"))?;
        let mut expand=[std::ptr::null_mut();24];
        for fmt in [8,11,12,13,14,23] {
            expand[fmt]=module.func(&std::ffi::CString::new(format!("dequant_{fmt}"))?)?;
        }
        let use_marlin = hip.api.target == crate::hip_core::Target::parse("gfx1100")?
            && std::env::var("QWEN35_MARLIN_RDNA3").as_deref() != Ok("0");
        let (marlin_mod, marlin_q4k, marlin_q6k) = if use_marlin {
            let mm = hip_ctx::LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("marlin-rdna3-q4k"))?;
            let q4 = [
                mm.func(c"mr_raw_q4k_m128n64")?,
                mm.func(c"mr_raw_q4k_m128n64_res")?,
                mm.func(c"mr_raw_q4k_m128n64_swiglu")?,
            ];
            let q6 = [
                mm.func(c"mr_raw_q6k_m128n64")?,
                mm.func(c"mr_raw_q6k_m128n64_res")?,
                mm.func(c"mr_raw_q6k_m128n64_swiglu")?,
            ];
            (Some(mm), Some(q4), Some(q6))
        } else {
            (None, None, None)
        };
        let tile_m = if std::env::var("QWEN35_GEMM_TILE").as_deref() == Ok("64") { 64 } else { 128 };
        let (product, product_res, product_swiglu) = if tile_m == 128 {
            (module.func(c"gemm_128x128")?, module.func(c"gemm_128x128_res")?, module.func(c"gemm_128x128_swiglu")?)
        } else {
            (module.func(c"gemm_64x128")?, module.func(c"gemm_64x128_res")?, module.func(c"gemm_64x128_swiglu")?)
        };
        Ok(Self {
            parts:match std::env::var("QWEN35_GEMM_DIAG").as_deref(){
                Ok("ffn")=>FFN_GEMM,Ok("delta")=>DELTA_GEMM,Ok("full")=>FULL_GEMM,
                Ok("none")=>0,_=>FFN_GEMM|DELTA_GEMM|FULL_GEMM,
            },
            attention: attention_mode(
                crate::autoconfig::dense_attention_setting(
                    hip.api.verified_xtx,
                    std::env::var("QWEN35_ATTN_PREFILL_V2").ok().as_deref(),
                ),
                GEMM_ROWS, 256,
            ),
            tile_m,
            b_cap_bytes: std::env::var("QWEN35_GEMM_B_MIB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(64)
                .clamp(16, 256)
                * 1024
                * 1024,
            input: module.func(c"gemm_input")?,
            product,
            product_res,
            product_swiglu,
            expand, _module:module,
            _marlin_mod: marlin_mod,
            marlin_q4k,
            marlin_q6k,
        })
    }

    fn supports(&self, fmt:i32) -> bool {
        self.expand.get(fmt as usize).is_some_and(|p| !p.is_null())
    }

    // Phase 18-A: fused residual-add / SwiGLU epilogues eliminate temp FP32 plane & gemm_finish launch,
    // allowing single-stripe weight dequantization inside idle split_acc across 27B, 9B, and Qwen3.6.
    fn project(&self,hip:&QwenHip,s:&Scratch,stream:*mut c_void,m:usize,w:*mut c_void,
               fmt:i32,x:*mut c_void,y:*mut c_void,k:usize,n:usize,res:*mut c_void,op:i32) -> Result<()> {
        debug_assert!((GEMM_MIN..=GEMM_ROWS).contains(&m));
        let a=s.half_input.as_ref().ok_or("missing half input")?;
        let y_in_split = y == s.split_acc.ptr();
        let b_off = if y_in_split { (m * n * 4 + 255) & !255 } else { 0 };
        let avail = s.split_acc.len().saturating_sub(b_off).min(self.b_cap_bytes);
        let stripe = ((avail / (k * 2)) / 128 * 128).min(n).min(8192);
        if k%256!=0 || n%128!=0 || stripe==0 || a.len()<m*k*2 || !matches!(op,0|2) {
            return Err(format!("invalid GEMM workspace or shape m={m} k={k} n={n} avail={avail}").into());
        }
        let b=s.split_acc.offset(b_off);
        let total_packs = (m * k / 8) as i32;
        if op!=2 {
            launch!(hip,self.input,((total_packs as u32).div_ceil(128),1,1),(128,1,1),0,stream;
                x,a.ptr(),total_packs)?;
        }
        // Phase 4 Marlin-RDNA3: single-launch fused online-dequant + FP16 WMMA for raw GGUF Q4_K & Q6_K
        // (0-bit exact with dequant_12/dequant_14 + gemm_128x128{,_res,_swiglu}, 0 extra VRAM, 0 repacking).
        let mr_funcs = if qwen35_marlin_eligible(fmt, m) {
            if fmt == 12 { self.marlin_q4k } else { self.marlin_q6k }
        } else {
            None
        };
        if let Some([f_plain, f_res, f_swiglu]) = mr_funcs {
            let grid = (n.div_ceil(64) as u32, m.div_ceil(128) as u32, 1);
            if !res.is_null() {
                launch!(hip, f_res, grid, (128, 1, 1), 0, stream;
                    w, a.ptr(), y, res, m as i32, n as i32, k as i32, n as i32, 0i32)?;
            } else if op == 2 {
                launch!(hip, f_swiglu, grid, (128, 1, 1), 0, stream;
                    w, a.ptr(), y, m as i32, n as i32, k as i32, n as i32, 0i32)?;
            } else {
                launch!(hip, f_plain, grid, (128, 1, 1), 0, stream;
                    w, a.ptr(), y, m as i32, n as i32, k as i32, n as i32, 0i32)?;
            }
            return Ok(());
        }
        for start in (0..n).step_by(stripe) {
            let rows=stripe.min(n-start);
            launch!(hip,self.expand[fmt as usize],((rows*k/8).div_ceil(128) as u32,1,1),(128,1,1),0,stream;
                w,b,k as i32,start as i32,rows as i32)?;
            let grid = (rows.div_ceil(128) as u32, m.div_ceil(self.tile_m) as u32, 1);
            if !res.is_null() {
                launch!(hip,self.product_res,grid,(128,1,1),0,stream;
                    a.ptr(),b,y,res,m as i32,rows as i32,k as i32,n as i32,start as i32)?;
            } else if op == 2 {
                launch!(hip,self.product_swiglu,grid,(128,1,1),0,stream;
                    a.ptr(),b,y,m as i32,rows as i32,k as i32,n as i32,start as i32)?;
            } else {
                launch!(hip,self.product,grid,(128,1,1),0,stream;
                    a.ptr(),b,y,m as i32,rows as i32,k as i32,n as i32,start as i32)?;
            }
        }
        Ok(())
    }
}


// Diagnostic only. Use a separate run from the timing comparison.
struct SwitchLogits {
    first: usize,
    file: std::fs::File,
}
impl SwitchLogits {
    fn configured() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("QWEN35_SWITCH_LOGITS") else {return Ok(None)};
        let first = std::env::var("QWEN35_SWITCH_POSITION")?.parse()?;
        Ok(Some(Self { first, file: std::fs::File::create_new(path)? }))
    }
    fn record(&mut self, engine: &Qwen35Engine, pos: usize) -> Result<()> {
        use std::io::Write;
        if pos >= self.first && pos - self.first < 4 {
            let mut bytes = vec![0;engine.d.vocab*4];
            engine.hip.copy_d2h_sync(&mut bytes,engine.scratch.logits.ptr())?;
            self.file.write_all(&bytes)?;
        }
        Ok(())
    }
}

impl Qwen35State {
    fn new(hip: &QwenHip, d: &Dims, context: usize) -> Result<Self> {
        let n_rec = (0..d.n_layer).filter(|&il| d.is_recurrent(il)).count();
        let n_attn = d.n_layer - n_rec;
        let conv_bytes = n_rec * d.conv_dim * 3 * 4;
        let ssm_bytes = n_rec * d.h_v * d.s * d.s * 4;
        let kv_layer_bytes = context * d.n_head_kv * d.head_dim * 2;
        let st = Self {
            conv: hip.alloc(conv_bytes)?,
            ssm: hip.alloc(ssm_bytes)?,
            k_cache: hip.alloc(kv_layer_bytes * n_attn)?,
            v_cache: hip.alloc(kv_layer_bytes * n_attn)?,
            recurrent_bytes: [conv_bytes, ssm_bytes],
            kv_layer_bytes,
            n_attn,
            tokens: Vec::new(),
            mm_key: 0,
        };
        st.reset(hip)?;
        Ok(st)
    }

    fn reset(&self, hip: &QwenHip) -> Result<()> {
        self.conv.zero_async(hip.stream)?;
        self.ssm.zero_async(hip.stream)?;
        Ok(())
    }

    fn kv_used_bytes(&self, d: &Dims, n_tokens: usize) -> usize {
        n_tokens * d.n_head_kv * d.head_dim * 2
    }

    fn park(&self, hip: &QwenHip, d: &Dims, try_pinned: bool) -> Result<ParkedState> {
        let t0 = Instant::now();
        hip.sync()?;
        let used = self.kv_used_bytes(d, self.tokens.len());
        let conv_len = self.recurrent_bytes[0];
        let ssm_len = self.recurrent_bytes[1];
        let kv_len = used * self.n_attn * 2;
        let total = conv_len + ssm_len + kv_len;

        let pinned_opt = if try_pinned && total > 0 && QwenHip::pinned_kv_enabled() {
            hip.pinned_bytes(total).ok()
        } else {
            None
        };

        let storage = if let Some(mut pb) = pinned_opt {
            let base = pb.as_mut_ptr().cast::<u8>();
            let mut ops: Vec<(*mut c_void, *const c_void, usize)> = Vec::with_capacity(2 + self.n_attn * 2);
            let mut off = 0usize;
            if conv_len > 0 {
                ops.push((unsafe { base.add(off).cast() }, self.conv.ptr().cast_const(), conv_len));
                off += conv_len;
            }
            if ssm_len > 0 {
                ops.push((unsafe { base.add(off).cast() }, self.ssm.ptr().cast_const(), ssm_len));
                off += ssm_len;
            }
            if used > 0 {
                for l in 0..self.n_attn {
                    let dev_off = l * self.kv_layer_bytes;
                    ops.push((unsafe { base.add(off).cast() }, self.k_cache.offset(dev_off).cast_const(), used));
                    off += used;
                    ops.push((unsafe { base.add(off).cast() }, self.v_cache.offset(dev_off).cast_const(), used));
                    off += used;
                }
            }
            hip.copy_d2h_pinned_direct(&ops)?;
            Q35Storage::Pinned { buf: pb, len: total }
        } else {
            let mut slab = vec![0u8; total];
            let mut ops: Vec<(*mut c_void, &mut [u8])> = Vec::with_capacity(2 + self.n_attn * 2);
            let (c_slice, rest) = slab.split_at_mut(conv_len);
            let (s_slice, mut kv_rem) = rest.split_at_mut(ssm_len);
            if !c_slice.is_empty() {
                ops.push((self.conv.ptr(), c_slice));
            }
            if !s_slice.is_empty() {
                ops.push((self.ssm.ptr(), s_slice));
            }
            if used > 0 {
                for l in 0..self.n_attn {
                    let dev_off = l * self.kv_layer_bytes;
                    let (k_slice, r1) = kv_rem.split_at_mut(used);
                    let (v_slice, r2) = r1.split_at_mut(used);
                    ops.push((self.k_cache.offset(dev_off), k_slice));
                    ops.push((self.v_cache.offset(dev_off), v_slice));
                    kv_rem = r2;
                }
            }
            let avg_bytes = total / ops.len().max(1);
            if avg_bytes >= 2 * 1024 * 1024 {
                for (src, dst) in ops.iter_mut() {
                    if !dst.is_empty() {
                        hip.copy_d2h_sync(dst, *src)?;
                    }
                }
            } else {
                hip.copy_d2h_batched(&mut ops)?;
            }
            Q35Storage::Pageable(slab)
        };

        if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "KV_TIMING qwen35 park tokens={} bytes={} pinned={} ms={:.3}",
                self.tokens.len(),
                total,
                usize::from(storage.is_pinned()),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(ParkedState { storage, conv_len, ssm_len, kv_len, tokens: self.tokens.clone() })
    }

    fn unpark(&mut self, hip: &QwenHip, d: &Dims, p: &ParkedState) -> Result<()> {
        let t0 = Instant::now();
        hip.sync()?;
        let used = self.kv_used_bytes(d, p.tokens.len());
        match &p.storage {
            Q35Storage::Pinned { buf, .. } => {
                let base = buf.ptr().cast::<u8>();
                let mut ops: Vec<(*mut c_void, *const c_void, usize)> = Vec::with_capacity(2 + self.n_attn * 2);
                let mut off = 0usize;
                if p.conv_len > 0 {
                    ops.push((self.conv.ptr(), unsafe { base.add(off).cast() }, p.conv_len));
                    off += p.conv_len;
                }
                if p.ssm_len > 0 {
                    ops.push((self.ssm.ptr(), unsafe { base.add(off).cast() }, p.ssm_len));
                    off += p.ssm_len;
                }
                if used > 0 {
                    for l in 0..self.n_attn {
                        let dev_off = l * self.kv_layer_bytes;
                        ops.push((self.k_cache.offset(dev_off), unsafe { base.add(off).cast() }, used));
                        off += used;
                        ops.push((self.v_cache.offset(dev_off), unsafe { base.add(off).cast() }, used));
                        off += used;
                    }
                }
                hip.copy_h2d_pinned_direct(&ops)?;
            }
            Q35Storage::Pageable(_) => {
                let mut ops: Vec<(*mut c_void, &[u8])> = Vec::with_capacity(2 + self.n_attn * 2);
                if p.conv_len > 0 {
                    ops.push((self.conv.ptr(), p.conv_slice()));
                }
                if p.ssm_len > 0 {
                    ops.push((self.ssm.ptr(), p.ssm_slice()));
                }
                if used > 0 {
                    let kv = p.kv_slice();
                    for l in 0..self.n_attn {
                        let dev_off = l * self.kv_layer_bytes;
                        ops.push((self.k_cache.offset(dev_off), &kv[(2 * l) * used..(2 * l + 1) * used]));
                        ops.push((self.v_cache.offset(dev_off), &kv[(2 * l + 1) * used..(2 * l + 2) * used]));
                    }
                }
                let avg_bytes = p.bytes() / ops.len().max(1);
                if avg_bytes >= 2 * 1024 * 1024 {
                    for &(dst, src) in &ops {
                        if !src.is_empty() {
                            hip.copy_h2d_sync(dst, src)?;
                        }
                    }
                } else {
                    hip.copy_h2d_batched(&ops)?;
                }
            }
            #[cfg(test)]
            Q35Storage::MockPinned(_) => unreachable!("MockPinned is test-only"),
        }
        if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "KV_TIMING qwen35 restore tokens={} bytes={} pinned={} ms={:.3}",
                p.tokens.len(),
                p.bytes(),
                usize::from(p.is_pinned()),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        self.tokens = p.tokens.clone();
        Ok(())
    }
}

impl Qwen35Engine {
    pub fn load(runtime_bin: &Path, model_path: &Path, context: usize, cache_slots: usize) -> Result<Self> {
        let t0 = Instant::now();
        let m = GgufModel::open_any(model_path)?;
        let dense = m.architecture() == "qwen35";
        if !dense && m.architecture() != "qwen35moe" {
            return Err(format!("expected qwen35moe GGUF, found {}", m.architecture()).into());
        }
        let d = Dims::from_gguf(&m)?;
        if dense { validate_dense(&m,&d)?; }
        crate::startup::add("gguf_open_ms",t0.elapsed());
        let hip = crate::startup::timed("hip_init_ms",|| -> Result<_> {
            let mut hip = QwenHip::new(runtime_bin, dense)?;
            if dense && m.info("token_embd.weight")?.format == 11 {
                hip.use_q3k_embedding()?;
            }
            Ok(hip)
        })?;
        let weight_start=Instant::now();
        let (path, region_start, region_len) = m.trunk_region_source(d.n_layer)?;
        crate::autoconfig::budget(if dense && d.n_layer==32{"qwen35-9b"}
            else if dense && crate::autoconfig::gemm_requested(false) && std::env::var("QWEN35_COMPACT").as_deref()!=Ok("1") {"qwen35-gemm"}
            else {m.architecture()}, hip.api.free_at_load, region_len, context, true, false)?;
        let weights = crate::startup::timed("main_upload_ms",||hip.upload_file_region(path, region_start, region_len))?;
        let base = weights.ptr();
        let dev = |name: &str| -> Result<*mut c_void> {
            let t = m.info(name)?;
            let off = usize::try_from(t.offset - region_start)?;
            Ok(unsafe { base.cast::<u8>().add(off).cast() })
        };
        let fmt = |name: &str| -> Result<i32> { Ok(m.info(name)?.format as i32) };
        let check_fmt = |name: &str, allowed: &[u32]| -> Result<()> {
            let f = m.info(name)?.format;
            if !allowed.contains(&f) {
                return Err(format!("{name}: unsupported quant type {f}").into());
            }
            Ok(())
        };

        let mut layers = Vec::with_capacity(d.n_layer);
        let (mut rec_slot, mut attn_slot) = (0usize, 0usize);
        let mut moe_any_compat = false;
        let expert_stride = |name: &str| -> Result<i32> {
            Ok(i32::try_from(m.info(name)?.byte_len()? / d.n_expert)?)
        };
        for il in 0..d.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let mixer = if d.is_recurrent(il) {
                for n in ["attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"] {
                    check_fmt(&p(n), if dense { crate::compat::QWEN35_DENSE_MATRIX_TYPES } else { crate::compat::QWEN35_MOE_DENSE_TYPES })?;
                }
                for n in ["ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight"] {
                    check_fmt(&p(n), &[0])?;
                }
                for n in ["ssm_alpha.weight","ssm_beta.weight"] {
                    check_fmt(&p(n), if dense { crate::compat::QWEN35_DENSE_SSM_CTRL_TYPES } else { crate::compat::QWEN35_MOE_SSM_CTRL_TYPES })?;
                }
                let mx = Mixer::Delta {
                    qkv: dev(&p("attn_qkv.weight"))?,
                    gate: dev(&p("attn_gate.weight"))?,
                    alpha: dev(&p("ssm_alpha.weight"))?,
                    beta: dev(&p("ssm_beta.weight"))?,
                    dt_bias: dev(&p("ssm_dt.bias"))?,
                    ssm_a: dev(&p("ssm_a"))?,
                    conv_w: dev(&p("ssm_conv1d.weight"))?,
                    ssm_norm: dev(&p("ssm_norm.weight"))?,
                    ssm_out: dev(&p("ssm_out.weight"))?,
                    slot: rec_slot,
                };
                rec_slot += 1;
                mx
            } else {
                for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                    check_fmt(&p(n), if dense { crate::compat::QWEN35_DENSE_MATRIX_TYPES } else { crate::compat::QWEN35_MOE_DENSE_TYPES })?;
                }
                let mx = Mixer::Attn {
                    q: dev(&p("attn_q.weight"))?,
                    k: dev(&p("attn_k.weight"))?,
                    v: dev(&p("attn_v.weight"))?,
                    q_norm: dev(&p("attn_q_norm.weight"))?,
                    k_norm: dev(&p("attn_k_norm.weight"))?,
                    out: dev(&p("attn_output.weight"))?,
                    slot: attn_slot,
                };
                attn_slot += 1;
                mx
            };
            if dense {
                let formats = if d.is_recurrent(il) {
                    [
                        fmt(&p("attn_qkv.weight"))?,
                        fmt(&p("attn_gate.weight"))?,
                        fmt(&p("ssm_alpha.weight"))?,
                        fmt(&p("ssm_beta.weight"))?,
                        fmt(&p("ssm_out.weight"))?,
                    ]
                } else {
                    [fmt(&p("attn_q.weight"))?,fmt(&p("attn_k.weight"))?,fmt(&p("attn_v.weight"))?,0,fmt(&p("attn_output.weight"))?]
                };
                for n in ["ffn_gate.weight","ffn_up.weight","ffn_down.weight"] {
                    check_fmt(&p(n), crate::compat::QWEN35_DENSE_MATRIX_TYPES)?;
                }
                let null = std::ptr::null_mut();
                layers.push(Layer {
                    dense_formats: Some(formats),
                    moe_compat: None,
                    attn_norm: dev(&p("attn_norm.weight"))?, post_norm: dev(&p("post_attention_norm.weight"))?,
                    mixer, router:null, sh_gate_inp:null, gate_sh:null, up_sh:null, down_sh:null,
                    gate_exps:dev(&p("ffn_gate.weight"))?, gate_fmt:fmt(&p("ffn_gate.weight"))?,
                    up_exps:dev(&p("ffn_up.weight"))?, up_fmt:fmt(&p("ffn_up.weight"))?,
                    down_exps:dev(&p("ffn_down.weight"))?, down_fmt:fmt(&p("ffn_down.weight"))?,
                });
                continue;
            }
            check_fmt(&p("ffn_gate_exps.weight"), crate::compat::QWEN35_MOE_EXPS_TYPES)?;
            check_fmt(&p("ffn_up_exps.weight"), crate::compat::QWEN35_MOE_EXPS_TYPES)?;
            check_fmt(&p("ffn_down_exps.weight"), crate::compat::QWEN35_MOE_EXPS_TYPES)?;
            for n in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"] {
                check_fmt(&p(n), crate::compat::QWEN35_MOE_DENSE_TYPES)?;
            }
            for n in ["attn_norm.weight", "post_attention_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"] {
                check_fmt(&p(n), &[0])?;
            }
            let mix_fmts = if d.is_recurrent(il) {
                [
                    fmt(&p("attn_qkv.weight"))?,
                    fmt(&p("attn_gate.weight"))?,
                    fmt(&p("ssm_alpha.weight"))?,
                    fmt(&p("ssm_beta.weight"))?,
                    fmt(&p("ssm_out.weight"))?,
                ]
            } else {
                [
                    fmt(&p("attn_q.weight"))?,
                    fmt(&p("attn_k.weight"))?,
                    fmt(&p("attn_v.weight"))?,
                    0,
                    fmt(&p("attn_output.weight"))?,
                ]
            };
            let sh_fmts = [
                fmt(&p("ffn_gate_shexp.weight"))?,
                fmt(&p("ffn_up_shexp.weight"))?,
                fmt(&p("ffn_down_shexp.weight"))?,
            ];
            let gate_fmt = fmt(&p("ffn_gate_exps.weight"))?;
            let up_fmt = fmt(&p("ffn_up_exps.weight"))?;
            let down_fmt = fmt(&p("ffn_down_exps.weight"))?;
            let layer_non_fast = if d.is_recurrent(il) {
                mix_fmts[0] != 8 || mix_fmts[1] != 8 || mix_fmts[2] != 0 || mix_fmts[3] != 0 || mix_fmts[4] != 8
            } else {
                mix_fmts[0] != 8 || mix_fmts[1] != 8 || mix_fmts[2] != 8 || mix_fmts[4] != 8
            } || sh_fmts.iter().any(|&f| f != 8)
                || !matches!(gate_fmt, 8 | 12 | 13 | 14)
                || !matches!(up_fmt, 8 | 12 | 13 | 14)
                || !matches!(down_fmt, 8 | 12 | 13 | 14);
            if layer_non_fast {
                moe_any_compat = true;
            }
            layers.push(Layer {
                dense_formats: None,
                moe_compat: Some(MoeCompatLayer {
                    mix_fmts,
                    sh_fmts,
                    gate_stride: expert_stride(&p("ffn_gate_exps.weight"))?,
                    up_stride: expert_stride(&p("ffn_up_exps.weight"))?,
                    down_stride: expert_stride(&p("ffn_down_exps.weight"))?,
                }),
                attn_norm: dev(&p("attn_norm.weight"))?,
                post_norm: dev(&p("post_attention_norm.weight"))?,
                mixer,
                router: dev(&p("ffn_gate_inp.weight"))?,
                sh_gate_inp: dev(&p("ffn_gate_inp_shexp.weight"))?,
                gate_exps: dev(&p("ffn_gate_exps.weight"))?,
                gate_fmt,
                up_exps: dev(&p("ffn_up_exps.weight"))?,
                up_fmt,
                down_exps: dev(&p("ffn_down_exps.weight"))?,
                down_fmt,
                gate_sh: dev(&p("ffn_gate_shexp.weight"))?,
                up_sh: dev(&p("ffn_up_shexp.weight"))?,
                down_sh: dev(&p("ffn_down_shexp.weight"))?,
            });
        }
        check_fmt("token_embd.weight", if dense { dense_embedding_types(d.n_layer) } else { crate::compat::QWEN35_MOE_EMBED_TYPES })?;
        check_fmt("output.weight", if dense { crate::compat::QWEN35_DENSE_OUTPUT_TYPES } else { crate::compat::QWEN35_MOE_OUTPUT_TYPES })?;
        check_fmt("output_norm.weight", &[0])?;
        if !dense {
            let te_fmt = fmt("token_embd.weight")?;
            let out_fmt = fmt("output.weight")?;
            if te_fmt != 8 || !matches!(out_fmt, 8 | 12 | 13 | 14) {
                moe_any_compat = true;
            }
        }
        let moe_compat = !dense && (moe_any_compat || std::env::var("QWEN35_FORCE_COMPAT").as_deref() == Ok("1"));
        let moe_compat_buf = if moe_compat {
            eprintln!("QWEN35MOE compat mode active (generic quant fallback via compat-quant)");
            let _ = hip.compat_kernels()?;
            Some(hip.alloc(((d.top_k + 1) * (2 * d.ffn + d.n_embd)) * 4)?)
        } else {
            None
        };

        let compact=std::env::var("QWEN35_COMPACT").as_deref()==Ok("1");
        let cache_slots=if compact{1}else{cache_slots};
        let decode_attn_v2 = if dense && d.n_layer == 64 && d.n_embd == 5120 && d.head_dim == 256 {
            let enabled = crate::autoconfig::dense_decode_attention(
                hip.api.verified_xtx && hip.kernels.decode_scores.is_some(),
                std::env::var("QWEN35_DECODE_ATTN_V2").ok().as_deref(),
            )?;
            eprintln!("QWEN35 decode attention v2={}", u8::from(enabled));
            enabled
        } else { false };
        let decode_fast = if dense && d.n_layer == 64 && d.n_embd == 5120 {
            let mode = crate::autoconfig::dense_decode_mask(
                hip.api.verified_xtx,
                std::env::var("QWEN35_DECODE_FAST").ok().as_deref(),
            )?;
            eprintln!("QWEN35 decode fast mask={mode}");
            mode
        } else { 0 };
        let is_gfx1100 = hip.api.target == crate::hip_core::Target::parse("gfx1100")?;
        let gemm = if dense && matches!(d.n_layer, 32 | 64) && !compact && hip.kernels.pack_half.is_some()
            && hip.kernels.gqa_batch.is_some() && is_gfx1100
            && std::env::var("QWEN35_GEMM_PREFILL").as_deref()==Ok("1") {
            Some(DenseGemm::new(&hip)?)
        } else if !dense && !moe_compat && !compact && is_gfx1100
            && std::env::var("QWEN35_MOE_GEMM").as_deref()==Ok("1") {
            Some(DenseGemm::new(&hip)?)
        } else { None };
        let prefill_width = if moe_compat { 1 }
            else if compact { 32 }
            else if gemm.is_some() { if dense { GEMM_ROWS } else { 256 } }
            else { MAX_BATCH };
        if dense && matches!(d.n_layer, 32 | 64) {
            if let Some(g)=&gemm {eprintln!("QWEN35 dense attention={} parts={} tile_m={}",g.attention,g.parts,g.tile_m);}
            eprintln!("QWEN35_GEMM_PREFILL={} min={GEMM_MIN} max={prefill_width}", gemm.is_some() as u8);
        } else if !dense && gemm.is_some() {
            if let Some(g)=&gemm {eprintln!("QWEN35_MOE_GEMM=1 parts={} tile_m={} min={GEMM_MIN} max={prefill_width}",g.parts,g.tile_m);}
        }
        let scratch = Self::alloc_scratch(&hip, &d, prefill_width, gemm.is_some())?;
        let ctrl_host = hip.pinned(DecodeControl {
            token_id: 0,
            pos: 0,
            sample: crate::hip::GpuSampleParams { u: 0.0, temperature: 1.0, top_p: 1.0 },
        })?;
        let out_host = hip.pinned(0i32)?;
        let active = Qwen35State::new(&hip, &d, context)?;
        hip.sync()?;
        crate::startup::add("weight_transfer_ms",weight_start.elapsed());
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "QWEN35 loaded layers={} (delta={} attn={}) resident_weights={:.3} GiB ctx={} load_ms={:.1}",
            d.n_layer,
            rec_slot,
            attn_slot,
            region_len as f64 / (1u64 << 30) as f64,
            context,
            load_ms
        );
        let budget = crate::prefix_budget::PrefixBudget::resolve(
            "QWEN35",
            !compact && cache_slots > 1,
            QwenHip::pinned_kv_enabled(),
        );
        eprintln!(
            "Qwen35 prefix pool slots={} ram_budget={} MiB pinned_budget={} MiB",
            budget.max_slots,
            budget.ram_budget_bytes / (1024 * 1024),
            budget.pinned_budget_bytes / (1024 * 1024)
        );
        let engine = Self {
            token_embd: dev("token_embd.weight")?,
            token_embd_fmt: fmt("token_embd.weight")?,
            output_norm: dev("output_norm.weight")?,
            output: dev("output.weight")?,
            output_fmt: fmt("output.weight")?,
            hip,
            d,
            _weights: weights,
            layers,
            context,
            scratch,
            active: Some(active),
            parked: Vec::new(),
            decode_fast, decode_attn_v2, moe_compat, moe_compat_buf, gemm, prefill_width,
            max_slots: budget.max_slots,
            ram_budget_bytes: budget.ram_budget_bytes,
            pinned_budget_bytes: budget.pinned_budget_bytes,
            telemetry: crate::prefix_budget::PrefixTelemetry::new("qwen35"),
            vision: None,
            pos_3d_buf: None,
            clock: 0,
            ctrl_host,
            out_host,
            graph_greedy: None,
            graph_sample: None,
            graph_full: None,
            draft: None,
            disk: None,
            last_disk_tokens: Vec::new(),
            load_ms,
        };
        engine.publish_telemetry();
        Ok(engine)
    }

    pub(crate) fn set_disk_cache(&mut self, disk: Option<crate::kv_disk_cache::KvDiskCache>) {
        self.disk = disk;
    }

    pub(crate) fn mode_tag(&self) -> String {
        let dense = self.layers.first().is_some_and(|l| l.dense_formats.is_some());
        let env_or = |k: &str| std::env::var(k).unwrap_or_default();
        let gemm_parts = self.gemm.as_ref().map_or(0, |g| g.parts);
        let gemm_attn = self.gemm.as_ref().map_or(0, |g| g.attention);
        let gemm_tile = self.gemm.as_ref().map_or(0, |g| g.tile_m);
        format!(
            "ctx={}|dense={}|gemm={}:{}:{}:{}|df={}|q8={}|wmma={}|q3k={}:{}|ord={}|topk={}|gdn={}|gqa={}",
            self.context,
            dense,
            self.gemm.is_some(),
            gemm_parts,
            gemm_attn,
            gemm_tile,
            self.draft.is_some(),
            env_or("QWEN35_Q8_1"),
            env_or("QWEN35_DENSE_WMMA"),
            env_or("QWEN35_Q3K_PREFILL_FAST"),
            env_or("QWEN35_Q3K_MIXER"),
            env_or("QWEN35_DENSE_ORDER"),
            env_or("QWEN35_TOPK_WAVE"),
            env_or("QWEN35_GDN_ORDER"),
            env_or("QWEN35_GQA_HALF_V"),
        )
    }

    fn alloc_scratch(hip: &QwenHip, d: &Dims, m: usize, need_half: bool) -> Result<Scratch> {
        let f = 4usize;
        let groups = d.vocab.div_ceil(16);
        let split_batch = std::env::var("QWEN35_SPLIT_PREFILL").as_deref() == Ok("1");
        let splits = d.n_head * DECODE_SPLITS as usize * if split_batch || hip.kernels.gqa_batch.is_some() { m } else { 1 };
        Ok(Scratch {
            split_batch,
            tokens: hip.alloc(m * 4)?,
            hidden: hip.alloc(m * d.n_embd * f)?,
            hidden_attn: hip.alloc(m * d.n_embd * f)?,
            xnorm: hip.alloc(m * d.n_embd * f)?,
            xq8: hip.alloc(m * d.n_embd / 32 * Q8_BLOCK_BYTES)?,
            qkv: hip.alloc(m * d.conv_dim * f)?,
            qkv_conv: hip.alloc(m * d.conv_dim * f)?,
            z: hip.alloc(m * d.val_dim * f)?,
            g: hip.alloc(m * d.h_v * f)?,
            beta: hip.alloc(m * d.h_v * f)?,
            raw: hip.alloc(m * d.val_dim * f)?,
            mix_q8: hip.alloc(m * d.val_dim.max(d.n_head * d.head_dim) / 32 * Q8_BLOCK_BYTES)?,
            qg: hip.alloc(m * d.n_head * d.head_dim * 2 * f)?,
            k: hip.alloc(m * d.n_head_kv * d.head_dim * f)?,
            v: hip.alloc(m * d.n_head_kv * d.head_dim * f)?,
            q: hip.alloc(m * d.n_head * d.head_dim * f)?,
            gate: hip.alloc(m * d.n_head * d.head_dim * f)?,
            split_meta: hip.alloc(splits * 2 * f)?,
            half_input: if hip.kernels.pack_half.is_some() || need_half {
                Some(hip.alloc(m*d.n_embd.max(d.ffn).max(d.val_dim).max(d.n_head*d.head_dim)*2)?)
            }else{None},
            split_acc: hip.alloc(((splits * d.head_dim).max(m*d.ffn) * f).max(if need_half { 32 * 1024 * 1024 } else { 0 }))?,
            scores_moe: hip.alloc(m * (d.n_expert + 1) * f)?,
            top_ids: hip.alloc(m * d.top_k.max(1) * 4)?,
            top_w: hip.alloc(m * (d.top_k + 1) * f)?,
            inter_q8: hip.alloc(m * (d.top_k + 1) * d.ffn / 32 * Q8_BLOCK_BYTES)?,
            final_q8: hip.alloc(d.n_embd / 32 * Q8_BLOCK_BYTES)?,
            logits: hip.alloc(d.vocab * f)?,
            groups: hip.alloc(groups * 8)?,
            out_id: hip.alloc(16)?,
            ctrl: hip.alloc(std::mem::size_of::<DecodeControl>())?,
            block_mass: hip.alloc(SAMPLE_BLOCKS * 8)?,
            sample_top: hip.alloc(SAMPLE_TOP * 8)?,
            sample_max: hip.alloc(16)?,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.d.vocab
    }

    pub fn load_vision(&mut self, mmproj_path: &Path) -> Result<()> {
        let vis = crate::vision::qwen3vl::Qwen3VlVision::load(mmproj_path, self.d.n_embd)
            .map_err(|e| format!("vision load failed: {e}"))?;
        self.hip.enable_mrope()?;
        if self.pos_3d_buf.is_none() {
            self.pos_3d_buf = Some(self.hip.alloc(self.prefill_width.max(1) * 4 * 4)?);
        }
        eprintln!(
            "VISION_READY projector=qwen3vl_merger layers={} n_embd={} proj_dim={} max_px={}",
            vis.n_layers, vis.n_embd, vis.projection_dim, vis.max_pixels
        );
        self.vision = Some(vis);
        Ok(())
    }

    pub fn encode_image(
        &self,
        img: &crate::vision::image::RgbImage,
    ) -> Result<crate::vision::qwen3vl::EncodedImage> {
        let vis = self.vision.as_ref().ok_or("vision encoder not loaded")?;
        vis.encode_on_hip(&self.hip, img).map_err(|e| format!("vision encode: {e}").into())
    }

    /// Record every kernel of one forward pass over `m` tokens at device position `*d_pos`.
    /// `d_tokens` / `d_pos` are device pointers (graph-stable for decode).
    /// When `head` is Some(sample), records the LM head + greedy argmax or GPU Top-P sampling.
    fn record_forward(
        &self,
        st: &Qwen35State,
        stream: *mut c_void,
        m: usize,
        d_tokens: *mut c_void,
        d_pos: *mut c_void,
        head: Option<bool>,
        mut trace: Option<(usize, &mut std::io::BufWriter<std::fs::File>)>,
        draft: Option<(&draft::Draft, bool)>,
        vision_override: Option<(&[(usize, &[f32])], *mut c_void)>,
    ) -> Result<()> {
        let d = &self.d;
        let k = &self.hip.kernels;
        let s = &self.scratch;
        let hip = &self.hip;
        // Only decode feeds token IDs through the pinned control block.
        // Prefill (including a one-token tail) and verification use s.tokens.
        let fast = if m == 1 && d_tokens == s.ctrl.ptr() { self.decode_fast } else { 0 };
        let mi = m as u32;
        let ne = d.n_embd as i32;
        let lds_embd = (d.n_embd / 32 * Q8_BLOCK_BYTES) as u32;
        let rms = k.rms_vec4.filter(|_| d.n_embd <= 4096 && d.n_embd % 32 == 0)
            .unwrap_or(k.rmsnorm_q8);
        let eps = d.eps;

        let events = if m > 1 {
            std::env::var("QWEN35_PREFILL_EVENTS").ok()
        } else {
            std::env::var("QWEN35_DECODE_EVENTS").ok()
        };
        let coarse = events.as_deref() == Some("coarse");
        let mut profile = if (coarse || events.as_deref() == Some("1")) && (m > 1 || d_tokens != s.ctrl.ptr()) {
            // Start, embedding, up to twelve boundaries per layer, and final head.
            Some(hip_ctx::PrefillEvents::new(&hip.api, stream, 18*self.layers.len()+5)?)
        } else { None };
        macro_rules! mark {
            ($label:expr) => {
                if let Some(events) = &mut profile {
                    // One interval per dense FFN in the coarse diagnostic mode.
                    if !coarse || !($label).starts_with("ffn_") || $label == "ffn_down" {
                        events.mark(if coarse && $label == "ffn_down" { "ffn" } else { $label })?;
                    }
                }
            };
        }
        let null = std::ptr::null_mut::<c_void>();
        let gemm=self.gemm.as_ref().filter(|_|(GEMM_MIN..=GEMM_ROWS).contains(&m));
        // Verification (<=8), scalar decode and tiny tails retain their original kernels.
        let wmma = |fmt, cols: usize, rows: usize, projection: bool| {
            let (funcs, projection_min) = k.wmma?;
            if !wmma_eligible(m, cols, rows, projection, projection_min) {
                return None;
            }
            if k.q3k_mixer && projection && q3k_mixer_eligible(fmt,m,cols,rows)
                || q3k_ffn_eligible(fmt, m, projection) {
                return k.q3k_ffn.as_ref().map(|f| f.0);
            }
            let funcs = if m == 64 && d.n_layer == 64 { k.wide.unwrap_or(funcs) } else { funcs };
            match fmt { 12 => Some(funcs[0]), 13 => Some(funcs[1]), 23 => Some(funcs[2]), _ => None }
        };
        macro_rules! wmma_project {
            ($f:expr,$w:expr,$x:expr,$y:expr,$cols:expr,$rows:expr,$res:expr,$op:expr) => {{
                let tiles = if k.wide.is_some_and(|wide| wide.contains(&$f))
                    || k.q3k_ffn.as_ref().is_some_and(|q| q.0 == $f) { 1 } else { mi.div_ceil(32) };
                let grid=((($rows)/16) as u32,tiles,1);
                if let (Some(pack),Some(input))=(k.pack_half,&s.half_input) {
                    let nb=($cols)/32;
                    // The up projection immediately follows gate on the same stream.
                    if $op!=2 {
                        launch!(hip,pack,(((m*nb).div_ceil(128)) as u32,1,1),(128,1,1),0,stream;
                            $x,input.ptr(),nb as i32,mi as i32)?;
                    }
                    launch!(hip,$f,grid,(128,1,1),0,stream;
                        $w,$x,$y,($cols) as i32,($rows) as i32,$res,$op as i32,mi as i32,input.ptr())?;
                }else{
                    launch!(hip,$f,grid,(128,1,1),0,stream;
                        $w,$x,$y,($cols) as i32,($rows) as i32,$res,$op as i32,mi as i32)?;
                }
            }};
        }
        let mixer=k.mixer_batch.as_ref().filter(|_| m>=16);
        // The score workspace is free both before QKV and after the value reduction.
        let packed_input=std::cell::Cell::new(false);
        let family=std::cell::Cell::new(DELTA_GEMM);
        macro_rules! mix_project {
            ($w:expr,$fmt:expr,$x:expr,$y:expr,$cols:expr,$rows:expr,$res:expr,$op:expr) => {{
                let fmt=$fmt;
                if let Some(g)=gemm.filter(|g| g.parts&family.get()!=0 && $op==0 && $rows>=128 && g.supports(fmt)) {
                    g.project(hip,s,stream,m,$w,fmt,$x,$y,$cols,$rows,$res,$op)?;
                } else if let Some(f)=wmma(fmt,$cols,$rows,true) {
                    wmma_project!(f,$w,$x,$y,$cols,$rows,$res,$op);
                } else if let Some(v)=mixer.filter(|_| ($cols)%256==0) {
                    let grid=(($rows).div_ceil(4) as u32,mi.div_ceil(16),1);
                    if v.mask&1!=0 && matches!(fmt,12|13) && s.split_acc.len()>=m*($cols)*2 {
                        if $x!=s.xq8.ptr() || !packed_input.replace(true) {
                            launch!(hip,v.pack,((($cols)/8).div_ceil(256) as u32,mi,1),(256,1,1),0,stream;
                                $x, s.split_acc.ptr(), ($cols) as i32)?;
                        }
                        let f=v.k[fmt as usize-12];
                        launch!(hip,f,grid,(128,1,1),0,stream;
                            $w,$w,s.split_acc.ptr(),$y,($cols) as i32,($rows) as i32,$res,$op as i32,mi as i32)?;
                    } else if v.mask&2!=0 && fmt==23 {
                        launch!(hip,v.iq,(($rows).div_ceil(8) as u32,mi.div_ceil(8),1),(128,1,1),0,stream;
                            $w,$w,$x,$y,($cols) as i32,($rows) as i32,$res,$op as i32,mi as i32)?;
                    } else if (v.mask&32!=0 || (v.mask&4!=0 && !matches!(fmt,12|13|23)))
                        && v.wide.get(fmt as usize).is_some_and(|f| !f.is_null()) {
                        let f=v.wide[fmt as usize];
                        launch!(hip,f,grid,(128,1,1),0,stream;
                            $w,fmt,$x,$y,($cols) as i32,($rows) as i32,$res,$op as i32,mi as i32)?;
                    } else {
                        project!($w,fmt,$x,$y,$cols,$rows,$res,$op);
                    }
                } else {
                    project!($w,fmt,$x,$y,$cols,$rows,$res,$op);
                }
            }};
        }
        macro_rules! project {
            ($w:expr,$fmt:expr,$x:expr,$y:expr,$cols:expr,$rows:expr,$res:expr,$op:expr) => {{
                if !crate::compat::QWEN35_DENSE_MATRIX_FAST_TYPES.contains(&($fmt as u32)) {
                    let ck = hip.compat_kernels()?;
                    launch!(hip, ck.proj_any, (($rows).div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                        $w, $fmt, $x, $y, ($cols) as i32, ($rows) as i32, $res, $op as i32)?;
                } else {
                let batch = k.dense_batch.get($fmt as usize).copied().flatten()
                    .filter(|&(_, tile)| m > 8 && mi >= tile && ($cols)%256 == 0);
                if let Some((func, tile)) = batch {
                    launch!(hip, func, (($rows).div_ceil(4) as u32, mi.div_ceil(tile), 1),
                        (128,1,1), 0, stream;
                        $w, $fmt, $x, $y, ($cols) as i32, ($rows) as i32, $res, $op as i32, mi as i32)?;
                } else {
                    let (func, lanes) = match (m, $fmt, ($cols)%256, k.dense_gemv, &k.dense_u32) {
                        (1, 14, 0, _, Some(u32k)) => (u32k.q6_gemv, 32),
                        (1, 8, _, _, Some(u32k)) if ($cols)%32 == 0 => (u32k.q8_gemv, 32),
                        (1, 12 | 13, 0, [_, Some(_)], Some(u32k)) => (u32k.k_gemv, 32),
                        (1, 20 | 23, 0, [Some(f), _], _) => (f,8),
                        (1, 12 | 13, 0, [_, Some(f)], _) => (f,32),
                        _ => (k.dense.unwrap()[1],8),
                    };
                    let (func, grid_y) = match (k.dense_tile, $fmt, ($cols)%256) {
                        (Some((tiles, max)), fmt @ (11..=13 | 20 | 21 | 23), 0) if m%2 == 0 => {
                            // K formats use four partial sums per token. Limit their register use.
                            let cap = if matches!(fmt, 12 | 13) { max.min(4) } else { max };
                            let tile: u32 = if cap >= 8 && m%8 == 0 { 8 }
                                       else if cap >= 4 && m%4 == 0 { 4 } else { 2 };
                            (tiles[tile.trailing_zeros() as usize - 1], mi/tile)
                        }
                        _ => (func, mi),
                    };
                    let (func, lanes, grid_y) = match (k.dense_ordered, $fmt, ($cols)%256) {
                        (Some((ordered, mask)), fmt @ (11 | 20 | 21 | 23), 0)
                            if mask & (1u32 << fmt) != 0 => {
                            let tile = (mi / grid_y).min(4);
                            let f = if m == 1 && tile == 1 && matches!(fmt, 11 | 20 | 23) {
                                k.dense_u32.as_ref().map_or(ordered[0], |u| u.ordered_1)
                            } else {
                                ordered[tile.trailing_zeros() as usize]
                            };
                            (f, 32, mi/tile)
                        }
                        _ => (func, lanes, grid_y),
                    };
                    // One wave still owns one row. Only group more independent rows.
                    let threads = if fast & 2 != 0 && lanes == 32 && matches!($fmt, 11 | 23)
                        && $rows >= 5120 { 256usize } else { 128 };
                    launch!(hip, func, (($rows).div_ceil(threads/lanes) as u32, grid_y, 1), (threads as u32,1,1), 0, stream;
                        $w, $fmt, $x, $y, ($cols) as i32, ($rows) as i32, $res, $op as i32)?;
                }
                }
            }};
        }
        if self.moe_compat || !matches!(self.token_embd_fmt, 8 | 11 | 12) {
            let ck = hip.compat_kernels()?;
            launch!(hip, ck.embed_any, ((d.n_embd / 32) as u32, mi, 1), (32, 1, 1), 0, stream;
                self.token_embd, self.token_embd_fmt, d_tokens, s.hidden.ptr(), ne, d.vocab as i32, 1i32)?;
        } else if self.token_embd_fmt == 8 {
            launch!(hip, k.embed_q8_0, ((d.n_embd / 32) as u32, mi, 1), (32, 1, 1), 0, stream;
                self.token_embd, d_tokens, s.hidden.ptr(), ne, d.vocab as i32)?;
        } else if let Some([embed,..]) = k.dense {
            launch!(hip, embed, (d.n_embd.div_ceil(256) as u32,mi,1), (256,1,1), 0, stream;
                self.token_embd,d_tokens,s.hidden.ptr(),ne,d.vocab as i32)?;
        } else {
            launch!(hip, k.embed_q8_0, ((d.n_embd / 32) as u32, mi, 1), (32, 1, 1), 0, stream;
                self.token_embd, d_tokens, s.hidden.ptr(), ne, d.vocab as i32)?;
        }
        if let Some((overrides, _)) = vision_override {
            if !overrides.is_empty() {
                hip.sync()?;
                for &(slot, emb) in overrides {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(emb.as_ptr().cast::<u8>(), emb.len() * 4)
                    };
                    hip.copy_h2d_sync(s.hidden.offset(slot * d.n_embd * 4), bytes)?;
                }
            }
        }
        // Tracing is only used for sequential diagnostic replay, never in a graph.
        let ops = trace.is_some() && std::env::var("QWEN35_TRACE_OPS").as_deref() == Ok("1");
        let packs = trace.is_some() && std::env::var("QWEN35_TRACE_PACKS").as_deref() == Ok("1");
        let probe = k.moe_probe.filter(|_| trace.is_some());
        let gdn_probe = k.gdn_probe.filter(|_| trace.is_some());
        let slots = d.top_k + 1;
        // The LM head is idle during MoE. Reuse its output for a single diagnostic row.
        if probe.is_some() && (m != 1 || slots * d.n_embd.max(2 * d.ffn) > s.logits.len() / 4) {
            return Err("invalid MoE probe dimensions".into());
        }
        let mut dump = |index: usize, stage: &str, buf: &DeviceBuffer, count: usize| -> Result<()> {
            use std::io::Write;
            if let Some((pos, file)) = trace.as_mut() {
                let name = format!("{stage}-{index}");
                if m != 1 || count > buf.len() / 4 { return Err("invalid diagnostic row".into()); }
                let mut bytes = vec![0; count * 4];
                hip.sync()?;
                hip.copy_d2h_sync(&mut bytes, buf.ptr())?;
                if stage == "ffn_moe_topk" {
                    for chunk in bytes.chunks_exact_mut(4) {
                        let id = i32::from_le_bytes(chunk[..].try_into()?);
                        chunk.copy_from_slice(&(id as f32).to_le_bytes());
                    }
                }
                for word in [*pos as u32, name.len() as u32, count as u32] {
                    file.write_all(&word.to_le_bytes())?;
                }
                file.write_all(name.as_bytes())?;
                file.write_all(&bytes)?;
            }
            Ok(())
        };
        mark!("embed");
        for (index, layer) in self.layers.iter().enumerate() {
            if let Some((df, _)) = draft { df.tap(hip,index,s.hidden.ptr(),mi)?; }
            launch!(hip, rms, (1, mi, 1), (256, 1, 1), 0, stream;
                s.hidden.ptr(), layer.attn_norm, s.xnorm.ptr(), s.xq8.ptr(), ne, eps)?;
            mark!("pre_norm");
            if packs {
                dump(index, "norm_in", &s.xnorm, d.n_embd)?;
                dump(index, "mixer_in_q8", &s.xq8, lds_embd as usize / 4)?;
            }
            packed_input.set(false);
            family.set(if matches!(&layer.mixer,Mixer::Delta{..}) {DELTA_GEMM} else {FULL_GEMM});
            match &layer.mixer {
                Mixer::Delta { qkv, gate, alpha, beta, dt_bias, ssm_a, conv_w, ssm_norm, ssm_out, slot } => {
                    if let Some(f) = layer.dense_formats {
                        let u32_fmt_ok = |fmt: i32| {
                            matches!(fmt, 8 | 14)
                                || (matches!(fmt, 12 | 13) && k.dense_gemv[1].is_some())
                                || (matches!(fmt, 11 | 20 | 23) && k.dense_ordered.is_some_and(|(_, mask)| mask & (1u32 << fmt) != 0))
                        };
                        if let Some(u32k) = k.dense_u32.as_ref().filter(|_| m == 1 && d.n_embd % 256 == 0 && u32_fmt_ok(f[0]) && u32_fmt_ok(f[1])) {
                            launch!(hip, u32k.multi2, ((d.conv_dim + d.val_dim).div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                                *qkv, f[0], d.conv_dim as i32, s.qkv.ptr(),
                                *gate, f[1], d.val_dim as i32, s.z.ptr(),
                                s.xq8.ptr(), ne)?;
                            mark!("delta_qkv");
                            mark!("delta_gate");
                        } else {
                            mix_project!(*qkv,f[0],s.xq8.ptr(),s.qkv.ptr(),d.n_embd,d.conv_dim,null,0);
                            mark!("delta_qkv");
                            mix_project!(*gate,f[1],s.xq8.ptr(),s.z.ptr(),d.n_embd,d.val_dim,null,0);
                            mark!("delta_gate");
                        }
                        if let Some(ctrl) = k.decode_controls.filter(|_| fast & 1 != 0 && f[2] == 8 && f[3] == 8) {
                            launch!(hip,ctrl,(d.h_v as u32,2,1),(256,1,1),0,stream;
                                *alpha,*beta,s.xq8.ptr(),*ssm_a,*dt_bias,s.g.ptr(),s.beta.ptr())?;
                        } else if let Some(u32k) = k.dense_u32.as_ref().filter(|_| m == 1 && d.n_embd % 32 == 0 && f[2] == 8 && f[3] == 8) {
                            launch!(hip, u32k.controls_wave, ((2 * d.h_v).div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                                *alpha, *beta, s.xq8.ptr(), *ssm_a, *dt_bias, s.g.ptr(), s.beta.ptr(), ne, d.h_v as i32)?;
                        } else {
                            mix_project!(*alpha,f[2],s.xq8.ptr(),s.g.ptr(),d.n_embd,d.h_v,null,0);
                            mix_project!(*beta,f[3],s.xq8.ptr(),s.beta.ptr(),d.n_embd,d.h_v,null,1);
                            launch!(hip,k.dense.unwrap()[2],(1,mi,1),(d.h_v as u32,1,1),0,stream;
                                s.g.ptr(),*ssm_a,*dt_bias,d.h_v as i32)?;
                        }
                    } else if self.moe_compat {
                        let mc = layer.moe_compat.as_ref().ok_or("missing moe_compat metadata")?;
                        let ck = hip.compat_kernels()?;
                        launch!(hip, ck.proj_any, (d.conv_dim.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *qkv, mc.mix_fmts[0], s.xq8.ptr(), s.qkv.ptr(), ne, d.conv_dim as i32, null, 0i32)?;
                        launch!(hip, ck.proj_any, (d.val_dim.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *gate, mc.mix_fmts[1], s.xq8.ptr(), s.z.ptr(), ne, d.val_dim as i32, null, 0i32)?;
                        launch!(hip, ck.proj_any, (d.h_v.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *alpha, mc.mix_fmts[2], s.xq8.ptr(), s.g.ptr(), ne, d.h_v as i32, null, 0i32)?;
                        launch!(hip, ck.proj_any, (d.h_v.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *beta, mc.mix_fmts[3], s.xq8.ptr(), s.beta.ptr(), ne, d.h_v as i32, null, 1i32)?;
                        launch!(hip, ck.ssm_decay, (1, mi, 1), (64, 1, 1), 0, stream;
                            s.g.ptr(), *ssm_a, *dt_bias, d.h_v as i32)?;
                    } else if let Some(g) = gemm.filter(|g| g.parts & DELTA_GEMM != 0 && d.n_embd % 256 == 0 && d.conv_dim % 128 == 0 && d.val_dim % 128 == 0) {
                        mark!("delta_norm");
                        g.project(hip, s, stream, m, *qkv, 8, s.xq8.ptr(), s.qkv.ptr(), d.n_embd, d.conv_dim, null, 0)?;
                        g.project(hip, s, stream, m, *gate, 8, s.xq8.ptr(), s.z.ptr(), d.n_embd, d.val_dim, null, 0)?;
                        mark!("delta_q8");
                        let control_wgs = if k.parallel_controls { 2 * d.h_v as u32 } else { 2 };
                        let controls = k.gdn_tile.map(|[_, c]| c).unwrap_or(k.deltanet_in_proj);
                        let lds = if k.gdn_tile.is_some() { 0 } else { lds_embd };
                        launch!(hip, controls, (control_wgs, mi, 1), (128, 1, 1), lds, stream;
                            *qkv, *gate, *alpha, *beta, *dt_bias, *ssm_a, s.xq8.ptr(), s.xnorm.ptr(),
                            s.qkv.ptr(), s.z.ptr(), s.g.ptr(), s.beta.ptr(),
                            ne, d.conv_dim as i32, d.val_dim as i32, d.h_v as i32)?;
                    } else if let Some(mf) = k.moe_fast.as_ref().filter(|_| m == 1) {
                        mark!("delta_norm");
                        let q8_wgs = (d.conv_dim + d.val_dim).div_ceil(4) as u32;
                        let ctrl_wgs = (2 * d.h_v).div_ceil(4) as u32;
                        launch!(hip, mf.deltanet_in_proj_w1, (q8_wgs + ctrl_wgs, 1, 1), (128, 1, 1), lds_embd, stream;
                            *qkv, *gate, *alpha, *beta, *dt_bias, *ssm_a, s.xq8.ptr(), s.xnorm.ptr(),
                            s.qkv.ptr(), s.z.ptr(), s.g.ptr(), s.beta.ptr(),
                            ne, d.conv_dim as i32, d.val_dim as i32, d.h_v as i32)?;
                    } else {
                        let q8_wgs = (d.conv_dim + d.val_dim).div_ceil(16) as u32;
                        let control_wgs = if k.parallel_controls { 2 * d.h_v as u32 } else { 2 };
                        mark!("delta_norm");
                        let (projection, groups, lds) = if let Some([tile, controls]) = k.gdn_tile.filter(|_| m > 1) {
                            launch!(hip, tile, ((d.conv_dim + d.val_dim).div_ceil(8) as u32, mi.div_ceil(4), 1),
                                (256, 1, 1), 4 * lds_embd, stream;
                                *qkv, *gate, s.xq8.ptr(), s.qkv.ptr(), s.z.ptr(),
                                ne, d.conv_dim as i32, d.val_dim as i32, mi as i32)?;
                            mark!("delta_q8");
                            (controls, control_wgs, 0)
                        } else {
                            (k.deltanet_in_proj, q8_wgs + control_wgs, lds_embd)
                        };
                        launch!(hip, projection, (groups, mi, 1), (128, 1, 1), lds, stream;
                            *qkv, *gate, *alpha, *beta, *dt_bias, *ssm_a, s.xq8.ptr(), s.xnorm.ptr(),
                            s.qkv.ptr(), s.z.ptr(), s.g.ptr(), s.beta.ptr(),
                            ne, d.conv_dim as i32, d.val_dim as i32, d.h_v as i32)?;
                    }
                    if packs {
                        dump(index, "pre_conv", &s.qkv, d.conv_dim)?;
                    }
                    mark!("delta_in");
                    let conv_state = st.conv.offset(slot * d.conv_dim * 3 * 4);
                    launch!(hip, k.gdn_conv_silu_l2, ((d.conv_dim / 128) as u32, 1, 1), (128, 1, 1), 0, stream;
                        s.qkv.ptr(), *conv_w, conv_state, s.qkv_conv.ptr(),
                        d.conv_dim as i32, (2 * d.key_dim) as i32, m as i32, eps)?;
                    if gemm.is_some() && !coarse { mark!("delta_conv"); }
                    let ssm_state = st.ssm.offset(slot * d.h_v * d.s * d.s * 4);
                    if let Some((record, journal)) = draft.filter(|(_, save)| *save)
                        .and_then(|(df, _)| df.record_slot(*slot, m)) {
                        launch!(hip, record, (d.h_v as u32, 8, 1), (128, 1, 1), 0, stream;
                            s.qkv.ptr(), journal, s.qkv_conv.ptr(), s.g.ptr(), s.beta.ptr(), ssm_state, s.raw.ptr(),
                            d.conv_dim as i32, d.h_k as i32, d.h_v as i32, m as i32)?;
                    } else {
                        launch!(hip, k.gdn_state_step, (d.h_v as u32, 8, 1), (128, 1, 1), 0, stream;
                            s.qkv_conv.ptr(), s.g.ptr(), s.beta.ptr(), ssm_state, s.raw.ptr(),
                            d.conv_dim as i32, d.h_k as i32, d.h_v as i32, m as i32)?;
                    }
                    if ops {
                        dump(index, "delta_qkv", &s.qkv_conv, d.conv_dim)?;
                        dump(index, "delta_g", &s.g, d.h_v)?;
                        dump(index, "delta_beta", &s.beta, d.h_v)?;
                        dump(index, "delta_raw", &s.raw, d.val_dim)?;
                    }
                    mark!("delta_state");
                    launch!(hip, k.gdn_norm_gate_pack, (d.h_v as u32, mi, 1), (128, 1, 1), 0, stream;
                        s.raw.ptr(), s.z.ptr(), *ssm_norm, s.mix_q8.ptr(), d.h_v as i32, eps)?;
                    if let Some(diag) = gdn_probe {
                        // Replay into idle head storage. Never replace the actual packed input.
                        let floats = 4 * d.val_dim;
                        let words = d.val_dim / 32 * Q8_BLOCK_BYTES / 4;
                        if m != 1 || floats + words > s.logits.len() / 4 {
                            return Err("invalid GDN probe dimensions".into());
                        }
                        launch!(hip, diag, (d.h_v as u32, 1, 1), (128, 1, 1), 0, stream;
                            s.raw.ptr(), s.z.ptr(), *ssm_norm, s.logits.offset(floats * 4),
                            d.h_v as i32, eps, s.logits.ptr())?;
                        dump(index, "gdn_raw", &s.raw, d.val_dim)?;
                        dump(index, "gdn_z", &s.z, d.val_dim)?;
                        dump(index, "gdn_probe", &s.logits, floats + words)?;
                        dump(index, "gdn_actual", &s.mix_q8, words)?;
                    }
                    if packs {
                        dump(index, "mixer_out_q8", &s.mix_q8, d.val_dim / 32 * 10)?;
                    }
                    if let Some(f) = layer.dense_formats {
                        mark!("delta_pack");
                        mix_project!(*ssm_out,f[4],s.mix_q8.ptr(),s.hidden_attn.ptr(),d.val_dim,d.n_embd,s.hidden.ptr(),0);
                    } else if self.moe_compat {
                        let mc = layer.moe_compat.as_ref().ok_or("missing moe_compat metadata")?;
                        let ck = hip.compat_kernels()?;
                        launch!(hip, ck.proj_any, (d.n_embd.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *ssm_out, mc.mix_fmts[4], s.mix_q8.ptr(), s.hidden_attn.ptr(), d.val_dim as i32, ne, s.hidden.ptr(), 0i32)?;
                    } else if let Some(g) = gemm.filter(|g| g.parts & DELTA_GEMM != 0 && d.val_dim % 256 == 0 && d.n_embd % 128 == 0) {
                        g.project(hip, s, stream, m, *ssm_out, 8, s.mix_q8.ptr(), s.hidden_attn.ptr(), d.val_dim, d.n_embd, s.hidden.ptr(), 0)?;
                    } else if let Some(mf) = k.moe_fast.as_ref().filter(|_| m == 1) {
                        launch!(hip, mf.q8_0_proj_w1, (d.n_embd.div_ceil(4) as u32, 1, 1), (128, 1, 1),
                            (d.val_dim / 32 * Q8_BLOCK_BYTES) as u32, stream;
                            *ssm_out, s.mix_q8.ptr(), s.hidden.ptr(), s.hidden_attn.ptr(), ne, d.val_dim as i32)?;
                    } else {
                    launch!(hip, k.q8_0_proj, ((d.n_embd / 16) as u32, mi, 1), (128, 1, 1),
                        (d.val_dim / 32 * Q8_BLOCK_BYTES) as u32, stream;
                        *ssm_out, s.mix_q8.ptr(), s.hidden.ptr(), s.hidden_attn.ptr(), ne, d.val_dim as i32)?;
                    }
                }
                Mixer::Attn { q, k: wk, v: wv, q_norm, k_norm, out, slot } => {
                    let qgd = d.n_head * d.head_dim * 2;
                    let kvd = d.n_head_kv * d.head_dim;
                    if let Some(f) = layer.dense_formats {
                        let u32_fmt_ok = |fmt: i32| {
                            matches!(fmt, 8 | 14)
                                || (matches!(fmt, 12 | 13) && k.dense_gemv[1].is_some())
                                || (matches!(fmt, 11 | 20 | 23) && k.dense_ordered.is_some_and(|(_, mask)| mask & (1u32 << fmt) != 0))
                        };
                        if let Some(u32k) = k.dense_u32.as_ref().filter(|_| m == 1 && d.n_embd % 256 == 0 && u32_fmt_ok(f[0]) && u32_fmt_ok(f[1]) && u32_fmt_ok(f[2])) {
                            launch!(hip, u32k.multi3, ((qgd + 2 * kvd).div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                                *q, f[0], qgd as i32, s.qg.ptr(),
                                *wk, f[1], kvd as i32, s.k.ptr(),
                                *wv, f[2], kvd as i32, s.v.ptr(),
                                s.xq8.ptr(), ne)?;
                            mark!("full_q");
                            mark!("full_k");
                            mark!("full_v");
                        } else {
                            mix_project!(*q,f[0],s.xq8.ptr(),s.qg.ptr(),d.n_embd,qgd,null,0);
                            mark!("full_q");
                            mix_project!(*wk,f[1],s.xq8.ptr(),s.k.ptr(),d.n_embd,kvd,null,0);
                            mark!("full_k");
                            mix_project!(*wv,f[2],s.xq8.ptr(),s.v.ptr(),d.n_embd,kvd,null,0);
                            mark!("full_v");
                        }
                    } else if self.moe_compat {
                        let mc = layer.moe_compat.as_ref().ok_or("missing moe_compat metadata")?;
                        let ck = hip.compat_kernels()?;
                        launch!(hip, ck.proj_any, (qgd.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *q, mc.mix_fmts[0], s.xq8.ptr(), s.qg.ptr(), ne, qgd as i32, null, 0i32)?;
                        launch!(hip, ck.proj_any, (kvd.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *wk, mc.mix_fmts[1], s.xq8.ptr(), s.k.ptr(), ne, kvd as i32, null, 0i32)?;
                        launch!(hip, ck.proj_any, (kvd.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *wv, mc.mix_fmts[2], s.xq8.ptr(), s.v.ptr(), ne, kvd as i32, null, 0i32)?;
                    } else if let Some(g) = gemm.filter(|g| g.parts & FULL_GEMM != 0 && d.n_embd % 256 == 0 && qgd % 128 == 0 && kvd % 128 == 0) {
                        g.project(hip, s, stream, m, *q, 8, s.xq8.ptr(), s.qg.ptr(), d.n_embd, qgd, null, 0)?;
                        g.project(hip, s, stream, m, *wk, 8, s.xq8.ptr(), s.k.ptr(), d.n_embd, kvd, null, 0)?;
                        g.project(hip, s, stream, m, *wv, 8, s.xq8.ptr(), s.v.ptr(), d.n_embd, kvd, null, 0)?;
                    } else if let Some(mf) = k.moe_fast.as_ref().filter(|_| m == 1) {
                        launch!(hip, mf.gqa_qkv_proj_w1, ((qgd + 2 * kvd).div_ceil(4) as u32, 1, 1), (128, 1, 1), lds_embd, stream;
                            *q, *wk, *wv, s.xq8.ptr(), s.qg.ptr(), s.k.ptr(), s.v.ptr(),
                            ne, qgd as i32, kvd as i32)?;
                    } else {
                        launch!(hip, k.gqa_qkv_proj, ((qgd + 2 * kvd).div_ceil(16) as u32, mi, 1), (128, 1, 1), lds_embd, stream;
                            *q, *wk, *wv, s.xq8.ptr(), s.qg.ptr(), s.k.ptr(), s.v.ptr(),
                            ne, qgd as i32, kvd as i32)?;
                    }
                    let kc = st.k_cache.offset(slot * st.kv_layer_bytes);
                    let vc = st.v_cache.offset(slot * st.kv_layer_bytes);
                    if let Some((_, d_pos3d)) = vision_override {
                        let mrope_fn = k.gqa_qknorm_mrope_kv.as_ref().ok_or("missing mrope kernel")?.0;
                        launch!(hip, mrope_fn, ((d.n_head + d.n_head_kv) as u32, mi, 1), (256, 1, 1), 0, stream;
                            s.qg.ptr(), s.k.ptr(), s.v.ptr(), *q_norm, *k_norm, d_pos3d,
                            s.q.ptr(), s.gate.ptr(), kc, vc,
                            d.n_head as i32, d.n_head_kv as i32, d.rope_dim as i32, d.freq_base, eps)?;
                    } else {
                        launch!(hip, k.gqa_qknorm_rope_kv, ((d.n_head + d.n_head_kv) as u32, mi, 1), (256, 1, 1), 0, stream;
                            s.qg.ptr(), s.k.ptr(), s.v.ptr(), *q_norm, *k_norm, d_pos,
                            s.q.ptr(), s.gate.ptr(), kc, vc,
                            d.n_head as i32, d.n_head_kv as i32, d.rope_dim as i32,
                            if k.gqa_order { d.freq_base.powf(-2.0 / d.rope_dim as f32) } else { d.freq_base }, eps)?;
                    }
                    let scale = 1.0f32 / (d.head_dim as f32).sqrt();
                    if ops {
                        dump(index, "packed_x", &s.xq8, lds_embd as usize / 4)?;
                        dump(index, "qg", &s.qg, qgd)?;
                        dump(index, "rot_q", &s.q, qgd / 2)?;
                        dump(index, "raw_k", &s.k, kvd)?;
                        dump(index, "raw_v", &s.v, kvd)?;
                    }
                    // Bound dynamic LDS for this diagnostic variant on gfx1100.
                    // Reuse the split accumulator as one score row per query head.
                    // Grid dimensions stay fixed during graph replay. The kernels
                    // read the live causal limit from d_pos.
                    mark!("qkv");
                    let parallel = if m == 1 { k.gqa_parallel } else { k.gqa_batch };
                    if let Some([scores, probs, values]) = parallel.filter(|_| {
                        self.context <= 4096 && m * d.n_head * self.context * 4 <= s.split_acc.len()
                            && self.context <= DECODE_SPLITS as usize * d.head_dim
                    }) {
                        let heads = d.n_head as u32;
                        let dim = d.head_dim as u32;
                        let cap = self.context as i32;
                        let partitions = self.context.min(64usize.div_ceil(m).max(4)) as u32;
                        let mode=gemm.filter(|_|dim==256).map_or(0,|g|g.attention);
                        let grouped=mixer.filter(|_| (mi%4==0 || mode!=0)
                            && matches!(dim,64|128|256));
                        if let Some(v)=grouped.filter(|v| v.mask&8!=0) {
                            if mode==2 {
                                launch!(hip,v.wave_scores,(partitions,heads,mi.div_ceil(4)),(128,1,1),0,stream;
                                    s.q.ptr(),kc,d_pos,s.split_acc.ptr(),d.n_head_kv as i32,cap,scale,mi as i32)?;
                            } else {
                                launch!(hip,v.scores,(partitions*4,heads,mi/4),(dim/2,1,1),0,stream;
                                    s.q.ptr(),kc,d_pos,s.split_acc.ptr(),d.n_head_kv as i32,dim as i32,
                                    cap,scale)?;
                                if mi%4!=0 {
                                    launch!(hip,v.tail_scores,(partitions*4,heads,1),(dim/2,1,1),0,stream;
                                        s.q.ptr(),kc,d_pos,s.split_acc.ptr(),d.n_head_kv as i32,dim as i32,cap,scale,mi as i32)?;
                                }
                            }
                        } else {
                            // The graph reads the live position. Exclude prefill tails and draft verification.
                            let scores = if self.decode_attn_v2 && m == 1 && d_tokens == s.ctrl.ptr() {
                                k.decode_scores.unwrap_or(scores)
                            } else { scores };
                            launch!(hip, scores, (partitions, heads, mi), (dim/2, 1, 1), 0, stream;
                                s.q.ptr(), kc, d_pos, s.split_acc.ptr(), d.n_head_kv as i32, dim as i32, cap, scale)?;
                        }
                        mark!("scores");
                        launch!(hip, probs, (heads, 1, mi), (dim, 1, 1), 0, stream;
                            s.split_acc.ptr(), d_pos, cap)?;
                            mark!("softmax");
                        if let Some(v)=grouped.filter(|v| v.mask&16!=0) {
                            launch!(hip,v.values,(dim/32,heads,mi/4),(256,1,1),0,stream;
                                s.split_acc.ptr(),s.gate.ptr(),vc,d_pos,s.mix_q8.ptr(),
                                d.n_head_kv as i32,dim as i32,cap)?;
                            if mi%4!=0 {
                                launch!(hip,v.tail_values,(dim/32,heads,1),(256,1,1),0,stream;
                                    s.split_acc.ptr(),s.gate.ptr(),vc,d_pos,s.mix_q8.ptr(),d.n_head_kv as i32,dim as i32,cap,mi as i32)?;
                            }
                        } else {
                            launch!(hip, values, (dim/32, heads, mi), (256, 1, 1), 0, stream;
                                s.split_acc.ptr(), s.gate.ptr(), vc, d_pos, s.mix_q8.ptr(),
                                d.n_head_kv as i32, dim as i32, cap)?;
                        }
                    } else if let Some(half_v) = k.gqa_half_v.filter(|_| self.context <= 4096) {
                        launch!(hip, half_v, (d.n_head as u32, mi, 1), (d.head_dim as u32, 1, 1),
                            ((self.context + d.head_dim) * 4) as u32, stream;
                            s.q.ptr(), s.gate.ptr(), kc, vc, d_pos, s.mix_q8.ptr(),
                            d.n_head as i32, d.n_head_kv as i32, scale)?;
                    } else if m == 1 || s.split_batch {
                        launch!(hip, k.gqa_decode_split, (d.n_head as u32, DECODE_SPLITS, mi), (128, 1, 1), 0, stream;
                            s.q.ptr(), kc, vc, d_pos, s.split_meta.ptr(), s.split_acc.ptr(),
                            d.n_head as i32, d.n_head_kv as i32, scale)?;
                        launch!(hip, k.gqa_decode_combine_gate_pack, (d.n_head as u32, 1, mi), (256, 1, 1), 0, stream;
                            s.split_meta.ptr(), s.split_acc.ptr(), s.gate.ptr(), s.mix_q8.ptr(), DECODE_SPLITS as i32)?;
                    } else {
                        launch!(hip, k.gqa_prefill_attn_gate_pack, (d.n_head as u32, mi, 1), (128, 1, 1), 0, stream;
                            s.q.ptr(), s.gate.ptr(), kc, vc, d_pos, s.mix_q8.ptr(),
                            d.n_head as i32, d.n_head_kv as i32, scale)?;
                    }
                    mark!("attention");
                    let in_dim = d.n_head * d.head_dim;
                    if packs {
                        dump(index, "mixer_out_q8", &s.mix_q8, in_dim / 32 * 10)?;
                    }
                    if ops && (k.gqa_half_v.is_none() || self.context > 4096) {
                        dump(index, "split_meta", &s.split_meta, d.n_head * DECODE_SPLITS as usize * 2)?;
                        dump(index, "split_acc", &s.split_acc, in_dim * DECODE_SPLITS as usize)?;
                    }
                    if let Some(f) = layer.dense_formats {
                        mix_project!(*out,f[4],s.mix_q8.ptr(),s.hidden_attn.ptr(),in_dim,d.n_embd,s.hidden.ptr(),0);
                    } else if self.moe_compat {
                        let mc = layer.moe_compat.as_ref().ok_or("missing moe_compat metadata")?;
                        let ck = hip.compat_kernels()?;
                        launch!(hip, ck.proj_any, (d.n_embd.div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                            *out, mc.mix_fmts[4], s.mix_q8.ptr(), s.hidden_attn.ptr(), in_dim as i32, ne, s.hidden.ptr(), 0i32)?;
                    } else if let Some(g) = gemm.filter(|g| g.parts & FULL_GEMM != 0 && in_dim % 256 == 0 && d.n_embd % 128 == 0) {
                        g.project(hip, s, stream, m, *out, 8, s.mix_q8.ptr(), s.hidden_attn.ptr(), in_dim, d.n_embd, s.hidden.ptr(), 0)?;
                    } else if let Some(mf) = k.moe_fast.as_ref().filter(|_| m == 1) {
                        launch!(hip, mf.q8_0_proj_w1, (d.n_embd.div_ceil(4) as u32, 1, 1), (128, 1, 1),
                            (in_dim / 32 * Q8_BLOCK_BYTES) as u32, stream;
                            *out, s.mix_q8.ptr(), s.hidden.ptr(), s.hidden_attn.ptr(), ne, in_dim as i32)?;
                    } else {
                    launch!(hip, k.q8_0_proj, ((d.n_embd / 16) as u32, mi, 1), (128, 1, 1),
                        (in_dim / 32 * Q8_BLOCK_BYTES) as u32, stream;
                        *out, s.mix_q8.ptr(), s.hidden.ptr(), s.hidden_attn.ptr(), ne, in_dim as i32)?;
                    }
                }
            }
            // FFN: post-attention norm, router, routed + shared experts, residual.
            mark!("out_proj");
            dump(index, "attn_residual", &s.hidden_attn, d.n_embd)?;
            launch!(hip, rms, (1, mi, 1), (256, 1, 1), 0, stream;
                s.hidden_attn.ptr(), layer.post_norm, s.xnorm.ptr(), s.xq8.ptr(), ne, eps)?;
            if let Some([_,_,_,pack]) = k.dense {
                let tmp = s.split_acc.ptr();
                mark!("ffn_norm");
                let pair=k.ffn_pair.filter(|_| m>8 && d.n_embd%256==0 && d.ffn%256==0);
                // QKV is dead after the attention residual. Reuse it for two bytes per element.
                let shared=k.shared_k.as_ref().filter(|v| m>8 && mi>=v.tile && d.n_embd%256==0
                    && d.ffn%256==0 && s.qkv.len()>=m*d.ffn.max(d.n_embd)*2);
                let g=matches!(layer.gate_fmt,12|13);
                let u=matches!(layer.up_fmt,12|13);
                let inputs=shared.filter(|v| (v.mask&1!=0 && g && u) || (v.mask&2!=0 && (g || u)));
                let gate=wmma(layer.gate_fmt,d.n_embd,d.ffn,false);
                let up=wmma(layer.up_fmt,d.n_embd,d.ffn,false);
                let mut ffn_already_packed = false;
                if let Some(v)=gemm.filter(|v| v.parts&FFN_GEMM!=0 && v.supports(layer.gate_fmt) && v.supports(layer.up_fmt)) {
                    v.project(hip,s,stream,m,layer.gate_exps,layer.gate_fmt,s.xq8.ptr(),tmp,d.n_embd,d.ffn,null,0)?;
                    mark!("ffn_gate");
                    v.project(hip,s,stream,m,layer.up_exps,layer.up_fmt,s.xq8.ptr(),tmp,d.n_embd,d.ffn,null,2)?;
                    mark!("ffn_up");
                } else if let Some((a,b))=gate.zip(up) {
                    wmma_project!(a,layer.gate_exps,s.xq8.ptr(),tmp,d.n_embd,d.ffn,null,0);
                    mark!("ffn_gate");
                    wmma_project!(b,layer.up_exps,s.xq8.ptr(),tmp,d.n_embd,d.ffn,null,2);
                    mark!("ffn_up");
                } else {
                    if let Some(v)=inputs {
                        launch!(hip,v.pack,((d.n_embd/8).div_ceil(256) as u32,mi,1),(256,1,1),0,stream;
                            s.xq8.ptr(),s.qkv.ptr(),ne)?;
                    }
                    if let Some(v)=inputs.filter(|v| v.mask&1!=0 && g && u) {
                        let f=v.funcs[layer.gate_fmt as usize-12][layer.up_fmt as usize-11];
                        launch!(hip,f,(d.ffn.div_ceil(4) as u32,mi.div_ceil(v.tile),1),(128,1,1),0,stream;
                            layer.gate_exps,layer.up_exps,s.qkv.ptr(),tmp,ne,d.ffn as i32,null,0i32,mi as i32)?;
                        mark!("ffn_fused");
                    } else if let Some((f,t,_))=pair.filter(|(_,_,mask)| mask&1!=0
                        && layer.gate_fmt==23 && layer.up_fmt==23) {
                        launch!(hip,f[1],(d.ffn.div_ceil(4) as u32,mi.div_ceil(t),1),(128,1,1),0,stream;
                            layer.gate_exps,layer.up_exps,s.xq8.ptr(),tmp,ne,d.ffn as i32,null,0i32,mi as i32)?;
                        mark!("ffn_fused");
                    } else if let Some(u32k) = k.dense_u32.as_ref().filter(|_| m == 1 && d.n_embd % 256 == 0
                        && k.dense_gemv[1].is_some()
                        && matches!(layer.gate_fmt, 12 | 13) && matches!(layer.up_fmt, 12 | 13)) {
                        if d.ffn % 32 == 0 && (d.ffn / 32) % 96 == 0 {
                            launch!(hip, u32k.k_ffn_gu_pack, ((d.ffn / 32) as u32, 1, 1), (256, 1, 1), 0, stream;
                                layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt,
                                s.xq8.ptr(), s.inter_q8.ptr(), ne, d.ffn as i32)?;
                            ffn_already_packed = true;
                        } else {
                            launch!(hip, u32k.k_ffn_gu, (d.ffn.div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                                layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt,
                                s.xq8.ptr(), tmp, ne, d.ffn as i32)?;
                        }
                        mark!("ffn_fused");
                    } else if let Some(u32k) = k.dense_u32.as_ref().filter(|_| m == 1 && d.n_embd % 256 == 0
                        && k.dense_ordered.is_some_and(|(_, mask)|
                            (mask & (1u32 << layer.gate_fmt) != 0) && (mask & (1u32 << layer.up_fmt) != 0))
                        && matches!(layer.gate_fmt, 11 | 20 | 23) && matches!(layer.up_fmt, 11 | 20 | 23)) {
                        if d.ffn % 32 == 0 && (d.ffn / 32) % 96 == 0 {
                            launch!(hip, u32k.ordered_ffn_gu_pack, ((d.ffn / 32) as u32, 1, 1), (256, 1, 1), 0, stream;
                                layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt,
                                s.xq8.ptr(), s.inter_q8.ptr(), ne, d.ffn as i32)?;
                            ffn_already_packed = true;
                        } else {
                            launch!(hip, u32k.ordered_ffn_gu, (d.ffn.div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                                layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt,
                                s.xq8.ptr(), tmp, ne, d.ffn as i32)?;
                        }
                        mark!("ffn_fused");
                    } else {
                        for (w,fmt,op,label) in [(layer.gate_exps,layer.gate_fmt,0i32,"ffn_gate"),
                                                  (layer.up_exps,layer.up_fmt,2i32,"ffn_up")] {
                            if let Some(v)=inputs.filter(|v| v.mask&2!=0 && matches!(fmt,12|13)) {
                                let f=v.funcs[fmt as usize-12][0];
                                launch!(hip,f,(d.ffn.div_ceil(4) as u32,mi.div_ceil(v.tile),1),(128,1,1),0,stream;
                                    w,w,s.qkv.ptr(),tmp,ne,d.ffn as i32,null,op,mi as i32)?;
                            } else if let Some((f,t,_))=pair.filter(|(_,_,mask)| mask&4!=0 && fmt==23) {
                                launch!(hip,f[0],(d.ffn.div_ceil(8) as u32,mi.div_ceil(t),1),(128,1,1),0,stream;
                                    w,w,s.xq8.ptr(),tmp,ne,d.ffn as i32,null,op,mi as i32)?;
                            } else {
                                project!(w,fmt,s.xq8.ptr(),tmp,d.n_embd,d.ffn,null,op);
                            }
                            mark!(label);
                        }
                    }
                }
                if !ffn_already_packed {
                    launch!(hip,pack,(d.ffn.div_ceil(1024) as u32,mi,1),(256,1,1),0,stream;
                        tmp,s.inter_q8.ptr(),d.ffn as i32)?;
                }
                mark!("ffn_pack");
                if let Some(v)=gemm.filter(|v| v.parts&FFN_GEMM!=0 && v.supports(layer.down_fmt)) {
                    v.project(hip,s,stream,m,layer.down_exps,layer.down_fmt,s.inter_q8.ptr(),s.hidden.ptr(),d.ffn,d.n_embd,s.hidden_attn.ptr(),0)?;
                } else if let Some(f)=wmma(layer.down_fmt,d.ffn,d.n_embd,false) {
                    wmma_project!(f,layer.down_exps,s.inter_q8.ptr(),s.hidden.ptr(),d.ffn,d.n_embd,s.hidden_attn.ptr(),0);
                } else if let Some(v)=shared.filter(|v| v.mask&4!=0 && matches!(layer.down_fmt,12|13)) {
                    launch!(hip,v.pack,((d.ffn/8).div_ceil(256) as u32,mi,1),(256,1,1),0,stream;
                        s.inter_q8.ptr(),s.qkv.ptr(),d.ffn as i32)?;
                    let f=v.funcs[layer.down_fmt as usize-12][0];
                    launch!(hip,f,(d.n_embd.div_ceil(4) as u32,mi.div_ceil(v.tile),1),(128,1,1),0,stream;
                        layer.down_exps,layer.down_exps,s.qkv.ptr(),s.hidden.ptr(),
                        d.ffn as i32,ne,s.hidden_attn.ptr(),0i32,mi as i32)?;
                } else if let Some((f,t,_))=pair.filter(|(_,_,mask)| mask&2!=0 && layer.down_fmt==23) {
                    launch!(hip,f[0],(d.n_embd.div_ceil(8) as u32,mi.div_ceil(t),1),(128,1,1),0,stream;
                        layer.down_exps,layer.down_exps,s.inter_q8.ptr(),s.hidden.ptr(),
                        d.ffn as i32,ne,s.hidden_attn.ptr(),0i32,mi as i32)?;
                } else {
                    project!(layer.down_exps,layer.down_fmt,s.inter_q8.ptr(),s.hidden.ptr(),d.ffn,d.n_embd,s.hidden_attn.ptr(),0);
                }
                mark!("ffn_down");
                dump(index,"l_out",&s.hidden,d.n_embd)?;
                continue;
            }
            if let Some(mf) = k.moe_fast.as_ref().filter(|_| m == 1 && !self.moe_compat) {
                launch!(hip, mf.moe_router_scores_w1, ((d.n_expert + 1) as u32, 1, 1), (32, 1, 1), 0, stream;
                    layer.router, layer.sh_gate_inp, s.xnorm.ptr(), s.scores_moe.ptr(), ne, d.n_expert as i32)?;
                launch!(hip, mf.moe_top8_select_w1, (1, 1, 1), (256, 1, 1), 0, stream;
                    s.scores_moe.ptr(), s.top_ids.ptr(), s.top_w.ptr(), 1.0f32)?;
            } else {
                launch!(hip, k.moe_router_scores, ((d.n_expert + 1).div_ceil(4) as u32, mi, 1), (128, 1, 1), 0, stream;
                    layer.router, layer.sh_gate_inp, s.xnorm.ptr(), s.scores_moe.ptr(), ne, d.n_expert as i32)?;
                launch!(hip, k.moe_top8_select, (mi, 1, 1), (256, 1, 1), 0, stream;
                    s.scores_moe.ptr(), s.top_ids.ptr(), s.top_w.ptr(), 1.0f32)?;
            }
            dump(index, "moe_input", &s.xnorm, d.n_embd)?;
            if packs {
                dump(index, "moe_in_q8", &s.xq8, lds_embd as usize / 4)?;
            }
            dump(index, "ffn_moe_logits", &s.scores_moe, d.n_expert)?;
            dump(index, "ffn_moe_topk", &s.top_ids, d.top_k)?;
            mark!("router");
            if self.moe_compat {
                let mc = layer.moe_compat.as_ref().ok_or("missing moe_compat metadata")?;
                let cbuf = self.moe_compat_buf.as_ref().ok_or("missing moe_compat_buf")?;
                let ck = hip.compat_kernels()?;
                let gate_bytes = slots * d.ffn * 4;
                let up_off = gate_bytes;
                let down_off = 2 * gate_bytes;
                let gate_ptr = cbuf.ptr();
                let up_ptr = cbuf.offset(up_off);
                let down_ptr = cbuf.offset(down_off);
                let sh_ff_off = d.top_k * d.ffn * 4;
                let sh_d_off = d.top_k * d.n_embd * 4;
                // Routed Gate / Up (slots 0..top_k)
                launch!(hip, ck.moe_any, (d.ffn.div_ceil(4) as u32, 1, d.top_k as u32), (128, 1, 1), 0, stream;
                    layer.gate_exps, layer.gate_fmt, s.xq8.ptr(), gate_ptr, ne, d.ffn as i32, s.top_ids.ptr(), 0i32, mc.gate_stride)?;
                launch!(hip, ck.moe_any, (d.ffn.div_ceil(4) as u32, 1, d.top_k as u32), (128, 1, 1), 0, stream;
                    layer.up_exps, layer.up_fmt, s.xq8.ptr(), up_ptr, ne, d.ffn as i32, s.top_ids.ptr(), 0i32, mc.up_stride)?;
                // Shared Gate / Up (slot top_k)
                launch!(hip, ck.proj_any, (d.ffn.div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                    layer.gate_sh, mc.sh_fmts[0], s.xq8.ptr(), cbuf.offset(sh_ff_off), ne, d.ffn as i32, null, 0i32)?;
                launch!(hip, ck.proj_any, (d.ffn.div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                    layer.up_sh, mc.sh_fmts[1], s.xq8.ptr(), cbuf.offset(up_off + sh_ff_off), ne, d.ffn as i32, null, 0i32)?;
                // SwiGLU + CompatQ8Act pack for all top_k + 1 slots -> s.inter_q8
                launch!(hip, ck.moe_swiglu_pack, ((d.ffn / 32).div_ceil(8) as u32, slots as u32, 1), (256, 1, 1), 0, stream;
                    gate_ptr, up_ptr, s.inter_q8.ptr(), d.ffn as i32)?;
                mark!("gate_up");
                // Routed Down (slots 0..top_k) + Shared Down (slot top_k)
                launch!(hip, ck.moe_any, (d.n_embd.div_ceil(4) as u32, 1, d.top_k as u32), (128, 1, 1), 0, stream;
                    layer.down_exps, layer.down_fmt, s.inter_q8.ptr(), down_ptr, d.ffn as i32, ne, s.top_ids.ptr(), 1i32, mc.down_stride)?;
                let sh_inter = s.inter_q8.offset(d.top_k * (d.ffn / 32) * Q8_BLOCK_BYTES);
                launch!(hip, ck.proj_any, (d.n_embd.div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream;
                    layer.down_sh, mc.sh_fmts[2], sh_inter, cbuf.offset(down_off + sh_d_off), d.ffn as i32, ne, null, 0i32)?;
                // Weighted merge + residual add -> s.hidden
                launch!(hip, ck.moe_merge_add, (d.n_embd.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream;
                    s.hidden.ptr(), s.hidden_attn.ptr(), down_ptr, s.top_w.ptr(), ne, slots as i32)?;
            } else if let Some([gate, down]) = probe {
                dump(index, "gate_input", &s.xq8, d.n_embd / 32 * 10)?;
                launch!(hip, gate, ((d.ffn / 32) as u32, (d.top_k + 1) as u32, mi), (256, 1, 1), lds_embd, stream;
                    layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt, layer.gate_sh, layer.up_sh,
                    s.xq8.ptr(), s.top_ids.ptr(), s.inter_q8.ptr(), ne, d.ffn as i32, s.logits.ptr())?;
                dump(index, "gate_up", &s.logits, slots * d.ffn * 2)?;
                dump(index, "down_input", &s.inter_q8, slots * d.ffn / 32 * 10)?;
                launch!(hip, down, ((d.n_embd / 16) as u32, mi, 1), (128, 1, 1),
                    ((d.top_k + 1) * d.ffn / 32 * Q8_BLOCK_BYTES) as u32, stream;
                    layer.down_exps, layer.down_fmt, layer.down_sh, s.inter_q8.ptr(), s.top_ids.ptr(), s.top_w.ptr(),
                    s.hidden_attn.ptr(), s.hidden.ptr(), ne, d.ffn as i32, s.logits.ptr())?;
                dump(index, "down", &s.logits, slots * d.n_embd)?;
                dump(index, "weights", &s.top_w, slots)?;
            } else {
                let paired = k.gate_pair.filter(|_| {
                    m > 1 && matches!(layer.gate_fmt, 12 | 13) && matches!(layer.up_fmt, 12 | 13)
                        && m * d.top_k * 4 <= s.split_acc.len()
                });
                if let Some([pair, gate]) = paired {
                    // Attention scratch is dead until the next layer.
                    launch!(hip, pair, (d.n_expert as u32, 1, 1), (32, 1, 1), 0, stream;
                        s.top_ids.ptr(), s.split_acc.ptr(), (m * d.top_k) as i32)?;
                    launch!(hip, gate, ((d.ffn / 32) as u32, (d.top_k + 1) as u32, mi), (256, 1, 1), 2 * lds_embd, stream;
                        layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt, layer.gate_sh, layer.up_sh,
                        s.xq8.ptr(), s.top_ids.ptr(), s.inter_q8.ptr(), ne, d.ffn as i32, s.split_acc.ptr(), d.top_k as i32)?;
                } else if let Some(mf) = k.moe_fast.as_ref().filter(|_| m == 1) {
                    launch!(hip, mf.moe_gate_up_silu_pack_w1, ((d.ffn / 32) as u32, (d.top_k + 1) as u32, 1), (256, 1, 1), lds_embd, stream;
                        layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt, layer.gate_sh, layer.up_sh,
                        s.xq8.ptr(), s.top_ids.ptr(), s.inter_q8.ptr(), ne, d.ffn as i32)?;
                } else {
                    launch!(hip, k.moe_gate_up_silu_pack, ((d.ffn / 32) as u32, (d.top_k + 1) as u32, mi), (256, 1, 1), lds_embd, stream;
                        layer.gate_exps, layer.gate_fmt, layer.up_exps, layer.up_fmt, layer.gate_sh, layer.up_sh,
                        s.xq8.ptr(), s.top_ids.ptr(), s.inter_q8.ptr(), ne, d.ffn as i32)?;
                }
                mark!("gate_up");
                let offset = m * d.top_k * 4;
                if let Some([project, fold]) = k.down_pair.filter(|_| {
                    paired.is_some() && matches!(layer.down_fmt, 12..=14)
                        && offset * (1 + d.n_embd) <= s.split_acc.len()
                }) {
                    // Preserve the pair map in the first m*top_k words.
                    let tmp = s.split_acc.offset(offset);
                    let blocks = d.n_embd.div_ceil(32) as u32;
                    launch!(hip, project, (blocks, (m*d.top_k) as u32, 1), (256, 1, 1),
                        (2 * d.ffn / 32 * Q8_BLOCK_BYTES) as u32, stream;
                        layer.down_exps, layer.down_fmt, s.inter_q8.ptr(), s.top_ids.ptr(),
                        s.split_acc.ptr(), tmp, ne, d.ffn as i32, d.top_k as i32)?;
                    launch!(hip, fold, (blocks, mi, 1), (256, 1, 1), 0, stream;
                        layer.down_sh, s.inter_q8.ptr(), tmp, s.top_w.ptr(),
                        s.hidden_attn.ptr(), s.hidden.ptr(), ne, d.ffn as i32, d.top_k as i32)?;
                } else if let Some(mf) = k.moe_fast.as_ref().filter(|_| m == 1) {
                    launch!(hip, mf.moe_down_accum_add_w1, (d.n_embd.div_ceil(8) as u32, 1, 1), (64, 1, 1),
                        ((d.top_k + 1) * d.ffn / 32 * Q8_BLOCK_BYTES) as u32, stream;
                        layer.down_exps, layer.down_fmt, layer.down_sh, s.inter_q8.ptr(), s.top_ids.ptr(), s.top_w.ptr(),
                        s.hidden_attn.ptr(), s.hidden.ptr(), ne, d.ffn as i32)?;
                } else {
                    launch!(hip, k.moe_down_accum_add, ((d.n_embd / 16) as u32, mi, 1), (128, 1, 1),
                        ((d.top_k + 1) * d.ffn / 32 * Q8_BLOCK_BYTES) as u32, stream;
                        layer.down_exps, layer.down_fmt, layer.down_sh, s.inter_q8.ptr(), s.top_ids.ptr(), s.top_w.ptr(),
                        s.hidden_attn.ptr(), s.hidden.ptr(), ne, d.ffn as i32)?;
                }
            }
            if packs {
                dump(index, "moe_down_q8", &s.inter_q8, slots * d.ffn / 32 * 10)?;
            }
            mark!("down");
            dump(index, "l_out", &s.hidden, d.n_embd)?;
        }

        if let Some(sample) = head {
            let last = s.hidden.offset((m - 1) * d.n_embd * 4);
            launch!(hip, rms, (1, 1, 1), (256, 1, 1), 0, stream;
                last, self.output_norm, std::ptr::null_mut::<c_void>(), s.final_q8.ptr(), ne, eps)?;
            if probe.is_some() {
                dump(d.n_layer, "head_input", &s.final_q8, d.n_embd / 32 * 10)?;
            }
            let groups = d.vocab.div_ceil(16) as u32;
            mark!("head_norm");
            if self.moe_compat || !matches!(self.output_fmt, 8 | 12 | 13 | 14) {
                let ck = hip.compat_kernels()?;
                launch!(hip, ck.vocab_any, (groups, 1, 1), (128, 1, 1), 0, stream;
                    self.output, self.output_fmt, s.final_q8.ptr(), s.logits.ptr(), s.groups.ptr(),
                    d.vocab as i32, ne)?;
            } else if let Some(mf) = k.moe_fast.as_ref() {
                launch!(hip, mf.vocab_proj_w1, (groups, 1, 1), (128, 1, 1), lds_embd, stream;
                    self.output, self.output_fmt, s.final_q8.ptr(), s.logits.ptr(), s.groups.ptr(),
                    d.vocab as i32, ne)?;
            } else if let Some(u32k) = k.dense_u32.as_ref().filter(|_| self.output_fmt == 14 && d.n_embd % 256 == 0) {
                launch!(hip, u32k.vocab_q6, (groups, 1, 1), (128, 1, 1), lds_embd, stream;
                    self.output, self.output_fmt, s.final_q8.ptr(), s.logits.ptr(), s.groups.ptr(),
                    d.vocab as i32, ne)?;
            } else {
                launch!(hip, k.vocab_proj, (groups, 1, 1), (128, 1, 1), lds_embd.max(128), stream;
                    self.output, self.output_fmt, s.final_q8.ptr(), s.logits.ptr(), s.groups.ptr(),
                    d.vocab as i32, ne)?;
            }
            mark!("vocab");
            if sample && self.ctrl_host.get().sample.top_p==1. {
                self.full_sample(stream)?;
            } else if sample {
                let params = s.ctrl.offset(8);
                launch!(hip, k.gpu_sample_pass1, (SAMPLE_BLOCKS as u32, 1, 1), (256, 1, 1), 0, stream;
                    s.groups.ptr(), groups as i32, s.logits.ptr(), d.vocab as i32, params,
                    s.block_mass.ptr(), s.sample_top.ptr(), s.sample_max.ptr())?;
                launch!(hip, k.gpu_sample_pass2, (1, 1, 1), (256, 1, 1), 0, stream;
                    s.block_mass.ptr(), s.sample_top.ptr(), s.sample_max.ptr(), params, s.out_id.ptr())?;
            } else {
                launch!(hip, k.vocab_argmax, (1, 1, 1), (256, 1, 1), 0, stream;
                    s.groups.ptr(), groups as i32, s.out_id.ptr())?;
            }
        }
        if let Some(mut events) = profile {
            events.mark("head")?;
            events.report(m)?;
        }
        Ok(())
    }

    /// Prefill `tokens` starting at position `start` (state must hold exactly `start` tokens).
    /// When `want_logits`, runs the LM head on the final token and leaves logits on device.
    fn prefill(&self, st: &Qwen35State, tokens: &[usize], start: usize, head: Option<bool>) -> Result<()> {
        self.prefill_checked(st,tokens,start,head,&||false)
    }

    fn prefill_checked(&self, st:&Qwen35State,tokens:&[usize],start:usize,head:Option<bool>,cancelled:&impl Fn()->bool)->Result<()> {
        let mut pos = start;
        let n = tokens.len();
        let mut i = 0;
        while i < n {
            if cancelled(){return Ok(())}
            let m = chunk_len(n-i,self.prefill_width);
            let ids: Vec<i32> = tokens[i..i + m].iter().map(|&t| t as i32).collect();
            let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.hip.sync()?;
            self.hip.copy_h2d_sync(self.scratch.tokens.ptr(), &bytes)?;
            let mut ctrl = self.ctrl_host.get();
            ctrl.pos = pos as i32;
            let ctrl_bytes: [u8; 32] = unsafe { std::mem::transmute(ctrl) };
            self.hip.copy_h2d_sync(self.scratch.ctrl.ptr(), &ctrl_bytes)?;
            let last_chunk = i + m == n;
            self.record_forward(
                st,
                self.hip.stream,
                m,
                self.scratch.tokens.ptr(),
                self.scratch.ctrl.offset(4),
                if last_chunk { head } else { None },
                None, self.draft.as_ref().map(|df|(df,false)),
                None,
            )?;
            if let Some(df)=&self.draft { df.inject(&self.hip,pos,m)?; }
            pos += m;
            i += m;
        }
        Ok(())
    }

    fn read_out_id(&mut self) -> Result<i32> {
        self.hip.copy_d2h_async(self.out_host.ptr(), self.scratch.out_id.ptr(), 4)?;
        self.hip.sync()?;
        Ok(self.out_host.get())
    }

    fn read_logits(&self) -> Result<Vec<f32>> {
        self.hip.sync()?;
        let mut bytes = vec![0u8; self.d.vocab * 4];
        self.hip.copy_d2h_sync(&mut bytes, self.scratch.logits.ptr())?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn full_sample(&self,stream:*mut c_void)->Result<()> {
        let (hip,s,k)=(&self.hip,&self.scratch,&self.hip.kernels);
        let params=s.ctrl.offset(8);
        launch!(hip,k.full1,(128,1,1),(256,1,1),0,stream;
            s.logits.ptr(),self.d.vocab as i32,params,s.block_mass.ptr(),s.sample_top.ptr())?;
        launch!(hip,k.full2,(1,1,1),(256,1,1),0,stream;
            s.logits.ptr(),self.d.vocab as i32,params,s.block_mass.ptr(),s.sample_top.ptr(),s.out_id.ptr())
    }

    pub(crate) fn check_sampling(&mut self)->Result<()> {
        crate::inkling::Sampler::check_full(self.d.vocab,|bytes,params|{
            self.hip.copy_h2d_sync(self.scratch.logits.ptr(),bytes)?;
            let ctrl:[u8;24]=unsafe{std::mem::transmute(params)};
            self.hip.copy_h2d_sync(self.scratch.ctrl.offset(8),&ctrl)?;
            self.full_sample(self.hip.stream)?;
            self.read_out_id()
        })
    }

    fn ensure_graph(&mut self, sample: bool) -> Result<()> {
        let full=sample && self.ctrl_host.get().sample.top_p==1.;
        let have = if full {self.graph_full.is_some()} else if sample { self.graph_sample.is_some() } else { self.graph_greedy.is_some() };
        if have {
            return Ok(());
        }
        let st = self.active.take().ok_or("no active state")?;
        let t0 = Instant::now();
        let api = std::rc::Rc::clone(&self.hip.api);
        let stream = self.hip.stream;
        let tokens = self.scratch.ctrl.ptr();
        let pos = self.scratch.ctrl.offset(4);
        let res = CapturedGraph::capture(&api, stream, |s| {
            self.record_forward(&st, s, 1, tokens, pos, Some(sample), None, self.draft.as_ref().map(|df|(df,false)), None)
        });
        self.active = Some(st);
        let g = res?;
        eprintln!("QWEN35 decode graph captured sample={sample} ms={:.2}", t0.elapsed().as_secs_f64() * 1000.0);
        if full { self.graph_full=Some(g); } else if sample {
            self.graph_sample = Some(g);
        } else {
            self.graph_greedy = Some(g);
        }
        Ok(())
    }

    /// Feed `token` at position `pos` and return the next token (greedy or GPU Top-P).
    fn decode_step(&mut self, token: usize, pos: usize, sampler: &mut crate::inkling::Sampler) -> Result<usize> {
        let greedy = sampler.greedy();
        let sample = if greedy {
            crate::hip::GpuSampleParams { u: 0.0, temperature: 1.0, top_p: 1.0 }
        } else {
            sampler.gpu_sample_params()
        };
        self.ctrl_host.set(DecodeControl { token_id: token as i32, pos: pos as i32, sample });
        if std::env::var("QWEN35_DECODE_EVENTS").as_deref() == Ok("1") {
            let st = self.active.take().ok_or("no active state")?;
            let id_bytes = (token as i32).to_le_bytes();
            self.hip.copy_h2d_sync(self.scratch.tokens.ptr(), &id_bytes)?;
            self.hip.copy_h2d_async(self.scratch.ctrl.ptr(), self.ctrl_host.ptr(), 32)?;
            let res = self.record_forward(
                &st,
                self.hip.stream,
                1,
                self.scratch.tokens.ptr(),
                self.scratch.ctrl.offset(4),
                Some(sampler.qwen_gpu()),
                None,
                self.draft.as_ref().map(|df| (df, false)),
                None,
            );
            self.active = Some(st);
            res?;
            if let Some(df) = &self.draft { df.inject(&self.hip, pos, 1)?; }
            let id = self.read_out_id()?;
            return self.finish_pick(id, sampler, sample.u);
        }
        self.ensure_graph(sampler.qwen_gpu())?;
        self.hip.copy_h2d_async(self.scratch.ctrl.ptr(), self.ctrl_host.ptr(), 32)?;
        let g = if sampler.qwen_gpu() && sample.top_p==1. { self.graph_full.as_ref() } else if sampler.qwen_gpu() { self.graph_sample.as_ref() } else { self.graph_greedy.as_ref() };
        g.ok_or("missing decode graph")?.launch(self.hip.stream)?;
        // Even after fallback or sampling, a later greedy turn can reuse this prefix.
        if let Some(df)=&self.draft {df.inject(&self.hip,pos,1)?;}
        let id = self.read_out_id()?;
        self.finish_pick(id, sampler, sample.u)
    }

    fn finish_pick(&mut self, id: i32, sampler: &mut crate::inkling::Sampler, u: f64) -> Result<usize> {
        let picked = if !sampler.greedy() && !sampler.qwen_gpu() {
            sampler.select_with_draw(&self.read_logits()?, u)
        } else if id >= 0 && (id as usize) < self.d.vocab {
            id as usize
        } else if id == -2 {
            if self.ctrl_host.get().sample.top_p==1. && std::env::var("QWEN_SAMPLE_TRACE").as_deref()==Ok("1") {
                eprintln!("QWEN_FULL_FALLBACK");
            }
            let logits = self.read_logits()?;
            sampler.select_with_draw(&logits, u)
        } else {
            return Err(format!("GPU sampling produced invalid token {id} (NaN logits?)").into());
        };
        sampler.observe(picked);
        Ok(picked)
    }

    fn pick_after_prefill(&mut self, sampler: &mut crate::inkling::Sampler) -> Result<usize> {
        // LM head already recorded in the last prefill chunk with the matching sampler mode.
        let u = self.ctrl_host.get().sample.u;
        let id = self.read_out_id()?;
        self.finish_pick(id, sampler, u)
    }

    pub(crate) fn invalidate_session(&mut self) {
        if let Some(st)=&mut self.active {st.tokens.clear();}
    }

    // The ring wraps independently of the target KV. Save at the checkpoint,
    // before any subsequent generation can overwrite its oldest entries.
    fn save_ring(&self,len:usize)->Result<Vec<u8>> {
        let Some(df)=&self.draft else{return Ok(Vec::new())};
        self.hip.sync()?;
        df.save_ring(&self.hip,len)
    }

    fn snapshot(&self, st: &Qwen35State, len: usize) -> Result<Snapshot> {
        let conv = self.hip.alloc(st.recurrent_bytes[0])?;
        let ssm = self.hip.alloc(st.recurrent_bytes[1])?;
        unsafe {
            hip_ctx_d2d(&self.hip, conv.ptr(), st.conv.ptr(), st.recurrent_bytes[0])?;
            hip_ctx_d2d(&self.hip, ssm.ptr(), st.ssm.ptr(), st.recurrent_bytes[1])?;
        }
        Ok(Snapshot { conv, ssm, len, ring:self.save_ring(len)? })
    }

    fn used_ram_bytes(&self) -> usize {
        self.parked
            .iter()
            .map(|e| e.parked.bytes().saturating_add(e.ring.len()))
            .sum()
    }

    fn publish_telemetry(&self) {
        crate::prefix_budget::publish_stats(self.telemetry.to_json(
            self.used_ram_bytes(),
            self.ram_budget_bytes,
            self.used_pinned_bytes(),
            self.pinned_budget_bytes,
            self.parked.len(),
            self.max_slots,
            0,
            0,
            0,
        ));
    }

    fn used_pinned_bytes(&self) -> usize {
        self.parked
            .iter()
            .filter(|e| e.parked.is_pinned())
            .map(|e| e.parked.bytes())
            .sum()
    }

    fn reserve_pinned_budget(&mut self, incoming_bytes: usize) -> bool {
        self.reserve_pinned_budget_with_reserved(incoming_bytes, 0)
    }

    fn reserve_pinned_budget_with_reserved(&mut self, incoming_bytes: usize, extra_reserved: usize) -> bool {
        if self.pinned_budget_bytes == 0
            || incoming_bytes == 0
            || incoming_bytes.saturating_add(extra_reserved) > self.pinned_budget_bytes
        {
            return false;
        }
        while self.used_pinned_bytes().saturating_add(extra_reserved).saturating_add(incoming_bytes)
            > self.pinned_budget_bytes
        {
            let Some((lru_idx, _)) = self
                .parked
                .iter()
                .enumerate()
                .filter(|(_, e)| e.parked.is_pinned())
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            self.parked[lru_idx].parked.storage.demote_to_pageable();
        }
        self.used_pinned_bytes().saturating_add(extra_reserved).saturating_add(incoming_bytes)
            <= self.pinned_budget_bytes
    }

    fn enforce_pinned_budget(&mut self) {
        while self.used_pinned_bytes() > self.pinned_budget_bytes {
            let Some((lru_idx, _)) = self
                .parked
                .iter()
                .enumerate()
                .filter(|(_, e)| e.parked.is_pinned())
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            self.parked[lru_idx].parked.storage.demote_to_pageable();
        }
    }

    fn restore_snapshot_into_parked(&self, snap: &Snapshot, prompt: &[usize], try_pinned: bool) -> Result<ParkedState> {
        let active = self.active.as_ref().ok_or("no active state")?;
        self.hip.sync()?;
        let conv_len = active.recurrent_bytes[0];
        let ssm_len = active.recurrent_bytes[1];
        let used = active.kv_used_bytes(&self.d, snap.len);
        let kv_len = used * active.n_attn * 2;
        let total = conv_len + ssm_len + kv_len;

        let pinned_opt = if try_pinned && total > 0 && QwenHip::pinned_kv_enabled() {
            self.hip.pinned_bytes(total).ok()
        } else {
            None
        };

        let storage = if let Some(mut pb) = pinned_opt {
            let base = pb.as_mut_ptr().cast::<u8>();
            let mut ops: Vec<(*mut c_void, *const c_void, usize)> = Vec::with_capacity(2 + active.n_attn * 2);
            let mut off = 0usize;
            if conv_len > 0 {
                ops.push((unsafe { base.add(off).cast() }, snap.conv.ptr().cast_const(), conv_len));
                off += conv_len;
            }
            if ssm_len > 0 {
                ops.push((unsafe { base.add(off).cast() }, snap.ssm.ptr().cast_const(), ssm_len));
                off += ssm_len;
            }
            if used > 0 {
                for l in 0..active.n_attn {
                    let dev_off = l * active.kv_layer_bytes;
                    ops.push((unsafe { base.add(off).cast() }, active.k_cache.offset(dev_off).cast_const(), used));
                    off += used;
                    ops.push((unsafe { base.add(off).cast() }, active.v_cache.offset(dev_off).cast_const(), used));
                    off += used;
                }
            }
            self.hip.copy_d2h_pinned_direct(&ops)?;
            Q35Storage::Pinned { buf: pb, len: total }
        } else {
            let mut slab = vec![0u8; total];
            let mut ops: Vec<(*mut c_void, &mut [u8])> = Vec::with_capacity(2 + active.n_attn * 2);
            let (c_slice, rest) = slab.split_at_mut(conv_len);
            let (s_slice, mut kv_rem) = rest.split_at_mut(ssm_len);
            if !c_slice.is_empty() {
                ops.push((snap.conv.ptr(), c_slice));
            }
            if !s_slice.is_empty() {
                ops.push((snap.ssm.ptr(), s_slice));
            }
            if used > 0 {
                for l in 0..active.n_attn {
                    let dev_off = l * active.kv_layer_bytes;
                    let (k_slice, r1) = kv_rem.split_at_mut(used);
                    let (v_slice, r2) = r1.split_at_mut(used);
                    ops.push((active.k_cache.offset(dev_off), k_slice));
                    ops.push((active.v_cache.offset(dev_off), v_slice));
                    kv_rem = r2;
                }
            }
            let avg_bytes = total / ops.len().max(1);
            if avg_bytes >= 2 * 1024 * 1024 {
                for (src, dst) in ops.iter_mut() {
                    if !dst.is_empty() {
                        self.hip.copy_d2h_sync(dst, *src)?;
                    }
                }
            } else {
                self.hip.copy_d2h_batched(&mut ops)?;
            }
            Q35Storage::Pageable(slab)
        };
        Ok(ParkedState { storage, conv_len, ssm_len, kv_len, tokens: prompt[..snap.len].to_vec() })
    }

    fn encode_q35_disk(parked: &ParkedState, ring: &[u8]) -> crate::kv_disk_cache::DiskKvEntry {
        let mut live_mutable = Vec::with_capacity(8 + parked.conv_len + parked.ssm_len);
        live_mutable.extend_from_slice(&(parked.conv_len as u32).to_le_bytes());
        live_mutable.extend_from_slice(&(parked.ssm_len as u32).to_le_bytes());
        live_mutable.extend_from_slice(parked.conv_slice());
        live_mutable.extend_from_slice(parked.ssm_slice());
        let tokens: Vec<u32> = parked.tokens.iter().map(|&t| t as u32).collect();
        let live_dflash = if ring.is_empty() {
            None
        } else {
            Some((ring.to_vec(), parked.tokens.len()))
        };
        crate::kv_disk_cache::DiskKvEntry {
            tokens,
            checkpoint: 0,
            live_mutable,
            checkpoint_mutable: None,
            kv_slices: vec![parked.kv_slice().to_vec()],
            live_dflash,
        }
    }

    fn decode_q35_disk(
        entry: crate::kv_disk_cache::DiskKvEntry,
        expected_conv: usize,
        expected_ssm: usize,
        expected_kv: usize,
        expected_draft: Option<(usize, usize)>,
    ) -> Option<(ParkedState, Vec<u8>)> {
        if entry.live_mutable.len() < 8 || entry.kv_slices.len() != 1 {
            return None;
        }
        let conv_len = u32::from_le_bytes(entry.live_mutable[0..4].try_into().ok()?) as usize;
        let ssm_len = u32::from_le_bytes(entry.live_mutable[4..8].try_into().ok()?) as usize;
        if conv_len != expected_conv
            || ssm_len != expected_ssm
            || entry.live_mutable.len() != 8 + conv_len + ssm_len
        {
            return None;
        }
        let kv = entry.kv_slices.into_iter().next()?;
        if kv.len() != expected_kv {
            return None;
        }
        let ring = match (expected_draft, entry.live_dflash) {
            (Some((exp_len, exp_bytes)), Some((r, saved_len))) => {
                if exp_bytes == 0 || saved_len != exp_len || r.len() != exp_bytes {
                    return None;
                }
                r
            }
            (Some(_), None) => return None,
            (None, Some(_)) => return None,
            (None, None) => Vec::new(),
        };
        let mut slab = Vec::with_capacity(conv_len + ssm_len + expected_kv);
        slab.extend_from_slice(&entry.live_mutable[8..8 + conv_len + ssm_len]);
        slab.extend_from_slice(&kv);
        let tokens: Vec<usize> = entry.tokens.into_iter().map(|t| t as usize).collect();
        Some((
            ParkedState {
                storage: Q35Storage::Pageable(slab),
                conv_len,
                ssm_len,
                kv_len: expected_kv,
                tokens,
            },
            ring,
        ))
    }

    fn persist_parked_to_disk(&self, parked: &ParkedState, ring: &[u8]) {
        let Some(disk) = &self.disk else { return };
        if parked.tokens.len() < disk.min_tokens() {
            return;
        }
        let t0 = Instant::now();
        let entry = Self::encode_q35_disk(parked, ring);
        let bytes = parked.bytes() + ring.len();
        match disk.save(&entry) {
            Ok(()) => eprintln!(
                "Qwen35 disk KV saved: {} tokens ({:.1} MiB) in {:.1} ms",
                parked.tokens.len(),
                bytes as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64() * 1000.0
            ),
            Err(e) => eprintln!("Qwen35 disk KV save skipped: {e}"),
        }
    }

    pub(crate) fn maybe_persist_active(&mut self) {
        let Some(disk) = &self.disk else { return };
        let Some(st) = self.active.as_ref() else { return };
        if st.mm_key != 0 {
            return;
        }
        let n = st.tokens.len();
        if n < disk.min_tokens() {
            return;
        }
        let same_prefix = !self.last_disk_tokens.is_empty() && st.tokens.starts_with(&self.last_disk_tokens);
        if same_prefix && n.saturating_sub(self.last_disk_tokens.len()) < disk.min_tokens() {
            return;
        }
        match st.park(&self.hip, &self.d, false).and_then(|p| Ok((p, self.save_ring(n)?))) {
            Ok((parked, ring)) => {
                self.persist_parked_to_disk(&parked, &ring);
                self.last_disk_tokens = parked.tokens;
            }
            Err(e) => eprintln!("Qwen35 disk KV persist skipped: {e}"),
        }
    }

    pub(crate) fn flush_active_to_disk(&self) {
        let Some(disk) = &self.disk else { return };
        let Some(st) = self.active.as_ref() else { return };
        if st.mm_key != 0 || st.tokens.len() < disk.min_tokens() {
            return;
        }
        let n = st.tokens.len();
        match st.park(&self.hip, &self.d, false).and_then(|p| Ok((p, self.save_ring(n)?))) {
            Ok((parked, ring)) => self.persist_parked_to_disk(&parked, &ring),
            Err(e) => eprintln!("Qwen35 disk KV flush skipped: {e}"),
        }
    }

    /// Choose the state to continue from: active (exact prefix), parked RAM, or Tier-3 NVMe disk, else reset.
    /// Returns the number of reusable cached tokens.
    fn checkout(&mut self, prompt: &[usize]) -> Result<usize> {
        self.checkout_mm(prompt, 0)
    }

    fn checkout_mm(&mut self, prompt: &[usize], mm_key: u64) -> Result<usize> {
        self.clock += 1;
        let usable = |toks: &[usize]| !toks.is_empty() && toks.len() < prompt.len() && prompt.starts_with(toks);
        let active_len = self
            .active
            .as_ref()
            .filter(|s| s.mm_key == mm_key && usable(&s.tokens))
            .map_or(0, |s| s.tokens.len());
        let parked_best = self
            .parked
            .iter()
            .enumerate()
            .filter(|(_, e)| e.mm_key == mm_key && usable(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, e)| (i, e.tokens.len()));
        let ram_or_active_best = active_len.max(parked_best.map_or(0, |p| p.1));

        // Check Tier-3 NVMe disk cache only if text-only (mm_key == 0) and it beats GPU+RAM.
        if mm_key == 0 {
            if let Some(disk) = &self.disk {
                let t0 = Instant::now();
                let disk_hit = disk.load_best(|toks, _, _| {
                    let u = toks.len();
                    if u > ram_or_active_best
                        && u < prompt.len()
                        && toks.iter().zip(prompt).all(|(&a, &b)| a as usize == b)
                    {
                        Some((u, false))
                    } else {
                        None
                    }
                });
                if let Some((entry, d_len, _)) = disk_hit {
                    let expected = self.active.as_ref().map(|st| {
                        (
                            st.recurrent_bytes[0],
                            st.recurrent_bytes[1],
                            st.kv_used_bytes(&self.d, d_len) * st.n_attn * 2,
                        )
                    });
                    let expected_draft = self.draft.as_ref().map(|df| (d_len, df.expected_ring_bytes(d_len)));
                    if let Some((ec, es, ekv)) = expected {
                        if let Some((parked, ring)) = Self::decode_q35_disk(entry, ec, es, ekv, expected_draft) {
                            self.park_active()?;
                            let st = self.active.as_mut().ok_or("no active state")?;
                            st.tokens.clear();
                            st.mm_key = 0;
                            st.unpark(&self.hip, &self.d, &parked)?;
                            st.mm_key = 0;
                            if let Some(df) = &self.draft {
                                df.restore_ring(&self.hip, d_len, &ring)?;
                            }
                            self.last_disk_tokens = parked.tokens;
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            self.telemetry.record_checkout(crate::prefix_budget::HitKind::Disk, d_len, ms);
                            self.publish_telemetry();
                            eprintln!(
                                "Qwen35 disk KV hit: restored {d_len} tokens in {:.1} ms",
                                ms
                            );
                            return Ok(d_len);
                        }
                    }
                }
            }
        }

        if active_len > 0 && active_len >= parked_best.map_or(0, |p| p.1) {
            self.telemetry.record_checkout(crate::prefix_budget::HitKind::GpuLive, active_len, 0.0);
            self.publish_telemetry();
            return Ok(active_len);
        }
        // Parking can evict or shift any index. Reserve the exact match first,
        // and count its pinned slab against the pinned budget while parking active.
        let selected = parked_best.map(|(idx, _)| self.parked.remove(idx));
        let selected_pinned = selected
            .as_ref()
            .filter(|e| e.parked.is_pinned())
            .map_or(0, |e| e.parked.bytes());
        self.park_active_with_reserved(selected_pinned)?;
        let st = self.active.as_mut().ok_or("no active state")?;
        // A failed transfer must never leave a reusable token tag.
        st.tokens.clear();
        st.mm_key = mm_key;
        if let Some(mut entry) = selected {
            let t0 = Instant::now();
            st.unpark(&self.hip, &self.d, &entry.parked)?;
            st.mm_key = mm_key;
            if let Some(df)=&self.draft {
                df.restore_ring(&self.hip,entry.tokens.len(),&entry.ring)?;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let len = entry.tokens.len();
            // Retain the pre-think checkpoint across repeat -> follow-up.
            entry.hits = entry.hits.saturating_add(1);
            entry.last_used = self.clock;
            self.parked.push(entry);
            self.trim_parked();
            self.enforce_pinned_budget();
            self.telemetry.record_checkout(crate::prefix_budget::HitKind::RamLive, len, ms);
            self.publish_telemetry();
            return Ok(len);
        }
        st.reset(&self.hip)?;
        self.telemetry.record_checkout(crate::prefix_budget::HitKind::Miss, 0, 0.0);
        self.publish_telemetry();
        Ok(0)
    }

    fn park_active(&mut self) -> Result<()> {
        self.park_active_with_reserved(0)
    }

    fn park_active_with_reserved(&mut self, extra_reserved: usize) -> Result<()> {
        let (want_disk, fits_ram, needed, n_tokens, already_parked, mm_key) = {
            let Some(st) = self.active.as_ref() else { return Ok(()) };
            let want_disk = st.mm_key == 0
                && self.disk.as_ref().is_some_and(|d| st.tokens.len() >= d.min_tokens());
            let used = st.kv_used_bytes(&self.d, st.tokens.len());
            let needed = st.recurrent_bytes[0] + st.recurrent_bytes[1] + used * st.n_attn * 2;
            let fits_ram = self.max_slots > 1
                && (self.ram_budget_bytes == 0 || needed <= self.ram_budget_bytes);
            if (!fits_ram && !want_disk) || st.tokens.is_empty() {
                return Ok(());
            }
            let already = self.parked.iter().any(|e| e.mm_key == st.mm_key && e.tokens == st.tokens);
            (want_disk, fits_ram, needed, st.tokens.len(), already, st.mm_key)
        };
        if already_parked {
            return Ok(());
        }
        let try_pinned = fits_ram && self.reserve_pinned_budget_with_reserved(needed, extra_reserved);
        let parked = {
            let st = self.active.as_ref().unwrap();
            st.park(&self.hip, &self.d, try_pinned)?
        };
        let ring = self.save_ring(n_tokens)?;
        if want_disk {
            self.persist_parked_to_disk(&parked, &ring);
        }
        if fits_ram {
            self.parked.push(CacheEntry {
                ring,
                tokens: parked.tokens.clone(),
                mm_key,
                parked,
                hits: 1,
                last_used: self.clock,
            });
            self.trim_parked();
            self.enforce_pinned_budget();
            self.publish_telemetry();
        }
        Ok(())
    }

    fn trim_parked(&mut self) {
        let max_parked = self.max_slots.saturating_sub(1);
        while !self.parked.is_empty()
            && (self.parked.len() > max_parked
                || (self.ram_budget_bytes > 0 && self.used_ram_bytes() > self.ram_budget_bytes))
        {
            let victim = self
                .parked
                .iter()
                .enumerate()
                // Preserve recent pre-think checkpoints even when old
                // long conversations have already filled the parked slots.
                .min_by_key(|(_, e)| (e.hits > 1, e.last_used, e.tokens.len()))
                .map(|(i, _)| i)
                .unwrap();
            self.parked.remove(victim);
        }
        self.enforce_pinned_budget();
    }

    /// Full chat generation with prompt-cache reuse.
    /// `checkpoint` marks a token boundary (e.g. right before `<think>`) at which the recurrent
    /// state is snapshotted so the next turn (which drops the thinking block) can resume from it.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        prompt: &[usize],
        checkpoint: Option<usize>,
        max_tokens: usize,
        end_tokens: &[usize],
        sampler: &mut crate::inkling::Sampler,
        stats: &mut GenStats,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<&'static str>> {
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt.len() >= self.context || max_tokens == 0 {
            return Err(format!("prompt ({} tokens) exceeds the {}-token context", prompt.len(), self.context).into());
        }
        let mut trace = SwitchLogits::configured()?;
        let t_prompt = Instant::now();
        let cached = self.checkout(prompt)?;
        stats.cache_n = cached;
        let greedy = sampler.greedy();
        if !greedy {
            let sp = sampler.gpu_sample_params();
            let mut c = self.ctrl_host.get();
            c.sample = sp;
            self.ctrl_host.set(c);
        } else {
            let mut c = self.ctrl_host.get();
            c.sample = crate::hip::GpuSampleParams { u: 0.0, temperature: 1.0, top_p: 1.0 };
            self.ctrl_host.set(c);
        }
        let st = self.active.take().ok_or("no active state")?;
        let ck = checkpoint.filter(|&c| c > cached && c < prompt.len());
        let mut st=st;
        let res = (|| -> Result<Option<Snapshot>> {
            let mut snap = None;
            if let Some(c) = ck {
                self.prefill_checked(&st, &prompt[cached..c], cached, None,&cancelled)?;
                if cancelled(){return Ok(None)}
                self.hip.sync()?;
                snap = Some(self.snapshot(&st, c)?);
                self.prefill_checked(&st, &prompt[c..], c, Some(sampler.qwen_gpu()),&cancelled)?;
            } else {
                self.prefill_checked(&st, &prompt[cached..], cached, Some(sampler.qwen_gpu()),&cancelled)?;
            }
            st.tokens = prompt.to_vec();
            Ok(snap)
        })();
        // Captured graphs own pointers into these exact allocations. Invalidate
        // the token tag on failure, never replace the underlying buffers.
        self.active=Some(st);
        if res.is_err() || cancelled() {
            self.invalidate_session();
            self.hip.sync()?;
            res?;
            stats.prompt=t_prompt.elapsed();
            eprintln!("QWEN_CANCEL prefill");
            return Ok(None);
        }
        let snap=res?;
        let mut next = self.pick_after_prefill(sampler)?;
        stats.prompt = t_prompt.elapsed();

        let t_dec = Instant::now();
        let max_tokens = max_tokens.min(self.context - prompt.len());
        let mut spec=self.draft.is_some() && sampler.zero_temperature();
        let mut policy=if spec {draft::fallback_policy()?} else {None};
        let pad=self.hip.kernels.dense_tile.is_some()
            && std::env::var("QWEN35_DFLASH_PAD_TAIL").as_deref()==Ok("1");
        let mut produced=0usize;
        let mut pending=std::collections::VecDeque::from([next]);
        let (mut rounds,mut proposals,mut accepted,mut switched,mut padded)=(0,0,0,0,0);
        let finish='generation: loop {
            // Each verified ID crosses the same stop/UTF-8/SSE boundary.
            while let Some(id)=pending.pop_front() {
                if cancelled() || !emit(id)? {break 'generation None}
                produced+=1;
                next=id;
                if end_tokens.contains(&id){break 'generation Some("eog")}
                if produced>=max_tokens {break 'generation Some("length")}
            }
            if cancelled(){break None}
            let st=self.active.as_ref().unwrap();
            let pos=st.tokens.len();
            if let Some(df)=self.draft.as_ref().filter(|_|spec && sampler.greedy()) {
                let started=Instant::now();
                let round=self.verify_round(st,df,pos,next,max_tokens-produced,end_tokens,pad,true)?;
                rounds+=1;
                proposals+=round.inputs.len()-1;
                accepted+=round.accepted;
                padded+=usize::from(round.physical>round.inputs.len());
                self.active.as_mut().unwrap().tokens.extend_from_slice(&round.inputs[..round.used]);
                pending.extend(&round.verified[..round.used]);
                let ms=started.elapsed().as_secs_f64()*1000.;
                if produced+round.used<max_tokens && !end_tokens.contains(pending.back().unwrap())
                    && policy.as_mut().is_some_and(|(p,early)|if *early {
                        p.observe_early(pos,round.used,ms)
                    }else{p.observe(pos,round.used,ms)}) {
                    spec=false;
                    switched=rounds;
                }
            }else{
                pending.push_back(self.decode_step(next,pos,sampler)?);
                if let Some(t)=&mut trace {t.record(self,pos)?;}
                self.active.as_mut().unwrap().tokens.push(next);
            }
        };
        self.hip.sync()?;
        stats.predicted=t_dec.elapsed();
        if std::env::var("QWEN_SAMPLE_TRACE").as_deref()==Ok("1"){
            eprintln!("QWEN_ROUNDS rounds={rounds} accepted={accepted} proposed={proposals} switch={switched} padded={padded} gpu={} produced={produced}",sampler.qwen_gpu());
        }
        if finish.is_none() {
            // A stop or disconnect can occur part-way through a verified block.
            // Do not publish speculative rows that the client never received.
            self.invalidate_session();
            return Ok(None);
        }

        // Keep the pre-think snapshot as an extra parked slot so Turn 2 hits it,
        // and persist it to Tier-3 NVMe disk if long enough so Turn 2 survives server restarts!
        if let Some(snap) = snap {
            let want_disk = self.disk.as_ref().is_some_and(|d| snap.len >= d.min_tokens());
            if self.max_slots > 1 || want_disk {
                let needed = self.active.as_ref().map_or(0, |a| {
                    a.recurrent_bytes[0] + a.recurrent_bytes[1] + a.kv_used_bytes(&self.d, snap.len) * a.n_attn * 2
                });
                let try_pinned = self.max_slots > 1 && self.reserve_pinned_budget(needed);
                let parked = self.restore_snapshot_into_parked(&snap, prompt, try_pinned)?;
                if want_disk {
                    self.persist_parked_to_disk(&parked, &snap.ring);
                }
                if self.max_slots > 1 {
                    self.parked.retain(|e| !(e.mm_key == 0 && e.tokens == parked.tokens));
                    self.parked.push(CacheEntry {
                        ring: snap.ring,
                        tokens: parked.tokens.clone(),
                        mm_key: 0,
                        parked,
                        hits: 2,
                        last_used: self.clock,
                    });
                    self.trim_parked();
                }
            }
        }
        Ok(finish)
    }

    /// Multimodal (Vision) generation with injected image embeddings, 3D Interleaved M-RoPE,
    /// DFlash 2 speculative decoding, and collision-free `mm_key` prefix cache reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_multimodal(
        &mut self,
        prompt: &[usize],
        image_embeds: &[(usize, &[f32])],
        pos_3d: &[[i32; 4]],
        mrope_delta: i32,
        mm_key: u64,
        vision_end_pos: usize,
        max_tokens: usize,
        end_tokens: &[usize],
        sampler: &mut crate::inkling::Sampler,
        stats: &mut GenStats,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<&'static str>> {
        if prompt.is_empty() || prompt.len() != pos_3d.len() {
            return Err("invalid multimodal prompt or 3D position array".into());
        }
        if prompt.len() >= self.context || max_tokens == 0 {
            return Err(format!("prompt ({} tokens) exceeds the {}-token context", prompt.len(), self.context).into());
        }
        let d_pos3d = self.pos_3d_buf.as_ref().ok_or("vision M-RoPE buffer not initialized")?.ptr();
        let t_prompt = Instant::now();
        let cached = self.checkout_mm(prompt, mm_key)?;
        stats.cache_n = cached;

        let greedy = sampler.greedy();
        {
            let mut c = self.ctrl_host.get();
            c.sample = if !greedy {
                sampler.gpu_sample_params()
            } else {
                crate::hip::GpuSampleParams { u: 0.0, temperature: 1.0, top_p: 1.0 }
            };
            self.ctrl_host.set(c);
        }

        let mut st = self.active.take().ok_or("no active state")?;
        let snap_pos = (vision_end_pos > cached && vision_end_pos < prompt.len()).then_some(vision_end_pos);
        let prefill_res = (|| -> Result<Option<Snapshot>> {
            let n = prompt.len();
            let mut snap = None;
            let mut i = cached;
            while i < n {
                if cancelled() { return Ok(None); }
                let mut rem = n - i;
                if let Some(sp) = snap_pos {
                    if snap.is_none() && i < sp && i + rem > sp {
                        rem = sp - i;
                    }
                }
                let m = chunk_len(rem, self.prefill_width);
                let ids: Vec<i32> = prompt[i..i + m].iter().map(|&t| t as i32).collect();
                let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                let pos_bytes: Vec<u8> = pos_3d[i..i + m]
                    .iter()
                    .flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes()))
                    .collect();
                self.hip.sync()?;
                self.hip.copy_h2d_sync(self.scratch.tokens.ptr(), &id_bytes)?;
                self.hip.copy_h2d_sync(d_pos3d, &pos_bytes)?;
                let mut ctrl = self.ctrl_host.get();
                ctrl.pos = i as i32;
                let ctrl_bytes: [u8; 32] = unsafe { std::mem::transmute(ctrl) };
                self.hip.copy_h2d_sync(self.scratch.ctrl.ptr(), &ctrl_bytes)?;

                let chunk_overrides: Vec<(usize, &[f32])> = image_embeds
                    .iter()
                    .filter(|&&(idx, _)| idx >= i && idx < i + m)
                    .map(|&(idx, emb)| (idx - i, emb))
                    .collect();
                let last_chunk = i + m == n;
                let df_tap = self.draft.as_ref().map(|df| (df, false));
                self.record_forward(
                    &st,
                    self.hip.stream,
                    m,
                    self.scratch.tokens.ptr(),
                    self.scratch.ctrl.offset(4),
                    if last_chunk { Some(sampler.qwen_gpu()) } else { None },
                    None,
                    df_tap,
                    Some((&chunk_overrides, d_pos3d)),
                )?;
                if let Some(df) = &self.draft {
                    df.inject(&self.hip, i, m)?;
                }
                i += m;
                if let Some(sp) = snap_pos {
                    if snap.is_none() && i == sp {
                        self.hip.sync()?;
                        snap = Some(self.snapshot(&st, sp)?);
                    }
                }
            }
            st.tokens = prompt.to_vec();
            st.mm_key = mm_key;
            Ok(snap)
        })();

        self.active = Some(st);
        if prefill_res.is_err() || cancelled() {
            self.invalidate_session();
            self.hip.sync()?;
            prefill_res?;
            stats.prompt = t_prompt.elapsed();
            return Ok(None);
        }
        let snap = prefill_res?;

        let mut next = self.pick_after_prefill(sampler)?;
        stats.prompt = t_prompt.elapsed();

        let t_dec = Instant::now();
        let max_tokens = max_tokens.min(self.context - prompt.len());
        let mut spec = self.draft.is_some()
            && sampler.zero_temperature()
            && std::env::var("QWEN35_DFLASH_MM").as_deref() != Ok("0");
        let mut policy = if spec { draft::fallback_policy()? } else { None };
        let pad = self.hip.kernels.dense_tile.is_some()
            && std::env::var("QWEN35_DFLASH_PAD_TAIL").as_deref() == Ok("1");
        let mut produced = 0usize;
        let mut pending = std::collections::VecDeque::from([next]);
        let finish = 'generation: loop {
            while let Some(id) = pending.pop_front() {
                if cancelled() || !emit(id)? { break 'generation None; }
                produced += 1;
                next = id;
                if end_tokens.contains(&id) { break 'generation Some("eog"); }
                if produced >= max_tokens { break 'generation Some("length"); }
            }
            if cancelled() { break None; }
            let st_ref = self.active.as_ref().unwrap();
            let kv_pos = st_ref.tokens.len();
            if let Some(df) = self.draft.as_ref().filter(|_| spec && sampler.greedy()) {
                let started = Instant::now();
                let round = self.verify_round_mm(
                    st_ref,
                    df,
                    kv_pos,
                    next,
                    max_tokens - produced,
                    end_tokens,
                    pad,
                    true,
                    Some(mrope_delta),
                )?;
                self.active.as_mut().unwrap().tokens.extend_from_slice(&round.inputs[..round.used]);
                pending.extend(&round.verified[..round.used]);
                let ms = started.elapsed().as_secs_f64() * 1000.;
                if produced + round.used < max_tokens
                    && !end_tokens.contains(pending.back().unwrap())
                    && policy.as_mut().is_some_and(|(p, early)| {
                        if *early {
                            p.observe_early(kv_pos, round.used, ms)
                        } else {
                            p.observe(kv_pos, round.used, ms)
                        }
                    })
                {
                    spec = false;
                }
            } else {
                let sample = if sampler.greedy() {
                    crate::hip::GpuSampleParams { u: 0.0, temperature: 1.0, top_p: 1.0 }
                } else {
                    sampler.gpu_sample_params()
                };
                self.ctrl_host.set(DecodeControl { token_id: next as i32, pos: kv_pos as i32, sample });
                let ctrl_bytes: [u8; 32] = unsafe { std::mem::transmute(self.ctrl_host.get()) };
                let rpos = (kv_pos as i32) - mrope_delta;
                let p3 = [kv_pos as i32, rpos, rpos, rpos];
                let p3_bytes: Vec<u8> = p3.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.hip.sync()?;
                self.hip.copy_h2d_sync(self.scratch.ctrl.ptr(), &ctrl_bytes)?;
                self.hip.copy_h2d_sync(d_pos3d, &p3_bytes)?;
                let df_tap = self.draft.as_ref().map(|df| (df, false));
                self.record_forward(
                    self.active.as_ref().unwrap(),
                    self.hip.stream,
                    1,
                    self.scratch.ctrl.ptr(),
                    self.scratch.ctrl.offset(4),
                    Some(sampler.qwen_gpu()),
                    None,
                    df_tap,
                    Some((&[], d_pos3d)),
                )?;
                if let Some(df) = &self.draft {
                    df.inject(&self.hip, kv_pos, 1)?;
                }
                let id = self.read_out_id()?;
                let picked = self.finish_pick(id, sampler, sample.u)?;
                self.active.as_mut().unwrap().tokens.push(next);
                pending.push_back(picked);
            }
        };
        self.hip.sync()?;
        stats.predicted = t_dec.elapsed();
        if finish.is_none() {
            self.invalidate_session();
            return Ok(None);
        }
        if let Some(snap) = snap {
            if self.max_slots > 1 {
                let needed = self.active.as_ref().map_or(0, |a| {
                    a.recurrent_bytes[0] + a.recurrent_bytes[1] + a.kv_used_bytes(&self.d, snap.len) * a.n_attn * 2
                });
                let try_pinned = self.reserve_pinned_budget(needed);
                let parked = self.restore_snapshot_into_parked(&snap, prompt, try_pinned)?;
                self.parked.retain(|e| !(e.mm_key == mm_key && e.tokens == parked.tokens));
                self.parked.push(CacheEntry {
                    ring: snap.ring,
                    tokens: parked.tokens.clone(),
                    mm_key,
                    parked,
                    hits: 2,
                    last_used: self.clock,
                });
                self.trim_parked();
            }
        }
        Ok(finish)
    }

    /// Greedy reference helper: prefill `prompt` from scratch and return final-token logits.
    pub fn first_logits(&mut self, prompt: &[usize]) -> Result<Vec<f32>> {
        if prompt.is_empty() || prompt.len() > self.context || prompt.iter().any(|&id| id >= self.vocab_size()) {
            return Err("invalid Qwen probe input".into());
        }
        if let Some(path) = std::env::var_os("QWEN35_TRACE_PATH") {
            self.trace_replay(prompt, Path::new(&path))?;
        }
        let st = self.active.as_mut().ok_or("no active state")?;
        st.tokens.clear();
        st.reset(&self.hip)?;
        self.prefill(self.active.as_ref().unwrap(), prompt, 0, Some(false))?;
        let logits = self.read_logits()?;
        self.active.as_mut().unwrap().tokens = prompt.to_vec();
        Ok(logits)
    }

    // Teacher forcing: every path receives the same IDs, independent of its argmax.
    // The ordinary batched pass is run after both diagnostic passes from reset state.
    fn trace_replay(&mut self, prompt: &[usize], path: &Path) -> Result<()> {
        use std::io::Write;
        let mut trace = std::io::BufWriter::new(std::fs::File::create(path)?);
        // Retain all logit rows even when only the first token needs layer probes.
        let first_only = std::env::var("QWEN35_TRACE_FIRST_ONLY").as_deref() == Ok("1");
        for graph in [false, true] {
            let mut out = std::io::BufWriter::new(std::fs::File::create(
                path.with_extension(if graph { "graph.f32" } else { "step.f32" })
            )?);
            let st = self.active.as_mut().ok_or("no active state")?;
            st.tokens.clear();
            st.reset(&self.hip)?;
            let mut sampler = crate::inkling::Sampler::new(0., 1., None);
            for (pos, &token) in prompt.iter().enumerate() {
                if graph {
                    self.decode_step(token, pos, &mut sampler)?;
                } else {
                    self.ctrl_host.set(DecodeControl {
                        token_id: token as i32, pos: pos as i32,
                        sample: crate::hip::GpuSampleParams { u: 0.0, temperature: 1.0, top_p: 1.0 },
                    });
                    let ctrl = self.scratch.ctrl.ptr();
                    self.hip.copy_h2d_async(ctrl, self.ctrl_host.ptr(), 32)?;
                    self.record_forward(self.active.as_ref().unwrap(), self.hip.stream, 1,
                        ctrl, self.scratch.ctrl.offset(4), Some(false),
                        (!first_only || pos == 0).then_some((pos, &mut trace)),None,None)?;
                }
                self.hip.sync()?;
                let mut bytes = vec![0; self.d.vocab * 4];
                self.hip.copy_d2h_sync(&mut bytes, self.scratch.logits.ptr())?;
                out.write_all(&bytes)?;
            }
            out.flush()?;
        }
        trace.flush()?;
        // The LM head only projects the last row. Replay every prefix from
        // a clean state to check all batch sizes, including chunk boundaries.
        if std::env::var("QWEN35_TRACE_PREFIXES").as_deref() == Ok("1") {
            let mut out = std::io::BufWriter::new(std::fs::File::create(path.with_extension("prefix.f32"))?);
            let st = self.active.as_ref().ok_or("no active state")?;
            let mut bytes = vec![0; self.d.vocab * 4];
            for len in 1..=prompt.len() {
                st.reset(&self.hip)?;
                self.prefill(st, &prompt[..len], 0, Some(false))?;
                self.hip.sync()?;
                self.hip.copy_d2h_sync(&mut bytes, self.scratch.logits.ptr())?;
                out.write_all(&bytes)?;
            }
            out.flush()?;
        }
        Ok(())
    }
}

unsafe fn hip_ctx_d2d(hip: &QwenHip, dst: *mut c_void, src: *const c_void, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let code = unsafe { (hip.api.memcpy_async)(dst, src, len, 3, hip.stream) };
    if code != 0 {
        return Err(format!("hipMemcpyAsync(D2D) returned HIP error {code}").into());
    }
    Ok(())
}


// Only DeltaNet gate and full-attention Q, with no residual.
fn q3k_mixer_eligible(fmt:i32, m:usize, cols:usize, rows:usize) -> bool {
    fmt == 11 && m == 64 && cols == 5120 && matches!(rows, 6144 | 12288)
}

#[test]
fn q3k_mixer_dispatch() {
    for rows in [6144,12288] {
        assert!(q3k_mixer_eligible(11,64,5120,rows));
        for width in [1,8,16,32,63,65] { assert!(!q3k_mixer_eligible(11,width,5120,rows)); }
    }
    assert!(!q3k_mixer_eligible(11,64,5120,1024));
    assert!(!q3k_mixer_eligible(12,64,5120,6144));
}

fn q3k_ffn_eligible(fmt: i32, width: usize, projection: bool) -> bool {
    fmt == 11 && width == 64 && !projection
}

#[test]
fn q3k_dispatch_only_full_ffn_tiles() {
    assert!(q3k_ffn_eligible(11,64,false));
    for m in [1,8,16,32,63,65] { assert!(!q3k_ffn_eligible(11,m,false)); }
    assert!(!q3k_ffn_eligible(11,64,true));
    assert!(!q3k_ffn_eligible(12,64,false));
}

fn wmma_eligible(m: usize, cols: usize, rows: usize, projection: bool, projection_min: usize) -> bool {
    m >= 16 && cols % 256 == 0 && rows % 16 == 0 && (!projection || m >= projection_min)
}

#[cfg(test)]
#[test]
fn qwen35_marlin_dispatch_policy() {
    for m in [192, 256, 384, 512] {
        assert!(qwen35_marlin_eligible(12, m));
        assert_eq!(qwen35_marlin_eligible(14, m), m <= 384);
        assert!(!qwen35_marlin_eligible(13, m));
        assert!(!qwen35_marlin_eligible(23, m));
    }
}

#[cfg(test)]
#[test]
fn dense_wmma_dispatch() {
    for m in 1..=64 {
        assert_eq!(wmma_eligible(m,5120,64,false,64), m >= 16);
        assert_eq!(wmma_eligible(m,5120,64,true,64), m == 64);
        assert!(!wmma_eligible(m,5120,64,true,usize::MAX));
    }
    assert!(!wmma_eligible(64,128,64,false,64));
    assert!(!wmma_eligible(64,5120,15,false,64));
}

#[cfg(test)]
#[test]
fn q35_disk_kv_roundtrip_and_size_guards() {
    let mut slab = Vec::new();
    slab.extend_from_slice(&[1, 2, 3, 4]);
    slab.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
    slab.extend_from_slice(&[7u8; 32]);
    let parked = ParkedState {
        storage: Q35Storage::MockPinned(slab),
        conv_len: 4,
        ssm_len: 6,
        kv_len: 32,
        tokens: vec![100, 200, 300],
    };
    assert!(parked.is_pinned());
    let ring = vec![9u8; 16];
    let entry = Qwen35Engine::encode_q35_disk(&parked, &ring);
    let (dec, dec_ring) = Qwen35Engine::decode_q35_disk(entry, 4, 6, 32, Some((3, 16))).unwrap();
    assert_eq!(dec.conv_slice(), parked.conv_slice());
    assert_eq!(dec.ssm_slice(), parked.ssm_slice());
    assert_eq!(dec.kv_slice(), parked.kv_slice());
    assert_eq!(dec.tokens, parked.tokens);
    assert_eq!(dec_ring, ring);
    // Size and DFlash ring mismatches must be rejected cleanly before GPU restore.
    assert!(Qwen35Engine::decode_q35_disk(Qwen35Engine::encode_q35_disk(&parked, &ring), 8, 6, 32, Some((3, 16))).is_none());
    assert!(Qwen35Engine::decode_q35_disk(Qwen35Engine::encode_q35_disk(&parked, &ring), 4, 8, 32, Some((3, 16))).is_none());
    assert!(Qwen35Engine::decode_q35_disk(Qwen35Engine::encode_q35_disk(&parked, &ring), 4, 6, 64, Some((3, 16))).is_none());
    assert!(Qwen35Engine::decode_q35_disk(Qwen35Engine::encode_q35_disk(&parked, &ring), 4, 6, 32, Some((4, 16))).is_none());
    assert!(Qwen35Engine::decode_q35_disk(Qwen35Engine::encode_q35_disk(&parked, &ring), 4, 6, 32, Some((3, 32))).is_none());
    assert!(Qwen35Engine::decode_q35_disk(Qwen35Engine::encode_q35_disk(&parked, &ring), 4, 6, 32, None).is_none());
    // Empty draft ring roundtrip + rejection when draft is active + pinned demotion.
    let entry_no_ring = Qwen35Engine::encode_q35_disk(&parked, &[]);
    assert!(Qwen35Engine::decode_q35_disk(Qwen35Engine::encode_q35_disk(&parked, &[]), 4, 6, 32, Some((3, 16))).is_none());
    let (_, empty_ring) = Qwen35Engine::decode_q35_disk(entry_no_ring, 4, 6, 32, None).unwrap();
    assert!(empty_ring.is_empty());
    let mut demotable = parked;
    demotable.storage.demote_to_pageable();
    assert!(!demotable.is_pinned());
    assert_eq!(demotable.conv_slice(), &[1, 2, 3, 4]);
}
