//! Unified HIP inference engine for standard Transformer GGUF architectures:
//! `llama` (Llama 2/3, Mistral, Mixtral), `qwen2`, `qwen3`, and `qwen3moe`.
//!
//! Phase 6-A uses the standalone 5-ISA `std-transformer` module for non-matmul ops
//! and `compat-quant` for all 19 GGML quantization formats via a single `proj` / `moe_proj`
//! dispatch seam ready for Phase 6-B `dp4a` Fast kernels.
pub(crate) mod config;
pub(crate) mod kv_cache;
pub(crate) use config::is_std_arch;

use crate::gguf::Shards;
use crate::inkling::Sampler;
use crate::kv_disk_cache::KvDiskCache;
use crate::qwen35::GenStats;
use crate::qwen35::hip_ctx::{CapturedGraph, DeviceBuffer, LoadedModule, PinnedBox, QwenHip};
use config::{Result, RopeStyle, StdConfig};
use kv_cache::{StdKvCache, StdPrefixPool};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

type Ptr = *mut c_void;
const Q8_BLOCK_BYTES: usize = 40;
const MAX_SPLITS: usize = 64;
const PREFILL_CHUNK_DENSE: usize = 256;
const PREFILL_CHUNK_MOE: usize = 128;
const WMMA_MIN_M: usize = 64;
const WMMA_B_STRIPE_BYTES: usize = 16 * 1024 * 1024;

const FAST_FMT_NAMES: [&str; 8] = ["q8_0", "q3_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs", "mxfp4"];

struct FastKernelSet {
    proj_m1: [Ptr; 8],
    proj_tile4: [Ptr; 8],
    qkv_m1: [Ptr; 8],
    ffn_gu_m1: [Ptr; 8],
    moe_gu_m1: [Ptr; 8],
    moe_down_accum_m1: [Ptr; 8],
    batched_proj_m1: [Ptr; 8],
    batched_proj_tile4: [Ptr; 8],
    moe_grouped_gu: [Ptr; 8],
    moe_grouped_down: [Ptr; 8],
}

/// Optional gfx1100 FP16 WMMA prefill accelerator reusing pre-compiled `marlin-rdna3-q4k`
/// (0 B weight scratch for Q4_K/Q6_K) and `rdna3-fp16-gemm` (16 MiB stripe for Q8_0/Q3_K/Q5_K/IQ4_XS).
/// Automatically `None` on RDNA4 (`gfx1200`/`gfx1201`) or when `STD_PREFILL_WMMA=0`.
struct StdWmmaGemm {
    _gemm_mod: LoadedModule,
    _marlin_mod: LoadedModule,
    gemm_input: Ptr,
    product_128: Ptr,
    product_128_res: Ptr,
    expand: [Ptr; 24],
    marlin_q4k: [Ptr; 2], // [plain, res]
    marlin_q6k: [Ptr; 2], // [plain, res]
    a_fp16: DeviceBuffer,
    b_fp16: DeviceBuffer,
}

impl StdWmmaGemm {
    fn try_new(hip: &QwenHip, chunk: usize, q8_max: usize) -> Result<Option<Self>> {
        if !hip.api.target.wmma()
            || std::env::var("STD_PREFILL_WMMA").as_deref() == Ok("0")
        {
            return Ok(None);
        }
        let gemm_mod = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("rdna3-fp16-gemm"))?;
        let marlin_mod = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("marlin-rdna3-q4k"))?;
        let mut expand = [ptr::null_mut(); 24];
        for fmt in [8usize, 11, 12, 13, 14, 23] {
            expand[fmt] = gemm_mod.func(&CString::new(format!("dequant_{fmt}"))?)?;
        }
        let gemm_input = gemm_mod.func(c"gemm_input")?;
        let product_128 = gemm_mod.func(c"gemm_128x128")?;
        let product_128_res = gemm_mod.func(c"gemm_128x128_res")?;
        let marlin_q4k = [
            marlin_mod.func(c"mr_raw_q4k_m128n64")?,
            marlin_mod.func(c"mr_raw_q4k_m128n64_res")?,
        ];
        let marlin_q6k = [
            marlin_mod.func(c"mr_raw_q6k_m128n64")?,
            marlin_mod.func(c"mr_raw_q6k_m128n64_res")?,
        ];
        let a_fp16 = hip.alloc((chunk.max(1) * q8_max * 2).max(256))?;
        let b_fp16 = hip.alloc(WMMA_B_STRIPE_BYTES)?;
        Ok(Some(Self {
            _gemm_mod: gemm_mod,
            _marlin_mod: marlin_mod,
            gemm_input,
            product_128,
            product_128_res,
            expand,
            marlin_q4k,
            marlin_q6k,
            a_fp16,
            b_fp16,
        }))
    }
}

#[inline]
fn fast_fmt_idx(fmt: i32, cols: usize) -> Option<usize> {
    match fmt {
        8 => Some(0),
        11 if cols % 256 == 0 => Some(1),
        12 if cols % 256 == 0 => Some(2),
        13 if cols % 256 == 0 => Some(3),
        14 if cols % 256 == 0 => Some(4),
        20 => Some(5),
        23 if cols % 256 == 0 => Some(6),
        39 => Some(7),
        _ => None,
    }
}

struct WeightMat {
    ptr: Ptr,
    fmt: i32,
    expert_stride: i32,
}

enum AttnWeights {
    Standard {
        attn_q: WeightMat,
        attn_k: WeightMat,
        attn_v: WeightMat,
        q_bias: Option<Ptr>,
        k_bias: Option<Ptr>,
        v_bias: Option<Ptr>,
        q_norm: Option<Ptr>,
        k_norm: Option<Ptr>,
    },
    MlaAbsorbed {
        q_a: Option<(WeightMat, Ptr, WeightMat)>,
        q_direct: Option<WeightMat>,
        kv_a_mqa: WeightMat,
        kv_a_norm: Ptr,
        k_b: WeightMat,
        v_b: WeightMat,
    },
    MlaLegacy {
        q_a: Option<(WeightMat, Ptr, WeightMat)>,
        q_direct: Option<WeightMat>,
        kv_a_mqa: WeightMat,
        kv_a_norm: Ptr,
        kv_b: WeightMat,
    },
}

enum FfnWeights {
    Dense {
        gate: WeightMat,
        up: WeightMat,
        down: WeightMat,
    },
    Moe {
        router: Ptr,
        router_bias: Option<Ptr>,
        exp_probs_b: Option<Ptr>,
        gate_exps: WeightMat,
        up_exps: WeightMat,
        down_exps: WeightMat,
        gate_exps_bias: Option<Ptr>,
        up_exps_bias: Option<Ptr>,
        down_exps_bias: Option<Ptr>,
        shared_gate_inp: Option<Ptr>,
        shared: Option<(WeightMat, WeightMat, WeightMat)>,
    },
}

struct StdLayer {
    attn_norm: Ptr,
    attn_post_norm: Option<Ptr>,
    ffn_norm: Ptr,
    ffn_post_norm: Option<Ptr>,
    attn: AttnWeights,
    attn_o: WeightMat,
    o_bias: Option<Ptr>,
    attn_sinks: Option<Ptr>,
    is_swa: bool,
    ffn: FfnWeights,
}

struct StdScratch {
    tokens_dev: DeviceBuffer,
    decode_params: DeviceBuffer, // 16 B: [token_id: i32, pos: i32, 0, 0]
    hidden: DeviceBuffer,
    x_norm: DeviceBuffer,
    x_q8: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn_out: DeviceBuffer,
    branch: DeviceBuffer,
    ffn_gate: DeviceBuffer,
    ffn_up: DeviceBuffer,
    ffn_q8: DeviceBuffer,
    part_m: DeviceBuffer,
    part_l: DeviceBuffer,
    part_o: DeviceBuffer,
    logits: DeviceBuffer,
    groups: DeviceBuffer,
    out_id: DeviceBuffer,
    // MoE-only buffers (allocated only when cfg.is_moe())
    moe_scores: Option<DeviceBuffer>,
    moe_ids: Option<DeviceBuffer>,
    moe_w: Option<DeviceBuffer>,
    moe_gate: Option<DeviceBuffer>,
    moe_up: Option<DeviceBuffer>,
    moe_down: Option<DeviceBuffer>,
    moe_q8: Option<DeviceBuffer>,
    moe_grouped_x_q8: Option<DeviceBuffer>,
    moe_bucket_tok: Option<DeviceBuffer>,
    moe_bucket_exp: Option<DeviceBuffer>,
    moe_inv_slot: Option<DeviceBuffer>,
    moe_tasks: Option<DeviceBuffer>,
    moe_n_tasks: Option<DeviceBuffer>,
    // MLA-only buffers (allocated only when cfg.is_mla)
    mla_q_a: Option<DeviceBuffer>,
    mla_q_a_q8: Option<DeviceBuffer>,
    mla_kv_cmpr_pe: Option<DeviceBuffer>,
    mla_kv_cmpr_q8: Option<DeviceBuffer>,
    mla_kv_b_out: Option<DeviceBuffer>,
    mla_q_nope_q8: Option<DeviceBuffer>,
    mla_q_mla: Option<DeviceBuffer>,
    mla_latent: Option<DeviceBuffer>,
    mla_latent_q8: Option<DeviceBuffer>,
}

pub(crate) struct StdEngine {
    pub cfg: StdConfig,
    pub max_pos: usize,
    pub load_ms: f64,
    prefill_chunk: usize,
    fast_kernels_enabled: bool,
    prefill_fast_attn: bool,
    hip_graph_enabled: bool,
    wmma_enabled: bool,
    _module: LoadedModule,
    funcs: BTreeMap<&'static str, Ptr>,
    fast: FastKernelSet,
    wmma: Option<StdWmmaGemm>,
    _weight_shards: Vec<DeviceBuffer>,
    inv_freq: DeviceBuffer,
    inv_freq_swa: Option<DeviceBuffer>,
    token_embd: WeightMat,
    output_norm: Ptr,
    output: WeightMat,
    layers: Vec<StdLayer>,
    scratch: StdScratch,
    kv: StdKvCache,
    prefix_pool: StdPrefixPool,
    pinned_params: RefCell<PinnedBox<[i32; 4]>>,
    pinned_out_id: RefCell<PinnedBox<i32>>,
    decode_graphs: RefCell<BTreeMap<(usize, bool), CapturedGraph>>,
    // Keep `hip` LAST so all device buffers, pinned boxes, graphs, and modules drop before `hipStreamDestroy`.
    hip: QwenHip,
}

fn choose_splits(len: usize) -> usize {
    if len <= 128 {
        1
    } else if len <= 1024 {
        8
    } else if len <= 8192 {
        16
    } else if len <= 32768 {
        32
    } else {
        MAX_SPLITS
    }
}

impl StdEngine {
    pub(crate) fn load(runtime_bin: &Path, model_path: &Path, max_pos: usize) -> Result<Self> {
        let t0 = Instant::now();
        let shard_paths: Vec<PathBuf> = crate::compat::resolve_shard_paths_pub(model_path)
            .unwrap_or_else(|| vec![model_path.to_path_buf()]);
        let files: Vec<crate::gguf::Model> = if shard_paths.len() > 1 {
            Shards::open(&shard_paths)?.files
        } else {
            vec![crate::gguf::Model::open_any(model_path)?]
        };
        let primary = &files[0];
        let cfg = StdConfig::from_gguf_files_ctx(&files, Some(max_pos))?;
        crate::startup::add("gguf_open_ms", t0.elapsed());

        let hip = crate::startup::timed("hip_init_ms", || QwenHip::new(runtime_bin, true))?;
        let _ = hip.compat_kernels()?;

        let w_start = Instant::now();
        let mut weight_shards = Vec::with_capacity(files.len());
        let mut shard_bases: Vec<(u64, Ptr)> = Vec::with_capacity(files.len());
        let mut total_weight_bytes = 0usize;
        for f in &files {
            let (path, start, region) = f.tensor_region_source()?;
            let buf = hip.upload_file_region(path, start, region.len())?;
            let base_ptr = buf.ptr();
            total_weight_bytes += region.len();
            weight_shards.push(buf);
            shard_bases.push((start, base_ptr));
        }
        crate::startup::add("weight_transfer_ms", w_start.elapsed());

        let resolve_tensor = |name: &str, expect_dims: &[usize], allowed: &[u32]| -> Result<(Ptr, i32, usize)> {
            let (si, owner) = files
                .iter()
                .enumerate()
                .find(|(_, f)| f.tensors.contains_key(name))
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let t = owner.info(name)?;
            if !expect_dims.is_empty() && t.dims != expect_dims {
                return Err(format!(
                    "{name}: dims {:?} != expected {:?}",
                    t.dims, expect_dims
                )
                .into());
            }
            if !allowed.contains(&t.format) {
                return Err(format!("{name}: unsupported quant format {}", t.format).into());
            }
            let (start, base_ptr) = shard_bases[si];
            let off = usize::try_from(t.offset - start)?;
            let ptr = unsafe { base_ptr.cast::<u8>().add(off).cast::<c_void>() };
            Ok((ptr, t.format as i32, t.byte_len()?))
        };
        let has_any = |name: &str| files.iter().any(|f| f.tensors.contains_key(name));
        let resolve_opt = |name: &str, expect_dims: &[usize], allowed: &[u32]| -> Result<Option<(Ptr, i32, usize)>> {
            if !has_any(name) {
                return Ok(None);
            }
            Ok(Some(resolve_tensor(name, expect_dims, allowed)?))
        };
        let _ = primary;

        let any = crate::compat::COMPAT_ANY_TYPES;
        let d = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let o_in_dim = cfg.o_in_dim();
        let kv_dim = cfg.kv_dim();

        let (te_ptr, te_fmt, _) = resolve_tensor("token_embd.weight", &[d, cfg.vocab], any)?;
        let token_embd = WeightMat { ptr: te_ptr, fmt: te_fmt, expert_stride: 0 };
        let (output_norm, _, _) = resolve_tensor("output_norm.weight", &[d], &[0])?;
        let output = if cfg.tied_embeddings {
            WeightMat { ptr: te_ptr, fmt: te_fmt, expert_stride: 0 }
        } else {
            let (op, of, _) = resolve_tensor("output.weight", &[d, cfg.vocab], any)?;
            WeightMat { ptr: op, fmt: of, expert_stride: 0 }
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let (attn_norm, _, _) = resolve_tensor(&p("attn_norm.weight"), &[d], &[0])?;
            let (attn_post_norm, ffn_norm, ffn_post_norm) = if cfg.pre_ffn_from_post_attn {
                let (fn_p, _, _) = resolve_tensor(&p("post_attention_norm.weight"), &[d], &[0])?;
                (None, fn_p, None)
            } else {
                let apn = match resolve_opt(&p("post_attention_norm.weight"), &[d], &[0])? {
                    Some(x) => Some(x.0),
                    None => resolve_opt(&p("attn_post_norm.weight"), &[d], &[0])?.map(|x| x.0),
                };
                let (fn_p, _, _) = resolve_tensor(&p("ffn_norm.weight"), &[d], &[0])?;
                let fpn = match resolve_opt(&p("post_ffw_norm.weight"), &[d], &[0])? {
                    Some(x) => Some(x.0),
                    None => resolve_opt(&p("ffn_post_norm.weight"), &[d], &[0])?.map(|x| x.0),
                };
                (apn, fn_p, fpn)
            };
            let attn = if cfg.is_mla {
                let (q_a, q_direct) = if cfg.q_lora_rank > 0 {
                    let (qap, qaf, _) = resolve_tensor(&p("attn_q_a.weight"), &[d, cfg.q_lora_rank], any)?;
                    let (qan, _, _) = resolve_tensor(&p("attn_q_a_norm.weight"), &[cfg.q_lora_rank], &[0])?;
                    let (qbp, qbf, _) = resolve_tensor(&p("attn_q_b.weight"), &[cfg.q_lora_rank, q_dim], any)?;
                    (
                        Some((
                            WeightMat { ptr: qap, fmt: qaf, expert_stride: 0 },
                            qan,
                            WeightMat { ptr: qbp, fmt: qbf, expert_stride: 0 },
                        )),
                        None,
                    )
                } else {
                    let (qp, qf, _) = resolve_tensor(&p("attn_q.weight"), &[d, q_dim], any)?;
                    (None, Some(WeightMat { ptr: qp, fmt: qf, expert_stride: 0 }))
                };
                let (kvap, kvaf, _) = resolve_tensor(&p("attn_kv_a_mqa.weight"), &[d, cfg.kv_lora_rank + cfg.rope_dim], any)?;
                let (kvan, _, _) = resolve_tensor(&p("attn_kv_a_norm.weight"), &[cfg.kv_lora_rank], &[0])?;
                if cfg.is_mla_absorbed {
                    let (kbp, kbf, kbb) = resolve_tensor(&p("attn_k_b.weight"), &[cfg.qk_nope_dim, cfg.kv_lora_rank, cfg.n_head], any)?;
                    let (vbp, vbf, vbb) = resolve_tensor(&p("attn_v_b.weight"), &[cfg.kv_lora_rank, cfg.v_head_dim, cfg.n_head], any)?;
                    AttnWeights::MlaAbsorbed {
                        q_a,
                        q_direct,
                        kv_a_mqa: WeightMat { ptr: kvap, fmt: kvaf, expert_stride: 0 },
                        kv_a_norm: kvan,
                        k_b: WeightMat { ptr: kbp, fmt: kbf, expert_stride: i32::try_from(kbb / cfg.n_head)? },
                        v_b: WeightMat { ptr: vbp, fmt: vbf, expert_stride: i32::try_from(vbb / cfg.n_head)? },
                    }
                } else {
                    let (kvbp, kvbf, _) = resolve_tensor(
                        &p("attn_kv_b.weight"),
                        &[cfg.kv_lora_rank, cfg.n_head * (cfg.qk_nope_dim + cfg.v_head_dim)],
                        any,
                    )?;
                    AttnWeights::MlaLegacy {
                        q_a,
                        q_direct,
                        kv_a_mqa: WeightMat { ptr: kvap, fmt: kvaf, expert_stride: 0 },
                        kv_a_norm: kvan,
                        kv_b: WeightMat { ptr: kvbp, fmt: kvbf, expert_stride: 0 },
                    }
                }
            } else {
                let (qp, qf, kp, kf, vp, vf, q_bias, k_bias, v_bias) = if has_any(&p("attn_qkv.weight")) {
                    let total_rows = q_dim + 2 * kv_dim;
                    let (base, fmt, total_bytes) = resolve_tensor(&p("attn_qkv.weight"), &[d, total_rows], any)?;
                    let row_bytes = total_bytes / total_rows;
                    let kp = unsafe { base.cast::<u8>().add(q_dim * row_bytes).cast::<c_void>() };
                    let vp = unsafe { base.cast::<u8>().add((q_dim + kv_dim) * row_bytes).cast::<c_void>() };
                    let (qb, kb, vb) = if let Some((b_base, _, _)) = resolve_opt(&p("attn_qkv.bias"), &[total_rows], &[0])? {
                        let kb = unsafe { b_base.cast::<u8>().add(q_dim * 4).cast::<c_void>() };
                        let vb = unsafe { b_base.cast::<u8>().add((q_dim + kv_dim) * 4).cast::<c_void>() };
                        (Some(b_base), Some(kb), Some(vb))
                    } else {
                        (
                            resolve_opt(&p("attn_q.bias"), &[q_dim], &[0])?.map(|x| x.0),
                            resolve_opt(&p("attn_k.bias"), &[kv_dim], &[0])?.map(|x| x.0),
                            resolve_opt(&p("attn_v.bias"), &[kv_dim], &[0])?.map(|x| x.0),
                        )
                    };
                    (base, fmt, kp, fmt, vp, fmt, qb, kb, vb)
                } else {
                    let (qp, qf, _) = resolve_tensor(&p("attn_q.weight"), &[d, q_dim], any)?;
                    let (kp, kf, _) = resolve_tensor(&p("attn_k.weight"), &[d, kv_dim], any)?;
                    let (vp, vf, _) = resolve_tensor(&p("attn_v.weight"), &[d, kv_dim], any)?;
                    let qb = resolve_opt(&p("attn_q.bias"), &[q_dim], &[0])?.map(|x| x.0);
                    let kb = resolve_opt(&p("attn_k.bias"), &[kv_dim], &[0])?.map(|x| x.0);
                    let vb = resolve_opt(&p("attn_v.bias"), &[kv_dim], &[0])?.map(|x| x.0);
                    (qp, qf, kp, kf, vp, vf, qb, kb, vb)
                };
                let q_norm = resolve_opt(&p("attn_q_norm.weight"), &[cfg.head_dim], &[0])?.map(|x| x.0);
                let k_norm = resolve_opt(&p("attn_k_norm.weight"), &[cfg.head_dim], &[0])?.map(|x| x.0);
                AttnWeights::Standard {
                    attn_q: WeightMat { ptr: qp, fmt: qf, expert_stride: 0 },
                    attn_k: WeightMat { ptr: kp, fmt: kf, expert_stride: 0 },
                    attn_v: WeightMat { ptr: vp, fmt: vf, expert_stride: 0 },
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                }
            };
            let (op, of, _) = resolve_tensor(&p("attn_output.weight"), &[o_in_dim, d], any)?;
            let o_bias = resolve_opt(&p("attn_output.bias"), &[d], &[0])?.map(|x| x.0);
            let attn_sinks = resolve_opt(&p("attn_sinks.weight"), &[cfg.n_head], &[0])?.map(|x| x.0);

            let ffn = if cfg.is_layer_moe(i) {
                let (router, _, _) = resolve_tensor(&p("ffn_gate_inp.weight"), &[d, cfg.n_expert], &[0])?;
                let router_bias = resolve_opt(&p("ffn_gate_inp.bias"), &[cfg.n_expert], &[0])?.map(|x| x.0);
                let exp_probs_b = resolve_opt(&p("exp_probs_b.bias"), &[cfg.n_expert], &[0])?.map(|x| x.0);
                let (gp, gf, gb) = resolve_tensor(&p("ffn_gate_exps.weight"), &[d, cfg.ff_exp, cfg.n_expert], any)?;
                let (up, uf, ub) = resolve_tensor(&p("ffn_up_exps.weight"), &[d, cfg.ff_exp, cfg.n_expert], any)?;
                let (dp, df, db) = resolve_tensor(&p("ffn_down_exps.weight"), &[cfg.ff_exp, d, cfg.n_expert], any)?;
                let gate_exps_bias = resolve_opt(&p("ffn_gate_exps.bias"), &[cfg.ff_exp, cfg.n_expert], &[0])?.map(|x| x.0);
                let up_exps_bias = resolve_opt(&p("ffn_up_exps.bias"), &[cfg.ff_exp, cfg.n_expert], &[0])?.map(|x| x.0);
                let down_exps_bias = resolve_opt(&p("ffn_down_exps.bias"), &[d, cfg.n_expert], &[0])?.map(|x| x.0);
                let shared_gate_inp = if has_any(&p("ffn_gate_inp_shexp.weight")) {
                    // Accept both [d] and [d, 1] (Qwen2-MoE / Qwen3-MoE GGUF variants)
                    Some(resolve_tensor(&p("ffn_gate_inp_shexp.weight"), &[], &[0])?.0)
                } else {
                    None
                };
                let shared = if cfg.ff_shared > 0 && has_any(&p("ffn_gate_shexp.weight")) {
                    let (sgp, sgf, _) = resolve_tensor(&p("ffn_gate_shexp.weight"), &[d, cfg.ff_shared], any)?;
                    let (sup, suf, _) = resolve_tensor(&p("ffn_up_shexp.weight"), &[d, cfg.ff_shared], any)?;
                    let (sdp, sdf, _) = resolve_tensor(&p("ffn_down_shexp.weight"), &[cfg.ff_shared, d], any)?;
                    Some((
                        WeightMat { ptr: sgp, fmt: sgf, expert_stride: 0 },
                        WeightMat { ptr: sup, fmt: suf, expert_stride: 0 },
                        WeightMat { ptr: sdp, fmt: sdf, expert_stride: 0 },
                    ))
                } else {
                    None
                };
                FfnWeights::Moe {
                    router,
                    router_bias,
                    exp_probs_b,
                    gate_exps: WeightMat { ptr: gp, fmt: gf, expert_stride: i32::try_from(gb / cfg.n_expert)? },
                    up_exps: WeightMat { ptr: up, fmt: uf, expert_stride: i32::try_from(ub / cfg.n_expert)? },
                    down_exps: WeightMat { ptr: dp, fmt: df, expert_stride: i32::try_from(db / cfg.n_expert)? },
                    gate_exps_bias,
                    up_exps_bias,
                    down_exps_bias,
                    shared_gate_inp,
                    shared,
                }
            } else {
                let (gp, gf, up, uf) = if !has_any(&p("ffn_gate.weight")) {
                    // Zero-copy split of fused Phi-3/4 `ffn_up.weight` [d, 2*ff] into gate [0..ff) and up [ff..2*ff)
                    let (base, fmt, total_bytes) = resolve_tensor(&p("ffn_up.weight"), &[d, 2 * cfg.ff], any)?;
                    let half_bytes = total_bytes / 2;
                    let up = unsafe { base.cast::<u8>().add(half_bytes).cast::<c_void>() };
                    (base, fmt, up, fmt)
                } else {
                    let (gp, gf, _) = resolve_tensor(&p("ffn_gate.weight"), &[d, cfg.ff], any)?;
                    let (up, uf, _) = resolve_tensor(&p("ffn_up.weight"), &[d, cfg.ff], any)?;
                    (gp, gf, up, uf)
                };
                let (dp, df, _) = resolve_tensor(&p("ffn_down.weight"), &[cfg.ff, d], any)?;
                FfnWeights::Dense {
                    gate: WeightMat { ptr: gp, fmt: gf, expert_stride: 0 },
                    up: WeightMat { ptr: up, fmt: uf, expert_stride: 0 },
                    down: WeightMat { ptr: dp, fmt: df, expert_stride: 0 },
                }
            };

            layers.push(StdLayer {
                attn_norm,
                attn_post_norm,
                ffn_norm,
                ffn_post_norm,
                attn,
                attn_o: WeightMat { ptr: op, fmt: of, expert_stride: 0 },
                o_bias,
                attn_sinks,
                is_swa: cfg.swa_pattern.get(i).copied().unwrap_or(false),
                ffn,
            });
        }

        let inv_freq = hip.alloc(cfg.inv_freq.len() * 4)?;
        let inv_bytes = unsafe {
            std::slice::from_raw_parts(cfg.inv_freq.as_ptr().cast::<u8>(), cfg.inv_freq.len() * 4)
        };
        hip.copy_h2d_sync(inv_freq.ptr(), inv_bytes)?;
        let inv_freq_swa = if let Some(ref swa_f) = cfg.inv_freq_swa {
            let buf = hip.alloc(swa_f.len() * 4)?;
            let b = unsafe { std::slice::from_raw_parts(swa_f.as_ptr().cast::<u8>(), swa_f.len() * 4) };
            hip.copy_h2d_sync(buf.ptr(), b)?;
            Some(buf)
        } else {
            None
        };

        let module = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("std-transformer"))?;
        let mut funcs = BTreeMap::new();
        for name in [
            "std_scale_inplace",
            "std_rms_norm_residual_add",
            "std_logit_softcap",
            "std_rms_norm_pack",
            "std_pack_q8_fast",
            "std_add_bias",
            "std_qk_norm_rope_kv",
            "std_qk_norm_rope_kv_dev",
            "std_gqa_decode_split_kv",
            "std_gqa_decode_split_kv_dev",
            "std_gqa_decode_split_kv_hd64_dev",
            "std_gqa_decode_split_kv_hd128_dev",
            "std_gqa_decode_split_kv_hd256_dev",
            "std_gqa_decode_combine",
            "std_gqa_decode_combine_pack",
            "std_gqa_prefill",
            "std_gqa_prefill_tile4",
            "std_gqa_prefill_w32_hd64",
            "std_gqa_prefill_w32_hd128",
            "std_gqa_prefill_w32_hd256",
            "std_swiglu_pack",
            "std_add_expert_bias",
            "std_residual_add",
            "std_moe_merge_inplace",
            "std_router_gemv",
            "std_router_select_topk",
            "std_router_topk",
            "std_router_gemv_batch",
            "std_router_select_topk_batch",
            "std_moe_group_tasks",
            "std_moe_gather_q8",
            "std_moe_scatter_add_batch",
            "std_moe_shared_add_batch",
            "std_mla_prep_kv_absorbed_dev",
            "std_mla_legacy_norm_rope_dev",
            "std_mla_legacy_scatter_kv_dev",
            "std_mla_prep_kv_absorbed_batch",
            "std_mla_legacy_norm_rope_batch",
            "std_mla_legacy_scatter_kv_batch",
            "std_asym_gqa_decode_split_kv_dev",
            "std_asym_gqa_decode_combine_pack",
            "std_asym_gqa_prefill_tile4",
            "std_mla_absorbed_prefill_w32_576",
            "std_argmax_pass1",
            "std_argmax_pass2",
        ] {
            funcs.insert(name, module.func(&CString::new(name)?)?);
        }
        let load_fast_arr = |prefix: &str| -> Result<[Ptr; 8]> {
            let mut arr = [ptr::null_mut(); 8];
            for (i, suffix) in FAST_FMT_NAMES.iter().enumerate() {
                let sym = format!("{prefix}_{suffix}");
                arr[i] = module.func(&CString::new(sym)?)?;
            }
            Ok(arr)
        };
        let fast = FastKernelSet {
            proj_m1: load_fast_arr("std_fast_proj_m1")?,
            proj_tile4: load_fast_arr("std_fast_proj_tile4")?,
            qkv_m1: load_fast_arr("std_fast_qkv_m1")?,
            ffn_gu_m1: load_fast_arr("std_fast_ffn_gu_m1")?,
            moe_gu_m1: load_fast_arr("std_fast_moe_gu_m1")?,
            moe_down_accum_m1: load_fast_arr("std_fast_moe_down_accum_m1")?,
            batched_proj_m1: load_fast_arr("std_fast_batched_proj_m1")?,
            batched_proj_tile4: load_fast_arr("std_fast_batched_proj_tile4")?,
            moe_grouped_gu: load_fast_arr("std_fast_moe_grouped_gu")?,
            moe_grouped_down: load_fast_arr("std_fast_moe_grouped_down")?,
        };
        let fast_kernels_enabled = std::env::var("STD_FAST_KERNELS").as_deref() != Ok("0");
        let prefill_fast_attn = std::env::var("STD_PREFILL_FAST_ATTN").as_deref() != Ok("0");
        let hip_graph_enabled = std::env::var("STD_HIP_GRAPH").as_deref() != Ok("0");

        let default_chunk = if cfg.is_moe() || cfg.is_mla {
            PREFILL_CHUNK_MOE
        } else {
            PREFILL_CHUNK_DENSE
        };
        let chunk = std::env::var("STD_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|c| c.clamp(1, 512))
            .unwrap_or(default_chunk);
        let ff_max = cfg.ff.max(cfg.ff_exp).max(cfg.ff_shared).max(32);
        let q8_max = d.max(q_dim).max(o_in_dim).max(ff_max);
        let wmma = if fast_kernels_enabled && chunk >= WMMA_MIN_M {
            StdWmmaGemm::try_new(&hip, chunk, q8_max)?
        } else {
            None
        };
        let wmma_enabled = wmma.is_some();
        let moe_slots = cfg.top_k + usize::from(cfg.ff_shared > 0);
        let moe_assign_max = chunk * cfg.top_k.max(1);
        let ff_exp_safe = cfg.ff_exp.max(32);
        let kv_buf_elems = if cfg.is_mla { 32 } else { chunk * kv_dim };
        let scratch = StdScratch {
            tokens_dev: hip.alloc(chunk * 4)?,
            decode_params: hip.alloc(16)?,
            hidden: hip.alloc(chunk * d * 4)?,
            x_norm: hip.alloc(chunk * d * 4)?,
            x_q8: hip.alloc(chunk * (q8_max / 32) * Q8_BLOCK_BYTES)?,
            q: hip.alloc(chunk * q_dim * 4)?,
            k: hip.alloc(kv_buf_elems * 4)?,
            v: hip.alloc(kv_buf_elems * 4)?,
            attn_out: hip.alloc(chunk * o_in_dim * 4)?,
            branch: hip.alloc(chunk * d * 4)?,
            ffn_gate: hip.alloc(chunk * ff_max * 4)?,
            ffn_up: hip.alloc(chunk * ff_max * 4)?,
            ffn_q8: hip.alloc(chunk * (ff_max / 32) * Q8_BLOCK_BYTES)?,
            part_m: hip.alloc(cfg.n_head * MAX_SPLITS * 4)?,
            part_l: hip.alloc(cfg.n_head * MAX_SPLITS * 4)?,
            part_o: hip.alloc(cfg.n_head * MAX_SPLITS * cfg.kv_v_dim() * 4)?,
            logits: hip.alloc(cfg.vocab * 4)?,
            groups: hip.alloc(256 * 8)?,
            out_id: hip.alloc(4)?,
            moe_scores: cfg.is_moe().then(|| hip.alloc(chunk * cfg.n_expert.max(4) * 4)).transpose()?,
            moe_ids: cfg.is_moe().then(|| hip.alloc(moe_assign_max * 4)).transpose()?,
            moe_w: cfg.is_moe().then(|| hip.alloc(chunk * moe_slots * 4)).transpose()?,
            moe_gate: cfg.is_moe().then(|| hip.alloc(moe_assign_max * ff_exp_safe * 4)).transpose()?,
            moe_up: cfg.is_moe().then(|| hip.alloc(moe_assign_max * ff_exp_safe * 4)).transpose()?,
            moe_down: cfg.is_moe().then(|| hip.alloc(moe_assign_max * d * 4)).transpose()?,
            moe_q8: cfg
                .is_moe()
                .then(|| hip.alloc(moe_assign_max * (ff_exp_safe / 32) * Q8_BLOCK_BYTES))
                .transpose()?,
            moe_grouped_x_q8: cfg
                .is_moe()
                .then(|| hip.alloc(moe_assign_max * (d / 32) * Q8_BLOCK_BYTES))
                .transpose()?,
            moe_bucket_tok: cfg.is_moe().then(|| hip.alloc(moe_assign_max * 4)).transpose()?,
            moe_bucket_exp: cfg.is_moe().then(|| hip.alloc(moe_assign_max * 4)).transpose()?,
            moe_inv_slot: cfg.is_moe().then(|| hip.alloc(moe_assign_max * 4)).transpose()?,
            moe_tasks: cfg.is_moe().then(|| hip.alloc(moe_assign_max * 16)).transpose()?,
            moe_n_tasks: cfg.is_moe().then(|| hip.alloc(16)).transpose()?,
            mla_q_a: (cfg.is_mla && cfg.q_lora_rank > 0)
                .then(|| hip.alloc(chunk * cfg.q_lora_rank * 4))
                .transpose()?,
            mla_q_a_q8: (cfg.is_mla && cfg.q_lora_rank > 0)
                .then(|| hip.alloc(chunk * (cfg.q_lora_rank / 32) * Q8_BLOCK_BYTES))
                .transpose()?,
            mla_kv_cmpr_pe: cfg
                .is_mla
                .then(|| hip.alloc(chunk * (cfg.kv_lora_rank + cfg.rope_dim) * 4))
                .transpose()?,
            mla_kv_cmpr_q8: (cfg.is_mla && !cfg.is_mla_absorbed)
                .then(|| hip.alloc(chunk * (cfg.kv_lora_rank / 32) * Q8_BLOCK_BYTES))
                .transpose()?,
            mla_kv_b_out: (cfg.is_mla && !cfg.is_mla_absorbed)
                .then(|| hip.alloc(chunk * cfg.n_head * (cfg.qk_nope_dim + cfg.v_head_dim) * 4))
                .transpose()?,
            mla_q_nope_q8: cfg
                .is_mla_absorbed
                .then(|| hip.alloc(chunk * cfg.n_head * (cfg.qk_nope_dim / 32) * Q8_BLOCK_BYTES))
                .transpose()?,
            mla_q_mla: cfg
                .is_mla_absorbed
                .then(|| hip.alloc(chunk * cfg.n_head * (cfg.kv_lora_rank + cfg.rope_dim) * 4))
                .transpose()?,
            mla_latent: cfg
                .is_mla_absorbed
                .then(|| hip.alloc(chunk * cfg.n_head * cfg.kv_lora_rank * 4))
                .transpose()?,
            mla_latent_q8: cfg
                .is_mla_absorbed
                .then(|| hip.alloc(chunk * cfg.n_head * (cfg.kv_lora_rank / 32) * Q8_BLOCK_BYTES))
                .transpose()?,
        };
        let kv = StdKvCache::new(&hip, &cfg, max_pos)?;
        let prefix_pool = StdPrefixPool::from_env(None);
        let pinned_params = RefCell::new(PinnedBox::new(&hip.api, [0i32; 4])?);
        let pinned_out_id = RefCell::new(PinnedBox::new(&hip.api, 0i32)?);
        hip.sync()?;

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "STD_TRANSFORMER loaded arch={} layers={} d={} heads={}/{} hd={} moe={}x{} tied={} weights={:.3} GiB ctx={} chunk={} wmma={} fast={} graph={} load_ms={:.1}",
            cfg.arch,
            cfg.n_layer,
            cfg.n_embd,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
            cfg.n_expert,
            cfg.top_k,
            cfg.tied_embeddings,
            total_weight_bytes as f64 / (1u64 << 30) as f64,
            max_pos,
            chunk,
            wmma_enabled,
            fast_kernels_enabled,
            hip_graph_enabled,
            load_ms,
        );

        Ok(Self {
            cfg,
            max_pos,
            load_ms,
            prefill_chunk: chunk,
            fast_kernels_enabled,
            prefill_fast_attn,
            hip_graph_enabled,
            wmma_enabled,
            _module: module,
            funcs,
            fast,
            wmma,
            _weight_shards: weight_shards,
            inv_freq,
            inv_freq_swa,
            token_embd,
            output_norm,
            output,
            layers,
            scratch,
            kv,
            prefix_pool,
            pinned_params,
            pinned_out_id,
            decode_graphs: RefCell::new(BTreeMap::new()),
            hip,
        })
    }

    pub(crate) fn set_disk_cache(&mut self, disk: Option<KvDiskCache>) {
        self.prefix_pool.set_disk_cache(disk);
    }

    pub(crate) fn maybe_persist_active(&mut self) {
        self.prefix_pool.maybe_persist_active(&self.kv, &self.hip);
    }

    pub(crate) fn invalidate_active_cache(&mut self) {
        self.prefix_pool.invalidate_active(&mut self.kv);
    }

    fn launch_fn(&self, name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), args: &mut [Ptr]) -> Result<()> {
        let f = *self.funcs.get(name).ok_or_else(|| format!("missing std kernel {name}"))?;
        unsafe { self.hip.launch(f, grid, block, 0, self.hip.stream, args) }
    }

    /// Single matrix projection dispatch seam (Phase 8-B: gfx1100 Marlin/FP16 WMMA for `M >= 64`
    /// + 8-format `sudot4` Fast + `compat-quant` 20-format fallback).
    /// When `residual_inplace` is non-null, adds the result in-place to `residual_inplace` instead of writing `out`.
    fn proj_ex(
        &self,
        w: &WeightMat,
        x_q8: Ptr,
        out: Ptr,
        bias: Option<Ptr>,
        residual_inplace: Ptr,
        cols: usize,
        rows: usize,
        m: usize,
    ) -> Result<()> {
        if self.fast_kernels_enabled && self.wmma_enabled && m >= WMMA_MIN_M {
            if let Some(ref wg) = self.wmma {
                let is_marlin = matches!(w.fmt, 12 | 14) && cols % 256 == 0;
                let stripe_rows = if !is_marlin && cols > 0 {
                    ((wg.b_fp16.len() / (cols * 2)) / 128 * 128).min(rows)
                } else {
                    0
                };
                let is_fp16_gemm = !is_marlin
                    && matches!(w.fmt, 8 | 11 | 13 | 23)
                    && ((w.fmt == 8 && cols % 32 == 0) || cols % 256 == 0)
                    && rows % 128 == 0
                    && stripe_rows > 0;
                if (is_marlin || is_fp16_gemm) && wg.a_fp16.len() >= m * cols * 2 {
                    let mut xp = x_q8;
                    let mut ap = wg.a_fp16.ptr();
                    let mut tp = (m * cols / 8) as i32;
                    let mut in_args = [
                        ptr::addr_of_mut!(xp).cast(),
                        ptr::addr_of_mut!(ap).cast(),
                        ptr::addr_of_mut!(tp).cast(),
                    ];
                    unsafe {
                        self.hip.launch(
                            wg.gemm_input,
                            ((tp as u32).div_ceil(128), 1, 1),
                            (128, 1, 1),
                            0,
                            self.hip.stream,
                            &mut in_args,
                        )?;
                    }
                    let direct_res = bias.is_none() && !residual_inplace.is_null();
                    let dst = if direct_res {
                        residual_inplace
                    } else if residual_inplace.is_null() {
                        out
                    } else {
                        self.scratch.branch.ptr()
                    };

                    if is_marlin {
                        let pair = if w.fmt == 12 { wg.marlin_q4k } else { wg.marlin_q6k };
                        let grid = (rows.div_ceil(64) as u32, m.div_ceil(128) as u32, 1);
                        let mut wp = w.ptr;
                        let mut ap = wg.a_fp16.ptr();
                        let mut yp = dst;
                        let mut mi = m as i32;
                        let mut ni = rows as i32;
                        let mut ki = cols as i32;
                        let mut ldc = rows as i32;
                        let mut off = 0i32;
                        if direct_res {
                            let mut rp = residual_inplace;
                            let mut args = [
                                ptr::addr_of_mut!(wp).cast(),
                                ptr::addr_of_mut!(ap).cast(),
                                ptr::addr_of_mut!(yp).cast(),
                                ptr::addr_of_mut!(rp).cast(),
                                ptr::addr_of_mut!(mi).cast(),
                                ptr::addr_of_mut!(ni).cast(),
                                ptr::addr_of_mut!(ki).cast(),
                                ptr::addr_of_mut!(ldc).cast(),
                                ptr::addr_of_mut!(off).cast(),
                            ];
                            unsafe {
                                self.hip.launch(pair[1], grid, (128, 1, 1), 0, self.hip.stream, &mut args)?;
                            }
                        } else {
                            let mut args = [
                                ptr::addr_of_mut!(wp).cast(),
                                ptr::addr_of_mut!(ap).cast(),
                                ptr::addr_of_mut!(yp).cast(),
                                ptr::addr_of_mut!(mi).cast(),
                                ptr::addr_of_mut!(ni).cast(),
                                ptr::addr_of_mut!(ki).cast(),
                                ptr::addr_of_mut!(ldc).cast(),
                                ptr::addr_of_mut!(off).cast(),
                            ];
                            unsafe {
                                self.hip.launch(pair[0], grid, (128, 1, 1), 0, self.hip.stream, &mut args)?;
                            }
                        }
                    } else {
                        for start in (0..rows).step_by(stripe_rows) {
                            let cur_rows = stripe_rows.min(rows - start);
                            {
                                let mut wp = w.ptr;
                                let mut bp = wg.b_fp16.ptr();
                                let mut ki = cols as i32;
                                let mut si = start as i32;
                                let mut ri = cur_rows as i32;
                                let mut eargs = [
                                    ptr::addr_of_mut!(wp).cast(),
                                    ptr::addr_of_mut!(bp).cast(),
                                    ptr::addr_of_mut!(ki).cast(),
                                    ptr::addr_of_mut!(si).cast(),
                                    ptr::addr_of_mut!(ri).cast(),
                                ];
                                unsafe {
                                    self.hip.launch(
                                        wg.expand[w.fmt as usize],
                                        (((cur_rows * cols / 8).div_ceil(128)) as u32, 1, 1),
                                        (128, 1, 1),
                                        0,
                                        self.hip.stream,
                                        &mut eargs,
                                    )?;
                                }
                            }
                            let grid = (cur_rows.div_ceil(128) as u32, m.div_ceil(128) as u32, 1);
                            let mut ap = wg.a_fp16.ptr();
                            let mut bp = wg.b_fp16.ptr();
                            let mut yp = dst;
                            let mut mi = m as i32;
                            let mut ni = cur_rows as i32;
                            let mut ki = cols as i32;
                            let mut ldc = rows as i32;
                            let mut off = start as i32;
                            if direct_res {
                                let mut rp = residual_inplace;
                                let mut args = [
                                    ptr::addr_of_mut!(ap).cast(),
                                    ptr::addr_of_mut!(bp).cast(),
                                    ptr::addr_of_mut!(yp).cast(),
                                    ptr::addr_of_mut!(rp).cast(),
                                    ptr::addr_of_mut!(mi).cast(),
                                    ptr::addr_of_mut!(ni).cast(),
                                    ptr::addr_of_mut!(ki).cast(),
                                    ptr::addr_of_mut!(ldc).cast(),
                                    ptr::addr_of_mut!(off).cast(),
                                ];
                                unsafe {
                                    self.hip.launch(wg.product_128_res, grid, (128, 1, 1), 0, self.hip.stream, &mut args)?;
                                }
                            } else {
                                let mut args = [
                                    ptr::addr_of_mut!(ap).cast(),
                                    ptr::addr_of_mut!(bp).cast(),
                                    ptr::addr_of_mut!(yp).cast(),
                                    ptr::addr_of_mut!(mi).cast(),
                                    ptr::addr_of_mut!(ni).cast(),
                                    ptr::addr_of_mut!(ki).cast(),
                                    ptr::addr_of_mut!(ldc).cast(),
                                    ptr::addr_of_mut!(off).cast(),
                                ];
                                unsafe {
                                    self.hip.launch(wg.product_128, grid, (128, 1, 1), 0, self.hip.stream, &mut args)?;
                                }
                            }
                        }
                    }

                    if let Some(b) = bias {
                        let mut y = dst;
                        let mut bp = b;
                        let mut ni = rows as i32;
                        let mut bargs = [
                            ptr::addr_of_mut!(y).cast(),
                            ptr::addr_of_mut!(bp).cast(),
                            ptr::addr_of_mut!(ni).cast(),
                        ];
                        self.launch_fn("std_add_bias", (rows.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut bargs)?;
                    }
                    if !direct_res && !residual_inplace.is_null() {
                        let mut r = residual_inplace;
                        let mut b = dst;
                        let mut ni = rows as i32;
                        let mut rargs = [
                            ptr::addr_of_mut!(r).cast(),
                            ptr::addr_of_mut!(b).cast(),
                            ptr::addr_of_mut!(ni).cast(),
                        ];
                        self.launch_fn("std_residual_add", (rows.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut rargs)?;
                    }
                    return Ok(());
                }
            }
        }
        if self.fast_kernels_enabled {
            if let Some(fi) = fast_fmt_idx(w.fmt, cols) {
                let mut wp = w.ptr;
                let mut xp = x_q8;
                let mut op = out;
                let mut bp = bias.unwrap_or(ptr::null_mut());
                let mut rp = residual_inplace;
                let mut ci = cols as i32;
                let mut ri = rows as i32;
                if m == 1 {
                    let mut args = [
                        ptr::addr_of_mut!(wp).cast(),
                        ptr::addr_of_mut!(xp).cast(),
                        ptr::addr_of_mut!(op).cast(),
                        ptr::addr_of_mut!(bp).cast(),
                        ptr::addr_of_mut!(rp).cast(),
                        ptr::addr_of_mut!(ci).cast(),
                        ptr::addr_of_mut!(ri).cast(),
                    ];
                    return unsafe {
                        self.hip.launch(
                            self.fast.proj_m1[fi],
                            (rows.div_ceil(4) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            self.hip.stream,
                            &mut args,
                        )
                    };
                } else {
                    let mut mi = m as i32;
                    let mut args = [
                        ptr::addr_of_mut!(wp).cast(),
                        ptr::addr_of_mut!(xp).cast(),
                        ptr::addr_of_mut!(op).cast(),
                        ptr::addr_of_mut!(bp).cast(),
                        ptr::addr_of_mut!(rp).cast(),
                        ptr::addr_of_mut!(ci).cast(),
                        ptr::addr_of_mut!(ri).cast(),
                        ptr::addr_of_mut!(mi).cast(),
                    ];
                    return unsafe {
                        self.hip.launch(
                            self.fast.proj_tile4[fi],
                            (rows.div_ceil(4) as u32, m.div_ceil(4) as u32, 1),
                            (128, 1, 1),
                            0,
                            self.hip.stream,
                            &mut args,
                        )
                    };
                }
            }
        }
        // Fallback to compat-quant (handles all 19 formats & non-256-aligned dimensions)
        let ck = self.hip.compat_kernels()?;
        let dst = if residual_inplace.is_null() { out } else { self.scratch.branch.ptr() };
        let mut slots = [
            w.ptr as u64,
            w.fmt as u64,
            x_q8 as u64,
            dst as u64,
            cols as u64,
            rows as u64,
            0u64,
            0u64,
        ];
        let mut args = slots.each_mut().map(|v| ptr::addr_of_mut!(*v).cast::<c_void>());
        unsafe {
            self.hip.launch(
                ck.proj_any,
                (rows.div_ceil(4) as u32, m as u32, 1),
                (128, 1, 1),
                0,
                self.hip.stream,
                &mut args,
            )?;
        }
        if let Some(b) = bias {
            let mut y = dst;
            let mut bp = b;
            let mut ni = rows as i32;
            let mut bargs = [
                ptr::addr_of_mut!(y).cast(),
                ptr::addr_of_mut!(bp).cast(),
                ptr::addr_of_mut!(ni).cast(),
            ];
            self.launch_fn("std_add_bias", (rows.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut bargs)?;
        }
        if !residual_inplace.is_null() {
            let mut r = residual_inplace;
            let mut b = dst;
            let mut ni = rows as i32;
            let mut rargs = [
                ptr::addr_of_mut!(r).cast(),
                ptr::addr_of_mut!(b).cast(),
                ptr::addr_of_mut!(ni).cast(),
            ];
            self.launch_fn("std_residual_add", (rows.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut rargs)?;
        }
        Ok(())
    }

    fn proj(&self, w: &WeightMat, x_q8: Ptr, out: Ptr, cols: usize, rows: usize, m: usize, residual: Ptr) -> Result<()> {
        self.proj_ex(w, x_q8, out, None, residual, cols, rows, m)
    }

    fn pack_q8(&self, x: Ptr, out_q8: Ptr, cols: usize, m: usize) -> Result<()> {
        let mut xp = x;
        let mut qp = out_q8;
        let mut ci = cols as i32;
        let mut args = [
            ptr::addr_of_mut!(xp).cast(),
            ptr::addr_of_mut!(qp).cast(),
            ptr::addr_of_mut!(ci).cast(),
        ];
        self.launch_fn(
            "std_pack_q8_fast",
            ((cols / 32).div_ceil(32) as u32, m as u32, 1),
            (256, 1, 1),
            &mut args,
        )
    }

    fn moe_proj_slots(&self, w: &WeightMat, x_q8: Ptr, out: Ptr, cols: usize, rows: usize, ids: Ptr, down: bool, slots_count: usize) -> Result<()> {
        let ck = self.hip.compat_kernels()?;
        let mut slots = [
            w.ptr as u64,
            w.fmt as u64,
            x_q8 as u64,
            out as u64,
            cols as u64,
            rows as u64,
            ids as u64,
            u64::from(down),
            w.expert_stride as u64,
        ];
        let mut args = slots.each_mut().map(|v| ptr::addr_of_mut!(*v).cast::<c_void>());
        unsafe {
            self.hip.launch(
                ck.moe_any,
                (rows.div_ceil(4) as u32, 1, slots_count as u32),
                (128, 1, 1),
                0,
                self.hip.stream,
                &mut args,
            )
        }
    }

    fn moe_proj(&self, w: &WeightMat, x_q8: Ptr, out: Ptr, cols: usize, rows: usize, ids: Ptr, down: bool) -> Result<()> {
        self.moe_proj_slots(w, x_q8, out, cols, rows, ids, down, self.cfg.top_k)
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_proj_tile4(
        &self,
        w: &WeightMat,
        x_q8: Ptr,
        out: Ptr,
        cols: usize,
        rows: usize,
        m: usize,
        out_h_stride: usize,
        out_t_stride: usize,
        n_head: usize,
    ) -> Result<()> {
        if self.fast_kernels_enabled {
            if let Some(fi) = fast_fmt_idx(w.fmt, cols) {
                let mut wp = w.ptr;
                let mut xp = x_q8;
                let mut op = out;
                let mut ci = cols as i32;
                let mut ri = rows as i32;
                let mut mi = m as i32;
                let mut ws = w.expert_stride;
                let mut ohs = out_h_stride as i32;
                let mut ots = out_t_stride as i32;
                let mut args = [
                    ptr::addr_of_mut!(wp).cast(),
                    ptr::addr_of_mut!(xp).cast(),
                    ptr::addr_of_mut!(op).cast(),
                    ptr::addr_of_mut!(ci).cast(),
                    ptr::addr_of_mut!(ri).cast(),
                    ptr::addr_of_mut!(mi).cast(),
                    ptr::addr_of_mut!(ws).cast(),
                    ptr::addr_of_mut!(ohs).cast(),
                    ptr::addr_of_mut!(ots).cast(),
                ];
                return unsafe {
                    self.hip.launch(
                        self.fast.batched_proj_tile4[fi],
                        (rows.div_ceil(4) as u32, m.div_ceil(4) as u32, n_head as u32),
                        (128, 1, 1),
                        0,
                        self.hip.stream,
                        &mut args,
                    )
                };
            }
        }
        // Compat fallback for arbitrary quant formats
        let x_tok_bytes = (cols / 32) * Q8_BLOCK_BYTES;
        let w_stride = w.expert_stride as usize;
        for h in 0..n_head {
            let sub_w = WeightMat {
                ptr: unsafe { w.ptr.cast::<u8>().add(h * w_stride).cast::<c_void>() },
                fmt: w.fmt,
                expert_stride: 0,
            };
            for tok in 0..m {
                let sub_x = unsafe { x_q8.cast::<u8>().add((h * m + tok) * x_tok_bytes).cast::<c_void>() };
                let sub_o = unsafe {
                    out.cast::<u8>()
                        .add((h * out_h_stride + tok * out_t_stride) * 4)
                        .cast::<c_void>()
                };
                self.proj(&sub_w, sub_x, sub_o, cols, rows, 1, ptr::null_mut())?;
            }
        }
        Ok(())
    }

    fn batched_proj_m1(
        &self,
        w: &WeightMat,
        x_q8: Ptr,
        out: Ptr,
        cols: usize,
        rows: usize,
        out_stride: usize,
        n_head: usize,
    ) -> Result<()> {
        if self.fast_kernels_enabled {
            if let Some(fi) = fast_fmt_idx(w.fmt, cols) {
                let mut wp = w.ptr;
                let mut xp = x_q8;
                let mut op = out;
                let mut ci = cols as i32;
                let mut ri = rows as i32;
                let mut ws = w.expert_stride;
                let mut os = out_stride as i32;
                let mut args = [
                    ptr::addr_of_mut!(wp).cast(),
                    ptr::addr_of_mut!(xp).cast(),
                    ptr::addr_of_mut!(op).cast(),
                    ptr::addr_of_mut!(ci).cast(),
                    ptr::addr_of_mut!(ri).cast(),
                    ptr::addr_of_mut!(ws).cast(),
                    ptr::addr_of_mut!(os).cast(),
                ];
                return unsafe {
                    self.hip.launch(
                        self.fast.batched_proj_m1[fi],
                        (rows.div_ceil(4) as u32, 1, n_head as u32),
                        (128, 1, 1),
                        0,
                        self.hip.stream,
                        &mut args,
                    )
                };
            }
        }
        let x_stride = (cols / 32) * Q8_BLOCK_BYTES;
        let w_stride = w.expert_stride as usize;
        for h in 0..n_head {
            let sub_w = WeightMat {
                ptr: unsafe { w.ptr.cast::<u8>().add(h * w_stride).cast::<c_void>() },
                fmt: w.fmt,
                expert_stride: 0,
            };
            let sub_x = unsafe { x_q8.cast::<u8>().add(h * x_stride).cast::<c_void>() };
            let sub_o = unsafe { out.cast::<u8>().add(h * out_stride * 4).cast::<c_void>() };
            self.proj(&sub_w, sub_x, sub_o, cols, rows, 1, ptr::null_mut())?;
        }
        Ok(())
    }

    /// Record/execute a single `M = 1` decode step reading `(token_id, pos)` from `s.decode_params`.
    /// Shared identically by HIP Graph capture (`STD_HIP_GRAPH=1`) and eager replay (`STD_HIP_GRAPH=0`).
    fn forward_decode_m1_ops(&self, n_splits: usize, want_logits: bool, want_argmax: bool) -> Result<()> {
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.q_dim();
        let o_in_dim = self.cfg.o_in_dim();
        let kv_dim = self.cfg.kv_dim();
        let s = &self.scratch;
        let ck = self.hip.compat_kernels()?;
        let kq_scale = self.cfg.attn_scale;
        let eps = self.cfg.eps;
        let rope_style = self.cfg.rope_style as i32;
        let act_mode = self.cfg.act_mode;
        let softcap = self.cfg.attn_logit_softcap;

        // 1. Embedding lookup via device-side `decode_params[0]` (`token_id`)
        {
            let mut slots = [
                self.token_embd.ptr as u64,
                self.token_embd.fmt as u64,
                s.decode_params.ptr() as u64,
                s.hidden.ptr() as u64,
                d as u64,
                self.cfg.vocab as u64,
                1u64,
            ];
            let mut args = slots.each_mut().map(|v| ptr::addr_of_mut!(*v).cast::<c_void>());
            unsafe {
                self.hip.launch(ck.embed_any, ((d / 32) as u32, 1, 1), (32, 1, 1), 0, self.hip.stream, &mut args)?;
            }
            if (self.cfg.embd_scale - 1.0).abs() > 1e-6 {
                let mut hp = s.hidden.ptr();
                let mut sc = self.cfg.embd_scale;
                let mut di = d as i32;
                let mut args = [ptr::addr_of_mut!(hp).cast(), ptr::addr_of_mut!(sc).cast(), ptr::addr_of_mut!(di).cast()];
                self.launch_fn("std_scale_inplace", (d.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args)?;
            }
        }

        // 2. Transformer layers (M = 1)
        for (il, layer) in self.layers.iter().enumerate() {
            // Pre-Attention RMSNorm + 8-lane Q8_1 pack
            {
                let mut x = s.hidden.ptr();
                let mut w = layer.attn_norm;
                let mut xn: Ptr = ptr::null_mut();
                let mut q8 = s.x_q8.ptr();
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(x).cast(),
                    ptr::addr_of_mut!(w).cast(),
                    ptr::addr_of_mut!(xn).cast(),
                    ptr::addr_of_mut!(q8).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_pack", (1, 1, 1), (256, 1, 1), &mut args)?;
            }

            // Attention block: Standard GQA/MQA, Absorbed MLA, or Legacy Unabsorbed MLA
            let kc = self.kv.k_layer(il);
            let vc = self.kv.v_layer(il);
            let swa_win = if layer.is_swa { self.cfg.swa_window as i32 } else { 0i32 };
            match &layer.attn {
                AttnWeights::Standard {
                    attn_q,
                    attn_k,
                    attn_v,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                } => {
                    // Q / K / V projections + optional biases (1-launch fused when all 3 share a Fast quant)
                    let qkv_fused_fi = if self.fast_kernels_enabled
                        && attn_q.fmt == attn_k.fmt
                        && attn_q.fmt == attn_v.fmt
                    {
                        fast_fmt_idx(attn_q.fmt, d)
                    } else {
                        None
                    };
                    if let Some(fi) = qkv_fused_fi {
                        let mut wq = attn_q.ptr;
                        let mut wk = attn_k.ptr;
                        let mut wv = attn_v.ptr;
                        let mut bq = q_bias.unwrap_or(ptr::null_mut());
                        let mut bk = k_bias.unwrap_or(ptr::null_mut());
                        let mut bv = v_bias.unwrap_or(ptr::null_mut());
                        let mut xp = s.x_q8.ptr();
                        let mut yq = s.q.ptr();
                        let mut yk = s.k.ptr();
                        let mut yv = s.v.ptr();
                        let mut ci = d as i32;
                        let mut qdi = q_dim as i32;
                        let mut kvdi = kv_dim as i32;
                        let mut args = [
                            ptr::addr_of_mut!(wq).cast(),
                            ptr::addr_of_mut!(wk).cast(),
                            ptr::addr_of_mut!(wv).cast(),
                            ptr::addr_of_mut!(bq).cast(),
                            ptr::addr_of_mut!(bk).cast(),
                            ptr::addr_of_mut!(bv).cast(),
                            ptr::addr_of_mut!(xp).cast(),
                            ptr::addr_of_mut!(yq).cast(),
                            ptr::addr_of_mut!(yk).cast(),
                            ptr::addr_of_mut!(yv).cast(),
                            ptr::addr_of_mut!(ci).cast(),
                            ptr::addr_of_mut!(qdi).cast(),
                            ptr::addr_of_mut!(kvdi).cast(),
                        ];
                        let total_rows = q_dim + 2 * kv_dim;
                        unsafe {
                            self.hip.launch(
                                self.fast.qkv_m1[fi],
                                (total_rows.div_ceil(4) as u32, 1, 1),
                                (128, 1, 1),
                                0,
                                self.hip.stream,
                                &mut args,
                            )?;
                        }
                    } else {
                        self.proj_ex(attn_q, s.x_q8.ptr(), s.q.ptr(), *q_bias, ptr::null_mut(), d, q_dim, 1)?;
                        self.proj_ex(attn_k, s.x_q8.ptr(), s.k.ptr(), *k_bias, ptr::null_mut(), d, kv_dim, 1)?;
                        self.proj_ex(attn_v, s.x_q8.ptr(), s.v.ptr(), *v_bias, ptr::null_mut(), d, kv_dim, 1)?;
                    }

                    // Optional QK-Norm + RoPE + FP16 KV cache store (device-side pos, dual-freq/YaRN/temp-scale)
                    {
                        let mut qp = s.q.ptr();
                        let mut kp = s.k.ptr();
                        let mut vp = s.v.ptr();
                        let mut qn = q_norm.unwrap_or(ptr::null_mut());
                        let mut kn = k_norm.unwrap_or(ptr::null_mut());
                        let use_swa_rope = layer.is_swa && self.inv_freq_swa.is_some();
                        let mut inv = if use_swa_rope {
                            self.inv_freq_swa.as_ref().unwrap().ptr()
                        } else {
                            self.inv_freq.ptr()
                        };
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut nh = self.cfg.n_head as i32;
                        let mut nkv = self.cfg.n_head_kv as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut rd = self.cfg.rope_dim as i32;
                        let mut rs = rope_style;
                        let mut pp = s.decode_params.ptr();
                        let mut mp = self.max_pos as i32;
                        let mut e = eps;
                        let mut rms = if use_swa_rope { 1.0f32 } else { self.cfg.rope_mscale };
                        let mut ats = self.cfg.attn_temp_scale;
                        let mut atf = self.cfg.attn_temp_floor;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kp).cast(),
                            ptr::addr_of_mut!(vp).cast(),
                            ptr::addr_of_mut!(qn).cast(),
                            ptr::addr_of_mut!(kn).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(hd).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(rs).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(e).cast(),
                            ptr::addr_of_mut!(rms).cast(),
                            ptr::addr_of_mut!(ats).cast(),
                            ptr::addr_of_mut!(atf).cast(),
                        ];
                        self.launch_fn(
                            "std_qk_norm_rope_kv_dev",
                            ((self.cfg.n_head + self.cfg.n_head_kv) as u32, 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }

                    // GQA Split-KV Decode (0-barrier Wave32 for head_dim==64/128/256) + Fused Combine-Q8Pack
                    if matches!(self.cfg.head_dim, 64 | 128 | 256) && self.fast_kernels_enabled {
                        let mut qp = s.q.ptr();
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut pm = s.part_m.ptr();
                        let mut pl = s.part_l.ptr();
                        let mut po = s.part_o.ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut nkv = self.cfg.n_head_kv as i32;
                        let mut pp = s.decode_params.ptr();
                        let mut mp = self.max_pos as i32;
                        let mut ns = n_splits as i32;
                        let mut sc = kq_scale;
                        let mut sw = swa_win;
                        let mut cap = softcap;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(pm).cast(),
                            ptr::addr_of_mut!(pl).cast(),
                            ptr::addr_of_mut!(po).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(ns).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(sw).cast(),
                            ptr::addr_of_mut!(cap).cast(),
                        ];
                        let kname = match self.cfg.head_dim {
                            64 => "std_gqa_decode_split_kv_hd64_dev",
                            128 => "std_gqa_decode_split_kv_hd128_dev",
                            _ => "std_gqa_decode_split_kv_hd256_dev",
                        };
                        self.launch_fn(
                            kname,
                            (n_splits as u32, self.cfg.n_head as u32, 1),
                            (32, 1, 1),
                            &mut args,
                        )?;
                    } else {
                        let mut qp = s.q.ptr();
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut pm = s.part_m.ptr();
                        let mut pl = s.part_l.ptr();
                        let mut po = s.part_o.ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut nkv = self.cfg.n_head_kv as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut pp = s.decode_params.ptr();
                        let mut mp = self.max_pos as i32;
                        let mut ns = n_splits as i32;
                        let mut sc = kq_scale;
                        let mut sw = swa_win;
                        let mut cap = softcap;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(pm).cast(),
                            ptr::addr_of_mut!(pl).cast(),
                            ptr::addr_of_mut!(po).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(hd).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(ns).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(sw).cast(),
                            ptr::addr_of_mut!(cap).cast(),
                        ];
                        self.launch_fn(
                            "std_gqa_decode_split_kv_dev",
                            (n_splits as u32, self.cfg.n_head as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    {
                        let mut pm = s.part_m.ptr();
                        let mut pl = s.part_l.ptr();
                        let mut po = s.part_o.ptr();
                        let mut oq8 = s.x_q8.ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut ns = n_splits as i32;
                        let mut snk = layer.attn_sinks.unwrap_or(ptr::null_mut());
                        let mut args = [
                            ptr::addr_of_mut!(pm).cast(),
                            ptr::addr_of_mut!(pl).cast(),
                            ptr::addr_of_mut!(po).cast(),
                            ptr::addr_of_mut!(oq8).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(hd).cast(),
                            ptr::addr_of_mut!(ns).cast(),
                            ptr::addr_of_mut!(snk).cast(),
                        ];
                        self.launch_fn("std_gqa_decode_combine_pack", (self.cfg.n_head as u32, 1, 1), (64, 1, 1), &mut args)?;
                    }
                }
                AttnWeights::MlaAbsorbed {
                    q_a,
                    q_direct,
                    kv_a_mqa,
                    kv_a_norm,
                    k_b,
                    v_b,
                } => {
                    let kv_lora = self.cfg.kv_lora_rank;
                    let qk_nope = self.cfg.qk_nope_dim;
                    let rope_d = self.cfg.rope_dim;
                    let k_dim = kv_lora + rope_d;
                    let v_hd = self.cfg.v_head_dim;
                    let kv_cmpr_pe = s.mla_kv_cmpr_pe.as_ref().unwrap().ptr();
                    let q_nope_q8 = s.mla_q_nope_q8.as_ref().unwrap().ptr();
                    let q_mla = s.mla_q_mla.as_ref().unwrap().ptr();
                    let latent_q8 = s.mla_latent_q8.as_ref().unwrap().ptr();

                    if let Some((qa, qan, qb)) = q_a {
                        let qa_buf = s.mla_q_a.as_ref().unwrap().ptr();
                        let qa_q8 = s.mla_q_a_q8.as_ref().unwrap().ptr();
                        self.proj(qa, s.x_q8.ptr(), qa_buf, d, self.cfg.q_lora_rank, 1, ptr::null_mut())?;
                        let mut x = qa_buf;
                        let mut w = *qan;
                        let mut xn: Ptr = ptr::null_mut();
                        let mut q8 = qa_q8;
                        let mut di = self.cfg.q_lora_rank as i32;
                        let mut e = eps;
                        let mut args = [
                            ptr::addr_of_mut!(x).cast(),
                            ptr::addr_of_mut!(w).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(q8).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(e).cast(),
                        ];
                        self.launch_fn("std_rms_norm_pack", (1, 1, 1), (256, 1, 1), &mut args)?;
                        self.proj(qb, qa_q8, s.q.ptr(), self.cfg.q_lora_rank, q_dim, 1, ptr::null_mut())?;
                    } else if let Some(qd) = q_direct {
                        self.proj(qd, s.x_q8.ptr(), s.q.ptr(), d, q_dim, 1, ptr::null_mut())?;
                    }
                    self.proj(kv_a_mqa, s.x_q8.ptr(), kv_cmpr_pe, d, k_dim, 1, ptr::null_mut())?;
                    {
                        let mut qr = s.q.ptr();
                        let mut kvc = kv_cmpr_pe;
                        let mut kvn = *kv_a_norm;
                        let mut inv = self.inv_freq.ptr();
                        let mut kcp = kc;
                        let mut qnq = q_nope_q8;
                        let mut qmp = q_mla;
                        let mut kvl = kv_lora as i32;
                        let mut qkn = qk_nope as i32;
                        let mut rd = rope_d as i32;
                        let mut pp = s.decode_params.ptr();
                        let mut e = eps;
                        let mut rms = self.cfg.rope_mscale;
                        let mut args = [
                            ptr::addr_of_mut!(qr).cast(),
                            ptr::addr_of_mut!(kvc).cast(),
                            ptr::addr_of_mut!(kvn).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(qnq).cast(),
                            ptr::addr_of_mut!(qmp).cast(),
                            ptr::addr_of_mut!(kvl).cast(),
                            ptr::addr_of_mut!(qkn).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(e).cast(),
                            ptr::addr_of_mut!(rms).cast(),
                        ];
                        self.launch_fn(
                            "std_mla_prep_kv_absorbed_dev",
                            ((self.cfg.n_head + 1) as u32, 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    self.batched_proj_m1(k_b, q_nope_q8, q_mla, qk_nope, kv_lora, k_dim, self.cfg.n_head)?;
                    {
                        let mut qp = q_mla;
                        let mut kcp = kc;
                        let mut vcp = kc;
                        let mut pm = s.part_m.ptr();
                        let mut pl = s.part_l.ptr();
                        let mut po = s.part_o.ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut nkv = 1i32;
                        let mut kd = k_dim as i32;
                        let mut vd = kv_lora as i32;
                        let mut vs = k_dim as i32;
                        let mut pp = s.decode_params.ptr();
                        let mut mp = self.max_pos as i32;
                        let mut ns = n_splits as i32;
                        let mut sc = kq_scale;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(pm).cast(),
                            ptr::addr_of_mut!(pl).cast(),
                            ptr::addr_of_mut!(po).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(kd).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(vs).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(ns).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                        ];
                        self.launch_fn(
                            "std_asym_gqa_decode_split_kv_dev",
                            (n_splits as u32, self.cfg.n_head as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    {
                        let mut pm = s.part_m.ptr();
                        let mut pl = s.part_l.ptr();
                        let mut po = s.part_o.ptr();
                        let mut oq8 = latent_q8;
                        let mut nh = self.cfg.n_head as i32;
                        let mut vd = kv_lora as i32;
                        let mut ns = n_splits as i32;
                        let mut args = [
                            ptr::addr_of_mut!(pm).cast(),
                            ptr::addr_of_mut!(pl).cast(),
                            ptr::addr_of_mut!(po).cast(),
                            ptr::addr_of_mut!(oq8).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(ns).cast(),
                        ];
                        self.launch_fn(
                            "std_asym_gqa_decode_combine_pack",
                            (self.cfg.n_head as u32, 1, 1),
                            (128, 1, 1),
                            &mut args,
                        )?;
                    }
                    self.batched_proj_m1(v_b, latent_q8, s.attn_out.ptr(), kv_lora, v_hd, v_hd, self.cfg.n_head)?;
                    self.pack_q8(s.attn_out.ptr(), s.x_q8.ptr(), o_in_dim, 1)?;
                }
                AttnWeights::MlaLegacy {
                    q_a,
                    q_direct,
                    kv_a_mqa,
                    kv_a_norm,
                    kv_b,
                } => {
                    let kv_lora = self.cfg.kv_lora_rank;
                    let qk_nope = self.cfg.qk_nope_dim;
                    let rope_d = self.cfg.rope_dim;
                    let k_dim = qk_nope + rope_d;
                    let v_hd = self.cfg.v_head_dim;
                    let kv_cmpr_pe = s.mla_kv_cmpr_pe.as_ref().unwrap().ptr();
                    let kv_cmpr_q8 = s.mla_kv_cmpr_q8.as_ref().unwrap().ptr();
                    let kv_b_out = s.mla_kv_b_out.as_ref().unwrap().ptr();

                    if let Some((qa, qan, qb)) = q_a {
                        let qa_buf = s.mla_q_a.as_ref().unwrap().ptr();
                        let qa_q8 = s.mla_q_a_q8.as_ref().unwrap().ptr();
                        self.proj(qa, s.x_q8.ptr(), qa_buf, d, self.cfg.q_lora_rank, 1, ptr::null_mut())?;
                        let mut x = qa_buf;
                        let mut w = *qan;
                        let mut xn: Ptr = ptr::null_mut();
                        let mut q8 = qa_q8;
                        let mut di = self.cfg.q_lora_rank as i32;
                        let mut e = eps;
                        let mut args = [
                            ptr::addr_of_mut!(x).cast(),
                            ptr::addr_of_mut!(w).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(q8).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(e).cast(),
                        ];
                        self.launch_fn("std_rms_norm_pack", (1, 1, 1), (256, 1, 1), &mut args)?;
                        self.proj(qb, qa_q8, s.q.ptr(), self.cfg.q_lora_rank, q_dim, 1, ptr::null_mut())?;
                    } else if let Some(qd) = q_direct {
                        self.proj(qd, s.x_q8.ptr(), s.q.ptr(), d, q_dim, 1, ptr::null_mut())?;
                    }
                    self.proj(kv_a_mqa, s.x_q8.ptr(), kv_cmpr_pe, d, kv_lora + rope_d, 1, ptr::null_mut())?;
                    {
                        let mut qp = s.q.ptr();
                        let mut kvc = kv_cmpr_pe;
                        let mut kvn = *kv_a_norm;
                        let mut inv = self.inv_freq.ptr();
                        let mut kvq = kv_cmpr_q8;
                        let mut kvl = kv_lora as i32;
                        let mut qkn = qk_nope as i32;
                        let mut rd = rope_d as i32;
                        let mut pp = s.decode_params.ptr();
                        let mut e = eps;
                        let mut rms = self.cfg.rope_mscale;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kvc).cast(),
                            ptr::addr_of_mut!(kvn).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(kvq).cast(),
                            ptr::addr_of_mut!(kvl).cast(),
                            ptr::addr_of_mut!(qkn).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(e).cast(),
                            ptr::addr_of_mut!(rms).cast(),
                        ];
                        self.launch_fn(
                            "std_mla_legacy_norm_rope_dev",
                            ((self.cfg.n_head + 1) as u32, 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    self.proj(kv_b, kv_cmpr_q8, kv_b_out, kv_lora, self.cfg.n_head * (qk_nope + v_hd), 1, ptr::null_mut())?;
                    {
                        let mut kbo = kv_b_out;
                        let mut kpe = unsafe { kv_cmpr_pe.cast::<u8>().add(kv_lora * 4).cast::<c_void>() };
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut qkn = qk_nope as i32;
                        let mut rd = rope_d as i32;
                        let mut vd = v_hd as i32;
                        let mut pp = s.decode_params.ptr();
                        let mut mp = self.max_pos as i32;
                        let mut args = [
                            ptr::addr_of_mut!(kbo).cast(),
                            ptr::addr_of_mut!(kpe).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(qkn).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                        ];
                        self.launch_fn(
                            "std_mla_legacy_scatter_kv_dev",
                            (self.cfg.n_head as u32, 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    {
                        let mut qp = s.q.ptr();
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut pm = s.part_m.ptr();
                        let mut pl = s.part_l.ptr();
                        let mut po = s.part_o.ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut nkv = self.cfg.n_head as i32;
                        let mut kd = k_dim as i32;
                        let mut vd = v_hd as i32;
                        let mut vs = v_hd as i32;
                        let mut pp = s.decode_params.ptr();
                        let mut mp = self.max_pos as i32;
                        let mut ns = n_splits as i32;
                        let mut sc = kq_scale;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(pm).cast(),
                            ptr::addr_of_mut!(pl).cast(),
                            ptr::addr_of_mut!(po).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(kd).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(vs).cast(),
                            ptr::addr_of_mut!(pp).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(ns).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                        ];
                        self.launch_fn(
                            "std_asym_gqa_decode_split_kv_dev",
                            (n_splits as u32, self.cfg.n_head as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    {
                        let mut pm = s.part_m.ptr();
                        let mut pl = s.part_l.ptr();
                        let mut po = s.part_o.ptr();
                        let mut oq8 = s.x_q8.ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut vd = v_hd as i32;
                        let mut ns = n_splits as i32;
                        let mut args = [
                            ptr::addr_of_mut!(pm).cast(),
                            ptr::addr_of_mut!(pl).cast(),
                            ptr::addr_of_mut!(po).cast(),
                            ptr::addr_of_mut!(oq8).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(ns).cast(),
                        ];
                        self.launch_fn(
                            "std_asym_gqa_decode_combine_pack",
                            (self.cfg.n_head as u32, 1, 1),
                            (128, 1, 1),
                            &mut args,
                        )?;
                    }
                }
            }

            // Attn O projection + optional Post-Norm + residual add into s.hidden
            if let Some(pn) = layer.attn_post_norm {
                self.proj_ex(&layer.attn_o, s.x_q8.ptr(), s.branch.ptr(), layer.o_bias, ptr::null_mut(), o_in_dim, d, 1)?;
                let mut hp = s.hidden.ptr();
                let mut bp = s.branch.ptr();
                let mut wp = pn;
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(hp).cast(),
                    ptr::addr_of_mut!(bp).cast(),
                    ptr::addr_of_mut!(wp).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_residual_add", (1, 1, 1), (256, 1, 1), &mut args)?;
            } else {
                self.proj_ex(&layer.attn_o, s.x_q8.ptr(), ptr::null_mut(), layer.o_bias, s.hidden.ptr(), o_in_dim, d, 1)?;
            }

            // Pre-FFN RMSNorm + 8-lane Q8_1 pack (+ FP32 x_norm when MoE)
            {
                let mut x = s.hidden.ptr();
                let mut w = layer.ffn_norm;
                let mut xn: Ptr = if matches!(layer.ffn, FfnWeights::Moe { .. }) { s.x_norm.ptr() } else { ptr::null_mut() };
                let mut q8 = s.x_q8.ptr();
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(x).cast(),
                    ptr::addr_of_mut!(w).cast(),
                    ptr::addr_of_mut!(xn).cast(),
                    ptr::addr_of_mut!(q8).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_pack", (1, 1, 1), (256, 1, 1), &mut args)?;
            }

            // FFN (Dense SwiGLU or Top-K MoE)
            match &layer.ffn {
                FfnWeights::Dense { gate, up, down } => {
                    let ff = self.cfg.ff;
                    let gu_fi = if self.fast_kernels_enabled && gate.fmt == up.fmt {
                        fast_fmt_idx(gate.fmt, d)
                    } else {
                        None
                    };
                    if let Some(fi) = gu_fi {
                        let mut wg = gate.ptr;
                        let mut wu = up.ptr;
                        let mut xp = s.x_q8.ptr();
                        let mut oa = s.ffn_gate.ptr();
                        let mut ci = d as i32;
                        let mut ri = ff as i32;
                        let mut am = act_mode;
                        let mut args = [
                            ptr::addr_of_mut!(wg).cast(),
                            ptr::addr_of_mut!(wu).cast(),
                            ptr::addr_of_mut!(xp).cast(),
                            ptr::addr_of_mut!(oa).cast(),
                            ptr::addr_of_mut!(ci).cast(),
                            ptr::addr_of_mut!(ri).cast(),
                            ptr::addr_of_mut!(am).cast(),
                        ];
                        unsafe {
                            self.hip.launch(
                                self.fast.ffn_gu_m1[fi],
                                (ff.div_ceil(4) as u32, 1, 1),
                                (128, 1, 1),
                                0,
                                self.hip.stream,
                                &mut args,
                            )?;
                        }
                        self.pack_q8(s.ffn_gate.ptr(), s.ffn_q8.ptr(), ff, 1)?;
                    } else {
                        self.proj(gate, s.x_q8.ptr(), s.ffn_gate.ptr(), d, ff, 1, ptr::null_mut())?;
                        self.proj(up, s.x_q8.ptr(), s.ffn_up.ptr(), d, ff, 1, ptr::null_mut())?;
                        let mut gp = s.ffn_gate.ptr();
                        let mut up_p = s.ffn_up.ptr();
                        let mut out_q8 = s.ffn_q8.ptr();
                        let mut ffi = ff as i32;
                        let mut am = act_mode;
                        let mut args = [
                            ptr::addr_of_mut!(gp).cast(),
                            ptr::addr_of_mut!(up_p).cast(),
                            ptr::addr_of_mut!(out_q8).cast(),
                            ptr::addr_of_mut!(ffi).cast(),
                            ptr::addr_of_mut!(am).cast(),
                        ];
                        self.launch_fn(
                            "std_swiglu_pack",
                            ((ff / 32).div_ceil(32) as u32, 1, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    if let Some(pn) = layer.ffn_post_norm {
                        self.proj_ex(down, s.ffn_q8.ptr(), s.branch.ptr(), None, ptr::null_mut(), ff, d, 1)?;
                        let mut hp = s.hidden.ptr();
                        let mut bp = s.branch.ptr();
                        let mut wp = pn;
                        let mut di = d as i32;
                        let mut e = eps;
                        let mut args = [
                            ptr::addr_of_mut!(hp).cast(),
                            ptr::addr_of_mut!(bp).cast(),
                            ptr::addr_of_mut!(wp).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(e).cast(),
                        ];
                        self.launch_fn("std_rms_norm_residual_add", (1, 1, 1), (256, 1, 1), &mut args)?;
                    } else {
                        self.proj_ex(down, s.ffn_q8.ptr(), ptr::null_mut(), None, s.hidden.ptr(), ff, d, 1)?;
                    }
                }
                FfnWeights::Moe {
                    router,
                    router_bias,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    gate_exps_bias,
                    up_exps_bias,
                    down_exps_bias,
                    shared_gate_inp,
                    shared,
                } => {
                    let top_k = self.cfg.top_k;
                    let ff_exp = self.cfg.ff_exp;
                    let sc_buf = s.moe_scores.as_ref().unwrap();
                    let ids_buf = s.moe_ids.as_ref().unwrap();
                    let w_buf = s.moe_w.as_ref().unwrap();
                    let mg_buf = s.moe_gate.as_ref().unwrap();
                    let mu_buf = s.moe_up.as_ref().unwrap();
                    let md_buf = s.moe_down.as_ref().unwrap();
                    let mq_buf = s.moe_q8.as_ref().unwrap();
                    // 2-stage parallel MoE Router (Softmax/TopK-Softmax/Sigmoid + exp_probs_b + group Top-K)
                    {
                        let mut wr = *router;
                        let mut br = router_bias.unwrap_or(ptr::null_mut());
                        let mut xn = s.x_norm.ptr();
                        let mut sc = sc_buf.ptr();
                        let mut di = d as i32;
                        let mut ne = self.cfg.n_expert as i32;
                        let mut args = [
                            ptr::addr_of_mut!(wr).cast(),
                            ptr::addr_of_mut!(br).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(ne).cast(),
                        ];
                        self.launch_fn("std_router_gemv", (self.cfg.n_expert.div_ceil(4) as u32, 1, 1), (128, 1, 1), &mut args)?;
                    }
                    {
                        let mut sc = sc_buf.ptr();
                        let mut wsh = shared_gate_inp.unwrap_or(ptr::null_mut());
                        let mut xn = s.x_norm.ptr();
                        let mut ids = ids_buf.ptr();
                        let mut tw = w_buf.ptr();
                        let mut di = d as i32;
                        let mut ne = self.cfg.n_expert as i32;
                        let mut tk = top_k as i32;
                        let mut norm = i32::from(self.cfg.norm_topk_prob);
                        let mut ws = self.cfg.expert_weight_scale;
                        let mut hsh = i32::from(shared.is_some());
                        let mut gf = self.cfg.gating_func;
                        let mut epb = exp_probs_b.unwrap_or(ptr::null_mut());
                        let mut ng = self.cfg.n_expert_groups as i32;
                        let mut ngu = self.cfg.n_group_used as i32;
                        let mut args = [
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(wsh).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(ids).cast(),
                            ptr::addr_of_mut!(tw).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(ne).cast(),
                            ptr::addr_of_mut!(tk).cast(),
                            ptr::addr_of_mut!(norm).cast(),
                            ptr::addr_of_mut!(ws).cast(),
                            ptr::addr_of_mut!(hsh).cast(),
                            ptr::addr_of_mut!(gf).cast(),
                            ptr::addr_of_mut!(epb).cast(),
                            ptr::addr_of_mut!(ng).cast(),
                            ptr::addr_of_mut!(ngu).cast(),
                        ];
                        self.launch_fn("std_router_select_topk", (1, 1, 1), (256, 1, 1), &mut args)?;
                    }

                    // Routed Gate + Up + optional expert biases + SwiGLU/SwiGLU-OAI + Q8_1 pack
                    let mgu_fi = if self.fast_kernels_enabled && gate_exps.fmt == up_exps.fmt {
                        fast_fmt_idx(gate_exps.fmt, d)
                    } else {
                        None
                    };
                    if let Some(fi) = mgu_fi {
                        let mut wg = gate_exps.ptr;
                        let mut wu = up_exps.ptr;
                        let mut xp = s.x_q8.ptr();
                        let mut oa = mg_buf.ptr();
                        let mut ci = d as i32;
                        let mut ri = ff_exp as i32;
                        let mut ids = ids_buf.ptr();
                        let mut sg = gate_exps.expert_stride;
                        let mut su = up_exps.expert_stride;
                        let mut bg = gate_exps_bias.unwrap_or(ptr::null_mut());
                        let mut bu = up_exps_bias.unwrap_or(ptr::null_mut());
                        let mut am = act_mode;
                        let mut args = [
                            ptr::addr_of_mut!(wg).cast(),
                            ptr::addr_of_mut!(wu).cast(),
                            ptr::addr_of_mut!(xp).cast(),
                            ptr::addr_of_mut!(oa).cast(),
                            ptr::addr_of_mut!(ci).cast(),
                            ptr::addr_of_mut!(ri).cast(),
                            ptr::addr_of_mut!(ids).cast(),
                            ptr::addr_of_mut!(sg).cast(),
                            ptr::addr_of_mut!(su).cast(),
                            ptr::addr_of_mut!(bg).cast(),
                            ptr::addr_of_mut!(bu).cast(),
                            ptr::addr_of_mut!(am).cast(),
                        ];
                        unsafe {
                            self.hip.launch(
                                self.fast.moe_gu_m1[fi],
                                (ff_exp.div_ceil(4) as u32, 1, top_k as u32),
                                (128, 1, 1),
                                0,
                                self.hip.stream,
                                &mut args,
                            )?;
                        }
                        self.pack_q8(mg_buf.ptr(), mq_buf.ptr(), ff_exp, top_k)?;
                    } else {
                        self.moe_proj(gate_exps, s.x_q8.ptr(), mg_buf.ptr(), d, ff_exp, ids_buf.ptr(), false)?;
                        if let Some(bg) = *gate_exps_bias {
                            let mut buf = mg_buf.ptr();
                            let mut bp = bg;
                            let mut ids = ids_buf.ptr();
                            let mut ci = ff_exp as i32;
                            let mut args = [ptr::addr_of_mut!(buf).cast(), ptr::addr_of_mut!(bp).cast(), ptr::addr_of_mut!(ids).cast(), ptr::addr_of_mut!(ci).cast()];
                            self.launch_fn("std_add_expert_bias", (ff_exp.div_ceil(256) as u32, top_k as u32, 1), (256, 1, 1), &mut args)?;
                        }
                        self.moe_proj(up_exps, s.x_q8.ptr(), mu_buf.ptr(), d, ff_exp, ids_buf.ptr(), false)?;
                        if let Some(bu) = *up_exps_bias {
                            let mut buf = mu_buf.ptr();
                            let mut bp = bu;
                            let mut ids = ids_buf.ptr();
                            let mut ci = ff_exp as i32;
                            let mut args = [ptr::addr_of_mut!(buf).cast(), ptr::addr_of_mut!(bp).cast(), ptr::addr_of_mut!(ids).cast(), ptr::addr_of_mut!(ci).cast()];
                            self.launch_fn("std_add_expert_bias", (ff_exp.div_ceil(256) as u32, top_k as u32, 1), (256, 1, 1), &mut args)?;
                        }
                        let mut gp = mg_buf.ptr();
                        let mut up_p = mu_buf.ptr();
                        let mut out_q8 = mq_buf.ptr();
                        let mut ffi = ff_exp as i32;
                        let mut am = act_mode;
                        let mut args = [
                            ptr::addr_of_mut!(gp).cast(),
                            ptr::addr_of_mut!(up_p).cast(),
                            ptr::addr_of_mut!(out_q8).cast(),
                            ptr::addr_of_mut!(ffi).cast(),
                            ptr::addr_of_mut!(am).cast(),
                        ];
                        self.launch_fn("std_swiglu_pack", ((ff_exp / 32).div_ceil(32) as u32, top_k as u32, 1), (256, 1, 1), &mut args)?;
                    }

                    // Routed Down + optional bias + Weighted In-Place Residual Add
                    let mdn_fi = if self.fast_kernels_enabled {
                        fast_fmt_idx(down_exps.fmt, ff_exp)
                    } else {
                        None
                    };
                    if let Some(fi) = mdn_fi {
                        let mut wd = down_exps.ptr;
                        let mut xp = mq_buf.ptr();
                        let mut hp = s.hidden.ptr();
                        let mut ids = ids_buf.ptr();
                        let mut wp = w_buf.ptr();
                        let mut ci = ff_exp as i32;
                        let mut ri = d as i32;
                        let mut st = down_exps.expert_stride;
                        let mut tk = top_k as i32;
                        let mut bd = down_exps_bias.unwrap_or(ptr::null_mut());
                        let mut args = [
                            ptr::addr_of_mut!(wd).cast(),
                            ptr::addr_of_mut!(xp).cast(),
                            ptr::addr_of_mut!(hp).cast(),
                            ptr::addr_of_mut!(ids).cast(),
                            ptr::addr_of_mut!(wp).cast(),
                            ptr::addr_of_mut!(ci).cast(),
                            ptr::addr_of_mut!(ri).cast(),
                            ptr::addr_of_mut!(st).cast(),
                            ptr::addr_of_mut!(tk).cast(),
                            ptr::addr_of_mut!(bd).cast(),
                        ];
                        unsafe {
                            self.hip.launch(
                                self.fast.moe_down_accum_m1[fi],
                                (d.div_ceil(4) as u32, 1, 1),
                                (128, 1, 1),
                                0,
                                self.hip.stream,
                                &mut args,
                            )?;
                        }
                    } else {
                        self.moe_proj(down_exps, mq_buf.ptr(), md_buf.ptr(), ff_exp, d, ids_buf.ptr(), true)?;
                        let mut hp = s.hidden.ptr();
                        let mut dp = md_buf.ptr();
                        let mut wp = w_buf.ptr();
                        let mut di = d as i32;
                        let mut sl = top_k as i32;
                        let mut bd = down_exps_bias.unwrap_or(ptr::null_mut());
                        let mut ids = ids_buf.ptr();
                        let mut args = [
                            ptr::addr_of_mut!(hp).cast(),
                            ptr::addr_of_mut!(dp).cast(),
                            ptr::addr_of_mut!(wp).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(sl).cast(),
                            ptr::addr_of_mut!(bd).cast(),
                            ptr::addr_of_mut!(ids).cast(),
                        ];
                        self.launch_fn("std_moe_merge_inplace", (d.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args)?;
                    }

                    // Optional Shared Expert (weighted in-place add into s.hidden)
                    if let Some((sg, su, sd)) = shared {
                        let fsh = self.cfg.ff_shared;
                        self.proj(sg, s.x_q8.ptr(), s.ffn_gate.ptr(), d, fsh, 1, ptr::null_mut())?;
                        self.proj(su, s.x_q8.ptr(), s.ffn_up.ptr(), d, fsh, 1, ptr::null_mut())?;
                        {
                            let mut gp = s.ffn_gate.ptr();
                            let mut up_p = s.ffn_up.ptr();
                            let mut out_q8 = s.ffn_q8.ptr();
                            let mut fshi = fsh as i32;
                            let mut am = 0i32;
                            let mut args = [
                                ptr::addr_of_mut!(gp).cast(),
                                ptr::addr_of_mut!(up_p).cast(),
                                ptr::addr_of_mut!(out_q8).cast(),
                                ptr::addr_of_mut!(fshi).cast(),
                                ptr::addr_of_mut!(am).cast(),
                            ];
                            self.launch_fn("std_swiglu_pack", ((fsh / 32).div_ceil(32) as u32, 1, 1), (256, 1, 1), &mut args)?;
                        }
                        self.proj(sd, s.ffn_q8.ptr(), s.branch.ptr(), fsh, d, 1, ptr::null_mut())?;
                        let mut hp = s.hidden.ptr();
                        let mut dp = s.branch.ptr();
                        let mut wp = w_buf.offset(top_k * 4);
                        let mut di = d as i32;
                        let mut sl = 1i32;
                        let mut bd: Ptr = ptr::null_mut();
                        let mut ids: Ptr = ptr::null_mut();
                        let mut args = [
                            ptr::addr_of_mut!(hp).cast(),
                            ptr::addr_of_mut!(dp).cast(),
                            ptr::addr_of_mut!(wp).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(sl).cast(),
                            ptr::addr_of_mut!(bd).cast(),
                            ptr::addr_of_mut!(ids).cast(),
                        ];
                        self.launch_fn("std_moe_merge_inplace", (d.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args)?;
                    }
                }
            }
        }

        // 3. Final RMSNorm + LM Head + optional Greedy Argmax
        if want_logits {
            {
                let mut x = s.hidden.ptr();
                let mut w = self.output_norm;
                let mut xn: Ptr = ptr::null_mut();
                let mut q8 = s.x_q8.ptr();
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(x).cast(),
                    ptr::addr_of_mut!(w).cast(),
                    ptr::addr_of_mut!(xn).cast(),
                    ptr::addr_of_mut!(q8).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_pack", (1, 1, 1), (256, 1, 1), &mut args)?;
            }
            self.proj(&self.output, s.x_q8.ptr(), s.logits.ptr(), d, self.cfg.vocab, 1, ptr::null_mut())?;
            if self.cfg.final_logit_softcap > 0.0 {
                let mut lp = s.logits.ptr();
                let mut v = self.cfg.vocab as i32;
                let mut cap = self.cfg.final_logit_softcap;
                let mut args = [ptr::addr_of_mut!(lp).cast(), ptr::addr_of_mut!(v).cast(), ptr::addr_of_mut!(cap).cast()];
                self.launch_fn("std_logit_softcap", (self.cfg.vocab.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args)?;
            }
            if want_argmax {
                {
                    let mut lp = s.logits.ptr();
                    let mut gp = s.groups.ptr();
                    let mut v = self.cfg.vocab as i32;
                    let mut args = [
                        ptr::addr_of_mut!(lp).cast(),
                        ptr::addr_of_mut!(gp).cast(),
                        ptr::addr_of_mut!(v).cast(),
                    ];
                    self.launch_fn("std_argmax_pass1", (256, 1, 1), (256, 1, 1), &mut args)?;
                }
                {
                    let mut gp = s.groups.ptr();
                    let mut op = s.out_id.ptr();
                    let mut args = [ptr::addr_of_mut!(gp).cast(), ptr::addr_of_mut!(op).cast()];
                    self.launch_fn("std_argmax_pass2", (1, 1, 1), (256, 1, 1), &mut args)?;
                }
            }
        }
        Ok(())
    }

    /// Execute one `M = 1` token step using HIP Graph when enabled, or eager replay otherwise.
    /// When `want_argmax` is true, synchronizes once and returns `Some(next_token_id)`.
    fn step_decode_m1(
        &self,
        token: usize,
        pos: usize,
        want_logits: bool,
        want_argmax: bool,
    ) -> Result<Option<usize>> {
        if pos >= self.max_pos {
            return Err(format!("StdEngine: position out of range (pos={pos}, max={})", self.max_pos).into());
        }
        let n_splits = choose_splits(pos + 1);
        let use_graph = self.hip_graph_enabled && want_logits;
        if use_graph {
            let key = (n_splits, want_argmax);
            let mut graphs = self.decode_graphs.borrow_mut();
            if !graphs.contains_key(&key) {
                self.hip.sync()?;
                let g = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_| {
                    self.forward_decode_m1_ops(n_splits, true, want_argmax)
                })?;
                graphs.insert(key, g);
            }
        }

        if want_argmax {
            let mut pp = self.pinned_params.borrow_mut();
            pp.set([token as i32, pos as i32, 0, 0]);
            self.hip.copy_h2d_async(self.scratch.decode_params.ptr(), pp.ptr(), 16)?;
        } else {
            let mut raw = [0u8; 16];
            raw[0..4].copy_from_slice(&(token as i32).to_le_bytes());
            raw[4..8].copy_from_slice(&(pos as i32).to_le_bytes());
            self.hip.copy_h2d_sync(self.scratch.decode_params.ptr(), &raw)?;
        }

        if use_graph {
            let key = (n_splits, want_argmax);
            self.decode_graphs.borrow()[&key].launch(self.hip.stream)?;
        } else {
            self.forward_decode_m1_ops(n_splits, want_logits, want_argmax)?;
        }

        if want_argmax {
            let pout = self.pinned_out_id.borrow();
            self.hip.copy_d2h_async(pout.ptr(), self.scratch.out_id.ptr(), 4)?;
            self.hip.sync()?;
            Ok(Some(pout.get().max(0) as usize))
        } else {
            Ok(None)
        }
    }

    fn forward_chunk(&self, tokens: &[usize], pos0: usize, want_logits: bool) -> Result<()> {
        let m = tokens.len();
        if m == 0 || pos0 + m > self.max_pos {
            return Err(format!("StdEngine: position out of range (pos0={pos0}, m={m}, max={})", self.max_pos).into());
        }
        if m == 1 {
            let _ = self.step_decode_m1(tokens[0], pos0, want_logits, false)?;
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.q_dim();
        let o_in_dim = self.cfg.o_in_dim();
        let kv_dim = self.cfg.kv_dim();
        let s = &self.scratch;
        let ck = self.hip.compat_kernels()?;

        // 1. Embedding lookup (M > 1)
        {
            let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4)
            };
            self.hip.copy_h2d_sync(s.tokens_dev.ptr(), bytes)?;
            let mut slots = [
                self.token_embd.ptr as u64,
                self.token_embd.fmt as u64,
                s.tokens_dev.ptr() as u64,
                s.hidden.ptr() as u64,
                d as u64,
                self.cfg.vocab as u64,
                1u64,
            ];
            let mut args = slots.each_mut().map(|v| ptr::addr_of_mut!(*v).cast::<c_void>());
            unsafe {
                self.hip.launch(ck.embed_any, ((d / 32) as u32, m as u32, 1), (32, 1, 1), 0, self.hip.stream, &mut args)?;
            }
            if (self.cfg.embd_scale - 1.0).abs() > 1e-6 {
                let mut hp = s.hidden.ptr();
                let mut sc = self.cfg.embd_scale;
                let mut di = d as i32;
                let mut args = [ptr::addr_of_mut!(hp).cast(), ptr::addr_of_mut!(sc).cast(), ptr::addr_of_mut!(di).cast()];
                self.launch_fn("std_scale_inplace", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut args)?;
            }
        }

        let kq_scale = self.cfg.attn_scale;
        let eps = self.cfg.eps;
        let rope_style = self.cfg.rope_style as i32;
        let act_mode = self.cfg.act_mode;
        let softcap = self.cfg.attn_logit_softcap;

        // 2. Transformer layers (Unified Batched Prefill across Dense, MoE, Absorbed MLA & Legacy MLA, M > 1)
        for (il, layer) in self.layers.iter().enumerate() {
            // Pre-Attention RMSNorm + 8-lane Q8_1 pack
            {
                let mut x = s.hidden.ptr();
                let mut w = layer.attn_norm;
                let mut xn: Ptr = ptr::null_mut();
                let mut q8 = s.x_q8.ptr();
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(x).cast(),
                    ptr::addr_of_mut!(w).cast(),
                    ptr::addr_of_mut!(xn).cast(),
                    ptr::addr_of_mut!(q8).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_pack", (1, m as u32, 1), (256, 1, 1), &mut args)?;
            }

            let kc = self.kv.k_layer(il);
            let vc = self.kv.v_layer(il);
            let swa_win = if layer.is_swa { self.cfg.swa_window as i32 } else { 0i32 };

            match &layer.attn {
                AttnWeights::Standard {
                    attn_q,
                    attn_k,
                    attn_v,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                } => {
                    self.proj_ex(attn_q, s.x_q8.ptr(), s.q.ptr(), *q_bias, ptr::null_mut(), d, q_dim, m)?;
                    self.proj_ex(attn_k, s.x_q8.ptr(), s.k.ptr(), *k_bias, ptr::null_mut(), d, kv_dim, m)?;
                    self.proj_ex(attn_v, s.x_q8.ptr(), s.v.ptr(), *v_bias, ptr::null_mut(), d, kv_dim, m)?;

                    {
                        let mut qp = s.q.ptr();
                        let mut kp = s.k.ptr();
                        let mut vp = s.v.ptr();
                        let mut qn = q_norm.unwrap_or(ptr::null_mut());
                        let mut kn = k_norm.unwrap_or(ptr::null_mut());
                        let use_swa_rope = layer.is_swa && self.inv_freq_swa.is_some();
                        let mut inv = if use_swa_rope {
                            self.inv_freq_swa.as_ref().unwrap().ptr()
                        } else {
                            self.inv_freq.ptr()
                        };
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut nh = self.cfg.n_head as i32;
                        let mut nkv = self.cfg.n_head_kv as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut rd = self.cfg.rope_dim as i32;
                        let mut rs = rope_style;
                        let mut p0 = pos0 as i32;
                        let mut mp = self.max_pos as i32;
                        let mut e = eps;
                        let mut rms = if use_swa_rope { 1.0f32 } else { self.cfg.rope_mscale };
                        let mut ats = self.cfg.attn_temp_scale;
                        let mut atf = self.cfg.attn_temp_floor;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kp).cast(),
                            ptr::addr_of_mut!(vp).cast(),
                            ptr::addr_of_mut!(qn).cast(),
                            ptr::addr_of_mut!(kn).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(hd).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(rs).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(e).cast(),
                            ptr::addr_of_mut!(rms).cast(),
                            ptr::addr_of_mut!(ats).cast(),
                            ptr::addr_of_mut!(atf).cast(),
                        ];
                        self.launch_fn(
                            "std_qk_norm_rope_kv",
                            ((self.cfg.n_head + self.cfg.n_head_kv) as u32, m as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }

                    // 0-Barrier Wave32 Vectorized 4-Query Tiled Causal GQA Prefill (or generic tile4 / compat fallback)
                    if self.fast_kernels_enabled && self.prefill_fast_attn {
                        let w32_name = match self.cfg.head_dim {
                            64 => Some("std_gqa_prefill_w32_hd64"),
                            128 => Some("std_gqa_prefill_w32_hd128"),
                            256 => Some("std_gqa_prefill_w32_hd256"),
                            _ => None,
                        };
                        if let Some(kname) = w32_name {
                            let mut qp = s.q.ptr();
                            let mut kcp = kc;
                            let mut vcp = vc;
                            let mut ao = s.attn_out.ptr();
                            let mut nh = self.cfg.n_head as i32;
                            let mut nkv = self.cfg.n_head_kv as i32;
                            let mut p0 = pos0 as i32;
                            let mut mt = m as i32;
                            let mut mp = self.max_pos as i32;
                            let mut sc = kq_scale;
                            let mut sw = swa_win;
                            let mut cap = softcap;
                            let mut snk = layer.attn_sinks.unwrap_or(ptr::null_mut());
                            let mut args = [
                                ptr::addr_of_mut!(qp).cast(),
                                ptr::addr_of_mut!(kcp).cast(),
                                ptr::addr_of_mut!(vcp).cast(),
                                ptr::addr_of_mut!(ao).cast(),
                                ptr::addr_of_mut!(nh).cast(),
                                ptr::addr_of_mut!(nkv).cast(),
                                ptr::addr_of_mut!(p0).cast(),
                                ptr::addr_of_mut!(mt).cast(),
                                ptr::addr_of_mut!(mp).cast(),
                                ptr::addr_of_mut!(sc).cast(),
                                ptr::addr_of_mut!(sw).cast(),
                                ptr::addr_of_mut!(cap).cast(),
                                ptr::addr_of_mut!(snk).cast(),
                            ];
                            self.launch_fn(
                                kname,
                                (self.cfg.n_head as u32, m.div_ceil(16) as u32, 1),
                                (128, 1, 1),
                                &mut args,
                            )?;
                        } else {
                            let mut qp = s.q.ptr();
                            let mut kcp = kc;
                            let mut vcp = vc;
                            let mut ao = s.attn_out.ptr();
                            let mut nh = self.cfg.n_head as i32;
                            let mut nkv = self.cfg.n_head_kv as i32;
                            let mut hd = self.cfg.head_dim as i32;
                            let mut p0 = pos0 as i32;
                            let mut mt = m as i32;
                            let mut mp = self.max_pos as i32;
                            let mut sc = kq_scale;
                            let mut sw = swa_win;
                            let mut cap = softcap;
                            let mut snk = layer.attn_sinks.unwrap_or(ptr::null_mut());
                            let mut args = [
                                ptr::addr_of_mut!(qp).cast(),
                                ptr::addr_of_mut!(kcp).cast(),
                                ptr::addr_of_mut!(vcp).cast(),
                                ptr::addr_of_mut!(ao).cast(),
                                ptr::addr_of_mut!(nh).cast(),
                                ptr::addr_of_mut!(nkv).cast(),
                                ptr::addr_of_mut!(hd).cast(),
                                ptr::addr_of_mut!(p0).cast(),
                                ptr::addr_of_mut!(mt).cast(),
                                ptr::addr_of_mut!(mp).cast(),
                                ptr::addr_of_mut!(sc).cast(),
                                ptr::addr_of_mut!(sw).cast(),
                                ptr::addr_of_mut!(cap).cast(),
                                ptr::addr_of_mut!(snk).cast(),
                            ];
                            self.launch_fn(
                                "std_gqa_prefill_tile4",
                                (self.cfg.n_head as u32, m.div_ceil(4) as u32, 1),
                                (256, 1, 1),
                                &mut args,
                            )?;
                        }
                    } else {
                        let mut qp = s.q.ptr();
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut ao = s.attn_out.ptr();
                        let mut nh = self.cfg.n_head as i32;
                        let mut nkv = self.cfg.n_head_kv as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut p0 = pos0 as i32;
                        let mut mp = self.max_pos as i32;
                        let mut sc = kq_scale;
                        let mut sw = swa_win;
                        let mut cap = softcap;
                        let mut snk = layer.attn_sinks.unwrap_or(ptr::null_mut());
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(ao).cast(),
                            ptr::addr_of_mut!(nh).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(hd).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(sw).cast(),
                            ptr::addr_of_mut!(cap).cast(),
                            ptr::addr_of_mut!(snk).cast(),
                        ];
                        self.launch_fn("std_gqa_prefill", (self.cfg.n_head as u32, m as u32, 1), (256, 1, 1), &mut args)?;
                    }
                }
                AttnWeights::MlaAbsorbed {
                    q_a,
                    q_direct,
                    kv_a_mqa,
                    kv_a_norm,
                    k_b,
                    v_b,
                } => {
                    let kv_lora = self.cfg.kv_lora_rank;
                    let qk_nope = self.cfg.qk_nope_dim;
                    let rope_d = self.cfg.rope_dim;
                    let k_dim = kv_lora + rope_d;
                    let v_hd = self.cfg.v_head_dim;
                    let nh = self.cfg.n_head;
                    let kv_cmpr_pe = s.mla_kv_cmpr_pe.as_ref().unwrap().ptr();
                    let q_nope_q8 = s.mla_q_nope_q8.as_ref().unwrap().ptr();
                    let q_mla = s.mla_q_mla.as_ref().unwrap().ptr();
                    let latent = s.mla_latent.as_ref().unwrap().ptr();
                    let latent_q8 = s.mla_latent_q8.as_ref().unwrap().ptr();

                    if let Some((qa, qan, qb)) = q_a {
                        let qa_buf = s.mla_q_a.as_ref().unwrap().ptr();
                        let qa_q8 = s.mla_q_a_q8.as_ref().unwrap().ptr();
                        self.proj(qa, s.x_q8.ptr(), qa_buf, d, self.cfg.q_lora_rank, m, ptr::null_mut())?;
                        let mut x = qa_buf;
                        let mut w = *qan;
                        let mut xn: Ptr = ptr::null_mut();
                        let mut q8 = qa_q8;
                        let mut di = self.cfg.q_lora_rank as i32;
                        let mut e = eps;
                        let mut args = [
                            ptr::addr_of_mut!(x).cast(),
                            ptr::addr_of_mut!(w).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(q8).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(e).cast(),
                        ];
                        self.launch_fn("std_rms_norm_pack", (1, m as u32, 1), (256, 1, 1), &mut args)?;
                        self.proj(qb, qa_q8, s.q.ptr(), self.cfg.q_lora_rank, q_dim, m, ptr::null_mut())?;
                    } else if let Some(qd) = q_direct {
                        self.proj(qd, s.x_q8.ptr(), s.q.ptr(), d, q_dim, m, ptr::null_mut())?;
                    }
                    self.proj(kv_a_mqa, s.x_q8.ptr(), kv_cmpr_pe, d, k_dim, m, ptr::null_mut())?;
                    {
                        let mut qr = s.q.ptr();
                        let mut kvc = kv_cmpr_pe;
                        let mut kvn = *kv_a_norm;
                        let mut inv = self.inv_freq.ptr();
                        let mut kcp = kc;
                        let mut qnq = q_nope_q8;
                        let mut qmp = q_mla;
                        let mut nhi = nh as i32;
                        let mut mt = m as i32;
                        let mut kvl = kv_lora as i32;
                        let mut qkn = qk_nope as i32;
                        let mut rd = rope_d as i32;
                        let mut p0 = pos0 as i32;
                        let mut e = eps;
                        let mut rms = self.cfg.rope_mscale;
                        let mut args = [
                            ptr::addr_of_mut!(qr).cast(),
                            ptr::addr_of_mut!(kvc).cast(),
                            ptr::addr_of_mut!(kvn).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(qnq).cast(),
                            ptr::addr_of_mut!(qmp).cast(),
                            ptr::addr_of_mut!(nhi).cast(),
                            ptr::addr_of_mut!(mt).cast(),
                            ptr::addr_of_mut!(kvl).cast(),
                            ptr::addr_of_mut!(qkn).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(e).cast(),
                            ptr::addr_of_mut!(rms).cast(),
                        ];
                        self.launch_fn(
                            "std_mla_prep_kv_absorbed_batch",
                            ((nh + 1) as u32, m as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    // wk_b: head-major q_nope_q8 [nh, m, qk_nope] -> head-major q_mla [nh, m, k_dim] (0..kv_lora)
                    self.batched_proj_tile4(k_b, q_nope_q8, q_mla, qk_nope, kv_lora, m, m * k_dim, k_dim, nh)?;
                    if self.fast_kernels_enabled && self.prefill_fast_attn && k_dim == 576 && kv_lora == 512 {
                        let mut qp = q_mla;
                        let mut kcp = kc;
                        let mut ao = latent;
                        let mut mt = m as i32;
                        let mut p0 = pos0 as i32;
                        let mut sc = kq_scale;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(ao).cast(),
                            ptr::addr_of_mut!(mt).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                        ];
                        self.launch_fn(
                            "std_mla_absorbed_prefill_w32_576",
                            (nh as u32, m.div_ceil(8) as u32, 1),
                            (128, 1, 1),
                            &mut args,
                        )?;
                    } else {
                        let mut qp = q_mla;
                        let mut kcp = kc;
                        let mut vcp = kc;
                        let mut ao = latent;
                        let mut nhi = nh as i32;
                        let mut nkv = 1i32;
                        let mut kd = k_dim as i32;
                        let mut vd = kv_lora as i32;
                        let mut vs = k_dim as i32;
                        let mut p0 = pos0 as i32;
                        let mut mt = m as i32;
                        let mut mp = self.max_pos as i32;
                        let mut sc = kq_scale;
                        let mut hm = 1i32;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(ao).cast(),
                            ptr::addr_of_mut!(nhi).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(kd).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(vs).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(mt).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(hm).cast(),
                        ];
                        self.launch_fn(
                            "std_asym_gqa_prefill_tile4",
                            (nh as u32, m.div_ceil(4) as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    self.pack_q8(latent, latent_q8, kv_lora, nh * m)?;
                    // wv_b: head-major latent_q8 [nh, m, kv_lora] -> token-major attn_out [m, nh * v_hd]
                    self.batched_proj_tile4(v_b, latent_q8, s.attn_out.ptr(), kv_lora, v_hd, m, v_hd, nh * v_hd, nh)?;
                }
                AttnWeights::MlaLegacy {
                    q_a,
                    q_direct,
                    kv_a_mqa,
                    kv_a_norm,
                    kv_b,
                } => {
                    let kv_lora = self.cfg.kv_lora_rank;
                    let qk_nope = self.cfg.qk_nope_dim;
                    let rope_d = self.cfg.rope_dim;
                    let k_dim = qk_nope + rope_d;
                    let v_hd = self.cfg.v_head_dim;
                    let nh = self.cfg.n_head;
                    let kv_cmpr_pe = s.mla_kv_cmpr_pe.as_ref().unwrap().ptr();
                    let kv_cmpr_q8 = s.mla_kv_cmpr_q8.as_ref().unwrap().ptr();
                    let kv_b_out = s.mla_kv_b_out.as_ref().unwrap().ptr();

                    if let Some((qa, qan, qb)) = q_a {
                        let qa_buf = s.mla_q_a.as_ref().unwrap().ptr();
                        let qa_q8 = s.mla_q_a_q8.as_ref().unwrap().ptr();
                        self.proj(qa, s.x_q8.ptr(), qa_buf, d, self.cfg.q_lora_rank, m, ptr::null_mut())?;
                        let mut x = qa_buf;
                        let mut w = *qan;
                        let mut xn: Ptr = ptr::null_mut();
                        let mut q8 = qa_q8;
                        let mut di = self.cfg.q_lora_rank as i32;
                        let mut e = eps;
                        let mut args = [
                            ptr::addr_of_mut!(x).cast(),
                            ptr::addr_of_mut!(w).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(q8).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(e).cast(),
                        ];
                        self.launch_fn("std_rms_norm_pack", (1, m as u32, 1), (256, 1, 1), &mut args)?;
                        self.proj(qb, qa_q8, s.q.ptr(), self.cfg.q_lora_rank, q_dim, m, ptr::null_mut())?;
                    } else if let Some(qd) = q_direct {
                        self.proj(qd, s.x_q8.ptr(), s.q.ptr(), d, q_dim, m, ptr::null_mut())?;
                    }
                    self.proj(kv_a_mqa, s.x_q8.ptr(), kv_cmpr_pe, d, kv_lora + rope_d, m, ptr::null_mut())?;
                    {
                        let mut qp = s.q.ptr();
                        let mut kvc = kv_cmpr_pe;
                        let mut kvn = *kv_a_norm;
                        let mut inv = self.inv_freq.ptr();
                        let mut kvq = kv_cmpr_q8;
                        let mut nhi = nh as i32;
                        let mut kvl = kv_lora as i32;
                        let mut qkn = qk_nope as i32;
                        let mut rd = rope_d as i32;
                        let mut p0 = pos0 as i32;
                        let mut e = eps;
                        let mut rms = self.cfg.rope_mscale;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kvc).cast(),
                            ptr::addr_of_mut!(kvn).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(kvq).cast(),
                            ptr::addr_of_mut!(nhi).cast(),
                            ptr::addr_of_mut!(kvl).cast(),
                            ptr::addr_of_mut!(qkn).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(e).cast(),
                            ptr::addr_of_mut!(rms).cast(),
                        ];
                        self.launch_fn(
                            "std_mla_legacy_norm_rope_batch",
                            ((nh + 1) as u32, m as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    self.proj(kv_b, kv_cmpr_q8, kv_b_out, kv_lora, nh * (qk_nope + v_hd), m, ptr::null_mut())?;
                    {
                        let mut kbo = kv_b_out;
                        let mut kvc = kv_cmpr_pe;
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut nhi = nh as i32;
                        let mut kvl = kv_lora as i32;
                        let mut qkn = qk_nope as i32;
                        let mut rd = rope_d as i32;
                        let mut vd = v_hd as i32;
                        let mut p0 = pos0 as i32;
                        let mut mp = self.max_pos as i32;
                        let mut args = [
                            ptr::addr_of_mut!(kbo).cast(),
                            ptr::addr_of_mut!(kvc).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(nhi).cast(),
                            ptr::addr_of_mut!(kvl).cast(),
                            ptr::addr_of_mut!(qkn).cast(),
                            ptr::addr_of_mut!(rd).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                        ];
                        self.launch_fn(
                            "std_mla_legacy_scatter_kv_batch",
                            (nh as u32, m as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    {
                        let mut qp = s.q.ptr();
                        let mut kcp = kc;
                        let mut vcp = vc;
                        let mut ao = s.attn_out.ptr();
                        let mut nhi = nh as i32;
                        let mut nkv = nh as i32;
                        let mut kd = k_dim as i32;
                        let mut vd = v_hd as i32;
                        let mut vs = v_hd as i32;
                        let mut p0 = pos0 as i32;
                        let mut mt = m as i32;
                        let mut mp = self.max_pos as i32;
                        let mut sc = kq_scale;
                        let mut hm = 0i32;
                        let mut args = [
                            ptr::addr_of_mut!(qp).cast(),
                            ptr::addr_of_mut!(kcp).cast(),
                            ptr::addr_of_mut!(vcp).cast(),
                            ptr::addr_of_mut!(ao).cast(),
                            ptr::addr_of_mut!(nhi).cast(),
                            ptr::addr_of_mut!(nkv).cast(),
                            ptr::addr_of_mut!(kd).cast(),
                            ptr::addr_of_mut!(vd).cast(),
                            ptr::addr_of_mut!(vs).cast(),
                            ptr::addr_of_mut!(p0).cast(),
                            ptr::addr_of_mut!(mt).cast(),
                            ptr::addr_of_mut!(mp).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(hm).cast(),
                        ];
                        self.launch_fn(
                            "std_asym_gqa_prefill_tile4",
                            (nh as u32, m.div_ceil(4) as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                }
            }

            // Fast 8-lane pack attn_out -> O projection + optional Post-Norm + residual add into s.hidden
            self.pack_q8(s.attn_out.ptr(), s.x_q8.ptr(), o_in_dim, m)?;
            if let Some(pn) = layer.attn_post_norm {
                self.proj_ex(&layer.attn_o, s.x_q8.ptr(), s.branch.ptr(), layer.o_bias, ptr::null_mut(), o_in_dim, d, m)?;
                let mut hp = s.hidden.ptr();
                let mut bp = s.branch.ptr();
                let mut wp = pn;
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(hp).cast(),
                    ptr::addr_of_mut!(bp).cast(),
                    ptr::addr_of_mut!(wp).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_residual_add", (1, m as u32, 1), (256, 1, 1), &mut args)?;
            } else {
                self.proj_ex(&layer.attn_o, s.x_q8.ptr(), ptr::null_mut(), layer.o_bias, s.hidden.ptr(), o_in_dim, d, m)?;
            }

            // Pre-FFN RMSNorm + 8-lane Q8_1 pack (+ FP32 x_norm when MoE)
            {
                let mut x = s.hidden.ptr();
                let mut w = layer.ffn_norm;
                let mut xn: Ptr = if matches!(layer.ffn, FfnWeights::Moe { .. }) {
                    s.x_norm.ptr()
                } else {
                    ptr::null_mut()
                };
                let mut q8 = s.x_q8.ptr();
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(x).cast(),
                    ptr::addr_of_mut!(w).cast(),
                    ptr::addr_of_mut!(xn).cast(),
                    ptr::addr_of_mut!(q8).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_pack", (1, m as u32, 1), (256, 1, 1), &mut args)?;
            }

            // Batched FFN: Dense (WMMA / Tile-4) or Zero-Sync Expert-Grouped Tile-4 MoE
            match &layer.ffn {
                FfnWeights::Dense { gate, up, down } => {
                    let ff = self.cfg.ff;
                    self.proj(gate, s.x_q8.ptr(), s.ffn_gate.ptr(), d, ff, m, ptr::null_mut())?;
                    self.proj(up, s.x_q8.ptr(), s.ffn_up.ptr(), d, ff, m, ptr::null_mut())?;
                    {
                        let mut gp = s.ffn_gate.ptr();
                        let mut up_p = s.ffn_up.ptr();
                        let mut out_q8 = s.ffn_q8.ptr();
                        let mut ffi = ff as i32;
                        let mut am = act_mode;
                        let mut args = [
                            ptr::addr_of_mut!(gp).cast(),
                            ptr::addr_of_mut!(up_p).cast(),
                            ptr::addr_of_mut!(out_q8).cast(),
                            ptr::addr_of_mut!(ffi).cast(),
                            ptr::addr_of_mut!(am).cast(),
                        ];
                        self.launch_fn(
                            "std_swiglu_pack",
                            ((ff / 32).div_ceil(32) as u32, m as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }
                    if let Some(pn) = layer.ffn_post_norm {
                        self.proj_ex(down, s.ffn_q8.ptr(), s.branch.ptr(), None, ptr::null_mut(), ff, d, m)?;
                        let mut hp = s.hidden.ptr();
                        let mut bp = s.branch.ptr();
                        let mut wp = pn;
                        let mut di = d as i32;
                        let mut e = eps;
                        let mut args = [
                            ptr::addr_of_mut!(hp).cast(),
                            ptr::addr_of_mut!(bp).cast(),
                            ptr::addr_of_mut!(wp).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(e).cast(),
                        ];
                        self.launch_fn("std_rms_norm_residual_add", (1, m as u32, 1), (256, 1, 1), &mut args)?;
                    } else {
                        self.proj_ex(down, s.ffn_q8.ptr(), ptr::null_mut(), None, s.hidden.ptr(), ff, d, m)?;
                    }
                }
                FfnWeights::Moe {
                    router,
                    router_bias,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    gate_exps_bias,
                    up_exps_bias,
                    down_exps_bias,
                    shared_gate_inp,
                    shared,
                } => {
                    let top_k = self.cfg.top_k;
                    let ff_exp = self.cfg.ff_exp;
                    let total_assign = m * top_k;
                    let moe_slots = top_k + usize::from(shared.is_some());
                    let sc_buf = s.moe_scores.as_ref().unwrap().ptr();
                    let ids_buf = s.moe_ids.as_ref().unwrap().ptr();
                    let w_buf = s.moe_w.as_ref().unwrap().ptr();
                    let mg_buf = s.moe_gate.as_ref().unwrap().ptr();
                    let mu_buf = s.moe_up.as_ref().unwrap().ptr();
                    let md_buf = s.moe_down.as_ref().unwrap().ptr();
                    let mq_buf = s.moe_q8.as_ref().unwrap().ptr();
                    let gx_buf = s.moe_grouped_x_q8.as_ref().unwrap().ptr();
                    let btok_buf = s.moe_bucket_tok.as_ref().unwrap().ptr();
                    let bexp_buf = s.moe_bucket_exp.as_ref().unwrap().ptr();
                    let inv_buf = s.moe_inv_slot.as_ref().unwrap().ptr();
                    let tasks_buf = s.moe_tasks.as_ref().unwrap().ptr();
                    let ntasks_buf = s.moe_n_tasks.as_ref().unwrap().ptr();

                    // 1. Batched Router GEMV + Top-K Selection
                    {
                        let mut wr = *router;
                        let mut br = router_bias.unwrap_or(ptr::null_mut());
                        let mut xn = s.x_norm.ptr();
                        let mut sc = sc_buf;
                        let mut di = d as i32;
                        let mut ne = self.cfg.n_expert as i32;
                        let mut args = [
                            ptr::addr_of_mut!(wr).cast(),
                            ptr::addr_of_mut!(br).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(ne).cast(),
                        ];
                        self.launch_fn(
                            "std_router_gemv_batch",
                            (self.cfg.n_expert.div_ceil(4) as u32, m as u32, 1),
                            (128, 1, 1),
                            &mut args,
                        )?;
                    }
                    {
                        let mut sc = sc_buf;
                        let mut wsh = shared_gate_inp.unwrap_or(ptr::null_mut());
                        let mut xn = s.x_norm.ptr();
                        let mut ids = ids_buf;
                        let mut tw = w_buf;
                        let mut di = d as i32;
                        let mut ne = self.cfg.n_expert as i32;
                        let mut tk = top_k as i32;
                        let mut norm = i32::from(self.cfg.norm_topk_prob);
                        let mut ws = self.cfg.expert_weight_scale;
                        let mut hsh = i32::from(shared.is_some());
                        let mut gf = self.cfg.gating_func;
                        let mut epb = exp_probs_b.unwrap_or(ptr::null_mut());
                        let mut ng = self.cfg.n_expert_groups as i32;
                        let mut ngu = self.cfg.n_group_used as i32;
                        let mut args = [
                            ptr::addr_of_mut!(sc).cast(),
                            ptr::addr_of_mut!(wsh).cast(),
                            ptr::addr_of_mut!(xn).cast(),
                            ptr::addr_of_mut!(ids).cast(),
                            ptr::addr_of_mut!(tw).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(ne).cast(),
                            ptr::addr_of_mut!(tk).cast(),
                            ptr::addr_of_mut!(norm).cast(),
                            ptr::addr_of_mut!(ws).cast(),
                            ptr::addr_of_mut!(hsh).cast(),
                            ptr::addr_of_mut!(gf).cast(),
                            ptr::addr_of_mut!(epb).cast(),
                            ptr::addr_of_mut!(ng).cast(),
                            ptr::addr_of_mut!(ngu).cast(),
                        ];
                        self.launch_fn("std_router_select_topk_batch", (m as u32, 1, 1), (256, 1, 1), &mut args)?;
                    }

                    // 2. Deterministic GPU Expert Bucketing + Q8 Gather (0 host syncs)
                    {
                        let mut ids = ids_buf;
                        let mut bt = btok_buf;
                        let mut be = bexp_buf;
                        let mut inv = inv_buf;
                        let mut tk_out = tasks_buf;
                        let mut nt_out = ntasks_buf;
                        let mut mt = m as i32;
                        let mut tk = top_k as i32;
                        let mut ne = self.cfg.n_expert as i32;
                        let mut args = [
                            ptr::addr_of_mut!(ids).cast(),
                            ptr::addr_of_mut!(bt).cast(),
                            ptr::addr_of_mut!(be).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(tk_out).cast(),
                            ptr::addr_of_mut!(nt_out).cast(),
                            ptr::addr_of_mut!(mt).cast(),
                            ptr::addr_of_mut!(tk).cast(),
                            ptr::addr_of_mut!(ne).cast(),
                        ];
                        self.launch_fn("std_moe_group_tasks", (1, 1, 1), (256, 1, 1), &mut args)?;
                    }
                    {
                        let nb = d / 32;
                        let mut xq = s.x_q8.ptr();
                        let mut bt = btok_buf;
                        let mut gq = gx_buf;
                        let mut nbi = nb as i32;
                        let mut args = [
                            ptr::addr_of_mut!(xq).cast(),
                            ptr::addr_of_mut!(bt).cast(),
                            ptr::addr_of_mut!(gq).cast(),
                            ptr::addr_of_mut!(nbi).cast(),
                        ];
                        self.launch_fn(
                            "std_moe_gather_q8",
                            (nb.div_ceil(256) as u32, total_assign as u32, 1),
                            (256, 1, 1),
                            &mut args,
                        )?;
                    }

                    // 3. Expert-Grouped Tile-4 Gate + Up + GLU + Q8 Pack (or sorted L2-hot Compat fallback)
                    let mgu_fi = if self.fast_kernels_enabled && gate_exps.fmt == up_exps.fmt {
                        fast_fmt_idx(gate_exps.fmt, d)
                    } else {
                        None
                    };
                    if let Some(fi) = mgu_fi {
                        let mut wg = gate_exps.ptr;
                        let mut wu = up_exps.ptr;
                        let mut gq = gx_buf;
                        let mut oa = mg_buf;
                        let mut tk_in = tasks_buf;
                        let mut nt_in = ntasks_buf;
                        let mut ci = d as i32;
                        let mut ri = ff_exp as i32;
                        let mut sg = gate_exps.expert_stride;
                        let mut su = up_exps.expert_stride;
                        let mut bg = gate_exps_bias.unwrap_or(ptr::null_mut());
                        let mut bu = up_exps_bias.unwrap_or(ptr::null_mut());
                        let mut am = act_mode;
                        let mut args = [
                            ptr::addr_of_mut!(wg).cast(),
                            ptr::addr_of_mut!(wu).cast(),
                            ptr::addr_of_mut!(gq).cast(),
                            ptr::addr_of_mut!(oa).cast(),
                            ptr::addr_of_mut!(tk_in).cast(),
                            ptr::addr_of_mut!(nt_in).cast(),
                            ptr::addr_of_mut!(ci).cast(),
                            ptr::addr_of_mut!(ri).cast(),
                            ptr::addr_of_mut!(sg).cast(),
                            ptr::addr_of_mut!(su).cast(),
                            ptr::addr_of_mut!(bg).cast(),
                            ptr::addr_of_mut!(bu).cast(),
                            ptr::addr_of_mut!(am).cast(),
                        ];
                        unsafe {
                            self.hip.launch(
                                self.fast.moe_grouped_gu[fi],
                                (ff_exp.div_ceil(4) as u32, total_assign as u32, 1),
                                (128, 1, 1),
                                0,
                                self.hip.stream,
                                &mut args,
                            )?;
                        }
                        self.pack_q8(mg_buf, mq_buf, ff_exp, total_assign)?;
                    } else {
                        self.moe_proj_slots(gate_exps, gx_buf, mg_buf, d, ff_exp, bexp_buf, true, total_assign)?;
                        if let Some(bg) = *gate_exps_bias {
                            let mut buf = mg_buf;
                            let mut bp = bg;
                            let mut ids = bexp_buf;
                            let mut ci = ff_exp as i32;
                            let mut args = [ptr::addr_of_mut!(buf).cast(), ptr::addr_of_mut!(bp).cast(), ptr::addr_of_mut!(ids).cast(), ptr::addr_of_mut!(ci).cast()];
                            self.launch_fn("std_add_expert_bias", (ff_exp.div_ceil(256) as u32, total_assign as u32, 1), (256, 1, 1), &mut args)?;
                        }
                        self.moe_proj_slots(up_exps, gx_buf, mu_buf, d, ff_exp, bexp_buf, true, total_assign)?;
                        if let Some(bu) = *up_exps_bias {
                            let mut buf = mu_buf;
                            let mut bp = bu;
                            let mut ids = bexp_buf;
                            let mut ci = ff_exp as i32;
                            let mut args = [ptr::addr_of_mut!(buf).cast(), ptr::addr_of_mut!(bp).cast(), ptr::addr_of_mut!(ids).cast(), ptr::addr_of_mut!(ci).cast()];
                            self.launch_fn("std_add_expert_bias", (ff_exp.div_ceil(256) as u32, total_assign as u32, 1), (256, 1, 1), &mut args)?;
                        }
                        let mut gp = mg_buf;
                        let mut up_p = mu_buf;
                        let mut out_q8 = mq_buf;
                        let mut ffi = ff_exp as i32;
                        let mut am = act_mode;
                        let mut args = [
                            ptr::addr_of_mut!(gp).cast(),
                            ptr::addr_of_mut!(up_p).cast(),
                            ptr::addr_of_mut!(out_q8).cast(),
                            ptr::addr_of_mut!(ffi).cast(),
                            ptr::addr_of_mut!(am).cast(),
                        ];
                        self.launch_fn("std_swiglu_pack", ((ff_exp / 32).div_ceil(32) as u32, total_assign as u32, 1), (256, 1, 1), &mut args)?;
                    }

                    // 4. Expert-Grouped Tile-4 Down + Deterministic Non-Atomic Scatter-Add into hidden[m, d]
                    let mdn_fi = if self.fast_kernels_enabled {
                        fast_fmt_idx(down_exps.fmt, ff_exp)
                    } else {
                        None
                    };
                    if let Some(fi) = mdn_fi {
                        let mut wd = down_exps.ptr;
                        let mut gq = mq_buf;
                        let mut od = md_buf;
                        let mut tk_in = tasks_buf;
                        let mut nt_in = ntasks_buf;
                        let mut ci = ff_exp as i32;
                        let mut ri = d as i32;
                        let mut sd = down_exps.expert_stride;
                        let mut args = [
                            ptr::addr_of_mut!(wd).cast(),
                            ptr::addr_of_mut!(gq).cast(),
                            ptr::addr_of_mut!(od).cast(),
                            ptr::addr_of_mut!(tk_in).cast(),
                            ptr::addr_of_mut!(nt_in).cast(),
                            ptr::addr_of_mut!(ci).cast(),
                            ptr::addr_of_mut!(ri).cast(),
                            ptr::addr_of_mut!(sd).cast(),
                        ];
                        unsafe {
                            self.hip.launch(
                                self.fast.moe_grouped_down[fi],
                                (d.div_ceil(4) as u32, total_assign as u32, 1),
                                (128, 1, 1),
                                0,
                                self.hip.stream,
                                &mut args,
                            )?;
                        }
                    } else {
                        self.moe_proj_slots(down_exps, mq_buf, md_buf, ff_exp, d, bexp_buf, true, total_assign)?;
                    }
                    {
                        let mut hp = s.hidden.ptr();
                        let mut dg = md_buf;
                        let mut tw = w_buf;
                        let mut inv = inv_buf;
                        let mut bd = down_exps_bias.unwrap_or(ptr::null_mut());
                        let mut ids = ids_buf;
                        let mut di = d as i32;
                        let mut tk = top_k as i32;
                        let mut ms = moe_slots as i32;
                        let mut args = [
                            ptr::addr_of_mut!(hp).cast(),
                            ptr::addr_of_mut!(dg).cast(),
                            ptr::addr_of_mut!(tw).cast(),
                            ptr::addr_of_mut!(inv).cast(),
                            ptr::addr_of_mut!(bd).cast(),
                            ptr::addr_of_mut!(ids).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(tk).cast(),
                            ptr::addr_of_mut!(ms).cast(),
                        ];
                        self.launch_fn("std_moe_scatter_add_batch", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut args)?;
                    }

                    // 5. Optional Shared Expert (full M-token batched WMMA / Tile-4)
                    if let Some((sg, su, sd)) = shared {
                        let fsh = self.cfg.ff_shared;
                        self.proj(sg, s.x_q8.ptr(), s.ffn_gate.ptr(), d, fsh, m, ptr::null_mut())?;
                        self.proj(su, s.x_q8.ptr(), s.ffn_up.ptr(), d, fsh, m, ptr::null_mut())?;
                        {
                            let mut gp = s.ffn_gate.ptr();
                            let mut up_p = s.ffn_up.ptr();
                            let mut out_q8 = s.ffn_q8.ptr();
                            let mut fshi = fsh as i32;
                            let mut am = 0i32;
                            let mut args = [
                                ptr::addr_of_mut!(gp).cast(),
                                ptr::addr_of_mut!(up_p).cast(),
                                ptr::addr_of_mut!(out_q8).cast(),
                                ptr::addr_of_mut!(fshi).cast(),
                                ptr::addr_of_mut!(am).cast(),
                            ];
                            self.launch_fn("std_swiglu_pack", ((fsh / 32).div_ceil(32) as u32, m as u32, 1), (256, 1, 1), &mut args)?;
                        }
                        self.proj(sd, s.ffn_q8.ptr(), s.branch.ptr(), fsh, d, m, ptr::null_mut())?;
                        let mut hp = s.hidden.ptr();
                        let mut dp = s.branch.ptr();
                        let mut tw = w_buf;
                        let mut di = d as i32;
                        let mut tk = top_k as i32;
                        let mut ms = moe_slots as i32;
                        let mut args = [
                            ptr::addr_of_mut!(hp).cast(),
                            ptr::addr_of_mut!(dp).cast(),
                            ptr::addr_of_mut!(tw).cast(),
                            ptr::addr_of_mut!(di).cast(),
                            ptr::addr_of_mut!(tk).cast(),
                            ptr::addr_of_mut!(ms).cast(),
                        ];
                        self.launch_fn("std_moe_shared_add_batch", (d.div_ceil(256) as u32, m as u32, 1), (256, 1, 1), &mut args)?;
                    }
                }
            }
        }

        // 3. Final RMSNorm + LM Head on last token
        if want_logits {
            let last_hidden = s.hidden.offset((m - 1) * d * 4);
            {
                let mut x = last_hidden;
                let mut w = self.output_norm;
                let mut xn: Ptr = ptr::null_mut();
                let mut q8 = s.x_q8.ptr();
                let mut di = d as i32;
                let mut e = eps;
                let mut args = [
                    ptr::addr_of_mut!(x).cast(),
                    ptr::addr_of_mut!(w).cast(),
                    ptr::addr_of_mut!(xn).cast(),
                    ptr::addr_of_mut!(q8).cast(),
                    ptr::addr_of_mut!(di).cast(),
                    ptr::addr_of_mut!(e).cast(),
                ];
                self.launch_fn("std_rms_norm_pack", (1, 1, 1), (256, 1, 1), &mut args)?;
            }
            self.proj(&self.output, s.x_q8.ptr(), s.logits.ptr(), d, self.cfg.vocab, 1, ptr::null_mut())?;
            if self.cfg.final_logit_softcap > 0.0 {
                let mut lp = s.logits.ptr();
                let mut v = self.cfg.vocab as i32;
                let mut cap = self.cfg.final_logit_softcap;
                let mut args = [ptr::addr_of_mut!(lp).cast(), ptr::addr_of_mut!(v).cast(), ptr::addr_of_mut!(cap).cast()];
                self.launch_fn("std_logit_softcap", (self.cfg.vocab.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args)?;
            }
        }
        Ok(())
    }

    pub(crate) fn read_logits(&self) -> Result<Vec<f32>> {
        self.hip.sync()?;
        let mut out = vec![0f32; self.cfg.vocab];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4)
        };
        self.hip.copy_d2h_sync(bytes, self.scratch.logits.ptr())?;
        Ok(out)
    }

    fn greedy_next(&self) -> Result<usize> {
        let s = &self.scratch;
        {
            let mut lp = s.logits.ptr();
            let mut gp = s.groups.ptr();
            let mut v = self.cfg.vocab as i32;
            let mut args = [
                ptr::addr_of_mut!(lp).cast(),
                ptr::addr_of_mut!(gp).cast(),
                ptr::addr_of_mut!(v).cast(),
            ];
            self.launch_fn("std_argmax_pass1", (256, 1, 1), (256, 1, 1), &mut args)?;
        }
        {
            let mut gp = s.groups.ptr();
            let mut op = s.out_id.ptr();
            let mut args = [ptr::addr_of_mut!(gp).cast(), ptr::addr_of_mut!(op).cast()];
            self.launch_fn("std_argmax_pass2", (1, 1, 1), (256, 1, 1), &mut args)?;
        }
        self.hip.sync()?;
        let mut id = 0i32;
        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr::addr_of_mut!(id).cast::<u8>(), 4) };
        self.hip.copy_d2h_sync(bytes, s.out_id.ptr())?;
        Ok(id.max(0) as usize)
    }

    pub(crate) fn generate(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        end_tokens: &[usize],
        sampler: &mut Sampler,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(usize) -> Result<bool>,
    ) -> Result<(Vec<usize>, GenStats)> {
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt.len() >= self.max_pos {
            return Err(format!("prompt length {} exceeds context {}", prompt.len(), self.max_pos).into());
        }
        let mut stats = GenStats::default();
        let reuse = self.prefix_pool.checkout(&mut self.kv, &self.hip, prompt)?;
        stats.cache_n = reuse;

        // Prefill uncached suffix (Dense chunk=256, MoE/MLA chunk=128 by default; overridable via STD_PREFILL_CHUNK)
        let t_prefill = Instant::now();
        let chunk = self.prefill_chunk;
        let mut pos = reuse;
        while pos < prompt.len() {
            if cancelled() {
                self.hip.sync()?;
                self.prefix_pool.invalidate_active(&mut self.kv);
                return Ok((Vec::new(), stats));
            }
            let end = (pos + chunk).min(prompt.len());
            let is_last = end == prompt.len();
            self.forward_chunk(&prompt[pos..end], pos, is_last)?;
            pos = end;
        }
        self.hip.sync()?;
        stats.prompt = t_prefill.elapsed();
        self.kv.tokens.clear();
        self.kv.tokens.extend_from_slice(prompt);

        let mut generated = Vec::new();
        let fast_greedy = sampler.greedy() && !sampler.has_cpu_filters();
        let t_decode = Instant::now();
        let mut pending_next: Option<usize> = None;
        for step in 0..max_tokens {
            if cancelled() {
                break;
            }
            let next = if let Some(tok) = pending_next.take() {
                tok
            } else if fast_greedy {
                self.greedy_next()?
            } else {
                let logits_host = self.read_logits()?;
                sampler.select(&logits_host)
            };
            sampler.observe(next);
            if end_tokens.contains(&next) {
                break;
            }
            generated.push(next);
            if !emit(next)? {
                break;
            }
            if step + 1 == max_tokens || self.kv.tokens.len() + 1 >= self.max_pos {
                break;
            }
            let cur_pos = self.kv.tokens.len();
            pending_next = self.step_decode_m1(next, cur_pos, true, fast_greedy)?;
            self.kv.tokens.push(next);
        }
        self.hip.sync()?;
        stats.predicted = t_decode.elapsed();
        Ok((generated, stats))
    }
}

// ============================================================================
// Layer 2 GPU Self-Test: Synthetic GGUF Generator + Pure-FP64 Rust Reference
// ============================================================================

struct SynthSpec<'a> {
    name: &'static str,
    arch: &'a str,
    n_layer: usize,
    n_embd: usize,
    ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope_dim: usize,
    vocab: usize,
    n_expert: usize,
    top_k: usize,
    ff_exp: usize,
    ff_shared: usize,
    has_bias: bool,
    has_qk_norm: bool,
    has_rope_freqs: bool,
    tied_emb: bool,
    has_post_norm: bool,
    has_o_bias: bool,
    swa_window: u32,
    use_yarn: bool,
    attn_temp_scale: f32,
    fused_qkv_ffn: bool,
    has_sinks: bool,
    has_moe_bias: bool,
    weight_fmt: u32, // 0=F32, 1=F16, 2=Q4_0, 6=Q5_0, 8=Q8_0, 10=Q2_K, 11=Q3_K, 12=Q4_K, 39=MXFP4
    // Phase 8-A DeepSeek2 MLA options
    is_mla_absorbed: bool,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    v_head_dim: usize,
    n_layer_dense_lead: usize,
    gating_func: u32, // 0=default, 2=sigmoid
    has_exp_probs_b: bool,
    expert_weight_scale: f32,
}

fn lcg_f32(state: &mut u64, scale: f32) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*state >> 33) as f32) / ((1u32 << 31) as f32) - 0.5;
    u * scale
}

fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x7FFFFF;
    if exp <= 0 {
        if exp < -10 {
            sign
        } else {
            let m = (frac | 0x800000) >> (14 - exp);
            sign | ((m + ((m >> 1) & 1)) >> 1) as u16
        }
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let round = frac + 0x0FFF + ((frac >> 13) & 1);
        sign | (((exp as u32) << 10) + (round >> 13)) as u16
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
    }
}

fn encode_tensor(vals: &[f32], fmt: u32) -> (Vec<u8>, Vec<f64>) {
    match fmt {
        0 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            let mut deq = Vec::with_capacity(vals.len());
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
                deq.push(v as f64);
            }
            (out, deq)
        }
        1 => {
            // F16: 2 B / elem
            let mut out = Vec::with_capacity(vals.len() * 2);
            let mut deq = Vec::with_capacity(vals.len());
            for &v in vals {
                let h = f32_to_f16_bits(v);
                out.extend_from_slice(&h.to_le_bytes());
                deq.push(f16_bits_to_f32(h) as f64);
            }
            (out, deq)
        }
        2 => {
            // Q4_0: 32 elems -> f16 d (2 B) + 16 B nibbles (lo=0..15, hi=16..31) = 18 B
            let mut out = Vec::with_capacity((vals.len() / 32) * 18);
            let mut deq = Vec::with_capacity(vals.len());
            for blk in vals.chunks_exact(32) {
                let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let dh = f32_to_f16_bits(amax / 7.0);
                let d_real = f16_bits_to_f32(dh);
                let id = if d_real > 0.0 { 1.0 / d_real } else { 0.0 };
                let mut q = [0u8; 32];
                for (i, &v) in blk.iter().enumerate() {
                    q[i] = ((v * id).round() as i32 + 8).clamp(0, 15) as u8;
                }
                out.extend_from_slice(&dh.to_le_bytes());
                for j in 0..16 {
                    out.push(q[j] | (q[j + 16] << 4));
                }
                for &qi in &q {
                    deq.push((d_real * (qi as i32 - 8) as f32) as f64);
                }
            }
            (out, deq)
        }
        6 => {
            // Q5_0: 32 elems -> f16 d (2 B) + u32 qh (4 B) + 16 B nibbles = 22 B
            let mut out = Vec::with_capacity((vals.len() / 32) * 22);
            let mut deq = Vec::with_capacity(vals.len());
            for blk in vals.chunks_exact(32) {
                let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let dh = f32_to_f16_bits(amax / 15.0);
                let d_real = f16_bits_to_f32(dh);
                let id = if d_real > 0.0 { 1.0 / d_real } else { 0.0 };
                let mut q = [0u8; 32];
                let mut qh = 0u32;
                for (i, &v) in blk.iter().enumerate() {
                    let qi = ((v * id).round() as i32 + 16).clamp(0, 31) as u8;
                    q[i] = qi;
                    qh |= (((qi >> 4) & 1) as u32) << i;
                }
                out.extend_from_slice(&dh.to_le_bytes());
                out.extend_from_slice(&qh.to_le_bytes());
                for j in 0..16 {
                    out.push((q[j] & 15) | ((q[j + 16] & 15) << 4));
                }
                for &qi in &q {
                    deq.push((d_real * (qi as i32 - 16) as f32) as f64);
                }
            }
            (out, deq)
        }
        8 => {
            // Q8_0: 32 elems -> f16 d (2 B) + 32 i8 (32 B) = 34 B
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            let mut deq = Vec::with_capacity(vals.len());
            for blk in vals.chunks_exact(32) {
                let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 127.0;
                let dh = f32_to_f16_bits(d);
                let d_real = f16_bits_to_f32(dh);
                let id = if d_real > 0.0 { 1.0 / d_real } else { 0.0 };
                out.extend_from_slice(&dh.to_le_bytes());
                for &v in blk {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                    deq.push((d_real * (q as f32)) as f64);
                }
            }
            (out, deq)
        }
        10 => {
            // Q2_K: 256 elems -> scales[16] + qs[64] + f16 d (2 B) + f16 dmin (2 B) = 84 B
            assert_eq!(vals.len() % 256, 0, "Q2_K requires multiple of 256 elements");
            let mut out = Vec::with_capacity((vals.len() / 256) * 84);
            let mut deq = Vec::with_capacity(vals.len());
            for sb in vals.chunks_exact(256) {
                let mut min_pos = [0.0f32; 16];
                let mut scale_f = [0.0f32; 16];
                for is in 0..16 {
                    let sub = &sb[is * 16..(is + 1) * 16];
                    let mn = sub.iter().copied().fold(f32::INFINITY, f32::min);
                    let mx = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    min_pos[is] = (-mn).max(0.0);
                    scale_f[is] = ((mx + min_pos[is]) / 3.0).max(0.0);
                }
                let max_sc = scale_f.iter().copied().fold(0.0f32, f32::max);
                let max_mn = min_pos.iter().copied().fold(0.0f32, f32::max);
                let dh = f32_to_f16_bits(max_sc / 15.0);
                let dmh = f32_to_f16_bits(max_mn / 15.0);
                let d_real = f16_bits_to_f32(dh);
                let dmin_real = f16_bits_to_f32(dmh);
                let mut scales = [0u8; 16];
                let mut qs = [0u8; 64];
                for is in 0..16 {
                    let ls = if d_real > 0.0 {
                        (scale_f[is] / d_real).round().clamp(0.0, 15.0) as u8
                    } else {
                        0
                    };
                    let lm = if dmin_real > 0.0 {
                        (min_pos[is] / dmin_real).round().clamp(0.0, 15.0) as u8
                    } else {
                        0
                    };
                    scales[is] = ls | (lm << 4);
                    let dl = d_real * (ls as f32);
                    let ml = dmin_real * (lm as f32);
                    for k in 0..16 {
                        let e = is * 16 + k;
                        let q = if dl > 0.0 {
                            ((sb[e] + ml) / dl).round().clamp(0.0, 3.0) as u8
                        } else {
                            0
                        };
                        let g = e / 32;
                        let lane = e % 32;
                        let half_idx = g >> 2;
                        let j = g & 3;
                        qs[32 * half_idx + lane] |= q << (2 * j);
                        deq.push((dl * (q as f32) - ml) as f64);
                    }
                }
                out.extend_from_slice(&scales);
                out.extend_from_slice(&qs);
                out.extend_from_slice(&dh.to_le_bytes());
                out.extend_from_slice(&dmh.to_le_bytes());
            }
            (out, deq)
        }
        11 => {
            // Q3_K: 256 elems -> hmask[32] + qs[64] + scales[12] + f16 d (2 B) = 110 B
            assert_eq!(vals.len() % 256, 0, "Q3_K requires multiple of 256 elements");
            let mut out = Vec::with_capacity((vals.len() / 256) * 110);
            let mut deq = Vec::with_capacity(vals.len());
            for sb in vals.chunks_exact(256) {
                let mut scale_f = [0.0f32; 16];
                for k in 0..16 {
                    let amax = sb[k * 16..(k + 1) * 16]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0f32, f32::max);
                    scale_f[k] = amax / 3.0;
                }
                let max_sc = scale_f.iter().copied().fold(0.0f32, f32::max);
                let dh = f32_to_f16_bits(max_sc / 31.0);
                let d_real = f16_bits_to_f32(dh);
                let mut hmask = [0u8; 32];
                let mut qs = [0u8; 64];
                let mut scales = [0u8; 12];
                for k in 0..16 {
                    let mut sc_i = if d_real > 0.0 {
                        (scale_f[k] / d_real).round().clamp(0.0, 31.0) as i32
                    } else {
                        0
                    };
                    // Exercise both positive and negative signed 6-bit scales (-32..=31)
                    if (k & 1) == 1 && sc_i > 0 {
                        sc_i = -sc_i;
                    }
                    let us = (sc_i + 32) as u8;
                    scales[k & 7] |= (us & 15) << (4 * (k >> 3));
                    scales[8 + (k & 3)] |= ((us >> 4) & 3) << (2 * (k >> 2));
                    let dl = d_real * (sc_i as f32);
                    for m in 0..16 {
                        let e = k * 16 + m;
                        let q_s = if dl != 0.0 {
                            (sb[e] / dl).round().clamp(-4.0, 3.0) as i32
                        } else {
                            0
                        };
                        let q_u = (q_s + 4) as u8;
                        let g = e / 32;
                        let lane = e % 32;
                        let half_idx = g >> 2;
                        let j = g & 3;
                        qs[32 * half_idx + lane] |= (q_u & 3) << (2 * j);
                        if (q_u & 4) != 0 {
                            hmask[lane] |= 1u8 << g;
                        }
                        deq.push((d_real * ((sc_i * q_s) as f32)) as f64);
                    }
                }
                out.extend_from_slice(&hmask);
                out.extend_from_slice(&qs);
                out.extend_from_slice(&scales);
                out.extend_from_slice(&dh.to_le_bytes());
            }
            (out, deq)
        }
        12 => {
            // Q4_K: 256 elems -> f16 d (2 B) + f16 dmin (2 B) + scales[12] + qs[128] = 144 B
            assert_eq!(vals.len() % 256, 0, "Q4_K requires multiple of 256 elements");
            let mut out = Vec::with_capacity((vals.len() / 256) * 144);
            let mut deq = Vec::with_capacity(vals.len());
            for sb in vals.chunks_exact(256) {
                let mut min_pos = [0.0f32; 8];
                let mut scale_f = [0.0f32; 8];
                for g in 0..8 {
                    let sub = &sb[g * 32..(g + 1) * 32];
                    let mn = sub.iter().copied().fold(f32::INFINITY, f32::min);
                    let mx = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    min_pos[g] = (-mn).max(0.0);
                    scale_f[g] = ((mx + min_pos[g]) / 15.0).max(0.0);
                }
                let max_sc = scale_f.iter().copied().fold(0.0f32, f32::max);
                let max_mn = min_pos.iter().copied().fold(0.0f32, f32::max);
                let dh = f32_to_f16_bits(max_sc / 63.0);
                let dmh = f32_to_f16_bits(max_mn / 63.0);
                let d_real = f16_bits_to_f32(dh);
                let dmin_real = f16_bits_to_f32(dmh);
                let mut scales = [0u8; 12];
                let mut qs = [0u8; 128];
                for g in 0..8 {
                    let ls = if d_real > 0.0 {
                        (scale_f[g] / d_real).round().clamp(0.0, 63.0) as u8
                    } else {
                        0
                    };
                    let lm = if dmin_real > 0.0 {
                        (min_pos[g] / dmin_real).round().clamp(0.0, 63.0) as u8
                    } else {
                        0
                    };
                    if g < 4 {
                        scales[g] = ls & 63;
                        scales[g + 4] = lm & 63;
                    } else {
                        scales[g + 4] = (ls & 15) | ((lm & 15) << 4);
                        scales[g - 4] |= (ls >> 4) << 6;
                        scales[g] |= (lm >> 4) << 6;
                    }
                    let dl = d_real * (ls as f32);
                    let ml = dmin_real * (lm as f32);
                    let pair = g >> 1;
                    let parity = g & 1;
                    for lane in 0..32 {
                        let e = g * 32 + lane;
                        let q = if dl > 0.0 {
                            ((sb[e] + ml) / dl).round().clamp(0.0, 15.0) as u8
                        } else {
                            0
                        };
                        qs[32 * pair + lane] |= (q & 15) << (4 * parity);
                        deq.push((dl * (q as f32) - ml) as f64);
                    }
                }
                out.extend_from_slice(&dh.to_le_bytes());
                out.extend_from_slice(&dmh.to_le_bytes());
                out.extend_from_slice(&scales);
                out.extend_from_slice(&qs);
            }
            (out, deq)
        }
        39 => {
            // MXFP4: 32 elems -> uint8_t e (E8M0) + qs[16] = 17 B
            assert_eq!(vals.len() % 32, 0, "MXFP4 requires multiple of 32 elements");
            const KVALS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
            let mut out = Vec::with_capacity((vals.len() / 32) * 17);
            let mut deq = Vec::with_capacity(vals.len());
            for blk in vals.chunks_exact(32) {
                let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let e: u8 = if amax <= 0.0 {
                    0
                } else {
                    // d_half = 2^(e - 128), max representable = 12 * d_half = 6 * 2^(e - 127)
                    let target = (amax / 6.0).log2().ceil() as i32 + 127;
                    target.clamp(2, 254) as u8
                };
                let d_half = if e < 2 {
                    f32::from_bits(0x0020_0000u32 << e)
                } else {
                    f32::from_bits(((e as u32) - 1) << 23)
                };
                out.push(e);
                let mut qs = [0u8; 16];
                let mut blk_deq = [0.0f64; 32];
                for j in 0..16 {
                    let pick = |v: f32| -> usize {
                        let mut best_i = 0usize;
                        let mut best_err = f32::INFINITY;
                        for (idx, &kv) in KVALS.iter().enumerate() {
                            let err = (v - (kv as f32) * d_half).abs();
                            if err < best_err {
                                best_err = err;
                                best_i = idx;
                            }
                        }
                        best_i
                    };
                    let i0 = pick(blk[j]);
                    let i1 = pick(blk[j + 16]);
                    qs[j] = (i0 as u8) | ((i1 as u8) << 4);
                    blk_deq[j] = ((KVALS[i0] as f32) * d_half) as f64;
                    blk_deq[j + 16] = ((KVALS[i1] as f32) * d_half) as f64;
                }
                out.extend_from_slice(&qs);
                deq.extend_from_slice(&blk_deq);
            }
            (out, deq)
        }
        _ => unreachable!("synth encoder supports F32/F16/Q4_0/Q5_0/Q8_0/Q2_K/Q3_K/Q4_K/MXFP4"),
    }
}

fn fp64_rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
}

fn fp64_matvec(w: &[f64], x: &[f64], cols: usize, rows: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        y[r] = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
    }
    y
}

fn fp64_apply_rope(vec: &mut [f64], inv_freq: &[f32], pos: usize, style: RopeStyle, mscale: f64) {
    let half = inv_freq.len();
    for i in 0..half {
        let theta = (pos as f64) * (inv_freq[i] as f64);
        let (mut s, mut c) = theta.sin_cos();
        s *= mscale;
        c *= mscale;
        let (i0, i1) = match style {
            RopeStyle::Norm => (2 * i, 2 * i + 1),
            RopeStyle::Neox => (i, i + half),
        };
        let (x0, x1) = (vec[i0], vec[i1]);
        vec[i0] = x0 * c - x1 * s;
        vec[i1] = x0 * s + x1 * c;
    }
}

fn fp64_gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + (0.7978845608_f64 * (x + 0.044715_f64 * x * x * x)).tanh())
}

fn fp64_glu(g: f64, u: f64, act_mode: i32) -> f64 {
    if act_mode == 1 {
        fp64_gelu(g) * u
    } else if act_mode == 2 {
        let gx = g.min(7.0);
        let ux = u.clamp(-7.0, 7.0);
        (gx / (1.0 + (-1.702 * gx).exp())) * (ux + 1.0)
    } else {
        (g / (1.0 + (-g).exp())) * u
    }
}

/// Runs 17 synthetic GGUF tests on RX 7900 XTX comparing all vocab logits against a pure-FP64 Rust oracle.
/// Covers all 11 StdTransformer architectures (llama/qwen2/qwen3/qwen3moe/gemma2/gemma3/mistral3/qwen2moe/phi3/gpt-oss/deepseek2)
/// + all compat-quant formats (20/20 GPU verified) + Fast sudot4 + Graph ON/OFF 0-diff.
pub(crate) fn run_selftest(runtime_bin: &Path) -> Result<()> {
    let base = |name: &'static str, arch: &'static str| SynthSpec {
        name,
        arch,
        n_layer: 2,
        n_embd: 64,
        ff: 128,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 64,
        rope_dim: 64,
        vocab: 64,
        n_expert: 0,
        top_k: 0,
        ff_exp: 0,
        ff_shared: 0,
        has_bias: false,
        has_qk_norm: false,
        has_rope_freqs: false,
        tied_emb: false,
        has_post_norm: false,
        has_o_bias: false,
        swa_window: 0,
        use_yarn: false,
        attn_temp_scale: 0.0,
        fused_qkv_ffn: false,
        has_sinks: false,
        has_moe_bias: false,
        weight_fmt: 0,
        is_mla_absorbed: false,
        q_lora_rank: 0,
        kv_lora_rank: 0,
        v_head_dim: 0,
        n_layer_dense_lead: 0,
        gating_func: 0,
        has_exp_probs_b: false,
        expert_weight_scale: 1.0,
    };
    let specs = [
        SynthSpec { has_rope_freqs: true, ..base("llama_f32_norm_rope_freqs", "llama") },
        SynthSpec { has_bias: true, tied_emb: true, weight_fmt: 8, ..base("qwen2_q8_bias_tied_neox", "qwen2") },
        SynthSpec { has_qk_norm: true, ..base("qwen3_f32_qknorm_qdim_ne_d", "qwen3") },
        SynthSpec {
            ff: 0, n_expert: 8, top_k: 2, ff_exp: 64, ff_shared: 64, has_qk_norm: true,
            ..base("qwen3moe_f32_top2_shared", "qwen3moe")
        },
        SynthSpec { weight_fmt: 1, ..base("llama_f16_compat", "llama") },
        SynthSpec { weight_fmt: 2, ..base("llama_q4_0_compat", "llama") },
        SynthSpec { has_bias: true, weight_fmt: 6, ..base("qwen2_q5_0_compat", "qwen2") },
        SynthSpec {
            n_embd: 256, ff: 512, n_head: 4, n_head_kv: 4, has_qk_norm: true, weight_fmt: 10,
            ..base("qwen3_q2_k_compat", "qwen3")
        },
        SynthSpec {
            n_embd: 256, ff: 512, n_head: 4, n_head_kv: 4, has_qk_norm: true, weight_fmt: 11,
            ..base("qwen3_q3_k_compat", "qwen3")
        },
        SynthSpec {
            n_embd: 256, ff: 512, head_dim: 128, rope_dim: 128, tied_emb: true,
            has_post_norm: true, swa_window: 3, weight_fmt: 12,
            ..base("gemma2_q4k_swa_softcap_postnorm", "gemma2")
        },
        SynthSpec {
            n_embd: 256, ff: 512, head_dim: 256, rope_dim: 256, has_qk_norm: true,
            tied_emb: true, has_post_norm: true, swa_window: 3, weight_fmt: 12,
            ..base("gemma3_q4k_swa51_qknorm_hd256", "gemma3")
        },
        SynthSpec {
            n_embd: 256, ff: 512, head_dim: 128, rope_dim: 128, has_o_bias: true,
            use_yarn: true, attn_temp_scale: 0.1, weight_fmt: 12,
            ..base("mistral3_q4k_yarn_temp_obias", "mistral3")
        },
        SynthSpec {
            n_embd: 256, ff: 0, head_dim: 128, rope_dim: 128, n_expert: 8, top_k: 2,
            ff_exp: 256, ff_shared: 256, has_bias: true, weight_fmt: 12,
            ..base("qwen2moe_q4k_unnorm_shexp", "qwen2moe")
        },
        SynthSpec {
            n_embd: 256, ff: 512, head_dim: 128, rope_dim: 96, has_rope_freqs: true,
            tied_emb: true, fused_qkv_ffn: true, weight_fmt: 12,
            ..base("phi3_q4k_fused_qkv_ffn_longrope", "phi3")
        },
        SynthSpec {
            n_embd: 96, ff: 0, n_head: 4, n_head_kv: 2, n_expert: 8, top_k: 2, ff_exp: 96,
            has_bias: true, has_o_bias: true, swa_window: 3, use_yarn: true, has_sinks: true,
            has_moe_bias: true, weight_fmt: 39,
            ..base("gptoss_mxfp4_sinks_swa_oaimoe", "gpt-oss")
        },
        SynthSpec {
            n_layer: 2, n_embd: 64, ff: 128, n_head: 2, n_head_kv: 1, head_dim: 64, rope_dim: 32,
            n_expert: 8, top_k: 2, ff_exp: 64, ff_shared: 64, weight_fmt: 8,
            is_mla_absorbed: true, q_lora_rank: 64, kv_lora_rank: 64, v_head_dim: 64,
            n_layer_dense_lead: 1, gating_func: 2, has_exp_probs_b: true, expert_weight_scale: 1.8,
            ..base("deepseek2_absorbed_mla_glm47_sigmoid", "deepseek2")
        },
        SynthSpec {
            n_layer: 2, n_embd: 256, ff: 512, n_head: 4, n_head_kv: 4, head_dim: 96, rope_dim: 32,
            n_expert: 8, top_k: 2, ff_exp: 256, ff_shared: 256, use_yarn: true, weight_fmt: 12,
            is_mla_absorbed: false, q_lora_rank: 0, kv_lora_rank: 256, v_head_dim: 64,
            n_layer_dense_lead: 1, gating_func: 0, has_exp_probs_b: false, expert_weight_scale: 1.0,
            ..base("deepseek2_legacy_mla_v2lite_yarn", "deepseek2")
        },
    ];

    let mut report = Vec::new();
    let mut prefix_checks = Vec::new();
    let mut wmma_checks = Vec::new();
    for (idx, sp) in specs.iter().enumerate() {
        let mut seed = 0x1234_5678_9abc_def0u64 ^ ((idx as u64 + 1) * 0x9e37_79b9_7f4a_7c15);
        let mk = |s: &mut u64, n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| lcg_f32(s, scale)).collect()
        };
        let mk_norm = |s: &mut u64, n: usize| -> Vec<f32> {
            (0..n).map(|_| 1.0 + lcg_f32(s, 0.2)).collect()
        };

        let d = sp.n_embd;
        let q_dim = sp.n_head * sp.head_dim;
        let kv_dim = sp.n_head_kv * sp.head_dim;
        let mut raw_tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
        let mut deq_map: BTreeMap<String, Vec<f64>> = BTreeMap::new();

        let mut push_t = |name: String, dims: Vec<usize>, fmt: u32, vals: Vec<f32>| {
            let (bytes, deq) = encode_tensor(&vals, fmt);
            deq_map.insert(name.clone(), deq);
            raw_tensors.push((name, dims, fmt, bytes));
        };

        push_t("token_embd.weight".into(), vec![d, sp.vocab], sp.weight_fmt, mk(&mut seed, d * sp.vocab, 0.5));
        push_t("output_norm.weight".into(), vec![d], 0, mk_norm(&mut seed, d));
        if !sp.tied_emb {
            push_t("output.weight".into(), vec![d, sp.vocab], sp.weight_fmt, mk(&mut seed, d * sp.vocab, 0.5));
        }
        if sp.has_rope_freqs {
            let rf: Vec<f32> = (0..sp.rope_dim / 2).map(|i| 1.0 + 0.05 * (i as f32)).collect();
            if sp.arch == "phi3" {
                push_t("rope_factors_short.weight".into(), vec![sp.rope_dim / 2], 0, rf.clone());
                let rfl: Vec<f32> = (0..sp.rope_dim / 2).map(|i| 1.2 + 0.08 * (i as f32)).collect();
                push_t("rope_factors_long.weight".into(), vec![sp.rope_dim / 2], 0, rfl);
            } else {
                push_t("rope_freqs.weight".into(), vec![sp.rope_dim / 2], 0, rf);
            }
        }
        for il in 0..sp.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            push_t(p("attn_norm.weight"), vec![d], 0, mk_norm(&mut seed, d));
            if sp.arch == "gpt-oss" {
                push_t(p("post_attention_norm.weight"), vec![d], 0, mk_norm(&mut seed, d));
            } else {
                push_t(p("ffn_norm.weight"), vec![d], 0, mk_norm(&mut seed, d));
            }
            if sp.arch == "deepseek2" {
                let qk_nope = sp.head_dim - sp.rope_dim;
                let v_hd = sp.v_head_dim;
                let o_in = sp.n_head * v_hd;
                if sp.q_lora_rank > 0 {
                    push_t(p("attn_q_a.weight"), vec![d, sp.q_lora_rank], sp.weight_fmt, mk(&mut seed, d * sp.q_lora_rank, 0.3));
                    push_t(p("attn_q_a_norm.weight"), vec![sp.q_lora_rank], 0, mk_norm(&mut seed, sp.q_lora_rank));
                    push_t(p("attn_q_b.weight"), vec![sp.q_lora_rank, q_dim], sp.weight_fmt, mk(&mut seed, sp.q_lora_rank * q_dim, 0.3));
                } else {
                    push_t(p("attn_q.weight"), vec![d, q_dim], sp.weight_fmt, mk(&mut seed, d * q_dim, 0.3));
                }
                push_t(p("attn_kv_a_mqa.weight"), vec![d, sp.kv_lora_rank + sp.rope_dim], sp.weight_fmt, mk(&mut seed, d * (sp.kv_lora_rank + sp.rope_dim), 0.3));
                push_t(p("attn_kv_a_norm.weight"), vec![sp.kv_lora_rank], 0, mk_norm(&mut seed, sp.kv_lora_rank));
                if sp.is_mla_absorbed {
                    push_t(p("attn_k_b.weight"), vec![qk_nope, sp.kv_lora_rank, sp.n_head], sp.weight_fmt, mk(&mut seed, qk_nope * sp.kv_lora_rank * sp.n_head, 0.25));
                    push_t(p("attn_v_b.weight"), vec![sp.kv_lora_rank, v_hd, sp.n_head], sp.weight_fmt, mk(&mut seed, sp.kv_lora_rank * v_hd * sp.n_head, 0.25));
                } else {
                    push_t(p("attn_kv_b.weight"), vec![sp.kv_lora_rank, sp.n_head * (qk_nope + v_hd)], sp.weight_fmt, mk(&mut seed, sp.kv_lora_rank * sp.n_head * (qk_nope + v_hd), 0.25));
                }
                push_t(p("attn_output.weight"), vec![o_in, d], sp.weight_fmt, mk(&mut seed, o_in * d, 0.3));
            } else {
                if sp.fused_qkv_ffn {
                    push_t(p("attn_qkv.weight"), vec![d, q_dim + 2 * kv_dim], sp.weight_fmt, mk(&mut seed, d * (q_dim + 2 * kv_dim), 0.3));
                } else {
                    push_t(p("attn_q.weight"), vec![d, q_dim], sp.weight_fmt, mk(&mut seed, d * q_dim, 0.3));
                    push_t(p("attn_k.weight"), vec![d, kv_dim], sp.weight_fmt, mk(&mut seed, d * kv_dim, 0.3));
                    push_t(p("attn_v.weight"), vec![d, kv_dim], sp.weight_fmt, mk(&mut seed, d * kv_dim, 0.3));
                }
                push_t(p("attn_output.weight"), vec![q_dim, d], sp.weight_fmt, mk(&mut seed, q_dim * d, 0.3));
            }
            if sp.has_bias {
                push_t(p("attn_q.bias"), vec![q_dim], 0, mk(&mut seed, q_dim, 0.1));
                push_t(p("attn_k.bias"), vec![kv_dim], 0, mk(&mut seed, kv_dim, 0.1));
                push_t(p("attn_v.bias"), vec![kv_dim], 0, mk(&mut seed, kv_dim, 0.1));
            }
            if sp.has_o_bias {
                push_t(p("attn_output.bias"), vec![d], 0, mk(&mut seed, d, 0.1));
            }
            if sp.has_sinks {
                push_t(p("attn_sinks.weight"), vec![sp.n_head], 0, mk(&mut seed, sp.n_head, 1.0));
            }
            if sp.has_post_norm {
                push_t(p("post_attention_norm.weight"), vec![d], 0, mk_norm(&mut seed, d));
                push_t(p("post_ffw_norm.weight"), vec![d], 0, mk_norm(&mut seed, d));
            }
            if sp.has_qk_norm {
                push_t(p("attn_q_norm.weight"), vec![sp.head_dim], 0, mk_norm(&mut seed, sp.head_dim));
                push_t(p("attn_k_norm.weight"), vec![sp.head_dim], 0, mk_norm(&mut seed, sp.head_dim));
            }
            if sp.n_expert > 0 && il >= sp.n_layer_dense_lead {
                push_t(p("ffn_gate_inp.weight"), vec![d, sp.n_expert], 0, mk(&mut seed, d * sp.n_expert, 0.4));
                if sp.has_exp_probs_b {
                    push_t(p("exp_probs_b.bias"), vec![sp.n_expert], 0, mk(&mut seed, sp.n_expert, 0.15));
                }
                push_t(p("ffn_gate_exps.weight"), vec![d, sp.ff_exp, sp.n_expert], sp.weight_fmt, mk(&mut seed, d * sp.ff_exp * sp.n_expert, 0.25));
                push_t(p("ffn_up_exps.weight"), vec![d, sp.ff_exp, sp.n_expert], sp.weight_fmt, mk(&mut seed, d * sp.ff_exp * sp.n_expert, 0.25));
                push_t(p("ffn_down_exps.weight"), vec![sp.ff_exp, d, sp.n_expert], sp.weight_fmt, mk(&mut seed, sp.ff_exp * d * sp.n_expert, 0.25));
                if sp.has_moe_bias {
                    push_t(p("ffn_gate_inp.bias"), vec![sp.n_expert], 0, mk(&mut seed, sp.n_expert, 0.2));
                    push_t(p("ffn_gate_exps.bias"), vec![sp.ff_exp, sp.n_expert], 0, mk(&mut seed, sp.ff_exp * sp.n_expert, 0.1));
                    push_t(p("ffn_up_exps.bias"), vec![sp.ff_exp, sp.n_expert], 0, mk(&mut seed, sp.ff_exp * sp.n_expert, 0.1));
                    push_t(p("ffn_down_exps.bias"), vec![d, sp.n_expert], 0, mk(&mut seed, d * sp.n_expert, 0.1));
                }
                if sp.ff_shared > 0 {
                    if sp.arch != "deepseek2" {
                        push_t(p("ffn_gate_inp_shexp.weight"), vec![d], 0, mk(&mut seed, d, 0.2));
                    }
                    push_t(p("ffn_gate_shexp.weight"), vec![d, sp.ff_shared], sp.weight_fmt, mk(&mut seed, d * sp.ff_shared, 0.25));
                    push_t(p("ffn_up_shexp.weight"), vec![d, sp.ff_shared], sp.weight_fmt, mk(&mut seed, d * sp.ff_shared, 0.25));
                    push_t(p("ffn_down_shexp.weight"), vec![sp.ff_shared, d], sp.weight_fmt, mk(&mut seed, sp.ff_shared * d, 0.25));
                }
            } else if sp.fused_qkv_ffn {
                push_t(p("ffn_up.weight"), vec![d, 2 * sp.ff], sp.weight_fmt, mk(&mut seed, d * 2 * sp.ff, 0.25));
                push_t(p("ffn_down.weight"), vec![sp.ff, d], sp.weight_fmt, mk(&mut seed, sp.ff * d, 0.25));
            } else {
                push_t(p("ffn_gate.weight"), vec![d, sp.ff], sp.weight_fmt, mk(&mut seed, d * sp.ff, 0.25));
                push_t(p("ffn_up.weight"), vec![d, sp.ff], sp.weight_fmt, mk(&mut seed, d * sp.ff, 0.25));
                push_t(p("ffn_down.weight"), vec![sp.ff, d], sp.weight_fmt, mk(&mut seed, sp.ff * d, 0.25));
            }
        }

        // Write synthetic GGUF v3 file
        let path = std::env::temp_dir().join(format!("omega-std-selftest-{}-{}.gguf", sp.name, std::process::id()));
        write_synth_gguf(&path, sp, &raw_tensors)?;

        // Verify compat.rs accepts it with 0 issues
        let compat_rep = crate::compat::check_path(&path)?;
        if !compat_rep.is_supported() || !compat_rep.issues.is_empty() {
            let _ = std::fs::remove_file(&path);
            return Err(format!("compat.rs rejected {}: {}", sp.name, compat_rep.error_summary()).into());
        }

        // Run GPU StdEngine: batched prefill 5 tokens (3 + 2 across ALL 17 Dense/MoE/MLA cases!) + decode 1 step
        let mut engine = StdEngine::load(runtime_bin, &path, 128)?;
        let prompt = [3usize, 11, 27, 5, 42];
        engine.forward_chunk(&prompt[..3], 0, false)?;
        engine.forward_chunk(&prompt[3..5], 3, true)?;
        let gpu_logits_p = engine.read_logits()?;
        let next1 = engine.greedy_next()?;
        engine.forward_chunk(&[next1], 5, true)?;
        let gpu_logits_d1 = engine.read_logits()?;

        // Verify HIP Graph ON vs Graph OFF bit-exact parity on the same decode step
        engine.hip_graph_enabled = false;
        engine.forward_chunk(&[next1], 5, true)?;
        let gpu_logits_d1_eager = engine.read_logits()?;
        let graph_max_diff = gpu_logits_d1
            .iter()
            .zip(&gpu_logits_d1_eager)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        engine.hip_graph_enabled = true;

        // Verify Batched Prefill (M=3 + M=2) vs Sequential M=1 Prefill parity
        for (pos, &tok) in prompt.iter().enumerate() {
            engine.forward_chunk(&[tok], pos, pos + 1 == prompt.len())?;
        }
        let gpu_logits_m1 = engine.read_logits()?;
        let batched_vs_m1_max_diff = gpu_logits_p
            .iter()
            .zip(&gpu_logits_m1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        // Phase 8-B Check A: 3-tier StdPrefixPool (Host RAM park + partial LCP restore + Tier-3 NVMe `.okv`) 0-diff parity
        // Run with `wmma_enabled = false` so M=68/71 and M=3/6/54 use identical `sudot4` arithmetic,
        // isolating pure KV cache D2H/H2D/SWA/MLA/.okv bit-exactness (`max_diff == 0.0`).
        if matches!(
            sp.name,
            "llama_f32_norm_rope_freqs"
                | "gemma3_q4k_swa51_qknorm_hd256"
                | "gptoss_mxfp4_sinks_swa_oaimoe"
                | "deepseek2_absorbed_mla_glm47_sigmoid"
        ) {
            let saved_wmma_p = engine.wmma_enabled;
            engine.wmma_enabled = false;
            let turn1: Vec<usize> = (0..68).map(|i| (i * 7 + 3) % sp.vocab).collect();
            let mut branch2 = turn1[..48].to_vec();
            branch2.extend((0..6).map(|i| (i * 11 + 5) % sp.vocab));
            let aux_req: Vec<usize> = vec![turn1[0], turn1[1], 61 % sp.vocab, 62 % sp.vocab, 63 % sp.vocab];

            // Reference: fresh unbroken GPU execution of `branch2`
            engine.invalidate_active_cache();
            engine.forward_chunk(&branch2, 0, true)?;
            let ref_branch_logits = engine.read_logits()?;

            // Test Tier-2 Host RAM park + partial LCP (48 of 68 tokens) restore after interleaved `aux_req`
            let disk_dir = std::env::temp_dir().join(format!("omega-std-okv-{}-{}", sp.name, std::process::id()));
            let _ = std::fs::remove_dir_all(&disk_dir);
            let fp = crate::kv_disk_cache::compute_fingerprint(sp.arch, std::slice::from_ref(&path), None, "selftest");
            engine.set_disk_cache(Some(KvDiskCache::new(disk_dir.clone(), 64 * 1024 * 1024, 64, fp)));

            engine.invalidate_active_cache();
            let r0 = engine.prefix_pool.checkout(&mut engine.kv, &engine.hip, &turn1)?;
            engine.forward_chunk(&turn1[r0..], r0, true)?;
            engine.kv.tokens.clear();
            engine.kv.tokens.extend_from_slice(&turn1);
            engine.maybe_persist_active();

            // Interleaved short auxiliary request parks `turn1` into Host RAM
            let r_aux = engine.prefix_pool.checkout(&mut engine.kv, &engine.hip, &aux_req)?;
            engine.forward_chunk(&aux_req[r_aux..], r_aux, true)?;
            engine.kv.tokens.clear();
            engine.kv.tokens.extend_from_slice(&aux_req);

            // Resume `branch2` -> must restore exact 48-token prefix from Host RAM and produce 0.0 max_diff!
            let r_ram = engine.prefix_pool.checkout(&mut engine.kv, &engine.hip, &branch2)?;
            engine.forward_chunk(&branch2[r_ram..], r_ram, true)?;
            let ram_logits = engine.read_logits()?;
            let ram_diff = ref_branch_logits
                .iter()
                .zip(&ram_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            // Test Tier-3 NVMe `.okv` disk restore on a fresh pool (RAM cleared, >=64 token match)
            let mut turn2_full = turn1.clone();
            turn2_full.extend_from_slice(&[9 % sp.vocab, 13 % sp.vocab, 19 % sp.vocab]);
            engine.invalidate_active_cache();
            engine.forward_chunk(&turn2_full, 0, true)?;
            let ref_disk_logits = engine.read_logits()?;

            engine.prefix_pool = StdPrefixPool::from_env(Some(KvDiskCache::new(
                disk_dir.clone(),
                64 * 1024 * 1024,
                64,
                fp,
            )));
            engine.invalidate_active_cache();
            let r_disk = engine.prefix_pool.checkout(&mut engine.kv, &engine.hip, &turn2_full)?;
            engine.forward_chunk(&turn2_full[r_disk..], r_disk, true)?;
            let disk_logits = engine.read_logits()?;
            let disk_diff = ref_disk_logits
                .iter()
                .zip(&disk_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let _ = std::fs::remove_dir_all(&disk_dir);
            engine.wmma_enabled = saved_wmma_p;

            let p_ok = r_ram == 48 && ram_diff == 0.0 && r_disk == 68 && disk_diff == 0.0;
            prefix_checks.push(serde_json::json!({
                "case": sp.name,
                "arch": sp.arch,
                "ram_lcp_restored": r_ram,
                "ram_restore_max_diff": ram_diff,
                "disk_lcp_restored": r_disk,
                "disk_restore_max_diff": disk_diff,
                "pass": p_ok,
            }));
        }

        // Phase 8-B Check B: Long-Batch Prefill (M = 72 >= 64) Chunk Invariance (`0.0`),
        // Exact (`wmma=false`) & Marlin/FP16 WMMA (`wmma=true`) vs Sequential M=1
        if matches!(
            sp.name,
            "gemma2_q4k_swa_softcap_postnorm"
                | "qwen2moe_q4k_unnorm_shexp"
                | "deepseek2_absorbed_mla_glm47_sigmoid"
                | "deepseek2_legacy_mla_v2lite_yarn"
        ) {
            let long_p: Vec<usize> = (0..72).map(|i| (i * 5 + 1) % sp.vocab).collect();
            for (pos, &tok) in long_p.iter().enumerate() {
                engine.forward_chunk(&[tok], pos, pos + 1 == long_p.len())?;
            }
            let m1_ref = engine.read_logits()?;

            let saved_wmma = engine.wmma_enabled;
            engine.wmma_enabled = false;
            engine.forward_chunk(&long_p, 0, true)?;
            let batch_exact = engine.read_logits()?;

            engine.forward_chunk(&long_p[..36], 0, false)?;
            engine.forward_chunk(&long_p[36..], 36, true)?;
            let chunked_exact = engine.read_logits()?;
            let chunk_invariance_diff = batch_exact
                .iter()
                .zip(&chunked_exact)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            engine.wmma_enabled = saved_wmma;
            engine.forward_chunk(&long_p, 0, true)?;
            let batch_wmma = engine.read_logits()?;

            let cos_fn = |a: &[f32], b: &[f32]| -> (f32, f64) {
                let mut mx = 0.0f32;
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&x, &y) in a.iter().zip(b) {
                    mx = mx.max((x - y).abs());
                    let (xf, yf) = (x as f64, y as f64);
                    dot += xf * yf;
                    na += xf * xf;
                    nb += yf * yf;
                }
                (mx, dot / (na.sqrt() * nb.sqrt()).max(1e-30))
            };
            let (exact_diff, exact_cos) = cos_fn(&batch_exact, &m1_ref);
            let (wmma_diff, wmma_cos) = cos_fn(&batch_wmma, &m1_ref);
            let w_ok = chunk_invariance_diff == 0.0 && exact_cos > 0.9999 && wmma_cos > 0.999;
            wmma_checks.push(serde_json::json!({
                "case": sp.name,
                "arch": sp.arch,
                "prompt_len": long_p.len(),
                "wmma_active": saved_wmma,
                "chunk_invariance_max_diff": chunk_invariance_diff,
                "m72_exact_vs_m1_max_diff": exact_diff,
                "m72_exact_vs_m1_cosine": exact_cos,
                "m72_wmma_vs_m1_max_diff": wmma_diff,
                "m72_wmma_vs_m1_cosine": wmma_cos,
                "pass": w_ok,
            }));
        }

        // Pure-FP64 reference over the exact same 6 positions (prompt[0..5] + next1)
        let seq = [prompt[0], prompt[1], prompt[2], prompt[3], prompt[4], next1];
        let (ref_logits_p, ref_logits_d1) = run_fp64_reference(&engine.cfg, &deq_map, &seq);

        let check = |gpu: &[f32], refv: &[f64]| -> (f64, f64, bool, f64) {
            let mut max_abs = 0.0f64;
            let (mut dot, mut ng, mut nr) = (0.0f64, 0.0f64, 0.0f64);
            for (&g, &r) in gpu.iter().zip(refv) {
                let gf = g as f64;
                max_abs = max_abs.max((gf - r).abs());
                dot += gf * r;
                ng += gf * gf;
                nr += r * r;
            }
            let cos = dot / (ng.sqrt() * nr.sqrt()).max(1e-30);
            let top_g = gpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let mut sorted_r: Vec<(usize, f64)> = refv.iter().copied().enumerate().collect();
            sorted_r.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top_r = sorted_r[0].0;
            let gap = if sorted_r.len() >= 2 { sorted_r[0].1 - sorted_r[1].1 } else { f64::INFINITY };
            (max_abs, cos, top_g == top_r, gap)
        };
        let (max_p, cos_p, top_p, gap_p) = check(&gpu_logits_p, &ref_logits_p);
        let (max_d, cos_d, top_d, gap_d) = check(&gpu_logits_d1, &ref_logits_d1);

        drop(engine);
        let _ = std::fs::remove_file(&path);

        let cos_ok = cos_p > 0.999 && cos_d > 0.999;
        let top_ok_p = top_p || gap_p < max_p * 2.0;
        let top_ok_d = top_d || gap_d < max_d * 2.0;
        let graph_ok = graph_max_diff == 0.0;
        let ok = cos_ok && top_ok_p && top_ok_d && graph_ok;
        report.push(serde_json::json!({
            "case": sp.name,
            "arch": sp.arch,
            "weight_fmt": sp.weight_fmt,
            "prefill_max_abs": max_p,
            "prefill_cosine": cos_p,
            "prefill_top1_match": top_p,
            "prefill_ref_top1_gap": gap_p,
            "decode_max_abs": max_d,
            "decode_cosine": cos_d,
            "decode_top1_match": top_d,
            "decode_ref_top1_gap": gap_d,
            "graph_vs_eager_max_diff": graph_max_diff,
            "batched_vs_m1_max_diff": batched_vs_m1_max_diff,
            "pass": ok,
        }));
    }

    // Extra Phase 8-B Check: 0-barrier Wave32 Absorbed MLA `k_dim=576, v_dim=512` (`std_mla_absorbed_prefill_w32_576`)
    {
        let sp576 = SynthSpec {
            n_layer: 1,
            n_embd: 64,
            ff: 128,
            n_head: 2,
            n_head_kv: 1,
            head_dim: 128,
            rope_dim: 64,
            n_expert: 0,
            top_k: 0,
            ff_exp: 0,
            ff_shared: 0,
            weight_fmt: 8,
            is_mla_absorbed: true,
            q_lora_rank: 64,
            kv_lora_rank: 512,
            v_head_dim: 64,
            n_layer_dense_lead: 1,
            ..base("deepseek2_absorbed_mla576_w32", "deepseek2")
        };
        let mut seed = 0x5760_5120_1234_5678u64;
        let mk = |s: &mut u64, n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| lcg_f32(s, scale)).collect()
        };
        let mk_norm = |s: &mut u64, n: usize| -> Vec<f32> {
            (0..n).map(|_| 1.0 + lcg_f32(s, 0.2)).collect()
        };
        let d = sp576.n_embd;
        let q_dim = sp576.n_head * sp576.head_dim;
        let qk_nope = sp576.head_dim - sp576.rope_dim;
        let v_hd = sp576.v_head_dim;
        let o_in = sp576.n_head * v_hd;
        let mut raw_tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
        let mut push_t = |name: String, dims: Vec<usize>, fmt: u32, vals: Vec<f32>| {
            let (bytes, _) = encode_tensor(&vals, fmt);
            raw_tensors.push((name, dims, fmt, bytes));
        };
        push_t("token_embd.weight".into(), vec![d, sp576.vocab], 8, mk(&mut seed, d * sp576.vocab, 0.5));
        push_t("output_norm.weight".into(), vec![d], 0, mk_norm(&mut seed, d));
        push_t("output.weight".into(), vec![d, sp576.vocab], 8, mk(&mut seed, d * sp576.vocab, 0.5));
        push_t("blk.0.attn_norm.weight".into(), vec![d], 0, mk_norm(&mut seed, d));
        push_t("blk.0.ffn_norm.weight".into(), vec![d], 0, mk_norm(&mut seed, d));
        push_t("blk.0.attn_q_a.weight".into(), vec![d, 64], 8, mk(&mut seed, d * 64, 0.3));
        push_t("blk.0.attn_q_a_norm.weight".into(), vec![64], 0, mk_norm(&mut seed, 64));
        push_t("blk.0.attn_q_b.weight".into(), vec![64, q_dim], 8, mk(&mut seed, 64 * q_dim, 0.3));
        push_t("blk.0.attn_kv_a_mqa.weight".into(), vec![d, 576], 8, mk(&mut seed, d * 576, 0.3));
        push_t("blk.0.attn_kv_a_norm.weight".into(), vec![512], 0, mk_norm(&mut seed, 512));
        push_t("blk.0.attn_k_b.weight".into(), vec![qk_nope, 512, sp576.n_head], 8, mk(&mut seed, qk_nope * 512 * sp576.n_head, 0.25));
        push_t("blk.0.attn_v_b.weight".into(), vec![512, v_hd, sp576.n_head], 8, mk(&mut seed, 512 * v_hd * sp576.n_head, 0.25));
        push_t("blk.0.attn_output.weight".into(), vec![o_in, d], 8, mk(&mut seed, o_in * d, 0.3));
        push_t("blk.0.ffn_gate.weight".into(), vec![d, sp576.ff], 8, mk(&mut seed, d * sp576.ff, 0.25));
        push_t("blk.0.ffn_up.weight".into(), vec![d, sp576.ff], 8, mk(&mut seed, d * sp576.ff, 0.25));
        push_t("blk.0.ffn_down.weight".into(), vec![sp576.ff, d], 8, mk(&mut seed, sp576.ff * d, 0.25));

        let path576 = std::env::temp_dir().join(format!("omega-std-selftest-mla576-{}.gguf", std::process::id()));
        write_synth_gguf(&path576, &sp576, &raw_tensors)?;
        let mut eng576 = StdEngine::load(runtime_bin, &path576, 128)?;
        let long_p: Vec<usize> = (0..72).map(|i| (i * 5 + 1) % sp576.vocab).collect();
        for (pos, &tok) in long_p.iter().enumerate() {
            eng576.forward_chunk(&[tok], pos, pos + 1 == long_p.len())?;
        }
        let m1_ref = eng576.read_logits()?;

        let saved_wmma = eng576.wmma_enabled;
        eng576.wmma_enabled = false;
        eng576.forward_chunk(&long_p, 0, true)?;
        let batch_exact = eng576.read_logits()?;
        eng576.forward_chunk(&long_p[..37], 0, false)?;
        eng576.forward_chunk(&long_p[37..], 37, true)?;
        let chunked_exact = eng576.read_logits()?;
        let chunk_inv = batch_exact.iter().zip(&chunked_exact).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        eng576.wmma_enabled = saved_wmma;
        eng576.forward_chunk(&long_p, 0, true)?;
        let batch_wmma = eng576.read_logits()?;
        drop(eng576);
        let _ = std::fs::remove_file(&path576);

        let cos_fn = |a: &[f32], b: &[f32]| -> (f32, f64) {
            let mut mx = 0.0f32;
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                mx = mx.max((x - y).abs());
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            (mx, dot / (na.sqrt() * nb.sqrt()).max(1e-30))
        };
        let (exact_diff, exact_cos) = cos_fn(&batch_exact, &m1_ref);
        let (wmma_diff, wmma_cos) = cos_fn(&batch_wmma, &m1_ref);
        wmma_checks.push(serde_json::json!({
            "case": sp576.name,
            "arch": sp576.arch,
            "prompt_len": long_p.len(),
            "wmma_active": saved_wmma,
            "chunk_invariance_max_diff": chunk_inv,
            "m72_exact_vs_m1_max_diff": exact_diff,
            "m72_exact_vs_m1_cosine": exact_cos,
            "m72_wmma_vs_m1_max_diff": wmma_diff,
            "m72_wmma_vs_m1_cosine": wmma_cos,
            "pass": chunk_inv == 0.0 && exact_cos > 0.9999 && wmma_cos > 0.999,
        }));
    }
    let cases_ok = report.iter().all(|r| r["pass"].as_bool().unwrap_or(false));
    let prefix_ok = prefix_checks.iter().all(|r| r["pass"].as_bool().unwrap_or(false));
    let wmma_ok = wmma_checks.iter().all(|r| r["pass"].as_bool().unwrap_or(false));
    let all_passed = cases_ok && prefix_ok && wmma_ok;
    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "all_passed": all_passed,
        "cases": report,
        "prefix_pool_checks": prefix_checks,
        "long_prefill_wmma_checks": wmma_checks,
    }))?);
    if !all_passed {
        return Err("one or more std-selftest cases FAILED".into());
    }
    Ok(())
}

fn run_fp64_reference(
    cfg: &StdConfig,
    deq: &BTreeMap<String, Vec<f64>>,
    seq: &[usize],
) -> (Vec<f64>, Vec<f64>) {
    let d = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let eps = cfg.eps as f64;
    let scale = cfg.attn_scale as f64;
    let embd_scale = cfg.embd_scale as f64;
    let mut k_hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); cfg.n_layer];
    let mut v_hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); cfg.n_layer];
    let mut logits_at_4 = Vec::new();
    let mut logits_at_5 = Vec::new();

    for (pos, &tok) in seq.iter().enumerate() {
        let te = &deq["token_embd.weight"];
        let mut h: Vec<f64> = te[tok * d..(tok + 1) * d].iter().map(|&v| v * embd_scale).collect();
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let is_swa = cfg.swa_pattern.get(il).copied().unwrap_or(false);
            let use_swa_rope = is_swa && cfg.inv_freq_swa.is_some();
            let inv_f = if use_swa_rope { cfg.inv_freq_swa.as_ref().unwrap() } else { &cfg.inv_freq };
            let mscale = if use_swa_rope { 1.0 } else { cfg.rope_mscale as f64 };
            let q_temp_mult = if cfg.attn_temp_scale != 0.0 && cfg.attn_temp_floor > 0.0 {
                (((pos as f64) / (cfg.attn_temp_floor as f64)).floor() + 1.0).ln() * (cfg.attn_temp_scale as f64) + 1.0
            } else {
                1.0
            };
            let xn = fp64_rms_norm(&h, &deq[&p("attn_norm.weight")], eps);
            let o_in_dim = cfg.o_in_dim();
            let attn_out = if cfg.is_mla {
                let q_raw = if cfg.q_lora_rank > 0 {
                    let qa = fp64_matvec(&deq[&p("attn_q_a.weight")], &xn, d, cfg.q_lora_rank);
                    let qan = fp64_rms_norm(&qa, &deq[&p("attn_q_a_norm.weight")], eps);
                    fp64_matvec(&deq[&p("attn_q_b.weight")], &qan, cfg.q_lora_rank, q_dim)
                } else {
                    fp64_matvec(&deq[&p("attn_q.weight")], &xn, d, q_dim)
                };
                let kv_lora = cfg.kv_lora_rank;
                let qk_nope = cfg.qk_nope_dim;
                let rope_d = cfg.rope_dim;
                let v_hd = cfg.v_head_dim;
                let kv_raw = fp64_matvec(&deq[&p("attn_kv_a_mqa.weight")], &xn, d, kv_lora + rope_d);
                let kv_cmpr = fp64_rms_norm(&kv_raw[..kv_lora], &deq[&p("attn_kv_a_norm.weight")], eps);
                let mut k_pe = kv_raw[kv_lora..].to_vec();
                fp64_apply_rope(&mut k_pe, inv_f, pos, cfg.rope_style, mscale);

                if cfg.is_mla_absorbed {
                    let k_dim = kv_lora + rope_d;
                    let mut kc = Vec::with_capacity(k_dim);
                    kc.extend_from_slice(&kv_cmpr);
                    kc.extend_from_slice(&k_pe);
                    k_hist[il].push(kc);

                    let kb_all = &deq[&p("attn_k_b.weight")];
                    let vb_all = &deq[&p("attn_v_b.weight")];
                    let mut ao = vec![0.0f64; o_in_dim];
                    for hh in 0..cfg.n_head {
                        let qh = &q_raw[hh * cfg.head_dim..(hh + 1) * cfg.head_dim];
                        let q_nope = &qh[..qk_nope];
                        let mut q_pe = qh[qk_nope..].to_vec();
                        fp64_apply_rope(&mut q_pe, inv_f, pos, cfg.rope_style, mscale);
                        let kb_h = &kb_all[hh * qk_nope * kv_lora..(hh + 1) * qk_nope * kv_lora];
                        let mut q_mla = fp64_matvec(kb_h, q_nope, qk_nope, kv_lora);
                        q_mla.extend_from_slice(&q_pe);

                        let mut scores = Vec::with_capacity(pos + 1);
                        for t in 0..=pos {
                            let kh = &k_hist[il][t];
                            let s: f64 = q_mla.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f64>() * scale;
                            scores.push(s);
                        }
                        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        let mut latent = vec![0.0f64; kv_lora];
                        for t in 0..=pos {
                            let prob = exps[t] / sum;
                            let vh = &k_hist[il][t][..kv_lora];
                            for j in 0..kv_lora { latent[j] += prob * vh[j]; }
                        }
                        let vb_h = &vb_all[hh * kv_lora * v_hd..(hh + 1) * kv_lora * v_hd];
                        let out_h = fp64_matvec(vb_h, &latent, kv_lora, v_hd);
                        ao[hh * v_hd..(hh + 1) * v_hd].copy_from_slice(&out_h);
                    }
                    ao
                } else {
                    let kv_b_out = fp64_matvec(&deq[&p("attn_kv_b.weight")], &kv_cmpr, kv_lora, cfg.n_head * (qk_nope + v_hd));
                    let mut k_all = Vec::with_capacity(cfg.n_head * cfg.head_dim);
                    let mut v_all = Vec::with_capacity(cfg.n_head * v_hd);
                    for hh in 0..cfg.n_head {
                        let sl = &kv_b_out[hh * (qk_nope + v_hd)..(hh + 1) * (qk_nope + v_hd)];
                        k_all.extend_from_slice(&sl[..qk_nope]);
                        k_all.extend_from_slice(&k_pe);
                        v_all.extend_from_slice(&sl[qk_nope..]);
                    }
                    k_hist[il].push(k_all);
                    v_hist[il].push(v_all);

                    let mut ao = vec![0.0f64; o_in_dim];
                    for hh in 0..cfg.n_head {
                        let mut qh = q_raw[hh * cfg.head_dim..(hh + 1) * cfg.head_dim].to_vec();
                        fp64_apply_rope(&mut qh[qk_nope..], inv_f, pos, cfg.rope_style, mscale);
                        let mut scores = Vec::with_capacity(pos + 1);
                        for t in 0..=pos {
                            let kh = &k_hist[il][t][hh * cfg.head_dim..(hh + 1) * cfg.head_dim];
                            let s: f64 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f64>() * scale;
                            scores.push(s);
                        }
                        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        for t in 0..=pos {
                            let prob = exps[t] / sum;
                            let vh = &v_hist[il][t][hh * v_hd..(hh + 1) * v_hd];
                            for j in 0..v_hd { ao[hh * v_hd + j] += prob * vh[j]; }
                        }
                    }
                    ao
                }
            } else {
                let (mut q, mut k, mut v) = if let Some(qkv_w) = deq.get(&p("attn_qkv.weight")) {
                    let qkv = fp64_matvec(qkv_w, &xn, d, q_dim + 2 * kv_dim);
                    (
                        qkv[..q_dim].to_vec(),
                        qkv[q_dim..q_dim + kv_dim].to_vec(),
                        qkv[q_dim + kv_dim..].to_vec(),
                    )
                } else {
                    (
                        fp64_matvec(&deq[&p("attn_q.weight")], &xn, d, q_dim),
                        fp64_matvec(&deq[&p("attn_k.weight")], &xn, d, kv_dim),
                        fp64_matvec(&deq[&p("attn_v.weight")], &xn, d, kv_dim),
                    )
                };
                if let Some(b) = deq.get(&p("attn_q.bias")) {
                    for (a, &bv) in q.iter_mut().zip(b) { *a += bv; }
                }
                if let Some(b) = deq.get(&p("attn_k.bias")) {
                    for (a, &bv) in k.iter_mut().zip(b) { *a += bv; }
                }
                if let Some(b) = deq.get(&p("attn_v.bias")) {
                    for (a, &bv) in v.iter_mut().zip(b) { *a += bv; }
                }
                for hh in 0..cfg.n_head {
                    let sl = &mut q[hh * cfg.head_dim..(hh + 1) * cfg.head_dim];
                    if let Some(qn) = deq.get(&p("attn_q_norm.weight")) {
                        let normed = fp64_rms_norm(sl, qn, eps);
                        sl.copy_from_slice(&normed);
                    }
                    fp64_apply_rope(sl, inv_f, pos, cfg.rope_style, mscale);
                    if q_temp_mult != 1.0 {
                        for x in sl.iter_mut() { *x *= q_temp_mult; }
                    }
                }
                for hh in 0..cfg.n_head_kv {
                    let sl = &mut k[hh * cfg.head_dim..(hh + 1) * cfg.head_dim];
                    if let Some(kn) = deq.get(&p("attn_k_norm.weight")) {
                        let normed = fp64_rms_norm(sl, kn, eps);
                        sl.copy_from_slice(&normed);
                    }
                    fp64_apply_rope(sl, inv_f, pos, cfg.rope_style, mscale);
                }
                k_hist[il].push(k);
                v_hist[il].push(v);

                let swa_win = if is_swa { cfg.swa_window } else { 0 };
                let t_start = if swa_win > 0 && (pos + 1) > swa_win { pos + 1 - swa_win } else { 0 };
                let mut ao = vec![0.0f64; q_dim];
                let ratio = cfg.n_head / cfg.n_head_kv;
                for hh in 0..cfg.n_head {
                    let kv_h = hh / ratio;
                    let qh = &q[hh * cfg.head_dim..(hh + 1) * cfg.head_dim];
                    let mut scores = Vec::with_capacity(pos + 1 - t_start);
                    for t in t_start..=pos {
                        let kh = &k_hist[il][t][kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim];
                        let mut s: f64 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f64>() * scale;
                        if cfg.attn_logit_softcap > 0.0 {
                            let cap = cfg.attn_logit_softcap as f64;
                            s = cap * (s / cap).tanh();
                        }
                        scores.push(s);
                    }
                    let mut mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sink = deq.get(&p("attn_sinks.weight")).map(|sw| sw[hh]);
                    if let Some(sv) = sink {
                        mx = mx.max(sv);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let mut sum: f64 = exps.iter().sum();
                    if let Some(sv) = sink {
                        sum += (sv - mx).exp();
                    }
                    for (ti, t) in (t_start..=pos).enumerate() {
                        let prob = exps[ti] / sum;
                        let vh = &v_hist[il][t][kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim];
                        for j in 0..cfg.head_dim {
                            ao[hh * cfg.head_dim + j] += prob * vh[j];
                        }
                    }
                }
                ao
            };
            let mut o_proj = fp64_matvec(&deq[&p("attn_output.weight")], &attn_out, o_in_dim, d);
            if let Some(ob) = deq.get(&p("attn_output.bias")) {
                for (a, &bv) in o_proj.iter_mut().zip(ob) { *a += bv; }
            }
            if !cfg.pre_ffn_from_post_attn {
                if let Some(pn) = deq.get(&p("post_attention_norm.weight")).or_else(|| deq.get(&p("attn_post_norm.weight"))) {
                    o_proj = fp64_rms_norm(&o_proj, pn, eps);
                }
            }
            for j in 0..d { h[j] += o_proj[j]; }

            let ffn_norm_w = if cfg.pre_ffn_from_post_attn {
                &deq[&p("post_attention_norm.weight")]
            } else {
                &deq[&p("ffn_norm.weight")]
            };
            let fn_in = fp64_rms_norm(&h, ffn_norm_w, eps);
            if cfg.is_layer_moe(il) {
                let mut r_logits = fp64_matvec(&deq[&p("ffn_gate_inp.weight")], &fn_in, d, cfg.n_expert);
                if let Some(rb) = deq.get(&p("ffn_gate_inp.bias")) {
                    for (a, &bv) in r_logits.iter_mut().zip(rb) { *a += bv; }
                }
                let epb = deq.get(&p("exp_probs_b.bias"));
                let (order, top_weights): (Vec<usize>, Vec<f64>) = if cfg.gating_func == 1 {
                    let mut ord: Vec<usize> = (0..cfg.n_expert).collect();
                    ord.sort_by(|&a, &b| r_logits[b].total_cmp(&r_logits[a]).then_with(|| a.cmp(&b)));
                    ord.truncate(cfg.top_k);
                    let mx = ord.iter().map(|&e| r_logits[e]).fold(f64::NEG_INFINITY, f64::max);
                    let mut exps: Vec<f64> = ord.iter().map(|&e| (r_logits[e] - mx).exp()).collect();
                    let psum: f64 = exps.iter().sum();
                    for v in &mut exps { *v = (*v / psum) * (cfg.expert_weight_scale as f64); }
                    (ord, exps)
                } else {
                    let probs: Vec<f64> = if cfg.gating_func == 2 {
                        r_logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
                    } else {
                        let mx = r_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let mut ex: Vec<f64> = r_logits.iter().map(|&v| (v - mx).exp()).collect();
                        let psum: f64 = ex.iter().sum();
                        for v in &mut ex { *v /= psum; }
                        ex
                    };
                    let sel: Vec<f64> = match epb {
                        Some(b) => probs.iter().zip(b).map(|(&p, &bv)| p + bv).collect(),
                        None => probs.clone(),
                    };
                    let mut ord: Vec<usize> = (0..cfg.n_expert).collect();
                    ord.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then_with(|| a.cmp(&b)));
                    ord.truncate(cfg.top_k);
                    let top_sum: f64 = ord.iter().map(|&e| probs[e]).sum();
                    let mult = if cfg.norm_topk_prob { cfg.expert_weight_scale as f64 / top_sum } else { cfg.expert_weight_scale as f64 };
                    let ws: Vec<f64> = ord.iter().map(|&e| probs[e] * mult).collect();
                    (ord, ws)
                };
                let ge = &deq[&p("ffn_gate_exps.weight")];
                let ue = &deq[&p("ffn_up_exps.weight")];
                let de = &deq[&p("ffn_down_exps.weight")];
                let geb = deq.get(&p("ffn_gate_exps.bias"));
                let ueb = deq.get(&p("ffn_up_exps.bias"));
                let deb = deq.get(&p("ffn_down_exps.bias"));
                let mut ffn_out = vec![0.0f64; d];
                for (&e, &w) in order.iter().zip(&top_weights) {
                    let mut g = fp64_matvec(&ge[e * d * cfg.ff_exp..(e + 1) * d * cfg.ff_exp], &fn_in, d, cfg.ff_exp);
                    let mut u = fp64_matvec(&ue[e * d * cfg.ff_exp..(e + 1) * d * cfg.ff_exp], &fn_in, d, cfg.ff_exp);
                    if let Some(b) = geb {
                        for j in 0..cfg.ff_exp { g[j] += b[e * cfg.ff_exp + j]; }
                    }
                    if let Some(b) = ueb {
                        for j in 0..cfg.ff_exp { u[j] += b[e * cfg.ff_exp + j]; }
                    }
                    let act: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| fp64_glu(gv, uv, cfg.act_mode)).collect();
                    let mut dn = fp64_matvec(&de[e * cfg.ff_exp * d..(e + 1) * cfg.ff_exp * d], &act, cfg.ff_exp, d);
                    if let Some(b) = deb {
                        for j in 0..d { dn[j] += b[e * d + j]; }
                    }
                    for j in 0..d { ffn_out[j] += w * dn[j]; }
                }
                if cfg.ff_shared > 0 {
                    let sh_w = if let Some(sgi) = deq.get(&p("ffn_gate_inp_shexp.weight")) {
                        let dot: f64 = sgi.iter().zip(&fn_in).map(|(&a, &b)| a * b).sum();
                        1.0 / (1.0 + (-dot).exp())
                    } else {
                        1.0
                    };
                    let g = fp64_matvec(&deq[&p("ffn_gate_shexp.weight")], &fn_in, d, cfg.ff_shared);
                    let u = fp64_matvec(&deq[&p("ffn_up_shexp.weight")], &fn_in, d, cfg.ff_shared);
                    let act: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                    let dn = fp64_matvec(&deq[&p("ffn_down_shexp.weight")], &act, cfg.ff_shared, d);
                    for j in 0..d { ffn_out[j] += sh_w * dn[j]; }
                }
                for j in 0..d { h[j] += ffn_out[j]; }
            } else {
                let (g, u) = if let Some(gw) = deq.get(&p("ffn_gate.weight")) {
                    (
                        fp64_matvec(gw, &fn_in, d, cfg.ff),
                        fp64_matvec(&deq[&p("ffn_up.weight")], &fn_in, d, cfg.ff),
                    )
                } else {
                    let gu = fp64_matvec(&deq[&p("ffn_up.weight")], &fn_in, d, 2 * cfg.ff);
                    (gu[..cfg.ff].to_vec(), gu[cfg.ff..].to_vec())
                };
                let act: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| fp64_glu(gv, uv, cfg.act_mode)).collect();
                let mut dn = fp64_matvec(&deq[&p("ffn_down.weight")], &act, cfg.ff, d);
                if let Some(pn) = deq.get(&p("post_ffw_norm.weight")).or_else(|| deq.get(&p("ffn_post_norm.weight"))) {
                    dn = fp64_rms_norm(&dn, pn, eps);
                }
                for j in 0..d { h[j] += dn[j]; }
            }
        }
        if pos == 4 || pos == 5 {
            let hn = fp64_rms_norm(&h, &deq["output_norm.weight"], eps);
            let ow = deq.get("output.weight").unwrap_or(&deq["token_embd.weight"]);
            let mut lg = fp64_matvec(ow, &hn, d, cfg.vocab);
            if cfg.final_logit_softcap > 0.0 {
                let cap = cfg.final_logit_softcap as f64;
                for v in &mut lg { *v = cap * (*v / cap).tanh(); }
            }
            if pos == 4 { logits_at_4 = lg; } else { logits_at_5 = lg; }
        }
    }
    (logits_at_4, logits_at_5)
}

fn write_synth_gguf(
    path: &Path,
    sp: &SynthSpec<'_>,
    tensors: &[(String, Vec<usize>, u32, Vec<u8>)],
) -> Result<()> {
    let mut buf = Vec::new();
    let write_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let mut kv_u32: Vec<(String, u32)> = vec![
        (format!("{}.block_count", sp.arch), sp.n_layer as u32),
        (format!("{}.embedding_length", sp.arch), sp.n_embd as u32),
        (format!("{}.attention.head_count", sp.arch), sp.n_head as u32),
        (format!("{}.attention.head_count_kv", sp.arch), sp.n_head_kv as u32),
        (
            format!("{}.attention.key_length", sp.arch),
            if sp.is_mla_absorbed { (sp.kv_lora_rank + sp.rope_dim) as u32 } else { sp.head_dim as u32 },
        ),
        (
            format!("{}.attention.value_length", sp.arch),
            if sp.is_mla_absorbed { sp.kv_lora_rank as u32 } else if sp.v_head_dim > 0 { sp.v_head_dim as u32 } else { sp.head_dim as u32 },
        ),
        (format!("{}.rope.dimension_count", sp.arch), sp.rope_dim as u32),
        (format!("{}.context_length", sp.arch), 256),
        ("tokenizer.ggml.eos_token_id".into(), 0),
    ];
    if sp.arch == "deepseek2" {
        if sp.q_lora_rank > 0 {
            kv_u32.push((format!("{}.attention.q_lora_rank", sp.arch), sp.q_lora_rank as u32));
        }
        kv_u32.push((format!("{}.attention.kv_lora_rank", sp.arch), sp.kv_lora_rank as u32));
        if sp.is_mla_absorbed {
            kv_u32.push((format!("{}.attention.key_length_mla", sp.arch), sp.head_dim as u32));
            kv_u32.push((format!("{}.attention.value_length_mla", sp.arch), sp.v_head_dim as u32));
        }
        if sp.n_layer_dense_lead > 0 {
            kv_u32.push((format!("{}.leading_dense_block_count", sp.arch), sp.n_layer_dense_lead as u32));
            kv_u32.push((format!("{}.feed_forward_length", sp.arch), sp.ff as u32));
        }
        if sp.gating_func > 0 {
            kv_u32.push((format!("{}.expert_gating_func", sp.arch), sp.gating_func));
        }
    }
    if sp.n_expert > 0 {
        kv_u32.push((format!("{}.expert_count", sp.arch), sp.n_expert as u32));
        kv_u32.push((format!("{}.expert_used_count", sp.arch), sp.top_k as u32));
        kv_u32.push((format!("{}.expert_feed_forward_length", sp.arch), sp.ff_exp as u32));
        if sp.ff_shared > 0 {
            kv_u32.push((format!("{}.expert_shared_feed_forward_length", sp.arch), sp.ff_shared as u32));
        }
    } else {
        kv_u32.push((format!("{}.feed_forward_length", sp.arch), sp.ff as u32));
    }
    if sp.swa_window > 0 {
        kv_u32.push((format!("{}.attention.sliding_window", sp.arch), sp.swa_window));
    }
    let mut kv_str: Vec<(String, String)> = Vec::new();
    let mut kv_f32: Vec<(String, f32)> = vec![
        (format!("{}.rope.freq_base", sp.arch), if sp.arch == "gemma3" { 1_000_000.0 } else { 10000.0 }),
        (format!("{}.attention.layer_norm_rms_epsilon", sp.arch), 1e-5),
    ];
    if (sp.expert_weight_scale - 1.0).abs() > 1e-6 {
        kv_f32.push((format!("{}.expert_weights_scale", sp.arch), sp.expert_weight_scale));
    }
    if sp.arch == "phi3" {
        kv_u32.push((format!("{}.rope.scaling.original_context_length", sp.arch), 32));
        kv_f32.push((format!("{}.rope.scaling.attn_factor", sp.arch), 1.1902381));
    }
    if sp.arch == "gemma3" {
        kv_str.push((format!("{}.rope.scaling.type", sp.arch), "linear".into()));
        kv_f32.push((format!("{}.rope.scaling.factor", sp.arch), 8.0));
        kv_f32.push((format!("{}.rope.freq_base_swa", sp.arch), 10000.0));
    }
    if sp.use_yarn {
        kv_str.push((format!("{}.rope.scaling.type", sp.arch), "yarn".into()));
        kv_f32.push((format!("{}.rope.scaling.factor", sp.arch), 4.0));
        kv_u32.push((format!("{}.rope.scaling.original_context_length", sp.arch), 2));
        kv_f32.push((format!("{}.rope.scaling.yarn_beta_fast", sp.arch), 32.0));
        kv_f32.push((format!("{}.rope.scaling.yarn_beta_slow", sp.arch), 1.0));
        if sp.arch == "deepseek2" {
            kv_f32.push((format!("{}.rope.scaling.yarn_log_multiplier", sp.arch), 0.0707));
        }
    }
    if sp.attn_temp_scale != 0.0 {
        kv_f32.push((format!("{}.attention.temperature_scale", sp.arch), sp.attn_temp_scale));
    }
    let total_kv = 2 + kv_u32.len() + kv_f32.len() + kv_str.len();

    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(total_kv as u64).to_le_bytes());

    write_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut buf, sp.arch);

    write_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(sp.vocab as u64).to_le_bytes());
    for i in 0..sp.vocab {
        write_str(&mut buf, &format!("t{i}"));
    }

    for (k, v) in &kv_str {
        write_str(&mut buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, v);
    }
    for (k, v) in &kv_u32 {
        write_str(&mut buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in &kv_f32 {
        write_str(&mut buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    let mut rel_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, dims, fmt, data) in tensors {
        write_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        buf.extend_from_slice(&fmt.to_le_bytes());
        buf.extend_from_slice(&rel_off.to_le_bytes());
        offsets.push(rel_off as usize);
        rel_off += (data.len() as u64).next_multiple_of(32);
    }

    let data_start = (buf.len() as u64).next_multiple_of(32) as usize;
    buf.resize(data_start + rel_off as usize, 0);
    for (i, (_, _, _, data)) in tensors.iter().enumerate() {
        let start = data_start + offsets[i];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(path, &buf)?;
    Ok(())
}
