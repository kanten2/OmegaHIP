//! Qwen4-35B-A3B DFlash 2 block-diffusion drafter (`block_size=8`, 5 layers).
//! Zero-copy shares target `token_embd.weight` (`Q5_K`/`IQ4_NL`) and `output.weight` (`Q6_K`),
//! reuses the compiled `dflash` HIP module (`draft_qkv_tiled_m8`, `draft_gate_up_silu_tiled_m8`,
//! `draft_attention_fast2`, `draft_lattice_param`, `draft_walk`) and target verifier `qwen4-mtp` ops.

use super::{batch, mtp, DeviceBuffer, LoadedModule, Matrix, Ptr, QwenHip, Result};
use crate::gguf::Model;
use crate::qwen35::hip_ctx::{CapturedGraph, PinnedBox};
use std::{
    collections::BTreeMap,
    ffi::{c_void, CString},
    path::Path,
};

macro_rules! launch {
    ($hip:expr, $func:expr, $grid:expr, $block:expr, $shared:expr; $($arg:expr),* $(,)?) => {{
        let mut args: [*mut c_void; _] = [$(&mut { $arg } as *mut _ as *mut c_void),*];
        unsafe { $hip.launch($func, $grid, ($block, 1, 1), $shared, $hip.stream, &mut args)?; }
    }};
}

macro_rules! launch_on {
    ($hip:expr, $stream:expr, $func:expr, $grid:expr, $block:expr, $shared:expr; $($arg:expr),* $(,)?) => {{
        let mut args: [*mut c_void; _] = [$(&mut { $arg } as *mut _ as *mut c_void),*];
        unsafe { $hip.launch($func, $grid, ($block, 1, 1), $shared, $stream, &mut args)?; }
    }};
}

/// Lightweight GPU feature tap sink passed into Qwen4 prefill/verify/scalar forward passes.
pub(super) struct TapSink<'a> {
    pub taps: &'a [usize],
    pub features: Ptr,
    pub d: usize,
    pub skip_rows: usize,
    pub max_rows: usize,
}

impl TapSink<'_> {
    #[inline]
    pub(super) fn record_scalar(&self, hip: &QwenHip, layer_idx: usize, mixed: Ptr) -> Result<()> {
        if let Some(slot) = self.taps.iter().position(|&t| t == layer_idx) {
            let bytes = self.d * 4;
            mtp::copy(hip, self.features.wrapping_byte_add(slot * bytes), mixed, bytes)?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn record_batch_with_kernel(
        &self,
        hip: &QwenHip,
        layer_idx: usize,
        mixed: Ptr,
        m: usize,
        tap_copy_fn: Option<Ptr>,
    ) -> Result<()> {
        if let Some(slot) = self.taps.iter().position(|&t| t == layer_idx) {
            let start = self.skip_rows.min(m);
            let count = (m - start).min(self.max_rows);
            if count == 0 {
                return Ok(());
            }
            if let Some(f) = tap_copy_fn.filter(|_| self.d % 4 == 0) {
                let d4 = (self.d / 4) as i32;
                let n_taps = self.taps.len() as i32;
                let slot_i = slot as i32;
                let skip_i = start as i32;
                let gx = (d4 as u32).div_ceil(256);
                let mut a0 = mixed;
                let mut a1 = self.features;
                let mut a2 = d4;
                let mut a3 = n_taps;
                let mut a4 = slot_i;
                let mut a5 = skip_i;
                let mut args = [
                    std::ptr::addr_of_mut!(a0).cast(),
                    std::ptr::addr_of_mut!(a1).cast(),
                    std::ptr::addr_of_mut!(a2).cast(),
                    std::ptr::addr_of_mut!(a3).cast(),
                    std::ptr::addr_of_mut!(a4).cast(),
                    std::ptr::addr_of_mut!(a5).cast(),
                ];
                unsafe {
                    hip.launch(f, (gx, count as u32, 1), (256, 1, 1), 0, hip.stream, &mut args)?;
                }
                return Ok(());
            }
            let bytes = self.d * 4;
            let row_stride = self.taps.len() * bytes;
            for r in 0..count {
                let src = mixed.wrapping_byte_add((start + r) * bytes);
                let dst = self.features.wrapping_byte_add(r * row_stride + slot * bytes);
                mtp::copy(hip, dst, src, bytes)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct QuantMat {
    ptr: Ptr,
    fmt: u32,
}

struct DraftLayer {
    attn_norm: Ptr,
    attn_conv_base: Ptr,
    attn_conv_proj: QuantMat,
    attn_q: QuantMat,
    attn_k: QuantMat,
    attn_v: QuantMat,
    attn_q_norm: Ptr,
    attn_k_norm: Ptr,
    attn_output: QuantMat,
    ffn_norm: Ptr,
    ffn_conv_base: Ptr,
    ffn_conv_proj: QuantMat,
    ffn_gate: QuantMat,
    ffn_up: QuantMat,
    ffn_down: QuantMat,
}

struct DraftIo {
    ids: PinnedBox<[u32; 8]>,
    params: PinnedBox<[i32; 2]>,
    out: PinnedBox<[i32; 16]>,
}

/// Phase 26-B structured draft output: primary chain (Branch A), runner-up fork (Branch B),
/// and per-position calibrated softmax probabilities unpacked from `draft_walk_tree`.
#[derive(Clone, Debug)]
pub(super) struct DraftProposal {
    pub branch_a: Vec<u32>,
    pub branch_b: [u32; 3],
    pub branch_b_len: usize,
    pub prob_a: [f32; 7],
    pub prob_b: [f32; 3],
    pub has_probs: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DraftInjectLayerDesc {
    wk: u64,
    wv: u64,
    k_scale: u64,
    ring_k: u64,
    ring_v: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DraftMegaLayerDesc {
    attn_norm: u64,
    attn_conv_base: u64,
    attn_conv_proj: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_q_norm: u64,
    attn_k_norm: u64,
    attn_output: u64,
    ring_k: u64,
    ring_v: u64,
    ffn_norm: u64,
    ffn_conv_base: u64,
    ffn_conv_proj: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DraftMegaDesc {
    layers: [DraftMegaLayerDesc; 5],
    output_norm: u64,
    x: u64,
    norm: u64,
    coeff: u64,
    q8_buf: u64,
    q: u64,
    k: u64,
    v: u64,
    ctx: u64,
    tmp: u64,
    ffn_act: u64,
    d_params: u64,
    barrier_state: u64,
}

pub(super) struct Qwen4Draft {
    _dflash_mod: LoadedModule,
    ops: BTreeMap<&'static str, Ptr>,
    _weights: DeviceBuffer,
    fc: QuantMat,
    enc_norm: Ptr,
    output_norm: Ptr,
    sel_hidden: QuantMat,
    sel_prev: QuantMat,
    sel_next: QuantMat,
    layers: Vec<DraftLayer>,
    pub taps: Vec<usize>,
    pub features: DeviceBuffer,
    pub features_cap: usize,
    ring: DeviceBuffer,
    inject_descs: DeviceBuffer,
    mega_desc: Option<DeviceBuffer>,
    _mega_barrier: DeviceBuffer,
    params_buf: DeviceBuffer,
    tokens_dev: DeviceBuffer,
    x: DeviceBuffer,
    norm: DeviceBuffer,
    coeff: DeviceBuffer,
    conv: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    ctx: DeviceBuffer,
    tmp: DeviceBuffer,
    ffn_act: DeviceBuffer,
    packed: DeviceBuffer,
    q8_buf: DeviceBuffer,
    io: Option<DraftIo>,
    scores: DeviceBuffer,
    tiles: DeviceBuffer,
    best: DeviceBuffer,
    lattice: DeviceBuffer,
    out_ids: DeviceBuffer,
    pub block: usize,
    pub window: usize,
    pub mask: u32,
    pub len: usize,
    width: usize,
    ff: usize,
    heads: usize,
    kv: usize,
    head_dim: usize,
    rank: usize,
    top_k: usize,
    group: usize,
    kernel: usize,
    vocab: usize,
    eps: f32,
    rope_base: f32,
    cap: f32,
    use_q8_fast: bool,
    use_cs_q8: bool,
    use_draft_fuse: bool,
    use_inject_5l: bool,
    use_p24_draft: bool,
    use_p30_mega: bool,
    p30_mega_grid: u32,
    use_tree_walk: bool,
    use_graph: bool,
    use_short_graph: bool,
    propose_graphs: [Option<CapturedGraph>; 3],
    p26d_graphs: BTreeMap<(usize, usize), CapturedGraph>,
    prof_totals: BTreeMap<&'static str, f64>,
}

impl Qwen4Draft {
    pub(super) fn load(hip: &QwenHip, target: &Model, draft_path: &Path, target_layers: usize, prefill_cap: usize) -> Result<Self> {
        let m = Model::open_architecture(draft_path, "dflash")?;
        let get_u = |k: &str| -> Result<usize> {
            let v = m.meta.get(k).and_then(|x| x.as_u64()).ok_or_else(|| format!("missing {k}"))?;
            Ok(usize::try_from(v)?)
        };
        let get_f = |k: &str, default: f32| -> f32 {
            m.meta.get(k).and_then(|x| x.as_f64()).map_or(default, |v| v as f32)
        };
        let width = get_u("dflash.embedding_length")?;
        let layers_n = get_u("dflash.block_count")?;
        let block = get_u("dflash.block_size")?;
        let window = get_u("dflash.attention.sliding_window")?;
        let group = get_u("dflash.conv_group_size")?;
        let kernel = get_u("dflash.conv_kernel_size")?;
        let rank = get_u("dflash.selector_rank")?;
        let top_k = get_u("dflash.selector_top_k")?;
        let mask = u32::try_from(get_u("tokenizer.ggml.mask_token_id")?)?;
        let heads = get_u("dflash.attention.head_count")?;
        let kv = get_u("dflash.attention.head_count_kv")?;
        let head_dim = get_u("dflash.attention.key_length")?;
        let ff = get_u("dflash.feed_forward_length")?;
        let eps = get_f("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        let rope_base = get_f("dflash.rope.freq_base", 10_000_000.0);
        let cap = get_f("dflash.final_logit_softcapping", 0.0);
        let vocab = m.vocab_size();

        if vocab == 0 || vocab != target.vocab_size() {
            return Err(format!("Qwen4 DFlash2 vocab mismatch: draft={vocab} target={}", target.vocab_size()).into());
        }
        if block != 8
            || head_dim != 128
            || kernel != 2
            || group == 0
            || width == 0
            || width % 128 != 0
            || width % group != 0
            || heads == 0
            || kv == 0
            || heads % kv != 0
            || (heads * head_dim) % 128 != 0
            || ff == 0
            || ff % 128 != 0
            || rank == 0
            || rank % 32 != 0
            || top_k == 0
            || top_k > 64
            || !window.is_power_of_two()
        {
            return Err("unsupported Qwen4 DFlash2 geometry (expected block=8, head_dim=128, kernel=2)".into());
        }

        let tap_shift: i32 = std::env::var("QWEN4_DFLASH_TAP_SHIFT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let raw_taps = m
            .meta
            .get("dflash.target_layers")
            .and_then(|v| v.as_array())
            .ok_or("missing dflash.target_layers")?;
        if raw_taps.is_empty() {
            return Err("Qwen4 DFlash2 dflash.target_layers is empty".into());
        }
        let mut taps = Vec::with_capacity(raw_taps.len());
        for v in raw_taps {
            let raw = i32::try_from(v.as_u64().ok_or("invalid target layer")?)?;
            let shifted = raw + tap_shift;
            if shifted < 0 || (shifted as usize) >= target_layers {
                return Err(format!("dflash target layer {shifted} outside 0..{target_layers}").into());
            }
            taps.push(shifted as usize);
        }

        let feat_cols = width * taps.len();
        let q_dim = heads * head_dim;
        let kv_dim = kv * head_dim;
        let nc = 2 * kernel * (width / group);

        // Validate all tensor formats, exact shapes, and quant block alignment BEFORE GPU upload.
        let check_f32 = |name: &str, expected: &[usize]| -> Result<u64> {
            let t = m.info(name)?;
            validate_f32_tensor(name, t.format, &t.dims, expected)?;
            Ok(t.offset)
        };
        let check_qmat = |name: &str, k: usize, n: usize| -> Result<(u64, u32)> {
            let t = m.info(name)?;
            validate_quant_matrix(name, t.format, &t.dims, k, n)?;
            Ok((t.offset, t.format))
        };

        let fc_meta = check_qmat("fc.weight", feat_cols, width)?;
        let enc_norm_off = check_f32("enc.output_norm.weight", &[width])?;
        let output_norm_off = check_f32("output_norm.weight", &[width])?;
        let sel_hidden_meta = check_qmat("selector_hidden.weight", width, rank)?;
        let sel_prev_meta = check_qmat("selector_predecessor.weight", rank, vocab)?;
        let sel_next_meta = check_qmat("selector_successor.weight", rank, vocab)?;

        let mut layer_metas = Vec::with_capacity(layers_n);
        for i in 0..layers_n {
            layer_metas.push((
                check_f32(&format!("blk.{i}.attn_norm.weight"), &[width])?,
                check_f32(&format!("blk.{i}.attn_conv_base"), &[width, kernel, 2])?,
                check_qmat(&format!("blk.{i}.attn_conv_proj.weight"), width, nc)?,
                check_qmat(&format!("blk.{i}.attn_q.weight"), width, q_dim)?,
                check_qmat(&format!("blk.{i}.attn_k.weight"), width, kv_dim)?,
                check_qmat(&format!("blk.{i}.attn_v.weight"), width, kv_dim)?,
                check_f32(&format!("blk.{i}.attn_q_norm.weight"), &[head_dim])?,
                check_f32(&format!("blk.{i}.attn_k_norm.weight"), &[head_dim])?,
                check_qmat(&format!("blk.{i}.attn_output.weight"), q_dim, width)?,
                check_f32(&format!("blk.{i}.ffn_norm.weight"), &[width])?,
                check_f32(&format!("blk.{i}.ffn_conv_base"), &[width, kernel, 2])?,
                check_qmat(&format!("blk.{i}.ffn_conv_proj.weight"), width, nc)?,
                check_qmat(&format!("blk.{i}.ffn_gate.weight"), width, ff)?,
                check_qmat(&format!("blk.{i}.ffn_up.weight"), width, ff)?,
                check_qmat(&format!("blk.{i}.ffn_down.weight"), ff, width)?,
            ));
        }

        let (file, base_off, region) = m.tensor_region_source()?;
        let weights = hip.upload_file_region(file, base_off, region.len())?;

        let to_ptr = |off: u64| -> Result<Ptr> {
            let rel = usize::try_from(off.checked_sub(base_off).ok_or("DFlash2 tensor offset before base")?)?;
            Ok(weights.offset(rel))
        };
        let to_qmat = |(off, fmt): (u64, u32)| -> Result<QuantMat> {
            Ok(QuantMat { ptr: to_ptr(off)?, fmt })
        };

        let fc = to_qmat(fc_meta)?;
        let enc_norm = to_ptr(enc_norm_off)?;
        let output_norm = to_ptr(output_norm_off)?;
        let sel_hidden = to_qmat(sel_hidden_meta)?;
        let sel_prev = to_qmat(sel_prev_meta)?;
        let sel_next = to_qmat(sel_next_meta)?;

        let mut layers = Vec::with_capacity(layers_n);
        for lm in layer_metas {
            layers.push(DraftLayer {
                attn_norm: to_ptr(lm.0)?,
                attn_conv_base: to_ptr(lm.1)?,
                attn_conv_proj: to_qmat(lm.2)?,
                attn_q: to_qmat(lm.3)?,
                attn_k: to_qmat(lm.4)?,
                attn_v: to_qmat(lm.5)?,
                attn_q_norm: to_ptr(lm.6)?,
                attn_k_norm: to_ptr(lm.7)?,
                attn_output: to_qmat(lm.8)?,
                ffn_norm: to_ptr(lm.9)?,
                ffn_conv_base: to_ptr(lm.10)?,
                ffn_conv_proj: to_qmat(lm.11)?,
                ffn_gate: to_qmat(lm.12)?,
                ffn_up: to_qmat(lm.13)?,
                ffn_down: to_qmat(lm.14)?,
            });
        }

        let dflash_mod = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("dflash"))?;
        let mut ops = BTreeMap::new();
        for name in [
            "draft_q8_fast",
            "draft_q4k_fast",
            "draft_q6k_fast",
            "draft_q8_tiled_m8_r1",
            "draft_q8_tiled_m8_r2",
            "draft_q8_tiled_m7_r1",
            "draft_q8_tiled_m7_r2",
            "draft_qkv_tiled_m8",
            "draft_gate_up_silu_tiled_m8",
            "draft_gate_up_silu_q4k_m8",
            "draft_rms_copy",
            "draft_conv_residual",
            "draft_rms_rope",
            "draft_rope",
            "draft_store_kv",
            "draft_attention_fast2",
            "draft_tile_sort",
            "draft_merge_parallel",
            "draft_lattice_param",
            "draft_lattice_param_fmt",
            "draft_walk",
            "draft_walk_tree",
            "draft_init_p26d",
            "draft_walk_tree_p26d",
            "draft_pack_q8",
            "draft_qkv_q8_m8",
            "draft_gu_silu_q8_m8",
            "draft_mm_q8_m8",
            "draft_mm_q8_dyn",
            "draft_q8_inject_m1",
            "draft_q8_inject_m2",
            "draft_q8_inject_m3",
            "draft_q8_inject_m4",
            "draft_q8_inject_m8_dyn",
            "draft_q8_inject_kv_m1",
            "draft_q8_inject_kv_m2",
            "draft_q8_inject_kv_m3",
            "draft_q8_inject_kv_m4",
            "draft_q8_inject_kv_m8_dyn",
            "draft_kv_norm_rope_store",
            "draft_inject_5L_kv_m1",
            "draft_inject_5L_kv_m2",
            "draft_inject_5L_kv_m3",
            "draft_inject_5L_kv_m4",
            "draft_inject_5L_kv_m8_dyn",
            "draft_kv_norm_rope_store_5L",
            "draft_rms_rope_qk",
            "draft_conv_res_rms",
            "draft_conv_pack_q8",
            "draft_qkv_cs_q8_m8",
            "draft_gu_silu_cs_q8_m8",
            "draft_mm_cs_q8_m8",
            "draft_q6_vocab_topk_m2",
            "draft_q6_vocab_topk_m3",
            "draft_q6_vocab_topk_m7",
            "draft_kv_norm_rope_store_5L_param",
            "draft_mega_5L_p30",
        ] {
            ops.insert(name, dflash_mod.func(&CString::new(name)?)?);
        }

        let features_cap = prefill_cap.max(64);
        let groups = vocab.div_ceil(256);
        let inject_chunk = 64usize;
        let q8_max_cols = ff.max(feat_cols).max(q_dim).max(width);
        let ring = hip.alloc(layers_n * 2 * window * kv_dim * 2)?;
        let ring_bytes = window * kv * head_dim * 2;
        let mut h_descs = Vec::with_capacity(layers_n);
        for (l, layer) in layers.iter().enumerate() {
            h_descs.push(DraftInjectLayerDesc {
                wk: layer.attn_k.ptr as u64,
                wv: layer.attn_v.ptr as u64,
                k_scale: layer.attn_k_norm as u64,
                ring_k: ring.offset(2 * l * ring_bytes) as u64,
                ring_v: ring.offset((2 * l + 1) * ring_bytes) as u64,
            });
        }
        let desc_bytes_len = h_descs.len() * std::mem::size_of::<DraftInjectLayerDesc>();
        let inject_descs = hip.alloc(desc_bytes_len.max(64))?;
        let desc_slice = unsafe {
            std::slice::from_raw_parts(h_descs.as_ptr().cast::<u8>(), desc_bytes_len)
        };
        hip.copy_h2d_sync(inject_descs.ptr(), desc_slice)?;

        let params_buf = hip.alloc(16)?;
        let tokens_dev = hip.alloc(block * 4)?;
        let x = hip.alloc(inject_chunk.max(block) * width * 4)?;
        let norm = hip.alloc(block * width * 4)?;
        let coeff = hip.alloc(block * nc * 4)?;
        let conv = hip.alloc(block * width * 4)?;
        let q = hip.alloc(block * q_dim.max(rank) * 4)?;
        let k = hip.alloc(inject_chunk.max(block) * kv_dim * 4)?;
        let v = hip.alloc(inject_chunk.max(block) * kv_dim * 4)?;
        let ctx = hip.alloc(block * q_dim * 4)?;
        let tmp = hip.alloc(block * width * 4)?;
        let ffn_act = hip.alloc(block * ff * 4)?;
        let packed = hip.alloc(block * (width / 32) * 40)?;
        let q8_buf = hip.alloc(block * (q8_max_cols / 32) * 36)?;
        let mega_barrier = hip.alloc(16)?;
        mega_barrier.zero_async(hip.stream)?;

        let mega_desc = if layers_n == 5 {
            let mut m_layers = [DraftMegaLayerDesc {
                attn_norm: 0, attn_conv_base: 0, attn_conv_proj: 0,
                attn_q: 0, attn_k: 0, attn_v: 0, attn_q_norm: 0, attn_k_norm: 0,
                attn_output: 0, ring_k: 0, ring_v: 0,
                ffn_norm: 0, ffn_conv_base: 0, ffn_conv_proj: 0,
                ffn_gate: 0, ffn_up: 0, ffn_down: 0,
            }; 5];
            for (l, layer) in layers.iter().enumerate() {
                m_layers[l] = DraftMegaLayerDesc {
                    attn_norm: layer.attn_norm as u64,
                    attn_conv_base: layer.attn_conv_base as u64,
                    attn_conv_proj: layer.attn_conv_proj.ptr as u64,
                    attn_q: layer.attn_q.ptr as u64,
                    attn_k: layer.attn_k.ptr as u64,
                    attn_v: layer.attn_v.ptr as u64,
                    attn_q_norm: layer.attn_q_norm as u64,
                    attn_k_norm: layer.attn_k_norm as u64,
                    attn_output: layer.attn_output.ptr as u64,
                    ring_k: ring.offset(2 * l * ring_bytes) as u64,
                    ring_v: ring.offset((2 * l + 1) * ring_bytes) as u64,
                    ffn_norm: layer.ffn_norm as u64,
                    ffn_conv_base: layer.ffn_conv_base as u64,
                    ffn_conv_proj: layer.ffn_conv_proj.ptr as u64,
                    ffn_gate: layer.ffn_gate.ptr as u64,
                    ffn_up: layer.ffn_up.ptr as u64,
                    ffn_down: layer.ffn_down.ptr as u64,
                };
            }
            let desc = DraftMegaDesc {
                layers: m_layers,
                output_norm: output_norm as u64,
                x: x.ptr() as u64,
                norm: norm.ptr() as u64,
                coeff: coeff.ptr() as u64,
                q8_buf: q8_buf.ptr() as u64,
                q: q.ptr() as u64,
                k: k.ptr() as u64,
                v: v.ptr() as u64,
                ctx: ctx.ptr() as u64,
                tmp: tmp.ptr() as u64,
                ffn_act: ffn_act.ptr() as u64,
                d_params: params_buf.ptr() as u64,
                barrier_state: mega_barrier.ptr() as u64,
            };
            let dbuf = hip.alloc(std::mem::size_of::<DraftMegaDesc>())?;
            let slice = unsafe {
                std::slice::from_raw_parts(
                    (&desc as *const DraftMegaDesc).cast::<u8>(),
                    std::mem::size_of::<DraftMegaDesc>(),
                )
            };
            hip.copy_h2d_sync(dbuf.ptr(), slice)?;
            Some(dbuf)
        } else {
            None
        };

        eprintln!(
            "Qwen4 DFlash2 loaded: layers={layers_n} width={width} block={block} window={window} taps={taps:?} (shift={tap_shift}) weights={:.1} MiB",
            region.len() as f64 / (1024.0 * 1024.0)
        );

        Ok(Self {
            _dflash_mod: dflash_mod,
            ops,
            _weights: weights,
            fc,
            enc_norm,
            output_norm,
            sel_hidden,
            sel_prev,
            sel_next,
            layers,
            taps,
            features: hip.alloc(features_cap * feat_cols * 4)?,
            features_cap,
            ring,
            inject_descs,
            mega_desc,
            _mega_barrier: mega_barrier,
            params_buf,
            tokens_dev,
            x,
            norm,
            coeff,
            conv,
            q,
            k,
            v,
            ctx,
            tmp,
            ffn_act,
            packed,
            q8_buf,
            io: super::optional_pinned(
                std::env::var("QWEN4_DFLASH_PINNED_IO").as_deref() != Ok("0"),
                "draft I/O", || Ok(DraftIo {
                    ids: hip.pinned([mask; 8])?,
                    params: hip.pinned([0i32; 2])?,
                    out: hip.pinned([0i32; 16])?,
                }),
            ),
            scores: hip.alloc(block * vocab * 4)?,
            tiles: hip.alloc(block * groups * top_k * 4)?,
            best: hip.alloc(block * top_k * 4)?,
            lattice: hip.alloc((block - 1) * top_k * top_k * 4)?,
            out_ids: hip.alloc(16 * 4)?,
            block,
            window,
            mask,
            len: 0,
            width,
            ff,
            heads,
            kv,
            head_dim,
            rank,
            top_k,
            group,
            kernel,
            vocab,
            eps,
            rope_base,
            cap,
            use_q8_fast: std::env::var("QWEN4_DFLASH_Q8_FAST").as_deref() == Ok("1"),
            use_cs_q8: super::phase20_flag(hip, "QWEN4_P20_DRAFT_CSQ8"),
            use_draft_fuse: super::phase20_flag(hip, "QWEN4_P20_DRAFT_FUSE"),
            use_inject_5l: super::phase20_flag(hip, "QWEN4_P20_INJECT_5L"),
            use_p24_draft: super::phase24_flag(hip, "QWEN4_P24_DRAFT_FAST"),
            use_p30_mega: super::phase30_flag(hip, "QWEN4_P30_DRAFT_MEGA"),
            p30_mega_grid: std::env::var("QWEN4_P30_MEGA_GRID")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(384)
                .clamp(96, 384),
            use_tree_walk: super::phase26b_flag(hip, "QWEN4_P26B_TREE")
                || super::phase26b_flag(hip, "QWEN4_P26B_CONF_WIDTH"),
            use_graph: std::env::var("QWEN4_DFLASH_GRAPH").as_deref() != Ok("0")
                && std::env::var("QWEN4_DFLASH_PROF").as_deref() != Ok("1"),
            use_short_graph: std::env::var("QWEN4_DFLASH_SHORT_GRAPH").as_deref() != Ok("0"),
            propose_graphs: [None, None, None],
            p26d_graphs: BTreeMap::new(),
            prof_totals: BTreeMap::new(),
        })
    }

    pub(super) fn take_profile(&mut self) -> BTreeMap<&'static str, f64> {
        std::mem::take(&mut self.prof_totals)
    }

    pub(super) fn reset(&mut self) {
        self.len = 0;
    }

    pub(super) fn ring_state(&mut self) -> (&DeviceBuffer, &mut usize) {
        (&self.ring, &mut self.len)
    }

    pub(super) fn tap_sink(&self, skip_rows: usize, max_rows: usize) -> TapSink<'_> {
        TapSink {
            taps: &self.taps,
            features: self.features.ptr(),
            d: self.width,
            skip_rows,
            max_rows: max_rows.min(self.features_cap),
        }
    }

    /// Compacts Branch B tapped features `[split .. split + keep - 1]` into `[1 .. keep]`
    /// before `inject(&hip, keep)` when Branch B wins a 2-branch tree verification round.
    pub(super) fn compact_branch_b_features(&self, hip: &QwenHip, split: usize, keep: usize) -> Result<()> {
        if keep <= 1 || split == 0 {
            return Ok(());
        }
        let n_copy = keep - 1;
        debug_assert!(split >= 1 + n_copy, "Branch B feature copy must be non-overlapping");
        let row_bytes = self.width * self.taps.len() * 4;
        mtp::copy(
            hip,
            self.features.offset(row_bytes),
            self.features.offset(split * row_bytes),
            n_copy * row_bytes,
        )
    }

    fn rings(&self, l: usize) -> [Ptr; 2] {
        let bytes = self.window * self.kv * self.head_dim * 2;
        [self.ring.offset(2 * l * bytes), self.ring.offset((2 * l + 1) * bytes)]
    }

    fn mm_fast_on(&self, hip: &QwenHip, stream: Ptr, w: QuantMat, x: Ptr, y: Ptr, k: usize, n: usize, m: usize) -> Result<()> {
        let op = match w.fmt {
            12 => "draft_q4k_fast",
            14 => "draft_q6k_fast",
            _ => "draft_q8_fast",
        };
        launch_on!(hip, stream, self.ops[op], (n.div_ceil(4) as u32, m.div_ceil(8) as u32, 1), 128, 0;
            w.ptr, x, y, k as i32, n as i32, m as i32);
        Ok(())
    }

    fn mm_fast(&self, hip: &QwenHip, w: QuantMat, x: Ptr, y: Ptr, k: usize, n: usize, m: usize) -> Result<()> {
        self.mm_fast_on(hip, hip.stream, w, x, y, k, n, m)
    }

    fn pack_q8_on(&self, hip: &QwenHip, stream: Ptr, src: Ptr, cols: usize, m: usize) -> Result<()> {
        let nb = cols / 32;
        launch_on!(hip, stream, self.ops["draft_pack_q8"], (nb.div_ceil(32) as u32, m as u32, 1), 256, 0;
            src, self.q8_buf.ptr(), cols as i32);
        Ok(())
    }

    fn mm_q8_packed_on(&self, hip: &QwenHip, stream: Ptr, w: QuantMat, y: Ptr, k: usize, n: usize, m: usize) -> Result<()> {
        if m == 8 {
            launch_on!(hip, stream, self.ops["draft_mm_q8_m8"], (n.div_ceil(4) as u32, 1, 1), 128, 0;
                w.ptr, self.q8_buf.ptr(), y, k as i32, n as i32);
        } else {
            launch_on!(hip, stream, self.ops["draft_mm_q8_dyn"], (n.div_ceil(4) as u32, 1, 1), 128, 0;
                w.ptr, self.q8_buf.ptr(), y, k as i32, n as i32, m as i32);
        }
        Ok(())
    }

    fn mm_tiled_on(&self, hip: &QwenHip, stream: Ptr, w: QuantMat, x: Ptr, y: Ptr, k: usize, n: usize, m: usize) -> Result<()> {
        if self.use_q8_fast && w.fmt == 8 && m <= self.block {
            self.pack_q8_on(hip, stream, x, k, m)?;
            return self.mm_q8_packed_on(hip, stream, w, y, k, n, m);
        }
        if w.fmt != 8 {
            let op = if w.fmt == 12 { "draft_q4k_fast" } else { "draft_q6k_fast" };
            launch_on!(hip, stream, self.ops[op], (n.div_ceil(4) as u32, m.div_ceil(8) as u32, 1), 128, 0;
                w.ptr, x, y, k as i32, n as i32, m as i32);
            return Ok(());
        }
        let (op, rows_per_block) = match (m, n >= 4096) {
            (8, true) => ("draft_q8_tiled_m8_r2", 16usize),
            (8, false) => ("draft_q8_tiled_m8_r1", 8usize),
            (7, true) => ("draft_q8_tiled_m7_r2", 16usize),
            (7, false) => ("draft_q8_tiled_m7_r1", 8usize),
            _ => {
                launch_on!(hip, stream, self.ops["draft_q8_fast"], (n.div_ceil(4) as u32, m.div_ceil(8) as u32, 1), 128, 0;
                    w.ptr, x, y, k as i32, n as i32, m as i32);
                return Ok(());
            }
        };
        launch_on!(hip, stream, self.ops[op], (n.div_ceil(rows_per_block) as u32, 1, 1), 256, 0;
            w.ptr, x, y, k as i32, n as i32);
        Ok(())
    }

    /// Injects `count` consecutive tapped rows from `self.features[0..count]` into the draft KV ring.
    pub(super) fn inject(&mut self, hip: &QwenHip, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let w = self.width;
        let cols = w * self.taps.len();
        let kv_dim = self.kv * self.head_dim;
        let f_rms = self.ops["draft_rms_copy"];
        let f_rope = self.ops["draft_rope"];
        let f_store = self.ops["draft_store_kv"];
        let f_kv_fuse = self.ops["draft_kv_norm_rope_store"];
        let fast_inject = std::env::var("QWEN4_DFLASH_INJECT_FAST").as_deref() != Ok("0");

        let mut offset = 0usize;
        while offset < count {
            let m = (count - offset).min(64);
            let src = self.features.offset(offset * cols * 4);
            let q8_inject = self.use_q8_fast && m <= self.block;
            if q8_inject && self.fc.fmt == 8 {
                self.pack_q8_on(hip, hip.stream, src, cols, m)?;
                self.mm_q8_packed_on(hip, hip.stream, self.fc, self.x.ptr(), cols, w, m)?;
            } else if fast_inject && self.fc.fmt == 8 && (1..=4).contains(&m) {
                let op = match m {
                    1 => "draft_q8_inject_m1",
                    2 => "draft_q8_inject_m2",
                    3 => "draft_q8_inject_m3",
                    _ => "draft_q8_inject_m4",
                };
                launch!(hip, self.ops[op], (w.div_ceil(4) as u32, 1, 1), 128, 0;
                    self.fc.ptr, src, self.x.ptr(), cols as i32, w as i32);
            } else if fast_inject && self.fc.fmt == 8 && (5..=8).contains(&m) {
                launch!(hip, self.ops["draft_q8_inject_m8_dyn"], (w.div_ceil(4) as u32, 1, 1), 128, 0;
                    self.fc.ptr, src, self.x.ptr(), cols as i32, w as i32, m as i32);
            } else {
                self.mm_fast(hip, self.fc, src, self.x.ptr(), cols, w, m)?;
            }
            launch!(hip, f_rms, (m as u32, 1, 1), 256, 0;
                self.x.ptr(), self.x.ptr(), self.enc_norm, w as i32, self.eps);
            // Pack self.x once and reuse across all 5 layers' K and V projections.
            let x_packed = q8_inject && self.layers.iter().any(|l| l.attn_k.fmt == 8 || l.attn_v.fmt == 8);
            let all_kv_q8 = self.layers.iter().all(|l| l.attn_k.fmt == 8 && l.attn_v.fmt == 8);
            if !x_packed && self.use_inject_5l && fast_inject && all_kv_q8
                && self.head_dim == 128 && (1..=8).contains(&m) && self.layers.len() * m <= 64
            {
                let ln = self.layers.len() as u32;
                let gx = (2 * kv_dim).div_ceil(4) as u32;
                if (1..=4).contains(&m) {
                    let op = match m {
                        1 => "draft_inject_5L_kv_m1",
                        2 => "draft_inject_5L_kv_m2",
                        3 => "draft_inject_5L_kv_m3",
                        _ => "draft_inject_5L_kv_m4",
                    };
                    launch!(hip, self.ops[op], (gx, ln, 1), 128, 0;
                        self.inject_descs.ptr(), self.x.ptr(), self.k.ptr(), self.v.ptr(),
                        w as i32, kv_dim as i32);
                } else {
                    launch!(hip, self.ops["draft_inject_5L_kv_m8_dyn"], (gx, ln, 1), 128, 0;
                        self.inject_descs.ptr(), self.x.ptr(), self.k.ptr(), self.v.ptr(),
                        w as i32, kv_dim as i32, m as i32);
                }
                launch!(hip, self.ops["draft_kv_norm_rope_store_5L"], ((m * self.kv) as u32, ln, 1), 64, 0;
                    self.inject_descs.ptr(), self.k.ptr(), self.v.ptr(),
                    m as i32, self.kv as i32, (self.len + offset) as i32, self.window as i32, self.rope_base, self.eps);
                offset += m;
                continue;
            }
            if x_packed {
                self.pack_q8_on(hip, hip.stream, self.x.ptr(), w, m)?;
            }
            for (l, layer) in self.layers.iter().enumerate() {
                if !x_packed && fast_inject && (1..=4).contains(&m) && layer.attn_k.fmt == 8 && layer.attn_v.fmt == 8 {
                    let op = match m {
                        1 => "draft_q8_inject_kv_m1",
                        2 => "draft_q8_inject_kv_m2",
                        3 => "draft_q8_inject_kv_m3",
                        _ => "draft_q8_inject_kv_m4",
                    };
                    launch!(hip, self.ops[op], ((2 * kv_dim).div_ceil(4) as u32, 1, 1), 128, 0;
                        layer.attn_k.ptr, layer.attn_v.ptr, self.x.ptr(), self.k.ptr(), self.v.ptr(),
                        w as i32, kv_dim as i32);
                } else if !x_packed && fast_inject && (5..=8).contains(&m) && layer.attn_k.fmt == 8 && layer.attn_v.fmt == 8 {
                    launch!(hip, self.ops["draft_q8_inject_kv_m8_dyn"], ((2 * kv_dim).div_ceil(4) as u32, 1, 1), 128, 0;
                        layer.attn_k.ptr, layer.attn_v.ptr, self.x.ptr(), self.k.ptr(), self.v.ptr(),
                        w as i32, kv_dim as i32, m as i32);
                } else {
                    if x_packed && layer.attn_k.fmt == 8 {
                        self.mm_q8_packed_on(hip, hip.stream, layer.attn_k, self.k.ptr(), w, kv_dim, m)?;
                    } else {
                        self.mm_fast(hip, layer.attn_k, self.x.ptr(), self.k.ptr(), w, kv_dim, m)?;
                    }
                    if x_packed && layer.attn_v.fmt == 8 {
                        self.mm_q8_packed_on(hip, hip.stream, layer.attn_v, self.v.ptr(), w, kv_dim, m)?;
                    } else {
                        self.mm_fast(hip, layer.attn_v, self.x.ptr(), self.v.ptr(), w, kv_dim, m)?;
                    }
                }
                let [hk, hv] = self.rings(l);
                if fast_inject && self.head_dim == 128 {
                    launch!(hip, f_kv_fuse, ((m * self.kv) as u32, 1, 1), 64, 0;
                        self.k.ptr(), self.v.ptr(), layer.attn_k_norm, hk, hv,
                        self.kv as i32, (self.len + offset) as i32, self.window as i32, self.rope_base, self.eps);
                } else {
                    launch!(hip, f_rms, ((m * self.kv) as u32, 1, 1), 256, 0;
                        self.k.ptr(), self.k.ptr(), layer.attn_k_norm, self.head_dim as i32, self.eps);
                    launch!(hip, f_rope, ((m * self.kv) as u32, 1, 1), 128, 0;
                        self.k.ptr(), self.kv as i32, self.head_dim as i32, (self.len + offset) as i32, self.rope_base);
                    launch!(hip, f_store, (m as u32, 1, 1), 256, 0;
                        self.k.ptr(), self.v.ptr(), hk, hv, kv_dim as i32, (self.len + offset) as i32, self.window as i32);
                }
            }
            offset += m;
        }
        self.len += count;
        Ok(())
    }

    // Gate E7 by tensor formats, not a distributor's filename. The Q4_K_M
    // draft also has mixed Q6_K value and down projections.
    pub(super) fn is_e7_draft(&self) -> bool {
        self.block == 8 && self.fc.fmt == 12 && self.layers.len() == 5
            && self.layers.iter().all(|l| l.ffn_gate.fmt == 12 && l.ffn_up.fmt == 12)
    }

    /// Checks whether all weights support the graph-capturable Phase 26-D inject+propose path.
    /// Track E6: unlocked for Q4_K_M / Q6_K drafts in addition to Q8_0 drafts (zero-SDMA on all formats).
    pub(super) fn supports_p26d(&self) -> bool {
        self.use_graph
            && self.use_inject_5l
            && matches!(self.fc.fmt, 8 | 12 | 14)
            && self.head_dim == 128
            && self.block == 8
            && self.layers.len() * self.block <= 64
            && self.layers.iter().all(|l| matches!(l.attn_k.fmt, 8 | 12 | 14) && matches!(l.attn_v.fmt, 8 | 12 | 14))
            && !self.use_q8_fast
            && std::env::var("QWEN4_DFLASH_INJECT_FAST").as_deref() != Ok("0")
    }

    fn record_inject_p26d_on(&self, hip: &QwenHip, stream: Ptr, count: usize, inject_params_dev: Ptr) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        debug_assert!((1..=8).contains(&count));
        let w = self.width;
        let cols = w * self.taps.len();
        let kv_dim = self.kv * self.head_dim;
        let src = self.features.ptr();
        if self.fc.fmt == 8 {
            if (1..=4).contains(&count) {
                let op = match count {
                    1 => "draft_q8_inject_m1",
                    2 => "draft_q8_inject_m2",
                    3 => "draft_q8_inject_m3",
                    _ => "draft_q8_inject_m4",
                };
                launch_on!(hip, stream, self.ops[op], (w.div_ceil(4) as u32, 1, 1), 128, 0;
                    self.fc.ptr, src, self.x.ptr(), cols as i32, w as i32);
            } else {
                launch_on!(hip, stream, self.ops["draft_q8_inject_m8_dyn"], (w.div_ceil(4) as u32, 1, 1), 128, 0;
                    self.fc.ptr, src, self.x.ptr(), cols as i32, w as i32, count as i32);
            }
        } else {
            self.mm_fast_on(hip, stream, self.fc, src, self.x.ptr(), cols, w, count)?;
        }
        launch_on!(hip, stream, self.ops["draft_rms_copy"], (count as u32, 1, 1), 256, 0;
            self.x.ptr(), self.x.ptr(), self.enc_norm, w as i32, self.eps);
        let ln = self.layers.len() as u32;
        let all_kv_q8 = self.layers.iter().all(|l| l.attn_k.fmt == 8 && l.attn_v.fmt == 8);
        if all_kv_q8 {
            let gx = (2 * kv_dim).div_ceil(4) as u32;
            if (1..=4).contains(&count) {
                let op = match count {
                    1 => "draft_inject_5L_kv_m1",
                    2 => "draft_inject_5L_kv_m2",
                    3 => "draft_inject_5L_kv_m3",
                    _ => "draft_inject_5L_kv_m4",
                };
                launch_on!(hip, stream, self.ops[op], (gx, ln, 1), 128, 0;
                    self.inject_descs.ptr(), self.x.ptr(), self.k.ptr(), self.v.ptr(),
                    w as i32, kv_dim as i32);
            } else {
                launch_on!(hip, stream, self.ops["draft_inject_5L_kv_m8_dyn"], (gx, ln, 1), 128, 0;
                    self.inject_descs.ptr(), self.x.ptr(), self.k.ptr(), self.v.ptr(),
                    w as i32, kv_dim as i32, count as i32);
            }
        } else {
            let layer_bytes = count * kv_dim * 4;
            for (l, layer) in self.layers.iter().enumerate() {
                self.mm_fast_on(hip, stream, layer.attn_k, self.x.ptr(), self.k.offset(l * layer_bytes), w, kv_dim, count)?;
                self.mm_fast_on(hip, stream, layer.attn_v, self.x.ptr(), self.v.offset(l * layer_bytes), w, kv_dim, count)?;
            }
        }
        launch_on!(hip, stream, self.ops["draft_kv_norm_rope_store_5L_param"], ((count * self.kv) as u32, ln, 1), 64, 0;
            self.inject_descs.ptr(), self.k.ptr(), self.v.ptr(),
            count as i32, self.kv as i32, inject_params_dev, self.window as i32, self.rope_base, self.eps);
        Ok(())
    }

    /// Phase 26-D: Records `draft_init_p26d -> [inject(prev_keep)] -> propose(active) -> draft_walk_tree_p26d`
    /// onto `stream` for either single-stream fused capture (`verify_m > 0`) or split zero-SDMA capture (`verify_m == 0`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_p26d_inject_propose_on(
        &self,
        hip: &QwenHip,
        stream: Ptr,
        v_batch: &batch::Batch<'_>,
        embed: Ptr,
        embed_fmt: u32,
        output: Matrix,
        prev_inject_keep: usize,
        active: usize,
        verify_m: usize,
        ctrl_dev: Ptr,
        verify_stage_dev: Ptr,
        mailbox_prop_dev: Ptr,
    ) -> Result<()> {
        let inject_params_dev = self.params_buf.offset(8);
        launch_on!(hip, stream, self.ops["draft_init_p26d"], (1, 1, 1), 32, 0;
            ctrl_dev, self.tokens_dev.ptr(), self.params_buf.ptr(), inject_params_dev, self.block as i32);
        self.record_inject_p26d_on(hip, stream, prev_inject_keep, inject_params_dev)?;
        self.record_propose_backbone(hip, stream, v_batch, embed, embed_fmt, output, active, None)?;
        launch_on!(hip, stream, self.ops["draft_walk_tree_p26d"], (1, 1, 1), 32, 0;
            self.best.ptr(), self.lattice.ptr(), ctrl_dev, verify_stage_dev, mailbox_prop_dev,
            self.top_k as i32, (active + 1) as i32, verify_m as i32);
        Ok(())
    }

    /// Phase 26-D split mode: Captures (once per `(prev_inject_keep, active)`) and launches a
    /// zero-SDMA `Inject+Propose` graph on `hip.stream`, returning `active`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_p26d_inject_propose(
        &mut self,
        hip: &QwenHip,
        v_batch: &batch::Batch<'_>,
        embed: Ptr,
        embed_fmt: u32,
        output: Matrix,
        prev_inject_keep: usize,
        want: usize,
        ctrl_dev: Ptr,
        verify_stage_dev: Ptr,
        mailbox_prop_dev: Ptr,
    ) -> Result<usize> {
        let (_, active) = select_propose_active(self.use_short_graph, self.block - 1, want);
        let key = (prev_inject_keep, active);
        if !self.p26d_graphs.contains_key(&key) {
            let g = CapturedGraph::capture(&hip.api, hip.stream, |stream| {
                self.record_p26d_inject_propose_on(
                    hip, stream, v_batch, embed, embed_fmt, output,
                    prev_inject_keep, active, 0, ctrl_dev, verify_stage_dev, mailbox_prop_dev,
                )
            })?;
            self.p26d_graphs.insert(key, g);
        }
        self.p26d_graphs[&key].launch(hip.stream)?;
        self.len += prev_inject_keep;
        Ok(active)
    }

    /// Unpacks a `DraftProposal` from raw 15 `i32` words published by `draft_walk_tree_p26d`.
    pub(super) fn unpack_proposal_from_raw(&self, active: usize, raw: &[u32; 15]) -> Result<DraftProposal> {
        let mut branch_a = Vec::with_capacity(active);
        for &w in &raw[..active] {
            let id = w as i32;
            if id < 0 || (id as usize) >= self.vocab {
                return Err(format!("invalid Qwen4 DFlash2 P26-D proposal ID {id}").into());
            }
            branch_a.push(id as u32);
        }
        let mut branch_b = [0u32; 3];
        let branch_b_len = active.min(3);
        for i in 0..branch_b_len {
            let id = raw[7 + i] as i32;
            if id < 0 || (id as usize) >= self.vocab {
                return Err(format!("invalid Qwen4 DFlash2 P26-D Branch B ID {id}").into());
            }
            branch_b[i] = id as u32;
        }
        let unpack = |idx: usize| -> f32 {
            let w = raw[10 + (idx / 2)];
            let q = if idx % 2 == 0 { w & 0xFFFF } else { (w >> 16) & 0xFFFF };
            q as f32 / 65535.0
        };
        let mut prob_a = [0.0f32; 7];
        let mut prob_b = [0.0f32; 3];
        for i in 0..active.min(7) {
            prob_a[i] = unpack(i);
        }
        for i in 0..branch_b_len {
            prob_b[i] = unpack(7 + i);
        }
        Ok(DraftProposal {
            branch_a,
            branch_b,
            branch_b_len,
            prob_a,
            prob_b,
            has_probs: true,
        })
    }

    pub(super) fn p26d_active_for(&self, verify_m: usize) -> usize {
        select_propose_active(self.use_short_graph, self.block - 1, verify_m - 1).1
    }

    fn record_propose_backbone(
        &self,
        hip: &QwenHip,
        stream: Ptr,
        v_batch: &batch::Batch<'_>,
        embed: Ptr,
        embed_fmt: u32,
        output: Matrix,
        active: usize,
        mut ev: Option<&mut crate::qwen35::hip_ctx::PrefillEvents<'_>>,
    ) -> Result<()> {
        macro_rules! pmark {
            ($label:expr) => {
                if let Some(e) = ev.as_deref_mut() { e.mark($label)?; }
            };
        }
        let m = self.block;
        let w = self.width;
        let q_dim = self.heads * self.head_dim;
        let kv_dim = self.kv * self.head_dim;
        let nc = 2 * self.kernel * (w / self.group);
        let qkv_total = q_dim + 2 * kv_dim;

        // 1. Zero-copy target embedding lookup (Q5_K or IQ4_NL)
        v_batch.dflash_embed_on(stream, embed, embed_fmt, self.tokens_dev.ptr(), self.x.ptr(), w, m)?;
        pmark!("df_embed");

        let f_rms = self.ops["draft_rms_copy"];
        let f_conv = self.ops["draft_conv_residual"];
        let f_qkv = self.ops["draft_qkv_tiled_m8"];
        let f_rms_rope = self.ops["draft_rms_rope"];
        let f_attn = self.ops["draft_attention_fast2"];
        let f_gu = self.ops["draft_gate_up_silu_tiled_m8"];
        let conv_gx = w.div_ceil(256) as u32;
        let d_params = self.params_buf.ptr();

        // 2. 5-layer DFlash 2 backbone (Phase 30-A persistent 1-launch megakernel OR Phase 20-D multi-launch)
        let groups = self.vocab.div_ceil(256);
        let x_sub = self.x.offset(w * 4);
        let scores_sub = self.scores.offset(self.vocab * 4);
        let q_sub = self.q.offset(self.rank * 4);
        let tiles_sub = self.tiles.offset(groups * self.top_k * 4);
        let best_sub = self.best.offset(self.top_k * 4);
        let use_fused_vocab_topk = self.use_p24_draft
            && output.fmt == 14
            && output.k == 2048
            && matches!(active, 2 | 3 | 7)
            && self.top_k <= 64;
        let use_mega = self.use_p30_mega
            && self.mega_desc.is_some()
            && m == 8
            && w == 2048
            && self.heads == 16
            && self.kv == 4
            && self.head_dim == 128
            && self.ff == 6144
            && self.group == 32
            && self.kernel == 2
            && self.window <= 2048
            && self.layers.len() == 5
            && self.layers.iter().all(|l| {
                l.attn_conv_proj.fmt == 8
                    && l.attn_q.fmt == 8
                    && l.attn_k.fmt == 8
                    && l.attn_v.fmt == 8
                    && l.attn_output.fmt == 8
                    && l.ffn_conv_proj.fmt == 8
                    && l.ffn_gate.fmt == 8
                    && l.ffn_up.fmt == 8
                    && l.ffn_down.fmt == 8
            });

        if use_mega {
            launch_on!(hip, stream, self.ops["draft_mega_5L_p30"], (self.p30_mega_grid, 1, 1), 128, 0;
                self.mega_desc.as_ref().unwrap().ptr(),
                self.window as i32,
                self.eps,
                self.rope_base,
                active as i32,
                i32::from(use_fused_vocab_topk));
            pmark!("df_5L_mega");
        } else {
        let f_rope_qk = self.ops["draft_rms_rope_qk"];
        let f_conv_res_rms = self.ops["draft_conv_res_rms"];
        let f_conv_pack = self.ops["draft_conv_pack_q8"];
        let f_qkv_cs = self.ops["draft_qkv_cs_q8_m8"];
        let f_gu_cs = self.ops["draft_gu_silu_cs_q8_m8"];
        let f_mm_cs = self.ops["draft_mm_cs_q8_m8"];
        let mut attn_norm_ready = false;
        for (l, layer) in self.layers.iter().enumerate() {
            if !attn_norm_ready {
                launch_on!(hip, stream, f_rms, (m as u32, 1, 1), 256, 0;
                    self.x.ptr(), self.norm.ptr(), layer.attn_norm, w as i32, self.eps);
            }
            attn_norm_ready = false;
            self.mm_tiled_on(hip, stream, layer.attn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w, nc, m)?;

            if self.use_cs_q8 && m == 8 && w % 256 == 0 && layer.attn_q.fmt == 8 && layer.attn_k.fmt == 8 && layer.attn_v.fmt == 8 {
                launch_on!(hip, stream, f_conv_pack, (conv_gx, m as u32, 1), 256, 0;
                    self.norm.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.q8_buf.ptr(),
                    w as i32, self.group as i32, self.kernel as i32);
                launch_on!(hip, stream, f_qkv_cs, (qkv_total.div_ceil(4) as u32, 1, 1), 128, 0;
                    layer.attn_q.ptr, layer.attn_k.ptr, layer.attn_v.ptr, self.q8_buf.ptr(),
                    self.q.ptr(), self.k.ptr(), self.v.ptr(), w as i32, q_dim as i32, kv_dim as i32);
            } else {
                launch_on!(hip, stream, f_conv, (conv_gx, m as u32, 1), 256, 0;
                    self.norm.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.conv.ptr(),
                    w as i32, self.group as i32, self.kernel as i32, 0i32, 0i32);
                if self.use_q8_fast && w == 2048 && m == 8 && layer.attn_q.fmt == 8 && layer.attn_k.fmt == 8 && layer.attn_v.fmt == 8 {
                    self.pack_q8_on(hip, stream, self.conv.ptr(), w, m)?;
                    launch_on!(hip, stream, self.ops["draft_qkv_q8_m8"], (qkv_total.div_ceil(4) as u32, 1, 1), 128, 0;
                        layer.attn_q.ptr, layer.attn_k.ptr, layer.attn_v.ptr, self.q8_buf.ptr(),
                        self.q.ptr(), self.k.ptr(), self.v.ptr(), w as i32, q_dim as i32, kv_dim as i32);
                } else if layer.attn_q.fmt == 8 && layer.attn_k.fmt == 8 && layer.attn_v.fmt == 8 {
                    launch_on!(hip, stream, f_qkv, (qkv_total.div_ceil(16) as u32, 1, 1), 256, 0;
                        layer.attn_q.ptr, layer.attn_k.ptr, layer.attn_v.ptr, self.conv.ptr(),
                        self.q.ptr(), self.k.ptr(), self.v.ptr(), w as i32, q_dim as i32, kv_dim as i32);
                } else {
                    self.mm_tiled_on(hip, stream, layer.attn_q, self.conv.ptr(), self.q.ptr(), w, q_dim, m)?;
                    self.mm_tiled_on(hip, stream, layer.attn_k, self.conv.ptr(), self.k.ptr(), w, kv_dim, m)?;
                    self.mm_tiled_on(hip, stream, layer.attn_v, self.conv.ptr(), self.v.ptr(), w, kv_dim, m)?;
                }
            }
            if self.use_draft_fuse {
                launch_on!(hip, stream, f_rope_qk, ((m * (self.heads + self.kv)) as u32, 1, 1), 64, 0;
                    self.q.ptr(), layer.attn_q_norm, self.heads as i32,
                    self.k.ptr(), layer.attn_k_norm, self.kv as i32,
                    m as i32, d_params, self.rope_base, self.eps);
            } else {
                launch_on!(hip, stream, f_rms_rope, ((m * self.heads) as u32, 1, 1), 64, 0;
                    self.q.ptr(), layer.attn_q_norm, self.heads as i32, d_params, self.rope_base, self.eps);
                launch_on!(hip, stream, f_rms_rope, ((m * self.kv) as u32, 1, 1), 64, 0;
                    self.k.ptr(), layer.attn_k_norm, self.kv as i32, d_params, self.rope_base, self.eps);
            }

            let [hk, hv] = self.rings(l);
            launch_on!(hip, stream, f_attn, (self.heads as u32, m as u32, 1), 256, ((self.window + m) * 4) as u32;
                self.q.ptr(), hk, hv, self.k.ptr(), self.v.ptr(), self.ctx.ptr(),
                self.heads as i32, self.kv as i32, d_params, m as i32, self.window as i32);

            if self.use_cs_q8 && m == 8 && layer.attn_output.fmt == 8 {
                self.pack_q8_on(hip, stream, self.ctx.ptr(), q_dim, m)?;
                launch_on!(hip, stream, f_mm_cs, (w.div_ceil(4) as u32, 1, 1), 128, 0;
                    layer.attn_output.ptr, self.q8_buf.ptr(), self.tmp.ptr(), q_dim as i32, w as i32);
            } else {
                self.mm_tiled_on(hip, stream, layer.attn_output, self.ctx.ptr(), self.tmp.ptr(), q_dim, w, m)?;
            }
            if self.use_draft_fuse {
                launch_on!(hip, stream, f_conv_res_rms, (m as u32, 1, 1), 256, 0;
                    self.tmp.ptr(), self.coeff.ptr(), layer.attn_conv_base,
                    self.x.ptr(), self.norm.ptr(), layer.ffn_norm,
                    w as i32, self.group as i32, self.kernel as i32, self.eps);
                pmark!("df_5L_attn");
            } else {
                launch_on!(hip, stream, f_conv, (conv_gx, m as u32, 1), 256, 0;
                    self.tmp.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.x.ptr(),
                    w as i32, self.group as i32, self.kernel as i32, 1i32, 1i32);
                pmark!("df_5L_attn");
                launch_on!(hip, stream, f_rms, (m as u32, 1, 1), 256, 0;
                    self.x.ptr(), self.norm.ptr(), layer.ffn_norm, w as i32, self.eps);
            }

            self.mm_tiled_on(hip, stream, layer.ffn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w, nc, m)?;
            if self.use_cs_q8 && m == 8 && w % 256 == 0 && layer.ffn_gate.fmt == 8 && layer.ffn_up.fmt == 8 {
                launch_on!(hip, stream, f_conv_pack, (conv_gx, m as u32, 1), 256, 0;
                    self.norm.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.q8_buf.ptr(),
                    w as i32, self.group as i32, self.kernel as i32);
                launch_on!(hip, stream, f_gu_cs, (self.ff.div_ceil(4) as u32, 1, 1), 128, 0;
                    layer.ffn_gate.ptr, layer.ffn_up.ptr, self.q8_buf.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32);
            } else {
                launch_on!(hip, stream, f_conv, (conv_gx, m as u32, 1), 256, 0;
                    self.norm.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.conv.ptr(),
                    w as i32, self.group as i32, self.kernel as i32, 0i32, 0i32);
                if self.use_q8_fast && w == 2048 && m == 8 && layer.ffn_gate.fmt == 8 && layer.ffn_up.fmt == 8 {
                    self.pack_q8_on(hip, stream, self.conv.ptr(), w, m)?;
                    launch_on!(hip, stream, self.ops["draft_gu_silu_q8_m8"], (self.ff.div_ceil(4) as u32, 1, 1), 128, 0;
                        layer.ffn_gate.ptr, layer.ffn_up.ptr, self.q8_buf.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32);
                } else if layer.ffn_gate.fmt == 8 && layer.ffn_up.fmt == 8 {
                    launch_on!(hip, stream, f_gu, (self.ff.div_ceil(8) as u32, 1, 1), 256, 0;
                        layer.ffn_gate.ptr, layer.ffn_up.ptr, self.conv.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32);
                } else if layer.ffn_gate.fmt == 12 && layer.ffn_up.fmt == 12 {
                    launch_on!(hip, stream, self.ops["draft_gate_up_silu_q4k_m8"], (self.ff.div_ceil(4) as u32, 1, 1), 128, 0;
                        layer.ffn_gate.ptr, layer.ffn_up.ptr, self.conv.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32);
                } else {
                    return Err(format!("unsupported DFlash2 FFN gate/up formats ({}, {})", layer.ffn_gate.fmt, layer.ffn_up.fmt).into());
                }
            }
            if self.use_cs_q8 && m == 8 && layer.ffn_down.fmt == 8 {
                self.pack_q8_on(hip, stream, self.ffn_act.ptr(), self.ff, m)?;
                launch_on!(hip, stream, f_mm_cs, (w.div_ceil(4) as u32, 1, 1), 128, 0;
                    layer.ffn_down.ptr, self.q8_buf.ptr(), self.tmp.ptr(), self.ff as i32, w as i32);
            } else {
                self.mm_tiled_on(hip, stream, layer.ffn_down, self.ffn_act.ptr(), self.tmp.ptr(), self.ff, w, m)?;
            }
            if self.use_draft_fuse && l + 1 < self.layers.len() {
                launch_on!(hip, stream, f_conv_res_rms, (m as u32, 1, 1), 256, 0;
                    self.tmp.ptr(), self.coeff.ptr(), layer.ffn_conv_base,
                    self.x.ptr(), self.norm.ptr(), self.layers[l + 1].attn_norm,
                    w as i32, self.group as i32, self.kernel as i32, self.eps);
                attn_norm_ready = true;
            } else {
                launch_on!(hip, stream, f_conv, (conv_gx, m as u32, 1), 256, 0;
                    self.tmp.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.x.ptr(),
                    w as i32, self.group as i32, self.kernel as i32, 1i32, 1i32);
            }
            pmark!("df_5L_ffn");
        }

        // 3. Output norm + shared target lm_head (Q6_K m=2/3/7) + low-rank lattice selector
        launch_on!(hip, stream, f_rms, (active as u32, 1, 1), 256, 0;
            x_sub, x_sub, self.output_norm, w as i32, self.eps);
        pmark!("df_out_norm");
        }
        if use_fused_vocab_topk {
            if !use_mega {
                self.pack_q8_on(hip, stream, x_sub, w, active)?;
            }
            let op = match active {
                2 => "draft_q6_vocab_topk_m2",
                3 => "draft_q6_vocab_topk_m3",
                _ => "draft_q6_vocab_topk_m7",
            };
            launch_on!(hip, stream, self.ops[op], (groups as u32, 1, 1), 256, 0;
                output.w, self.q8_buf.ptr(), scores_sub, tiles_sub,
                output.k as i32, self.vocab as i32, self.top_k as i32, groups as i32);
            pmark!("df_vocab_q6k");
            self.mm_tiled_on(hip, stream, self.sel_hidden, x_sub, q_sub, w, self.rank, active)?;
            pmark!("df_sel_hidden");
        } else {
            v_batch.dflash_vocab_proj_on(stream, output, x_sub, self.packed.ptr(), scores_sub, w, active)?;
            pmark!("df_vocab_q6k");
            self.mm_tiled_on(hip, stream, self.sel_hidden, x_sub, q_sub, w, self.rank, active)?;
            pmark!("df_sel_hidden");

            launch_on!(hip, stream, self.ops["draft_tile_sort"], (groups as u32, active as u32, 1), 256, 2048;
                scores_sub, tiles_sub, self.vocab as i32, self.top_k as i32, groups as i32);
            pmark!("df_tile_sort");
        }
        launch_on!(hip, stream, self.ops["draft_merge_parallel"], (active as u32, 1, 1), 256, (4 * groups) as u32;
            scores_sub, tiles_sub, best_sub, self.vocab as i32, self.top_k as i32, groups as i32);
        pmark!("df_merge_top");
        if self.sel_prev.fmt == 8 && self.sel_next.fmt == 8 {
            launch_on!(hip, stream, self.ops["draft_lattice_param"], ((self.top_k * self.top_k).div_ceil(128) as u32, active as u32, 1), 128, 0;
                self.scores.ptr(), self.best.ptr(), self.q.ptr(), self.sel_prev.ptr, self.sel_next.ptr,
                self.lattice.ptr(), self.vocab as i32, self.rank as i32, self.top_k as i32, d_params, self.cap);
        } else {
            launch_on!(hip, stream, self.ops["draft_lattice_param_fmt"], ((self.top_k * self.top_k).div_ceil(128) as u32, active as u32, 1), 128, 0;
                self.scores.ptr(), self.best.ptr(), self.q.ptr(), self.sel_prev.ptr, self.sel_next.ptr,
                self.lattice.ptr(), self.vocab as i32, self.rank as i32, self.top_k as i32, d_params, self.cap,
                self.sel_prev.fmt as i32, self.sel_next.fmt as i32);
        }
        pmark!("df_lattice");
        Ok(())
    }

    fn record_propose(
        &self,
        hip: &QwenHip,
        stream: Ptr,
        v_batch: &batch::Batch<'_>,
        embed: Ptr,
        embed_fmt: u32,
        output: Matrix,
        active: usize,
        mut ev: Option<&mut crate::qwen35::hip_ctx::PrefillEvents<'_>>,
    ) -> Result<()> {
        self.record_propose_backbone(hip, stream, v_batch, embed, embed_fmt, output, active, ev.as_deref_mut())?;
        let walk_op = if self.use_tree_walk { "draft_walk_tree" } else { "draft_walk" };
        launch_on!(hip, stream, self.ops[walk_op], (1, 1, 1), 1, 0;
            self.best.ptr(), self.lattice.ptr(), self.out_ids.ptr(), self.top_k as i32, (active + 1) as i32);
        if let Some(e) = ev.as_deref_mut() { e.mark("df_walk")?; }
        Ok(())
    }

    /// Pre-captures DFlash 2 HIP Graphs at load so request #1 pays 0 ms capture overhead.
    pub(super) fn warmup_graphs(
        &mut self,
        hip: &QwenHip,
        v_batch: &batch::Batch<'_>,
        embed: Ptr,
        embed_fmt: u32,
        output: Matrix,
    ) -> Result<()> {
        if self.use_short_graph && self.block == 8 {
            for want in [2usize, 3, 7] {
                let _ = self.propose_tree(hip, v_batch, embed, embed_fmt, output, 0, want, None)?;
            }
        } else {
            let _ = self.propose_tree(hip, v_batch, embed, embed_fmt, output, 0, self.block - 1, None)?;
        }
        self.reset();
        Ok(())
    }

    /// Proposes up to `want` speculative tokens (clamped to `2`, `3`, or `block - 1`) starting from `anchor`,
    /// returning Branch A, Branch B (runner-up fork), and per-step softmax probabilities when `use_tree_walk` is active.
    pub(super) fn propose_tree(
        &mut self,
        hip: &QwenHip,
        v_batch: &batch::Batch<'_>,
        embed: Ptr,
        embed_fmt: u32,
        output: Matrix,
        anchor: u32,
        want: usize,
        mut ev: Option<&mut crate::qwen35::hip_ctx::PrefillEvents<'_>>,
    ) -> Result<DraftProposal> {
        let m = self.block;
        let (slot, active) = select_propose_active(self.use_short_graph, m - 1, want);
        let read_words = if self.use_tree_walk { 15usize } else { active };

        let mut host_ids = [self.mask; 8];
        host_ids[0] = anchor;
        let host_params = [anchor as i32, self.len as i32];

        let mut fast_out = [0u32; 16];
        let mut used_fast = false;
        let run_res: Result<()> = (|| {
            if let Some(io) = &mut self.io {
                io.ids.set(host_ids);
                io.params.set(host_params);
                hip.copy_h2d_async(self.tokens_dev.ptr(), io.ids.ptr(), m * 4)?;
                hip.copy_h2d_async(self.params_buf.ptr(), io.params.ptr(), 8)?;
            } else {
                let id_bytes: Vec<u8> = host_ids[..m].iter().flat_map(|t| t.to_le_bytes()).collect();
                hip.copy_h2d_sync(self.tokens_dev.ptr(), &id_bytes)?;
                let param_bytes: Vec<u8> = host_params.iter().flat_map(|v| v.to_le_bytes()).collect();
                hip.copy_h2d_sync(self.params_buf.ptr(), &param_bytes)?;
            }

            if self.use_graph {
                if self.propose_graphs[slot].is_none() {
                    let g = CapturedGraph::capture(&hip.api, hip.stream, |stream| {
                        self.record_propose(hip, stream, v_batch, embed, embed_fmt, output, active, None)
                    })?;
                    self.propose_graphs[slot] = Some(g);
                }
                self.propose_graphs[slot].as_ref().unwrap().launch(hip.stream)?;
            } else {
                if let Some(e) = ev.as_deref_mut() { e.restart()?; }
                self.record_propose(hip, hip.stream, v_batch, embed, embed_fmt, output, active, ev.as_deref_mut())?;
                if let Some(e) = ev.as_deref() {
                    for (lbl, ms) in e.totals()? { *self.prof_totals.entry(lbl).or_default() += f64::from(ms); }
                }
            }

            if hip.read_u32_fast(self.out_ids.ptr(), &mut fast_out[..read_words])? {
                used_fast = true;
            } else if let Some(io) = &self.io {
                hip.copy_d2h_async(io.out.ptr(), self.out_ids.ptr(), read_words * 4)?;
                hip.sync()?;
            } else {
                hip.sync()?;
            }
            Ok(())
        })();
        if let Err(err) = run_res {
            let _ = hip.sync();
            return Err(err);
        }

        let out_arr: [i32; 16] = if used_fast {
            std::array::from_fn(|i| fast_out[i] as i32)
        } else if let Some(io) = &self.io {
            io.out.get()
        } else {
            let mut raw = vec![0u8; read_words * 4];
            hip.copy_d2h_sync(&mut raw, self.out_ids.ptr())?;
            let mut arr = [0i32; 16];
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                arr[i] = i32::from_le_bytes(chunk.try_into().unwrap());
            }
            arr
        };
        let mut branch_a = Vec::with_capacity(active);
        for &id in &out_arr[..active] {
            if id < 0 || (id as usize) >= self.vocab {
                return Err(format!("invalid Qwen4 DFlash2 proposal ID {id}").into());
            }
            branch_a.push(id as u32);
        }
        let mut branch_b = [0u32; 3];
        let mut branch_b_len = 0usize;
        let mut prob_a = [0.0f32; 7];
        let mut prob_b = [0.0f32; 3];
        if self.use_tree_walk {
            branch_b_len = active.min(3);
            for i in 0..branch_b_len {
                let id = out_arr[7 + i];
                if id < 0 || (id as usize) >= self.vocab {
                    return Err(format!("invalid Qwen4 DFlash2 Branch B proposal ID {id}").into());
                }
                branch_b[i] = id as u32;
            }
            let unpack = |idx: usize| -> f32 {
                let w = out_arr[10 + (idx / 2)] as u32;
                let q = if idx % 2 == 0 { w & 0xFFFF } else { (w >> 16) & 0xFFFF };
                q as f32 / 65535.0
            };
            for i in 0..active.min(7) {
                prob_a[i] = unpack(i);
            }
            for i in 0..branch_b_len {
                prob_b[i] = unpack(7 + i);
            }
        }
        Ok(DraftProposal {
            branch_a,
            branch_b,
            branch_b_len,
            prob_a,
            prob_b,
            has_probs: self.use_tree_walk,
        })
    }
}

#[inline]
fn select_propose_active(use_short_graph: bool, max_active: usize, want: usize) -> (usize, usize) {
    if !use_short_graph || max_active != 7 {
        return (2, max_active);
    }
    if want <= 2 {
        (0, 2)
    } else if want <= 3 {
        (1, 3)
    } else {
        (2, max_active)
    }
}

fn trimmed_dims(dims: &[usize]) -> &[usize] {
    let mut end = dims.len();
    while end > 1 && dims[end - 1] == 1 {
        end -= 1;
    }
    &dims[..end]
}

fn validate_f32_tensor(name: &str, fmt: u32, dims: &[usize], expected: &[usize]) -> Result<()> {
    if fmt != 0 {
        return Err(format!("Qwen4 DFlash2 tensor {name} fmt={fmt} (expected F32)").into());
    }
    if trimmed_dims(dims) != expected {
        return Err(format!("Qwen4 DFlash2 tensor {name} dims={dims:?} (expected {expected:?})").into());
    }
    Ok(())
}

fn validate_quant_matrix(name: &str, fmt: u32, dims: &[usize], k: usize, n: usize) -> Result<()> {
    let block_align = match fmt {
        8 => 32usize,
        12 | 14 => 256usize,
        _ => {
            return Err(format!(
                "Qwen4 DFlash2 tensor {name} fmt={fmt} (expected Q8_0/Q4_K/Q6_K)"
            )
            .into());
        }
    };
    if trimmed_dims(dims) != [k, n] {
        return Err(format!(
            "Qwen4 DFlash2 tensor {name} dims={dims:?} (expected [{k}, {n}])"
        )
        .into());
    }
    if k == 0 || k % block_align != 0 {
        return Err(format!(
            "Qwen4 DFlash2 tensor {name} k={k} not divisible by block size {block_align} for fmt={fmt}"
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_tensor_shape_and_block_validation() {
        assert!(validate_f32_tensor("enc.output_norm.weight", 0, &[2048, 1, 1, 1], &[2048]).is_ok());
        assert!(validate_f32_tensor("blk.0.attn_conv_base", 0, &[2048, 2, 2, 1], &[2048, 2, 2]).is_ok());
        assert!(validate_f32_tensor("enc.output_norm.weight", 1, &[2048], &[2048]).is_err());
        assert!(validate_f32_tensor("enc.output_norm.weight", 0, &[1024], &[2048]).is_err());

        assert!(validate_quant_matrix("fc.weight", 8, &[10240, 2048, 1, 1], 10240, 2048).is_ok());
        assert!(validate_quant_matrix("fc.weight", 12, &[10240, 2048], 10240, 2048).is_ok());
        assert!(validate_quant_matrix("selector_predecessor.weight", 14, &[256, 248320], 256, 248320).is_ok());
        // Reject unsupported format
        assert!(validate_quant_matrix("fc.weight", 13, &[10240, 2048], 10240, 2048).is_err());
        // Reject wrong dims
        assert!(validate_quant_matrix("fc.weight", 8, &[2048, 10240], 10240, 2048).is_err());
        // Reject unaligned k for Q4_K (requires k % 256 == 0) while Q8_0 allows k % 32 == 0
        assert!(validate_quant_matrix("selector_predecessor.weight", 8, &[128, 248320], 128, 248320).is_ok());
        assert!(validate_quant_matrix("selector_predecessor.weight", 12, &[128, 248320], 128, 248320).is_err());
    }

    #[test]
    fn short_graph_active_selection() {
        assert_eq!(select_propose_active(true, 7, 1), (0, 2));
        assert_eq!(select_propose_active(true, 7, 2), (0, 2));
        assert_eq!(select_propose_active(true, 7, 3), (1, 3));
        assert_eq!(select_propose_active(true, 7, 4), (2, 7));
        assert_eq!(select_propose_active(true, 7, 7), (2, 7));
        assert_eq!(select_propose_active(false, 7, 2), (2, 7));
    }
}
