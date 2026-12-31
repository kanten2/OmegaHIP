//! Official Meta DFlash 2 drafter for Muse Glimmer 1.5 30B (`block_size=16`, 5 layers).
//! Zero-copy shares target `token_embd.weight` and `output.weight` (`Q4_K`),
//! uses pure HIP `Q4_K` + `BF16` kernels and existing `dflash` module ops.

use super::{MuseEngine, Q8_BLOCK_BYTES};
use crate::gguf::Model as GgufModel;
use crate::hip::FeaturePoint;
use crate::inkling::dflash::DraftModel;
use crate::qwen35::hip_ctx::{DeviceBuffer, LoadedModule, QwenHip};
use std::{
    collections::BTreeMap,
    error::Error,
    ffi::{CString, c_void},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Ptr = *mut c_void;

pub(crate) const DRAFT_BLOCK_MAX: usize = 16;
pub(crate) const VERIFY_TREE_MAX: usize = 32;

macro_rules! launch_s {
    ($hip:expr, $func:expr, $grid:expr, $block:expr, $shared:expr; $($arg:expr),* $(,)?) => {{
        let mut args: [*mut c_void; _] = [$(&mut { $arg } as *mut _ as *mut c_void),*];
        unsafe { $hip.launch($func, $grid, ($block, 1, 1), $shared, $hip.stream, &mut args)?; }
    }};
}

pub(super) struct DraftLayer {
    attn_norm: Ptr,
    attn_conv_base: Ptr,
    attn_conv_proj: Ptr,
    pub(super) attn_q: Ptr,
    pub(super) attn_k: Ptr,
    pub(super) attn_v: Ptr,
    attn_q_norm: Ptr,
    attn_k_norm: Ptr,
    pub(super) attn_out: Ptr,
    ffn_norm: Ptr,
    ffn_conv_base: Ptr,
    ffn_conv_proj: Ptr,
    pub(super) ffn_gate: Ptr,
    pub(super) ffn_up: Ptr,
    pub(super) ffn_down: Ptr,
}

pub(crate) struct MuseDraft {
    _dflash_mod: LoadedModule,
    dflash_ops: BTreeMap<&'static str, Ptr>,
    _weights: DeviceBuffer,
    pub(super) fc: Ptr,
    enc_norm: Ptr,
    output_norm: Ptr,
    sel_hidden: Ptr,
    sel_prev: Ptr,
    sel_next: Ptr,
    pub(super) layers: Vec<DraftLayer>,
    pub taps: Vec<usize>,
    pub features: DeviceBuffer,
    ring: DeviceBuffer,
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
    gate: DeviceBuffer,
    scores: DeviceBuffer,
    tiles: DeviceBuffer,
    best: DeviceBuffer,
    lattice: DeviceBuffer,
    pub(super) out_ids: DeviceBuffer,
    pub block: usize,
    pub window: usize,
    pub mask: u32,
    pub(super) width: usize,
    pub(super) ff: usize,
    pub(super) heads: usize,
    pub(super) kv: usize,
    pub(super) head_dim: usize,
    rank: usize,
    top_k: usize,
    group: usize,
    vocab: usize,
    eps: f32,
    rope_base: f32,
}

impl MuseDraft {
    pub(crate) fn load(hip: &QwenHip, target: &GgufModel, draft_path: &Path, prefill_chunk: usize) -> Result<Self> {
        let target_layers = target
            .meta_u64("block_count")
            .ok_or("missing muse-glimmer.block_count")? as usize;
        let spec = DraftModel::open(draft_path, target, target_layers)?;
        let m = &spec.weights;
        let get_u = |k: &str| -> Result<usize> {
            Ok(m.meta_u64(k).ok_or_else(|| format!("missing dflash.{k}"))? as usize)
        };
        let width = spec.width;
        let layers_n = spec.layers;
        let block = spec.block;
        let window = spec.window;
        let mask = u32::try_from(spec.mask)?;
        let vocab = m.vocab_len;
        let heads = get_u("attention.head_count")?;
        let kv = get_u("attention.head_count_kv")?;
        let head_dim = get_u("attention.key_length")?;
        let ff = get_u("feed_forward_length")?;
        let rank = get_u("selector_rank")?;
        let top_k = get_u("selector_top_k")?;
        let group = get_u("conv_group_size")?;
        let conv_k = get_u("conv_kernel_size")?;
        let eps = m.meta_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_base = m.meta_f32("rope.freq_base").unwrap_or(500_000.0);

        if block > DRAFT_BLOCK_MAX || head_dim != 128 || conv_k != 2 || width % group != 0 {
            return Err("unsupported Muse Glimmer DFlash2 geometry".into());
        }
        let mut taps = Vec::with_capacity(spec.taps.len());
        for p in &spec.taps {
            match *p {
                FeaturePoint::VisitInput(idx) => taps.push(idx),
                _ => return Err("Muse Glimmer DFlash2 requires VisitInput taps".into()),
            }
        }

        let (file, base_off, region) = m.tensor_region_source()?;
        let weights = hip.upload_file_region(file, base_off, region.len())?;

        let ptr_of = |name: &str, expect_fmt: u32| -> Result<Ptr> {
            let t = m.info(name)?;
            if t.format != expect_fmt {
                return Err(format!("dflash tensor {name} fmt={} (expected {expect_fmt})", t.format).into());
            }
            let rel = usize::try_from(t.offset - base_off)?;
            if matches!(expect_fmt, 12 | 30) && rel % 16 != 0 {
                return Err(format!("dflash tensor {name} not 16-byte aligned ({rel})").into());
            }
            Ok(weights.offset(rel))
        };

        let fc = ptr_of("fc.weight", 12)?;
        let enc_norm = ptr_of("enc.output_norm.weight", 0)?;
        let output_norm = ptr_of("output_norm.weight", 0)?;
        let sel_hidden = ptr_of("selector_hidden.weight", 30)?;
        let sel_prev = ptr_of("selector_predecessor.weight", 30)?;
        let sel_next = ptr_of("selector_successor.weight", 30)?;

        let mut layers = Vec::with_capacity(layers_n);
        for i in 0..layers_n {
            layers.push(DraftLayer {
                attn_norm: ptr_of(&format!("blk.{i}.attn_norm.weight"), 0)?,
                attn_conv_base: ptr_of(&format!("blk.{i}.attn_conv_base"), 0)?,
                attn_conv_proj: ptr_of(&format!("blk.{i}.attn_conv_proj.weight"), 30)?,
                attn_q: ptr_of(&format!("blk.{i}.attn_q.weight"), 12)?,
                attn_k: ptr_of(&format!("blk.{i}.attn_k.weight"), 12)?,
                attn_v: ptr_of(&format!("blk.{i}.attn_v.weight"), 12)?,
                attn_q_norm: ptr_of(&format!("blk.{i}.attn_q_norm.weight"), 0)?,
                attn_k_norm: ptr_of(&format!("blk.{i}.attn_k_norm.weight"), 0)?,
                attn_out: ptr_of(&format!("blk.{i}.attn_output.weight"), 12)?,
                ffn_norm: ptr_of(&format!("blk.{i}.ffn_norm.weight"), 0)?,
                ffn_conv_base: ptr_of(&format!("blk.{i}.ffn_conv_base"), 0)?,
                ffn_conv_proj: ptr_of(&format!("blk.{i}.ffn_conv_proj.weight"), 30)?,
                ffn_gate: ptr_of(&format!("blk.{i}.ffn_gate.weight"), 12)?,
                ffn_up: ptr_of(&format!("blk.{i}.ffn_up.weight"), 12)?,
                ffn_down: ptr_of(&format!("blk.{i}.ffn_down.weight"), 12)?,
            });
        }

        let dflash_mod = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("dflash"))?;
        let mut dflash_ops = BTreeMap::new();
        for name in [
            "draft_rms_copy",
            "draft_rope",
            "draft_store_kv",
            "draft_conv_residual",
            "draft_rms_rope_qk",
            "draft_conv_res_rms",
            "draft_kv_norm_rope_store",
            "draft_attention",
            "draft_tile_sort",
            "draft_merge_parallel",
            "draft_walk",
        ] {
            dflash_ops.insert(name, dflash_mod.func(&CString::new(name)?)?);
        }

        let feat_cols = width * taps.len();
        let q_dim = heads * head_dim;
        let kv_dim = kv * head_dim;
        let nc = 4 * (width / group);
        let max_q8_blocks = feat_cols.max(ff).max(width).max(q_dim) / 32;
        let groups = vocab.div_ceil(256);

        Ok(Self {
            _dflash_mod: dflash_mod,
            dflash_ops,
            _weights: weights,
            fc,
            enc_norm,
            output_norm,
            sel_hidden,
            sel_prev,
            sel_next,
            layers,
            taps,
            features: hip.alloc(prefill_chunk * feat_cols * 4)?,
            ring: hip.alloc(layers_n * 2 * window * kv_dim * 2)?,
            tokens_dev: hip.alloc(block * 4)?,
            x: hip.alloc(block * width * 4)?,
            norm: hip.alloc(block * width * 4)?,
            coeff: hip.alloc(block * nc * 4)?,
            conv: hip.alloc(block * width * 4)?,
            q: hip.alloc(block * q_dim * 4)?,
            k: hip.alloc(block * kv_dim * 4)?,
            v: hip.alloc(block * kv_dim * 4)?,
            ctx: hip.alloc(block * q_dim * 4)?,
            tmp: hip.alloc(block * width * 4)?,
            ffn_act: hip.alloc(block * ff * 4)?,
            packed: hip.alloc(block * max_q8_blocks * Q8_BLOCK_BYTES)?,
            gate: hip.alloc(block * rank * 4)?,
            scores: hip.alloc(block * vocab * 4)?,
            tiles: hip.alloc(block * groups * top_k * 4)?,
            best: hip.alloc(block * top_k * 4)?,
            lattice: hip.alloc((block - 1) * top_k * top_k * 4)?,
            out_ids: hip.alloc(block * 4)?,
            block,
            window,
            mask,
            width,
            ff,
            heads,
            kv,
            head_dim,
            rank,
            top_k,
            group,
            vocab,
            eps,
            rope_base,
        })
    }

    pub(crate) fn rings(&self, l: usize) -> [Ptr; 2] {
        let bytes = self.window * self.kv * self.head_dim * 2;
        [self.ring.offset(2 * l * bytes), self.ring.offset((2 * l + 1) * bytes)]
    }

    pub(crate) fn snapshot_ring(&self, hip: &QwenHip, len: usize) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let slots = len.min(self.window);
        let bytes = slots * self.kv * self.head_dim * 2;
        let mut out: Vec<(Vec<u8>, Vec<u8>)> = (0..self.layers.len())
            .map(|_| (vec![0u8; bytes], vec![0u8; bytes]))
            .collect();
        if bytes > 0 {
            let mut ops: Vec<(Ptr, &mut [u8])> = Vec::with_capacity(self.layers.len() * 2);
            for (l, (kb, vb)) in out.iter_mut().enumerate() {
                let [hk, hv] = self.rings(l);
                ops.push((hk, kb.as_mut_slice()));
                ops.push((hv, vb.as_mut_slice()));
            }
            hip.copy_d2h_batched(&mut ops)?;
        }
        Ok(out)
    }

    pub(crate) fn restore_ring(&self, hip: &QwenHip, data: &[(Vec<u8>, Vec<u8>)]) -> Result<()> {
        if data.len() != self.layers.len() {
            return Err("DFlash2 ring snapshot layer count mismatch".into());
        }
        let mut ops: Vec<(Ptr, &[u8])> = Vec::with_capacity(self.layers.len() * 2);
        for (l, (kb, vb)) in data.iter().enumerate() {
            let [hk, hv] = self.rings(l);
            if !kb.is_empty() {
                ops.push((hk, kb.as_slice()));
                ops.push((hv, vb.as_slice()));
            }
        }
        hip.copy_h2d_batched(&ops)
    }

    pub(crate) fn tap(&self, engine: &MuseEngine, layer_idx: usize, residual: Ptr, m: usize) -> Result<()> {
        if let Some(slot) = self.taps.iter().position(|&idx| idx == layer_idx) {
            let f = engine.funcs["mg_tap_feature"];
            let d4 = (self.width / 4) as u32;
            launch_s!(engine.hip, f, (d4.div_ceil(256), m as u32, 1), 256, 0;
                residual, self.features.ptr(), self.width as i32, self.taps.len() as i32, slot as i32, m as i32);
        }
        Ok(())
    }

    pub(crate) fn inject(&self, engine: &MuseEngine, pos0: usize, count: usize) -> Result<()> {
        let feat_cols = self.width * self.taps.len();
        let kv_dim = self.kv * self.head_dim;
        let f_pack = engine.funcs["mg_pack_q8_batch"];
        let f_gemm = engine.funcs["mg_q4k_gemm_bm16"];
        let f_rms = self.dflash_ops["draft_rms_copy"];
        let f_rope = self.dflash_ops["draft_rope"];
        let f_store = self.dflash_ops["draft_store_kv"];

        let mut off = 0usize;
        while off < count {
            let m = (count - off).min(self.block);
            let m_i32 = m as i32;
            let m_u32 = m as u32;
            let src = self.features.offset(off * feat_cols * 4);
            if engine.fc_repacked && engine.i8_wmma {
                let f_pack_t16 = engine.funcs["mg_pack_q8_batch_t16"];
                launch_s!(engine.hip, f_pack_t16, ((feat_cols as u32) / 256, m_u32, 1), 256, 0;
                    src, self.packed.ptr(), m_i32, feat_cols as i32);
                engine.launch_i8_q4k_target(self.fc, self.packed.ptr(), self.x.ptr(), feat_cols as i32, self.width as i32, m_i32)?;
            } else {
                launch_s!(engine.hip, f_pack, ((feat_cols as u32) / 256, m_u32, 1), 256, 0;
                    src, self.packed.ptr(), m_i32, feat_cols as i32);
                launch_s!(engine.hip, f_gemm, (((self.width as u32) + 3) / 4, 1, 1), 128, 0;
                    self.fc, self.packed.ptr(), self.x.ptr(), feat_cols as i32, self.width as i32, m_i32);
            }
            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.x.ptr(), self.enc_norm, self.width as i32, self.eps);
            let f_pack_kv = if engine.repack_q4k { engine.funcs["mg_pack_q8_batch_t16"] } else { f_pack };
            launch_s!(engine.hip, f_pack_kv, ((self.width as u32) / 256, m_u32, 1), 256, 0;
                self.x.ptr(), self.packed.ptr(), m_i32, self.width as i32);
            for (l, layer) in self.layers.iter().enumerate() {
                if engine.repack_q4k {
                    engine.launch_i8_q4k_target(layer.attn_k, self.packed.ptr(), self.k.ptr(), self.width as i32, kv_dim as i32, m_i32)?;
                    engine.launch_i8_q4k_target(layer.attn_v, self.packed.ptr(), self.v.ptr(), self.width as i32, kv_dim as i32, m_i32)?;
                } else {
                    launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                        layer.attn_k, self.packed.ptr(), self.k.ptr(), self.width as i32, kv_dim as i32, m_i32);
                    launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                        layer.attn_v, self.packed.ptr(), self.v.ptr(), self.width as i32, kv_dim as i32, m_i32);
                }
                let [hk, hv] = self.rings(l);
                if engine.phase30_draft_fuse && self.head_dim == 128 {
                    let f_kv_fuse = self.dflash_ops["draft_kv_norm_rope_store"];
                    launch_s!(engine.hip, f_kv_fuse, ((m * self.kv) as u32, 1, 1), 64, 0;
                        self.k.ptr(), self.v.ptr(), layer.attn_k_norm, hk, hv,
                        self.kv as i32, (pos0 + off) as i32, self.window as i32, self.rope_base, self.eps);
                } else {
                    launch_s!(engine.hip, f_rms, ((m * self.kv) as u32, 1, 1), 256, 0;
                        self.k.ptr(), self.k.ptr(), layer.attn_k_norm, self.head_dim as i32, self.eps);
                    launch_s!(engine.hip, f_rope, ((m * self.kv) as u32, 1, 1), 64, 0;
                        self.k.ptr(), self.kv as i32, self.head_dim as i32, (pos0 + off) as i32, self.rope_base);
                    launch_s!(engine.hip, f_store, (m_u32, 1, 1), 256, 0;
                        self.k.ptr(), self.v.ptr(), hk, hv, kv_dim as i32, (pos0 + off) as i32, self.window as i32);
                }
            }
            off += m;
        }
        Ok(())
    }

    /// Graph-capturable zero-sync GPU draft proposal reading `[anchor, pos]` from `engine.scratch.decode_params`.
    pub(crate) fn record_propose_gpu_only_dev(&self, engine: &MuseEngine, verify_m: usize) -> Result<()> {
        let m = self.block;
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let w = self.width;
        let q_dim = self.heads * self.head_dim;
        let kv_dim = self.kv * self.head_dim;
        let nc = 4 * (w / self.group);
        let d_params = engine.scratch.decode_params.ptr();

        let f_init = engine.funcs["mg_draft_init_tokens_dev"];
        let f_embed = engine.funcs["mg_embed_q4k_raw_batch"];
        let f_pack = engine.funcs["mg_pack_q8_batch"];
        let f_pack_i8 = if engine.repack_q4k { engine.funcs["mg_pack_q8_batch_t16"] } else { f_pack };
        let f_gemm = engine.funcs["mg_q4k_gemm_bm16"];
        let f_ffn = engine.funcs["mg_ffn_gu_swiglu_q4k_bm16"];
        let f_bf16 = engine.funcs["mg_bf16_gemm_bm16"];
        let f_lat = engine.funcs["mg_dflash_lattice_bf16_dev"];
        let f_rms = self.dflash_ops["draft_rms_copy"];
        let f_rope = engine.funcs["mg_draft_rope_dev"];
        let f_conv = self.dflash_ops["draft_conv_residual"];
        let f_attn = engine.funcs["mg_draft_attention_fast_dev"];
        let f_sort = self.dflash_ops["draft_tile_sort"];
        let f_merge = self.dflash_ops["draft_merge_parallel"];
        let f_walk = self.dflash_ops["draft_walk"];

        launch_s!(engine.hip, f_init, (1, 1, 1), 32, 0;
            d_params, self.mask, self.tokens_dev.ptr(), m_i32);
        launch_s!(engine.hip, f_embed, (m_u32, 1, 1), 256, 0;
            engine.tok_embd, self.x.ptr(), self.tokens_dev.ptr(), m_i32, w as i32);

        let conv_grid_x = (w as u32).div_ceil(256);
        let use_p30 = engine.phase30_draft_fuse
            && engine.i8_wmma
            && engine.repack_q4k
            && self.head_dim == 128
            && m == 16
            && w % 256 == 0
            && !self.layers.is_empty();

        if use_p30 {
            let f_conv_pack = engine.funcs["mg_draft_conv_pack_t16"];
            let f_rope_qk = engine.funcs["mg_draft_rms_rope_qk_dev"];
            let f_conv_res_rms = self.dflash_ops["draft_conv_res_rms"];
            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.norm.ptr(), self.layers[0].attn_norm, w as i32, self.eps);
            for (l, layer) in self.layers.iter().enumerate() {
                launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
                launch_s!(engine.hip, f_conv_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.norm.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.packed.ptr(),
                    m_i32, w as i32, self.group as i32);
                engine.launch_i8_qkv_draft(
                    layer.attn_q, layer.attn_k, layer.attn_v,
                    self.packed.ptr(), self.q.ptr(), self.k.ptr(), self.v.ptr(),
                    w as i32, q_dim as i32, kv_dim as i32, m_i32)?;
                launch_s!(engine.hip, f_rope_qk, ((m * (self.heads + self.kv)) as u32, 1, 1), 64, 0;
                    self.q.ptr(), layer.attn_q_norm, self.heads as i32,
                    self.k.ptr(), layer.attn_k_norm, self.kv as i32,
                    m_i32, d_params, self.rope_base, self.eps);
                let [hk, hv] = self.rings(l);
                launch_s!(engine.hip, f_attn, (self.heads as u32, m_u32, 1), 128, 0;
                    self.q.ptr(), hk, hv, self.k.ptr(), self.v.ptr(), self.ctx.ptr(),
                    self.heads as i32, self.kv as i32, self.head_dim as i32, d_params, m_i32, self.window as i32);
                launch_s!(engine.hip, f_pack_i8, ((q_dim as u32) / 256, m_u32, 1), 256, 0;
                    self.ctx.ptr(), self.packed.ptr(), m_i32, q_dim as i32);
                engine.launch_i8_q4k_target(layer.attn_out, self.packed.ptr(), self.tmp.ptr(), q_dim as i32, w as i32, m_i32)?;
                launch_s!(engine.hip, f_conv_res_rms, (m_u32, 1, 1), 256, 0;
                    self.tmp.ptr(), self.coeff.ptr(), layer.attn_conv_base,
                    self.x.ptr(), self.norm.ptr(), layer.ffn_norm,
                    w as i32, self.group as i32, 2i32, self.eps);

                launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.ffn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
                launch_s!(engine.hip, f_conv_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.norm.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.packed.ptr(),
                    m_i32, w as i32, self.group as i32);
                if engine.phase26e_i8_m16 && self.ff % 32 == 0 {
                    let f_ffn_pack = engine.funcs[if engine.phase26e_ffn_v4 {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp"
                    } else {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp"
                    }];
                    launch_s!(engine.hip, f_ffn_pack, ((self.ff as u32) / 32, 1, 1), 256, 0;
                        layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.ffn_act.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                } else {
                    engine.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                    launch_s!(engine.hip, f_pack_i8, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                        self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                }
                let next_norm = if l + 1 < self.layers.len() {
                    self.layers[l + 1].attn_norm
                } else {
                    self.output_norm
                };
                launch_s!(engine.hip, f_conv_res_rms, (m_u32, 1, 1), 256, 0;
                    self.tmp.ptr(), self.coeff.ptr(), layer.ffn_conv_base,
                    self.x.ptr(), self.norm.ptr(), next_norm,
                    w as i32, self.group as i32, 2i32, self.eps);
            }

            // Skip dead row 0 across lm_head, sel_hidden, tile_sort, and merge_parallel (15 active rows).
            let m_act = m - 1;
            let m_act_i32 = m_act as i32;
            let m_act_u32 = m_act as u32;
            let groups = self.vocab.div_ceil(256);
            let norm_sub = self.norm.offset(w * 4);
            let scores_sub = self.scores.offset(self.vocab * 4);
            let gate_sub = self.gate.offset(self.rank * 4);
            let tiles_sub = self.tiles.offset(groups * self.top_k * 4);
            let best_sub = self.best.offset(self.top_k * 4);

            launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_act_u32, 1), 256, 0;
                norm_sub, self.packed.ptr(), m_act_i32, w as i32);
            engine.launch_i8_q4k_target(engine.output, self.packed.ptr(), scores_sub, w as i32, self.vocab as i32, m_act_i32)?;
            launch_s!(engine.hip, f_bf16, (((self.rank as u32) + 3) / 4, 1, 1), 128, 0;
                self.sel_hidden, norm_sub, gate_sub, w as i32, self.rank as i32, m_act_i32);
            launch_s!(engine.hip, f_sort, (groups as u32, m_act_u32, 1), 256, 2048;
                scores_sub, tiles_sub, self.vocab as i32, self.top_k as i32, groups as i32);
            launch_s!(engine.hip, f_merge, (m_act_u32, 1, 1), 256, (4 * groups) as u32;
                scores_sub, tiles_sub, best_sub, self.vocab as i32, self.top_k as i32, groups as i32);
        } else {
        for (l, layer) in self.layers.iter().enumerate() {
            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.norm.ptr(), layer.attn_norm, w as i32, self.eps);
            launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                layer.attn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.norm.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.conv.ptr(),
                w as i32, self.group as i32, 2i32, 0i32, 0i32);
            if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                if engine.repack_q4k {
                    engine.launch_i8_qkv_draft(
                        layer.attn_q, layer.attn_k, layer.attn_v,
                        self.packed.ptr(), self.q.ptr(), self.k.ptr(), self.v.ptr(),
                        w as i32, q_dim as i32, kv_dim as i32, m_i32)?;
                } else {
                    engine.launch_i8_q4k_target(layer.attn_q, self.packed.ptr(), self.q.ptr(), w as i32, q_dim as i32, m_i32)?;
                    engine.launch_i8_q4k_target(layer.attn_k, self.packed.ptr(), self.k.ptr(), w as i32, kv_dim as i32, m_i32)?;
                    engine.launch_i8_q4k_target(layer.attn_v, self.packed.ptr(), self.v.ptr(), w as i32, kv_dim as i32, m_i32)?;
                }
            } else {
                launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                launch_s!(engine.hip, f_gemm, (((q_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_q, self.packed.ptr(), self.q.ptr(), w as i32, q_dim as i32, m_i32);
                launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_k, self.packed.ptr(), self.k.ptr(), w as i32, kv_dim as i32, m_i32);
                launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_v, self.packed.ptr(), self.v.ptr(), w as i32, kv_dim as i32, m_i32);
            }
            launch_s!(engine.hip, f_rms, ((m * self.heads) as u32, 1, 1), 256, 0;
                self.q.ptr(), self.q.ptr(), layer.attn_q_norm, self.head_dim as i32, self.eps);
            launch_s!(engine.hip, f_rope, ((m * self.heads) as u32, 1, 1), 64, 0;
                self.q.ptr(), self.heads as i32, self.head_dim as i32, d_params, self.rope_base);
            launch_s!(engine.hip, f_rms, ((m * self.kv) as u32, 1, 1), 256, 0;
                self.k.ptr(), self.k.ptr(), layer.attn_k_norm, self.head_dim as i32, self.eps);
            launch_s!(engine.hip, f_rope, ((m * self.kv) as u32, 1, 1), 64, 0;
                self.k.ptr(), self.kv as i32, self.head_dim as i32, d_params, self.rope_base);
            let [hk, hv] = self.rings(l);
            launch_s!(engine.hip, f_attn, (self.heads as u32, m_u32, 1), 128, 0;
                self.q.ptr(), hk, hv, self.k.ptr(), self.v.ptr(), self.ctx.ptr(),
                self.heads as i32, self.kv as i32, self.head_dim as i32, d_params, m_i32, self.window as i32);
            if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((q_dim as u32) / 256, m_u32, 1), 256, 0;
                    self.ctx.ptr(), self.packed.ptr(), m_i32, q_dim as i32);
                engine.launch_i8_q4k_target(layer.attn_out, self.packed.ptr(), self.tmp.ptr(), q_dim as i32, w as i32, m_i32)?;
            } else {
                launch_s!(engine.hip, f_pack, ((q_dim as u32) / 256, m_u32, 1), 256, 0;
                    self.ctx.ptr(), self.packed.ptr(), m_i32, q_dim as i32);
                launch_s!(engine.hip, f_gemm, (((w as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_out, self.packed.ptr(), self.tmp.ptr(), q_dim as i32, w as i32, m_i32);
            }
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.tmp.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.x.ptr(),
                w as i32, self.group as i32, 2i32, 1i32, 1i32);

            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.norm.ptr(), layer.ffn_norm, w as i32, self.eps);
            launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                layer.ffn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.norm.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.conv.ptr(),
                w as i32, self.group as i32, 2i32, 0i32, 0i32);
            if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                if engine.phase26e_i8_m16 && engine.repack_q4k && self.ff % 32 == 0 {
                    let f_ffn_pack = engine.funcs[if engine.phase26e_ffn_v4 {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp"
                    } else {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp"
                    }];
                    launch_s!(engine.hip, f_ffn_pack, ((self.ff as u32) / 32, 1, 1), 256, 0;
                        layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.ffn_act.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                } else {
                    engine.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                    launch_s!(engine.hip, f_pack_i8, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                        self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                }
            } else {
                launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                launch_s!(engine.hip, f_ffn, (((self.ff as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32);
                launch_s!(engine.hip, f_pack, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                    self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                launch_s!(engine.hip, f_gemm, (((w as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32);
            }
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.tmp.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.x.ptr(),
                w as i32, self.group as i32, 2i32, 1i32, 1i32);
        }

        launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
            self.x.ptr(), self.x.ptr(), self.output_norm, w as i32, self.eps);
        if engine.i8_wmma {
            launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                self.x.ptr(), self.packed.ptr(), m_i32, w as i32);
            engine.launch_i8_q4k_target(engine.output, self.packed.ptr(), self.scores.ptr(), w as i32, self.vocab as i32, m_i32)?;
        } else {
            launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                self.x.ptr(), self.packed.ptr(), m_i32, w as i32);
            launch_s!(engine.hip, f_gemm, (((self.vocab as u32) + 3) / 4, 1, 1), 128, 0;
                engine.output, self.packed.ptr(), self.scores.ptr(), w as i32, self.vocab as i32, m_i32);
        }
        launch_s!(engine.hip, f_bf16, (((self.rank as u32) + 3) / 4, 1, 1), 128, 0;
            self.sel_hidden, self.x.ptr(), self.gate.ptr(), w as i32, self.rank as i32, m_i32);

        let groups = self.vocab.div_ceil(256);
        launch_s!(engine.hip, f_sort, (groups as u32, m_u32, 1), 256, 2048;
            self.scores.ptr(), self.tiles.ptr(), self.vocab as i32, self.top_k as i32, groups as i32);
        launch_s!(engine.hip, f_merge, (m_u32, 1, 1), 256, (4 * groups) as u32;
            self.scores.ptr(), self.tiles.ptr(), self.best.ptr(), self.vocab as i32, self.top_k as i32, groups as i32);
        }
        launch_s!(engine.hip, f_lat, (((self.top_k * self.top_k) as u32).div_ceil(128), (m - 1) as u32, 1), 128, 0;
            self.scores.ptr(), self.best.ptr(), self.gate.ptr(), self.sel_prev, self.sel_next,
            self.lattice.ptr(), self.vocab as i32, self.rank as i32, self.top_k as i32, d_params);
        if engine.phase29a_ddtree {
            let f_dd = engine.funcs["mg_draft_ddtree_dev"];
            launch_s!(engine.hip, f_dd, (1, 1, 1), 32, 0;
                self.best.ptr(), self.lattice.ptr(), d_params,
                engine.scratch.tokens_dev.ptr(),
                engine.scratch.tree_depth.ptr(),
                engine.scratch.tree_parent.ptr(),
                engine.scratch.tree_path_slot.ptr(),
                self.top_k as i32, m_i32, verify_m as i32, engine.p29a_temp_scale);
        } else if engine.phase26e_tree {
            let f_wt = engine.funcs["mg_draft_walk_tree_dev"];
            launch_s!(engine.hip, f_wt, (1, 1, 1), 32, 0;
                self.best.ptr(), self.lattice.ptr(), d_params, self.out_ids.ptr(),
                engine.scratch.tokens_dev.ptr(), self.top_k as i32, m_i32, verify_m as i32,
                engine.p26e_tree_p1, engine.p26e_tree_p2);
        } else {
            launch_s!(engine.hip, f_walk, (1, 1, 1), 1, 0;
                self.best.ptr(), self.lattice.ptr(), self.out_ids.ptr(), self.top_k as i32, m_i32);

            let f_prep = engine.funcs["mg_prepare_verify_tokens_dev"];
            launch_s!(engine.hip, f_prep, (1, 1, 1), 32, 0;
                d_params, self.out_ids.ptr(), engine.scratch.tokens_dev.ptr(), verify_m as i32);
        }
        Ok(())
    }

    pub(crate) fn propose_gpu_only(&self, engine: &MuseEngine, pos: usize, anchor: u32, verify_m: usize) -> Result<()> {
        let m = self.block;
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let w = self.width;
        let q_dim = self.heads * self.head_dim;
        let kv_dim = self.kv * self.head_dim;
        let nc = 4 * (w / self.group);

        let mut ids = vec![self.mask; m];
        ids[0] = anchor;
        let id_bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        engine.hip.copy_h2d_sync(self.tokens_dev.ptr(), &id_bytes)?;

        let f_embed = engine.funcs["mg_embed_q4k_raw_batch"];
        let f_pack = engine.funcs["mg_pack_q8_batch"];
        let f_pack_i8 = if engine.repack_q4k { engine.funcs["mg_pack_q8_batch_t16"] } else { f_pack };
        let f_gemm = engine.funcs["mg_q4k_gemm_bm16"];
        let f_ffn = engine.funcs["mg_ffn_gu_swiglu_q4k_bm16"];
        let f_bf16 = engine.funcs["mg_bf16_gemm_bm16"];
        let f_lat = engine.funcs["mg_dflash_lattice_bf16"];
        let f_rms = self.dflash_ops["draft_rms_copy"];
        let f_rope = self.dflash_ops["draft_rope"];
        let f_conv = self.dflash_ops["draft_conv_residual"];
        let f_attn = engine.funcs["mg_draft_attention_fast"];
        let f_sort = self.dflash_ops["draft_tile_sort"];
        let f_merge = self.dflash_ops["draft_merge_parallel"];
        let f_walk = self.dflash_ops["draft_walk"];

        launch_s!(engine.hip, f_embed, (m_u32, 1, 1), 256, 0;
            engine.tok_embd, self.x.ptr(), self.tokens_dev.ptr(), m_i32, w as i32);

        let use_wmma = false;
        let conv_grid_x = (w as u32).div_ceil(256);
        for (l, layer) in self.layers.iter().enumerate() {
            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.norm.ptr(), layer.attn_norm, w as i32, self.eps);
            launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                layer.attn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.norm.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.conv.ptr(),
                w as i32, self.group as i32, 2i32, 0i32, 0i32);
            if use_wmma {
                let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
                let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
                let n_w = (m * w) as i32;
                launch_s!(engine.hip, f_to16, ((((n_w as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                    self.conv.ptr(), xf, n_w);
                engine.launch_wmma_q4k(layer.attn_q, xf, self.q.ptr(), w as i32, q_dim as i32, m_i32)?;
                engine.launch_wmma_q4k(layer.attn_k, xf, self.k.ptr(), w as i32, kv_dim as i32, m_i32)?;
                engine.launch_wmma_q4k(layer.attn_v, xf, self.v.ptr(), w as i32, kv_dim as i32, m_i32)?;
            } else if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                if engine.repack_q4k {
                    engine.launch_i8_qkv_draft(
                        layer.attn_q, layer.attn_k, layer.attn_v,
                        self.packed.ptr(), self.q.ptr(), self.k.ptr(), self.v.ptr(),
                        w as i32, q_dim as i32, kv_dim as i32, m_i32)?;
                } else {
                    engine.launch_i8_q4k_target(layer.attn_q, self.packed.ptr(), self.q.ptr(), w as i32, q_dim as i32, m_i32)?;
                    engine.launch_i8_q4k_target(layer.attn_k, self.packed.ptr(), self.k.ptr(), w as i32, kv_dim as i32, m_i32)?;
                    engine.launch_i8_q4k_target(layer.attn_v, self.packed.ptr(), self.v.ptr(), w as i32, kv_dim as i32, m_i32)?;
                }
            } else {
                launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                launch_s!(engine.hip, f_gemm, (((q_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_q, self.packed.ptr(), self.q.ptr(), w as i32, q_dim as i32, m_i32);
                launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_k, self.packed.ptr(), self.k.ptr(), w as i32, kv_dim as i32, m_i32);
                launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_v, self.packed.ptr(), self.v.ptr(), w as i32, kv_dim as i32, m_i32);
            }
            launch_s!(engine.hip, f_rms, ((m * self.heads) as u32, 1, 1), 256, 0;
                self.q.ptr(), self.q.ptr(), layer.attn_q_norm, self.head_dim as i32, self.eps);
            launch_s!(engine.hip, f_rope, ((m * self.heads) as u32, 1, 1), 64, 0;
                self.q.ptr(), self.heads as i32, self.head_dim as i32, pos as i32, self.rope_base);
            launch_s!(engine.hip, f_rms, ((m * self.kv) as u32, 1, 1), 256, 0;
                self.k.ptr(), self.k.ptr(), layer.attn_k_norm, self.head_dim as i32, self.eps);
            launch_s!(engine.hip, f_rope, ((m * self.kv) as u32, 1, 1), 64, 0;
                self.k.ptr(), self.kv as i32, self.head_dim as i32, pos as i32, self.rope_base);
            let [hk, hv] = self.rings(l);
            launch_s!(engine.hip, f_attn, (self.heads as u32, m_u32, 1), 128, 0;
                self.q.ptr(), hk, hv, self.k.ptr(), self.v.ptr(), self.ctx.ptr(),
                self.heads as i32, self.kv as i32, self.head_dim as i32, pos as i32, m_i32, self.window as i32);
            if use_wmma {
                let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
                let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
                let n_q = (m * q_dim) as i32;
                launch_s!(engine.hip, f_to16, ((((n_q as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                    self.ctx.ptr(), xf, n_q);
                engine.launch_wmma_q4k(layer.attn_out, xf, self.tmp.ptr(), q_dim as i32, w as i32, m_i32)?;
            } else if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((q_dim as u32) / 256, m_u32, 1), 256, 0;
                    self.ctx.ptr(), self.packed.ptr(), m_i32, q_dim as i32);
                engine.launch_i8_q4k_target(layer.attn_out, self.packed.ptr(), self.tmp.ptr(), q_dim as i32, w as i32, m_i32)?;
            } else {
                launch_s!(engine.hip, f_pack, ((q_dim as u32) / 256, m_u32, 1), 256, 0;
                    self.ctx.ptr(), self.packed.ptr(), m_i32, q_dim as i32);
                launch_s!(engine.hip, f_gemm, (((w as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_out, self.packed.ptr(), self.tmp.ptr(), q_dim as i32, w as i32, m_i32);
            }
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.tmp.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.x.ptr(),
                w as i32, self.group as i32, 2i32, 1i32, 1i32);

            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.norm.ptr(), layer.ffn_norm, w as i32, self.eps);
            launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                layer.ffn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.norm.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.conv.ptr(),
                w as i32, self.group as i32, 2i32, 0i32, 0i32);
            if use_wmma {
                let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
                let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
                let f_sw16 = engine.funcs["mg_swiglu_f16_batch"];
                let n_w = (m * w) as i32;
                launch_s!(engine.hip, f_to16, ((((n_w as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                    self.conv.ptr(), xf, n_w);
                engine.launch_wmma_q4k(layer.ffn_gate, xf, self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                engine.launch_wmma_q4k(layer.ffn_up, xf, engine.scratch.ffn_up.ptr(), w as i32, self.ff as i32, m_i32)?;
                let n_ff = (m * self.ff) as i32;
                launch_s!(engine.hip, f_sw16, (((n_ff as u32) + 255) / 256, 1, 1), 256, 0;
                    self.ffn_act.ptr(), engine.scratch.ffn_up.ptr(), xf, n_ff);
                engine.launch_wmma_q4k(layer.ffn_down, xf, self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
            } else if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                if engine.phase26e_i8_m16 && engine.repack_q4k && self.ff % 32 == 0 {
                    let f_ffn_pack = engine.funcs[if engine.phase26e_ffn_v4 {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp"
                    } else {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp"
                    }];
                    launch_s!(engine.hip, f_ffn_pack, ((self.ff as u32) / 32, 1, 1), 256, 0;
                        layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.ffn_act.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                } else {
                    engine.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                    launch_s!(engine.hip, f_pack_i8, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                        self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                }
            } else {
                launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                launch_s!(engine.hip, f_ffn, (((self.ff as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32);
                launch_s!(engine.hip, f_pack, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                    self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                launch_s!(engine.hip, f_gemm, (((w as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32);
            }
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.tmp.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.x.ptr(),
                w as i32, self.group as i32, 2i32, 1i32, 1i32);
        }

        launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
            self.x.ptr(), self.x.ptr(), self.output_norm, w as i32, self.eps);
        if use_wmma {
            let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
            let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
            let n_w = (m * w) as i32;
            launch_s!(engine.hip, f_to16, ((((n_w as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                self.x.ptr(), xf, n_w);
            engine.launch_wmma_q4k(engine.output, xf, self.scores.ptr(), w as i32, self.vocab as i32, m_i32)?;
        } else if engine.i8_wmma {
            launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                self.x.ptr(), self.packed.ptr(), m_i32, w as i32);
            engine.launch_i8_q4k_target(engine.output, self.packed.ptr(), self.scores.ptr(), w as i32, self.vocab as i32, m_i32)?;
        } else {
            launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                self.x.ptr(), self.packed.ptr(), m_i32, w as i32);
            launch_s!(engine.hip, f_gemm, (((self.vocab as u32) + 3) / 4, 1, 1), 128, 0;
                engine.output, self.packed.ptr(), self.scores.ptr(), w as i32, self.vocab as i32, m_i32);
        }
        launch_s!(engine.hip, f_bf16, (((self.rank as u32) + 3) / 4, 1, 1), 128, 0;
            self.sel_hidden, self.x.ptr(), self.gate.ptr(), w as i32, self.rank as i32, m_i32);

        let groups = self.vocab.div_ceil(256);
        launch_s!(engine.hip, f_sort, (groups as u32, m_u32, 1), 256, 2048;
            self.scores.ptr(), self.tiles.ptr(), self.vocab as i32, self.top_k as i32, groups as i32);
        launch_s!(engine.hip, f_merge, (m_u32, 1, 1), 256, (4 * groups) as u32;
            self.scores.ptr(), self.tiles.ptr(), self.best.ptr(), self.vocab as i32, self.top_k as i32, groups as i32);
        launch_s!(engine.hip, f_lat, (((self.top_k * self.top_k) as u32).div_ceil(128), (m - 1) as u32, 1), 128, 0;
            self.scores.ptr(), self.best.ptr(), self.gate.ptr(), self.sel_prev, self.sel_next,
            self.lattice.ptr(), self.vocab as i32, self.rank as i32, self.top_k as i32, anchor as i32);
        launch_s!(engine.hip, f_walk, (1, 1, 1), 1, 0;
            self.best.ptr(), self.lattice.ptr(), self.out_ids.ptr(), self.top_k as i32, m_i32);

        // Zero-sync GPU handoff: copy [anchor, out_ids[0..verify_m-2]] into engine.scratch.tokens_dev!
        let f_prep = engine.funcs["mg_prepare_verify_tokens"];
        launch_s!(engine.hip, f_prep, (1, 1, 1), 32, 0;
            anchor as i32, self.out_ids.ptr(), engine.scratch.tokens_dev.ptr(), verify_m as i32);
        Ok(())
    }

    pub(crate) fn read_draft_ids(&self, engine: &MuseEngine, count: usize) -> Result<Vec<u32>> {
        let mut raw = vec![0u8; count * 4];
        engine.hip.copy_d2h_sync(&mut raw, self.out_ids.ptr())?;
        let out: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if out.iter().any(|&id| id as usize >= self.vocab) {
            return Err("DFlash2 proposed out-of-range token ID".into());
        }
        Ok(out)
    }

    pub(crate) fn propose(&self, engine: &MuseEngine, pos: usize, anchor: u32) -> Result<Vec<u32>> {
        let m = self.block;
        let m_i32 = m as i32;
        let m_u32 = m as u32;
        let w = self.width;
        let q_dim = self.heads * self.head_dim;
        let kv_dim = self.kv * self.head_dim;
        let nc = 4 * (w / self.group);

        let mut ids = vec![self.mask; m];
        ids[0] = anchor;
        let id_bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        engine.hip.copy_h2d_sync(self.tokens_dev.ptr(), &id_bytes)?;

        let f_embed = engine.funcs["mg_embed_q4k_raw_batch"];
        let f_pack = engine.funcs["mg_pack_q8_batch"];
        let f_pack_i8 = if engine.repack_q4k { engine.funcs["mg_pack_q8_batch_t16"] } else { f_pack };
        let f_gemm = engine.funcs["mg_q4k_gemm_bm16"];
        let f_ffn = engine.funcs["mg_ffn_gu_swiglu_q4k_bm16"];
        let f_bf16 = engine.funcs["mg_bf16_gemm_bm16"];
        let f_lat = engine.funcs["mg_dflash_lattice_bf16"];
        let f_rms = self.dflash_ops["draft_rms_copy"];
        let f_rope = self.dflash_ops["draft_rope"];
        let f_conv = self.dflash_ops["draft_conv_residual"];
        let f_attn = engine.funcs["mg_draft_attention_fast"];
        let f_sort = self.dflash_ops["draft_tile_sort"];
        let f_merge = self.dflash_ops["draft_merge_parallel"];
        let f_walk = self.dflash_ops["draft_walk"];

        launch_s!(engine.hip, f_embed, (m_u32, 1, 1), 256, 0;
            engine.tok_embd, self.x.ptr(), self.tokens_dev.ptr(), m_i32, w as i32);

        let use_wmma = false;
        let conv_grid_x = (w as u32).div_ceil(256);
        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block
            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.norm.ptr(), layer.attn_norm, w as i32, self.eps);
            launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                layer.attn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.norm.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.conv.ptr(),
                w as i32, self.group as i32, 2i32, 0i32, 0i32);
            if use_wmma {
                let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
                let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
                let n_w = (m * w) as i32;
                launch_s!(engine.hip, f_to16, ((((n_w as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                    self.conv.ptr(), xf, n_w);
                engine.launch_wmma_q4k(layer.attn_q, xf, self.q.ptr(), w as i32, q_dim as i32, m_i32)?;
                engine.launch_wmma_q4k(layer.attn_k, xf, self.k.ptr(), w as i32, kv_dim as i32, m_i32)?;
                engine.launch_wmma_q4k(layer.attn_v, xf, self.v.ptr(), w as i32, kv_dim as i32, m_i32)?;
            } else if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                if engine.repack_q4k {
                    engine.launch_i8_qkv_draft(
                        layer.attn_q, layer.attn_k, layer.attn_v,
                        self.packed.ptr(), self.q.ptr(), self.k.ptr(), self.v.ptr(),
                        w as i32, q_dim as i32, kv_dim as i32, m_i32)?;
                } else {
                    engine.launch_i8_q4k_target(layer.attn_q, self.packed.ptr(), self.q.ptr(), w as i32, q_dim as i32, m_i32)?;
                    engine.launch_i8_q4k_target(layer.attn_k, self.packed.ptr(), self.k.ptr(), w as i32, kv_dim as i32, m_i32)?;
                    engine.launch_i8_q4k_target(layer.attn_v, self.packed.ptr(), self.v.ptr(), w as i32, kv_dim as i32, m_i32)?;
                }
            } else {
                launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                launch_s!(engine.hip, f_gemm, (((q_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_q, self.packed.ptr(), self.q.ptr(), w as i32, q_dim as i32, m_i32);
                launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_k, self.packed.ptr(), self.k.ptr(), w as i32, kv_dim as i32, m_i32);
                launch_s!(engine.hip, f_gemm, (((kv_dim as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_v, self.packed.ptr(), self.v.ptr(), w as i32, kv_dim as i32, m_i32);
            }
            launch_s!(engine.hip, f_rms, ((m * self.heads) as u32, 1, 1), 256, 0;
                self.q.ptr(), self.q.ptr(), layer.attn_q_norm, self.head_dim as i32, self.eps);
            launch_s!(engine.hip, f_rope, ((m * self.heads) as u32, 1, 1), 64, 0;
                self.q.ptr(), self.heads as i32, self.head_dim as i32, pos as i32, self.rope_base);
            launch_s!(engine.hip, f_rms, ((m * self.kv) as u32, 1, 1), 256, 0;
                self.k.ptr(), self.k.ptr(), layer.attn_k_norm, self.head_dim as i32, self.eps);
            launch_s!(engine.hip, f_rope, ((m * self.kv) as u32, 1, 1), 64, 0;
                self.k.ptr(), self.kv as i32, self.head_dim as i32, pos as i32, self.rope_base);
            let [hk, hv] = self.rings(l);
            launch_s!(engine.hip, f_attn, (self.heads as u32, m_u32, 1), 128, 0;
                self.q.ptr(), hk, hv, self.k.ptr(), self.v.ptr(), self.ctx.ptr(),
                self.heads as i32, self.kv as i32, self.head_dim as i32, pos as i32, m_i32, self.window as i32);
            if use_wmma {
                let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
                let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
                let n_q = (m * q_dim) as i32;
                launch_s!(engine.hip, f_to16, ((((n_q as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                    self.ctx.ptr(), xf, n_q);
                engine.launch_wmma_q4k(layer.attn_out, xf, self.tmp.ptr(), q_dim as i32, w as i32, m_i32)?;
            } else if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((q_dim as u32) / 256, m_u32, 1), 256, 0;
                    self.ctx.ptr(), self.packed.ptr(), m_i32, q_dim as i32);
                engine.launch_i8_q4k_target(layer.attn_out, self.packed.ptr(), self.tmp.ptr(), q_dim as i32, w as i32, m_i32)?;
            } else {
                launch_s!(engine.hip, f_pack, ((q_dim as u32) / 256, m_u32, 1), 256, 0;
                    self.ctx.ptr(), self.packed.ptr(), m_i32, q_dim as i32);
                launch_s!(engine.hip, f_gemm, (((w as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.attn_out, self.packed.ptr(), self.tmp.ptr(), q_dim as i32, w as i32, m_i32);
            }
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.tmp.ptr(), self.coeff.ptr(), layer.attn_conv_base, self.x.ptr(),
                w as i32, self.group as i32, 2i32, 1i32, 1i32);

            // FFN block
            launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
                self.x.ptr(), self.norm.ptr(), layer.ffn_norm, w as i32, self.eps);
            launch_s!(engine.hip, f_bf16, (((nc as u32) + 3) / 4, 1, 1), 128, 0;
                layer.ffn_conv_proj, self.norm.ptr(), self.coeff.ptr(), w as i32, nc as i32, m_i32);
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.norm.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.conv.ptr(),
                w as i32, self.group as i32, 2i32, 0i32, 0i32);
            if use_wmma {
                let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
                let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
                let f_sw16 = engine.funcs["mg_swiglu_f16_batch"];
                let n_w = (m * w) as i32;
                launch_s!(engine.hip, f_to16, ((((n_w as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                    self.conv.ptr(), xf, n_w);
                engine.launch_wmma_q4k(layer.ffn_gate, xf, self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                engine.launch_wmma_q4k(layer.ffn_up, xf, engine.scratch.ffn_up.ptr(), w as i32, self.ff as i32, m_i32)?;
                let n_ff = (m * self.ff) as i32;
                launch_s!(engine.hip, f_sw16, (((n_ff as u32) + 255) / 256, 1, 1), 256, 0;
                    self.ffn_act.ptr(), engine.scratch.ffn_up.ptr(), xf, n_ff);
                engine.launch_wmma_q4k(layer.ffn_down, xf, self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
            } else if engine.i8_wmma {
                launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                if engine.phase26e_i8_m16 && engine.repack_q4k && self.ff % 32 == 0 {
                    let f_ffn_pack = engine.funcs[if engine.phase26e_ffn_v4 {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp"
                    } else {
                        "mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp"
                    }];
                    launch_s!(engine.hip, f_ffn_pack, ((self.ff as u32) / 32, 1, 1), 256, 0;
                        layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.ffn_act.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                } else {
                    engine.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                    launch_s!(engine.hip, f_pack_i8, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                        self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                    engine.launch_i8_q4k_target(layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
                }
            } else {
                launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                    self.conv.ptr(), self.packed.ptr(), m_i32, w as i32);
                launch_s!(engine.hip, f_ffn, (((self.ff as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32);
                launch_s!(engine.hip, f_pack, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                    self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                launch_s!(engine.hip, f_gemm, (((w as u32) + 3) / 4, 1, 1), 128, 0;
                    layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32);
            }
            launch_s!(engine.hip, f_conv, (conv_grid_x, m_u32, 1), 256, 0;
                self.tmp.ptr(), self.coeff.ptr(), layer.ffn_conv_base, self.x.ptr(),
                w as i32, self.group as i32, 2i32, 1i32, 1i32);
        }

        // Output norm + shared LM head + DFlash2 selector lattice
        launch_s!(engine.hip, f_rms, (m_u32, 1, 1), 256, 0;
            self.x.ptr(), self.x.ptr(), self.output_norm, w as i32, self.eps);
        if use_wmma {
            let xf = engine.scratch.x_f16.as_ref().unwrap().ptr();
            let f_to16 = engine.funcs["mg_f32_to_f16_batch"];
            let n_w = (m * w) as i32;
            launch_s!(engine.hip, f_to16, ((((n_w as u32) / 8) + 255) / 256, 1, 1), 256, 0;
                self.x.ptr(), xf, n_w);
            engine.launch_wmma_q4k(engine.output, xf, self.scores.ptr(), w as i32, self.vocab as i32, m_i32)?;
        } else if engine.i8_wmma {
            launch_s!(engine.hip, f_pack_i8, ((w as u32) / 256, m_u32, 1), 256, 0;
                self.x.ptr(), self.packed.ptr(), m_i32, w as i32);
            engine.launch_i8_q4k_target(engine.output, self.packed.ptr(), self.scores.ptr(), w as i32, self.vocab as i32, m_i32)?;
        } else {
            launch_s!(engine.hip, f_pack, ((w as u32) / 256, m_u32, 1), 256, 0;
                self.x.ptr(), self.packed.ptr(), m_i32, w as i32);
            launch_s!(engine.hip, f_gemm, (((self.vocab as u32) + 3) / 4, 1, 1), 128, 0;
                engine.output, self.packed.ptr(), self.scores.ptr(), w as i32, self.vocab as i32, m_i32);
        }
        launch_s!(engine.hip, f_bf16, (((self.rank as u32) + 3) / 4, 1, 1), 128, 0;
            self.sel_hidden, self.x.ptr(), self.gate.ptr(), w as i32, self.rank as i32, m_i32);

        let groups = self.vocab.div_ceil(256);
        launch_s!(engine.hip, f_sort, (groups as u32, m_u32, 1), 256, 2048;
            self.scores.ptr(), self.tiles.ptr(), self.vocab as i32, self.top_k as i32, groups as i32);
        launch_s!(engine.hip, f_merge, (m_u32, 1, 1), 256, (4 * groups) as u32;
            self.scores.ptr(), self.tiles.ptr(), self.best.ptr(), self.vocab as i32, self.top_k as i32, groups as i32);
        launch_s!(engine.hip, f_lat, (((self.top_k * self.top_k) as u32).div_ceil(128), (m - 1) as u32, 1), 128, 0;
            self.scores.ptr(), self.best.ptr(), self.gate.ptr(), self.sel_prev, self.sel_next,
            self.lattice.ptr(), self.vocab as i32, self.rank as i32, self.top_k as i32, anchor as i32);
        launch_s!(engine.hip, f_walk, (1, 1, 1), 1, 0;
            self.best.ptr(), self.lattice.ptr(), self.out_ids.ptr(), self.top_k as i32, m_i32);

        let mut raw = vec![0u8; (m - 1) * 4];
        engine.hip.copy_d2h_sync(&mut raw, self.out_ids.ptr())?;
        let out: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if out.iter().any(|&id| id as usize >= self.vocab) {
            return Err("DFlash2 proposed out-of-range token ID".into());
        }
        Ok(out)
    }

    /// Phase 1-G3b: Run DFlash2 draft forward + lattice and build a 16-node branched `DraftTree`
    /// packed into the exact same `M <= 16` verification batch (100% bit-exact!).
    /// - Nodes 0..=8 (depth 0..=8): Primary Viterbi #1 spine.
    /// - Nodes 9..=11 (depth 1..=3): 2nd-best candidate at depth 1 + its best 2-token continuation.
    /// - Nodes 12..=13 (depth 1..=2): 3rd-best candidate at depth 1 + its best 1-token continuation.
    /// - Nodes 14..=15 (depth 2..=3): 2nd-best candidate at depth 2 after spine[1] + its best 1-token continuation.
    pub(crate) fn propose_tree(
        &self,
        engine: &MuseEngine,
        pos: usize,
        anchor: u32,
        remaining: usize,
    ) -> Result<DraftTree> {
        let spine = self.propose(engine, pos, anchor)?;
        let m = self.block;
        let k = self.top_k;
        if m < 16 || k < 3 || remaining < 4 {
            return Ok(DraftTree::linear(anchor, &spine, remaining));
        }

        let mut best_raw = vec![0u8; m * k * 4];
        engine.hip.copy_d2h_sync(&mut best_raw, self.best.ptr())?;
        let best: Vec<u32> = best_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();

        let mut lat_raw = vec![0u8; (m - 1) * k * k * 4];
        engine.hip.copy_d2h_sync(&mut lat_raw, self.lattice.ptr())?;
        let lat: Vec<f32> = lat_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let lat_at = |t: usize, prev_j: usize, cur_j: usize| -> f32 {
            lat[(t - 1) * k * k + prev_j * k + cur_j]
        };
        let best_next = |t: usize, prev_j: usize| -> usize {
            let mut bj = 0usize;
            let mut bs = f32::NEG_INFINITY;
            for j in 0..k {
                let s = lat_at(t, prev_j, j);
                if s > bs {
                    bs = s;
                    bj = j;
                }
            }
            bj
        };

        let mut tree = DraftTree::with_root(anchor);
        let spine_depth = 8usize.min(remaining.saturating_sub(1)).min(spine.len());
        let mut prev_node = 0i8;
        for d in 0..spine_depth {
            prev_node = tree.push(spine[d], prev_node);
        }

        let spine0_id = spine[0];
        let spine0_j = (0..k).find(|&j| best[k + j] == spine0_id).unwrap_or(0);

        let mut d1_cands: Vec<(usize, f32)> = (0..k).map(|j| (j, lat_at(1, 0, j))).collect();
        d1_cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut alt1_a: Option<usize> = None;
        for &(j, _) in &d1_cands {
            let id = best[k + j];
            if id != spine0_id && (id as usize) < self.vocab {
                alt1_a = Some(j);
                break;
            }
        }
        if let Some(j1a) = alt1_a {
            if tree.tokens.len() < DRAFT_BLOCK_MAX && remaining > 1 {
                let n1 = tree.push(best[k + j1a], 0);
                if tree.tokens.len() < DRAFT_BLOCK_MAX && remaining > 2 {
                    let j2a = best_next(2, j1a);
                    let id2 = best[2 * k + j2a];
                    if (id2 as usize) < self.vocab {
                        let n2 = tree.push(id2, n1);
                        if tree.tokens.len() < DRAFT_BLOCK_MAX && remaining > 3 {
                            let j3a = best_next(3, j2a);
                            let id3 = best[3 * k + j3a];
                            if (id3 as usize) < self.vocab {
                                tree.push(id3, n2);
                            }
                        }
                    }
                }
            }
        }

        let alt1_a_id = alt1_a.map(|j| best[k + j]);
        let mut alt1_b: Option<usize> = None;
        for &(j, _) in &d1_cands {
            let id = best[k + j];
            if id != spine0_id && Some(id) != alt1_a_id && (id as usize) < self.vocab {
                alt1_b = Some(j);
                break;
            }
        }
        if let Some(j1b) = alt1_b {
            if tree.tokens.len() < DRAFT_BLOCK_MAX && remaining > 1 {
                let n1 = tree.push(best[k + j1b], 0);
                if tree.tokens.len() < DRAFT_BLOCK_MAX && remaining > 2 {
                    let j2b = best_next(2, j1b);
                    let id2 = best[2 * k + j2b];
                    if (id2 as usize) < self.vocab {
                        tree.push(id2, n1);
                    }
                }
            }
        }

        if spine_depth >= 2 && tree.tokens.len() < DRAFT_BLOCK_MAX && remaining > 2 {
            let spine1_id = spine[1];
            let mut d2_cands: Vec<(usize, f32)> = (0..k).map(|j| (j, lat_at(2, spine0_j, j))).collect();
            d2_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(j2c, _) in &d2_cands {
                let id2 = best[2 * k + j2c];
                if id2 != spine1_id && (id2 as usize) < self.vocab {
                    let n2 = tree.push(id2, 1);
                    if tree.tokens.len() < DRAFT_BLOCK_MAX && remaining > 3 {
                        let j3c = best_next(3, j2c);
                        let id3 = best[3 * k + j3c];
                        if (id3 as usize) < self.vocab {
                            tree.push(id3, n2);
                        }
                    }
                    break;
                }
            }
        }

        Ok(tree)
    }
}

/// Phase 1-G3b: Branched speculative candidate tree (<= 16 nodes, topological order: parent[i] < i).
#[derive(Debug, Clone)]
pub(crate) struct DraftTree {
    pub tokens: Vec<u32>,
    pub parent: Vec<i8>,
    pub depth: Vec<i32>,
    pub mask: Vec<u32>,
    pub is_linear: bool,
}

impl DraftTree {
    pub(crate) fn with_root(anchor: u32) -> Self {
        Self {
            tokens: vec![anchor],
            parent: vec![-1],
            depth: vec![0],
            mask: vec![1u32],
            is_linear: true,
        }
    }

    pub(crate) fn linear(anchor: u32, proposals: &[u32], remaining: usize) -> Self {
        let mut tree = Self::with_root(anchor);
        let max_p = remaining.saturating_sub(1).min(DRAFT_BLOCK_MAX - 1).min(proposals.len());
        let mut p = 0i8;
        for &tok in &proposals[..max_p] {
            p = tree.push(tok, p);
        }
        tree
    }

    pub(crate) fn push(&mut self, token: u32, parent: i8) -> i8 {
        let idx = self.tokens.len();
        debug_assert!(idx < DRAFT_BLOCK_MAX && parent >= 0 && (parent as usize) < idx);
        let p = parent as usize;
        if p + 1 != idx {
            self.is_linear = false;
        }
        let d = self.depth[p] + 1;
        let m = self.mask[p] | (1u32 << idx);
        self.tokens.push(token);
        self.parent.push(parent);
        self.depth.push(d);
        self.mask.push(m);
        idx as i8
    }

    pub(crate) fn commit(
        &self,
        verified: &[u32],
        end_tokens: &[u32],
        remaining: usize,
    ) -> (Vec<u32>, Vec<usize>) {
        let m = self.tokens.len();
        let mut committed = Vec::with_capacity(m);
        let mut path_nodes = Vec::with_capacity(m);
        let mut cur_node = 0usize;
        path_nodes.push(0);
        loop {
            let pred = verified[cur_node];
            committed.push(pred);
            if end_tokens.contains(&pred) || committed.len() >= remaining {
                break;
            }
            if let Some(next_node) = (cur_node + 1..m)
                .find(|&c| self.parent[c] == cur_node as i8 && self.tokens[c] == pred)
            {
                path_nodes.push(next_node);
                cur_node = next_node;
            } else {
                break;
            }
        }
        (committed, path_nodes)
    }
}

/// Phase 1-G3a / Phase 23.5-B: Zero-GPU-cost N-gram suffix lookup against prompt + generated history.
/// Prefers longest matching suffix (`6 -> 5`-gram only, avoiding noisy 4/3-gram false triggers)
/// and returns fixed graph-friendly lengths (`15` for `m=16` or `7` for `m=8`) so `verify_graphs`
/// never captures arbitrary intermediate widths.
pub(crate) fn prompt_lookup_propose(
    history: &[u32],
    anchor: u32,
    max_proposals: usize,
) -> Option<Vec<u32>> {
    if max_proposals < 7 || history.len() < 12 {
        return None;
    }
    let ngrams: &[usize] = &[6, 5];
    let search_start = history.len().saturating_sub(16_384);
    for &n in ngrams {
        let prefix_len = n - 1;
        if history.len() < prefix_len + 8 {
            continue;
        }
        let pat_prefix = &history[history.len() - prefix_len..];
        let max_i = history.len() - n - 7;
        if max_i < search_start {
            continue;
        }
        for i in (search_start..=max_i).rev() {
            if history[i + prefix_len] == anchor && &history[i..i + prefix_len] == pat_prefix {
                let start = i + n;
                let avail = history.len() - start;
                let want = if max_proposals >= 15 && avail >= 15 {
                    15
                } else if avail >= 7 {
                    7
                } else {
                    continue;
                };
                return Some(history[start..start + want].to_vec());
            }
        }
    }
    None
}

/// Phase 26-E: Strict `>= 8`-gram verbatim lookup (10 -> 8-gram) with zero boilerplate false hits.
/// Returns fixed graph-friendly lengths (`15` for `m=16` or `7` for `m=8`).
pub(crate) fn prompt_lookup_propose_strict(
    history: &[u32],
    anchor: u32,
    max_proposals: usize,
) -> Option<Vec<u32>> {
    if max_proposals < 7 || history.len() < 16 {
        return None;
    }
    let ngrams: &[usize] = &[10, 8];
    let search_start = history.len().saturating_sub(16_384);
    for &n in ngrams {
        let prefix_len = n - 1;
        if history.len() < prefix_len + 8 {
            continue;
        }
        let pat_prefix = &history[history.len() - prefix_len..];
        let max_i = history.len() - n - 7;
        if max_i < search_start {
            continue;
        }
        for i in (search_start..=max_i).rev() {
            if history[i + prefix_len] == anchor && &history[i..i + prefix_len] == pat_prefix {
                let start = i + n;
                let avail = history.len() - start;
                let want = if max_proposals >= 15 && avail >= 15 {
                    15
                } else if avail >= 7 {
                    7
                } else {
                    continue;
                };
                return Some(history[start..start + want].to_vec());
            }
        }
    }
    None
}

/// Phase 26-E: Commit tokens from an in-graph adaptive 2-branch split verify round (`cur_split` in `{0, 12}`).
/// Returns `(committed_tokens, path_nodes, branch_b_won)`.
/// - When `cur_split == 0`: standard linear commit (`path_nodes = 0..used`, `branch_b_won = false`).
/// - When `cur_split == 12`: slots `1..=11` = Branch A (`proposals[0..11]`),
///   slots `12..=15` = Branch B (`proposals[11..15]`, forking from root `0`).
///   If Branch B matches at depth 1 (`verified[0] == proposals[11]`), commits up to 5 tokens
///   along `[0, 12, ...]` and returns `branch_b_won = true` so the caller compacts KV & features.
pub(crate) fn commit_split_tree(
    proposals: &[u32],
    verified: &[u32],
    cur_split: usize,
    end_tokens: &[u32],
    remaining: usize,
) -> (Vec<u32>, Vec<usize>, bool) {
    let m = verified.len();
    debug_assert!(m >= 1 && remaining >= 1);
    if cur_split == 0 || cur_split >= m || proposals.len() + 1 < m {
        let mut committed = Vec::with_capacity(m);
        let mut path_nodes = Vec::with_capacity(m);
        for (i, &id) in verified.iter().enumerate() {
            committed.push(id);
            path_nodes.push(i);
            if end_tokens.contains(&id)
                || committed.len() >= remaining
                || i + 1 >= m
                || proposals.get(i) != Some(&id)
            {
                break;
            }
        }
        return (committed, path_nodes, false);
    }

    let mut committed = Vec::with_capacity(cur_split);
    let mut path_nodes = Vec::with_capacity(cur_split);
    let tok0 = verified[0];
    committed.push(tok0);
    path_nodes.push(0);
    if end_tokens.contains(&tok0) || committed.len() >= remaining {
        return (committed, path_nodes, false);
    }
    if tok0 == proposals[0] {
        // Branch A won at depth 1: nodes 1 .. cur_split-1
        for node in 1..cur_split {
            let pred = verified[node];
            committed.push(pred);
            path_nodes.push(node);
            if end_tokens.contains(&pred)
                || committed.len() >= remaining
                || node + 1 >= cur_split
                || pred != proposals[node]
            {
                break;
            }
        }
        (committed, path_nodes, false)
    } else if tok0 == proposals[cur_split - 1] {
        // Branch B won at depth 1: nodes cur_split .. m-1
        for node in cur_split..m {
            let pred = verified[node];
            committed.push(pred);
            path_nodes.push(node);
            if end_tokens.contains(&pred)
                || committed.len() >= remaining
                || node + 1 >= m
                || pred != proposals[node]
            {
                break;
            }
        }
        (committed, path_nodes, true)
    } else {
        (committed, path_nodes, false)
    }
}

/// Phase 29-A: Exact greedy commit over an arbitrary DDTree (`M <= 32`, `parents[0] == -1`,
/// `0 <= parents[c] < c` for `c >= 1`).
/// Returns `(committed_tokens, path_nodes, needs_compact)` where `needs_compact` is true iff
/// `path_nodes` is non-contiguous (i.e. a non-spine branch won and KV/features must be compacted).
pub(crate) fn commit_ddtree(
    tokens: &[u32],
    parents: &[i32],
    verified: &[u32],
    end_tokens: &[u32],
    remaining: usize,
) -> (Vec<u32>, Vec<usize>, bool) {
    let m = verified.len().min(tokens.len()).min(parents.len());
    debug_assert!(m >= 1 && remaining >= 1);
    let mut committed = Vec::with_capacity(DRAFT_BLOCK_MAX.min(remaining));
    let mut path_nodes = Vec::with_capacity(DRAFT_BLOCK_MAX.min(remaining));
    let mut cur_node = 0usize;
    path_nodes.push(0);
    loop {
        let pred = verified[cur_node];
        committed.push(pred);
        if end_tokens.contains(&pred) || committed.len() >= remaining {
            break;
        }
        if let Some(next_node) = (cur_node + 1..m)
            .find(|&c| parents[c] == cur_node as i32 && tokens[c] == pred)
        {
            path_nodes.push(next_node);
            cur_node = next_node;
        } else {
            break;
        }
    }
    let needs_compact = !path_nodes.iter().enumerate().all(|(i, &n)| i == n);
    (committed, path_nodes, needs_compact)
}

/// Number of verified tokens committed from a speculative verify round.
/// Always consumes at least the anchor's prediction (`>= 1`), stopping at the first mismatch or EOG.
#[allow(dead_code)]
pub(crate) fn committed_count(inputs: &[u32], verified: &[u32], end_tokens: &[u32]) -> usize {
    for (i, &id) in verified.iter().enumerate() {
        if end_tokens.contains(&id) || inputs.get(i + 1) != Some(&id) {
            return i + 1;
        }
    }
    verified.len()
}

/// Lightweight online cost-aware fallback tracker for Muse Glimmer DFlash2.
/// Calibrated to Phase 27 M=1 decode baselines (Standard Pure-FP32 v2 and Fast FA16 WMMA).
/// - Short context (`pos < 4096`): 12-round warmup, `1.25x` trigger, `16 -> 32 -> 64` cooldown
///   to avoid false cooldowns on transient mixed-acceptance prose/Japanese stretches.
/// - Long context (`pos >= 4096`): skips 1 post-prefill grace round unconditionally (eliminating
///   cold-graph vs warm-graph order dependence), 8-round initial warmup (4-round re-probe),
///   `1.12x` trigger, `48 -> 96 -> 192` cooldown so low-acceptance 16K/32K decoding recovers
///   promptly without false-triggering on bursty 32K DFlash2 runs.
pub(crate) struct MuseFallback {
    enabled: bool,
    warmup_rounds: usize,
    rounds: usize,
    skipped_post_prefill: bool,
    baseline_ms_per_tok: f64,
    pos_slope_ms_per_tok: f64,
    sum_round_ms: f64,
    sum_used: f64,
    ema_round_ms: f64,
    ema_used: f64,
    cooldown_left: usize,
    next_cooldown: usize,
    ever_fell_back: bool,
}

impl MuseFallback {
    #[cfg(test)]
    pub(crate) fn new(enabled: bool) -> Self {
        Self::new_for_mode(enabled, false)
    }

    pub(crate) fn new_for_mode(enabled: bool, fast_fa16: bool) -> Self {
        // Phase 27 M=1 measured ms/tok on RX 7900 XTX:
        // - Standard (Pure-FP32 v2): ~22.1 @ 200, 21.54 @ 4K, 21.95 @ 8K, 22.75 @ 16K, 24.29 @ 32K
        // - Fast (FA16 WMMA):        ~21.85 @ 200, 21.90 @ 4K, 21.94 @ 8K, 22.14 @ 16K, 22.49 @ 32K
        let (baseline_ms_per_tok, pos_slope_ms_per_tok) = if fast_fa16 {
            (21.8, 0.000022)
        } else {
            (22.0, 0.000075)
        };
        Self {
            enabled,
            warmup_rounds: 12,
            rounds: 0,
            skipped_post_prefill: false,
            baseline_ms_per_tok,
            pos_slope_ms_per_tok,
            sum_round_ms: 0.0,
            sum_used: 0.0,
            ema_round_ms: 0.0,
            ema_used: 3.0,
            cooldown_left: 0,
            next_cooldown: 16,
            ever_fell_back: false,
        }
    }

    pub(crate) fn prefer_tree(&self) -> bool {
        self.ema_used < 6.5
    }

    pub(crate) fn ema_used(&self) -> f64 {
        self.ema_used
    }

    /// Long-context (`pos >= 4096`) adaptive verify block width: shrinks from 16 -> 8 when
    /// rolling acceptance is low (`ema_used < 2.8`), halving GQA Attention load with 0 loss.
    pub(crate) fn verify_block(&self, pos: usize, max_block: usize, remaining: usize, adaptive: bool) -> usize {
        let cap = max_block.min(remaining);
        if adaptive && pos >= 4096 && self.rounds >= 3 && self.ema_used < 2.8 && cap > 8 {
            8
        } else {
            cap
        }
    }

    pub(crate) fn in_cooldown(&self) -> bool {
        self.enabled && self.cooldown_left > 0
    }

    pub(crate) fn ever_triggered(&self) -> bool {
        self.ever_fell_back
    }

    pub(crate) fn step_standalone(&mut self) {
        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            if self.cooldown_left == 0 {
                // Reset re-probe window to test if acceptance recovered.
                self.warmup_rounds = 8;
                self.rounds = 0;
                self.sum_round_ms = 0.0;
                self.sum_used = 0.0;
                self.ema_round_ms = 0.0;
                self.ema_used = 3.0;
            }
        }
    }

    pub(crate) fn observe(&mut self, used: usize, round_ms: f64, pos: usize) -> bool {
        if !self.enabled || used == 0 {
            return false;
        }
        let long_ctx = pos >= 4096;
        if long_ctx && !self.skipped_post_prefill {
            // Skip 1 post-prefill round unconditionally so cold-graph vs warm-graph order
            // never skews the long-context warmup window.
            self.skipped_post_prefill = true;
            return false;
        }
        let eff_warmup = if long_ctx {
            if self.ever_fell_back { 4 } else { 8 }
        } else {
            self.warmup_rounds
        };
        let trigger_ratio = if long_ctx { 1.12 } else { 1.25 };
        let base_cooldown = if long_ctx { 48usize } else { 16usize };
        let max_cooldown = if long_ctx { 192usize } else { 64usize };

        self.rounds += 1;
        if self.rounds <= eff_warmup {
            // Exact cumulative average during warmup avoids round-1 bias from early EMA initialization.
            self.sum_round_ms += round_ms;
            self.sum_used += used as f64;
            self.ema_round_ms = self.sum_round_ms / self.rounds as f64;
            self.ema_used = self.sum_used / self.rounds as f64;
        } else {
            // Matched 0.875/0.125 EMA on numerator (ms) and denominator (tokens) avoids
            // Jensen's inequality bias (E[ms/used] >> E[ms]/E[used]) and short-streak
            // false cooldowns during fast DFlash2 code/prose/Japanese generation.
            self.ema_round_ms = 0.875 * self.ema_round_ms + 0.125 * round_ms;
            self.ema_used = 0.875 * self.ema_used + 0.125 * (used as f64);
        }
        let eff_ms_per_tok = self.ema_round_ms / self.ema_used.max(1e-6);
        let pos_baseline = self.baseline_ms_per_tok + (pos as f64) * self.pos_slope_ms_per_tok;
        if self.rounds >= eff_warmup && eff_ms_per_tok > pos_baseline * trigger_ratio {
            let cd = if self.ever_fell_back {
                self.next_cooldown.max(base_cooldown)
            } else {
                base_cooldown
            };
            self.ever_fell_back = true;
            self.cooldown_left = cd;
            self.next_cooldown = (cd * 2).min(max_cooldown);
            return true;
        }
        if self.rounds >= eff_warmup && eff_ms_per_tok <= pos_baseline * 0.90 {
            self.next_cooldown = base_cooldown;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_count_stops_on_mismatch_or_eog() {
        let inputs = [10, 20, 30, 40];
        assert_eq!(committed_count(&inputs, &[20, 30, 40, 50], &[200001, 200008]), 4);
        assert_eq!(committed_count(&inputs, &[20, 99, 40, 50], &[200001, 200008]), 2);
        assert_eq!(committed_count(&inputs, &[20, 200008, 40, 50], &[200001, 200008]), 2);
        assert_eq!(committed_count(&inputs, &[99, 30, 40, 50], &[200001, 200008]), 1);
    }

    #[test]
    fn fallback_triggers_only_after_warmup_when_slower() {
        let mut fb = MuseFallback::new(true);
        for _ in 0..11 {
            assert!(!fb.observe(1, 40.0, 64));
        }
        assert!(fb.observe(1, 40.0, 64));
        assert!(fb.in_cooldown());
        for _ in 0..16 {
            fb.step_standalone();
        }
        assert!(!fb.in_cooldown());
        for _ in 0..8 {
            assert!(!fb.observe(6, 45.0, 96));
        }
        assert!(!fb.in_cooldown());
        let mut fast = MuseFallback::new(true);
        for _ in 0..16 {
            assert!(!fast.observe(6, 45.0, 64));
        }
    }

    #[test]
    fn fallback_avoids_jensens_false_trigger_on_mixed_acceptance() {
        // Real code_256 and ja_256 dip sequences at 36 ms/rd: true throughput exceeds M1 (45 tok/s),
        // whereas naive E[round_ms / used] or short EMA falsely triggered standalone cooldown.
        let mut fb_code = MuseFallback::new(true);
        for &u in &[6usize, 2, 4, 1, 1, 1, 3, 1, 2, 1, 1] {
            assert!(!fb_code.observe(u, 36.0, 256), "false fallback triggered on code sequence");
        }
        assert!(!fb_code.ever_triggered());

        let mut fb_ja = MuseFallback::new(true);
        for &u in &[6usize, 14, 2, 4, 1, 6, 8, 5, 1, 2, 1, 2, 1, 2, 3, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5] {
            assert!(!fb_ja.observe(u, 36.0, 256), "false fallback triggered on ja sequence");
        }
        assert!(!fb_ja.ever_triggered());
    }

    #[test]
    fn fallback_calibrates_long_context_standard_and_fast_modes() {
        // 32K Standard: M=1 is ~24.46 ms/tok; skips 1 post-prefill grace round, then DFlash2 at
        // ~31.2 ms/tok (62.4 ms / 2 tok, 1.28x > 1.12x) shrinks block at round 3 and triggers
        // 48-token cooldown at round 8.
        let mut std32 = MuseFallback::new_for_mode(true, false);
        assert!(!std32.observe(1, 95.0, 32_768)); // post-prefill grace round skipped
        for r in 1..=7 {
            assert!(!std32.observe(2, 62.4, 32_768 + r * 2));
            if r >= 3 {
                assert_eq!(std32.verify_block(32_768 + r * 2, 16, 100, true), 8);
            }
        }
        assert!(std32.observe(2, 62.4, 32_784));
        assert!(std32.in_cooldown());
        for _ in 0..47 {
            std32.step_standalone();
            assert!(std32.in_cooldown());
        }
        std32.step_standalone();
        assert!(!std32.in_cooldown());
        // Re-probe triggers after 4 slow rounds with doubled cooldown (96 tokens).
        for r in 0..3 {
            assert!(!std32.observe(2, 62.4, 32_830 + r * 2));
        }
        assert!(std32.observe(2, 62.4, 32_836));
        assert!(std32.in_cooldown());

        // 16K Standard: DFlash2 at 26.5 ms/tok (53.0 ms / 2 tok, 1.14x > 1.12x) must trigger.
        let mut std16 = MuseFallback::new_for_mode(true, false);
        assert!(!std16.observe(2, 53.0, 16_384)); // grace round
        for r in 1..=7 {
            assert!(!std16.observe(2, 53.0, 16_384 + r * 2));
        }
        assert!(std16.observe(2, 53.0, 16_400));

        // 32K Fast (FA16): DFlash2 at 26.0 ms/tok (52.0 ms / 2 tok, 1.15x > 1.12x) must trigger.
        let mut fast32 = MuseFallback::new_for_mode(true, true);
        assert!(!fast32.observe(2, 52.0, 32_768)); // grace round
        for r in 1..=7 {
            assert!(!fast32.observe(2, 52.0, 32_768 + r * 2));
        }
        assert!(fast32.observe(2, 52.0, 32_784));

        // 32K Standard bursty startup (cold/warm graph jitter) must NOT false-trigger.
        let mut std32_bursty = MuseFallback::new_for_mode(true, false);
        assert!(!std32_bursty.observe(1, 75.0, 32_768)); // warm-graph round 1 hiccup
        for &u in &[2usize, 2, 1, 2, 3, 2, 4, 6, 5, 4] {
            assert!(!std32_bursty.observe(u, 60.0, 32_780));
        }
        assert!(!std32_bursty.ever_triggered());

        // 16K Fast (21.4 ms/tok) and 8K Standard (12.6 ms/tok) beat M=1 -> must NEVER trigger.
        let mut fast16 = MuseFallback::new_for_mode(true, true);
        let mut std8 = MuseFallback::new_for_mode(true, false);
        for r in 0..20 {
            assert!(!fast16.observe(2, 42.8, 16_384 + r * 2));
            assert!(!std8.observe(4, 50.4, 8_192 + r * 4));
        }
        assert!(!fast16.ever_triggered());
        assert!(!std8.ever_triggered());
    }

    #[test]
    fn prompt_lookup_finds_recent_ngram_continuation() {
        let hist = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 10, 20, 30, 40,
        ];
        // 5-gram match [10,20,30,40] + anchor 50 -> returns fixed 7-token continuation (m=8).
        let got = prompt_lookup_propose(&hist, 50, 15).unwrap();
        assert_eq!(got, vec![60, 70, 80, 90, 100, 110, 120]);
        assert!(prompt_lookup_propose(&hist, 999, 15).is_none());
        // Must require at least 7 proposals (m=8).
        assert!(prompt_lookup_propose(&hist, 50, 6).is_none());
    }

    #[test]
    fn draft_tree_commit_selects_branch_and_records_path_nodes() {
        let mut tree = DraftTree::with_root(10);
        let n1 = tree.push(20, 0);
        let _n2 = tree.push(30, n1);
        let n3 = tree.push(99, 0);
        let _n4 = tree.push(100, n3);
        assert!(!tree.is_linear);
        assert_eq!(tree.depth, vec![0, 1, 2, 1, 2]);
        assert_eq!(tree.mask[3], 0b1001);
        assert_eq!(tree.mask[4], 0b11001);
        let verified = [99, 0, 0, 100, 101];
        let (committed, path) = tree.commit(&verified, &[200001, 200008], 16);
        assert_eq!(committed, vec![99, 100, 101]);
        assert_eq!(path, vec![0, 3, 4]);
    }

    #[test]
    fn commit_split_tree_handles_linear_branch_a_and_branch_b() {
        let eog = [200001u32, 200008];
        // Branch A = [101..=111] (11 tokens), Branch B = [201..=204] (4 tokens), cur_split = 12.
        let props: Vec<u32> = (101..=111).chain(201..=204).collect();
        assert_eq!(props.len(), 15);

        // 1. Branch A matches 3 proposals -> commits 4 tokens, no compaction needed.
        let mut ver_a = vec![999u32; 16];
        ver_a[0] = 101;
        ver_a[1] = 102;
        ver_a[2] = 103;
        ver_a[3] = 777;
        let (c_a, p_a, b_a) = commit_split_tree(&props, &ver_a, 12, &eog, 16);
        assert!(!b_a);
        assert_eq!(c_a, vec![101, 102, 103, 777]);
        assert_eq!(p_a, vec![0, 1, 2, 3]);

        // 2. Branch B wins at depth 1 and accepts 2 more -> commits 4 tokens along [0, 12, 13, 14].
        let mut ver_b = vec![999u32; 16];
        ver_b[0] = 201;
        ver_b[12] = 202;
        ver_b[13] = 203;
        ver_b[14] = 888;
        let (c_b, p_b, b_b) = commit_split_tree(&props, &ver_b, 12, &eog, 16);
        assert!(b_b);
        assert_eq!(c_b, vec![201, 202, 203, 888]);
        assert_eq!(p_b, vec![0, 12, 13, 14]);

        // 3. Branch B full acceptance (all 4 tokens + bonus -> 5 tokens along [0, 12, 13, 14, 15]).
        let mut ver_bf = vec![999u32; 16];
        ver_bf[0] = 201;
        ver_bf[12] = 202;
        ver_bf[13] = 203;
        ver_bf[14] = 204;
        ver_bf[15] = 205;
        let (c_bf, p_bf, b_bf) = commit_split_tree(&props, &ver_bf, 12, &eog, 16);
        assert!(b_bf);
        assert_eq!(c_bf, vec![201, 202, 203, 204, 205]);
        assert_eq!(p_bf, vec![0, 12, 13, 14, 15]);

        // 4. Neither branch matches -> commits 1 token, no compaction.
        let mut ver_miss = vec![999u32; 16];
        ver_miss[0] = 555;
        let (c_m, p_m, b_m) = commit_split_tree(&props, &ver_miss, 12, &eog, 16);
        assert!(!b_m);
        assert_eq!(c_m, vec![555]);
        assert_eq!(p_m, vec![0]);

        // 5. Linear mode (cur_split = 0) walks all 15 proposals.
        let mut ver_lin = vec![999u32; 16];
        for i in 0..15 {
            ver_lin[i] = props[i];
        }
        ver_lin[15] = 333;
        let (c_l, p_l, b_l) = commit_split_tree(&props, &ver_lin, 0, &eog, 16);
        assert!(!b_l);
        assert_eq!(c_l.len(), 16);
        assert_eq!(p_l, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn prompt_lookup_strict_requires_at_least_8gram() {
        let mut hist: Vec<u32> = (1..=30).collect();
        // Repeat only 5-gram [1,2,3,4] + anchor 5 -> strict lookup must reject!
        hist.extend_from_slice(&[1, 2, 3, 4]);
        assert!(prompt_lookup_propose_strict(&hist, 5, 15).is_none());
        // Repeat 8-gram [1,2,3,4,5,6,7] + anchor 8 -> returns 15-token continuation [9..=23].
        let mut hist8: Vec<u32> = (1..=30).collect();
        hist8.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7]);
        let got = prompt_lookup_propose_strict(&hist8, 8, 15).unwrap();
        assert_eq!(got, (9..=23).collect::<Vec<u32>>());
    }

    #[test]
    fn commit_ddtree_handles_arbitrary_multi_depth_forks() {
        let eog = [200001u32, 200008];
        // Tree: 0 -> 1 -> 2 -> 3
        //       0 -> 4 -> 5
        //       1 -> 6 -> 7 (depth-2 fork off node 1!)
        let tokens = [10u32, 20, 30, 40, 99, 100, 77, 88];
        let parents = [-1i32, 0, 1, 2, 0, 4, 1, 6];

        // 1. Depth-2 fork off node 1 wins: 0->1(20)->6(77)->7(88)->bonus(999)
        let mut ver = [0u32; 8];
        ver[0] = 20;
        ver[1] = 77;
        ver[6] = 88;
        ver[7] = 999;
        let (c, p, compact) = commit_ddtree(&tokens, &parents, &ver, &eog, 16);
        assert!(compact);
        assert_eq!(c, vec![20, 77, 88, 999]);
        assert_eq!(p, vec![0, 1, 6, 7]);

        // 2. Spine wins without compaction: 0->1(20)->2(30)->bonus(555)
        let mut ver_s = [0u32; 8];
        ver_s[0] = 20;
        ver_s[1] = 30;
        ver_s[2] = 555;
        let (cs, ps, compact_s) = commit_ddtree(&tokens, &parents, &ver_s, &eog, 16);
        assert!(!compact_s);
        assert_eq!(cs, vec![20, 30, 555]);
        assert_eq!(ps, vec![0, 1, 2]);

        // 3. Respects remaining cap
        let (cr, pr, _) = commit_ddtree(&tokens, &parents, &ver, &eog, 2);
        assert_eq!(cr, vec![20, 77]);
        assert_eq!(pr, vec![0, 1]);
    }
}
