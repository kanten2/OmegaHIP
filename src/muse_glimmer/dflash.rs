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
    fc: Ptr,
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
    out_ids: DeviceBuffer,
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

    fn rings(&self, l: usize) -> [Ptr; 2] {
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
            launch_s!(engine.hip, f_pack, ((feat_cols as u32) / 256, m_u32, 1), 256, 0;
                src, self.packed.ptr(), m_i32, feat_cols as i32);
            launch_s!(engine.hip, f_gemm, (((self.width as u32) + 3) / 4, 1, 1), 128, 0;
                self.fc, self.packed.ptr(), self.x.ptr(), feat_cols as i32, self.width as i32, m_i32);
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
                launch_s!(engine.hip, f_rms, ((m * self.kv) as u32, 1, 1), 256, 0;
                    self.k.ptr(), self.k.ptr(), layer.attn_k_norm, self.head_dim as i32, self.eps);
                launch_s!(engine.hip, f_rope, ((m * self.kv) as u32, 1, 1), 64, 0;
                    self.k.ptr(), self.kv as i32, self.head_dim as i32, (pos0 + off) as i32, self.rope_base);
                let [hk, hv] = self.rings(l);
                launch_s!(engine.hip, f_store, (m_u32, 1, 1), 256, 0;
                    self.k.ptr(), self.v.ptr(), hk, hv, kv_dim as i32, (pos0 + off) as i32, self.window as i32);
            }
            off += m;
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
                engine.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                launch_s!(engine.hip, f_pack_i8, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                    self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                engine.launch_i8_q4k_target(layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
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
                engine.launch_i8_ffn_gu_swiglu_target(layer.ffn_gate, layer.ffn_up, self.packed.ptr(), self.ffn_act.ptr(), w as i32, self.ff as i32, m_i32)?;
                launch_s!(engine.hip, f_pack_i8, ((self.ff as u32) / 256, m_u32, 1), 256, 0;
                    self.ffn_act.ptr(), self.packed.ptr(), m_i32, self.ff as i32);
                engine.launch_i8_q4k_target(layer.ffn_down, self.packed.ptr(), self.tmp.ptr(), self.ff as i32, w as i32, m_i32)?;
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

/// Phase 1-G3a: Zero-GPU-cost N-gram suffix lookup against prompt + generated history.
pub(crate) fn prompt_lookup_propose(
    history: &[u32],
    anchor: u32,
    max_proposals: usize,
) -> Option<Vec<u32>> {
    if max_proposals < 3 || history.len() < 6 {
        return None;
    }
    let ngrams: &[usize] = if history.len() <= 4096 { &[4, 3] } else { &[4] };
    let search_start = history.len().saturating_sub(16_384);
    for &n in ngrams {
        let prefix_len = n - 1;
        if history.len() < prefix_len + 4 {
            continue;
        }
        let pat_prefix = &history[history.len() - prefix_len..];
        let max_i = history.len() - n - 3;
        if max_i < search_start {
            continue;
        }
        for i in (search_start..=max_i).rev() {
            if history[i + prefix_len] == anchor && &history[i..i + prefix_len] == pat_prefix {
                let start = i + n;
                let end = (start + max_proposals).min(history.len());
                if end - start >= 3 {
                    return Some(history[start..end].to_vec());
                }
            }
        }
    }
    None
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
/// If rolling ms/token exceeds `1.15 * pos_baseline` after warmup, cools down to standalone decode
/// and periodically re-probes with exponential backoff (24 -> 48 -> 96 -> 192 tokens) so
/// low-acceptance `<|thought|>` prefixes recover into high-acceptance code/structured output.
pub(crate) struct MuseFallback {
    enabled: bool,
    warmup_rounds: usize,
    rounds: usize,
    baseline_ms_per_tok: f64,
    ema_ms_per_tok: f64,
    ema_used: f64,
    cooldown_left: usize,
    next_cooldown: usize,
    ever_fell_back: bool,
}

impl MuseFallback {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            warmup_rounds: 8,
            rounds: 0,
            baseline_ms_per_tok: 23.0,
            ema_ms_per_tok: 0.0,
            ema_used: 3.0,
            cooldown_left: 0,
            next_cooldown: 24,
            ever_fell_back: false,
        }
    }

    pub(crate) fn prefer_tree(&self) -> bool {
        self.ema_used < 6.5
    }

    /// Long-context (`pos >= 4096`) adaptive verify block width: shrinks from 16 -> 8 when
    /// rolling acceptance is low (`ema_used < 2.8`), halving GQA Attention load with 0 loss.
    pub(crate) fn verify_block(&self, pos: usize, max_block: usize, remaining: usize, adaptive: bool) -> usize {
        let cap = max_block.min(remaining);
        if adaptive && pos >= 4096 && self.rounds >= 4 && self.ema_used < 2.8 && cap > 8 {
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
                // Reset short re-probe window (4 rounds) to test if acceptance recovered.
                self.warmup_rounds = 4;
                self.rounds = 0;
                self.ema_ms_per_tok = 0.0;
            }
        }
    }

    pub(crate) fn observe(&mut self, used: usize, round_ms: f64, pos: usize) -> bool {
        if !self.enabled || used == 0 {
            return false;
        }
        let cur = round_ms / used as f64;
        self.rounds += 1;
        if self.rounds == 1 {
            self.ema_ms_per_tok = cur;
            self.ema_used = used as f64;
        } else {
            self.ema_ms_per_tok = 0.75 * self.ema_ms_per_tok + 0.25 * cur;
            self.ema_used = 0.70 * self.ema_used + 0.30 * (used as f64);
        }
        let pos_baseline = self.baseline_ms_per_tok + (pos as f64) * 0.00035;
        if self.rounds >= self.warmup_rounds && self.ema_ms_per_tok > pos_baseline * 1.15 {
            self.ever_fell_back = true;
            self.cooldown_left = self.next_cooldown;
            self.next_cooldown = (self.next_cooldown * 2).min(192);
            return true;
        }
        if self.rounds >= self.warmup_rounds && self.ema_ms_per_tok <= pos_baseline * 0.90 {
            self.next_cooldown = 24;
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
        for _ in 0..7 {
            assert!(!fb.observe(1, 40.0, 64));
        }
        assert!(fb.observe(1, 40.0, 64));
        assert!(fb.in_cooldown());
        for _ in 0..24 {
            fb.step_standalone();
        }
        assert!(!fb.in_cooldown());
        for _ in 0..4 {
            assert!(!fb.observe(6, 45.0, 96));
        }
        assert!(!fb.in_cooldown());
        let mut fast = MuseFallback::new(true);
        for _ in 0..10 {
            assert!(!fast.observe(6, 45.0, 64));
        }
    }

    #[test]
    fn prompt_lookup_finds_recent_ngram_continuation() {
        let hist = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30];
        let got = prompt_lookup_propose(&hist, 40, 15).unwrap();
        assert_eq!(got, vec![50, 60, 70, 80, 10, 20, 30]);
        assert!(prompt_lookup_propose(&hist, 999, 15).is_none());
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
}
