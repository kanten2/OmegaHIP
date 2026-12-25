//! Muse Glimmer 1.5 (`muse-glimmer-1.5`) native HIP 50-layer ViT-G encoder.
//! Uses layer-streaming transient GPU buffers (~120 MiB peak transient VRAM, 0 B permanent VRAM)
//! so even 1.96–3.67 GiB mmproj files run cleanly on 24 GiB RX 7900 XTX alongside the 30B LLM.
use std::ffi::c_void;
use std::path::Path;
use crate::gguf::Model as GgufModel;
use crate::qwen35::hip_ctx::QwenHip;
use super::image::{Result, RgbImage, muse_glimmer_target_dims, preprocess_chw};
use super::qwen3vl::EncodedImage;

pub struct MuseGlimmerVision {
    gguf: GgufModel,
    packed_1d: super::Packed1D,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub d_head: usize,
    pub n_ffn: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub sparse_factor: usize,
    pub projection_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub max_tokens: u32,
}

fn tensor_bytes<'a>(m: &'a GgufModel, name: &str) -> Result<(&'a [u8], u32)> {
    let info = m.info(name).map_err(|e| format!("mmproj missing tensor '{name}': {e}"))?;
    let rows: usize = info.dims.iter().skip(1).map(|&d| d as usize).product::<usize>().max(1);
    let raw = m.rows(name, 0, rows).map_err(|e| format!("mmproj read '{name}': {e}"))?;
    Ok((raw, info.format))
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn i32_bytes(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Bilinear interpolation (`align_corners = false`) of `[pgrid * pgrid, n_embd]` onto `[n_py, n_px]`
/// matching `muse-glimmer.cpp:36-41` where H and W are transposed during interpolation:
/// `pos_embd = reshape(n_embd, pgrid, pgrid) -> permute(2,0,1) -> interpolate(n_py, n_px) -> permute(1,2,0)`.
fn interpolate_pos_embd_muse(
    pos_table: &[f32],
    pgrid: usize,
    n_embd: usize,
    n_py: usize,
    n_px: usize,
) -> Vec<f32> {
    // In ggml column-major: reshape(n_embd, pgrid_x, pgrid_y) has index (c, x, y) = (y * pgrid + x) * n_embd + c.
    // permute(2, 0, 1) puts [pgrid_x, pgrid_y, n_embd] -> dim0=x (size pgrid -> resized to n_py),
    // dim1=y (size pgrid -> resized to n_px), dim2=c.
    // Then permute(1, 2, 0) puts [n_embd, n_py, n_px] -> cont_2d(n_embd, n_tok),
    // so output token (oy * n_px + ox) corresponds to (dim0_out = oy_in_n_py_axis?, wait):
    // In permute(1, 2, 0) of [ne0=n_py, ne1=n_px, ne2=n_embd]:
    //   out_dim0 (ne0) = old_dim2 = n_embd
    //   out_dim1 (ne1) = old_dim0 = n_py (fastest spatial dim in cont_2d!)
    //   out_dim2 (ne2) = old_dim1 = n_px
    // Wait: in ggml_permute(a, axis0, axis1, axis2, axis3), axis_i is the NEW axis where OLD dim i goes!
    //   Step 1: a = [n_embd, pgrid, pgrid] (old dims 0,1,2)
    //     permute(2, 0, 1, 3): old0->new2, old1->new0, old2->new1 => [pgrid(old1), pgrid(old2), n_embd(old0)]
    //   Step 2: interpolate(ne0=n_py, ne1=n_px, ne2=n_embd) => [n_py, n_px, n_embd]
    //   Step 3: permute(1, 2, 0, 3): old0(n_py)->new1, old1(n_px)->new2, old2(n_embd)->new0
    //     => [n_embd, n_py, n_px], so flat token idx t = ix * n_py + iy reads (fx from iy in n_py, fy from ix in n_px)!
    let n_tok = n_py * n_px;
    let mut out = vec![0.0f32; n_tok * n_embd];
    let s0 = pgrid as f32 / n_py as f32;
    let s1 = pgrid as f32 / n_px as f32;
    let max_i = (pgrid - 1) as f32;

    for t in 0..n_tok {
        // In [n_embd, n_py, n_px], token t has coord0 = t % n_py (old dim0 -> old x), coord1 = t / n_py (old dim1 -> old y)
        let i0 = t % n_py;
        let i1 = t / n_py;
        let f0 = ((i0 as f32 + 0.5) * s0 - 0.5).clamp(0.0, max_i);
        let f1 = ((i1 as f32 + 0.5) * s1 - 0.5).clamp(0.0, max_i);
        let x0 = f0.floor() as usize;
        let x1 = (x0 + 1).min(pgrid - 1);
        let wx1 = f0 - x0 as f32;
        let wx0 = 1.0 - wx1;
        let y0 = f1.floor() as usize;
        let y1 = (y0 + 1).min(pgrid - 1);
        let wy1 = f1 - y0 as f32;
        let wy0 = 1.0 - wy1;
        let w00 = wy0 * wx0;
        let w01 = wy0 * wx1;
        let w10 = wy1 * wx0;
        let w11 = wy1 * wx1;
        let p00 = (y0 * pgrid + x0) * n_embd;
        let p01 = (y0 * pgrid + x1) * n_embd;
        let p10 = (y1 * pgrid + x0) * n_embd;
        let p11 = (y1 * pgrid + x1) * n_embd;
        let dst = &mut out[t * n_embd..(t + 1) * n_embd];
        for d in 0..n_embd {
            dst[d] = w00 * pos_table[p00 + d]
                + w01 * pos_table[p01 + d]
                + w10 * pos_table[p10 + d]
                + w11 * pos_table[p11 + d];
        }
    }
    out
}

impl MuseGlimmerVision {
    pub fn load(path: &Path, expected_projection_dim: usize) -> Result<Self> {
        let gguf = GgufModel::open_any(path)
            .map_err(|e| format!("Failed to open mmproj {}: {e}", path.display()))?;
        let n_layers = gguf.meta_u64("vision.block_count").unwrap_or(50) as usize;
        let n_embd = gguf.meta_u64("vision.embedding_length").unwrap_or(1536) as usize;
        let n_head = gguf.meta_u64("vision.attention.head_count").unwrap_or(16) as usize;
        let n_ffn = gguf.meta_u64("vision.feed_forward_length").unwrap_or(8960) as usize;
        let patch_size = gguf.meta_u64("vision.patch_size").unwrap_or(14) as usize;
        let spatial_merge = gguf.meta_u64("vision.spatial_merge_size").unwrap_or(2) as usize;
        let projection_dim = gguf
            .meta_u64("vision.projection_dim")
            .unwrap_or(expected_projection_dim as u64) as usize;
        let eps = gguf.meta_f32("vision.attention.layer_norm_epsilon").unwrap_or(1e-5);

        if n_embd == 0 || n_head == 0 || n_embd % n_head != 0 || spatial_merge != 2 {
            return Err(format!(
                "Unsupported muse-glimmer vision layout: n_embd={n_embd}, n_head={n_head}, merge={spatial_merge}"
            ).into());
        }
        if projection_dim != expected_projection_dim {
            return Err(format!(
                "mmproj projection_dim={projection_dim} does not match Muse Glimmer n_embd={expected_projection_dim}"
            ).into());
        }
        for req in [
            "v.patch_embd.weight",
            "v.position_embd.weight",
            "v.pre_ln.weight",
            "v.pre_ln.bias",
            "v.post_ln.weight",
            "v.post_ln.bias",
            "mm.0.weight",
            "mm.1.weight",
            "mm.2.weight",
        ] {
            gguf.info(req).map_err(|e| format!("mmproj missing '{req}': {e}"))?;
        }
        // Default cap: ~784x784 = 28x28 = 784 visual tokens (keep ViT fast & transient VRAM ~120 MiB)
        let max_pixels = std::env::var("OMEGA_VISION_MAX_PIXELS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v >= 56 * 56)
            .unwrap_or(784 * 784);
        let patch_area = (patch_size * patch_size * spatial_merge * spatial_merge) as u32;
        let max_tokens = (max_pixels / patch_area).clamp(1, 4096);

        let packed_1d = super::Packed1D::from_gguf(&gguf);
        super::spawn_prefetch(path);

        Ok(Self {
            gguf,
            packed_1d,
            n_layers,
            n_embd,
            n_head,
            d_head: n_embd / n_head,
            n_ffn,
            patch_size,
            spatial_merge,
            sparse_factor: 4,
            projection_dim,
            eps,
            rope_theta: 10000.0,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            max_tokens,
        })
    }

    pub fn encode_on_hip(&self, hip: &QwenHip, img: &RgbImage) -> Result<EncodedImage> {
        let patch_hw = (self.patch_size * self.spatial_merge) as u32;
        let (dw, dh) = muse_glimmer_target_dims(img.width, img.height, patch_hw, self.max_tokens);
        let chw = preprocess_chw(img, dw, dh, self.image_mean, self.image_std);

        let grid_w = dw as usize / self.patch_size;
        let grid_h = dh as usize / self.patch_size;
        let n_tok = grid_w * grid_h;
        let patch_dim = 3 * self.patch_size * self.patch_size;

        // Pack patches in row-major (py, px) order
        let mut patches = vec![0.0f32; n_tok * patch_dim];
        let plane = (dw as usize) * (dh as usize);
        for py in 0..grid_h {
            for px in 0..grid_w {
                let dst_idx = py * grid_w + px;
                let dst = &mut patches[dst_idx * patch_dim..(dst_idx + 1) * patch_dim];
                let mut k = 0usize;
                for c in 0..3 {
                    let c_off = c * plane;
                    for r in 0..self.patch_size {
                        let row_off = c_off + (py * self.patch_size + r) * (dw as usize) + px * self.patch_size;
                        dst[k..k + self.patch_size].copy_from_slice(&chw[row_off..row_off + self.patch_size]);
                        k += self.patch_size;
                    }
                }
            }
        }

        // Bilinearly interpolated 2D position embeddings (pgrid x pgrid = 32x32)
        let pos_table = self.gguf.floats("v.position_embd.weight")
            .map_err(|e| format!("mmproj position_embd: {e}"))?;
        let pgrid = ((pos_table.len() / self.n_embd) as f64).sqrt().round() as usize;
        let pos_embd = interpolate_pos_embd_muse(&pos_table, pgrid, self.n_embd, grid_h, grid_w);

        // Sparse window grouping (pgrid x pgrid windows), inv_perm, 1-indexed 2D RoPE coords, and window bounds
        let win = pgrid;
        let nwin_h = (grid_h + win - 1) / win;
        let nwin_w = (grid_w + win - 1) / win;
        let mut sp_perm = Vec::with_capacity(n_tok);
        let mut win_bounds = vec![0i32; n_tok * 2];
        for wy in 0..nwin_h {
            for wx in 0..nwin_w {
                let start = sp_perm.len();
                for hh in 0..win {
                    for ww in 0..win {
                        let gy = wy * win + hh;
                        let gx = wx * win + ww;
                        if gy < grid_h && gx < grid_w {
                            sp_perm.push(gy * grid_w + gx);
                        }
                    }
                }
                let end = sp_perm.len();
                for idx in start..end {
                    win_bounds[2 * idx] = start as i32;
                    win_bounds[2 * idx + 1] = end as i32;
                }
            }
        }
        let mut pos_wh = vec![0i32; n_tok * 2];
        let mut inv_perm = vec![0usize; n_tok];
        for (i, &orig) in sp_perm.iter().enumerate() {
            pos_wh[2 * i] = ((orig % grid_w) + 1) as i32;
            pos_wh[2 * i + 1] = ((orig / grid_w) + 1) as i32;
            inv_perm[orig] = i;
        }

        // Permute patches and pos_embd into sparse-window order BEFORE launching the 50-layer ViT
        // (commutes with elementwise patch conv + pos add!)
        let mut patches_perm = vec![0.0f32; n_tok * patch_dim];
        let mut pos_perm = vec![0.0f32; n_tok * self.n_embd];
        for (i, &orig) in sp_perm.iter().enumerate() {
            patches_perm[i * patch_dim..(i + 1) * patch_dim]
                .copy_from_slice(&patches[orig * patch_dim..(orig + 1) * patch_dim]);
            pos_perm[i * self.n_embd..(i + 1) * self.n_embd]
                .copy_from_slice(&pos_embd[orig * self.n_embd..(orig + 1) * self.n_embd]);
        }

        // Cached vision-vit HIP module & kernels (0 B permanent VRAM)
        let vmod = hip.vision_module().map_err(|e| format!("vision-vit module load: {e}"))?;
        let use_wmma = hip.vision_wmma_enabled();
        let k_ln = vmod.func(c"vit_layernorm_f32").map_err(|e| e.to_string())?;
        let k_gemm_f32 = vmod.func(c"vit_gemm_f32_f32").map_err(|e| e.to_string())?;
        let k_gemm_f16 = vmod.func(c"vit_gemm_f16_f32").map_err(|e| e.to_string())?;
        let k_gemm_q8 = vmod.func(c"vit_gemm_q8_0_f32").map_err(|e| e.to_string())?;
        let k_gemm_f16_wmma = if use_wmma { vmod.func(c"vit_gemm_f16_wmma").ok() } else { None };
        let k_gemm_q8_wmma = if use_wmma { vmod.func(c"vit_gemm_q8_0_wmma").ok() } else { None };
        let k_gelu_erf = vmod.func(c"vit_gelu_erf_f32").map_err(|e| e.to_string())?;
        let k_rope = vmod.func(c"vit_rope_2d_interleaved_f32").map_err(|e| e.to_string())?;
        let k_attn = vmod.func(c"vit_window_attn_f32").map_err(|e| e.to_string())?;

        // Transient GPU workspaces (freed on Drop -> 0 B permanent VRAM)
        let d_x = hip.alloc(n_tok * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_norm = hip.alloc(n_tok * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_q = hip.alloc(n_tok * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_k = hip.alloc(n_tok * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_v = hip.alloc(n_tok * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_attn = hip.alloc(n_tok * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_ffn = hip.alloc(n_tok * self.n_ffn.max(self.n_embd * 4) * 4).map_err(|e| e.to_string())?;
        let d_pos_wh = hip.alloc(pos_wh.len() * 4).map_err(|e| e.to_string())?;
        let d_win_bounds = hip.alloc(win_bounds.len() * 4).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_pos_wh.ptr(), i32_bytes(&pos_wh)).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_win_bounds.ptr(), i32_bytes(&win_bounds)).map_err(|e| e.to_string())?;

        // Single H2D for all 1D LN/bias vectors + double-buffered pinned async weight streamer
        let d_1d = self.packed_1d.upload(hip)?;
        let max_w_bytes = (self.n_embd * 4)
            .max(self.n_ffn)
            .max(self.projection_dim)
            * (self.n_embd * 4).max(self.n_ffn).max(patch_dim)
            * 2;
        let max_w_bytes = max_w_bytes.max(patch_dim * self.n_embd * 4);
        let mut streamer = super::WeightStreamer::new(hip, max_w_bytes)?;

        let launch_ln = |x_ptr: *mut c_void, w_name: &str, b_name: &str, y_ptr: *mut c_void, rows: usize, dim: usize| -> Result<()> {
            let mut p_x = x_ptr;
            let mut p_w = self.packed_1d.ptr(&d_1d, w_name).ok_or_else(|| format!("mmproj missing packed '{w_name}'"))?;
            let mut p_b = self.packed_1d.ptr(&d_1d, b_name).ok_or_else(|| format!("mmproj missing packed '{b_name}'"))?;
            let mut p_y = y_ptr;
            let mut d_i = dim as i32;
            let mut eps = self.eps;
            let mut args: [*mut c_void; 6] = [
                std::ptr::from_mut(&mut p_x).cast(),
                std::ptr::from_mut(&mut p_w).cast(),
                std::ptr::from_mut(&mut p_b).cast(),
                std::ptr::from_mut(&mut p_y).cast(),
                std::ptr::from_mut(&mut d_i).cast(),
                std::ptr::from_mut(&mut eps).cast(),
            ];
            unsafe { hip.launch(k_ln, (rows as u32, 1, 1), (256, 1, 1), 0, hip.stream, &mut args) }
                .map_err(|e| e.to_string())?;
            Ok(())
        };

        let mut launch_gemm = |x_ptr: *mut c_void, w_name: &str, b_name: Option<&str>, res_ptr: *mut c_void, y_ptr: *mut c_void, m: usize, n: usize, k: usize| -> Result<()> {
            let (w_raw, fmt) = tensor_bytes(&self.gguf, w_name)?;
            let (w_ptr, slot) = streamer.stage_async(hip, w_raw)?;
            let b_ptr = if let Some(bn) = b_name {
                self.packed_1d.ptr(&d_1d, bn).unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            };

            let gx = ((n + 15) / 16) as u32;
            let gy = ((m + 15) / 16) as u32;
            let mut p_x = x_ptr;
            let mut p_w = w_ptr;
            let mut p_b = b_ptr;
            let mut p_ls: *mut c_void = std::ptr::null_mut();
            let mut p_r = res_ptr;
            let mut p_y = y_ptr;
            let mut m_i = m as i32;
            let mut n_i = n as i32;
            let mut k_i = k as i32;

            match fmt {
                8 => {
                    let mut args: [*mut c_void; 9] = [
                        std::ptr::from_mut(&mut p_x).cast(),
                        std::ptr::from_mut(&mut p_w).cast(),
                        std::ptr::from_mut(&mut p_b).cast(),
                        std::ptr::from_mut(&mut p_ls).cast(),
                        std::ptr::from_mut(&mut p_r).cast(),
                        std::ptr::from_mut(&mut p_y).cast(),
                        std::ptr::from_mut(&mut m_i).cast(),
                        std::ptr::from_mut(&mut n_i).cast(),
                        std::ptr::from_mut(&mut k_i).cast(),
                    ];
                    if let Some(kw) = k_gemm_q8_wmma {
                        unsafe { hip.launch(kw, ((n as u32).div_ceil(64), (m as u32).div_ceil(64), 1), (128, 1, 1), 0, hip.stream, &mut args) }
                            .map_err(|e| e.to_string())?;
                    } else {
                        unsafe { hip.launch(k_gemm_q8, (gx, gy, 1), (16, 16, 1), 0, hip.stream, &mut args) }
                            .map_err(|e| e.to_string())?;
                    }
                }
                0 => {
                    let mut args: [*mut c_void; 8] = [
                        std::ptr::from_mut(&mut p_x).cast(),
                        std::ptr::from_mut(&mut p_w).cast(),
                        std::ptr::from_mut(&mut p_b).cast(),
                        std::ptr::from_mut(&mut p_r).cast(),
                        std::ptr::from_mut(&mut p_y).cast(),
                        std::ptr::from_mut(&mut m_i).cast(),
                        std::ptr::from_mut(&mut n_i).cast(),
                        std::ptr::from_mut(&mut k_i).cast(),
                    ];
                    unsafe { hip.launch(k_gemm_f32, (gx, gy, 1), (16, 16, 1), 0, hip.stream, &mut args) }
                        .map_err(|e| e.to_string())?;
                }
                1 | 30 => {
                    let mut is_bf16: i32 = if fmt == 30 { 1 } else { 0 };
                    let mut args: [*mut c_void; 9] = [
                        std::ptr::from_mut(&mut p_x).cast(),
                        std::ptr::from_mut(&mut p_w).cast(),
                        std::ptr::from_mut(&mut p_b).cast(),
                        std::ptr::from_mut(&mut p_r).cast(),
                        std::ptr::from_mut(&mut p_y).cast(),
                        std::ptr::from_mut(&mut m_i).cast(),
                        std::ptr::from_mut(&mut n_i).cast(),
                        std::ptr::from_mut(&mut k_i).cast(),
                        std::ptr::from_mut(&mut is_bf16).cast(),
                    ];
                    if let Some(kw) = k_gemm_f16_wmma {
                        unsafe { hip.launch(kw, ((n as u32).div_ceil(64), (m as u32).div_ceil(64), 1), (128, 1, 1), 0, hip.stream, &mut args) }
                            .map_err(|e| e.to_string())?;
                    } else {
                        unsafe { hip.launch(k_gemm_f16, (gx, gy, 1), (16, 16, 1), 0, hip.stream, &mut args) }
                            .map_err(|e| e.to_string())?;
                    }
                }
                other => return Err(format!("Unsupported mmproj tensor format {other} for '{w_name}'").into()),
            }
            streamer.mark_done(hip, slot)?;
            Ok(())
        };

        // 1. Temporal patch embedding: patches @ (v.patch_embd.weight + v.patch_embd.weight.1)^T + pos_perm
        {
            let d_patches = hip.alloc(patches_perm.len() * 4).map_err(|e| e.to_string())?;
            let d_pos = hip.alloc(pos_perm.len() * 4).map_err(|e| e.to_string())?;
            hip.copy_h2d_sync(d_patches.ptr(), f32_bytes(&patches_perm)).map_err(|e| e.to_string())?;
            hip.copy_h2d_sync(d_pos.ptr(), f32_bytes(&pos_perm)).map_err(|e| e.to_string())?;
            launch_gemm(
                d_patches.ptr(),
                "v.patch_embd.weight",
                Some("v.patch_embd.bias"),
                d_pos.ptr(),
                d_x.ptr(),
                n_tok,
                self.n_embd,
                patch_dim,
            )?;
            if self.gguf.tensors.contains_key("v.patch_embd.weight.1") {
                launch_gemm(
                    d_patches.ptr(),
                    "v.patch_embd.weight.1",
                    None,
                    d_x.ptr(),
                    d_x.ptr(),
                    n_tok,
                    self.n_embd,
                    patch_dim,
                )?;
            }
            hip.sync().map_err(|e| e.to_string())?;
        }

        // 2. Pre-LayerNorm in-place
        launch_ln(d_x.ptr(), "v.pre_ln.weight", "v.pre_ln.bias", d_x.ptr(), n_tok, self.n_embd)?;

        // 3. 50 ViT Transformer blocks (every 4th and last layer global; others block-diagonal window)
        let attn_scale = 1.0f32 / (self.d_head as f32).sqrt();
        for l in 0..self.n_layers {
            let p = format!("v.blk.{l}");
            launch_ln(d_x.ptr(), &format!("{p}.ln1.weight"), &format!("{p}.ln1.bias"), d_norm.ptr(), n_tok, self.n_embd)?;

            launch_gemm(d_norm.ptr(), &format!("{p}.attn_q.weight"), Some(&format!("{p}.attn_q.bias")), std::ptr::null_mut(), d_q.ptr(), n_tok, self.n_embd, self.n_embd)?;
            launch_gemm(d_norm.ptr(), &format!("{p}.attn_k.weight"), Some(&format!("{p}.attn_k.bias")), std::ptr::null_mut(), d_k.ptr(), n_tok, self.n_embd, self.n_embd)?;
            launch_gemm(d_norm.ptr(), &format!("{p}.attn_v.weight"), Some(&format!("{p}.attn_v.bias")), std::ptr::null_mut(), d_v.ptr(), n_tok, self.n_embd, self.n_embd)?;

            // 2D Interleaved RoPE on Q and K
            {
                let mut pq = d_q.ptr();
                let mut pk = d_k.ptr();
                let mut ppos = d_pos_wh.ptr();
                let mut np = n_tok as i32;
                let mut nh = self.n_head as i32;
                let mut dh_i = self.d_head as i32;
                let mut fb = self.rope_theta;
                let mut args: [*mut c_void; 7] = [
                    std::ptr::from_mut(&mut pq).cast(),
                    std::ptr::from_mut(&mut pk).cast(),
                    std::ptr::from_mut(&mut ppos).cast(),
                    std::ptr::from_mut(&mut np).cast(),
                    std::ptr::from_mut(&mut nh).cast(),
                    std::ptr::from_mut(&mut dh_i).cast(),
                    std::ptr::from_mut(&mut fb).cast(),
                ];
                unsafe { hip.launch(k_rope, (self.n_head as u32, n_tok as u32, 1), (64, 1, 1), 0, hip.stream, &mut args) }
                    .map_err(|e| e.to_string())?;
            }

            // Sparse window or Global self-attention
            let is_global = (l == self.n_layers - 1) || ((l + 1) % self.sparse_factor == 0);
            {
                let mut pq = d_q.ptr();
                let mut pk = d_k.ptr();
                let mut pv = d_v.ptr();
                let mut pb: *mut c_void = if is_global { std::ptr::null_mut() } else { d_win_bounds.ptr() };
                let mut pout = d_attn.ptr();
                let mut np = n_tok as i32;
                let mut nh = self.n_head as i32;
                let mut dh_i = self.d_head as i32;
                let mut sc = attn_scale;
                let mut is_packed = 0i32;
                let mut args: [*mut c_void; 10] = [
                    std::ptr::from_mut(&mut pq).cast(),
                    std::ptr::from_mut(&mut pk).cast(),
                    std::ptr::from_mut(&mut pv).cast(),
                    std::ptr::from_mut(&mut pb).cast(),
                    std::ptr::from_mut(&mut pout).cast(),
                    std::ptr::from_mut(&mut np).cast(),
                    std::ptr::from_mut(&mut nh).cast(),
                    std::ptr::from_mut(&mut dh_i).cast(),
                    std::ptr::from_mut(&mut sc).cast(),
                    std::ptr::from_mut(&mut is_packed).cast(),
                ];
                unsafe { hip.launch(k_attn, (self.n_head as u32, n_tok as u32, 1), (128, 1, 1), 0, hip.stream, &mut args) }
                    .map_err(|e| e.to_string())?;
            }

            launch_gemm(d_attn.ptr(), &format!("{p}.attn_out.weight"), Some(&format!("{p}.attn_out.bias")), d_x.ptr(), d_x.ptr(), n_tok, self.n_embd, self.n_embd)?;
            launch_ln(d_x.ptr(), &format!("{p}.ln2.weight"), &format!("{p}.ln2.bias"), d_norm.ptr(), n_tok, self.n_embd)?;
            launch_gemm(d_norm.ptr(), &format!("{p}.ffn_up.weight"), Some(&format!("{p}.ffn_up.bias")), std::ptr::null_mut(), d_ffn.ptr(), n_tok, self.n_ffn, self.n_embd)?;

            {
                let mut p_f = d_ffn.ptr();
                let mut tot = (n_tok * self.n_ffn) as i32;
                let mut args: [*mut c_void; 2] = [
                    std::ptr::from_mut(&mut p_f).cast(),
                    std::ptr::from_mut(&mut tot).cast(),
                ];
                let g = ((n_tok * self.n_ffn + 255) / 256) as u32;
                unsafe { hip.launch(k_gelu_erf, (g, 1, 1), (256, 1, 1), 0, hip.stream, &mut args) }
                    .map_err(|e| e.to_string())?;
            }

            launch_gemm(d_ffn.ptr(), &format!("{p}.ffn_down.weight"), Some(&format!("{p}.ffn_down.bias")), d_x.ptr(), d_x.ptr(), n_tok, self.n_embd, self.n_ffn)?;
        }

        // 4. Post-LayerNorm in-place
        launch_ln(d_x.ptr(), "v.post_ln.weight", "v.post_ln.bias", d_x.ptr(), n_tok, self.n_embd)?;
        hip.sync().map_err(|e| e.to_string())?;

        // 5. Un-permute via inv_perm + Pixel-Shuffle downsample channel-outer ([c, s, o] -> [s, c, o])
        let mut vit_perm = vec![0.0f32; n_tok * self.n_embd];
        hip.copy_d2h_sync(f32_bytes_mut(&mut vit_perm), d_x.ptr()).map_err(|e| e.to_string())?;

        let out_h = grid_h / self.spatial_merge;
        let out_w = grid_w / self.spatial_merge;
        let n_out = out_h * out_w;
        let ds2 = self.spatial_merge * self.spatial_merge; // 4
        let merged_dim = self.n_embd * ds2; // 6144
        let mut merged = vec![0.0f32; n_out * merged_dim];
        // muse-glimmer.cpp:74-79: out[o, c * 4 + s] = x_orig[ds_perm[o * 4 + s], c]
        for oy in 0..out_h {
            for ox in 0..out_w {
                let o = oy * out_w + ox;
                let dst = &mut merged[o * merged_dim..(o + 1) * merged_dim];
                let orig_idxs = [
                    (oy * 2) * grid_w + (ox * 2),
                    (oy * 2) * grid_w + (ox * 2 + 1),
                    (oy * 2 + 1) * grid_w + (ox * 2),
                    (oy * 2 + 1) * grid_w + (ox * 2 + 1),
                ];
                for (s, &orig) in orig_idxs.iter().enumerate() {
                    let perm_i = inv_perm[orig];
                    let src = &vit_perm[perm_i * self.n_embd..(perm_i + 1) * self.n_embd];
                    for c in 0..self.n_embd {
                        dst[c * ds2 + s] = src[c];
                    }
                }
            }
        }

        // 6. 3-layer Adapter MLP: mm.0 (6144->4096) -> GELU_ERF -> mm.1 (4096->4096) -> GELU_ERF -> mm.2 (4096->6656)
        let mm0_info = self.gguf.info("mm.0.weight").map_err(|e| format!("mm.0.weight: {e}"))?;
        let mm1_info = self.gguf.info("mm.1.weight").map_err(|e| format!("mm.1.weight: {e}"))?;
        let h0 = mm0_info.dims[1] as usize; // 4096
        let h1 = mm1_info.dims[1] as usize; // 4096

        let d_merged = hip.alloc(merged.len() * 4).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_merged.ptr(), f32_bytes(&merged)).map_err(|e| e.to_string())?;
        let d_a0 = hip.alloc(n_out * h0 * 4).map_err(|e| e.to_string())?;
        let d_a1 = hip.alloc(n_out * h1 * 4).map_err(|e| e.to_string())?;
        let d_out = hip.alloc(n_out * self.projection_dim * 4).map_err(|e| e.to_string())?;

        launch_gemm(d_merged.ptr(), "mm.0.weight", Some("mm.0.bias"), std::ptr::null_mut(), d_a0.ptr(), n_out, h0, merged_dim)?;
        {
            let mut p_f = d_a0.ptr();
            let mut tot = (n_out * h0) as i32;
            let mut args: [*mut c_void; 2] = [std::ptr::from_mut(&mut p_f).cast(), std::ptr::from_mut(&mut tot).cast()];
            unsafe { hip.launch(k_gelu_erf, (((n_out * h0 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, hip.stream, &mut args) }
                .map_err(|e| e.to_string())?;
        }
        launch_gemm(d_a0.ptr(), "mm.1.weight", Some("mm.1.bias"), std::ptr::null_mut(), d_a1.ptr(), n_out, h1, h0)?;
        {
            let mut p_f = d_a1.ptr();
            let mut tot = (n_out * h1) as i32;
            let mut args: [*mut c_void; 2] = [std::ptr::from_mut(&mut p_f).cast(), std::ptr::from_mut(&mut tot).cast()];
            unsafe { hip.launch(k_gelu_erf, (((n_out * h1 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, hip.stream, &mut args) }
                .map_err(|e| e.to_string())?;
        }
        launch_gemm(d_a1.ptr(), "mm.2.weight", Some("mm.2.bias"), std::ptr::null_mut(), d_out.ptr(), n_out, self.projection_dim, h1)?;

        hip.sync().map_err(|e| e.to_string())?;
        let mut embeds = vec![0.0f32; n_out * self.projection_dim];
        hip.copy_d2h_sync(f32_bytes_mut(&mut embeds), d_out.ptr()).map_err(|e| e.to_string())?;

        Ok(EncodedImage {
            grid_t: 1,
            grid_h: out_h,
            grid_w: out_w,
            embeds,
        })
    }
}
