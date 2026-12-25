//! Inkling 2 Mini (`inkling2v`) native HIP ViT encoder.
//! Keeps mmproj mmap-backed on host and streams each ViT layer through reusable GPU scratch
//! buffers (~100 MiB peak transient VRAM, 0 B permanent VRAM overhead).
use std::ffi::c_void;
use std::path::Path;
use crate::gguf::Model as GgufModel;
use crate::qwen35::hip_ctx::QwenHip;
use super::image::{Result, RgbImage, preprocess_inkling2v_chw};
use super::qwen3vl::EncodedImage;

pub struct Inkling2Vision {
    gguf: GgufModel,
    packed_1d: super::Packed1D,
    hip_cache: std::cell::OnceCell<QwenHip>,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub d_head: usize,
    pub n_ffn: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub projection_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub max_pixels: u32,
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

/// Bilinear interpolation (`align_corners = false`, matching `ggml_interpolate(BILINEAR)`)
/// of learned 2D position embeddings `[orig_grid * orig_grid, n_embd]` onto `[n_py, n_px]`
/// in standard row-major `(py, px)` order.
fn interpolate_pos_embd_rowmajor(
    pos_table: &[f32],
    orig_grid: usize,
    n_embd: usize,
    n_py: usize,
    n_px: usize,
) -> Vec<f32> {
    let n_pos = n_py * n_px;
    let mut out = vec![0.0f32; n_pos * n_embd];
    let sy = orig_grid as f32 / n_py as f32;
    let sx = orig_grid as f32 / n_px as f32;
    let max_idx = (orig_grid - 1) as isize;

    for py in 0..n_py {
        let fy = ((py as f32 + 0.5) * sy - 0.5).clamp(0.0, max_idx as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(orig_grid - 1);
        let wy1 = fy - y0 as f32;
        let wy0 = 1.0 - wy1;
        for px in 0..n_px {
            let fx = ((px as f32 + 0.5) * sx - 0.5).clamp(0.0, max_idx as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(orig_grid - 1);
            let wx1 = fx - x0 as f32;
            let wx0 = 1.0 - wx1;
            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;
            let p00 = (y0 * orig_grid + x0) * n_embd;
            let p01 = (y0 * orig_grid + x1) * n_embd;
            let p10 = (y1 * orig_grid + x0) * n_embd;
            let p11 = (y1 * orig_grid + x1) * n_embd;
            let dst = &mut out[(py * n_px + px) * n_embd..(py * n_px + px + 1) * n_embd];
            for d in 0..n_embd {
                dst[d] = w00 * pos_table[p00 + d]
                    + w01 * pos_table[p01 + d]
                    + w10 * pos_table[p10 + d]
                    + w11 * pos_table[p11 + d];
            }
        }
    }
    out
}

impl Inkling2Vision {
    pub fn load(path: &Path, expected_projection_dim: usize) -> Result<Self> {
        let gguf = GgufModel::open_any(path)
            .map_err(|e| format!("Failed to open mmproj {}: {e}", path.display()))?;
        let n_layers = gguf.meta_u64("vision.block_count").unwrap_or(23) as usize;
        let n_embd = gguf.meta_u64("vision.embedding_length").unwrap_or(1024) as usize;
        let n_head = gguf.meta_u64("vision.attention.head_count").unwrap_or(16) as usize;
        let n_ffn = gguf.meta_u64("vision.feed_forward_length").unwrap_or(4096) as usize;
        let patch_size = gguf.meta_u64("vision.patch_size").unwrap_or(20) as usize;
        let spatial_merge = gguf.meta_u64("vision.spatial_merge_size").unwrap_or(2) as usize;
        let projection_dim = gguf
            .meta_u64("vision.projection_dim")
            .unwrap_or(expected_projection_dim as u64) as usize;
        let eps = gguf.meta_f32("vision.attention.layer_norm_epsilon").unwrap_or(1e-5);

        if n_embd == 0 || n_head == 0 || n_embd % n_head != 0 || spatial_merge != 2 {
            return Err(format!(
                "Unsupported inkling2v vision layout: n_embd={n_embd}, n_head={n_head}, merge={spatial_merge}"
            ).into());
        }
        if projection_dim != expected_projection_dim {
            return Err(format!(
                "mmproj projection_dim={projection_dim} does not match Inkling n_embd={expected_projection_dim}"
            ).into());
        }
        for req in [
            "v.patch_embd.weight",
            "v.position_embd.weight",
            "v.class_embd",
            "v.class_position_embd.weight",
            "v.pre_ln.weight",
            "v.pre_ln.bias",
            "mm.1.weight",
            "mm.2.weight",
        ] {
            gguf.info(req).map_err(|e| format!("mmproj missing '{req}': {e}"))?;
        }
        let max_pixels = std::env::var("OMEGA_VISION_MAX_PIXELS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v >= 80 * 80)
            .unwrap_or(760 * 760);

        let packed_1d = super::Packed1D::from_gguf(&gguf);
        super::spawn_prefetch(path);

        Ok(Self {
            gguf,
            packed_1d,
            hip_cache: std::cell::OnceCell::new(),
            n_layers,
            n_embd,
            n_head,
            d_head: n_embd / n_head,
            n_ffn,
            patch_size,
            spatial_merge,
            projection_dim,
            eps,
            rope_theta: 10000.0,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            max_pixels,
        })
    }

    /// Encode an RGB image using a transient HIP stream on the active ROCm runtime.
    /// Leaves 0 B of permanent GPU VRAM allocated after returning.
    pub fn encode_with_runtime(&self, runtime_bin: &Path, img: &RgbImage) -> Result<EncodedImage> {
        let hip = if let Some(h) = self.hip_cache.get() {
            h
        } else {
            let h = QwenHip::new(runtime_bin, true).map_err(|e| format!("vision HIP init: {e}"))?;
            let _ = self.hip_cache.set(h);
            self.hip_cache.get().unwrap()
        };
        self.encode_on_hip(hip, img)
    }

    pub fn encode_on_hip(&self, hip: &QwenHip, img: &RgbImage) -> Result<EncodedImage> {
        let align = (self.patch_size * self.spatial_merge) as u32;
        let (chw, dw, dh) = preprocess_inkling2v_chw(
            img,
            align,
            self.max_pixels,
            self.image_mean,
            self.image_std,
        );

        let n_px = dw as usize / self.patch_size;
        let n_py = dh as usize / self.patch_size;
        let n_patches = n_px * n_py;
        let n_pos = n_patches + 1; // +1 for prepended CLS token
        let patch_dim = 3 * self.patch_size * self.patch_size;

        // Pack patches in row-major (py, px) order and build 2D RoPE positions (CLS=(0,0), patches=(x+1, y+1))
        let mut patches = vec![0.0f32; n_patches * patch_dim];
        let mut pos_wh = Vec::with_capacity(n_pos * 2);
        pos_wh.push(0i32);
        pos_wh.push(0i32);
        let plane = (dw as usize) * (dh as usize);
        for py in 0..n_py {
            for px in 0..n_px {
                pos_wh.push((px + 1) as i32);
                pos_wh.push((py + 1) as i32);
                let dst_idx = py * n_px + px;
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

        // Bilinearly interpolated 2D position embeddings + CLS token
        let pos_table = self.gguf.floats("v.position_embd.weight")
            .map_err(|e| format!("mmproj position_embd: {e}"))?;
        let orig_n = pos_table.len() / self.n_embd;
        let orig_grid = (orig_n as f64).sqrt().round() as usize;
        let pos_embd = interpolate_pos_embd_rowmajor(&pos_table, orig_grid, self.n_embd, n_py, n_px);

        let cls_embd = self.gguf.floats("v.class_embd")
            .map_err(|e| format!("mmproj class_embd: {e}"))?;
        let cls_pos = self.gguf.floats("v.class_position_embd.weight")
            .map_err(|e| format!("mmproj class_position_embd: {e}"))?;
        let mut cls_vec = vec![0.0f32; self.n_embd];
        for d in 0..self.n_embd {
            cls_vec[d] = cls_embd[d] + cls_pos[d];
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
        let k_attn = vmod.func(c"vit_full_attn_sep_f32").map_err(|e| e.to_string())?;

        // Transient GPU workspaces (freed automatically on Drop)
        let d_x = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_norm = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_q = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_k = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_v = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_attn = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_ffn = hip.alloc(n_pos * self.n_ffn.max(self.n_embd * 4) * 4).map_err(|e| e.to_string())?;
        let d_pos_wh = hip.alloc(pos_wh.len() * 4).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_pos_wh.ptr(), i32_bytes(&pos_wh)).map_err(|e| e.to_string())?;

        // Single H2D for all 1D LN/bias/LayerScale vectors + double-buffered pinned async weight streamer
        let d_1d = self.packed_1d.upload(hip)?;
        let max_w_bytes = (self.n_embd * 4)
            .max(self.n_ffn)
            .max(self.projection_dim)
            * (self.n_embd * 4).max(self.n_ffn).max(patch_dim)
            * 4;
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

        let mut launch_gemm = |x_ptr: *mut c_void, w_name: &str, b_name: Option<&str>, ls_name: Option<&str>, res_ptr: *mut c_void, y_ptr: *mut c_void, m: usize, n: usize, k: usize| -> Result<()> {
            let (w_raw, fmt) = tensor_bytes(&self.gguf, w_name)?;
            let (w_ptr, slot) = streamer.stage_async(hip, w_raw)?;
            let b_ptr = if let Some(bn) = b_name {
                self.packed_1d.ptr(&d_1d, bn).unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            };
            let ls_ptr = if let Some(ln) = ls_name {
                self.packed_1d.ptr(&d_1d, ln).unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            };

            let gx = ((n + 15) / 16) as u32;
            let gy = ((m + 15) / 16) as u32;
            let mut p_x = x_ptr;
            let mut p_w = w_ptr;
            let mut p_b = b_ptr;
            let mut p_ls = ls_ptr;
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
                    if !ls_ptr.is_null() {
                        return Err(format!("mmproj F16/BF16 LayerScale not yet wired for '{w_name}' (use Q8_0 mmproj)").into());
                    }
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

        // 1. Patch embedding: d_x[0] = cls_vec, d_x[1..n_pos] = patches @ v.patch_embd.weight^T + pos_embd
        {
            let d_patches = hip.alloc(patches.len() * 4).map_err(|e| e.to_string())?;
            let d_pos_embd = hip.alloc(pos_embd.len() * 4).map_err(|e| e.to_string())?;
            hip.copy_h2d_sync(d_patches.ptr(), f32_bytes(&patches)).map_err(|e| e.to_string())?;
            hip.copy_h2d_sync(d_pos_embd.ptr(), f32_bytes(&pos_embd)).map_err(|e| e.to_string())?;
            hip.copy_h2d_sync(d_x.ptr(), f32_bytes(&cls_vec)).map_err(|e| e.to_string())?;
            let patch_out_ptr = d_x.offset(self.n_embd * 4);
            launch_gemm(
                d_patches.ptr(),
                "v.patch_embd.weight",
                Some("v.patch_embd.bias"),
                None,
                d_pos_embd.ptr(),
                patch_out_ptr,
                n_patches,
                self.n_embd,
                patch_dim,
            )?;
            hip.sync().map_err(|e| e.to_string())?;
        }

        // 2. Pre-LayerNorm: d_x = pre_ln(d_x) (in-place is safe: mean/var finish before yr write)
        launch_ln(d_x.ptr(), "v.pre_ln.weight", "v.pre_ln.bias", d_x.ptr(), n_pos, self.n_embd)?;

        // 3. 23 ViT Transformer blocks
        let attn_scale = 1.0f32 / (self.d_head as f32).sqrt();
        for l in 0..self.n_layers {
            let p = format!("v.blk.{l}");
            // ln1 -> d_norm
            launch_ln(d_x.ptr(), &format!("{p}.ln1.weight"), &format!("{p}.ln1.bias"), d_norm.ptr(), n_pos, self.n_embd)?;

            // Separate Q, K, V projections
            launch_gemm(d_norm.ptr(), &format!("{p}.attn_q.weight"), Some(&format!("{p}.attn_q.bias")), None, std::ptr::null_mut(), d_q.ptr(), n_pos, self.n_embd, self.n_embd)?;
            launch_gemm(d_norm.ptr(), &format!("{p}.attn_k.weight"), Some(&format!("{p}.attn_k.bias")), None, std::ptr::null_mut(), d_k.ptr(), n_pos, self.n_embd, self.n_embd)?;
            launch_gemm(d_norm.ptr(), &format!("{p}.attn_v.weight"), Some(&format!("{p}.attn_v.bias")), None, std::ptr::null_mut(), d_v.ptr(), n_pos, self.n_embd, self.n_embd)?;

            // 2D Interleaved RoPE on Q and K
            {
                let mut pq = d_q.ptr();
                let mut pk = d_k.ptr();
                let mut ppos = d_pos_wh.ptr();
                let mut np = n_pos as i32;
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
                unsafe { hip.launch(k_rope, (self.n_head as u32, n_pos as u32, 1), (64, 1, 1), 0, hip.stream, &mut args) }
                    .map_err(|e| e.to_string())?;
            }

            // Bidirectional full self-attention -> d_attn
            {
                let mut pq = d_q.ptr();
                let mut pk = d_k.ptr();
                let mut pv = d_v.ptr();
                let mut pout = d_attn.ptr();
                let mut np = n_pos as i32;
                let mut nh = self.n_head as i32;
                let mut dh_i = self.d_head as i32;
                let mut sc = attn_scale;
                let mut args: [*mut c_void; 8] = [
                    std::ptr::from_mut(&mut pq).cast(),
                    std::ptr::from_mut(&mut pk).cast(),
                    std::ptr::from_mut(&mut pv).cast(),
                    std::ptr::from_mut(&mut pout).cast(),
                    std::ptr::from_mut(&mut np).cast(),
                    std::ptr::from_mut(&mut nh).cast(),
                    std::ptr::from_mut(&mut dh_i).cast(),
                    std::ptr::from_mut(&mut sc).cast(),
                ];
                unsafe { hip.launch(k_attn, (self.n_head as u32, n_pos as u32, 1), (128, 1, 1), 0, hip.stream, &mut args) }
                    .map_err(|e| e.to_string())?;
            }

            // attn_out * ls1 + x -> d_x
            launch_gemm(
                d_attn.ptr(),
                &format!("{p}.attn_out.weight"),
                Some(&format!("{p}.attn_out.bias")),
                Some(&format!("{p}.ls1.weight")),
                d_x.ptr(),
                d_x.ptr(),
                n_pos,
                self.n_embd,
                self.n_embd,
            )?;

            // ln2 -> d_norm
            launch_ln(d_x.ptr(), &format!("{p}.ln2.weight"), &format!("{p}.ln2.bias"), d_norm.ptr(), n_pos, self.n_embd)?;

            // ffn_up -> d_ffn
            launch_gemm(d_norm.ptr(), &format!("{p}.ffn_up.weight"), Some(&format!("{p}.ffn_up.bias")), None, std::ptr::null_mut(), d_ffn.ptr(), n_pos, self.n_ffn, self.n_embd)?;

            // exact erf GELU in-place
            {
                let mut p_f = d_ffn.ptr();
                let mut tot = (n_pos * self.n_ffn) as i32;
                let mut args: [*mut c_void; 2] = [
                    std::ptr::from_mut(&mut p_f).cast(),
                    std::ptr::from_mut(&mut tot).cast(),
                ];
                let g = ((n_pos * self.n_ffn + 255) / 256) as u32;
                unsafe { hip.launch(k_gelu_erf, (g, 1, 1), (256, 1, 1), 0, hip.stream, &mut args) }
                    .map_err(|e| e.to_string())?;
            }

            // ffn_down * ls2 + x -> d_x
            launch_gemm(
                d_ffn.ptr(),
                &format!("{p}.ffn_down.weight"),
                Some(&format!("{p}.ffn_down.bias")),
                Some(&format!("{p}.ls2.weight")),
                d_x.ptr(),
                d_x.ptr(),
                n_pos,
                self.n_embd,
                self.n_ffn,
            )?;
        }

        // 4. Drop CLS token (d_x[1..n_pos]) and apply 2x2 spatial patch merge permute
        hip.sync().map_err(|e| e.to_string())?;
        let mut vit_patches = vec![0.0f32; n_patches * self.n_embd];
        hip.copy_d2h_sync(f32_bytes_mut(&mut vit_patches), d_x.offset(self.n_embd * 4))
            .map_err(|e| e.to_string())?;

        let grid_h = n_py / self.spatial_merge;
        let grid_w = n_px / self.spatial_merge;
        let n_merged = grid_h * grid_w;
        let merged_dim = self.n_embd * 4;
        let mut merged = vec![0.0f32; n_merged * merged_dim];
        for my in 0..grid_h {
            for mx in 0..grid_w {
                let dst_base = (my * grid_w + mx) * merged_dim;
                let coords = [
                    (my * 2, mx * 2),
                    (my * 2, mx * 2 + 1),
                    (my * 2 + 1, mx * 2),
                    (my * 2 + 1, mx * 2 + 1),
                ];
                for (sub, (py, px)) in coords.into_iter().enumerate() {
                    let src_base = (py * n_px + px) * self.n_embd;
                    merged[dst_base + sub * self.n_embd..dst_base + (sub + 1) * self.n_embd]
                        .copy_from_slice(&vit_patches[src_base..src_base + self.n_embd]);
                }
            }
        }

        // 5. 2-layer MLP Projector: mm.1 (4096->4096) -> GELU_ERF -> mm.2 (4096->2304)
        let d_merged = hip.alloc(merged.len() * 4).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_merged.ptr(), f32_bytes(&merged)).map_err(|e| e.to_string())?;
        let d_out = hip.alloc(n_merged * self.projection_dim * 4).map_err(|e| e.to_string())?;

        launch_gemm(
            d_merged.ptr(),
            "mm.1.weight",
            Some("mm.1.bias"),
            None,
            std::ptr::null_mut(),
            d_ffn.ptr(),
            n_merged,
            merged_dim,
            merged_dim,
        )?;
        {
            let mut p_f = d_ffn.ptr();
            let mut tot = (n_merged * merged_dim) as i32;
            let mut args: [*mut c_void; 2] = [
                std::ptr::from_mut(&mut p_f).cast(),
                std::ptr::from_mut(&mut tot).cast(),
            ];
            let g = ((n_merged * merged_dim + 255) / 256) as u32;
            unsafe { hip.launch(k_gelu_erf, (g, 1, 1), (256, 1, 1), 0, hip.stream, &mut args) }
                .map_err(|e| e.to_string())?;
        }
        launch_gemm(
            d_ffn.ptr(),
            "mm.2.weight",
            Some("mm.2.bias"),
            None,
            std::ptr::null_mut(),
            d_out.ptr(),
            n_merged,
            self.projection_dim,
            merged_dim,
        )?;

        hip.sync().map_err(|e| e.to_string())?;
        let mut embeds = vec![0.0f32; n_merged * self.projection_dim];
        hip.copy_d2h_sync(f32_bytes_mut(&mut embeds), d_out.ptr()).map_err(|e| e.to_string())?;

        Ok(EncodedImage {
            grid_t: 1,
            grid_h,
            grid_w,
            embeds,
        })
    }
}
