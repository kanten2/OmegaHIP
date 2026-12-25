//! Qwen3-VL (`qwen3vl_merger`) native HIP ViT encoder.
//! Keeps mmproj mmap-backed on host and streams each ViT layer through reusable GPU scratch
//! buffers (~120 MiB peak transient VRAM, 0 B permanent VRAM overhead).
use std::ffi::c_void;
use std::path::Path;
use crate::gguf::Model as GgufModel;
use crate::qwen35::hip_ctx::QwenHip;
use super::image::{Result, RgbImage, preprocess_chw, smart_resize_dims};

#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// Merged visual tokens `[grid_t * grid_h * grid_w, projection_dim]` in row-major FP32.
    pub embeds: Vec<f32>,
}

pub struct Qwen3VlVision {
    gguf: GgufModel,
    packed_1d: super::Packed1D,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub d_head: usize,
    pub n_ffn: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub projection_dim: usize,
    pub eps: f32,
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

/// Bilinear interpolation (`align_corners = true`) of learned 2D position embeddings
/// `[orig_grid * orig_grid, n_embd]` onto `[n_py, n_px]` ordered in 2x2 spatial-merge blocks.
fn interpolate_pos_embd(
    pos_table: &[f32],
    orig_grid: usize,
    n_embd: usize,
    n_py: usize,
    n_px: usize,
) -> Vec<f32> {
    let n_pos = n_py * n_px;
    let mut out = vec![0.0f32; n_pos * n_embd];
    let my_max = n_py / 2;
    let mx_max = n_px / 2;
    let sy = if n_py > 1 { (orig_grid - 1) as f32 / (n_py - 1) as f32 } else { 0.0 };
    let sx = if n_px > 1 { (orig_grid - 1) as f32 / (n_px - 1) as f32 } else { 0.0 };

    for my in 0..my_max {
        for mx in 0..mx_max {
            for dy in 0..2 {
                for dx in 0..2 {
                    let py = my * 2 + dy;
                    let px = mx * 2 + dx;
                    let dst_idx = (my * mx_max + mx) * 4 + dy * 2 + dx;
                    let fy = py as f32 * sy;
                    let fx = px as f32 * sx;
                    let y0 = (fy.floor() as usize).min(orig_grid - 1);
                    let x0 = (fx.floor() as usize).min(orig_grid - 1);
                    let y1 = (y0 + 1).min(orig_grid - 1);
                    let x1 = (x0 + 1).min(orig_grid - 1);
                    let wy1 = fy - y0 as f32;
                    let wx1 = fx - x0 as f32;
                    let wy0 = 1.0 - wy1;
                    let wx0 = 1.0 - wx1;
                    let w00 = wy0 * wx0;
                    let w01 = wy0 * wx1;
                    let w10 = wy1 * wx0;
                    let w11 = wy1 * wx1;
                    let p00 = (y0 * orig_grid + x0) * n_embd;
                    let p01 = (y0 * orig_grid + x1) * n_embd;
                    let p10 = (y1 * orig_grid + x0) * n_embd;
                    let p11 = (y1 * orig_grid + x1) * n_embd;
                    let dst = &mut out[dst_idx * n_embd..(dst_idx + 1) * n_embd];
                    for d in 0..n_embd {
                        dst[d] = w00 * pos_table[p00 + d]
                            + w01 * pos_table[p01 + d]
                            + w10 * pos_table[p10 + d]
                            + w11 * pos_table[p11 + d];
                    }
                }
            }
        }
    }
    out
}

impl Qwen3VlVision {
    pub fn load(path: &Path, expected_projection_dim: usize) -> Result<Self> {
        let gguf = GgufModel::open_any(path)
            .map_err(|e| format!("Failed to open mmproj {}: {e}", path.display()))?;
        let n_layers = gguf.meta_u64("vision.block_count").unwrap_or(27) as usize;
        let n_embd = gguf.meta_u64("vision.embedding_length").unwrap_or(1152) as usize;
        let n_head = gguf.meta_u64("vision.attention.head_count").unwrap_or(16) as usize;
        let n_ffn = gguf.meta_u64("vision.feed_forward_length").unwrap_or(4304) as usize;
        let patch_size = gguf.meta_u64("vision.patch_size").unwrap_or(16) as usize;
        let spatial_merge = gguf.meta_u64("vision.spatial_merge_size").unwrap_or(2) as usize;
        let projection_dim = gguf.meta_u64("vision.projection_dim").unwrap_or(expected_projection_dim as u64) as usize;
        let eps = gguf.meta_f32("vision.attention.layer_norm_epsilon").unwrap_or(1e-6);

        if n_embd == 0 || n_head == 0 || n_embd % n_head != 0 || spatial_merge != 2 {
            return Err(format!(
                "Unsupported mmproj vision layout: n_embd={n_embd}, n_head={n_head}, merge={spatial_merge}"
            ).into());
        }
        if projection_dim != expected_projection_dim {
            return Err(format!(
                "mmproj projection_dim={projection_dim} does not match model n_embd={expected_projection_dim}"
            ).into());
        }
        // Validate key tensors exist and are F16 (1) or BF16 (30)
        for req in ["v.patch_embd.weight", "v.patch_embd.bias", "v.position_embd.weight", "mm.0.weight", "mm.2.weight"] {
            let info = gguf.info(req).map_err(|e| format!("mmproj missing '{req}': {e}"))?;
            if req.ends_with(".weight") && req != "v.position_embd.weight" && !matches!(info.format, 1 | 30) {
                return Err(format!("mmproj tensor '{req}' has unsupported format {} (expected F16 or BF16)", info.format).into());
            }
        }
        let max_pixels = std::env::var("OMEGA_VISION_MAX_PIXELS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v >= 64 * 64)
            .unwrap_or(768 * 768);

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
            projection_dim,
            eps,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            max_pixels,
        })
    }

    /// Encode an RGB image on the active HIP context using transient layer-streaming buffers.
    /// Leaves 0 B of permanent GPU VRAM allocated after returning.
    pub fn encode_on_hip(&self, hip: &QwenHip, img: &RgbImage) -> Result<EncodedImage> {
        let align = (self.patch_size * self.spatial_merge) as u32;
        let (dw, dh) = smart_resize_dims(img.width, img.height, align, align * align, self.max_pixels);
        let chw = preprocess_chw(img, dw, dh, self.image_mean, self.image_std);

        let n_px = dw as usize / self.patch_size;
        let n_py = dh as usize / self.patch_size;
        let n_pos = n_px * n_py;
        let patch_dim = 3 * self.patch_size * self.patch_size;

        // Pack patches in 2x2 spatial-merge order + record 2D patch coordinates (py, px)
        let mut patches = vec![0.0f32; n_pos * patch_dim];
        let mut pos_yx = vec![0i32; n_pos * 2];
        let my_max = n_py / 2;
        let mx_max = n_px / 2;
        let plane = (dw as usize) * (dh as usize);
        for my in 0..my_max {
            for mx in 0..mx_max {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let py = my * 2 + dy;
                        let px = mx * 2 + dx;
                        let dst_idx = (my * mx_max + mx) * 4 + dy * 2 + dx;
                        pos_yx[2 * dst_idx] = py as i32;
                        pos_yx[2 * dst_idx + 1] = px as i32;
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
            }
        }

        // Interpolate 2D position embeddings and add patch_bias on host
        let pos_table = self.gguf.floats("v.position_embd.weight")
            .map_err(|e| format!("mmproj position_embd: {e}"))?;
        let orig_n = pos_table.len() / self.n_embd;
        let orig_grid = (orig_n as f64).sqrt().round() as usize;
        let mut pos_plus_bias = interpolate_pos_embd(&pos_table, orig_grid, self.n_embd, n_py, n_px);
        let patch_bias = self.gguf.floats("v.patch_embd.bias")
            .map_err(|e| format!("mmproj patch_embd.bias: {e}"))?;
        for p in 0..n_pos {
            let dst = &mut pos_plus_bias[p * self.n_embd..(p + 1) * self.n_embd];
            for d in 0..self.n_embd {
                dst[d] += patch_bias[d];
            }
        }

        // Cached vision-vit HIP module & kernels (0 B permanent VRAM)
        let vmod = hip.vision_module().map_err(|e| format!("vision-vit module load: {e}"))?;
        let use_wmma = hip.vision_wmma_enabled();
        let k_ln = vmod.func(c"vit_layernorm_f32").map_err(|e| e.to_string())?;
        let k_gemm_f32 = vmod.func(c"vit_gemm_f16_f32").map_err(|e| e.to_string())?;
        let k_gemm_wmma = if use_wmma { vmod.func(c"vit_gemm_f16_wmma").ok() } else { None };
        let k_gelu = vmod.func(c"vit_gelu_f32").map_err(|e| e.to_string())?;
        let k_rope = vmod.func(c"vit_rope_2d_qkv_f32").map_err(|e| e.to_string())?;
        let k_attn = vmod.func(c"vit_full_attn_f32").map_err(|e| e.to_string())?;

        // Transient GPU workspaces (automatically freed on Drop)
        let d_x = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_norm = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_qkv = hip.alloc(n_pos * 3 * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_attn = hip.alloc(n_pos * self.n_embd * 4).map_err(|e| e.to_string())?;
        let d_ffn = hip.alloc(n_pos * self.n_ffn.max(self.n_embd * 4) * 4).map_err(|e| e.to_string())?;
        let d_pos_yx = hip.alloc(pos_yx.len() * 4).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_pos_yx.ptr(), i32_bytes(&pos_yx)).map_err(|e| e.to_string())?;

        // Single H2D for all 1D LN/bias vectors + double-buffered pinned async weight streamer
        let d_1d = self.packed_1d.upload(hip)?;
        let max_w_bytes = (self.n_embd * 4)
            .max(self.n_ffn)
            .max(self.projection_dim)
            * (self.n_embd * 4).max(self.n_ffn).max(3 * self.n_embd)
            * 2;
        let mut streamer = super::WeightStreamer::new(hip, max_w_bytes)?;

        let mut launch_gemm = |x_ptr: *mut c_void, w_name: &str, b_name: Option<&str>, res_ptr: *mut c_void, y_ptr: *mut c_void, m: usize, n: usize, k: usize| -> Result<()> {
            let (w_raw, fmt) = tensor_bytes(&self.gguf, w_name)?;
            let is_bf16: i32 = if fmt == 30 { 1 } else { 0 };
            let (w_ptr, slot) = streamer.stage_async(hip, w_raw)?;
            let b_ptr = if let Some(bn) = b_name {
                self.packed_1d.ptr(&d_1d, bn).ok_or_else(|| format!("mmproj missing packed bias '{bn}'"))?
            } else {
                std::ptr::null_mut()
            };
            let mut xp = x_ptr;
            let mut wp = w_ptr;
            let mut bp = b_ptr;
            let mut rp = res_ptr;
            let mut yp = y_ptr;
            let mut mi = m as i32;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut bf = is_bf16;
            let mut params: [*mut c_void; 9] = [
                std::ptr::from_mut(&mut xp).cast(),
                std::ptr::from_mut(&mut wp).cast(),
                std::ptr::from_mut(&mut bp).cast(),
                std::ptr::from_mut(&mut rp).cast(),
                std::ptr::from_mut(&mut yp).cast(),
                std::ptr::from_mut(&mut mi).cast(),
                std::ptr::from_mut(&mut ni).cast(),
                std::ptr::from_mut(&mut ki).cast(),
                std::ptr::from_mut(&mut bf).cast(),
            ];
            if let Some(kw) = k_gemm_wmma {
                let gx = (n as u32).div_ceil(64);
                let gy = (m as u32).div_ceil(64);
                unsafe {
                    let rc = (hip.api.launch)(kw, gx, gy, 1, 128, 1, 1, 0, hip.stream, params.as_mut_ptr(), std::ptr::null_mut());
                    if rc != 0 { return Err(format!("vit_gemm_f16_wmma({w_name}) failed: {rc}").into()); }
                }
            } else {
                let gx = (n as u32).div_ceil(16);
                let gy = (m as u32).div_ceil(16);
                unsafe {
                    let rc = (hip.api.launch)(k_gemm_f32, gx, gy, 1, 16, 16, 1, 0, hip.stream, params.as_mut_ptr(), std::ptr::null_mut());
                    if rc != 0 { return Err(format!("vit_gemm_f16_f32({w_name}) failed: {rc}").into()); }
                }
            }
            streamer.mark_done(hip, slot)?;
            Ok(())
        };

        let launch_ln = |x_ptr: *mut c_void, w_name: &str, b_name: &str, y_ptr: *mut c_void, rows: usize, dim: usize| -> Result<()> {
            let mut xp = x_ptr;
            let mut wp = self.packed_1d.ptr(&d_1d, w_name).ok_or_else(|| format!("mmproj missing packed '{w_name}'"))?;
            let mut bp = self.packed_1d.ptr(&d_1d, b_name).ok_or_else(|| format!("mmproj missing packed '{b_name}'"))?;
            let mut yp = y_ptr;
            let mut di = dim as i32;
            let mut ep = self.eps;
            let mut params: [*mut c_void; 6] = [
                std::ptr::from_mut(&mut xp).cast(),
                std::ptr::from_mut(&mut wp).cast(),
                std::ptr::from_mut(&mut bp).cast(),
                std::ptr::from_mut(&mut yp).cast(),
                std::ptr::from_mut(&mut di).cast(),
                std::ptr::from_mut(&mut ep).cast(),
            ];
            unsafe {
                let rc = (hip.api.launch)(k_ln, rows as u32, 1, 1, 256, 1, 1, 0, hip.stream, params.as_mut_ptr(), std::ptr::null_mut());
                if rc != 0 { return Err(format!("vit_layernorm_f32({w_name}) failed: {rc}").into()); }
            }
            Ok(())
        };

        // Patch embedding: d_x = patches @ w0^T + patches @ w1^T + pos_plus_bias
        let d_patches = hip.alloc(patches.len() * 4).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_patches.ptr(), f32_bytes(&patches)).map_err(|e| e.to_string())?;
        hip.copy_h2d_sync(d_x.ptr(), f32_bytes(&pos_plus_bias)).map_err(|e| e.to_string())?;
        launch_gemm(d_patches.ptr(), "v.patch_embd.weight", None, d_x.ptr(), d_x.ptr(), n_pos, self.n_embd, patch_dim)?;
        if self.gguf.info("v.patch_embd.weight.1").is_ok() {
            launch_gemm(d_patches.ptr(), "v.patch_embd.weight.1", None, d_x.ptr(), d_x.ptr(), n_pos, self.n_embd, patch_dim)?;
        }
        hip.sync().map_err(|e| e.to_string())?;
        drop(d_patches);

        let attn_scale = 1.0f32 / (self.d_head as f32).sqrt();
        for il in 0..self.n_layers {
            // LN1
            launch_ln(d_x.ptr(), &format!("v.blk.{il}.ln1.weight"), &format!("v.blk.{il}.ln1.bias"), d_norm.ptr(), n_pos, self.n_embd)?;
            // QKV
            launch_gemm(d_norm.ptr(), &format!("v.blk.{il}.attn_qkv.weight"), Some(&format!("v.blk.{il}.attn_qkv.bias")), std::ptr::null_mut(), d_qkv.ptr(), n_pos, 3 * self.n_embd, self.n_embd)?;
            // 2D Vision RoPE
            {
                let mut qkvp = d_qkv.ptr();
                let mut pyp = d_pos_yx.ptr();
                let mut npi = n_pos as i32;
                let mut nhi = self.n_head as i32;
                let mut dhi = self.d_head as i32;
                let mut fb = 10000.0f32;
                let mut params: [*mut c_void; 6] = [
                    std::ptr::from_mut(&mut qkvp).cast(),
                    std::ptr::from_mut(&mut pyp).cast(),
                    std::ptr::from_mut(&mut npi).cast(),
                    std::ptr::from_mut(&mut nhi).cast(),
                    std::ptr::from_mut(&mut dhi).cast(),
                    std::ptr::from_mut(&mut fb).cast(),
                ];
                unsafe {
                    let rc = (hip.api.launch)(k_rope, self.n_head as u32, n_pos as u32, 1, 64, 1, 1, 0, hip.stream, params.as_mut_ptr(), std::ptr::null_mut());
                    if rc != 0 { return Err(format!("vit_rope_2d_qkv_f32 failed: {rc}").into()); }
                }
            }
            // Full Self-Attention
            {
                let mut qkvp = d_qkv.ptr();
                let mut op = d_attn.ptr();
                let mut npi = n_pos as i32;
                let mut nhi = self.n_head as i32;
                let mut dhi = self.d_head as i32;
                let mut sc = attn_scale;
                let mut params: [*mut c_void; 6] = [
                    std::ptr::from_mut(&mut qkvp).cast(),
                    std::ptr::from_mut(&mut op).cast(),
                    std::ptr::from_mut(&mut npi).cast(),
                    std::ptr::from_mut(&mut nhi).cast(),
                    std::ptr::from_mut(&mut dhi).cast(),
                    std::ptr::from_mut(&mut sc).cast(),
                ];
                unsafe {
                    let rc = (hip.api.launch)(k_attn, self.n_head as u32, n_pos as u32, 1, 128, 1, 1, 0, hip.stream, params.as_mut_ptr(), std::ptr::null_mut());
                    if rc != 0 { return Err(format!("vit_full_attn_f32 failed: {rc}").into()); }
                }
            }
            // Attn Out + Residual
            launch_gemm(d_attn.ptr(), &format!("v.blk.{il}.attn_out.weight"), Some(&format!("v.blk.{il}.attn_out.bias")), d_x.ptr(), d_x.ptr(), n_pos, self.n_embd, self.n_embd)?;
            // LN2
            launch_ln(d_x.ptr(), &format!("v.blk.{il}.ln2.weight"), &format!("v.blk.{il}.ln2.bias"), d_norm.ptr(), n_pos, self.n_embd)?;
            // FFN Up
            launch_gemm(d_norm.ptr(), &format!("v.blk.{il}.ffn_up.weight"), Some(&format!("v.blk.{il}.ffn_up.bias")), std::ptr::null_mut(), d_ffn.ptr(), n_pos, self.n_ffn, self.n_embd)?;
            // GELU
            {
                let mut fp = d_ffn.ptr();
                let mut tot = (n_pos * self.n_ffn) as i32;
                let mut params: [*mut c_void; 2] = [std::ptr::from_mut(&mut fp).cast(), std::ptr::from_mut(&mut tot).cast()];
                let gx = ((n_pos * self.n_ffn) as u32).div_ceil(256);
                unsafe {
                    let rc = (hip.api.launch)(k_gelu, gx, 1, 1, 256, 1, 1, 0, hip.stream, params.as_mut_ptr(), std::ptr::null_mut());
                    if rc != 0 { return Err(format!("vit_gelu_f32 failed: {rc}").into()); }
                }
            }
            // FFN Down + Residual
            launch_gemm(d_ffn.ptr(), &format!("v.blk.{il}.ffn_down.weight"), Some(&format!("v.blk.{il}.ffn_down.bias")), d_x.ptr(), d_x.ptr(), n_pos, self.n_embd, self.n_ffn)?;
        }

        // Post LayerNorm
        if self.gguf.info("v.post_ln.weight").is_ok() {
            launch_ln(d_x.ptr(), "v.post_ln.weight", "v.post_ln.bias", d_x.ptr(), n_pos, self.n_embd)?;
        }

        // 2x2 spatial merge: d_x [n_pos, n_embd] is already ordered as [n_merged, 4 * n_embd]
        let n_merged = n_pos / 4;
        let merge_dim = self.n_embd * 4;
        // mm.0: [n_merged, merge_dim] -> [n_merged, merge_dim] (stored in d_ffn)
        launch_gemm(d_x.ptr(), "mm.0.weight", Some("mm.0.bias"), std::ptr::null_mut(), d_ffn.ptr(), n_merged, merge_dim, merge_dim)?;
        {
            let mut fp = d_ffn.ptr();
            let mut tot = (n_merged * merge_dim) as i32;
            let mut params: [*mut c_void; 2] = [std::ptr::from_mut(&mut fp).cast(), std::ptr::from_mut(&mut tot).cast()];
            let gx = ((n_merged * merge_dim) as u32).div_ceil(256);
            unsafe {
                let rc = (hip.api.launch)(k_gelu, gx, 1, 1, 256, 1, 1, 0, hip.stream, params.as_mut_ptr(), std::ptr::null_mut());
                if rc != 0 { return Err(format!("vit_gelu_f32(mm.0) failed: {rc}").into()); }
            }
        }
        // mm.2: [n_merged, merge_dim] -> [n_merged, projection_dim]
        let d_out = hip.alloc(n_merged * self.projection_dim * 4).map_err(|e| e.to_string())?;
        launch_gemm(d_ffn.ptr(), "mm.2.weight", Some("mm.2.bias"), std::ptr::null_mut(), d_out.ptr(), n_merged, self.projection_dim, merge_dim)?;

        hip.sync().map_err(|e| e.to_string())?;
        let mut embeds = vec![0.0f32; n_merged * self.projection_dim];
        hip.copy_d2h_sync(f32_bytes_mut(&mut embeds), d_out.ptr()).map_err(|e| e.to_string())?;

        Ok(EncodedImage {
            grid_t: 1,
            grid_h: my_max,
            grid_w: mx_max,
            embeds,
        })
    }
}
