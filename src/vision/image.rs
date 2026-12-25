//! Zero-dependency image decoder (Base64 data URLs + Windows WIC) and Bicubic pre-processor.
use std::error::Error;
use std::ffi::c_void;

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_IMAGE_DIM: u32 = 8192;

#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGB24 bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

/// Decode a `data:image/<fmt>;base64,...` URL into raw image bytes.
/// Rejects remote HTTP/HTTPS URLs to avoid SSRF.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>> {
    let s = url.trim();
    let Some(rest) = s.strip_prefix("data:") else {
        return Err("Only data:image/...;base64,... URLs are supported (external URLs are blocked)".into());
    };
    let Some((meta, b64)) = rest.split_once(',') else {
        return Err("Malformed data URL (missing comma)".into());
    };
    let meta_low = meta.to_ascii_lowercase();
    if !meta_low.starts_with("image/") || !meta_low.ends_with(";base64") {
        return Err("Data URL must be base64-encoded image/*".into());
    }
    let raw = decode_base64(b64)?;
    if raw.is_empty() || raw.len() > MAX_IMAGE_BYTES {
        return Err("Image payload is empty or exceeds 20 MB limit".into());
    }
    Ok(raw)
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let v = val(b).ok_or("Invalid base64 character in image data")?;
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1u32 << bits) - 1;
        }
    }
    Ok(out)
}

/// Decode PNG / JPEG / WebP / BMP / GIF bytes into RGB24 using Windows WIC (`windowscodecs.dll`).
#[cfg(windows)]
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err("Image payload out of bounds".into());
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const GUID_PIXEL_24BPP_RGB: Guid = Guid {
        data1: 0x6fddc324,
        data2: 0x4e03,
        data3: 0x4bfe,
        data4: [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0d],
    };
    const CLSID_WIC_IMAGING_FACTORY: Guid = Guid {
        data1: 0xcacaf262,
        data2: 0x9370,
        data3: 0x4615,
        data4: [0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a],
    };
    const IID_IWIC_IMAGING_FACTORY: Guid = Guid {
        data1: 0xec5ec8a9,
        data2: 0xc395,
        data3: 0x4314,
        data4: [0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70],
    };

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoCreateInstance(
            rclsid: *const Guid,
            outer: *mut c_void,
            clsctx: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
    }

    struct ComPtr(*mut c_void);
    impl ComPtr {
        fn null() -> Self { Self(std::ptr::null_mut()) }
        fn vtbl(&self) -> *const *const c_void {
            unsafe { *(self.0 as *const *const *const c_void) }
        }
    }
    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(*self.vtbl().add(2));
                    release(self.0);
                }
            }
        }
    }

    fn hr_ok(hr: i32, step: &str) -> Result<()> {
        if hr < 0 {
            Err(format!("WIC {step} failed (HRESULT 0x{:08X})", hr as u32).into())
        } else {
            Ok(())
        }
    }

    unsafe {
        // COINIT_MULTITHREADED = 0x0; ignore RPC_E_CHANGED_MODE (0x80010106)
        let _ = CoInitializeEx(std::ptr::null_mut(), 0);

        let mut factory = ComPtr::null();
        // CLSCTX_INPROC_SERVER = 1
        hr_ok(
            CoCreateInstance(
                &CLSID_WIC_IMAGING_FACTORY,
                std::ptr::null_mut(),
                1,
                &IID_IWIC_IMAGING_FACTORY,
                &mut factory.0,
            ),
            "CoCreateInstance(WICImagingFactory)",
        )?;

        // IWICImagingFactory::CreateStream (vtable slot 14)
        let mut stream = ComPtr::null();
        let create_stream: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            std::mem::transmute(*factory.vtbl().add(14));
        hr_ok(create_stream(factory.0, &mut stream.0), "CreateStream")?;

        // IWICStream::InitializeFromMemory (vtable slot 16)
        let init_mem: unsafe extern "system" fn(*mut c_void, *const u8, u32) -> i32 =
            std::mem::transmute(*stream.vtbl().add(16));
        hr_ok(
            init_mem(stream.0, bytes.as_ptr(), bytes.len() as u32),
            "InitializeFromMemory",
        )?;

        // IWICImagingFactory::CreateDecoderFromStream (vtable slot 4)
        let mut decoder = ComPtr::null();
        let create_decoder: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const Guid,
            u32,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(*factory.vtbl().add(4));
        // WICDecodeMetadataCacheOnDemand = 0
        hr_ok(
            create_decoder(factory.0, stream.0, std::ptr::null(), 0, &mut decoder.0),
            "CreateDecoderFromStream",
        )?;

        // IWICBitmapDecoder::GetFrame (vtable slot 13)
        let mut frame = ComPtr::null();
        let get_frame: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*decoder.vtbl().add(13));
        hr_ok(get_frame(decoder.0, 0, &mut frame.0), "GetFrame(0)")?;

        // IWICBitmapSource::GetSize (vtable slot 3)
        let mut w = 0u32;
        let mut h = 0u32;
        let get_size: unsafe extern "system" fn(*mut c_void, *mut u32, *mut u32) -> i32 =
            std::mem::transmute(*frame.vtbl().add(3));
        hr_ok(get_size(frame.0, &mut w, &mut h), "GetSize")?;
        if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
            return Err(format!("Unsupported image dimensions: {w}x{h}").into());
        }

        // IWICImagingFactory::CreateFormatConverter (vtable slot 10)
        let mut conv = ComPtr::null();
        let create_conv: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            std::mem::transmute(*factory.vtbl().add(10));
        hr_ok(create_conv(factory.0, &mut conv.0), "CreateFormatConverter")?;

        // IWICFormatConverter::Initialize (vtable slot 8)
        let init_conv: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const Guid,
            u32,
            *mut c_void,
            f64,
            u32,
        ) -> i32 = std::mem::transmute(*conv.vtbl().add(8));
        hr_ok(
            init_conv(conv.0, frame.0, &GUID_PIXEL_24BPP_RGB, 0, std::ptr::null_mut(), 0.0, 0),
            "FormatConverter::Initialize",
        )?;

        // IWICBitmapSource::CopyPixels (vtable slot 7)
        let stride = w.checked_mul(3).ok_or("stride overflow")?;
        let total = (stride as usize).checked_mul(h as usize).ok_or("size overflow")?;
        let mut rgb = vec![0u8; total];
        let copy_pixels: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            u32,
            u32,
            *mut u8,
        ) -> i32 = std::mem::transmute(*conv.vtbl().add(7));
        hr_ok(
            copy_pixels(conv.0, std::ptr::null(), stride, total as u32, rgb.as_mut_ptr()),
            "CopyPixels",
        )?;

        Ok(RgbImage { width: w, height: h, rgb })
    }
}

/// Compute target `(width, height)` aligned to `factor` (e.g. `patch_size * 2 = 32`),
/// keeping aspect ratio within `[min_pixels, max_pixels]`.
pub fn smart_resize_dims(w: u32, h: u32, factor: u32, min_pixels: u32, max_pixels: u32) -> (u32, u32) {
    let f = factor.max(1) as f64;
    let mut tw = ((w as f64 / f).round() * f).max(f);
    let mut th = ((h as f64 / f).round() * f).max(f);
    if tw * th > max_pixels as f64 {
        let beta = ((w as f64 * h as f64) / max_pixels as f64).sqrt();
        tw = ((w as f64 / beta / f).floor() * f).max(f);
        th = ((h as f64 / beta / f).floor() * f).max(f);
    } else if tw * th < min_pixels as f64 {
        let beta = (min_pixels as f64 / (w as f64 * h as f64)).sqrt();
        tw = ((w as f64 * beta / f).ceil() * f).max(f);
        th = ((h as f64 * beta / f).ceil() * f).max(f);
    }
    (tw as u32, th as u32)
}

fn cubic_weight(x: f32) -> f32 {
    let a = -0.5f32;
    let x = x.abs();
    if x <= 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

/// Bicubic resize + channel normalization to CHW FP32 `[3, dst_h, dst_w]`.
pub fn preprocess_chw(
    img: &RgbImage,
    dst_w: u32,
    dst_h: u32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let sw = img.width as usize;
    let sh = img.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0.0f32; 3 * dh * dw];
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;

    for y in 0..dh {
        let sy = (y as f32 + 0.5) * scale_y - 0.5;
        let iy = sy.floor() as isize;
        let wy = [
            cubic_weight(sy - (iy - 1) as f32),
            cubic_weight(sy - iy as f32),
            cubic_weight(sy - (iy + 1) as f32),
            cubic_weight(sy - (iy + 2) as f32),
        ];
        for x in 0..dw {
            let sx = (x as f32 + 0.5) * scale_x - 0.5;
            let ix = sx.floor() as isize;
            let wx = [
                cubic_weight(sx - (ix - 1) as f32),
                cubic_weight(sx - ix as f32),
                cubic_weight(sx - (ix + 1) as f32),
                cubic_weight(sx - (ix + 2) as f32),
            ];
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for ky in 0..4 {
                let yy = (iy + ky as isize - 1).clamp(0, sh as isize - 1) as usize;
                for kx in 0..4 {
                    let xx = (ix + kx as isize - 1).clamp(0, sw as isize - 1) as usize;
                    let w = wy[ky] * wx[kx];
                    wsum += w;
                    let base = (yy * sw + xx) * 3;
                    acc[0] += w * img.rgb[base] as f32;
                    acc[1] += w * img.rgb[base + 1] as f32;
                    acc[2] += w * img.rgb[base + 2] as f32;
                }
            }
            let inv = if wsum.abs() > 1e-6 { 1.0 / (wsum * 255.0) } else { 1.0 / 255.0 };
            for c in 0..3 {
                let v = (acc[c] * inv).clamp(0.0, 1.0);
                out[c * dh * dw + y * dw + x] = (v - mean[c]) / std[c];
            }
        }
    }
    out
}

/// Inkling 2 Mini (`inkling2v`) preprocessor:
/// - Bounds aligned pixel count to `max_pixels` (preserving aspect ratio via Bicubic when exceeded).
/// - Otherwise does NOT resize; pads right/bottom to `align` (`patch_size * n_merge = 40`) with `-1.0f`
///   and normalizes `(px - mean*255) / (std*255)` into CHW FP32 `[3, dst_h, dst_w]`.
pub fn preprocess_inkling2v_chw(
    img: &RgbImage,
    align: u32,
    max_pixels: u32,
    mean: [f32; 3],
    std: [f32; 3],
) -> (Vec<f32>, u32, u32) {
    let a = align.max(1);
    let align_up = |v: u32| ((v + a - 1) / a) * a;
    let aligned_area = (align_up(img.width) as u64) * (align_up(img.height) as u64);
    let resized_holder;
    let src: &RgbImage = if max_pixels > 0 && aligned_area > max_pixels as u64 {
        let (tw, th) = smart_resize_dims(img.width, img.height, a, a * a, max_pixels);
        let sw = img.width as usize;
        let sh = img.height as usize;
        let dw = tw as usize;
        let dh = th as usize;
        let mut rgb = vec![0u8; dw * dh * 3];
        let sx_step = sw as f32 / dw as f32;
        let sy_step = sh as f32 / dh as f32;
        for y in 0..dh {
            let sy = (y as f32 + 0.5) * sy_step - 0.5;
            let iy = sy.floor() as isize;
            let wy = [
                cubic_weight(sy - (iy - 1) as f32),
                cubic_weight(sy - iy as f32),
                cubic_weight(sy - (iy + 1) as f32),
                cubic_weight(sy - (iy + 2) as f32),
            ];
            for x in 0..dw {
                let sx = (x as f32 + 0.5) * sx_step - 0.5;
                let ix = sx.floor() as isize;
                let wx = [
                    cubic_weight(sx - (ix - 1) as f32),
                    cubic_weight(sx - ix as f32),
                    cubic_weight(sx - (ix + 1) as f32),
                    cubic_weight(sx - (ix + 2) as f32),
                ];
                let mut acc = [0.0f32; 3];
                let mut wsum = 0.0f32;
                for ky in 0..4 {
                    let yy = (iy + ky as isize - 1).clamp(0, sh as isize - 1) as usize;
                    for kx in 0..4 {
                        let xx = (ix + kx as isize - 1).clamp(0, sw as isize - 1) as usize;
                        let w = wy[ky] * wx[kx];
                        wsum += w;
                        let base = (yy * sw + xx) * 3;
                        acc[0] += w * img.rgb[base] as f32;
                        acc[1] += w * img.rgb[base + 1] as f32;
                        acc[2] += w * img.rgb[base + 2] as f32;
                    }
                }
                let inv = if wsum.abs() > 1e-6 { 1.0 / wsum } else { 1.0 };
                let dst = (y * dw + x) * 3;
                for c in 0..3 {
                    rgb[dst + c] = (acc[c] * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        resized_holder = RgbImage { width: tw, height: th, rgb };
        &resized_holder
    } else {
        img
    };

    let dst_w = align_up(src.width);
    let dst_h = align_up(src.height);
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sw = src.width as usize;
    let sh = src.height as usize;
    let mut out = vec![0.0f32; 3 * dw * dh];
    let m255 = [mean[0] * 255.0, mean[1] * 255.0, mean[2] * 255.0];
    let inv_s255 = [1.0 / (std[0] * 255.0), 1.0 / (std[1] * 255.0), 1.0 / (std[2] * 255.0)];
    let pad_norm = [
        (-1.0 - m255[0]) * inv_s255[0],
        (-1.0 - m255[1]) * inv_s255[1],
        (-1.0 - m255[2]) * inv_s255[2],
    ];
    for c in 0..3 {
        let plane = &mut out[c * dw * dh..(c + 1) * dw * dh];
        plane.fill(pad_norm[c]);
        for y in 0..sh {
            let row_off = y * dw;
            for x in 0..sw {
                let px = src.rgb[(y * sw + x) * 3 + c] as f32;
                plane[row_off + x] = (px - m255[c]) * inv_s255[c];
            }
        }
    }
    (out, dst_w, dst_h)
}

/// Muse Glimmer 1.5 aspect-ratio-preserving target grid size (`mtmd-image.cpp:2091`).
/// Returns `(target_w, target_h)` as exact multiples of `patch_hw = patch_size * n_merge`.
pub fn muse_glimmer_target_dims(w: u32, h: u32, patch_hw: u32, max_tokens: u32) -> (u32, u32) {
    let phw = patch_hw.max(1) as f64;
    let max_t = max_tokens.max(1) as f64;
    let mut i_nph = h as f64 / phw;
    let mut i_npw = w as f64 / phw;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_t {
        i_nph = (max_t / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as i32, i_nph.ceil() as i32];
    let ws = [i_npw.floor() as i32, i_npw.ceil() as i32];
    let target_ar = h as f64 / (w.max(1) as f64);
    let mut best_nph = -1i32;
    let mut best_npw = -1i32;
    let mut best_d = 0.0f64;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || (nph as i64) * (npw as i64) > max_tokens as i64 {
                continue;
            }
            let d = ((nph as f64) / (npw as f64) - target_ar).abs();
            let n_tok = nph * npw;
            let best_tok = best_nph * best_npw;
            if best_nph < 0 || d < best_d || (d == best_d && n_tok > best_tok) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    let final_h = best_nph.max(1) as u32 * patch_hw.max(1);
    let final_w = best_npw.max(1) as u32 * patch_hw.max(1);
    (final_w, final_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_2x2_bmp() -> Vec<u8> {
        // Minimal 24-bit 2x2 BMP (red, green / blue, white)
        let mut b = vec![0u8; 54 + 16];
        b[0..2].copy_from_slice(b"BM");
        b[2..6].copy_from_slice(&(70u32).to_le_bytes());
        b[10..14].copy_from_slice(&(54u32).to_le_bytes());
        b[14..18].copy_from_slice(&(40u32).to_le_bytes());
        b[18..22].copy_from_slice(&(2i32).to_le_bytes());
        b[22..26].copy_from_slice(&(-2i32).to_le_bytes()); // top-down
        b[26..28].copy_from_slice(&(1u16).to_le_bytes());
        b[28..30].copy_from_slice(&(24u16).to_le_bytes());
        // Row 0 (BGR): red=(0,0,255), green=(0,255,0), pad 2
        b[54..60].copy_from_slice(&[0, 0, 255, 0, 255, 0]);
        // Row 1 (BGR): blue=(255,0,0), white=(255,255,255), pad 2
        b[62..68].copy_from_slice(&[255, 0, 0, 255, 255, 255]);
        b
    }

    #[test]
    fn base64_and_wic_bmp_decode_and_preprocess() {
        let bmp = make_2x2_bmp();
        let img = decode_image_bytes(&bmp).expect("WIC BMP decode");
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(&img.rgb[0..3], &[255, 0, 0]);
        assert_eq!(&img.rgb[3..6], &[0, 255, 0]);
        assert_eq!(&img.rgb[6..9], &[0, 0, 255]);
        assert_eq!(&img.rgb[9..12], &[255, 255, 255]);

        let (dw, dh) = smart_resize_dims(1920, 1080, 32, 32 * 32, 768 * 768);
        assert_eq!(dw % 32, 0);
        assert_eq!(dh % 32, 0);
        assert!(dw * dh <= 768 * 768);

        let chw = preprocess_chw(&img, 32, 32, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
        assert_eq!(chw.len(), 3 * 32 * 32);
        assert!(chw.iter().all(|v| v.is_finite() && *v >= -1.01 && *v <= 1.01));

        assert!(decode_data_url("https://example.com/a.png").is_err());
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
    }
}
