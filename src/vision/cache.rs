//! Zero-dependency Host RAM LRU cache for encoded vision features (`EncodedImage`).
//! Uses 0 B of GPU VRAM and eliminates redundant WIC decoding + ViT encoding on
//! multi-turn re-questions that resend the same `image_url`.
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use super::image::Result;
use super::qwen3vl::EncodedImage;

const MAX_CACHE_ENTRIES: usize = 16;

struct CacheEntry {
    key: (u64, u64),
    value: EncodedImage,
}

static CACHE: OnceLock<Mutex<VecDeque<CacheEntry>>> = OnceLock::new();

fn hash128(tag: &str, data: &[u8]) -> (u64, u64) {
    // Two independent 64-bit FNV-1a / SplitMix accumulators (zero external crates).
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    let mix = |h1: &mut u64, h2: &mut u64, b: u8| {
        *h1 ^= b as u64;
        *h1 = h1.wrapping_mul(0x100000001b3);
        *h2 = h2.wrapping_add((b as u64).wrapping_mul(0x9e3779b97f4a7c15)).rotate_left(13);
        *h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9);
    };
    for &b in tag.as_bytes() {
        mix(&mut h1, &mut h2, b);
    }
    mix(&mut h1, &mut h2, 0xff);
    for &b in &(data.len() as u64).to_le_bytes() {
        mix(&mut h1, &mut h2, b);
    }
    for &b in data {
        mix(&mut h1, &mut h2, b);
    }
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51afd7ed558ccd);
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 30;
    h2 = h2.wrapping_mul(0x94d049bb133111eb);
    h2 ^= h2 >> 31;
    (h1, h2)
}

pub fn hash_bytes(tag: &str, data: &[u8]) -> (u64, u64) {
    hash128(tag, data)
}

/// Compute a collision-resistant 64-bit multimodal prefix key from each image's
/// `(start_pos, token_count, content_hash128)`. Returns `0` for text-only prompts
/// and is guaranteed non-zero whenever at least one image is present.
pub fn mm_key(entries: &[(usize, usize, (u64, u64))]) -> u64 {
    if entries.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    let mix_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        *h ^= *h >> 31;
    };
    mix_u64(&mut h, entries.len() as u64);
    for &(pos, count, (h1, h2)) in entries {
        mix_u64(&mut h, pos as u64);
        mix_u64(&mut h, count as u64);
        mix_u64(&mut h, h1);
        mix_u64(&mut h, h2);
    }
    if h == 0 { 1 } else { h }
}

/// Look up an already-encoded image by `(model_tag, raw_image_bytes)` or compute & cache it.
pub fn get_or_encode<F>(tag: &str, raw_bytes: &[u8], encode: F) -> Result<EncodedImage>
where
    F: FnOnce() -> Result<EncodedImage>,
{
    let key = hash128(tag, raw_bytes);
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_CACHE_ENTRIES)));
    {
        let mut guard = cache.lock().unwrap();
        if let Some(pos) = guard.iter().position(|e| e.key == key) {
            let entry = guard.remove(pos).unwrap();
            let cloned = entry.value.clone();
            guard.push_front(entry);
            return Ok(cloned);
        }
    }
    let encoded = encode()?;
    {
        let mut guard = cache.lock().unwrap();
        if let Some(pos) = guard.iter().position(|e| e.key == key) {
            guard.remove(pos);
        }
        guard.push_front(CacheEntry {
            key,
            value: encoded.clone(),
        });
        while guard.len() > MAX_CACHE_ENTRIES {
            guard.pop_back();
        }
    }
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_cache_hits_and_isolates_by_tag() {
        let mut calls = 0usize;
        let a = get_or_encode("test_model_a", b"img1", || {
            calls += 1;
            Ok(EncodedImage { grid_t: 1, grid_h: 2, grid_w: 2, embeds: vec![1.0; 4] })
        }).unwrap();
        let b = get_or_encode("test_model_a", b"img1", || {
            calls += 1;
            Ok(EncodedImage { grid_t: 1, grid_h: 2, grid_w: 2, embeds: vec![9.0; 4] })
        }).unwrap();
        assert_eq!(calls, 1);
        assert_eq!(a.embeds, b.embeds);

        let c = get_or_encode("test_model_b", b"img1", || {
            calls += 1;
            Ok(EncodedImage { grid_t: 1, grid_h: 3, grid_w: 3, embeds: vec![2.0; 9] })
        }).unwrap();
        assert_eq!(calls, 2);
        assert_eq!(c.grid_h, 3);

        assert_eq!(mm_key(&[]), 0);
        let h1 = hash_bytes("t", b"image_a");
        let h2 = hash_bytes("t", b"image_b");
        let k1 = mm_key(&[(10, 64, h1)]);
        let k2 = mm_key(&[(10, 64, h2)]);
        let k3 = mm_key(&[(12, 64, h1)]);
        assert_ne!(k1, 0);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
    }
}
