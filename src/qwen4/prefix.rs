//! Single worker, live GPU prefix + pre-generation checkpoint + multi-slot Host RAM pool.
//! KV and raw/pooled Indexer keys are append-only. Mutable recurrence/conv tails
//! and draft hc_carry are snapshotted per slot; PLE n-grams use the new prompt IDs.
use super::{DeviceBuffer, QwenHip, Result};

#[derive(Default)]
pub(super) struct Prefix {
    pub consumed: Vec<u32>,
    pub checkpoint: usize,
}

#[derive(Debug, PartialEq)]
pub(super) enum Resume {
    Reset,
    Live(usize),
    Restore(usize),
}

impl Prefix {
    // Invalidate before touching state. An early return, cancellation or
    // failed copy cannot publish a partially overwritten cache.
    #[cfg(test)]
    pub fn begin(&mut self, prompt: &[u32]) -> Resume {
        let old = std::mem::take(self);
        Self::match_tokens(&old.consumed, old.checkpoint, prompt)
    }

    pub fn match_tokens(consumed: &[u32], checkpoint: usize, prompt: &[u32]) -> Resume {
        let n = consumed.len();
        // Always evaluate at least the last input to produce fresh logits.
        if n > 0 && n < prompt.len() && prompt.starts_with(consumed) {
            Resume::Live(n)
        } else if checkpoint > 0
            && checkpoint < prompt.len()
            && checkpoint <= n
            && prompt.starts_with(&consumed[..checkpoint])
        {
            Resume::Restore(checkpoint)
        } else {
            Resume::Reset
        }
    }

    pub fn publish(&mut self, history: &[u32], prompt_len: usize) {
        // The final predicted ID (possibly EOS) was never fed back in.
        self.consumed.clear();
        self.consumed.extend_from_slice(&history[..history.len() - 1]);
        self.checkpoint = prompt_len - 1;
    }
}

pub(super) struct Snapshot<'a> {
    buffers: Vec<&'a DeviceBuffer>,
    saved: DeviceBuffer,
    total_bytes: usize,
}

impl<'a> Snapshot<'a> {
    pub fn new(hip: &QwenHip, buffers: Vec<&'a DeviceBuffer>) -> Result<Self> {
        let total_bytes = buffers.iter().map(|b| b.len()).sum();
        let saved = hip.alloc(total_bytes)?;
        Ok(Self { buffers, saved, total_bytes })
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn transfer(&self, hip: &QwenHip, restore: bool) -> Result<()> {
        let mut offset = 0;
        for buf in &self.buffers {
            let at = self.saved.offset(offset);
            let (dst, src) = if restore { (buf.ptr(), at) } else { (at, buf.ptr()) };
            // Disjoint device allocations owned for the worker lifetime.
            // Save, restore and model kernels are ordered by the same stream.
            let rc = unsafe { (hip.api.memcpy_async)(dst, src, buf.len(), 3, hip.stream) };
            if rc != 0 {
                return Err(format!("Qwen4 checkpoint D2D error {rc}").into());
            }
            offset += buf.len();
        }
        Ok(())
    }

    pub fn d2h_live(&self, hip: &QwenHip) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.total_bytes];
        let mut offset = 0;
        for buf in &self.buffers {
            let len = buf.len();
            hip.copy_d2h_sync(&mut out[offset..offset + len], buf.ptr())?;
            offset += len;
        }
        Ok(out)
    }

    pub fn d2h_checkpoint(&self, hip: &QwenHip) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.total_bytes];
        hip.copy_d2h_sync(&mut out, self.saved.ptr())?;
        Ok(out)
    }

    pub fn h2d_live(&self, hip: &QwenHip, data: &[u8]) -> Result<()> {
        if data.len() != self.total_bytes {
            return Err(format!(
                "Qwen4 prefix mutable size mismatch: {} vs {}",
                data.len(),
                self.total_bytes
            )
            .into());
        }
        let mut offset = 0;
        for buf in &self.buffers {
            let len = buf.len();
            hip.copy_h2d_sync(buf.ptr(), &data[offset..offset + len])?;
            offset += len;
        }
        Ok(())
    }
}

/// Descriptor for an append-only GPU buffer (KV cache or Indexer raw/pool) whose valid
/// byte prefix is determined by the sequence length `n`.
pub(super) struct KvRegion<'a> {
    pub buf: &'a DeviceBuffer,
    pub bytes_per_unit: usize,
    pub unit_div: usize,
}

impl<'a> KvRegion<'a> {
    pub fn byte_len(&self, tokens: usize) -> usize {
        let units = if self.unit_div <= 1 {
            tokens
        } else {
            tokens.div_ceil(self.unit_div)
        };
        (units * self.bytes_per_unit).min(self.buf.len())
    }
}

pub(super) struct ParkedSlot {
    pub tokens: Vec<u32>,
    pub checkpoint: usize,
    pub live_mutable: Vec<u8>,
    pub checkpoint_mutable: Option<Vec<u8>>,
    pub kv_slices: Vec<Vec<u8>>,
    pub live_dflash: Option<(Vec<u8>, usize)>,
    pub last_used: u64,
}

impl ParkedSlot {
    pub fn bytes(&self) -> usize {
        self.live_mutable.len()
            + self.checkpoint_mutable.as_ref().map_or(0, Vec::len)
            + self.kv_slices.iter().map(Vec::len).sum::<usize>()
            + self.live_dflash.as_ref().map_or(0, |(buf, _)| buf.len())
    }
}

pub(super) struct PrefixPool {
    max_slots: usize,
    ram_budget_bytes: usize,
    clock: u64,
    pub active: Prefix,
    parked: Vec<ParkedSlot>,
}

impl PrefixPool {
    pub fn from_env(enabled: bool) -> Self {
        let max_slots = if !enabled {
            1
        } else {
            std::env::var("QWEN4_PREFIX_SLOTS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 8)
        };
        let ram_mib = std::env::var("QWEN4_PREFIX_RAM_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2048)
            .clamp(128, 16384);
        Self {
            max_slots,
            ram_budget_bytes: ram_mib * 1024 * 1024,
            clock: 0,
            active: Prefix::default(),
            parked: Vec::new(),
        }
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn ram_budget_mib(&self) -> usize {
        self.ram_budget_bytes / (1024 * 1024)
    }

    fn used_ram_bytes(&self) -> usize {
        self.parked.iter().map(ParkedSlot::bytes).sum()
    }

    fn take_best_parked(&mut self, prompt: &[u32]) -> Option<(ParkedSlot, usize, bool)> {
        let mut best: Option<(usize, usize, bool)> = None;
        for (i, slot) in self.parked.iter().enumerate() {
            let cand = match Prefix::match_tokens(&slot.tokens, slot.checkpoint, prompt) {
                Resume::Live(len) => Some((len, false)),
                Resume::Restore(len) if slot.checkpoint_mutable.is_some() => Some((len, true)),
                _ => None,
            };
            if let Some((len, use_cp)) = cand {
                let better = match best {
                    None => true,
                    Some((_, best_len, best_cp)) => {
                        len > best_len || (len == best_len && !use_cp && best_cp)
                    }
                };
                if better {
                    best = Some((i, len, use_cp));
                }
            }
        }
        best.map(|(idx, len, use_cp)| (self.parked.swap_remove(idx), len, use_cp))
    }

    fn evict_for(&mut self, incoming_bytes: usize) -> bool {
        let max_parked = self.max_slots.saturating_sub(1);
        if max_parked == 0 || incoming_bytes > self.ram_budget_bytes {
            return false;
        }
        while self.parked.len() >= max_parked
            || self.used_ram_bytes() + incoming_bytes > self.ram_budget_bytes
        {
            let Some((lru_idx, _)) = self
                .parked
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
            else {
                break;
            };
            self.parked.swap_remove(lru_idx);
        }
        self.parked.len() < max_parked
            && self.used_ram_bytes() + incoming_bytes <= self.ram_budget_bytes
    }

    fn park_active(
        &mut self,
        old: Prefix,
        hip: &QwenHip,
        snapshot: &Snapshot<'_>,
        kv_regions: &[KvRegion<'_>],
        dflash: Option<(&DeviceBuffer, usize)>,
    ) -> Result<()> {
        let n = old.consumed.len();
        if n == 0 || self.max_slots <= 1 {
            return Ok(());
        }
        let save_cp = old.checkpoint > 0 && old.checkpoint < n;
        let mut_bytes = snapshot.total_bytes() * if save_cp { 2 } else { 1 };
        let kv_bytes: usize = kv_regions.iter().map(|r| r.byte_len(n)).sum();
        let df_bytes = dflash.map_or(0, |(buf, _)| buf.len());
        let needed = mut_bytes + kv_bytes + df_bytes;
        if !self.evict_for(needed) {
            return Ok(());
        }
        hip.sync()?;
        let live_mutable = snapshot.d2h_live(hip)?;
        let checkpoint_mutable = if save_cp {
            Some(snapshot.d2h_checkpoint(hip)?)
        } else {
            None
        };
        let mut kv_slices = Vec::with_capacity(kv_regions.len());
        for region in kv_regions {
            let len = region.byte_len(n);
            let mut host = vec![0u8; len];
            if len > 0 {
                hip.copy_d2h_sync(&mut host, region.buf.ptr())?;
            }
            kv_slices.push(host);
        }
        let live_dflash = if let Some((ring, df_len)) = dflash {
            let mut host = vec![0u8; ring.len()];
            if !host.is_empty() {
                hip.copy_d2h_sync(&mut host, ring.ptr())?;
            }
            Some((host, df_len))
        } else {
            None
        };
        self.clock += 1;
        self.parked.push(ParkedSlot {
            tokens: old.consumed,
            checkpoint: old.checkpoint,
            live_mutable,
            checkpoint_mutable,
            kv_slices,
            live_dflash,
            last_used: self.clock,
        });
        Ok(())
    }

    /// Begin a new request: returns `cache_n` (number of prompt tokens already valid on GPU).
    /// Handles live GPU reuse, GPU checkpoint restore, and Host RAM park/restore seamlessly.
    /// Synchronizes optional DFlash 2 KV ring & position (`dflash`) on rewind, park/restore, and reset.
    pub fn begin(
        &mut self,
        prompt: &[u32],
        hip: &QwenHip,
        snapshot: Option<&Snapshot<'_>>,
        kv_regions: &[KvRegion<'_>],
        mut dflash: Option<(&DeviceBuffer, &mut usize)>,
    ) -> Result<usize> {
        let old = std::mem::take(&mut self.active);
        match Prefix::match_tokens(&old.consumed, old.checkpoint, prompt) {
            Resume::Live(n) => return Ok(n),
            Resume::Restore(c) => {
                snapshot
                    .ok_or("missing Qwen4 checkpoint")?
                    .transfer(hip, true)?;
                // Post-checkpoint decode overwrote the DFlash ring; reset cleanly so fresh
                // post-checkpoint target features populate it without stale KV drift.
                if let Some((_, df_len)) = dflash.as_mut() {
                    **df_len = 0;
                }
                return Ok(c);
            }
            Resume::Reset => {}
        }

        let Some(snap) = snapshot else {
            if let Some((_, df_len)) = dflash.as_mut() {
                **df_len = 0;
            }
            return Ok(0);
        };
        if self.max_slots <= 1 {
            if let Some((_, df_len)) = dflash.as_mut() {
                **df_len = 0;
            }
            return Ok(0);
        }

        // 1. Pop best matching parked slot BEFORE parking `old`, so `old` never evicts it.
        let hit = self.take_best_parked(prompt);

        // 2. Park the current live GPU session into Host RAM while GPU still holds it intact.
        if !old.consumed.is_empty() {
            let df_snap = dflash.as_ref().map(|(ring, df_len)| (*ring, **df_len));
            self.park_active(old, hip, snap, kv_regions, df_snap)?;
        }

        // 3. Restore matching parked slot from Host RAM to GPU.
        if let Some((slot, match_len, use_cp)) = hit {
            let mut_data = if use_cp {
                slot.checkpoint_mutable
                    .as_deref()
                    .ok_or("missing parked checkpoint state")?
            } else {
                slot.live_mutable.as_slice()
            };
            snap.h2d_live(hip, mut_data)?;
            if slot.kv_slices.len() != kv_regions.len() {
                return Err("Qwen4 parked KV region count mismatch".into());
            }
            for (region, data) in kv_regions.iter().zip(&slot.kv_slices) {
                let restore_len = region.byte_len(match_len).min(data.len());
                if restore_len > 0 {
                    hip.copy_h2d_sync(region.buf.ptr(), &data[..restore_len])?;
                }
            }
            if let Some((ring, df_len)) = dflash.as_mut() {
                if !use_cp {
                    if let Some((ref df_data, saved_len)) = slot.live_dflash {
                        if df_data.len() == ring.len() {
                            if !df_data.is_empty() {
                                hip.copy_h2d_sync(ring.ptr(), df_data)?;
                            }
                            **df_len = saved_len;
                        } else {
                            **df_len = 0;
                        }
                    } else {
                        **df_len = 0;
                    }
                } else {
                    **df_len = 0;
                }
            }
            return Ok(match_len);
        }

        if let Some((_, df_len)) = dflash.as_mut() {
            **df_len = 0;
        }
        Ok(0)
    }

    pub fn publish(&mut self, history: &[u32], prompt_len: usize) {
        self.active.publish(history, prompt_len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_requires_exact_prefix_and_a_fresh_input() {
        let mut p = Prefix::default();
        for (next, expected) in [
            (&[1, 2, 3, 4, 9][..], Resume::Live(4)),
            (&[1, 2, 3, 4], Resume::Restore(2)),
            (&[1, 2, 3], Resume::Restore(2)),
            (&[1, 2, 7], Resume::Restore(2)),
            (&[1, 2], Resume::Reset),
            (&[1, 9, 3, 4, 5], Resume::Reset),
        ] {
            p.publish(&[1, 2, 3, 4, 5], 3);
            assert_eq!(p.begin(next), expected);
            // Failed/cancelled calls never publish.
            assert_eq!(p.begin(next), Resume::Reset);
        }
    }

    #[test]
    fn pool_selects_longest_match_and_evicts_lru_by_ram_budget() {
        let mut pool = PrefixPool {
            max_slots: 3, // 1 live + up to 2 parked
            ram_budget_bytes: 100,
            clock: 0,
            active: Prefix::default(),
            parked: Vec::new(),
        };
        let make_slot = |tokens: Vec<u32>, cp: usize, sz: usize, ts: u64| ParkedSlot {
            tokens,
            checkpoint: cp,
            live_mutable: vec![0u8; sz],
            checkpoint_mutable: (cp > 0).then(|| vec![0u8; 4]),
            kv_slices: Vec::new(),
            live_dflash: None,
            last_used: ts,
        };
        // Park 2 slots: slot A (40B, older) and slot B (40B, newer).
        pool.parked.push(make_slot(vec![1, 2, 3, 4], 2, 36, 1));
        pool.parked.push(make_slot(vec![10, 20, 30], 0, 40, 2));
        assert_eq!(pool.used_ram_bytes(), 80);

        // Match slot A via checkpoint (simulating <think> stripped on Turn 2).
        let (slot, len, use_cp) = pool.take_best_parked(&[1, 2, 99]).unwrap();
        assert_eq!(len, 2);
        assert!(use_cp);
        assert_eq!(slot.tokens, vec![1, 2, 3, 4]);

        // Re-insert A (ts=3) and verify LRU eviction when incoming needs 70B.
        pool.parked.push(make_slot(vec![1, 2, 3, 4], 2, 36, 3));
        assert!(pool.evict_for(60)); // evicts slot B (ts=2, 40B), keeps slot A (40B) -> 40+60<=100
        assert_eq!(pool.parked.len(), 1);
        assert_eq!(pool.parked[0].tokens, vec![1, 2, 3, 4]);

        // Oversized slot (> budget) is rejected without crashing.
        assert!(!pool.evict_for(200));

        // Parked slot RAM accounting includes DFlash ring bytes.
        let mut with_df = make_slot(vec![1, 2], 0, 10, 4);
        with_df.live_dflash = Some((vec![0u8; 24], 42));
        assert_eq!(with_df.bytes(), 34);
    }
}
