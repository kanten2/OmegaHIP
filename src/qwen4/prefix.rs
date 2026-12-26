//! Single worker, live GPU prefix + pre-generation checkpoint + multi-slot Host RAM pool.
//! KV and raw/pooled Indexer keys are append-only. Mutable recurrence/conv tails
//! and draft hc_carry are snapshotted per slot; PLE n-grams use the new prompt IDs.
use super::{DeviceBuffer, QwenHip, Result};
use crate::kv_disk_cache::{DiskKvEntry, KvDiskCache};
use crate::qwen35::hip_ctx::PinnedBytes;
use std::ffi::c_void;
use std::time::Instant;

#[derive(Default)]
pub(super) struct Prefix {
    pub consumed: Vec<u32>,
    pub checkpoint: usize,
    pub mm_key: u64,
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

    pub fn publish_mm(&mut self, history: &[u32], prompt_len: usize, mm_key: u64) {
        self.publish(history, prompt_len);
        self.mm_key = mm_key;
    }

    #[allow(dead_code)]
    pub fn publish(&mut self, history: &[u32], prompt_len: usize) {
        // The final predicted ID (possibly EOS) was never fed back in.
        self.consumed.clear();
        self.consumed.extend_from_slice(&history[..history.len() - 1]);
        self.checkpoint = prompt_len - 1;
        self.mm_key = 0;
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
}

/// Backing host memory for a parked prefix slot: either a single contiguous pinned slab
/// (for zero-copy direct async DMA) or pageable host RAM (for overflow / demoted slots).
pub(super) enum SlotStorage {
    Pinned { buf: PinnedBytes, len: usize },
    Pageable(Vec<u8>),
    #[cfg(test)]
    MockPinned(Vec<u8>),
}

impl SlotStorage {
    pub fn len(&self) -> usize {
        match self {
            Self::Pinned { len, .. } => *len,
            Self::Pageable(v) => v.len(),
            #[cfg(test)]
            Self::MockPinned(v) => v.len(),
        }
    }

    pub fn is_pinned(&self) -> bool {
        match self {
            Self::Pinned { .. } => true,
            Self::Pageable(_) => false,
            #[cfg(test)]
            Self::MockPinned(_) => true,
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned { buf, len } => &buf.as_slice()[..*len],
            Self::Pageable(v) => v.as_slice(),
            #[cfg(test)]
            Self::MockPinned(v) => v.as_slice(),
        }
    }

    pub fn demote_to_pageable(&mut self) {
        if !self.is_pinned() {
            return;
        }
        let copied = self.as_slice().to_vec();
        *self = Self::Pageable(copied);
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
    pub mm_key: u64,
    pub storage: SlotStorage,
    pub live_mut_len: usize,
    pub cp_mut_len: usize,
    pub kv_lens: Vec<usize>,
    pub live_dflash: Option<(usize, usize)>,
    pub last_used: u64,
}

impl ParkedSlot {
    pub fn bytes(&self) -> usize {
        self.storage.len()
    }

    pub fn is_pinned(&self) -> bool {
        self.storage.is_pinned()
    }

    pub fn has_checkpoint(&self) -> bool {
        self.cp_mut_len > 0
    }

    pub fn kv_offset(&self) -> usize {
        self.live_mut_len + self.cp_mut_len
    }

    pub fn to_disk_entry(&self) -> DiskKvEntry {
        let raw = self.storage.as_slice();
        let live_mutable = raw[..self.live_mut_len].to_vec();
        let checkpoint_mutable = if self.cp_mut_len > 0 {
            Some(raw[self.live_mut_len..self.live_mut_len + self.cp_mut_len].to_vec())
        } else {
            None
        };
        let mut off = self.kv_offset();
        let mut kv_slices = Vec::with_capacity(self.kv_lens.len());
        for &len in &self.kv_lens {
            kv_slices.push(raw[off..off + len].to_vec());
            off += len;
        }
        let live_dflash = self
            .live_dflash
            .map(|(byte_len, saved_len)| (raw[off..off + byte_len].to_vec(), saved_len));
        DiskKvEntry {
            tokens: self.tokens.clone(),
            checkpoint: self.checkpoint,
            live_mutable,
            checkpoint_mutable,
            kv_slices,
            live_dflash,
        }
    }
}

pub(super) struct PrefixPool {
    max_slots: usize,
    ram_budget_bytes: usize,
    pinned_budget_bytes: usize,
    clock: u64,
    pub active: Prefix,
    parked: Vec<ParkedSlot>,
    disk: Option<KvDiskCache>,
    last_disk_tokens: Vec<u32>,
}

impl PrefixPool {
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn from_env(enabled: bool) -> Self {
        Self::from_env_with_disk(enabled, None)
    }

    pub fn from_env_with_disk(enabled: bool, disk: Option<KvDiskCache>) -> Self {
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
        let pinned_mib = if !enabled || !QwenHip::pinned_kv_enabled() {
            0
        } else {
            std::env::var("OMEGA_PINNED_KV_MIB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(512)
                .min(ram_mib)
                .min(4096)
        };
        Self {
            max_slots,
            ram_budget_bytes: ram_mib * 1024 * 1024,
            pinned_budget_bytes: pinned_mib * 1024 * 1024,
            clock: 0,
            active: Prefix::default(),
            parked: Vec::new(),
            disk: if enabled { disk } else { None },
            last_disk_tokens: Vec::new(),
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

    fn used_pinned_bytes(&self) -> usize {
        self.parked
            .iter()
            .filter(|s| s.is_pinned())
            .map(ParkedSlot::bytes)
            .sum()
    }

    /// Demote oldest pinned parked slots to pageable Host RAM until `incoming_bytes` (+ any
    /// temporarily popped `extra_reserved` pinned slab) fits within `pinned_budget_bytes`.
    #[cfg(test)]
    fn reserve_pinned_budget(&mut self, incoming_bytes: usize) -> bool {
        self.reserve_pinned_budget_with_reserved(incoming_bytes, 0)
    }

    fn reserve_pinned_budget_with_reserved(&mut self, incoming_bytes: usize, extra_reserved: usize) -> bool {
        if self.pinned_budget_bytes == 0
            || incoming_bytes == 0
            || incoming_bytes.saturating_add(extra_reserved) > self.pinned_budget_bytes
        {
            return false;
        }
        while self.used_pinned_bytes().saturating_add(extra_reserved).saturating_add(incoming_bytes)
            > self.pinned_budget_bytes
        {
            let Some((lru_idx, _)) = self
                .parked
                .iter()
                .enumerate()
                .filter(|(_, s)| s.is_pinned())
                .min_by_key(|(_, s)| s.last_used)
            else {
                break;
            };
            self.parked[lru_idx].storage.demote_to_pageable();
        }
        self.used_pinned_bytes().saturating_add(extra_reserved).saturating_add(incoming_bytes)
            <= self.pinned_budget_bytes
    }

    fn take_best_parked(&mut self, prompt: &[u32], mm_key: u64) -> Option<(ParkedSlot, usize, bool)> {
        let mut best: Option<(usize, usize, bool)> = None;
        for (i, slot) in self.parked.iter().enumerate() {
            if slot.mm_key != mm_key {
                continue;
            }
            let cand = match Prefix::match_tokens(&slot.tokens, slot.checkpoint, prompt) {
                Resume::Live(len) => Some((len, false)),
                Resume::Restore(len) if slot.has_checkpoint() => Some((len, true)),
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

    /// Clear the active slot metadata when live GPU KV/DeltaNet/PLE state is overwritten
    /// by a non-cacheable multimodal request.
    #[allow(dead_code)]
    pub fn invalidate_active(&mut self) {
        self.active.consumed.clear();
        self.active.checkpoint = 0;
        self.active.mm_key = 0;
    }

    fn capture_slot(
        old: Prefix,
        hip: &QwenHip,
        snapshot: &Snapshot<'_>,
        kv_regions: &[KvRegion<'_>],
        dflash: Option<(&DeviceBuffer, usize)>,
        try_pinned: bool,
    ) -> Result<ParkedSlot> {
        let n = old.consumed.len();
        let save_cp = old.checkpoint > 0 && old.checkpoint < n;
        let live_mut_len = snapshot.total_bytes();
        let cp_mut_len = if save_cp { live_mut_len } else { 0 };
        let kv_lens: Vec<usize> = kv_regions.iter().map(|r| r.byte_len(n)).collect();
        let kv_total: usize = kv_lens.iter().sum();
        let live_dflash = dflash.map(|(ring, df_len)| (ring.len(), df_len));
        let df_bytes = live_dflash.map_or(0, |(b, _)| b);
        let total_bytes = live_mut_len + cp_mut_len + kv_total + df_bytes;

        hip.sync()?;

        // Try direct-pinned single slab when within pinned budget; fall back to pageable
        // double-buffered staging if disabled or if OS declines page-locked allocation.
        let pinned_opt = if try_pinned && total_bytes > 0 && QwenHip::pinned_kv_enabled() {
            hip.pinned_bytes(total_bytes).ok()
        } else {
            None
        };

        let storage = if let Some(mut pb) = pinned_opt {
            let base = pb.as_mut_ptr().cast::<u8>();
            let mut ops: Vec<(*mut c_void, *const c_void, usize)> =
                Vec::with_capacity(snapshot.buffers.len() + 1 + kv_regions.len() + 1);
            let mut off = 0usize;
            for buf in &snapshot.buffers {
                let len = buf.len();
                if len > 0 {
                    ops.push((unsafe { base.add(off).cast() }, buf.ptr().cast_const(), len));
                    off += len;
                }
            }
            if save_cp && cp_mut_len > 0 {
                ops.push((unsafe { base.add(off).cast() }, snapshot.saved.ptr().cast_const(), cp_mut_len));
                off += cp_mut_len;
            }
            for (region, &len) in kv_regions.iter().zip(&kv_lens) {
                if len > 0 {
                    ops.push((unsafe { base.add(off).cast() }, region.buf.ptr().cast_const(), len));
                    off += len;
                }
            }
            if let Some((ring, _)) = dflash {
                let len = ring.len();
                if len > 0 {
                    ops.push((unsafe { base.add(off).cast() }, ring.ptr().cast_const(), len));
                }
            }
            hip.copy_d2h_pinned_direct(&ops)?;
            SlotStorage::Pinned { buf: pb, len: total_bytes }
        } else {
            let mut slab = vec![0u8; total_bytes];
            let mut ops: Vec<(*mut c_void, &mut [u8])> =
                Vec::with_capacity(snapshot.buffers.len() + 1 + kv_regions.len() + 1);
            let mut rem = slab.as_mut_slice();
            for buf in &snapshot.buffers {
                let (head, tail) = rem.split_at_mut(buf.len());
                if !head.is_empty() {
                    ops.push((buf.ptr(), head));
                }
                rem = tail;
            }
            if save_cp {
                let (head, tail) = rem.split_at_mut(cp_mut_len);
                if !head.is_empty() {
                    ops.push((snapshot.saved.ptr(), head));
                }
                rem = tail;
            }
            for (region, &len) in kv_regions.iter().zip(&kv_lens) {
                let (head, tail) = rem.split_at_mut(len);
                if !head.is_empty() {
                    ops.push((region.buf.ptr(), head));
                }
                rem = tail;
            }
            if let Some((ring, _)) = dflash {
                let (head, _tail) = rem.split_at_mut(ring.len());
                if !head.is_empty() {
                    ops.push((ring.ptr(), head));
                }
            }
            hip.copy_d2h_batched(&mut ops)?;
            SlotStorage::Pageable(slab)
        };

        Ok(ParkedSlot {
            tokens: old.consumed,
            checkpoint: old.checkpoint,
            mm_key: old.mm_key,
            storage,
            live_mut_len,
            cp_mut_len,
            kv_lens,
            live_dflash,
            last_used: 0,
        })
    }

    fn persist_slot_to_disk(&self, slot: &ParkedSlot) {
        if slot.mm_key != 0 {
            return;
        }
        let Some(disk) = &self.disk else { return };
        if slot.tokens.len() < disk.min_tokens() {
            return;
        }
        let t0 = Instant::now();
        let entry = slot.to_disk_entry();
        match disk.save(&entry) {
            Ok(()) => eprintln!(
                "Qwen4 disk KV saved: {} tokens ({:.1} MiB) in {:.1} ms",
                slot.tokens.len(),
                slot.bytes() as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64() * 1000.0
            ),
            Err(e) => eprintln!("Qwen4 disk KV save skipped: {e}"),
        }
    }

    fn park_active(
        &mut self,
        old: Prefix,
        hip: &QwenHip,
        snapshot: &Snapshot<'_>,
        kv_regions: &[KvRegion<'_>],
        dflash: Option<(&DeviceBuffer, usize)>,
        extra_pinned: usize,
    ) -> Result<()> {
        let n = old.consumed.len();
        if n == 0 {
            return Ok(());
        }
        let save_cp = old.checkpoint > 0 && old.checkpoint < n;
        let mut_bytes = snapshot.total_bytes() * if save_cp { 2 } else { 1 };
        let kv_bytes: usize = kv_regions.iter().map(|r| r.byte_len(n)).sum();
        let df_bytes = dflash.map_or(0, |(buf, _)| buf.len());
        let needed = mut_bytes + kv_bytes + df_bytes;
        let fits_ram = self.max_slots > 1 && self.evict_for(needed);
        let want_disk = self.disk.as_ref().is_some_and(|d| n >= d.min_tokens());
        if !fits_ram && !want_disk {
            return Ok(());
        }
        let try_pinned = fits_ram && self.reserve_pinned_budget_with_reserved(needed, extra_pinned);
        let t0 = Instant::now();
        let mut slot = Self::capture_slot(old, hip, snapshot, kv_regions, dflash, try_pinned)?;
        if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "KV_TIMING qwen4 park tokens={} bytes={} pinned={} ms={:.3}",
                slot.tokens.len(),
                slot.bytes(),
                usize::from(slot.is_pinned()),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        if want_disk {
            self.persist_slot_to_disk(&slot);
        }
        if fits_ram {
            self.clock += 1;
            slot.last_used = self.clock;
            self.parked.push(slot);
        }
        Ok(())
    }

    /// Persist the active GPU session to NVMe disk right after a long prompt completes
    /// (throttled so short follow-up turns add 0 ms overhead). Ensures survival across
    /// `omega-hip stop`, Ctrl+C, and router worker termination on model switches.
    pub fn maybe_persist_active(
        &mut self,
        hip: &QwenHip,
        snapshot: Option<&Snapshot<'_>>,
        kv_regions: &[KvRegion<'_>],
        dflash: Option<(&DeviceBuffer, usize)>,
    ) {
        let Some(snap) = snapshot else { return };
        let Some(disk) = &self.disk else { return };
        if self.active.mm_key != 0 {
            return;
        }
        let n = self.active.consumed.len();
        if n < disk.min_tokens() || kv_regions.is_empty() {
            return;
        }
        let same_prefix = !self.last_disk_tokens.is_empty()
            && self.active.consumed.starts_with(&self.last_disk_tokens);
        if same_prefix && n.saturating_sub(self.last_disk_tokens.len()) < disk.min_tokens() {
            return;
        }
        let cloned = Prefix {
            consumed: self.active.consumed.clone(),
            checkpoint: self.active.checkpoint,
            mm_key: self.active.mm_key,
        };
        match Self::capture_slot(cloned, hip, snap, kv_regions, dflash, false) {
            Ok(slot) => {
                self.persist_slot_to_disk(&slot);
                self.last_disk_tokens = self.active.consumed.clone();
            }
            Err(e) => eprintln!("Qwen4 disk KV persist skipped: {e}"),
        }
    }

    /// Flush the current active GPU session to NVMe disk on worker shutdown / model unload.
    pub fn flush_active_to_disk(
        &mut self,
        hip: &QwenHip,
        snapshot: Option<&Snapshot<'_>>,
        kv_regions: &[KvRegion<'_>],
        dflash: Option<(&DeviceBuffer, usize)>,
    ) {
        let Some(snap) = snapshot else { return };
        let Some(disk) = &self.disk else { return };
        if self.active.mm_key != 0 || self.active.consumed.len() < disk.min_tokens() || kv_regions.is_empty() {
            return;
        }
        let old = std::mem::take(&mut self.active);
        match Self::capture_slot(old, hip, snap, kv_regions, dflash, false) {
            Ok(slot) => self.persist_slot_to_disk(&slot),
            Err(e) => eprintln!("Qwen4 disk KV flush skipped: {e}"),
        }
    }

    fn restore_parked_slot_to_gpu(
        hip: &QwenHip,
        snap: &Snapshot<'_>,
        kv_regions: &[KvRegion<'_>],
        dflash: &mut Option<(&DeviceBuffer, &mut usize)>,
        slot: &ParkedSlot,
        match_len: usize,
        use_cp: bool,
    ) -> Result<()> {
        if slot.kv_lens.len() != kv_regions.len() {
            return Err("Qwen4 parked KV region count mismatch".into());
        }
        let mut_off = if use_cp {
            if !slot.has_checkpoint() {
                return Err("missing parked checkpoint state".into());
            }
            slot.live_mut_len
        } else {
            0
        };
        let mut_len = if use_cp { slot.cp_mut_len } else { slot.live_mut_len };
        if mut_len != snap.total_bytes() {
            return Err(format!(
                "Qwen4 prefix mutable size mismatch: {} vs {}",
                mut_len,
                snap.total_bytes()
            )
            .into());
        }

        match &slot.storage {
            SlotStorage::Pinned { buf, .. } => {
                let base = buf.ptr().cast::<u8>();
                let mut ops: Vec<(*mut c_void, *const c_void, usize)> =
                    Vec::with_capacity(snap.buffers.len() + kv_regions.len() + 1);
                let mut off = mut_off;
                for b in &snap.buffers {
                    let len = b.len();
                    if len > 0 {
                        ops.push((b.ptr(), unsafe { base.add(off).cast() }, len));
                        off += len;
                    }
                }
                let mut kv_off = slot.kv_offset();
                for (region, &saved_len) in kv_regions.iter().zip(&slot.kv_lens) {
                    let restore_len = region.byte_len(match_len).min(saved_len);
                    if restore_len > 0 {
                        ops.push((region.buf.ptr(), unsafe { base.add(kv_off).cast() }, restore_len));
                    }
                    kv_off += saved_len;
                }
                if let Some((ring, df_len)) = dflash.as_mut() {
                    if !use_cp {
                        if let Some((df_bytes, saved_len)) = slot.live_dflash {
                            if df_bytes == ring.len() {
                                if df_bytes > 0 {
                                    ops.push((ring.ptr(), unsafe { base.add(kv_off).cast() }, df_bytes));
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
                hip.copy_h2d_pinned_direct(&ops)
            }
            SlotStorage::Pageable(raw) => {
                let mut ops: Vec<(*mut c_void, &[u8])> =
                    Vec::with_capacity(snap.buffers.len() + kv_regions.len() + 1);
                let mut off = mut_off;
                for b in &snap.buffers {
                    let len = b.len();
                    if len > 0 {
                        ops.push((b.ptr(), &raw[off..off + len]));
                        off += len;
                    }
                }
                let mut kv_off = slot.kv_offset();
                for (region, &saved_len) in kv_regions.iter().zip(&slot.kv_lens) {
                    let restore_len = region.byte_len(match_len).min(saved_len);
                    if restore_len > 0 {
                        ops.push((region.buf.ptr(), &raw[kv_off..kv_off + restore_len]));
                    }
                    kv_off += saved_len;
                }
                if let Some((ring, df_len)) = dflash.as_mut() {
                    if !use_cp {
                        if let Some((df_bytes, saved_len)) = slot.live_dflash {
                            if df_bytes == ring.len() {
                                if df_bytes > 0 {
                                    ops.push((ring.ptr(), &raw[kv_off..kv_off + df_bytes]));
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
                hip.copy_h2d_batched(&ops)
            }
            #[cfg(test)]
            SlotStorage::MockPinned(_) => unreachable!("MockPinned is test-only"),
        }
    }

    fn restore_slot_to_gpu(
        hip: &QwenHip,
        snap: &Snapshot<'_>,
        kv_regions: &[KvRegion<'_>],
        dflash: &mut Option<(&DeviceBuffer, &mut usize)>,
        live_mutable: &[u8],
        checkpoint_mutable: Option<&[u8]>,
        kv_slices: &[Vec<u8>],
        live_dflash: Option<&(Vec<u8>, usize)>,
        match_len: usize,
        use_cp: bool,
    ) -> Result<()> {
        let mut_data = if use_cp {
            checkpoint_mutable.ok_or("missing parked checkpoint state")?
        } else {
            live_mutable
        };
        if mut_data.len() != snap.total_bytes() {
            return Err(format!(
                "Qwen4 prefix mutable size mismatch: {} vs {}",
                mut_data.len(),
                snap.total_bytes()
            )
            .into());
        }
        if kv_slices.len() != kv_regions.len() {
            return Err("Qwen4 parked KV region count mismatch".into());
        }
        let mut ops: Vec<(*mut c_void, &[u8])> =
            Vec::with_capacity(snap.buffers.len() + kv_regions.len() + 1);
        let mut off = 0usize;
        for buf in &snap.buffers {
            let len = buf.len();
            if len > 0 {
                ops.push((buf.ptr(), &mut_data[off..off + len]));
                off += len;
            }
        }
        for (region, data) in kv_regions.iter().zip(kv_slices) {
            let restore_len = region.byte_len(match_len).min(data.len());
            if restore_len > 0 {
                ops.push((region.buf.ptr(), &data[..restore_len]));
            }
        }
        if let Some((ring, df_len)) = dflash.as_mut() {
            if !use_cp {
                if let Some((df_data, saved_len)) = live_dflash {
                    if df_data.len() == ring.len() {
                        if !df_data.is_empty() {
                            ops.push((ring.ptr(), df_data.as_slice()));
                        }
                        **df_len = *saved_len;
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
        hip.copy_h2d_batched(&ops)
    }

    /// Begin a new request: returns `cache_n` (number of prompt tokens already valid on GPU).
    /// Handles Tier-1 live GPU reuse, Tier-2 Host RAM park/restore, and Tier-3 NVMe disk restore.
    /// Synchronizes optional DFlash 2 KV ring & position (`dflash`) on rewind, park/restore, and reset.
    #[allow(dead_code)]
    pub fn begin(
        &mut self,
        prompt: &[u32],
        hip: &QwenHip,
        snapshot: Option<&Snapshot<'_>>,
        kv_regions: &[KvRegion<'_>],
        dflash: Option<(&DeviceBuffer, &mut usize)>,
    ) -> Result<usize> {
        self.begin_mm(prompt, 0, hip, snapshot, kv_regions, dflash)
    }

    pub fn begin_mm(
        &mut self,
        prompt: &[u32],
        mm_key: u64,
        hip: &QwenHip,
        snapshot: Option<&Snapshot<'_>>,
        kv_regions: &[KvRegion<'_>],
        mut dflash: Option<(&DeviceBuffer, &mut usize)>,
    ) -> Result<usize> {
        let old = std::mem::take(&mut self.active);
        if old.mm_key == mm_key {
            match Prefix::match_tokens(&old.consumed, old.checkpoint, prompt) {
                Resume::Live(n) => return Ok(n),
                Resume::Restore(c) => {
                    snapshot
                        .ok_or("missing Qwen4 checkpoint")?
                        .transfer(hip, true)?;
                    if let Some((_, df_len)) = dflash.as_mut() {
                        **df_len = 0;
                    }
                    return Ok(c);
                }
                Resume::Reset => {}
            }
        }

        let Some(snap) = snapshot else {
            if let Some((_, df_len)) = dflash.as_mut() {
                **df_len = 0;
            }
            return Ok(0);
        };
        if self.max_slots <= 1 && (mm_key != 0 || self.disk.is_none()) {
            if let Some((_, df_len)) = dflash.as_mut() {
                **df_len = 0;
            }
            return Ok(0);
        }

        // 1. Pop best matching parked RAM slot BEFORE parking `old`, so `old` never evicts it.
        let ram_hit = self.take_best_parked(prompt, mm_key);
        let hit_pinned = ram_hit
            .as_ref()
            .filter(|(s, _, _)| s.is_pinned())
            .map_or(0, |(s, _, _)| s.bytes());

        // 2. Park the current live GPU session into Host RAM (and disk if eligible) while GPU still holds it intact.
        if !old.consumed.is_empty() {
            let df_snap = dflash.as_ref().map(|(ring, df_len)| (*ring, **df_len));
            self.park_active(old, hip, snap, kv_regions, df_snap, hit_pinned)?;
        }

        // 3a. Restore matching parked slot from Host RAM to GPU.
        if let Some((slot, match_len, use_cp)) = ram_hit {
            let t0 = Instant::now();
            Self::restore_parked_slot_to_gpu(
                hip,
                snap,
                kv_regions,
                &mut dflash,
                &slot,
                match_len,
                use_cp,
            )?;
            if std::env::var("OMEGA_KV_TIMING").as_deref() == Ok("1") {
                eprintln!(
                    "KV_TIMING qwen4 restore tokens={} bytes={} pinned={} ms={:.3}",
                    match_len,
                    slot.bytes(),
                    usize::from(slot.is_pinned()),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            return Ok(match_len);
        }

        // 3b. Tier-3 fallback: restore matching session from NVMe disk cache (text-only).
        if mm_key == 0 {
        if let Some(disk) = &self.disk {
            let t0 = Instant::now();
            if let Some((entry, match_len, use_cp)) = disk.load_best(|toks, cp, has_cp| {
                match Prefix::match_tokens(toks, cp, prompt) {
                    Resume::Live(len) => Some((len, false)),
                    Resume::Restore(len) if has_cp => Some((len, true)),
                    _ => None,
                }
            }) {
                Self::restore_slot_to_gpu(
                    hip,
                    snap,
                    kv_regions,
                    &mut dflash,
                    &entry.live_mutable,
                    entry.checkpoint_mutable.as_deref(),
                    &entry.kv_slices,
                    entry.live_dflash.as_ref(),
                    match_len,
                    use_cp,
                )?;
                self.last_disk_tokens = entry.tokens;
                eprintln!(
                    "Qwen4 disk KV hit: restored {match_len} tokens (use_cp={use_cp}) in {:.1} ms",
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                return Ok(match_len);
            }
        }
        }

        if let Some((_, df_len)) = dflash.as_mut() {
            **df_len = 0;
        }
        Ok(0)
    }

    pub fn publish_mm(&mut self, history: &[u32], prompt_len: usize, mm_key: u64) {
        self.active.publish_mm(history, prompt_len, mm_key);
    }

    #[allow(dead_code)]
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
            pinned_budget_bytes: 60,
            clock: 0,
            active: Prefix::default(),
            parked: Vec::new(),
            disk: None,
            last_disk_tokens: Vec::new(),
        };
        let make_slot = |tokens: Vec<u32>, cp: usize, sz: usize, ts: u64, pinned: bool| {
            let cp_len = if cp > 0 { 4 } else { 0 };
            let total = sz + cp_len;
            ParkedSlot {
                tokens,
                checkpoint: cp,
                mm_key: 0,
                storage: if pinned {
                    SlotStorage::MockPinned(vec![0u8; total])
                } else {
                    SlotStorage::Pageable(vec![0u8; total])
                },
                live_mut_len: sz,
                cp_mut_len: cp_len,
                kv_lens: Vec::new(),
                live_dflash: None,
                last_used: ts,
            }
        };
        // Park 2 slots: slot A (40B, older, pinned) and slot B (40B, newer, pageable).
        pool.parked.push(make_slot(vec![1, 2, 3, 4], 2, 36, 1, true));
        pool.parked.push(make_slot(vec![10, 20, 30], 0, 40, 2, false));
        assert_eq!(pool.used_ram_bytes(), 80);
        assert_eq!(pool.used_pinned_bytes(), 40);

        // Match slot A via checkpoint (simulating <think> stripped on Turn 2).
        let (slot, len, use_cp) = pool.take_best_parked(&[1, 2, 99], 0).unwrap();
        assert_eq!(len, 2);
        assert!(use_cp);
        assert_eq!(slot.tokens, vec![1, 2, 3, 4]);

        // Re-insert A (ts=3, pinned 40B) and verify LRU eviction when incoming needs 60B.
        pool.parked.push(make_slot(vec![1, 2, 3, 4], 2, 36, 3, true));
        assert!(pool.evict_for(60)); // evicts slot B (ts=2, 40B), keeps slot A (40B) -> 40+60<=100
        assert_eq!(pool.parked.len(), 1);
        assert_eq!(pool.parked[0].tokens, vec![1, 2, 3, 4]);

        // Reserving 30B pinned demotes slot A (40B pinned -> pageable) so 0+30<=60,
        // without evicting slot A from Host RAM!
        assert!(pool.reserve_pinned_budget(30));
        assert_eq!(pool.parked.len(), 1);
        assert!(!pool.parked[0].is_pinned());
        assert_eq!(pool.used_pinned_bytes(), 0);
        assert_eq!(pool.used_ram_bytes(), 40);

        // Oversized slot (> ram budget or > pinned budget) is rejected without crashing.
        assert!(!pool.evict_for(200));
        assert!(!pool.reserve_pinned_budget(80));
        // Temporarily popped pinned slab must also count against pinned_budget_bytes (60B).
        assert!(!pool.reserve_pinned_budget_with_reserved(40, 30));
        assert!(pool.reserve_pinned_budget_with_reserved(30, 30));

        // Parked slot RAM accounting includes DFlash ring bytes.
        let with_df = ParkedSlot {
            tokens: vec![1, 2],
            checkpoint: 0,
            mm_key: 0,
            storage: SlotStorage::Pageable(vec![0u8; 34]),
            live_mut_len: 10,
            cp_mut_len: 0,
            kv_lens: Vec::new(),
            live_dflash: Some((24, 42)),
            last_used: 4,
        };
        assert_eq!(with_df.bytes(), 34);
    }
}
