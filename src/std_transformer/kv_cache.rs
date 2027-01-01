//! Contiguous FP16 KV cache and 3-tier multi-slot Prefix Pool (GPU Live + Host RAM + NVMe `.okv`)
//! for `StdTransformer` (all 11 architectures, including SWA and Absorbed/Legacy MLA).
use super::config::{Result, StdConfig};
use crate::kv_disk_cache::{DiskKvEntry, KvDiskCache};
use crate::prefix_budget::{HitKind, PrefixBudget, PrefixTelemetry};
use crate::qwen35::hip_ctx::{DeviceBuffer, QwenHip};
use std::ffi::c_void;
use std::time::Instant;

/// Minimum diverging suffix length that triggers parking the active GPU KV cache into Host RAM
/// before truncating/overwriting it (protects multi-turn chats from short auxiliary requests).
const PARK_DIVERGE_MIN_TOKENS: usize = 16;

pub(crate) struct StdKvCache {
    pub k_cache: DeviceBuffer,
    pub v_cache: Option<DeviceBuffer>,
    pub n_layer: usize,
    pub n_kv: usize,
    pub max_pos: usize,
    pub k_row_bytes: usize,
    pub v_row_bytes: usize,
    pub k_layer_bytes: usize,
    pub v_layer_bytes: usize,
    pub tokens: Vec<usize>,
    pub active_hits: u64,
}

#[derive(Clone)]
pub(crate) struct StdKvSnapshot {
    pub tokens: Vec<usize>,
    pub n_layer: usize,
    pub n_kv: usize,
    pub k_row_bytes: usize,
    pub v_row_bytes: usize,
    pub k_data: Vec<u8>,
    pub v_data: Vec<u8>,
}

impl StdKvSnapshot {
    #[inline]
    pub(crate) fn bytes(&self) -> usize {
        self.k_data
            .len()
            .saturating_add(self.v_data.len())
            .saturating_add(self.tokens.len() * std::mem::size_of::<usize>())
    }
}

struct ParkedStdSlot {
    snap: StdKvSnapshot,
    hits: u64,
    last_used: u64,
}

pub(crate) struct StdPrefixPool {
    enabled: bool,
    max_slots: usize,
    ram_budget_bytes: usize,
    clock: u64,
    parked: Vec<ParkedStdSlot>,
    disk: Option<KvDiskCache>,
    last_disk_tokens: Vec<usize>,
    telemetry: PrefixTelemetry,
}

#[inline]
fn lcp_len(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

impl StdKvCache {
    pub(crate) fn new(hip: &QwenHip, cfg: &StdConfig, max_pos: usize) -> Result<Self> {
        let n_kv = cfg.kv_n_head();
        let k_row_bytes = cfg.kv_k_dim() * 2; // FP16
        let k_layer_bytes = n_kv * max_pos * k_row_bytes;
        let k_total = cfg.n_layer * k_layer_bytes;
        let k_cache = hip.alloc(k_total)?;
        let (v_cache, v_row_bytes, v_layer_bytes) = if cfg.is_mla_absorbed {
            // Absorbed MLA shares the compressed latent prefix [0..kv_lora_rank) inside k_cache (0 B extra V).
            (None, 0, k_layer_bytes)
        } else {
            let vrb = cfg.kv_v_dim() * 2;
            let vlb = n_kv * max_pos * vrb;
            (Some(hip.alloc(cfg.n_layer * vlb)?), vrb, vlb)
        };
        Ok(Self {
            k_cache,
            v_cache,
            n_layer: cfg.n_layer,
            n_kv,
            max_pos,
            k_row_bytes,
            v_row_bytes,
            k_layer_bytes,
            v_layer_bytes,
            tokens: Vec::new(),
            active_hits: 0,
        })
    }

    #[inline]
    pub(crate) fn k_layer(&self, layer: usize) -> *mut c_void {
        self.k_cache.offset(layer * self.k_layer_bytes)
    }

    #[inline]
    pub(crate) fn v_layer(&self, layer: usize) -> *mut c_void {
        match &self.v_cache {
            Some(vc) => vc.offset(layer * self.v_layer_bytes),
            None => self.k_cache.offset(layer * self.k_layer_bytes),
        }
    }

    pub(crate) fn common_prefix_len(&self, prompt: &[usize]) -> usize {
        lcp_len(&self.tokens, prompt)
    }

    /// Snapshot `[0..len)` of every `(layer, kv_head)` from GPU VRAM into a compact Host RAM buffer
    /// using double-buffered pinned staging (`copy_d2h_batched`, skipping `[len..max_pos)`).
    pub(crate) fn snapshot_prefix(&self, hip: &QwenHip, len: usize) -> Result<StdKvSnapshot> {
        let len = len.min(self.tokens.len()).min(self.max_pos);
        let planes = self.n_layer * self.n_kv;
        let k_chunk = len * self.k_row_bytes;
        let v_chunk = len * self.v_row_bytes;
        let mut k_data = vec![0u8; planes * k_chunk];
        let mut v_data = vec![0u8; if self.v_cache.is_some() { planes * v_chunk } else { 0 }];

        if len > 0 {
            hip.sync()?;
            let mut ops: Vec<(*mut c_void, &mut [u8])> =
                Vec::with_capacity(planes * (1 + usize::from(self.v_cache.is_some())));
            let k_head_stride = self.max_pos * self.k_row_bytes;
            for (idx, dst) in k_data.chunks_exact_mut(k_chunk).enumerate() {
                let il = idx / self.n_kv;
                let h = idx % self.n_kv;
                let src = self.k_cache.offset(il * self.k_layer_bytes + h * k_head_stride);
                ops.push((src, dst));
            }
            if let Some(vc) = &self.v_cache {
                let v_head_stride = self.max_pos * self.v_row_bytes;
                for (idx, dst) in v_data.chunks_exact_mut(v_chunk).enumerate() {
                    let il = idx / self.n_kv;
                    let h = idx % self.n_kv;
                    let src = vc.offset(il * self.v_layer_bytes + h * v_head_stride);
                    ops.push((src, dst));
                }
            }
            hip.copy_d2h_batched(&mut ops)?;
        }

        Ok(StdKvSnapshot {
            tokens: self.tokens[..len].to_vec(),
            n_layer: self.n_layer,
            n_kv: self.n_kv,
            k_row_bytes: self.k_row_bytes,
            v_row_bytes: self.v_row_bytes,
            k_data,
            v_data,
        })
    }

    /// Restore `[0..lcp)` from a Host RAM snapshot into GPU VRAM using `copy_h2d_batched`.
    /// Works identically for exact full matches (`lcp == snap.tokens.len()`) and arbitrary partial
    /// prefix matches (`lcp < snap.tokens.len()`), including SWA and Absorbed/Legacy MLA models.
    pub(crate) fn restore_prefix(
        &mut self,
        hip: &QwenHip,
        snap: &StdKvSnapshot,
        lcp: usize,
    ) -> Result<()> {
        let snap_len = snap.tokens.len();
        let lcp = lcp.min(snap_len).min(self.max_pos);
        if snap.n_layer != self.n_layer
            || snap.n_kv != self.n_kv
            || snap.k_row_bytes != self.k_row_bytes
            || snap.v_row_bytes != self.v_row_bytes
        {
            return Err("StdKvSnapshot geometry mismatch".into());
        }
        if lcp > 0 {
            let planes = self.n_layer * self.n_kv;
            let k_snap_stride = snap_len * self.k_row_bytes;
            let k_copy_bytes = lcp * self.k_row_bytes;
            let k_head_stride = self.max_pos * self.k_row_bytes;
            let mut ops: Vec<(*mut c_void, &[u8])> =
                Vec::with_capacity(planes * (1 + usize::from(self.v_cache.is_some())));
            for idx in 0..planes {
                let il = idx / self.n_kv;
                let h = idx % self.n_kv;
                let dst = self.k_cache.offset(il * self.k_layer_bytes + h * k_head_stride);
                let src_off = idx * k_snap_stride;
                ops.push((dst, &snap.k_data[src_off..src_off + k_copy_bytes]));
            }
            if let Some(vc) = &self.v_cache {
                let v_snap_stride = snap_len * self.v_row_bytes;
                let v_copy_bytes = lcp * self.v_row_bytes;
                let v_head_stride = self.max_pos * self.v_row_bytes;
                for idx in 0..planes {
                    let il = idx / self.n_kv;
                    let h = idx % self.n_kv;
                    let dst = vc.offset(il * self.v_layer_bytes + h * v_head_stride);
                    let src_off = idx * v_snap_stride;
                    ops.push((dst, &snap.v_data[src_off..src_off + v_copy_bytes]));
                }
            }
            hip.copy_h2d_batched(&ops)?;
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(&snap.tokens[..lcp]);
        Ok(())
    }
}

impl StdPrefixPool {
    pub(crate) fn from_env(disk: Option<KvDiskCache>) -> Self {
        let enabled = std::env::var("STD_PREFIX_CACHE").as_deref() != Ok("0");
        let budget = PrefixBudget::resolve("STD", enabled, false);
        let pool = Self {
            enabled,
            max_slots: budget.max_slots,
            ram_budget_bytes: budget.ram_budget_bytes,
            clock: 0,
            parked: Vec::new(),
            disk: if enabled { disk } else { None },
            last_disk_tokens: Vec::new(),
            telemetry: PrefixTelemetry::new("std-transformer"),
        };
        pool.publish_telemetry();
        pool
    }

    #[cfg(test)]
    fn with_budget(max_slots: usize, ram_budget_bytes: usize) -> Self {
        Self {
            enabled: true,
            max_slots,
            ram_budget_bytes,
            clock: 0,
            parked: Vec::new(),
            disk: None,
            last_disk_tokens: Vec::new(),
            telemetry: PrefixTelemetry::new("std-transformer"),
        }
    }

    pub(crate) fn set_disk_cache(&mut self, disk: Option<KvDiskCache>) {
        self.disk = if self.enabled { disk } else { None };
    }

    fn used_ram_bytes(&self) -> usize {
        self.parked.iter().map(|s| s.snap.bytes()).sum()
    }

    fn publish_telemetry(&self) {
        crate::prefix_budget::publish_stats(self.telemetry.to_json(
            self.used_ram_bytes(),
            self.ram_budget_bytes,
            0,
            0,
            self.parked.len(),
            self.max_slots,
            0,
            0,
            0,
        ));
    }

    /// Priority eviction: evict single-use short auxiliary slots before confirmed multi-turn chats.
    fn pick_victim_index(parked: &[ParkedStdSlot]) -> Option<usize> {
        parked
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| (e.hits > 1, e.snap.tokens.len() >= 128, e.last_used))
            .map(|(i, _)| i)
    }

    fn evict_for_incoming(&mut self, incoming_bytes: usize) -> bool {
        if self.max_slots <= 1 || self.ram_budget_bytes == 0 || incoming_bytes > self.ram_budget_bytes {
            return false;
        }
        while self.parked.len() >= self.max_slots.saturating_sub(1).max(1)
            && (self.parked.len() >= self.max_slots
                || self.used_ram_bytes().saturating_add(incoming_bytes) > self.ram_budget_bytes)
        {
            let Some(v) = Self::pick_victim_index(&self.parked) else { break };
            self.parked.remove(v);
        }
        while self.used_ram_bytes().saturating_add(incoming_bytes) > self.ram_budget_bytes {
            let Some(v) = Self::pick_victim_index(&self.parked) else { break };
            self.parked.remove(v);
        }
        self.parked.len() < self.max_slots
            && self.used_ram_bytes().saturating_add(incoming_bytes) <= self.ram_budget_bytes
    }

    fn insert_snapshot(&mut self, snap: StdKvSnapshot, hits: u64) {
        if snap.tokens.is_empty() || self.max_slots <= 1 || self.ram_budget_bytes == 0 {
            return;
        }
        // Deduplicate identical or strictly shorter prefix of the same session
        if let Some(dup) = self
            .parked
            .iter()
            .position(|p| p.snap.tokens == snap.tokens)
        {
            self.clock += 1;
            self.parked[dup].hits = self.parked[dup].hits.max(hits);
            self.parked[dup].last_used = self.clock;
            return;
        }
        let incoming = snap.bytes();
        if self.evict_for_incoming(incoming) {
            self.clock += 1;
            self.parked.push(ParkedStdSlot {
                snap,
                hits,
                last_used: self.clock,
            });
        }
    }

    fn park_active(&mut self, kv: &StdKvCache, hip: &QwenHip) -> Result<()> {
        if kv.tokens.is_empty() || self.max_slots <= 1 || self.ram_budget_bytes == 0 {
            return Ok(());
        }
        let est_bytes = kv.n_layer
            * kv.n_kv
            * kv.tokens.len()
            * (kv.k_row_bytes + kv.v_row_bytes)
            + kv.tokens.len() * std::mem::size_of::<usize>();
        if est_bytes > self.ram_budget_bytes {
            return Ok(());
        }
        let t0 = Instant::now();
        let snap = kv.snapshot_prefix(hip, kv.tokens.len())?;
        self.telemetry.record_park(t0.elapsed().as_secs_f64() * 1000.0);
        self.insert_snapshot(snap, kv.active_hits.max(1));
        Ok(())
    }

    /// Checkout the longest matching KV prefix across Tier-1 (GPU Live), Tier-2 (Host RAM Pool),
    /// and Tier-3 (NVMe `.okv` Disk Cache), protecting long multi-turn chats when an auxiliary
    /// request diverges from the active GPU session.
    pub(crate) fn checkout(
        &mut self,
        kv: &mut StdKvCache,
        hip: &QwenHip,
        prompt: &[usize],
    ) -> Result<usize> {
        if !self.enabled {
            kv.tokens.clear();
            kv.active_hits = 0;
            return Ok(0);
        }
        if prompt.len() <= 1 {
            return Ok(0);
        }
        let max_usable = prompt.len() - 1;
        let active_lcp = kv.common_prefix_len(prompt).min(max_usable);

        // Find best Host RAM slot strictly exceeding `active_lcp`
        let best_ram = self
            .parked
            .iter()
            .enumerate()
            .map(|(i, p)| (i, lcp_len(&p.snap.tokens, prompt).min(max_usable)))
            .filter(|&(_, l)| l > active_lcp)
            .max_by_key(|&(_, l)| l);

        if let Some((_idx, ram_lcp)) = best_ram {
            // Park current active GPU session before overwriting VRAM with the parked slot
            if kv.tokens.len().saturating_sub(active_lcp) >= PARK_DIVERGE_MIN_TOKENS
                || active_lcp == 0
            {
                self.park_active(kv, hip)?;
            }
            // Locate slot again in case `park_active` evicted an older entry before `idx`
            let target_tokens = prompt[..ram_lcp].to_vec();
            let found_idx = self
                .parked
                .iter()
                .enumerate()
                .filter(|(_, p)| p.snap.tokens.starts_with(&target_tokens))
                .max_by_key(|(_, p)| p.snap.tokens.len())
                .map(|(i, _)| i);
            if let Some(r_idx) = found_idx {
                let t0 = Instant::now();
                let keep_branch =
                    self.parked[r_idx].snap.tokens.len().saturating_sub(ram_lcp) >= PARK_DIVERGE_MIN_TOKENS;
                let hits = if keep_branch {
                    self.clock += 1;
                    self.parked[r_idx].last_used = self.clock;
                    let h = self.parked[r_idx].hits;
                    kv.restore_prefix(hip, &self.parked[r_idx].snap, ram_lcp)?;
                    h
                } else {
                    let slot = self.parked.remove(r_idx);
                    kv.restore_prefix(hip, &slot.snap, ram_lcp)?;
                    slot.hits
                };
                kv.active_hits = hits + 1;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.telemetry.record_checkout(HitKind::RamLive, ram_lcp, ms);
                self.publish_telemetry();
                return Ok(ram_lcp);
            }
        }

        // Check Tier-3 NVMe disk cache when neither GPU nor RAM has a substantial match
        if active_lcp < 64 {
            if let Some(disk) = &self.disk {
                let disk_hit = disk.load_best(|toks_u32, _, _| {
                    let lcp = toks_u32
                        .iter()
                        .zip(prompt.iter())
                        .take_while(|&(&a, &b)| (a as usize) == b)
                        .count()
                        .min(max_usable);
                    (lcp > active_lcp && lcp >= 64).then_some((lcp, false))
                });
                if let Some((entry, disk_lcp, _)) = disk_hit {
                    if let Some(snap) = Self::decode_disk(entry, kv) {
                        if !kv.tokens.is_empty() {
                            self.park_active(kv, hip)?;
                        }
                        let t0 = Instant::now();
                        kv.restore_prefix(hip, &snap, disk_lcp)?;
                        kv.active_hits = 2;
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        if snap.tokens.len().saturating_sub(disk_lcp) >= PARK_DIVERGE_MIN_TOKENS {
                            self.insert_snapshot(snap, 1);
                        }
                        self.telemetry.record_checkout(HitKind::Disk, disk_lcp, ms);
                        self.publish_telemetry();
                        return Ok(disk_lcp);
                    }
                }
            }
        }

        // Tier-1 GPU Live hit or Miss: protect active long session if diverging
        if kv.tokens.len().saturating_sub(active_lcp) >= PARK_DIVERGE_MIN_TOKENS {
            self.park_active(kv, hip)?;
        }
        kv.tokens.truncate(active_lcp);
        if active_lcp > 0 {
            kv.active_hits += 1;
            self.telemetry.record_checkout(HitKind::GpuLive, active_lcp, 0.0);
        } else {
            kv.active_hits = 1;
            self.telemetry.record_checkout(HitKind::Miss, 0, 0.0);
        }
        self.publish_telemetry();
        Ok(active_lcp)
    }

    pub(crate) fn invalidate_active(&mut self, kv: &mut StdKvCache) {
        kv.tokens.clear();
        kv.active_hits = 0;
    }

    /// Persist active GPU KV cache to Tier-3 NVMe `.okv` if eligible (`tokens.len() >= min_tokens`).
    pub(crate) fn maybe_persist_active(&mut self, kv: &StdKvCache, hip: &QwenHip) {
        if !self.enabled {
            return;
        }
        let Some(disk) = &self.disk else { return };
        if kv.tokens.len() < disk.min_tokens() || kv.tokens == self.last_disk_tokens {
            return;
        }
        if let Ok(snap) = kv.snapshot_prefix(hip, kv.tokens.len()) {
            let entry = Self::encode_disk(&snap);
            if disk.save(&entry).is_ok() {
                self.last_disk_tokens = kv.tokens.clone();
            }
        }
    }

    fn encode_disk(snap: &StdKvSnapshot) -> DiskKvEntry {
        let len = snap.tokens.len() as u32;
        let mut live_mutable = Vec::with_capacity(20);
        live_mutable.extend_from_slice(&(snap.n_layer as u32).to_le_bytes());
        live_mutable.extend_from_slice(&(snap.n_kv as u32).to_le_bytes());
        live_mutable.extend_from_slice(&(snap.k_row_bytes as u32).to_le_bytes());
        live_mutable.extend_from_slice(&(snap.v_row_bytes as u32).to_le_bytes());
        live_mutable.extend_from_slice(&len.to_le_bytes());
        let mut kv_slices = Vec::with_capacity(2);
        kv_slices.push(snap.k_data.clone());
        if !snap.v_data.is_empty() {
            kv_slices.push(snap.v_data.clone());
        }
        DiskKvEntry {
            tokens: snap.tokens.iter().map(|&t| t as u32).collect(),
            checkpoint: 0,
            live_mutable,
            checkpoint_mutable: None,
            kv_slices,
            live_dflash: None,
        }
    }

    fn decode_disk(entry: DiskKvEntry, kv: &StdKvCache) -> Option<StdKvSnapshot> {
        if entry.live_mutable.len() != 20 {
            return None;
        }
        let n_layer = u32::from_le_bytes(entry.live_mutable[0..4].try_into().ok()?) as usize;
        let n_kv = u32::from_le_bytes(entry.live_mutable[4..8].try_into().ok()?) as usize;
        let k_row_bytes = u32::from_le_bytes(entry.live_mutable[8..12].try_into().ok()?) as usize;
        let v_row_bytes = u32::from_le_bytes(entry.live_mutable[12..16].try_into().ok()?) as usize;
        let len = u32::from_le_bytes(entry.live_mutable[16..20].try_into().ok()?) as usize;
        if n_layer != kv.n_layer
            || n_kv != kv.n_kv
            || k_row_bytes != kv.k_row_bytes
            || v_row_bytes != kv.v_row_bytes
            || len != entry.tokens.len()
            || len > kv.max_pos
        {
            return None;
        }
        let planes = n_layer * n_kv;
        let expect_k = planes * len * k_row_bytes;
        let expect_v = planes * len * v_row_bytes;
        let expected_slices = if expect_v > 0 { 2 } else { 1 };
        if entry.kv_slices.len() != expected_slices {
            return None;
        }
        let mut it = entry.kv_slices.into_iter();
        let k_data = it.next()?;
        let v_data = if expect_v > 0 { it.next()? } else { Vec::new() };
        if k_data.len() != expect_k || v_data.len() != expect_v {
            return None;
        }
        Some(StdKvSnapshot {
            tokens: entry.tokens.into_iter().map(|t| t as usize).collect(),
            n_layer,
            n_kv,
            k_row_bytes,
            v_row_bytes,
            k_data,
            v_data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snap(tokens: Vec<usize>, k_bytes_per_tok: usize) -> StdKvSnapshot {
        let len = tokens.len();
        StdKvSnapshot {
            tokens,
            n_layer: 1,
            n_kv: 1,
            k_row_bytes: k_bytes_per_tok,
            v_row_bytes: 0,
            k_data: vec![0xAB; len * k_bytes_per_tok],
            v_data: Vec::new(),
        }
    }

    #[test]
    fn priority_eviction_protects_confirmed_multiturn_chat_from_short_aux_slots() {
        let mut pool = StdPrefixPool::with_budget(3, 64 * 1024);
        // Confirmed 200-token multi-turn chat (hits = 2)
        pool.insert_snapshot(dummy_snap((1..=200).collect(), 32), 2);
        // Two short single-use auxiliary requests (e.g. title & tag generators, hits = 1, len < 128)
        pool.insert_snapshot(dummy_snap((500..540).collect(), 32), 1);
        pool.insert_snapshot(dummy_snap((600..630).collect(), 32), 1);
        // Pool has max_slots = 3 (keeps up to 2 parked + 1 active), so one short aux slot was evicted
        // while the 200-token confirmed chat MUST survive!
        assert!(
            pool.parked.iter().any(|p| p.snap.tokens.len() == 200),
            "confirmed multi-turn chat must survive auxiliary slot pressure"
        );
    }
}
