//! Shared Host-RAM / Pinned-RAM prefix cache budget calculation and runtime telemetry.
//! Adapts safely from 16–32 GiB laptops up to 128 GiB+ workstations while honoring
//! `OMEGA_RAM_LIMIT_GIB` and keeping Windows WDDM page-locked allocations conservative.

use serde_json::{Value, json};
use std::sync::Mutex;

pub(crate) const MIN_RAM_MIB: usize = 128;
pub(crate) const MAX_RAM_MIB: usize = 98_304; // 96 GiB hard cap
pub(crate) const DEFAULT_DYNAMIC_SLOTS: usize = 64;
pub(crate) const MAX_SLOTS: usize = 128;
pub(crate) const MAX_PINNED_MIB: usize = 8_192; // 8 GiB hard cap for Windows WDDM stability

/// Live snapshot of the active worker's prefix cache metrics (exposed via `/api/status`).
pub(crate) static CACHE_STATS: Mutex<Value> = Mutex::new(Value::Null);

pub(crate) fn clear_stats() {
    *CACHE_STATS.lock().unwrap() = Value::Null;
}

pub(crate) fn snapshot_stats() -> Value {
    CACHE_STATS.lock().unwrap().clone()
}

pub(crate) fn publish_stats(v: Value) {
    *CACHE_STATS.lock().unwrap() = v;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefixBudget {
    pub max_slots: usize,
    pub ram_budget_bytes: usize,
    pub pinned_budget_bytes: usize,
}

impl PrefixBudget {
    /// Query physical/available RAM (respecting `OMEGA_RAM_LIMIT_GIB`) and resolve
    /// per-model (`{prefix}_PREFIX_*`) → global (`OMEGA_PREFIX_*`) → auto defaults.
    pub(crate) fn resolve(
        model_env_prefix: &str,
        enabled: bool,
        pinned_enabled: bool,
    ) -> Self {
        let (total_mib, avail_mib) = system_ram_mib();
        let slots_key = format!("{model_env_prefix}_PREFIX_SLOTS");
        let ram_key = format!("{model_env_prefix}_PREFIX_RAM_MIB");
        let slots_env = env_usize(&slots_key).or_else(|| env_usize("OMEGA_PREFIX_SLOTS"));
        let ram_env = env_usize(&ram_key).or_else(|| env_usize("OMEGA_PREFIX_RAM_MIB"));
        let pinned_env = env_usize("OMEGA_PINNED_KV_MIB");
        Self::compute(
            enabled,
            pinned_enabled,
            total_mib,
            avail_mib,
            slots_env,
            ram_env,
            pinned_env,
        )
    }

    pub(crate) fn compute(
        enabled: bool,
        pinned_enabled: bool,
        total_ram_mib: Option<usize>,
        avail_ram_mib: Option<usize>,
        slots_env: Option<usize>,
        ram_env_mib: Option<usize>,
        pinned_env_mib: Option<usize>,
    ) -> Self {
        if !enabled {
            return Self {
                max_slots: 1,
                ram_budget_bytes: 0,
                pinned_budget_bytes: 0,
            };
        }

        let max_slots = slots_env
            .unwrap_or(DEFAULT_DYNAMIC_SLOTS)
            .clamp(1, MAX_SLOTS);

        let ram_mib = if let Some(explicit) = ram_env_mib {
            let mut capped = explicit.clamp(MIN_RAM_MIB, MAX_RAM_MIB);
            if let Some(total) = total_ram_mib {
                let hard_cap = (total.saturating_mul(3) / 4).max(MIN_RAM_MIB);
                capped = capped.min(hard_cap);
            }
            capped
        } else {
            auto_ram_mib(total_ram_mib, avail_ram_mib)
        };

        let pinned_mib = if !pinned_enabled || max_slots <= 1 {
            0
        } else {
            let base = match pinned_env_mib {
                Some(explicit) => explicit.min(MAX_PINNED_MIB),
                None => auto_pinned_mib(total_ram_mib),
            };
            let phys_cap = total_ram_mib
                .map(|t| (t / 8).clamp(512, MAX_PINNED_MIB))
                .unwrap_or(4096);
            base.min(ram_mib).min(phys_cap)
        };

        Self {
            max_slots,
            ram_budget_bytes: ram_mib.saturating_mul(1024 * 1024),
            pinned_budget_bytes: pinned_mib.saturating_mul(1024 * 1024),
        }
    }
}

fn auto_ram_mib(total_mib: Option<usize>, avail_mib: Option<usize>) -> usize {
    let Some(total) = total_mib else {
        return 2048;
    };
    let (tier_target, avail_num, avail_den, floor_mib) = if total >= 96 * 1024 {
        (32 * 1024, 1, 2, 2048)
    } else if total >= 60 * 1024 {
        (16 * 1024, 9, 20, 2048)
    } else if total >= 28 * 1024 {
        (4 * 1024, 3, 10, 1024)
    } else {
        (2 * 1024, 1, 4, 512)
    };
    let by_avail = avail_mib
        .map(|a| a.saturating_mul(avail_num) / avail_den)
        .unwrap_or(tier_target);
    let phys_cap = (total.saturating_mul(3) / 4).max(MIN_RAM_MIB);
    tier_target
        .min(by_avail.max(floor_mib))
        .min(phys_cap)
        .clamp(MIN_RAM_MIB, MAX_RAM_MIB)
}

fn auto_pinned_mib(total_mib: Option<usize>) -> usize {
    match total_mib {
        Some(t) if t >= 60 * 1024 => 2048,
        _ => 512,
    }
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

fn system_ram_mib() -> (Option<usize>, Option<usize>) {
    let sys = crate::doctor::system();
    let total = sys["ram_bytes"]
        .as_u64()
        .map(|b| (b / (1024 * 1024)) as usize);
    let avail = sys["available_ram_bytes"]
        .as_u64()
        .map(|b| (b / (1024 * 1024)) as usize);
    (total, avail)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HitKind {
    GpuLive,
    GpuCheckpoint,
    GpuRadix,
    RamLive,
    RamCheckpoint,
    RamRadix,
    Disk,
    Miss,
}

impl HitKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::GpuLive => "gpu_live",
            Self::GpuCheckpoint => "gpu_checkpoint",
            Self::GpuRadix => "gpu_radix",
            Self::RamLive => "ram_live",
            Self::RamCheckpoint => "ram_checkpoint",
            Self::RamRadix => "ram_radix",
            Self::Disk => "disk",
            Self::Miss => "miss",
        }
    }
}

#[derive(Default, Clone, Debug)]
pub(crate) struct PrefixTelemetry {
    pub model: &'static str,
    pub requests: u64,
    pub hits_gpu_live: u64,
    pub hits_gpu_checkpoint: u64,
    pub hits_gpu_radix: u64,
    pub hits_ram_live: u64,
    pub hits_ram_checkpoint: u64,
    pub hits_ram_radix: u64,
    pub hits_disk: u64,
    pub misses: u64,
    pub last_hit_kind: &'static str,
    pub last_cache_n: usize,
    pub last_restore_ms: f64,
    pub total_restore_ms: f64,
    pub total_park_ms: f64,
}

impl PrefixTelemetry {
    pub(crate) fn new(model: &'static str) -> Self {
        Self {
            model,
            last_hit_kind: "none",
            ..Self::default()
        }
    }

    pub(crate) fn record_checkout(&mut self, kind: HitKind, cache_n: usize, restore_ms: f64) {
        self.requests += 1;
        match kind {
            HitKind::GpuLive => self.hits_gpu_live += 1,
            HitKind::GpuCheckpoint => self.hits_gpu_checkpoint += 1,
            HitKind::GpuRadix => self.hits_gpu_radix += 1,
            HitKind::RamLive => self.hits_ram_live += 1,
            HitKind::RamCheckpoint => self.hits_ram_checkpoint += 1,
            HitKind::RamRadix => self.hits_ram_radix += 1,
            HitKind::Disk => self.hits_disk += 1,
            HitKind::Miss => self.misses += 1,
        }
        self.last_hit_kind = kind.as_str();
        self.last_cache_n = cache_n;
        self.last_restore_ms = restore_ms;
        self.total_restore_ms += restore_ms;
    }

    pub(crate) fn record_park(&mut self, park_ms: f64) {
        self.total_park_ms += park_ms;
    }

    pub(crate) fn to_json(
        &self,
        ram_used_bytes: usize,
        ram_budget_bytes: usize,
        pinned_used_bytes: usize,
        pinned_budget_bytes: usize,
        slots_used: usize,
        max_slots: usize,
        radix_blocks: usize,
        radix_bytes: usize,
        radix_stride: usize,
    ) -> Value {
        let total_hits = self.requests.saturating_sub(self.misses);
        let hit_rate = if self.requests > 0 {
            total_hits as f64 / self.requests as f64
        } else {
            0.0
        };
        json!({
            "model": self.model,
            "requests": self.requests,
            "hits": total_hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "breakdown": {
                "gpu_live": self.hits_gpu_live,
                "gpu_checkpoint": self.hits_gpu_checkpoint,
                "gpu_radix": self.hits_gpu_radix,
                "ram_live": self.hits_ram_live,
                "ram_checkpoint": self.hits_ram_checkpoint,
                "ram_radix": self.hits_ram_radix,
                "disk": self.hits_disk,
            },
            "last_hit": self.last_hit_kind,
            "last_cache_n": self.last_cache_n,
            "last_restore_ms": self.last_restore_ms,
            "ram_used_bytes": ram_used_bytes,
            "ram_budget_bytes": ram_budget_bytes,
            "pinned_used_bytes": pinned_used_bytes,
            "pinned_budget_bytes": pinned_budget_bytes,
            "slots_used": slots_used,
            "max_slots": max_slots,
            "radix_blocks": radix_blocks,
            "radix_bytes": radix_bytes,
            "radix_stride": radix_stride,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_scales_across_system_ram_tiers() {
        // 128 GiB machine with 100 GiB free -> 32 GiB RAM budget, 2 GiB pinned, 64 slots.
        let b128 = PrefixBudget::compute(true, true, Some(128 * 1024), Some(100 * 1024), None, None, None);
        assert_eq!(b128.max_slots, 64);
        assert_eq!(b128.ram_budget_bytes, 32 * 1024 * 1024 * 1024);
        assert_eq!(b128.pinned_budget_bytes, 2 * 1024 * 1024 * 1024);

        // 64 GiB machine with 48 GiB free -> 16 GiB RAM budget, 2 GiB pinned.
        let b64 = PrefixBudget::compute(true, true, Some(64 * 1024), Some(48 * 1024), None, None, None);
        assert_eq!(b64.ram_budget_bytes, 16 * 1024 * 1024 * 1024);
        assert_eq!(b64.pinned_budget_bytes, 2 * 1024 * 1024 * 1024);

        // 32 GiB machine with 16 GiB free -> 4 GiB RAM budget, 512 MiB pinned.
        let b32 = PrefixBudget::compute(true, true, Some(32 * 1024), Some(16 * 1024), None, None, None);
        assert_eq!(b32.ram_budget_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(b32.pinned_budget_bytes, 512 * 1024 * 1024);

        // 16 GiB machine with 6 GiB free -> 1.5 GiB RAM budget, 512 MiB pinned.
        let b16 = PrefixBudget::compute(true, true, Some(16 * 1024), Some(6 * 1024), None, None, None);
        assert_eq!(b16.ram_budget_bytes, 1536 * 1024 * 1024);
        assert_eq!(b16.pinned_budget_bytes, 512 * 1024 * 1024);
    }

    #[test]
    fn explicit_overrides_respect_safety_caps_and_disable_mode() {
        // Explicit 64 GiB RAM + 8 GiB pinned on 128 GiB machine -> honored.
        let b = PrefixBudget::compute(
            true,
            true,
            Some(128 * 1024),
            Some(96 * 1024),
            Some(96),
            Some(65_536),
            Some(8_192),
        );
        assert_eq!(b.max_slots, 96);
        assert_eq!(b.ram_budget_bytes, 64 * 1024 * 1024 * 1024);
        assert_eq!(b.pinned_budget_bytes, 8 * 1024 * 1024 * 1024);

        // Explicit 96 GiB RAM on 32 GiB machine -> clamped to 75% of physical (24 GiB) and pinned <= 12.5% (4 GiB).
        let clamped = PrefixBudget::compute(
            true,
            true,
            Some(32 * 1024),
            Some(20 * 1024),
            Some(999),
            Some(98_304),
            Some(8_192),
        );
        assert_eq!(clamped.max_slots, MAX_SLOTS);
        assert_eq!(clamped.ram_budget_bytes, 24 * 1024 * 1024 * 1024);
        assert_eq!(clamped.pinned_budget_bytes, 4 * 1024 * 1024 * 1024);

        // Disabled or slots=1 disables pinned budget safely.
        let off = PrefixBudget::compute(false, true, Some(128 * 1024), Some(100 * 1024), None, None, None);
        assert_eq!(off.max_slots, 1);
        assert_eq!(off.ram_budget_bytes, 0);
        assert_eq!(off.pinned_budget_bytes, 0);

        let one = PrefixBudget::compute(true, true, Some(128 * 1024), Some(100 * 1024), Some(1), None, None);
        assert_eq!(one.max_slots, 1);
        assert_eq!(one.pinned_budget_bytes, 0);
    }

    #[test]
    fn telemetry_tracks_hit_rate_and_breakdown() {
        let mut t = PrefixTelemetry::new("qwen4");
        t.record_checkout(HitKind::Miss, 0, 0.0);
        t.record_checkout(HitKind::GpuRadix, 4096, 4.2);
        t.record_checkout(HitKind::RamRadix, 8192, 22.5);
        t.record_checkout(HitKind::GpuLive, 8500, 0.0);
        let j = t.to_json(500, 1000, 100, 200, 2, 64, 4, 400, 2048);
        assert_eq!(j["requests"], 4);
        assert_eq!(j["hits"], 3);
        assert_eq!(j["misses"], 1);
        assert!((j["hit_rate"].as_f64().unwrap() - 0.75).abs() < 1e-9);
        assert_eq!(j["breakdown"]["gpu_radix"], 1);
        assert_eq!(j["breakdown"]["ram_radix"], 1);
        assert_eq!(j["last_hit"], "gpu_live");
        assert_eq!(j["radix_blocks"], 4);
    }
}
