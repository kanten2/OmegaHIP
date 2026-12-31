//! Centralized runtime configuration and environment switch parsing for Qwen4.
use super::{Result, FIRST_SPARSE};
use crate::hip_core::DeviceInfo;

pub(super) const BW_MOE: u8 = 1;
pub(super) const BW_HC: u8 = 2;
pub(super) const BW_DENSE: u8 = 4;
pub(super) const BW_SMALL: u8 = 8;
pub(super) const BW_ALL: u8 = BW_MOE | BW_HC | BW_DENSE | BW_SMALL;
pub(super) const BW_WINNERS: u8 = BW_MOE | BW_DENSE | BW_SMALL;
pub(super) const BW_SYMBOLS: [&str; 39] = [
    "q4_bw_moe_down_sub16",
    "q4_bw_moe_down_q4k",
    "q4_bw_moe_down_q5k",
    "q4_bw_moe_down_q6k",
    "q4_bw_moe_gu_fused",
    "q4_bw_moe_gu_fused_k",
    "q4_bw_hc_down_split4",
    "q4_bw_hc_down_reduce",
    "q4_bw_q8_wave1",
    "q4_bw_q6_wave1",
    "q4_bw_q5k_wave1",
    "q4_bw_q4k_wave1",
    "q4_bw_q8_pair_cta256",
    "q4_bw_q8_m2",
    "q4_bw_q8_m3",
    "q4_bw_q8_m4",
    "q4_bw_q8_m8",
    "q4_bw_q6_m2",
    "q4_bw_q6_m3",
    "q4_bw_q6_m4",
    "q4_bw_q6_m7",
    "q4_bw_q6_m8",
    "q4_bw_q5k_m2",
    "q4_bw_q5k_m3",
    "q4_bw_q5k_m4",
    "q4_bw_q5k_m8",
    "q4_bw_hc_down_m2",
    "q4_bw_hc_down_m3",
    "q4_bw_hc_down_m4",
    "q4_bw_hc_down_m8",
    "q4_bw_hc_up_mix_q6_m1",
    "q4_bw_hc_up_mix_q6_m2",
    "q4_bw_hc_up_mix_q6_m3",
    "q4_bw_hc_up_mix_q6_m4",
    "q4_bw_hc_up_mix_q6_m8",
    "q4_bw_hc_up_mix_q8_m1",
    "q4_bw_hc_up_mix_q8_m2",
    "q4_bw_hc_up_mix_q8_m3",
    "q4_bw_hc_up_mix_q8_m4",
];
pub(super) const BW_MTP_SYMBOLS: [&str; 84] = [
    "q4_bw_q8_pair_m2",
    "q4_bw_q8_pair_m3",
    "q4_bw_q8_pair_m4",
    "q4_bw_q8_pair_m8",
    "q4_bw_router_m2",
    "q4_bw_router_m3",
    "q4_bw_router_m4",
    "q4_bw_router_m8",
    "q4_bw_bf16_m2",
    "q4_bw_bf16_m3",
    "q4_bw_bf16_m4",
    "q4_bw_moe_dedup_small",
    "q4_bw_moe_dedup_64",
    "q4_bw_moe_gu_dedup_iq3xxs",
    "q4_bw_moe_gu_dedup_iq4xs",
    "q4_bw_moe_gu_dedup_iq3s",
    "q4_bw_moe_down_sub16_dedup_iq4xs",
    "q4_bw_moe_down_sub16_dedup_iq3s",
    "q4_bw_moe_down_q4k_dedup",
    "q4_bw_hc_up_mix_q8_m8",
    "q4_bw_hc_up_mix_q6_wide",
    "q4_bw_q6_argmax_m2",
    "q4_bw_q6_argmax_m3",
    "q4_bw_q6_argmax_m4",
    "q4_bw_q6_argmax_m8",
    "q4_bw_argmax_batch_pass2",
    "q4_bw_q6_lds_m8",
    "q4_bw_q6_lds_m3",
    "q4_bw_q6_lds_m4",
    "q4_bw_q5k_lds_m3",
    "q4_bw_q5k_lds_m4",
    "q4_bw_q5k_lds_m8",
    "q4_bw_hc_up_mix_q8_wide",
    "q4_bw_hc_down_wide",
    "q4_bw_hc_head_mix_pack",
    "q4_gdn_state_step_s0",
    "q4_gdn_restore_all",
    "q4_bw_router_shared_gu_m2",
    "q4_bw_router_shared_gu_m3",
    "q4_bw_router_shared_gu_m4",
    "q4_bw_router_shared_gu_m8",
    "q4_router_select_dedup",
    "q4_bw_moe_down_shared_iq4xs_m2",
    "q4_bw_moe_down_shared_iq4xs_m3",
    "q4_bw_moe_down_shared_iq4xs_m4",
    "q4_bw_moe_down_shared_iq4xs_m8",
    "q4_bw_moe_down_shared_iq3s_m2",
    "q4_bw_moe_down_shared_iq3s_m3",
    "q4_bw_moe_down_shared_iq3s_m4",
    "q4_bw_moe_down_shared_iq3s_m8",
    "q4_bw_moe_down_shared_q4k_m2",
    "q4_bw_moe_down_shared_q4k_m3",
    "q4_bw_moe_down_shared_q4k_m4",
    "q4_bw_moe_down_shared_q4k_m8",
    "q4_merge_add_norm_pack",
    "q4_gdn_conv_silu_l2_ba_lazy",
    "q4_gdn_state_step_lazy",
    "q4_gdn_norm_gate_pack_strided",
    "q4_gdn_flush_all",
    "graph_ple_conv_lazy",
    "q4_ple_flush",
    "q4_gqa_qknorm_rope_kv_split",
    "q4_gqa_scores_split",
    "q4_gqa_probs_split",
    "q4_gqa_values_split",
    "q4_qsa_scores_compact_split",
    "q4_qsa_probs_compact_split",
    "q4_qsa_values_compact_split",
    "q4_gqa_qknorm_rope_kv_split_lazy",
    "q4_gqa_scores_split_lazy",
    "q4_gqa_probs_split_lazy",
    "q4_gqa_values_split_lazy",
    "q4_qsa_scores_compact_split_lazy",
    "q4_qsa_probs_compact_split_lazy",
    "q4_qsa_values_compact_split_lazy",
    "q4_tap_copy",
    "q4_p26d_load_stage",
    "q4_p26d_publish_ids",
    "q4_bw_router_shared_gu_pack_m2",
    "q4_bw_router_shared_gu_pack_m3",
    "q4_bw_router_shared_gu_pack_m4",
    "q4_bw_router_shared_gu_pack_m8",
    "q4_bw_moe_gu_pack_dedup_iq4xs",
    "q4_bw_moe_gu_pack_dedup_iq3s",
];

// Only verified XTX cards may use Phase 20. A master rollback always wins.
pub(super) fn phase20_flag_from(xtx: bool, auto: bool, master: Option<&str>, specific: Option<&str>) -> bool {
    if !xtx || !matches!(master, None | Some("1")) {
        return false;
    }
    match specific {
        None => auto || master == Some("1"),
        Some(value) => value == "1",
    }
}

#[inline]
pub(super) fn phase20_flag(hip: &super::QwenHip, name: &str) -> bool {
    if !hip.api.verified_xtx { return false; }
    let master = std::env::var("QWEN4_PHASE20").ok();
    let specific = std::env::var(name).ok();
    phase20_flag_from(true, crate::autoconfig::autoconfig_enabled(), master.as_deref(), specific.as_deref())
}

pub(super) fn phase24_flag_from(
    xtx: bool,
    auto: bool,
    master20: Option<&str>,
    master24: Option<&str>,
    specific: Option<&str>,
) -> bool {
    if !xtx || matches!(master20, Some("0")) {
        return false;
    }
    phase20_flag_from(xtx, auto, master24, specific)
}

#[inline]
pub(super) fn phase24_flag(hip: &super::QwenHip, name: &str) -> bool {
    if !hip.api.verified_xtx { return false; }
    let master20 = std::env::var("QWEN4_PHASE20").ok();
    let master24 = std::env::var("QWEN4_PHASE24").ok();
    let specific = std::env::var(name).ok();
    phase24_flag_from(
        true,
        crate::autoconfig::autoconfig_enabled(),
        master20.as_deref(),
        master24.as_deref(),
        specific.as_deref(),
    )
}

pub(super) fn phase26b_flag_from(
    xtx: bool,
    auto: bool,
    master20: Option<&str>,
    master24: Option<&str>,
    master26b: Option<&str>,
    specific: Option<&str>,
) -> bool {
    if !xtx || matches!(master20, Some("0")) || matches!(master24, Some("0")) {
        return false;
    }
    phase20_flag_from(xtx, auto, master26b, specific)
}

#[inline]
pub(super) fn phase26b_flag(hip: &super::QwenHip, name: &str) -> bool {
    if !hip.api.verified_xtx { return false; }
    let master20 = std::env::var("QWEN4_PHASE20").ok();
    let master24 = std::env::var("QWEN4_PHASE24").ok();
    let master26b = std::env::var("QWEN4_PHASE26B").ok();
    let specific = std::env::var(name).ok();
    phase26b_flag_from(
        true,
        crate::autoconfig::autoconfig_enabled(),
        master20.as_deref(),
        master24.as_deref(),
        master26b.as_deref(),
        specific.as_deref(),
    )
}

pub(super) fn phase26d_flag_from(
    xtx: bool,
    auto: bool,
    master20: Option<&str>,
    master24: Option<&str>,
    master26b: Option<&str>,
    master26d: Option<&str>,
    specific: Option<&str>,
) -> bool {
    if !xtx
        || matches!(master20, Some("0"))
        || matches!(master24, Some("0"))
        || matches!(master26b, Some("0"))
    {
        return false;
    }
    phase20_flag_from(xtx, auto, master26d, specific)
}

#[inline]
pub(super) fn phase26d_flag(hip: &super::QwenHip, name: &str) -> bool {
    if !hip.api.verified_xtx { return false; }
    let master20 = std::env::var("QWEN4_PHASE20").ok();
    let master24 = std::env::var("QWEN4_PHASE24").ok();
    let master26b = std::env::var("QWEN4_PHASE26B").ok();
    let master26d = std::env::var("QWEN4_PHASE26D").ok();
    let specific = std::env::var(name).ok();
    phase26d_flag_from(
        true,
        crate::autoconfig::autoconfig_enabled(),
        master20.as_deref(),
        master24.as_deref(),
        master26b.as_deref(),
        master26d.as_deref(),
        specific.as_deref(),
    )
}

pub(super) fn phase30_flag_from(
    xtx: bool,
    _auto: bool,
    master20: Option<&str>,
    master30: Option<&str>,
    specific: Option<&str>,
) -> bool {
    // Opt-in only: Phase 20-D + Phase 26-D HIP Graphs already saturate launch overhead (+0.03% net on 7-task ABBA).
    if !xtx || matches!(master20, Some("0")) || matches!(master30, Some("0")) {
        return false;
    }
    match specific {
        Some(value) => value == "1",
        None => master30 == Some("1"),
    }
}

#[inline]
pub(super) fn phase30_flag(hip: &super::QwenHip, name: &str) -> bool {
    if !hip.api.verified_xtx { return false; }
    let master20 = std::env::var("QWEN4_PHASE20").ok();
    let master30 = std::env::var("QWEN4_PHASE30").ok();
    let specific = std::env::var(name).ok();
    phase30_flag_from(
        true,
        crate::autoconfig::autoconfig_enabled(),
        master20.as_deref(),
        master30.as_deref(),
        specific.as_deref(),
    )
}

pub(super) fn bw_mask(eligible: bool, setting: Option<&str>) -> Result<u8> {
    let Some(raw) = setting else {
        return Ok(if eligible { BW_WINNERS } else { 0 });
    };
    let mut mask = 0u8;
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match part {
            "0" | "off" => return Ok(0),
            "1" => mask |= BW_WINNERS,
            "all" => mask |= BW_ALL,
            "moe" => mask |= BW_MOE,
            "hc" => mask |= BW_HC,
            "dense" => mask |= BW_DENSE,
            "small" => mask |= BW_SMALL,
            _ => {
                return Err(
                    "QWEN4_DECODE_BW expects 0, 1, all, or comma-separated moe,hc,dense,small"
                        .into(),
                )
            }
        }
    }
    Ok(if eligible { mask } else { 0 })
}

pub(super) fn decode_mask(eligible: bool, setting: Option<&str>) -> Result<u8> {
    let mask = match setting {
        Some("0") => 0,
        None | Some("1") => 7,
        Some("controls") => 1,
        Some("pair") => 2,
        Some("argmax") => 4,
        _ => return Err("QWEN4_DECODE_FAST expects 0, 1, controls, pair or argmax".into()),
    };
    Ok(if eligible { mask } else { 0 })
}

pub(super) fn mtp_switch(eligible: bool, name: &str, value: Option<&str>) -> Result<bool> {
    match value {
        None => Ok(eligible
            && matches!(
                name,
                "QWEN4_MTP_VERIFY_FAST" | "QWEN4_MTP_CALIBRATED" | "QWEN4_MTP_ADAPTIVE"
            )),
        Some("0") => Ok(false),
        Some("1") => Ok(eligible),
        _ => Err(format!("{name} expects 0 or 1").into()),
    }
}

pub(super) struct Qwen4Config {
    pub xtx: bool,
    pub fast: bool,
    pub use_wide: bool,
    pub wide_auto: bool,
    pub auto_w1024: bool,
    pub batch_override: Option<String>,
    pub use_mtp: bool,
    pub reserve: usize,
    pub total_budget: usize,
    pub fused: bool,
    pub scalar_graph: bool,
    pub verify_graph: bool,
    pub decode_fast: u8,
    pub decode_bw: u8,
    pub hc_fused: bool,
    pub moe_wave: bool,
    pub parallel: bool,
    pub coarse: bool,
    pub detail: bool,
    pub profile: bool,
    pub ple_mode: String,
    pub ple_bench: bool,
    pub prefix_cache: bool,
    pub verify_fast: bool,
    pub calibrated: bool,
    pub adaptive_requested: bool,
}

impl Qwen4Config {
    pub fn load(
        caps: &DeviceInfo,
        server: bool,
        max_pos: usize,
        total: usize,
        dflash_bytes: Option<usize>,
        extra_mtp: impl FnOnce() -> Result<usize>,
    ) -> Result<Self> {
        let xtx = crate::autoconfig::verified_xtx(caps);
        let setting = std::env::var_os("QWEN4_MTP");
        let auto = setting.is_none()
            && dflash_bytes.is_none()
            && server
            && crate::autoconfig::autoconfig_enabled()
            && crate::autoconfig::qwen4_mtp_default(caps)
            && ["QWEN4_HC_FUSED", "QWEN4_MOE_WAVE"]
                .iter()
                .all(|key| std::env::var(key).map_or(true, |v| v == "1"));
        let batch_override = std::env::var("QWEN4_PREFILL_BATCH").ok();
        let requested = std::env::var("QWEN4_PREFILL_FAST");
        let fast = requested.as_deref().map_or_else(
            |_| server && crate::autoconfig::autoconfig_enabled() && xtx,
            |v| v == "1",
        );
        // Extra prompt scratch and transposed V. No change to the verification journal.
        let wide = matches!(batch_override.as_deref(), Some("128" | "256" | "512" | "1024"))
            || (batch_override.is_none() && fast);
        let use_wide = wide && fast && caps.gcn_arch_name.split(':').next() == Some("gfx1100");
        let wide_auto = use_wide && crate::autoconfig::q4_wide_auto(xtx);
        let base_width = match batch_override.as_deref() {
            Some("1024") => 1024,
            Some("512") => 512,
            Some("256") => 256,
            Some("128") => 128,
            _ => if wide_auto { 512 } else { crate::autoconfig::q4_gemm_rows(false) },
        };
        let mut total_budget = total
            + if wide {
                if use_wide {
                    crate::autoconfig::q4_gemm_extra_for_width(base_width)
                } else {
                    0
                }
            } else if fast {
                8 << 20
            } else {
                0
            };
        let (reserve, use_mtp) = if let Some(df_bytes) = dflash_bytes {
            (df_bytes, false)
        } else if setting.as_deref() == Some(std::ffi::OsStr::new("1")) {
            let r = extra_mtp()?;
            (r, r != 0)
        } else if auto {
            let r = extra_mtp()
                .ok()
                .filter(|n| {
                    crate::autoconfig::budget(
                        "qwen4exp",
                        caps.vram_free_bytes,
                        total_budget + n,
                        max_pos,
                        true,
                        false,
                    )
                    .is_ok()
                })
                .unwrap_or(0);
            (r, r != 0)
        } else {
            (0, false)
        };
        let auto_w1024 = use_wide && crate::autoconfig::q4_auto_1024_requested()
            && crate::autoconfig::q4_upgrade_budget(
                crate::autoconfig::required_bytes("qwen4exp", total_budget.saturating_add(reserve), max_pos, false),
                base_width,
                caps.vram_free_bytes,
            ).is_some();
        if auto_w1024 {
            total_budget = total + crate::autoconfig::q4_gemm_extra_for_width(1024);
        }

        let switch = |name: &str| mtp_switch(xtx, name, std::env::var(name).ok().as_deref());
        let fused = switch("QWEN4_DECODE_FUSED")?;
        let scalar_graph = switch("QWEN4_DECODE_GRAPH")?;
        let verify_graph = switch("QWEN4_MTP_VERIFY_GRAPH")?;
        let verify_fast = switch("QWEN4_MTP_VERIFY_FAST")?;
        let calibrated = switch("QWEN4_MTP_CALIBRATED")?;
        let adaptive_requested = switch("QWEN4_MTP_ADAPTIVE")?;

        let decode_fast = decode_mask(xtx, std::env::var("QWEN4_DECODE_FAST").ok().as_deref())?;
        let decode_bw = bw_mask(xtx, std::env::var("QWEN4_DECODE_BW").ok().as_deref())?;
        let hc_fused = std::env::var("QWEN4_HC_FUSED").map_or(server || use_mtp, |v| v == "1");
        let moe_wave = std::env::var("QWEN4_MOE_WAVE").map_or(server || use_mtp, |v| v == "1");
        let parallel = max_pos >= FIRST_SPARSE
            || std::env::var("QWEN4_GQA_PARALLEL").map_or(server || use_mtp, |v| v == "1");
        let coarse = !server && std::env::var("QWEN4_PROFILE").as_deref() == Ok("coarse");
        let detail = !server && std::env::var("QWEN4_PROFILE").as_deref() == Ok("detail");
        let profile = coarse
            || detail
            || (!server && std::env::var("QWEN4_PROFILE").as_deref() == Ok("1"))
            || std::env::var("QWEN4_DFLASH_PROF").as_deref() == Ok("1");
        let ple_mode = std::env::var("QWEN4_PLE_MODE").unwrap_or_else(|_| "mmap".into());
        if !matches!(ple_mode.as_str(), "mmap" | "ram") {
            return Err("expected QWEN4_PLE_MODE=mmap|ram".into());
        }
        let ple_bench = !server && std::env::var("QWEN4_PLE_BENCH").as_deref() == Ok("1");
        let prefix_cache = (server && std::env::var("QWEN4_PREFIX_CACHE").as_deref() != Ok("0"))
            || (!server
                && (std::env::var("QWEN4_EXTEND").as_deref() == Ok("1")
                    || std::env::var("QWEN4_PREFIX_CACHE").as_deref() == Ok("1")));

        Ok(Self {
            xtx,
            fast,
            use_wide,
            wide_auto,
            auto_w1024,
            batch_override,
            use_mtp,
            reserve,
            total_budget,
            fused,
            scalar_graph,
            verify_graph,
            decode_fast,
            decode_bw,
            hc_fused,
            moe_wave,
            parallel,
            coarse,
            detail,
            profile,
            ple_mode,
            ple_bench,
            prefix_cache,
            verify_fast,
            calibrated,
            adaptive_requested,
        })
    }

    pub fn prefill_width(
        &self,
        caps: &DeviceInfo,
        server: bool,
        all_q8_hc: bool,
    ) -> Result<usize> {
        let width = match self.batch_override.as_deref() {
            Some("32") => 32,
            Some("64") => 64,
            Some("128") => 128,
            Some("256") => 256,
            Some("512") => 512,
            Some("1024") => 1024,
            None if self.fast && self.hc_fused && self.moe_wave => 128,
            None if server
                && crate::autoconfig::autoconfig_enabled()
                && self.hc_fused
                && self.moe_wave
                && caps.name.eq_ignore_ascii_case("AMD Radeon RX 7900 XTX")
                && all_q8_hc =>
            {
                64
            }
            Some("0" | "1") | None => 1,
            _ => return Err("expected QWEN4_PREFILL_BATCH=0|1|32|64|128|256|512|1024".into()),
        };
        Ok(if self.use_wide && width == 128 && self.batch_override.is_none() {
            if self.auto_w1024 {
                1024
            } else {
                crate::autoconfig::q4_gemm_rows(self.wide_auto)
            }
        } else {
            width
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_decode_switch() {
        for name in [
            "QWEN4_MTP_VERIFY_FAST",
            "QWEN4_MTP_CALIBRATED",
            "QWEN4_MTP_ADAPTIVE",
        ] {
            assert!(mtp_switch(true, name, None).unwrap());
            assert!(!mtp_switch(true, name, Some("0")).unwrap());
            assert!(mtp_switch(true, name, Some("1")).unwrap());
            assert!(!mtp_switch(false, name, None).unwrap());
            assert!(!mtp_switch(false, name, Some("1")).unwrap());
            assert!(mtp_switch(true, name, Some("2")).is_err());
        }
        assert_eq!(decode_mask(true, None).unwrap(), 7);
        assert_eq!(decode_mask(false, None).unwrap(), 0);
        assert_eq!(decode_mask(true, Some("0")).unwrap(), 0);
        assert_eq!(decode_mask(true, Some("1")).unwrap(), 7);
        assert_eq!(decode_mask(false, Some("1")).unwrap(), 0);
        assert!(decode_mask(true, Some("2")).is_err());
        assert_eq!(bw_mask(true, None).unwrap(), BW_WINNERS);
        assert_eq!(bw_mask(false, None).unwrap(), 0);
        assert_eq!(bw_mask(true, Some("0")).unwrap(), 0);
        assert_eq!(bw_mask(true, Some("1")).unwrap(), BW_WINNERS);
        assert_eq!(bw_mask(true, Some("all")).unwrap(), BW_ALL);
        assert_eq!(bw_mask(false, Some("1")).unwrap(), 0);
        assert_eq!(
            bw_mask(true, Some("moe,dense,small")).unwrap(),
            BW_MOE | BW_DENSE | BW_SMALL
        );
        assert_eq!(bw_mask(true, Some("hc")).unwrap(), BW_HC);
        assert!(bw_mask(true, Some("bad")).is_err());
    }
}
