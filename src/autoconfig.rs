//! Zero-environment-variable Auto-Config for RDNA3/RDNA4 GGUF inference.
use crate::{gguf::Model as GgufModel, hip_core::DeviceInfo};
use std::{
    error::Error,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MIB: usize = 1024 * 1024;
const WDDM_SAFETY_MARGIN_BYTES: usize = 1024 * MIB;
const INKLING_WORKSPACE_OVERHEAD_BYTES: usize = 1100 * MIB;
const INKLING_DRAFT_OVERHEAD_BYTES: usize = 750 * MIB;
const INKLING_KV_BYTES_PER_1K: usize = 780 * MIB;

#[derive(Clone, Debug)]
pub(crate) struct ServeOptions {
    pub model_path: PathBuf,
    pub runtime_bin: Option<PathBuf>,
    pub draft_path: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    pub context_override: Option<usize>,
    pub model_id: Option<String>,
    pub cpu_only: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct RuntimeProfile {
    pub architecture: String,
    pub model_id: String,
    pub context_length: usize,
    pub prompt_cache_slots: usize,
    pub fast_preload: bool,
    pub prefill_width: usize,
    pub use_wmma_prefill: bool,
    pub use_hip_graph: bool,
    pub use_gpu_sample: bool,
    pub draft_path: Option<PathBuf>,
    pub use_speculative: bool,
}

pub(crate) fn autoconfig_enabled() -> bool {
    std::env::var("INKLING_AUTOCONFIG").as_deref() != Ok("0")
}

// Restrict speculative defaults to the measured card. Explicit opt-in still
// goes through the caller's VRAM budget check on every device.
pub(crate) fn qwen4_mtp_default(dev: &DeviceInfo) -> bool {
    verified_xtx(dev)
}

pub(crate) fn verified_xtx(dev: &DeviceInfo) -> bool {
    dev.name.eq_ignore_ascii_case("AMD Radeon RX 7900 XTX")
        && dev.gcn_arch_name.split(':').next() == Some("gfx1100")
        && (24_064 * MIB..=25_088 * MIB).contains(&dev.vram_total_bytes)
}

// Include a WDDM reserve even when hipMemGetInfo reports the whole board free.
// Qwen4 has a minimum 2048-row allocation; PLE is host mapped. Dense reserves
// space for the live and checkpoint DeltaNet states plus the DFlash journal.
fn gemm_enabled(verified: bool, setting: Option<&std::ffi::OsStr>) -> bool {
    setting.map_or(verified, |v| v == "1")
}

pub(crate) fn gemm_requested(verified: bool) -> bool {
    gemm_enabled(verified, std::env::var_os("QWEN35_GEMM_PREFILL").as_deref())
}

/// Qwen4 only. One extra row uses 23 scratch planes of 72 KiB,
/// paired/gathered expert rows, GQA scores (up to 256 KiB), and PLE input.
// No additional allocation: reuse the pair scratch and inverse permutation.
pub(crate) fn q4_moe_width(wide_auto: bool, mode: Option<&str>) -> usize {
    match mode {
        Some("1" | "8") => 8,
        Some("4") => 4,
        None if wide_auto => 8,
        _ => 0,
    }
}

#[test]
fn q4_moe_default_and_explicit_rollback() {
    assert_eq!(q4_moe_width(true, None), 8);
    assert_eq!(q4_moe_width(false, None), 0);
    assert_eq!(q4_moe_width(true, Some("0")), 0);
    assert_eq!(q4_moe_width(true, Some("4")), 4);
    assert_eq!(q4_moe_width(false, Some("1")), 8);
}

// B-3a was qualified only on the verified XTX wide Prefill path.
pub(crate) fn q4_b3_mode(wide_auto: bool, explicit: Option<&str>) -> Option<&str> {
    explicit.or(wide_auto.then_some("16"))
}

#[test]
fn q4_b3_default_and_rollback() {
    assert_eq!(q4_b3_mode(true, None), Some("16"));
    assert_eq!(q4_b3_mode(false, None), None);
    assert_eq!(q4_b3_mode(true, Some("0")), Some("0"));
    assert_eq!(q4_b3_mode(true, Some("hc8")), Some("hc8"));
}

pub(crate) fn q4_wide_auto(verified: bool) -> bool {
    q4_auto_policy(verified,autoconfig_enabled(),std::env::var_os("QWEN4_GEMM_PREFILL").is_some(),
        std::env::var_os("QWEN4_PREFILL_V2").is_some())
}

fn q4_auto_policy(verified:bool, enabled:bool, explicit_width:bool, explicit_score:bool)->bool {
    verified && enabled && !explicit_width && !explicit_score
}

#[test]
fn q4_wide_auto_and_rollback() {
    assert!(q4_auto_policy(true,true,false,false));
    for flags in [(false,true,false,false),(true,false,false,false),(true,true,true,false),
                  (true,true,false,true),(true,true,true,true)] {
        assert!(!q4_auto_policy(flags.0,flags.1,flags.2,flags.3));
    }
    assert_eq!((512-128)*2304*1024,864*MIB);
    assert_eq!(q4_gemm_extra_for_width(128), 0);
    assert_eq!(q4_gemm_extra_for_width(256), 288*MIB);
    assert_eq!(q4_gemm_extra_for_width(512), 864*MIB);
    assert_eq!(q4_gemm_extra_for_width(1024), 1888*MIB);
}

pub(crate) fn q4_gemm_rows(auto:bool) -> usize {
    if let Ok(b) = std::env::var("QWEN4_PREFILL_BATCH") {
        match b.as_str() {
            "1024" => return 1024,
            "512" => return 512,
            "256" => return 256,
            "128" => return 128,
            _ => {}
        }
    }
    if auto {return 512;}
    match std::env::var("QWEN4_GEMM_PREFILL").as_deref() {
        Ok("1" | "hc" | "delta" | "attn" | "hc+delta" | "hc+attn" | "delta+attn" | "wide") => match std::env::var("QWEN4_GEMM_MAX").as_deref() {
            Ok("256") => 256,
            Ok("128") => 128,
            _ => 512,
        },
        _ => 128,
    }
}

pub(crate) fn q4_gemm_extra_for_width(rows: usize) -> usize {
    if rows <= 128 {
        0
    } else if rows <= 512 {
        (rows - 128) * 2304 * 1024
    } else {
        (512 - 128) * 2304 * 1024 + (rows - 512) * 2048 * 1024
    }
}

pub(crate) fn q4_gemm_extra(auto:bool) -> usize {
    q4_gemm_extra_for_width(q4_gemm_rows(auto))
}

pub(crate) fn q4_auto_1024_requested() -> bool {
    std::env::var_os("QWEN4_PREFILL_BATCH").is_none()
        && std::env::var("QWEN4_PREFILL_FAST").map_or(true, |v| v == "1")
        && std::env::var("QWEN4_PREFILL_FAST_WMMA").as_deref() == Ok("1")
        && std::env::var("QWEN4_AUTO_W1024").as_deref() != Ok("0")
}

// Replace the base workspace, including when a manual GEMM policy starts at 128/256.
pub(crate) fn q4_upgrade_budget(required:usize, rows:usize, cap:usize)->Option<usize> {
    let delta=q4_gemm_extra_for_width(1024).checked_sub(q4_gemm_extra_for_width(rows))?;
    required.checked_add(delta).filter(|&n| n<=cap)
}

#[test]
fn q4_upgrade_preserves_draft_and_reserve() {
    let base=20usize<<30;
    let cap=base+1888*MIB;
    for rows in [128,256,512] {
        let required=base+q4_gemm_extra_for_width(rows);
        assert_eq!(q4_upgrade_budget(required,rows,cap),Some(cap));
        assert_eq!(q4_upgrade_budget(required,rows,cap-1),None);
    }
}

pub(crate) fn required_bytes(arch:&str, weight:usize, ctx:usize, draft:bool) -> usize {
    let (workspace,kv,draft_bytes)=match arch {
        // Extra headroom over the old workspace for 512 rows and draft features.
        // 1024 MiB + KV covers observed 27B peaks before adding the WDDM reserve.
        "qwen35-gemm" => (1024*MIB,ctx.saturating_mul(128*1024),1536*MIB),
        // 9B has 8 GQA layers, 4 KV heads of 256 elements, shared FP16 K and V.
        // 576 MiB covers recurrent snapshots, scratch and runtime overhead.
        "qwen35-9b" => (576*MIB,ctx.saturating_mul(8*4*256*4),0),
        "inkling2_loop" => (INKLING_WORKSPACE_OVERHEAD_BYTES,
            ctx.div_ceil(1024).saturating_mul(INKLING_KV_BYTES_PER_1K),INKLING_DRAFT_OVERHEAD_BYTES),
        "qwen4exp" => (512*MIB,if ctx<=4096{ctx.max(2048).saturating_mul(96*1024)}else{ctx.saturating_mul(27*1024).max(384*MIB)},0),
        "muse-glimmer" => (256*MIB,80*MIB+ctx.saturating_mul(13*2*128*4),2048*MIB),
        _ => (768*MIB,ctx.saturating_mul(128*1024),1536*MIB),
    };
    weight.saturating_add(workspace).saturating_add(kv)
        .saturating_add(if draft {draft_bytes} else {0})
        .saturating_add(WDDM_SAFETY_MARGIN_BYTES)
}

pub(crate) fn budget(arch:&str, free:usize, weight:usize, cap:usize, fixed:bool, draft:bool)
    -> Result<(usize,bool)> {
    let min=if arch=="qwen4exp" {2048} else {512};
    for ctx in [cap,131072,65536,32768,16384,8192,4096,2048,512] {
        if ctx>cap || (ctx!=cap && (fixed || ctx<min)) {continue;}
        if required_bytes(arch,weight,ctx,false)<=free {
            return Ok((ctx,draft && required_bytes(arch,weight,ctx,true)<=free));
        }
    }
    let ctx=if fixed {cap} else {min.min(cap)};
    let needed=required_bytes(arch,weight,ctx,false);
    Err(format!("Insufficient free VRAM for {arch}: {} MiB available, estimated {} MiB required \
        (weights {} MiB + KV/context {ctx}, workspace and 1024 MiB WDDM reserve, draft off). \
        Free VRAM, reduce --ctx or choose a smaller model.",
        free/MIB,needed.div_ceil(MIB),weight.div_ceil(MIB)).into())
}

const WMMA_FLAGS:[&str;5]=["INKLING_PREFILL_NVFP4_GATE_WMMA","INKLING_PREFILL_NVFP4_DOWN_WMMA",
    "INKLING_PREFILL_Q_GATE_WMMA","INKLING_PREFILL_O_WMMA","QWEN35_DENSE_WMMA"];

fn disabled_wmma(device:&DeviceInfo)->&'static [&'static str] {
    if device.has_wmma { &[] } else { &WMMA_FLAGS }
}

// Called during Windows server startup. Kernel loaders also enforce this
// independently of environment variables, including on the CLI.
pub(crate) fn apply_safety(device:&DeviceInfo) {
    for key in disabled_wmma(device) {
        unsafe { std::env::set_var(key,"0"); }
    }
}

/// Choose the largest safe Inkling 2 context length within the available VRAM budget.
pub(crate) fn choose_inkling2_context(
    vram_free_bytes: usize,
    weight_bytes: usize,
    has_draft: bool,
) -> usize {
    if vram_free_bytes == 0 {
        return 4096;
    }
    let usable = vram_free_bytes.saturating_sub(WDDM_SAFETY_MARGIN_BYTES);
    let fixed = weight_bytes
        .saturating_add(INKLING_WORKSPACE_OVERHEAD_BYTES)
        .saturating_add(if has_draft { INKLING_DRAFT_OVERHEAD_BYTES } else { 0 });
    let kv_budget = usable.saturating_sub(fixed);
    for &ctx in &[4096usize, 2048, 512] {
        let needed = (ctx / 1024).max(1) * INKLING_KV_BYTES_PER_1K;
        if kv_budget >= needed {
            return ctx;
        }
    }
    512
}

/// Compute exact FP16 KV cache bytes per token for `StdTransformer` architectures
/// (including 1-head compressed Absorbed MLA and asymmetric Legacy MLA).
fn std_kv_bytes_per_token(gguf: &GgufModel) -> usize {
    let total_blocks = gguf.meta_u64("block_count").unwrap_or(32) as usize;
    let nextn = gguf.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
    let layers = total_blocks.saturating_sub(nextn).max(1);
    if gguf.architecture() == "deepseek2" && gguf.tensors.contains_key("blk.0.attn_k_b.weight") {
        let kv_lora = gguf.meta_u64("attention.kv_lora_rank").unwrap_or(512) as usize;
        let rope_d = gguf.meta_u64("rope.dimension_count").unwrap_or(64) as usize;
        (layers * (kv_lora + rope_d) * 2).max(1)
    } else if gguf.architecture() == "deepseek2" {
        let heads = gguf.meta_u64("attention.head_count").unwrap_or(16) as usize;
        let k_d = gguf.meta_u64("attention.key_length").unwrap_or(192) as usize;
        let v_d = gguf.meta_u64("attention.value_length").unwrap_or(128) as usize;
        (layers * heads * (k_d + v_d) * 2).max(1)
    } else {
        let kv_heads = gguf
            .meta_u64("attention.head_count_kv")
            .or_else(|| gguf.meta_u64("attention.head_count"))
            .unwrap_or(8) as usize;
        let k_d = gguf.meta_u64("attention.key_length").unwrap_or(128) as usize;
        let v_d = gguf.meta_u64("attention.value_length").unwrap_or(k_d as u64) as usize;
        (layers * kv_heads * (k_d + v_d) * 2).max(1)
    }
}

/// Choose a safe context length for standard and hybrid (Gated DeltaNet + GQA) Transformer GGUFs.
pub(crate) fn choose_generic_context(
    vram_free_bytes: usize,
    weight_bytes: usize,
    gguf: &GgufModel,
) -> usize {
    let model_max = gguf.meta_u64("context_length").unwrap_or(8192) as usize;
    // Cap default auto-selected context at 8192 for >=18 GiB models on 24 GiB cards
    // (leaves >2 GiB WDDM headroom and keeps RAM park/unpark < 10 ms); --ctx overrides freely.
    let default_cap = if weight_bytes >= 18 * 1024 * MIB { 8192 } else { 16384 };
    let target_cap = model_max.min(default_cap);
    if vram_free_bytes == 0 {
        return target_cap.min(4096);
    }
    let total_blocks = gguf.meta_u64("block_count").unwrap_or(32) as usize;
    let nextn = gguf.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
    let active_layers = total_blocks.saturating_sub(nextn).max(1);
    let interval = gguf.meta_u64("full_attention_interval").unwrap_or(1) as usize;
    let gqa_layers = if interval > 1 {
        (0..active_layers).filter(|&il| (il + 1) % interval == 0).count().max(1)
    } else {
        active_layers
    };
    let rec_layers = active_layers.saturating_sub(gqa_layers);
    let ssm_state = gguf.meta_u64("ssm.state_size").unwrap_or(0) as usize;
    let ssm_h_v = gguf.meta_u64("ssm.time_step_rank").unwrap_or(0) as usize;
    let ssm_fixed_bytes = rec_layers * ssm_h_v * ssm_state * ssm_state * 4 + rec_layers * 96 * 1024;

    let bytes_per_token = if crate::std_transformer::is_std_arch(gguf.architecture()) {
        std_kv_bytes_per_token(gguf)
    } else {
        let kv_heads = gguf.meta_u64("attention.head_count_kv").unwrap_or(8) as usize;
        let head_dim = gguf.meta_u64("attention.key_length").unwrap_or(128) as usize;
        // FP16 K + FP16 V = 4 bytes per element per full-attention layer.
        (gqa_layers * kv_heads * head_dim * 4).max(1)
    };
    let usable = vram_free_bytes.saturating_sub(WDDM_SAFETY_MARGIN_BYTES);
    let fixed_overhead = weight_bytes
        .saturating_add(ssm_fixed_bytes)
        .saturating_add(256 * MIB);
    let kv_budget = usable.saturating_sub(fixed_overhead);
    let max_fit = kv_budget / bytes_per_token;
    for &ctx in &[16384usize, 8192, 4096, 2048, 512] {
        if ctx <= target_cap && ctx <= max_fit {
            return ctx;
        }
    }
    512
}

fn find_sibling_dflash_draft(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".gguf") && name.contains("dflash") && name.contains("draft") {
            return Some(path);
        }
    }
    None
}

fn find_sibling_muse_dflash(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || path == model_path { continue; }
        let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".gguf") && name.contains("dflash") && name.contains("muse") {
            return Some(path);
        }
    }
    None
}

impl RuntimeProfile {
    pub(crate) fn detect(
        device: Option<&DeviceInfo>,
        gguf: &GgufModel,
        opts: &ServeOptions,
    ) -> Result<Self> {
        let architecture = gguf.architecture().to_owned();
        let model_id = opts
            .model_id
            .clone()
            .or_else(|| {
                opts.model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| architecture.clone());

        let mut draft_path = opts
            .draft_path
            .clone()
            .or_else(|| (architecture=="inkling2_loop").then(||std::env::var_os("INKLING_SPEC_DRAFT_GGUF")).flatten().map(PathBuf::from))
            .or_else(|| {
                if architecture == "inkling2_loop" && std::env::var("INKLING_SPEC_DFLASH2").as_deref() != Ok("0") {
                    find_sibling_dflash_draft(&opts.model_path) } else if architecture == "muse-glimmer" && std::env::var("MUSE_DFLASH").as_deref() != Ok("0") { find_sibling_muse_dflash(&opts.model_path)
                } else {
                    None
                }
            });

        let weight_bytes = weights(gguf)?;
        let vram_free = device.map_or(0, |d| d.vram_free_bytes);
        let env_ctx = std::env::var("INKLING_CONTEXT_LENGTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let requested = if architecture == "inkling2_loop" {
            env_ctx.or(opts.context_override)
        } else {
            opts.context_override
        };
        let mut context_length = requested.unwrap_or_else(|| {
            if architecture=="qwen4exp" {return 4096;}
            if architecture=="qwen35" {return 2048;}
            if architecture == "inkling2_loop" {
                choose_inkling2_context(vram_free, weight_bytes, draft_path.is_some())
            } else {
                choose_generic_context(vram_free, weight_bytes, gguf)
            }
        });

        if let Some(dev)=device {
            let draft=draft_path.is_some() && (architecture=="qwen35" || architecture=="qwen4exp" ||
                (architecture=="inkling2_loop" && std::env::var("INKLING_SPEC_DFLASH2").as_deref()!=Ok("0")) || (architecture=="muse-glimmer" && std::env::var("MUSE_DFLASH").as_deref()!=Ok("0")));
            let gpu=crate::doctor::gpu(dev);
            let plan=estimate(gguf, draft_path.as_deref().filter(|_|draft), &gpu,
                &crate::doctor::system(), requested,Some(vram_free))?;
            eprintln!("AUTOCONFIG memory={plan}");
            crate::startup::set("fitness",plan.clone());
            if let Some(reason)=crate::catalog::refusal(&plan){return Err(reason.into())}
            let ctx=plan["context"].as_u64().unwrap() as usize;
            let keep=plan["draft"].as_bool().unwrap();
            if !keep && architecture=="qwen4exp" {
                unsafe{std::env::set_var("QWEN4_MTP","0");}
            }
            if plan["compact"]==true {
                // Managed workers restore these model-specific variables between loads.
                unsafe{match architecture.as_str(){
                    "qwen4exp"=>for (k,v) in [("QWEN4_PREFIX_CACHE","0"),("QWEN4_PREFILL_BATCH","32"),("QWEN4_PREFILL_FAST","0")]{std::env::set_var(k,v);},
                    "inkling2_loop"=>std::env::set_var("INKLING_PROMPT_CACHE_SLOTS","1"),
                    _=>std::env::set_var("QWEN35_COMPACT","1"),
                }}
            }else if plan["batch128"]==true && architecture=="qwen4exp" {
                unsafe{std::env::set_var("QWEN4_PREFILL_BATCH","128");}
            }
            context_length=ctx;
            if draft && !keep {
                eprintln!("AUTOCONFIG incompatible embedding or insufficient VRAM for {architecture} draft at ctx={ctx}, using normal generation");
                draft_path=None;
            }
            eprintln!("HIP gcnArchName={} free_mib={} weights_mib={} ctx={} wmma_supported={}",
                dev.gcn_arch_name,vram_free/MIB,weight_bytes.div_ceil(MIB),ctx,dev.has_wmma);
        }
        let has_wmma = device.is_some_and(|d| d.has_wmma);
        let supports_graph = device.is_some_and(|d| d.supports_graph);
        let env_prefill_width = std::env::var("INKLING_PREFILL_MODE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let prefill_width = env_prefill_width.unwrap_or_else(|| {
            if !opts.cpu_only && has_wmma && context_length >= 2048 {
                512
            } else if !opts.cpu_only {
                32
            } else {
                8
            }
        });
        let use_speculative = !opts.cpu_only
            && architecture == "inkling2_loop"
            && draft_path.is_some()
            && std::env::var("INKLING_SPEC_DFLASH2").as_deref() != Ok("0");

        Ok(Self {
            architecture,
            model_id,
            context_length,
            prompt_cache_slots: 4,
            fast_preload: true,
            prefill_width,
            use_wmma_prefill: !opts.cpu_only && has_wmma && prefill_width >= 128,
            use_hip_graph: !opts.cpu_only && supports_graph,
            use_gpu_sample: !opts.cpu_only && device.is_some(),
            draft_path,
            use_speculative,
        })
    }

    /// Optimal verified Inkling 2 Mini flag set (equivalent to the tuned router.json preset).
    /// Any explicitly set `INKLING_*` environment variable always overrides these defaults.
    pub(crate) fn inkling2_env_defaults(&self, device: &DeviceInfo) -> Vec<(&'static str, String)> {
        let mut vars: Vec<(&'static str, String)> = vec![
            ("INKLING_CONTEXT_LENGTH", self.context_length.to_string()),
            ("INKLING_PROMPT_CACHE_SLOTS", self.prompt_cache_slots.to_string()),
            ("INKLING_FAST_PRELOAD", if self.fast_preload { "1" } else { "0" }.into()),
            ("INKLING_RESIDENT_WEIGHTS", "1".into()),
            ("INKLING_PREFILL_MODE", self.prefill_width.to_string()),
            ("INKLING_GPU_ROUTE", "1".into()),
            ("INKLING_PREFILL_WORKSPACE", "1".into()),
            ("INKLING_PREFILL_GPU_KV_PREFIX", "1".into()),
            ("INKLING_PREFILL_GPU_KV", "1".into()),
            ("INKLING_PREFILL_GPU_QK", "batch".into()),
            ("INKLING_PREFILL_GPU_VALUE", "1".into()),
            ("INKLING_PREFILL_RESIDENT_QK", "1".into()),
            ("INKLING_PREFILL_RESIDENT_V", "1".into()),
            ("INKLING_PREFILL_POST_O", "1".into()),
            ("INKLING_PREFILL_FFN_MIX", "1".into()),
            ("INKLING_PREFILL_NEXT_ATTENTION", "1".into()),
            ("INKLING_PREFILL_LOOP_ATTENTION", "1".into()),
            ("INKLING_PREFILL_BATCH_CONTROL", "1".into()),
            ("INKLING_PREFILL_BATCH_CONTROL_DOWN", "1".into()),
            ("INKLING_PREFILL_SHARE_EXPERT_INPUT", "1".into()),
            ("INKLING_PREFILL_GAIN_TILE8", "1".into()),
            ("INKLING_PREFILL_EXPERT_MIX", "1".into()),
            ("INKLING_PREFILL_VOCAB", "1".into()),
            ("INKLING_PREFILL_PARALLEL_FFN_RMS", "1".into()),
            ("INKLING_EXPERT_SITU_HANDOFF", "1".into()),
            ("INKLING_EXPERT_GATE_TILE4", "1".into()),
            ("INKLING_CONTROL_PROJECTION_HANDOFF", "1".into()),
            ("INKLING_CONTROL_INPUT_NORM", "1".into()),
            ("INKLING_CONTROL_QKV_UPLOAD", "1".into()),
            ("INKLING_CONTROL_QKV_READBACK", "1".into()),
            ("INKLING_VALUE_O_HANDOFF", "1".into()),
            ("INKLING_DEVICE_ONLY_Q_GATE", "1".into()),
            ("INKLING_Q_GATE_TILE4", "1".into()),
            ("INKLING_GPU_Q5_GATE", "1".into()),
            ("INKLING_GPU_Q8_DOWN", "1".into()),
            ("INKLING_GPU_FFN_CONTROL", "1".into()),
            ("INKLING_FFN_DEVICE_HANDOFF", "1".into()),
            ("INKLING_GPU_RELATIVE_SINK", "1".into()),
            ("INKLING_LOOP_PLANAR", "1".into()),
            ("INKLING_LOOP_MESSAGES", "1".into()),
            ("INKLING_RESIDENT_KV_PARAMS", "1".into()),
            ("INKLING_RESIDENT_SNAPSHOT", "1".into()),
            ("INKLING_RESIDENT_BOUNDARIES", "1".into()),
            ("INKLING_RESIDENT_Q5_INPUT", "1".into()),
            ("INKLING_RESIDENT_EMBEDDING", "1".into()),
            ("INKLING_DECODE_ATTENTION", "1".into()),
            ("INKLING_DECODE_RESIDENT", "full".into()),
            ("INKLING_DECODE_D2A", "1".into()),
            ("INKLING_DECODE_D2B", "1".into()),
            ("INKLING_DECODE_D2C", if self.use_hip_graph { "1" } else { "0" }.into()),
            ("INKLING_DECODE_D2_FAST", if device.has_dp4a { "1" } else { "0" }.into()),
            ("INKLING_DECODE_GPU_SAMPLE", if self.use_gpu_sample { "1" } else { "0" }.into()),
            ("INKLING_DECODE_FUSED_STATE", "1".into()),
            ("INKLING_DECODE_JOIN_Q5", "1".into()),
            ("INKLING_DECODE_LAYER_OUT", "1".into()),
            ("INKLING_DECODE_LOOP_FFN", "1".into()),
            ("INKLING_DECODE_GAIN4", "0".into()),
            ("INKLING_DECODE_O_HISTORY", "0".into()),
            ("INKLING_D3A_FULL", if device.has_dp4a { "1" } else { "0" }.into()),
            ("INKLING_PREFILL_SMALL_BATCH", if device.has_dp4a { "1" } else { "0" }.into()),
            ("INKLING_D3A_LAYER_CONV", "1".into()),
            ("INKLING_D3A_Q8", "1".into()),
            ("INKLING_D3A_QK", "1".into()),
            ("INKLING_D3A_VALUE", "1".into()),
            ("INKLING_D3A_VALUE_SPLIT", "1".into()),
            ("INKLING_D3A_VOCAB", "1".into()),
            ("INKLING_D3A_ENTRY_QKV", "1".into()),
            ("INKLING_D3A_ENTRY_O", "1".into()),
            ("INKLING_D3A_COMPACT_GATE", "1".into()),
            ("INKLING_D3A_COMPACT_DOWN", "1".into()),
        ];

        if self.use_wmma_prefill {
            let independent_qk = self.use_speculative && self.context_length == 4096
                && self.prefill_width == 512 && device.name.eq_ignore_ascii_case("AMD Radeon RX 7900 XTX");
            if independent_qk {
                vars.push(("INKLING_PREFILL_FUSED_BIAS_VALUE", "1".into()));
            }
            vars.extend([
                ("INKLING_PREFILL_Q_GATE_TILE16", "1".into()),
                ("INKLING_PREFILL_O_TILE32", "1".into()),
                ("INKLING_PREFILL_KV_BIAS_TILES", "1".into()),
                ("INKLING_PREFILL_ONLINE_ATTENTION", if independent_qk { "0" } else { "shared-k" }.into()),
                ("INKLING_PREFILL_CONTROL_RMS", "1".into()),
                ("INKLING_PREFILL_MULTI_QUERY", "1".into()),
                ("INKLING_PREFILL_PARALLEL_SCORES", "ordered".into()),
                ("INKLING_PREFILL_NVFP4_GATE_WMMA", "1".into()),
                ("INKLING_PREFILL_NVFP4_DOWN_WMMA", "1".into()),
                ("INKLING_PREFILL_DOWN_SUM_VEC4", "1".into()),
                ("INKLING_PREFILL_Q_GATE_WMMA", "1".into()),
                ("INKLING_PREFILL_O_WMMA", "1".into()),
            ]);
        }

        if self.use_speculative {
            if let Some(draft) = &self.draft_path {
                vars.push(("INKLING_SPEC_DRAFT_GGUF", draft.to_string_lossy().into_owned()));
            }
            vars.extend([
                ("INKLING_SPEC_DFLASH2", "1".into()),
                ("INKLING_SPEC_FALLBACK_D2", "1".into()),
                ("INKLING_SPEC_VOCAB_TOP", "1".into()),
                ("INKLING_VERIFY_FUSED_MIX", "1".into()),
                ("INKLING_VERIFY_FUSED_CONTROL", "1".into()),
                ("INKLING_SPEC_DRAFT_FAST", "1".into()),
                ("INKLING_SPEC_DRAFT_TILED", "1".into()),
                ("INKLING_VERIFY_GRAPH", if self.use_hip_graph { "1" } else { "0" }.into()),
                ("INKLING_VERIFY_Q8_TILED", if device.has_dp4a { "1" } else { "0" }.into()),
                ("INKLING_VERIFY_ATTN_FAST", "1".into()),
                ("INKLING_VERIFY_STAGE_FAST", "1".into()),
                ("INKLING_VERIFY_CTRL_FAST", "1".into()),
                ("INKLING_SPEC_ADAPTIVE_WIDTH", "1".into()),
            ]);
        }

        vars
    }
}

/// Selected at load, before capture. Bit 0 fuses DeltaNet controls, bit 1
/// changes only the number of independent ordered GEMV waves per block.
pub(crate) fn dense_decode_mask(xtx: bool, setting: Option<&str>) -> std::result::Result<u8, &'static str> {
    if !xtx {
        return Ok(0);
    }
    match setting {
        Some("0") => Ok(0),
        Some("controls") => Ok(1),
        Some("wg") => Ok(2),
        None | Some("1") => Ok(3),
        _ => Err("QWEN35_DECODE_FAST expects 0, controls, wg or 1"),
    }
}

#[test]
fn dense_decode_default_and_rollback() {
    assert_eq!(dense_decode_mask(true, None), Ok(3));
    for (mode, mask) in [("0", 0), ("controls", 1), ("wg", 2), ("1", 3)] {
        assert_eq!(dense_decode_mask(true, Some(mode)), Ok(mask));
        assert_eq!(dense_decode_mask(false, Some(mode)), Ok(0));
    }
    assert_eq!(dense_decode_mask(false, None), Ok(0));
    assert!(dense_decode_mask(true, Some("")).is_err());
}

/// Resolved once at 27B Dense GEMM load time, including diagnostic CLI runs.
/// An explicit setting (including "0" or an invalid value) always wins.
pub(crate) fn dense_attention_setting(xtx: bool, setting: Option<&str>) -> Option<&str> {
    setting.or_else(|| xtx.then_some("1"))
}

#[test]
fn dense_attention_default_and_rollback() {
    assert_eq!(dense_attention_setting(true, None), Some("1"));
    assert_eq!(dense_attention_setting(false, None), None);
    for setting in ["0", "1", "tail", ""] {
        assert_eq!(dense_attention_setting(true, Some(setting)), Some(setting));
    }
}

// Only the 27B Q3_K embedding path loads the required FFN kernel.
fn default_q3k_mixer(device: &DeviceInfo, setting: Option<&std::ffi::OsStr>) -> bool {
    setting.is_none() && verified_xtx(device)
}

/// Startup only. Qwen35Engine validates the Dense dimensions and tensor types.
pub(crate) fn apply_qwen_dense_defaults(device: &DeviceInfo) {
    // The loader also checks for 64 dense layers, gfx1100, half input and batched GQA.
    if verified_xtx(device) && std::env::var_os("QWEN35_GEMM_PREFILL").is_none() {
        unsafe { std::env::set_var("QWEN35_GEMM_PREFILL", "1"); }
    }
    if default_q3k_mixer(device, std::env::var_os("QWEN35_Q3K_MIXER").as_deref()) {
        // SAFETY: single startup thread, before loading the model.
        unsafe { std::env::set_var("QWEN35_Q3K_MIXER", "1"); }
    }
    if verified_xtx(device) && std::env::var_os("QWEN35_Q3K_PREFILL_FAST").is_none() {
        // SAFETY: single startup thread, like the prepack setting below.
        unsafe { std::env::set_var("QWEN35_Q3K_PREFILL_FAST", "1"); }
    }
    if verified_xtx(device) && std::env::var_os("QWEN38_PREFILL_FAST").is_none() {
        // SAFETY: applied by the same Windows startup thread as the dense defaults.
        unsafe { std::env::set_var("QWEN38_PREFILL_FAST", "1"); }
    }
    let ordered = std::env::var("QWEN35_DENSE_ORDER").map_or(true, |v| v=="1");
    for (key,value) in dense_defaults(ordered) {
        let name = format!("QWEN35_{key}");
        if std::env::var_os(&name).is_none() {
            // SAFETY: Windows server initialization before the inference worker starts.
            unsafe { std::env::set_var(name,value); }
        }
    }
}

fn dense_defaults(ordered: bool) -> impl Iterator<Item=(&'static str,&'static str)> {
    [
        ("DENSE_WMMA","auto"),
        ("DFLASH_STATE","1"), ("DFLASH_PAD_TAIL","1"), ("DFLASH_EARLY","1"),
        ("SPLIT_PREFILL","1"), ("PREFILL_GQA","1"), ("GQA_PARALLEL","1"),
        ("RMS_VEC4","yx"), ("Q8_1","order-q8"), ("GQA_HALF_V","tree"),
        ("GDN_ORDER","mmvf"), ("GDN_PARALLEL","1"), ("DENSE_GEMV","iq4"),
        ("DENSE_TILE","4"), ("DENSE_ORDER","1"), ("DENSE_BATCH","8"),
        ("FFN_PAIR","8"), ("FFN_K","16"), ("MIXER_BATCH","all"),
    ].into_iter().filter(move |(key,_)| ordered ||
        !matches!(*key,"DENSE_WMMA"|"DENSE_BATCH"|"FFN_PAIR"|"FFN_K"|"MIXER_BATCH"))
}

#[test]
fn xtx_dense_wmma_requires_ordered_path() {
    assert!(dense_defaults(true).any(|v| v == ("DENSE_WMMA","auto")));
    assert!(!dense_defaults(false).any(|v| v.0 == "DENSE_WMMA"));
}

/// Apply Auto-Config defaults for Inkling 2 to any unset `INKLING_*` environment variables.
/// Must be called on the startup thread before spawning worker threads.
pub(crate) fn apply_inkling2_env_defaults(profile: &RuntimeProfile, device: &DeviceInfo) {
    if !autoconfig_enabled() || profile.architecture != "inkling2_loop" {
        return;
    }
    if !profile.use_speculative {
        unsafe { std::env::set_var("INKLING_SPEC_DFLASH2","0"); }
    }
    let mut applied = 0usize;
    for (key, value) in profile.inkling2_env_defaults(device) {
        if std::env::var_os(key).is_none() {
            // SAFETY: invoked single-threaded during server initialization before worker threads spawn.
            unsafe {
                std::env::set_var(key, &value);
            }
            applied += 1;
        }
    }
    eprintln!(
        "AUTOCONFIG arch={} gpu=\"{}\" (gfx{}.{}) ctx={} prefill_width={} spec={} gpu_sample={} applied_defaults={}",
        profile.architecture,
        device.name,
        device.major,
        device.minor,
        profile.context_length,
        profile.prefill_width,
        profile.use_speculative,
        profile.use_gpu_sample,
        applied,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_context_budget_selects_4096_on_24gib_and_downscales_on_smaller_vram() {
        let weight = 15_460 * MIB;
        assert_eq!(choose_inkling2_context(23_000 * MIB, weight, true), 4096);
        assert_eq!(choose_inkling2_context(20_500 * MIB, weight, true), 2048);
        assert_eq!(choose_inkling2_context(18_500 * MIB, weight, true), 512);
    }

    #[test]
    fn mixer_default_respects_device_and_explicit_setting() {
        let mut dev = DeviceInfo {
            gcn_arch_name: "gfx1100".into(), device_index: 0,
            name: "AMD Radeon RX 7900 XTX".into(), major: 11, minor: 0,
            wave_size: 32, has_dp4a: true, has_wmma: true, supports_graph: true,
            vram_free_bytes: 23_000 * MIB, vram_total_bytes: 24_560 * MIB,
        };
        assert!(default_q3k_mixer(&dev, None));
        for explicit in ["0", "1", ""] {
            assert!(!default_q3k_mixer(&dev, Some(explicit.as_ref())));
        }
        dev.gcn_arch_name = "gfx1201".into();
        assert!(!default_q3k_mixer(&dev, None));
        dev.gcn_arch_name = "gfx1100".into();
        dev.name = "AMD Radeon RX 7900 XT".into();
        assert!(!default_q3k_mixer(&dev, None));
    }

    #[test]
    fn qwen4_mtp_requires_verified_card() {
        let mut dev = DeviceInfo {
            gcn_arch_name: "gfx1100".into(), device_index: 0,
            name: "AMD Radeon RX 7900 XTX".into(), major: 11, minor: 0,
            wave_size: 32, has_dp4a: true, has_wmma: true, supports_graph: true,
            vram_free_bytes: 23_000 * MIB, vram_total_bytes: 24_560 * MIB,
        };
        assert!(qwen4_mtp_default(&dev));
        dev.vram_total_bytes = 20_480 * MIB;
        assert!(!qwen4_mtp_default(&dev));
        dev.vram_total_bytes = 24_576 * MIB;
        dev.gcn_arch_name = "gfx1201".into();
        assert!(!qwen4_mtp_default(&dev));
        dev.gcn_arch_name = "gfx1100".into();
        dev.name = "AMD Radeon RX 7900 XT".into();
        assert!(!qwen4_mtp_default(&dev));
    }

    #[test]
    fn inkling2_defaults_include_key_verified_flags() {
        let device = DeviceInfo {
            gcn_arch_name: "gfx1100".into(),
            device_index: 0,
            name: "AMD Radeon RX 7900 XTX".into(),
            major: 11,
            minor: 0,
            wave_size: 32,
            has_dp4a: true,
            has_wmma: true,
            supports_graph: true,
            vram_free_bytes: 23_000 * MIB,
            vram_total_bytes: 24_560 * MIB,
        };
        let profile = RuntimeProfile {
            architecture: "inkling2_loop".into(),
            model_id: "inkling-rust-ud-q4km".into(),
            context_length: 4096,
            prompt_cache_slots: 4,
            fast_preload: true,
            prefill_width: 512,
            use_wmma_prefill: true,
            use_hip_graph: true,
            use_gpu_sample: true,
            draft_path: Some(PathBuf::from("draft.gguf")),
            use_speculative: true,
        };
        let map: std::collections::BTreeMap<_, _> = profile.inkling2_env_defaults(&device).into_iter().collect();
        assert_eq!(map.get("INKLING_CONTEXT_LENGTH").map(String::as_str), Some("4096"));
        assert_eq!(map.get("INKLING_PREFILL_MODE").map(String::as_str), Some("512"));
        assert_eq!(map.get("INKLING_DECODE_D2_FAST").map(String::as_str), Some("1"));
        assert_eq!(map.get("INKLING_DECODE_GPU_SAMPLE").map(String::as_str), Some("1"));
        assert_eq!(map.get("INKLING_VERIFY_CTRL_FAST").map(String::as_str), Some("1"));
        assert_eq!(map.get("INKLING_SPEC_ADAPTIVE_WIDTH").map(String::as_str), Some("1"));
        assert_eq!(map.get("INKLING_SPEC_FALLBACK_D2").map(String::as_str), Some("1"));
        assert_eq!(map.get("INKLING_PREFILL_ONLINE_ATTENTION").map(String::as_str), Some("0"));
        assert_eq!(map.get("INKLING_PREFILL_FUSED_BIAS_VALUE").map(String::as_str), Some("1"));
        for other in [
            RuntimeProfile { context_length: 2048, ..profile.clone() },
            RuntimeProfile { prefill_width: 128, ..profile.clone() },
            RuntimeProfile { use_speculative: false, ..profile.clone() },
        ] {
            let flags: std::collections::BTreeMap<_, _> = other.inkling2_env_defaults(&device).into_iter().collect();
            assert_eq!(flags["INKLING_PREFILL_ONLINE_ATTENTION"], "shared-k");
            assert!(!flags.contains_key("INKLING_PREFILL_FUSED_BIAS_VALUE"));
        }
        let other_gpu = DeviceInfo { name: "AMD Radeon RX 7900 XT".into(), ..device };
        assert!(profile.inkling2_env_defaults(&other_gpu).iter()
            .any(|(key, value)| *key == "INKLING_PREFILL_ONLINE_ATTENTION" && value == "shared-k"));
    }
}

#[test]
fn vram_tiers_and_draft_fallback() {
    for (arch,weight,cap,draft) in [("inkling2_loop",15460,4096,true),
        ("qwen35",15796,2048,true),("qwen4exp",15943,4096,false)] {
        assert_eq!(budget(arch,23*1024*MIB,weight*MIB,cap,false,draft).unwrap(),(cap,draft));
        for gib in [16,12,8] {
            let err=budget(arch,gib*1024*MIB,weight*MIB,cap,false,draft).unwrap_err().to_string();
            assert!(err.contains("VRAM") && err.contains(arch) && err.contains("weights"));
        }
    }
    let free=16*1024*MIB;
    assert_eq!(budget("qwen35",free,14*1024*MIB,2048,false,true).unwrap(),(2048,false));
    assert_eq!(budget("inkling2_loop",free,12500*MIB,4096,false,true).unwrap(),(2048,false));
    assert!(budget("inkling2_loop",free,12500*MIB,4096,true,false).is_err());
    assert!(budget("qwen35",0,1,2048,false,false).is_err());
}

#[test]
fn rdna4_disables_all_wmma_overrides() {
    for name in crate::hip_core::TARGETS {
        let dev=DeviceInfo { device_index:0,name:name.into(),gcn_arch_name:name.into(),
            major:if name.starts_with("gfx11"){11}else{12},minor:0,wave_size:32,
            has_dp4a:true,has_wmma:crate::hip_core::Target::parse(name).unwrap().wmma(),
            supports_graph:true,vram_free_bytes:16*1024*MIB,vram_total_bytes:16*1024*MIB };
        if name.starts_with("gfx12") {
            assert_eq!(disabled_wmma(&dev),WMMA_FLAGS);
        } else {assert!(disabled_wmma(&dev).is_empty());}
    }
}

fn weights(gguf:&GgufModel)->Result<usize>{
        let total_blocks = gguf.meta_u64("block_count").unwrap_or(0) as usize;
        let nextn = gguf.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
        let active = total_blocks.saturating_sub(nextn);
        let weight_bytes = match gguf.architecture() {
            // Match the regions actually uploaded. Do not charge the mapped PLE table.
            "qwen4exp" => crate::qwen4::iq3::segments(gguf, active)?
                .iter().try_fold(0usize, |n, s| n.checked_add(s.1)).ok_or("weight size overflow")?,
            "qwen35" | "qwen35moe" => gguf.trunk_region_source(active)?.2,
            _ if crate::std_transformer::is_std_arch(gguf.architecture()) => {
                if let Some(paths) = crate::compat::resolve_shard_paths_pub(gguf.path()) {
                    if let Ok(sh) = crate::gguf::Shards::open(&paths) {
                        let sum: u64 = sh.files.iter().map(GgufModel::total_tensor_bytes).sum();
                        usize::try_from(sum)?
                    } else {
                        usize::try_from(gguf.total_tensor_bytes())?
                    }
                } else {
                    usize::try_from(gguf.total_tensor_bytes())?
                }
            }
            _ if nextn > 0 && active > 0 => usize::try_from(gguf.trunk_tensor_bytes(active))?,
            _ => usize::try_from(gguf.total_tensor_bytes())?,
        };
    Ok(weight_bytes)
}

use serde_json::{Value,json};
pub fn estimate(m:&GgufModel,draft:Option<&Path>,gpu:&Value,sys:&Value,requested:Option<usize>,free:Option<usize>)->Result<Value>{
    let arch=m.architecture();
    let q3k = arch == "qwen35" && m.info("token_embd.weight")?.format == 11;
    let mut requested = requested;
    if q3k {
        crate::qwen35::validate_q3k(m)?;
        if requested.is_none() {
            if let Ok(value) = std::env::var("QWEN35_Q3K_CONTEXT") {
                requested = Some(match value.as_str() {
                    "2048" => 2048, "4096" => 4096,
                    _ => return Err("QWEN35_Q3K_CONTEXT requires 2048 or 4096".into()),
                });
            }
        }
    }
    let small=arch=="qwen35" && m.meta_u64("embedding_length")==Some(4096);
    if small {
        crate::qwen35::validate_small(m)?;
        if draft.is_some(){return Err("Qwen3.5-9B requires standalone generation without DFlash".into())}
    }
    let weight=weights(m)?;
    let total=gpu["vram_bytes"].as_u64().ok_or("No GPU")? as usize;
    let cap=free.unwrap_or(total).min(total);
    let default=match arch{
        "qwen4exp"|"inkling2_loop"|"muse-glimmer"=>4096,
        "qwen35"=>2048,
        "qwen35moe" => choose_generic_context(24<<30,weight,m),
        _ if crate::std_transformer::is_std_arch(arch) => choose_generic_context(24<<30,weight,m),
        _=>return Err("Unsupported architecture".into()),
    };
    let mut optional=0;
    if arch=="qwen4exp" {
        let auto=gpu["verified_xtx"]==true && ["QWEN4_HC_FUSED","QWEN4_MOE_WAVE"].iter().all(|k|std::env::var(k).map_or(true,|s|s=="1"));
        if let Some(file)=draft.filter(|_|std::env::var("QWEN4_DFLASH").as_deref()!=Ok("0") &&
            std::env::var("INKLING_SPEC_DFLASH2").as_deref()!=Ok("0")){
            // External DFlash replaces MTP. Keep the same scratch allowance.
            optional=usize::try_from(file.metadata()?.len())?.saturating_add(640*MIB);
        }else if std::env::var("QWEN4_MTP").map_or(auto,|s|s=="1"){
            optional=crate::qwen4::forward::mtp_bytes(m).unwrap_or(0);
        }
    }else if let Some(file)=draft.filter(|_| !q3k) {
        let size=usize::try_from(file.metadata()?.len())?;
        optional=match arch{
            "inkling2_loop" if std::env::var("INKLING_SPEC_DFLASH2").as_deref()!=Ok("0")=>INKLING_DRAFT_OVERHEAD_BYTES.max(size.saturating_add(192*MIB)),
            "qwen35"=> (1536*MIB).max(size.saturating_add(384*MIB)),
            "muse-glimmer"=> (2048*MIB).max(size.saturating_add(256*MIB)),
            _=>0,
        };
    }
    let budget_arch=if small {"qwen35-9b"} else if arch=="qwen35" && gemm_requested(gpu["verified_xtx"]==true) {
        "qwen35-gemm"
    } else {arch};
    let std_bpt = crate::std_transformer::is_std_arch(arch).then(|| std_kv_bytes_per_token(m));
    let mut plan=select_with_policy_ex(budget_arch,weight,optional,cap,requested.unwrap_or(default),requested.is_some(),
        arch=="qwen4exp" && q4_wide_auto(gpu["verified_xtx"]==true), std_bpt);
    plan["ram_warning"]=json!(ram_warning(sys));
    plan["vram_bytes"]=json!(total);
    plan["architecture"]=json!(arch);
    if q3k {plan["variant"]=json!("Qwen3.5-27B Q3_K embedding");}
    if small {plan["variant"]=json!("Qwen3.5-9B");}
    plan["weights_bytes"]=json!(weight);
    Ok(plan)
}

pub fn ram_warning(sys:&Value)->bool{
    sys["ram_bytes"].as_u64().is_some_and(|n|n<=32<<30) ||
    sys["available_ram_bytes"].as_u64().is_some_and(|n|n<8<<30)
}

#[cfg(test)]
fn select(arch:&str, weight:usize, extra:usize, cap:usize, ctx:usize, fixed:bool)->Value{
    select_with_policy(arch,weight,extra,cap,ctx,fixed,false)
}

#[cfg(test)]
fn select_with_policy(arch:&str, weight:usize, extra:usize, cap:usize, ctx:usize, fixed:bool,auto:bool)->Value{
    select_with_policy_ex(arch, weight, extra, cap, ctx, fixed, auto, None)
}

fn select_with_policy_ex(arch:&str, weight:usize, extra:usize, cap:usize, mut ctx:usize, fixed:bool,auto:bool, std_kv_bpt:Option<usize>)->Value{
    let mut draft=extra>0;
    let mut compact=false;
    let mut wide_auto=auto;
    let mut adjustments=vec![];
    let mut next=[65536,32768,16384,8192,4096,2048,1024,512].into_iter();
    loop{
        // Keep the loader's minimum workspace and WDDM reserve even in compact mode.
        let scratch=match arch{
            "qwen4exp" if !compact=>if wide_auto{q4_gemm_extra(true)}else{0},
            "inkling2_loop"=>ctx.min(4096).saturating_mul(360*1024),
            "qwen35"|"qwen35-9b"|"qwen35-gemm" if !compact=>64*MIB,
            _=>0,
        };
        let active=if compact && arch=="qwen35-gemm" {"qwen35"} else {arch};
        let base_req = if let Some(bpt) = std_kv_bpt {
            let ws = if compact { 128 * MIB } else { 256 * MIB };
            weight
                .saturating_add(ws)
                .saturating_add(ctx.saturating_mul(bpt))
                .saturating_add(WDDM_SAFETY_MARGIN_BYTES)
        } else {
            required_bytes(active,weight,ctx,false)
        };
        let mut required=base_req.saturating_add(scratch)
            .saturating_add(if draft{extra}else{0});
        if arch=="qwen4exp" && wide_auto && !compact && q4_auto_1024_requested() {
            required=q4_upgrade_budget(required,512,cap).unwrap_or(required);
        }
        let fits=required<=cap;
        if !fits {
            if arch=="qwen4exp" && wide_auto {wide_auto=false;adjustments.push("batch128");continue}
            if draft {draft=false;adjustments.push(if arch=="qwen4exp"{"mtp_off"}else{"dflash_off"});continue}
            if !compact {compact=true;adjustments.push(if arch=="inkling2_loop"{"cache_one"}else{"batch32"});continue}
            if !fixed && let Some(n)=next.find(|n|*n<ctx && (arch!="qwen4exp" || *n>=2048)){
                ctx=n;
                if adjustments.last()!=Some(&"context_limit"){adjustments.push("context_limit")}
                continue
            }
        }
        let batch128=arch=="qwen4exp" && auto && !wide_auto && !compact;
        return json!({"status":if !fits{"insufficient_vram"}else if compact||!adjustments.is_empty(){"fits_reduced"}else{"recommended"},
            "required_bytes":required,"budget_bytes":cap,"context":ctx,"draft":draft,"compact":compact,"batch128":batch128,
            "adjustments":adjustments,"reserve_bytes":WDDM_SAFETY_MARGIN_BYTES})
    }
}

#[test]
fn dense_gemm_auto_and_rollback() {
    assert!(gemm_enabled(true, None));
    assert!(!gemm_enabled(false, None));
    assert!(!gemm_enabled(true, Some("0".as_ref())));
    assert!(gemm_enabled(true, Some("1".as_ref())));
    assert!(!gemm_enabled(true, Some("".as_ref())));
}

#[test]
fn dense_gemm_budget_includes_wddm() {
    for (ctx,peak_mib) in [(2048,13997),(4096,14125)] {
        let p=select("qwen35-gemm",13_494_122_496,0,16<<30,ctx,true);
        assert_eq!(p["status"],"recommended");
        assert!(p["required_bytes"].as_u64().unwrap() >= (peak_mib+1024)*1048576u64);
    }
    for (draft,peak_mib) in [(false,16584),(true,17956)] {
        assert!(required_bytes("qwen35-gemm",15450*MIB,2048,draft)>=(peak_mib+1024)*MIB);
    }
}

#[test]
fn q3km_budget() {
    for ctx in [2048,4096] {
        let p=select("qwen35",13_494_122_496,0,16<<30,ctx,true);
        assert_eq!(p["status"],"recommended");
        assert_eq!(p["draft"],false);
        assert_eq!(p["required_bytes"],13_494_122_496usize+(768+64+1024+ctx/8)*MIB);
        assert_eq!(select("qwen35",13_494_122_496,0,12<<30,ctx,true)["status"],"insufficient_vram");
    }
}
#[test]
fn small_dense_budget(){
    for cap in [8usize,12,16,24]{
        let plan=select("qwen35-9b",5_669_554_176,0,cap<<30,2048,false);
        assert_eq!(plan["status"],"recommended");
        assert_eq!(plan["required_bytes"],5_669_554_176u64+(576+64+64+1024)*1048576);
        assert_eq!(plan["draft"],false);
    }
    assert_eq!(select("qwen35-9b",5_669_554_176,0,6<<30,2048,false)["status"],"insufficient_vram");
    let w = 15_686_273_440usize;
    let d = 2048 * MIB;
    let p24 = select("muse-glimmer", w, d, 24 << 30, 32768, false);
    assert_eq!(p24["status"], "recommended");
    assert_eq!(p24["draft"], true);
    let p16 = select("muse-glimmer", w, d, 16 << 30, 4096, false);
    assert_eq!(p16["draft"], false);
    assert_eq!(p16["status"], "fits_reduced");
    let p12 = select("muse-glimmer", w, d, 12 << 30, 4096, false);
    assert_eq!(p12["status"], "insufficient_vram");
}
#[test]
fn capacity_matrix(){
    for v in [24usize,16,12,8]{
        for r in [128u64,64,32,16]{
            assert_eq!(ram_warning(&json!({"ram_bytes":r<<30})),r<=32);
            let cap=v<<30;
            let p=select("qwen35",14<<30,1536*MIB,cap,2048,false);
            assert_eq!(p["status"],match v{24=>"recommended",16=>"fits_reduced",_=>"insufficient_vram"});
            let p=select("qwen4exp",cap-1856*MIB,1024*MIB,cap,4096,false);
            assert_eq!(p["adjustments"],json!(["mtp_off","batch32","context_limit"]));
            assert_eq!(p["context"],2048);
            assert_eq!(p["status"],"fits_reduced");
            assert!(crate::catalog::refusal(&select("qwen35",cap,0,cap,2048,false)).is_some());
        }
    }
    assert!(ram_warning(&json!({"available_ram_bytes":1})));
    // Qwen4 20-21 GiB quants shrink prefill 512->128 before dropping MTP.
    let p_nl = select_with_policy("qwen4exp", 20_005 * MIB, 566 * MIB, 23_500 * MIB, 4096, false, true);
    assert_eq!(p_nl["status"], "recommended");
    assert_eq!(p_nl["draft"], true);
    let p_ks = select_with_policy("qwen4exp", 21_029 * MIB, 566 * MIB, 23_600 * MIB, 4096, false, true);
    assert_eq!(p_ks["status"], "fits_reduced");
    assert_eq!(p_ks["draft"], true);
    assert_eq!(p_ks["batch128"], true);
    assert_eq!(p_ks["compact"], false);
    assert_eq!(p_ks["adjustments"], json!(["batch128"]));
    // Qwen4 UD-Q4_K_M (21.48 GiB) fits 24 GiB via batch128 + mtp_off without dropping to batch32.
    let p_km = select_with_policy("qwen4exp", 21_992 * MIB, 566 * MIB, 24_300 * MIB, 4096, false, true);
    assert_eq!(p_km["status"], "fits_reduced");
    assert_eq!(p_km["draft"], false);
    assert_eq!(p_km["batch128"], true);
    assert_eq!(p_km["compact"], false);
    assert_eq!(p_km["adjustments"], json!(["batch128", "mtp_off"]));
}

pub(crate) fn dense_decode_attention(eligible: bool, setting: Option<&str>) -> std::result::Result<bool, &'static str> {
    match setting {
        None | Some("0") => Ok(false),
        Some("1") => Ok(eligible),
        _ => Err("QWEN35_DECODE_ATTN_V2 must be 0 or 1"),
    }
}

#[test]
fn dense_decode_attention_override() {
    assert_eq!(dense_decode_attention(true, None), Ok(false));
    assert_eq!(dense_decode_attention(true, Some("0")), Ok(false));
    assert_eq!(dense_decode_attention(true, Some("1")), Ok(true));
    assert_eq!(dense_decode_attention(false, Some("1")), Ok(false));
    assert!(dense_decode_attention(true, Some("2")).is_err());
}
