//! Pre-load full-tensor GGUF compatibility diagnostics (CPU-only).
//!
//! Inspects architecture metadata, shape constraints, every expected tensor,
//! quantization formats, and tokenizer/template readiness without touching the GPU,
//! reporting all incompatibilities in a single pass instead of failing on the first one.
use crate::gguf::{Model as GgufModel, Shards, quant_name};
use serde::Serialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt::Write as _,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// All 20 quantization formats implemented by the standalone `compat-quant` HIP fallback module.
pub(crate) const COMPAT_ANY_TYPES: &[u32] = &[
    0, 1, 2, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 30, 39,
];

/// Single Source of Truth for `qwen35` Dense supported quantization formats.
pub(crate) const QWEN35_DENSE_MATRIX_FAST_TYPES: &[u32] = &[8, 11, 12, 13, 14, 20, 21, 23];
pub(crate) const QWEN35_DENSE_MATRIX_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN35_DENSE_SSM_CTRL_FAST_TYPES: &[u32] = &[8];
pub(crate) const QWEN35_DENSE_SSM_CTRL_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN35_DENSE_OUTPUT_FAST_TYPES: &[u32] = &[14];
pub(crate) const QWEN35_DENSE_OUTPUT_TYPES: &[u32] = COMPAT_ANY_TYPES;

pub(crate) fn qwen35_dense_embedding_fast_types(n_layer: usize) -> &'static [u32] {
    if n_layer == 64 { &[12, 11, 8] } else { &[12, 8] }
}

pub(crate) fn qwen35_dense_embedding_types(_n_layer: usize) -> &'static [u32] {
    COMPAT_ANY_TYPES
}

/// Single Source of Truth for `qwen35moe` (Qwen3.6) supported quantization formats.
pub(crate) const QWEN35_MOE_DENSE_FAST_TYPES: &[u32] = &[8];
pub(crate) const QWEN35_MOE_DENSE_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN35_MOE_EXPS_FAST_TYPES: &[u32] = &[8, 12, 13, 14];
pub(crate) const QWEN35_MOE_EXPS_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN35_MOE_SSM_CTRL_FAST_TYPES: &[u32] = &[0];
pub(crate) const QWEN35_MOE_SSM_CTRL_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN35_MOE_EMBED_FAST_TYPES: &[u32] = &[8];
pub(crate) const QWEN35_MOE_EMBED_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN35_MOE_OUTPUT_FAST_TYPES: &[u32] = &[8, 12, 13, 14];
pub(crate) const QWEN35_MOE_OUTPUT_TYPES: &[u32] = COMPAT_ANY_TYPES;

/// Single Source of Truth for `qwen4exp` (Qwen4-35B-A3B) supported quantization formats.
pub(crate) const QWEN4_DENSE_FAST_TYPES: &[u32] = &[8, 12, 13, 14];
pub(crate) const QWEN4_DENSE_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN4_EXPS_GATE_UP_FAST_TYPES: &[u32] = &[12, 13, 14, 18, 21, 23];
pub(crate) const QWEN4_EXPS_GATE_UP_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN4_EXPS_DOWN_FAST_TYPES: &[u32] = &[12, 13, 14, 21, 23];
pub(crate) const QWEN4_EXPS_DOWN_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN4_EMBED_FAST_TYPES: &[u32] = &[13, 20];
pub(crate) const QWEN4_EMBED_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const QWEN4_PLE_TYPES: &[u32] = &[20];

/// Single Source of Truth for `muse-glimmer` supported quantization formats.
pub(crate) const MUSE_WEIGHT_FAST_TYPES: &[u32] = &[12];
pub(crate) const MUSE_WEIGHT_TYPES: &[u32] = COMPAT_ANY_TYPES;

/// Single Source of Truth for `inkling2_loop` supported quantization formats.
pub(crate) const INKLING_DENSE_FAST_TYPES: &[u32] = &[8];
pub(crate) const INKLING_DENSE_TYPES: &[u32] = COMPAT_ANY_TYPES;
pub(crate) const INKLING_EXPS_TYPES: &[u32] = &[
    0, 1, 2, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 30, 39, 40,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Tier {
    Fast,
    Compat,
    Unsupported,
}

impl Tier {
    fn worst(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unsupported, _) | (_, Self::Unsupported) => Self::Unsupported,
            (Self::Compat, _) | (_, Self::Compat) => Self::Compat,
            (Self::Fast, Self::Fast) => Self::Fast,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Fast => "OK (Fast)",
            Self::Compat => "OK (Compat)",
            Self::Unsupported => "Unsupported",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct CompatIssue {
    pub role: String,
    pub tensor: String,
    pub count: usize,
    pub kind: String,
    pub actual: String,
    pub expected: String,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct RoleStatus {
    pub role: String,
    pub tier: Tier,
    pub formats: Vec<String>,
    pub issue_count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct TokenizerInfo {
    pub vocab_size: usize,
    pub has_chat_template: bool,
    pub has_eos: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct CompatReport {
    pub model_name: String,
    pub architecture: String,
    pub variant: Option<String>,
    pub status: Tier,
    pub weight_bytes: u64,
    pub context_length: Option<u64>,
    pub dims_ok: bool,
    pub dims_issues: Vec<String>,
    pub roles: Vec<RoleStatus>,
    pub issues: Vec<CompatIssue>,
    pub tokenizer: TokenizerInfo,
}

impl CompatReport {
    pub(crate) fn is_supported(&self) -> bool {
        self.status != Tier::Unsupported
    }

    pub(crate) fn format_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Model: {}", self.model_name);
        let _ = writeln!(
            out,
            "Architecture: {}{}",
            self.architecture,
            self.variant
                .as_deref()
                .map(|v| format!(" ({v})"))
                .unwrap_or_default()
        );
        if let Some(ctx) = self.context_length {
            let _ = writeln!(out, "Context (meta): {ctx}");
        }
        let _ = writeln!(
            out,
            "Weights: {:.2} GiB",
            self.weight_bytes as f64 / (1u64 << 30) as f64
        );
        let _ = writeln!(
            out,
            "Tokenizer: vocab={} chat_template={} eos={}",
            self.tokenizer.vocab_size,
            if self.tokenizer.has_chat_template { "OK" } else { "missing" },
            if self.tokenizer.has_eos { "OK" } else { "missing" },
        );
        if !self.dims_ok {
            out.push_str("\nShape / Metadata Issues:\n");
            for msg in &self.dims_issues {
                let _ = writeln!(out, "  - {msg}");
            }
        }
        out.push_str("\nCompatibility:\n");
        for r in &self.roles {
            let fmts = if r.formats.is_empty() {
                "-".to_owned()
            } else {
                r.formats.join(", ")
            };
            let _ = writeln!(out, "  {:<22} {:<14} [{}]", r.role, r.tier.label(), fmts);
        }
        if !self.issues.is_empty() {
            out.push_str("\nIssues (all detected):\n");
            for issue in &self.issues {
                let count_tag = if issue.count > 1 {
                    format!(" (x{} layers)", issue.count)
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "  - [{}] {}{}: {} | actual={} | expected={}",
                    issue.role, issue.tensor, count_tag, issue.kind, issue.actual, issue.expected
                );
            }
        }
        let _ = writeln!(out, "\nStatus: {}", self.status.label());
        out
    }

    pub(crate) fn error_summary(&self) -> String {
        let mut lines = Vec::new();
        for msg in &self.dims_issues {
            lines.push(msg.clone());
        }
        for issue in &self.issues {
            let count_tag = if issue.count > 1 {
                format!(" (x{})", issue.count)
            } else {
                String::new()
            };
            lines.push(format!(
                "{}{}: {} (actual={}, expected={})",
                issue.tensor, count_tag, issue.kind, issue.actual, issue.expected
            ));
        }
        format!(
            "Model '{}' ({}) is unsupported ({} issue(s)):\n  - {}",
            self.model_name,
            self.architecture,
            lines.len(),
            lines.join("\n  - ")
        )
    }
}

fn fmt_list(types: &[u32]) -> String {
    types
        .iter()
        .map(|&t| format!("{}({})", quant_name(t), t))
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_dims(dims: &[usize]) -> String {
    format!("{dims:?}")
}

/// Aggregator that collapses identical layer tensor issues into one concise line.
struct RoleCollector {
    roles: BTreeMap<String, (Tier, BTreeSet<String>, usize)>,
    // key: (role, pattern, kind, actual, expected) -> (count, min_layer, max_layer)
    issues: BTreeMap<(String, String, String, String, String), (usize, Option<usize>, Option<usize>)>,
}

impl RoleCollector {
    fn new() -> Self {
        Self {
            roles: BTreeMap::new(),
            issues: BTreeMap::new(),
        }
    }

    fn record_format(&mut self, role: &str, tier: Tier, fmt: u32) {
        let entry = self
            .roles
            .entry(role.to_owned())
            .or_insert_with(|| (Tier::Fast, BTreeSet::new(), 0));
        entry.0 = entry.0.worst(tier);
        entry.1.insert(format!("{}({})", quant_name(fmt), fmt));
    }

    fn record_issue(
        &mut self,
        role: &str,
        pattern: &str,
        layer: Option<usize>,
        kind: &str,
        actual: String,
        expected: String,
    ) {
        let entry = self
            .roles
            .entry(role.to_owned())
            .or_insert_with(|| (Tier::Fast, BTreeSet::new(), 0));
        entry.0 = Tier::Unsupported;
        entry.2 += 1;

        let key = (
            role.to_owned(),
            pattern.to_owned(),
            kind.to_owned(),
            actual,
            expected,
        );
        let item = self.issues.entry(key).or_insert((0, None, None));
        item.0 += 1;
        if let Some(il) = layer {
            item.1 = Some(item.1.map_or(il, |m| m.min(il)));
            item.2 = Some(item.2.map_or(il, |m| m.max(il)));
        }
    }

    fn check_tensor(
        &mut self,
        m: &GgufModel,
        role: &str,
        name: &str,
        pattern: &str,
        layer: Option<usize>,
        expected_shape: &[usize],
        allowed: &[u32],
        fast: &[u32],
    ) {
        let Ok(t) = m.info(name) else {
            self.record_issue(
                role,
                pattern,
                layer,
                "missing tensor",
                "missing".to_owned(),
                format!("shape {} in [{}]", fmt_dims(expected_shape), fmt_list(allowed)),
            );
            return;
        };
        self.check_found_tensor(t, role, pattern, layer, expected_shape, allowed, fast);
    }

    fn check_found_tensor(
        &mut self,
        t: &crate::gguf::Tensor,
        role: &str,
        pattern: &str,
        layer: Option<usize>,
        expected_shape: &[usize],
        allowed: &[u32],
        fast: &[u32],
    ) {
        let mut ok = true;
        if !expected_shape.is_empty() && t.dims != expected_shape {
            self.record_issue(
                role,
                pattern,
                layer,
                "shape mismatch",
                fmt_dims(&t.dims),
                fmt_dims(expected_shape),
            );
            ok = false;
        }
        if !allowed.contains(&t.format) {
            self.record_issue(
                role,
                pattern,
                layer,
                "unsupported quant",
                format!("{}({})", quant_name(t.format), t.format),
                fmt_list(allowed),
            );
            ok = false;
        }
        let tier = if !ok {
            Tier::Unsupported
        } else if fast.contains(&t.format) {
            Tier::Fast
        } else {
            Tier::Compat
        };
        self.record_format(role, tier, t.format);
    }

    fn finish(self) -> (Vec<RoleStatus>, Vec<CompatIssue>) {
        let roles = self
            .roles
            .into_iter()
            .map(|(role, (tier, fmts, issue_count))| RoleStatus {
                role,
                tier,
                formats: fmts.into_iter().collect(),
                issue_count,
            })
            .collect();
        let issues = self
            .issues
            .into_iter()
            .map(|((role, pattern, kind, actual, expected), (count, min_l, max_l))| {
                let tensor = match (min_l, max_l) {
                    (Some(a), Some(b)) if a == b => pattern.replace("{i}", &a.to_string()),
                    (Some(a), Some(b)) => pattern.replace("{i}", &format!("{{{a}..{b}}}")),
                    _ => pattern,
                };
                CompatIssue {
                    role,
                    tensor,
                    count,
                    kind,
                    actual,
                    expected,
                }
            })
            .collect();
        (roles, issues)
    }
}

/// Detect canonical model family label from GGUF metadata (filename-independent).
pub(crate) fn metadata_family(m: &GgufModel) -> Option<&'static str> {
    match m.architecture() {
        "qwen35" => {
            let block_count = m.meta_u64("block_count")?;
            let nextn = m.meta_u64("nextn_predict_layers").unwrap_or(0);
            let layers = block_count.saturating_sub(nextn);
            let n_embd = m.meta_u64("embedding_length")?;
            match (layers, n_embd) {
                (64, 5120) => {
                    let name = m.model_name().unwrap_or("").to_ascii_lowercase();
                    if name.contains("3.5") || name.contains("qwen3.5") {
                        Some("Qwen3.5-27B")
                    } else {
                        Some("Qwen3.8")
                    }
                }
                (32, 4096) => Some("Qwen3.5-9B"),
                _ => None,
            }
        }
        "qwen35moe" => Some("Qwen3.6"),
        "qwen4exp" => Some("Qwen4"),
        "muse-glimmer" => Some("Muse Glimmer 1.5"),
        "inkling2_loop" => Some("Inkling 2 Mini"),
        "llama" => Some("Llama"),
        "qwen2" => Some("Qwen2"),
        "qwen3" => Some("Qwen3"),
        "qwen3moe" => Some("Qwen3 MoE"),
        "gemma2" => Some("Gemma 2"),
        "gemma3" => Some("Gemma 3"),
        "mistral3" => Some("Mistral 3"),
        "qwen2moe" => Some("Qwen2 MoE"),
        "phi3" => Some("Phi-3/4"),
        "gpt-oss" => Some("GPT-OSS"),
        "deepseek2" => Some("DeepSeek2"),
        _ => None,
    }
}

/// Detect canonical vision family key from GGUF metadata (for filename-independent `mmproj` pairing).
pub(crate) fn metadata_vision_family(m: &GgufModel) -> Option<&'static str> {
    match metadata_family(m)? {
        "Qwen3.8" => Some("qwen3.8-27b"),
        "Qwen3.5-27B" => Some("qwen3.5-27b"),
        "Qwen3.5-9B" => Some("qwen3.5-9b"),
        "Qwen3.6" => Some("qwen3.6-35b-a3b"),
        "Qwen4" => Some("qwen4-35b-a3b"),
        "Muse Glimmer 1.5" => Some("muse-glimmer-1.5"),
        "Inkling 2 Mini" => Some("inkling-2-mini"),
        _ => None,
    }
}

fn common_header(m: &GgufModel) -> (String, Option<u64>, TokenizerInfo, u64) {
    let model_name = m
        .model_name()
        .map(str::to_owned)
        .or_else(|| {
            m.path()
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "unknown".to_owned());
    let context_length = m.meta_u64("context_length");
    let tokenizer = TokenizerInfo {
        vocab_size: m.vocab_size(),
        has_chat_template: m.chat_template().is_some(),
        has_eos: m.meta_raw("tokenizer.ggml.eos_token_id").is_some(),
    };
    let weight_bytes = m.total_tensor_bytes();
    (model_name, context_length, tokenizer, weight_bytes)
}

pub(crate) fn check_gguf(m: &GgufModel) -> CompatReport {
    check_gguf_with_shards(m, None)
}

pub(crate) fn check_gguf_with_shards(m: &GgufModel, shards: Option<&Shards>) -> CompatReport {
    let arch = m.architecture().to_owned();
    let (model_name, context_length, tokenizer, mut weight_bytes) = common_header(m);
    if let Some(s) = shards {
        weight_bytes = s.files.iter().map(GgufModel::total_tensor_bytes).sum();
    }

    match arch.as_str() {
        "qwen35" => check_qwen35_dense(m, model_name, context_length, tokenizer, weight_bytes),
        "qwen35moe" => check_qwen35_moe(m, model_name, context_length, tokenizer, weight_bytes),
        "qwen4exp" => check_qwen4exp(m, shards, model_name, context_length, tokenizer, weight_bytes),
        "muse-glimmer" => check_muse_glimmer(m, model_name, context_length, tokenizer, weight_bytes),
        "inkling2_loop" => check_inkling2_loop(m, model_name, context_length, tokenizer, weight_bytes),
        _ if crate::std_transformer::is_std_arch(arch.as_str()) => {
            check_std_transformer(m, shards, model_name, context_length, tokenizer, weight_bytes)
        }
        _ => check_unsupported_arch(m, arch, model_name, context_length, tokenizer, weight_bytes),
    }
}

fn check_unsupported_arch(
    m: &GgufModel,
    arch: String,
    model_name: String,
    context_length: Option<u64>,
    tokenizer: TokenizerInfo,
    weight_bytes: u64,
) -> CompatReport {
    let mut roles = BTreeMap::<String, BTreeSet<String>>::new();
    for (name, t) in &m.tensors {
        let role = classify_generic_role(name);
        roles
            .entry(role.to_owned())
            .or_default()
            .insert(format!("{}({})", quant_name(t.format), t.format));
    }
    let role_list = roles
        .into_iter()
        .map(|(role, fmts)| RoleStatus {
            role,
            tier: Tier::Unsupported,
            formats: fmts.into_iter().collect(),
            issue_count: 1,
        })
        .collect();
    CompatReport {
        model_name,
        architecture: arch.clone(),
        variant: None,
        status: Tier::Unsupported,
        weight_bytes,
        context_length,
        dims_ok: false,
        dims_issues: vec![format!("unsupported architecture: {arch}")],
        roles: role_list,
        issues: vec![],
        tokenizer,
    }
}

fn finish_report(
    model_name: String,
    architecture: &str,
    variant: Option<String>,
    weight_bytes: u64,
    context_length: Option<u64>,
    dims_issues: Vec<String>,
    collector: RoleCollector,
    tokenizer: TokenizerInfo,
) -> CompatReport {
    let dims_ok = dims_issues.is_empty();
    let (roles, issues) = collector.finish();
    let mut status = if dims_ok { Tier::Fast } else { Tier::Unsupported };
    for r in &roles {
        status = status.worst(r.tier);
    }
    CompatReport {
        model_name,
        architecture: architecture.to_owned(),
        variant,
        status,
        weight_bytes,
        context_length,
        dims_ok,
        dims_issues,
        roles,
        issues,
        tokenizer,
    }
}

fn check_qwen35_dense(
    m: &GgufModel,
    model_name: String,
    context_length: Option<u64>,
    tokenizer: TokenizerInfo,
    weight_bytes: u64,
) -> CompatReport {
    let mut dims_issues = Vec::new();
    let mut get = |k: &str| -> Option<usize> {
        match m.meta_u64(k) {
            Some(v) => Some(v as usize),
            None => {
                dims_issues.push(format!("missing metadata: qwen35.{k}"));
                None
            }
        }
    };

    let block_count = get("block_count");
    let nextn = m.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
    let n_embd = get("embedding_length");
    let s = get("ssm.state_size");
    let h_k = get("ssm.group_count");
    let h_v = get("ssm.time_step_rank");
    let val_dim = get("ssm.inner_size");
    let n_head = get("attention.head_count");
    let n_head_kv = get("attention.head_count_kv");
    let head_dim = get("attention.key_length");
    let rope_dim = get("rope.dimension_count");
    let ffn = get("feed_forward_length");
    let interval = m.meta_u64("full_attention_interval").unwrap_or(4) as usize;
    let vocab = m.vocab_size();

    let n_layer = block_count.and_then(|bc| {
        bc.checked_sub(nextn).or_else(|| {
            dims_issues.push(format!("invalid nextn_predict_layers ({nextn} > {bc})"));
            None
        })
    });

    let variant = match (n_layer, n_embd) {
        (Some(64), Some(5120)) => Some("27B Dense".to_owned()),
        (Some(32), Some(4096)) => Some("9B Dense".to_owned()),
        (Some(l), Some(e)) => Some(format!("{l}L d={e}")),
        _ => None,
    };

    let mut collector = RoleCollector::new();
    if let (
        Some(n_layer),
        Some(n),
        Some(s),
        Some(h_k),
        Some(h_v),
        Some(val_dim),
        Some(n_head),
        Some(n_head_kv),
        Some(head_dim),
        Some(rope_dim),
        Some(ffn),
    ) = (
        n_layer, n_embd, s, h_k, h_v, val_dim, n_head, n_head_kv, head_dim, rope_dim, ffn,
    ) {
        if !matches!(
            (n_layer, n, ffn, h_v, n_head),
            (64, 5120, 17408, 48, 24) | (32, 4096, 12288, 32, 16)
        ) {
            dims_issues.push(format!(
                "unsupported layout (n_layer={n_layer}, n_embd={n}, ffn={ffn}, h_v={h_v}, n_head={n_head}); expected 27B (64,5120,17408,48,24) or 9B (32,4096,12288,32,16)"
            ));
        }
        if h_k != 16 {
            dims_issues.push(format!("unsupported ssm.group_count={h_k} (expected 16)"));
        }
        if s != 128 {
            dims_issues.push(format!("unsupported ssm.state_size={s} (expected 128)"));
        }
        if val_dim != h_v * s {
            dims_issues.push(format!(
                "unsupported ssm.inner_size={val_dim} (expected h_v*s={})",
                h_v * s
            ));
        }
        if n_head_kv != 4 {
            dims_issues.push(format!("unsupported attention.head_count_kv={n_head_kv} (expected 4)"));
        }
        if head_dim != 256 {
            dims_issues.push(format!("unsupported attention.key_length={head_dim} (expected 256)"));
        }
        if rope_dim != 64 {
            dims_issues.push(format!("unsupported rope.dimension_count={rope_dim} (expected 64)"));
        }
        if interval != 4 {
            dims_issues.push(format!("unsupported full_attention_interval={interval} (expected 4)"));
        }
        if vocab != 248320 {
            dims_issues.push(format!("unsupported vocab_size={vocab} (expected 248320)"));
        }

        let conv_dim = 2 * h_k * s + val_dim;
        let embed_allowed = qwen35_dense_embedding_types(n_layer);
        let embed_fast = qwen35_dense_embedding_fast_types(n_layer);
        collector.check_tensor(
            m,
            "Embedding",
            "token_embd.weight",
            "token_embd.weight",
            None,
            &[n, vocab],
            embed_allowed,
            embed_fast,
        );
        collector.check_tensor(
            m,
            "LM Head",
            "output.weight",
            "output.weight",
            None,
            &[n, vocab],
            QWEN35_DENSE_OUTPUT_TYPES,
            QWEN35_DENSE_OUTPUT_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "Norms",
            "output_norm.weight",
            "output_norm.weight",
            None,
            &[n],
            &[0],
            &[0],
        );

        for i in 0..n_layer {
            let is_recurrent = interval > 0 && (i + 1) % interval != 0;
            for key in ["attn_norm.weight", "post_attention_norm.weight"] {
                collector.check_tensor(
                    m,
                    "Norms",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[n],
                    &[0],
                    &[0],
                );
            }
            for key in ["ffn_gate.weight", "ffn_up.weight"] {
                collector.check_tensor(
                    m,
                    "FFN",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[n, ffn],
                    QWEN35_DENSE_MATRIX_TYPES,
                    QWEN35_DENSE_MATRIX_FAST_TYPES,
                );
            }
            collector.check_tensor(
                m,
                "FFN",
                &format!("blk.{i}.ffn_down.weight"),
                "blk.{i}.ffn_down.weight",
                Some(i),
                &[ffn, n],
                QWEN35_DENSE_MATRIX_TYPES,
                QWEN35_DENSE_MATRIX_FAST_TYPES,
            );

            if is_recurrent {
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.attn_qkv.weight"),
                    "blk.{i}.attn_qkv.weight",
                    Some(i),
                    &[n, conv_dim],
                    QWEN35_DENSE_MATRIX_TYPES,
                    QWEN35_DENSE_MATRIX_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.attn_gate.weight"),
                    "blk.{i}.attn_gate.weight",
                    Some(i),
                    &[n, val_dim],
                    QWEN35_DENSE_MATRIX_TYPES,
                    QWEN35_DENSE_MATRIX_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.ssm_out.weight"),
                    "blk.{i}.ssm_out.weight",
                    Some(i),
                    &[val_dim, n],
                    QWEN35_DENSE_MATRIX_TYPES,
                    QWEN35_DENSE_MATRIX_FAST_TYPES,
                );
                for (role, key) in [
                    ("SSM Alpha", "ssm_alpha.weight"),
                    ("SSM Beta", "ssm_beta.weight"),
                ] {
                    collector.check_tensor(
                        m,
                        role,
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[n, h_v],
                        QWEN35_DENSE_SSM_CTRL_TYPES,
                        QWEN35_DENSE_SSM_CTRL_FAST_TYPES,
                    );
                }
                for key in ["ssm_a", "ssm_dt.bias"] {
                    collector.check_tensor(
                        m,
                        "SSM State Params",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[h_v],
                        &[0],
                        &[0],
                    );
                }
                collector.check_tensor(
                    m,
                    "SSM State Params",
                    &format!("blk.{i}.ssm_norm.weight"),
                    "blk.{i}.ssm_norm.weight",
                    Some(i),
                    &[s],
                    &[0],
                    &[0],
                );
                collector.check_tensor(
                    m,
                    "SSM State Params",
                    &format!("blk.{i}.ssm_conv1d.weight"),
                    "blk.{i}.ssm_conv1d.weight",
                    Some(i),
                    &[4, conv_dim],
                    &[0],
                    &[0],
                );
            } else {
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.attn_q.weight"),
                    "blk.{i}.attn_q.weight",
                    Some(i),
                    &[n, 2 * n_head * head_dim],
                    QWEN35_DENSE_MATRIX_TYPES,
                    QWEN35_DENSE_MATRIX_FAST_TYPES,
                );
                for key in ["attn_k.weight", "attn_v.weight"] {
                    collector.check_tensor(
                        m,
                        "Attention",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[n, n_head_kv * head_dim],
                        QWEN35_DENSE_MATRIX_TYPES,
                        QWEN35_DENSE_MATRIX_FAST_TYPES,
                    );
                }
                for key in ["attn_k_norm.weight", "attn_q_norm.weight"] {
                    collector.check_tensor(
                        m,
                        "Attention",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[head_dim],
                        &[0],
                        &[0],
                    );
                }
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.attn_output.weight"),
                    "blk.{i}.attn_output.weight",
                    Some(i),
                    &[n_head * head_dim, n],
                    QWEN35_DENSE_MATRIX_TYPES,
                    QWEN35_DENSE_MATRIX_FAST_TYPES,
                );
            }
        }
    }

    finish_report(
        model_name,
        "qwen35",
        variant,
        weight_bytes,
        context_length,
        dims_issues,
        collector,
        tokenizer,
    )
}

fn check_qwen35_moe(
    m: &GgufModel,
    model_name: String,
    context_length: Option<u64>,
    tokenizer: TokenizerInfo,
    weight_bytes: u64,
) -> CompatReport {
    let mut dims_issues = Vec::new();
    let mut get = |k: &str| -> Option<usize> {
        match m.meta_u64(k) {
            Some(v) => Some(v as usize),
            None => {
                dims_issues.push(format!("missing metadata: qwen35moe.{k}"));
                None
            }
        }
    };

    let block_count = get("block_count");
    let nextn = m.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
    let n_embd = get("embedding_length");
    let s = get("ssm.state_size");
    let h_k = get("ssm.group_count");
    let h_v = get("ssm.time_step_rank");
    let val_dim = get("ssm.inner_size");
    let n_head = get("attention.head_count");
    let n_head_kv = get("attention.head_count_kv");
    let head_dim = get("attention.key_length");
    let rope_dim = get("rope.dimension_count");
    let n_expert = get("expert_count");
    let top_k = get("expert_used_count");
    let ffn = get("expert_feed_forward_length");
    let ffn_sh = m.meta_u64("expert_shared_feed_forward_length").unwrap_or(512) as usize;
    let interval = m.meta_u64("full_attention_interval").unwrap_or(4) as usize;
    let vocab = m.vocab_size();

    let n_layer = block_count.and_then(|bc| {
        bc.checked_sub(nextn).or_else(|| {
            dims_issues.push(format!("invalid nextn_predict_layers ({nextn} > {bc})"));
            None
        })
    });

    let variant = Some("Qwen3.6 MoE".to_owned());
    let mut collector = RoleCollector::new();

    if let (
        Some(n_layer),
        Some(n),
        Some(s),
        Some(h_k),
        Some(h_v),
        Some(val_dim),
        Some(n_head),
        Some(n_head_kv),
        Some(head_dim),
        Some(rope_dim),
        Some(n_expert),
        Some(top_k),
        Some(ffn),
    ) = (
        n_layer, n_embd, s, h_k, h_v, val_dim, n_head, n_head_kv, head_dim, rope_dim, n_expert,
        top_k, ffn,
    ) {
        let conv_dim = 2 * h_k * s + val_dim;
        if n != 2048 {
            dims_issues.push(format!("unsupported n_embd={n} (expected 2048)"));
        }
        if s != 128 || h_v != 32 || val_dim != h_v * s || h_k == 0 || h_v % h_k != 0 {
            dims_issues.push(format!(
                "unsupported SSM geometry (S={s}, H_k={h_k}, H_v={h_v}, inner={val_dim})"
            ));
        }
        if head_dim != 256 || rope_dim > head_dim || n_head_kv == 0 || n_head % n_head_kv != 0 {
            dims_issues.push(format!(
                "unsupported attention geometry (heads={n_head}, kv={n_head_kv}, hd={head_dim}, rope={rope_dim})"
            ));
        }
        if n_expert != 256 || top_k != 8 || ffn != 512 || ffn_sh != 512 {
            dims_issues.push(format!(
                "unsupported MoE geometry (experts={n_expert}x{top_k}, ffn={ffn}, shared={ffn_sh})"
            ));
        }
        if conv_dim % 128 != 0 || interval == 0 {
            dims_issues.push(format!("unsupported conv_dim={conv_dim} or interval={interval}"));
        }

        collector.check_tensor(
            m,
            "Embedding",
            "token_embd.weight",
            "token_embd.weight",
            None,
            &[n, vocab],
            QWEN35_MOE_EMBED_TYPES,
            QWEN35_MOE_EMBED_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "LM Head",
            "output.weight",
            "output.weight",
            None,
            &[n, vocab],
            QWEN35_MOE_OUTPUT_TYPES,
            QWEN35_MOE_OUTPUT_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "Norms",
            "output_norm.weight",
            "output_norm.weight",
            None,
            &[n],
            &[0],
            &[0],
        );

        for i in 0..n_layer {
            let is_recurrent = interval > 0 && (i + 1) % interval != 0;
            for key in ["attn_norm.weight", "post_attention_norm.weight"] {
                collector.check_tensor(
                    m,
                    "Norms",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[n],
                    &[0],
                    &[0],
                );
            }
            if is_recurrent {
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.attn_qkv.weight"),
                    "blk.{i}.attn_qkv.weight",
                    Some(i),
                    &[n, conv_dim],
                    QWEN35_MOE_DENSE_TYPES,
                    QWEN35_MOE_DENSE_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.attn_gate.weight"),
                    "blk.{i}.attn_gate.weight",
                    Some(i),
                    &[n, val_dim],
                    QWEN35_MOE_DENSE_TYPES,
                    QWEN35_MOE_DENSE_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.ssm_out.weight"),
                    "blk.{i}.ssm_out.weight",
                    Some(i),
                    &[val_dim, n],
                    QWEN35_MOE_DENSE_TYPES,
                    QWEN35_MOE_DENSE_FAST_TYPES,
                );
                for (role, key) in [
                    ("SSM Alpha", "ssm_alpha.weight"),
                    ("SSM Beta", "ssm_beta.weight"),
                ] {
                    collector.check_tensor(
                        m,
                        role,
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[n, h_v],
                        QWEN35_MOE_SSM_CTRL_TYPES,
                        QWEN35_MOE_SSM_CTRL_FAST_TYPES,
                    );
                }
                for key in ["ssm_a", "ssm_dt.bias"] {
                    collector.check_tensor(
                        m,
                        "SSM State Params",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[h_v],
                        &[0],
                        &[0],
                    );
                }
                collector.check_tensor(
                    m,
                    "SSM State Params",
                    &format!("blk.{i}.ssm_norm.weight"),
                    "blk.{i}.ssm_norm.weight",
                    Some(i),
                    &[s],
                    &[0],
                    &[0],
                );
                collector.check_tensor(
                    m,
                    "SSM State Params",
                    &format!("blk.{i}.ssm_conv1d.weight"),
                    "blk.{i}.ssm_conv1d.weight",
                    Some(i),
                    &[4, conv_dim],
                    &[0],
                    &[0],
                );
            } else {
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.attn_q.weight"),
                    "blk.{i}.attn_q.weight",
                    Some(i),
                    &[n, 2 * n_head * head_dim],
                    QWEN35_MOE_DENSE_TYPES,
                    QWEN35_MOE_DENSE_FAST_TYPES,
                );
                for key in ["attn_k.weight", "attn_v.weight"] {
                    collector.check_tensor(
                        m,
                        "Attention",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[n, n_head_kv * head_dim],
                        QWEN35_MOE_DENSE_TYPES,
                        QWEN35_MOE_DENSE_FAST_TYPES,
                    );
                }
                for key in ["attn_k_norm.weight", "attn_q_norm.weight"] {
                    collector.check_tensor(
                        m,
                        "Attention",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[head_dim],
                        &[0],
                        &[0],
                    );
                }
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.attn_output.weight"),
                    "blk.{i}.attn_output.weight",
                    Some(i),
                    &[n_head * head_dim, n],
                    QWEN35_MOE_DENSE_TYPES,
                    QWEN35_MOE_DENSE_FAST_TYPES,
                );
            }

            collector.check_tensor(
                m,
                "MoE Router",
                &format!("blk.{i}.ffn_gate_inp.weight"),
                "blk.{i}.ffn_gate_inp.weight",
                Some(i),
                &[n, n_expert],
                &[0],
                &[0],
            );
            collector.check_tensor(
                m,
                "MoE Router",
                &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                "blk.{i}.ffn_gate_inp_shexp.weight",
                Some(i),
                &[n],
                &[0],
                &[0],
            );
            for key in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
                collector.check_tensor(
                    m,
                    "MoE Routed",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[n, ffn, n_expert],
                    QWEN35_MOE_EXPS_TYPES,
                    QWEN35_MOE_EXPS_FAST_TYPES,
                );
            }
            collector.check_tensor(
                m,
                "MoE Routed",
                &format!("blk.{i}.ffn_down_exps.weight"),
                "blk.{i}.ffn_down_exps.weight",
                Some(i),
                &[ffn, n, n_expert],
                QWEN35_MOE_EXPS_TYPES,
                QWEN35_MOE_EXPS_FAST_TYPES,
            );
            for key in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"] {
                collector.check_tensor(
                    m,
                    "MoE Shared",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[n, ffn_sh],
                    QWEN35_MOE_DENSE_TYPES,
                    QWEN35_MOE_DENSE_FAST_TYPES,
                );
            }
            collector.check_tensor(
                m,
                "MoE Shared",
                &format!("blk.{i}.ffn_down_shexp.weight"),
                "blk.{i}.ffn_down_shexp.weight",
                Some(i),
                &[ffn_sh, n],
                QWEN35_MOE_DENSE_TYPES,
                QWEN35_MOE_DENSE_FAST_TYPES,
            );
        }
    }

    finish_report(
        model_name,
        "qwen35moe",
        variant,
        weight_bytes,
        context_length,
        dims_issues,
        collector,
        tokenizer,
    )
}

fn check_qwen4exp(
    m: &GgufModel,
    shards: Option<&Shards>,
    model_name: String,
    context_length: Option<u64>,
    tokenizer: TokenizerInfo,
    weight_bytes: u64,
) -> CompatReport {
    let mut dims_issues = Vec::new();
    let mut get = |k: &str| -> Option<usize> {
        match m.meta_u64(k) {
            Some(v) if v > 0 && v <= 1_048_576 => Some(v as usize),
            Some(v) => {
                dims_issues.push(format!("invalid metadata qwen4exp.{k}={v}"));
                None
            }
            None => {
                dims_issues.push(format!("missing metadata: qwen4exp.{k}"));
                None
            }
        }
    };

    let d = get("embedding_length");
    let h = get("hyper_connection.count");
    let r = get("hyper_connection.low_rank");
    let kh = get("ssm.group_count");
    let vh = get("ssm.time_step_rank");
    let vd = get("ssm.state_size");
    let rope = get("rope.dimension_count");
    let ff = get("expert_feed_forward_length");
    let ff_sh = get("expert_shared_feed_forward_length");
    let ne = get("expert_count");
    let top = get("expert_used_count");
    let heads = get("attention.head_count");
    let kv = get("attention.head_count_kv");
    let hd = get("attention.key_length");
    let vhd = get("attention.value_length");
    let dil = get("ple.ngram_size");
    let kern = get("ple.conv_kernel");
    let ssm_kern = get("ssm.conv_kernel");
    let block_count = get("block_count");
    let nextn = m.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
    let vocab = m.vocab_size();

    let layers = block_count.and_then(|bc| {
        bc.checked_sub(nextn).or_else(|| {
            dims_issues.push(format!("invalid nextn_predict_layers ({nextn} > {bc})"));
            None
        })
    });

    if let (Some(idx_k), Some(idx_h), Some(idx_d), Some(l)) = (
        m.meta_u64("attention.indexer.top_k"),
        m.meta_u64("attention.indexer.head_count"),
        m.meta_u64("attention.indexer.key_length"),
        layers,
    ) {
        let ratios: Vec<_> = (0..=l).map(|i| if i % 4 == 3 || i == l { 4 } else { 0 }).collect();
        if (idx_k, idx_h, idx_d) != (2048, 4, 128)
            || m.meta.get("qwen4exp.attention.compress_ratios") != Some(&json!(ratios))
        {
            dims_issues.push(format!(
                "unsupported Qwen4 indexer layout (top_k={idx_k}, heads={idx_h}, key_len={idx_d})"
            ));
        }
    } else {
        dims_issues.push("missing Qwen4 indexer metadata".to_owned());
    }

    let mut collector = RoleCollector::new();
    if let (
        Some(d),
        Some(h),
        Some(r),
        Some(kh),
        Some(vh),
        Some(vd),
        Some(heads),
        Some(kv),
        Some(hd),
        Some(ff),
        Some(ne),
        Some(top),
        Some(rope),
        Some(kern),
        Some(dil),
        Some(layers),
    ) = (
        d, h, r, kh, vh, vd, heads, kv, hd, ff, ne, top, rope, kern, dil, layers,
    ) {
        if (d, h, r, kh, vh, vd, heads, kv, hd, ff) != (2048, 4, 256, 16, 32, 128, 16, 2, 256, 512)
            || (ne, top, rope, kern, dil, layers) != (256, 8, 64, 4, 3, 40)
            || ssm_kern != Some(4)
            || ff_sh != Some(ff)
            || vhd != Some(hd)
            || vocab != 248320
        {
            dims_issues.push(format!(
                "unsupported qwen4exp dimensions (d={d}, h={h}, r={r}, layers={layers}, ne={ne}x{top}, ff={ff}, vocab={vocab})"
            ));
        }

        let hidden = d * h;
        let conv = (2 * kh + vh) * vd;
        let val_dim = vd * vh;

        collector.check_tensor(
            m,
            "Embedding",
            "token_embd.weight",
            "token_embd.weight",
            None,
            &[d, vocab],
            QWEN4_EMBED_TYPES,
            QWEN4_EMBED_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "LM Head",
            "output.weight",
            "output.weight",
            None,
            &[d, vocab],
            QWEN4_DENSE_TYPES,
            QWEN4_DENSE_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "LM Head HC",
            "output_hc_norm.weight",
            "output_hc_norm.weight",
            None,
            &[hidden],
            &[0],
            &[0],
        );
        collector.check_tensor(
            m,
            "LM Head HC",
            "output_hc_down.weight",
            "output_hc_down.weight",
            None,
            &[hidden, r],
            QWEN4_DENSE_TYPES,
            QWEN4_DENSE_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "LM Head HC",
            "output_hc_up.weight",
            "output_hc_up.weight",
            None,
            &[r, hidden],
            QWEN4_DENSE_TYPES,
            QWEN4_DENSE_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "PLE Layer",
            "blk.1.ple_conv1d.weight",
            "blk.1.ple_conv1d.weight",
            None,
            &[kern, hidden],
            &[1, 30],
            &[1],
        );
        collector.check_tensor(
            m,
            "PLE Layer",
            "blk.1.ple_key.weight",
            "blk.1.ple_key.weight",
            None,
            &[d, hidden],
            &[30],
            &[30],
        );
        collector.check_tensor(
            m,
            "PLE Layer",
            "blk.1.ple_value.weight",
            "blk.1.ple_value.weight",
            None,
            &[d, d],
            &[30],
            &[30],
        );

        // Check PLE table in shard set or current file
        let ple_table = "per_layer_token_embd.weight";
        if let Some(s) = shards {
            match s.owner(ple_table).and_then(|owner| owner.info(ple_table)) {
                Ok(t) => collector.check_found_tensor(
                    t,
                    "PLE Table",
                    ple_table,
                    None,
                    &[],
                    QWEN4_PLE_TYPES,
                    QWEN4_PLE_TYPES,
                ),
                Err(_) => collector.record_issue(
                    "PLE Table",
                    ple_table,
                    None,
                    "missing tensor",
                    "missing".to_owned(),
                    fmt_list(QWEN4_PLE_TYPES),
                ),
            }
        } else if let Ok(t) = m.info(ple_table) {
            collector.check_found_tensor(
                t,
                "PLE Table",
                ple_table,
                None,
                &[],
                QWEN4_PLE_TYPES,
                QWEN4_PLE_TYPES,
            );
        } else if m.meta_raw("split.count").and_then(|v| v.as_u64()).unwrap_or(1) > 1 {
            dims_issues.push("split GGUF: secondary shard not found or unreadable (per_layer_token_embd.weight unchecked)".to_owned());
        } else {
            collector.record_issue(
                "PLE Table",
                ple_table,
                None,
                "missing tensor",
                "missing".to_owned(),
                fmt_list(QWEN4_PLE_TYPES),
            );
        }

        for i in 0..layers {
            for tag in ["attn", "ffn"] {
                collector.check_tensor(
                    m,
                    "HyperConnection",
                    &format!("blk.{i}.hc_{tag}_norm.weight"),
                    &format!("blk.{{i}}.hc_{tag}_norm.weight"),
                    Some(i),
                    &[hidden],
                    &[0],
                    &[0],
                );
                collector.check_tensor(
                    m,
                    "HyperConnection",
                    &format!("blk.{i}.hc_{tag}_down_inject.weight"),
                    &format!("blk.{{i}}.hc_{tag}_down_inject.weight"),
                    Some(i),
                    &[hidden, r + h],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "HyperConnection",
                    &format!("blk.{i}.hc_{tag}_up.weight"),
                    &format!("blk.{{i}}.hc_{tag}_up.weight"),
                    Some(i),
                    &[r, hidden],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
            }

            if m.tensors.contains_key(&format!("blk.{i}.attn_qkv_gate.weight")) {
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.attn_qkv_gate.weight"),
                    "blk.{i}.attn_qkv_gate.weight",
                    Some(i),
                    &[d, conv + val_dim],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "SSM Controls",
                    &format!("blk.{i}.ssm_beta_alpha.weight"),
                    "blk.{i}.ssm_beta_alpha.weight",
                    Some(i),
                    &[d, 2 * vh],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "SSM Projections",
                    &format!("blk.{i}.ssm_out.weight"),
                    "blk.{i}.ssm_out.weight",
                    Some(i),
                    &[val_dim, d],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "SSM State Params",
                    &format!("blk.{i}.ssm_conv1d.weight"),
                    "blk.{i}.ssm_conv1d.weight",
                    Some(i),
                    &[4, conv],
                    &[0],
                    &[0],
                );
                for key in ["ssm_dt.bias", "ssm_a"] {
                    collector.check_tensor(
                        m,
                        "SSM State Params",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[vh],
                        &[0],
                        &[0],
                    );
                }
                collector.check_tensor(
                    m,
                    "SSM State Params",
                    &format!("blk.{i}.ssm_norm.weight"),
                    "blk.{i}.ssm_norm.weight",
                    Some(i),
                    &[vd],
                    &[0],
                    &[0],
                );
            } else {
                let n = heads * hd;
                let kvd = kv * hd;
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.attn_q.weight"),
                    "blk.{i}.attn_q.weight",
                    Some(i),
                    &[d, 2 * n],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
                for key in ["attn_k.weight", "attn_v.weight"] {
                    collector.check_tensor(
                        m,
                        "Attention",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[d, kvd],
                        QWEN4_DENSE_TYPES,
                        QWEN4_DENSE_FAST_TYPES,
                    );
                }
                for key in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                    collector.check_tensor(
                        m,
                        "Attention",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[hd],
                        &[0],
                        &[0],
                    );
                }
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.attn_output.weight"),
                    "blk.{i}.attn_output.weight",
                    Some(i),
                    &[n, d],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
                collector.check_tensor(
                    m,
                    "QSA Indexer",
                    &format!("blk.{i}.indexer.q_proj.weight"),
                    "blk.{i}.indexer.q_proj.weight",
                    Some(i),
                    &[d, 512],
                    &[30],
                    &[30],
                );
                collector.check_tensor(
                    m,
                    "QSA Indexer",
                    &format!("blk.{i}.indexer.k_proj.weight"),
                    "blk.{i}.indexer.k_proj.weight",
                    Some(i),
                    &[d, 128],
                    &[30],
                    &[30],
                );
                for key in ["indexer.q_norm.weight", "indexer.k_norm.weight"] {
                    collector.check_tensor(
                        m,
                        "QSA Indexer",
                        &format!("blk.{i}.{key}"),
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[128],
                        &[0],
                        &[0],
                    );
                }
            }

            collector.check_tensor(
                m,
                "MoE Router",
                &format!("blk.{i}.ffn_gate_inp.weight"),
                "blk.{i}.ffn_gate_inp.weight",
                Some(i),
                &[d, ne],
                &[0],
                &[0],
            );
            collector.check_tensor(
                m,
                "MoE Router",
                &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                "blk.{i}.ffn_gate_inp_shexp.weight",
                Some(i),
                &[d],
                &[0],
                &[0],
            );
            for key in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
                collector.check_tensor(
                    m,
                    "MoE Routed Gate/Up",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[d, ff, ne],
                    QWEN4_EXPS_GATE_UP_TYPES,
                    QWEN4_EXPS_GATE_UP_FAST_TYPES,
                );
            }
            collector.check_tensor(
                m,
                "MoE Routed Down",
                &format!("blk.{i}.ffn_down_exps.weight"),
                "blk.{i}.ffn_down_exps.weight",
                Some(i),
                &[ff, d, ne],
                QWEN4_EXPS_DOWN_TYPES,
                QWEN4_EXPS_DOWN_FAST_TYPES,
            );
            for key in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"] {
                collector.check_tensor(
                    m,
                    "MoE Shared",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[d, ff],
                    QWEN4_DENSE_TYPES,
                    QWEN4_DENSE_FAST_TYPES,
                );
            }
            collector.check_tensor(
                m,
                "MoE Shared",
                &format!("blk.{i}.ffn_down_shexp.weight"),
                "blk.{i}.ffn_down_shexp.weight",
                Some(i),
                &[ff, d],
                QWEN4_DENSE_TYPES,
                QWEN4_DENSE_FAST_TYPES,
            );
        }
    }

    finish_report(
        model_name,
        "qwen4exp",
        Some("Qwen4-35B-A3B".to_owned()),
        weight_bytes,
        context_length,
        dims_issues,
        collector,
        tokenizer,
    )
}

fn check_muse_glimmer(
    m: &GgufModel,
    model_name: String,
    context_length: Option<u64>,
    tokenizer: TokenizerInfo,
    weight_bytes: u64,
) -> CompatReport {
    let mut dims_issues = Vec::new();
    let mut get = |k: &str| -> Option<usize> {
        match m.meta_u64(k) {
            Some(v) => Some(v as usize),
            None => {
                dims_issues.push(format!("missing metadata: muse-glimmer.{k}"));
                None
            }
        }
    };

    let layers = get("block_count");
    let d = get("embedding_length");
    let ff = get("feed_forward_length");
    let heads = get("attention.head_count");
    let kv = get("attention.head_count_kv");
    let hd = get("attention.key_length");
    let swa = get("attention.sliding_window");
    let vocab = m.vocab_size();

    let mut collector = RoleCollector::new();
    if let (Some(layers), Some(d), Some(ff), Some(heads), Some(kv), Some(hd), Some(swa)) =
        (layers, d, ff, heads, kv, hd, swa)
    {
        if hd != 128 || d % 256 != 0 || ff % 256 != 0 || (heads * hd) % 256 != 0 {
            dims_issues.push(format!(
                "unsupported Muse Glimmer dimensions (d={d}, ff={ff}, heads={heads}, hd={hd})"
            ));
        }
        if kv == 0 || heads % kv != 0 || swa == 0 {
            dims_issues.push(format!("invalid head/window geometry (heads={heads}, kv={kv}, swa={swa})"));
        }
        let q_dim = heads * hd;
        let kv_dim = kv * hd;
        collector.check_tensor(
            m,
            "Embedding",
            "token_embd.weight",
            "token_embd.weight",
            None,
            &[d, vocab],
            MUSE_WEIGHT_TYPES,
            MUSE_WEIGHT_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "LM Head",
            "output.weight",
            "output.weight",
            None,
            &[d, vocab],
            MUSE_WEIGHT_TYPES,
            MUSE_WEIGHT_FAST_TYPES,
        );
        collector.check_tensor(
            m,
            "Norms",
            "output_norm.weight",
            "output_norm.weight",
            None,
            &[d],
            &[0],
            &[0],
        );

        for i in 0..layers {
            for key in [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "ffn_norm.weight",
                "post_ffw_norm.weight",
            ] {
                collector.check_tensor(
                    m,
                    "Norms",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[d],
                    &[0],
                    &[0],
                );
            }
            for key in ["attn_q.weight", "attn_gate.weight"] {
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[d, q_dim],
                    MUSE_WEIGHT_TYPES,
                    MUSE_WEIGHT_FAST_TYPES,
                );
            }
            for key in ["attn_k.weight", "attn_v.weight"] {
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[d, kv_dim],
                    MUSE_WEIGHT_TYPES,
                    MUSE_WEIGHT_FAST_TYPES,
                );
            }
            collector.check_tensor(
                m,
                "Attention",
                &format!("blk.{i}.attn_output.weight"),
                "blk.{i}.attn_output.weight",
                Some(i),
                &[q_dim, d],
                MUSE_WEIGHT_TYPES,
                MUSE_WEIGHT_FAST_TYPES,
            );
            for key in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                collector.check_tensor(
                    m,
                    "Attention",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[hd],
                    &[0],
                    &[0],
                );
            }
            for key in ["ffn_gate.weight", "ffn_up.weight"] {
                collector.check_tensor(
                    m,
                    "FFN",
                    &format!("blk.{i}.{key}"),
                    &format!("blk.{{i}}.{key}"),
                    Some(i),
                    &[d, ff],
                    MUSE_WEIGHT_TYPES,
                    MUSE_WEIGHT_FAST_TYPES,
                );
            }
            collector.check_tensor(
                m,
                "FFN",
                &format!("blk.{i}.ffn_down.weight"),
                "blk.{i}.ffn_down.weight",
                Some(i),
                &[ff, d],
                MUSE_WEIGHT_TYPES,
                MUSE_WEIGHT_FAST_TYPES,
            );
        }
    }

    finish_report(
        model_name,
        "muse-glimmer",
        Some("Muse Glimmer 1.5".to_owned()),
        weight_bytes,
        context_length,
        dims_issues,
        collector,
        tokenizer,
    )
}

fn check_inkling2_loop(
    m: &GgufModel,
    model_name: String,
    context_length: Option<u64>,
    tokenizer: TokenizerInfo,
    weight_bytes: u64,
) -> CompatReport {
    let mut dims_issues = Vec::new();
    let layers = m.meta_u64("block_count").map(|v| v as usize);
    let d = m.meta_u64("embedding_length").map(|v| v as usize);
    if layers.is_none() {
        dims_issues.push("missing metadata: inkling2_loop.block_count".to_owned());
    }
    if d.is_none() {
        dims_issues.push("missing metadata: inkling2_loop.embedding_length".to_owned());
    }

    let mut collector = RoleCollector::new();
    if let (Some(layers), Some(d)) = (layers, d) {
        let vocab = m.vocab_size();
        for (role, name) in [("Embedding", "token_embd.weight"), ("LM Head", "output.weight")] {
            match m.info(name) {
                Ok(t) => {
                    // Inkling 2 Mini pads embedding/output vocab rows (e.g. 201024 >= 200058).
                    if t.dims.len() != 2 || t.dims[0] != d || t.dims[1] < vocab {
                        collector.record_issue(
                            role,
                            name,
                            None,
                            "shape mismatch",
                            fmt_dims(&t.dims),
                            format!("[{d}, >={vocab}]"),
                        );
                    }
                    collector.check_found_tensor(
                        t,
                        role,
                        name,
                        None,
                        &[],
                        INKLING_DENSE_TYPES,
                        INKLING_DENSE_FAST_TYPES,
                    );
                }
                Err(_) => collector.record_issue(
                    role,
                    name,
                    None,
                    "missing tensor",
                    "missing".to_owned(),
                    format!("shape [{d}, >={vocab}] in [{}]", fmt_list(INKLING_DENSE_TYPES)),
                ),
            }
        }
        for i in 0..layers {
            for key in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                let name = format!("blk.{i}.{key}");
                if let Ok(t) = m.info(&name) {
                    collector.check_found_tensor(
                        t,
                        "Attention",
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[],
                        INKLING_DENSE_TYPES,
                        INKLING_DENSE_FAST_TYPES,
                    );
                }
            }
            for key in ["attn_sink_proj.weight", "attn_k_conv_proj.weight", "attn_v_conv_proj.weight"] {
                let name = format!("blk.{i}.{key}");
                if let Ok(t) = m.info(&name) {
                    collector.check_found_tensor(
                        t,
                        "Attention Aux",
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[],
                        INKLING_DENSE_TYPES,
                        &[30],
                    );
                }
            }
            let gu_name = format!("blk.{i}.ffn_gate_up_exps.weight");
            let dn_name = format!("blk.{i}.ffn_down_exps.weight");
            let fast_pair = match (m.info(&gu_name).ok(), m.info(&dn_name).ok()) {
                (Some(gu), Some(dn)) => {
                    (gu.format == 40 && dn.format == 40) || (gu.format == 13 && dn.format == 8)
                }
                _ => false,
            };
            for (key, name) in [
                ("ffn_gate_up_exps.weight", gu_name),
                ("ffn_down_exps.weight", dn_name),
            ] {
                if let Ok(t) = m.info(&name) {
                    let fast_slice: &[u32] = if fast_pair { &[t.format] } else { &[] };
                    collector.check_found_tensor(
                        t,
                        "MoE Routed",
                        &format!("blk.{{i}}.{key}"),
                        Some(i),
                        &[],
                        INKLING_EXPS_TYPES,
                        fast_slice,
                    );
                }
            }
        }
    }

    finish_report(
        model_name,
        "inkling2_loop",
        Some("Inkling 2 Mini".to_owned()),
        weight_bytes,
        context_length,
        dims_issues,
        collector,
        tokenizer,
    )
}

fn classify_generic_role(name: &str) -> &'static str {
    if name.starts_with("token_embd") {
        "Embedding"
    } else if name.starts_with("output_norm") {
        "Norms"
    } else if name.starts_with("output.") {
        "LM Head"
    } else if name.contains("ssm_alpha") {
        "SSM Alpha"
    } else if name.contains("ssm_beta") {
        "SSM Beta"
    } else if name.contains("ssm_") {
        "SSM"
    } else if name.contains("attn_norm") || name.contains("post_attention_norm") || name.contains("_norm") {
        "Norms"
    } else if name.contains("attn_") {
        "Attention"
    } else if name.contains("ffn_") {
        "FFN / MoE"
    } else if name.contains("per_layer") {
        "PLE"
    } else {
        "Other"
    }
}

fn check_std_transformer(
    m: &GgufModel,
    shards: Option<&Shards>,
    model_name: String,
    context_length: Option<u64>,
    tokenizer: TokenizerInfo,
    weight_bytes: u64,
) -> CompatReport {
    let arch = m.architecture().to_owned();
    let mut dims_issues = Vec::new();
    let mut collector = RoleCollector::new();
    let cfg = match crate::std_transformer::config::StdConfig::from_gguf(m, shards) {
        Ok(c) => Some(c),
        Err(e) => {
            dims_issues.push(e.to_string());
            None
        }
    };
    let variant = cfg.as_ref().map(|c| {
        if c.is_moe() {
            format!("{}L MoE {}x{}", c.n_layer, c.n_expert, c.top_k)
        } else {
            format!("{}L Dense d={}", c.n_layer, c.n_embd)
        }
    });

    if let Some(c) = cfg {
        let find = |name: &str| -> Option<&crate::gguf::Tensor> {
            if let Some(s) = shards {
                s.owner(name).ok().and_then(|o| o.info(name).ok())
            } else {
                m.info(name).ok()
            }
        };
        let check_req = |col: &mut RoleCollector, role: &str, name: &str, pattern: &str, layer: Option<usize>, shape: &[usize], allowed: &[u32], fast: &[u32]| {
            match find(name) {
                Some(t) => col.check_found_tensor(t, role, pattern, layer, shape, allowed, fast),
                None => col.record_issue(
                    role,
                    pattern,
                    layer,
                    "missing tensor",
                    "missing".to_owned(),
                    format!("shape {} in [{}]", fmt_dims(shape), fmt_list(allowed)),
                ),
            }
        };
        let d = c.n_embd;
        let q_dim = c.q_dim();
        let o_in_dim = c.o_in_dim();
        let kv_dim = c.kv_dim();
        // Phase 8-A: 8 sudot4 Fast quant formats (Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4);
        // super-block formats require cols % 256 == 0, while QK=32 formats (Q8_0, IQ4_NL, MXFP4) only need cols % 32 == 0.
        const STD_FAST_BLK32: &[u32] = &[8, 20, 39];
        const STD_FAST_SB256: &[u32] = &[8, 11, 12, 13, 14, 20, 23, 39];
        let fast_for = |cols: usize| -> &'static [u32] {
            if cols % 256 == 0 { STD_FAST_SB256 } else { STD_FAST_BLK32 }
        };
        check_req(&mut collector, "Embedding", "token_embd.weight", "token_embd.weight", None, &[d, c.vocab], COMPAT_ANY_TYPES, COMPAT_ANY_TYPES);
        check_req(&mut collector, "Norms", "output_norm.weight", "output_norm.weight", None, &[d], &[0], &[0]);
        if !c.tied_embeddings {
            check_req(&mut collector, "LM Head", "output.weight", "output.weight", None, &[d, c.vocab], COMPAT_ANY_TYPES, fast_for(d));
        }
        for i in 0..c.n_layer {
            check_req(&mut collector, "Norms", &format!("blk.{i}.attn_norm.weight"), "blk.{i}.attn_norm.weight", Some(i), &[d], &[0], &[0]);
            if c.pre_ffn_from_post_attn {
                check_req(&mut collector, "Norms", &format!("blk.{i}.post_attention_norm.weight"), "blk.{i}.post_attention_norm.weight", Some(i), &[d], &[0], &[0]);
            } else {
                check_req(&mut collector, "Norms", &format!("blk.{i}.ffn_norm.weight"), "blk.{i}.ffn_norm.weight", Some(i), &[d], &[0], &[0]);
            }
            if c.is_mla {
                if c.q_lora_rank > 0 {
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_q_a.weight"), "blk.{i}.attn_q_a.weight", Some(i), &[d, c.q_lora_rank], COMPAT_ANY_TYPES, fast_for(d));
                    check_req(&mut collector, "Norms", &format!("blk.{i}.attn_q_a_norm.weight"), "blk.{i}.attn_q_a_norm.weight", Some(i), &[c.q_lora_rank], &[0], &[0]);
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_q_b.weight"), "blk.{i}.attn_q_b.weight", Some(i), &[c.q_lora_rank, q_dim], COMPAT_ANY_TYPES, fast_for(c.q_lora_rank));
                } else {
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_q.weight"), "blk.{i}.attn_q.weight", Some(i), &[d, q_dim], COMPAT_ANY_TYPES, fast_for(d));
                }
                check_req(&mut collector, "Attention", &format!("blk.{i}.attn_kv_a_mqa.weight"), "blk.{i}.attn_kv_a_mqa.weight", Some(i), &[d, c.kv_lora_rank + c.rope_dim], COMPAT_ANY_TYPES, fast_for(d));
                check_req(&mut collector, "Norms", &format!("blk.{i}.attn_kv_a_norm.weight"), "blk.{i}.attn_kv_a_norm.weight", Some(i), &[c.kv_lora_rank], &[0], &[0]);
                if c.is_mla_absorbed {
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_k_b.weight"), "blk.{i}.attn_k_b.weight", Some(i), &[c.qk_nope_dim, c.kv_lora_rank, c.n_head], COMPAT_ANY_TYPES, fast_for(c.qk_nope_dim));
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_v_b.weight"), "blk.{i}.attn_v_b.weight", Some(i), &[c.kv_lora_rank, c.v_head_dim, c.n_head], COMPAT_ANY_TYPES, fast_for(c.kv_lora_rank));
                } else {
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_kv_b.weight"), "blk.{i}.attn_kv_b.weight", Some(i), &[c.kv_lora_rank, c.n_head * (c.qk_nope_dim + c.v_head_dim)], COMPAT_ANY_TYPES, fast_for(c.kv_lora_rank));
                }
                check_req(&mut collector, "Attention", &format!("blk.{i}.attn_output.weight"), "blk.{i}.attn_output.weight", Some(i), &[o_in_dim, d], COMPAT_ANY_TYPES, fast_for(o_in_dim));
            } else {
                if let Some(t) = find(&format!("blk.{i}.attn_qkv.weight")) {
                    collector.check_found_tensor(t, "Attention", "blk.{i}.attn_qkv.weight", Some(i), &[d, q_dim + 2 * kv_dim], COMPAT_ANY_TYPES, fast_for(d));
                    if let Some(tb) = find(&format!("blk.{i}.attn_qkv.bias")) {
                        collector.check_found_tensor(tb, "Attention", "blk.{i}.attn_qkv.bias", Some(i), &[q_dim + 2 * kv_dim], &[0], &[0]);
                    }
                } else {
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_q.weight"), "blk.{i}.attn_q.weight", Some(i), &[d, q_dim], COMPAT_ANY_TYPES, fast_for(d));
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_k.weight"), "blk.{i}.attn_k.weight", Some(i), &[d, kv_dim], COMPAT_ANY_TYPES, fast_for(d));
                    check_req(&mut collector, "Attention", &format!("blk.{i}.attn_v.weight"), "blk.{i}.attn_v.weight", Some(i), &[d, kv_dim], COMPAT_ANY_TYPES, fast_for(d));
                }
                check_req(&mut collector, "Attention", &format!("blk.{i}.attn_output.weight"), "blk.{i}.attn_output.weight", Some(i), &[q_dim, d], COMPAT_ANY_TYPES, fast_for(q_dim));
                for (key, dim) in [("attn_q.bias", q_dim), ("attn_k.bias", kv_dim), ("attn_v.bias", kv_dim)] {
                    let name = format!("blk.{i}.{key}");
                    if let Some(t) = find(&name) {
                        collector.check_found_tensor(t, "Attention", &format!("blk.{{i}}.{key}"), Some(i), &[dim], &[0], &[0]);
                    }
                }
                for key in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                    let name = format!("blk.{i}.{key}");
                    if let Some(t) = find(&name) {
                        collector.check_found_tensor(t, "Attention", &format!("blk.{{i}}.{key}"), Some(i), &[c.head_dim], &[0], &[0]);
                    } else if arch == "gemma3" {
                        collector.record_issue("Attention", &format!("blk.{{i}}.{key}"), Some(i), "missing tensor", "missing".to_owned(), format!("shape [{}] in [F32(0)]", c.head_dim));
                    }
                }
                if let Some(t) = find(&format!("blk.{i}.attn_output.bias")) {
                    collector.check_found_tensor(t, "Attention", "blk.{i}.attn_output.bias", Some(i), &[d], &[0], &[0]);
                }
                if let Some(t) = find(&format!("blk.{i}.attn_sinks.weight")) {
                    collector.check_found_tensor(t, "Attention", "blk.{i}.attn_sinks.weight", Some(i), &[c.n_head], &[0], &[0]);
                } else if arch == "gpt-oss" {
                    collector.record_issue("Attention", "blk.{i}.attn_sinks.weight", Some(i), "missing tensor", "missing".to_owned(), format!("shape [{}] in [F32(0)]", c.n_head));
                }
            }
            if !c.pre_ffn_from_post_attn {
                for (primary, alias) in [
                    ("post_attention_norm.weight", "attn_post_norm.weight"),
                    ("post_ffw_norm.weight", "ffn_post_norm.weight"),
                ] {
                    let p_name = format!("blk.{i}.{primary}");
                    let a_name = format!("blk.{i}.{alias}");
                    if let Some(t) = find(&p_name).or_else(|| find(&a_name)) {
                        collector.check_found_tensor(t, "Norms", &format!("blk.{{i}}.{primary}"), Some(i), &[d], &[0], &[0]);
                    } else if matches!(arch.as_str(), "gemma2" | "gemma3") {
                        collector.record_issue("Norms", &format!("blk.{{i}}.{primary}"), Some(i), "missing tensor", "missing".to_owned(), format!("shape [{d}] in [F32(0)]"));
                    }
                }
            }
            if c.is_layer_moe(i) {
                check_req(&mut collector, "MoE Router", &format!("blk.{i}.ffn_gate_inp.weight"), "blk.{i}.ffn_gate_inp.weight", Some(i), &[d, c.n_expert], &[0], &[0]);
                if let Some(t) = find(&format!("blk.{i}.ffn_gate_inp.bias")) {
                    collector.check_found_tensor(t, "MoE Router", "blk.{i}.ffn_gate_inp.bias", Some(i), &[c.n_expert], &[0], &[0]);
                }
                if let Some(t) = find(&format!("blk.{i}.exp_probs_b.bias")) {
                    collector.check_found_tensor(t, "MoE Router", "blk.{i}.exp_probs_b.bias", Some(i), &[c.n_expert], &[0], &[0]);
                }
                check_req(&mut collector, "MoE Routed", &format!("blk.{i}.ffn_gate_exps.weight"), "blk.{i}.ffn_gate_exps.weight", Some(i), &[d, c.ff_exp, c.n_expert], COMPAT_ANY_TYPES, fast_for(d));
                check_req(&mut collector, "MoE Routed", &format!("blk.{i}.ffn_up_exps.weight"), "blk.{i}.ffn_up_exps.weight", Some(i), &[d, c.ff_exp, c.n_expert], COMPAT_ANY_TYPES, fast_for(d));
                check_req(&mut collector, "MoE Routed", &format!("blk.{i}.ffn_down_exps.weight"), "blk.{i}.ffn_down_exps.weight", Some(i), &[c.ff_exp, d, c.n_expert], COMPAT_ANY_TYPES, fast_for(c.ff_exp));
                for (key, shape) in [
                    ("ffn_gate_exps.bias", [c.ff_exp, c.n_expert]),
                    ("ffn_up_exps.bias", [c.ff_exp, c.n_expert]),
                    ("ffn_down_exps.bias", [d, c.n_expert]),
                ] {
                    if let Some(t) = find(&format!("blk.{i}.{key}")) {
                        collector.check_found_tensor(t, "MoE Routed", &format!("blk.{{i}}.{key}"), Some(i), &shape, &[0], &[0]);
                    }
                }
                if c.ff_shared > 0 && (arch == "qwen2moe" || arch == "deepseek2" || find(&format!("blk.{i}.ffn_gate_shexp.weight")).is_some()) {
                    if let Some(t) = find(&format!("blk.{i}.ffn_gate_inp_shexp.weight")) {
                        let ok_shape = t.dims == [d] || t.dims == [d, 1];
                        let exp_shape = if ok_shape { t.dims.as_slice() } else { &[d][..] };
                        collector.check_found_tensor(t, "MoE Shared", "blk.{i}.ffn_gate_inp_shexp.weight", Some(i), exp_shape, &[0], &[0]);
                    } else if arch == "qwen2moe" {
                        collector.record_issue("MoE Shared", "blk.{i}.ffn_gate_inp_shexp.weight", Some(i), "missing tensor", "missing".to_owned(), format!("shape [{d}] in [F32(0)]"));
                    }
                    check_req(&mut collector, "MoE Shared", &format!("blk.{i}.ffn_gate_shexp.weight"), "blk.{i}.ffn_gate_shexp.weight", Some(i), &[d, c.ff_shared], COMPAT_ANY_TYPES, fast_for(d));
                    check_req(&mut collector, "MoE Shared", &format!("blk.{i}.ffn_up_shexp.weight"), "blk.{i}.ffn_up_shexp.weight", Some(i), &[d, c.ff_shared], COMPAT_ANY_TYPES, fast_for(d));
                    check_req(&mut collector, "MoE Shared", &format!("blk.{i}.ffn_down_shexp.weight"), "blk.{i}.ffn_down_shexp.weight", Some(i), &[c.ff_shared, d], COMPAT_ANY_TYPES, fast_for(c.ff_shared));
                }
            } else {
                let fused_up = find(&format!("blk.{i}.ffn_gate.weight")).is_none()
                    && find(&format!("blk.{i}.ffn_up.weight")).is_some_and(|t| t.dims == [d, 2 * c.ff]);
                if fused_up {
                    check_req(&mut collector, "FFN", &format!("blk.{i}.ffn_up.weight"), "blk.{i}.ffn_up.weight", Some(i), &[d, 2 * c.ff], COMPAT_ANY_TYPES, fast_for(d));
                } else {
                    check_req(&mut collector, "FFN", &format!("blk.{i}.ffn_gate.weight"), "blk.{i}.ffn_gate.weight", Some(i), &[d, c.ff], COMPAT_ANY_TYPES, fast_for(d));
                    check_req(&mut collector, "FFN", &format!("blk.{i}.ffn_up.weight"), "blk.{i}.ffn_up.weight", Some(i), &[d, c.ff], COMPAT_ANY_TYPES, fast_for(d));
                }
                check_req(&mut collector, "FFN", &format!("blk.{i}.ffn_down.weight"), "blk.{i}.ffn_down.weight", Some(i), &[c.ff, d], COMPAT_ANY_TYPES, fast_for(c.ff));
            }
        }
    }

    finish_report(
        model_name,
        &arch,
        variant,
        weight_bytes,
        context_length,
        dims_issues,
        collector,
        tokenizer,
    )
}

/// Resolve companion shards (`-00001-of-NNNNN.gguf` .. `-NNNNN-of-NNNNN.gguf`) if present.
pub(crate) fn resolve_shard_paths_pub(path: &Path) -> Option<Vec<PathBuf>> {
    resolve_shard_paths(path)
}

/// Resolve companion shards (`-00001-of-NNNNN.gguf` .. `-NNNNN-of-NNNNN.gguf`) if present.
fn resolve_shard_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let stem = path.file_stem()?.to_str()?;
    let (left, total_str) = stem.rsplit_once("-of-")?;
    let (prefix, idx_str) = left.rsplit_once('-')?;
    if idx_str != "00001" || total_str.len() != 5 {
        return None;
    }
    let count: usize = total_str.parse().ok()?;
    if !(2..=99999).contains(&count) {
        return None;
    }
    let mut paths = Vec::with_capacity(count);
    for i in 1..=count {
        let p = path.with_file_name(format!("{prefix}-{i:05}-of-{total_str}.gguf"));
        if !p.is_file() {
            return None;
        }
        paths.push(p);
    }
    Some(paths)
}

pub(crate) fn check_path(path: &Path) -> Result<CompatReport> {
    if let Some(shard_paths) = resolve_shard_paths(path) {
        if let Ok(shards) = Shards::open(&shard_paths) {
            return Ok(check_gguf_with_shards(&shards.files[0], Some(&shards)));
        }
    }
    let m = GgufModel::open_any(path)?;
    Ok(check_gguf(&m))
}

pub(crate) fn cli() -> Result<()> {
    let mut args = std::env::args_os().skip(2);
    let mut path: Option<PathBuf> = None;
    let mut json_mode = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--json") => json_mode = true,
            Some(s) if s.starts_with("--") => {
                return Err(format!("Unknown option: {s}\nUsage: omega-hip.exe inspect-compat <model.gguf> [--json]").into());
            }
            _ => {
                if path.is_some() {
                    return Err("Usage: omega-hip.exe inspect-compat <model.gguf> [--json]".into());
                }
                path = Some(PathBuf::from(arg));
            }
        }
    }
    let Some(path) = path else {
        return Err("Usage: omega-hip.exe inspect-compat <model.gguf> [--json]".into());
    };
    let report = check_path(&path)?;
    if json_mode {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.format_text());
    }
    if !report.is_supported() {
        std::process::exit(2);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_synthetic_gguf(
        path: &Path,
        arch: &str,
        meta_u32: &[(&str, u32)],
        tensors: &[(&str, &[usize], u32)],
    ) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kv_count = 1 + meta_u32.len();
        buf.extend_from_slice(&(kv_count as u64).to_le_bytes());

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, arch);
        for &(k, v) in meta_u32 {
            write_str(&mut buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let mut offset = 0u64;
        for &(name, dims, fmt) in tensors {
            write_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&fmt.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            let (blk, bpb) = crate::gguf::quant_block_layout(fmt).unwrap();
            let rows: usize = dims[1..].iter().product();
            let bytes = (dims[0] / blk) * bpb * rows;
            offset += (bytes as u64).next_multiple_of(32);
        }
        let aligned = (buf.len() as u64).next_multiple_of(32) as usize;
        buf.resize(aligned + offset as usize, 0);
        fs::write(path, &buf).unwrap();
    }

    #[test]
    fn collector_collapses_layer_issues() {
        let mut c = RoleCollector::new();
        for i in [0usize, 1, 2, 4, 5, 6] {
            c.record_issue(
                "SSM Alpha",
                "blk.{i}.ssm_alpha.weight",
                Some(i),
                "unsupported quant",
                "Q4_K(12)".into(),
                "Q8_0(8)".into(),
            );
        }
        let (roles, issues) = c.finish();
        assert_eq!(roles.len(), 1);
        assert_eq!(roles[0].tier, Tier::Unsupported);
        assert_eq!(roles[0].issue_count, 6);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].tensor, "blk.{0..6}.ssm_alpha.weight");
        assert_eq!(issues[0].count, 6);
    }

    #[test]
    fn tier_worst_ordering() {
        assert_eq!(Tier::Fast.worst(Tier::Fast), Tier::Fast);
        assert_eq!(Tier::Fast.worst(Tier::Compat), Tier::Compat);
        assert_eq!(Tier::Compat.worst(Tier::Unsupported), Tier::Unsupported);
        assert_eq!(Tier::Unsupported.worst(Tier::Fast), Tier::Unsupported);
    }

    #[test]
    fn synthetic_unsupported_arch_and_muse_all_issues_reported() {
        let p1 = std::env::temp_dir().join(format!("omega-compat-u-{}.gguf", std::process::id()));
        write_synthetic_gguf(&p1, "deepseek41", &[], &[("blk.0.attn_q.weight", &[256, 4], 16)]);
        let rep = check_path(&p1).unwrap();
        assert_eq!(rep.status, Tier::Unsupported);
        assert_eq!(rep.architecture, "deepseek41");
        assert!(rep.dims_issues.iter().any(|s| s.contains("unsupported architecture")));
        let _ = fs::remove_file(&p1);

        let p2 = std::env::temp_dir().join(format!("omega-compat-m-{}.gguf", std::process::id()));
        write_synthetic_gguf(
            &p2,
            "muse-glimmer",
            &[
                ("muse-glimmer.block_count", 1),
                ("muse-glimmer.embedding_length", 256),
                ("muse-glimmer.feed_forward_length", 256),
                ("muse-glimmer.attention.head_count", 2),
                ("muse-glimmer.attention.head_count_kv", 1),
                ("muse-glimmer.attention.key_length", 128),
                ("muse-glimmer.attention.sliding_window", 2048),
                ("muse-glimmer.vocab_size_unpadded", 4),
            ],
            &[
                ("token_embd.weight", &[256, 4], 13), // Q5_K -> unsupported for Muse
                ("output.weight", &[256, 4], 12),
                ("output_norm.weight", &[256], 0),
                ("blk.0.attn_q.weight", &[256, 256], 13),
            ],
        );
        let rep2 = check_path(&p2).unwrap();
        assert_eq!(rep2.status, Tier::Unsupported);
        // Must report missing tensors in one pass while recognizing Q5_K as Compat
        assert!(rep2.issues.len() >= 3);
        let _ = fs::remove_file(&p2);

        // Inkling 2 Mini: padded vocab + NVFP4/Q5_K+Q8_0 = Fast; IQ4_NL = Compat
        let p3 = std::env::temp_dir().join(format!("omega-compat-ink-{}.gguf", std::process::id()));
        write_synthetic_gguf(
            &p3,
            "inkling2_loop",
            &[
                ("inkling2_loop.block_count", 2),
                ("inkling2_loop.embedding_length", 256),
            ],
            &[
                ("token_embd.weight", &[256, 32], 8),
                ("output.weight", &[256, 32], 8),
                ("blk.0.ffn_gate_up_exps.weight", &[256, 256, 2], 40),
                ("blk.0.ffn_down_exps.weight", &[256, 256, 2], 40),
                ("blk.1.ffn_gate_up_exps.weight", &[256, 256, 2], 13),
                ("blk.1.ffn_down_exps.weight", &[256, 256, 2], 8),
            ],
        );
        let rep3 = check_path(&p3).unwrap();
        assert_eq!(rep3.status, Tier::Fast);
        assert!(rep3.issues.is_empty());
        let _ = fs::remove_file(&p3);

        let p4 = std::env::temp_dir().join(format!("omega-compat-ink-c-{}.gguf", std::process::id()));
        write_synthetic_gguf(
            &p4,
            "inkling2_loop",
            &[
                ("inkling2_loop.block_count", 1),
                ("inkling2_loop.embedding_length", 256),
            ],
            &[
                ("token_embd.weight", &[256, 32], 8),
                ("output.weight", &[256, 32], 8),
                ("blk.0.ffn_gate_up_exps.weight", &[256, 256, 2], 20),
                ("blk.0.ffn_down_exps.weight", &[256, 256, 2], 20),
            ],
        );
        let rep4 = check_path(&p4).unwrap();
        assert_eq!(rep4.status, Tier::Compat);
        assert!(rep4.issues.is_empty());
        let _ = fs::remove_file(&p4);
    }
}
