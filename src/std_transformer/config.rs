//! Architecture configuration and RoPE frequency builder for `StdTransformer`:
//! `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss`, and `deepseek2`.
use crate::gguf::{Model as GgufModel, Shards};
use std::error::Error;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub(crate) fn is_std_arch(arch: &str) -> bool {
    matches!(
        arch,
        "llama" | "qwen2" | "qwen3" | "qwen3moe" | "gemma2" | "gemma3" | "mistral3" | "qwen2moe" | "phi3" | "gpt-oss" | "deepseek2"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RopeStyle {
    /// Adjacent pairs `(2i, 2i+1)` — Llama 2/3, Mistral 3, Mixtral.
    Norm = 0,
    /// Half-split `(i, i + rope_dim/2)` — Qwen 2/2.5/2-MoE, Qwen 3/3-MoE, Gemma 2/3.
    Neox = 1,
}

#[derive(Clone, Debug)]
pub(crate) struct StdConfig {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_style: RopeStyle,
    #[allow(dead_code)]
    pub freq_base: f32,
    pub eps: f32,
    pub vocab: usize,
    #[allow(dead_code)]
    pub context_meta: usize,
    pub n_expert: usize,
    pub top_k: usize,
    pub ff_exp: usize,
    pub ff_shared: usize,
    pub norm_topk_prob: bool,
    pub expert_weight_scale: f32,
    pub tied_embeddings: bool,
    pub inv_freq: Vec<f32>,
    pub inv_freq_swa: Option<Vec<f32>>,
    pub rope_mscale: f32,
    pub embd_scale: f32,
    /// 0 = SwiGLU, 1 = GEGLU (Gemma 2/3), 2 = SwiGLU-OAI (gpt-oss: alpha=1.702, limit=7.0).
    pub act_mode: i32,
    /// MoE router gating function: 0 = Softmax->TopK, 1 = TopK->Softmax (gpt-oss), 2 = Sigmoid->TopK (DeepSeek-V3/GLM-4.7).
    pub gating_func: i32,
    pub pre_ffn_from_post_attn: bool,
    pub attn_scale: f32,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>,
    pub attn_temp_scale: f32,
    pub attn_temp_floor: f32,
    // DeepSeek2 / GLM-4.7 Multi-head Latent Attention (MLA) & MoE extensions
    pub is_mla: bool,
    pub is_mla_absorbed: bool,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_dim: usize,
    pub v_head_dim: usize,
    pub n_layer_dense_lead: usize,
    pub n_expert_groups: usize,
    pub n_group_used: usize,
}

impl StdConfig {
    pub(crate) fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub(crate) fn o_in_dim(&self) -> usize {
        self.n_head * self.v_head_dim
    }

    pub(crate) fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    pub(crate) fn kv_n_head(&self) -> usize {
        if self.is_mla_absorbed {
            1
        } else if self.is_mla {
            self.n_head
        } else {
            self.n_head_kv
        }
    }

    pub(crate) fn kv_k_dim(&self) -> usize {
        if self.is_mla_absorbed {
            self.kv_lora_rank + self.rope_dim
        } else {
            self.head_dim
        }
    }

    pub(crate) fn kv_v_dim(&self) -> usize {
        if self.is_mla_absorbed {
            self.kv_lora_rank
        } else {
            self.v_head_dim
        }
    }

    pub(crate) fn is_moe(&self) -> bool {
        self.n_expert > 0
    }

    pub(crate) fn is_layer_moe(&self, il: usize) -> bool {
        self.n_expert > 0 && il >= self.n_layer_dense_lead
    }

    pub(crate) fn from_gguf(m: &GgufModel, shards: Option<&Shards>) -> Result<Self> {
        if let Some(s) = shards {
            Self::from_gguf_files_ctx(&s.files, None)
        } else {
            Self::from_gguf_files_ctx(std::slice::from_ref(m), None)
        }
    }

    pub(crate) fn from_gguf_files_ctx(files: &[GgufModel], runtime_ctx: Option<usize>) -> Result<Self> {
        let m = files.first().ok_or("empty GGUF file list")?;
        let has_t = |name: &str| files.iter().any(|f| f.tensors.contains_key(name));
        let find_t = |name: &str| files.iter().find_map(|f| f.info(name).ok());
        let find_floats = |name: &str| files.iter().find_map(|f| f.floats(name).ok()).map(|c| c.into_owned());
        let arch = m.architecture().to_owned();
        if !is_std_arch(&arch) {
            return Err(format!("StdTransformer does not support architecture '{arch}'").into());
        }
        let req_u64 = |k: &str| -> Result<usize> {
            let v = m
                .meta_u64(k)
                .ok_or_else(|| format!("{arch}: missing metadata {arch}.{k}"))?;
            Ok(usize::try_from(v)?)
        };
        let n_layer = req_u64("block_count")?;
        let n_embd = req_u64("embedding_length")?;
        let n_head = req_u64("attention.head_count")?;
        let n_head_kv = m.meta_u64("attention.head_count_kv").unwrap_or(n_head as u64) as usize;
        if n_layer == 0 || n_embd == 0 || n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return Err(format!(
                "{arch}: invalid geometry (layers={n_layer}, d={n_embd}, heads={n_head}, kv={n_head_kv})"
            )
            .into());
        }
        let is_mla = arch == "deepseek2";
        let is_mla_absorbed = is_mla && has_t("blk.0.attn_k_b.weight");
        let q_lora_rank = if is_mla {
            m.meta_u64("attention.q_lora_rank").unwrap_or(0) as usize
        } else {
            0
        };
        let kv_lora_rank = if is_mla {
            m.meta_u64("attention.kv_lora_rank").unwrap_or(512) as usize
        } else {
            0
        };
        let raw_head_dim = m
            .meta_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head);
        let raw_v_head_dim = m
            .meta_u64("attention.value_length")
            .map(|v| v as usize)
            .unwrap_or(raw_head_dim);
        let rope_dim = m
            .meta_u64("rope.dimension_count")
            .map(|v| v as usize)
            .unwrap_or(raw_head_dim);
        let (head_dim, v_head_dim, qk_nope_dim) = if is_mla {
            let hd_mla = m
                .meta_u64("attention.key_length_mla")
                .map(|v| v as usize)
                .unwrap_or(raw_head_dim);
            let vd_mla = m
                .meta_u64("attention.value_length_mla")
                .map(|v| v as usize)
                .unwrap_or(raw_v_head_dim);
            let nope = hd_mla
                .checked_sub(rope_dim)
                .ok_or_else(|| format!("{arch}: key_length_mla={hd_mla} < rope_dim={rope_dim}"))?;
            if nope == 0 || nope % 32 != 0 || rope_dim == 0 || rope_dim % 2 != 0 {
                return Err(format!(
                    "{arch}: invalid MLA dims (qk_nope={nope}, rope_dim={rope_dim}, hd_mla={hd_mla})"
                )
                .into());
            }
            if kv_lora_rank == 0 || kv_lora_rank % 32 != 0 || kv_lora_rank > 512 || (kv_lora_rank + rope_dim) > 1024 {
                return Err(format!(
                    "{arch}: unsupported kv_lora_rank={kv_lora_rank} / rope_dim={rope_dim}"
                )
                .into());
            }
            if vd_mla == 0 || vd_mla % 32 != 0 || vd_mla > 512 || hd_mla > 512 {
                return Err(format!(
                    "{arch}: unsupported MLA head dims (hd_mla={hd_mla}, vd_mla={vd_mla})"
                )
                .into());
            }
            if q_lora_rank > 0 && q_lora_rank % 32 != 0 {
                return Err(format!("{arch}: q_lora_rank={q_lora_rank} must be a multiple of 32").into());
            }
            (hd_mla, vd_mla, nope)
        } else {
            if !matches!(raw_head_dim, 64 | 96 | 128 | 256) || raw_v_head_dim != raw_head_dim {
                return Err(format!(
                    "{arch}: unsupported head_dim={raw_head_dim} / v_head_dim={raw_v_head_dim} (expected 64, 96, 128, or 256)"
                )
                .into());
            }
            if rope_dim == 0 || rope_dim > raw_head_dim || rope_dim % 2 != 0 {
                return Err(format!("{arch}: invalid rope_dim={rope_dim} for head_dim={raw_head_dim}").into());
            }
            (raw_head_dim, raw_v_head_dim, 0)
        };
        let n_layer_dense_lead = m.meta_u64("leading_dense_block_count").unwrap_or(0) as usize;
        let n_expert = m.meta_u64("expert_count").unwrap_or(0) as usize;
        let top_k = m.meta_u64("expert_used_count").unwrap_or(0) as usize;
        let n_expert_groups = m.meta_u64("expert_group_count").unwrap_or(0) as usize;
        let n_group_used = m.meta_u64("expert_group_used_count").unwrap_or(0) as usize;
        let ff = m.meta_u64("feed_forward_length").unwrap_or(0) as usize;
        let ff_exp = m
            .meta_u64("expert_feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                if arch == "qwen2moe" && top_k > 0 && ff > 0 {
                    ff / top_k
                } else {
                    ff
                }
            });
        let n_shared_experts = m.meta_u64("expert_shared_count").unwrap_or(0) as usize;
        let ff_shared = m
            .meta_u64("expert_shared_feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                if arch == "qwen2moe" {
                    ff
                } else if is_mla && n_shared_experts > 0 {
                    ff_exp * n_shared_experts
                } else {
                    0
                }
            });
        if n_expert > 0 {
            if n_expert > 256 || top_k == 0 || top_k > 16 || top_k > n_expert || ff_exp == 0 {
                return Err(format!(
                    "{arch}: unsupported MoE config (experts={n_expert}, top_k={top_k}, ff_exp={ff_exp})"
                )
                .into());
            }
            if n_layer_dense_lead > 0 && (ff == 0 || ff % 32 != 0) {
                return Err(format!(
                    "{arch}: leading_dense_block_count={n_layer_dense_lead} requires feed_forward_length multiple of 32 (got {ff})"
                )
                .into());
            }
        } else if ff == 0 {
            return Err(format!("{arch}: missing feed_forward_length").into());
        }
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        if n_embd % 32 != 0 || q_dim % 32 != 0 || (!is_mla && kv_dim % 32 != 0) {
            return Err(format!(
                "{arch}: dimensions must be multiples of 32 (d={n_embd}, q_dim={q_dim}, kv_dim={kv_dim})"
            )
            .into());
        }
        let check_ff = if n_expert > 0 { ff_exp } else { ff };
        if check_ff % 32 != 0 || (ff_shared > 0 && ff_shared % 32 != 0) {
            return Err(format!("{arch}: FFN dimension must be a multiple of 32").into());
        }

        let vocab = m.vocab_size();
        let vocab = if vocab > 0 {
            vocab
        } else {
            let te = find_t("token_embd.weight").ok_or("missing token_embd.weight")?;
            *te.dims.get(1).ok_or("invalid token_embd.weight dims")?
        };
        if vocab == 0 {
            return Err(format!("{arch}: missing vocabulary size").into());
        }

        let rope_style = match arch.as_str() {
            "llama" | "mistral3" | "deepseek2" => RopeStyle::Norm,
            "qwen2" | "qwen3" | "qwen3moe" | "qwen2moe" | "gemma2" | "gemma3" | "phi3" | "gpt-oss" => RopeStyle::Neox,
            _ => unreachable!(),
        };
        let freq_base = m.meta_f32("rope.freq_base").unwrap_or(10_000.0);
        let eps = m.meta_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let context_meta = m.meta_u64("context_length").unwrap_or(4096) as usize;
        let default_norm_topk = !matches!(arch.as_str(), "qwen2moe" | "gpt-oss" | "deepseek2");
        let norm_topk_prob = m
            .meta_raw(&format!("{arch}.expert_weights_norm"))
            .and_then(|v| v.as_bool())
            .unwrap_or(default_norm_topk);
        let expert_weight_scale = m.meta_f32("expert_weights_scale").unwrap_or(1.0);
        let tied_embeddings = !has_t("output.weight");

        // Gemma 2/3, gpt-oss & DeepSeek2 specific model parameters (verified against llama.cpp)
        let is_gemma = matches!(arch.as_str(), "gemma2" | "gemma3");
        let embd_scale = if is_gemma { (n_embd as f32).sqrt() } else { 1.0 };
        let act_mode = if is_gemma {
            1
        } else if arch == "gpt-oss" {
            2
        } else {
            0
        };
        let gating_func = if arch == "gpt-oss" {
            1
        } else if let Some(gf) = m.meta_u64("expert_gating_func") {
            match gf {
                2 => 2, // Sigmoid -> TopK
                3 => 1, // TopK -> Softmax
                _ => 0, // Softmax -> TopK
            }
        } else if is_mla && matches!(n_layer, 47 | 48) && vocab == 154_880 {
            2
        } else {
            0
        };
        let pre_ffn_from_post_attn = arch == "gpt-oss";
        let mut attn_scale = if (arch == "gemma2" && n_layer == 46) || (arch == "gemma3" && n_layer == 62) {
            1.0 / ((n_embd / n_head) as f32).sqrt()
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let attn_logit_softcap = if arch == "gemma2" {
            m.meta_f32("attn_logit_softcapping").unwrap_or(50.0)
        } else {
            0.0
        };
        let final_logit_softcap = match arch.as_str() {
            "gemma2" => m.meta_f32("final_logit_softcapping").unwrap_or(30.0),
            "gemma3" => m.meta_f32("final_logit_softcapping").unwrap_or(0.0),
            _ => 0.0,
        };

        // Sliding Window Attention pattern (matches llama_hparams::set_swa_pattern, dense_first=false)
        // Note: llama.cpp phi3.cpp explicitly disables SWA for phi3.
        let swa_window = match arch.as_str() {
            "gemma2" => m.meta_u64("attention.sliding_window").unwrap_or(4096) as usize,
            "gemma3" => m.meta_u64("attention.sliding_window").unwrap_or(0) as usize,
            "gpt-oss" => m.meta_u64("attention.sliding_window").unwrap_or(128) as usize,
            _ => 0,
        };
        let mut swa_pattern = vec![false; n_layer];
        if swa_window > 0 {
            let pat_key = format!("{arch}.attention.sliding_window_pattern");
            if let Some(arr) = m.meta_raw(&pat_key).and_then(|v| v.as_array()) {
                for (il, v) in arr.iter().take(n_layer).enumerate() {
                    swa_pattern[il] = v.as_bool().unwrap_or(false);
                }
            } else {
                let default_pat = if matches!(arch.as_str(), "gemma2" | "gpt-oss") { 2usize } else { 6usize };
                let n_pat = m.meta_u64("attention.sliding_window_pattern").unwrap_or(default_pat as u64) as usize;
                for (il, slot) in swa_pattern.iter_mut().enumerate() {
                    *slot = n_pat == 0 || (il % n_pat) < (n_pat - 1);
                }
            }
        }

        // Mistral 3 attention temperature tuning
        let attn_temp_scale = if arch == "mistral3" {
            m.meta_f32("attention.temperature_scale").unwrap_or(0.0)
        } else {
            0.0
        };
        let attn_temp_floor = if attn_temp_scale != 0.0 {
            m.meta_u64("rope.scaling.original_context_length").unwrap_or(0) as f32
        } else {
            0.0
        };

        // Precompute RoPE inverse frequencies (supports none, linear, yarn, LongRoPE short/long, and rope_freqs.weight).
        let half_r = rope_dim / 2;
        let scaling_type = m
            .meta_raw(&format!("{arch}.rope.scaling.type"))
            .and_then(|v| v.as_str());
        let orig_ctx_u64 = m
            .meta_u64("rope.scaling.original_context_length")
            .unwrap_or(context_meta as u64);
        let rope_factors: Option<Vec<f32>> = find_floats("rope_freqs.weight").or_else(|| {
            if arch == "phi3" {
                let eff_ctx = runtime_ctx.unwrap_or(orig_ctx_u64 as usize);
                if eff_ctx > orig_ctx_u64 as usize {
                    find_floats("rope_factors_long.weight").or_else(|| find_floats("rope_factors_short.weight"))
                } else {
                    find_floats("rope_factors_short.weight").or_else(|| find_floats("rope_factors_long.weight"))
                }
            } else {
                None
            }
        });
        let mut inv_freq = Vec::with_capacity(half_r);
        let mut rope_mscale = m.meta_f32("rope.scaling.attn_factor").unwrap_or(1.0);

        if scaling_type == Some("yarn") {
            let factor = m.meta_f32("rope.scaling.factor").unwrap_or(1.0).max(1e-6) as f64;
            let orig_ctx = orig_ctx_u64 as f64;
            let beta_fast = m.meta_f32("rope.scaling.yarn_beta_fast").unwrap_or(32.0) as f64;
            let beta_slow = m.meta_f32("rope.scaling.yarn_beta_slow").unwrap_or(1.0) as f64;
            let corr_dim = |n_rot: f64| -> f64 {
                (rope_dim as f64) * (orig_ctx / (n_rot * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * (freq_base as f64).ln())
            };
            let low = corr_dim(beta_fast).floor().max(0.0);
            let high = corr_dim(beta_slow).ceil().min((rope_dim - 1) as f64);
            let freq_scale = 1.0 / factor;
            if is_mla {
                // DeepSeek2 YaRN exact contract (llama.cpp deepseek2.cpp:32-36, 424-431 & llama-context.cpp:271-300)
                let yarn_log_mul = m
                    .meta_f32("rope.scaling.yarn_log_multiplier")
                    .or_else(|| m.meta_f32("rope.scaling.yarn_log_mul"))
                    .unwrap_or(0.0) as f64;
                let mscale_param = yarn_log_mul / 0.1;
                if factor > 1.0 {
                    if mscale_param != 0.0 {
                        let mscale_kq = (rope_mscale as f64) * (1.0 + 0.1 * mscale_param * factor.ln());
                        attn_scale = ((mscale_kq * mscale_kq) / (head_dim as f64).sqrt()) as f32;
                    } else {
                        rope_mscale *= (1.0 + 0.1 * factor.ln()) as f32;
                        let mscale_kq = rope_mscale as f64;
                        attn_scale = ((mscale_kq * mscale_kq) / (head_dim as f64).sqrt()) as f32;
                    }
                }
            } else {
                let yarn_log_mul = m
                    .meta_f32("rope.scaling.yarn_log_multiplier")
                    .or_else(|| m.meta_f32("rope.scaling.yarn_log_mul"))
                    .unwrap_or(1.0) as f64;
                if factor > 1.0 {
                    rope_mscale *= (1.0 + 0.1 * yarn_log_mul * factor.ln()) as f32;
                }
            }
            for i in 0..half_r {
                let base_f = (freq_base as f64).powf(-2.0 * (i as f64) / (rope_dim as f64));
                let y = ((i as f64) - low) / (high - low).max(0.001);
                let ramp = 1.0 - y.clamp(0.0, 1.0);
                let mut f = (freq_scale * (1.0 - ramp) + ramp) * base_f;
                if let Some(rf) = rope_factors.as_ref().filter(|v| v.len() == half_r) {
                    if rf[i].is_finite() && rf[i] != 0.0 {
                        f /= rf[i] as f64;
                    }
                }
                inv_freq.push(f as f32);
            }
        } else {
            let linear_factor = if scaling_type == Some("linear") {
                m.meta_f32("rope.scaling.factor").unwrap_or(1.0).max(1e-6)
            } else {
                1.0
            };
            for i in 0..half_r {
                let mut f = (freq_base as f64).powf(-2.0 * (i as f64) / (rope_dim as f64)) as f32;
                if let Some(rf) = rope_factors.as_ref().filter(|v| v.len() == half_r) {
                    if rf[i].is_finite() && rf[i] != 0.0 {
                        f /= rf[i];
                    }
                }
                f /= linear_factor;
                inv_freq.push(f);
            }
        }

        // Separate SWA RoPE frequencies for Gemma 3 (base_swa default 10000, scale = 1.0 without linear scaling)
        let inv_freq_swa = if swa_window > 0 {
            let base_swa = if arch == "gemma3" {
                m.meta_f32("rope.freq_base_swa").unwrap_or(10_000.0)
            } else {
                m.meta_f32("rope.freq_base_swa").unwrap_or(freq_base)
            };
            if arch == "gemma3" || (base_swa - freq_base).abs() > 1e-3 {
                let mut v = Vec::with_capacity(half_r);
                for i in 0..half_r {
                    v.push((base_swa as f64).powf(-2.0 * (i as f64) / (rope_dim as f64)) as f32);
                }
                Some(v)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            arch,
            n_layer,
            n_embd,
            ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_style,
            freq_base,
            eps,
            vocab,
            context_meta,
            n_expert,
            top_k,
            ff_exp,
            ff_shared,
            norm_topk_prob,
            expert_weight_scale,
            tied_embeddings,
            inv_freq,
            inv_freq_swa,
            rope_mscale,
            embd_scale,
            act_mode,
            gating_func,
            pre_ffn_from_post_attn,
            attn_scale,
            attn_logit_softcap,
            final_logit_softcap,
            swa_window,
            swa_pattern,
            attn_temp_scale,
            attn_temp_floor,
            is_mla,
            is_mla_absorbed,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_dim,
            v_head_dim,
            n_layer_dense_lead,
            n_expert_groups,
            n_group_used,
        })
    }
}
