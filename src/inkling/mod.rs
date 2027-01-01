//! Inkling 2 Mini numerical reference and greedy generation with a Rust-owned cache.
pub(crate) use crate::gguf;
pub mod dflash;
mod decode_resident;
use decode_resident::{RollbackableState,StagedForward};
mod math;
mod prefill;
mod replay;
mod server;
mod sampling;
pub(crate) mod json_constraint;
mod cache;
use cache::PromptCachePool;
mod speculative;
pub(crate) mod fallback;
pub(crate) use sampling::{Sampler, SamplingConfig};
pub(crate) mod tokenizer;
use gguf::Model;
use math::Math;
pub use server::{serve, serve_auto};
use std::{
    borrow::Cow,
    collections::VecDeque,
    error::Error,
    io::{BufWriter, Write},
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Vector = Vec<f32>;
const VOCAB_SIZE: usize = 200_058;
fn configured_context() -> Result<usize> {
    match std::env::var_os("INKLING_CONTEXT_LENGTH").as_deref() {
        None => Ok(512),
        Some(value) if value == "512" => Ok(512),
        Some(value) if value == "2048" => Ok(2048),
        Some(value) if value == "4096" => Ok(4096),
        Some(value) if value == "5120" => Ok(5120),
        _ => Err("INKLING_CONTEXT_LENGTH must be 512, 2048, 4096 or 5120".into()),
    }
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
fn grouped_query_key_scores(
    queries: &[f32],
    keys: &[Vector],
    start: usize,
    scores: &mut [[f32; 3]],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps,
    };

    // Three query heads share a key head. Put each query in its own SIMD lane
    // so that every dot product still adds channels in the original order.
    let mut channels = [[0.; 4]; 128];
    for (head, query) in queries.chunks_exact(128).enumerate() {
        for (lanes, &q) in channels.iter_mut().zip(query) {
            lanes[head] = q;
        }
    }
    // SSE is baseline on x86_64. Each load and store covers four valid floats.
    unsafe {
        let packed = channels.map(|q| _mm_loadu_ps(q.as_ptr()));
        // Four independent key positions share the packed query loads. Interleave
        // their accumulators while preserving channel order for each score.
        let (groups, tail_keys) = keys.as_chunks::<4>();
        let (destinations, tail_scores) = scores.as_chunks_mut::<4>();
        for (group, dest) in groups.iter().zip(destinations) {
            let rows = group.each_ref().map(|key| {
                let row: &[f32; 128] = key[start..start + 128].try_into().unwrap();
                row
            });
            let mut sums = [_mm_setzero_ps(); 4];
            for (channel, &q) in packed.iter().enumerate() {
                for j in 0..4 {
                    let k = _mm_set1_ps(rows[j][channel]);
                    sums[j] = _mm_add_ps(sums[j], _mm_mul_ps(q, k));
                }
            }
            for (sum, score) in sums.into_iter().zip(dest) {
                let mut lanes = [0.; 4];
                _mm_storeu_ps(lanes.as_mut_ptr(), sum);
                score.copy_from_slice(&lanes[..3]);
            }
        }
        for (key, score) in tail_keys.iter().zip(tail_scores) {
            let mut sum = _mm_setzero_ps();
            for (&q, &k) in packed.iter().zip(&key[start..start + 128]) {
                sum = _mm_add_ps(sum, _mm_mul_ps(q, _mm_set1_ps(k)));
            }
            let mut lanes = [0.; 4];
            _mm_storeu_ps(lanes.as_mut_ptr(), sum);
            score.copy_from_slice(&lanes[..3]);
        }
    }
}

fn norm(x: &[f32], wave_order: bool) -> Vector {
    let mean = if wave_order && matches!(x.len(), 128 | 2304) {
        // gfx1100 RMSNorm loads four channels per lane and reduces in FP32,
        // first within each 32-lane wave, then across wave totals.
        let mut waves = [0.; 32];
        for (wave, rows) in x.chunks(128).enumerate() {
            let mut lanes = [0.; 32];
            for (out, v) in lanes.iter_mut().zip(rows.chunks_exact(4)) {
                *out = v[3].mul_add(v[3], v[2].mul_add(v[2], v[1].mul_add(v[1], v[0] * v[0])));
            }
            waves[wave] = reduce_wave(lanes);
        }
        reduce_wave(waves) / x.len() as f32
    } else {
        let sum: f64 = x.iter().map(|v| (v * v) as f64).sum();
        (sum / x.len() as f64) as f32
    };
    let inv = 1. / (mean + 1e-6).sqrt();
    x.iter().map(|v| v * inv).collect()
}
fn reduce_wave(mut lanes: [f32; 32]) -> f32 {
    for step in [16, 8, 4, 2, 1] {
        for lane in 0..step {
            lanes[lane] += lanes[lane + step];
        }
    }
    lanes[0]
}
fn multiply(mut x: Vector, y: &[f32]) -> Vector {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a *= b
    }
    x
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn situ(g: f32, u: f32) -> f32 {
    (4. * (g * 0.25).tanh() * sigmoid(g)) * (25. * (u * 0.04).tanh())
}

fn select_experts(scores: &[f32], bias: &[f32]) -> Vec<usize> {
    const TOP_K: usize = 8;
    let mut ranked: Vec<_> = scores
        .iter()
        .enumerate()
        .map(|(id, &score)| (id, score + bias[id]))
        .collect();
    // Preserve the previous stable sort's ascending IDs for equal scores.
    let compare = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if ranked.len() > TOP_K {
        ranked.select_nth_unstable_by(TOP_K, compare);
        ranked.truncate(TOP_K);
    }
    ranked.sort_unstable_by(compare);
    ranked.into_iter().map(|(id, _)| id).collect()
}

#[cfg(test)]
#[test]
fn select_experts_matches_full_stable_sort_with_ties() {
    let scores = [0.25; 128];
    let mut bias = [0.; 128];
    bias[91] = 0.5;
    bias[12] = 0.5;
    bias[4] = -0.5;
    bias[127] = f32::NAN;
    for n in [0, 3, 8, 9, 128] {
        let mut expected: Vec<_> = (0..n).collect();
        expected.sort_by(|&i, &j| (scores[j] + bias[j]).total_cmp(&(scores[i] + bias[i])));
        expected.truncate(8);
        assert_eq!(select_experts(&scores[..n], &bias[..n]), expected);
    }
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in x.iter_mut() {
        *v = (*v - max).exp()
    }
    let sum: f32 = x.iter().sum();
    for v in x {
        *v /= sum
    }
}
fn mix(
    normalized_blocks: &[Vector],
    normalized_current: &[f32],
    queries: &[f32],
    mmvq_graph_order: bool,
) -> Vec<Vector> {
    let states = normalized_blocks
        .iter()
        .rev()
        .map(Vec::as_slice)
        .chain(std::iter::once(normalized_current));
    queries
        .chunks_exact(normalized_current.len())
        .map(|q| {
            let mut scores: Vec<_> = states
                .clone()
                .map(|s| dot(s, q) / (q.len() as f32).sqrt())
                .collect();
            if mmvq_graph_order && scores.len() <= 32 {
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = [0.; 32];
                for (v, s) in scores.iter_mut().zip(&mut sum) {
                    *v = (*v - max).exp();
                    *s = *v;
                }
                let inv = 1. / reduce_wave(sum);
                for v in &mut scores {
                    *v *= inv;
                }
            } else {
                softmax(&mut scores);
            }
            let mut out = vec![0.; q.len()];
            for (s, p) in states.clone().zip(scores) {
                for (v, a) in out.iter_mut().zip(s) {
                    *v += a * p
                }
            }
            out
        })
        .collect()
}
fn clip(x: &mut [f32], width: usize, limit: f32) {
    for h in x.chunks_exact_mut(width) {
        let f = (limit / (dot(h, h).sqrt() + 1e-6)).min(1.);
        for v in h {
            *v *= f
        }
    }
}
type History = VecDeque<Vector>;
#[derive(Clone, Default)]
struct ConvHistories {
    k: History,
    v: History,
    attention: History,
    ffn: History,
}

#[derive(Default)]
struct Slot {
    batch_history: Option<BatchHistory>,
    layer_history: crate::hip::LayerHistory,
    retained_decode_prefix: bool,
    device_prefix: Option<crate::hip::PromptKv>,
    conv: ConvHistories,
    keys: Vec<Vector>,
    values: Vec<Vector>,
}

use crate::hip::BatchHistory;

enum AttentionOutput {
    Projection(Vector),
    Joined { o: Vector, experts: Vector, verified_layer: Option<Vector> },
    Layer(Vector),
}

impl Slot {
    fn finish_batch_history(&mut self,gpu:&crate::hip::Runtime)->Result<()> {
        if let Some(history)=&mut self.batch_history {
            let n=self.keys.len();
            gpu.restore_o_tail(&history.o_ring,n,&mut self.conv.attention)?;
            gpu.restore_o_tail(&history.ffn_ring,n,&mut self.conv.ffn)?;
            self.device_prefix=Some(gpu.take_prompt_kv(&mut history.keys,&history.raw_values,
                &mut history.values,n,&mut self.conv.k,&mut self.conv.v)?);
            self.batch_history=None;
        }
        Ok(())
    }

    fn materialize_prefix(&mut self, gpu: &crate::hip::Runtime) -> Result<()> {
        self.finish_batch_history(gpu)?;
        self.layer_history.restore_kv(gpu,&mut self.keys,&mut self.values,&mut self.conv.k,&mut self.conv.v)?;
        if let Some(prefix) = &self.device_prefix {
            prefix.restore(gpu, &mut self.keys, &mut self.values)?;
            self.device_prefix = None;
        }
        Ok(())
    }
}

fn conv(x: Vector, w: &[f32], dynamic: Option<Vector>, history: &mut History) -> Vector {
    let scale = if dynamic.is_some() {
        1. / 3.
    } else {
        1. / 5f32.sqrt()
    };
    let y = (0..x.len())
        .map(|i| {
            let mut sum = 0.;
            for (lag, prev) in std::iter::once(&x).chain(history.iter()).enumerate() {
                sum += prev[i] * w[4 * i + 3 - lag];
            }
            if let Some(d) = &dynamic {
                for (lag, prev) in std::iter::once(&x).chain(history.iter()).enumerate() {
                    sum += prev[i] * d[i / 128 * 4 + lag]
                }
            }
            (x[i] + sum) * scale
        })
        .collect();
    history.push_front(x);
    history.truncate(3);
    y
}
struct Routing {
    ids: Vec<usize>,
    scores: Vector,
    sum: f32,
}

#[cfg(feature = "attention-profile")]
#[derive(Default)]
struct AttentionProfile {
    inputs: std::time::Duration,
    q_gate: std::time::Duration,
    kv_matrices: std::time::Duration,
    o_matrix: std::time::Duration,
    grouped_qk: std::time::Duration,
    score_loop: std::time::Duration,
    score: std::time::Duration,
    softmax: std::time::Duration,
    value: std::time::Duration,
    heads: usize,
}

struct Engine {
    draft:Option<Box<dyn speculative::DraftGenerator>>,
    draft_epoch:u64,
    vision: Option<crate::vision::inkling2v::Inkling2Vision>,
    runtime_bin: std::path::PathBuf,
    image_embeds: Option<std::collections::HashMap<usize, Vec<f32>>>,
    decode_logits_dump: Option<std::fs::File>,
    width_one_attention: bool,
    next_attention_input: Option<(usize,Vector)>,
    decode_attention_calls: usize,
    decode_joined_calls: usize,
    width_one_moe: bool,
    decode_path_calls: [usize; 3], // NVFP4 MoE, Q5_K/Q8_0 MoE, GPU vocabulary.
    decode_host_ms: Option<[f64; 5]>,
    #[cfg(feature = "attention-profile")]
    attention_profile: AttentionProfile,
    batch_prefill: bool,
    batch_down: bool,
    context: usize,
    attention_boundary_trace: bool,
    m: Model,
    math: Math,
    trace: Option<BufWriter<std::fs::File>>,
    replay: Vec<replay::Token>,
    norm_order: bool,
    mmvq_graph_order: bool,
    position: usize,
}
impl Engine {
    fn stage_clock(&self) -> Option<std::time::Instant> {
        self.decode_host_ms.is_some().then(std::time::Instant::now)
    }

    fn end_stage(&mut self, stage: usize, start: Option<std::time::Instant>) {
        if let (Some(times), Some(start)) = (&mut self.decode_host_ms, start) {
            times[stage] += start.elapsed().as_secs_f64() * 1000.;
        }
    }
    fn record(&mut self, name: &str, layer: usize, values: &[f32]) -> Result<()> {
        if self.attention_boundary_trace && !(self.position >= 1022 && matches!(layer, 0 | 5)
            && matches!(name, "kq_soft_max" | "kqv" | "kq_mask_rel_pos")) {
            return Ok(());
        }
        if let Some(file) = &mut self.trace {
            let name = format!("{name}-{layer}");
            for n in [self.position, name.len(), values.len()] {
                file.write_all(&(n as u32).to_le_bytes())?;
            }
            file.write_all(name.as_bytes())?;
            for value in values {
                file.write_all(&value.to_le_bytes())?;
            }
        }
        Ok(())
    }
    fn control(&mut self, p: &str, x: Vector, msg: &[f32]) -> Result<Vector> {
        let start = self.stage_clock();
        let mut joined = norm(&x, self.norm_order);
        joined.extend(norm(msg, self.norm_order));
        let g = self.mm(&format!("{p}_down.weight"), &joined)?;
        let gain = self.mm(&format!("{p}_gain.weight"), &g)?;
        let forget = self.mm(&format!("{p}_forget.weight"), &g)?;
        let result = (0..x.len())
            .map(|i| x[i] - forget[i].tanh() * x[i] + gain[i].tanh() * msg[i])
            .collect();
        self.end_stage(3, start);
        Ok(result)
    }
    fn mm(&self, n: &str, x: &[f32]) -> Result<Vector> {
        self.math.project(&self.m, n, x, 0)
    }

    fn expert_projections(
        &self,
        name: &str,
        ids: &[usize],
        inputs: &[&[f32]],
        scales: &[f32],
        replay: Option<&replay::ExpertProjection>,
    ) -> Result<Vec<Vector>> {
        if let Some(replay) = replay {
            return ids
                .iter()
                .map(|&id| Ok(replay.expert(id)?.to_vec()))
                .collect();
        }
        let mut outputs = self.math.project_experts(&self.m, name, ids, inputs)?;
        for (output, &id) in outputs.iter_mut().zip(ids) {
            let scale = *scales.get(id).ok_or("missing expert scale")?;
            output.iter_mut().for_each(|value| *value *= scale);
        }
        Ok(outputs)
    }

    fn route(&mut self, i: usize, graph_slot: usize, p: &str, x: &[f32]) -> Result<Routing> {
        let logits = self.mm(&format!("{p}.ffn_gate_inp.weight"), x)?;
        self.record("ffn_moe_logits", i, &logits)?;
        let scores = logits.into_iter().map(sigmoid).collect::<Vector>();
        let bias = self.m.floats(&format!("{p}.exp_probs_b.bias"))?;
        let mut ids = select_experts(&scores, &bias);
        if let Some(routing) = self
            .replay
            .get(self.position)
            .and_then(|token| token.routing.as_ref())
            .filter(|routing| routing.layer == graph_slot)
        {
            ids.copy_from_slice(&routing.experts);
        }
        if self.trace.is_some() {
            self.record(
                "ffn_moe_topk",
                i,
                &ids.iter().map(|&id| id as f32).collect::<Vec<_>>(),
            )?;
        }
        let sum = if self.mmvq_graph_order {
            let mut lanes = [0.; 32];
            for (v, &id) in lanes.iter_mut().zip(&ids) {
                *v = scores[id];
            }
            reduce_wave(lanes)
        } else {
            ids.iter().map(|&i| scores[i]).sum()
        };
        Ok(Routing { ids, scores, sum })
    }

    fn expert_scales(&self, prefix: &str, count: usize) -> Result<Cow<'_, [f32]>> {
        let key = format!("{prefix}.scale");
        if self.m.tensors.contains_key(&key) {
            self.m.floats(&key)
        } else {
            Ok(Cow::Owned(vec![1.; count]))
        }
    }

    fn moe(&mut self, i: usize, p: &str, x: &[f32], routing: Routing, projected: Option<Vec<Vector>>, mut profile: Option<&mut [std::time::Duration; 4]>) -> Result<Vector> {
        let timing = profile.is_some();
        let timer = || timing.then(std::time::Instant::now);
        let Routing { ids, scores, sum } = routing;
        let gu = format!("{p}.ffn_gate_up_exps");
        let down = format!("{p}.ffn_down_exps");
        let scales = [self.expert_scales(&gu, scores.len())?, self.expert_scales(&down, scores.len())?];
        let replay = self.replay.get(self.position).filter(|_| i == 0);
        let gate_name = format!("{gu}.weight");
        let down_name = format!("{down}.weight");
        if self.trace.is_none()
            && replay.is_none()
            && projected.is_none()
            && std::env::var("INKLING_COMPAT_GPU").as_deref() != Ok("0")
        {
            if let Some(out) = self.math.compat_moe_gpu(
                &self.m,
                &gate_name,
                &down_name,
                x,
                &ids,
                &scores,
                sum,
                &scales[0],
                &scales[1],
            )? {
                return Ok(out);
            }
        }
        let fused = if self.trace.is_none() && replay.is_none() {
            self.math
                .project_gate_and_situ(&self.m, &gate_name, &ids, x, &scales[0])?
        } else {
            None
        };
        let (gate_up, hidden) = if let Some(hidden) = fused {
            (None, hidden)
        } else {
            let started = timer();
            let gate_up = if let Some(mut rows) = projected {
                for (row, &id) in rows.iter_mut().zip(&ids) {
                    let scale = scales[0][id];
                    row.iter_mut().for_each(|v| *v *= scale);
                }
                rows
            } else { self.expert_projections(
                &gate_name,
                &ids,
                &[x],
                &scales[0],
                replay.and_then(|token| token.gate_up.as_ref()),
            )? };
            if let (Some(t), Some(times)) = (started, profile.as_deref_mut()) { times[0] += t.elapsed(); }
            let started = timer();
            let hidden: Vec<Vector> = gate_up
                .iter()
                .map(|both| {
                    let (g, u) = both.split_at(both.len() / 2);
                    g.iter()
                        .zip(u)
                        .map(|(&g, &u)| situ(g, u))
                        .collect()
                })
                .collect();
            if let (Some(t), Some(times)) = (started, profile.as_deref_mut()) { times[1] += t.elapsed(); }
            (Some(gate_up), hidden)
        };
        let inputs: Vec<_> = hidden.iter().map(Vec::as_slice).collect();
        if let Some(gpu) = self.math.gpu.as_ref().filter(|g| self.width_one_moe && g.verify_decode_experts)
            && let Some(actual) = gpu.verified_down_input.take() {
            self.math.check_decode_down_input(&inputs, (20..=23).contains(&i), &actual)?;
        }
        let down_name = format!("{down}.weight");
        let down_replay = replay.and_then(|token| token.down.as_ref());
        if self.trace.is_none() && down_replay.is_none() {
            let scales_and_probs = ids
                .iter()
                .map(|&id| {
                    let scale = *scales[1].get(id).ok_or("missing expert scale")?;
                    Ok((scale, scores[id] / sum * 8.))
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some(out) = self.math.project_weighted_down(
                &self.m,
                &down_name,
                &ids,
                &inputs,
                &scales_and_probs,
            )? {
                return Ok(out);
            }
        }
        let started = timer();
        let down = self.expert_projections(&down_name, &ids, &inputs, &scales[1], down_replay)?;
        if let (Some(t), Some(times)) = (started, profile.as_deref_mut()) { times[2] += t.elapsed(); }
        let started = timer();
        let mut out = vec![0.; x.len()];
        let mut gate_up_trace = Vec::new();
        let mut hidden_trace = Vec::new();
        let mut down_trace = Vec::new();
        for (slot, ((id, hidden), y)) in ids.into_iter().zip(hidden).zip(down).enumerate() {
            if self.trace.is_some() {
                let projections = gate_up
                    .as_ref()
                    .ok_or("missing traced Gate+Up projections")?;
                gate_up_trace.extend_from_slice(&projections[slot]);
                hidden_trace.extend_from_slice(&hidden);
                down_trace.extend_from_slice(&y);
            }
            let prob = scores[id] / sum * 8.;
            for (v, a) in out.iter_mut().zip(y) {
                *v += a * prob
            }
        }
        if let (Some(t), Some(times)) = (started, profile) { times[3] += t.elapsed(); }
        if self.trace.is_some() {
            self.record("ffn_moe_gate_up_scaled", i, &gate_up_trace)?;
            self.record("ffn_moe_situ", i, &hidden_trace)?;
            self.record("ffn_moe_down_scaled", i, &down_trace)?;
        }
        self.record("ffn_moe_out", i, &out)?;
        Ok(out)
    }
    fn attention_mix(&self, i: usize, x: &[f32], normalized_blocks: &[Vector]) -> Result<Vec<Vector>> {
        let prefix = format!("blk.{i}");
        let w = |s: &str| format!("{prefix}.{s}.weight");
        let mixed = if self.m.tensors.contains_key(&w("attn_res_query")) {
            mix(
                normalized_blocks,
                &norm(x, self.norm_order),
                &self.m.floats(&w("attn_res_query"))?,
                self.mmvq_graph_order,
            )
        } else {
            vec![x.to_vec()]
        };
        Ok(mixed)
    }

    fn attention_inputs(
        &mut self,
        i: usize,
        x: &[f32],
        normalized_blocks: &[Vector],
        messages: Option<&[Vector]>,
    ) -> Result<Vec<Vector>> {
        let mixed = self.attention_mix(i, x, normalized_blocks)?;
        let prefix = format!("blk.{i}");
        let w = |s: &str| format!("{prefix}.{s}.weight");
        let swa = self.m.tensors.contains_key(&w("attn_norm"));
        let mut inputs = vec![];
        for (j, c) in ["q", "k", "v"].iter().enumerate() {
            let mut v = mixed[if mixed.len() == 1 { 0 } else { j }].clone();
            if let Some(msg) = messages {
                v = self.control(&format!("{prefix}.loop_{c}_ctrl"), v, &msg[j])?
            }
            let name = if swa {
                "attn_norm".to_string()
            } else {
                format!("attn_{c}_inp_norm")
            };
            inputs.push(multiply(
                norm(&v, self.norm_order),
                &self.m.floats(&w(&name))?,
            ));
        }
        Ok(inputs)
    }

    fn gated_attention(
        &mut self,
        i: usize,
        slot: &mut Slot,
        inputs: Vec<Vector>,
        gate: Vector,
        query: Vector,
        key_value: [Vector; 2],
        qk_history: Option<&mut crate::hip::QkHistory>,
    ) -> Result<Vector> {
        let q = self.prepare_attention_history(i, slot, &inputs, query, key_value)?;
        #[cfg(feature = "attention-profile")]
        let qk_start = std::time::Instant::now();
        let end = slot.keys.len();
        let gpu_scores = match qk_history {
            Some(history) => Some(self.math.gpu.as_ref().ok_or("QK requires HIP")?
                .qk_scores(history, &slot.keys, &q, end.saturating_sub(self.attention_window(i)?), self.context)?),
            None => None,
        };
        #[cfg(feature = "attention-profile")]
        if gpu_scores.is_some() {
            let elapsed = qk_start.elapsed();
            self.attention_profile.grouped_qk += elapsed;
            self.attention_profile.score += elapsed;
        }
        self.finish_gated_attention(i, slot, end, &inputs, &gate, &q, gpu_scores.as_deref(), None, None)
    }

    fn attention_window(&self, i: usize) -> Result<usize> {
        if self.m.tensors.contains_key(&format!("blk.{i}.attn_norm.weight")) {
            Ok(self.m.info(&format!("blk.{i}.attn_rel_bias.weight"))?.dims.iter().product::<usize>() / 16)
        } else { Ok(self.context) }
    }

    fn prepare_attention_history(&mut self, i: usize, slot: &mut Slot, inputs: &[Vector],
        query: Vector, key_value: [Vector; 2]) -> Result<Vector> {
        let prefix = format!("blk.{i}");
        let w = |s: &str| format!("{prefix}.{s}.weight");
        let swa = self.m.tensors.contains_key(&w("attn_norm"));
        let mut q = multiply(
            query,
            &self.m.floats(&w("attn_q_clip"))?,
        );
        clip(&mut q, 128, 22.627417);
        self.record("Qcur", i, &q)?;
        for ((idx, c), v) in [(1, "k"), (2, "v")].into_iter().zip(key_value) {
            self.append_kv(i,slot,inputs,idx,c,v,swa)?;
        }
        Ok(q)
    }

    fn append_kv(&mut self, i: usize, slot: &mut Slot, inputs: &[Vector], idx: usize,
        c: &str, v: Vector, swa: bool) -> Result<()> {
        let w = |s: &str| format!("blk.{i}.{s}.weight");
        let input = &inputs[idx];
        if i == 0 && idx == 1 {
            self.record("k_proj_input", i, input)?;
        }
        if i == 0 {
            self.record(if idx == 1 { "k_proj" } else { "v_proj" }, i, &v)?;
        }
        let dynamic = if swa {
            None
        } else {
            Some(self.mm(&w(&format!("attn_{c}_conv_proj")), input)?)
        };
        self.append_convolved_kv(i,slot,idx,c,v,dynamic)
    }

    fn append_convolved_kv(&mut self, i: usize, slot: &mut Slot, idx: usize, c: &str,
        v: Vector, dynamic: Option<Vector>) -> Result<()> {
        let w = |s: &str| format!("blk.{i}.{s}.weight");
        let v = conv(
            v,
            &self.m.floats(&w(&format!("attn_{c}_conv")))?,
            dynamic,
            if idx == 1 {
                &mut slot.conv.k
            } else {
                &mut slot.conv.v
            },
        );
        let mut v = if idx == 1 {
            v
        } else {
            v.chunks_exact(128)
                .flat_map(|head| norm(head, self.norm_order))
                .collect()
        };
        if idx == 1 {
            clip(&mut v, 128, 22.627417)
        }
        self.record(if idx == 1 { "Kcur" } else { "Vcur" }, i, &v)?;
        self.math.round_fp16_in_place(&mut v);
        if idx == 1 {
            slot.keys.push(v)
        } else {
            slot.values.push(v)
        }
        Ok(())
    }

    fn relative_and_sink(&mut self, i: usize, input: &[f32]) -> Result<(Vector, Vector)> {
        let w = |s: &str| format!("blk.{i}.{s}.weight");
        let mut rel = multiply(
            self.mm(&w("attn_rel"), input)?,
            &self.m.floats(&w("attn_rel_clip"))?,
        );
        clip(&mut rel, 16, 8.);
        self.record("Rcur", i, &rel)?;
        let sinks = self.mm(&w("attn_sink_proj"), input)?;
        if i == 0 {
            self.record("sink_proj", i, &sinks)?;
        }
        Ok((rel,sinks))
    }

    fn finish_gated_attention(&mut self, i: usize, slot: &Slot, end: usize, inputs: &[Vector],
        gate: &[f32], q: &[f32], gpu_scores: Option<&[f32]>, mut deferred: Option<&mut Vector>,
        mut boundary: Option<&mut Vec<f32>>) -> Result<Vector> {
        let w = |s: &str| format!("blk.{i}.{s}.weight");
        let swa = self.m.tensors.contains_key(&w("attn_norm"));
        let (rel,sinks) = self.relative_and_sink(i,&inputs[0])?;
        let table = self.m.floats(&w("attn_rel_bias"))?;
        let extent = table.len() / 16;
        let skipped = if swa { end.saturating_sub(extent) } else { 0 };
        let keys = &slot.keys[skipped..end];
        let values = &slot.values[skipped..end];
        let n = keys.len();
        let mut attn = vec![0.; q.len()];
        let mut qk_trace = Vec::new();
        let mut prob_trace = Vec::new();
        let mut mask_trace = Vec::new();
        let trace_attention = self.trace.is_some() && if self.attention_boundary_trace { self.position >= 1022 && matches!(i, 0 | 5) } else { i == 0 };
        let hip = self.math.uses_hip();
        let simd_qk = cfg!(target_arch = "x86_64") && hip && gpu_scores.is_none();
        let mut grouped_qk = if simd_qk { vec![[0.; 3]; n] } else { Vec::new() };
        let heads = attn.as_chunks_mut::<128>().0;
        let shared_heads = if self.math.can_share_attention_values() { heads.len() / 3 * 3 } else { 0 };
        let mut probabilities: [Vector; 3] = Default::default();
        for (h, query) in q.chunks_exact(128).enumerate() {
            #[cfg(feature = "attention-profile")]
            let score_start = std::time::Instant::now();
            let start = h / 3 * 128;
            #[cfg(target_arch = "x86_64")]
            if simd_qk && h % 3 == 0 {
                #[cfg(feature = "attention-profile")]
                let qk_start = std::time::Instant::now();
                let queries = &q[h * 128..q.len().min((h + 3) * 128)];
                grouped_query_key_scores(queries, keys, start, &mut grouped_qk);
                #[cfg(feature = "attention-profile")]
                { self.attention_profile.grouped_qk += qk_start.elapsed(); }
            }
            let mut scores = vec![0.; n + 1];
            if trace_attention {
                qk_trace.resize(qk_trace.len() + skipped, 0.);
                mask_trace.resize(mask_trace.len() + skipped, f32::NEG_INFINITY);
                prob_trace.resize(prob_trace.len() + skipped, 0.);
            }
            #[cfg(feature = "attention-profile")]
            let loop_start = std::time::Instant::now();
            for (j, k) in keys.iter().enumerate() {
                let d = n - 1 - j;
                let relative = if d < extent {
                    dot(&rel[h * 16..h * 16 + 16], &table[d * 16..d * 16 + 16])
                } else {
                    0.
                };
                let bias = relative - sinks[h];
                // Only the cached K/V vectors have been rounded to FP16.
                let qk = if let Some(all) = &gpu_scores {
                    all[h * n + j]
                } else if simd_qk {
                    grouped_qk[j][h % 3]
                } else {
                    dot(query, &k[start..start + 128])
                };
                // The relative bias and sink shift are in the attention mask.
                scores[j] = qk * (1. / 128f32.sqrt()) + bias;
                if trace_attention {
                    qk_trace.push(qk);
                    mask_trace.push(bias);
                }
            }
            #[cfg(feature = "attention-profile")]
            let softmax_start = std::time::Instant::now();
            if let Some(buf) = boundary.as_deref_mut() { buf.extend_from_slice(&scores); }
            softmax(&mut scores);
            if let Some(buf) = boundary.as_deref_mut() { buf.extend_from_slice(&scores); }
            #[cfg(feature = "attention-profile")]
            let value_start = std::time::Instant::now();
            if trace_attention {
                prob_trace.extend_from_slice(&scores[..n]);
                qk_trace.resize(qk_trace.len() + self.context - skipped - n, 0.);
                prob_trace.resize(prob_trace.len() + self.context - skipped - n, 0.);
                mask_trace.resize(mask_trace.len() + self.context - skipped - n, 0.);
            }
            // The gfx1100 value matvec rounds probabilities and products to FP16.
            if let Some(batch) = deferred.as_deref_mut() {
                batch.extend_from_slice(&scores[..n]);
            } else {
                if hip {
                    self.math.round_fp16_in_place(&mut scores[..n]);
                }
                if h < shared_heads {
                    probabilities[h % 3] = scores;
                    if h % 3 == 2 {
                        let group = (&mut heads[h - 2..=h]).try_into().unwrap();
                        self.math.accumulate_shared_values(group, values, start, &probabilities);
                    }
                } else {
                    for (v, p) in values.iter().zip(scores) {
                        let value = v[start..start + 128].try_into().unwrap();
                        self.math.accumulate_attention_value(&mut heads[h], value, p);
                    }
                }
            }
            #[cfg(feature = "attention-profile")]
            {
                let profile = &mut self.attention_profile;
                profile.value += value_start.elapsed();
                profile.score += softmax_start - score_start;
                profile.score_loop += softmax_start - loop_start;
                profile.softmax += value_start - softmax_start;
                profile.heads += 1;
            }
        }
        if trace_attention {
            self.record("kq", i, &qk_trace)?;
            self.record("kq_soft_max", i, &prob_trace)?;
            self.record("kq_mask_rel_pos", i, &mask_trace)?;
        }
        if deferred.is_some() { return Ok(Vec::new()); }
        self.apply_attention_gate(i, attn, gate)
    }

    fn apply_attention_gate(&mut self, i: usize, mut attn: Vector, gate: &[f32]) -> Result<Vector> {
        self.record("kqv", i, &attn)?;
        for (a, g) in attn.iter_mut().zip(gate) {
            *a *= sigmoid(*g)
        }
        Ok(attn)
    }

    fn mix_ffn_input(
        &mut self,
        i: usize,
        x: Vector,
        normalized_blocks: &mut Vec<Vector>,
        slot: &mut Slot,
        projected: Vector,
    ) -> Result<(Vector, Vector)> {
        let stream = self.post_attention_stream(i, projected, slot, &x)?;
        if i % 6 == 0 { normalized_blocks.push(norm(&x, self.norm_order)); }
        self.mix_ffn_stream(i,normalized_blocks,stream)
    }

    fn post_attention_stream(&mut self, i: usize, projected: Vector, slot: &mut Slot, x: &[f32]) -> Result<Vector> {
        let mut stream = conv(
            projected,
            &self.m.floats(&format!("blk.{i}.attn_post_conv.weight"))?,
            None,
            &mut slot.conv.attention,
        );
        self.record("attn_out", i, &stream)?;
        if i % 6 != 0 {
            for (a, b) in stream.iter_mut().zip(x) {
                *a += b
            }
        }
        Ok(stream)
    }

    fn mix_ffn_stream(&mut self, i:usize, normalized_blocks:&[Vector], stream:Vector) -> Result<(Vector,Vector)> {
        self.record("ffn_inp", i, &stream)?;
        let ffn = mix(
            normalized_blocks,
            &norm(&stream, self.norm_order),
            &self.m.floats(&format!("blk.{i}.ffn_res_query.weight"))?,
            self.mmvq_graph_order,
        )
        .remove(0);
        Ok((stream, ffn))
    }

    fn normalize_ffn_input(&mut self, i:usize, ffn:&[f32]) -> Result<Vector> {
        let ffn = multiply(norm(ffn, self.norm_order), &self.m.floats(&format!("blk.{i}.ffn_norm.weight"))?);
        self.record("moe_input", i, &ffn)?;
        Ok(ffn)
    }

    fn finish_layer(&mut self, i: usize, mut stream: Vector, ffn: Vector, slot: &mut Slot) -> Result<Vector> {
        let residual = conv(
            ffn,
            &self.m.floats(&format!("blk.{i}.ffn_post_conv.weight"))?,
            None,
            &mut slot.conv.ffn,
        );
        self.record("ffn_out", i, &residual)?;
        for (a, b) in stream.iter_mut().zip(residual) {
            *a += b
        }
        self.record("l_out", i, &stream)?;
        Ok(stream)
    }
    fn query_gate(&self, i: usize, input: &[f32]) -> Result<(Vector, Vector)> {
        let [gates, queries] = self.math.project_attention_batch(
            &self.m, [&format!("blk.{i}.attn_gate.weight"), &format!("blk.{i}.attn_q.weight")], &[input],
        )?;
        let [gate] = gates.try_into().map_err(|_| "expected one gate projection")?;
        let [query] = queries.try_into().map_err(|_| "expected one query projection")?;
        Ok((gate,query))
    }

    fn reference_attention_output(&mut self, i: usize, inputs: Vec<Vector>, slot: &mut Slot) -> Result<Vector> {
        #[cfg(feature = "attention-profile")]
        let q_start = std::time::Instant::now();
        let (gate, query) = self.query_gate(i, &inputs[0])?;
        #[cfg(feature = "attention-profile")]
        let kv_start = { self.attention_profile.q_gate += q_start.elapsed(); std::time::Instant::now() };
        let key = match self.replay.get(self.position).filter(|_| i == 0).and_then(|token| token.k.as_ref()) {
            Some(key) => key.clone(),
            None => self.mm(&format!("blk.{i}.attn_k.weight"), &inputs[1])?,
        };
        let value = self.mm(&format!("blk.{i}.attn_v.weight"), &inputs[2])?;
        #[cfg(feature = "attention-profile")]
        { self.attention_profile.kv_matrices += kv_start.elapsed(); }
        let attn = self.gated_attention(i, slot, inputs, gate, query, [key, value], None)?;
        #[cfg(feature = "attention-profile")]
        let o_start = std::time::Instant::now();
        let projected = self.mm(&format!("blk.{i}.attn_output.weight"), &attn)?;
        #[cfg(feature = "attention-profile")]
        { self.attention_profile.o_matrix += o_start.elapsed(); }
        Ok(projected)
    }

    fn device_attention_output(&mut self, i: usize, visit: usize, inputs: &[Vector], slot: &mut Slot,
        chain: Option<(&[Vector],Option<&[f32]>)>, message: Option<&[f32]>) -> Result<AttentionOutput> {
        let w = |name: &str| format!("blk.{i}.attn_{name}.weight");
        let swa = self.m.tensors.contains_key(&w("norm"));
        let incoming=self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).is_some_and(|p|p.incoming(visit,slot.keys.len()+1));
        let (rel,sinks,packed)=if incoming { (Vec::new(),Vec::new(),[0;306]) } else {
            let profile=visit==1 && self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).is_some_and(|p|p.profiles_kv());
            let clock=||profile.then(std::time::Instant::now);
            let ms=|t:Option<std::time::Instant>|t.map_or(0.,|t|t.elapsed().as_secs_f64()*1000.);
            let mut times=[0.;4];
            for (index,name) in [(1,"k"),(2,"v")] {
                let t=clock();
                let raw=self.mm(&w(name),&inputs[index])?;
                times[1]+=ms(t);
                let t=clock();
                self.append_kv(i,slot,inputs,index,name,raw,swa)?;
                times[2]+=ms(t);
            }
            let t=clock();
            let (rel,sinks)=self.relative_and_sink(i,&inputs[0])?;
            times[3]=ms(t);
            let t=clock();
            let packed=self.math.decode_q8_input(&inputs[0])?;
            times[0]=ms(t);
            if profile { eprintln!("KV_CPU {} {:?}",slot.keys.len(),times); }
            (rel,sinks,packed)
        };
        let gpu = self.math.gpu.as_ref().ok_or("missing decode GPU")?;
        let path = gpu.decode_attention.as_ref().ok_or("missing width-one Attention")?;
        let verify = path.verify;
        let scale = self.m.floats(&w("q_clip"))?;
        let matrices = [self.m.rows(&w("gate"),0,3072)?,self.m.rows(&w("q"),0,3072)?,
            self.m.rows(&w("output"),0,2304)?];
        let ffn = if let Some((blocks,residual)) = chain {
            let field = |n: &str| format!("blk.{i}.{n}");
            let scale = |n: &str| {
                let name = field(n);
                self.m.tensors.contains_key(&name).then(|| self.m.floats(&name)).transpose()
            };
            Some(crate::hip::DecodeFfn {
                device:None,
                kv: if incoming { Some(crate::hip::AdjacentKv {
                    dynamic:None,
                    weights:[self.m.rows(&w("k"),0,1024)?,self.m.rows(&w("v"),0,1024)?,
                        self.m.rows(&w("rel"),0,384)?,self.m.rows(&w("sink_proj"),0,24)?],
                    clip:self.m.floats(&w("rel_clip"))?,
                    conv:[self.m.floats(&w("k_conv"))?,self.m.floats(&w("v_conv"))?],
                    seeds:[&slot.conv.k,&slot.conv.v],
                }) } else { None },
                adjacent: if path.finishes_layer() && ((path.d1a() && (i==0 || (path.chain_kv && i<4 && visit==i))) || (!path.d1a() && path.adjacent_inputs && i<4)) {
                    let query = format!("blk.{}.attn_res_query.weight",i+1);
                    let norm = format!("blk.{}.attn_norm.weight",i+1);
                    let supported=!path.d1a() || [("k",8),("v",8),("rel",8),("sink_proj",30)].iter().all(|(name,ty)|
                        self.m.tensors.get(&format!("blk.{}.attn_{name}.weight",i+1)).is_some_and(|t|t.format==*ty));
                    if supported && self.m.tensors.get(&query).is_some_and(|t| t.dims==[2304] && t.format==0)
                        && self.m.tensors.get(&norm).is_some_and(|t| t.dims==[2304] && t.format==0) {
                        Some([self.m.floats(&query)?,self.m.floats(&norm)?])
                    } else { None }
                } else { None },
                tail: if path.finishes_layer() { Some((&slot.conv.ffn,self.m.floats(&field("ffn_post_conv.weight"))?)) } else { None },
                q5: i >= 20,
                control: if let Some(msg)=message {
                    Some((msg,[self.m.rows(&field("loop_ffn_ctrl_down.weight"),0,64)?,
                        self.m.rows(&field("loop_ffn_ctrl_gain.weight"),0,2304)?,
                        self.m.rows(&field("loop_ffn_ctrl_forget.weight"),0,2304)?]))
                } else {None},
                past: &slot.conv.attention, blocks, residual,
                conv: self.m.floats(&w("post_conv"))?, query: self.m.floats(&field("ffn_res_query.weight"))?,
                norm: self.m.floats(&field("ffn_norm.weight"))?,
                weights: [self.m.rows(&field("ffn_gate_inp.weight"),0,128)?,
                    self.m.rows(&field("ffn_gate_up_exps.weight"),0,128*2304)?,
                    self.m.rows(&field("ffn_down_exps.weight"),0,128*2304)?],
                bias: self.m.floats(&field("exp_probs_b.bias"))?,
                scales: [scale("ffn_gate_up_exps.scale")?,scale("ffn_down_exps.scale")?],
            })
        } else { None };
        let finish = chain.is_some() && path.finishes_layer();
        let adjacent = ffn.as_ref().is_some_and(|f| f.adjacent.is_some());
        let resident=incoming && path.chain_kv;
        let deferred=adjacent && path.d1a() && !verify;
        let projected = path.project(gpu, visit, self.context, self.attention_window(i)?, &slot.keys, &slot.values, slot.device_prefix.as_ref(),
            &packed, &rel, &sinks, matrices, &scale, &self.m.floats(&w("rel_bias"))?,ffn.as_ref(), &mut slot.layer_history);
        drop(ffn);
        let mut projected = match projected {
            Ok(row) => Some(row),
            Err(error) if !incoming && !verify && error.downcast_ref::<std::io::Error>()
                .is_some_and(|e|e.kind()==std::io::ErrorKind::OutOfMemory) => {
                slot.materialize_prefix(gpu)?;
                // K and V have already been appended. Recompute only Q through O.
                slot.layer_history.restore(gpu,&mut slot.conv.attention,&mut slot.conv.ffn)?;
                self.math.gpu.as_mut().unwrap().decode_attention = None;
                self.width_one_attention = false;
                None
            }
            Err(error) => return Err(error),
        };
        if resident && verify {
            for (index,name) in [(1,"k"),(2,"v")] {
                let raw=self.mm(&w(name),&inputs[index])?;
                self.append_kv(i,slot,inputs,index,name,raw,swa)?;
            }
        } else if resident {
            slot.keys.push(Vec::new()); slot.values.push(Vec::new());
        } else if incoming {
            let row=projected.as_mut().ok_or("missing adjacent output")?;
            let mut raw=row.split_off(row.len()-2048);
            let v=raw.split_off(1024);
            self.append_convolved_kv(i,slot,1,"k",raw,None)?;
            self.append_convolved_kv(i,slot,2,"v",v,None)?;
        }
        if verify || projected.is_none() {
            let (gate,query) = self.query_gate(i,&inputs[0])?;
            let mut q = multiply(query,&self.m.floats(&w("q_clip"))?);
            clip(&mut q,128,22.627417);
            let attn = self.finish_gated_attention(i,slot,slot.keys.len(),inputs,&gate,&q,None,None,None)?;
            let expected = self.mm(&w("output"),&attn)?;
            let Some(actual) = &projected else { return Ok(AttentionOutput::Projection(expected)); };
            if let Some(index) = actual.iter().zip(&expected).position(|(a,b)| a.to_bits()!=b.to_bits()) {
                return Err(format!("decode O differs at position {} visit {visit} layer {i} channel {index}: {:?} vs {:?}",
                    self.position,actual[index],expected[index]).into());
            }
        }
        self.decode_attention_calls += 1;
        let mut output = projected.take().unwrap();
        if deferred { return Ok(AttentionOutput::Layer(Vec::new())); }
        if adjacent {
            let next = output.split_off(output.len()-2304);
            self.next_attention_input = Some((i+1,next));
        }
        if finish && !verify { return Ok(AttentionOutput::Layer(output)); }
        if chain.is_none() { return Ok(AttentionOutput::Projection(output)); }
        let verified_layer = finish.then(||output.split_off(4608));
        let experts = output.split_off(2304);
        Ok(AttentionOutput::Joined { o:output, experts, verified_layer })
    }

    fn layer(&mut self, i: usize, graph_slot: usize, x: Vector, blocks: &mut Vec<Vector>, messages: Option<Vec<Vector>>, slot: &mut Slot) -> Result<Vector> {
        let start = self.stage_clock();
        #[cfg(feature = "attention-profile")]
        let mark = std::time::Instant::now();
        let prior_control = self.decode_host_ms.map(|t| t[3]);
        let device_only=x.is_empty() && self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref())
            .is_some_and(|p|p.incoming(graph_slot,slot.keys.len()+1));
        let inputs = if device_only { Vec::new() } else if let Some((next,row)) = self.next_attention_input.take() {
            if next != i || messages.is_some() { return Err("unexpected adjacent Attention visit".into()); }
            if self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).is_some_and(|p|p.verify) {
                let expected = self.attention_inputs(i,&x,blocks,None)?;
                if expected.iter().any(|v| v.iter().zip(&row).any(|(a,b)|a.to_bits()!=b.to_bits())) {
                    return Err(format!("adjacent Attention input differs at position {} layer {i}",self.position).into());
                }
            }
            vec![row.clone(),row.clone(),row]
        } else {
            self.attention_inputs(i, &x, blocks, messages.as_deref())?
        };
        #[cfg(feature = "attention-profile")]
        { self.attention_profile.inputs += mark.elapsed(); }
        let prefix = format!("blk.{i}");
        let chain = self.width_one_attention && self.width_one_moe && !self.norm_order
            && (i < 20 || self.math.gpu.as_ref().is_some_and(|g| g.has_decode_q5()
                && g.decode_attention.as_ref().is_some_and(|p| p.joins_q5()))
                && self.m.info(&format!("{prefix}.ffn_gate_up_exps.weight"))?.format == 13
                && self.m.info(&format!("{prefix}.ffn_down_exps.weight"))?.format == 8)
            && (messages.is_none() || self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).is_some_and(|p|p.joins_loop()))
            && self.math.supports_prefill_gate_batch() && self.math.supports_prefill_down_batch(&format!("{prefix}.ffn_down_exps.weight"))
            && self.math.gpu.as_ref().is_some_and(|g|!g.verify_decode_experts);
        // Capture the input for residual mixing only after preparing this layer's Attention inputs.
        if i%6==0 { blocks.push(norm(&x,self.norm_order)); }
        if !chain && slot.layer_history.active() {
            slot.materialize_prefix(self.math.gpu.as_ref().unwrap())?;
            slot.layer_history.restore(self.math.gpu.as_ref().unwrap(),&mut slot.conv.attention,&mut slot.conv.ffn)?;
        }
        let output = if self.width_one_attention {
            let attempt=self.device_attention_output(i,graph_slot,&inputs,slot,chain.then_some((blocks,(i%6!=0).then_some(x.as_slice()))),
                messages.as_ref().map(|m|m[3].as_slice()));
            match attempt {
                Err(e) if device_only && e.downcast_ref::<std::io::Error>().is_some_and(|e|e.kind()==std::io::ErrorKind::OutOfMemory) => {
                    let gpu=self.math.gpu.as_ref().unwrap();
                    slot.materialize_prefix(gpu)?;
                    let recovered=gpu.decode_attention.as_ref().unwrap().recover_input(gpu)?;
                    slot.layer_history.restore(gpu,&mut slot.conv.attention,&mut slot.conv.ffn)?;
                    self.math.gpu.as_mut().unwrap().decode_attention=None;
                    self.width_one_attention=false;
                    return self.layer(i,graph_slot,recovered,blocks,messages,slot);
                }
                other => other?,
            }
        } else {
            if let Some(gpu)=&self.math.gpu {slot.materialize_prefix(gpu)?;}
            AttentionOutput::Projection(self.reference_attention_output(i,inputs,slot)?)
        };
        self.end_stage(0,start);
        if let (Some(times),Some(prior)) = (&mut self.decode_host_ms,prior_control) {
            times[0] -= times[3] - prior;
            if !matches!(output, AttentionOutput::Projection(_)) {
                let joined = self.math.gpu.as_ref().unwrap().decode_attention.as_ref().unwrap().joined_host_ms.get();
                times[0] -= joined;
                times[1] += joined;
            }
        }
        if !matches!(output, AttentionOutput::Projection(_)) {
            self.decode_path_calls[usize::from(i >= 20)] += 1;
            self.decode_joined_calls += 1;
        }
        let (projected,experts) = match output {
            AttentionOutput::Layer(layer) => return Ok(layer),
            AttentionOutput::Joined { o,experts,verified_layer } => (o,Some((experts,verified_layer))),
            AttentionOutput::Projection(o) => (o,None),
        };
        let tail_start = self.stage_clock();
        let stream = self.post_attention_stream(i,projected,slot,&x)?;
        if let Some((experts,verified_layer)) = experts {
            let verify = self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).is_some_and(|a|a.verify);
            if verify {
                let (_,mut ffn) = self.mix_ffn_stream(i,blocks,stream.clone())?;
                if let Some(msg)=&messages { ffn=self.control(&format!("{prefix}.loop_ffn_ctrl"),ffn,&msg[3])?; }
                let input = self.normalize_ffn_input(i,&ffn)?;
                let route = self.route(i,graph_slot,&prefix,&input)?;
                let expected = self.moe(i,&prefix,&input,route,None,None)?;
                if let Some(j) = experts.iter().zip(&expected).position(|(a,b)| a.to_bits()!=b.to_bits()) {
                    return Err(format!("joined Attention/MoE differs at position {} visit {graph_slot} channel {j}",self.position).into());
                }
            }
            let result = self.finish_layer(i,stream,experts,slot)?;
            if let Some(layer) = verified_layer {
                if let Some(j) = layer.iter().zip(&result).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                    return Err(format!("decode layer differs at position {} visit {graph_slot} channel {j}",self.position).into());
                }
            }
            self.end_stage(4,tail_start);
            return Ok(result);
        }
        let (stream, mut ffn) = self.mix_ffn_stream(i,blocks,stream)?;
        self.end_stage(4, tail_start);
        if let Some(msg) = messages {
            let start = self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref())
                .and_then(|p|p.sample.get()).map(|_|std::time::Instant::now());
            ffn = self.control(&format!("{prefix}.loop_ffn_ctrl"), ffn, &msg[3])?;
            if let Some(start) = start {
                let p = self.math.gpu.as_ref().unwrap().decode_attention.as_ref().unwrap();
                if let Some(mut s) = p.sample.get() { s.cpu_control_ms += start.elapsed().as_secs_f64()*1000.; p.sample.set(Some(s)); }
            }
        }
        let ffn = self.normalize_ffn_input(i, &ffn)?;
        let start = self.stage_clock();
        let out = if let Some(out) = self.decode_expert_output(i, graph_slot, &prefix, &ffn)? {
            out
        } else {
            let routing = self.route(i, graph_slot, &prefix, &ffn)?;
            self.moe(i, &prefix, &ffn, routing, None, None)?
        };
        self.end_stage(1, start);
        let start = self.stage_clock();
        let output = self.finish_layer(i, stream, out, slot)?;
        self.end_stage(4, start);
        Ok(output)
    }

    fn decode_expert_output(&mut self, i: usize, graph_slot: usize, prefix: &str, input: &[f32]) -> Result<Option<Vector>> {
        if !self.width_one_moe || self.mmvq_graph_order || self.trace.is_some() || !self.replay.is_empty() {
            return Ok(None);
        }
        let gpu = self.math.gpu.as_ref().ok_or("missing decode GPU")?;
        let verify = gpu.verify_decode_experts;
        let gate = format!("{prefix}.ffn_gate_up_exps");
        let down = format!("{prefix}.ffn_down_exps");
        let gn = format!("{gate}.weight");
        let dn = format!("{down}.weight");
        let router = format!("{prefix}.ffn_gate_inp.weight");
        let is_q5 = (20..=23).contains(&i);
        let formats = if is_q5 { (13, 8) } else { (40, 40) };
        let g = self.m.info(&gn)?;
        let d = self.m.info(&dn)?;
        let r = self.m.info(&router)?;
        if (g.format, d.format) != formats || g.dims != [2304,2304,128] || d.dims != [1152,2304,128]
            || r.format != 0 || r.dims != [2304,128] || !self.math.supports_prefill_down_batch(&dn)
            || !self.math.supports_prefill_gate_batch() || (is_q5 && !gpu.has_decode_q5()) {
            return Ok(None);
        }
        let reference = if verify { Some(self.route(i, graph_slot, prefix, input)?) } else { None };
        let expected = reference.as_ref().map(|r| r.ids.iter().map(|&id|(id,r.scores[id]/r.sum*8.)).collect::<Vec<_>>());
        let table = |n: &str| {
            let key = format!("{n}.scale");
            self.m.tensors.contains_key(&key).then(|| self.m.floats(&key)).transpose()
        };
        let gs = table(&gate)?;
        let ds = table(&down)?;
        let tables = [gs.as_deref(), ds.as_deref()];
        let bias = self.m.floats(&format!("{prefix}.exp_probs_b.bias"))?;
        let weights = [self.m.rows(&router,0,128)?, self.m.rows(&gn,0,128*2304)?, self.m.rows(&dn,0,128*2304)?];
        let gpu = self.math.gpu.as_ref().unwrap();
        let projected = if is_q5 {
            gpu.decode_q5_experts(weights,input,&self.math.decode_q8k_input(input)?,&bias,tables,expected.as_deref())
        } else {
            let half = verify.then(|| self.math.fp16_inputs(&[input]));
            gpu.routed_experts(weights,&bias,tables,input,half.as_deref(),expected.as_deref(),None,false,None,None)
        };
        let output = match projected {
            Ok(output) => output,
            Err(e) if !verify && e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::OutOfMemory) => {
                self.width_one_moe = false;
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        if let Some(route) = reference {
            let cpu = self.moe(i,prefix,input,route,None,None)?;
            if let Some(j) = cpu.iter().zip(&output).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                return Err(format!("decode MoE mismatch layer {i} at {j}: reference {:08x}, GPU {:08x}",cpu[j].to_bits(),output[j].to_bits()).into());
            }
        }
        self.decode_path_calls[usize::from(is_q5)] += 1;
        Ok(Some(output))
    }

    fn embedding(&self, id: usize) -> Result<Vector> {
        if self.m.info("token_embd.weight")?.format != 8 {
            return Err("expected Q8_0 embedding".into());
        }
        let raw = self.m.rows("token_embd.weight", id, 1)?;
        let mut x = Vector::new();
        for block in raw.chunks_exact(34) {
            let d = unsafe { (self.math.float)(u16::from_le_bytes([block[0], block[1]])) };
            x.extend(block[2..].iter().map(|v| (*v as i8 as f32) * d))
        }
        x = multiply(
            norm(&x, self.norm_order),
            &self.m.floats("token_embd_norm.weight")?,
        );
        Ok(x)
    }

    fn token_hidden(&mut self, id: usize, slots: &mut [Slot]) -> Result<(Vector, Vec<Vector>)> {
        self.next_attention_input = None;
        self.position = slots[0].keys.len();
        let mut x = self.embedding(id)?;
        let mut normalized_blocks = vec![];
        let mut slots = slots.iter_mut();
        for i in 0..6 {
            x = self.layer(i, i, x, &mut normalized_blocks, None, slots.next().unwrap())?
        }
        let prelude = x.clone();
        let initial = normalized_blocks.clone();
        for pass in 0..3 {
            let bank = if pass > 0 {
                let bank = (
                    normalized_blocks[initial.len() + 1..].to_vec(),
                    norm(&x, self.norm_order),
                );
                x = prelude.clone();
                normalized_blocks = initial.clone();
                Some(bank)
            } else {
                None
            };
            for i in 6..18 {
                let messages = if let Some((b, out)) = &bank {
                    Some(mix(
                        b,
                        out,
                        &self.m.floats(&format!("blk.{i}.loop_msg_query.weight"))?,
                        self.mmvq_graph_order,
                    ))
                } else {
                    None
                };
                let graph_slot = if pass == 0 {
                    i
                } else {
                    24 + (pass - 1) * 12 + i - 6
                };
                x = self.layer(
                    i,
                    graph_slot,
                    x,
                    &mut normalized_blocks,
                    messages,
                    slots.next().unwrap(),
                )?;
            }
        }
        for i in 18..24 {
            x = self.layer(i, i, x, &mut normalized_blocks, None, slots.next().unwrap())?
        }
        Ok((x, normalized_blocks))
    }

    fn token(&mut self, id: usize, slots: &mut [Slot], need_logits: bool) -> Result<Vector> {
        let (x, normalized_blocks) = self.token_hidden(id, slots)?;
        if !need_logits {
            return Ok(Vec::new());
        }
        let start = self.stage_clock();
        let logits = self.output_logits(&x, &normalized_blocks)?;
        self.end_stage(2, start);
        Ok(logits)
    }

    fn vocab_input(&self, x: &[f32], normalized_blocks: &[Vector]) -> Result<Vector> {
        let out = mix(
            normalized_blocks,
            &norm(&x, self.norm_order),
            &self.m.floats("output_res_query.weight")?,
            self.mmvq_graph_order,
        )
        .remove(0);
        let out = multiply(
            norm(&out, self.norm_order),
            &self.m.floats("output_norm.weight")?,
        );
        Ok(out)
    }

    fn output_logits(&self, x: &[f32], normalized_blocks: &[Vector]) -> Result<Vector> {
        let out = self.vocab_input(x, normalized_blocks)?;
        let mut logits = self.mm("output.weight", &out)?;
        softcap_logits(&mut logits);
        Ok(logits)
    }
}
impl Engine {
    fn load(bin: &Path, model_path: &Path, use_hip: bool) -> Result<Self> {
        let timing = std::env::var_os("INKLING_STARTUP_TIMING").is_some();
        let t0 = std::time::Instant::now();
        let model = Model::open(model_path)?;
        let t_gguf = t0.elapsed();
        crate::startup::add("gguf_open_ms",t_gguf);
        for (k, n) in [
            ("block_count", 24),
            ("embedding_length", 2304),
            ("loop.count", 3),
            ("loop.start", 6),
            ("loop.end", 18),
            ("vocab_size_unpadded", VOCAB_SIZE as u64),
            ("expert_used_count", 8),
            ("expert_count", 128),
            ("shortconv.l_cache", 4),
            ("attn_res.block_size", 6),
            ("attention.relative_length", 16),
            ("attention.sliding_window", 1024),
            ("attention.relative_extent", 1024),
            ("attention.key_length", 128),
            ("rope.dimension_count", 0),
        ] {
            if model
                .meta
                .get(&format!("inkling2_loop.{k}"))
                .and_then(|v| v.as_u64())
                != Some(n)
            {
                return Err(format!("unsupported {k}").into());
            }
        }
        let mut counts = std::collections::BTreeMap::new();
        for tensor in model.tensors.values() {
            let name = crate::gguf::quant_name(tensor.format);
            *counts.entry(name).or_insert(0) += 1;
        }
        eprintln!("GGUF: {} tensors {counts:?}", model.tensors.len());
        let norm_order = use_hip
            && match std::env::var_os("INKLING_HIP_RMS_ORDER").as_deref() {
                None => false,
                Some(value) if value == "host" => false,
                Some(value) if value == "wave" => true,
                _ => return Err("INKLING_HIP_RMS_ORDER must be host or wave".into()),
            };
        let mmvq_graph_order = use_hip
            && match std::env::var_os("INKLING_HIP_GRAPH_ORDER").as_deref() {
                None => false,
                Some(value) if value == "host" => false,
                Some(value) if value == "mmvq" => true,
                _ => return Err("INKLING_HIP_GRAPH_ORDER must be host or mmvq".into()),
            };
        let t_math0 = std::time::Instant::now();
        let mut math = Math::load(bin, use_hip, mmvq_graph_order)?;
        let t_math = t_math0.elapsed();
        crate::startup::add("hip_init_ms",t_math);
        let t_preload0 = std::time::Instant::now();
        if let Some(gpu) = &mut math.gpu {
            match std::env::var_os("INKLING_RESIDENT_WEIGHTS").as_deref() {
                Some(v) if v == "1" => {
                    let (path, offset, region) = model.tensor_region_source()?;
                    gpu.preload(model.cache_id, path, offset, region)?;
                }
                None => (),
                Some(v) if v == "0" => (),
                _ => return Err("INKLING_RESIDENT_WEIGHTS must be 0 or 1".into()),
            }
            if let Some(path) = &gpu.decode_attention {
                let resident=path.resident_mode().is_some();
                let supported = (0..24).all(|layer| {
                    let matches = |name: &str, format: u32, dims: &[usize]| {
                        model.tensors.get(&format!("blk.{layer}.{name}.weight"))
                            .is_some_and(|t|t.format==format && t.dims==dims)
                    };
                    let nvfp4 = matches("ffn_gate_up_exps",40,&[2304,2304,128])
                        && matches("ffn_down_exps",40,&[1152,2304,128]);
                    let ffn_supported = if resident {
                        let q5_q8 = matches("ffn_gate_up_exps",13,&[2304,2304,128])
                            && matches("ffn_down_exps",8,&[1152,2304,128]);
                        (nvfp4 || q5_q8) && matches("ffn_gate_inp",0,&[2304,128])
                    } else { layer>=20 || (nvfp4 && matches("ffn_gate_inp",0,&[2304,128])) };
                    ffn_supported && matches("attn_gate",8,&[2304,3072]) && matches("attn_q",8,&[2304,3072])
                        && matches("attn_output",8,&[3072,2304])
                        && ["attn_k","attn_v"].iter().all(|name|model.tensors
                            .get(&format!("blk.{layer}.{name}.weight"))
                            .is_some_and(|t|t.dims==[2304,1024] && (!resident || t.format==8)))
                });
                if !supported { gpu.decode_attention = None; }
            }
        }
        crate::startup::add("weight_transfer_ms",t_preload0.elapsed());
        if timing {
            eprintln!("STARTUP_ENGINE gguf_ms={:.2} math_ms={:.2} preload_ms={:.2} total_ms={:.2}",
                t_gguf.as_secs_f64() * 1000.0, t_math.as_secs_f64() * 1000.0,
                t_preload0.elapsed().as_secs_f64() * 1000.0, t0.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(Self {
            draft:None,draft_epoch:0,
            vision: None,
            runtime_bin: bin.to_path_buf(),
            image_embeds: None,
            decode_logits_dump: None,
            #[cfg(feature = "attention-profile")]
            attention_profile: AttentionProfile::default(),
            decode_host_ms: None,
            width_one_attention: false,
            next_attention_input: None,
            decode_attention_calls: 0,
            decode_joined_calls: 0,
            width_one_moe: false,
            decode_path_calls: [0; 3],
            batch_down: match std::env::var_os("INKLING_PREFILL_DOWN_BATCH").as_deref() {
                None => true,
                Some(v) if v == "0" => false,
                Some(v) if v == "1" => true,
                _ => return Err("INKLING_PREFILL_DOWN_BATCH must be 0 or 1".into()),
            },
            batch_prefill: match std::env::var_os("INKLING_PREFILL_GATE_BATCH").as_deref() {
                None => true,
                Some(v) if v == "1" => true,
                Some(v) if v == "0" => false,
                _ => return Err("INKLING_PREFILL_GATE_BATCH must be 0 or 1".into()),
            },
            context: configured_context()?,
            attention_boundary_trace: std::env::var_os("INKLING_ATTENTION_BOUNDARY_TRACE").is_some(),
            m: model,
            math,
            trace: None,
            position: 0,
            replay: Vec::new(),
            norm_order,
            mmvq_graph_order,
        })
    }

    pub(super) fn preload_draft(&mut self) -> Result<()> {
        if self.draft.is_some()
            || std::env::var("INKLING_SPEC_DFLASH2").as_deref() != Ok("1")
        {
            return Ok(());
        }
        let Some(path) = std::env::var_os("INKLING_SPEC_DRAFT_GGUF") else {
            return Ok(());
        };
        let Some(gpu) = self.math.gpu.as_ref().filter(|g| g.decode_attention.is_some()) else {
            return Ok(());
        };
        let t0 = std::time::Instant::now();
        let spec = dflash::DraftModel::open(Path::new(&path), &self.m, 48)?;
        let t_open = t0.elapsed();
        let draft = Box::new(crate::hip::dflash::Draft::new(gpu, spec, &self.m)?);
        if std::env::var_os("INKLING_STARTUP_TIMING").is_some() {
            eprintln!("STARTUP_DRAFT_PRELOAD open_ms={:.2} hip_ms={:.2} total_ms={:.2}",
                t_open.as_secs_f64() * 1000.0,
                (t0.elapsed() - t_open).as_secs_f64() * 1000.0,
                t0.elapsed().as_secs_f64() * 1000.0);
        }
        self.draft = Some(draft);
        Ok(())
    }

    fn prefill(
        &mut self,
        prompt: &[usize],
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<(Vec<Slot>, Vector)>> {
        self.position = 0;
        let mut slots = (0..48).map(|_| Slot::default()).collect::<Vec<_>>();
        Ok(self
            .extend_prefill(prompt, &mut slots, cancelled)?
            .map(|logits| (slots, logits)))
    }

    fn extend_prefill(
        &mut self,
        prompt: &[usize],
        slots: &mut [Slot],
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<Vector>> {
        let small=std::env::var("INKLING_PREFILL_SMALL_BATCH").as_deref()==Ok("1") &&
            std::env::var("INKLING_D3A_FULL").as_deref()==Ok("1") && self.trace.is_none() && self.replay.is_empty() &&
            self.math.gpu.as_ref().is_some_and(|g|g.has_segmented_attention(8) && g.has_prefill_vocab() &&
                g.decode_attention.as_ref().and_then(|d|d.resident_mode())==Some(true));
        if small && prompt.len()>=2 && slots[0].batch_history.is_none() && slots.iter().all(|s|s.device_prefix.is_some()) {
            Self::ensure_batch_history(self.math.gpu.as_ref().unwrap(),slots,self.context)?;
        }
        if small && slots[0].batch_history.is_some() && prompt.len()>=2 {
            let mut rest=prompt;
            while !rest.is_empty() {
                if cancelled() {return Ok(None);}
                // Leave two rows for the final tile when a 16+1 split is possible.
                let count=if rest.len()==17 {15} else {rest.len().min(16)};
                let (chunk,after)=rest.split_at(count);
                let mode=if after.is_empty() {crate::hip::LogitsMode::LastLogits} else {crate::hip::LogitsMode::LastArgmax};
                let output=self.forward_tokens(chunk,slots,mode)?;
                if let crate::hip::TokenOutputs::Logits(row)=output {return Ok(Some(row));}
                rest=after;
            }
            return Err("missing final extension logits".into());
        }
        if small && slots[0].keys.is_empty() && prompt.len()>=2 && self.batch_prefill &&
            self.math.supports_prefill_gate_batch() {
            self.math.gpu.as_ref().unwrap().decode_attention.as_ref().unwrap().begin_generation(false);
            return match self.run_prefill_chunks(prompt,slots,cancelled,None,true,None)? {
                Some(crate::hip::TokenOutputs::Logits(row))=>Ok(Some(row)),None=>Ok(None),
                _=>Err("missing initial prompt logits".into()),
            };
        }
        if let Some(gpu) = &self.math.gpu {
            for slot in slots.iter_mut() { slot.materialize_prefix(gpu)?; }
        }
        // A cancelled or single-token generation may not have consumed its GPU prefix.
        slots[0].retained_decode_prefix = false;
        if let Some(path) = self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()) {
            path.begin_generation(false);
        }
        if self.batch_prefill && self.trace.is_none() && self.replay.is_empty()
            && self.math.supports_prefill_gate_batch() && prompt.len() >= 2 {
            return self.prefill_chunks(prompt, slots, cancelled);
        }
        let mut logits = Vec::new();
        for (i, &id) in prompt.iter().enumerate() {
            if cancelled() {
                return Ok(None);
            }
            logits = self.token(id, slots, i + 1 == prompt.len())?;
        }
        Ok(Some(logits))
    }

    fn generate(
        &mut self,
        prompt: &[usize],
        max_new_tokens: usize,
        end_tokens: &[usize],
        cancelled: impl Fn() -> bool,
        on_token: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<&'static str>> {
        let Some((mut slots, logits)) = self.prefill(prompt, &cancelled)? else {
            return Ok(None);
        };
        self.decode(
            &mut slots,
            &logits,
            max_new_tokens,
            end_tokens,
            &mut Sampler::new(0., 1., Some(0)),
            cancelled,
            on_token,
        )
    }

    fn load_vision(&mut self, path: &Path) -> Result<()> {
        let v = crate::vision::inkling2v::Inkling2Vision::load(path, 2304)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        self.vision = Some(v);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_chat_multimodal(
        &mut self,
        cache: &mut PromptCachePool,
        prompt: Vec<usize>,
        mm_key: u64,
        image_embeds: std::collections::HashMap<usize, Vec<f32>>,
        max_new_tokens: usize,
        end_tokens: &[usize],
        sampler: &mut Sampler,
        timings: &mut server::GenerationTimings,
        cancelled: impl Fn() -> bool,
        on_token: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<&'static str>> {
        if std::env::var("INKLING_SPEC_DFLASH2").as_deref() == Ok("1")
            && sampler.greedy()
            && prompt.len() >= 2
            && prompt.len() < self.context
            && self.trace.is_none()
            && self.decode_logits_dump.is_none()
        {
            self.image_embeds = Some(image_embeds);
            let res = self.speculative_chat_mm(
                cache,
                prompt,
                mm_key,
                max_new_tokens,
                end_tokens,
                sampler,
                timings,
                cancelled,
                on_token,
            );
            self.image_embeds = None;
            return res;
        }
        let prompt_start = std::time::Instant::now();
        let (mut next, reused, hits) = cache.checkout_mm(
            &prompt,
            mm_key,
            self.math.gpu.as_ref(),
            self.draft.as_deref_mut(),
            self.draft_epoch,
            self.context,
            false,
        )?;
        let reused = if image_embeds.keys().any(|&p| p >= reused) {
            next = cache::PromptCache {
                mm_key,
                slots: (0..48).map(|_| Slot::default()).collect(),
                ..Default::default()
            };
            0
        } else {
            reused
        };
        self.position = reused;
        if reused < prompt.len() {
            self.image_embeds = Some(image_embeds);
            let prefill_res = self.extend_prefill(&prompt[reused..], &mut next.slots, &cancelled);
            self.image_embeds = None;
            let Some(logits) = prefill_res? else {
                return Ok(None);
            };
            next.logits = logits;
        }
        next.tokens = prompt;
        next.mm_key = mm_key;
        let mut batch_prefix = Vec::new();
        if max_new_tokens > 1 && next.slots[0].batch_history.is_some() {
            for slot in &mut next.slots {
                let mut history = slot.batch_history.take().ok_or("incomplete batch prompt cache")?;
                let (layer, prefix) = crate::hip::LayerHistory::from_batch(
                    self.math.gpu.as_ref().unwrap(),
                    &mut history,
                    next.tokens.len(),
                )?;
                slot.device_prefix = Some(prefix);
                slot.layer_history = layer;
                batch_prefix.push(history);
            }
        }
        let histories: Vec<_> = next.slots.iter().map(|slot| slot.conv.clone()).collect();
        timings.cache_n = reused;
        timings.prompt = prompt_start.elapsed();
        let decode_start = std::time::Instant::now();
        let finish = self.decode(
            &mut next.slots,
            &next.logits,
            max_new_tokens,
            end_tokens,
            sampler,
            cancelled,
            on_token,
        )?;
        timings.predicted = decode_start.elapsed();
        for (slot, conv) in next.slots.iter_mut().zip(histories) {
            slot.keys.truncate(next.tokens.len());
            slot.values.truncate(next.tokens.len());
            slot.conv = conv;
            slot.layer_history = Default::default();
        }
        for (slot, mut history) in next.slots.iter_mut().zip(batch_prefix) {
            history.recover_prefix(slot.device_prefix.take().ok_or("lost batch prompt prefix")?);
            slot.batch_history = Some(history);
        }
        cache.checkin(next, hits);
        Ok(finish)
    }

    fn generate_chat(
        &mut self,
        cache: &mut PromptCachePool,
        prompt: Vec<usize>,
        max_new_tokens: usize,
        end_tokens: &[usize],
        sampler: &mut Sampler,
        timings: &mut server::GenerationTimings,
        cancelled: impl Fn() -> bool,
        on_token: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<&'static str>> {
        let phase_start = std::env::var_os("INKLING_PREFILL_TIMING").map(|_| std::time::Instant::now());
        if std::env::var("INKLING_SPEC_DFLASH2").as_deref()==Ok("1") && sampler.greedy() && prompt.len()>=2 &&
            prompt.len()<self.context && self.trace.is_none() && self.decode_logits_dump.is_none() {
            return self.speculative_chat(cache,prompt,max_new_tokens,end_tokens,sampler,timings,cancelled,on_token);
        }
        #[cfg(feature = "attention-profile")]
        { self.attention_profile = AttentionProfile::default(); }
        let prompt_start = std::time::Instant::now();
        if std::env::var_os("INKLING_DECODE_TIMING").is_some() {
            eprintln!("DECODE_PROMPT {:?}", prompt);
        }
        let (mut next, reused, hits) = cache.checkout(
            &prompt,
            self.math.gpu.as_ref(),
            self.draft.as_deref_mut(),
            self.draft_epoch,
            self.context,
            false,
        )?;
        next.draft_epoch = None;
        if reused < prompt.len() {
            let before=self.math.gpu.as_ref().map(|g|(g.copy_calls.get(),g.transfer_bytes.get()));
            let Some(logits) =
                self.extend_prefill(&prompt[reused..], &mut next.slots, &cancelled)?
            else {
                return Ok(None);
            };
            if phase_start.is_some() && let (Some(g),Some((calls,bytes)))=(&self.math.gpu,before) {
                    let c=g.copy_calls.get();
                    let b=g.transfer_bytes.get();
                    eprintln!("EXTENSION_TRANSFERS {}",serde_json::json!({"h2d":c[0]-calls[0],"d2h":c[1]-calls[1],
                        "h2d_bytes":b[0]-bytes[0],"d2h_bytes":b[1]-bytes[1]}));
            }
            next.logits = logits;
        }
        #[cfg(feature = "attention-profile")]
        {
            let p = &self.attention_profile;
            eprintln!("ATTENTION_SCORE grouped_qk_s={} score_loop_s={} other_s={}",
                p.grouped_qk.as_secs_f64(), p.score_loop.as_secs_f64(),
                (p.score - p.grouped_qk - p.score_loop).as_secs_f64());
            eprintln!("ATTENTION_PREFILL score_s={} softmax_s={} value_s={} heads={}",
                p.score.as_secs_f64(), p.softmax.as_secs_f64(), p.value.as_secs_f64(), p.heads);
        }
        if let Some(start) = phase_start {
            eprintln!("PREFILL seconds={} reused={} count={}", start.elapsed().as_secs_f64(), reused, prompt.len());
        }
        next.tokens = prompt;
        if reused != 0 {
            eprintln!(
                "Inkling prefill reused={reused} prompt_tokens={}",
                next.tokens.len()
            );
        }

        // Generation appends KV rows and rotates each short convolution history.
        // Keep only the prompt state and save the short histories before decoding.
        let mut batch_prefix=Vec::new();
        if max_new_tokens>1 && next.slots[0].batch_history.is_some() {
            for slot in &mut next.slots {
                let mut history=slot.batch_history.take().ok_or("incomplete batch prompt cache")?;
                let (layer,prefix)=crate::hip::LayerHistory::from_batch(self.math.gpu.as_ref().unwrap(),&mut history,next.tokens.len())?;
                slot.device_prefix=Some(prefix);
                slot.layer_history=layer;
                batch_prefix.push(history);
            }
        }
        let histories: Vec<_> = next.slots.iter().map(|slot| slot.conv.clone()).collect();
        let fused_before = self.math.gpu.as_ref().map_or(0, |gpu| gpu.attention_q_gate_calls.get());
        timings.cache_n = reused;
        timings.prompt = prompt_start.elapsed();
        let decode_start = std::time::Instant::now();
        let finish = self.decode(
            &mut next.slots,
            &next.logits,
            max_new_tokens,
            end_tokens,
            sampler,
            cancelled,
            on_token,
        )?;
        timings.predicted = decode_start.elapsed();
        if phase_start.is_some() {
            let fused_after = self.math.gpu.as_ref().map_or(0, |gpu| gpu.attention_q_gate_calls.get());
            eprintln!("DECODE fused_q_gate_calls={}", fused_after - fused_before);
        }
        for (slot, conv) in next.slots.iter_mut().zip(histories) {
            slot.keys.truncate(next.tokens.len());
            slot.values.truncate(next.tokens.len());
            slot.conv = conv;
            slot.layer_history = Default::default();
        }
        for (slot,mut history) in next.slots.iter_mut().zip(batch_prefix) {
            history.recover_prefix(slot.device_prefix.take().ok_or("lost batch prompt prefix")?);
            slot.batch_history=Some(history);
        }
        cache.checkin(next, hits);
        Ok(finish)
    }

    fn decode(
        &mut self,
        slots: &mut [Slot],
        initial_logits: &[f32],
        max_new_tokens: usize,
        end_tokens: &[usize],
        sampler: &mut Sampler,
        cancelled: impl Fn() -> bool,
        mut on_token: impl FnMut(usize) -> Result<bool>,
    ) -> Result<Option<&'static str>> {
        let mut next_logits;
        let mut logits = initial_logits;
        let gpu_greedy = sampler.greedy() && self.trace.is_none() && self.replay.is_empty() && self.decode_logits_dump.is_none()
            && self.math.gpu.as_ref().is_some_and(|g| g.has_decode_vocab());
        let mut gpu_id = None;
        let attention = self.math.gpu.as_ref().and_then(|g| g.decode_attention.as_ref())
            .filter(|_| self.trace.is_none() && self.replay.is_empty() && !self.mmvq_graph_order);
        let retained = std::mem::take(&mut slots[0].retained_decode_prefix);
        if let Some(path) = attention { path.begin_generation(retained && max_new_tokens > 1); }
        let use_device_attention = attention.is_some();
        let timing = std::env::var_os("INKLING_DECODE_TIMING").is_some();
        let detailed = timing && std::env::var_os("INKLING_DECODE_DETAIL").is_some();
        let snapshot = |engine: &Engine| engine.math.gpu.as_ref().map_or([0; 7], |gpu| {
            let [h, d] = gpu.copy_calls.get();
            let [hb, db] = gpu.transfer_bytes.get();
            let [w, wb] = gpu.weight_copies.get();
            [h, d, hb, db, gpu.explicit_waits.get(), w, wb]
        });
        let trace_launches = crate::hip::decode_launch_profile_enabled()?;
        if trace_launches && (detailed || std::env::var_os("INKLING_DECODE_KV_PROFILE").is_some()) {
            return Err("launch tracing requires synchronous decode diagnostics to be disabled".into());
        }
        let mut previous_launches = None;
        let mut step_start: Option<std::time::Instant> = None;
        let mut host_ms = None;
        let mut previous = [0; 7];
        for step in 0..max_new_tokens {
            if cancelled() {
                return Ok(None);
            }
            let id = if let Some(id) = gpu_id.take() { id } else {
                check_logits(logits)?;
                if let Some(file) = &mut self.decode_logits_dump {
                    // This Windows CLI writes one contiguous little-endian FP32 row per ID.
                    let bytes = unsafe { std::slice::from_raw_parts(logits.as_ptr().cast(),size_of_val(logits)) };
                    file.write_all(bytes)?;
                }
                sampler.select(logits)
            };
            sampler.observe(id);
            if let Some(start) = step_start.take() {
                let ms = start.elapsed().as_secs_f64() * 1000.;
                let now = snapshot(self);
                let [h, d, hb, db, waits, w, wb] = std::array::from_fn(|i| now[i] - previous[i]);
                let resident_gpu_ms=host_ms.and_then(|_|self.math.gpu.as_ref()?.decode_attention.as_ref()?.state_gpu_ms());
                let gpu_ms = host_ms.and_then(|_| self.math.gpu.as_ref().map(|g| g.decode_gpu_ms.get()));
                eprintln!("DECODE_STEP {}", serde_json::json!({"ms":ms, "id":id, "h2d":h, "d2h":d,
                    "h2d_bytes":hb, "d2h_bytes":db, "explicit_sync":waits, "blocking_d2h_and_sync":d+waits,
                    "weight_h2d":w, "weight_bytes":wb, "resident_gpu_ms":resident_gpu_ms, "host_ms":host_ms, "gpu_ms":gpu_ms, "paths":self.decode_path_calls,
                    "loop_profile":self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).and_then(|p|p.sample.take()),
                    "attention_visits":self.decode_attention_calls, "joined_visits":self.decode_joined_calls}));
            } else if timing {
                eprintln!("DECODE_FIRST {id}");
            }
            if !on_token(id)? {
                return Ok(None);
            }
            if end_tokens.contains(&id) {
                return Ok(Some("eog"));
            }
            if step + 1 < max_new_tokens {
                let sample = detailed && (step == 0 || step == 7);
                #[cfg(feature = "attention-profile")]
                if sample { self.attention_profile = AttentionProfile::default(); }
                self.decode_path_calls = [0; 3];
                self.decode_attention_calls = 0;
                self.decode_joined_calls = 0;
                self.width_one_attention = use_device_attention && self.math.gpu.as_ref().is_some_and(|g|g.decode_attention.is_some());
                self.decode_host_ms = sample.then_some([0.; 5]);
                if let Some(gpu) = &self.math.gpu {
                    if let Some(path) = &gpu.decode_attention { path.begin_sample(step); }
                    gpu.decode_events_active.set(sample);
                    if sample { gpu.decode_gpu_ms.set([0.; 3]); }
                }
                if timing {
                    previous = snapshot(self);
                    step_start = Some(std::time::Instant::now());
                }
                self.width_one_moe = self.math.gpu.as_ref().is_some_and(|g|g.has_decode_experts());
                let resident=self.width_one_attention && self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).and_then(|p|p.resident_mode()).is_some();
                let result = if resident {
                    let greedy=sampler.greedy() && self.decode_logits_dump.is_none();
                    let use_gpu_sample = !greedy && !sampler.has_cpu_filters() && self.decode_logits_dump.is_none()
                        && self.math.gpu.as_ref().and_then(|g| g.decode_attention.as_ref()).is_some_and(|p| p.supports_gpu_sample());
                    let trace = if trace_launches && matches!(step, 6 | 7) {
                        Some(self.math.gpu.as_ref().unwrap().begin_launch_trace(previous_launches)?)
                    } else { None };
                    let value = if use_gpu_sample {
                        let sp = sampler.gpu_sample_params();
                        self.resident_token_sampled(id, slots, sp).map(|(logits, next)| {
                            gpu_id = match next {
                                Some(tok) => Some(tok),
                                None => Some(sampler.select_with_draw(&logits, sp.u)),
                            };
                            Vec::new()
                        })
                    } else {
                        self.resident_token(id,slots,greedy,None).map(|(logits,next)|{gpu_id=next;logits})
                    };
                    if value.is_err() { self.math.gpu.as_ref().unwrap().decode_attention.as_ref().unwrap().invalidate_capture(); }
                    if value.is_ok() {
                        if let Some(trace) = trace { previous_launches = Some(trace.finish()?); }
                    }
                    value
                }else if gpu_greedy {
                    self.token_hidden(id, slots).and_then(|(x, blocks)| {
                        let start = self.stage_clock();
                        let out = self.vocab_input(&x, &blocks)?;
                        gpu_id = Some(self.math.vocab_greedy(&self.m, &out)?);
                        self.decode_path_calls[2] += 1;
                        self.end_stage(2, start);
                        Ok(Vec::new())
                    })
                } else {
                    self.token(id, slots, true)
                };
                host_ms = self.decode_host_ms.take();
                #[cfg(feature = "attention-profile")]
                if sample {
                    let p = &self.attention_profile;
                    eprintln!("DECODE_ATTENTION {}", serde_json::json!({
                        "position":self.position,"heads":p.heads,
                        "ms": ([p.inputs,p.q_gate,p.kv_matrices,p.grouped_qk,p.score_loop,p.softmax,p.value,p.o_matrix]
                            .map(|d| d.as_secs_f64()*1000.))
                    }));
                }
                self.width_one_moe = false;
                self.width_one_attention = false;
                if let Some(gpu) = &self.math.gpu { gpu.decode_events_active.set(false); }
                next_logits = result?;
                logits = &next_logits;
            }
        }
        Ok(Some("length"))
    }
}

pub fn run(generate: bool) -> Result<()> {
    let mut args: Vec<_> = std::env::args_os().skip(2).collect();
    let qwen = args.first().is_some_and(|a| a == "--qwen35");
    if qwen {
        args.remove(0);
    }
    let use_hip = args.first().is_some_and(|a| a == "--hip");
    if use_hip {
        args.remove(0);
    }
    let prompt_start = if generate { 4 } else { 3 };
    let context = configured_context()?;
    if args.len() <= prompt_start {
        if generate {
            return Err("generate [--hip] <runtime-bin> <GGUF> <output.json> <max-new-tokens> <token IDs...>".into());
        }
        return Err(
            "first-logits [--hip] <runtime-bin> <GGUF> <output.f32> <token IDs>".into(),
        );
    }
    if args.len() - prompt_start > context {
        return Err(format!("prompt exceeds the {context}-token context").into());
    }
    let qwen_model = qwen.then(|| Model::open_any(Path::new(&args[1]))).transpose()?;
    let vocab_size = qwen_model.as_ref().map_or(VOCAB_SIZE, Model::vocab_size);
    let prompt = args[prompt_start..]
        .iter()
        .map(|arg| {
            let id: usize = arg.to_str().ok_or("invalid token")?.parse()?;
            if id >= vocab_size {
                return Err("token outside unpadded vocabulary".into());
            }
            Ok(id)
        })
        .collect::<Result<Vec<_>>>()?;
    let max_new_tokens = if generate {
        let count = args[3]
            .to_str()
            .ok_or("invalid max-new-tokens")?
            .parse::<usize>()?;
        if count == 0 || count > context.saturating_sub(prompt.len()) {
            return Err(
                "max-new-tokens must be positive and prompt + max-new-tokens must fit the configured context"
                    .into(),
            );
        }
        count
    } else {
        0
    };
    if let Some(model) = qwen_model {
        let end = model.end_tokens()?;
        drop(model);
        let mut engine = crate::qwen35::Qwen35Engine::load(Path::new(&args[0]), Path::new(&args[1]), context, 1)?;
        if !generate {
            let logits = engine.first_logits(&prompt)?;
            if !logits.iter().all(|x| x.is_finite()) {
                return Err("non-finite Qwen logits".into());
            }
            std::fs::write(&args[2], logits.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
            return Ok(());
        }
        if let Some(path) = std::env::var_os("QWEN35_DFLASH_GGUF") {
            if std::env::var_os("QWEN35_DENSE_TRIALS").is_some() {
                engine.preload_dflash(Path::new(&args[1]), Path::new(&path))?;
            } else {
                let result = engine.generate_dflash(Path::new(&args[1]),Path::new(&path),&prompt,max_new_tokens,&end)?;
                serde_json::to_writer_pretty(std::fs::File::create(&args[2])?,&result)?;
                return Ok(());
            }
        }
        if let Ok(mode) = std::env::var("QWEN35_DENSE_TRIALS") {
            let prefix = match mode.as_str() {
                "full" => 0,
                "extend" if prompt.len() > 23 => prompt.len()-23,
                _ => return Err("expected full or extend with a reusable prefix".into()),
            };
            let mut trials = Vec::new();
            for _ in 0..5 {
                if prefix > 0 {
                    engine.generate(&prompt[..prefix], None, 1, &end, &mut Sampler::new(0.,1.,None),
                        &mut crate::qwen35::GenStats::default(), || false, |_| Ok(true))?;
                }
                let mut stats = crate::qwen35::GenStats::default();
                let mut ids = Vec::new();
                let mut first = None;
                let begin = std::time::Instant::now();
                let finish = engine.generate(&prompt, None, max_new_tokens, &end,
                    &mut Sampler::new(0.,1.,None), &mut stats, || false,
                    |id| { first.get_or_insert_with(|| begin.elapsed()); ids.push(id); Ok(true) })?;
                let elapsed = begin.elapsed();
                if stats.cache_n != prefix { return Err("unexpected cache length".into()); }
                trials.push(serde_json::json!({
                    "prompt_tokens": prompt, "cache_n": prefix, "generated_tokens": ids,
                    "finish_reason": finish, "prompt_ms": stats.prompt.as_secs_f64()*1000.,
                    "ttft_ms": first.ok_or("missing first id")?.as_secs_f64()*1000.,
                    "predicted_ms": stats.predicted.as_secs_f64()*1000.,
                    "elapsed_ms": elapsed.as_secs_f64()*1000.
                }));
            }
            serde_json::to_writer(std::fs::File::create(&args[2])?, &trials)?;
            return Ok(());
        }
        let repeat = std::env::var("QWEN35_REPEAT_PREFILL").as_deref()==Ok("1");
        let mut samples = Vec::new();
        let mut first_ids = Vec::new();
        if repeat {
            // Single cache slot. Only strict prefixes can be reused by checkout().
            for _ in 0..4 {
                let mut stats = crate::qwen35::GenStats::default();
                engine.generate(&prompt, None, 1, &end, &mut Sampler::new(0.,1.,None),
                    &mut stats, || false, |id| { first_ids.push(id); Ok(true) })?;
                if stats.cache_n != 0 { return Err("unexpected prefix reuse".into()); }
                samples.push(stats.prompt.as_secs_f64()*1000.);
            }
        }
        let mut ids = Vec::with_capacity(max_new_tokens);
        let mut stats = crate::qwen35::GenStats::default();
        let finish = engine.generate(&prompt, None, max_new_tokens, &end,
            &mut Sampler::new(0., 1., None), &mut stats, || false,
            |id| { ids.push(id); Ok(true) })?;
        let mut result = serde_json::json!({
            "prompt_tokens": prompt, "generated_tokens": ids, "finish_reason": finish,
            "prompt_ms": stats.prompt.as_secs_f64()*1000., "predicted_ms": stats.predicted.as_secs_f64()*1000.
        });
        if repeat {
            if stats.cache_n != 0 { return Err("unexpected prefix reuse".into()); }
            result["first_ids"] = serde_json::json!(first_ids);
            result["prefill_ms"] = serde_json::json!(samples);
        }
        serde_json::to_writer_pretty(std::fs::File::create(&args[2])?, &result)?;
        return Ok(());
    }
    let mut e = Engine::load(Path::new(&args[0]), Path::new(&args[1]), use_hip)?;
    e.replay = replay::load(&prompt, generate)?;
    e.trace = std::env::var_os("INKLING_TRACE_PATH")
        .map(std::fs::File::create)
        .transpose()?
        .map(BufWriter::new);
    if generate {
        e.decode_logits_dump = std::env::var_os("INKLING_DECODE_LOGITS_DUMP")
            .map(std::fs::File::create).transpose()?;
        let end_tokens = e.m.end_tokens()?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let finish_reason = e
            .generate(
                &prompt,
                max_new_tokens,
                &end_tokens,
                || false,
                |id| {
                    generated.push(id);
                    Ok(true)
                },
            )?
            .expect("CLI generation cannot be cancelled");
        if let Some(trace) = &mut e.trace {
            trace.flush()?;
        }
        let mut file = BufWriter::new(std::fs::File::create(&args[2])?);
        serde_json::to_writer_pretty(
            &mut file,
            &serde_json::json!({
                "prompt_tokens": prompt,
                "generated_tokens": generated,
                "finish_reason": finish_reason,
            }),
        )?;
        file.write_all(b"\n")?;
        file.flush()?;
        return Ok(());
    }
    let (_, logits) = e
        .prefill(&prompt, || false)?
        .expect("CLI prefill cannot be cancelled");
    check_logits(&logits)?;
    if let Some(trace) = &mut e.trace {
        trace.flush()?;
    }
    let mut file = BufWriter::new(std::fs::File::create(&args[2])?);
    for v in logits {
        file.write_all(&v.to_le_bytes())?
    }
    file.flush()?;
    Ok(())
}

/// CLI probe for direct writes to a retained target state. Each chunk consumes
/// its input exactly once and returns rows in input order.
pub fn run_forward()->Result<()> {
    let args:Vec<_>=std::env::args_os().skip(2).collect();
    if args.len()==5 && args[0]=="--hip" && args[3]=="--cases" {
        #[derive(serde::Deserialize)]
        struct Case { ids:Vec<usize>, prefix:usize,width:usize,#[serde(default)] warmup:usize,
            mode:String,output:std::path::PathBuf,#[serde(default)] accepted:Vec<usize> }
        let cases:Vec<Case>=serde_json::from_slice(&std::fs::read(&args[4])?)?;
        let mut engine=Engine::load(Path::new(&args[1]),Path::new(&args[2]),true)?;
        for case in cases {
            eprintln!("FORWARD_CASE {}",case.output.display());
            if matches!(case.mode.as_str(),"spec-continuation"|"reference-continuation") {
                speculative::continuation_case(&mut engine,&case.ids,case.prefix,case.width,&case.accepted,&case.output,
                    case.mode=="reference-continuation")?;
            } else if case.mode.starts_with("features") {
                feature_case(&mut engine,&case.ids,case.prefix,case.width,&case.mode,&case.output,&case.accepted)?;
            } else if case.accepted.is_empty() {
                forward_case(&mut engine,&case.ids,case.prefix,case.width,case.warmup,&case.mode,&case.output)?;
            } else {
                rollback_case(&mut engine,&case.ids,case.prefix,case.width,&case.accepted,&case.output)?;
            }
        }
        return Ok(());
    }
    if args.len()<8 || args[0]!="--hip" {
        return Err("forward-tokens --hip <runtime> <GGUF> <output> <all-argmax|last-argmax|all-logits> <prefix-length> <width> <IDs...>".into());
    }
    let parse=|x:&std::ffi::OsString|->Result<usize>{Ok(x.to_str().ok_or("invalid numeric argument")?.parse()?)};
    let prefix=parse(&args[5])?;
    let width=parse(&args[6])?;
    let ids=args[7..].iter().map(parse).collect::<Result<Vec<_>>>()?;
    let mut engine=Engine::load(Path::new(&args[1]),Path::new(&args[2]),true)?;
    forward_case(&mut engine,&ids,prefix,width,0,args[4].to_str().unwrap_or(""),Path::new(&args[3]))
}

fn rollback_case(engine:&mut Engine,ids:&[usize],prefix:usize,width:usize,accepted:&[usize],dest:&Path)->Result<()> {
    use crate::hip::{LogitsMode,TokenOutputs};
    use std::io::Write;
    if prefix==0 || prefix>=ids.len() || !(2..=16).contains(&width) ||
        accepted.iter().any(|&n|n>width) || ids.len()>engine.context || ids.iter().any(|&id|id>=VOCAB_SIZE) {
        return Err("invalid forced rejection case".into());
    }
    let (mut slots,_)=engine.prefill(&ids[..prefix],||false)?.ok_or("cancelled prefill")?;
    let gpu_prefix=slots.iter().filter(|s|s.device_prefix.is_some()).count();
    let retained=std::mem::take(&mut slots[0].retained_decode_prefix);
    engine.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).ok_or("missing resident backend")?.begin_generation(retained);
    let mut cursor=prefix;
    let staged=std::env::var("INKLING_D3B_STAGING").as_deref()==Ok("1");
    for &a in accepted {
        let mut candidates=ids.get(cursor..cursor+width).ok_or("missing proposal tokens")?.to_vec();
        let next_tokens=ids.get(cursor+1..cursor+a+1).ok_or("missing reference predictions")?;
        if a<width {candidates[a]=(candidates[a]+1)%VOCAB_SIZE;}
        let start=std::time::Instant::now();
        if staged {
            let mut cp=engine.checkpoint(&mut slots,width)?;
            let out=cp.forward_tokens(&candidates,LogitsMode::AllArgmax)?;
            let TokenOutputs::Ids(predictions)=out else {return Err("missing staged IDs".into());};
            if !predictions.iter().take(a).zip(next_tokens).all(|(&id,&want)|id as usize==want) {
                return Err("accepted candidate predictions differ from width one".into());
            }
            let verify_ms=start.elapsed().as_secs_f64()*1000.;
            cp.commit_and_rollback(a)?;
            eprintln!("ROLLBACK {}",serde_json::json!({"position":cursor,"width":width,"accepted":a,
                "verify_ms":verify_ms,"gpu_prefix_slots":gpu_prefix}));
        } else {
            for &id in &candidates[..a] {engine.forward_tokens(&[id],&mut slots,LogitsMode::LastArgmax)?;}
        }
        cursor+=a;
    }
    let mut id=*ids.get(cursor).ok_or("missing continuation seed")?;
    let mut out=std::io::BufWriter::new(std::fs::File::create(dest)?);
    for _ in 0..4 {
        let TokenOutputs::Logits(logits)=engine.forward_tokens(&[id],&mut slots,LogitsMode::AllLogits)? else {return Err("missing continuation logits".into());};
        check_logits(&logits)?;
        id=(1..logits.len()).fold(0,|best,i|if logits[i]>logits[best] {i} else {best});
        for v in logits {out.write_all(&v.to_le_bytes())?;}
    }
    out.flush()?;
    Ok(())
}

fn feature_case(engine:&mut Engine,ids:&[usize],prefix:usize,width:usize,
    mode:&str,dest:&Path,accepted:&[usize])->Result<()> {
        use crate::hip::LogitsMode;
        use crate::hip::FeaturePoint::{VisitInput,OutputNorm};
        let points=[VisitInput(5),VisitInput(23),VisitInput(41),OutputNorm];
        if width==0 || width>16 || ids.is_empty() || ids.len()>engine.context || prefix>ids.len()
            || ids.iter().any(|&id|id>=VOCAB_SIZE) {return Err("invalid feature diagnostic input".into());}
        let mut slots=(0..48).map(|_|Slot::default()).collect::<Vec<_>>();
        let mut writer=BufWriter::new(std::fs::File::create(dest)?);
        let save=|writer:&mut BufWriter<std::fs::File>, engine:&Engine,feedback:crate::hip::TargetFeedback|->Result<()> {
            for value in feedback.read(engine.math.gpu.as_ref().unwrap())? {writer.write_all(&value.to_le_bytes())?;}
            Ok(())
        };
        engine.position=0;
        engine.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).ok_or("missing resident backend")?.begin_generation(false);
        if mode=="features-prefill" {
            let mut tap=engine.feature_tap(&points,0,ids.len())?;
            engine.run_prefill_with_taps(ids,&mut slots,||false,None,false,None,Some(&mut tap))?.ok_or("cancelled feature prefill")?;
            save(&mut writer,engine,tap.committed(ids.len())?)?;
        } else {
            if prefix>0 {
                engine.run_prefill_chunks(&ids[..prefix],&mut slots,||false,None,width>1,None)?.ok_or("cancelled diagnostic prefix")?;
                let retained=std::mem::take(&mut slots[0].retained_decode_prefix);
                engine.math.gpu.as_ref().unwrap().decode_attention.as_ref().unwrap().begin_generation(retained);
            }
            let mut position=prefix;
            let mut schedule=accepted.iter().copied();
            while position<ids.len() {
                let chunk=&ids[position..ids.len().min(position+width)];
                let take=schedule.next().unwrap_or(chunk.len());
                let feedback=if mode=="features-staged" {
                    let mut cp=engine.checkpoint(&mut slots,chunk.len())?;
                    cp.capture_features(&points)?;
                    cp.forward_tokens(chunk,LogitsMode::LastArgmax)?;
                    cp.commit_and_rollback(take)?.ok_or("missing staged feedback")?
                } else {
                    if take!=chunk.len(){return Err("partial accept requires staged diagnostic".into());}
                    engine.forward_with_features(chunk,&mut slots,LogitsMode::LastArgmax,&points)?.1
                };
                if feedback.position()!=position || feedback.rows!=take {return Err("invalid committed feature interval".into());}
                save(&mut writer,engine,feedback)?;
                position+=take;
            }
            if schedule.next().is_some(){return Err("unused acceptance schedule".into());}
        }
        writer.flush()?;
        Ok(())
}

fn forward_case(engine:&mut Engine,ids:&[usize],prefix:usize,width:usize,warmup:usize,
    mode:&str,dest:&Path)->Result<()> {
    use crate::hip::{LogitsMode,TokenOutputs};
    if matches!(mode,"features"|"features-prefill"|"features-staged") {
        return feature_case(engine,ids,prefix,width,mode,dest,&[]);
    }
    let mode=match mode {"all-argmax"=>LogitsMode::AllArgmax,"last-argmax"=>LogitsMode::LastArgmax,
        "all-logits"=>LogitsMode::AllLogits,_=>return Err("invalid forward output mode".into())};
    if prefix==0 || prefix>=ids.len() || warmup>16 || warmup>=ids.len()-prefix ||
        !(1..=16).contains(&width) || ids.len()>configured_context()?
        || ids.iter().any(|&id|id>=VOCAB_SIZE){return Err("invalid forward input layout".into());}
    let mut slots=if width>1 && std::env::var("INKLING_D3A_FULL").as_deref()==Ok("1") {
        engine.position=0;
        engine.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).ok_or("missing decode backend")?.begin_generation(false);
        let mut slots=(0..48).map(|_|Slot::default()).collect::<Vec<_>>();
        engine.run_prefill_chunks(&ids[..prefix],&mut slots,||false,None,true,None)?;
        slots
    } else {engine.prefill(&ids[..prefix],||false)?.ok_or("prefill cancelled")?.0};
    let retained=std::mem::take(&mut slots[0].retained_decode_prefix);
    let device_prefix_slots=slots.iter().filter(|s|s.device_prefix.is_some()).count();
    engine.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).ok_or("missing decode backend")?.begin_generation(retained);
    let counters=|e:&Engine|{
        let g=e.math.gpu.as_ref().unwrap();
        let [h,d]=g.copy_calls.get();let [hb,db]=g.transfer_bytes.get();
        [h,d,hb,db,g.explicit_waits.get(),g.weight_copies.get()[0]]
    };
    let mut bytes=Vec::new();
    if warmup>0 {
        engine.forward_tokens(&ids[prefix..prefix+warmup],&mut slots,LogitsMode::AllArgmax)?;
    }
    for chunk in ids[prefix+warmup..].chunks(width) {
        let pos=slots[0].keys.len();
        let before=counters(&engine);
        let start=std::time::Instant::now();
        let out=engine.forward_tokens(chunk,&mut slots,mode)?;
        let ms=start.elapsed().as_secs_f64()*1000.;
        let after=counters(&engine);
        let [h,d,hb,db,waits,weights]=std::array::from_fn(|i|after[i]-before[i]);
        eprintln!("FORWARD {}",serde_json::json!({"position":pos,"width":chunk.len(),"ms":ms,"retained_prefix":retained,
            "device_prefix_slots":device_prefix_slots,"h2d":h,"d2h":d,"h2d_bytes":hb,"d2h_bytes":db,"explicit_waits":waits,"weight_h2d":weights}));
        match out {
            TokenOutputs::Ids(ids)=>for id in ids {bytes.extend_from_slice(&id.to_le_bytes());},
            TokenOutputs::Logits(values)=>for v in values {bytes.extend_from_slice(&v.to_le_bytes());},
        }
    }
    std::fs::write(dest,bytes)?;
    Ok(())
}

fn softcap_logits(logits: &mut Vector) {
    logits.truncate(VOCAB_SIZE);
    for v in logits { *v = 30. * (*v * (1. / 30.)).tanh(); }
}

fn check_logits(logits: &[f32]) -> Result<()> {
    if logits.len() != VOCAB_SIZE || logits.iter().any(|v| !v.is_finite()) {
        return Err("invalid or non-finite logits".into());
    }
    Ok(())
}
