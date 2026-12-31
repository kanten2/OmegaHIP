use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use super::json_constraint::TokenConstraint;

#[derive(Clone, Copy, Debug)]
pub(crate) struct SamplingConfig {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repeat_penalty: f64,
    pub seed: Option<i64>,
}

impl SamplingConfig {
    pub(crate) fn basic(temperature: f64, top_p: f64, seed: Option<i64>) -> Self {
        Self {
            temperature,
            top_p,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            seed,
        }
    }

    pub(crate) fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repeat_penalty != 1.0
    }

    pub(crate) fn has_extra_filters(&self) -> bool {
        self.top_k > 0 || self.min_p > 0.0 || self.has_penalties()
    }
}

pub(crate) struct Sampler {
    temperature: f64,
    top_p: f64,
    top_k: usize,
    min_p: f64,
    presence_penalty: f64,
    frequency_penalty: f64,
    repeat_penalty: f64,
    state: u64,
    qwen_gpu: bool,
    counts: HashMap<usize, u32>,
    constraint: Option<TokenConstraint>,
}

#[cfg(test)]
mod tests {
    use super::Sampler;

    #[test]
    fn qwen_fallback_reuses_one_draw_including_flat_and_full_distributions() {
        for p in [0., 0.5, 0.9, 1.] {
            let mut cpu = Sampler::new(0.7, p, Some(42));
            let mut gpu = Sampler::new(0.7, p, Some(42));
            if p == 0. { assert!(!gpu.qwen_gpu()); }
            for scores in [[0.; 4], [1., 0., 3., 2.], [0.; 4]] {
                let u = gpu.gpu_sample_params().u;
                assert_eq!(cpu.select(&scores), gpu.select_with_draw(&scores, u));
            }
        }
    }

    #[test]
    fn nucleus_includes_only_the_smallest_prefix_reaching_top_p() {
        let scores = [0.; 4];
        let mut sampler = Sampler::new(1., 0.5, Some(-7));
        let ids: Vec<_> = (0..64).map(|_| sampler.select(&scores)).collect();
        assert!(ids.contains(&0) && ids.contains(&1));
        assert!(ids.iter().all(|&id| id < 2));
        assert_eq!(Sampler::new(0., 1., None).select(&scores), 0);
    }

    #[test]
    fn verify_exact_proposal_preserves_target_distribution() {
        let scores = [2.0f32, 1.0, 0.5, -1.0];
        let mut s_ref = Sampler::new(0.7, 0.9, Some(12345));
        let mut s_spec = Sampler::new(0.7, 0.9, Some(12345));
        let mut cnt_ref = [0usize; 4];
        let mut cnt_spec = [0usize; 4];
        let n = 40_000usize;
        for i in 0..n {
            cnt_ref[s_ref.select(&scores)] += 1;
            let (tok, _) = s_spec.verify_exact_proposal(&scores, i % 4);
            cnt_spec[tok] += 1;
        }
        let tvd: f64 = (0..4)
            .map(|i| ((cnt_ref[i] as f64 - cnt_spec[i] as f64) / n as f64).abs())
            .sum::<f64>()
            * 0.5;
        assert!(tvd < 0.015, "TVD too large: {tvd}");
    }

    #[test]
    fn verify_exact_proposal_sparse_preserves_target_distribution() {
        let p = [(10usize, 0.50), (20, 0.30), (30, 0.15), (40, 0.05)];
        let mut s = Sampler::new(0.7, 0.95, Some(54321));
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let trials = 40_000usize;
        for i in 0..trials {
            let draft_id = p[i % p.len()].0;
            let (tok, _) = s.verify_exact_proposal_sparse(&p, draft_id);
            *counts.entry(tok).or_default() += 1;
        }
        for &(id, expected) in &p {
            let observed = *counts.get(&(id as u32)).unwrap_or(&0) as f64 / trials as f64;
            assert!((observed - expected).abs() < 0.015, "id={id} obs={observed} exp={expected}");
        }
    }

    #[test]
    fn extended_sampling_applies_penalties_min_p_and_top_k() {
        use super::SamplingConfig;
        let scores = [3.0f32, 2.5, 0.5, -1.0];

        // Presence + frequency penalty demotes repeated token 0 below token 1 even at temp=0.
        let mut cfg = SamplingConfig::basic(0.0, 1.0, Some(1));
        cfg.presence_penalty = 1.0;
        let mut s = Sampler::with_config(cfg);
        assert!(s.has_cpu_filters());
        assert!(!s.greedy());
        let first = s.select(&scores);
        assert_eq!(first, 0);
        s.observe(first);
        let second = s.select(&scores);
        assert_eq!(second, 1);

        // top_k=2 never selects tokens 2 or 3.
        let mut cfg_k = SamplingConfig::basic(1.0, 1.0, Some(7));
        cfg_k.top_k = 2;
        let mut sk = Sampler::with_config(cfg_k);
        for _ in 0..64 {
            assert!(sk.select(&scores) < 2);
        }

        // min_p=0.5 filters out tokens with exp((s - max)/T) < 0.5 (here token 2 and 3).
        let mut cfg_m = SamplingConfig::basic(1.0, 1.0, Some(9));
        cfg_m.min_p = 0.5;
        let mut sm = Sampler::with_config(cfg_m);
        for _ in 0..64 {
            assert!(sm.select(&scores) < 2);
        }
    }
}

impl Sampler {
    pub(crate) fn zero_temperature(&self) -> bool { self.temperature == 0. }

    pub(crate) fn check_full(vocab:usize, mut run:impl FnMut(&[u8],crate::hip::GpuSampleParams)->super::Result<i32>)->super::Result<()> {
        let mut sampler=Self::new(0.7,1.,Some(42));
        for case in ["uniform","boundary","last","scattered","zero"] {
            let mut scores=vec![0f32;vocab];
            let mut params=sampler.gpu_sample_params();
            match case {
                "boundary"=>params.u=2048./vocab as f64,
                "zero"=>params.u=0.,
                "last"=>scores[vocab-1]=100.,
                "scattered"=>for (i,v) in scores.iter_mut().enumerate(){*v=-((i*17%137) as f32)/3.;},
                _=>{}
            }
            let bytes:Vec<_>=scores.iter().flat_map(|x|x.to_le_bytes()).collect();
            let id=run(&bytes,params)?;
            let expected=sampler.select_with_draw(&scores,params.u);
            if (id == -2)!=matches!(case,"boundary"|"zero") || (id != -2 && id!=expected as i32) {
                return Err(format!("full sampling {case}: expected {expected}, got {id}").into())
            }
            eprintln!("QWEN_FULL_CHECK {case} {expected} {id}");
        }
        Ok(())
    }
    pub(crate) fn greedy(&self) -> bool {
        !self.has_cpu_filters() && (self.temperature == 0. || self.top_p == 0.)
    }

    pub(crate) fn has_cpu_filters(&self) -> bool {
        self.top_k > 0
            || self.min_p > 0.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repeat_penalty != 1.0
            || self.constraint.as_ref().is_some_and(|c| !c.is_released())
    }

    pub(crate) fn new(temperature: f64, top_p: f64, seed: Option<i64>) -> Self {
        Self::with_config(SamplingConfig::basic(temperature, top_p, seed))
    }

    pub(crate) fn with_config(cfg: SamplingConfig) -> Self {
        let state = cfg.seed.map_or_else(|| RandomState::new().hash_one(0u8), |s| s as u64);
        // At p=1 the CPU draws in vocabulary order, not score order.
        let qwen_gpu = !cfg.has_extra_filters()
            && cfg.temperature > 0.
            && cfg.top_p > 0.
            && cfg.top_p <= 1.
            && std::env::var("QWEN_GPU_SAMPLE").as_deref() != Ok("0");
        Self {
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            top_k: cfg.top_k,
            min_p: cfg.min_p,
            presence_penalty: cfg.presence_penalty,
            frequency_penalty: cfg.frequency_penalty,
            repeat_penalty: cfg.repeat_penalty,
            state,
            qwen_gpu,
            counts: HashMap::new(),
            constraint: None,
        }
    }

    pub(crate) fn set_constraint(&mut self, constraint: TokenConstraint) {
        self.qwen_gpu = false;
        self.constraint = Some(constraint);
    }

    pub(crate) fn observe(&mut self, token: usize) {
        if self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repeat_penalty != 1.0
        {
            *self.counts.entry(token).or_insert(0) += 1;
        }
        if let Some(c) = &mut self.constraint {
            c.advance(token);
        }
    }

    pub(crate) fn qwen_gpu(&self) -> bool {
        self.qwen_gpu && self.constraint.as_ref().is_none_or(|c| c.is_released())
    }

    #[inline]
    fn adjusted_logit(&self, id: usize, raw: f32) -> f64 {
        let mut s = f64::from(raw);
        if let Some(&cnt) = self.counts.get(&id) {
            if cnt > 0 {
                if self.repeat_penalty != 1.0 {
                    if s > 0.0 {
                        s /= self.repeat_penalty;
                    } else {
                        s *= self.repeat_penalty;
                    }
                }
                s -= self.presence_penalty;
                s -= self.frequency_penalty * f64::from(cnt);
            }
        }
        s
    }

    fn uniform(&mut self) -> f64 {
        // SplitMix64. Use the high 53 bits for a uniform draw in [0, 1).
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(crate) fn gpu_sample_params(&mut self) -> crate::hip::GpuSampleParams {
        let u = self.uniform();
        crate::hip::GpuSampleParams {
            u,
            temperature: self.temperature,
            top_p: self.top_p,
        }
    }

    pub(crate) fn select(&mut self, logits: &[f32]) -> usize {
        if self.greedy() {
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            return best;
        }
        let u = self.uniform();
        self.select_with_draw(logits, u)
    }

    pub(crate) fn select_with_draw(&self, logits: &[f32], u: f64) -> usize {
        if let Some(c) = &self.constraint {
            if !c.is_released() {
                if let Some(eog) = c.force_eog() {
                    return eog;
                }
            }
        }
        let has_pen = self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repeat_penalty != 1.0;

        // Fast path: no extended filters or constraints -> identical to original code.
        if !self.has_cpu_filters() {
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            if self.temperature == 0. || self.top_p == 0. {
                return best;
            }
            let max = f64::from(logits[best]);
            let (candidates, mass) = self.nucleus(logits, max);
            let mut draw = u * mass;
            for (id, weight) in candidates {
                if draw < weight {
                    return id;
                }
                draw -= weight;
            }
            return best;
        }

        // Greedy (temperature == 0 or top_p == 0) with penalties and/or constraint.
        if self.temperature == 0. || self.top_p == 0. {
            // Fast-path: check unconstrained best first if no penalties.
            if !has_pen {
                let mut best = 0;
                for i in 1..logits.len() {
                    if logits[i] > logits[best] {
                        best = i;
                    }
                }
                if self.constraint.as_ref().is_none_or(|c| c.allows(best)) {
                    return best;
                }
            }
            let mut best_id = None;
            let mut best_score = f64::NEG_INFINITY;
            let active_c = self.constraint.as_ref().filter(|c| !c.is_released());
            for (id, &raw) in logits.iter().enumerate() {
                let s = if has_pen { self.adjusted_logit(id, raw) } else { f64::from(raw) };
                if s <= best_score {
                    continue;
                }
                if let Some(c) = active_c {
                    if !c.allows(id) {
                        continue;
                    }
                }
                best_score = s;
                best_id = Some(id);
            }
            return best_id.unwrap_or(0);
        }

        // Stochastic sampling with extended filters (penalties -> min_p -> top_k -> top_p) + optional constraint.
        let mut max_score = f64::NEG_INFINITY;
        let mut best = 0usize;
        let mut allowed_scores: Vec<(usize, f64)> = Vec::new();
        if let Some(c) = self.constraint.as_ref().filter(|c| !c.is_released()) {
            for (id, &raw) in logits.iter().enumerate() {
                if !c.allows(id) {
                    continue;
                }
                let s = if has_pen { self.adjusted_logit(id, raw) } else { f64::from(raw) };
                if s > max_score {
                    max_score = s;
                    best = id;
                }
                allowed_scores.push((id, s));
            }
            if allowed_scores.is_empty() {
                return 0;
            }
        } else {
            allowed_scores.reserve(logits.len());
            for (id, &raw) in logits.iter().enumerate() {
                let s = if has_pen { self.adjusted_logit(id, raw) } else { f64::from(raw) };
                if s > max_score {
                    max_score = s;
                    best = id;
                }
                allowed_scores.push((id, s));
            }
        }

        let mut candidates: Vec<(usize, f64)> = allowed_scores
            .into_iter()
            .map(|(id, s)| (id, ((s - max_score) / self.temperature).exp()))
            .collect();

        // 1. min_p (relative to peak probability = 1.0 since shifted by max_score)
        if self.min_p > 0.0 {
            let threshold = self.min_p;
            candidates.retain(|&(_, w)| w >= threshold);
            if candidates.is_empty() {
                return best;
            }
        }

        // 2. top_k / top_p require score-descending order
        if self.top_k > 0 || self.top_p < 1.0 {
            candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        if self.top_k > 0 && candidates.len() > self.top_k {
            candidates.truncate(self.top_k);
        }
        let mut mass: f64 = candidates.iter().map(|&(_, w)| w).sum();
        if self.top_p < 1.0 {
            let cutoff = mass * self.top_p;
            mass = 0.0;
            for i in 0..candidates.len() {
                mass += candidates[i].1;
                if mass >= cutoff {
                    candidates.truncate(i + 1);
                    break;
                }
            }
        }
        let mut draw = u * mass;
        for (id, weight) in candidates {
            if draw < weight {
                return id;
            }
            draw -= weight;
        }
        best
    }

    /// Exact full-vocabulary rejection sampling for a deterministic draft proposal `draft_id`.
    /// Accepts `draft_id` with exact target probability `p(draft_id)`; otherwise samples from
    /// the exact residual `p(v) / (1 - p(draft_id))` (`v != draft_id`).
    /// Preserves the exact target distribution with 0 TVD for any `temperature > 0` and `top_p`.
    pub(crate) fn verify_exact_proposal(&mut self, logits: &[f32], draft_id: usize) -> (usize, bool) {
        let u = self.uniform();
        self.verify_exact_proposal_with_draw(logits, draft_id, u)
    }

    /// Exact full-vocabulary rejection sampling reusing a pre-drawn uniform sample `u in [0, 1)`.
    pub(crate) fn verify_exact_proposal_with_draw(
        &self,
        logits: &[f32],
        draft_id: usize,
        u: f64,
    ) -> (usize, bool) {
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        if self.greedy() {
            return (best, best == draft_id);
        }
        let max = f64::from(logits[best]);
        let (candidates, mass) = self.nucleus(logits, max);
        let w_draft = candidates
            .iter()
            .find(|&&(id, _)| id == draft_id)
            .map(|&(_, w)| w)
            .unwrap_or(0.0);
        let p_draft = if mass > 0.0 { w_draft / mass } else { 0.0 };
        if u < p_draft {
            return (draft_id, true);
        }
        let res_mass = mass - w_draft;
        if res_mass <= 0.0 {
            return (best, best == draft_id);
        }
        let mut draw = ((u - p_draft) / (1.0 - p_draft)) * res_mass;
        let mut fallback = best;
        for (id, weight) in candidates {
            if id == draft_id {
                continue;
            }
            fallback = id;
            if draw < weight {
                return (id, false);
            }
            draw -= weight;
        }
        (fallback, false)
    }

    /// Sparse-distribution counterpart of `verify_exact_proposal` (0 TVD) for GPU `certified_nucleus`.
    pub(crate) fn verify_exact_proposal_sparse(&mut self, dist: &[(usize, f64)], draft_id: usize) -> (u32, bool) {
        let p_draft = dist.iter().find(|&&(id, _)| id == draft_id).map_or(0.0, |&(_, p)| p);
        let u = self.uniform();
        if u < p_draft {
            return (draft_id as u32, true);
        }
        let res_mass = 1.0 - p_draft;
        if res_mass <= 0.0 {
            let best = dist.first().map_or(draft_id, |&(id, _)| id);
            return (best as u32, best == draft_id);
        }
        let mut draw = u - p_draft;
        let mut fallback = dist.first().map_or(draft_id, |&(id, _)| id);
        for &(id, p) in dist {
            if id == draft_id {
                continue;
            }
            fallback = id;
            if draw < p {
                return (id as u32, false);
            }
            draw -= p;
        }
        (fallback as u32, false)
    }

    fn nucleus(&self, logits: &[f32], max: f64) -> (Vec<(usize, f64)>, f64) {
        let mut candidates: Vec<_> = logits.iter().enumerate().map(|(id, &score)| {
            (id, ((f64::from(score) - max) / self.temperature).exp())
        }).collect();
        let mut mass: f64 = candidates.iter().map(|&(_, weight)| weight).sum();
        if self.top_p < 1. {
            candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let cutoff = mass * self.top_p;
            mass = 0.;
            for i in 0..candidates.len() {
                mass += candidates[i].1;
                if mass >= cutoff {
                    candidates.truncate(i + 1);
                    break;
                }
            }
        }
        (candidates, mass)
    }

    pub(crate) fn use_nucleus(&self) -> bool {
        !self.has_cpu_filters() && self.top_p > 0. && self.top_p < 1. && self.qwen_gpu
    }
    pub(crate) fn temperature(&self) -> f64 { self.temperature }
    pub(crate) fn top_p(&self) -> f64 { self.top_p }
    pub(crate) fn next_uniform(&mut self) -> f64 { self.uniform() }

    /// Peek the next `out.len()` SplitMix64 uniform draws in `[0, 1)` without advancing `self.state`.
    pub(crate) fn peek_uniforms(&self, out: &mut [f64]) {
        let mut st = self.state;
        for slot in out.iter_mut() {
            st = st.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            *slot = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        }
    }

    /// Advance `self.state` by exactly `n` SplitMix64 steps in O(1).
    pub(crate) fn advance_uniforms(&mut self, n: usize) {
        self.state = self
            .state
            .wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(n as u64));
    }

    /// For `top_p == 1.0`, certify an exact proposal acceptance directly from `d2_gpu_sample_pass1`
    /// output (`9220 B`) without copying full logits. Returns `Ok(Some(true))` ONLY when `draft_id`
    /// appears in the GPU top-1024 and `u < p(draft_id) - guard` proves acceptance; otherwise returns
    /// `Ok(None)` so the caller falls back to full-vocab `verify_exact_proposal_with_draw` with `u`.
    pub(crate) fn certified_full_accept(
        &self,
        data: &[u8],
        vocab: usize,
        draft_id: usize,
        u: f64,
    ) -> super::Result<Option<bool>> {
        if self.top_p != 1.0
            || !(self.temperature > 0.0)
            || data.len() != 1024 + 8192 + 4
            || draft_id >= vocab
        {
            return Ok(None);
        }
        let total = data[..1024]
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .sum::<f64>();
        let max = f32::from_le_bytes(data[9216..].try_into()?);
        if !total.is_finite() || total < 1.0 || !max.is_finite() {
            return Ok(None);
        }
        for entry in data[1024..9216].chunks_exact(8) {
            let id = u32::from_le_bytes(entry[4..].try_into()?) as usize;
            if id == draft_id {
                let value = f32::from_le_bytes(entry[..4].try_into()?);
                if !value.is_finite() {
                    return Ok(None);
                }
                let weight = ((f64::from(value) - f64::from(max)) / self.temperature).exp();
                let p_draft = weight / total;
                let guard = (vocab as f64 + 1.0) * 8.0 * f64::EPSILON;
                if u < p_draft - guard {
                    return Ok(Some(true));
                }
                return Ok(None);
            }
        }
        Ok(None)
    }

    /// d2_gpu_sample_pass1 returns 128 FP64 masses covering the entire
    /// vocabulary and the best eight (score, id) pairs from each block.
    /// A missing ninth token can never outrank that block's eighth. If the
    /// cutoff touches that bound or a rounding boundary, use full logits.
    pub(crate) fn certified_nucleus(&self, data: &[u8], vocab: usize)
        -> super::Result<Option<Vec<(usize, f64)>>> {
        if !(self.top_p > 0.0 && self.top_p < 1.0) || !(self.temperature > 0.0) || data.len() != 1024 + 8192 + 4 { return Ok(None); }
        let total = data[..1024].chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap())).sum::<f64>();
        let max = f32::from_le_bytes(data[9216..].try_into()?);
        if !total.is_finite() || total < 1.0 || !max.is_finite() { return Ok(None); }
        let mut floor = f32::NEG_INFINITY;
        let mut pairs = Vec::with_capacity(1024);
        for (i, entry) in data[1024..9216].chunks_exact(8).enumerate() {
            let value = f32::from_le_bytes(entry[..4].try_into()?);
            let id = u32::from_le_bytes(entry[4..].try_into()?) as usize;
            if !value.is_finite() || id >= vocab { return Ok(None); }
            if i % 8 == 7 { floor = floor.max(value); }
            pairs.push((id, value));
        }
        pairs.retain(|&(_, v)| v > floor);
        pairs.sort_unstable_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let guard = (vocab as f64 + 1.0) * 8.0 * f64::EPSILON * total;
        let cutoff = total * self.top_p;
        let mut prefix = 0.0;
        let mut result = Vec::new();
        for (id, value) in pairs {
            let weight = ((f64::from(value) - f64::from(max)) / self.temperature).exp();
            prefix += weight;
            result.push((id, weight));
            if prefix >= cutoff - guard {
                if prefix <= cutoff + guard { return Ok(None); }
                for (_, w) in &mut result { *w /= prefix; }
                return Ok(Some(result));
            }
        }
        Ok(None)
    }

    pub(crate) fn speculative_verify_dists(
        &mut self,
        draft_dist: &[(usize, f64)],
        draft_id: usize,
        target0: &[(usize, f64)],
        target1: &[(usize, f64)],
    ) -> (u32, Option<u32>) {
        let q_x = draft_dist.iter().find(|&&(id, _)| id == draft_id).map_or(0.0, |&(_, p)| p);
        let p_x = target0.iter().find(|&&(id, _)| id == draft_id).map_or(0.0, |&(_, p)| p);
        let u = self.uniform();
        if q_x > 0.0 && u * q_x < p_x {
            let bonus = self.sample_sparse(target1);
            return (draft_id as u32, Some(bonus as u32));
        }
        // The full-distribution fallback can contain the entire vocabulary.
        // Avoid a quadratic scan when the proposal is rejected.
        let mut weights = vec![0.; draft_dist.iter().map(|x| x.0 + 1).max().unwrap_or(0)];
        for &(id, q) in draft_dist { weights[id] = q; }
        let mut residual: Vec<(usize, f64)> = Vec::with_capacity(target0.len());
        let mut r_mass = 0.0;
        for &(id, p) in target0 {
            let q = weights.get(id).copied().unwrap_or(0.0);
            let diff = p - q;
            if diff > 0.0 {
                r_mass += diff;
                residual.push((id, diff));
            }
        }
        let picked = if r_mass > 0.0 {
            let inv = 1.0 / r_mass;
            for (_, w) in &mut residual { *w *= inv; }
            self.sample_sparse(&residual)
        } else {
            self.sample_sparse(target0)
        };
        (picked as u32, None)
    }

    /// Use exactly the same vocabulary, normalization and tie order as ordinary sampling.
    pub(crate) fn full_distribution(&self, bytes: &[u8]) -> super::Result<Vec<(usize, f64)>> {
        let mut scores = Vec::with_capacity(bytes.len()/4);
        for b in bytes.chunks_exact(4) {
            let score = f32::from_le_bytes(b.try_into()?);
            if !score.is_finite() { return Err("nonfinite logit".into()); }
            scores.push(score);
        }
        if scores.is_empty() || bytes.len()%4 != 0 { return Err("invalid logits".into()); }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let (mut pairs, mass) = self.nucleus(&scores, f64::from(max));
        for (_, w) in &mut pairs { *w /= mass; }
        Ok(pairs)
    }

    pub(crate) fn sample_sparse(&mut self, dist: &[(usize, f64)]) -> usize {
        let mut draw = self.uniform();
        for &(id, p) in dist {
            if draw < p {
                return id;
            }
            draw -= p;
        }
        dist.last().map_or(0, |&(id, _)| id)
    }


}

#[cfg(test)]
#[test]
fn speculative_sampling_preserves_exact_target_distribution() {
    let mut s = Sampler::new(0.8, 0.95, Some(12345));
    let draft_logits: [f32; 4] = [2.0, 1.0, 0.5, -1.0];
    let target_logits: [f32; 4] = [1.5, 2.2, 0.2, 0.8];
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let db = to_bytes(&draft_logits);
    let tb = to_bytes(&target_logits);
    let q = s.full_distribution(&db).unwrap();
    let p = s.full_distribution(&tb).unwrap();
    let mut counts = [0usize; 4];
    let trials = 40_000;
    for _ in 0..trials {
        let did = s.sample_sparse(&q);
        let (tok0, _) = s.speculative_verify_dists(&q, did, &p, &p);
        counts[tok0 as usize] += 1;
    }
    for &(id, expected) in &p {
        let observed = counts[id] as f64 / trials as f64;
        assert!((observed - expected).abs() < 0.015, "id={id} obs={observed} exp={expected}");
    }
}

#[cfg(test)]
#[test]
fn speculative_nucleus_requires_a_proven_cutoff() {
    let vocab = 248_320;
    let sampler = Sampler::new(0.7, 0.95, Some(1));
    let mut data = vec![0u8; 9220];
    let mut raw = (-7.7f32).to_le_bytes().repeat(vocab);
    raw[..4].copy_from_slice(&0f32.to_le_bytes());
    for i in 0..1024u32 {
        let offset = 1024 + i as usize * 8;
        data[offset..offset+4].copy_from_slice(if i == 0 { &raw[..4] } else { &raw[4..8] });
        data[offset+4..offset+8].copy_from_slice(&i.to_le_bytes());
    }
    // The tail beyond 10 temperatures can contain most of the mass.
    let mass = 1.0 + (vocab-1) as f64 * (f64::from(-7.7f32)/0.7).exp();
    data[..8].copy_from_slice(&mass.to_le_bytes());
    assert!(sampler.certified_nucleus(&data, vocab).unwrap().is_none());
    let p = sampler.full_distribution(&raw).unwrap();
    assert_eq!(p.len(), 232_911);
    assert!((p[0].1 - 0.20449922).abs() < 1e-7);
    let flat = Sampler::new(1., 1., Some(1));
    assert!(flat.certified_nucleus(&data, vocab).unwrap().is_none());
    assert!(flat.full_distribution(&[0., -40.].map(f32::to_le_bytes).concat()).unwrap()[1].1 > 0.);
    data[1032..1036].copy_from_slice(&0f32.to_le_bytes());
    data[..8].copy_from_slice(&2f64.to_le_bytes());
    assert!(Sampler::new(1.,0.5,None).certified_nucleus(&data,vocab).unwrap().is_none());
    let fast = sampler.certified_nucleus(&data,vocab).unwrap().unwrap();
    assert_eq!(fast, sampler.full_distribution(&[0f32,0.,-40.].map(f32::to_le_bytes).concat()).unwrap());
}

#[cfg(test)]
#[test]
fn certified_full_accept_only_accepts_proven_draws() {
    let vocab = 202_048;
    let sampler = Sampler::new(0.7, 1.0, Some(1));
    let mut data = vec![0u8; 9220];
    // Token 7 has score 0.0 (max), all others have negligible weight -> total = 2.0, p(7) = 0.5.
    data[..8].copy_from_slice(&2.0f64.to_le_bytes());
    data[1024..1028].copy_from_slice(&0.0f32.to_le_bytes());
    data[1028..1032].copy_from_slice(&7u32.to_le_bytes());
    data[9216..9220].copy_from_slice(&0.0f32.to_le_bytes());
    assert_eq!(sampler.certified_full_accept(&data, vocab, 7, 0.25).unwrap(), Some(true));
    // Near boundary or above p(7) must defer to exact CPU full_distribution.
    assert_eq!(sampler.certified_full_accept(&data, vocab, 7, 0.5).unwrap(), None);
    assert_eq!(sampler.certified_full_accept(&data, vocab, 7, 0.499999999999).unwrap(), None);
    // Token not in top-1024 must defer.
    assert_eq!(sampler.certified_full_accept(&data, vocab, 9999, 0.0).unwrap(), None);
}

#[cfg(test)]
#[test]
fn coupled_batched_sampling_matches_m1_exact() {
    let rows: [[f32; 5]; 6] = [
        [2.4, 1.8, 0.5, -0.3, -1.2],
        [0.9, 2.7, 1.1, 0.2, -0.8],
        [1.5, 1.4, 2.2, 0.1, -0.5],
        [-0.2, 0.8, 1.9, 2.6, 0.3],
        [3.1, 0.4, 0.2, -0.1, -0.9],
        [0.6, 1.2, 1.8, 1.7, 2.1],
    ];
    for &(temp, top_p) in &[(0.7, 0.95), (1.0, 0.95), (1.0, 1.0)] {
        let mut s_m1 = Sampler::new(temp, top_p, Some(42));
        let mut s_batch = Sampler::new(temp, top_p, Some(42));
        let m1_toks: Vec<usize> = rows.iter().map(|r| s_m1.select(r)).collect();

        let mut got = Vec::new();
        let mut pos = 0usize;
        while pos < rows.len() {
            let chunk = (rows.len() - pos).min(4);
            let mut u_buf = [0.0f64; 4];
            s_batch.peek_uniforms(&mut u_buf[..chunk]);
            let mut used = 0usize;
            for i in 0..chunk {
                let tok = s_batch.select_with_draw(&rows[pos + i], u_buf[i]);
                got.push(tok);
                used += 1;
                // Simulate deterministic draft mismatch on odd positions.
                if i + 1 < chunk && tok != (pos + i) % 5 {
                    break;
                }
            }
            s_batch.advance_uniforms(used);
            pos += used;
        }
        assert_eq!(got, m1_toks, "temp={temp} top_p={top_p}");
        assert_eq!(s_batch.next_uniform(), s_m1.next_uniform());
    }
}
