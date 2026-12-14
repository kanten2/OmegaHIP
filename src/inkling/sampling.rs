use std::hash::{BuildHasher, RandomState};

pub(crate) struct Sampler {
    temperature: f64,
    top_p: f64,
    state: u64,
    qwen_gpu: bool,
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
    pub(crate) fn greedy(&self) -> bool { self.temperature == 0. || self.top_p == 0. }
    pub(crate) fn new(temperature: f64, top_p: f64, seed: Option<i64>) -> Self {
        let state = seed.map_or_else(|| RandomState::new().hash_one(0u8), |s| s as u64);
        // At p=1 the CPU draws in vocabulary order, not score order.
        let qwen_gpu = temperature > 0. && top_p > 0. && top_p <= 1.
            && std::env::var("QWEN_GPU_SAMPLE").as_deref() != Ok("0");
        Self { temperature, top_p, state, qwen_gpu }
    }

    pub(crate) fn qwen_gpu(&self) -> bool {
        self.qwen_gpu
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
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        if self.greedy() {
            return best;
        }
        let max = f64::from(logits[best]);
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
        let mut draw = u * mass;
        for (id, weight) in candidates {
            if draw < weight {
                return id;
            }
            draw -= weight;
        }
        best
    }
}
