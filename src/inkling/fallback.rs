use super::Result;
use std::collections::VecDeque;

const DEFAULT_WINDOW: usize = 12;
const DEFAULT_RATIO: f64 = 1.20;
const DEFAULT_SKIP: usize = 2;
const BUILTIN_D2_FAST_CALIBRATION: &str = include_str!("../../decode-d2-fallback-calibration.json");

/// Piecewise-linear width-one latency calibration. Clamp beyond measured positions.
pub(crate) struct FallbackPolicy {
    points: Vec<(usize,f64)>,
    recent: VecDeque<(f64,f64)>,
    window: usize,
    ratio: f64,
    skip_remaining: usize,
}
impl FallbackPolicy {
    pub(crate) fn calibrated(points:Vec<(usize,f64)>, window:usize, ratio:f64, skip:usize)->Result<Self>{
        if window==0 || !ratio.is_finite() || ratio<=0. || points.is_empty()
            || points.windows(2).any(|p|p[0].0>=p[1].0)
            || points.iter().any(|p|!p.1.is_finite() || p.1<=0.) {
            return Err("invalid width-one fallback calibration".into());
        }
        Ok(Self{points,recent:VecDeque::new(),window,ratio,skip_remaining:skip})
    }

    pub fn configured()->Result<Option<Self>> {
        match std::env::var("INKLING_SPEC_FALLBACK_D2").as_deref(){
            Err(std::env::VarError::NotPresent)|Ok("0")=>return Ok(None),
            Ok("1")=>{},
            _=>return Err("invalid INKLING_SPEC_FALLBACK_D2".into()),
        }
        let points: Vec<(usize, f64)> = match std::env::var_os("INKLING_SPEC_D2_PROFILE") {
            Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
            None => serde_json::from_str(BUILTIN_D2_FAST_CALIBRATION)?,
        };
        let window = match std::env::var("INKLING_SPEC_FALLBACK_WINDOW") {
            Err(std::env::VarError::NotPresent) => DEFAULT_WINDOW,
            Ok(v) => {
                let n: usize = v.parse().map_err(|_| "invalid INKLING_SPEC_FALLBACK_WINDOW")?;
                if n == 0 { return Err("INKLING_SPEC_FALLBACK_WINDOW must be positive".into()); }
                n
            }
            Err(_) => return Err("invalid INKLING_SPEC_FALLBACK_WINDOW".into()),
        };
        let ratio = match std::env::var("INKLING_SPEC_FALLBACK_RATIO") {
            Err(std::env::VarError::NotPresent) => DEFAULT_RATIO,
            Ok(v) => {
                let r: f64 = v.parse().map_err(|_| "invalid INKLING_SPEC_FALLBACK_RATIO")?;
                if !r.is_finite() || r <= 0.0 { return Err("INKLING_SPEC_FALLBACK_RATIO must be positive".into()); }
                r
            }
            Err(_) => return Err("invalid INKLING_SPEC_FALLBACK_RATIO".into()),
        };
        let skip = match std::env::var("INKLING_SPEC_FALLBACK_SKIP") {
            Err(std::env::VarError::NotPresent) => DEFAULT_SKIP,
            Ok(v) => v.parse().map_err(|_| "invalid INKLING_SPEC_FALLBACK_SKIP")?,
            Err(_) => return Err("invalid INKLING_SPEC_FALLBACK_SKIP".into()),
        };
        Ok(Some(Self::calibrated(points,window,ratio,skip)?))
    }
    fn baseline(&self,pos:usize)->f64 {
        let i=self.points.partition_point(|p|p.0<=pos);
        if i==0{return self.points[0].1;}
        let (lo,a)=self.points[i-1];
        let Some(&(hi,b))=self.points.get(i) else{return a};
        a+(b-a)*(pos-lo) as f64/(hi-lo) as f64
    }
    /// Only the initial, completely rejected proposal can bypass the rolling
    /// window. With a single emitted ID, require at least twice its serial cost.
    pub(crate) fn observe_early(&mut self, pos: usize, count: usize, ms: f64) -> bool {
        let immediate = self.skip_remaining == 0 && self.recent.is_empty()
            && count == 1 && ms >= 2.0 * self.baseline(pos);
        self.observe(pos, count, ms) || immediate
    }

    pub fn observe(&mut self,pos:usize,count:usize,ms:f64)->bool{
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            return false;
        }
        let expected=(pos..pos+count).map(|i|self.baseline(i)).sum();
        if self.recent.len()==self.window{self.recent.pop_front();}
        self.recent.push_back((ms,expected));
        self.recent.len()==self.window && self.recent.iter().map(|r|r.0).sum::<f64>() >=
            self.ratio*self.recent.iter().map(|r|r.1).sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn early_switch_requires_first_rejection_and_double_cost() {
        let policy = || FallbackPolicy::calibrated(vec![(0, 20.), (10, 30.)], 2, 1.10, 0).unwrap();
        assert!(policy().observe_early(10, 1, 60.));
        assert!(!policy().observe_early(10, 1, 59.));
        assert!(!policy().observe_early(10, 2, 150.));
        let mut p = policy();
        assert!(!p.observe_early(10, 8, 110.));
        assert!(!p.observe_early(18, 1, 100.));
        assert!(p.observe_early(19, 2, 108.));
    }

    #[test]
    fn early_switch_weights_two_rounds_by_emitted_tokens() {
        let mut p = FallbackPolicy::calibrated(vec![(0, 29.)], 2, 1.10, 0).unwrap();
        assert!(!p.observe_early(19, 4, 110.));
        assert!(p.observe_early(23, 2, 109.));
        let mut fast = FallbackPolicy::calibrated(vec![(0, 29.)], 2, 1.10, 0).unwrap();
        for step in 0..8 {
            assert!(!fast.observe_early(27 + step*8, 8, 110.));
        }
    }

    #[test]
    fn dense_rounds_switch_once_slow_but_keep_full_acceptance() {
        let mut slow=FallbackPolicy::calibrated(vec![(0,56.)],4,1.10,0).unwrap();
        let mut fast=FallbackPolicy::calibrated(vec![(0,56.)],4,1.10,0).unwrap();
        for (i,n) in [4,2,2,1].into_iter().enumerate() {
            assert_eq!(slow.observe(19+i*4,n,335.), i==3);
            assert!(!fast.observe(27+i*8,8,270.));
        }
        assert!(FallbackPolicy::calibrated(vec![(1,1.),(1,2.)],4,1.1,0).is_err());
    }

    #[test]
    fn weights_each_emitted_id_and_forgets_old_rounds() {
        let mut policy=FallbackPolicy{points:vec![(10,10.),(20,20.)],recent:Default::default(),window:4,ratio:1.10,skip_remaining:0};
        assert_eq!(policy.baseline(0),10.);
        assert_eq!(policy.baseline(15),15.);
        assert_eq!(policy.baseline(25),20.);
        assert!(!policy.observe(20,8,30.));
        for _ in 0..3 {assert!(!policy.observe(30,1,23.));}
        assert!(policy.observe(33,1,23.));
    }

    #[test]
    fn skips_warmup_and_resists_short_dips_before_falling_back() {
        let mut policy=FallbackPolicy{points:vec![(0,11.9),(1300,13.7)],recent:Default::default(),window:12,ratio:1.20,skip_remaining:2};
        // Slow graph capture warmup rounds must not trigger or pollute the window.
        assert!(!policy.observe(60, 1, 60.0));
        assert!(!policy.observe(61, 1, 55.0));
        // Brief 4-round dip followed by normal acceptance stays on D4.
        for i in 0..4 { assert!(!policy.observe(62 + i, 1, 26.0)); }
        for i in 0..8 { assert!(!policy.observe(66 + i * 3, 3, 26.0)); }
        // Sustained slow rounds on long context trigger D2 fallback (never in 1..4).
        let mut switched_at = None;
        for i in 0..12 {
            if policy.observe(1300 + i * 2, 2, 34.0) {
                switched_at = Some(i + 1);
                break;
            }
        }
        assert!(matches!(switched_at, Some(n) if n >= 8));
    }
}
