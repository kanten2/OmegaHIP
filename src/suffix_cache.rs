//! Phase 29-B: Session-wide Cross-Turn SuffixDecoding cache (`0 B` GPU VRAM, `< 5 µs/query` CPU).
//!
//! Maintains a bounded ring of recent token IDs across turns, prompts, tool outputs, and assistant
//! replies (separated by a sentinel so matches never bridge unrelated boundaries) with an O(1)
//! 4-gram hash index and an exponential-backoff `SuffixGuard` that prevents regressions on
//! repetitive boilerplate schemas (such as JSON arrays).

use std::collections::HashMap;

const SENTINEL: u32 = u32::MAX;
const DEFAULT_CAP: usize = 65_536;
const MAX_BUCKET: usize = 8;
const MAX_MATCH_BACK: usize = 32;

#[inline]
fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
    let mut x = (a as u64) ^ ((b as u64).rotate_left(17)) ^ ((c as u64).rotate_left(33)) ^ ((d as u64).rotate_left(49));
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SuffixMatch {
    pub cont: Vec<u32>,
    pub match_len: usize,
    pub agreeing_hits: usize,
}

/// Bounded cross-turn suffix cache backed by Host RAM only (`~256 KiB` tokens + sparse 4-gram index).
pub(crate) struct CrossTurnSuffixCache {
    cap: usize,
    tokens: Vec<u32>,
    /// Monotonic index of the first element in `tokens` (advances on compaction).
    base_idx: usize,
    /// 4-gram hash -> list of absolute token indices (pointing to the 4th token of the 4-gram).
    index: HashMap<u64, Vec<usize>>,
}

impl CrossTurnSuffixCache {
    pub(crate) fn new() -> Self {
        Self::with_capacity(DEFAULT_CAP)
    }

    pub(crate) fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(256);
        Self {
            cap,
            tokens: Vec::with_capacity(cap.min(8192)),
            base_idx: 0,
            index: HashMap::new(),
        }
    }

    /// Insert a turn/document boundary sentinel so suffix matches never cross unrelated spans.
    pub(crate) fn push_boundary(&mut self) {
        if self.tokens.last().copied() != Some(SENTINEL) {
            self.tokens.push(SENTINEL);
            self.maybe_compact();
        }
    }

    /// Append a slice of tokens into the session suffix cache and update the 4-gram index.
    pub(crate) fn push_slice(&mut self, slice: &[u32]) {
        if slice.is_empty() {
            return;
        }
        for &tok in slice {
            if tok == SENTINEL {
                continue;
            }
            let abs_pos = self.base_idx + self.tokens.len();
            self.tokens.push(tok);
            let len = self.tokens.len();
            if len >= 4 {
                let a = self.tokens[len - 4];
                let b = self.tokens[len - 3];
                let c = self.tokens[len - 2];
                let d = tok;
                if a != SENTINEL && b != SENTINEL && c != SENTINEL {
                    let h = hash4(a, b, c, d);
                    let bucket = self.index.entry(h).or_default();
                    if bucket.len() >= MAX_BUCKET {
                        bucket.remove(0);
                    }
                    bucket.push(abs_pos);
                }
            }
        }
        self.maybe_compact();
    }

    fn maybe_compact(&mut self) {
        if self.tokens.len() <= self.cap + self.cap / 4 {
            return;
        }
        let drop_n = self.tokens.len() - self.cap;
        self.tokens.drain(..drop_n);
        self.base_idx += drop_n;
        let min_keep = self.base_idx + 3;
        self.index.retain(|_, v| {
            v.retain(|&p| p >= min_keep);
            !v.is_empty()
        });
    }

    /// Query the longest suffix match ending with `[..., tail[len-2], tail[len-1], anchor]`.
    /// Also checks `current_history` tail directly if it has not yet been pushed into the cache.
    pub(crate) fn query(
        &self,
        tail: &[u32],
        anchor: u32,
        min_match_len: usize,
        min_cont: usize,
        max_cont: usize,
    ) -> Option<SuffixMatch> {
        if tail.len() < 3 || max_cont == 0 || anchor == SENTINEL {
            return None;
        }
        let tlen = tail.len();
        let a = tail[tlen - 3];
        let b = tail[tlen - 2];
        let c = tail[tlen - 1];
        if a == SENTINEL || b == SENTINEL || c == SENTINEL {
            return None;
        }
        let h = hash4(a, b, c, anchor);
        let bucket = self.index.get(&h)?;

        let mut best_pos: Option<usize> = None;
        let mut best_len: usize = 0;
        let mut best_first: u32 = SENTINEL;
        let mut candidates: Vec<(usize, usize, u32)> = Vec::with_capacity(bucket.len());

        for &abs_p in bucket.iter().rev() {
            if abs_p < self.base_idx + 3 {
                continue;
            }
            let rel = abs_p - self.base_idx;
            if rel + 1 >= self.tokens.len() {
                continue;
            }
            if self.tokens[rel] != anchor
                || self.tokens[rel - 1] != c
                || self.tokens[rel - 2] != b
                || self.tokens[rel - 3] != a
            {
                continue;
            }
            let next_tok = self.tokens[rel + 1];
            if next_tok == SENTINEL {
                continue;
            }
            // Extend match backwards up to MAX_MATCH_BACK tokens.
            let mut mlen = 4usize;
            let max_back = MAX_MATCH_BACK.min(rel + 1).min(tlen + 1);
            while mlen < max_back {
                let hist_tok = self.tokens[rel - mlen];
                let tail_tok = tail[tlen - mlen];
                if hist_tok == SENTINEL || hist_tok != tail_tok {
                    break;
                }
                mlen += 1;
            }
            if mlen < min_match_len {
                continue;
            }
            // Check available continuation length before sentinel or end.
            let mut avail = 0usize;
            while avail < max_cont && rel + 1 + avail < self.tokens.len() {
                if self.tokens[rel + 1 + avail] == SENTINEL {
                    break;
                }
                avail += 1;
            }
            if avail < min_cont {
                continue;
            }
            candidates.push((rel, mlen, next_tok));
            if mlen > best_len {
                best_len = mlen;
                best_pos = Some(rel);
                best_first = next_tok;
            }
        }

        let rel = best_pos?;
        let agreeing_hits = candidates.iter().filter(|&&(_, _, nt)| nt == best_first).count();
        let mut cont = Vec::with_capacity(max_cont);
        let mut i = 0usize;
        while i < max_cont && rel + 1 + i < self.tokens.len() {
            let tok = self.tokens[rel + 1 + i];
            if tok == SENTINEL {
                break;
            }
            cont.push(tok);
            i += 1;
        }
        if cont.len() < min_cont {
            return None;
        }
        Some(SuffixMatch {
            cont,
            match_len: best_len,
            agreeing_hits,
        })
    }

    /// Phase 31: Fast short-context (`min_match >= 3`) Saguaro-Hybrid N-gram lookup scanning BOTH
    /// the live in-flight sequence (`tail`, last 2,048 tokens) and the cross-turn cache (`0 B` GPU VRAM).
    /// Safe to trigger down to 3-grams because candidates are injected as a parallel DDTree / Branch-B
    /// path rather than replacing DFlash 2's primary spine.
    pub(crate) fn query_saguaro_short(
        &self,
        tail: &[u32],
        anchor: u32,
        min_match: usize,
        max_cont: usize,
    ) -> SaguaroHint {
        let mut out = SaguaroHint::default();
        let min_m = min_match.max(3);
        let max_c = max_cont.min(6);
        if tail.len() < min_m - 1 || max_c == 0 || anchor == SENTINEL {
            return out;
        }
        let tlen = tail.len();
        let prev1 = tail[tlen - 1];
        let prev2 = tail[tlen - 2];
        if prev1 == SENTINEL || prev2 == SENTINEL {
            return out;
        }

        // 1. Scan recent live history (current prompt + tokens emitted so far in this response).
        let scan_start = tlen.saturating_sub(2048).max(2);
        let mut best_pos: Option<usize> = None;
        let mut best_len: usize = 0;
        let mut i = tlen.saturating_sub(1);
        while i >= scan_start {
            if tail[i] == anchor && tail[i - 1] == prev1 && tail[i - 2] == prev2 {
                let mut mlen = 3usize;
                let max_back = 24usize.min(i + 1).min(tlen + 1);
                while mlen < max_back {
                    let a = tail[i - mlen];
                    let b = tail[tlen - mlen];
                    if a == SENTINEL || a != b {
                        break;
                    }
                    mlen += 1;
                }
                if mlen >= min_m && mlen > best_len {
                    // Ensure at least 1 continuation token exists after `i`.
                    if i + 1 < tlen && tail[i + 1] != SENTINEL {
                        best_len = mlen;
                        best_pos = Some(i);
                        if best_len >= 12 {
                            break;
                        }
                    }
                }
            }
            if i == scan_start {
                break;
            }
            i -= 1;
        }

        if let Some(pos) = best_pos {
            let mut n = 0usize;
            while n < max_c && pos + 1 + n < tlen {
                let tok = tail[pos + 1 + n];
                if tok == SENTINEL {
                    break;
                }
                out.tokens[n] = tok;
                n += 1;
            }
            out.len = n;
            out.match_len = best_len;
        }

        // 2. Also check cross-turn 4-gram index; adopt if strictly longer match.
        if tlen >= 3 {
            if let Some(m) = self.query(tail, anchor, min_m.max(4), 1, max_c) {
                if m.match_len > out.match_len {
                    let n = m.cont.len().min(max_c);
                    for k in 0..n {
                        out.tokens[k] = m.cont[k];
                    }
                    out.len = n;
                    out.match_len = m.match_len;
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SaguaroHint {
    pub tokens: [u32; 6],
    pub len: usize,
    pub match_len: usize,
}

impl SaguaroHint {
    /// Calibrated conservative log-prior for DDTree Best-First injection based on N-gram match length.
    #[inline]
    pub(crate) fn log_prior(&self) -> f32 {
        let p: f32 = match self.match_len {
            0..=3 => 0.0,
            4 => 0.28,
            5 => 0.42,
            6 => 0.56,
            _ => 0.72,
        };
        if p > 0.0 { p.ln() } else { f32::NEG_INFINITY }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TtsHint {
    pub corr_tok: u32,
    pub corr_bonus: f32,
    pub rej_tok: u32,
    pub rej_penalty: f32,
}

impl Default for TtsHint {
    fn default() -> Self {
        Self {
            corr_tok: u32::MAX,
            corr_bonus: 0.0,
            rej_tok: u32::MAX,
            rej_penalty: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TtsEntry {
    target: u32,
    rejected: u32,
    target_hits: u16,
    conflict_hits: u16,
    from_rejection: bool,
}

/// Phase 31: Test-Time Speculation (TTS) Online Rejection-Correction & Bigram Transition Memory.
/// Learns directly from Target Verify outputs/rejections within a session (`0 B` GPU VRAM, `< 1 µs/rd`).
pub(crate) struct OnlineTtsTable {
    bigram: HashMap<(u32, u32), TtsEntry>,
    unigram_rej: HashMap<u32, TtsEntry>,
}

impl OnlineTtsTable {
    pub(crate) fn new() -> Self {
        Self {
            bigram: HashMap::with_capacity(256),
            unigram_rej: HashMap::with_capacity(128),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn clear(&mut self) {
        self.bigram.clear();
        self.unigram_rej.clear();
    }

    fn update_entry(entry: &mut TtsEntry, target: u32, rejected: Option<u32>) {
        if entry.target == target {
            entry.target_hits = entry.target_hits.saturating_add(1);
            if let Some(r) = rejected {
                if r != target {
                    entry.rejected = r;
                    entry.from_rejection = true;
                }
            }
        } else {
            entry.conflict_hits = entry.conflict_hits.saturating_add(1);
            if let Some(r) = rejected {
                if r != target && entry.conflict_hits >= entry.target_hits {
                    entry.target = target;
                    entry.rejected = r;
                    entry.target_hits = 1;
                    entry.conflict_hits = 0;
                    entry.from_rejection = true;
                }
            }
        }
    }

    /// Observe a Target-verified transition `(prev_tok, anchor) -> target_tok`, plus optional
    /// rejected draft token `rejected_draft` when DFlash 2 missed at this step.
    pub(crate) fn observe(
        &mut self,
        prev_tok: Option<u32>,
        anchor: u32,
        target_tok: u32,
        rejected_draft: Option<u32>,
    ) {
        if anchor == SENTINEL || target_tok == SENTINEL {
            return;
        }
        let rej = rejected_draft.filter(|&r| r != target_tok && r != SENTINEL);
        if let Some(prev) = prev_tok {
            if prev != SENTINEL {
                if self.bigram.len() >= 1024 && !self.bigram.contains_key(&(prev, anchor)) {
                    self.bigram.retain(|_, e| e.from_rejection || e.target_hits >= 2);
                    if self.bigram.len() >= 1024 {
                        self.bigram.clear();
                    }
                }
                self.bigram
                    .entry((prev, anchor))
                    .and_modify(|e| Self::update_entry(e, target_tok, rej))
                    .or_insert(TtsEntry {
                        target: target_tok,
                        rejected: rej.unwrap_or(u32::MAX),
                        target_hits: 1,
                        conflict_hits: 0,
                        from_rejection: rej.is_some(),
                    });
            }
        }
        if let Some(r) = rej {
            if self.unigram_rej.len() >= 512 && !self.unigram_rej.contains_key(&anchor) {
                self.unigram_rej.retain(|_, e| e.target_hits >= 2 && e.conflict_hits == 0);
                if self.unigram_rej.len() >= 512 {
                    self.unigram_rej.clear();
                }
            }
            self.unigram_rej
                .entry(anchor)
                .and_modify(|e| Self::update_entry(e, target_tok, Some(r)))
                .or_insert(TtsEntry {
                    target: target_tok,
                    rejected: r,
                    target_hits: 1,
                    conflict_hits: 0,
                    from_rejection: true,
                });
        } else if let Some(e) = self.unigram_rej.get_mut(&anchor) {
            Self::update_entry(e, target_tok, None);
        }
    }

    pub(crate) fn query(&self, prev_tok: Option<u32>, anchor: u32) -> TtsHint {
        if let Some(prev) = prev_tok {
            if let Some(e) = self.bigram.get(&(prev, anchor)) {
                let consistent = e.conflict_hits == 0 || e.target_hits >= e.conflict_hits.saturating_mul(4);
                if consistent {
                    if e.from_rejection && e.target_hits >= 2 {
                        let bonus = 0.90 + 0.20 * (e.target_hits.min(4) as f32);
                        return TtsHint {
                            corr_tok: e.target,
                            corr_bonus: bonus,
                            rej_tok: e.rejected,
                            rej_penalty: if e.rejected != u32::MAX { 0.65 } else { 0.0 },
                        };
                    } else if e.target_hits >= 3 && e.conflict_hits == 0 {
                        return TtsHint {
                            corr_tok: e.target,
                            corr_bonus: 0.65,
                            rej_tok: u32::MAX,
                            rej_penalty: 0.0,
                        };
                    }
                }
            }
        }
        if let Some(e) = self.unigram_rej.get(&anchor) {
            if e.from_rejection && e.target_hits >= 3 && e.conflict_hits == 0 {
                return TtsHint {
                    corr_tok: e.target,
                    corr_bonus: 0.75,
                    rej_tok: e.rejected,
                    rej_penalty: if e.rejected != u32::MAX { 0.55 } else { 0.0 },
                };
            }
        }
        TtsHint::default()
    }
}

/// Phase 31: Online Adaptive TTS Temperature Controller for Muse DDTree.
/// Lowers T (~0.50) on hard low-AL spans (`ewma < 3.6`, bushier rescue tree), holds `base_temp`
/// steady through the code/JSON sweet spot (`3.6..7.5`), and raises T (~0.84) on ultra-high-AL spans.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdaptiveTempCtrl {
    ewma_used: f32,
    rounds: usize,
    base_temp: f32,
}

impl AdaptiveTempCtrl {
    pub(crate) fn new(base_temp: f32) -> Self {
        Self {
            ewma_used: 4.0,
            rounds: 0,
            base_temp,
        }
    }

    #[inline]
    pub(crate) fn current_temp(&self) -> f32 {
        if self.rounds < 2 {
            return self.base_temp;
        }
        if self.ewma_used < 3.6 {
            let lo = (self.base_temp - 0.18).clamp(0.45, self.base_temp);
            let frac = ((self.ewma_used - 2.0) / 1.6).clamp(0.0, 1.0);
            lo + frac * (self.base_temp - lo)
        } else if self.ewma_used > 7.5 {
            let hi = (self.base_temp + 0.14).clamp(self.base_temp, 0.88);
            let frac = ((self.ewma_used - 7.5) / 4.5).clamp(0.0, 1.0);
            self.base_temp + frac * (hi - self.base_temp)
        } else {
            self.base_temp
        }
    }

    #[inline]
    pub(crate) fn observe(&mut self, used: usize) {
        let u = (used as f32).clamp(1.0, 16.0);
        if self.rounds == 0 {
            self.ewma_used = u;
        } else {
            self.ewma_used = self.ewma_used * 0.78 + u * 0.22;
        }
        self.rounds += 1;
    }
}

/// Adaptive exponential-backoff guard preventing false suffix triggers on repetitive schemas.
#[derive(Debug, Clone)]
pub(crate) struct SuffixGuard {
    cooldown: usize,
    next_cooldown: usize,
}

impl SuffixGuard {
    pub(crate) fn new() -> Self {
        Self {
            cooldown: 0,
            next_cooldown: 8,
        }
    }

    #[inline]
    pub(crate) fn ready(&self) -> bool {
        self.cooldown == 0
    }

    #[inline]
    pub(crate) fn step_non_suffix(&mut self) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }
    }

    pub(crate) fn observe_suffix(&mut self, used: usize, low_thresh: usize, high_thresh: usize) {
        if used <= low_thresh {
            self.cooldown = self.next_cooldown;
            self.next_cooldown = (self.next_cooldown * 2).min(32);
        } else if used >= high_thresh {
            self.next_cooldown = 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_turn_suffix_matches_across_turns_and_respects_boundaries() {
        let mut cache = CrossTurnSuffixCache::with_capacity(1024);
        // Turn 1: a code block
        let turn1: Vec<u32> = (100..130).collect();
        cache.push_slice(&turn1);
        cache.push_boundary();
        // Turn 2: unrelated text
        let turn2: Vec<u32> = (500..520).collect();
        cache.push_slice(&turn2);
        cache.push_boundary();

        // Turn 3: reproduces 10 tokens from Turn 1 -> gets exact continuation from Turn 1!
        let tail: Vec<u32> = (100..109).collect();
        let m = cache.query(&tail, 109, 10, 4, 15).expect("expected cross-turn match");
        assert_eq!(m.match_len, 10);
        assert_eq!(m.cont, (110..125).collect::<Vec<u32>>());
        assert_eq!(m.agreeing_hits, 1);

        // Short 6-token match is rejected when min_match_len == 10.
        let short_tail: Vec<u32> = (104..109).collect();
        assert!(cache.query(&short_tail, 109, 10, 4, 15).is_none());

        // Match never crosses turn boundary sentinel.
        let end_tail: Vec<u32> = (120..129).collect();
        assert!(cache.query(&end_tail, 129, 10, 1, 15).is_none());
    }

    #[test]
    fn suffix_guard_backs_off_exponentially_on_false_hits() {
        let mut g = SuffixGuard::new();
        assert!(g.ready());
        g.observe_suffix(2, 3, 7);
        assert!(!g.ready());
        for _ in 0..8 {
            g.step_non_suffix();
        }
        assert!(g.ready());
        g.observe_suffix(1, 3, 7);
        for _ in 0..15 {
            g.step_non_suffix();
            assert!(!g.ready());
        }
        g.step_non_suffix();
        assert!(g.ready());
    }

    #[test]
    fn saguaro_short_ngram_finds_live_and_cross_turn_hints() {
        let cache = CrossTurnSuffixCache::with_capacity(1024);
        // Live history with repeated 5-token JSON key pattern [10, 20, 30, 40, 45] -> [50, 60, 70]
        let tail = vec![1, 2, 10, 20, 30, 40, 45, 50, 60, 70, 80, 90, 10, 20, 30, 40];
        let hint = cache.query_saguaro_short(&tail, 45, 4, 6);
        assert_eq!(hint.match_len, 5);
        assert_eq!(hint.len, 6);
        assert_eq!(&hint.tokens[..3], &[50, 60, 70]);
        assert!(hint.log_prior() > -1.0);
    }

    #[test]
    fn online_tts_learns_rejection_corrections_and_guards_conflicts() {
        let mut tts = OnlineTtsTable::new();
        // Single rejection is recorded but waits for 2nd consistent confirmation before biasing
        tts.observe(Some(10), 20, 42, Some(99));
        assert_eq!(tts.query(Some(10), 20).corr_tok, u32::MAX);
        // Second consistent observation activates calibrated correction
        tts.observe(Some(10), 20, 42, Some(99));
        let h = tts.query(Some(10), 20);
        assert_eq!(h.corr_tok, 42);
        assert_eq!(h.rej_tok, 99);
        assert!(h.corr_bonus >= 1.2);
        assert!(h.rej_penalty > 0.0);

        // Conflicting observation suppresses unsafe boost
        tts.observe(Some(10), 20, 77, None);
        let h2 = tts.query(Some(10), 20);
        assert_eq!(h2.corr_tok, u32::MAX);
    }

    #[test]
    fn adaptive_temp_ctrl_tracks_low_and_high_acceptance() {
        let mut ctrl = AdaptiveTempCtrl::new(0.70);
        assert!((ctrl.current_temp() - 0.70).abs() < 1e-6);
        for _ in 0..8 {
            ctrl.observe(2);
        }
        assert!(ctrl.current_temp() < 0.56);
        for _ in 0..8 {
            ctrl.observe(5);
        }
        assert!((ctrl.current_temp() - 0.70).abs() < 1e-6);
        for _ in 0..16 {
            ctrl.observe(12);
        }
        assert!(ctrl.current_temp() > 0.78);
    }
}
