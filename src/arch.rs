//! Model-agnostic inference architecture contract (`ModelArch` & `CacheableState`).
//!
//! Each supported architecture (e.g. `Inkling2Arch`, and in Step 3 `QwenArch`) implements
//! `ModelArch` so the HTTP/SSE server, prompt cache pool, Auto-Config, and tokenizer
//! remain completely model-independent while each architecture retains full control over
//! HIP Graph replay and speculative decoding.
use std::error::Error;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Model-specific KV / recurrent state that can be parked into host RAM (0 VRAM)
/// when inactive and restored into VRAM when a multi-turn conversation resumes.
#[allow(dead_code)]
pub(crate) trait CacheableState: Sized {
    type Context<'a>;
    type Parked;

    fn token_len(&self) -> usize;
    fn park(&mut self, ctx: &mut Self::Context<'_>) -> Result<Self::Parked>;
    fn unpark(parked: Self::Parked, ctx: &mut Self::Context<'_>, context: usize) -> Result<Self>;
}

/// Model-agnostic generation parameters for a single chat completion request.
#[allow(dead_code)]
pub(crate) struct GenerateRequest<'a> {
    pub prompt_tokens: &'a [usize],
    pub max_tokens: usize,
    pub end_tokens: &'a [usize],
    pub temperature: f64,
    pub top_p: f64,
    pub seed: Option<i64>,
}

/// Unified interface implemented by every model family supported by the engine.
#[allow(dead_code)]
pub(crate) trait ModelArch {
    fn model_id(&self) -> &str;
    fn architecture(&self) -> &str;
    fn context_length(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn end_tokens(&self) -> &[usize];
}

#[allow(dead_code)]
struct GenericActiveEntry<S> {
    tokens: Vec<usize>,
    state: S,
    hits: u64,
    last_used: u64,
}

#[allow(dead_code)]
struct GenericParkedEntry<P> {
    tokens: Vec<usize>,
    parked: P,
    hits: u64,
    last_used: u64,
}

/// Model-agnostic multi-slot prompt KV cache keeping at most one slot resident in VRAM
/// while parking inactive slots in host RAM to protect multi-turn conversations from
/// short auxiliary requests (e.g. Open WebUI title/tag generation).
#[allow(dead_code)]
pub(crate) struct GenericCachePool<S: CacheableState> {
    max_slots: usize,
    clock: u64,
    active: Option<GenericActiveEntry<S>>,
    parked: Vec<GenericParkedEntry<S::Parked>>,
}

#[allow(dead_code)]
impl<S: CacheableState> GenericCachePool<S> {
    pub(crate) fn new(max_slots: usize) -> Self {
        Self {
            max_slots: max_slots.clamp(1, 16),
            clock: 0,
            active: None,
            parked: Vec::new(),
        }
    }

    pub(crate) fn checkout(
        &mut self,
        prompt: &[usize],
        ctx: &mut S::Context<'_>,
        context: usize,
    ) -> Result<Option<(S, Vec<usize>, usize, u64)>> {
        self.clock += 1;
        let active_len = self
            .active
            .as_ref()
            .filter(|e| !e.tokens.is_empty() && prompt.starts_with(&e.tokens))
            .map_or(0, |e| e.tokens.len());
        let parked_best = self
            .parked
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if !e.tokens.is_empty() && prompt.starts_with(&e.tokens) {
                    Some((i, e.tokens.len()))
                } else {
                    None
                }
            })
            .max_by_key(|&(_, len)| len);
        if active_len > 0 && active_len >= parked_best.map_or(0, |(_, l)| l) {
            let entry = self.active.take().unwrap();
            return Ok(Some((entry.state, entry.tokens, active_len, entry.hits)));
        }
        if let Some((idx, len)) = parked_best {
            self.park_active(ctx)?;
            let entry = self.parked.remove(idx);
            let state = S::unpark(entry.parked, ctx, context)?;
            return Ok(Some((state, entry.tokens, len, entry.hits)));
        }
        self.park_active(ctx)?;
        Ok(None)
    }

    pub(crate) fn checkin(&mut self, tokens: Vec<usize>, state: S, prev_hits: u64) {
        self.clock += 1;
        self.active = Some(GenericActiveEntry {
            tokens,
            state,
            hits: prev_hits + 1,
            last_used: self.clock,
        });
    }

    fn park_active(&mut self, ctx: &mut S::Context<'_>) -> Result<()> {
        let Some(mut entry) = self.active.take() else {
            return Ok(());
        };
        if self.max_slots <= 1 || entry.tokens.is_empty() {
            return Ok(());
        }
        let parked = entry.state.park(ctx)?;
        self.parked.push(GenericParkedEntry {
            tokens: entry.tokens,
            parked,
            hits: entry.hits,
            last_used: entry.last_used,
        });
        while self.parked.len() >= self.max_slots {
            // Prefer evicting single-use short auxiliary prompts before confirmed multi-turn chats.
            let victim = self
                .parked
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.hits > 1, e.tokens.len() >= 128, e.last_used))
                .map(|(i, _)| i)
                .unwrap();
            self.parked.remove(victim);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyState(Vec<usize>);
    impl CacheableState for DummyState {
        type Context<'a> = ();
        type Parked = Vec<usize>;
        fn token_len(&self) -> usize { self.0.len() }
        fn park(&mut self, _: &mut ()) -> Result<Vec<usize>> { Ok(std::mem::take(&mut self.0)) }
        fn unpark(parked: Vec<usize>, _: &mut (), _: usize) -> Result<Self> { Ok(Self(parked)) }
    }

    #[test]
    fn generic_cache_pool_protects_multiturn_chat_from_short_aux_requests() {
        let mut pool = GenericCachePool::<DummyState>::new(2);
        let long_chat: Vec<usize> = (1..=200).collect();
        assert!(pool.checkout(&long_chat, &mut (), 4096).unwrap().is_none());
        pool.checkin(long_chat.clone(), DummyState(long_chat.clone()), 0);
        // Short auxiliary request (e.g. title generation) parks the long chat without evicting it.
        let aux = vec![900, 901, 902];
        assert!(pool.checkout(&aux, &mut (), 4096).unwrap().is_none());
        pool.checkin(aux, DummyState(vec![900, 901, 902]), 0);
        // Next turn of long_chat hits the parked slot and restores all 200 tokens!
        let mut next_turn = long_chat.clone();
        next_turn.extend_from_slice(&[201, 202]);
        let hit = pool.checkout(&next_turn, &mut (), 4096).unwrap().unwrap();
        assert_eq!(hit.2, 200);
        assert_eq!(hit.0.token_len(), 200);
    }
}
