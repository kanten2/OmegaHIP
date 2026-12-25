use super::{ConvHistories, Result, Slot, Vector, speculative::DraftGenerator};
use crate::hip::{ParkedBatchHistory, Runtime, dflash::DraftRingSnapshot};
use std::time::Instant;

const DEFAULT_PROMPT_CACHE_SLOTS: usize = 4;
const MAX_PROMPT_CACHE_SLOTS: usize = 16;

pub(super) fn configured_prompt_cache_slots() -> Result<usize> {
    parse_prompt_cache_slots(std::env::var("INKLING_PROMPT_CACHE_SLOTS").ok().as_deref())
}

fn parse_prompt_cache_slots(raw: Option<&str>) -> Result<usize> {
    match raw {
        None => Ok(DEFAULT_PROMPT_CACHE_SLOTS),
        Some(value) => {
            let parsed = value
                .parse::<usize>()
                .map_err(|_| "INKLING_PROMPT_CACHE_SLOTS must be an integer in 1..=16")?;
            if (1..=MAX_PROMPT_CACHE_SLOTS).contains(&parsed) {
                Ok(parsed)
            } else {
                Err("INKLING_PROMPT_CACHE_SLOTS must be an integer in 1..=16".into())
            }
        }
    }
}

#[derive(Default)]
pub(super) struct PromptCache {
    pub(super) draft_epoch: Option<u64>,
    pub(super) mm_key: u64,
    pub(super) tokens: Vec<usize>,
    pub(super) slots: Vec<Slot>,
    pub(super) logits: Vector,
}

impl PromptCache {
    pub(super) fn reusable_prefix_len(&self, prompt: &[usize], mm_key: u64) -> usize {
        if self.mm_key == mm_key && !self.tokens.is_empty() && prompt.starts_with(&self.tokens) {
            self.tokens.len()
        } else {
            0
        }
    }
}

struct ActiveEntry {
    cache: PromptCache,
    hits: u64,
    last_used: u64,
}

struct ParkedSlot {
    batch_history: Option<ParkedBatchHistory>,
    conv: ConvHistories,
    keys: Vec<Vector>,
    values: Vec<Vector>,
}

struct ParkedEntry {
    mm_key: u64,
    tokens: Vec<usize>,
    logits: Vector,
    slots: Vec<ParkedSlot>,
    draft_ring: Option<DraftRingSnapshot>,
    hits: u64,
    last_used: u64,
}

impl ParkedEntry {
    fn reusable_prefix_len(&self, prompt: &[usize], mm_key: u64) -> usize {
        if self.mm_key == mm_key && !self.tokens.is_empty() && prompt.starts_with(&self.tokens) {
            self.tokens.len()
        } else {
            0
        }
    }
}

/// Multi-slot prompt KV cache keeping at most one slot resident in VRAM while
/// parking inactive slots in host RAM so auxiliary requests (such as title or
/// follow-up generation) do not evict active multi-turn conversations.
pub(super) struct PromptCachePool {
    max_slots: usize,
    clock: u64,
    active: Option<ActiveEntry>,
    parked: Vec<ParkedEntry>,
}

impl Default for PromptCachePool {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_PROMPT_CACHE_SLOTS)
    }
}

impl PromptCachePool {
    pub(super) fn configured() -> Result<Self> {
        Ok(Self::with_capacity(configured_prompt_cache_slots()?))
    }

    pub(super) fn with_capacity(max_slots: usize) -> Self {
        Self {
            max_slots: max_slots.clamp(1, MAX_PROMPT_CACHE_SLOTS),
            clock: 0,
            active: None,
            parked: Vec::new(),
        }
    }

    // Do not reuse the previous benchmark's prefill. Keep unrelated chats.
    pub(super) fn forget_benchmark(&mut self, prompt: &[usize]) {
        if self.active.as_ref().is_some_and(|entry| entry.cache.reusable_prefix_len(prompt, 0) > 0) {
            self.active = None;
        }
        self.parked.retain(|entry| entry.reusable_prefix_len(prompt, 0) == 0);
    }

    pub(super) fn checkout(
        &mut self,
        prompt: &[usize],
        gpu: Option<&Runtime>,
        draft: Option<&mut (dyn DraftGenerator + '_)>,
        current_epoch: u64,
        context: usize,
        require_draft: bool,
    ) -> Result<(PromptCache, usize, u64)> {
        self.checkout_mm(prompt, 0, gpu, draft, current_epoch, context, require_draft)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn checkout_mm(
        &mut self,
        prompt: &[usize],
        mm_key: u64,
        gpu: Option<&Runtime>,
        mut draft: Option<&mut (dyn DraftGenerator + '_)>,
        current_epoch: u64,
        context: usize,
        require_draft: bool,
    ) -> Result<(PromptCache, usize, u64)> {
        self.clock += 1;
        let active_match = self.active.as_ref().and_then(|entry| {
            let len = entry.cache.reusable_prefix_len(prompt, mm_key);
            if len == 0 {
                return None;
            }
            if require_draft {
                let draft_ok = entry.cache.draft_epoch == Some(current_epoch)
                    && draft.as_deref().is_some_and(|d| d.position() == len);
                if !draft_ok {
                    return None;
                }
            }
            Some(len)
        });

        let parked_match = self
            .parked
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| {
                let len = entry.reusable_prefix_len(prompt, mm_key);
                if len == 0 {
                    return None;
                }
                if require_draft {
                    let draft_ok = entry
                        .draft_ring
                        .as_ref()
                        .is_some_and(|snap| snap.len == len);
                    if !draft_ok {
                        return None;
                    }
                }
                Some((idx, len, entry.last_used))
            })
            .max_by_key(|&(_, len, last_used)| (len, last_used));

        match (active_match, parked_match) {
            (Some(active_len), Some((_, parked_len, _))) if active_len >= parked_len => {
                let active = self.active.take().unwrap();
                return Ok((active.cache, active_len, active.hits + 1));
            }
            (Some(active_len), None) => {
                let active = self.active.take().unwrap();
                return Ok((active.cache, active_len, active.hits + 1));
            }
            (_, Some((parked_idx, parked_len, _))) => {
                let t0 = Instant::now();
                let matched = self.parked.remove(parked_idx);
                self.park_active(gpu, draft.as_deref(), current_epoch)?;
                let restored = restore_entry(
                    matched,
                    gpu,
                    draft.as_deref_mut(),
                    current_epoch,
                    context,
                    require_draft,
                )?;
                if std::env::var_os("INKLING_PREFILL_TIMING").is_some() {
                    eprintln!(
                        "PROMPT_CACHE_RESTORE tokens={} ms={:.2} slots={}",
                        parked_len,
                        t0.elapsed().as_secs_f64() * 1000.0,
                        self.parked.len() + 1
                    );
                }
                return Ok((restored.0, parked_len, restored.1 + 1));
            }
            (None, None) => {}
        }

        if self.max_slots == 1 {
            self.active = None;
        } else {
            self.park_active(gpu, draft.as_deref(), current_epoch)?;
            while self.parked.len() >= self.max_slots {
                let victim = select_eviction_victim(&self.parked, self.clock, self.max_slots);
                self.parked.remove(victim);
            }
        }
        Ok((
            PromptCache {
                mm_key,
                slots: (0..48).map(|_| Slot::default()).collect(),
                ..Default::default()
            },
            0,
            0,
        ))
    }

    pub(super) fn checkin(&mut self, cache: PromptCache, hits: u64) {
        if cache.tokens.is_empty() {
            self.active = None;
            return;
        }
        self.active = Some(ActiveEntry {
            cache,
            hits,
            last_used: self.clock,
        });
    }

    fn park_active(
        &mut self,
        gpu: Option<&Runtime>,
        draft: Option<&(dyn DraftGenerator + '_)>,
        current_epoch: u64,
    ) -> Result<()> {
        let Some(prev) = self.active.take() else {
            return Ok(());
        };
        if self.max_slots <= 1 || prev.cache.tokens.is_empty() {
            return Ok(());
        }
        let parked = park_entry(prev, gpu, draft, current_epoch)?;
        self.parked.push(parked);
        Ok(())
    }
}

fn park_entry(
    mut entry: ActiveEntry,
    gpu: Option<&Runtime>,
    draft: Option<&(dyn DraftGenerator + '_)>,
    current_epoch: u64,
) -> Result<ParkedEntry> {
    let len = entry.cache.tokens.len();
    let draft_ring = match (gpu, draft) {
        (Some(rt), Some(d))
            if entry.cache.draft_epoch == Some(current_epoch) && d.position() == len =>
        {
            d.snapshot_state(rt)?
        }
        _ => None,
    };
    let mut parked_slots = Vec::with_capacity(entry.cache.slots.len());
    for mut slot in entry.cache.slots.drain(..) {
        let batch_history = if let Some(history) = slot.batch_history.take() {
            let rt = gpu.ok_or("missing HIP runtime while parking batch history")?;
            let parked = history.park_to_host(rt, len)?;
            drop(history);
            Some(parked)
        } else {
            if slot.device_prefix.is_some() || slot.layer_history.active() {
                if let Some(rt) = gpu {
                    slot.materialize_prefix(rt)?;
                }
            }
            None
        };
        parked_slots.push(ParkedSlot {
            batch_history,
            conv: slot.conv,
            keys: slot.keys,
            values: slot.values,
        });
    }
    Ok(ParkedEntry {
        mm_key: entry.cache.mm_key,
        tokens: entry.cache.tokens,
        logits: entry.cache.logits,
        slots: parked_slots,
        draft_ring,
        hits: entry.hits,
        last_used: entry.last_used,
    })
}

fn restore_entry(
    entry: ParkedEntry,
    gpu: Option<&Runtime>,
    draft: Option<&mut (dyn DraftGenerator + '_)>,
    current_epoch: u64,
    context: usize,
    require_draft: bool,
) -> Result<(PromptCache, u64)> {
    let mut restored_slots = Vec::with_capacity(entry.slots.len());
    for slot in entry.slots {
        let batch_history = if let Some(parked) = slot.batch_history {
            let rt = gpu.ok_or("missing HIP runtime while restoring batch history")?;
            Some(parked.restore_to_device(rt, context)?)
        } else {
            None
        };
        restored_slots.push(Slot {
            batch_history,
            layer_history: Default::default(),
            retained_decode_prefix: false,
            device_prefix: None,
            conv: slot.conv,
            keys: slot.keys,
            values: slot.values,
        });
    }
    let draft_epoch = if require_draft {
        let rt = gpu.ok_or("missing HIP runtime while restoring draft ring")?;
        let d = draft.ok_or("missing draft generator while restoring draft ring")?;
        let snap = entry
            .draft_ring
            .as_ref()
            .ok_or("missing parked draft ring snapshot")?;
        d.restore_state(rt, snap)?;
        Some(current_epoch)
    } else {
        None
    };
    Ok((
        PromptCache {
            draft_epoch,
            mm_key: entry.mm_key,
            tokens: entry.tokens,
            slots: restored_slots,
            logits: entry.logits,
        },
        entry.hits,
    ))
}

fn select_eviction_victim(parked: &[ParkedEntry], now: u64, max_slots: usize) -> usize {
    let stale_age = (max_slots as u64 * 4).max(12);
    // Evict lowest retention priority first:
    //   Tier 0: stale entries (not touched for > stale_age requests), oldest first
    //   Tier 1: never-reused entries (hits == 0), shortest first then oldest
    //   Tier 2: confirmed multi-turn conversations (hits > 0), least recently used
    parked
        .iter()
        .enumerate()
        .min_by_key(|&(_, entry)| {
            let stale = now.saturating_sub(entry.last_used) > stale_age;
            if stale {
                (0u8, 0usize, entry.last_used)
            } else if entry.hits == 0 {
                (1u8, entry.tokens.len(), entry.last_used)
            } else {
                (2u8, 0usize, entry.last_used)
            }
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_parked(len: usize, hits: u64, last_used: u64) -> ParkedEntry {
        ParkedEntry {
            mm_key: 0,
            tokens: (0..len).collect(),
            logits: Vec::new(),
            slots: Vec::new(),
            draft_ring: None,
            hits,
            last_used,
        }
    }

    #[test]
    fn parses_prompt_cache_slot_setting() {
        assert_eq!(parse_prompt_cache_slots(None).unwrap(), 4);
        assert_eq!(parse_prompt_cache_slots(Some("1")).unwrap(), 1);
        assert_eq!(parse_prompt_cache_slots(Some("2")).unwrap(), 2);
        assert_eq!(parse_prompt_cache_slots(Some("16")).unwrap(), 16);
        assert!(parse_prompt_cache_slots(Some("0")).is_err());
        assert!(parse_prompt_cache_slots(Some("17")).is_err());
        assert!(parse_prompt_cache_slots(Some("bad")).is_err());
    }

    #[test]
    fn protects_long_conversation_from_short_auxiliary_tasks() {
        let parked = vec![
            dummy_parked(1298, 0, 1),
            dummy_parked(180, 0, 2),
        ];
        assert_eq!(select_eviction_victim(&parked, 3, 2), 1);
    }

    #[test]
    fn protects_confirmed_multiturn_chat_even_against_longer_aux_prompts() {
        // Open WebUI title/tag prompts embed the full chat history, so they can be
        // longer than the earlier turn while remaining one-shot (hits == 0).
        let parked = vec![
            dummy_parked(1500, 1, 5),
            dummy_parked(1650, 0, 6),
            dummy_parked(1700, 0, 7),
        ];
        assert_eq!(select_eviction_victim(&parked, 8, 4), 1);
    }

    #[test]
    fn ages_out_stale_entries_and_uses_lru_among_confirmed_chats() {
        let stale_parked = vec![
            dummy_parked(2000, 5, 1),
            dummy_parked(150, 0, 20),
        ];
        assert_eq!(select_eviction_victim(&stale_parked, 22, 4), 0);

        let confirmed = vec![
            dummy_parked(1800, 3, 10),
            dummy_parked(400, 2, 12),
        ];
        assert_eq!(select_eviction_victim(&confirmed, 13, 3), 0);
    }

    #[test]
    fn pool_survives_interleaved_auxiliary_requests_when_multislot_enabled() {
        let make_cache = |tokens: Vec<usize>| PromptCache {
            draft_epoch: None,
            mm_key: 0,
            tokens,
            slots: Vec::new(),
            logits: vec![1.0],
        };

        let mut multi = PromptCachePool::with_capacity(2);
        let (_, r0, h0) = multi.checkout(&[1, 2, 3, 4, 5], None, None, 0, 2048, false).unwrap();
        assert_eq!(r0, 0);
        multi.checkin(make_cache(vec![1, 2, 3, 4, 5]), h0);

        // Two unrelated shorter auxiliary prompts arrive in a row.
        for aux in [vec![90, 91], vec![92, 93]] {
            let (_, r, h) = multi.checkout(&aux, None, None, 0, 2048, false).unwrap();
            assert_eq!(r, 0);
            multi.checkin(make_cache(aux), h);
        }

        // Main conversation follow-up still hits the cached 5-token prefix.
        let (cached, reuse, hits) = multi
            .checkout(&[1, 2, 3, 4, 5, 6, 7], None, None, 0, 2048, false)
            .unwrap();
        assert_eq!(reuse, 5);
        assert_eq!(hits, 1);
        assert_eq!(cached.tokens, vec![1, 2, 3, 4, 5]);

        // With single slot (max_slots = 1), one auxiliary prompt evicts the conversation.
        let mut single = PromptCachePool::with_capacity(1);
        let (_, _, h0) = single.checkout(&[1, 2, 3, 4, 5], None, None, 0, 2048, false).unwrap();
        single.checkin(make_cache(vec![1, 2, 3, 4, 5]), h0);
        let (_, _, h1) = single.checkout(&[90, 91], None, None, 0, 2048, false).unwrap();
        single.checkin(make_cache(vec![90, 91]), h1);
        let (_, reuse_single, _) = single
            .checkout(&[1, 2, 3, 4, 5, 6, 7], None, None, 0, 2048, false)
            .unwrap();
        assert_eq!(reuse_single, 0);
    }
}
