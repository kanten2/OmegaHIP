//! Block-shared fixed-grid Radix Prefix Tree for Host-RAM KV & recurrent checkpoints.
//!
//! Design invariants for 0-bit exactness:
//! - Every node covers exactly `stride` tokens (`[(depth-1)*stride .. depth*stride]`), where
//!   `stride` is a positive multiple of both the prefill batch width and the QSA pool stride (4).
//! - Shared prefixes are deduplicated across branches: branching after 32K common tokens shares
//!   all 16 prefix blocks once in Host RAM while storing only divergent tail blocks per branch.
//! - Lookups verify exact token equality (zero hash-collision risk) and always leave at least one
//!   trailing prompt token unevaluated (`match_len < prompt.len()`).
//! - Eviction removes only leaf nodes (`children == 0`) by least-recently-used timestamp,
//!   preserving tree integrity and allowing callers to protect an in-flight restore path.

use std::collections::{HashMap, HashSet};

pub(crate) const ROOT_NODE: u64 = 0;

/// Compute the aligned radix block stride (multiple of `chunk_width` and `4`),
/// or `0` if disabled (`requested == 0` or `chunk_width == 0`).
pub(crate) fn align_stride(requested: usize, chunk_width: usize) -> usize {
    if requested == 0 || chunk_width == 0 {
        return 0;
    }
    let unit = lcm(chunk_width, 4);
    let aligned = requested.div_ceil(unit).saturating_mul(unit);
    aligned.max(unit)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

/// Fast deterministic 64-bit hash for block-key bucketing (always followed by exact slice compare).
fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
        h ^= h >> 31;
    }
    h ^= (tokens.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    h
}

pub(crate) struct RadixNode {
    pub id: u64,
    pub parent: u64,
    /// 1-indexed block depth: this node covers tokens `[(depth-1)*stride .. depth*stride]`.
    pub depth: usize,
    pub tokens: Vec<u32>,
    hash: u64,
    /// Contiguous Host-RAM delta KV/Indexer slices covering ONLY this block's token range.
    pub kv_delta: Vec<u8>,
    /// Per-region byte lengths packed in `kv_delta`.
    pub kv_lens: Vec<usize>,
    /// Full mutable recurrent state snapshot at `pos = depth * stride`.
    pub end_mutable: Vec<u8>,
    children: usize,
    last_used: u64,
    pub hits: u64,
}

impl RadixNode {
    pub(crate) fn bytes(&self) -> usize {
        self.kv_delta.len() + self.end_mutable.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RadixMatch {
    /// Ordered root-to-deepest node IDs (`path.len() * stride == match_len`).
    pub path: Vec<u64>,
    pub match_len: usize,
}

pub(crate) struct RadixPrefixTree {
    stride: usize,
    next_id: u64,
    clock: u64,
    nodes: HashMap<u64, RadixNode>,
    /// `(parent_id, block_hash) -> candidate node IDs` (exact token match resolves collisions).
    index: HashMap<(u64, u64), Vec<u64>>,
    total_bytes: usize,
}

impl RadixPrefixTree {
    pub(crate) fn new(stride: usize) -> Self {
        Self {
            stride,
            next_id: 1,
            clock: 0,
            nodes: HashMap::new(),
            index: HashMap::new(),
            total_bytes: 0,
        }
    }

    #[inline]
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub(crate) fn enabled(&self) -> bool {
        self.stride > 0
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub(crate) fn get(&self, id: u64) -> Option<&RadixNode> {
        self.nodes.get(&id)
    }

    /// Look up an existing child block under `parent` with exact token equality.
    pub(crate) fn find_child(&self, parent: u64, block_tokens: &[u32]) -> Option<u64> {
        if self.stride == 0 || block_tokens.len() != self.stride {
            return None;
        }
        let h = hash_tokens(block_tokens);
        let bucket = self.index.get(&(parent, h))?;
        for &id in bucket {
            if let Some(node) = self.nodes.get(&id) {
                if node.tokens.as_slice() == block_tokens {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Touch a node (and optionally refresh its recency) when traversed during prefill.
    pub(crate) fn touch(&mut self, id: u64) {
        self.clock += 1;
        let now = self.clock;
        if let Some(node) = self.nodes.get_mut(&id) {
            node.last_used = now;
        }
    }

    /// Resolve the deepest node ID matching `prefix_tokens` (length must be a multiple of `stride`).
    /// Returns `Some(ROOT_NODE)` for an empty prefix, or `None` if any block is missing.
    pub(crate) fn resolve_exact_prefix(&self, prefix_tokens: &[u32]) -> Option<u64> {
        if self.stride == 0 || prefix_tokens.len() % self.stride != 0 {
            return None;
        }
        let mut cur = ROOT_NODE;
        for chunk in prefix_tokens.chunks_exact(self.stride) {
            cur = self.find_child(cur, chunk)?;
        }
        Some(cur)
    }

    /// Find the longest aligned block prefix of `prompt` that leaves at least one fresh
    /// token at the tail (`match_len < prompt.len()`). Refreshes LRU along the matched path.
    pub(crate) fn find_longest_prefix(&mut self, prompt: &[u32]) -> Option<RadixMatch> {
        if self.stride == 0 || prompt.len() <= self.stride {
            return None;
        }
        let max_blocks = (prompt.len() - 1) / self.stride;
        let mut path = Vec::with_capacity(max_blocks);
        let mut cur = ROOT_NODE;
        for b in 0..max_blocks {
            let start = b * self.stride;
            let block = &prompt[start..start + self.stride];
            let Some(next) = self.find_child(cur, block) else {
                break;
            };
            path.push(next);
            cur = next;
        }
        if path.is_empty() {
            return None;
        }
        self.clock += 1;
        let now = self.clock;
        for &id in &path {
            if let Some(node) = self.nodes.get_mut(&id) {
                node.last_used = now;
            }
        }
        if let Some(&leaf) = path.last() {
            if let Some(node) = self.nodes.get_mut(&leaf) {
                node.hits = node.hits.saturating_add(1);
            }
        }
        let match_len = path.len() * self.stride;
        Some(RadixMatch { path, match_len })
    }

    /// Insert a new block under `parent`, returning its node ID.
    /// If an identical `(parent, tokens)` block already exists, refreshes and returns its ID.
    pub(crate) fn insert_block(
        &mut self,
        parent: u64,
        tokens: Vec<u32>,
        kv_delta: Vec<u8>,
        kv_lens: Vec<usize>,
        end_mutable: Vec<u8>,
    ) -> Option<u64> {
        if self.stride == 0 || tokens.len() != self.stride {
            return None;
        }
        if let Some(existing) = self.find_child(parent, &tokens) {
            self.touch(existing);
            return Some(existing);
        }
        let depth = if parent == ROOT_NODE {
            1
        } else {
            self.nodes.get(&parent)?.depth + 1
        };
        let id = self.next_id;
        self.next_id += 1;
        self.clock += 1;
        let h = hash_tokens(&tokens);
        let bytes = kv_delta.len() + end_mutable.len();
        let node = RadixNode {
            id,
            parent,
            depth,
            tokens,
            hash: h,
            kv_delta,
            kv_lens,
            end_mutable,
            children: 0,
            last_used: self.clock,
            hits: 0,
        };
        if parent != ROOT_NODE {
            if let Some(p) = self.nodes.get_mut(&parent) {
                p.children += 1;
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.index.entry((parent, h)).or_default().push(id);
        self.nodes.insert(id, node);
        Some(id)
    }

    /// Evict the least-recently-used leaf node not in `protected`, returning freed bytes (0 if none).
    pub(crate) fn evict_oldest_leaf(&mut self, protected: &HashSet<u64>) -> usize {
        let victim = self
            .nodes
            .values()
            .filter(|n| n.children == 0 && !protected.contains(&n.id))
            .min_by_key(|n| (n.last_used, std::cmp::Reverse(n.depth)))
            .map(|n| n.id);
        let Some(vid) = victim else {
            return 0;
        };
        self.remove_leaf(vid)
    }

    fn remove_leaf(&mut self, id: u64) -> usize {
        let Some(node) = self.nodes.remove(&id) else {
            return 0;
        };
        debug_assert_eq!(node.children, 0);
        let freed = node.bytes();
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        if node.parent != ROOT_NODE {
            if let Some(p) = self.nodes.get_mut(&node.parent) {
                p.children = p.children.saturating_sub(1);
            }
        }
        let key = (node.parent, node.hash);
        if let Some(bucket) = self.index.get_mut(&key) {
            bucket.retain(|&x| x != id);
            if bucket.is_empty() {
                self.index.remove(&key);
            }
        }
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_block(seed: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| seed * 10_000 + i).collect()
    }

    #[test]
    fn align_stride_respects_chunk_and_qsa_pool() {
        assert_eq!(align_stride(0, 512), 0);
        assert_eq!(align_stride(2048, 0), 0);
        assert_eq!(align_stride(2048, 512), 2048);
        assert_eq!(align_stride(2048, 128), 2048);
        assert_eq!(align_stride(2048, 1024), 2048);
        assert_eq!(align_stride(1500, 512), 1536);
        assert_eq!(align_stride(1600, 512), 2048);
        assert_eq!(align_stride(512, 512), 512);
        assert_eq!(align_stride(100, 128), 128);
        // Non-multiple-of-4 chunk width gets lifted to lcm(width, 4).
        assert_eq!(align_stride(10, 6), 12);
    }

    #[test]
    fn shared_prefix_blocks_deduplicate_across_branches() {
        let mut tree = RadixPrefixTree::new(4);
        let b0 = mk_block(1, 4);
        let b1 = mk_block(2, 4);
        let b2_a = mk_block(3, 4);
        let b2_b = mk_block(4, 4);

        let n0 = tree.insert_block(ROOT_NODE, b0.clone(), vec![1; 40], vec![40], vec![2; 60]).unwrap();
        let n1 = tree.insert_block(n0, b1.clone(), vec![1; 40], vec![40], vec![2; 60]).unwrap();
        let na = tree.insert_block(n1, b2_a.clone(), vec![1; 40], vec![40], vec![2; 60]).unwrap();
        let nb = tree.insert_block(n1, b2_b.clone(), vec![1; 40], vec![40], vec![2; 60]).unwrap();

        // Re-inserting shared blocks deduplicates with zero extra bytes.
        assert_eq!(tree.insert_block(ROOT_NODE, b0.clone(), vec![9; 40], vec![40], vec![9; 60]), Some(n0));
        assert_eq!(tree.len(), 4);
        assert_eq!(tree.total_bytes(), 400);

        // Query branching off b0+b1+b2_b with 1 trailing token hits all 3 blocks (12 tokens).
        let mut q_b = Vec::new();
        q_b.extend_from_slice(&b0);
        q_b.extend_from_slice(&b1);
        q_b.extend_from_slice(&b2_b);
        q_b.push(999_999);
        let m_b = tree.find_longest_prefix(&q_b).unwrap();
        assert_eq!(m_b.match_len, 12);
        assert_eq!(m_b.path, vec![n0, n1, nb]);

        // Exact block-length prompt must leave at least 1 fresh tail token -> matches 2 blocks (8 tokens).
        let mut q_exact = Vec::new();
        q_exact.extend_from_slice(&b0);
        q_exact.extend_from_slice(&b1);
        q_exact.extend_from_slice(&b2_a);
        let m_exact = tree.find_longest_prefix(&q_exact).unwrap();
        assert_eq!(m_exact.match_len, 8);
        assert_eq!(m_exact.path, vec![n0, n1]);

        // Novel branch after b0+b1 reuses n0+n1 (8 tokens).
        let mut q_c = Vec::new();
        q_c.extend_from_slice(&b0);
        q_c.extend_from_slice(&b1);
        q_c.extend_from_slice(&mk_block(9, 4));
        q_c.push(42);
        let m_c = tree.find_longest_prefix(&q_c).unwrap();
        assert_eq!(m_c.match_len, 8);
        assert_eq!(m_c.path, vec![n0, n1]);
        assert_ne!(na, nb);
    }

    #[test]
    fn leaf_only_lru_eviction_preserves_ancestors_and_protected_path() {
        let mut tree = RadixPrefixTree::new(4);
        let n0 = tree.insert_block(ROOT_NODE, mk_block(1, 4), vec![0; 50], vec![50], vec![0; 50]).unwrap();
        let n1 = tree.insert_block(n0, mk_block(2, 4), vec![0; 50], vec![50], vec![0; 50]).unwrap();
        let na = tree.insert_block(n1, mk_block(3, 4), vec![0; 50], vec![50], vec![0; 50]).unwrap();
        let nb = tree.insert_block(n1, mk_block(4, 4), vec![0; 50], vec![50], vec![0; 50]).unwrap();

        // Protect branch A (n0, n1, na): only leaf nb is evictable.
        let protected: HashSet<u64> = [n0, n1, na].into_iter().collect();
        assert_eq!(tree.evict_oldest_leaf(&protected), 100);
        assert!(tree.get(nb).is_none());
        assert!(tree.get(na).is_some());
        assert_eq!(tree.evict_oldest_leaf(&protected), 0);

        // Unprotect everything: na -> n1 -> n0 cascade cleanly.
        let empty = HashSet::new();
        assert_eq!(tree.evict_oldest_leaf(&empty), 100);
        assert!(tree.get(na).is_none());
        assert_eq!(tree.evict_oldest_leaf(&empty), 100);
        assert!(tree.get(n1).is_none());
        assert_eq!(tree.evict_oldest_leaf(&empty), 100);
        assert!(tree.get(n0).is_none());
        assert_eq!(tree.total_bytes(), 0);
        assert_eq!(tree.len(), 0);
    }

    #[test]
    fn resolve_exact_prefix_tracks_aligned_chains() {
        let mut tree = RadixPrefixTree::new(4);
        let b0 = mk_block(10, 4);
        let b1 = mk_block(11, 4);
        assert_eq!(tree.resolve_exact_prefix(&[]), Some(ROOT_NODE));
        assert_eq!(tree.resolve_exact_prefix(&b0[..3]), None);
        let n0 = tree.insert_block(ROOT_NODE, b0.clone(), vec![0; 10], vec![10], vec![0; 10]).unwrap();
        let n1 = tree.insert_block(n0, b1.clone(), vec![0; 10], vec![10], vec![0; 10]).unwrap();
        let mut both = b0.clone();
        both.extend_from_slice(&b1);
        assert_eq!(tree.resolve_exact_prefix(&b0), Some(n0));
        assert_eq!(tree.resolve_exact_prefix(&both), Some(n1));
    }
}
