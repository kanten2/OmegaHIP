use super::*;
use crate::qwen35::hip_ctx::{CapturedGraph, PinnedBox};

pub(super) const SYMBOLS: &[&str] = &[
    "graph_ple_conv", "graph_qsa_store", "graph_qsa_norm", "graph_qsa_score",
    "graph_qsa_select", "graph_qsa_mask", "hc_add_norm_pack", "q4_route_shared",
];

// Up to 8 positions (32 B), 8 token IDs (32 B), then up to 8 packed IQ4_NL PLE vectors.
// A completed greedy readback fences the staging slot before its next use.
pub(super) const MAX_M: usize = 8;
pub(super) const TOK_OFFSET: usize = MAX_M * 4;
const PLE_OFFSET: usize = MAX_M * 8;
const SIZE: usize = PLE_OFFSET + MAX_M * 1152;
pub(super) struct Graphs<'a> {
    hip: &'a QwenHip,
    cached: BTreeMap<(u8, u8), CapturedGraph>,
    slot: Option<(PinnedBox<[u8; SIZE]>, DeviceBuffer)>,
    pub builds: Vec<(u8, f64)>,
    pub launches: [usize; MAX_M],
}
fn regime(pos: usize, m: usize, parallel: bool) -> u8 {
    let sparse = u8::from(pos + m >= FIRST_SPARSE);
    match m {
        1 if parallel && pos >= SPLIT_AFTER => if pos + 1 >= FIRST_SPARSE { 2 } else { 1 },
        1 => 0,
        2 => 3 + sparse,
        3 => 5 + sparse,
        4 => 7 + sparse,
        8 => 9 + sparse,
        _ => unreachable!(),
    }
}
impl<'a> Graphs<'a> {
    pub fn new(hip: &'a QwenHip) -> Self {
        Self {
            hip,
            cached: BTreeMap::new(),
            slot: None,
            builds: Vec::new(),
            launches: [0; MAX_M],
        }
    }
    pub fn run(
        &mut self,
        enabled: bool,
        parallel: bool,
        pos: usize,
        ids: &[u32],
        bytes: &[u8],
        gpu: &PleGpu,
        record: impl FnOnce(Option<Ptr>, Ptr) -> Result<()>,
    ) -> Result<()> {
        self.run_tagged(0, enabled, parallel, pos, ids, bytes, gpu, record)
    }
    pub fn run_tagged(
        &mut self,
        tag: u8,
        enabled: bool,
        parallel: bool,
        pos: usize,
        ids: &[u32],
        bytes: &[u8],
        gpu: &PleGpu,
        record: impl FnOnce(Option<Ptr>, Ptr) -> Result<()>,
    ) -> Result<()> {
        if !enabled {
            return record(None, gpu.upload(bytes)?);
        }
        let m = ids.len();
        if !matches!(m, 1 | 2 | 3 | 4 | 8) || bytes.len() != m * 1152 || gpu.output.len() < m * 2048 * 4 {
            return Err("invalid Qwen4 graph stage".into());
        }
        let key = regime(pos, m, parallel);
        let hip = self.hip;
        if self.slot.is_none() {
            self.slot = Some((PinnedBox::new(&hip.api, [0; SIZE])?, hip.alloc(SIZE)?));
        }
        let (host, dev) = self.slot.as_mut().unwrap();
        let mut stage = [0u8; SIZE];
        for (i, id) in ids.iter().enumerate() {
            stage[4 * i..4 * i + 4].copy_from_slice(&((pos + i) as u32).to_le_bytes());
            stage[TOK_OFFSET + 4 * i..TOK_OFFSET + 4 * i + 4].copy_from_slice(&id.to_le_bytes());
        }
        stage[PLE_OFFSET..PLE_OFFSET + bytes.len()].copy_from_slice(bytes);
        host.set(stage);
        hip.copy_h2d_async(dev.ptr(), host.ptr(), PLE_OFFSET + bytes.len())?;
        if let std::collections::btree_map::Entry::Vacant(entry) = self.cached.entry((tag, key)) {
            let start = Instant::now();
            let exec = CapturedGraph::capture(&hip.api, hip.stream, |stream| {
                let mut src = dev.offset(PLE_OFFSET);
                let mut dst = gpu.output.ptr();
                let mut n = (bytes.len() / 18) as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(src).cast(),
                    std::ptr::addr_of_mut!(dst).cast(),
                    std::ptr::addr_of_mut!(n).cast(),
                ];
                unsafe {
                    hip.launch(gpu.unpack, (n.div_ceil(8), 1, 1), (256, 1, 1), 0, stream, &mut args)?;
                }
                record(Some(dev.ptr()), dst)
            })?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            eprintln!("Q4 graph tag={tag} regime={key} m={m} capture_ms={ms:.3}");
            self.builds.push((key, ms));
            entry.insert(exec);
        }
        self.launches[m - 1] += 1;
        self.cached[&(tag, key)].launch(hip.stream)
    }
}
impl Drop for Graphs<'_> {
    fn drop(&mut self) {
        if self.slot.is_some() {
            let _ = self.hip.sync();
        }
    }
}
#[test]
fn graph_boundaries() {
    assert_eq!(regime(63, 1, true), 0);
    assert_eq!(regime(64, 1, true), 1);
    for end in 2047..=2053 {
        assert_eq!(regime(end - 1, 1, true), if end >= 2052 { 2 } else { 1 });
        assert_eq!(regime(end - 2, 2, true), if end >= 2052 { 4 } else { 3 });
        assert_eq!(regime(end - 3, 3, true), if end >= 2052 { 6 } else { 5 });
        assert_eq!(regime(end - 4, 4, true), if end >= 2052 { 8 } else { 7 });
        assert_eq!(regime(end - 8, 8, true), if end >= 2052 { 10 } else { 9 });
    }
    assert_eq!(regime(4094, 2, true), 4);
    assert_eq!(regime(4088, 8, true), 10);
}
