use super::*;
use crate::qwen35::hip_ctx::{CapturedGraph, PinnedBox};

pub(super) const SYMBOLS: &[&str] = &[
    "graph_ple_conv", "graph_qsa_store", "graph_qsa_norm", "graph_qsa_score",
    "graph_qsa_select", "graph_qsa_mask", "hc_add_norm_pack", "q4_route_shared",
];

// Up to 8 positions (32 B), 8 token IDs (32 B), 4 lazy-commit i32s (16 B), then up to 8 packed IQ4_NL PLE vectors.
// A completed greedy readback fences the staging slot before its next use.
pub(super) const MAX_M: usize = 8;
pub(super) const TOK_OFFSET: usize = MAX_M * 4;
pub(super) const LAZY_OFFSET: usize = MAX_M * 8;
const PLE_OFFSET: usize = LAZY_OFFSET + 16;
const SIZE: usize = PLE_OFFSET + MAX_M * 1152;
pub(super) struct Graphs<'a> {
    hip: &'a QwenHip,
    cached: BTreeMap<(u8, u8), CapturedGraph>,
    cached_fused: BTreeMap<(u8, u8, u8), CapturedGraph>,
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
            cached_fused: BTreeMap::new(),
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
        self.run_tagged_lazy(tag, enabled, parallel, pos, ids, [0; 4], bytes, gpu, record)
    }
    pub fn run_tagged_lazy(
        &mut self,
        tag: u8,
        enabled: bool,
        parallel: bool,
        pos: usize,
        ids: &[u32],
        lazy: [i32; 4],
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
        for (i, v) in lazy.iter().enumerate() {
            stage[LAZY_OFFSET + 4 * i..LAZY_OFFSET + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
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

    /// Ensures the reusable device verify staging buffer (9 KB) exists and returns its device pointer.
    pub fn ensure_stage_dev(&mut self) -> Result<Ptr> {
        if self.slot.is_none() {
            self.slot = Some((PinnedBox::new(&self.hip.api, [0; SIZE])?, self.hip.alloc(SIZE)?));
        }
        Ok(self.slot.as_ref().unwrap().1.ptr())
    }

    /// Ensures a single-stream Phase 26-D fused `Inject+Propose+LivePLE+Verify` graph is captured
    /// on `self.hip.stream` (0 extra streams, 0.0 MiB extra resident GPU VRAM).
    pub fn ensure_p26d_fused_graph(
        &mut self,
        tag: u8,
        prev_keep: usize,
        pos: usize,
        m: usize,
        gpu: &PleGpu,
        record: impl FnOnce(Ptr, Ptr, Ptr) -> Result<()>,
    ) -> Result<()> {
        if !matches!(m, 2 | 3 | 4 | 8) || gpu.output.len() < m * 2048 * 4 {
            return Err("invalid Qwen4 P26-D fused graph stage".into());
        }
        let key = regime(pos, m, true);
        let ck = (tag, prev_keep as u8, key);
        if self.cached_fused.contains_key(&ck) {
            return Ok(());
        }
        let dev_ptr = self.ensure_stage_dev()?;
        let dst = gpu.output.ptr();
        let start = Instant::now();
        let exec = CapturedGraph::capture(&self.hip.api, self.hip.stream, |stream| {
            record(stream, dev_ptr, dst)
        })?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        eprintln!("Q4 fused graph tag={tag} pk={prev_keep} regime={key} m={m} capture_ms={ms:.3}");
        self.builds.push((key, ms));
        self.cached_fused.insert(ck, exec);
        Ok(())
    }

    /// Launches a pre-captured Phase 26-D single-stream fused graph on `self.hip.stream`.
    pub fn launch_p26d_fused(&mut self, tag: u8, prev_keep: usize, pos: usize, m: usize) -> Result<()> {
        let key = regime(pos, m, true);
        self.launches[m - 1] += 1;
        self.cached_fused[&(tag, prev_keep as u8, key)].launch(self.hip.stream)
    }

    /// Ensures a Phase 26-D split-mode verify graph (zero-SDMA stage load + live PLE unpack +
    /// dynamic GPU tree split + mapped host verify-ID publish) is captured on `self.hip.stream`.
    pub fn ensure_p26d_graph(
        &mut self,
        tag: u8,
        pos: usize,
        m: usize,
        gpu: &PleGpu,
        record: impl FnOnce(Ptr, Ptr) -> Result<()>,
    ) -> Result<()> {
        if !matches!(m, 2 | 3 | 4 | 8) || gpu.output.len() < m * 2048 * 4 {
            return Err("invalid Qwen4 P26-D graph stage".into());
        }
        let key = regime(pos, m, true);
        if self.cached.contains_key(&(tag, key)) {
            return Ok(());
        }
        let dev_ptr = self.ensure_stage_dev()?;
        let dst = gpu.output.ptr();
        let start = Instant::now();
        let exec = CapturedGraph::capture(&self.hip.api, self.hip.stream, |_stream| {
            record(dev_ptr, dst)
        })?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        eprintln!("Q4 graph tag={tag} regime={key} m={m} capture_ms={ms:.3}");
        self.builds.push((key, ms));
        self.cached.insert((tag, key), exec);
        Ok(())
    }

    /// Launches a pre-captured Phase 26-D split-mode verify graph on `self.hip.stream`.
    pub fn launch_p26d_on(&mut self, stream: Ptr, tag: u8, pos: usize, m: usize) -> Result<()> {
        let key = regime(pos, m, true);
        self.launches[m - 1] += 1;
        self.cached[&(tag, key)].launch(stream)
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
