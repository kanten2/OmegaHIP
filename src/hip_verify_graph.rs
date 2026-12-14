use super::*;
use std::cell::{Cell, RefCell};

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SeedCopyEntry {
    pub src_k: *const c_void,
    pub dst_k: *mut c_void,
    pub src_v: *const c_void,
    pub dst_v: *mut c_void,
    pub src_o: *const c_void,
    pub dst_o: *mut c_void,
    pub src_f: *const c_void,
    pub dst_f: *mut c_void,
    pub kv_cols: i32,
    pub o_cols: i32,
    pub f_cols: i32,
    pub pad: i32,
}

const _: () = assert!(size_of::<SeedCopyEntry>() == 80);

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct VerifyGraphKey {
    pub width: usize,
    pub context: usize,
    pub tap_points: Vec<FeaturePoint>,
    pub committed_ptrs: Vec<[*mut c_void; 6]>,
}

#[derive(Default)]
pub(crate) struct VerifyScratch {
    pub bias_states: Vec<ScoreBias>,
    pub raw_queries: DeviceProjection,
    pub device_ffn: ResidentFfn,
    pub grouped_upload: Option<QkvControlInputs>,
    pub prelude_device: DeviceProjection,
    pub bank_block: DeviceProjection,
    pub bank_out: DeviceProjection,
    pub messages_gpu: [ResidentFfn; 4],
    pub conv_storage: DeviceProjection,
    pub attention_mix_scratch: ResidentFfn,
    pub stream_device: DeviceProjection,
    pub snapshots: DeviceProjection,
    pub o_residual: DeviceProjection,
}

pub(crate) struct VerifyWorkspace {
    pub width: usize,
    pub candidates: Vec<BatchHistory>,
    pub scratch: VerifyScratch,
    pub tap_storage: Option<(Vec<FeaturePoint>, usize, Rc<Buffer>)>,
    pub params_ids: Rc<Buffer>,
    pub seed_entries: Buffer,
    pub seed_key: Option<Vec<[*mut c_void; 6]>>,
}

type GraphEnd = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type GraphInstantiate = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut *mut c_void, *mut i8, usize) -> i32;

pub(super) struct VerifyGraph {
    pub(super) stage_seeds: KernelModule,
    pub(super) qk_param: KernelModule,
    pub(super) probs_param: KernelModule,
    pub(super) value_param: KernelModule,
    begin: unsafe extern "C" fn(*mut c_void, i32) -> i32,
    end: GraphEnd,
    instantiate: GraphInstantiate,
    launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    free_graph: Free,
    free_exec: Free,
    free_stream: Free,
    stream: *mut c_void,
    execs: RefCell<Vec<(VerifyGraphKey, *mut c_void, *mut c_void)>>,
    active_exec: Cell<*mut c_void>,
    active_out: Cell<*mut c_void>,
    primed_keys: RefCell<Vec<VerifyGraphKey>>,
    output_ptr: Cell<*mut c_void>,
    context: Cell<usize>,
    active_d_base: Cell<*mut c_void>,
    active_ids_raw: Cell<*mut c_void>,
    active_ids_count: Cell<usize>,
    workspace: RefCell<Option<VerifyWorkspace>>,
    captures: Cell<usize>,
    hits: Cell<usize>,
}

impl VerifyGraph {
    pub(super) fn new(rt: &Runtime) -> Result<Self> {
        let image = crate::hip_core::hip_images!("verify-graph");
        let lib: &Library = &rt._hip;
        unsafe {
            let create = *lib.get::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(b"hipStreamCreate")?;
            let mut graph = Self {
                stage_seeds: rt.load_module(image, c"verify_stage_seeds")?,
                qk_param: rt.load_module(image, c"verify_batch_qk_param")?,
                probs_param: rt.load_module(image, c"verify_batch_probabilities_param")?,
                value_param: rt.load_module(image, c"verify_batch_weighted_value_param")?,
                begin: *lib.get(b"hipStreamBeginCapture")?,
                end: *lib.get(b"hipStreamEndCapture")?,
                instantiate: *lib.get(b"hipGraphInstantiate")?,
                launch: *lib.get(b"hipGraphLaunch")?,
                free_graph: *lib.get(b"hipGraphDestroy")?,
                free_exec: *lib.get(b"hipGraphExecDestroy")?,
                free_stream: *lib.get(b"hipStreamDestroy")?,
                stream: ptr::null_mut(),
                execs: RefCell::new(Vec::new()),
                active_exec: Cell::new(ptr::null_mut()),
                active_out: Cell::new(ptr::null_mut()),
                primed_keys: RefCell::new(Vec::new()),
                output_ptr: Cell::new(ptr::null_mut()),
                context: Cell::new(0),
                active_d_base: Cell::new(ptr::null_mut()),
                active_ids_raw: Cell::new(ptr::null_mut()),
                active_ids_count: Cell::new(0),
                workspace: RefCell::new(None),
                captures: Cell::new(0),
                hits: Cell::new(0),
            };
            status("create verify capture stream", create(&mut graph.stream))?;
            Ok(graph)
        }
    }

    pub(super) fn d_base(&self) -> Option<(*mut c_void, usize)> {
        let ptr = self.active_d_base.get();
        if ptr.is_null() { None } else { Some((ptr, self.context.get())) }
    }

    pub(super) fn ids_override(&self) -> Option<(*mut c_void, usize)> {
        let ptr = self.active_ids_raw.get();
        if ptr.is_null() { None } else { Some((ptr, self.active_ids_count.get())) }
    }

    pub(super) fn set_output_ptr(&self, ptr: *mut c_void) {
        self.output_ptr.set(ptr);
    }

    pub(super) fn clear_exec(&self) {
        self.active_exec.set(ptr::null_mut());
        self.active_out.set(ptr::null_mut());
        self.output_ptr.set(ptr::null_mut());
        let old = std::mem::take(&mut *self.execs.borrow_mut());
        for (_, exec, _) in old {
            if !exec.is_null() {
                unsafe { (self.free_exec)(exec); }
            }
        }
    }

    fn prune_stale_execs(&self, key: &VerifyGraphKey) {
        let mut execs = self.execs.borrow_mut();
        let mut i = 0;
        while i < execs.len() {
            let same_session = execs[i].0.context == key.context
                && execs[i].0.tap_points == key.tap_points
                && execs[i].0.committed_ptrs == key.committed_ptrs;
            if !same_session || execs[i].0.width == key.width {
                let (_, exec, _) = execs.remove(i);
                if !exec.is_null() {
                    unsafe { (self.free_exec)(exec); }
                }
            } else {
                i += 1;
            }
        }
    }

    pub(super) fn ensure_workspace(
        &self,
        rt: &Runtime,
        committed: &[&BatchHistory],
        width: usize,
        context: usize,
    ) -> Result<()> {
        let visits = committed.len();
        let cap_width = width.max(8);
        let needs_alloc = {
            let ws = self.workspace.borrow();
            ws.as_ref().is_none_or(|w| w.width < width || w.candidates.len() != visits)
        };
        if needs_alloc {
            self.clear_exec();
            self.primed_keys.borrow_mut().clear();
            let mut candidates = Vec::with_capacity(visits);
            for h in committed {
                candidates.push(h.allocate_staging(rt, 3, cap_width)?);
            }
            let params_ids = Rc::new(rt.allocate((1 + 16) * size_of::<u32>())?);
            let seed_entries = rt.allocate(visits * size_of::<SeedCopyEntry>())?;
            *self.workspace.borrow_mut() = Some(VerifyWorkspace {
                width: cap_width,
                candidates,
                scratch: VerifyScratch::default(),
                tap_storage: None,
                params_ids,
                seed_entries,
                seed_key: None,
            });
        }
        // Pre-grow raw_scores to max context size so it never reallocates during capture or replay.
        let max_scores_bytes = 24 * cap_width * context * size_of::<f32>();
        rt.scratch_buffer(&mut rt.raw_scores.borrow_mut(), max_scores_bytes)?;
        Ok(())
    }

    pub(super) fn tap_storage(
        &self,
        rt: &Runtime,
        points: &[FeaturePoint],
        width: usize,
        cols: usize,
    ) -> Result<Rc<Buffer>> {
        let mut ws_ref = self.workspace.borrow_mut();
        let ws = ws_ref.as_mut().ok_or("missing verify workspace")?;
        if let Some((p, w, buf)) = &ws.tap_storage {
            if p.as_slice() == points && *w >= width {
                return Ok(Rc::clone(buf));
            }
        }
        self.clear_exec();
        self.primed_keys.borrow_mut().clear();
        let cap_width = width.max(8);
        let bytes = cap_width
            .checked_mul(points.len())
            .and_then(|n| n.checked_mul(cols))
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or("verify tap allocation overflow")?;
        let buf = Rc::new(rt.allocate(bytes)?);
        ws.tap_storage = Some((points.to_vec(), cap_width, Rc::clone(&buf)));
        Ok(buf)
    }

    pub(super) fn upload_round_params(&self, rt: &Runtime, len: usize, ids: &[usize]) -> Result<()> {
        let mut packed = [0u32; 17];
        packed[0] = u32::try_from(len)?;
        for (i, &id) in ids.iter().enumerate() {
            packed[1 + i] = u32::try_from(id)?;
        }
        let ws_ref = self.workspace.borrow();
        let ws = ws_ref.as_ref().ok_or("missing verify workspace")?;
        let slice = &packed[..1 + ids.len()];
        unsafe {
            status(
                "upload verify params",
                rt.copy_counted(ws.params_ids.raw, slice.as_ptr().cast(), size_of_val(slice), 1),
            )
        }
    }

    pub(super) fn sync_seed_entries(
        &self,
        rt: &Runtime,
        committed: &[&BatchHistory],
        committed_ptrs: &[[*mut c_void; 6]],
    ) -> Result<()> {
        let mut ws_ref = self.workspace.borrow_mut();
        let ws = ws_ref.as_mut().ok_or("missing verify workspace")?;
        if ws.seed_key.as_deref() == Some(committed_ptrs) {
            return Ok(());
        }
        let mut entries = Vec::with_capacity(committed.len());
        for (src, dst) in committed.iter().zip(&ws.candidates) {
            let sp = src.planes();
            let dp = dst.planes();
            entries.push(SeedCopyEntry {
                src_k: sp[2].ok_or("missing committed raw k")?.raw,
                dst_k: dp[2].ok_or("missing staging raw k")?.raw,
                src_v: sp[3].ok_or("missing committed raw v")?.raw,
                dst_v: dp[3].ok_or("missing staging raw v")?.raw,
                src_o: sp[4].ok_or("missing committed o_ring")?.raw,
                dst_o: dp[4].ok_or("missing staging o_ring")?.raw,
                src_f: sp[5].ok_or("missing committed ffn_ring")?.raw,
                dst_f: dp[5].ok_or("missing staging ffn_ring")?.raw,
                kv_cols: i32::try_from(src.keys.raw.rows)?,
                o_cols: i32::try_from(src.o_ring.rows)?,
                f_cols: i32::try_from(src.ffn_ring.rows)?,
                pad: 0,
            });
        }
        rt.copy_to_device(&ws.seed_entries, &entries)?;
        ws.seed_key = Some(committed_ptrs.to_vec());
        Ok(())
    }

    pub(super) fn launch_stage_seeds(&self, rt: &Runtime, visits: usize) -> Result<()> {
        let (mut entries, mut d_base) = {
            let ws_ref = self.workspace.borrow();
            let ws = ws_ref.as_ref().ok_or("missing verify workspace")?;
            (ws.seed_entries.raw, ws.params_ids.raw)
        };
        let mut ring_rows = i32::try_from(rt.conv_ring_rows())?;
        let mut args = [
            ptr::from_mut(&mut entries).cast(),
            ptr::from_mut(&mut d_base).cast(),
            ptr::from_mut(&mut ring_rows).cast(),
        ];
        unsafe {
            status(
                "verify stage seeds",
                (self.stage_seeds.launch)(
                    self.stage_seeds.kernel,
                    visits as u32,
                    3,
                    1,
                    256,
                    1,
                    1,
                    0,
                    step_graph::stream(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )
        }
    }

    pub(super) fn can_replay(&self, key: &VerifyGraphKey) -> bool {
        let execs = self.execs.borrow();
        if let Some((_, exec, out_ptr)) = execs.iter().find(|(k, _, _)| k == key) {
            self.active_exec.set(*exec);
            self.active_out.set(*out_ptr);
            !exec.is_null() && !out_ptr.is_null()
        } else {
            self.active_exec.set(ptr::null_mut());
            self.active_out.set(ptr::null_mut());
            false
        }
    }

    pub(super) fn is_primed(&self, key: &VerifyGraphKey) -> bool {
        self.primed_keys.borrow().iter().any(|k| {
            k.context == key.context
                && k.tap_points == key.tap_points
                && k.committed_ptrs == key.committed_ptrs
                && k.width >= key.width
        })
    }

    pub(super) fn mark_primed(&self, key: VerifyGraphKey) {
        let mut primed = self.primed_keys.borrow_mut();
        primed.retain(|k| {
            k.context == key.context
                && k.tap_points == key.tap_points
                && k.committed_ptrs == key.committed_ptrs
                && k.width != key.width
        });
        primed.push(key);
    }

    pub(super) fn replay_and_read(&self, rt: &Runtime, width: usize, vocab: usize) -> Result<Vec<u32>> {
        let exec = self.active_exec.get();
        let out_ptr = self.active_out.get();
        if exec.is_null() || out_ptr.is_null() {
            return Err("verify graph not ready for replay".into());
        }
        unsafe {
            status("replay verify graph", (self.launch)(exec, ptr::null_mut()))?;
        }
        self.hits.set(self.hits.get() + 1);
        let mut ids = vec![0u32; width];
        rt.read_output(out_ptr, &mut ids)?;
        if ids.iter().any(|&id| id as usize >= vocab) {
            return Err("invalid verify graph argmax".into());
        }
        if let Some(ws) = self.workspace.borrow_mut().as_mut() {
            for h in &mut ws.candidates {
                h.values.uploaded = 3 + width;
            }
        }
        Ok(ids)
    }

    pub(super) fn take_candidates(&self) -> Result<Vec<BatchHistory>> {
        let mut ws_ref = self.workspace.borrow_mut();
        let ws = ws_ref.as_mut().ok_or("missing verify workspace")?;
        Ok(std::mem::take(&mut ws.candidates))
    }

    pub(super) fn return_candidates(&self, candidates: Vec<BatchHistory>) {
        if let Some(ws) = self.workspace.borrow_mut().as_mut() {
            ws.candidates = candidates;
        }
    }

    pub(super) fn take_scratch(&self) -> Result<VerifyScratch> {
        let mut ws_ref = self.workspace.borrow_mut();
        let ws = ws_ref.as_mut().ok_or("missing verify workspace")?;
        Ok(std::mem::take(&mut ws.scratch))
    }

    pub(super) fn return_scratch(&self, scratch: VerifyScratch) {
        if let Some(ws) = self.workspace.borrow_mut().as_mut() {
            ws.scratch = scratch;
        }
    }

    pub(super) fn begin_ids_override(&self, width: usize) -> Result<()> {
        let ids_raw = {
            let ws_ref = self.workspace.borrow();
            let ws = ws_ref.as_ref().ok_or("missing verify workspace")?;
            ws.params_ids.raw.cast::<u32>().wrapping_add(1).cast::<c_void>()
        };
        self.active_ids_raw.set(ids_raw);
        self.active_ids_count.set(width);
        Ok(())
    }

    pub(super) fn end_ids_override(&self) {
        self.active_ids_raw.set(ptr::null_mut());
        self.active_ids_count.set(0);
    }

    pub(super) fn begin_capture(&self, rt: &Runtime, key: &VerifyGraphKey) -> Result<u64> {
        self.prune_stale_execs(key);
        let (d_base, ids_raw) = {
            let ws_ref = self.workspace.borrow();
            let ws = ws_ref.as_ref().ok_or("missing verify workspace")?;
            (ws.params_ids.raw, ws.params_ids.raw.cast::<u32>().wrapping_add(1).cast::<c_void>())
        };
        let allocs_before = rt.alloc_count.get();
        self.context.set(key.context);
        self.active_d_base.set(d_base);
        self.active_ids_raw.set(ids_raw);
        self.active_ids_count.set(key.width);
        self.output_ptr.set(ptr::null_mut());
        step_graph::set_stream(self.stream);
        unsafe {
            if let Err(err) = status("begin verify graph", (self.begin)(self.stream, 1)) {
                step_graph::set_stream(ptr::null_mut());
                self.active_d_base.set(ptr::null_mut());
                self.active_ids_raw.set(ptr::null_mut());
                self.active_ids_count.set(0);
                return Err(err);
            }
        }
        Ok(allocs_before)
    }

    pub(super) fn finish_capture(
        &self,
        rt: &Runtime,
        key: VerifyGraphKey,
        allocs_before: u64,
        vocab: usize,
        recorded: Result<()>,
    ) -> Result<Vec<u32>> {
        let width = key.width;
        let mut graph = ptr::null_mut();
        let end_code = unsafe { (self.end)(self.stream, &mut graph) };
        step_graph::set_stream(ptr::null_mut());
        self.active_d_base.set(ptr::null_mut());
        self.active_ids_raw.set(ptr::null_mut());
        self.active_ids_count.set(0);
        if let Err(err) = recorded {
            if !graph.is_null() {
                unsafe { (self.free_graph)(graph); }
            }
            return Err(err);
        }
        status("finish verify graph", end_code)?;
        let allocs_after = rt.alloc_count.get();
        if allocs_after != allocs_before {
            if !graph.is_null() {
                unsafe { (self.free_graph)(graph); }
            }
            return Err(format!(
                "verify graph capture performed {} unexpected device allocations",
                allocs_after - allocs_before
            )
            .into());
        }
        let mut exec = ptr::null_mut();
        let code = unsafe {
            let c = (self.instantiate)(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0);
            (self.free_graph)(graph);
            c
        };
        status("instantiate verify graph", code)?;
        let out_ptr = self.output_ptr.get();
        self.active_exec.set(exec);
        self.active_out.set(out_ptr);
        self.execs.borrow_mut().push((key, exec, out_ptr));
        self.captures.set(self.captures.get() + 1);
        self.replay_and_read(rt, width, vocab)
    }

    pub(super) fn copy_accepted_from_workspace(
        &self,
        rt: &Runtime,
        committed: &[&BatchHistory],
        len: usize,
        accepted: usize,
    ) -> Result<()> {
        let ws_ref = self.workspace.borrow();
        let ws = ws_ref.as_ref().ok_or("missing verify workspace")?;
        for (src, dst) in ws.candidates.iter().zip(committed.iter()) {
            src.copy_accepted(rt, dst, len, accepted)?;
        }
        Ok(())
    }
}

impl Drop for VerifyGraph {
    fn drop(&mut self) {
        if self.captures.get() > 0 || self.hits.get() > 0 {
            eprintln!(
                "VERIFY_GRAPH captures={} hits={}",
                self.captures.get(),
                self.hits.get()
            );
        }
        self.clear_exec();
        if !self.stream.is_null() {
            unsafe { (self.free_stream)(self.stream); }
        }
    }
}
