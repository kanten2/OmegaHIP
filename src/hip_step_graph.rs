use super::{Free, KernelModule, Library, Result, Runtime, c_void, ptr, status};
use std::cell::Cell;

// During capture every module launch and the external NVFP4 launch use this
// thread's explicit stream. Replay and the final blocking copy use stream zero.
thread_local! {
    static STREAM: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
}
pub(super) fn stream() -> *mut c_void { STREAM.get() }
pub(super) fn set_stream(stream: *mut c_void) { STREAM.set(stream); }

#[derive(Clone, Copy, PartialEq)]
pub(super) struct VocabBindings {
    pub weights: *mut c_void,
    pub packed: *mut c_void,
    pub scores: *mut c_void,
    pub groups: *mut c_void,
    pub rows: i32,
    pub blocks: i32,
    pub tokens: i32,
}

pub(super) struct VocabGraph {
    graph: StepGraph,
    key: Cell<Option<VocabBindings>>,
    captures: Cell<usize>,
    hits: Cell<usize>,
}

impl VocabGraph {
    pub(super) fn new(rt: &Runtime) -> Result<Self> {
        Ok(Self { graph: StepGraph::new(rt)?, key: Cell::new(None),
            captures: Cell::new(0), hits: Cell::new(0) })
    }

    pub(super) fn run(&self, key: VocabBindings, record: impl FnOnce(*mut c_void) -> Result<()>) -> Result<()> {
        if self.key.get() == Some(key) && self.graph.ready() {
            self.graph.replay()?;
            self.hits.set(self.hits.get() + 1);
            return Ok(());
        }
        self.key.set(None);
        self.graph.clear();
        self.graph.begin()?;
        if let Err(error) = record(stream()) {
            self.graph.clear();
            return Err(error);
        }
        self.graph.finish(key.scores, !key.groups.is_null())?;
        self.key.set(Some(key));
        self.captures.set(self.captures.get() + 1);
        Ok(())
    }
}

impl Drop for VocabGraph {
    fn drop(&mut self) {
        eprintln!("D3_VOCAB_GRAPH captures={} hits={}", self.captures.get(), self.hits.get());
    }
}

type End = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type Instantiate = unsafe extern "C" fn(*mut *mut c_void,*mut c_void,*mut *mut c_void,*mut i8,usize) -> i32;

pub(super) struct StepGraph {
    pub(super) append: KernelModule,
    pub(super) conv: KernelModule,
    pub(super) qk: KernelModule,
    pub(super) bias: KernelModule,
    pub(super) softmax: KernelModule,
    pub(super) value: KernelModule,
    pub(super) fused_value: KernelModule,
    begin: unsafe extern "C" fn(*mut c_void,i32)->i32,
    end: End,
    instantiate: Instantiate,
    launch: unsafe extern "C" fn(*mut c_void,*mut c_void)->i32,
    free_graph: Free,
    free_exec: Free,
    free_stream: Free,
    stream: *mut c_void,
    exec: Cell<*mut c_void>,
    capturing: Cell<bool>,
    pub(super) primed: Cell<bool>,
    pub(super) replays: Cell<usize>,
    pub(super) bindings: std::cell::RefCell<Vec<[usize;3]>>,
    pub(super) output: Cell<*mut c_void>,
    pub(super) scores: Cell<*mut c_void>,
    pub(super) mode: Cell<u8>,
}

impl StepGraph {
    pub(super) fn new(rt: &Runtime) -> Result<Self> {
        let image = crate::hip_core::hip_images!("decode-graph-step");
        let lib: &Library = &rt._hip;
        unsafe {
            let create = *lib.get::<unsafe extern "C" fn(*mut *mut c_void)->i32>(b"hipStreamCreate")?;
            let mut graph = Self {
                append: rt.load_module(image,c"decode_append_swa_kv")?,
                conv: rt.load_module(image,c"decode_layer_conv")?,
                qk: rt.load_module(image,c"inkling_qk_batch")?,
                bias: rt.load_module(image,c"inkling_attention_score_bias")?,
                softmax: rt.load_module(image,c"inkling_attention_softmax")?,
                value: rt.load_module(image,c"inkling_value_batch")?,
                fused_value: rt.load_module(image,c"inkling_bias_softmax_value")?,
                begin: *lib.get(b"hipStreamBeginCapture")?, end: *lib.get(b"hipStreamEndCapture")?,
                instantiate: *lib.get(b"hipGraphInstantiate")?, launch: *lib.get(b"hipGraphLaunch")?,
                free_graph: *lib.get(b"hipGraphDestroy")?, free_exec: *lib.get(b"hipGraphExecDestroy")?,
                free_stream: *lib.get(b"hipStreamDestroy")?, stream: ptr::null_mut(),
                exec: Cell::default(), capturing: Cell::new(false), primed: Cell::new(false), replays: Cell::new(0), bindings: Default::default(), output: Cell::default(), scores: Cell::default(), mode: Cell::new(0),
            };
            status("create decode capture stream",create(&mut graph.stream))?;
            Ok(graph)
        }
    }

    pub(super) fn ready(&self) -> bool { !self.exec.get().is_null() }
    pub(super) fn recording(&self) -> bool { self.capturing.get() }
    pub(super) fn begin(&self) -> Result<()> {
        if self.recording() || !stream().is_null() {return Err("nested decode graph capture".into());}
        unsafe {status("begin decode graph",(self.begin)(self.stream,1))?;}
        self.capturing.set(true);
        STREAM.set(self.stream);
        Ok(())
    }
    pub(super) fn finish(&self, output: *mut c_void, greedy: bool) -> Result<()> {
        self.finish_mode(output, ptr::null_mut(), u8::from(greedy))
    }
    pub(super) fn finish_mode(&self, output: *mut c_void, scores: *mut c_void, mode: u8) -> Result<()> {
        let start=std::time::Instant::now();
        let mut graph=ptr::null_mut();
        STREAM.set(ptr::null_mut());
        self.capturing.set(false);
        unsafe {
            status("finish decode graph",(self.end)(self.stream,&mut graph))?;
            let mut exec=ptr::null_mut();
            let code=(self.instantiate)(&mut exec,graph,ptr::null_mut(),ptr::null_mut(),0);
            (self.free_graph)(graph);
            status("instantiate decode graph",code)?;
            self.exec.set(exec);
        }
        eprintln!("DECODE_GRAPH instantiated setup_ms={}",start.elapsed().as_secs_f64()*1000.);
        self.output.set(output);
        self.scores.set(scores);
        self.mode.set(mode);
        self.replay()
    }
    pub(super) fn replay(&self) -> Result<()> {
        unsafe {status("replay decode graph",(self.launch)(self.exec.get(),ptr::null_mut()))?;}
        self.replays.set(self.replays.get()+1);
        Ok(())
    }
    pub(super) fn clear(&self) {
        self.primed.set(false);
        self.bindings.borrow_mut().clear();
        let replays=self.replays.replace(0);
        if replays!=0 { eprintln!("DECODE_GRAPH launches={replays}"); }
        unsafe {
            if self.capturing.replace(false) {
                STREAM.set(ptr::null_mut());
                let mut graph=ptr::null_mut();
                (self.end)(self.stream,&mut graph);
                if !graph.is_null(){(self.free_graph)(graph);}
            }
            let exec=self.exec.replace(ptr::null_mut());
            if !exec.is_null(){(self.free_exec)(exec);}
        }
    }
}
impl Drop for StepGraph {
    fn drop(&mut self) {
        self.clear();
        if !self.stream.is_null(){unsafe {(self.free_stream)(self.stream);}}
    }
}
