//! Self-contained HIP runtime, kernel table, double-buffered weight uploader, and Graph replay for Qwen 3.5/3.6.
use crate::hip::GpuSampleParams;
use crate::hip_core::{load_hip_library, select_rdna_device};
use libloading::os::windows::Library;
use std::{
    error::Error,
    ffi::{CStr, c_char, c_void},
    path::Path,
    ptr,
    rc::Rc,
};

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MIB: usize = 1024 * 1024;
const PINNED_TRANSFER_CHUNK: usize = 8 * MIB;
const HIP_MEMCPY_H2D: i32 = 1;
const HIP_MEMCPY_D2H: i32 = 2;
const HIP_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;
const HIP_EVENT_DISABLE_TIMING: u32 = 2;
const HIP_HOST_MALLOC_MAPPED: u32 = 0x02;
const HIP_ERROR_NOT_READY: i32 = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitMode {
    Driver,
    Spin,
    Adaptive,
}

impl WaitMode {
    pub(crate) fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("spin") => Self::Spin,
            Some(s) if s.eq_ignore_ascii_case("adaptive") => Self::Adaptive,
            _ => Self::Driver,
        }
    }

    pub(crate) fn from_env() -> Self {
        Self::parse(std::env::var("OMEGA_HIP_WAIT_MODE").ok().as_deref())
    }
}

type HipMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type HipFreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
type HipHostMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
type HipHostGetDevicePointerFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u32) -> i32;
type HipMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type HipMemcpyAsyncFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32;
type HipMemsetAsyncFn = unsafe extern "C" fn(*mut c_void, i32, usize, *mut c_void) -> i32;
type HipStreamCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type HipModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type HipModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type HipModuleLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type HipStreamBeginCaptureFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type HipStreamEndCaptureFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type HipGraphInstantiateFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type HipGraphLaunchFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type HipEventCreateFlagsFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type HipEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;

fn check(call: &str, code: i32) -> Result<()> {
    if code != 0 {
        return Err(format!("{call} returned HIP error {code}").into());
    }
    Ok(())
}

/// 32-byte host/device control block updated once per decode step before Graph replay.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeControl {
    pub token_id: i32,
    pub pos: i32,
    pub sample: GpuSampleParams,
}

const _: () = {
    assert!(std::mem::size_of::<DecodeControl>() == 32);
    assert!(std::mem::offset_of!(DecodeControl, token_id) == 0);
    assert!(std::mem::offset_of!(DecodeControl, pos) == 4);
    assert!(std::mem::offset_of!(DecodeControl, sample) == 8);
};

pub(crate) struct HipApi {
    pub(crate) target: crate::hip_core::Target,
    pub(crate) verified_xtx: bool,
    pub(super) free_at_load: usize,
    pub _lib: Library,
    pub malloc: HipMallocFn,
    pub free: HipFreeFn,
    pub host_malloc: HipHostMallocFn,
    pub host_free: HipFreeFn,
    pub host_get_device_pointer: Option<HipHostGetDevicePointerFn>,
    pub memcpy: HipMemcpyFn,
    pub memcpy_async: HipMemcpyAsyncFn,
    pub memset_async: HipMemsetAsyncFn,
    pub stream_create: HipStreamCreateFn,
    pub stream_sync: HipFreeFn,
    pub stream_query: Option<HipFreeFn>,
    pub stream_destroy: HipFreeFn,
    pub mod_load: HipModuleLoadDataFn,
    pub mod_func: HipModuleGetFunctionFn,
    pub mod_unload: HipFreeFn,
    pub launch: HipModuleLaunchKernelFn,
    pub begin_capture: HipStreamBeginCaptureFn,
    pub end_capture: HipStreamEndCaptureFn,
    pub graph_instantiate: HipGraphInstantiateFn,
    pub graph_launch: HipGraphLaunchFn,
    pub graph_destroy: HipFreeFn,
    pub graph_exec_destroy: HipFreeFn,
    pub event_create: HipEventCreateFlagsFn,
    pub event_record: HipEventRecordFn,
    event_elapsed: unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
    pub event_sync: HipFreeFn,
    pub event_destroy: HipFreeFn,
}

impl HipApi {
    fn load(runtime_bin: &Path) -> Result<Rc<Self>> {
        let lib = load_hip_library(runtime_bin)?;
        let device = select_rdna_device(&lib)?;
        unsafe {
            Ok(Rc::new(Self {
                target: device.target()?,
                verified_xtx: crate::autoconfig::verified_xtx(&device),
                free_at_load: device.vram_free_bytes.min(device.vram_total_bytes),
                malloc: *lib.get(b"hipMalloc")?,
                free: *lib.get(b"hipFree")?,
                host_malloc: *lib.get(b"hipHostMalloc")?,
                host_free: *lib.get(b"hipHostFree")?,
                host_get_device_pointer: lib.get::<HipHostGetDevicePointerFn>(b"hipHostGetDevicePointer").ok().map(|s| *s),
                memcpy: *lib.get(b"hipMemcpy")?,
                memcpy_async: *lib.get(b"hipMemcpyAsync")?,
                memset_async: *lib.get(b"hipMemsetAsync")?,
                stream_create: *lib.get(b"hipStreamCreate")?,
                stream_sync: *lib.get(b"hipStreamSynchronize")?,
                stream_query: lib.get::<HipFreeFn>(b"hipStreamQuery").ok().map(|s| *s),
                stream_destroy: *lib.get(b"hipStreamDestroy")?,
                mod_load: *lib.get(b"hipModuleLoadData")?,
                mod_func: *lib.get(b"hipModuleGetFunction")?,
                mod_unload: *lib.get(b"hipModuleUnload")?,
                launch: *lib.get(b"hipModuleLaunchKernel")?,
                begin_capture: *lib.get(b"hipStreamBeginCapture")?,
                end_capture: *lib.get(b"hipStreamEndCapture")?,
                graph_instantiate: *lib.get(b"hipGraphInstantiate")?,
                graph_launch: *lib.get(b"hipGraphLaunch")?,
                graph_destroy: *lib.get(b"hipGraphDestroy")?,
                graph_exec_destroy: *lib.get(b"hipGraphExecDestroy")?,
                event_create: *lib.get(b"hipEventCreateWithFlags")?,
                event_record: *lib.get(b"hipEventRecord")?,
                event_elapsed: *lib.get(b"hipEventElapsedTime")?,
                event_sync: *lib.get(b"hipEventSynchronize")?,
                event_destroy: *lib.get(b"hipEventDestroy")?,
                _lib: lib,
            }))
        }
    }
}

pub(crate) struct DeviceBuffer {
    api: Rc<HipApi>,
    ptr: *mut c_void,
    len: usize,
}

impl DeviceBuffer {
    pub fn alloc(api: &Rc<HipApi>, len: usize) -> Result<Self> {
        let alloc_len = len.max(16);
        let mut ptr = ptr::null_mut();
        unsafe {
            check("hipMalloc", crate::startup::timed("vram_alloc_ms",||(api.malloc)(&mut ptr, alloc_len)))?;
        }
        Ok(Self {
            api: Rc::clone(api),
            ptr,
            len,
        })
    }

    #[inline]
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn offset(&self, byte_offset: usize) -> *mut c_void {
        debug_assert!(byte_offset <= self.len);
        unsafe { self.ptr.cast::<u8>().add(byte_offset).cast() }
    }

    pub fn zero_async(&self, stream: *mut c_void) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        unsafe {
            check(
                "hipMemsetAsync",
                (self.api.memset_async)(self.ptr, 0, self.len, stream),
            )
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.free)(self.ptr);
            }
        }
    }
}

pub(crate) struct PinnedBytes {
    api: Rc<HipApi>,
    ptr: *mut u8,
    len: usize,
}

impl PinnedBytes {
    pub fn new(api: &Rc<HipApi>, len: usize) -> Result<Self> {
        let alloc_len = len.max(64);
        let mut raw = ptr::null_mut();
        unsafe {
            check("hipHostMalloc", (api.host_malloc)(&mut raw, alloc_len, 0))?;
        }
        Ok(Self {
            api: Rc::clone(api),
            ptr: raw.cast(),
            len: alloc_len,
        })
    }

    #[inline]
    pub fn ptr(&self) -> *const c_void {
        self.ptr.cast()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.cast()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Reusable double-buffered pinned host staging slots (2 × 8 MiB) for async batched
/// H2D/D2H KV cache transfers without per-layer synchronous hipMemcpy barriers.
struct PinnedTransfer {
    api: Rc<HipApi>,
    events: [*mut c_void; 2],
    bufs: [*mut c_void; 2],
    chunk_size: usize,
}

impl PinnedTransfer {
    fn new(api: &Rc<HipApi>, chunk_size: usize) -> Result<Self> {
        let mut this = Self {
            api: Rc::clone(api),
            events: [ptr::null_mut(); 2],
            bufs: [ptr::null_mut(); 2],
            chunk_size,
        };
        for i in 0..2 {
            unsafe {
                check(
                    "hipEventCreateWithFlags(PinnedTransfer)",
                    (api.event_create)(&mut this.events[i], HIP_EVENT_DISABLE_TIMING),
                )?;
                check(
                    "hipHostMalloc(PinnedTransfer)",
                    (api.host_malloc)(&mut this.bufs[i], chunk_size, 0),
                )?;
            }
        }
        Ok(this)
    }
}

impl Drop for PinnedTransfer {
    fn drop(&mut self) {
        unsafe {
            for &e in &self.events {
                if !e.is_null() {
                    let _ = (self.api.event_destroy)(e);
                }
            }
            for &b in &self.bufs {
                if !b.is_null() {
                    let _ = (self.api.host_free)(b);
                }
            }
        }
    }
}

impl Drop for PinnedBytes {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.host_free)(self.ptr.cast());
            }
        }
    }
}

pub(crate) struct PinnedBox<T: Copy> {
    api: Rc<HipApi>,
    ptr: *mut T,
}

impl<T: Copy> PinnedBox<T> {
    pub fn new(api: &Rc<HipApi>, initial: T) -> Result<Self> {
        let mut raw = ptr::null_mut();
        let bytes = std::mem::size_of::<T>().max(16);
        unsafe {
            check("hipHostMalloc", (api.host_malloc)(&mut raw, bytes, 0))?;
            let typed = raw.cast::<T>();
            typed.write(initial);
            Ok(Self {
                api: Rc::clone(api),
                ptr: typed,
            })
        }
    }

    #[inline]
    pub fn ptr(&self) -> *mut c_void {
        self.ptr.cast()
    }

    #[inline]
    pub fn get(&self) -> T {
        unsafe { self.ptr.read() }
    }

    #[inline]
    pub fn set(&mut self, val: T) {
        unsafe {
            self.ptr.write(val);
        }
    }
}

impl<T: Copy> Drop for PinnedBox<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.host_free)(self.ptr.cast());
            }
        }
    }
}

/// Zero-copy mapped pinned host memory accessible by both CPU (atomic/volatile) and GPU
/// via its device pointer (`HIP_HOST_MALLOC_MAPPED` + `hipHostGetDevicePointer`).
/// Allocates 0 bytes of resident GPU VRAM.
pub(crate) struct MappedHostBuf {
    api: Rc<HipApi>,
    host_ptr: *mut u8,
    dev_ptr: *mut c_void,
    len: usize,
}

impl MappedHostBuf {
    pub fn try_new(api: &Rc<HipApi>, len: usize) -> Option<Self> {
        let get_dev_ptr = api.host_get_device_pointer?;
        let alloc_len = len.max(64);
        let mut raw = ptr::null_mut();
        unsafe {
            if (api.host_malloc)(&mut raw, alloc_len, HIP_HOST_MALLOC_MAPPED) != 0 || raw.is_null() {
                return None;
            }
            let mut dev = ptr::null_mut();
            if (get_dev_ptr)(&mut dev, raw, 0) != 0 || dev.is_null() {
                let _ = (api.host_free)(raw);
                return None;
            }
            ptr::write_bytes(raw.cast::<u8>(), 0, alloc_len);
            Some(Self {
                api: Rc::clone(api),
                host_ptr: raw.cast::<u8>(),
                dev_ptr: dev,
                len: alloc_len,
            })
        }
    }

    #[inline]
    pub fn host_u32_ptr(&self, word_idx: usize) -> *mut u32 {
        debug_assert!((word_idx + 1) * 4 <= self.len);
        unsafe { self.host_ptr.cast::<u32>().add(word_idx) }
    }

    #[inline]
    pub fn host_atomic_u32(&self, word_idx: usize) -> &std::sync::atomic::AtomicU32 {
        unsafe { &*self.host_u32_ptr(word_idx).cast::<std::sync::atomic::AtomicU32>() }
    }

    #[inline]
    pub fn host_bytes_mut(&self, byte_offset: usize, len: usize) -> &mut [u8] {
        debug_assert!(byte_offset + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr.add(byte_offset), len) }
    }

    #[inline]
    pub fn dev_offset(&self, byte_offset: usize) -> *mut c_void {
        debug_assert!(byte_offset <= self.len);
        unsafe { self.dev_ptr.cast::<u8>().add(byte_offset).cast() }
    }
}

impl Drop for MappedHostBuf {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = (self.api.host_free)(self.host_ptr.cast());
            }
        }
    }
}

/// 128-byte zero-copy mapped pinned host memory for low-latency completion signaling
/// and small u32 payload readbacks without WDDM hipStreamSynchronize stalls.
/// Layout: [0] = completion seq (AtomicU32), [1..17] = u32 payload (up to 16 words).
struct FastWaitSlot {
    api: Rc<HipApi>,
    host_ptr: *mut u32,
    dev_flag: *mut c_void,
    dev_payload: *mut c_void,
    seq: std::cell::Cell<u32>,
}

impl FastWaitSlot {
    fn try_new(api: &Rc<HipApi>) -> Option<Self> {
        let get_dev_ptr = api.host_get_device_pointer?;
        let mut raw = ptr::null_mut();
        unsafe {
            if (api.host_malloc)(&mut raw, 128, HIP_HOST_MALLOC_MAPPED) != 0 || raw.is_null() {
                return None;
            }
            let mut dev = ptr::null_mut();
            if (get_dev_ptr)(&mut dev, raw, 0) != 0 || dev.is_null() {
                let _ = (api.host_free)(raw);
                return None;
            }
            ptr::write_bytes(raw.cast::<u8>(), 0, 128);
            Some(Self {
                api: Rc::clone(api),
                host_ptr: raw.cast::<u32>(),
                dev_flag: dev,
                dev_payload: dev.cast::<u8>().add(4).cast(),
                seq: std::cell::Cell::new(0),
            })
        }
    }

    #[inline]
    fn next_seq(&self) -> u32 {
        let mut s = self.seq.get().wrapping_add(1);
        if s == 0 {
            s = 1;
        }
        self.seq.set(s);
        s
    }

    #[inline]
    fn flag_atomic(&self) -> &std::sync::atomic::AtomicU32 {
        unsafe { &*self.host_ptr.cast::<std::sync::atomic::AtomicU32>() }
    }

    #[inline]
    fn read_payload(&self, dst: &mut [u32]) {
        unsafe {
            let src = self.host_ptr.add(1);
            for (i, out) in dst.iter_mut().enumerate() {
                *out = ptr::read_volatile(src.add(i));
            }
        }
    }
}

impl Drop for FastWaitSlot {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = (self.api.host_free)(self.host_ptr.cast());
            }
        }
    }
}

pub(crate) struct LoadedModule {
    api: Rc<HipApi>,
    module: *mut c_void,
}

impl LoadedModule {
    pub(crate) fn from_image(api: &Rc<HipApi>, image: crate::hip_core::Images) -> Result<Self> {
        let image=api.target.image(image);
        let mut module = ptr::null_mut();
        unsafe {
            check("hipModuleLoadData", (api.mod_load)(&mut module, image.as_ptr().cast()))?;
        }
        Ok(Self {
            api: Rc::clone(api),
            module,
        })
    }

    pub(crate) fn func(&self, name: &CStr) -> Result<*mut c_void> {
        let mut f = ptr::null_mut();
        unsafe {
            check(
                name.to_str().unwrap_or("hipModuleGetFunction"),
                (self.api.mod_func)(&mut f, self.module, name.as_ptr()),
            )?;
        }
        Ok(f)
    }
}

impl Drop for LoadedModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.api.mod_unload)(self.module);
            }
        }
    }
}

pub(crate) struct CapturedGraph {
    api: Rc<HipApi>,
    exec: *mut c_void,
}

impl CapturedGraph {
    pub fn capture(
        api: &Rc<HipApi>,
        stream: *mut c_void,
        record: impl FnOnce(*mut c_void) -> Result<()>,
    ) -> Result<Self> {
        unsafe {
            check(
                "hipStreamBeginCapture",
                (api.begin_capture)(stream, HIP_CAPTURE_MODE_THREAD_LOCAL),
            )?;
        }
        if let Err(e) = record(stream) {
            let mut abandoned = ptr::null_mut();
            unsafe {
                let _ = (api.end_capture)(stream, &mut abandoned);
                if !abandoned.is_null() {
                    let _ = (api.graph_destroy)(abandoned);
                }
            }
            return Err(e);
        }
        let mut graph = ptr::null_mut();
        let mut exec = ptr::null_mut();
        unsafe {
            check("hipStreamEndCapture", (api.end_capture)(stream, &mut graph))?;
            let code = (api.graph_instantiate)(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0);
            let _ = (api.graph_destroy)(graph);
            check("hipGraphInstantiate", code)?;
        }
        Ok(Self {
            api: Rc::clone(api),
            exec,
        })
    }

    #[inline]
    pub fn launch(&self, stream: *mut c_void) -> Result<()> {
        unsafe { check("hipGraphLaunch", (self.api.graph_launch)(self.exec, stream)) }
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.api.graph_exec_destroy)(self.exec);
            }
        }
    }
}

pub(crate) struct MoeFastKernels {
    pub deltanet_in_proj_w1: *mut c_void,
    pub q8_0_proj_w1: *mut c_void,
    pub gqa_qkv_proj_w1: *mut c_void,
    pub moe_router_scores_w1: *mut c_void,
    pub moe_top8_select_w1: *mut c_void,
    pub moe_gate_up_silu_pack_w1: *mut c_void,
    pub moe_down_accum_add_w1: *mut c_void,
    pub vocab_proj_w1: *mut c_void,
    _mod: LoadedModule,
}

/// Bit-exact 32-bit load + Wave-per-row decode kernels for Dense qwen35/qwen38 models.
pub(crate) struct DenseU32Kernels {
    pub q6_gemv: *mut c_void,
    pub q8_gemv: *mut c_void,
    pub k_gemv: *mut c_void,
    pub k_ffn_gu: *mut c_void,
    pub k_ffn_gu_pack: *mut c_void,
    pub ordered_1: *mut c_void,
    pub ordered_ffn_gu: *mut c_void,
    pub ordered_ffn_gu_pack: *mut c_void,
    pub controls_wave: *mut c_void,
    pub multi2: *mut c_void,
    pub multi3: *mut c_void,
    pub vocab_q6: *mut c_void,
}

pub(crate) struct QwenKernels {
    _qwen_mod: LoadedModule,
    _ordered_mod: Option<LoadedModule>,
    _router_mod: Option<LoadedModule>,
    _topk_mod: Option<LoadedModule>,
    _gdn_trace: Option<LoadedModule>,
    pub parallel_controls: bool,
    pub gdn_tile: Option<[*mut c_void; 2]>,
    _gdn_tile_mod: Option<LoadedModule>,
    _parallel_mod: Option<LoadedModule>,
    _gdn_order: Option<LoadedModule>,
    pub gqa_order: bool,
    pub gqa_batch: Option<[*mut c_void; 3]>,
    _gqa_batch_mod: Option<LoadedModule>,
    pub gqa_parallel: Option<[*mut c_void; 3]>,
    _gqa_parallel_mod: Option<LoadedModule>,
    _gqa_half_mod: Option<LoadedModule>,
    pub gqa_half_v: Option<*mut c_void>,
    _rms_mod: Option<LoadedModule>,
    _down_mod: Option<LoadedModule>,
    _down_probe_mod: Option<LoadedModule>,
    _probe_mod: Option<LoadedModule>,
    pub moe_probe: Option<[*mut c_void; 2]>,
    pub gdn_probe: Option<*mut c_void>,
    _sample_mod: LoadedModule,
    pub wide: Option<[*mut c_void; 3]>,
    pub q3k_mixer: bool,
    pub pack_half: Option<*mut c_void>,
    pub wmma: Option<([*mut c_void; 3], usize)>,
    pub mixer_batch: Option<MixerBatch>,
    pub shared_k: Option<SharedK>,
    pub ffn_pair: Option<([*mut c_void; 2], u32, u32)>,
    pub dense_batch: [Option<(*mut c_void, u32)>; 24],
    pub dense_ordered: Option<([*mut c_void; 3], u32)>,
    pub dense_tile: Option<([*mut c_void; 3], usize)>,
    pub decode_scores: Option<*mut c_void>,
    pub decode_controls: Option<*mut c_void>,
    pub dense_gemv: [Option<*mut c_void>; 2],
    pub dense: Option<[*mut c_void; 4]>,
    _dense: Option<LoadedModule>,
    q3k_embed: Option<LoadedModule>,
    pub q3k_ffn: Option<(*mut c_void, LoadedModule)>,
    pub embed_q8_0: *mut c_void,
    pub rmsnorm_q8: *mut c_void,
    pub rms_vec4: Option<*mut c_void>,
    pub q8_0_proj: *mut c_void,
    pub vocab_proj: *mut c_void,
    pub vocab_argmax: *mut c_void,
    pub deltanet_in_proj: *mut c_void,
    pub gdn_conv_silu_l2: *mut c_void,
    pub gdn_state_step: *mut c_void,
    pub gdn_norm_gate_pack: *mut c_void,
    pub gqa_qkv_proj: *mut c_void,
    pub gqa_qknorm_rope_kv: *mut c_void,
    pub gqa_qknorm_mrope_kv: Option<(*mut c_void, LoadedModule)>,
    pub gqa_decode_split: *mut c_void,
    pub gqa_decode_combine_gate_pack: *mut c_void,
    pub gqa_prefill_attn_gate_pack: *mut c_void,
    pub moe_router_scores: *mut c_void,
    pub moe_top8_select: *mut c_void,
    pub down_pair: Option<[*mut c_void; 2]>,
    _down_pair_mod: Option<LoadedModule>,
    pub gate_pair: Option<[*mut c_void; 2]>,
    _gate_pair_mod: Option<LoadedModule>,
    pub moe_gate_up_silu_pack: *mut c_void,
    pub moe_down_accum_add: *mut c_void,
    pub moe_fast: Option<MoeFastKernels>,
    pub dense_u32: Option<DenseU32Kernels>,
    pub full1:*mut c_void,
    pub full2:*mut c_void,
    pub sample_groups: *mut c_void,
    pub gpu_sample_pass1: *mut c_void,
    pub gpu_sample_pass2: *mut c_void,
    pub omega_signal_seq: *mut c_void,
    pub omega_copy_u32_and_signal: *mut c_void,
}

impl QwenKernels {
    fn load(api: &Rc<HipApi>, dense: bool) -> Result<Self> {
        let dm = if dense {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen38"))?)
        } else { None };
        let setting = std::env::var("QWEN35_Q8_1");
        let mode = setting.as_deref();
        let qwen_img = match mode {
            Ok("ordered") => crate::hip_core::hip_images!("qwen35-ordered"),
            Ok("split-q8") => crate::hip_core::hip_images!("qwen35-split-q8"),
            Ok("order-all") => crate::hip_core::hip_images!("qwen35-order-all"),
            Ok("split-all") => crate::hip_core::hip_images!("qwen35-split-all"),
            Ok("order-q8") => crate::hip_core::hip_images!("qwen35-order-q8"),
            Ok("order-k") => crate::hip_core::hip_images!("qwen35-order-k"),
            Ok("mmvq" | "order-mixer" | "order-moe" | "order-in") => crate::hip_core::hip_images!("qwen35-mmvq"),
            Ok("1") => crate::hip_core::hip_images!("qwen35-q81"),
            Ok("0") | Err(std::env::VarError::NotPresent) => crate::hip_core::hip_images!("qwen35"),
            _ => return Err("invalid QWEN35_Q8_1 mode".into()),
        };
        let sample_img = crate::hip_core::hip_images!("decode-gpu-sample");
        let qm = LoadedModule::from_image(api, qwen_img)?;
        let rms_img = match std::env::var("QWEN35_RMS_VEC4").as_deref() {
            Ok("1") => Some(crate::hip_core::hip_images!("qwen35-rms-vec4")),
            Ok("yx") => Some(crate::hip_core::hip_images!("qwen35-rms-yx")),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("invalid QWEN35_RMS_VEC4 mode".into()),
        };
        if rms_img.is_some() && mode != Ok("order-q8") {
            return Err("QWEN35_RMS_VEC4 requires QWEN35_Q8_1=order-q8".into());
        }
        let rms = rms_img.map(|img| LoadedModule::from_image(api, img)).transpose()?;
        let topk_img = match std::env::var("QWEN35_TOPK_WAVE").as_deref() {
            Ok("1") => Some(crate::hip_core::hip_images!("qwen35-topk-wave")),
            Ok("rank") => Some(crate::hip_core::hip_images!("qwen35-topk-rank")),
            Ok("rank-div") => Some(crate::hip_core::hip_images!("qwen35-topk-rank-div")),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("invalid QWEN35_TOPK_WAVE mode".into()),
        };
        let topk = topk_img.map(|img| LoadedModule::from_image(api, img)).transpose()?;
        let router = (std::env::var("QWEN35_ROUTER_MMVF").as_deref() == Ok("1"))
            .then(|| LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-router")))
            .transpose()?;
        // Both variants have identical activation layouts and kernel signatures.
        let ordered = matches!(mode, Ok("order-mixer" | "order-moe" | "order-in"))
            .then(|| LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-order-q8")))
            .transpose()?;
        let trace_moe = std::env::var("QWEN35_TRACE_MOE").as_deref() == Ok("1");
        let trace_gdn = std::env::var("QWEN35_TRACE_GDN").as_deref() == Ok("1");
        // The Down images also contain matching ordered Gate/Up entry points.
        let gdn_mode = std::env::var("QWEN35_GDN_ORDER");
        let mmvf_gdn = gdn_mode.as_deref() == Ok("mmvf");
        if mmvf_gdn && mode != Ok("order-q8") {
            return Err("GDN mmvf requires QWEN35_Q8_1=order-q8".into());
        }
        let parallel_controls = std::env::var("QWEN35_GDN_PARALLEL").as_deref() == Ok("1");
        if parallel_controls && !mmvf_gdn {
            return Err("QWEN35_GDN_PARALLEL requires QWEN35_GDN_ORDER=mmvf".into());
        }
        let gdn_tile = if std::env::var("QWEN35_GDN_TILE").as_deref() == Ok("1") {
            if !parallel_controls {
                return Err("QWEN35_GDN_TILE requires QWEN35_GDN_PARALLEL=1".into());
            }
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gdn-tile"))?)
        } else { None };
        let parallel = if parallel_controls {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gdn-parallel"))?)
        } else { None };
        let gdn_trace = if mmvf_gdn && trace_gdn {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gdn-mmvf-trace"))?)
        } else { None };
        let gdn_order = if mmvf_gdn {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gdn-mmvf"))?)
        } else if gdn_mode.as_deref() == Ok("1") {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gdn-order"))?)
        } else { None };
        let half_mode = std::env::var("QWEN35_GQA_HALF_V");
        let parallel_gqa = if std::env::var("QWEN35_GQA_PARALLEL").as_deref() == Ok("1") {
            if half_mode.as_deref() != Ok("tree") {
                return Err("QWEN35_GQA_PARALLEL requires QWEN35_GQA_HALF_V=tree".into());
            }
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gqa-parallel"))?)
        } else { None };
        let batch_gqa = if std::env::var("QWEN35_PREFILL_GQA").as_deref() == Ok("1") {
            if parallel_gqa.is_none() {
                return Err("QWEN35_PREFILL_GQA requires QWEN35_GQA_PARALLEL=1".into());
            }
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gqa-batch"))?)
        } else { None };
        let gqa_order = matches!(half_mode.as_deref(), Ok("ordered" | "tree"));
        let half_v = if half_mode.as_deref() == Ok("tree") {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gqa-tree"))?)
        } else if gqa_order {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gqa-order"))?)
        } else if half_mode.as_deref() == Ok("1") {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gqa-half-v"))?)
        } else { None };
        let ordered_gate = std::env::var("QWEN35_ORDER_GATE").as_deref() == Ok("1");
        let down_images = match std::env::var("QWEN35_DOWN").as_deref() {
            Ok("ordered") => Some((crate::hip_core::hip_images!("qwen35-down"),
                                   crate::hip_core::hip_images!("qwen35-down-trace"))),
            Ok("separate") => Some((crate::hip_core::hip_images!("qwen35-down-sum"),
                                    crate::hip_core::hip_images!("qwen35-down-sum-trace"))),
            Ok("shared") => Some((crate::hip_core::hip_images!("qwen35-down-shared"),
                                  crate::hip_core::hip_images!("qwen35-down-shared-trace"))),
            Ok("shared-q6") => Some((crate::hip_core::hip_images!("qwen35-down-q6"),
                                  crate::hip_core::hip_images!("qwen35-down-q6-trace"))),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("invalid QWEN35_DOWN mode".into()),
        };
        if down_images.is_some() && mode != Ok("order-q8") {
            return Err("QWEN35_DOWN requires QWEN35_Q8_1=order-q8".into());
        }
        if ordered_gate && down_images.is_none() {
            return Err("QWEN35_ORDER_GATE requires an ordered QWEN35_DOWN module".into());
        }
        let gate_pair = if std::env::var("QWEN35_GATE_PAIR").as_deref() == Ok("1") {
            if !ordered_gate || std::env::var("QWEN35_DOWN").as_deref() != Ok("shared-q6") {
                return Err("QWEN35_GATE_PAIR requires ORDER_GATE=1 and DOWN=shared-q6".into());
            }
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-gate-pair"))?)
        } else { None };
        let down_pair = if std::env::var("QWEN35_DOWN_PAIR").as_deref() == Ok("1") {
            if gate_pair.is_none() {
                return Err("QWEN35_DOWN_PAIR requires QWEN35_GATE_PAIR=1".into());
            }
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-down-pair"))?)
        } else { None };
        let down = down_images.map(|(img, _)| LoadedModule::from_image(api, img)).transpose()?;
        let down_probe = down_images.filter(|_| trace_moe)
            .map(|(_, img)| LoadedModule::from_image(api, img)).transpose()?;
        if trace_moe && mode != Ok("order-q8") {
            return Err("QWEN35_TRACE_MOE requires QWEN35_Q8_1=order-q8".into());
        }
        if trace_gdn && !matches!(mode, Ok("mmvq" | "order-q8")) {
            return Err("QWEN35_TRACE_GDN requires mmvq or order-q8".into());
        }
        let probe = if trace_moe || trace_gdn {
            Some(LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-trace-q8"))?)
        } else {
            None
        };
        let alt = ordered.as_ref().unwrap_or(&qm);
        let input = if matches!(mode, Ok("order-mixer" | "order-in")) { alt } else { &qm };
        let output = if matches!(mode, Ok("order-mixer")) { alt } else { &qm };
        let moe = if matches!(mode, Ok("order-moe")) { alt } else { &qm };
        let sm = LoadedModule::from_image(api, sample_img)?;
        let dense_u32 = if let Some(module) = &dm {
            let use_u32 = match std::env::var("QWEN38_U32_FAST").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => api.verified_xtx,
            };
            if use_u32 {
                Some(DenseU32Kernels {
                    q6_gemv: module.func(c"dense_q6_gemv_u32")?,
                    q8_gemv: module.func(c"dense_q8_gemv_u32")?,
                    k_gemv: module.func(c"dense_k_gemv_u32")?,
                    k_ffn_gu: module.func(c"dense_k_ffn_gu_u32")?,
                    k_ffn_gu_pack: module.func(c"dense_k_ffn_gu_pack_u32")?,
                    ordered_1: module.func(c"dense_ordered_1_u32")?,
                    ordered_ffn_gu: module.func(c"dense_ordered_ffn_gu_u32")?,
                    ordered_ffn_gu_pack: module.func(c"dense_ordered_ffn_gu_pack_u32")?,
                    controls_wave: module.func(c"dense_decode_controls_wave_u32")?,
                    multi2: module.func(c"dense_multi2_u32")?,
                    multi3: module.func(c"dense_multi3_u32")?,
                    vocab_q6: module.func(c"vocab_proj_q6_u32")?,
                })
            } else {
                None
            }
        } else {
            None
        };
        let moe_fast_env = std::env::var("QWEN35_MOE_FAST");
        let moe_experimental_override = topk.is_some()
            || router.is_some()
            || gdn_order.is_some()
            || parallel.is_some()
            || gdn_tile.is_some()
            || down.is_some()
            || ordered_gate
            || gate_pair.is_some()
            || down_pair.is_some()
            || trace_moe
            || trace_gdn;
        let use_moe_fast = !dense
            && !moe_experimental_override
            && matches!(mode, Ok("0") | Err(std::env::VarError::NotPresent))
            && match moe_fast_env.as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => api.verified_xtx,
            };
        let moe_fast = if use_moe_fast {
            let mf = LoadedModule::from_image(api, crate::hip_core::hip_images!("qwen35-moe-fast"))?;
            Some(MoeFastKernels {
                deltanet_in_proj_w1: mf.func(c"qwen_deltanet_in_proj_w1")?,
                q8_0_proj_w1: mf.func(c"qwen_q8_0_proj_w1")?,
                gqa_qkv_proj_w1: mf.func(c"qwen_gqa_qkv_proj_w1")?,
                moe_router_scores_w1: mf.func(c"qwen_moe_router_scores_w1")?,
                moe_top8_select_w1: mf.func(c"qwen_moe_top8_select_w1")?,
                moe_gate_up_silu_pack_w1: mf.func(c"qwen_moe_gate_up_silu_pack_w1")?,
                moe_down_accum_add_w1: mf.func(c"qwen_moe_down_accum_add_w1")?,
                vocab_proj_w1: mf.func(c"qwen_vocab_proj_w1")?,
                _mod: mf,
            })
        } else {
            None
        };
        let prepack = std::env::var("QWEN38_PREFILL_FAST").as_deref() == Ok("1");
        Ok(Self {
            wide: match &dm {
                Some(module) if prepack && api.target == crate::hip_core::Target::parse("gfx1100")?
                    && std::env::var("QWEN35_PREFILL_V2").as_deref() == Ok("1") =>
                    Some([module.func(c"dense_wide_12")?, module.func(c"dense_wide_13")?,
                          module.func(c"dense_wide_23")?]),
                _ => None,
            },
            q3k_mixer: std::env::var("QWEN35_Q3K_MIXER").as_deref() == Ok("1"),
            pack_half: if prepack && api.target.wmma() {
                dm.as_ref().map(|module|module.func(c"dense_pack_half")).transpose()?
            }else{None},
            wmma: match (&dm, std::env::var("QWEN35_DENSE_WMMA").as_deref()) {
                _ if !api.target.wmma() => None,
                (None, _) | (_, Ok("0") | Err(std::env::VarError::NotPresent)) => None,
                (Some(module), Ok(mode @ ("ffn" | "all" | "auto"))) => Some(([
                    module.func(if prepack {c"dense_half_12"} else {c"dense_wmma_12"})?,
                    module.func(if prepack {c"dense_half_13"} else {c"dense_wmma_13"})?,
                    module.func(if prepack {c"dense_half_23"} else {c"dense_wmma_23"})?,
                ], match mode { "all" => 16, "auto" => 64, _ => usize::MAX })),
                _ => return Err("QWEN35_DENSE_WMMA requires 0, ffn, auto or all".into()),
            },
            mixer_batch: match (&dm, std::env::var("QWEN35_MIXER_BATCH").as_deref()) {
                (None, _) | (_, Ok("0") | Err(std::env::VarError::NotPresent)) => None,
                (Some(module), Ok(mode)) => {
                    if std::env::var("QWEN35_DENSE_ORDER").as_deref() != Ok("1") {
                        return Err("QWEN35_MIXER_BATCH requires QWEN35_DENSE_ORDER=1".into());
                    }
                    // bits: K lanes, IQ4 pair, other wide projections, grouped QK, grouped V
                    let mask=match mode {
                        "k"=>1, "iq"=>2, "wide"=>4, "qk"=>8, "v"=>16,
                        "projv"=>23, "projq"=>15, "proj"=>7, "all"=>31, "kv"=>25, "pair"=>27, "group"=>24,
                        "plain"=>32, "widegroup"=>56, "kiq"=>3, "kother"=>29,
                        _=>return Err("invalid QWEN35_MIXER_BATCH".into()),
                    };
                    let mut wide=[std::ptr::null_mut();24];
                    for fmt in [8,11,12,13,14,20,21,23] {
                        wide[fmt]=module.func(&std::ffi::CString::new(format!("dense_batch_16_{fmt}"))?)?;
                    }
                    Some(MixerBatch {
                        mask, wide, pack:module.func(c"dense_k_lanes")?,
                        k:[module.func(c"dense_k_16_12_0")?,module.func(c"dense_k_16_13_0")?],
                        iq:module.func(c"dense_pair_8_0")?,
                        wave_scores:module.func(c"dense_wave_scores")?,
                        tail_scores:module.func(c"dense_tail_scores")?,
                        tail_values:module.func(c"dense_tail_values")?,
                        scores:module.func(c"dense_group_scores")?,
                        values:module.func(c"dense_group_values")?,
                    })
                }
                _ => return Err("invalid QWEN35_MIXER_BATCH encoding".into()),
            },
            shared_k: match (&dm, std::env::var("QWEN35_FFN_K").as_deref()) {
                (None, _) | (_, Ok("0") | Err(std::env::VarError::NotPresent)) => None,
                (Some(module), Ok(mode @ ("4" | "8" | "16" | "down" | "gate" | "single" | "mix"))) => {
                    if std::env::var("QWEN35_DENSE_ORDER").as_deref() != Ok("1") {
                        return Err("QWEN35_FFN_K requires QWEN35_DENSE_ORDER=1".into());
                    }
                    let tile = mode.parse().unwrap_or(8);
                    let mask = match mode { "down"=>4, "gate"=>3, "single"=>6, "mix"=>5, _=>7 };
                    let mut funcs = [[std::ptr::null_mut();3];2];
                    for (i,row) in funcs.iter_mut().enumerate() {
                        for (j,b) in [0,12,13].into_iter().enumerate() {
                            row[j]=module.func(&std::ffi::CString::new(format!("dense_k_{tile}_{}_{b}",i+12)).unwrap())?;
                        }
                    }
                    Some(SharedK { pack:module.func(c"dense_k_lanes")?, funcs, tile, mask })
                }
                _ => return Err("invalid QWEN35_FFN_K".into()),
            },
            ffn_pair: match (&dm, std::env::var("QWEN35_FFN_PAIR").as_deref()) {
                (None, _) | (_, Ok("0") | Err(std::env::VarError::NotPresent)) => None,
                (Some(module), Ok(mode @ ("4" | "8" | "fuse" | "down" | "rows"))) => {
                    if std::env::var("QWEN35_DENSE_ORDER").as_deref() != Ok("1") {
                        return Err("QWEN35_FFN_PAIR requires QWEN35_DENSE_ORDER=1".into());
                    }
                    let tile = if mode=="4" { 4 } else { 8 };
                    let mask = match mode { "fuse"=>1, "down"=>2, "rows"=>6, _=>7 };
                    let f = |which| module.func(&std::ffi::CString::new(format!("dense_pair_{tile}_{which}")).unwrap());
                    Some(([f(0)?, f(1)?], tile, mask))
                }
                _ => return Err("invalid QWEN35_FFN_PAIR".into()),
            },
            dense_batch: {
                let mut funcs = [None; 24];
                if let Some(module) = &dm {
                    let setting = std::env::var("QWEN35_DENSE_BATCH");
                    let mode = match setting.as_deref() {
                        Ok("0") | Err(std::env::VarError::NotPresent) => "0",
                        Ok(v @ ("1" | "4" | "8" | "16" | "iq" | "k" | "other")) => v,
                        _ => return Err("invalid QWEN35_DENSE_BATCH".into()),
                    };
                    if mode != "0" {
                        if std::env::var("QWEN35_DENSE_ORDER").as_deref() != Ok("1") {
                            return Err("QWEN35_DENSE_BATCH requires QWEN35_DENSE_ORDER=1".into());
                        }
                        for fmt in [8, 11, 12, 13, 14, 20, 21, 23] {
                            let tile = match (mode, fmt) {
                                ("4", _) => 4,
                                ("16", 23) => 16,
                                ("8" | "16", _) => 8,
                                ("iq" | "1", 23) => 8,
                                ("k" | "1", 12 | 13) => 4,
                                ("other" | "1", 8 | 11 | 14 | 20 | 21) => 4,
                                _ => continue,
                            };
                            let name = std::ffi::CString::new(format!("dense_batch_{tile}_{fmt}"))?;
                            funcs[fmt] = Some((module.func(&name)?, tile));
                        }
                    }
                }
                funcs
            },
            dense_ordered: if let Some(module) = &dm {
                let mask = match std::env::var("QWEN35_DENSE_ORDER").as_deref() {
                    Ok("0") | Err(std::env::VarError::NotPresent) => 0,
                    Ok("xs") => 1 << 23,
                    Ok("iq4") => (1 << 20) | (1 << 23),
                    Ok("1") => (1 << 11) | (1 << 20) | (1 << 21) | (1 << 23),
                    _ => return Err("QWEN35_DENSE_ORDER must be 0, xs, iq4 or 1".into()),
                };
                if mask == 0 { None } else { Some(([
                    module.func(c"dense_ordered_1")?,
                    module.func(c"dense_ordered_2")?,
                    module.func(c"dense_ordered_4")?,
                ], mask)) }
            } else { None },
            dense_tile: match (&dm, std::env::var("QWEN35_DENSE_TILE").as_deref()) {
                (None, _) | (_, Err(std::env::VarError::NotPresent) | Ok("0")) => None,
                (Some(module), Ok(width @ ("2" | "4" | "8"))) => Some(([
                    module.func(c"dense_tile_2")?,
                    module.func(c"dense_tile_4")?,
                    module.func(c"dense_tile_8")?,
                ], width.parse()?)),
                _ => return Err("QWEN35_DENSE_TILE must be 0, 2, 4 or 8".into()),
            },
            decode_scores: if api.verified_xtx {
                dm.as_ref().map(|module| module.func(c"dense_decode_scores")).transpose()?
            } else { None },
            decode_controls: if api.verified_xtx {
                let use_u32 = match std::env::var("QWEN38_U32_FAST").as_deref() {
                    Ok("0") => false,
                    Ok("1") => true,
                    _ => true,
                };
                dm.as_ref()
                    .map(|module| {
                        module.func(if use_u32 {
                            c"dense_decode_controls_u32"
                        } else {
                            c"dense_decode_controls"
                        })
                    })
                    .transpose()?
            } else { None },
            dense_gemv: if let Some(module) = &dm {
                let mode = std::env::var("QWEN35_DENSE_GEMV");
                match mode.as_deref() {
                    Err(std::env::VarError::NotPresent) | Ok("0") => [None,None],
                    Ok("iq4") => [Some(module.func(c"dense_iq4_gemv")?),None],
                    Ok("k") => [None,Some(module.func(c"dense_k_gemv")?)],
                    Ok("1") => [Some(module.func(c"dense_iq4_gemv")?),Some(module.func(c"dense_k_gemv")?)],
                    _ => return Err("invalid QWEN35_DENSE_GEMV".into()),
                }
            } else { [None,None] },
            dense: match &dm {
                Some(module) => Some([module.func(c"dense_embed")?,module.func(c"dense_proj")?,
                                      module.func(c"dense_decay")?,module.func(c"qwen_pack_q8")?]),
                None => None,
            },
            _dense: dm,
            q3k_embed: None,
            q3k_ffn: None,
            embed_q8_0: qm.func(c"qwen_embed_q8_0")?,
            rmsnorm_q8: qm.func(c"qwen_rmsnorm_q8")?,
            rms_vec4: rms.as_ref().map(|m| m.func(c"qwen_rmsnorm_q8")).transpose()?,
            gqa_half_v: half_v.as_ref().map(|m| m.func(c"qwen_gqa_half_v")).transpose()?,
            gqa_order,
            _rms_mod: rms,
            q8_0_proj: output.func(c"qwen_q8_0_proj")?,
            vocab_proj: qm.func(c"qwen_vocab_proj")?,
            vocab_argmax: qm.func(c"qwen_vocab_argmax")?,
            deltanet_in_proj: parallel.as_ref().or(gdn_order.as_ref().filter(|_| mmvf_gdn))
                .unwrap_or(input).func(c"qwen_deltanet_in_proj")?,
            parallel_controls,
            gdn_tile: match &gdn_tile {
                Some(module) => Some([module.func(c"qwen_gdn_tile")?,
                                      module.func(c"qwen_deltanet_in_proj")?]),
                None => None,
            },
            _gdn_tile_mod: gdn_tile,
            _parallel_mod: parallel,
            gdn_conv_silu_l2: gdn_order.as_ref().unwrap_or(&qm).func(c"qwen_gdn_conv_silu_l2")?,
            gdn_state_step: qm.func(c"qwen_gdn_state_step")?,
            gdn_norm_gate_pack: gdn_order.as_ref().filter(|_| mmvf_gdn).unwrap_or(&qm).func(c"qwen_gdn_norm_gate_pack")?,
            gqa_qkv_proj: input.func(c"qwen_gqa_qkv_proj")?,
            gqa_qknorm_rope_kv: half_v.as_ref().filter(|_| gqa_order).unwrap_or(&qm)
                .func(c"qwen_gqa_qknorm_rope_kv")?,
            gqa_qknorm_mrope_kv: None,
            gqa_batch: match &batch_gqa {
                Some(m) => Some([m.func(c"qwen_gqa_scores")?, m.func(c"qwen_gqa_probs")?,
                                 m.func(c"qwen_gqa_values")?]),
                None => None,
            },
            _gqa_batch_mod: batch_gqa,
            gqa_parallel: match &parallel_gqa {
                Some(m) => Some([m.func(c"qwen_gqa_scores")?, m.func(c"qwen_gqa_probs")?,
                                 m.func(c"qwen_gqa_values")?]),
                None => None,
            },
            _gqa_parallel_mod: parallel_gqa,
            _gqa_half_mod: half_v,
            _gdn_order: gdn_order,
            gqa_decode_split: qm.func(c"qwen_gqa_decode_split")?,
            gqa_decode_combine_gate_pack: qm.func(c"qwen_gqa_decode_combine_gate_pack")?,
            gqa_prefill_attn_gate_pack: qm.func(c"qwen_gqa_prefill_attn_gate_pack")?,
            moe_router_scores: router.as_ref().unwrap_or(&qm).func(c"qwen_moe_router_scores")?,
            _router_mod: router,
            moe_top8_select: topk.as_ref().unwrap_or(&qm).func(c"qwen_moe_top8_select")?,
            _topk_mod: topk,
            down_pair: match &down_pair {
                Some(module) => Some([module.func(c"qwen_down_pair")?,
                                      module.func(c"qwen_down_fold")?]),
                None => None,
            },
            _down_pair_mod: down_pair,
            gate_pair: match &gate_pair {
                Some(module) => Some([module.func(c"qwen_pair_slots")?,
                                      module.func(c"qwen_moe_gate_up_silu_pack")?]),
                None => None,
            },
            _gate_pair_mod: gate_pair,
            moe_gate_up_silu_pack: down.as_ref().filter(|_| ordered_gate).unwrap_or(moe)
                .func(c"qwen_moe_gate_up_silu_pack")?,
            moe_down_accum_add: down.as_ref().unwrap_or(moe).func(c"qwen_moe_down_accum_add")?,
            moe_fast,
            dense_u32,
            _down_mod: down,
            full1:sm.func(c"qwen_full_pass1")?,
            full2:sm.func(c"qwen_full_pass2")?,
            sample_groups: sm.func(c"qwen_sample_groups")?,
            gpu_sample_pass1: sm.func(c"d2_gpu_sample_pass1")?,
            gpu_sample_pass2: sm.func(c"d2_gpu_sample_pass2")?,
            omega_signal_seq: sm.func(c"omega_signal_seq")?,
            omega_copy_u32_and_signal: sm.func(c"omega_copy_u32_and_signal")?,
            _qwen_mod: qm,
            _ordered_mod: ordered,
            gdn_probe: gdn_trace.as_ref().or(probe.as_ref()).filter(|_| trace_gdn)
                .map(|module| module.func(c"qwen_gdn_norm_gate_pack")).transpose()?,
            moe_probe: match probe.as_ref().filter(|_| trace_moe) {
                Some(module) => Some([down_probe.as_ref().filter(|_| ordered_gate).unwrap_or(module)
                                          .func(c"qwen_moe_gate_up_silu_pack")?,
                                      down_probe.as_ref().unwrap_or(module).func(c"qwen_moe_down_accum_add")?]),
                None => None,
            },
            _probe_mod: probe,
            _gdn_trace: gdn_trace,
            _down_probe_mod: down_probe,
            _sample_mod: sm,
        })
    }
}

pub(crate) struct CompatKernels {
    _mod: LoadedModule,
    pub embed_any: *mut c_void,
    pub embed_one: *mut c_void,
    pub proj_any: *mut c_void,
    pub vocab_any: *mut c_void,
    pub moe_any: *mut c_void,
    #[allow(dead_code)]
    pub pack_q81: *mut c_void,
    pub ssm_decay: *mut c_void,
    pub moe_swiglu_pack: *mut c_void,
    pub moe_merge_add: *mut c_void,
    #[allow(dead_code)]
    pub situ_pack_q81: *mut c_void,
}

pub(crate) struct QwenHip {
    pub api: Rc<HipApi>,
    pub stream: *mut c_void,
    pub kernels: QwenKernels,
    wait_mode: WaitMode,
    fast_wait: Option<FastWaitSlot>,
    vision_module: std::cell::OnceCell<LoadedModule>,
    compat_module: std::cell::OnceCell<CompatKernels>,
    pinned_transfer: std::cell::RefCell<Option<PinnedTransfer>>,
}

impl QwenHip {
    // Resolve once, retaining the module for the lifetime of the function handle.
    pub fn use_q3k_embedding(&mut self) -> Result<()> {
        let module = LoadedModule::from_image(&self.api, crate::hip_core::hip_images!("qwen35-embed-q3k"))?;
        self.kernels.dense.as_mut().ok_or("expected Dense kernels")?[0] = module.func(c"dense_embed_q3k")?;
        self.kernels.q3k_embed = Some(module);
        if self.api.target.wmma() && self.kernels.pack_half.is_some()
            && self.kernels.wmma.is_some()
            && std::env::var("QWEN35_Q3K_PREFILL_FAST").as_deref() == Ok("1") {
            let ffn = LoadedModule::from_image(&self.api, crate::hip_core::hip_images!("qwen35-q3k-prefill"))?;
            self.kernels.q3k_ffn = Some((ffn.func(c"q3k_ffn")?, ffn));
            eprintln!("Q3K_MIXER enabled={}", self.kernels.q3k_mixer);
        }
        Ok(())
    }

    pub fn new(runtime_bin: &Path, dense: bool) -> Result<Self> {
        let api = HipApi::load(runtime_bin)?;
        let mut stream = ptr::null_mut();
        unsafe {
            check("hipStreamCreate", (api.stream_create)(&mut stream))?;
        }
        let kernels = match QwenKernels::load(&api, dense) {
            Ok(k) => k,
            Err(e) => {
                unsafe {
                    let _ = (api.stream_destroy)(stream);
                }
                return Err(e);
            }
        };
        let wait_mode = WaitMode::from_env();
        let fast_wait = if wait_mode != WaitMode::Driver {
            FastWaitSlot::try_new(&api)
        } else {
            None
        };
        Ok(Self {
            api,
            stream,
            kernels,
            wait_mode,
            fast_wait,
            vision_module: std::cell::OnceCell::new(),
            compat_module: std::cell::OnceCell::new(),
            pinned_transfer: std::cell::RefCell::new(None),
        })
    }

    pub fn alloc(&self, len: usize) -> Result<DeviceBuffer> {
        DeviceBuffer::alloc(&self.api, len)
    }

    pub fn pinned_bytes(&self, len: usize) -> Result<PinnedBytes> {
        PinnedBytes::new(&self.api, len)
    }

    pub fn vision_wmma_enabled(&self) -> bool {
        self.api.target.wmma() && std::env::var("OMEGA_VISION_WMMA").as_deref() != Ok("0")
    }

    pub fn vision_module(&self) -> Result<&LoadedModule> {
        if let Some(m) = self.vision_module.get() {
            return Ok(m);
        }
        let m = self.load_vision_module()?;
        let _ = self.vision_module.set(m);
        Ok(self.vision_module.get().unwrap())
    }

    pub fn load_vision_module(&self) -> Result<LoadedModule> {
        LoadedModule::from_image(&self.api, crate::hip_core::hip_images!("vision-vit"))
    }

    /// Lazily loads the standalone `compat-quant` fallback module (0 VRAM / 0 ms for `Fast` models).
    pub fn compat_kernels(&self) -> Result<&CompatKernels> {
        if let Some(ck) = self.compat_module.get() {
            return Ok(ck);
        }
        let m = LoadedModule::from_image(&self.api, crate::hip_core::hip_images!("compat-quant"))?;
        let ck = CompatKernels {
            embed_any: m.func(c"compat_embed_any")?,
            embed_one: m.func(c"compat_embed_one")?,
            proj_any: m.func(c"compat_proj_any")?,
            vocab_any: m.func(c"compat_vocab_any")?,
            moe_any: m.func(c"compat_moe_any")?,
            pack_q81: m.func(c"compat_pack_q81")?,
            ssm_decay: m.func(c"compat_ssm_decay")?,
            moe_swiglu_pack: m.func(c"compat_moe_swiglu_pack")?,
            moe_merge_add: m.func(c"compat_moe_merge_add")?,
            situ_pack_q81: m.func(c"compat_situ_pack_q81")?,
            _mod: m,
        };
        let _ = self.compat_module.set(ck);
        Ok(self.compat_module.get().unwrap())
    }

    pub fn enable_mrope(&mut self) -> Result<()> {
        if self.kernels.gqa_qknorm_mrope_kv.is_none() {
            let m = self.load_vision_module()?;
            let f = m.func(c"qwen_gqa_qknorm_mrope_kv")?;
            self.kernels.gqa_qknorm_mrope_kv = Some((f, m));
        }
        Ok(())
    }

    pub fn pinned<T: Copy>(&self, initial: T) -> Result<PinnedBox<T>> {
        PinnedBox::new(&self.api, initial)
    }

    #[inline]
    pub fn wait_mode(&self) -> WaitMode {
        self.wait_mode
    }

    #[inline]
    pub fn sync(&self) -> Result<()> {
        unsafe { check("hipStreamSynchronize", (self.api.stream_sync)(self.stream)) }
    }

    #[inline]
    pub fn stream_query_kick(&self, stream: *mut c_void) -> Result<()> {
        if let Some(q) = self.api.stream_query {
            let rc = unsafe { q(stream) };
            if rc != 0 && rc != HIP_ERROR_NOT_READY {
                return Err(format!("hipStreamQuery returned HIP error {rc}").into());
            }
        }
        Ok(())
    }

    pub fn alloc_mapped_host(&self, len: usize) -> Option<MappedHostBuf> {
        MappedHostBuf::try_new(&self.api, len)
    }

    fn wait_for_seq(&self, slot: &FastWaitSlot, target: u32) -> Result<()> {
        if let Some(query) = self.api.stream_query {
            let rc = unsafe { (query)(self.stream) };
            if rc != 0 && rc != HIP_ERROR_NOT_READY {
                return Err(format!("hipStreamQuery returned HIP error {rc}").into());
            }
        }
        let start = std::time::Instant::now();
        let flag = slot.flag_atomic();
        loop {
            if flag.load(std::sync::atomic::Ordering::Acquire) == target {
                return Ok(());
            }
            let elapsed = start.elapsed();
            if elapsed >= std::time::Duration::from_secs(2) {
                return self.sync();
            }
            match self.wait_mode {
                WaitMode::Spin => std::hint::spin_loop(),
                WaitMode::Adaptive => {
                    if elapsed < std::time::Duration::from_millis(2) {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                WaitMode::Driver => return self.sync(),
            }
        }
    }

    /// Low-latency stream wait when `OMEGA_HIP_WAIT_MODE=spin|adaptive` and mapped pinned memory
    /// is available; otherwise falls back to `hipStreamSynchronize`.
    #[allow(dead_code)]
    pub fn sync_fast(&self) -> Result<()> {
        let Some(slot) = &self.fast_wait else {
            return self.sync();
        };
        let mut dev_flag = slot.dev_flag;
        let mut seq = slot.next_seq();
        let mut args = [
            std::ptr::addr_of_mut!(dev_flag).cast(),
            std::ptr::addr_of_mut!(seq).cast(),
        ];
        unsafe {
            self.launch(self.kernels.omega_signal_seq, (1, 1, 1), (32, 1, 1), 0, self.stream, &mut args)?;
        }
        self.wait_for_seq(slot, seq)
    }

    /// Copy up to 16 `u32` words directly from device memory into mapped pinned host memory
    /// on the compute stream and wait via low-latency polling. Returns `Ok(false)` when
    /// `OMEGA_HIP_WAIT_MODE=driver` or mapped host pointers are unavailable.
    pub fn read_u32_fast(&self, dev_src: *mut c_void, dst: &mut [u32]) -> Result<bool> {
        let Some(slot) = &self.fast_wait else {
            return Ok(false);
        };
        if dst.is_empty() || dst.len() > 16 {
            return Ok(false);
        }
        let mut src = dev_src;
        let mut dev_dst = slot.dev_payload;
        let mut count = dst.len() as i32;
        let mut dev_flag = slot.dev_flag;
        let mut seq = slot.next_seq();
        let mut args = [
            std::ptr::addr_of_mut!(src).cast(),
            std::ptr::addr_of_mut!(dev_dst).cast(),
            std::ptr::addr_of_mut!(count).cast(),
            std::ptr::addr_of_mut!(dev_flag).cast(),
            std::ptr::addr_of_mut!(seq).cast(),
        ];
        unsafe {
            self.launch(
                self.kernels.omega_copy_u32_and_signal,
                (1, 1, 1),
                (32, 1, 1),
                0,
                self.stream,
                &mut args,
            )?;
        }
        self.wait_for_seq(slot, seq)?;
        slot.read_payload(dst);
        Ok(true)
    }

    #[inline]
    pub fn copy_h2d_async(&self, dst: *mut c_void, src: *const c_void, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        unsafe {
            check(
                "hipMemcpyAsync(H2D)",
                (self.api.memcpy_async)(dst, src, len, HIP_MEMCPY_H2D, self.stream),
            )
        }
    }

    #[inline]
    pub fn copy_d2h_async(&self, dst: *mut c_void, src: *const c_void, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        unsafe {
            check(
                "hipMemcpyAsync(D2H)",
                (self.api.memcpy_async)(dst, src, len, HIP_MEMCPY_D2H, self.stream),
            )
        }
    }

    pub fn copy_h2d_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            check(
                "hipMemcpy(H2D)",
                (self.api.memcpy)(dst, src.as_ptr().cast(), src.len(), HIP_MEMCPY_H2D),
            )
        }
    }

    pub fn copy_d2h_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            check(
                "hipMemcpy(D2H)",
                (self.api.memcpy)(dst.as_mut_ptr().cast(), src, dst.len(), HIP_MEMCPY_D2H),
            )
        }
    }

    /// Whether pinned async KV transfer pipeline is enabled (`OMEGA_PINNED_KV=0` disables for A/B).
    #[inline]
    pub fn pinned_kv_enabled() -> bool {
        std::env::var("OMEGA_PINNED_KV").as_deref() != Ok("0")
    }

    /// Queue direct async H2D copies from already-pinned host pointers and sync once.
    /// Synchronizes on early error via RAII guard so no in-flight DMA outlives the caller's buffers.
    pub fn copy_h2d_pinned_direct(&self, ops: &[(*mut c_void, *const c_void, usize)]) -> Result<()> {
        struct StreamSyncGuard<'a>(&'a QwenHip, bool);
        impl Drop for StreamSyncGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    let _ = self.0.sync();
                }
            }
        }
        let mut guard = StreamSyncGuard(self, false);
        for &(dst, src, len) in ops {
            if len > 0 {
                self.copy_h2d_async(dst, src, len)?;
                guard.1 = true;
            }
        }
        if guard.1 {
            guard.1 = false;
            self.sync()?;
        }
        Ok(())
    }

    /// Queue direct async D2H copies into already-pinned host pointers and sync once.
    /// Synchronizes on early error via RAII guard so no in-flight DMA outlives the caller's buffers.
    pub fn copy_d2h_pinned_direct(&self, ops: &[(*mut c_void, *const c_void, usize)]) -> Result<()> {
        struct StreamSyncGuard<'a>(&'a QwenHip, bool);
        impl Drop for StreamSyncGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    let _ = self.0.sync();
                }
            }
        }
        let mut guard = StreamSyncGuard(self, false);
        for &(dst, src, len) in ops {
            if len > 0 {
                self.copy_d2h_async(dst, src, len)?;
                guard.1 = true;
            }
        }
        if guard.1 {
            guard.1 = false;
            self.sync()?;
        }
        Ok(())
    }

    /// Double-buffered pinned async H2D transfer for multiple pageable host slices.
    /// Packs small slices into 8 MiB pinned staging buffers, overlaps CPU memcpy with
    /// PCIe DMA, and issues a single stream synchronize at the end. Falls back cleanly
    /// to synchronous copies if pinned staging allocation fails.
    pub fn copy_h2d_batched(&self, ops: &[(*mut c_void, &[u8])]) -> Result<()> {
        if ops.iter().all(|(_, src)| src.is_empty()) {
            return Ok(());
        }
        if !Self::pinned_kv_enabled() {
            for &(dst, src) in ops {
                if !src.is_empty() {
                    self.copy_h2d_sync(dst, src)?;
                }
            }
            return Ok(());
        }
        let mut slot_guard = self.pinned_transfer.borrow_mut();
        if slot_guard.is_none() {
            match PinnedTransfer::new(&self.api, PINNED_TRANSFER_CHUNK) {
                Ok(pt) => *slot_guard = Some(pt),
                Err(_) => {
                    drop(slot_guard);
                    for &(dst, src) in ops {
                        if !src.is_empty() {
                            self.copy_h2d_sync(dst, src)?;
                        }
                    }
                    return Ok(());
                }
            }
        }
        struct StreamSyncGuard<'a>(&'a QwenHip, bool);
        impl Drop for StreamSyncGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    let _ = self.0.sync();
                }
            }
        }
        let mut guard = StreamSyncGuard(self, false);
        let pt = slot_guard.as_ref().unwrap();
        let chunk_size = pt.chunk_size;
        let mut in_flight = [false; 2];
        let mut s = 0usize;
        let mut slot_off = 0usize;
        let mut pending: Vec<(usize, *mut c_void, usize)> = Vec::with_capacity(64);

        let flush = |s: &mut usize,
                     slot_off: &mut usize,
                     in_flight: &mut [bool; 2],
                     pending: &mut Vec<(usize, *mut c_void, usize)>,
                     guard: &mut StreamSyncGuard<'_>|
         -> Result<()> {
            if pending.is_empty() {
                return Ok(());
            }
            let cur = *s;
            unsafe {
                for (off, dst, len) in pending.drain(..) {
                    check(
                        "batched H2D hipMemcpyAsync",
                        (self.api.memcpy_async)(
                            dst,
                            pt.bufs[cur].cast::<u8>().add(off).cast(),
                            len,
                            HIP_MEMCPY_H2D,
                            self.stream,
                        ),
                    )?;
                    guard.1 = true;
                }
                check(
                    "batched H2D hipEventRecord",
                    (self.api.event_record)(pt.events[cur], self.stream),
                )?;
            }
            in_flight[cur] = true;
            *s = cur ^ 1;
            *slot_off = 0;
            if in_flight[*s] {
                unsafe {
                    check(
                        "batched H2D hipEventSynchronize",
                        (self.api.event_sync)(pt.events[*s]),
                    )?;
                }
                in_flight[*s] = false;
            }
            Ok(())
        };

        for &(dst, src) in ops {
            let mut rem = 0usize;
            while rem < src.len() {
                if slot_off == chunk_size {
                    flush(&mut s, &mut slot_off, &mut in_flight, &mut pending, &mut guard)?;
                }
                let take = (src.len() - rem).min(chunk_size - slot_off);
                unsafe {
                    ptr::copy_nonoverlapping(
                        src.as_ptr().add(rem),
                        pt.bufs[s].cast::<u8>().add(slot_off),
                        take,
                    );
                    pending.push((slot_off, dst.cast::<u8>().add(rem).cast(), take));
                }
                slot_off += take;
                rem += take;
            }
        }
        flush(&mut s, &mut slot_off, &mut in_flight, &mut pending, &mut guard)?;
        guard.1 = false;
        self.sync()?;
        Ok(())
    }

    /// Double-buffered pinned async D2H transfer into multiple pageable host slices.
    /// Overlaps GPU→pinned PCIe DMA on slot `s` with CPU copy out of slot `1 - s`.
    /// Falls back cleanly to synchronous copies if pinned staging allocation fails.
    pub fn copy_d2h_batched(&self, ops: &mut [(*mut c_void, &mut [u8])]) -> Result<()> {
        if ops.iter().all(|(_, dst)| dst.is_empty()) {
            return Ok(());
        }
        if !Self::pinned_kv_enabled() {
            for (src, dst) in ops.iter_mut() {
                if !dst.is_empty() {
                    self.copy_d2h_sync(dst, *src)?;
                }
            }
            return Ok(());
        }
        let mut slot_guard = self.pinned_transfer.borrow_mut();
        if slot_guard.is_none() {
            match PinnedTransfer::new(&self.api, PINNED_TRANSFER_CHUNK) {
                Ok(pt) => *slot_guard = Some(pt),
                Err(_) => {
                    drop(slot_guard);
                    for (src, dst) in ops.iter_mut() {
                        if !dst.is_empty() {
                            self.copy_d2h_sync(dst, *src)?;
                        }
                    }
                    return Ok(());
                }
            }
        }
        struct StreamSyncGuard<'a>(&'a QwenHip, bool);
        impl Drop for StreamSyncGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    let _ = self.0.sync();
                }
            }
        }
        let mut guard = StreamSyncGuard(self, false);
        let pt = slot_guard.as_ref().unwrap();
        let chunk_size = pt.chunk_size;
        let mut in_flight = [false; 2];
        let mut pending: [Vec<(usize, *mut u8, usize)>; 2] =
            [Vec::with_capacity(64), Vec::with_capacity(64)];
        let mut s = 0usize;
        let mut slot_off = 0usize;

        let drain_slot = |idx: usize,
                          in_flight: &mut [bool; 2],
                          pending: &mut [Vec<(usize, *mut u8, usize)>; 2]|
         -> Result<()> {
            if !in_flight[idx] {
                return Ok(());
            }
            unsafe {
                check(
                    "batched D2H hipEventSynchronize",
                    (self.api.event_sync)(pt.events[idx]),
                )?;
                for (off, dst_ptr, len) in pending[idx].drain(..) {
                    ptr::copy_nonoverlapping(
                        pt.bufs[idx].cast::<u8>().add(off),
                        dst_ptr,
                        len,
                    );
                }
            }
            in_flight[idx] = false;
            Ok(())
        };

        let commit_slot = |s: &mut usize,
                           slot_off: &mut usize,
                           in_flight: &mut [bool; 2],
                           pending: &mut [Vec<(usize, *mut u8, usize)>; 2]|
         -> Result<()> {
            if pending[*s].is_empty() {
                return Ok(());
            }
            let cur = *s;
            unsafe {
                check(
                    "batched D2H hipEventRecord",
                    (self.api.event_record)(pt.events[cur], self.stream),
                )?;
            }
            in_flight[cur] = true;
            let next = cur ^ 1;
            drain_slot(next, in_flight, pending)?;
            *s = next;
            *slot_off = 0;
            Ok(())
        };

        for (src, dst) in ops.iter_mut() {
            let src_dev = *src;
            let mut rem = 0usize;
            while rem < dst.len() {
                if slot_off == chunk_size {
                    commit_slot(&mut s, &mut slot_off, &mut in_flight, &mut pending)?;
                }
                let take = (dst.len() - rem).min(chunk_size - slot_off);
                unsafe {
                    check(
                        "batched D2H hipMemcpyAsync",
                        (self.api.memcpy_async)(
                            pt.bufs[s].cast::<u8>().add(slot_off).cast(),
                            src_dev.cast::<u8>().add(rem).cast(),
                            take,
                            HIP_MEMCPY_D2H,
                            self.stream,
                        ),
                    )?;
                    guard.1 = true;
                    pending[s].push((slot_off, dst.as_mut_ptr().add(rem), take));
                }
                slot_off += take;
                rem += take;
            }
        }
        commit_slot(&mut s, &mut slot_off, &mut in_flight, &mut pending)?;
        drain_slot(0, &mut in_flight, &mut pending)?;
        drain_slot(1, &mut in_flight, &mut pending)?;
        guard.1 = false;
        Ok(())
    }

    #[inline]
    pub unsafe fn launch(
        &self,
        func: *mut c_void,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        stream: *mut c_void,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        check(
            "hipModuleLaunchKernel",
            unsafe {
                (self.api.launch)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_bytes,
                    stream,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
        )
    }

    /// Double-buffered 32 MiB×2 pinned sequential reader + async DMA H2D uploader.
    pub fn upload_file_region(
        &self,
        path: &Path,
        file_offset: u64,
        total_len: usize,
    ) -> Result<DeviceBuffer> {
        let dst = self.alloc(total_len)?;
        struct PinnedSlots {
            api: Rc<HipApi>,
            events: [*mut c_void; 2],
            bufs: [*mut c_void; 2],
        }
        impl Drop for PinnedSlots {
            fn drop(&mut self) {
                unsafe {
                    for &e in &self.events {
                        if !e.is_null() {
                            let _ = (self.api.event_destroy)(e);
                        }
                    }
                    for &b in &self.bufs {
                        if !b.is_null() {
                            let _ = (self.api.host_free)(b);
                        }
                    }
                }
            }
        }

        let chunk_size = (32 * MIB).min(total_len.max(1));
        let allocation=std::time::Instant::now();
        let mut slots = PinnedSlots {
            api: Rc::clone(&self.api),
            events: [ptr::null_mut(); 2],
            bufs: [ptr::null_mut(); 2],
        };
        for i in 0..2 {
            unsafe {
                check(
                    "hipEventCreateWithFlags",
                    (self.api.event_create)(&mut slots.events[i], HIP_EVENT_DISABLE_TIMING),
                )?;
                check(
                    "hipHostMalloc(32MiB)",
                    (self.api.host_malloc)(&mut slots.bufs[i], chunk_size, 0),
                )?;
            }
        }


        crate::startup::add("vram_alloc_ms",allocation.elapsed());
        crate::weight_io::pipeline(path,file_offset,total_len,|fill|{
            let begin=std::time::Instant::now();
            let mut read=std::time::Duration::ZERO;
            let mut in_flight = [false; 2];
            let mut offset = 0usize;
            let mut step = 0usize;
            while offset < total_len {
                let s = step & 1;
                let len = (total_len - offset).min(chunk_size);
                unsafe {
                    if in_flight[s] {
                        check("hipEventSynchronize", (self.api.event_sync)(slots.events[s]))?;
                    }
                    let host_slice = std::slice::from_raw_parts_mut(slots.bufs[s].cast::<u8>(), len);
                    let t=std::time::Instant::now();
                    fill(host_slice)?;
                    read+=t.elapsed();
                    check(
                        "preload hipMemcpyAsync",
                        (self.api.memcpy_async)(
                            dst.offset(offset),
                            slots.bufs[s].cast_const(),
                            len,
                            HIP_MEMCPY_H2D,
                            self.stream,
                        ),
                    )?;
                    check(
                        "hipEventRecord",
                        (self.api.event_record)(slots.events[s], self.stream),
                    )?;
                }
                in_flight[s] = true;
                offset += len;
                step += 1;
            }
            self.sync()?;
            crate::startup::transfer(read,begin.elapsed().saturating_sub(read),total_len);
            Ok(dst)
        })
    }
}

impl Drop for QwenHip {
    fn drop(&mut self) {
        // Release pinned staging buffers and events before destroying the stream.
        let _ = self.pinned_transfer.borrow_mut().take();
        if !self.stream.is_null() {
            unsafe {
                let _ = (self.api.stream_destroy)(self.stream);
            }
        }
    }
}

/// Timed events are only allocated for explicit, non-captured prefill diagnostics.
pub(crate) struct PrefillEvents<'a> {
    api: &'a HipApi,
    stream: *mut c_void,
    events: Vec<*mut c_void>,
    labels: Vec<&'static str>,
}

impl<'a> PrefillEvents<'a> {
    pub fn new(api: &'a HipApi, stream: *mut c_void, count: usize) -> Result<Self> {
        let mut this = Self { api, stream, events: Vec::with_capacity(count), labels: Vec::with_capacity(count) };
        for _ in 0..count {
            let mut e = ptr::null_mut();
            unsafe { check("hipEventCreateWithFlags", (api.event_create)(&mut e, 0))?; }
            this.events.push(e);
        }
        this.mark("start")?;
        Ok(this)
    }

    pub fn mark(&mut self, label: &'static str) -> Result<()> {
        let &event = self.events.get(self.labels.len()).ok_or("prefill event capacity exceeded")?;
        unsafe { check("hipEventRecord", (self.api.event_record)(event, self.stream))?; }
        self.labels.push(label);
        Ok(())
    }

    pub fn restart(&mut self) -> Result<()> {
        self.labels.clear();
        self.mark("start")
    }

    pub fn totals(&self) -> Result<std::collections::BTreeMap<&'static str, f32>> {
        let mut sums = std::collections::BTreeMap::<_, f32>::new();
        let events = &self.events[..self.labels.len()];
        let wait=std::time::Instant::now();
        unsafe {
            check("hipEventSynchronize", (self.api.event_sync)(events[events.len()-1]))?;
            // Host wait overlaps the events above. Never add it to GPU time.
            sums.insert("host_event_wait",wait.elapsed().as_secs_f32()*1000.);
            for (pair,label) in events.windows(2).zip(&self.labels[1..]) {
                let mut ms = 0.0;
                check("hipEventElapsedTime", (self.api.event_elapsed)(&mut ms, pair[0], pair[1]))?;
                *sums.entry(*label).or_default() += ms;
            }
        }
        Ok(sums)
    }

    pub fn report(&self, width: usize) -> Result<()> {
        let sums = self.totals()?;
        eprintln!("QWEN_PREFILL_EVENTS {}", serde_json::json!({"width": width, "ms": sums}));
        Ok(())
    }
}

impl Drop for PrefillEvents<'_> {
    fn drop(&mut self) {
        for &e in &self.events {
            unsafe { (self.api.event_destroy)(e); }
        }
    }
}

pub(crate) struct SharedK {
    pub pack: *mut c_void,
    pub funcs: [[*mut c_void;3];2],
    pub tile: u32,
    pub mask: u32,
}

pub(crate) struct MixerBatch {
    pub mask: u32,
    pub pack: *mut c_void,
    pub k: [*mut c_void;2],
    pub wide: [*mut c_void;24],
    pub iq: *mut c_void,
    pub wave_scores: *mut c_void,
    pub tail_scores: *mut c_void,
    pub tail_values: *mut c_void,
    pub scores: *mut c_void,
    pub values: *mut c_void,
}

#[cfg(test)]
mod wait_mode_tests {
    use super::WaitMode;

    #[test]
    fn parse_wait_mode_defaults_and_variants() {
        assert_eq!(WaitMode::parse(None), WaitMode::Driver);
        assert_eq!(WaitMode::parse(Some("")), WaitMode::Driver);
        assert_eq!(WaitMode::parse(Some("driver")), WaitMode::Driver);
        assert_eq!(WaitMode::parse(Some("invalid")), WaitMode::Driver);
        assert_eq!(WaitMode::parse(Some("spin")), WaitMode::Spin);
        assert_eq!(WaitMode::parse(Some("SPIN")), WaitMode::Spin);
        assert_eq!(WaitMode::parse(Some("adaptive")), WaitMode::Adaptive);
        assert_eq!(WaitMode::parse(Some(" Adaptive ")), WaitMode::Adaptive);
    }
}
