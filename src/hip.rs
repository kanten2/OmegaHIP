//! Windows HIP C ABI, loaded only for native GPU work.
use libloading::os::windows::Library;
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    error::Error,
    ffi::{CStr, c_char, c_void},
    mem::{offset_of, size_of, size_of_val},
    path::Path,
    ptr,
    rc::Rc,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuSampleParams {
    pub u: f64,
    pub temperature: f64,
    pub top_p: f64,
}
#[path = "hip_feature_tap.rs"]
mod feature_tap;
#[path = "hip_dflash.rs"]
pub(crate) mod dflash;
pub(crate) use feature_tap::{FeaturePoint, TargetFeatureTap, TargetFeedback};
#[path = "hip_events.rs"]
mod hip_events;
#[path = "hip_decode_trace.rs"]
mod decode_trace;
pub(crate) use decode_trace::decode_launch_profile_enabled;
#[path = "hip_step_graph.rs"]
mod step_graph;
#[path = "hip_verify_graph.rs"]
mod verify_graph;
pub(crate) use verify_graph::{VerifyGraphKey, VerifyScratch};
#[path = "hip_decode_attention.rs"]
mod decode_attention;
pub(crate) use decode_attention::{AdjacentKv, DecodeAttention, DecodeFfn, LayerHistory};
type Free = unsafe extern "C" fn(*mut c_void) -> i32;
type MemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
const HIP_OUT_OF_MEMORY: i32 = 2;
const MIB: usize = 1024 * 1024;
const MAX_PREFILL_BATCH: usize = 512;
const DEFAULT_PREFILL_WIDTH: usize = 8;
pub(crate) const LONG_PREFILL_MIN_TOKENS: usize = 1298;
const EXPERT_IDS: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
type CopyMemory = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type Gemv = unsafe extern "C" fn(i32, *const u8, usize, i32, i32, *const u16, *mut f32, *mut c_void) -> i32;
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ExpertMatrix {
    data: *const u8,
    scales: *const u8,
    row_step: i32,
    scale: f32,
}

#[repr(C)]
#[derive(Default)]
struct ExpertBatchHeader {
    bank: [ExpertMatrix; EXPERT_IDS.len()],
    up_bank: [ExpertMatrix; EXPERT_IDS.len()],
    router: [f32; EXPERT_IDS.len()],
}

// Every byte in the header is initialized before it is copied to the GPU.
const _: () = {
    assert!(
        size_of::<ExpertMatrix>() == 2 * size_of::<*const u8>() + size_of::<i32>() + size_of::<f32>()
    );
    assert!(
        size_of::<ExpertBatchHeader>() == EXPERT_IDS.len() * (2 * size_of::<ExpertMatrix>() + size_of::<f32>())
    );
    assert!(size_of::<ExpertBatchHeader>() % 4 == 0);
};

impl ExpertBatchHeader {
    fn pack(&self, activation: &[u16], staging: &mut Vec<u8>) {
        let header_bytes = size_of::<Self>();
        let activation_bytes = size_of_val(activation);
        staging.resize(header_bytes + activation_bytes, 0);
        // The C-layout header has no padding. Its fields and the FP16 words
        // occupy disjoint, initialized regions in the staging buffer.
        unsafe {
            let dst = staging.as_mut_ptr();
            ptr::copy_nonoverlapping(ptr::from_ref(self).cast::<u8>(), dst, header_bytes);
            ptr::copy_nonoverlapping(
                activation.as_ptr().cast(),
                dst.add(header_bytes),
                activation_bytes,
            );
        }
    }
}

type Expert = unsafe extern "C" fn(*const ExpertMatrix, *const i32, i32, i32, i32,
    *const u16, i32, *mut f32, *mut c_void) -> i32;
type GroupedGemm = unsafe extern "C" fn(
    *const u8, usize, *const f32, i32, i32, i32, i32, i32, *const i32, usize,
    *const u16, usize, i32, *mut f32, *mut c_void, usize, *mut c_void,
) -> i32;
type WeightedDown = unsafe extern "C" fn(*const ExpertMatrix, *const i32, i32, i32, i32,
    *const u16, i32, *const f32, *mut f32, *mut c_void) -> i32;
type FusedGateUp = unsafe extern "C" fn(
    *const ExpertMatrix,
    *const ExpertMatrix,
    *const i32,
    i32,
    i32,
    i32,
    *const u16,
    i32,
    f32,
    f32,
    *mut f32,
    *mut c_void,
) -> i32;

#[derive(Clone, Copy)]
pub(crate) enum Nvfp4Batch<'a> {
    Projection,
    WeightedDown(&'a [(f32, f32)]),
    PrefillWeighted(&'a [(f32, f32)]),
    GateUp(&'a [f32]),
}
type ModuleLaunch = unsafe extern "C" fn(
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

struct CompatInklingKernels {
    module: *mut c_void,
    unload: Free,
    launch: ModuleLaunch,
    pack_q81: *mut c_void,
    moe_any: *mut c_void,
    situ_pack_q81: *mut c_void,
    moe_merge_add: *mut c_void,
}

impl Drop for CompatInklingKernels {
    fn drop(&mut self) {
        unsafe {
            (self.unload)(self.module);
        }
    }
}

struct KernelModule {
    module: *mut c_void,
    kernel: *mut c_void,
    unload: Free,
    launch: ModuleLaunch,
}

impl Drop for KernelModule {
    fn drop(&mut self) {
        unsafe {
            (self.unload)(self.module);
        }
    }
}

fn status(call: &str, code: i32) -> Result<()> {
    if code != 0 { return Err(format!("{call} returned HIP error {code}").into()); }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct WeightKey {
    model: u64,
    address: usize,
    bytes: usize,
}

#[derive(Default, serde::Serialize)]
pub(crate) struct ExpertTransfers {
    weight_copy_calls:u64,
    weight_copy_bytes:u64,
    packed_scale_bytes:u64,
    input_calls: u64,
    input_bytes: u64,
    input_seconds: f64,
    first_calls: u64,
    first_bytes: u64,
    first_seconds: f64,
    repeat_calls: u64,
    repeat_bytes: u64,
    repeat_seconds: f64,
}

#[derive(Default)]
struct WeightCache {
    entries: HashMap<WeightKey, (u64, Rc<Buffer>)>,
    oldest: BTreeMap<u64, WeightKey>,
    clock: u64,
    bytes: usize,
    limit: usize,
}

impl WeightCache {
    fn get(&mut self, key: WeightKey) -> Option<Rc<Buffer>> {
        let (stamp, buffer) = self.entries.get_mut(&key)?;
        self.oldest.remove(stamp);
        self.clock += 1;
        *stamp = self.clock;
        self.oldest.insert(*stamp, key);
        Some(Rc::clone(buffer))
    }

    fn evict_oldest(&mut self) -> bool {
        let Some((_, key)) = self.oldest.pop_first() else {
            return false;
        };
        self.entries.remove(&key);
        self.bytes -= key.bytes;
        true
    }

    fn make_room(&mut self, bytes: usize) -> bool {
        if bytes > self.limit {
            return false;
        }
        while self.bytes > self.limit - bytes {
            if !self.evict_oldest() {
                return false;
            }
        }
        true
    }

    fn insert(&mut self, key: WeightKey, buffer: Rc<Buffer>) {
        self.clock += 1;
        self.oldest.insert(self.clock, key);
        self.entries.insert(key, (self.clock, buffer));
        self.bytes += key.bytes;
    }
}

#[derive(Default)]
struct ExpertScratch {
    vocab_groups: Option<Buffer>,
    vocab_id: Option<Buffer>,
    group_slots: Option<Buffer>,
    output_verify_gate: Option<Buffer>,
    down_slots: Option<Buffer>,
    route_scores: Option<Buffer>,
    activation: Option<Buffer>,
    output: Option<Buffer>,
    ids: Option<Buffer>,
    batch_input: Option<Buffer>,
    batch_staging: Vec<u8>,
    resident_gates: Option<Buffer>,
    expanded_input: Option<Buffer>,
    resident_down: Option<Buffer>,
    resident_scales: Option<Buffer>,
    resident_hidden: Option<Buffer>,
    resident_raw: Option<Buffer>,
    grouped_workspace: Option<Buffer>,
    qk_dynamic: Option<Buffer>,
}

// Owned by a single prefill call, indexed by layer visit (including loop visits).
#[derive(Default)]
pub(crate) struct QkHistory {
    buffer: Option<Buffer>,
    uploaded: usize,
}
impl QkHistory {
    pub(crate) fn truncate(&mut self,len:usize) {self.uploaded=self.uploaded.min(len);}
}

#[derive(Default)]
pub(crate) struct ScoreBias {
    table: Option<Buffer>,
    params: Option<Buffer>,
    extent: usize,
    param_count: usize,
}

#[cfg(feature = "attention-profile")]
#[derive(Default, Copy, Clone, Debug)]
pub(crate) struct QkCopies {
    // (copy calls, bytes); Q readback counts the fused gate+Q call, bytes are Q alone.
    pub query_read: (usize,usize),
    pub key_read: (usize,usize),
    pub query_send: (usize,usize),
    pub key_send: (usize,usize),
    pub existing_key_bytes: usize,
    pub cached_key_read: (usize,usize),
    pub conv_tail_read: (usize,usize),
}

#[derive(Default)]
pub(crate) struct ResidentFfn {
    normalized: Option<Buffer>,
    half: Option<Buffer>,
    tokens: usize,
}

#[derive(Default)]
pub(crate) struct DeviceProjection {
    buffer: Option<Buffer>,
    pub(crate) rows: usize,
    staging_ring: bool,
}

#[derive(Default)]
pub(crate) struct BatchHistory {
    pub(crate) keys: ResidentKeys,
    pub(crate) raw_values: DeviceProjection,
    pub(crate) values: QkHistory,
    pub(crate) o_ring: DeviceProjection,
    pub(crate) ffn_ring: DeviceProjection,
}

impl BatchHistory {
    fn ring_parts(pos:usize,n:usize,capacity:usize)->(usize,usize,usize) {
        let start=pos%capacity;
        let first=n.min(capacity-start);
        (start,first,n-first)
    }
    fn planes(&self)->[Option<&Buffer>;6] {
        [self.keys.clipped.as_ref(),self.values.buffer.as_ref(),self.keys.raw.buffer.as_ref(),
         self.raw_values.buffer.as_ref(),self.o_ring.buffer.as_ref(),self.ffn_ring.buffer.as_ref()]
    }

    fn copy_rows(&self,rt:&Runtime,dst:&Self,plane:usize,from:usize,to:usize,rows:usize)->Result<()> {
        if rows==0 {return Ok(());}
        let src=self.planes()[plane].ok_or("missing source history plane")?;
        let out=dst.planes()[plane].ok_or("missing destination history plane")?;
        let cols=match plane {0..=3=>self.keys.raw.rows,4=>self.o_ring.rows,_=>self.ffn_ring.rows};
        let stride=cols*size_of::<f32>();
        if cols==0 || (from+rows)*stride>src.bytes || (to+rows)*stride>out.bytes {
            return Err("history copy exceeds allocation".into());
        }
        unsafe {status("copy history rows",rt.copy_counted(out.raw.cast::<u8>().add(to*stride).cast(),
            src.raw.cast::<u8>().add(from*stride).cast(),rows*stride,3))}
    }

    pub(crate) fn allocate_staging(&self, rt: &Runtime, seed: usize, width: usize) -> Result<Self> {
        let n = seed + width;
        let projection = |cols, ring| -> Result<DeviceProjection> {
            Ok(DeviceProjection { buffer: Some(rt.allocate(n * cols * 4)?), rows: cols, staging_ring: ring })
        };
        let cols = self.keys.raw.rows;
        Ok(Self {
            keys: ResidentKeys { raw: projection(cols, false)?, clipped: Some(rt.allocate(n * cols * 4)?), ..Default::default() },
            raw_values: projection(cols, false)?,
            values: QkHistory { uploaded: seed, buffer: Some(rt.allocate(n * cols * 4)?) },
            o_ring: projection(self.o_ring.rows, true)?,
            ffn_ring: projection(self.ffn_ring.rows, true)?,
        })
    }

    pub(super) fn committed_ptrs(&self) -> Result<[*mut c_void; 6]> {
        let p = self.planes();
        Ok([
            p[0].ok_or("missing committed clipped k")?.raw,
            p[1].ok_or("missing committed values")?.raw,
            p[2].ok_or("missing committed raw k")?.raw,
            p[3].ok_or("missing committed raw v")?.raw,
            p[4].ok_or("missing committed o_ring")?.raw,
            p[5].ok_or("missing committed ffn_ring")?.raw,
        ])
    }

    pub(crate) fn staging(&self,rt:&Runtime,len:usize,width:usize)->Result<Self> {
        if !(2..=16).contains(&width) || len!=self.values.uploaded {return Err("invalid staging range".into());}
        let seed=len.min(3);
        let n=seed+width;
        let projection=|cols,ring|->Result<DeviceProjection>{
            Ok(DeviceProjection{buffer:Some(rt.allocate(n*cols*4)?),rows:cols,staging_ring:ring})
        };
        let cols=self.keys.raw.rows;
        let dst=Self{
            keys:ResidentKeys{raw:projection(cols,false)?,clipped:Some(rt.allocate(n*cols*4)?),..Default::default()},
            raw_values:projection(cols,false)?,values:QkHistory{uploaded:seed,buffer:Some(rt.allocate(n*cols*4)?)},
            o_ring:projection(self.o_ring.rows,true)?,ffn_ring:projection(self.ffn_ring.rows,true)?,
        };
        for plane in 2..6 {
            if plane<4 {self.copy_rows(rt,&dst,plane,len-seed,0,seed)?;}
            else {
                let (start,first,rest)=Self::ring_parts(len-seed,seed,rt.conv_ring_rows());
                self.copy_rows(rt,&dst,plane,start,0,first)?;
                self.copy_rows(rt,&dst,plane,0,first,rest)?;
            }
        }
        Ok(dst)
    }

    pub(crate) fn copy_accepted(&self,rt:&Runtime,dst:&Self,len:usize,a:usize)->Result<()> {
        let seed=len.min(3);
        if dst.values.uploaded!=len || seed+a>self.values.uploaded {return Err("invalid accepted range".into());}
        for plane in 0..4 {self.copy_rows(rt,dst,plane,seed,len,a)?;}
        let (start,first,rest)=Self::ring_parts(len,a,rt.conv_ring_rows());
        for plane in 4..6 {
            self.copy_rows(rt,dst,plane,seed,start,first)?;
            self.copy_rows(rt,dst,plane,seed+first,0,rest)?;
        }
        Ok(())
    }

    pub(crate) fn publish(&mut self,len:usize) {self.values.uploaded=len;}
    pub(crate) fn restore_prompt(&mut self,rt:&Runtime,seed:&Self,len:usize)->Result<()> {
        let count=len.min(3);
        let (start,first,rest)=Self::ring_parts(len-count,count,rt.conv_ring_rows());
        for plane in 4..6 {
            seed.copy_rows(rt,self,plane,0,start,first)?;
            seed.copy_rows(rt,self,plane,first,0,rest)?;
        }
        self.publish(len);
        Ok(())
    }
    pub(crate) fn recover_prefix(&mut self,prefix:PromptKv) {
        self.keys.clipped=Some(prefix.keys);
        self.values.buffer=Some(prefix.values);
    }

    pub(crate) fn park_to_host(&self, rt: &Runtime, len: usize) -> Result<ParkedBatchHistory> {
        if len != self.values.uploaded {
            return Err("batch history length mismatch while parking".into());
        }
        let kv_cols = self.keys.raw.rows;
        let model_cols = self.o_ring.rows;
        if kv_cols == 0 || model_cols == 0 || self.ffn_ring.rows != model_cols {
            return Err("invalid batch history dimensions while parking".into());
        }
        let kv_stride = kv_cols * size_of::<f32>();
        let model_stride = model_cols * size_of::<f32>();
        let seed = len.min(3);
        let read_rows = |plane: usize, from: usize, rows: usize, stride: usize, dst: &mut [u8]| -> Result<()> {
            if rows == 0 {
                return Ok(());
            }
            let src = self.planes()[plane].ok_or("missing history plane while parking")?;
            if (from + rows) * stride > src.bytes || dst.len() != rows * stride {
                return Err("parked history read exceeds allocation".into());
            }
            unsafe {
                status(
                    "park history rows",
                    rt.copy_counted(
                        dst.as_mut_ptr().cast(),
                        src.raw.cast::<u8>().add(from * stride).cast(),
                        rows * stride,
                        2,
                    ),
                )
            }
        };
        let mut clipped_k = vec![0u8; len * kv_stride];
        let mut values = vec![0u8; len * kv_stride];
        let mut raw_k_tail = vec![0u8; seed * kv_stride];
        let mut raw_v_tail = vec![0u8; seed * kv_stride];
        let mut o_tail = vec![0u8; seed * model_stride];
        let mut ffn_tail = vec![0u8; seed * model_stride];
        read_rows(0, 0, len, kv_stride, &mut clipped_k)?;
        read_rows(1, 0, len, kv_stride, &mut values)?;
        read_rows(2, len - seed, seed, kv_stride, &mut raw_k_tail)?;
        read_rows(3, len - seed, seed, kv_stride, &mut raw_v_tail)?;
        let (start, first, rest) = Self::ring_parts(len - seed, seed, rt.conv_ring_rows());
        read_rows(4, start, first, model_stride, &mut o_tail[..first * model_stride])?;
        read_rows(4, 0, rest, model_stride, &mut o_tail[first * model_stride..])?;
        read_rows(5, start, first, model_stride, &mut ffn_tail[..first * model_stride])?;
        read_rows(5, 0, rest, model_stride, &mut ffn_tail[first * model_stride..])?;
        Ok(ParkedBatchHistory {
            len,
            kv_cols,
            model_cols,
            clipped_k,
            values,
            raw_k_tail,
            raw_v_tail,
            o_tail,
            ffn_tail,
        })
    }
}

pub(crate) struct ParkedBatchHistory {
    len: usize,
    kv_cols: usize,
    model_cols: usize,
    clipped_k: Vec<u8>,
    values: Vec<u8>,
    raw_k_tail: Vec<u8>,
    raw_v_tail: Vec<u8>,
    o_tail: Vec<u8>,
    ffn_tail: Vec<u8>,
}

impl ParkedBatchHistory {
    pub(crate) fn restore_to_device(&self, rt: &Runtime, context: usize) -> Result<BatchHistory> {
        if self.len > context {
            return Err("parked prompt exceeds configured context".into());
        }
        let kv_stride = self.kv_cols * size_of::<f32>();
        let model_stride = self.model_cols * size_of::<f32>();
        let seed = self.len.min(3);
        let clipped_k = rt.allocate(context * kv_stride)?;
        let values = rt.allocate(context * kv_stride)?;
        let raw_k = rt.allocate(context * kv_stride)?;
        let raw_v = rt.allocate(context * kv_stride)?;
        let o_buf = rt.allocate(rt.conv_ring_storage() * model_stride)?;
        let ffn_buf = rt.allocate(rt.conv_ring_storage() * model_stride)?;
        let write_rows = |dst: &Buffer, to: usize, rows: usize, stride: usize, src: &[u8]| -> Result<()> {
            if rows == 0 {
                return Ok(());
            }
            if (to + rows) * stride > dst.bytes || src.len() != rows * stride {
                return Err("restored history write exceeds allocation".into());
            }
            unsafe {
                status(
                    "restore history rows",
                    rt.copy_counted(
                        dst.raw.cast::<u8>().add(to * stride).cast(),
                        src.as_ptr().cast(),
                        rows * stride,
                        1,
                    ),
                )
            }
        };
        write_rows(&clipped_k, 0, self.len, kv_stride, &self.clipped_k)?;
        write_rows(&values, 0, self.len, kv_stride, &self.values)?;
        write_rows(&raw_k, self.len - seed, seed, kv_stride, &self.raw_k_tail)?;
        write_rows(&raw_v, self.len - seed, seed, kv_stride, &self.raw_v_tail)?;
        let (start, first, rest) = BatchHistory::ring_parts(self.len - seed, seed, rt.conv_ring_rows());
        write_rows(&o_buf, start, first, model_stride, &self.o_tail[..first * model_stride])?;
        write_rows(&o_buf, 0, rest, model_stride, &self.o_tail[first * model_stride..])?;
        write_rows(&ffn_buf, start, first, model_stride, &self.ffn_tail[..first * model_stride])?;
        write_rows(&ffn_buf, 0, rest, model_stride, &self.ffn_tail[first * model_stride..])?;
        let projection = |buffer, rows| DeviceProjection {
            buffer: Some(buffer),
            rows,
            staging_ring: false,
        };
        Ok(BatchHistory {
            keys: ResidentKeys {
                raw: projection(raw_k, self.kv_cols),
                clipped: Some(clipped_k),
                ..Default::default()
            },
            raw_values: projection(raw_v, self.kv_cols),
            values: QkHistory {
                uploaded: self.len,
                buffer: Some(values),
            },
            o_ring: projection(o_buf, self.model_cols),
            ffn_ring: projection(ffn_buf, self.model_cols),
        })
    }
}

#[test]
fn accepted_ring_segments_match_scalar_commits() {
    for pos in 0..130 {
        for width in 2..=16 {
            for a in 0..=width {
                let (offset,n,rest)=BatchHistory::ring_parts(pos,a,64);
                let mut committed=[None;64];
                for i in 0..n {committed[offset+i]=Some(pos+i);}
                for i in 0..rest {committed[i]=Some(pos+n+i);}
                let mut expected=[None;64];
                for i in pos..pos+a {expected[i%64]=Some(i);}
                assert_eq!(committed,expected);
            }
        }
    }
}

enum DecodeQ5Input<'a> {
    Host(&'a [f32], &'a [u64]),
    Joined { normalized: *mut c_void, pack: &'a KernelModule, destination: *mut c_void },
}

pub(crate) enum Q5Input<'a> {
    Host { packed: &'a [u64], ids: &'a [i32], scales: &'a [f32] },
    Device { input: &'a ResidentFfn, router: &'a [u8], bias: &'a [f32], tables: [Option<&'a [f32]>;2] },
}

pub(crate) enum ExpertOutput<'a> {
    Ring(&'a mut DeviceProjection, usize),
    Row(&'a DeviceProjection, usize),
}
#[derive(Default)]
pub(crate) struct ResidentKeys {
    pub raw: DeviceProjection,
    clipped: Option<Buffer>,
    q_scale: Option<Buffer>,
    conv: Option<Buffer>,
}
// Owned by the prompt cache. Decode borrows it, so CPU fallback and later
// prompt extensions can still materialize the original, unmodified prefix.
pub(crate) struct PromptKv {
    keys: Buffer,
    values: Buffer,
    tokens: usize,
    columns: usize,
}

impl PromptKv {
    pub(crate) fn restore(&self, rt: &Runtime, keys: &mut [Vec<f32>], values: &mut [Vec<f32>]) -> Result<()> {
        if keys.len() < self.tokens || values.len() < self.tokens {
            return Err("cached prompt KV exceeds slot length".into());
        }
        let mut host = vec![0.; self.tokens * self.columns];
        for (buffer, rows) in [(&self.keys, keys), (&self.values, values)] {
            rt.finish_projection(buffer.raw, &mut host)?;
            for (dst, src) in rows.iter_mut().zip(host.chunks_exact(self.columns)) {
                dst.clear();
                dst.extend_from_slice(src);
            }
        }
        Ok(())
    }
}

pub(crate) struct ProjectionTarget<'a> {
    pub device_only: bool,
    pub data: &'a mut DeviceProjection,
    pub token_offset: usize,
    pub capacity: usize,
}

#[derive(Default, Debug)]
pub(crate) struct ValueTransfers {
    pub new_bytes: usize,
    pub prefix_bytes: usize,
    pub calls: usize,
    pub max_bytes: usize,
}

#[derive(Default)]
pub(crate) struct QkvControlInputs {
    loop_states: [ResidentFfn; 3],
    state_channels: usize,
    packed: Option<Buffer>,
    results: Option<Buffer>,
    device: Option<Buffer>,
    staging: Vec<f32>,
    tokens: usize,
}

pub(crate) enum ProjectionInputs<'a> {
    Host(&'a [Vec<u64>]),
    Control(&'a QkvControlInputs, usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlInput { Host, Device, VerifyDevice }

#[derive(serde::Serialize)]
struct DeviceCapabilities {
    target: crate::hip_core::Target,
    wave_size: i32,
    has_dp4a: bool,
    has_wmma: bool,
    supports_graph: bool,
}

pub(crate) struct Runtime {
    capabilities: DeviceCapabilities,
    workspace: Option<Rc<Workspace>>,
    parallel_score_kernel: Option<KernelModule>,
    batch_residual_mix: Option<KernelModule>,
    batch_control: Option<[KernelModule; 2]>,
    message_scores: Option<KernelModule>,
    pub(crate) decode_attention: Option<DecodeAttention>,
    decode_experts: Option<[KernelModule; 3]>,
    pub(crate) verify_decode_experts: bool,
    pub(crate) verified_down_input: RefCell<Option<Vec<u8>>>,
    vocab: Option<[KernelModule; 2]>,
    pub(crate) verify_vocab: bool,
    events: Option<hip_events::Events>,
    batch_profile: Option<Rc<hip_events::BatchProfile>>,
    pub(crate) decode_events_active: std::cell::Cell<bool>,
    pub(crate) decode_gpu_ms: std::cell::Cell<[f64; 3]>, // Attention, MoE, vocabulary.
    pub(crate) copy_calls: std::cell::Cell<[u64; 2]>,
    pub(crate) explicit_waits: std::cell::Cell<u64>,
    pub(crate) weight_copies: std::cell::Cell<[u64; 2]>,
    prefill_vocab: Option<KernelModule>,
    vocab_graph: Option<step_graph::VocabGraph>,
    verify_graph: Option<verify_graph::VerifyGraph>,
    final_mixed: RefCell<ResidentFfn>,
    final_half: RefCell<Option<Buffer>>,
    alloc_count: std::cell::Cell<u64>,
    copy_async: unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32,
    batch_vocab: Option<KernelModule>,
    batch_argmax: Option<[KernelModule; 2]>,
    batch_down: Option<[KernelModule; 2]>,
    compact_gate: Option<KernelModule>,
    compact_down: Option<KernelModule>,
    embedding: Option<KernelModule>,
    q5_input: Option<[KernelModule;2]>,
    expert_mix: Option<KernelModule>,
    expert_situ_q8: Option<KernelModule>,
    expert_q8_down: Option<KernelModule>,
    expert_q5_gate: Option<KernelModule>,
    compat_quant: std::cell::OnceCell<CompatInklingKernels>,
    force_q5_gate: bool,
    force_q8_down: bool,
    force_expert_handoff: bool,
    ffn_normalize: Option<KernelModule>,
    route_fp32_expand: Option<KernelModule>,
    route_modules: Option<[KernelModule; 2]>,
    resident_bank: Option<(u64, usize, Rc<Buffer>, KernelModule)>,

    pack_expert_input: bool,
    expert_seen: Option<RefCell<std::collections::HashSet<WeightKey>>>,
    pub(crate) expert_transfers: RefCell<ExpertTransfers>,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> i32,
    free: Free,
    copy: CopyMemory,
    pub(crate) transfer_bytes:std::cell::Cell<[u64;2]>,
    sync: unsafe extern "C" fn() -> i32,
    gemv: Option<Gemv>,
    weighted_down: Option<WeightedDown>,
    fused_gate_up: Option<FusedGateUp>,
    device: String,
    q8: Option<KernelModule>,
    prefill_weighted: Option<KernelModule>,
    situ: Option<KernelModule>,
    expand_expert: Option<KernelModule>,
    control: Option<KernelModule>,
    control_norm: Option<KernelModule>,
    planar_control: Option<[KernelModule;2]>,
    gain_tile8: Option<KernelModule>,
    expert_slot_tiles: Option<[KernelModule;3]>,
    attention_tiles: Option<[KernelModule;2]>,
    batch_relative: Option<[KernelModule; 2]>,
    force_control_norm: bool,
    pub(crate) control_reads: std::cell::Cell<(usize,usize)>,
    pub(crate) control_uploads: std::cell::Cell<(usize,usize,usize)>,
    share_expert_input: bool,
    force_value_o_handoff: bool,
    gate_q8: Option<KernelModule>,
    resident_o_wmma: Option<KernelModule>,
    resident_o_tile: Option<(KernelModule,u32)>,
    o_tile4: Option<KernelModule>,
    pub(crate) tiled_o_calls: std::cell::Cell<usize>,
    down_sum_vec4: bool,
    down_wmma_sum: Option<KernelModule>,
    gate_wmma: Option<[KernelModule;2]>,
    expert_gate_tile4: Option<[KernelModule;2]>,
    pub(crate) expert_gate_tiles: std::cell::Cell<usize>,
    expert_gate_stride: bool,
    force_expert_gate_tile4: bool,
    verify_gate_tiles: bool,
    q_gate_tile4: Option<KernelModule>,
    ordered_query: Option<KernelModule>,
    q_gate_wmma: Option<KernelModule>,
    q_gate_tile16: Option<KernelModule>,
    force_tile4: bool,
    tile4_active: std::cell::Cell<bool>,
    pub(crate) tiled_q_gate_calls: std::cell::Cell<usize>,
    attention_q8: Option<KernelModule>,
    small_batch_q8: Option<KernelModule>,
    verify_q8_tiled: Option<[KernelModule; 8]>,
    verify_attn_fast: Option<[KernelModule; 5]>,
    verify_stage_fast: Option<[KernelModule; 9]>,
    verify_ctrl_fast: Option<[KernelModule; 7]>,
    small_batch_qk: Option<KernelModule>,
    small_batch_value: Option<KernelModule>,
    split_batch_value: Option<[KernelModule; 2]>,
    pub(crate) segmented_value_calls: std::cell::Cell<usize>,
    qk: Option<KernelModule>,
    pub(crate) batch_qk: bool,
    prepare_qk: Option<KernelModule>,
    mix_kernels: Option<[KernelModule;2]>,
    post_o: Option<KernelModule>,
    batch_layer_conv: Option<KernelModule>,
    pub(crate) batch_layer_conv_calls: std::cell::Cell<usize>,
    force_post_o: bool,
    force_ffn_mix: bool,
    prepare_value: Option<KernelModule>,
    force_resident_value: bool,
    force_control_projection: bool,
    control_projection: Option<[KernelModule; 2]>,
    force_relative_sink: bool,
    relative_sink: Option<KernelModule>,
    score_bias: Option<KernelModule>,
    fused_bias_value: Option<KernelModule>,
    online_attention: Option<KernelModule>,
    online_attention_fallback: Option<KernelModule>,
    shared_key_tile: bool,
    attention_queries: RefCell<Option<Buffer>>,
    parallel_ffn_norm: Option<KernelModule>,
    raw_scores: RefCell<Option<Buffer>>,
    score_softmax: Option<KernelModule>,
    probabilities: RefCell<Option<Buffer>>,
    contiguous_q_gate: bool,
    auto_resident_qk: bool,
    pub(crate) q_gate_readback: std::cell::Cell<(usize,usize)>,
    pub(crate) contiguous_gate_reads: std::cell::Cell<usize>,
    #[cfg(feature = "attention-profile")]
    pub(crate) copies: RefCell<QkCopies>,
    #[cfg(feature = "attention-profile")]
    pub(crate) q_submitted: std::cell::Cell<Option<std::time::Instant>>,
    value_batch: Option<KernelModule>,
    force_batch_values: bool,
    qk_min_new_tokens: usize,
    fuse_q_gate: bool,
    pub(crate) gpu_attention_output: bool,
    kv_min_new_tokens: Option<usize>,
    pub(crate) gpu_attention_kv: bool,
    pub(crate) key_calls: std::cell::Cell<usize>,
    pub(crate) value_calls: std::cell::Cell<usize>,
    pub(crate) attention_output_calls: std::cell::Cell<usize>,
    pub(crate) attention_q_gate_calls: std::cell::Cell<usize>,
    pub(crate) prefill_width: usize,
    grouped_gate: Option<(GroupedGemm, usize)>,
    pub(crate) grouped_calls: std::cell::Cell<usize>,
    // Drop device allocations before releasing the HIP library.
    weights: RefCell<WeightCache>,
    expert_scratch: RefCell<ExpertScratch>,
    // Function pointers remain valid until both DLLs are released.
    _kernel: Option<Library>,
    _hip: Library,
}

impl Runtime {
    fn nvfp4_lib(&self) -> Result<&Library> {
        self._kernel
            .as_ref()
            .ok_or_else(|| "nvfp4_hip.dll is required for NVFP4 kernels".into())
    }
}

pub(crate) fn fast_startup_enabled() -> bool {
    std::env::var("INKLING_FAST_PRELOAD").as_deref() != Ok("0")
}

impl Runtime {
    pub(crate) fn load(directory: &Path) -> Result<Self> {
        let directory = directory.canonicalize()?;
        let hip = crate::hip_core::load_hip_library(&directory)?;
        let info = crate::hip_core::select_rdna_device(&hip)?;
        let kernel = crate::hip_core::load_optional_nvfp4_library(&directory)?;
        let device = info.name.clone();
        let capabilities = DeviceCapabilities {
            target: info.target()?,
            wave_size: info.wave_size,
            has_dp4a: info.has_dp4a,
            has_wmma: info.has_wmma,
            supports_graph: info.supports_graph,
        };
        unsafe {
            let gemv = kernel
                .as_ref()
                .and_then(|k| k.get::<Gemv>(b"rdna_gguf_gemv").ok().map(|f| *f));
            let weighted_down = kernel
                .as_ref()
                .and_then(|k| k.get::<WeightedDown>(b"nvfp4_weighted_down").ok().map(|f| *f));
            let fused_gate_up = kernel
                .as_ref()
                .and_then(|k| k.get::<FusedGateUp>(b"nvfp4_gate_up").ok().map(|f| *f));
            Ok(Self {
                    capabilities,
                    small_batch_q8: None,
                    verify_q8_tiled: None,
                    verify_attn_fast: None,
                    verify_stage_fast: None,
                    verify_ctrl_fast: None,
                    vocab_graph: None, verify_graph: None,
                    final_mixed: RefCell::default(), final_half: RefCell::default(),
                    alloc_count: Default::default(),
                    copy_async: *hip.get(b"hipMemcpyAsync")?,
                    batch_vocab: None,
                    batch_argmax: None,
                    batch_down: None,
                    compact_gate: None,
                    compact_down: None,
                    batch_layer_conv: None, batch_layer_conv_calls: Default::default(),
                    small_batch_qk: None,
                    small_batch_value: None,
                    split_batch_value: None,
                    segmented_value_calls: Default::default(),
                    prefill_vocab: None, embedding: None, q5_input: None, expert_mix: None, expert_situ_q8: None, expert_q8_down: None, expert_q5_gate: None, compat_quant: std::cell::OnceCell::new(), force_q5_gate: false, force_q8_down: false, force_expert_handoff: false, ffn_normalize: None, route_fp32_expand: None, route_modules: None, resident_bank: None, control_projection: None, mix_kernels: None, post_o: None, force_post_o: false, force_ffn_mix: false, prepare_value: None, force_resident_value: false, force_control_projection: false, force_relative_sink: false, relative_sink: None, score_bias: None,
                    online_attention: None, online_attention_fallback: None, shared_key_tile: false, attention_queries: Default::default(), parallel_ffn_norm: None, fused_bias_value: None, raw_scores: Default::default(), score_softmax: None,
                    probabilities: Default::default(),
                    pack_expert_input: match std::env::var_os("INKLING_PREFILL_PACK_EXPERT_INPUT").as_deref() {
                        None => true,
                        Some(v) if v == "0" => false,
                        Some(v) if v == "1" => true,
                        _ => return Err("INKLING_PREFILL_PACK_EXPERT_INPUT must be 0 or 1".into()),
                    },
                    expert_seen: std::env::var_os("INKLING_EXPERT_TRANSFER_TIMING").map(|_| RefCell::default()),
                    expert_transfers: Default::default(),
                    workspace: None, parallel_score_kernel: None, batch_residual_mix: None, batch_control: None, message_scores: None,
                    malloc: *hip.get(b"hipMalloc")?, free: *hip.get(b"hipFree")?,
                    transfer_bytes:Default::default(), copy: *hip.get(b"hipMemcpy")?, sync: *hip.get(b"hipDeviceSynchronize")?,
                    events: if std::env::var_os("INKLING_DECODE_DETAIL").is_some() { Some(hip_events::Events::new(&hip)?) } else { None },
                    batch_profile: (std::env::var("INKLING_D3A_STAGE_EVENTS").as_deref() == Ok("1"))
                        .then(|| Rc::new(hip_events::BatchProfile::new())),
                    decode_attention: None, vocab: None, verify_vocab: false, decode_experts: None, verify_decode_experts: false,
                    verified_down_input: Default::default(),
                    decode_events_active: Default::default(), decode_gpu_ms: Default::default(),
                    copy_calls: Default::default(), explicit_waits: Default::default(), weight_copies: Default::default(),
                    gemv,
                    weighted_down,
                    fused_gate_up,
                    #[cfg(feature = "attention-profile")]
                    copies: Default::default(),
                    #[cfg(feature = "attention-profile")]
                    q_submitted: Default::default(),
                    device, auto_resident_qk: false, q_gate_readback: Default::default(), contiguous_gate_reads: Default::default(), contiguous_q_gate: false, prepare_qk: None, value_batch: None, force_batch_values: false, qk_min_new_tokens: 1, batch_qk: false, qk: None, force_value_o_handoff: false, gate_q8: None, o_tile4: None, resident_o_tile: None, resident_o_wmma: None, tiled_o_calls: Default::default(), down_wmma_sum: None, down_sum_vec4: false, gate_wmma: None, expert_gate_tile4: None, expert_gate_tiles: Default::default(), expert_gate_stride: false, force_expert_gate_tile4: false, verify_gate_tiles: false, q_gate_tile4: None, q_gate_tile16: None, q_gate_wmma: None, ordered_query: None, force_tile4: false, tile4_active: Default::default(), tiled_q_gate_calls: Default::default(), attention_q8: None, fuse_q_gate: false, gpu_attention_output: false,
                    kv_min_new_tokens: None, gpu_attention_kv: false, key_calls: Default::default(), value_calls: Default::default(),
                    attention_output_calls: Default::default(), attention_q_gate_calls: Default::default(), q8: None, prefill_weighted: None, situ: None, expand_expert: None, control: None, planar_control: None, gain_tile8: None, expert_slot_tiles: None, attention_tiles: None, batch_relative: None, control_norm: None, force_control_norm: false, control_uploads: Default::default(), control_reads: Default::default(), share_expert_input: false,
                    prefill_width: DEFAULT_PREFILL_WIDTH, grouped_gate:None, grouped_calls:Default::default(),
                    weights: RefCell::default(), expert_scratch: RefCell::default(),
                    _kernel: kernel, _hip: hip,
                })
        }
    }

    pub(crate) fn configure_weight_cache(&mut self) -> Result<()> {
        let mib = match std::env::var_os("INKLING_HIP_WEIGHT_CACHE_MIB") {
            Some(value) => value
                .to_str()
                .ok_or("invalid HIP weight cache size")?
                .parse::<usize>()?,
            None => 12 * 1024,
        };
        let mut limit = mib.checked_mul(MIB).ok_or("HIP weight cache size overflow")?;
        if limit != 0 {
            // Some Windows drivers report zero here. Allocation can still
            // reclaim cache entries when the runtime runs out of memory.
            if let Ok(info) = unsafe { self._hip.get::<MemInfo>(b"hipMemGetInfo") } {
                let (mut free, mut total) = (0, 0);
                if unsafe { info(&mut free, &mut total) } == 0 && free > 0 {
                    limit = limit.min(free.saturating_sub(512 * MIB));
                }
            }
        }
        self.weights.get_mut().limit = limit;
        Ok(())
    }

    pub(crate) fn load_nvfp4_q8(&mut self, path: &Path) -> Result<()> {
        self.q8 = Some(if path == Path::new("auto") {
            self.load_module(crate::hip_core::hip_images!("nvfp4-q8"), c"inkling_nvfp4_q8")?
        } else {
            self.load_module_bytes(&std::fs::read(path)?, c"inkling_nvfp4_q8")?
        });
        Ok(())
    }

    pub(crate) fn configure_prefill_weighted(&mut self) -> Result<()> {
        let mode = std::env::var("INKLING_PREFILL_MODE").ok();
        self.prefill_width = match mode.as_deref() {
            None => DEFAULT_PREFILL_WIDTH,
            Some("4") => 4,
            Some("8" | "8-grouped") => 8,
            Some("16") => 16,
            Some("32") => 32,
            Some("128") => 128,
            Some("256") => 256,
            Some("512") => 512,
            _ => return Err("INKLING_PREFILL_MODE expects 4, 8, 16, 32, 128, 256, 512 or 8-grouped".into()),
        };
        if mode.as_deref() == Some("8-grouped") {
            unsafe {
                let lib = self.nvfp4_lib()?;
                let size = lib.get::<unsafe extern "C" fn()->usize>(b"rdna_nvfp4_grouped_gemm_workspace_size")?();
                self.grouped_gate = Some((*lib.get::<GroupedGemm>(b"rdna_nvfp4_grouped_gemm_fp16")?, size));
            }
        }
        self.control = match std::env::var_os("INKLING_PREFILL_GPU_CONTROL").as_deref() {
            None if self.prefill_width >= 32 => self.load_module(
                crate::hip_core::hip_images!("control"), c"inkling_control").ok(),
            None => None,
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("control"), c"inkling_control")?),
            _ => return Err("INKLING_PREFILL_GPU_CONTROL expects 0 or 1".into()),
        };
        let full_batch=std::env::var("INKLING_D3A_FULL").as_deref()==Ok("1") && self.capabilities.wave_size==32
            && self.capabilities.has_dp4a;
        if full_batch {
            self.batch_down=Some([self.load_module(crate::hip_core::hip_images!("expert-down-tile4"),c"inkling_expert_down4")?,
                self.load_module(crate::hip_core::hip_images!("expert-down-sum"),c"inkling_down_sum_vec4")?]);
        }
        self.expert_slot_tiles = match std::env::var_os("INKLING_PREFILL_EXPERT_SLOT_TILES").as_deref() {
            None if full_batch => {
                let image=crate::hip_core::hip_images!("expert-slot-tiles");
                Some([self.load_module(image,c"group_expert_slots")?,self.load_module(image,c"expert_q5_gate_tile")?,
                    self.load_module(image,c"expert_q8_down_tile")?])
            }
            Some(v) if v == "1" => {
                let image=crate::hip_core::hip_images!("expert-slot-tiles");
                Some([self.load_module(image,c"group_expert_slots")?,self.load_module(image,c"expert_q5_gate_tile")?,
                    self.load_module(image,c"expert_q8_down_tile")?])
            },
            None => None,
            Some(v) if v == "0" => None,
            _ => return Err("INKLING_PREFILL_EXPERT_SLOT_TILES expects 0 or 1".into()),
        };
        if self.capabilities.wave_size == 32 && std::env::var("INKLING_D3A_RELATIVE_ROWS").as_deref() == Ok("1") {
            let image = crate::hip_core::hip_images!("decode-batch-relative");
            self.batch_relative = Some([self.load_module(image, c"decode_relative_rows")?,
                self.load_module(image, c"decode_relative_clip")?]);
        }
        if self.capabilities.wave_size == 32 && std::env::var("INKLING_D3A_COMPACT_GATE").as_deref() == Ok("1") {
            self.compact_gate = Some(self.load_module(crate::hip_core::hip_images!("decode-batch-gate-compact"),
                c"decode_batch_gate_compact")?);
        }
        if self.capabilities.wave_size == 32 && std::env::var("INKLING_D3A_COMPACT_DOWN").as_deref() == Ok("1") {
            self.compact_down = Some(self.load_module(crate::hip_core::hip_images!("decode-batch-gate-compact"),
                c"decode_batch_down_compact")?);
        }
        self.attention_tiles = match std::env::var_os("INKLING_PREFILL_KV_BIAS_TILES").as_deref() {
            Some(v) if v == "1" => Some([
                self.load_module(crate::hip_core::hip_images!("resident-o-tile16"),c"inkling_resident_o_tile16")?,
                self.load_module(crate::hip_core::hip_images!("tiled-bias-epilogue"),c"tiled_bias_epilogue")?]),
            None => None,
            Some(v) if v == "0" => None,
            _ => return Err("INKLING_PREFILL_KV_BIAS_TILES expects 0 or 1".into()),
        };
        self.gain_tile8 = match std::env::var_os("INKLING_PREFILL_GAIN_TILE8").as_deref() {
            Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("loop-gain-tile8"),c"loop_gain_tile8")?),
            None => None,
            Some(v) if v == "0" => None,
            _ => return Err("INKLING_PREFILL_GAIN_TILE8 expects 0 or 1".into()),
        };
        self.planar_control = match std::env::var_os("INKLING_LOOP_PLANAR").as_deref() {
            None => None,
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => {
                let image: crate::hip_core::Images = if full_batch || (self.prefill_width>=128 && std::env::var("INKLING_PREFILL_CONTROL_RMS").as_deref()==Ok("1")) {
                    crate::hip_core::hip_images!("loop-planar-fast-rms")
                } else {crate::hip_core::hip_images!("loop-planar")};
                Some([self.load_module(image,c"loop_planar_norm")?,self.load_module(image,c"loop_planar_gain")?])
            }
            _ => return Err("INKLING_LOOP_PLANAR expects 0 or 1".into()),
        };
        if full_batch && self.planar_control.is_some() && std::env::var("INKLING_VERIFY_FUSED_CONTROL").as_deref() == Ok("1") {
            let image = crate::hip_core::hip_images!("batch-control");
            self.batch_control = Some([
                self.load_module(image, c"batch_control_down")?,
                self.load_module(image, c"batch_control_gain")?,
            ]);
        }
        self.force_control_norm = std::env::var_os("INKLING_CONTROL_INPUT_NORM").as_deref()==Some(std::ffi::OsStr::new("1"));
        self.control_norm = match std::env::var_os("INKLING_CONTROL_INPUT_NORM").as_deref() {
            Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("control-input-norm"),c"control_input_norm")?),
            None if self.prefill_width >= 32 => self.load_module(crate::hip_core::hip_images!("control-input-norm"),c"control_input_norm").ok(),
            Some(v) if v != "0" => return Err("INKLING_CONTROL_INPUT_NORM expects 0 or 1".into()),
            _ => None,
        };
        let q_gate = std::env::var_os("INKLING_PREFILL_FUSED_Q_GATE");
        self.fuse_q_gate = match q_gate.as_deref() {
            None => true,
            Some(v) if v == "1" => true,
            Some(v) if v == "0" => false,
            _ => return Err("INKLING_PREFILL_FUSED_Q_GATE expects 0 or 1".into()),
        };
        let gpu_o = std::env::var_os("INKLING_PREFILL_GPU_O");
        self.gpu_attention_output = match gpu_o.as_deref() {
            None => true,
            Some(v) if v == "0" => false,
            Some(v) if v == "1" => true,
            _ => return Err("INKLING_PREFILL_GPU_O expects 0 or 1".into()),
        };
        let kv = std::env::var_os("INKLING_PREFILL_GPU_KV");
        self.kv_min_new_tokens = match kv.as_deref() {
            None => Some(LONG_PREFILL_MIN_TOKENS), // Smallest measured input with a repeatable end-to-end gain.
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => Some(2),
            _ => return Err("INKLING_PREFILL_GPU_KV expects 0 or 1".into()),
        };
        if self.fuse_q_gate || self.gpu_attention_output || self.kv_min_new_tokens.is_some() {
            self.attention_q8 = match self.load_module(crate::hip_core::hip_images!("attention-q-gate"), c"inkling_attention_q_gate") {
                Ok(module) => Some(module),
                Err(error) if (q_gate.is_none() || !self.fuse_q_gate)
                    && (gpu_o.is_none() || !self.gpu_attention_output) && (kv.is_none() || self.kv_min_new_tokens.is_none()) => {
                    self.gpu_attention_output = false;
                    eprintln!("GPU attention module unavailable, using CPU projections: {error}");
                    None
                }
                Err(error) => return Err(error),
            };
        }
        let load_gate_q8 = || self.load_module(crate::hip_core::hip_images!("attention-gate-q8"), c"inkling_gate_q8");
        self.gate_q8 = match std::env::var_os("INKLING_VALUE_O_HANDOFF").as_deref() {
            None if self.prefill_width >= 32 && self.gpu_attention_output => load_gate_q8().ok(),
            None => None,
            Some(v) if v=="0" => None,
            Some(v) if v=="1" => {
                let kernel=load_gate_q8()?;
                self.force_value_o_handoff=true;
                Some(kernel)
            }
            _ => return Err("INKLING_VALUE_O_HANDOFF expects 0 or 1".into()),
        };
        if self.capabilities.has_wmma && self.prefill_width >= 128 && std::env::var("INKLING_PREFILL_O_WMMA").as_deref() == Ok("1") {
            self.resident_o_wmma = Some(self.load_module(
                crate::hip_core::hip_images!("q-gate-wmma"), c"inkling_q_gate_wmma")?);
        }
        if self.prefill_width>=128 {
            self.resident_o_tile = match std::env::var_os("INKLING_PREFILL_O_TILE32").as_deref() {
                Some(v) if v=="1" => Some((self.load_module(crate::hip_core::hip_images!("resident-o-tile32"), c"inkling_resident_o_tile32")?,32)),
                setting if setting.is_none_or(|v| v=="0") => {
                    if std::env::var("INKLING_PREFILL_O_TILE16").as_deref()==Ok("1") {
                        Some((self.load_module(crate::hip_core::hip_images!("resident-o-tile16"), c"inkling_resident_o_tile16")?,16))
                    } else { None }
                }
                _ => return Err("INKLING_PREFILL_O_TILE32 expects 0 or 1".into()),
            };
        }
        self.o_tile4 = match std::env::var_os("INKLING_O_TILE4").as_deref() {
            None => None,
            Some(v) if v=="0" => None,
            Some(v) if v=="1" => Some(self.load_module(crate::hip_core::hip_images!("o-tile4"), c"inkling_o_tile4")?),
            _ => return Err("INKLING_O_TILE4 expects 0 or 1".into()),
        };
        self.expert_gate_stride=match std::env::var_os("INKLING_EXPERT_GATE_STRIDE").as_deref() {
            None => false,
            Some(v) if v=="0" => false,
            Some(v) if v=="1" => true,
            _ => return Err("INKLING_EXPERT_GATE_STRIDE expects 0 or 1".into()),
        };
        if self.capabilities.has_wmma && self.prefill_width >= 128 && std::env::var("INKLING_PREFILL_NVFP4_GATE_WMMA").as_deref()==Ok("1") {
            let image=crate::hip_core::hip_images!("expert-gate-wmma");
            self.gate_wmma=Some([self.load_module(image,c"inkling_gate_slots")?,self.load_module(image,c"inkling_gate_wmma")?]);
        }
        if self.capabilities.has_wmma && self.prefill_width >= 128 && std::env::var("INKLING_PREFILL_NVFP4_DOWN_WMMA").as_deref()==Ok("1") {
            if self.gate_wmma.is_none(){return Err("Down WMMA requires Gate WMMA expert lists".into());}
            self.down_sum_vec4=std::env::var("INKLING_PREFILL_DOWN_SUM_VEC4").as_deref()==Ok("1");
            let symbol=if self.down_sum_vec4 {c"inkling_down_sum_vec4"} else {c"inkling_down_sum"};
            self.down_wmma_sum=Some(self.load_module(crate::hip_core::hip_images!("expert-down-sum"),symbol)?);
        }
        let load_expert_tile4 = || -> Result<[KernelModule;2]> {
            let image: crate::hip_core::Images = match self.prefill_width {
                512 => crate::hip_core::hip_images!("expert-gate-tile4-width512"),
                256 => crate::hip_core::hip_images!("expert-gate-tile4-width256"),
                128 => crate::hip_core::hip_images!("expert-gate-tile4-width128"),
                _ => crate::hip_core::hip_images!("expert-gate-tile4"),
            };
            Ok([self.load_module(image,c"inkling_group_gate4")?,self.load_module(image,if self.expert_gate_stride {c"inkling_expert_gate4_strided"} else {c"inkling_expert_gate4"})?])
        };
        self.expert_gate_tile4=match std::env::var_os("INKLING_EXPERT_GATE_TILE4").as_deref() {
            None if self.prefill_width>=32 => load_expert_tile4().ok(),
            Some(v) if v=="1" => {
                let kernels=load_expert_tile4()?;
                self.force_expert_gate_tile4=true;
                Some(kernels)
            }
            Some(v) if v!="0" => return Err("INKLING_EXPERT_GATE_TILE4 expects 0 or 1".into()),
            _ => None,
        };
        self.verify_gate_tiles=std::env::var_os("INKLING_VERIFY_EXPERT_GATE_TILE4").as_deref()==Some(std::ffi::OsStr::new("1"));
        if self.capabilities.has_wmma && self.prefill_width >= 128 {
            let mode = std::env::var("INKLING_PREFILL_Q_GATE_WMMA").unwrap_or_default();
            if mode == "1" || mode == "gate" {
                let image = crate::hip_core::hip_images!("q-gate-wmma");
                self.q_gate_wmma = Some(self.load_module(image, c"inkling_q_gate_wmma")?);
                if mode == "gate" {
                    self.ordered_query = Some(self.load_module(image, c"inkling_ordered_query")?);
                }
            }
        }
        if self.prefill_width >= 128 && std::env::var("INKLING_PREFILL_Q_GATE_TILE16").as_deref()==Ok("1") {
            self.q_gate_tile16=Some(self.load_module(crate::hip_core::hip_images!("q-gate-tile16"), c"inkling_q_gate_tile16")?);
        }
        if std::env::var("INKLING_D3A_Q8").as_deref() == Ok("1") && self.capabilities.wave_size == 32 {
            let symbol = if self.capabilities.has_dp4a { c"decode_batch_q8_dot4" } else { c"decode_batch_q8" };
            self.small_batch_q8 = Some(self.load_module(
                crate::hip_core::hip_images!("decode-batch-q8"), symbol)?);
            if self.capabilities.has_dp4a && std::env::var("INKLING_VERIFY_Q8_TILED").as_deref() == Ok("1") {
                let image = crate::hip_core::hip_images!("verify-q8-tiled");
                self.verify_q8_tiled = Some([
                    self.load_module(image, c"verify_q8_m8_w4_r1")?,
                    self.load_module(image, c"verify_q8_m8_w8_r1")?,
                    self.load_module(image, c"verify_q8_m8_w8_r2")?,
                    self.load_module(image, c"verify_q8_m7_w4_r1")?,
                    self.load_module(image, c"verify_q8_m7_w8_r1")?,
                    self.load_module(image, c"verify_q8_m7_w8_r2")?,
                    self.load_module(image, c"verify_vocab_m8_w8_r2")?,
                    self.load_module(image, c"verify_vocab_m7_w8_r2")?,
                ]);
            }
        }
        if std::env::var("INKLING_D3A_QK").as_deref() == Ok("1") {
            self.small_batch_qk = Some(self.load_module(
                crate::hip_core::hip_images!("decode-batch-qk"), c"decode_batch_qk")?);
        }
        if std::env::var("INKLING_D3A_VALUE").as_deref() == Ok("1") {
            self.small_batch_value = Some(self.load_module(
                crate::hip_core::hip_images!("decode-batch-value"), c"decode_batch_value")?);
            if self.capabilities.wave_size == 32 && std::env::var("INKLING_D3A_VALUE_SPLIT").as_deref() == Ok("1") {
                let image = crate::hip_core::hip_images!("decode-batch-value-split");
                self.split_batch_value = Some([self.load_module(image,c"decode_batch_probabilities")?,
                    self.load_module(image,c"decode_batch_weighted_value")?]);
            }
        }
        if std::env::var("INKLING_VERIFY_GRAPH").as_deref() == Ok("1")
            && self.capabilities.supports_graph
            && self.small_batch_qk.is_some()
            && self.split_batch_value.is_some()
        {
            self.verify_graph = Some(verify_graph::VerifyGraph::new(self)?);
        }
        self.verify_attn_fast = match std::env::var_os("INKLING_VERIFY_ATTN_FAST").as_deref() {
            Some(v) if v == "1" && self.capabilities.wave_size == 32 => {
                let image = crate::hip_core::hip_images!("verify-attn-fast");
                Some([
                    self.load_module(image, c"verify_qk_fast_m7")?,
                    self.load_module(image, c"verify_qk_fast_m8")?,
                    self.load_module(image, c"verify_value_fast_m7")?,
                    self.load_module(image, c"verify_value_fast_m8")?,
                    self.load_module(image, c"verify_probs_fast")?,
                ])
            }
            None => None,
            Some(v) if v == "0" || v == "1" => None,
            _ => return Err("INKLING_VERIFY_ATTN_FAST expects 0 or 1".into()),
        };
        self.verify_stage_fast = match std::env::var_os("INKLING_VERIFY_STAGE_FAST").as_deref() {
            Some(v) if v == "1" && self.capabilities.wave_size == 32 && self.capabilities.has_dp4a => {
                let image = crate::hip_core::hip_images!("verify-stage-fast");
                Some([
                    self.load_module(image, c"verify_relative_clip_m7")?,
                    self.load_module(image, c"verify_relative_clip_m8")?,
                    self.load_module(image, c"verify_route_scores_m7")?,
                    self.load_module(image, c"verify_route_scores_m8")?,
                    self.load_module(image, c"verify_q5_group_compact")?,
                    self.load_module(image, c"verify_q5_gate_compact")?,
                    self.load_module(image, c"verify_q8_down_compact")?,
                    self.load_module(image, c"verify_batch_residual_mix")?,
                    self.load_module(image, c"verify_sink_fast")?,
                ])
            }
            None => None,
            Some(v) if v == "0" || v == "1" => None,
            _ => return Err("INKLING_VERIFY_STAGE_FAST expects 0 or 1".into()),
        };
        self.verify_ctrl_fast = match std::env::var_os("INKLING_VERIFY_CTRL_FAST").as_deref() {
            Some(v) if v == "1" && self.capabilities.wave_size == 32 => {
                let image = crate::hip_core::hip_images!("verify-ctrl-fast");
                Some([
                    self.load_module(image, c"verify_control_rms")?,
                    self.load_module(image, c"verify_control_down_fast")?,
                    self.load_module(image, c"verify_control_gain_m7")?,
                    self.load_module(image, c"verify_control_gain_m8")?,
                    self.load_module(image, c"verify_conv_params_fast")?,
                    self.load_module(image, c"verify_layer_conv_m7")?,
                    self.load_module(image, c"verify_layer_conv_m8")?,
                ])
            }
            None => None,
            Some(v) if v == "0" || v == "1" => None,
            _ => return Err("INKLING_VERIFY_CTRL_FAST expects 0 or 1".into()),
        };
        let load_tile4 = || self.load_module(crate::hip_core::hip_images!("q-gate-tile4"), c"inkling_q_gate_tile4");
        self.q_gate_tile4 = match std::env::var_os("INKLING_Q_GATE_TILE4").as_deref() {
            None if self.prefill_width >= 32 && self.fuse_q_gate => load_tile4().ok(),
            None => None,
            Some(v) if v=="0" => None,
            Some(v) if v=="1" => {
                let kernel = load_tile4()?;
                self.force_tile4 = true;
                Some(kernel)
            }
            _ => return Err("INKLING_Q_GATE_TILE4 expects 0 or 1".into()),
        };
        let resident_qk = std::env::var_os("INKLING_PREFILL_RESIDENT_QK");
        self.auto_resident_qk = resident_qk.is_none();
        self.contiguous_q_gate = resident_qk.as_deref().is_none_or(|v| v == "contiguous");
        if self.contiguous_q_gate || resident_qk.as_deref().is_some_and(|v| v == "1") {
            self.prepare_qk = match self.load_module(crate::hip_core::hip_images!("prepare-qk"),
                c"inkling_prepare_qk") {
                Ok(module) => Some(module),
                Err(error) if self.auto_resident_qk => {
                    eprintln!("Resident QK unavailable, using ordinary QK: {error}");
                    None
                }
                Err(error) => return Err(error),
            };
        }
        let qk_setting = std::env::var_os("INKLING_PREFILL_GPU_QK");
        let load_bias = || self.load_module(crate::hip_core::hip_images!("attention-score-bias"), c"inkling_attention_score_bias");
        self.score_bias = match std::env::var_os("INKLING_PREFILL_GPU_SCORE_BIAS").as_deref() {
            None => match load_bias() {
                Ok(module) => Some(module),
                Err(error) => {
                    eprintln!("GPU score bias unavailable, using CPU: {error}");
                    None
                }
            },
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => Some(load_bias()?),
            _ => return Err("INKLING_PREFILL_GPU_SCORE_BIAS must be 0 or 1".into()),
        };
        if full_batch || (self.prefill_width>=128 && std::env::var("INKLING_PREFILL_MULTI_QUERY").as_deref()==Ok("1")) {
            self.message_scores=Some(self.load_module(crate::hip_core::hip_images!("multi-query-scores"),c"inkling_multi_query_scores")?);
        }
        if self.prefill_width >= 128 || full_batch {
            let symbol = match std::env::var("INKLING_PREFILL_PARALLEL_SCORES").as_deref() {
                Err(_) if full_batch => Some(c"residual_ordered"),
                Ok("tree") => Some(c"residual_tree"),
                Ok("ordered") => Some(c"residual_ordered"),
                Err(_) | Ok("0") => None,
                _ => return Err("INKLING_PREFILL_PARALLEL_SCORES expects 0, ordered or tree".into()),
            };
            if let Some(symbol) = symbol {
                if full_batch && symbol==c"residual_ordered" && std::env::var("INKLING_VERIFY_FUSED_MIX").as_deref()==Ok("1") {
                    self.batch_residual_mix=Some(self.load_module(crate::hip_core::hip_images!("batch-residual-mix"),c"batch_residual_mix")?);
                }
                self.parallel_score_kernel = Some(self.load_module(
                    crate::hip_core::hip_images!("parallel-residual-scores"), symbol)?);
            }
        }
        let load_ffn_mix = || -> Result<[KernelModule; 2]> {
            let image = crate::hip_core::hip_images!("ffn-mix");
            Ok([self.load_module(image, c"ffn_mix_scores")?, self.load_module(image, c"ffn_mix_rows")?])
        };
        self.mix_kernels = match std::env::var_os("INKLING_PREFILL_FFN_MIX").as_deref() {
            None if self.prefill_width >= 32 => load_ffn_mix().ok(),
            None => None,
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => {
                let kernels = load_ffn_mix()?;
                self.force_ffn_mix = true;
                Some(kernels)
            }
            _ => return Err("INKLING_PREFILL_FFN_MIX expects 0 or 1".into()),
        };
        let post_image: crate::hip_core::Images = match self.prefill_width {
            512 => crate::hip_core::hip_images!("post-o-width512"),
            256 => crate::hip_core::hip_images!("post-o-width256"),
            128 => crate::hip_core::hip_images!("post-o-width128"),
            _ => crate::hip_core::hip_images!("post-o"),
        };
        if std::env::var("INKLING_D3A_LAYER_CONV").as_deref() == Ok("1") {
            self.batch_layer_conv = Some(self.load_module(crate::hip_core::hip_images!("decode-batch-layer-conv"), c"decode_batch_layer_conv")?);
        }
        let load_post_o = || self.load_module(post_image, c"inkling_post_o");
        self.post_o = match std::env::var_os("INKLING_PREFILL_POST_O").as_deref() {
            None if self.prefill_width >= 32 => load_post_o().ok(),
            None => None,
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => {
                let kernel = load_post_o()?;
                self.force_post_o = true;
                Some(kernel)
            }
            _ => return Err("INKLING_PREFILL_POST_O expects 0 or 1".into()),
        };
        let load_prepare_value = || self.load_module(
            crate::hip_core::hip_images!("prepare-value"), c"inkling_prepare_value");
        self.prepare_value = match std::env::var_os("INKLING_PREFILL_RESIDENT_V").as_deref() {
            None if self.prefill_width >= 32 => load_prepare_value().ok(),
            None => None,
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => {
                let kernel = load_prepare_value()?;
                self.force_resident_value = true;
                Some(kernel)
            }
            _ => return Err("INKLING_PREFILL_RESIDENT_V expects 0 or 1".into()),
        };
        let load_control_projection = || -> Result<[KernelModule; 2]> {
            let image: crate::hip_core::Images = if full_batch || (self.prefill_width==512 && std::env::var("INKLING_PREFILL_CONTROL_RMS").as_deref()==Ok("1")) {
                    crate::hip_core::hip_images!("control-projection-fast-rms")
                } else {crate::hip_core::hip_images!("control-projection-inputs")};
            Ok([self.load_module(image, c"control_projection_inputs")?,
                self.load_module(image, c"control_conv_params")?])
        };
        self.control_projection = match std::env::var_os("INKLING_CONTROL_PROJECTION_HANDOFF").as_deref() {
            None if self.prefill_width >= 32 => load_control_projection().ok(),
            None => None,
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => {
                let kernels = load_control_projection()?;
                self.force_control_projection = true;
                Some(kernels)
            }
            _ => return Err("INKLING_CONTROL_PROJECTION_HANDOFF expects 0 or 1".into()),
        };
        let load_relative_sink = || self.load_module(crate::hip_core::hip_images!("relative-sink"), c"inkling_relative_sink");
        self.relative_sink = match std::env::var_os("INKLING_GPU_RELATIVE_SINK").as_deref() {
            None if self.prefill_width >= 32 && self.score_bias.is_some() => load_relative_sink().ok(),
            None => None,
            Some(v) if v=="0" => None,
            Some(v) if v=="1" => {
                let kernel = load_relative_sink()?;
                self.force_relative_sink = true;
                Some(kernel)
            }
            _ => return Err("INKLING_GPU_RELATIVE_SINK expects 0 or 1".into()),
        };
        let value_setting = std::env::var_os("INKLING_PREFILL_GPU_VALUE");
        self.fused_bias_value = match std::env::var_os("INKLING_PREFILL_FUSED_BIAS_VALUE").as_deref() {
            Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("bias-softmax-value"), c"inkling_bias_softmax_value")?),
            None => None,
            Some(v) if v == "0" => None,
            _ => return Err("INKLING_PREFILL_FUSED_BIAS_VALUE expects 0 or 1".into()),
        };
        self.online_attention = match std::env::var_os("INKLING_PREFILL_ONLINE_ATTENTION").as_deref() {
            Some(v) if v == "shared-k" => {
                self.shared_key_tile = true;
                self.online_attention_fallback = Some(self.load_module(
                    crate::hip_core::hip_images!("online-attention"), c"inkling_online_attention")?);
                Some(self.load_module(crate::hip_core::hip_images!("shared-k-attention"),c"inkling_shared_k_attention")?)
            }
            Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("online-attention"), c"inkling_online_attention")?),
            None => None,
            Some(v) if v == "0" => None,
            _ => return Err("INKLING_PREFILL_ONLINE_ATTENTION expects 0, 1, or shared-k".into()),
        };
        let load_softmax = || self.load_module(crate::hip_core::hip_images!("attention-softmax"), c"inkling_attention_softmax");
        self.score_softmax = match std::env::var_os("INKLING_PREFILL_GPU_SOFTMAX").as_deref() {
            None if self.score_bias.is_none() => None,
            None => match load_softmax() {
                Ok(module) => Some(module),
                Err(error) => {
                    eprintln!("GPU softmax unavailable, using CPU: {error}");
                    None
                }
            },
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => Some(load_softmax()?),
            _ => return Err("INKLING_PREFILL_GPU_SOFTMAX must be 0 or 1".into()),
        };
        self.force_batch_values = value_setting.as_deref().is_some_and(|v| v == "1");
        if self.force_batch_values || value_setting.is_none() {
            self.value_batch = match self.load_module(crate::hip_core::hip_images!("value-batch"),
                c"inkling_value_batch") {
                Ok(module) => Some(module),
                Err(error) if value_setting.is_none() => {
                    eprintln!("Batch value module unavailable, using CPU: {error}");
                    None
                }
                Err(error) => return Err(error),
            };
        }
        self.qk = match qk_setting.as_deref() {
            Some(v) if v == "0" => None,
            Some(v) if v == "1" => Some(self.load_module(
                crate::hip_core::hip_images!("qk-scores"), c"inkling_qk_scores")?),
            setting if setting.is_none_or(|v| v == "batch") => {
                self.batch_qk = true;
                self.qk_min_new_tokens = if setting.is_none() { LONG_PREFILL_MIN_TOKENS } else { 1 };
                match self.load_module(crate::hip_core::hip_images!("qk-batch"), c"inkling_qk_batch") {
                    Ok(module) => Some(module),
                    Err(error) if setting.is_none() => {
                        eprintln!("Batch QK module unavailable, using CPU: {error}");
                        None
                    }
                    Err(error) => return Err(error),
                }
            }
            _ => return Err("INKLING_PREFILL_GPU_QK expects 0, 1 or batch".into()),
        };
        let symbol = c"inkling_prefill_weighted_down";
        self.prefill_weighted = match std::env::var_os("INKLING_PREFILL_WEIGHTED_DOWN_MODULE") {
            Some(value) if value == "0" => None,
            Some(path) => Some(self.load_module_bytes(&std::fs::read(path)?, symbol)?),
            None => {
                let image = crate::hip_core::hip_images!("prefill-weighted-down");
                match self.load_module(image, symbol) {
                    Ok(module) => Some(module),
                    Err(error) => {
                        eprintln!("GPU Down module unavailable, using host reduction: {error}");
                        None
                    }
                }
            }
        };
        let resident = std::env::var_os("INKLING_PREFILL_RESIDENT_MOE");
        if self.prefill_weighted.is_some() && resident.as_ref().is_none_or(|v| v == "1") {
            let image = crate::hip_core::hip_images!("prefill-situ");
            self.situ = match self.load_module(image, c"inkling_prefill_situ") {
                Ok(module) => Some(module),
                Err(error) if resident.is_none() => {
                    eprintln!("GPU SITU module unavailable, using host activation: {error}");
                    None
                }
                Err(error) => return Err(error),
            };
            self.expand_expert = match std::env::var_os("INKLING_PREFILL_SHARE_EXPERT_INPUT").as_deref() {
                None => self.load_module(crate::hip_core::hip_images!("expand-expert"), c"expand_expert_rows").ok(),
                Some(v) if v == "0" => None,
                Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("expand-expert"), c"expand_expert_rows")?),
                _ => return Err("INKLING_PREFILL_SHARE_EXPERT_INPUT expects 0 or 1".into()),
            };
        }
        Ok(())
    }

    pub(crate) fn has_prefill_weighted(&self) -> bool {
        self.prefill_weighted.is_some()
    }

    pub(crate) fn has_gpu_control(&self) -> bool { self.control.is_some() }

    pub(crate) fn has_ffn_handoff(&self) -> bool { self.ffn_normalize.is_some() }

    pub(crate) fn use_control_norm(&self, long_prefill: bool) -> bool {
        self.control_norm.is_some() && (self.force_control_norm || (long_prefill && self.all_weights_resident() && self.device_routing() && self.expert_vram_available(0)))
    }

    pub(crate) fn upload_control_inputs(&self, storage: &mut QkvControlInputs,
        prepared: &[(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)], group_results: bool) -> Result<()> {
        storage.state_channels = 0;
        let tokens = prepared.len();
        if !(1..=MAX_PREFILL_BATCH).contains(&tokens) { return Err("invalid QKV upload width".into()); }
        let host = &mut storage.staging;
        host.clear();
        host.reserve(3*tokens*2*2304);
        for channel in 0..3 {
            for (mixed,messages) in prepared {
                let x = mixed.get(if mixed.len()==1 {0} else {channel}).ok_or("missing control state")?;
                let msg = messages.as_ref().and_then(|v|v.get(channel)).ok_or("missing control message")?;
                if x.len()!=2304 || msg.len()!=2304 {return Err("invalid control input dimension".into());}
                host.extend_from_slice(x);
                host.extend_from_slice(msg);
            }
        }
        self.upload_scratch(&mut storage.device,host)?;
        storage.tokens=tokens;
        if group_results {
            self.scratch_buffer(&mut storage.results, 3*tokens*2304*4)?;
        }
        let (calls,bytes,norms)=self.control_uploads.get();
        self.control_uploads.set((calls+1,bytes+size_of_val(host.as_slice()),norms));
        Ok(())
    }

    pub(crate) fn read_control_results<'a>(&self, storage: &'a mut QkvControlInputs) -> Result<&'a [f32]> {
        let buffer = storage.results.as_ref().ok_or("missing grouped control results")?;
        storage.staging.resize(3*storage.tokens*2304, 0.);
        self.finish_projection(buffer.raw, &mut storage.staging)?;
        self.count_control_read(storage.staging.len());
        Ok(&storage.staging)
    }

    pub(crate) fn uses_control_projection(&self, validated_long: bool) -> bool {
        self.control_projection.is_some() && (validated_long || self.force_control_projection)
    }

    pub(crate) fn pack_control_results(&self, storage: &mut QkvControlInputs, scales: [&[f32]; 3]) -> Result<()> {
        let kernels = self.control_projection.as_ref().ok_or("missing control projection module")?;
        if scales.iter().any(|s| s.len() != 2304) { return Err("invalid control scales".into()); }
        let mut rows = storage.results.as_ref().ok_or("missing control output")?.raw;
        let mut packed = self.scratch_buffer(&mut storage.packed, 3*storage.tokens*72*34)?.raw;
        let [mut q,mut k,mut v] = [self.resident_view(scales[0])?.raw, self.resident_view(scales[1])?.raw,
            self.resident_view(scales[2])?.raw];
        let mut args = [&mut rows,&mut packed,&mut q,&mut k,&mut v].map(|p|ptr::from_mut(p).cast());
        unsafe {status("pack normalized control results",(kernels[0].launch)(kernels[0].kernel,
            storage.tokens as u32,3,1,256,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))}
    }

    pub(crate) fn control_conv_params(&self, storage: &QkvControlInputs, kw: &[u8], vw: &[u8],
        dest: &mut DeviceProjection, resident: bool) -> Result<Vec<f32>> {
        if [kw.len(),vw.len()] != [32*2304*2;2] { return Err("invalid BF16 control convolution".into()); }
        let kernels = self.control_projection.as_ref().ok_or("missing control projection module")?;
        let mut rows = storage.results.as_ref().ok_or("missing control output")?.raw;
        let mut key = self.resident_view(kw)?.raw;
        let mut value = self.resident_view(vw)?.raw;
        let elements = storage.tokens * 64;
        let mut out = self.scratch_buffer(&mut dest.buffer,elements*4)?.raw;
        let mut planar = i32::from(resident);
        if let Some(ctrl_fast) = self.verify_ctrl_fast.as_ref().filter(|_| matches!(storage.tokens, 7 | 8)) {
            let mut count_i = i32::try_from(storage.tokens)?;
            let mut args = [&mut rows, &mut key, &mut value, &mut out]
                .map(|p| ptr::from_mut(p).cast()).to_vec();
            args.push(ptr::from_mut(&mut count_i).cast());
            args.push(ptr::from_mut(&mut planar).cast());
            unsafe {
                status("verify fast conv params", (ctrl_fast[4].launch)(ctrl_fast[4].kernel,
                    32, 2, storage.tokens as u32, 64, 1, 1, 0, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?;
            }
        } else {
            let mut args = [&mut rows,&mut key,&mut value,&mut out].map(|p|ptr::from_mut(p).cast()).to_vec();
            args.push(ptr::from_mut(&mut planar).cast());
            unsafe {status("project control convolution",(kernels[1].launch)(kernels[1].kernel,
                storage.tokens as u32,2,1,32,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
        }
        dest.rows = storage.tokens;
        if resident { return Ok(Vec::new()); }
        let mut params = vec![0.;elements];
        self.finish_projection(out,&mut params)?;
        Ok(params)
    }

    fn conv_param_channel(dest:&DeviceProjection, count:usize, width:usize, channel:usize) -> Result<*mut c_void> {
        if dest.rows != count || width != 1024 { return Err("invalid resident convolution parameters".into()); }
        let base = dest.buffer.as_ref().ok_or("missing convolution parameters")?.raw;
        Ok(base.cast::<f32>().wrapping_add(channel*count*32).cast())
    }

    fn count_control_read(&self, elements: usize) {
        let (calls, bytes) = self.control_reads.get();
        self.control_reads.set((calls+1, bytes+elements*4));
    }

    pub(crate) fn has_verify_fused_control(&self, count: usize) -> bool {
        self.batch_control.is_some() && matches!(count, 7 | 8)
    }

    pub(crate) fn can_fuse_qkv_control(&self, storage: &QkvControlInputs, count: usize) -> bool {
        self.has_verify_fused_control(count) && storage.tokens == count && storage.state_channels != 0
    }

    fn launch_fused_control(&self, channels: usize, count: usize,
        states: [*mut c_void; 3], messages: [*mut c_void; 3],
        down: [*mut c_void; 3], gain: [*mut c_void; 3], forget: [*mut c_void; 3],
        intermediate: *mut c_void, out: *mut c_void) -> Result<()> {
        let count_i = i32::try_from(count)?;
        if let Some(ctrl_fast) = self.verify_ctrl_fast.as_ref().filter(|_| matches!(count, 7 | 8)) {
            let inv_buf = intermediate.cast::<f32>().wrapping_add(channels * count * 64).cast::<c_void>();
            let mut rms_args = [
                ptr::from_ref(&states[0]).cast_mut().cast(), ptr::from_ref(&states[1]).cast_mut().cast(), ptr::from_ref(&states[2]).cast_mut().cast(),
                ptr::from_ref(&messages[0]).cast_mut().cast(), ptr::from_ref(&messages[1]).cast_mut().cast(), ptr::from_ref(&messages[2]).cast_mut().cast(),
                ptr::from_ref(&inv_buf).cast_mut().cast(), ptr::from_ref(&count_i).cast_mut().cast(),
            ];
            unsafe {
                status("verify fast control rms", (ctrl_fast[0].launch)(ctrl_fast[0].kernel,
                    (2 * count) as u32, channels as u32, 1, 256, 1, 1, 0, step_graph::stream(), rms_args.as_mut_ptr(), ptr::null_mut()))?;
            }
            let mut down_args = [
                ptr::from_ref(&states[0]).cast_mut().cast(), ptr::from_ref(&states[1]).cast_mut().cast(), ptr::from_ref(&states[2]).cast_mut().cast(),
                ptr::from_ref(&messages[0]).cast_mut().cast(), ptr::from_ref(&messages[1]).cast_mut().cast(), ptr::from_ref(&messages[2]).cast_mut().cast(),
                ptr::from_ref(&down[0]).cast_mut().cast(), ptr::from_ref(&down[1]).cast_mut().cast(), ptr::from_ref(&down[2]).cast_mut().cast(),
                ptr::from_ref(&inv_buf).cast_mut().cast(), ptr::from_ref(&intermediate).cast_mut().cast(), ptr::from_ref(&count_i).cast_mut().cast(),
            ];
            unsafe {
                status("verify fast control down", (ctrl_fast[1].launch)(ctrl_fast[1].kernel,
                    64, channels as u32, 1, 256, 1, 1, 0, step_graph::stream(), down_args.as_mut_ptr(), ptr::null_mut()))?;
            }
            let gain_k = &ctrl_fast[if count == 7 { 2 } else { 3 }];
            let mut gain_args = [
                ptr::from_ref(&gain[0]).cast_mut().cast(), ptr::from_ref(&gain[1]).cast_mut().cast(), ptr::from_ref(&gain[2]).cast_mut().cast(),
                ptr::from_ref(&forget[0]).cast_mut().cast(), ptr::from_ref(&forget[1]).cast_mut().cast(), ptr::from_ref(&forget[2]).cast_mut().cast(),
                ptr::from_ref(&intermediate).cast_mut().cast(),
                ptr::from_ref(&states[0]).cast_mut().cast(), ptr::from_ref(&states[1]).cast_mut().cast(), ptr::from_ref(&states[2]).cast_mut().cast(),
                ptr::from_ref(&messages[0]).cast_mut().cast(), ptr::from_ref(&messages[1]).cast_mut().cast(), ptr::from_ref(&messages[2]).cast_mut().cast(),
                ptr::from_ref(&out).cast_mut().cast(),
            ];
            unsafe {
                status("verify fast control gain", (gain_k.launch)(gain_k.kernel,
                    288, channels as u32, 1, 256, 1, 1, 0, step_graph::stream(), gain_args.as_mut_ptr(), ptr::null_mut()))?;
            }
            return Ok(());
        }
        let [down_k, gain_k] = self.batch_control.as_ref().ok_or("missing fused control kernels")?;
        let mut down_args = [
            ptr::from_ref(&states[0]).cast_mut().cast(), ptr::from_ref(&states[1]).cast_mut().cast(), ptr::from_ref(&states[2]).cast_mut().cast(),
            ptr::from_ref(&messages[0]).cast_mut().cast(), ptr::from_ref(&messages[1]).cast_mut().cast(), ptr::from_ref(&messages[2]).cast_mut().cast(),
            ptr::from_ref(&down[0]).cast_mut().cast(), ptr::from_ref(&down[1]).cast_mut().cast(), ptr::from_ref(&down[2]).cast_mut().cast(),
            ptr::from_ref(&intermediate).cast_mut().cast(), ptr::from_ref(&count_i).cast_mut().cast(),
        ];
        unsafe {
            status("fused control down", (down_k.launch)(down_k.kernel,
                64, channels as u32, 1, 256, 1, 1, 0, step_graph::stream(), down_args.as_mut_ptr(), ptr::null_mut()))?;
        }
        let mut gain_args = [
            ptr::from_ref(&gain[0]).cast_mut().cast(), ptr::from_ref(&gain[1]).cast_mut().cast(), ptr::from_ref(&gain[2]).cast_mut().cast(),
            ptr::from_ref(&forget[0]).cast_mut().cast(), ptr::from_ref(&forget[1]).cast_mut().cast(), ptr::from_ref(&forget[2]).cast_mut().cast(),
            ptr::from_ref(&intermediate).cast_mut().cast(),
            ptr::from_ref(&states[0]).cast_mut().cast(), ptr::from_ref(&states[1]).cast_mut().cast(), ptr::from_ref(&states[2]).cast_mut().cast(),
            ptr::from_ref(&messages[0]).cast_mut().cast(), ptr::from_ref(&messages[1]).cast_mut().cast(), ptr::from_ref(&messages[2]).cast_mut().cast(),
            ptr::from_ref(&out).cast_mut().cast(), ptr::from_ref(&count_i).cast_mut().cast(),
        ];
        unsafe {
            status("fused control gain", (gain_k.launch)(gain_k.kernel,
                288, channels as u32, 1, 256, 1, 1, 0, step_graph::stream(), gain_args.as_mut_ptr(), ptr::null_mut()))?;
        }
        Ok(())
    }

    pub(crate) fn control_qkv_fused(&self, model: u64, matrices: [[&[u8]; 3]; 3],
        storage: &QkvControlInputs, messages: &[ResidentFfn; 4]) -> Result<()> {
        const WIDTH: usize = 2304;
        const RANK: usize = 64;
        let count = storage.tokens;
        if !self.has_verify_fused_control(count) || storage.state_channels == 0 {
            return Err("invalid fused QKV control configuration".into());
        }
        for channel in &matrices {
            if channel.map(|w| w.len()) != [2 * WIDTH * RANK * 4, WIDTH * RANK * 4, WIDTH * RANK * 4] {
                return Err("invalid fused QKV control weights".into());
            }
        }
        let down = [self.expert_weights(model, matrices[0][0])?, self.expert_weights(model, matrices[1][0])?, self.expert_weights(model, matrices[2][0])?];
        let gain = [self.expert_weights(model, matrices[0][1])?, self.expert_weights(model, matrices[1][1])?, self.expert_weights(model, matrices[2][1])?];
        let forget = [self.expert_weights(model, matrices[0][2])?, self.expert_weights(model, matrices[1][2])?, self.expert_weights(model, matrices[2][2])?];
        let state = |ch: usize| -> Result<*mut c_void> {
            let idx = if storage.state_channels == 1 { 0 } else { ch };
            Ok(storage.loop_states[idx].normalized.as_ref().ok_or("missing fused QKV control state")?.raw)
        };
        let states = [state(0)?, state(1)?, state(2)?];
        let msgs = [
            messages[0].normalized.as_ref().ok_or("missing fused Q loop message")?.raw,
            messages[1].normalized.as_ref().ok_or("missing fused K loop message")?.raw,
            messages[2].normalized.as_ref().ok_or("missing fused V loop message")?.raw,
        ];
        let out = storage.results.as_ref().ok_or("missing fused QKV control output")?.raw;
        self.with_expert_scratch(|scratch| {
            let intermediate = self.scratch_buffer(&mut scratch.resident_raw, 3 * (count * RANK + 16) * 4)?.raw;
            self.launch_fused_control(3, count, states, msgs,
                [down[0].raw, down[1].raw, down[2].raw],
                [gain[0].raw, gain[1].raw, gain[2].raw],
                [forget[0].raw, forget[1].raw, forget[2].raw],
                intermediate, out)
        })?;
        let (calls, bytes, norms) = self.control_uploads.get();
        self.control_uploads.set((calls, bytes, norms + 3));
        Ok(())
    }

    pub(crate) fn control_batch(&self, model: u64, matrices: [&[u8]; 3],
        batch: &[(&[f32], &[f32], Vec<f32>)], mut retain: Option<(&mut ResidentFfn, &[f32], bool)>, attention: Option<ControlInput>, grouped: Option<(&QkvControlInputs,usize)>, message:Option<&ResidentFfn>) -> Result<Vec<Vec<f32>>> {
        const WIDTH: usize = 2304;
        const RANK: usize = 64;
        let kernel = self.control.as_ref().ok_or("missing control kernel")?;
        let device_norm=matches!(attention,Some(ControlInput::Device | ControlInput::VerifyDevice));
        let expected_joined=if attention==Some(ControlInput::Device) {0} else {2*WIDTH};
        if !(1..=MAX_PREFILL_BATCH).contains(&batch.len()) || batch.iter().any(|(x,msg,joined)|
            (x.len()!=WIDTH && !((grouped.is_some() || message.is_some()) && attention==Some(ControlInput::Device) && x.is_empty())) || (message.is_none() && msg.len()!=WIDTH) || joined.len()!=expected_joined) ||
            matrices.map(|w| w.len()) != [2*WIDTH*RANK*4, WIDTH*RANK*4, WIDTH*RANK*4] {
            return Err("invalid GPU control batch".into());
        }
        let planar = grouped.filter(|(s,_)| s.state_channels != 0);
        let [down,gain,forget] = matrices;
        let down = self.expert_weights(model,down)?;
        let gain = self.expert_weights(model,gain)?;
        let forget = self.expert_weights(model,forget)?;
        self.with_expert_scratch(|scratch| {
            let (upload,mut raw)=if let Some(msg)=message {
                let raw=if let Some((storage,ch))=grouped {
                    storage.loop_states[if storage.state_channels==1 {0} else {ch}].normalized.as_ref()
                } else {retain.as_ref().and_then(|(ffn,_,_)|ffn.normalized.as_ref())};
                (msg.normalized.as_ref().ok_or("missing loop message")?.raw,raw.ok_or("missing control state")?.raw)
            } else if let Some((storage,channel))=grouped {
                if !device_norm || storage.tokens!=batch.len() || channel>=3 {return Err("invalid grouped control input".into());}
                let base=storage.device.as_ref().ok_or("missing grouped control input")?.raw;
                let raw = if storage.state_channels != 0 {
                    let index = if storage.state_channels == 1 {0} else {channel};
                    storage.loop_states[index].normalized.as_ref().ok_or("missing resident loop state")?.raw
                } else { base.cast::<f32>().wrapping_add(channel*batch.len()*2*WIDTH).cast() };
                (base,raw)
            } else {
                let raw_offset=if device_norm {0} else {batch.len()*2*WIDTH};
                let mut host=Vec::with_capacity(raw_offset+batch.len()*2*WIDTH);
                if !device_norm { for (_,_,joined) in batch { host.extend_from_slice(joined); } }
                for (x,msg,_) in batch { host.extend_from_slice(x); host.extend_from_slice(msg); }
                let upload=self.upload_scratch(&mut scratch.activation,&host)?;
                if attention.is_some() {
                    let (calls,bytes,norms)=self.control_uploads.get();
                    self.control_uploads.set((calls+1,bytes+size_of_val(host.as_slice()),norms));
                }
                (upload,upload.cast::<f32>().wrapping_add(raw_offset).cast::<c_void>())
            };
            let mut messages = if message.is_some() {upload} else {planar.map_or(ptr::null_mut(), |(_,channel)|
                upload.cast::<f32>().wrapping_add(channel*batch.len()*WIDTH).cast::<c_void>())};
            if self.has_verify_fused_control(batch.len()) && attention == Some(ControlInput::Device) && grouped.is_none() && message.is_some()
                && retain.as_ref().is_some_and(|(_, _, verify)| !*verify) {
                let intermediate = self.scratch_buffer(&mut scratch.resident_raw, (batch.len() * RANK + 16) * 4)?.raw;
                let (device, scale, _) = retain.as_mut().unwrap();
                let output = self.scratch_buffer(&mut device.normalized, batch.len() * WIDTH * 4)?.raw;
                self.launch_fused_control(1, batch.len(), [raw; 3], [messages; 3],
                    [down.raw; 3], [gain.raw; 3], [forget.raw; 3], intermediate, output)?;
                let (calls, bytes, norms) = self.control_uploads.get();
                self.control_uploads.set((calls, bytes, norms + 1));
                if scale.len() != WIDTH { return Err("invalid FFN norm scale".into()); }
                let weights = self.resident_view(scale)?.raw;
                let half = self.scratch_buffer(&mut device.half, batch.len() * WIDTH * 2)?.raw;
                self.normalize_ffn_rows(output, half, weights, batch.len(), scale.len())?;
                device.tokens = batch.len();
                return Ok(Vec::new());
            }
            let packed=if device_norm {
                let norm=self.control_norm.as_ref().ok_or("missing control input normalization kernel")?;
                let size=batch.len()*2*WIDTH;
                let mut joined=self.scratch_buffer(&mut scratch.batch_input,size*4)?.raw;
                if planar.is_some() || message.is_some() {
                    let k = &self.planar_control.as_ref().ok_or("missing planar loop kernels")?[0];
                    let mut args=[&mut raw,&mut messages,&mut joined].map(|p|ptr::from_mut(p).cast());
                    unsafe {status("normalize resident loop inputs",(k.launch)(k.kernel,(2*batch.len()) as u32,1,1,
                        256,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                } else {
                let mut args=[&mut raw,&mut joined].map(|p|ptr::from_mut(p).cast());
                unsafe {status("normalize control input",(norm.launch)(norm.kernel,(2*batch.len()) as u32,1,1,
                    256,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                }
                let (calls,bytes,norms)=self.control_uploads.get();
                self.control_uploads.set((calls,bytes,norms+1));
                if attention==Some(ControlInput::VerifyDevice) {
                    let mut actual=vec![0.;size];
                    self.finish_projection(joined,&mut actual)?;
                    let reference=batch.iter().flat_map(|(_,_,v)|v);
                    if let Some(i)=actual.iter().zip(reference).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                        return Err(format!("control input normalization differs at component {i}").into());
                    }
                }
                joined
            } else {upload};
            let intermediate = self.scratch_buffer(&mut scratch.resident_raw,batch.len()*RANK*4)?.raw;
            let elements=batch.len()*WIDTH;
            let destination=match retain.as_mut() {
                Some((device,_,_))=> &mut device.normalized,
                None=> &mut scratch.output,
            };
            let grouped_output = grouped.and_then(|(s, channel)| s.results.as_ref().map(|buffer|
                buffer.raw.cast::<f32>().wrapping_add(channel*elements).cast()));
            let output = match grouped_output {
                Some(raw) => raw,
                None => self.scratch_buffer(destination,elements*4)?.raw,
            };
            let launch = |mut w:*mut c_void, mut f:*mut c_void, mut input:*mut c_void, mut source:*mut c_void, mut out:*mut c_void, mut cols:i32,mut rows:i32| {
                let mut args = [ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut f).cast(),ptr::from_mut(&mut input).cast(),
                    ptr::from_mut(&mut source).cast(),ptr::from_mut(&mut out).cast(),ptr::from_mut(&mut cols).cast(),ptr::from_mut(&mut rows).cast()];
                unsafe { status("loop control",(kernel.launch)(kernel.kernel,(rows as u32).div_ceil(4),batch.len() as u32,1,
                    128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut())) }
            };
            launch(down.raw,ptr::null_mut::<c_void>(),packed,raw,intermediate,(2*WIDTH) as i32,RANK as i32)?;
            if planar.is_some() || message.is_some() {
                if let Some(k) = self.gain_tile8.as_ref().filter(|_| (self.prefill_width == 512 || self.batch_down.is_some()) && batch.len() >= 8) {
                    let mut buffers = [gain.raw,forget.raw,intermediate,raw,messages,output];
                    let (mut rows,mut rank,mut count) = (WIDTH as i32,RANK as i32,i32::try_from(batch.len())?);
                    let mut args = [ptr::null_mut();9];
                    args[..6].copy_from_slice(&buffers.each_mut().map(|p|ptr::from_mut(p).cast()));
                    args[6..].copy_from_slice(&[&mut rows,&mut rank,&mut count].map(|p|ptr::from_mut(p).cast()));
                    unsafe {status("tiled loop gain and forget",(k.launch)(k.kernel,(WIDTH as u32).div_ceil(4),
                        (count as u32).div_ceil(8),1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                } else {
                    let k = &self.planar_control.as_ref().ok_or("missing planar loop kernels")?[1];
                    let mut args=[gain.raw,forget.raw,intermediate,raw,messages,output];
                    let mut pointers=args.each_mut().map(|p|ptr::from_mut(p).cast());
                    unsafe {status("resident loop gain and forget",(k.launch)(k.kernel,(WIDTH/4) as u32,batch.len() as u32,1,
                        128,1,1,0,step_graph::stream(),pointers.as_mut_ptr(),ptr::null_mut()))?;}
                }
            } else { launch(gain.raw,forget.raw,intermediate,raw,output,RANK as i32,WIDTH as i32)?; }
            let mut result=Vec::new();
            if grouped_output.is_none() && retain.as_ref().is_none_or(|(_,_,verify)| *verify) {
                result.resize(elements,0.);
                self.finish_projection(output,&mut result)?;
                if attention.is_some() { self.count_control_read(elements); }
            }
            if let Some((device,scale,_))=retain {
                if scale.len()!=WIDTH {return Err("invalid FFN norm scale".into());}
                let weights=self.resident_view(scale)?.raw;
                let half=self.scratch_buffer(&mut device.half,elements*2)?.raw;
                self.normalize_ffn_rows(output,half,weights,batch.len(),scale.len())?;
                device.tokens=batch.len();
            }
            Ok(result.chunks_exact(WIDTH).map(<[f32]>::to_vec).collect())
        })
    }

    fn normalize_ffn_rows(&self, mut input: *mut c_void, mut half: *mut c_void, mut weights: *mut c_void,
        rows: usize, columns: usize) -> Result<()> {
        let mut width = i32::try_from(columns)?;
        let mut args = [ptr::from_mut(&mut input).cast(), ptr::from_mut(&mut half).cast(),
            ptr::from_mut(&mut weights).cast(), ptr::from_mut(&mut width).cast()];
        if let Some(k) = &self.parallel_ffn_norm {
            unsafe {status("parallel FFN RMS",(k.launch)(k.kernel,rows as u32,1,1,256,1,1,0,
                step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))}
        } else {
            let k = self.ffn_normalize.as_ref().ok_or("missing FFN norm")?;
            unsafe {status("ordered FFN RMS",(k.launch)(k.kernel,rows as u32,1,1,256,1,1,0,
                step_graph::stream(),args[..3].as_mut_ptr(),ptr::null_mut()))}
        }
    }

    fn load_module(&self, image: crate::hip_core::Images, symbol: &CStr) -> Result<KernelModule> {
        self.load_module_bytes(self.capabilities.target.image(image),symbol)
    }

    fn load_module_bytes(&self, image: &[u8], symbol: &CStr) -> Result<KernelModule> {
        if image.len() < 64 || &image[..4] != b"\x7fELF" {
            return Err("expected an AMDGPU ELF code object for HIP kernel".into());
        }
        unsafe {
            let load = self
                ._hip
                .get::<unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32>(
                    b"hipModuleLoadData",
                )?;
            let get_kernel = self._hip.get::<unsafe extern "C" fn(
                *mut *mut c_void,
                *mut c_void,
                *const c_char,
            ) -> i32>(b"hipModuleGetFunction")?;
            let unload = *self._hip.get::<Free>(b"hipModuleUnload")?;
            let launch = *self._hip.get::<ModuleLaunch>(b"hipModuleLaunchKernel")?;
            let mut module = ptr::null_mut();
            status(
                "hipModuleLoadData",
                load(&mut module, image.as_ptr().cast()),
            )?;
            let mut loaded = KernelModule {
                module,
                kernel: ptr::null_mut(),
                unload,
                launch,
            };
            status(
                "hipModuleGetFunction",
                get_kernel(&mut loaded.kernel, module, symbol.as_ptr()),
            )?;
            Ok(loaded)
        }
    }

    pub(crate) fn nvfp4_q8(
        &self,
        model: u64,
        rows: usize,
        weights: &[u8],
        x: &[f32],
        round_half: impl Fn(f32) -> f32,
    ) -> Result<Option<Vec<f32>>> {
        let Some(module) = &self.q8 else {
            return Ok(None);
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q8Block {
            scale: f32,
            codes: [i8; 32],
        }
        let mut rows = u32::try_from(rows)?;
        let mut blocks = u32::try_from(x.len() / 64)?;
        if rows == 0
            || blocks == 0
            || x.len() % 64 != 0
            || weights.len() != rows as usize * blocks as usize * 36
            || x.iter().any(|v| !v.is_finite())
        {
            return Err("invalid NVFP4 Q8 matrix or activation".into());
        }
        let activation = x
            .chunks_exact(32)
            .map(|chunk| {
                let delta = chunk.iter().map(|x| x.abs()).fold(0., f32::max) / 127.;
                let mut codes = [0; 32];
                if delta != 0. {
                    for (code, value) in codes.iter_mut().zip(chunk) {
                        *code = (value / delta).round() as i8;
                    }
                }
                Q8Block {
                    scale: round_half(delta),
                    codes,
                }
            })
            .collect::<Vec<_>>();
        let w = self.expert_weights(model, weights)?;
        self.with_expert_scratch(|scratch| {
            let mut w_ptr = w.raw;
            let mut a_ptr = self.upload_scratch(&mut scratch.activation, &activation)?;
            let mut output = vec![f32::NAN; rows as usize];
            let mut y_ptr = self.scratch_buffer(&mut scratch.output, size_of_val(output.as_slice()))?.raw;
            let mut args = [
                (&mut w_ptr as *mut *mut c_void).cast(),
                (&mut a_ptr as *mut *mut c_void).cast(),
                (&mut rows as *mut u32).cast(),
                (&mut blocks as *mut u32).cast(),
                (&mut y_ptr as *mut *mut c_void).cast(),
            ];
            unsafe {
                status(
                    "inkling_nvfp4_q8",
                    (module.launch)(
                        module.kernel,
                        rows.div_ceil(4),
                        1,
                        1,
                        32,
                        1,
                        1,
                        0,
                        step_graph::stream(),
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                )?;
            }
            self.finish_projection(y_ptr, &mut output)?;
            Ok(Some(output))
        })
    }

    fn start_decode_event(&self) -> Result<()> {
        if let Some(e) = self.events.as_ref().filter(|_| self.decode_events_active.get()) { e.start()?; }
        Ok(())
    }

    fn end_decode_event(&self, index: usize) -> Result<()> {
        if let Some(e) = self.events.as_ref().filter(|_| self.decode_events_active.get()) {
            let mut times = self.decode_gpu_ms.get();
            times[index] += e.finish()?;
            self.decode_gpu_ms.set(times);
        }
        Ok(())
    }

    fn capture_down_input(&self, source: *mut c_void, bytes: usize) -> Result<()> {
        let mut data = vec![0u8; bytes];
        unsafe { status("verify width-one Down input", self.copy_counted(data.as_mut_ptr().cast(), source, bytes, 2))?; }
        *self.verified_down_input.borrow_mut() = Some(data);
        Ok(())
    }

    #[track_caller]
    fn allocate(&self, bytes: usize) -> Result<Buffer> {
        self.alloc_count.set(self.alloc_count.get() + 1);
        if let Some(pool)=&self.workspace {
            if let Some(buffer)=pool.take(bytes) {return Ok(buffer);}
        }
        loop {
            let mut raw = ptr::null_mut();
            let code = unsafe { crate::startup::timed("vram_alloc_ms",||(self.malloc)(&mut raw, bytes)) };
            if code == HIP_OUT_OF_MEMORY {
                if self.weights.borrow_mut().evict_oldest() {
                    continue;
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::OutOfMemory, "hipMalloc returned HIP error 2",
                ).into());
            }
            status("hipMalloc", code)?;
            return Ok(Buffer { lease: None, parent: None, raw, bytes, free: self.free });
        }
    }

    // Values passed here use C-compatible layouts, including kernel descriptors.
    unsafe fn copy_counted(&self, dst:*mut c_void, src:*const c_void, bytes:usize, kind:i32)->i32 {
        let stream = step_graph::stream();
        let code = if kind == 3 && !stream.is_null() {
            unsafe { (self.copy_async)(dst, src, bytes, kind, stream) }
        } else {
            unsafe { (self.copy)(dst, src, bytes, kind) }
        };
        if code==0 && (1..=2).contains(&kind) {
            let mut totals=self.transfer_bytes.get();
            totals[(kind-1) as usize]+=bytes as u64;
            self.transfer_bytes.set(totals);
            let mut calls = self.copy_calls.get();
            calls[(kind - 1) as usize] += 1;
            self.copy_calls.set(calls);
        }
        code
    }

    fn copy_to_device<T: Copy>(&self, buffer: &Buffer, values: &[T]) -> Result<()> {
        let bytes = size_of_val(values);
        debug_assert!(bytes <= buffer.bytes);
        unsafe { status("hipMemcpy H2D", self.copy_counted(buffer.raw, values.as_ptr().cast(), bytes, 1)) }
    }

    fn upload<T: Copy>(&self, values: &[T]) -> Result<Buffer> {
        let buffer = self.allocate(size_of_val(values))?;
        self.copy_to_device(&buffer, values)?;
        Ok(buffer)
    }

    #[track_caller]
    fn scratch_buffer<'a>(&self, slot: &'a mut Option<Buffer>, bytes: usize) -> Result<&'a Buffer> {
        if slot.as_ref().is_none_or(|buffer| buffer.bytes < bytes) {
            *slot = Some(self.allocate(bytes)?);
        }
        Ok(slot.as_ref().expect("scratch buffer allocated"))
    }

    fn upload_scratch<T: Copy>(&self, slot: &mut Option<Buffer>, values: &[T]) -> Result<*mut c_void> {
        let buffer = self.scratch_buffer(slot, size_of_val(values))?;
        self.copy_to_device(buffer, values)?;
        Ok(buffer.raw)
    }

    fn with_expert_scratch<T>(&self, run: impl FnOnce(&mut ExpertScratch) -> Result<T>) -> Result<T> {
        let mut scratch = self.expert_scratch.borrow_mut();
        let result = run(&mut scratch);
        if result.is_err() {
            // Failed launches or synchronizations discard their working buffers.
            *scratch = ExpertScratch::default();
        }
        result
    }

    fn finish_projection(&self, source: *mut c_void, output: &mut [f32]) -> Result<()> {
        self.read_output(source,output)
    }

    fn read_output<T: Copy>(&self, source: *mut c_void, output: &mut [T]) -> Result<()> {
        // NVFP4 launches use the null stream. The blocking D2H copy is queued
        // on that same stream and returns after the kernel and copy finish.
        unsafe {
            let code = self.copy_counted(
                output.as_mut_ptr().cast(), source, size_of_val(output), 2,
            );
            if code != 0 {
                // A failed copy may not have reached the queue. Drain outstanding
                // work before the caller releases scratch and weight buffers.
                let _ = (self.sync)();
            }
            status("hipMemcpy D2H", code)
        }
    }

    fn expert_weights(&self, model: u64, weights: &[u8]) -> Result<Rc<Buffer>> {
        self.cached_weights(model, weights, false)
    }

    pub(super) fn upload_file_region(
        &self,
        dst: *mut c_void,
        path: &Path,
        file_offset: u64,
        total_len: usize,
    ) -> Result<Option<usize>> {
        if !fast_startup_enabled() || total_len == 0 {
            return Ok(None);
        }
        const HIP_EVENT_DISABLE_TIMING: u32 = 2;

        type HostMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
        type StreamCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
        type EventCreateFlags = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
        type EventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;

        struct PinnedGuard {
            host_free: Free,
            event_destroy: Free,
            stream_destroy: Free,
            stream: *mut c_void,
            events: [*mut c_void; 2],
            bufs: [*mut c_void; 2],
        }
        impl Drop for PinnedGuard {
            fn drop(&mut self) {
                unsafe {
                    for &e in &self.events {
                        if !e.is_null() { (self.event_destroy)(e); }
                    }
                    if !self.stream.is_null() { (self.stream_destroy)(self.stream); }
                    for &b in &self.bufs {
                        if !b.is_null() { (self.host_free)(b); }
                    }
                }
            }
        }

        let (host_malloc, host_free, stream_create, stream_sync, stream_destroy,
            event_create, event_record, event_sync, event_destroy) = unsafe {
            let Ok(hm) = self._hip.get::<HostMalloc>(b"hipHostMalloc") else { return Ok(None); };
            let Ok(hf) = self._hip.get::<Free>(b"hipHostFree") else { return Ok(None); };
            let Ok(sc) = self._hip.get::<StreamCreate>(b"hipStreamCreate") else { return Ok(None); };
            let Ok(ss) = self._hip.get::<Free>(b"hipStreamSynchronize") else { return Ok(None); };
            let Ok(sd) = self._hip.get::<Free>(b"hipStreamDestroy") else { return Ok(None); };
            let Ok(ec) = self._hip.get::<EventCreateFlags>(b"hipEventCreateWithFlags") else { return Ok(None); };
            let Ok(er) = self._hip.get::<EventRecord>(b"hipEventRecord") else { return Ok(None); };
            let Ok(es) = self._hip.get::<Free>(b"hipEventSynchronize") else { return Ok(None); };
            let Ok(ed) = self._hip.get::<Free>(b"hipEventDestroy") else { return Ok(None); };
            (*hm, *hf, *sc, *ss, *sd, *ec, *er, *es, *ed)
        };


        let chunk_size = (32 * MIB).min(total_len);
        let allocation=std::time::Instant::now();
        let mut guard = PinnedGuard {
            host_free,
            event_destroy,
            stream_destroy,
            stream: ptr::null_mut(),
            events: [ptr::null_mut(); 2],
            bufs: [ptr::null_mut(); 2],
        };
        unsafe {
            if stream_create(&mut guard.stream) != 0 { return Ok(None); }
            for i in 0..2 {
                if event_create(&mut guard.events[i], HIP_EVENT_DISABLE_TIMING) != 0 { return Ok(None); }
                if host_malloc(&mut guard.bufs[i], chunk_size, 0) != 0 { return Ok(None); }
            }
        }

        crate::startup::add("vram_alloc_ms",allocation.elapsed());
        crate::weight_io::pipeline(path,file_offset,total_len,|fill|{
            let begin=std::time::Instant::now();
            let mut read=std::time::Duration::ZERO;
            let mut in_flight = [false; 2];
            let mut offset = 0usize;
            let mut copies = 0usize;
            while offset < total_len {
                let slot = copies & 1;
                let len = (total_len - offset).min(chunk_size);
                unsafe {
                    if in_flight[slot] {
                        status("preload wait pinned slot", event_sync(guard.events[slot]))?;
                    }
                    let host_slice = std::slice::from_raw_parts_mut(guard.bufs[slot].cast::<u8>(), len);
                    let t=std::time::Instant::now();
                    fill(host_slice)?;
                    read+=t.elapsed();
                    status(
                        "preload async H2D",
                        (self.copy_async)(
                            dst.cast::<u8>().add(offset).cast(),
                            guard.bufs[slot].cast_const(),
                            len,
                            1,
                            guard.stream,
                        ),
                    )?;
                    status("preload record event", event_record(guard.events[slot], guard.stream))?;
                }
                in_flight[slot] = true;
                let mut c = self.copy_calls.get();
                c[0] += 1;
                self.copy_calls.set(c);
                let mut b = self.transfer_bytes.get();
                b[0] += len as u64;
                self.transfer_bytes.set(b);
                offset += len;
                copies += 1;
            }
            unsafe {
                status("preload sync stream", stream_sync(guard.stream))?;
            }
            crate::startup::transfer(read,begin.elapsed().saturating_sub(read),total_len);
            Ok(Some(copies))
        })
    }

    pub(crate) fn preload(&mut self, model: u64, path: &Path, file_offset: u64, payload: &[u8]) -> Result<()> {
        let timing = std::env::var_os("INKLING_STARTUP_TIMING").is_some();
        let t0 = std::time::Instant::now();
        match std::env::var_os("INKLING_DECODE_VOCAB").as_deref() {
            Some(v) if v == "1" || v == "verify" => {
                self.verify_vocab = v == "verify";
                let image = crate::hip_core::hip_images!("decode-vocab");
                self.vocab = Some([self.load_module(image, c"vocab_rows")?, self.load_module(image, c"vocab_select")?]);
            }
            None => (),
            Some(v) if v == "0" => (),
            _ => return Err("INKLING_DECODE_VOCAB expects 0, 1 or verify".into()),
        }
        let kernel = self.load_module(crate::hip_core::hip_images!("resident-scales"), c"resident_scales")?;
        let auto_experts = self.prefill_width >= 32 && self.expert_vram_available(payload.len());
        let load_decode_experts = || -> Result<[KernelModule; 3]> {
            let image = crate::hip_core::hip_images!("decode-experts");
            Ok([self.load_module(image, c"route_q5")?, self.load_module(image, c"mix_q8")?,
                self.load_module(crate::hip_core::hip_images!("expand-route-fp32"), c"expand_route_fp32")?])
        };
        let decode_mode = std::env::var_os("INKLING_DECODE_MOE");
        self.decode_experts = match decode_mode.as_deref() {
            Some(v) if v == "1" || v == "verify" => Some(load_decode_experts()?),
            None if auto_experts && std::env::var_os("INKLING_GPU_ROUTE").as_deref() == Some(std::ffi::OsStr::new("1")) => load_decode_experts().ok(),
            None => None,
            Some(v) if v == "0" => None,
            _ => return Err("INKLING_DECODE_MOE expects 0, 1 or verify".into()),
        };
        self.verify_decode_experts = decode_mode.as_deref() == Some(std::ffi::OsStr::new("verify"));
        self.decode_attention = match std::env::var("INKLING_DECODE_ATTENTION").as_deref() {
            Ok("1") => Some(DecodeAttention::load(self, false)?),
            Ok("verify") => Some(DecodeAttention::load(self, true)?),
            Err(std::env::VarError::NotPresent) if self.prefill_width >= 32 && self.decode_experts.is_some()
                && !self.verify_decode_experts && self.has_attention_q_gate()
                && std::env::var_os("INKLING_GPU_ROUTE").as_deref() == Some(std::ffi::OsStr::new("1"))
                && std::env::var_os("INKLING_SINGLE_Q_GATE").as_deref() != Some(std::ffi::OsStr::new("0"))
                // In addition to prefill scratch, allow room for all 48 decode KV histories.
                && self.expert_vram_available(payload.len().saturating_add(800 * MIB)) => {
                    DecodeAttention::load(self, false).ok()
                }
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("INKLING_DECODE_ATTENTION expects 0, 1 or verify".into()),
        };
        self.force_expert_handoff = std::env::var_os("INKLING_EXPERT_SITU_HANDOFF").as_deref() == Some(std::ffi::OsStr::new("1"));
        if std::env::var("INKLING_D3A_VOCAB").as_deref() == Ok("1") && self.capabilities.wave_size == 32 {
            let symbol = if self.capabilities.has_dp4a { c"decode_batch_vocab_dot4" } else { c"decode_batch_vocab" };
            self.batch_vocab = Some(self.load_module(crate::hip_core::hip_images!("decode-batch-q8"),symbol)?);
            let image = crate::hip_core::hip_images!("decode-vocab");
            self.batch_argmax = Some([self.load_module(image, c"vocab_batch_groups")?,
                self.load_module(image, c"vocab_select")?]);
            if self.capabilities.supports_graph && std::env::var("INKLING_D3A_VOCAB_GRAPH").as_deref() == Ok("1") {
                self.vocab_graph = Some(step_graph::VocabGraph::new(self)?);
            }
        }
        self.prefill_vocab=match std::env::var("INKLING_PREFILL_VOCAB").as_deref() {
            Ok("1") => Some(self.load_module(crate::hip_core::hip_images!("decode-vocab"),c"vocab_rows")?),
            Ok("0") | Err(_) => None,
            _ => return Err("INKLING_PREFILL_VOCAB expects 0 or 1".into()),
        };
        self.embedding = match std::env::var("INKLING_RESIDENT_EMBEDDING").as_deref() {
            Ok("1") => Some(self.load_module(crate::hip_core::hip_images!("prefill-embedding"),c"embed_q8")?),
            Ok("0") | Err(_) => None,
            _ => return Err("INKLING_RESIDENT_EMBEDDING expects 0 or 1".into()),
        };
        match std::env::var("INKLING_RESIDENT_Q5_INPUT").as_deref() {
            Ok("1") => {
                let image=crate::hip_core::hip_images!("prefill-q5-input");
                self.q5_input=Some([self.load_module(image,c"pack_q8_k")?,self.load_module(image,c"route_q5_batch")?]);
            }
            Ok("0") | Err(_) => (),
            _ => return Err("INKLING_RESIDENT_Q5_INPUT expects 0 or 1".into()),
        }
        if std::env::var("INKLING_PREFILL_EXPERT_MIX").as_deref() == Ok("1") {
            self.expert_mix = Some(self.load_module(crate::hip_core::hip_images!("prefill-expert-mix"), c"mix_expert_batch")?);
        }
        self.expert_situ_q8 = match std::env::var_os("INKLING_EXPERT_SITU_HANDOFF").as_deref() {
            Some(v) if v=="1" => Some(self.load_module(crate::hip_core::hip_images!("expert-situ-q8"), c"expert_situ_q8")?),
            None if auto_experts => self.load_module(crate::hip_core::hip_images!("expert-situ-q8"), c"expert_situ_q8").ok(),
            Some(v) if v!="0" => return Err("INKLING_EXPERT_SITU_HANDOFF must be 0 or 1".into()),
            _ => None,
        };
        self.force_q8_down = std::env::var_os("INKLING_GPU_Q8_DOWN").as_deref() == Some(std::ffi::OsStr::new("1"));
        self.expert_q8_down = match std::env::var_os("INKLING_GPU_Q8_DOWN").as_deref() {
            Some(v) if v=="1" => Some(self.load_module(crate::hip_core::hip_images!("expert-q8-down"), c"expert_q8_down")?),
            None if auto_experts => self.load_module(crate::hip_core::hip_images!("expert-q8-down"), c"expert_q8_down").ok(),
            Some(v) if v!="0" => return Err("INKLING_GPU_Q8_DOWN must be 0 or 1".into()),
            _ => None,
        };
        self.force_q5_gate = std::env::var_os("INKLING_GPU_Q5_GATE").as_deref() == Some(std::ffi::OsStr::new("1"));
        self.expert_q5_gate = match std::env::var_os("INKLING_GPU_Q5_GATE").as_deref() {
            Some(v) if v=="1" => Some(self.load_module(crate::hip_core::hip_images!("expert-q5-gate"), c"expert_q5_gate")?),
            None if auto_experts =>
                self.load_module(crate::hip_core::hip_images!("expert-q5-gate"), c"expert_q5_gate").ok(),
            Some(v) if v!="0" => return Err("INKLING_GPU_Q5_GATE must be 0 or 1".into()),
            _ => None,
        };
        match std::env::var_os("INKLING_GPU_ROUTE").as_deref() {
            Some(v) if v == "1" => {
                self.ffn_normalize = match std::env::var_os("INKLING_FFN_DEVICE_HANDOFF").as_deref() {
                    Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("normalize-ffn"), c"normalize_ffn")?),
                    None => self.load_module(crate::hip_core::hip_images!("normalize-ffn"), c"normalize_ffn").ok(),
                    Some(v) if v == "0" => None,
                    _ => return Err("INKLING_FFN_DEVICE_HANDOFF expects 0 or 1".into()),
                };
                self.parallel_ffn_norm = match std::env::var_os("INKLING_PREFILL_PARALLEL_FFN_RMS").as_deref() {
                    Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("parallel-ffn"), c"normalize_ffn_parallel")?),
                    None => None,
                    Some(v) if v == "0" => None,
                    _ => return Err("INKLING_PREFILL_PARALLEL_FFN_RMS expects 0 or 1".into()),
                };
                self.route_fp32_expand = match std::env::var_os("INKLING_ROUTE_SHARED_FP32").as_deref() {
                    Some(v) if v == "1" => Some(self.load_module(crate::hip_core::hip_images!("expand-route-fp32"), c"expand_route_fp32")?),
                    None => None,
                    Some(v) if v == "0" => None,
                    _ => return Err("INKLING_ROUTE_SHARED_FP32 must be 0 or 1".into()),
                };
                let image = crate::hip_core::hip_images!("moe-route");
                self.route_modules = Some([self.load_module(image,c"route_scores")?,
                    self.load_module(image,c"route_experts")?]);
            }
            None => (),
            Some(v) if v == "0" => (),
            _ => return Err("INKLING_GPU_ROUTE must be 0 or 1".into()),
        }
        let t_mods = t0.elapsed();
        crate::startup::add("module_ms",t_mods);
        let t_alloc0 = std::time::Instant::now();
        let bank = self.allocate(payload.len())?;
        let t_alloc = t_alloc0.elapsed();
        let t_copy0 = std::time::Instant::now();
        let copies = if let Some(n) = self.upload_file_region(bank.raw, path, file_offset, payload.len())? {
            n
        } else {
            let chunk_size = 64 * MIB;
            for (i, chunk) in payload.chunks(chunk_size).enumerate() {
                unsafe { status("preload GGUF", self.copy_counted(bank.raw.cast::<u8>().add(i*chunk_size).cast(), chunk.as_ptr().cast(), chunk.len(), 1))?; }
            }
            payload.len().div_ceil(chunk_size)
        };
        let t_copy = t_copy0.elapsed();
        eprintln!("RESIDENT_WEIGHTS bytes={} copies={}", payload.len(), copies);
        let t_ws0 = std::time::Instant::now();
        if (self.prefill_width == 512 || self.batch_down.is_some()) && std::env::var("INKLING_PREFILL_WORKSPACE").as_deref()==Ok("1") {
            let backing=self.allocate(3072*MIB)?;
            self.workspace=Some(Rc::new(Workspace {free:RefCell::new(vec![(0,backing.bytes)]),backing}));
        }
        if timing {
            eprintln!("STARTUP_PRELOAD modules_ms={:.2} alloc_ms={:.2} copy_ms={:.2} workspace_ms={:.2} total_ms={:.2}",
                t_mods.as_secs_f64() * 1000.0, t_alloc.as_secs_f64() * 1000.0,
                t_copy.as_secs_f64() * 1000.0, t_ws0.elapsed().as_secs_f64() * 1000.0, t0.elapsed().as_secs_f64() * 1000.0);
        }
        self.resident_bank = Some((model, payload.as_ptr() as usize, Rc::new(bank), kernel));
        Ok(())
    }

    pub(crate) fn all_weights_resident(&self) -> bool { self.resident_bank.is_some() }

    pub(crate) fn has_decode_vocab(&self) -> bool { self.vocab.is_some() }

    pub(crate) fn vocab_greedy(&self, weights: &[u8], packed: &[u64], pitch: usize, rows: usize) -> Result<(usize, Vec<f32>)> {
        if pitch == 0 || pitch % 34 != 0 || packed.len() != pitch.div_ceil(8)
            || weights.len() != rows.checked_mul(pitch).ok_or("vocab weights overflow")? || rows == 0 {
            return Err("invalid Q8_0 vocabulary matrix".into());
        }
        let [project, select] = self.vocab.as_ref().ok_or("missing vocabulary kernels")?;
        let mut w = self.resident_view(weights)?.raw;
        let mut rows_i = i32::try_from(rows)?;
        let mut blocks = i32::try_from(pitch / 34)?;
        let mut count = i32::try_from(rows.div_ceil(32))?;
        self.with_expert_scratch(|s| {
            let mut x = self.upload_scratch(&mut s.activation, packed)?;
            let mut groups = self.scratch_buffer(&mut s.vocab_groups, count as usize * 8)?.raw;
            let mut id_ptr = self.scratch_buffer(&mut s.vocab_id, 4)?.raw;
            let mut scores = if self.verify_vocab { self.scratch_buffer(&mut s.output, rows * 4)?.raw } else { ptr::null_mut() };
            let mut args = [ptr::from_mut(&mut w).cast(), ptr::from_mut(&mut x).cast(), ptr::from_mut(&mut blocks).cast(),
                ptr::from_mut(&mut rows_i).cast(), ptr::from_mut(&mut groups).cast(), ptr::from_mut(&mut scores).cast()];
            self.start_decode_event()?;
            unsafe {
                status("decode vocabulary rows", (project.launch)(project.kernel, count as u32, 1, 1,
                    256, 1, 1, 0, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?;
                let mut args = [ptr::from_mut(&mut groups).cast(), ptr::from_mut(&mut count).cast(), ptr::from_mut(&mut id_ptr).cast()];
                status("decode vocabulary select", (select.launch)(select.kernel, 1, 1, 1,
                    256, 1, 1, 0, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?;
            }
            self.end_decode_event(2)?;
            let mut id = -1i32;
            unsafe { status("decode greedy id", self.copy_counted(ptr::from_mut(&mut id).cast(), id_ptr, 4, 2))?; }
            let id = usize::try_from(id).ok().filter(|i| *i < rows).ok_or("invalid GPU logits")?;
            let mut values = Vec::new();
            if self.verify_vocab {
                values.resize(rows, 0.);
                self.finish_projection(scores, &mut values)?;
            }
            Ok((id, values))
        })
    }

    fn resident_view<T>(&self, values: &[T]) -> Result<Buffer> {
        let (_, base, bank, _) = self.resident_bank.as_ref().ok_or("missing resident bank")?;
        let bytes = size_of_val(values);
        let offset = (values.as_ptr() as usize).checked_sub(*base)
            .filter(|o| o.checked_add(bytes).is_some_and(|n| n <= bank.bytes))
            .ok_or("weight range outside resident GGUF")?;
        Ok(Buffer { lease: None, raw: bank.raw.cast::<u8>().wrapping_add(offset).cast(), bytes,
            free: self.free, parent: Some(Rc::clone(bank)) })
    }

    fn static_floats(&self, values: &[f32]) -> Result<Buffer> {
        if self.all_weights_resident() { return self.resident_view(values); }
        let out = self.upload(values)?;
        self.count_weight_copy(size_of_val(values));
        Ok(out)
    }

    fn count_weight_copy(&self, bytes:usize) {
        let [calls, total] = self.weight_copies.get();
        self.weight_copies.set([calls + 1, total + bytes as u64]);
        if self.expert_seen.is_some() {
            let mut stats=self.expert_transfers.borrow_mut();
            stats.weight_copy_calls+=1;
            stats.weight_copy_bytes+=bytes as u64;
        }
    }

    fn cached_weights(&self, model: u64, weights: &[u8], track_expert: bool) -> Result<Rc<Buffer>> {
        if let Some((id, _, _, _)) = &self.resident_bank {
            if *id != model { return Err("resident model mismatch".into()); }
            return Ok(Rc::new(self.resident_view(weights)?));
        }
        // The address identifies the exact range in this model's read-only mapping.
        let key = WeightKey {
            model,
            address: weights.as_ptr() as usize,
            bytes: weights.len(),
        };
        if let Some(buffer) = self.weights.borrow_mut().get(key) {
            return Ok(buffer);
        }
        let retain = self.weights.borrow_mut().make_room(key.bytes);
        let buffer = Rc::new(self.allocate(weights.len())?);
        let seen = self.expert_seen.as_ref().filter(|_| track_expert);
        let started = seen.map(|_| std::time::Instant::now());
        self.copy_to_device(&buffer, weights)?;
        self.count_weight_copy(weights.len());
        if let (Some(start), Some(seen)) = (started, seen) {
            let seconds = start.elapsed().as_secs_f64();
            let mut t = self.expert_transfers.borrow_mut();
            if seen.borrow_mut().insert(key) {
                t.first_calls += 1;
                t.first_bytes += weights.len() as u64;
                t.first_seconds += seconds;
            } else {
                t.repeat_calls += 1;
                t.repeat_bytes += weights.len() as u64;
                t.repeat_seconds += seconds;
            }
        }
        if retain {
            self.weights.borrow_mut().insert(key, Rc::clone(&buffer));
        }
        Ok(buffer)
    }

    pub(crate) fn select_q_gate_tile4(&self, validated_long: bool) {
        self.tile4_active.set(self.force_tile4 || validated_long);
    }

    pub(crate) fn configure_for_prefill(&mut self, new_tokens: usize, reused: usize) {
        self.share_expert_input = self.expand_expert.is_some() &&
            (std::env::var_os("INKLING_PREFILL_SHARE_EXPERT_INPUT").is_some() ||
             (self.prefill_width >= 8 && reused == 0 && new_tokens >= LONG_PREFILL_MIN_TOKENS));
        self.gpu_attention_kv = self.attention_q8.is_some()
            && self.kv_min_new_tokens.is_some_and(|minimum| new_tokens >= minimum);
    }

    pub(crate) fn use_qk_for_prefill(&self, new_tokens: usize) -> bool {
        self.qk.is_some() && new_tokens >= self.qk_min_new_tokens
    }

    fn upload_attention_history(&self, history: &mut QkHistory, keys: &[Vec<f32>],
        stride: usize, capacity: usize) -> Result<*mut c_void> {
        let bytes = capacity.checked_mul(stride).and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or("QK history size overflow")?;
        if keys.len() > capacity || history.uploaded > keys.len() { return Err("invalid QK history".into()); }
        let device = self.scratch_buffer(&mut history.buffer, bytes)?;
        let new = &keys[history.uploaded..];
        if new.iter().any(|r| r.len() != stride) { return Err("invalid QK row".into()); }
        if !new.is_empty() {
            let packed;
            let rows = if new.len() == 1 { new[0].as_slice() } else {
                packed = new.concat();
                packed.as_slice()
            };
            unsafe {
                let dst = device.raw.cast::<f32>().add(history.uploaded * stride);
                status("upload attention history", self.copy_counted(dst.cast(), rows.as_ptr().cast(), size_of_val(rows), 1))?;
            }
            history.uploaded = keys.len();
        }
        Ok(device.raw)
    }

    pub(crate) fn uses_batch_values(&self, new_tokens: usize, reused: usize, batch_qk: bool) -> bool {
        self.value_batch.is_some() && (self.force_batch_values ||
            (self.prefill_width >= 8 && batch_qk && reused == 0 && new_tokens >= LONG_PREFILL_MIN_TOKENS))
    }

    pub(crate) fn default_value_o_handoff(&self, validated_long: bool) -> bool {
        validated_long && self.device_routing() && self.tile4_active.get() && self.q_gate_tile4.is_some()
    }

    pub(crate) fn uses_value_o_handoff(&self, default_enabled: bool) -> bool {
        (self.force_value_o_handoff || default_enabled) &&
        self.prefill_width>=32 && self.gate_q8.is_some() && self.gpu_attention_output &&
            self.attention_q8.is_some() && self.all_weights_resident() && self.o_tile4.is_none()
    }

    pub(crate) fn uses_resident_value(&self, validated_long: bool) -> bool {
        self.prepare_value.is_some() && self.all_weights_resident() && self.prefill_width >= 32
            && (validated_long || self.force_resident_value)
    }

    pub(crate) fn prepare_values(&self, raw: &DeviceProjection, history: &mut QkHistory,
        weights: &[f32], dynamic: &[f32], params_device: Option<&DeviceProjection>, first: usize, count: usize, capacity: usize) -> Result<()> {
        let kernel = self.prepare_value.as_ref().ok_or("missing V preparation kernel")?;
        let width = raw.rows;
        if width == 0 || width % 128 != 0 || weights.len() != width * 4 ||
            history.uploaded != first || first + count > capacity ||
            (!dynamic.is_empty() && dynamic.len() != count * (width / 128) * 4) {
            return Err("invalid resident V dimensions".into());
        }
        let mut src = raw.buffer.as_ref().ok_or("missing raw V")?.raw;
        let mut dst = self.scratch_buffer(&mut history.buffer, capacity * width * 4)?.raw;
        let mut conv = self.resident_view(weights)?.raw;
        self.with_expert_scratch(|scratch| {
            let mut params = if let Some(dest)=params_device {Self::conv_param_channel(dest,count,width,1)?} else if dynamic.is_empty() {ptr::null_mut()} else {
                self.upload_scratch(&mut scratch.activation, dynamic)?
            };
            let mut position = i32::try_from(first)?;
            let mut stride = i32::try_from(width)?;
            let mut args = [ptr::from_mut(&mut src).cast(),ptr::from_mut(&mut conv).cast(),
                ptr::from_mut(&mut params).cast(),ptr::from_mut(&mut dst).cast(),
                ptr::from_mut(&mut position).cast(),ptr::from_mut(&mut stride).cast()];
            unsafe {status("prepare resident V",(kernel.launch)(kernel.kernel,(width/128) as u32,
                count as u32,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))}
        })?;
        history.uploaded = first + count;
        Ok(())
    }

    pub(crate) fn uses_ffn_mix(&self, validated_long: bool) -> bool {
        self.mix_kernels.is_some() && self.ffn_normalize.is_some() &&
            (self.force_ffn_mix || (validated_long && self.device_routing() && self.all_weights_resident()))
    }

    pub(crate) fn has_planar_loop(&self) -> bool { self.planar_control.is_some() }

    pub(crate) fn save_loop_rows(&self, source:&DeviceProjection, slot:usize, count:usize, dst:&mut DeviceProjection) -> Result<()> {
        let bytes=count*2304*4;
        let buf=source.buffer.as_ref().ok_or("missing loop rows")?;
        if (slot+1)*bytes>buf.bytes {return Err("invalid loop snapshot range".into());}
        let src=buf.raw.cast::<u8>().wrapping_add(slot*bytes);
        let out=self.scratch_buffer(&mut dst.buffer,bytes)?.raw;
        unsafe { status("save resident loop rows",self.copy_counted(out,src.cast(),bytes,3)) }
    }

    pub(crate) fn has_resident_embedding(&self) -> bool { self.embedding.is_some() }

    pub(crate) fn upload_embedding_ids(&self, ids: &[usize], vocab: usize) -> Result<DeviceProjection> {
        let mut packed=Vec::with_capacity(ids.len());
        for &id in ids {
            if id >= vocab {return Err("embedding token outside vocabulary".into());}
            packed.push(u32::try_from(id)?);
        }
        let mut storage=DeviceProjection::default();
        self.upload_scratch(&mut storage.buffer,&packed)?;
        storage.rows=packed.len();
        Ok(storage)
    }

    pub(crate) fn embed_tokens(&self, ids:&DeviceProjection, start:usize, count:usize, weights:&[u8],
        scale:&[f32], output:&mut DeviceProjection) -> Result<()> {
        let override_ids = self.verify_graph.as_ref().and_then(|vg| vg.ids_override());
        if override_ids.is_none() && (!(1..=self.prefill_width).contains(&count) || start.checked_add(count).is_none_or(|end|end>ids.rows)) {
            return Err("invalid prefill embedding batch".into());
        }
        if scale.len()!=2304 {return Err("invalid prefill embedding batch".into());}
        let kernel=self.embedding.as_ref().ok_or("missing embedding kernel")?;
        let mut bank=self.resident_view(weights)?.raw;
        let mut scales=self.resident_view(scale)?.raw;
        let mut tokens=if let Some((raw, len)) = override_ids {
            if start + count > len { return Err("invalid verify graph embedding batch".into()); }
            raw.cast::<u32>().wrapping_add(start).cast()
        } else {
            ids.buffer.as_ref().ok_or("missing token IDs")?.raw.cast::<u32>().wrapping_add(start).cast()
        };
        let mut out=self.scratch_buffer(&mut output.buffer,count*2304*4)?.raw;
        let mut args=[&mut bank,&mut tokens,&mut scales,&mut out].map(|p|ptr::from_mut(p).cast());
        unsafe {status("prefill embedding",(kernel.launch)(kernel.kernel,count as u32,1,1,256,1,1,0,
            step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))}
    }

    pub(crate) fn verify_graph_enabled(&self, width: usize, len: usize) -> bool {
        self.verify_graph.is_some()
            && matches!(width, 7 | 8)
            && len >= 3
            && self.batch_profile.is_none()
            && std::env::var_os("INKLING_PREFILL_STAGE_TIMING").is_none()
            && std::env::var_os("INKLING_VERIFY_CONTROL_PROJECTION").is_none()
            && std::env::var_os("INKLING_D3A_LOGITS_DUMP").is_none()
    }

    pub(crate) fn verify_graph_ids_override_active(&self) -> bool {
        self.verify_graph.as_ref().is_some_and(|vg| vg.ids_override().is_some())
    }

    pub(crate) fn verify_graph_ensure_workspace(&self, committed: &[&BatchHistory], width: usize, context: usize) -> Result<()> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.ensure_workspace(self, committed, width, context)
    }

    pub(crate) fn verify_graph_tap(&self, points: &[FeaturePoint], position: usize, width: usize, cols: usize) -> Result<TargetFeatureTap> {
        let storage = self.verify_graph.as_ref().ok_or("missing verify graph")?.tap_storage(self, points, width, cols)?;
        TargetFeatureTap::with_storage(self, storage, points, position, width, cols)
    }

    pub(crate) fn verify_graph_prepare_round(
        &self,
        committed: &[&BatchHistory],
        len: usize,
        ids: &[usize],
        context: usize,
        tap_points: &[FeaturePoint],
    ) -> Result<(VerifyGraphKey, bool)> {
        let vg = self.verify_graph.as_ref().ok_or("missing verify graph")?;
        let committed_ptrs = committed.iter().map(|h| h.committed_ptrs()).collect::<Result<Vec<_>>>()?;
        vg.sync_seed_entries(self, committed, &committed_ptrs)?;
        vg.upload_round_params(self, len, ids)?;
        let key = VerifyGraphKey {
            width: ids.len(),
            context,
            tap_points: tap_points.to_vec(),
            committed_ptrs,
        };
        let can_replay = vg.can_replay(&key);
        Ok((key, can_replay))
    }

    pub(crate) fn verify_graph_replay(&self, width: usize, vocab: usize) -> Result<Vec<u32>> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.replay_and_read(self, width, vocab)
    }

    pub(crate) fn verify_graph_is_primed(&self, key: &VerifyGraphKey) -> bool {
        self.verify_graph.as_ref().is_some_and(|vg| vg.is_primed(key))
    }

    pub(crate) fn verify_graph_mark_primed(&self, key: VerifyGraphKey) {
        if let Some(vg) = &self.verify_graph { vg.mark_primed(key); }
    }

    pub(crate) fn verify_graph_take_candidates(&self) -> Result<Vec<BatchHistory>> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.take_candidates()
    }

    pub(crate) fn verify_graph_return_candidates(&self, candidates: Vec<BatchHistory>) {
        if let Some(vg) = &self.verify_graph { vg.return_candidates(candidates); }
    }

    pub(crate) fn verify_graph_take_scratch(&self) -> Result<VerifyScratch> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.take_scratch()
    }

    pub(crate) fn verify_graph_return_scratch(&self, scratch: VerifyScratch) {
        if let Some(vg) = &self.verify_graph { vg.return_scratch(scratch); }
    }

    pub(crate) fn verify_graph_stage_seeds(&self, visits: usize) -> Result<()> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.launch_stage_seeds(self, visits)
    }

    pub(crate) fn verify_graph_begin_ids(&self, width: usize) -> Result<()> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.begin_ids_override(width)
    }

    pub(crate) fn verify_graph_end_ids(&self) {
        if let Some(vg) = &self.verify_graph { vg.end_ids_override(); }
    }

    pub(crate) fn verify_graph_begin_capture(&self, key: &VerifyGraphKey) -> Result<u64> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.begin_capture(self, key)
    }

    pub(crate) fn verify_graph_finish_capture(
        &self,
        key: VerifyGraphKey,
        allocs_before: u64,
        vocab: usize,
        recorded: Result<()>,
    ) -> Result<Vec<u32>> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.finish_capture(self, key, allocs_before, vocab, recorded)
    }

    pub(crate) fn verify_graph_copy_accepted(&self, committed: &[&BatchHistory], len: usize, accepted: usize) -> Result<()> {
        self.verify_graph.as_ref().ok_or("missing verify graph")?.copy_accepted_from_workspace(self, committed, len, accepted)
    }

    pub(crate) fn has_prefill_vocab(&self) -> bool {self.prefill_vocab.is_some()}

    pub(crate) fn start_batch_profile(&self, visits: usize) -> Result<Option<Rc<hip_events::BatchProfile>>> {
        if let Some(profile) = &self.batch_profile {
            profile.start(&self._hip, visits * 32 + 4)?;
        }
        Ok(self.batch_profile.clone())
    }

    pub(crate) fn final_logits(&self, stream:&DeviceProjection, snapshots:&DeviceProjection, count:usize,
        query:&[f32], scale:&[f32], weights:&[u8], rows:usize, mode:Option<LogitsMode>,
        before_read: impl FnOnce() -> Result<()>) -> Result<TokenOutputs> {
        if !(1..=self.prefill_width).contains(&count) || scale.len()!=2304 || weights.len()!=rows*72*34 || rows==0 {
            return Err("invalid resident vocabulary dimensions".into());
        }
        let mut mixed=self.final_mixed.borrow_mut();
        let all_rows = matches!(mode, Some(LogitsMode::AllLogits | LogitsMode::AllArgmax));
        if all_rows && count > 16 { return Err("small-batch vocabulary supports at most 16 rows".into()); }
        let tokens = if all_rows {count} else {1};
        self.mix_resident_ffn(stream,snapshots,4,count,query,&mut mixed,None,false)?;
        let mut last=mixed.normalized.as_ref().ok_or("missing vocabulary input")?.raw
            .cast::<f32>().wrapping_add((count-tokens)*2304).cast();
        let mut norm=self.resident_view(scale)?.raw;
        let mut w=self.resident_view(weights)?.raw;
        let pack=&self.control_projection.as_ref().ok_or("missing normalization and packing kernel")?[0];
        let project=self.prefill_vocab.as_ref().ok_or("missing prefill vocabulary kernel")?;
        self.with_expert_scratch(|s| {
            let mut x=self.scratch_buffer(&mut s.activation,tokens*72*34)?.raw;
            let mut scales=[norm;2];
            let [k,v]=&mut scales;
            let mut args=[&mut last,&mut x,&mut norm,k,v].map(|p|ptr::from_mut(p).cast());
            unsafe {status("pack vocabulary input",(pack.launch)(pack.kernel,tokens as u32,1,1,256,1,1,0,
                step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            let groups=rows.div_ceil(32);
            let scores=self.scratch_buffer(&mut s.output,tokens*rows*4)?.raw;
            let mut blocks=72i32;
            let mut n=i32::try_from(rows)?;
            let argmax = matches!(mode, Some(LogitsMode::AllArgmax | LogitsMode::LastArgmax));
            let tiles = i32::try_from(rows.div_ceil(256))?;
            let batch = self.batch_vocab.as_ref().filter(|_| tokens > 1);
            let partitions = if argmax {
                let entries = tokens * tiles as usize;
                self.scratch_buffer(&mut s.vocab_groups, if batch.is_some() { entries } else { entries.max(groups) } * 8)?.raw
            } else { ptr::null_mut() };
            let reduce = move |stream| -> Result<()> {
                if !argmax { return Ok(()); }
                let (mut scores, mut n, mut partitions, mut tiles, mut x) = (scores, n, partitions, tiles, x);
                let [partition, select] = self.batch_argmax.as_ref().ok_or("missing small-batch argmax")?;
                let mut args = [ptr::from_mut(&mut scores).cast(),ptr::from_mut(&mut n).cast(),ptr::from_mut(&mut partitions).cast()];
                unsafe {status("reduce vocabulary tiles",(partition.launch)(partition.kernel,tiles as u32,
                    tokens as u32,1,256,1,1,0,stream,args.as_mut_ptr(),ptr::null_mut()))?;}
                let mut args = [ptr::from_mut(&mut partitions).cast(),ptr::from_mut(&mut tiles).cast(),ptr::from_mut(&mut x).cast()];
                unsafe {status("select vocabulary IDs",(select.launch)(select.kernel,tokens as u32,
                    1,1,256,1,1,0,stream,args.as_mut_ptr(),ptr::null_mut()))?;}
                Ok(())
            };
            if let Some(batch) = batch {
                let key = step_graph::VocabBindings { weights: w, packed: x, scores, groups: partitions,
                    rows: n, blocks, tokens: tokens as i32 };
                let dispatch = |stream| -> Result<()> {
                    let (mut w, mut x, mut scores, mut blocks, mut n, mut m) = (w, x, scores, blocks, n, key.tokens);
                    if let Some(tiled) = self.verify_q8_tiled.as_ref().filter(|_| matches!(tokens, 7 | 8) && blocks % 4 == 0) {
                        let k = &tiled[if tokens == 8 { 6 } else { 7 }];
                        let mut args = [ptr::from_mut(&mut w).cast(), ptr::from_mut(&mut x).cast(),
                            ptr::from_mut(&mut scores).cast(), ptr::from_mut(&mut blocks).cast(), ptr::from_mut(&mut n).cast()];
                        unsafe { status("tiled small-batch vocabulary rows", (k.launch)(k.kernel, (n as u32).div_ceil(16),
                            1, 1, 256, 1, 1, 0, stream, args.as_mut_ptr(), ptr::null_mut()))?; }
                    } else {
                        let mut args=[ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut x).cast(),ptr::from_mut(&mut scores).cast(),
                            ptr::from_mut(&mut blocks).cast(),ptr::from_mut(&mut n).cast(),ptr::from_mut(&mut m).cast()];
                        unsafe {status("small-batch vocabulary rows",(batch.launch)(batch.kernel,(n as u32).div_ceil(4),
                            1,1,128,1,1,0,stream,args.as_mut_ptr(),ptr::null_mut()))?;}
                    }
                    reduce(stream)
                };
                let capturing_verify = self.verify_graph.as_ref().is_some_and(|vg| vg.d_base().is_some());
                if !capturing_verify && let Some(graph) = self.vocab_graph.as_ref().filter(|_| matches!(tokens, 7 | 8)) {
                    graph.run(key, dispatch)?;
                } else { dispatch(step_graph::stream())?; }
            } else {
                let mut group_out=self.scratch_buffer(&mut s.vocab_groups,groups*8)?.raw;
                for token in 0..tokens {
                    let mut input=x.cast::<u8>().wrapping_add(token*72*34).cast::<c_void>();
                    let mut output=scores.cast::<f32>().wrapping_add(token*rows).cast::<c_void>();
                    let mut args=[ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut input).cast(),ptr::from_mut(&mut blocks).cast(),
                        ptr::from_mut(&mut n).cast(),ptr::from_mut(&mut group_out).cast(),ptr::from_mut(&mut output).cast()];
                    unsafe {status("prefill vocabulary rows",(project.launch)(project.kernel,groups as u32,1,1,256,1,1,0,
                        step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                }
                reduce(step_graph::stream())?;
            }
            before_read()?;
            if argmax {
                if let Some(vg) = self.verify_graph.as_ref().filter(|vg| vg.d_base().is_some()) {
                    vg.set_output_ptr(x);
                    return Ok(TokenOutputs::Ids(Vec::new()));
                }
                let mut ids = vec![0u32; tokens];
                self.read_output(x,&mut ids)?;
                if ids.iter().any(|&id| id as usize >= rows) {return Err("invalid small-batch argmax".into());}
                return Ok(TokenOutputs::Ids(ids));
            }
            let mut result=vec![0f32;rows*tokens];
            self.finish_projection(scores,&mut result)?;
            Ok(TokenOutputs::Logits(result))
        })
    }

    pub(crate) fn read_final_row(&self, source: &DeviceProjection, row: usize) -> Result<Vec<f32>> {
        let buf = source.buffer.as_ref().ok_or("missing final prefill state")?;
        let end = (row + 1) * 2304 * size_of::<f32>();
        if end > buf.bytes { return Err("invalid final prefill row".into()); }
        let mut out = vec![0.; 2304];
        self.finish_projection(buf.raw.cast::<f32>().wrapping_add(row * 2304).cast(), &mut out)?;
        Ok(out)
    }

    pub(crate) fn normalize_snapshot(&self, source:&DeviceProjection, snapshots:&mut DeviceProjection,
        depth:usize, count:usize) -> Result<()> {
        if !(1..=4).contains(&depth) || !(1..=self.prefill_width).contains(&count) { return Err("invalid resident snapshot".into()); }
        let kernel=self.control_norm.as_ref().ok_or("missing snapshot normalization kernel")?;
        let mut src=source.buffer.as_ref().ok_or("missing resident layer output")?.raw;
        let base=self.scratch_buffer(&mut snapshots.buffer,4*self.prefill_width*2304*4)?.raw;
        let mut dst=base.cast::<f32>().wrapping_add((depth-1)*count*2304).cast();
        let mut args=[&mut src,&mut dst].map(|p|ptr::from_mut(p).cast());
        unsafe { status("normalize resident snapshot",(kernel.launch)(kernel.kernel,count as u32,1,1,
            256,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut())) }
    }

    pub(crate) fn store_mix_snapshot(&self, snapshots:&mut DeviceProjection, depth:usize,count:usize,rows:&[f32]) -> Result<()> {
        if !(1..=4).contains(&depth) || count>self.prefill_width || rows.len()!=count*2304 {return Err("invalid FFN snapshot".into());}
        let base=self.scratch_buffer(&mut snapshots.buffer,4*self.prefill_width*2304*4)?.raw;
        let dst=base.cast::<f32>().wrapping_add((depth-1)*rows.len());
        unsafe {status("upload FFN snapshot",self.copy_counted(dst.cast(),rows.as_ptr().cast(),size_of_val(rows),1))}
    }

    pub(crate) fn mix_messages(&self,stream:&DeviceProjection,snapshot:&DeviceProjection,
        count:usize,queries:&[f32],outputs:&mut [ResidentFfn])->Result<()> {
        let columns=2304;
        if queries.len()!=outputs.len()*columns {return Err("invalid loop message query dimensions".into());}
        if let Some(kernel)=self.small_residual_kernel(count,1,columns).filter(|_|(1..=4).contains(&outputs.len())) {
            let mut dest=[ptr::null_mut();4];
            for (p,out) in dest.iter_mut().zip(outputs.iter_mut()){
                *p=self.scratch_buffer(&mut out.normalized,count*columns*4)?.raw;
            }
            return self.launch_batch_residual(kernel,stream,snapshot,queries,dest,count,columns,1,outputs.len(),columns,None);
        }
        let Some(kernel)=&self.message_scores else {
            for (q,out) in queries.chunks_exact(columns).zip(outputs) {
                self.mix_resident_ffn(stream,snapshot,1,count,q,out,None,false)?;
            }
            return Ok(());
        };
        let mut x=stream.buffer.as_ref().ok_or("missing message state")?.raw;
        let mut history=snapshot.buffer.as_ref().ok_or("missing message snapshot")?.raw;
        let mut queries=self.resident_view(queries)?.raw;
        let mix=&self.mix_kernels.as_ref().ok_or("missing message mix")?[1];
        let n=outputs.len();
        self.with_expert_scratch(|s| {
            let mut cur=self.scratch_buffer(&mut s.activation,count*columns*4)?.raw;
            let mut scores=self.scratch_buffer(&mut s.route_scores,n*count*2*4)?.raw;
            let (mut depth,mut cols,mut nq,mut divisor)=(1i32,columns as i32,n as i32,48f32);
            let mut args=[ptr::from_mut(&mut x).cast(),ptr::from_mut(&mut history).cast(),
                ptr::from_mut(&mut queries).cast(),ptr::from_mut(&mut cur).cast(),ptr::from_mut(&mut scores).cast(),
                ptr::from_mut(&mut depth).cast(),ptr::from_mut(&mut cols).cast(),ptr::from_mut(&mut nq).cast(),ptr::from_mut(&mut divisor).cast()];
            let kernel=self.parallel_score_kernel.as_ref().unwrap_or(kernel);
            unsafe {status("message residual scores",(kernel.launch)(kernel.kernel,2,count as u32,1,256,1,1,(columns*n*4) as u32,
                step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            for (i,target) in outputs.iter_mut().enumerate() {
                let mut row=scores.cast::<f32>().wrapping_add(i*count*2).cast::<c_void>();
                let mut out=self.scratch_buffer(&mut target.normalized,count*columns*4)?.raw;
                let mut args=[ptr::from_mut(&mut cur).cast(),ptr::from_mut(&mut history).cast(),
                    ptr::from_mut(&mut row).cast(),ptr::from_mut(&mut out).cast(),ptr::from_mut(&mut depth).cast()];
                unsafe {status("message residual mix",(mix.launch)(mix.kernel,count as u32,1,1,256,1,1,8,
                    step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            }
            Ok(())
        })
    }

    fn small_residual_kernel(&self,count:usize,depth:usize,width:usize)->Option<(&KernelModule, usize)>{
        if !matches!(count,7|8) || !(1..=4).contains(&depth) || self.batch_residual_mix.is_none() {
            return None;
        }
        if let Some(fast) = self.verify_stage_fast.as_ref().filter(|_| width % 4 == 0 && (depth+1)*(width+5)*4 <= 48*1024) {
            return Some((&fast[7], (depth+1)*(width+5)*4));
        }
        self.batch_residual_mix.as_ref()
            .filter(|_| (depth+1)*(width+1)*4 <= 48*1024)
            .map(|k| (k, (depth+1)*(width+1)*4))
    }

    fn launch_batch_residual(&self,k:(&KernelModule, usize),stream:&DeviceProjection,history:&DeviceProjection,
        queries:&[f32],outputs:[*mut c_void;4],tokens:usize,width:usize,depth:usize,nq:usize,stride:usize,
        norm:Option<(*mut c_void,*mut c_void)>)->Result<()> {
        let (k, shared_bytes) = k;
        let x=stream.buffer.as_ref().ok_or("missing residual stream")?.raw;
        let h=history.buffer.as_ref().ok_or("missing residual snapshots")?.raw;
        let q=self.resident_view(queries)?.raw;
        let (scale,half)=norm.unwrap_or((ptr::null_mut(),ptr::null_mut()));
        let shared=shared_bytes as u32;
        let divisor=(width as f32).sqrt();
        let (width,depth,stride)=(width as i32,depth as i32,stride as i32);
        let args=[&x,&h,&q,&outputs[0],&outputs[1],&outputs[2],&outputs[3],&scale,&half].map(|p|ptr::from_ref(p).cast_mut().cast());
        let mut parameters=[ptr::null_mut();13];
        parameters[..9].copy_from_slice(&args);
        parameters[9..12].copy_from_slice(&[&width,&depth,&stride].map(|p|ptr::from_ref(p).cast_mut().cast()));
        parameters[12]=ptr::from_ref(&divisor).cast_mut().cast();
        unsafe {status("batched residual mixture",(k.launch)(k.kernel,tokens as u32,nq as u32,1,256,1,1,shared,
            step_graph::stream(),parameters.as_mut_ptr(),ptr::null_mut()))}
    }

    pub(crate) fn mix_resident_ffn(&self, stream:&DeviceProjection, snapshots:&DeviceProjection, depth:usize,
        count:usize, query:&[f32], target:&mut ResidentFfn, norm_scale:Option<&[f32]>, read:bool) -> Result<Vec<Vec<f32>>> {
        if !(1..=4).contains(&depth) || count>self.prefill_width || query.len()!=2304 {return Err("invalid FFN mix".into());}
        let [score,mix]=self.mix_kernels.as_ref().ok_or("missing FFN mix kernels")?;
        let mut x=stream.buffer.as_ref().ok_or("missing stream")?.raw;
        let mut blocks=snapshots.buffer.as_ref().ok_or("missing FFN snapshots")?.raw;
        let mut q=self.resident_view(query)?.raw;
        let elements=count*2304;
        let mut output=self.scratch_buffer(&mut target.normalized,elements*4)?.raw;
        if let Some(kernel)=self.small_residual_kernel(count,depth,query.len()).filter(|_|!read && (norm_scale.is_none() || self.parallel_ffn_norm.is_some())) {
            let norm=if let Some(scale)=norm_scale{
                if scale.len()!=query.len(){return Err("invalid FFN norm scale".into());}
                Some((self.resident_view(scale)?.raw,self.scratch_buffer(&mut target.half,elements*2)?.raw))
            }else{None};
            self.launch_batch_residual(kernel,stream,snapshots,query,[output;4],count,query.len(),depth,1,0,norm)?;
            if norm.is_some(){target.tokens=count;}
            return Ok((0..count).map(|_|Vec::new()).collect());
        }
        let mut depth=depth as i32;
        self.with_expert_scratch(|s| {
            let mut cur=self.scratch_buffer(&mut s.activation,elements*4)?.raw;
            let mut scores=self.scratch_buffer(&mut s.route_scores,count*(depth as usize+1)*4)?.raw;
            let (mut cols, mut nq, mut divisor)=(query.len() as i32,1i32,48f32);
            let shared=if self.parallel_score_kernel.is_some() {cols as u32*4} else {0};
            let score=self.parallel_score_kernel.as_ref().unwrap_or(score);
            let mut args=[ptr::from_mut(&mut x).cast(),ptr::from_mut(&mut blocks).cast(),ptr::from_mut(&mut q).cast(),
                ptr::from_mut(&mut cur).cast(),ptr::from_mut(&mut scores).cast(),ptr::from_mut(&mut depth).cast(),
                ptr::from_mut(&mut cols).cast(),ptr::from_mut(&mut nq).cast(),ptr::from_mut(&mut divisor).cast()];
            unsafe {status("FFN residual scores",(score.launch)(score.kernel,depth as u32+1,count as u32,1,
                256,1,1,shared,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            let mut args=[ptr::from_mut(&mut cur).cast(),ptr::from_mut(&mut blocks).cast(),ptr::from_mut(&mut scores).cast(),
                ptr::from_mut(&mut output).cast(),ptr::from_mut(&mut depth).cast()];
            unsafe {status("FFN residual mix",(mix.launch)(mix.kernel,count as u32,1,1,
                256,1,1,(depth as u32+1)*4,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            if let Some(scale)=norm_scale {
                if scale.len()!=2304 {return Err("invalid FFN norm scale".into());}
                let weights=self.resident_view(scale)?.raw;
                let half=self.scratch_buffer(&mut target.half,elements*2)?.raw;
                self.normalize_ffn_rows(output,half,weights,count,scale.len())?;
                target.tokens=count;
            }
            if read {
                let mut host=vec![0.;elements];
                self.finish_projection(output,&mut host)?;
                Ok(host.chunks_exact(2304).map(<[f32]>::to_vec).collect())
            } else { Ok((0..count).map(|_|Vec::new()).collect()) }
        })
    }

    // Produce the same channel-major input that the loop-control kernel feeds to QKV.
    pub(crate) fn prepare_next_attention(&self, layer_output: &DeviceProjection,
        snapshots: &DeviceProjection, depth: usize, tokens: usize, queries: Option<&[f32]>,
        mixed: &mut ResidentFfn, inputs: &mut QkvControlInputs, loop_visit: bool) -> Result<bool> {
        let bytes = tokens * 2304 * 4;
        let base = self.scratch_buffer(&mut inputs.results, 3 * bytes)?.raw.cast::<u8>();
        let raw = layer_output.buffer.as_ref().ok_or("missing FFN layer output")?.raw;
        if let Some(q) = queries {
            if q.len() != 2304 && q.len() != 3 * 2304 { return Err("invalid Attention residual queries".into()); }
        }
        inputs.state_channels = 0;
        if let (Some(q),Some(kernel))=(queries,self.small_residual_kernel(tokens,depth,2304)){
            let planar=loop_visit && self.planar_control.is_some();
            let count=if planar {q.len()/2304}else{3};
            let mut dest=[ptr::null_mut();4];
            for (i,p) in dest.iter_mut().take(count).enumerate(){
                *p=if planar {self.scratch_buffer(&mut inputs.loop_states[i].normalized,bytes)?.raw}
                    else {base.wrapping_add(i*bytes).cast()};
            }
            self.launch_batch_residual(kernel,layer_output,snapshots,q,dest,tokens,2304,depth,count,
                if q.len()==2304{0}else{2304},None)?;
            if planar{inputs.state_channels=count;}
            inputs.tokens=tokens;
            return Ok(planar);
        }
        if loop_visit && self.planar_control.is_some() {
            inputs.state_channels = queries.map_or(1,|q|q.len()/2304);
            if let Some(q) = queries {
                for (state,query) in inputs.loop_states.iter_mut().zip(q.chunks_exact(2304)) {
                    self.mix_resident_ffn(layer_output,snapshots,depth,tokens,query,state,None,false)?;
                }
            } else {
                let state = self.scratch_buffer(&mut inputs.loop_states[0].normalized,bytes)?.raw;
                unsafe {status("retain shared loop state",self.copy_counted(state,raw,bytes,3))?;}
            }
            inputs.tokens = tokens;
            return Ok(true);
        }
        for channel in 0..3 {
            let source = if let Some(q) = queries {
                if channel == 0 || q.len() != 2304 {
                    let index = if q.len() == 2304 { 0 } else { channel * 2304 };
                    self.mix_resident_ffn(layer_output, snapshots, depth, tokens,
                        &q[index..index + 2304], mixed, None, false)?;
                }
                mixed.normalized.as_ref().ok_or("missing Attention residual mix")?.raw
            } else { raw };
            unsafe {status("stage resident Attention input", self.copy_counted(
                base.add(channel * bytes).cast(), source, bytes, 3))?;}
        }
        inputs.tokens = tokens;
        Ok(false)
    }

    // Loop control consumes interleaved [state, message] rows. States are already
    // in channel-major order on device. Only the CPU-computed messages cross PCIe.
    pub(crate) fn stage_loop_messages(&self, inputs: &mut QkvControlInputs,
        prepared: &[(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)]) -> Result<()> {
        let tokens = inputs.tokens;
        if tokens != prepared.len() || tokens == 0 { return Err("invalid loop message batch".into()); }
        let row_bytes = 2304 * 4;
        let rows = 3 * tokens;
        inputs.staging.clear();
        for channel in 0..3 {
            for (_, messages) in prepared {
                let msg = messages.as_ref().and_then(|v|v.get(channel)).filter(|v|v.len()==2304)
                    .ok_or("missing loop message")?;
                inputs.staging.extend_from_slice(msg);
            }
        }
        let bytes = rows * row_bytes;
        if inputs.state_channels != 0 {
            self.upload_scratch(&mut inputs.device,&inputs.staging)?;
        } else {
        let states = inputs.results.as_ref().ok_or("missing Attention residual mix")?.raw;
        let dst = self.scratch_buffer(&mut inputs.device, 2*rows*row_bytes)?.raw;
        type Copy2D = unsafe extern "C" fn(*mut c_void,usize,*const c_void,usize,usize,usize,i32)->i32;
        unsafe {
            let copy = self._hip.get::<Copy2D>(b"hipMemcpy2D")?;
            status("stage loop residual states", copy(dst,2*row_bytes,states,row_bytes,row_bytes,rows,3))?;
            status("upload loop messages", copy(dst.cast::<u8>().add(row_bytes).cast(),2*row_bytes,
                inputs.staging.as_ptr().cast(),row_bytes,row_bytes,rows,1))?;
        }
        let [h2d,d2h] = self.transfer_bytes.get();
        self.transfer_bytes.set([h2d + bytes as u64,d2h]);
        }
        let (calls,uploaded,norms) = self.control_uploads.get();
        self.control_uploads.set((calls+1,uploaded+bytes,norms));
        Ok(())
    }

    pub(crate) fn can_split_tail_chunk(&self) -> bool { self.batch_layer_conv.is_some() }

    fn conv_ring_rows(&self) -> usize { 2 * self.prefill_width.max(32) }

    fn conv_ring_storage(&self) -> usize {
        self.conv_ring_rows() + if self.batch_layer_conv.is_some() {16} else {0}
    }

    fn contiguous_ring_write(&self, first:usize, count:usize)->bool {
        (1..=self.prefill_width).contains(&count) &&
            first%self.conv_ring_rows()+count<=self.conv_ring_storage()
    }

    fn post_convolution(&self, mut ring: *mut c_void, mut weights: *mut c_void,
        mut residual: *mut c_void, mut output: *mut c_void, first: usize, count: usize, width: usize) -> Result<()> {
        let mut pos = i32::try_from(first)?;
        let mut cols = i32::try_from(width)?;
        let mut capacity = i32::try_from(self.conv_ring_rows())?;
        let mut next = pos % capacity;
        let mut history = pos.min(3);
        let mut raw = ring.cast::<f32>().wrapping_add(next as usize * width).cast::<c_void>();
        let spill=(next as usize+count).saturating_sub(capacity as usize);
        if spill>0 {
            let src=ring.cast::<f32>().wrapping_add(capacity as usize*width);
            unsafe {status("wrap convolution rows",self.copy_counted(ring,src.cast(),spill*width*4,3))?;}
        }
        let batch = self.batch_layer_conv.as_ref().filter(|_| (2..=16).contains(&count));
        if let Some(ctrl_fast) = self.verify_ctrl_fast.as_ref().filter(|_| batch.is_some() && matches!(count, 7 | 8) && width == 2304) {
            let k = &ctrl_fast[if count == 7 { 5 } else { 6 }];
            let mut fargs = [
                ptr::from_mut(&mut raw).cast(),
                ptr::from_mut(&mut ring).cast(),
                ptr::from_mut(&mut weights).cast(),
                ptr::from_mut(&mut residual).cast(),
                ptr::from_mut(&mut output).cast(),
                ptr::from_mut(&mut history).cast(),
                ptr::from_mut(&mut next).cast(),
                ptr::from_mut(&mut capacity).cast(),
            ];
            unsafe {
                status("verify fast layer conv", (k.launch)(k.kernel,
                    72, 1, 1, 32, 1, 1, 0, step_graph::stream(), fargs.as_mut_ptr(), ptr::null_mut()))?;
            }
            self.batch_layer_conv_calls.set(self.batch_layer_conv_calls.get() + 1);
            return Ok(());
        }
        let mut args;
        let (kernel, params) = if let Some(kernel) = batch {
            args = [ptr::from_mut(&mut raw).cast(),ptr::from_mut(&mut ring).cast(),
                ptr::from_mut(&mut weights).cast(),ptr::from_mut(&mut residual).cast(),ptr::from_mut(&mut output).cast(),
                ptr::from_mut(&mut cols).cast(),ptr::from_mut(&mut history).cast(),
                ptr::from_mut(&mut next).cast(),ptr::from_mut(&mut capacity).cast()];
            (kernel,args.as_mut_ptr())
        } else {
            args = [ptr::from_mut(&mut ring).cast(),ptr::from_mut(&mut weights).cast(),ptr::from_mut(&mut residual).cast(),
                ptr::from_mut(&mut output).cast(),ptr::from_mut(&mut pos).cast(),ptr::from_mut(&mut cols).cast(),
                ptr::null_mut(),ptr::null_mut(),ptr::null_mut()];
            (self.post_o.as_ref().ok_or("missing convolution")?,args.as_mut_ptr())
        };
        unsafe { status("O/FFN convolution and residual",(kernel.launch)(kernel.kernel,
            (cols as u32).div_ceil(128),count as u32,1,128,1,1,0,step_graph::stream(),params,ptr::null_mut()))?; }
        if batch.is_some() {self.batch_layer_conv_calls.set(self.batch_layer_conv_calls.get()+1);}
        Ok(())
    }

    fn ffn_ring_slot(&self, ring:&mut DeviceProjection,first:usize,count:usize)->Result<*mut c_void> {
        if !self.contiguous_ring_write(first,count){return Err("invalid FFN ring batch".into());}
        ring.rows=2304;
        let storage=if ring.staging_ring {first+count} else {self.conv_ring_storage()};
        let base=self.scratch_buffer(&mut ring.buffer,storage*2304*4)?.raw;
        Ok(base.cast::<f32>().wrapping_add((first%self.conv_ring_rows())*2304).cast())
    }

    pub(crate) fn finish_resident_ffn(&self,stream:&DeviceProjection,ring:&mut DeviceProjection,weights:&[f32],
        next:&mut DeviceProjection,first:usize,count:usize,host_ffn:Option<&[f32]>,read:bool)->Result<Vec<f32>> {
        if weights.len()!=4*2304 {return Err("invalid FFN convolution".into());}
        let dst=self.ffn_ring_slot(ring,first,count)?;
        if let Some(rows)=host_ffn {
            if rows.len()!=count*2304 {return Err("invalid host FFN rows".into());}
            unsafe {status("upload FFN output",self.copy_counted(dst,rows.as_ptr().cast(),size_of_val(rows),1))?;}
        }
        let base=ring.buffer.as_ref().unwrap().raw;
        let w=self.resident_view(weights)?.raw;
        let x=stream.buffer.as_ref().ok_or("missing retained stream")?.raw;
        let out=self.scratch_buffer(&mut next.buffer,count*2304*4)?.raw;
        self.post_convolution(base,w,x,out,first,count,2304)?;
        if !read { return Ok(Vec::new()); }
        let mut host=vec![0.;count*2304];
        self.finish_projection(out,&mut host)?;
        Ok(host)
    }

    pub(crate) fn uses_post_o(&self, validated_long: bool) -> bool {
        self.post_o.is_some() && (validated_long || self.force_post_o)
    }

    pub(crate) fn upload_post_o_residual(&self, scratch: &mut DeviceProjection, rows: &[f32]) -> Result<()> {
        self.upload_scratch(&mut scratch.buffer, rows)?;
        Ok(())
    }

    pub(crate) fn restore_o_tail(&self, ring: &DeviceProjection, count: usize,
        tail: &mut std::collections::VecDeque<Vec<f32>>) -> Result<usize> {
        let keep = count.min(3);
        let start = (count - keep) % self.conv_ring_rows();
        let first = keep.min(self.conv_ring_rows() - start);
        let width = ring.rows;
        let base = ring.buffer.as_ref().ok_or("missing O history")?.raw.cast::<f32>();
        let mut host = vec![0.; keep * width];
        let (a,b) = host.split_at_mut(first * width);
        self.finish_projection(base.wrapping_add(start * width).cast(), a)?;
        if !b.is_empty() { self.finish_projection(base.cast(), b)?; }
        *tail = host.chunks_exact(width).rev().map(<[f32]>::to_vec).collect();
        Ok(host.len()*4)
    }

    pub(crate) fn batch_values(&self, history: &mut QkHistory, values: &[Vec<f32>],
        probs: &[f32], heads: usize, count: usize, window: usize, capacity: usize,
        transfers: &mut ValueTransfers, device_probs: bool, fused_bias: Option<(&ScoreBias,&ResidentKeys)>, projection: Option<(&DeviceProjection, &[u8], usize)>,
        post: Option<(&mut DeviceProjection, &[f32], Option<&DeviceProjection>)>, retained_stream:Option<&mut DeviceProjection>,
        committed:Option<&BatchHistory>, profile:Option<&hip_events::BatchProfile>) -> Result<Vec<f32>> {
        let module = self.value_batch.as_ref().ok_or("missing value kernel")?;
        if !(1..=MAX_PREFILL_BATCH).contains(&count) || heads == 0 || count > values.len() || window == 0 {
            return Err("invalid value batch".into());
        }
        let first = values.len() - count + 1;
        let positions: usize = (first..=values.len()).map(|n| n.min(window)).sum();
        if !device_probs && probs.len() != positions * heads { return Err("invalid probability batch".into()); }
        let stride = heads.div_ceil(3) * 128;
        let old = history.uploaded;
        let mut v = self.upload_attention_history(history, values, stride, capacity)?;
        let row_bytes = stride * size_of::<f32>();
        let prefix_bytes = (first - 1).saturating_sub(old) * row_bytes;
        let bytes = (history.uploaded - old) * row_bytes;
        transfers.prefix_bytes += prefix_bytes;
        transfers.new_bytes += bytes - prefix_bytes;
        transfers.max_bytes = transfers.max_bytes.max(bytes);
        transfers.calls += usize::from(bytes > 0);
        let mut first = i32::try_from(first)?;
        let mut window = i32::try_from(window)?;
        let mut stride = i32::try_from(stride)?;
        let mut heads = i32::try_from(heads)?;
        let width=heads as usize*128;
        let mut result=vec![0.; count*projection.map_or(width,|(_,_,rows)|rows)];
        let keep_stream=retained_stream.is_some();
        self.with_expert_scratch(|scratch| {
            let mut out = self.scratch_buffer(&mut scratch.output, count*width*4)?.raw;
            if let Some((bias,keys)) = fused_bias {
                if bias.param_count != count * heads as usize * 17 { return Err("invalid fused bias shape".into()); }

                let mut table = bias.table.as_ref().ok_or("missing bias table")?.raw;
                let mut params = bias.params.as_ref().ok_or("missing bias inputs")?.raw;
                let mut extent = i32::try_from(bias.extent)?;
                let mut channels = 128i32;
                let mut group_size = 3i32;
                let mut scale = 1. / (channels as f32).sqrt();
                let visible=committed.map_or(values.len(),|h|h.values.uploaded+count);
                let shared = u32::try_from((visible.min(window as usize) + 1) * 4)?;
                if let Some(kernel) = self.segmented_value_kernel(count) {
                    let mut raw = self.raw_scores.borrow().as_ref().ok_or("missing segmented attention scores")?.raw;
                    let mut prefix_end = first - 1;
                    let mut suffix = v.cast::<f32>().wrapping_add(prefix_end as usize * stride as usize).cast::<c_void>();
                    let mut attention_first=first;
                    if let Some(h)=committed {
                        prefix_end=i32::try_from(h.values.uploaded)?;
                        attention_first=prefix_end+1;
                        v=h.values.buffer.as_ref().ok_or("missing committed values")?.raw;
                    }
                    let mut committed = ptr::null_mut::<c_void>();
                    let mut capacity = 1i32;
                    let mut relative_width = i32::try_from(bias.param_count / (count * heads as usize) - 1)?;
                    let pitch = ptr::from_mut(&mut stride).cast();
                    let mut args = [ptr::from_mut(&mut raw).cast(), ptr::from_mut(&mut table).cast(),
                        ptr::from_mut(&mut params).cast(), ptr::from_mut(&mut v).cast(),
                        ptr::from_mut(&mut committed).cast(), ptr::from_mut(&mut suffix).cast(),
                        ptr::from_mut(&mut out).cast(), ptr::from_mut(&mut extent).cast(),
                        ptr::from_mut(&mut attention_first).cast(), ptr::from_mut(&mut window).cast(),
                        ptr::from_mut(&mut prefix_end).cast(), ptr::from_mut(&mut capacity).cast(),
                        pitch, pitch, pitch, ptr::from_mut(&mut channels).cast(),
                        ptr::from_mut(&mut group_size).cast(), ptr::from_mut(&mut scale).cast(),
                        ptr::from_mut(&mut relative_width).cast()];
                    if let Some((vg, (mut d_base, ctx))) = self.verify_graph.as_ref().and_then(|vg| vg.d_base().map(|p| (vg, p))) {
                        let graph_shared = u32::try_from((ctx.min(window as usize) + 1) * 4)?;
                        let mut p_out = raw;
                        if let Some([_, _, val_m7, val_m8, probs_k]) = self.verify_attn_fast.as_ref().filter(|_| {
                            matches!(count, 7 | 8) && heads == 24 && group_size == 3 && channels == 128 && stride == 1024 && relative_width == 16
                        }) {
                            let mut fp_args = [
                                ptr::from_mut(&mut raw).cast(),
                                ptr::from_mut(&mut table).cast(),
                                ptr::from_mut(&mut params).cast(),
                                ptr::from_mut(&mut p_out).cast(),
                                ptr::from_mut(&mut extent).cast(),
                                ptr::from_mut(&mut d_base).cast(),
                                ptr::from_mut(&mut window).cast(),
                                ptr::from_mut(&mut scale).cast(),
                            ];
                            unsafe {
                                status("verify fast probabilities", (probs_k.launch)(
                                    probs_k.kernel, 24, count as u32, 1, 128, 1, 1,
                                    graph_shared, step_graph::stream(), fp_args.as_mut_ptr(), ptr::null_mut(),
                                ))?;
                            }
                            let val_k = if count == 7 { val_m7 } else { val_m8 };
                            let mut fv_args = [
                                ptr::from_mut(&mut raw).cast(),
                                ptr::from_mut(&mut v).cast(),
                                ptr::from_mut(&mut suffix).cast(),
                                ptr::from_mut(&mut out).cast(),
                                ptr::from_mut(&mut d_base).cast(),
                                ptr::from_mut(&mut window).cast(),
                            ];
                            unsafe {
                                status("verify fast weighted value", (val_k.launch)(
                                    val_k.kernel, 8, 4, 3, 64, 1, 1, 0,
                                    step_graph::stream(), fv_args.as_mut_ptr(), ptr::null_mut(),
                                ))?;
                            }
                        } else {
                            let mut prob_args = [
                                ptr::from_mut(&mut raw).cast(),
                                ptr::from_mut(&mut table).cast(),
                                ptr::from_mut(&mut params).cast(),
                                ptr::from_mut(&mut p_out).cast(),
                                ptr::from_mut(&mut extent).cast(),
                                ptr::from_mut(&mut d_base).cast(),
                                ptr::from_mut(&mut window).cast(),
                                ptr::from_mut(&mut scale).cast(),
                                ptr::from_mut(&mut relative_width).cast(),
                            ];
                            unsafe {
                                status("verify graph probabilities", (vg.probs_param.launch)(
                                    vg.probs_param.kernel, heads as u32, count as u32, 1, 128, 1, 1,
                                    graph_shared, step_graph::stream(), prob_args.as_mut_ptr(), ptr::null_mut(),
                                ))?;
                            }
                            let mut val_args = [
                                ptr::from_mut(&mut raw).cast(),
                                ptr::from_mut(&mut v).cast(),
                                ptr::from_mut(&mut committed).cast(),
                                ptr::from_mut(&mut suffix).cast(),
                                ptr::from_mut(&mut out).cast(),
                                ptr::from_mut(&mut d_base).cast(),
                                ptr::from_mut(&mut window).cast(),
                                ptr::from_mut(&mut capacity).cast(),
                                pitch, pitch, pitch,
                                ptr::from_mut(&mut channels).cast(),
                                ptr::from_mut(&mut group_size).cast(),
                            ];
                            unsafe {
                                status("verify graph weighted value", (vg.value_param.launch)(
                                    vg.value_param.kernel, heads as u32, count as u32, (channels as u32).div_ceil(32),
                                    32, 1, 1, 0, step_graph::stream(), val_args.as_mut_ptr(), ptr::null_mut(),
                                ))?;
                            }
                        }
                    } else if let Some([probabilities,weighted]) = &self.split_batch_value {
                        // Each CTA consumes its complete QK row before overwriting it.
                        args[6] = ptr::from_mut(&mut raw).cast();
                        unsafe { status("batch attention probabilities", (probabilities.launch)(probabilities.kernel,
                            heads as u32,count as u32,1,128,1,1,shared,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?; }
                        if let Some(timer) = profile { timer.mark("attention_probabilities")?; }
                        let mut value_args = [ptr::from_mut(&mut raw).cast(), ptr::from_mut(&mut v).cast(),
                            ptr::from_mut(&mut committed).cast(), ptr::from_mut(&mut suffix).cast(),
                            ptr::from_mut(&mut out).cast(), ptr::from_mut(&mut attention_first).cast(),
                            ptr::from_mut(&mut window).cast(), ptr::from_mut(&mut prefix_end).cast(),
                            ptr::from_mut(&mut capacity).cast(), pitch, pitch, pitch,
                            ptr::from_mut(&mut channels).cast(), ptr::from_mut(&mut group_size).cast()];
                        unsafe { status("batch ordered weighted value", (weighted.launch)(weighted.kernel,
                            heads as u32,count as u32,(channels as u32).div_ceil(32),32,1,1,0,
                            step_graph::stream(),value_args.as_mut_ptr(),ptr::null_mut()))?; }
                        if let Some(timer) = profile { timer.mark("attention_weighted_value")?; }
                    } else {
                        unsafe { status("segmented bias softmax value", (kernel.launch)(kernel.kernel,
                            heads as u32,count as u32,1,128,1,1,shared,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?; }
                        if let Some(timer) = profile { timer.mark("attention_fused_value")?; }
                    }
                    self.segmented_value_calls.set(self.segmented_value_calls.get() + 1);
                } else if let Some(kernel) = &self.online_attention {
                    let mut k = keys.clipped.as_ref().ok_or("missing clipped keys")?.raw;
                    let mut q = self.attention_queries.borrow().as_ref().ok_or("missing prepared queries")?.raw;
                    let mut args = [ptr::from_mut(&mut k).cast(), ptr::from_mut(&mut q).cast(), ptr::from_mut(&mut table).cast(),
                        ptr::from_mut(&mut params).cast(), ptr::from_mut(&mut v).cast(), ptr::from_mut(&mut out).cast(),
                        ptr::from_mut(&mut extent).cast(), ptr::from_mut(&mut first).cast(), ptr::from_mut(&mut window).cast(),
                        ptr::from_mut(&mut stride).cast(), ptr::from_mut(&mut channels).cast(), ptr::from_mut(&mut group_size).cast(),
                        ptr::from_mut(&mut scale).cast()];
                    let lds=4*shared+(33+4)*channels as u32*4;
                    if self.shared_key_tile && lds <= 65536 {
                        let mut tokens=i32::try_from(count)?;
                        let mut tiled_args=[ptr::null_mut();14];
                        tiled_args[..13].copy_from_slice(&args);
                        tiled_args[13]=ptr::from_mut(&mut tokens).cast();
                        unsafe {status("shared K attention",(kernel.launch)(kernel.kernel,heads as u32,
                            (count as u32).div_ceil(4),1,128,1,1,lds,step_graph::stream(),tiled_args.as_mut_ptr(),ptr::null_mut()))?;}
                    } else {
                        let fallback = if self.shared_key_tile {
                            self.online_attention_fallback.as_ref().unwrap_or(kernel)
                        } else {
                            kernel
                        };
                        unsafe { status("online QK attention", (fallback.launch)(fallback.kernel, heads as u32,
                            count as u32, 1, 128, 1, 1, shared, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?; }
                    }
                } else {
                    let kernel = self.fused_bias_value.as_ref().ok_or("missing fused attention kernel")?;
                    let mut raw = self.raw_scores.borrow().as_ref().ok_or("missing raw QK scores")?.raw;
                    let mut args = [ptr::from_mut(&mut raw).cast(), ptr::from_mut(&mut table).cast(),
                        ptr::from_mut(&mut params).cast(), ptr::from_mut(&mut v).cast(), ptr::from_mut(&mut out).cast(),
                        ptr::from_mut(&mut extent).cast(), ptr::from_mut(&mut first).cast(), ptr::from_mut(&mut window).cast(),
                        ptr::from_mut(&mut stride).cast(), ptr::from_mut(&mut channels).cast(), ptr::from_mut(&mut group_size).cast(),
                        ptr::from_mut(&mut scale).cast()];
                    unsafe { status("fused bias softmax value", (kernel.launch)(kernel.kernel, heads as u32,
                        count as u32, 1, 128, 1, 1, shared, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?; }
                    static REPORT_PATH: std::sync::Once = std::sync::Once::new();
                    REPORT_PATH.call_once(|| {
                        if std::env::var_os("INKLING_PREFILL_TIMING").is_some() {
                            eprintln!("PREFILL_ATTENTION path=independent-qk+fused-bias-value count={count}");
                        }
                    });
                }
            } else {
                let mut p = if device_probs {
                    self.probabilities.borrow().as_ref().ok_or("missing device probabilities")?.raw
                } else { self.upload_scratch(&mut scratch.activation, probs)? };
                let mut args = [ptr::from_mut(&mut v).cast(), ptr::from_mut(&mut p).cast(),
                    ptr::from_mut(&mut out).cast(), ptr::from_mut(&mut first).cast(), ptr::from_mut(&mut window).cast(),
                    ptr::from_mut(&mut heads).cast(), ptr::from_mut(&mut stride).cast()];
                unsafe { status("batch attention value", (module.launch)(module.kernel, heads as u32, count as u32,
                    1, 128, 1, 1, 0, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?; }
            }
            if let Some((fused,weights,rows))=projection {
                let blocks=width/32;
                if fused.rows!=2*width || rows==0 || weights.len()!=rows*blocks*34 {
                    return Err("invalid V to O handoff dimensions".into());
                }
                let gate=self.gate_q8.as_ref().ok_or("missing gate quantizer")?;
                let mut gates=fused.buffer.as_ref().ok_or("missing resident gates")?.raw;
                let mut packed=self.scratch_buffer(&mut scratch.batch_input,count*blocks*34)?.raw;
                let mut cols=width as i32;
                let mut args=[ptr::from_mut(&mut out).cast(),ptr::from_mut(&mut gates).cast(),
                    ptr::from_mut(&mut packed).cast(),ptr::from_mut(&mut cols).cast()];
                unsafe {status("gate and quantize",(gate.launch)(gate.kernel,(width/128) as u32,count as u32,1,128,1,1,0,
                    step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                let kernel=self.attention_q8.as_ref().ok_or("missing O projection")?;
                let mut w=self.resident_view(weights)?.raw;
                let mut second=ptr::null_mut::<c_void>();
                let start = (first - 1) as usize;
                if let Some((ring, weights, _)) = post.as_ref() {
                    if !self.contiguous_ring_write(start,count) || weights.len() != rows * 4 ||
                        (ring.rows != 0 && ring.rows != rows) { return Err("invalid post-O history".into()); }
                }
                let mut post = post;
                let mut dst = if let Some((ring, _, _)) = post.as_mut() {
                    ring.rows = rows;
                    let storage=if ring.staging_ring {start+count} else {self.conv_ring_storage()};
                    let base = self.scratch_buffer(&mut ring.buffer, storage*rows*4)?.raw;
                    base.cast::<f32>().wrapping_add((start%self.conv_ring_rows())*rows).cast()
                } else {self.scratch_buffer(&mut scratch.activation,count*rows*4)?.raw};
                let (mut blocks,mut rows,mut zero)=(blocks as i32,rows as i32,0i32);
                if let Some(tiled) = self.verify_q8_tiled.as_ref().filter(|_| self.batch_down.is_some() && matches!(count, 7 | 8) && blocks % 4 == 0) {
                    let (idx, rows_per_blk, threads) = match (count == 8, rows >= 4096, rows >= 2048) {
                        (true, true, _) => (2, 16u32, 256u32),
                        (true, false, true) => (1, 8u32, 256u32),
                        (true, false, false) => (0, 4u32, 128u32),
                        (false, true, _) => (5, 16u32, 256u32),
                        (false, false, true) => (4, 8u32, 256u32),
                        (false, false, false) => (3, 4u32, 128u32),
                    };
                    let k = &tiled[idx];
                    let mut args = [ptr::from_mut(&mut w).cast(), ptr::from_mut(&mut second).cast(), ptr::from_mut(&mut packed).cast(),
                        ptr::from_mut(&mut dst).cast(), ptr::from_mut(&mut blocks).cast(), ptr::from_mut(&mut rows).cast(),
                        ptr::from_mut(&mut zero).cast()];
                    unsafe { status("tiled small-batch O projection", (k.launch)(k.kernel, (rows as u32).div_ceil(rows_per_blk), 1, 1,
                        threads, 1, 1, 0, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?; }
                } else if let Some(batch)=self.small_batch_q8.as_ref().filter(|_|self.batch_down.is_some() && (2..=16).contains(&count)) {
                    let mut tokens=count as i32;
                    let mut args=[ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut second).cast(),ptr::from_mut(&mut packed).cast(),
                        ptr::from_mut(&mut dst).cast(),ptr::from_mut(&mut blocks).cast(),ptr::from_mut(&mut rows).cast(),
                        ptr::from_mut(&mut zero).cast(),ptr::from_mut(&mut tokens).cast()];
                    unsafe {status("small-batch O projection",(batch.launch)(batch.kernel,(rows as u32).div_ceil(4),1,1,
                        128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                } else if let Some(wmma) = &self.resident_o_wmma {
                    // One matrix in the shared Q8_0 WMMA kernel. z=1 skips the second matrix.
                    let mut tokens = count as i32;
                    let mut args=[ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut second).cast(),
                        ptr::from_mut(&mut packed).cast(),ptr::from_mut(&mut dst).cast(),ptr::from_mut(&mut blocks).cast(),
                        ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut zero).cast(),ptr::from_mut(&mut tokens).cast()];
                    unsafe {status("resident O WMMA",(wmma.launch)(wmma.kernel,(rows as u32).div_ceil(32),
                        (count as u32).div_ceil(16),1,64,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                } else if let Some((tile,tile_width))=&self.resident_o_tile {
                    let mut tokens=count as i32;
                    let mut args=[ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut packed).cast(),
                        ptr::from_mut(&mut dst).cast(),ptr::from_mut(&mut blocks).cast(),
                        ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut tokens).cast()];
                    unsafe {status("resident O tiled",(tile.launch)(tile.kernel,(rows as u32).div_ceil(8),
                        (count as u32).div_ceil(*tile_width),1,64,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                } else {
                    let mut args=[ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut second).cast(),
                        ptr::from_mut(&mut packed).cast(),ptr::from_mut(&mut dst).cast(),ptr::from_mut(&mut blocks).cast(),
                        ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut zero).cast()];
                    unsafe {status("resident O projection",(kernel.launch)(kernel.kernel,(rows as u32).div_ceil(8),count as u32,1,
                        64,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                }
                self.attention_output_calls.set(self.attention_output_calls.get()+1);
                if let Some((ring,weights,residual))=post {
                    let base=ring.buffer.as_ref().unwrap().raw;
                    let w=self.resident_view(weights)?.raw;
                    let x=match residual {
                        Some(data)=>data.buffer.as_ref().ok_or("missing post-O residual")?.raw,
                        None=>ptr::null_mut(),
                    };
                    out=match retained_stream {
                        Some(stream)=>self.scratch_buffer(&mut stream.buffer,count*rows as usize*4)?.raw,
                        None=>self.scratch_buffer(&mut scratch.activation,count*rows as usize*4)?.raw,
                    };
                    self.post_convolution(base,w,x,out,start,count,rows as usize)?;
                } else {out=dst;}
            }
            if keep_stream { result.clear(); Ok(()) } else {self.finish_projection(out, &mut result)}
        })?;
        Ok(result)
    }

    pub(crate) fn batch_qk_scores(&self, history: &mut QkHistory, keys: &[Vec<f32>],
        queries: &[Vec<f32>], window: usize, capacity: usize, bias: Option<&ScoreBias>) -> Result<Vec<f32>> {
        if !self.batch_qk { return Err("missing batch QK kernel".into()); }
        let count = queries.len();
        if !(1..=MAX_PREFILL_BATCH).contains(&count) || keys.len() < count || window == 0 {
            return Err("invalid QK batch".into());
        }
        let heads = queries[0].len() / 128;
        let stride = heads.div_ceil(3) * 128;
        if heads == 0 || queries.iter().any(|q| q.len() != heads * 128) {
            return Err("invalid QK query dimensions".into());
        }
        #[cfg(feature = "attention-profile")]
        {
            let mut c = self.copies.borrow_mut();
            let new = keys.len()-history.uploaded;
            c.key_send.0 += usize::from(new>0);
            c.key_send.1 += new*stride*4;
            c.existing_key_bytes += new.saturating_sub(count)*stride*4;
            c.query_send.0 += 1;
            c.query_send.1 += count*heads*128*4;
        }
        let key = self.upload_attention_history(history, keys, stride, capacity)?;
        self.with_expert_scratch(|scratch| {
            let q = self.upload_scratch(&mut scratch.activation, &queries.concat())?;
            self.run_batch_qk(key, q, keys.len(), count, heads, stride, window, &mut scratch.output, bias, false,None)
        })
    }

    fn run_batch_qk(&self, mut key: *mut c_void, mut q: *mut c_void, end: usize,
        count: usize, heads: usize, stride: usize, window: usize, output: &mut Option<Buffer>, bias: Option<&ScoreBias>, fused: bool,
        prefix:Option<(*mut c_void,usize)>) -> Result<Vec<f32>> {
        let module = self.qk.as_ref().ok_or("missing batch QK kernel")?;
        let first = end - count + 1;
        let span = end - first.saturating_sub(window);
        let positions: usize = (first..=end).map(|end| end.min(window)).sum();
        let elements = heads * positions;
        let mut stride_i = i32::try_from(stride)?;
        let mut first_i = i32::try_from(first)?;
        let mut window_i = i32::try_from(window)?;
        let mut tokens_i = i32::try_from(count)?;
        let mut out = if fused {
            self.scratch_buffer(&mut self.raw_scores.borrow_mut(), elements * 4)?.raw
        } else { self.scratch_buffer(output, elements * 4)?.raw };
        let mut args = [ptr::from_mut(&mut key).cast(), ptr::from_mut(&mut q).cast(),
            ptr::from_mut(&mut out).cast(), ptr::from_mut(&mut stride_i).cast(),
            ptr::from_mut(&mut first_i).cast(), ptr::from_mut(&mut window_i).cast(),
            ptr::from_mut(&mut tokens_i).cast()];
        unsafe {
            if let Some(tiled) = self.small_batch_qk.as_ref().filter(|_| (2..=16).contains(&count)) {
                // Existing prefill storage is linear. Expose its older rows as
                // a read-only prefix and its new rows as the independent suffix.
                let mut base = i32::try_from(end - count)?;
                let suffix_row=prefix.map_or(end-count,|(_,local)|local);
                let mut suffix = key.cast::<f32>().add(suffix_row*stride).cast::<c_void>();
                if let Some((committed,_))=prefix {key=committed;}
                let mut unused = ptr::null_mut::<c_void>();
                let mut capacity = 1i32;
                // The legacy prefill caller uses 128-channel heads and 3:1 GQA.
                let (mut group, mut channels) = (3i32, 128i32);
                let mut params = [ptr::from_mut(&mut key).cast(), ptr::from_mut(&mut unused).cast(),
                    ptr::from_mut(&mut suffix).cast(), ptr::from_mut(&mut q).cast(), ptr::from_mut(&mut out).cast(),
                    ptr::from_mut(&mut base).cast(), ptr::from_mut(&mut base).cast(), ptr::from_mut(&mut capacity).cast(),
                    ptr::from_mut(&mut stride_i).cast(), ptr::from_mut(&mut stride_i).cast(), ptr::from_mut(&mut stride_i).cast(),
                    ptr::from_mut(&mut group).cast(), ptr::from_mut(&mut channels).cast(), ptr::from_mut(&mut tokens_i).cast(),
                    ptr::from_mut(&mut window_i).cast()];
                if let Some((vg, (mut d_base, ctx))) = self.verify_graph.as_ref().and_then(|vg| vg.d_base().map(|p| (vg, p))) {
                    let max_span = ctx.min(window + count - 1);
                    if let Some([qk_m7, qk_m8, _, _, _]) = self.verify_attn_fast.as_ref().filter(|_| {
                        matches!(count, 7 | 8) && heads == 24 && group == 3 && channels == 128 && stride == 1024
                    }) {
                        let qk_k = if count == 7 { qk_m7 } else { qk_m8 };
                        let mut f_args = [
                            ptr::from_mut(&mut key).cast(),
                            ptr::from_mut(&mut suffix).cast(),
                            ptr::from_mut(&mut q).cast(),
                            ptr::from_mut(&mut out).cast(),
                            ptr::from_mut(&mut d_base).cast(),
                            ptr::from_mut(&mut window_i).cast(),
                        ];
                        status("verify fast causal QK", (qk_k.launch)(
                            qk_k.kernel, max_span.div_ceil(32) as u32, 8, 1,
                            128, 1, 1, 0, step_graph::stream(), f_args.as_mut_ptr(), ptr::null_mut(),
                        ))?;
                    } else {
                        let mut p_args = [
                            ptr::from_mut(&mut key).cast(), ptr::from_mut(&mut unused).cast(),
                            ptr::from_mut(&mut suffix).cast(), ptr::from_mut(&mut q).cast(), ptr::from_mut(&mut out).cast(),
                            ptr::from_mut(&mut d_base).cast(), ptr::from_mut(&mut capacity).cast(),
                            ptr::from_mut(&mut stride_i).cast(), ptr::from_mut(&mut stride_i).cast(), ptr::from_mut(&mut stride_i).cast(),
                            ptr::from_mut(&mut group).cast(), ptr::from_mut(&mut channels).cast(), ptr::from_mut(&mut tokens_i).cast(),
                            ptr::from_mut(&mut window_i).cast(),
                        ];
                        status("verify graph causal QK", (vg.qk_param.launch)(
                            vg.qk_param.kernel, max_span.div_ceil(32) as u32, heads as u32, 1,
                            128, 1, 1, 33 * channels as u32 * 4, step_graph::stream(), p_args.as_mut_ptr(), ptr::null_mut(),
                        ))?;
                    }
                } else {
                    status("small batch causal QK", (tiled.launch)(tiled.kernel,span.div_ceil(32) as u32,
                        heads as u32,1,128,1,1,33 * channels as u32 * 4,step_graph::stream(),params.as_mut_ptr(),ptr::null_mut()))?;
                }
            } else {
                status("batch QK", (module.launch)(module.kernel, span.div_ceil(32) as u32, heads as u32, 1,
                    128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
            }
        }
        if fused { return Ok(Vec::new()); }
        if let Some(bias) = bias {
            let kernel = self.score_bias.as_ref().ok_or("missing score bias kernel")?;
            if bias.param_count != count * heads * 17 { return Err("invalid score bias inputs".into()); }
            let mut table = bias.table.as_ref().ok_or("missing bias table")?.raw;
            let mut params = bias.params.as_ref().ok_or("missing bias inputs")?.raw;
            let mut extent = i32::try_from(bias.extent)?;
            let mut scale = 1. / 128f32.sqrt();
            let mut args = [ptr::from_mut(&mut out).cast(),ptr::from_mut(&mut table).cast(),ptr::from_mut(&mut params).cast(),
                ptr::from_mut(&mut extent).cast(),ptr::from_mut(&mut first_i).cast(),ptr::from_mut(&mut window_i).cast(),ptr::from_mut(&mut scale).cast()];
            unsafe { status("attention score bias",(kernel.launch)(kernel.kernel,end.min(window).div_ceil(128) as u32,heads as u32,count as u32,
                128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?; }
        }
        if let (Some(_), Some(kernel)) = (bias,&self.score_softmax) {
            let mut p = self.scratch_buffer(&mut self.probabilities.borrow_mut(), (elements+heads*count)*4)?.raw;
            let mut elements = i32::try_from(elements)?;
            let mut args = [ptr::from_mut(&mut out).cast(),ptr::from_mut(&mut p).cast(),
                ptr::from_mut(&mut first_i).cast(),ptr::from_mut(&mut window_i).cast(),ptr::from_mut(&mut elements).cast()];
            let shared = u32::try_from((end.min(window)+1).max(128)*4)?;
            unsafe { status("attention softmax",(kernel.launch)(kernel.kernel,heads as u32,count as u32,1,
                128,1,1,shared,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?; }
            return Ok(Vec::new());
        }
        let mut scores=vec![0.;elements];
        self.finish_projection(out, &mut scores)?;
        Ok(scores)
    }

    pub(crate) fn resident_qk_enabled(&self, new_tokens: usize, batch_value: bool) -> bool {
        self.prepare_qk.is_some() && self.has_attention_q_gate() && self.gpu_attention_kv
            && (!self.auto_resident_qk || (self.prefill_width >= 8 && batch_value && new_tokens >= LONG_PREFILL_MIN_TOKENS))
    }

    pub(crate) fn uses_score_bias(&self) -> bool { self.score_bias.is_some() }

    pub(crate) fn uses_fused_bias_value(&self, count: usize) -> bool {
        self.segmented_value_kernel(count).is_some() || (self.prefill_width >= 128 &&
            (self.fused_bias_value.is_some() || self.online_attention.is_some()))
    }
    pub(crate) fn has_segmented_attention(&self,count:usize)->bool {
        self.small_batch_qk.is_some() && self.segmented_value_kernel(count).is_some()
    }
    pub(crate) fn time_commit<T>(&self, action:impl FnOnce()->Result<T>)->Result<(T,f64,f64)> {
        let events=hip_events::Events::<2>::new(&self._hip)?;
        events.start()?;
        let start=std::time::Instant::now();
        let value=action()?;
        let host=start.elapsed().as_secs_f64()*1000.;
        Ok((value,host,events.finish()?))
    }
    fn segmented_value_kernel(&self, count: usize) -> Option<&KernelModule> {
        self.small_batch_value.as_ref().filter(|_| (2..=16).contains(&count))
    }

    pub(crate) fn uses_device_softmax(&self) -> bool { self.score_softmax.is_some() }

    // Diagnostic copies for the requested boundary token only, before scratch.output is reused by V.
    pub(crate) fn capture_device_softmax(&self, first:usize, count:usize, token:usize,
        heads:usize, window:usize) -> Result<Vec<f32>> {
        let positions=|tokens:usize| (first..first+tokens).map(|end|end.min(window)).sum::<usize>()*heads;
        let n=(first+token).min(window);
        let offset=positions(token);
        let scratch=self.expert_scratch.borrow();
        let scores=scratch.output.as_ref().ok_or("missing device scores")?.raw.cast::<f32>();
        let probabilities=self.probabilities.borrow();
        let p=probabilities.as_ref().ok_or("missing device probabilities")?.raw.cast::<f32>();
        let mut src=vec![0.;heads*n];
        let mut dst=vec![0.;heads*n];
        let mut sinks=vec![0.;heads];
        self.finish_projection(scores.wrapping_add(offset).cast(),&mut src)?;
        self.finish_projection(p.wrapping_add(offset).cast(),&mut dst)?;
        self.finish_projection(p.wrapping_add(positions(count)+token*heads).cast(),&mut sinks)?;
        let mut trace=Vec::with_capacity(2*heads*(n+1));
        for ((a,b),sink) in src.chunks_exact(n).zip(dst.chunks_exact(n)).zip(sinks) {
            trace.extend_from_slice(a); trace.push(0.);
            trace.extend_from_slice(b); trace.push(sink);
        }
        Ok(trace)
    }

    fn prepare_bias_table(&self, bias: &mut ScoreBias, table: &[f32]) -> Result<()> {
        if bias.table.is_none() {
            if table.is_empty() || table.len()%16 != 0 { return Err("invalid relative bias table".into()); }
            bias.table = Some(self.static_floats(table)?);
            bias.extent = table.len()/16;
        }
        Ok(())
    }

    pub(crate) fn projects_bias(&self, validated_long: bool) -> bool {
        self.relative_sink.is_some() && self.all_weights_resident() && self.prefill_width >= 32
            && (self.force_relative_sink || (validated_long && self.device_routing()))
    }

    pub(crate) fn project_bias(&self, bias: &mut ScoreBias, table: &[f32], rel: &[u8], sink: &[u8],
        scale: &[f32], inputs: &[f32], retained: Option<&QkvControlInputs>, heads: usize, verify: bool) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let count=retained.map_or(inputs.len()/2304, |s|s.tokens);
        if !(1..=self.prefill_width).contains(&count) || (retained.is_none() && inputs.len()!=count*2304) || heads!=24 ||
            rel.len()!=heads*16*72*34 || sink.len()!=heads*2304*2 || scale.len()!=heads*16 {
            return Err("invalid relative/sink dimensions".into());
        }
        self.prepare_bias_table(bias,table)?;
        let kernel=self.relative_sink.as_ref().ok_or("missing relative/sink kernel")?;
        let mut rw=self.resident_view(rel)?.raw;
        let mut sw=self.resident_view(sink)?.raw;
        let mut cw=self.resident_view(scale)?.raw;
        let elements=count*heads*17;
        let mut output=self.scratch_buffer(&mut bias.params,elements*4)?.raw;
        bias.param_count=elements;
        self.with_expert_scratch(|scratch| {
            let mut input=match retained {Some(storage)=>storage.results.as_ref().ok_or("missing normalized Q")?.raw,
                None=>self.upload_scratch(&mut scratch.activation,inputs)?};
            let mut raw=if verify {self.scratch_buffer(&mut scratch.output,count*heads*16*4)?.raw} else {ptr::null_mut()};
            let mut n=heads as i32;
            if let Some((fast, storage)) = self.verify_stage_fast.as_ref().zip(retained)
                .filter(|_| !verify && matches!(count, 7 | 8)) {
                let mut packed = storage.packed.as_ref().ok_or("missing normalized packed Q")?.raw;
                let k_rel = &fast[if count == 7 { 0 } else { 1 }];
                let mut rel_args = [&mut rw, &mut packed, &mut cw, &mut output]
                    .map(|p| ptr::from_mut(p).cast());
                let k_sink = &fast[8];
                let mut sink_args = [&mut sw, &mut input, &mut output]
                    .map(|p| ptr::from_mut(p).cast());
                unsafe {
                    status("verify fast relative/clip", (k_rel.launch)(k_rel.kernel, heads as u32,
                        1, 1, 256, 1, 1, 0, step_graph::stream(), rel_args.as_mut_ptr(), ptr::null_mut()))?;
                    status("verify fast sink", (k_sink.launch)(k_sink.kernel, heads as u32,
                        count as u32, 1, 64, 1, 1, 0, step_graph::stream(), sink_args.as_mut_ptr(), ptr::null_mut()))?;
                }
            } else if let Some(([rows, clip], storage)) = self.batch_relative.as_ref().zip(retained)
                .filter(|_| !verify && (2..=16).contains(&count)) {
                let mut packed = storage.packed.as_ref().ok_or("missing normalized packed Q")?.raw;
                let mut width = i32::try_from(sink.len() / (heads * 2))?;
                let mut rel_rows = i32::try_from(scale.len())?;
                let mut first = 0i32;
                let mut parallel_sink = 0i32;
                let mut span = rel_rows / n;
                let mut args = [&mut rw, &mut packed, &mut sw, &mut input, &mut cw, &mut output]
                    .map(|p| ptr::from_mut(p).cast()).to_vec();
                args.extend([&mut width, &mut rel_rows, &mut first, &mut parallel_sink].map(|p| ptr::from_mut(p).cast()));
                let shared = ((width as u32 / 32 * 9).max(2 * 128)) * 4;
                unsafe {
                    status("batch ordered relative/sink", (rows.launch)(rows.kernel, (rel_rows+n) as u32,
                        count as u32, 1, 128, 1, 1, shared, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?;
                    let mut args = [ptr::from_mut(&mut output).cast(), ptr::from_mut(&mut span).cast()];
                    status("batch relative clip", (clip.launch)(clip.kernel, heads as u32, count as u32, 1,
                        span as u32, 1, 1, span as u32 * 4, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut()))?;
                }
            } else if let Some(([tile,epilogue],storage)) = self.attention_tiles.as_ref().zip(retained).filter(|_|self.prefill_width>=128 && count > 16) {
                if !verify { raw=self.scratch_buffer(&mut scratch.output,count*scale.len()*4)?.raw; }
                let mut packed=storage.packed.as_ref().ok_or("missing relative projection input")?.raw;
                let mut rows=i32::try_from(scale.len())?;
                let mut cols=i32::try_from(sink.len()/(heads*2))?;
                let mut blocks=cols/32;
                let mut tokens=i32::try_from(count)?;
                let mut dims=rows/n;
                let mut args=[ptr::from_mut(&mut rw).cast(),ptr::from_mut(&mut packed).cast(),ptr::from_mut(&mut raw).cast(),
                    ptr::from_mut(&mut blocks).cast(),ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut tokens).cast()];
                unsafe {status("tiled relative projection",(tile.launch)(tile.kernel,(rows as u32).div_ceil(8),
                    (tokens as u32).div_ceil(16),1,64,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                let mut args=[ptr::from_mut(&mut raw).cast(),ptr::from_mut(&mut sw).cast(),ptr::from_mut(&mut cw).cast(),
                    ptr::from_mut(&mut input).cast(),ptr::from_mut(&mut output).cast(),ptr::from_mut(&mut n).cast(),
                    ptr::from_mut(&mut cols).cast(),ptr::from_mut(&mut dims).cast(),ptr::from_mut(&mut tokens).cast()];
                unsafe {status("tiled sink and clip",(epilogue.launch)(epilogue.kernel,heads as u32,
                    (tokens as u32).div_ceil(16),1,32,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            } else {
                let mut args=[&mut rw,&mut sw,&mut cw,&mut input,&mut output,&mut raw].map(|v|ptr::from_mut(v).cast()).to_vec();
                args.push(ptr::from_mut(&mut n).cast());
                unsafe { status("relative/sink projection",(kernel.launch)(kernel.kernel,heads as u32,count as u32,1,
                    128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?; }
            }
            if verify {
                let mut projections=vec![0.;count*heads*16];
                let mut params=vec![0.;elements];
                self.finish_projection(raw,&mut projections)?;
                self.finish_projection(output,&mut params)?;
                Ok(Some((projections,params)))
            } else {Ok(None)}
        })
    }

    pub(crate) fn prepare_score_bias(&self, bias: &mut ScoreBias, table: &[f32], params: &[f32]) -> Result<()> {
        self.prepare_bias_table(bias,table)?;
        self.upload_scratch(&mut bias.params, params)?;
        bias.param_count = params.len();
        Ok(())
    }

    pub(crate) fn resident_qk_scores(&self, raw_q: &DeviceProjection, history: &mut ResidentKeys,
        q_scale: &[f32], conv: &[f32], dynamic: &[f32], params_device: Option<&DeviceProjection>, first: usize, count: usize,
        capacity: usize, window: usize, bias: Option<&ScoreBias>, fused_value: bool, committed:Option<&BatchHistory>) -> Result<Vec<f32>> {
        let module = self.prepare_qk.as_ref().ok_or("missing QK preparation kernel")?;
        let width = q_scale.len();
        let stride = history.raw.rows;
        if width == 0 || width % 128 != 0 || width * 2 != raw_q.rows ||
            stride != (width / 128).div_ceil(3) * 128 || conv.len() != 4 * stride ||
            first+count > capacity || (!dynamic.is_empty() && dynamic.len()!=count*stride/128*4) {
            return Err("invalid resident QK dimensions".into());
        }
        if history.q_scale.is_none() {
            history.q_scale = Some(self.static_floats(q_scale)?);
            history.conv = Some(self.static_floats(conv)?);
        }
        let mut qs = history.q_scale.as_ref().unwrap().raw;
        let mut cw = history.conv.as_ref().unwrap().raw;
        let mut raw = history.raw.buffer.as_ref().ok_or("missing raw keys")?.raw;
        let mut fused = raw_q.buffer.as_ref().ok_or("missing fused queries")?.raw;
        let mut keys = self.scratch_buffer(&mut history.clipped, capacity*stride*4)?.raw;
        self.with_expert_scratch(|scratch| {
            let online = fused_value && self.online_attention.is_some() && self.segmented_value_kernel(count).is_none();
            let mut q = if online {
                self.scratch_buffer(&mut self.attention_queries.borrow_mut(), count*width*4)?.raw
            } else { self.scratch_buffer(&mut scratch.activation, count*width*4)?.raw };
            let mut dy = if let Some(dest)=params_device {Self::conv_param_channel(dest,count,stride,0)?} else if dynamic.is_empty() { ptr::null_mut() } else {
                self.upload_scratch(&mut scratch.qk_dynamic, dynamic)?
            };
            let (mut pos, mut qw, mut kw, mut gw) = (first as i32,width as i32,stride as i32,width as i32);
            let mut args = [ptr::from_mut(&mut fused).cast(),ptr::from_mut(&mut raw).cast(),
                ptr::from_mut(&mut qs).cast(),ptr::from_mut(&mut cw).cast(),ptr::from_mut(&mut dy).cast(),
                ptr::from_mut(&mut q).cast(),ptr::from_mut(&mut keys).cast(),ptr::from_mut(&mut pos).cast(),
                ptr::from_mut(&mut qw).cast(),ptr::from_mut(&mut kw).cast(),ptr::from_mut(&mut gw).cast()];
            unsafe { status("prepare resident QK", (module.launch)(module.kernel, ((width+stride)/128) as u32,
                count as u32,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?; }
            if online { return Ok(Vec::new()); }
            let prefix=committed.map(|h|h.keys.clipped.as_ref().map(|b|(b.raw,first)).ok_or("missing committed keys")).transpose()?;
            self.run_batch_qk(keys,q,committed.map_or(first,|h|h.values.uploaded)+count,count,width/128,stride,window,&mut scratch.output,bias,fused_value,prefix)
        })
    }

    pub(crate) fn restore_keys(&self, history: &ResidentKeys, rows: &mut [Vec<f32>],
        conv: &mut std::collections::VecDeque<Vec<f32>>) -> Result<()> {
        self.restore_history(&history.raw, history.clipped.as_ref().ok_or("missing clipped keys")?, rows, conv)?;
        #[cfg(feature = "attention-profile")]
        {
            let mut c = self.copies.borrow_mut();
            c.cached_key_read.0 += 1;
            c.cached_key_read.1 += rows.len()*history.raw.rows*4;
            c.conv_tail_read.0 += 1;
            c.conv_tail_read.1 += rows.len().min(3)*history.raw.rows*4;
        }
        Ok(())
    }

    pub(crate) fn restore_values(&self, projection: &DeviceProjection, history: &QkHistory,
        rows: &mut [Vec<f32>], conv: &mut std::collections::VecDeque<Vec<f32>>) -> Result<()> {
        if rows.len() != history.uploaded {return Err("incomplete V history".into());}
        self.restore_history(projection,history.buffer.as_ref().ok_or("missing V cache")?,rows,conv)
    }

    pub(crate) fn take_prompt_kv(&self, keys: &mut ResidentKeys, raw_v: &DeviceProjection,
        values: &mut QkHistory, tokens: usize, conv_k: &mut std::collections::VecDeque<Vec<f32>>,
        conv_v: &mut std::collections::VecDeque<Vec<f32>>) -> Result<PromptKv> {
        let columns = keys.raw.rows;
        let bytes = tokens.checked_mul(columns).and_then(|n| n.checked_mul(4)).ok_or("KV size overflow")?;
        if columns == 0 || tokens == 0 || values.uploaded != tokens || raw_v.rows != columns ||
            [&keys.clipped, &values.buffer, &keys.raw.buffer, &raw_v.buffer].iter()
                .any(|b| b.as_ref().is_none_or(|b| b.bytes < bytes)) {
            return Err("incomplete GPU prompt KV".into());
        }
        let keep = tokens.min(3);
        let mut tail = vec![0.; keep * columns];
        for (raw, conv) in [(&keys.raw, conv_k), (raw_v, conv_v)] {
            let ptr = raw.buffer.as_ref().unwrap().raw.cast::<f32>().wrapping_add((tokens-keep)*columns);
            self.finish_projection(ptr.cast(), &mut tail)?;
            *conv = tail.chunks_exact(columns).rev().map(<[f32]>::to_vec).collect();
        }
        Ok(PromptKv {keys: keys.clipped.take().unwrap(), values: values.buffer.take().unwrap(), tokens, columns})
    }

    fn restore_history(&self, projection:&DeviceProjection, cache:&Buffer, rows:&mut [Vec<f32>],
        conv:&mut std::collections::VecDeque<Vec<f32>>) -> Result<()> {
        let stride = projection.rows;
        let n = rows.len();
        let mut host = vec![0.; n*stride];
        self.finish_projection(cache.raw, &mut host)?;
        for (dst, src) in rows.iter_mut().zip(host.chunks_exact(stride)) { *dst=src.to_vec(); }
        let keep = n.min(3);
        let raw = projection.buffer.as_ref().ok_or("missing raw KV projection")?.raw;
        let tail = unsafe { raw.cast::<f32>().add((n-keep)*stride) };
        self.finish_projection(tail.cast(), &mut host[..keep*stride])?;
        *conv = host[..keep*stride].chunks_exact(stride).rev().map(<[f32]>::to_vec).collect();
        Ok(())
    }

    pub(crate) fn qk_scores(&self, history: &mut QkHistory, keys: &[Vec<f32>], query: &[f32],
        skipped: usize, capacity: usize) -> Result<Vec<f32>> {
        let module = self.qk.as_ref().ok_or("missing QK kernel")?;
        let stride = keys.last().ok_or("missing keys")?.len();
        let heads = query.len() / 128;
        if heads == 0 || query.len() % 128 != 0 || stride != heads.div_ceil(3) * 128
            || skipped >= keys.len() || keys.len() > capacity || history.uploaded > keys.len() {
            return Err("invalid QK dimensions".into());
        }
        let device = self.upload_attention_history(history, keys, stride, capacity)?;
        let n = keys.len() - skipped;
        let mut stride_i = i32::try_from(stride)?;
        let mut n_i = i32::try_from(n)?;
        let mut scores = vec![0.; heads * n];
        self.with_expert_scratch(|scratch| {
            let mut q = self.upload_scratch(&mut scratch.activation, query)?;
            let mut out = self.scratch_buffer(&mut scratch.output, size_of_val(scores.as_slice()))?.raw;
            let mut key = unsafe { device.cast::<f32>().add(skipped * stride) };
            let mut args = [ptr::from_mut(&mut key).cast(), ptr::from_mut(&mut q).cast(),
                ptr::from_mut(&mut out).cast(), ptr::from_mut(&mut stride_i).cast(), ptr::from_mut(&mut n_i).cast()];
            unsafe {
                status("QK scores", (module.launch)(module.kernel, n.div_ceil(64) as u32, heads as u32, 1,
                    64,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
            }
            self.finish_projection(out, &mut scores)
        })?;
        Ok(scores)
    }

    pub(crate) fn has_attention_q_gate(&self) -> bool {
        self.fuse_q_gate && self.attention_q8.is_some()
    }

    pub(crate) fn project_attention_q8(
        &self, model: u64, first: &[u8], second: Option<&[u8]>, row_bytes: usize, inputs: ProjectionInputs, tensor_name: &str, target: Option<ProjectionTarget<'_>>,
    ) -> Result<Vec<f32>> {
        let module = self.attention_q8.as_ref().ok_or("missing attention kernel")?;
        let count = match &inputs {
            ProjectionInputs::Host(packed) => packed.len(),
            ProjectionInputs::Control(storage, channel) => {
                if *channel >= 3 || row_bytes != 72*34 {return Err("invalid packed control channel".into());}
                storage.tokens
            }
        };
        if row_bytes == 0 || row_bytes % 34 != 0 || count == 0
            || std::iter::once(first).chain(second).any(|w| w.is_empty() || w.len() % row_bytes != 0)
            || matches!(&inputs, ProjectionInputs::Host(packed) if packed.iter().any(|x| x.len() != row_bytes.div_ceil(8))) {
            return Err("invalid fused Q8_0 attention dimensions".into());
        }
        // The same kernel computes a single matrix when the second row count is zero.
        let mut gate_rows = i32::try_from(first.len() / row_bytes)?;
        let mut query_rows = i32::try_from(second.map_or(0, |w| w.len() / row_bytes))?;
        let mut blocks = i32::try_from(row_bytes / 34)?;
        let gate_weight = self.expert_weights(model, first)?;
        let query_weight = second.map(|w| self.expert_weights(model, w)).transpose()?;
        let rows = (gate_rows + query_rows) as usize;
        let retained = target.is_some();
        let device_only=target.as_ref().is_some_and(|t|t.device_only);
        let host_rows = if device_only { 0 } else if !retained { rows } else if second.is_some() { gate_rows as usize } else { 0 };
        let read_pair = !device_only && retained && second.is_some() && self.contiguous_q_gate;
        let read_rows = if read_pair { rows } else { host_rows };
        let mut output = vec![0.; read_rows * count];
        self.with_expert_scratch(|scratch| {
            let mut input = match inputs {
                ProjectionInputs::Control(storage,channel) => storage.packed.as_ref().ok_or("missing packed control input")?
                    .raw.cast::<u8>().wrapping_add(channel*count*row_bytes).cast(),
                ProjectionInputs::Host(packed) => {
            scratch.batch_staging.clear();
            for row in packed {
                // Quantization writes row_bytes, the final u64 may contain padding.
                let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr().cast(), row_bytes) };
                scratch.batch_staging.extend_from_slice(bytes);
            }
            self.upload_scratch(&mut scratch.activation, &scratch.batch_staging)?
                }
            };
            let mut out = if let Some(target) = target {
                if target.token_offset + count > target.capacity { return Err("projection capacity exceeded".into()); }
                target.data.rows = rows;
                let base = self.scratch_buffer(&mut target.data.buffer, target.capacity * rows * 4)?.raw;
                unsafe { base.cast::<f32>().add(target.token_offset * rows).cast() }
            } else { self.scratch_buffer(&mut scratch.output, size_of_val(output.as_slice()))?.raw };
            let mut gate_ptr = gate_weight.raw;
            let mut query_ptr = query_weight.as_ref().map_or(ptr::null_mut(), |w| w.raw);
            let mut args = [ptr::from_mut(&mut gate_ptr).cast(), ptr::from_mut(&mut query_ptr).cast(),
                ptr::from_mut(&mut input).cast(), ptr::from_mut(&mut out).cast(),
                ptr::from_mut(&mut blocks).cast(), ptr::from_mut(&mut gate_rows).cast(),
                ptr::from_mut(&mut query_rows).cast()];
            unsafe {
                let mut tokens = count as i32;
                let tiled = if self.prefill_width < 32 || tokens < 4 {
                    None
                } else if second.is_some() && self.tile4_active.get() && gate_rows == query_rows {
                    self.q_gate_tile16.as_ref().map(|k| (k, &self.tiled_q_gate_calls,16))
                        .or_else(|| self.q_gate_tile4.as_ref().map(|k| (k, &self.tiled_q_gate_calls,4)))
                } else if second.is_none() && tensor_name.ends_with(".attn_output.weight") {
                    self.o_tile4.as_ref().map(|k| (k, &self.tiled_o_calls,4))
                } else {
                    None
                };
                let wmma = self.q_gate_wmma.as_ref().filter(|_| second.is_some() && self.tile4_active.get() && tokens >= 4);
                self.start_decode_event()?;
                if let Some(tiled) = self.verify_q8_tiled.as_ref().filter(|_| matches!(count, 7 | 8) && blocks % 4 == 0) {
                    let (idx, rows_per_blk, threads) = match (count == 8, rows >= 4096, rows >= 2048) {
                        (true, true, _) => (2, 16u32, 256u32),
                        (true, false, true) => (1, 8u32, 256u32),
                        (true, false, false) => (0, 4u32, 128u32),
                        (false, true, _) => (5, 16u32, 256u32),
                        (false, false, true) => (4, 8u32, 256u32),
                        (false, false, false) => (3, 4u32, 128u32),
                    };
                    let k = &tiled[idx];
                    status("tiled small batch Q8 projection", (k.launch)(k.kernel,
                        (rows as u32).div_ceil(rows_per_blk), 1, 1, threads, 1, 1, 0, step_graph::stream(),
                        args.as_mut_ptr(), ptr::null_mut()))?;
                } else if let Some(kernel) = self.small_batch_q8.as_ref().filter(|_| (2..=16).contains(&count)) {
                    let mut params = [ptr::null_mut(); 8];
                    params[..7].copy_from_slice(&args);
                    params[7] = ptr::from_mut(&mut tokens).cast();
                    status("small batch Q8 projection", (kernel.launch)(kernel.kernel,
                        (rows as u32).div_ceil(4), 1, 1, 128, 1, 1, 0, step_graph::stream(),
                        params.as_mut_ptr(), ptr::null_mut()))?;
                } else if let Some(kernel) = wmma {
                    let mut params=[ptr::null_mut();8];
                    params[..7].copy_from_slice(&args);
                    params[7]=ptr::from_mut(&mut tokens).cast();
                    if let Some(query) = self.ordered_query.as_ref() {
                        let tiles_y=(tokens as u32).div_ceil(16);
                        status("gate WMMA", (kernel.launch)(kernel.kernel,(gate_rows as u32).div_ceil(32),
                            tiles_y,1,64,1,1,0,step_graph::stream(),params.as_mut_ptr(),ptr::null_mut()))?;
                        status("ordered query", (query.launch)(query.kernel,(query_rows as u32).div_ceil(8),
                            tiles_y,1,64,1,1,0,step_graph::stream(),params[1..].as_mut_ptr(),ptr::null_mut()))?;
                    } else {
                        status("Q+gate WMMA", (kernel.launch)(kernel.kernel,(gate_rows.max(query_rows) as u32).div_ceil(32),
                            (tokens as u32).div_ceil(16),2,64,1,1,0,step_graph::stream(),params.as_mut_ptr(),ptr::null_mut()))?;
                    }
                } else if let Some([k,_]) = self.attention_tiles.as_ref().filter(|_| self.prefill_width>=128 && count > 16 &&
                    second.is_none() && (tensor_name.ends_with(".attn_k.weight") || tensor_name.ends_with(".attn_v.weight"))) {
                    let mut args=[args[0],args[2],args[3],args[4],args[5],ptr::from_mut(&mut tokens).cast()];
                    status("tiled KV projection",(k.launch)(k.kernel,(gate_rows as u32).div_ceil(8),
                        (tokens as u32).div_ceil(16),1,64,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
                } else {
                    let mut tile_args = [ptr::null_mut();8];
                    let (kernel,grid_y,arguments) = if let Some((kernel,counter,tile_width))=tiled {
                        tile_args[..7].copy_from_slice(&args);
                        tile_args[7]=ptr::from_mut(&mut tokens).cast();
                        counter.set(counter.get()+1);
                        (kernel,(tokens as u32).div_ceil(tile_width),tile_args.as_mut_ptr())
                    } else {
                        (module,tokens as u32,args.as_mut_ptr())
                    };
                    status("inkling_attention_q_gate", (kernel.launch)(kernel.kernel,
                        (gate_rows.max(query_rows) as u32).div_ceil(8), grid_y, 1,
                        64, 1, 1, 0, step_graph::stream(), arguments, ptr::null_mut()))?;
                }
                self.end_decode_event(if tensor_name == "output.weight" { 2 } else { 0 })?;
            }
            #[cfg(feature = "attention-profile")]
            if second.is_some() { self.q_submitted.set(Some(std::time::Instant::now())); }
            if !retained {
                #[cfg(feature = "attention-profile")]
                {
                    let mut c=self.copies.borrow_mut();
                    if second.is_some() {
                        c.query_read.0 += 1;
                        c.query_read.1 += query_rows as usize*count*4;
                    } else if tensor_name.ends_with(".attn_k.weight") {
                        c.key_read.0 += 1;
                        c.key_read.1 += output.len()*4;
                    }
                }
                return self.finish_projection(out, &mut output);
            }
            if read_pair {
                // Keep the original interleaved rows on device for QK. Only return gates to the caller.
                self.finish_projection(out, &mut output)?;
                for token in 1..count {
                    let start = token * rows;
                    output.copy_within(start..start + host_rows, token * host_rows);
                }
                output.truncate(host_rows * count);
                self.contiguous_gate_reads.set(self.contiguous_gate_reads.get() + 1);
                #[cfg(feature = "attention-profile")]
                {
                    let mut copies = self.copies.borrow_mut();
                    copies.query_read.0 += 1;
                    copies.query_read.1 += count * query_rows as usize * size_of::<f32>();
                }
            } else if host_rows != 0 {
                type Copy2D = unsafe extern "C" fn(*mut c_void,usize,*const c_void,usize,usize,usize,i32)->i32;
                unsafe {
                    let copy = self._hip.get::<Copy2D>(b"hipMemcpy2D")?;
                    status("read attention gates",copy(output.as_mut_ptr().cast(),host_rows*4,
                        out,rows*4,host_rows*4,count,2))?;
                    let mut totals=self.transfer_bytes.get();
                    totals[1]+=(host_rows*count*4) as u64;
                    self.transfer_bytes.set(totals);
                    let [h, d] = self.copy_calls.get();
                    self.copy_calls.set([h, d + 1]);
                }
            }
            Ok(())
        })?;

        if second.is_some() && read_rows>0 {
            let (calls,bytes)=self.q_gate_readback.get();
            self.q_gate_readback.set((calls+1,bytes+read_rows*count*size_of::<f32>()));
        }
        Ok(output)
    }

    pub(crate) fn has_nvfp4_q8(&self) -> bool {
        self.q8.is_some()
    }

    pub(crate) fn supports_batch(&self, operation: Nvfp4Batch<'_>) -> bool {
        match operation {
            Nvfp4Batch::Projection => true,
            Nvfp4Batch::PrefillWeighted(_) => self.has_prefill_weighted(),
            Nvfp4Batch::WeightedDown(_) => self.weighted_down.is_some(),
            Nvfp4Batch::GateUp(_) => self.fused_gate_up.is_some(),
        }
    }

    pub(crate) fn nvfp4(&self, model: u64, rows: usize, weights: &[u8], x: &[u16]) -> Result<Vec<f32>> {
        self.nvfp4_batch(model, rows, x.len(), &[weights], x, Nvfp4Batch::Projection)
    }

    pub(crate) fn resident_enabled(&self) -> bool { self.situ.is_some() }

    pub(crate) fn use_grouped_gate(&self, tokens: usize) -> bool {
        tokens == 8 && self.grouped_gate.is_some()
    }

    pub(crate) fn shares_expert_input(&self) -> bool { self.share_expert_input }

    pub(crate) fn resident_moe(&self, model: u64, gate: &[&[u8]], down: &[&[u8]],
        scales: &[f32], down_scales: &[f32], router: &[f32], input: &[u16], scale_tables: [Option<&[f32]>; 2], grouped_bank: Option<(&[u8], &[i32])>) -> Result<Vec<f32>> {
        let slots = gate.len();
        let tokens = slots / 8;
        let cols = 2304;
        let hidden = 1152;
        if !(slots == 32 || (64..=8 * MAX_PREFILL_BATCH).contains(&slots)) || slots % 8 != 0 || down.len() != slots || scales.len() != slots ||
            down_scales.len() != slots || router.len() != slots ||
            input.len() != (if self.shares_expert_input() { tokens } else { slots }) * cols ||
            gate.iter().any(|w| w.len() != 2 * hidden * (cols / 64) * 36) ||
            down.iter().any(|w| w.len() != cols * (hidden / 64) * 36) {
            return Err("invalid resident MoE batch dimensions".into());
        }
        let group = if let Some((bank, ids)) = grouped_bank {
            let stride = gate[0].len();
            if ids.len()!=slots || bank.len()%stride!=0 || ids.iter().any(|&id| id<0 || id as usize>=bank.len()/stride) {
                return Err("invalid grouped Gate+Up bank".into());
            }
            Some((self.cached_weights(model,bank,true)?, ids, i32::try_from(bank.len()/stride)?))
        } else { None };
        let gate_weights = if group.is_none() {
            gate.iter().map(|w| self.cached_weights(model, w, true)).collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        let down_weights = down.iter().map(|w| self.cached_weights(model, w, true)).collect::<Result<Vec<_>>>()?;
        let matrix = |w: &Buffer, scale| ExpertMatrix { data: w.raw.cast(), scales: ptr::null(), row_step: 1, scale };
        let gates: Vec<_> = gate_weights.iter().map(|w| matrix(w, 1.)).collect();
        let downs: Vec<_> = down_weights.iter().zip(down_scales).map(|(w, &s)| matrix(w, s)).collect();
        let coefficients: Vec<_> = scales.iter().chain(router).copied().collect();
        self.with_expert_scratch(|scratch| {
            // These four POD slices have fully initialized representations (see ExpertMatrix assertion).
            unsafe fn bytes<T>(values: &[T]) -> &[u8] {
                unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
            }
            let segments = unsafe {
                [match &group { Some((_, ids, _)) => bytes(ids), None => bytes(&gates) },
                 bytes(&downs), bytes(&coefficients), bytes(input)]
            };
            let upload = |slot: &mut Option<Buffer>, data: &[u8]| -> Result<*mut c_void> {
                let buffer = self.scratch_buffer(slot, data.len())?;
                let start = self.expert_seen.as_ref().map(|_| std::time::Instant::now());
                self.copy_to_device(buffer, data)?;
                if let Some(start) = start {
                    let seconds = start.elapsed().as_secs_f64();
                    let mut t = self.expert_transfers.borrow_mut();
                    t.input_seconds += seconds;
                    t.input_calls += 1;
                    t.input_bytes += data.len() as u64;
                }
                Ok(buffer.raw)
            };
            let [g, mut d, mut coef, x] = if self.pack_expert_input {
                let staging = &mut scratch.batch_staging;
                staging.clear();
                staging.reserve(segments.iter().map(|s| s.len()).sum());
                // With 32 or 64 slots, all segment offsets satisfy device pointer alignment.
                let offsets = segments.map(|s| { let offset = staging.len(); staging.extend_from_slice(s); offset });
                let base = upload(&mut scratch.batch_input, staging)?;
                offsets.map(|offset| base.cast::<u8>().wrapping_add(offset).cast())
            } else {
                [upload(&mut scratch.resident_gates, segments[0])?, upload(&mut scratch.resident_down, segments[1])?,
                 upload(&mut scratch.resident_scales, segments[2])?, upload(&mut scratch.batch_input, segments[3])?]
            };
            if let Some((_, _, _, kernel)) = &self.resident_bank {
                let lookup = |table: Option<&[f32]>| -> Result<*mut c_void> {
                    Ok(match table { Some(v) => self.resident_view(v)?.raw, None => ptr::null_mut() })
                };
                let mut gate_table = lookup(scale_tables[0])?;
                let mut down_table = lookup(scale_tables[1])?;
                let mut count = i32::try_from(slots)?;
                let mut args = [ptr::from_mut(&mut d).cast(),ptr::from_mut(&mut coef).cast(),
                    ptr::from_mut(&mut gate_table).cast(),ptr::from_mut(&mut down_table).cast(),ptr::from_mut(&mut count).cast()];
                unsafe { status("resident expert scales",(kernel.launch)(kernel.kernel,slots.div_ceil(128) as u32,1,1,128,1,1,0,
                    step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?; }
            } else if self.expert_seen.is_some() {
                self.expert_transfers.borrow_mut().packed_scale_bytes += (slots * 4 * scale_tables.iter().filter(|v| v.is_some()).count()) as u64;
            }
            let grouped = group.as_ref().map(|(bank,_,n)| (bank.as_ref(),gate[0].len(),*n));
            self.run_resident_experts(scratch,tokens,g,d,coef,x,grouped,None,None,None,None,None)

        })
    }

    fn run_resident_experts(&self, scratch:&mut ExpertScratch, tokens:usize, g:*mut c_void,
        mut d:*mut c_void, mut coef:*mut c_void, mut x:*mut c_void, group:Option<(&Buffer,usize,i32)>, routed_gate:Option<(*mut c_void,*mut c_void,usize)>, fp32_expand:Option<&KernelModule>, verify_half:Option<&[u16]>, output_ring:Option<ExpertOutput<'_>>, profile:Option<&hip_events::BatchProfile>) -> Result<Vec<f32>> {
        let slots=tokens*8;
        let (cols,hidden)=(2304usize,1152usize);
        let mut probs = coef.cast::<f32>().wrapping_add(slots);
        if scratch.ids.is_none() {
            let ids: Vec<i32> = (0..8 * self.prefill_width as i32).collect();
            scratch.ids = Some(self.upload(&ids)?);
        }
        let ids = scratch.ids.as_ref().unwrap().raw;
        let mut raw = self.scratch_buffer(&mut scratch.resident_raw, slots * hidden * 2 * 4)?.raw;
        let mut h = self.scratch_buffer(&mut scratch.resident_hidden, slots * hidden * 2)?.raw;
        let d2_nvfp4_half = self.decode_attention.as_ref().and_then(|p| p.d2_fast.as_ref()).map(|f| &f.nvfp4_gate_situ_half)
            .filter(|_| tokens == 1 && fp32_expand.is_none() && matches!(output_ring, Some(ExpertOutput::Row(..))) &&
                !self.verify_decode_experts && verify_half.is_none() && cols % 64 == 0 && group.is_none());
        let gate_situ = self.decode_attention.as_ref().and_then(|p|p.gate_situ.as_ref())
            .filter(|_| tokens == 1 && fp32_expand.is_some() && matches!(output_ring,Some(ExpertOutput::Row(..))) &&
                !self.verify_decode_experts && verify_half.is_none() && cols % 64 == 0 && group.is_none());
        let keep=output_ring.is_some();
        let mut output=if keep {Vec::new()} else {vec![0f32;tokens*cols]};
        let mut y=match output_ring {
            Some(ExpertOutput::Ring(ring,start))=>self.ffn_ring_slot(ring,start,tokens)?,
            Some(ExpertOutput::Row(storage, offset)) => {
                let buf = storage.buffer.as_ref().ok_or("missing decode output storage")?;
                if tokens != 1 || offset.checked_add(cols).is_none_or(|n| n > buf.bytes/4) {
                    return Err("invalid decode expert output offset".into());
                }
                buf.raw.cast::<f32>().wrapping_add(offset).cast()
            }
            None=>self.scratch_buffer(&mut scratch.output,tokens*cols*4)?.raw,
        };
        let situ = self.situ.as_ref().ok_or("resident SITU unavailable")?;
        let weighted = self.prefill_weighted.as_ref().ok_or("weighted Down unavailable")?;
        let mut width = hidden as i32;
        unsafe {
            if let Some(k) = d2_nvfp4_half {
                let mut gate_bank=g;
                let mut columns=cols as i32;
                let mut args=[ptr::from_mut(&mut gate_bank).cast(),ptr::from_mut(&mut x).cast(),
                    ptr::from_mut(&mut coef).cast(),ptr::from_mut(&mut h).cast(),
                    ptr::from_mut(&mut columns).cast(),ptr::from_mut(&mut width).cast()];
                decode_trace::module(k,"d2 NVFP4 Gate+Up and SiTU",[(hidden as u32).div_ceil(8),slots as u32],
                    256,(cols*2) as u32,&mut args)?;
            } else if let Some(k) = gate_situ {
                let mut gate_bank=g;
                let mut columns=cols as i32;
                let mut args=[ptr::from_mut(&mut gate_bank).cast(),ptr::from_mut(&mut x).cast(),
                    ptr::from_mut(&mut coef).cast(),ptr::from_mut(&mut h).cast(),
                    ptr::from_mut(&mut columns).cast(),ptr::from_mut(&mut width).cast()];
                decode_trace::module(k,"NVFP4 Gate+Up and SiTU",[(hidden as u32).div_ceil(4),slots as u32],
                    128,(cols*2) as u32,&mut args)?;
            } else {
                let compact = self.compact_gate.as_ref().filter(|_| (2..=16).contains(&tokens)
                    && fp32_expand.is_none() && self.share_expert_input && self.expand_expert.is_some()
                    && self.prefill_width>=32 && group.is_none() && routed_gate.is_some()
                    && self.expert_gate_tile4.is_some()
                    && !self.verify_gate_tiles && verify_half.is_none());
                if let Some(expand) = fp32_expand.or(self.expand_expert.as_ref().filter(|_| self.share_expert_input && compact.is_none())) {
                    let mut expanded = self.scratch_buffer(&mut scratch.expanded_input, slots * cols * 2)?.raw;
                    let mut columns = cols as i32;
                    let mut args = [ptr::from_mut(&mut x).cast(), ptr::from_mut(&mut expanded).cast(), ptr::from_mut(&mut columns).cast()];
                    let rows = if fp32_expand.is_some() { tokens } else { slots };
                    decode_trace::module(expand,"expand expert inputs",[cols.div_ceil(256) as u32,rows as u32],256,0,&mut args)?;
                    if let Some(reference) = verify_half {
                        let mut actual = vec![0u16; slots * cols];
                        status("verify expert input", self.copy_counted(actual.as_mut_ptr().cast(), expanded, actual.len()*2, 2))?;
                        for (slot,row) in actual.chunks_exact(cols).enumerate() {
                            if row != &reference[(slot/8)*cols..(slot/8+1)*cols] {
                                return Err(format!("GPU FP16 input differs at expert slot {slot}").into());
                            }
                        }
                    }
                    x = expanded;
                }
                if let Some(timer) = profile { timer.mark("nvfp4_input_prepare")?; }
                if let Some((bank, stride, experts)) = group {
                    let (project, size) = self.grouped_gate.ok_or("grouped kernel unavailable")?;
                    let workspace = self.scratch_buffer(&mut scratch.grouped_workspace,size)?.raw;
                    status("grouped Gate+Up",project(bank.raw.cast(), stride, ptr::null(),
                        experts, 2*width, cols as i32,tokens as i32,8,g.cast(),8,x.cast(),cols,1,
                        raw.cast(),workspace,size,ptr::null_mut()))?;
                    self.grouped_calls.set(self.grouped_calls.get()+1);
                } else if let Some(([group,project],(mut base,_,experts)))=self.gate_wmma.as_ref().zip(routed_gate).filter(|_| tokens > 16) {
                    let mut descriptors=g;
                    let mut n=slots as i32;
                    let mut rows=2*width;
                    let mut columns=cols as i32;
                    let mut stride=rows as usize*(cols/64)*36;
                    let mut lists=self.scratch_buffer(&mut scratch.group_slots,experts*(slots+1)*4)?.raw;
                    let mut args=[ptr::from_mut(&mut descriptors).cast(),ptr::from_mut(&mut base).cast(),
                        ptr::from_mut(&mut stride).cast(),ptr::from_mut(&mut n).cast(),ptr::from_mut(&mut lists).cast()];
                    status("WMMA group",(group.launch)(group.kernel,experts as u32,1,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
                    let mut args=[ptr::from_mut(&mut base).cast(),ptr::from_mut(&mut lists).cast(),
                        ptr::from_mut(&mut x).cast(),ptr::from_mut(&mut raw).cast(),ptr::from_mut(&mut n).cast(),
                        ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut columns).cast()];
                    status("WMMA Gate+Up",(project.launch)(project.kernel,(rows as u32).div_ceil(16),experts as u32,2,
                        128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
                } else if let Some(([group,project],(mut base,_,_)))=self.expert_gate_tile4.as_ref().zip(routed_gate)
                    .filter(|_|self.prefill_width>=32 && tokens<=self.prefill_width) {
                    let mut descriptors=g;
                    let mut n=slots as i32;
                    let mut groups=self.scratch_buffer(&mut scratch.group_slots,(1+4*slots)*4)?.raw;
                    let mut args=[ptr::from_mut(&mut descriptors).cast(),ptr::from_mut(&mut base).cast(),
                        ptr::from_mut(&mut n).cast(),ptr::from_mut(&mut groups).cast()];
                    status("group expert slots",(group.launch)(group.kernel,1,1,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
                    if let Some(timer) = profile { timer.mark("nvfp4_group_slots")?; }
                    let mut args=[&mut descriptors,&mut groups,&mut x,&mut raw].map(|p|ptr::from_mut(p).cast());
                    let rows = 2 * width;
                    if let Some(k) = compact {
                        let mut dims = [rows, cols as i32, (slots/tokens) as i32];
                        let mut compact_args = [ptr::null_mut();7];
                        compact_args[..4].copy_from_slice(&args);
                        compact_args[4..].copy_from_slice(&dims.each_mut().map(|p|ptr::from_mut(p).cast()));
                        status("compact expert Gate+Up",(k.launch)(k.kernel,(rows as u32).div_ceil(8),
                            slots as u32,1,128,1,1,0,step_graph::stream(),compact_args.as_mut_ptr(),ptr::null_mut()))?;
                    } else {
                        let grid_y=if self.expert_gate_stride { slots.min(64) } else { slots };
                        status("shared expert Gate+Up",(project.launch)(project.kernel,(rows as u32).div_ceil(8),grid_y as u32,1,128,1,1,0,
                            step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
                    }
                    self.expert_gate_tiles.set(self.expert_gate_tiles.get()+1);
                    if self.verify_gate_tiles {
                        let elements=slots*hidden*2;
                        let mut actual=vec![0.;elements];
                        self.finish_projection(raw,&mut actual)?;
                        let reference=self.scratch_buffer(&mut scratch.output_verify_gate,elements*4)?.raw;
                        let single=self.nvfp4_lib()?.get::<Expert>(b"nvfp4_expert_gemv")?;
                        status("verify Gate+Up",single(g.cast(),ids.cast(),2*width,cols as i32,n,x.cast(),cols as i32,reference.cast(),ptr::null_mut()))?;
                        let mut expected=vec![0.;elements];
                        self.finish_projection(reference,&mut expected)?;
                        if let Some(i)=actual.iter().zip(&expected).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                            return Err(format!("expert Gate+Up differs at slot {}, row {}",i/(2*hidden),i%(2*hidden)).into());
                        }
                    }
                } else {
                    let project = self.nvfp4_lib()?.get::<Expert>(b"nvfp4_expert_gemv")?;
                    decode_trace::launch("resident Gate+Up", || status("resident Gate+Up", project(g.cast(), ids.cast(), 2*width, cols as i32,
                        slots as i32, x.cast(), cols as i32, raw.cast(), step_graph::stream())))?;
                }
                if let Some(timer) = profile { timer.mark("nvfp4_gate_up")?; }
                let mut args = [ptr::from_mut(&mut raw).cast(), ptr::from_mut(&mut coef).cast(),
                    ptr::from_mut(&mut h).cast(), ptr::from_mut(&mut width).cast()];
                decode_trace::module(situ,"resident SITU",[hidden.div_ceil(128) as u32,slots as u32],128,0,&mut args)?;
            }
            if let Some(timer) = profile { timer.mark("nvfp4_situ")?; }
            if self.verify_decode_experts && tokens == 1 && fp32_expand.is_some() {
                self.capture_down_input(h, slots * hidden * 2)?;
            }
            if let Some([down,sum])=self.batch_down.as_ref().filter(|_| (2..=16).contains(&tokens) &&
                routed_gate.is_some() && self.expert_gate_tile4.is_some() && self.prefill_width>=32) {
                let mut lists=scratch.group_slots.as_ref().ok_or("missing shared expert groups")?.raw;
                let mut values=self.scratch_buffer(&mut scratch.down_slots,slots*cols*4)?.raw;
                let (mut rows,mut inner,mut routes)=(cols as i32,hidden as i32,(slots/tokens) as i32);
                let mut args=[ptr::from_mut(&mut d).cast(),ptr::from_mut(&mut lists).cast(),ptr::from_mut(&mut h).cast(),
                    ptr::from_mut(&mut values).cast(),ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut inner).cast()];
                let down = self.compact_down.as_ref().unwrap_or(down);
                status("shared expert Down",(down.launch)(down.kernel,(rows as u32).div_ceil(8),slots as u32,1,
                    128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
                if let Some(timer) = profile { timer.mark("nvfp4_down_project")?; }
                let mut args=[ptr::from_mut(&mut values).cast(),ptr::from_mut(&mut d).cast(),ptr::from_mut(&mut probs).cast(),
                    ptr::from_mut(&mut y).cast(),ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut routes).cast()];
                status("ordered expert sum",(sum.launch)(sum.kernel,(rows as u32).div_ceil(512),tokens as u32,1,
                    128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
            } else if let Some((sum,(_,mut down_bank,experts)))=self.down_wmma_sum.as_ref().zip(routed_gate).filter(|_| tokens > 16) {
                let project=&self.gate_wmma.as_ref().ok_or("missing routed projection")?[1];
                let mut lists=scratch.group_slots.as_ref().ok_or("missing expert lists")?.raw;
                let mut values=self.scratch_buffer(&mut scratch.down_slots,slots*cols*4)?.raw;
                let (mut n,mut rows,mut inner)=(slots as i32,cols as i32,hidden as i32);
                let mut args=[ptr::from_mut(&mut down_bank).cast(),ptr::from_mut(&mut lists).cast(),
                    ptr::from_mut(&mut h).cast(),ptr::from_mut(&mut values).cast(),ptr::from_mut(&mut n).cast(),
                    ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut inner).cast()];
                status("WMMA Down",(project.launch)(project.kernel,(rows as u32).div_ceil(16),experts as u32,2,
                    128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
                let mut top_k=(slots/tokens) as i32;
                let mut args=[ptr::from_mut(&mut values).cast(),ptr::from_mut(&mut d).cast(),ptr::from_mut(&mut probs).cast(),
                    ptr::from_mut(&mut y).cast(),ptr::from_mut(&mut rows).cast(),ptr::from_mut(&mut top_k).cast()];
                let block_columns=if self.down_sum_vec4 {512} else {128};
                status("WMMA Down sum",(sum.launch)(sum.kernel,(rows as u32).div_ceil(block_columns),tokens as u32,1,
                    128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;
            } else {
                let mut args = [ptr::from_mut(&mut d).cast(), ptr::from_mut(&mut h).cast(),
                    ptr::from_mut(&mut probs).cast(), ptr::from_mut(&mut y).cast(), ptr::from_mut(&mut width).cast()];
                decode_trace::module(weighted,"resident Down",[cols as u32,tokens as u32],128,0,&mut args)?;
            }
        }
        self.end_decode_event(1)?;
        if !keep {self.finish_projection(y, &mut output)?;}
        Ok(output)
    }

    fn expert_vram_available(&self, pending_weight_bytes: usize) -> bool {
        // Long prefill on the validated model used just over 1 GiB beyond the weight bank.
        let Ok(info) = (unsafe { self._hip.get::<MemInfo>(b"hipMemGetInfo") }) else { return false; };
        let (mut free, mut total) = (0, 0);
        unsafe { info(&mut free, &mut total) == 0 && free <= total &&
            free.saturating_sub(pending_weight_bytes) >= 1536 * MIB }
    }

    pub(crate) fn prefill_expert_projections(&self, long_prefill: bool) -> (bool,bool,bool) {
        let auto = long_prefill && self.device_routing() && self.expert_vram_available(0);
        let gate = self.expert_q5_gate.is_some() && (self.force_q5_gate || auto);
        let down = self.expert_q8_down.is_some() && (self.force_q8_down || (gate && auto));
        let chain = gate && down && self.expert_situ_q8.is_some() && (auto || self.force_expert_handoff)
            && std::env::var_os("INKLING_VERIFY_Q5_GATE").is_none() && std::env::var_os("INKLING_VERIFY_Q8_DOWN").is_none();
        (gate,down,chain)
    }

    pub(crate) fn routed_projection_rows(&self, weights: &[u8], packed: &[u64], ids: &[i32],
        rows: usize, cols: usize, tokens: usize, down: bool) -> Result<Vec<f32>> {
        let (module, block_cols, weight_bytes, activation_bytes, vectors) = if down {
            (&self.expert_q8_down, 32, 34, 34, ids.len())
        } else {
            (&self.expert_q5_gate, 256, 176, 292, tokens)
        };
        let kernel = module.as_ref().ok_or("missing routed projection kernel")?;
        let blocks = cols / block_cols;
        let stride = (blocks * activation_bytes).next_multiple_of(8);
        if tokens == 0 || tokens > MAX_PREFILL_BATCH || ids.len() != tokens*8 ||
            ids.iter().any(|id| !(0..128).contains(id)) || rows != 2304 || cols != (if down {1152} else {2304}) ||
            weights.len() != 128*rows*blocks*weight_bytes || size_of_val(packed) != vectors*stride {
            return Err("invalid routed expert projection batch".into());
        }
        let bank = self.resident_view(weights)?;
        self.with_expert_scratch(|scratch| {
            let w=bank.raw;
            let x=self.upload_scratch(&mut scratch.activation,packed)?;
            let indices=self.upload_scratch(&mut scratch.resident_gates,ids)?;
            let mut result=vec![0.;ids.len()*rows];
            let y=self.scratch_buffer(&mut scratch.output,result.len()*4)?.raw;
            self.launch_expert_rows(kernel,w,x,indices,y,rows,blocks,stride,ids.len())?;
            self.finish_projection(y,&mut result)?;
            Ok(result)
        })
    }

    fn launch_expert_rows(&self, kernel:&KernelModule, mut w:*mut c_void, mut x:*mut c_void,
        mut indices:*mut c_void, mut y:*mut c_void, rows:usize, blocks:usize, stride:usize, slots:usize) -> Result<()> {
            let (mut nr,mut nb,mut pitch)=(rows as i32,blocks as i32,stride as i32);
            let mut args=[ptr::from_mut(&mut w).cast(),ptr::from_mut(&mut x).cast(),ptr::from_mut(&mut indices).cast(),
                ptr::from_mut(&mut y).cast(),ptr::from_mut(&mut nr).cast(),ptr::from_mut(&mut nb).cast(),ptr::from_mut(&mut pitch).cast()];
            let label = if self.expert_q5_gate.as_ref().is_some_and(|k|k.kernel == kernel.kernel) {
                "Q5_K Gate+Up"
            } else { "Q8_0 Down" };
            decode_trace::module(kernel,label,[rows.div_ceil(16) as u32,slots as u32],128,0,&mut args)
    }

    fn launch_tiled_expert(&self, kernel:&KernelModule, buffers:[*mut c_void;4],
        shape:[i32;5], experts:u32) -> Result<()> {
        let [rows,blocks,pitch,slots,routes]=shape;
        let mut buffers=buffers;
        let mut dims=[rows,blocks,pitch,slots,routes];
        let mut args=[ptr::null_mut();9];
        args[..4].copy_from_slice(&buffers.each_mut().map(|p|ptr::from_mut(p).cast()));
        args[4..].copy_from_slice(&dims.each_mut().map(|p|ptr::from_mut(p).cast()));
        unsafe {status("tiled routed projection",(kernel.launch)(kernel.kernel,(rows as u32).div_ceil(16),
            experts,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))}
    }

    pub(crate) fn prefill_expert_mix(&self) -> bool { self.expert_mix.is_some() }

    pub(crate) fn has_resident_q5_input(&self) -> bool {self.q5_input.is_some() && self.route_modules.is_some()}

    pub(crate) fn chain_expert_rows(&self, weights:[&[u8];2], input:Q5Input<'_>,
        verify:Option<(&mut [f32],&mut [u8])>, ring:Option<(&mut DeviceProjection,usize)>) -> Result<Vec<f32>> {
        let slots=match &input {
            Q5Input::Host {packed,ids,scales} => {
                let n=ids.len();
                if ids.iter().any(|id|!(0..128).contains(id)) || size_of_val(*packed)!=n/8*2632 ||
                    scales.len()!=n*(if ring.is_some() {3} else {1}) {return Err("invalid host Q5 input".into());}
                n
            }
            Q5Input::Device {input,router,bias,tables} => {
                if router.len()!=128*2304*4 || bias.len()!=128 || tables.iter().flatten().any(|s|s.len()!=128) ||
                    ring.is_none() {return Err("invalid resident Q5 input".into());}
                input.tokens*8
            }
        };
        if slots==0 || slots%8!=0 || slots>MAX_PREFILL_BATCH*8 ||
            weights[0].len()!=128*2304*9*176 || weights[1].len()!=128*2304*36*34 ||
            verify.as_ref().is_some_and(|(h,p)|h.len()!=slots*1152 || p.len()!=slots*1224) {
            return Err("invalid expert handoff batch".into());
        }
        let gate=self.resident_view(weights[0])?;
        let down=self.resident_view(weights[1])?;
        let situ=self.expert_situ_q8.as_ref().ok_or("missing SiTU Q8 kernel")?;
        self.with_expert_scratch(|scratch|{
            let (x,indices,mut scale)=match input {
                Q5Input::Host {packed,ids,scales} => (
                    self.upload_scratch(&mut scratch.activation,packed)?,
                    self.upload_scratch(&mut scratch.resident_gates,ids)?,
                    self.upload_scratch(&mut scratch.resident_scales,scales)?),
                Q5Input::Device {input,router,bias,tables} => {
                    let [pack,rank]=self.q5_input.as_ref().ok_or("missing Q5 input kernels")?;
                    let score=&self.route_modules.as_ref().ok_or("missing route score kernel")?[0];
                    let mut src=input.normalized.as_ref().ok_or("missing resident Q5 rows")?.raw;
                    let mut w=self.resident_view(router)?.raw;
                    let mut bias=self.resident_view(bias)?.raw;
                    let lookup=|v:Option<&[f32]>| -> Result<*mut c_void> {
                        Ok(match v {Some(x)=>self.resident_view(x)?.raw,None=>ptr::null_mut()})
                    };
                    let mut gs=lookup(tables[0])?;
                    let mut ds=lookup(tables[1])?;
                    let n=input.tokens as u32;
                    let mut x=self.scratch_buffer(&mut scratch.activation,input.tokens*2632)?.raw;
                    let mut scores=self.scratch_buffer(&mut scratch.route_scores,input.tokens*128*4)?.raw;
                    let mut ids=self.scratch_buffer(&mut scratch.resident_gates,slots*4)?.raw;
                    let mut scales=self.scratch_buffer(&mut scratch.resident_scales,slots*12)?.raw;
                    let launch=|k:&KernelModule,gx,gy,threads,args:&mut [*mut c_void]| unsafe {
                        status("resident Q5 inputs",(k.launch)(k.kernel,gx,gy,1,threads,1,1,0,
                            step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))
                    };
                    launch(pack,9,n,256,&mut [&mut src,&mut x].map(|p|ptr::from_mut(p).cast()))?;
                    if let Some(fast) = self.verify_stage_fast.as_ref().filter(|_| matches!(input.tokens, 7 | 8)) {
                        let k = &fast[if input.tokens == 7 { 2 } else { 3 }];
                        launch(k,128,2,32,&mut [&mut w,&mut src,&mut scores].map(|p|ptr::from_mut(p).cast()))?;
                    } else {
                        launch(score,32,n,128,&mut [&mut w,&mut src,&mut scores].map(|p|ptr::from_mut(p).cast()))?;
                    }
                    launch(rank,n,1,128,&mut [&mut scores,&mut bias,&mut gs,&mut ds,&mut ids,&mut scales].map(|p|ptr::from_mut(p).cast()))?;
                    (x,ids,scales)
                }
            };
            let mut raw=self.scratch_buffer(&mut scratch.resident_raw,slots*2304*4)?.raw;
            let tiles=self.expert_slot_tiles.as_ref().filter(|_|(self.prefill_width==512 && slots>=8*8) ||
                (self.batch_down.is_some() && (2..=16).contains(&(slots/8))));
            let experts=weights[0].len()/(2304*9*176);
            let fast_q5 = self.verify_stage_fast.as_ref().filter(|_| tiles.is_some() && matches!(slots / 8, 7 | 8));
            let mut lists=ptr::null_mut();
            if let Some(fast) = fast_q5 {
                lists=self.scratch_buffer(&mut scratch.group_slots,(1+5*slots)*4)?.raw;
                let mut ids=indices;
                let mut ns=i32::try_from(slots)?;
                let mut args=[ptr::from_mut(&mut ids).cast(),ptr::from_mut(&mut ns).cast(),ptr::from_mut(&mut lists).cast()];
                unsafe {status("compact Q5 slots",(fast[4].launch)(fast[4].kernel,1,1,1,128,1,1,0,
                    step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                let mut bufs=[gate.raw,x,lists,raw];
                let mut dims=[2304i32,9i32,2632i32,8i32];
                let mut args=[ptr::null_mut();8];
                args[..4].copy_from_slice(&bufs.each_mut().map(|p|ptr::from_mut(p).cast()));
                args[4..].copy_from_slice(&dims.each_mut().map(|p|ptr::from_mut(p).cast()));
                unsafe {status("compact Q5 gate",(fast[5].launch)(fast[5].kernel,2304u32.div_ceil(16),
                    slots as u32,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            } else if let Some([group,k,_])=tiles {
                lists=self.scratch_buffer(&mut scratch.group_slots,experts*(slots+1)*4)?.raw;
                let mut ids=indices;
                let mut ns=i32::try_from(slots)?;
                let mut args=[ptr::from_mut(&mut ids).cast(),ptr::from_mut(&mut lists).cast(),ptr::from_mut(&mut ns).cast()];
                unsafe {status("group Q5 slots",(group.launch)(group.kernel,experts as u32,1,1,32,1,1,0,
                    step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                self.launch_tiled_expert(k,[gate.raw,x,lists,raw],[2304,9,2632,ns,8],experts as u32)?;
            } else {
                self.launch_expert_rows(self.expert_q5_gate.as_ref().ok_or("missing Gate kernel")?,gate.raw,x,indices,raw,2304,9,2632,slots)?;
            }
            let mut q8=self.scratch_buffer(&mut scratch.batch_input,slots*1224)?.raw;
            let mut hidden=if verify.is_some(){self.scratch_buffer(&mut scratch.resident_hidden,slots*1152*4)?.raw}else{ptr::null_mut()};
            let mut args=[&mut raw,&mut scale,&mut q8,&mut hidden].map(|p|ptr::from_mut(p).cast());
            unsafe {status("SiTU Q8",(situ.launch)(situ.kernel,9,slots as u32,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            if let Some((h,p))=verify {
                self.finish_projection(hidden,h)?;
                unsafe {status("verify SiTU Q8 blocks",self.copy_counted(p.as_mut_ptr().cast(),q8,p.len(),2))?;}
            }
            let mut y=self.scratch_buffer(&mut scratch.output,slots*2304*4)?.raw;
            if let Some(fast) = fast_q5 {
                let mut bufs=[down.raw,q8,lists,y];
                let mut dims=[2304i32,36i32,1224i32];
                let mut args=[ptr::null_mut();7];
                args[..4].copy_from_slice(&bufs.each_mut().map(|p|ptr::from_mut(p).cast()));
                args[4..].copy_from_slice(&dims.each_mut().map(|p|ptr::from_mut(p).cast()));
                unsafe {status("compact Q8 down",(fast[6].launch)(fast[6].kernel,2304u32.div_ceil(16),
                    slots as u32,1,128,1,1,0,step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
            } else if let Some([_,_,k])=tiles {
                self.launch_tiled_expert(k,[down.raw,q8,lists,y],[2304,36,1224,slots as i32,8],experts as u32)?;
            } else {
                self.launch_expert_rows(self.expert_q8_down.as_ref().ok_or("missing Down kernel")?,down.raw,q8,indices,y,2304,36,1224,slots)?;
            }
            if let Some((ring, first)) = ring {
                let mix = self.expert_mix.as_ref().ok_or("missing expert mix kernel")?;
                let mut dst = self.ffn_ring_slot(ring,first,slots/8)?;
                let mut args = [&mut y,&mut scale,&mut dst].map(|p|ptr::from_mut(p).cast());
                unsafe {status("prefill expert mix", (mix.launch)(mix.kernel,18,(slots/8) as u32,1,128,1,1,0,
                    step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))?;}
                return Ok(Vec::new());
            }
            let mut out=vec![0.;slots*2304];
            self.finish_projection(y,&mut out)?;
            Ok(out)
        })
    }

    pub(crate) fn shared_route_fp32(&self) -> bool { self.route_fp32_expand.is_some() }

    pub(crate) fn device_routing(&self) -> bool { self.route_modules.is_some() && self.shares_expert_input() }

    pub(crate) fn has_decode_experts(&self) -> bool {
        self.decode_experts.is_some() && self.route_modules.is_some() && self.resident_enabled() && self.has_prefill_weighted()
    }

    fn compat_inkling_kernels(&self) -> Result<&CompatInklingKernels> {
        if let Some(ck) = self.compat_quant.get() {
            return Ok(ck);
        }
        let image = self.capabilities.target.image(crate::hip_core::hip_images!("compat-quant"));
        if image.len() < 64 || &image[..4] != b"\x7fELF" {
            return Err("expected AMDGPU ELF for compat-quant".into());
        }
        unsafe {
            let load = self._hip.get::<unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32>(b"hipModuleLoadData")?;
            let get_fn = self._hip.get::<unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32>(b"hipModuleGetFunction")?;
            let unload = *self._hip.get::<Free>(b"hipModuleUnload")?;
            let launch = *self._hip.get::<ModuleLaunch>(b"hipModuleLaunchKernel")?;
            let mut module = ptr::null_mut();
            status("hipModuleLoadData(compat-quant)", load(&mut module, image.as_ptr().cast()))?;
            let resolve = |sym: &CStr| -> Result<*mut c_void> {
                let mut f = ptr::null_mut();
                if let Err(e) = status("hipModuleGetFunction", get_fn(&mut f, module, sym.as_ptr())) {
                    (unload)(module);
                    return Err(e);
                }
                Ok(f)
            };
            let ck = CompatInklingKernels {
                pack_q81: resolve(c"compat_pack_q81")?,
                moe_any: resolve(c"compat_moe_any")?,
                situ_pack_q81: resolve(c"compat_situ_pack_q81")?,
                moe_merge_add: resolve(c"compat_moe_merge_add")?,
                module,
                unload,
                launch,
            };
            let _ = self.compat_quant.set(ck);
        }
        Ok(self.compat_quant.get().unwrap())
    }

    pub(crate) fn compat_moe_step(
        &self,
        gate_w: &[u8],
        gate_fmt: i32,
        down_w: &[u8],
        down_fmt: i32,
        x: &[f32],
        ids: &[usize],
        gate_scales: &[f32],
        down_probs: &[f32],
    ) -> Result<Option<Vec<f32>>> {
        if x.len() != 2304 || ids.len() != 8 || gate_scales.len() != 8 || down_probs.len() != 8 {
            return Ok(None);
        }
        let Ok(gate_view) = self.resident_view(gate_w) else { return Ok(None); };
        let Ok(down_view) = self.resident_view(down_w) else { return Ok(None); };
        let ck = self.compat_inkling_kernels()?;
        let mut gate_ptr = gate_view.raw;
        let mut down_ptr = down_view.raw;
        let mut gate_fmt_i = gate_fmt;
        let mut down_fmt_i = down_fmt;
        let mut gate_stride = i32::try_from(gate_w.len() / 128)?;
        let mut down_stride = i32::try_from(down_w.len() / 128)?;
        let ids_i32: [i32; 8] = std::array::from_fn(|i| ids[i] as i32);
        let out = self.with_expert_scratch(|s| {
            // Stage x[2304] + ids[8] + gate_scales[8] + down_probs[8] in one contiguous H2D copy.
            let x_bytes = 2304 * 4;
            let ids_off = x_bytes;
            let gs_off = ids_off + 8 * 4;
            let dp_off = gs_off + 8 * 4;
            let xq8_off = dp_off + 8 * 4;
            let xq8_bytes = (2304 / 32) * 40;
            s.batch_staging.clear();
            unsafe {
                s.batch_staging.extend_from_slice(std::slice::from_raw_parts(x.as_ptr().cast(), x_bytes));
                s.batch_staging.extend_from_slice(std::slice::from_raw_parts(ids_i32.as_ptr().cast(), 8 * 4));
                s.batch_staging.extend_from_slice(std::slice::from_raw_parts(gate_scales.as_ptr().cast(), 8 * 4));
                s.batch_staging.extend_from_slice(std::slice::from_raw_parts(down_probs.as_ptr().cast(), 8 * 4));
            }
            let base = self.scratch_buffer(&mut s.activation, xq8_off + xq8_bytes)?.raw;
            unsafe {
                status("compat_moe H2D", self.copy_counted(base, s.batch_staging.as_ptr().cast(), s.batch_staging.len(), 1))?;
            }
            let mut x_dev = base;
            let mut ids_dev: *mut c_void = unsafe { base.cast::<u8>().add(ids_off).cast() };
            let mut gs_dev: *mut c_void = unsafe { base.cast::<u8>().add(gs_off).cast() };
            let mut dp_dev: *mut c_void = unsafe { base.cast::<u8>().add(dp_off).cast() };
            let mut xq8_dev: *mut c_void = unsafe { base.cast::<u8>().add(xq8_off).cast() };
            let mut raw = self.scratch_buffer(&mut s.resident_raw, 8 * 2304 * 4)?.raw;
            let mut hidden_q8 = self.scratch_buffer(&mut s.resident_hidden, 8 * (1152 / 32) * 40)?.raw;
            let mut out_dev = self.scratch_buffer(&mut s.output, 2304 * 4)?.raw;
            let mut null_ptr: *mut c_void = ptr::null_mut();
            let mut d2304 = 2304i32;
            let mut d1152 = 1152i32;
            let mut zero = 0i32;
            let mut one = 1i32;
            let mut eight = 8i32;
            unsafe {
                let mut a1: [*mut c_void; 3] = [
                    ptr::from_mut(&mut x_dev).cast(),
                    ptr::from_mut(&mut xq8_dev).cast(),
                    ptr::from_mut(&mut d2304).cast(),
                ];
                status("compat_pack_q81", (ck.launch)(ck.pack_q81, 9, 1, 1, 256, 1, 1, 0, ptr::null_mut(), a1.as_mut_ptr(), ptr::null_mut()))?;

                let mut a2: [*mut c_void; 9] = [
                    ptr::from_mut(&mut gate_ptr).cast(),
                    ptr::from_mut(&mut gate_fmt_i).cast(),
                    ptr::from_mut(&mut xq8_dev).cast(),
                    ptr::from_mut(&mut raw).cast(),
                    ptr::from_mut(&mut d2304).cast(),
                    ptr::from_mut(&mut d2304).cast(),
                    ptr::from_mut(&mut ids_dev).cast(),
                    ptr::from_mut(&mut zero).cast(),
                    ptr::from_mut(&mut gate_stride).cast(),
                ];
                status("compat_moe_any(gate_up)", (ck.launch)(ck.moe_any, 576, 1, 8, 128, 1, 1, 0, ptr::null_mut(), a2.as_mut_ptr(), ptr::null_mut()))?;

                let mut a3: [*mut c_void; 4] = [
                    ptr::from_mut(&mut raw).cast(),
                    ptr::from_mut(&mut gs_dev).cast(),
                    ptr::from_mut(&mut hidden_q8).cast(),
                    ptr::from_mut(&mut d1152).cast(),
                ];
                status("compat_situ_pack_q81", (ck.launch)(ck.situ_pack_q81, 5, 8, 1, 256, 1, 1, 0, ptr::null_mut(), a3.as_mut_ptr(), ptr::null_mut()))?;

                let mut a4: [*mut c_void; 9] = [
                    ptr::from_mut(&mut down_ptr).cast(),
                    ptr::from_mut(&mut down_fmt_i).cast(),
                    ptr::from_mut(&mut hidden_q8).cast(),
                    ptr::from_mut(&mut raw).cast(),
                    ptr::from_mut(&mut d1152).cast(),
                    ptr::from_mut(&mut d2304).cast(),
                    ptr::from_mut(&mut ids_dev).cast(),
                    ptr::from_mut(&mut one).cast(),
                    ptr::from_mut(&mut down_stride).cast(),
                ];
                status("compat_moe_any(down)", (ck.launch)(ck.moe_any, 576, 1, 8, 128, 1, 1, 0, ptr::null_mut(), a4.as_mut_ptr(), ptr::null_mut()))?;

                let mut a5: [*mut c_void; 6] = [
                    ptr::from_mut(&mut out_dev).cast(),
                    ptr::from_mut(&mut null_ptr).cast(),
                    ptr::from_mut(&mut raw).cast(),
                    ptr::from_mut(&mut dp_dev).cast(),
                    ptr::from_mut(&mut d2304).cast(),
                    ptr::from_mut(&mut eight).cast(),
                ];
                status("compat_moe_merge_add", (ck.launch)(ck.moe_merge_add, 9, 1, 1, 256, 1, 1, 0, ptr::null_mut(), a5.as_mut_ptr(), ptr::null_mut()))?;
            }
            let mut output = vec![0f32; 2304];
            self.finish_projection(out_dev, &mut output)?;
            Ok(output)
        })?;
        Ok(Some(out))
    }

    pub(crate) fn has_decode_q5(&self) -> bool {
        self.expert_q5_gate.is_some() && self.expert_situ_q8.is_some() && self.expert_q8_down.is_some()
    }

    pub(crate) fn decode_q5_experts(&self, weights: [&[u8]; 3], input: &[f32], packed: &[u64],
        bias: &[f32], tables: [Option<&[f32]>; 2], expected: Option<&[(usize, f32)]>) -> Result<Vec<f32>> {
        self.run_decode_q5(weights,DecodeQ5Input::Host(input,packed),bias,tables,expected)
    }

    fn run_decode_q5(&self, weights: [&[u8]; 3], input: DecodeQ5Input,
        bias: &[f32], tables: [Option<&[f32]>; 2], expected: Option<&[(usize, f32)]>) -> Result<Vec<f32>> {
        if bias.len() != 128 || tables.iter().flatten().any(|s| s.len()!=128)
            || weights.iter().map(|w|w.len()).ne([128*2304*4,128*2304*9*176,128*2304*36*34]) {
            return Err("invalid width-one Q5_K/Q8_0 expert dimensions".into());
        }
        let [route, mix, _] = self.decode_experts.as_ref().ok_or("missing decode expert modules")?;
        let scores_kernel = &self.route_modules.as_ref().ok_or("missing router")?[0];
        let mut router = self.resident_view(weights[0])?.raw;
        let gate = self.resident_view(weights[1])?.raw;
        let down = self.resident_view(weights[2])?.raw;
        let mut bias = self.resident_view(bias)?.raw;
        let table = |t: Option<&[f32]>| -> Result<*mut c_void> {
            Ok(match t { Some(s) => self.resident_view(s)?.raw, None => ptr::null_mut() })
        };
        let mut gs = table(tables[0])?;
        let mut ds = table(tables[1])?;
        self.with_expert_scratch(|s| {
            let (mut x, mut q, destination) = match input {
                DecodeQ5Input::Host(input, packed) => {
                    if input.len()!=2304 || packed.len()!=329 { return Err("invalid decode Q5 input".into()); }
                    s.batch_staging.clear();
                    unsafe {
                        s.batch_staging.extend_from_slice(std::slice::from_raw_parts(input.as_ptr().cast(), size_of_val(input)));
                        s.batch_staging.extend_from_slice(std::slice::from_raw_parts(packed.as_ptr().cast(), size_of_val(packed)));
                    }
                    let x = self.upload_scratch(&mut s.activation, &s.batch_staging)?;
                    (x, x.cast::<u8>().wrapping_add(size_of_val(input)).cast(), None)
                }
                DecodeQ5Input::Joined { normalized, pack, destination } => {
                    let packed = self.scratch_buffer(&mut s.activation,2632)?.raw;
                    (normalized, packed, Some((pack,destination)))
                }
            };
            let mut scores = self.scratch_buffer(&mut s.route_scores, 128*4)?.raw;
            let mut ids = self.scratch_buffer(&mut s.resident_gates, 8*4)?.raw;
            let mut scales = self.scratch_buffer(&mut s.resident_scales, 24*4)?.raw;
            let mut raw = self.scratch_buffer(&mut s.resident_raw, 8*2304*4)?.raw;
            let mut hidden = self.scratch_buffer(&mut s.resident_hidden, 8*1224)?.raw;
            let mut out = match destination {
                Some((_,dst)) => dst,
                None => self.scratch_buffer(&mut s.output,2304*4)?.raw,
            };
            let mut none: *mut c_void = ptr::null_mut();
            let launch = |label, k: &KernelModule, grid, block, args: &mut [*mut c_void]| {
                decode_trace::module(k,label,grid,block,0,args)
            };
            self.start_decode_event()?;
            if let Some((pack,_)) = destination {
                launch("Q5 pack", pack,[9,1],256,&mut [&mut x,&mut q].map(|p|ptr::from_mut(p).cast()))?;
            }
            if let Some(k) = self.decode_attention.as_ref().and_then(|d| d.d2_fast.as_ref()).map(|f| &f.route_scores) {
                launch("d2 Q5 route scores", k, [128,1], 32, &mut [&mut router,&mut x,&mut scores].map(|p|ptr::from_mut(p).cast()))?;
            } else {
                launch("Q5 route scores", scores_kernel, [32,1], 128, &mut [&mut router,&mut x,&mut scores].map(|p|ptr::from_mut(p).cast()))?;
            }
            launch("Q5 route", route, [1,1], 128, &mut [&mut scores,&mut bias,&mut gs,&mut ds,&mut ids,&mut scales].map(|p|ptr::from_mut(p).cast()))?;
            if let Some(expected) = expected {
                let mut actual_ids = [0i32; 8];
                let mut probs = [0f32; 8];
                unsafe { status("verify Q5 route", self.copy_counted(actual_ids.as_mut_ptr().cast(), ids, 32, 2))?; }
                self.finish_projection(scales.cast::<f32>().wrapping_add(16).cast(), &mut probs)?;
                if expected.len()!=8 || expected.iter().enumerate().any(|(j,&(i,p))| actual_ids[j]!=i as i32 || probs[j].to_bits()!=p.to_bits()) {
                    return Err("decode Q5 routing mismatch".into());
                }
            }
            self.launch_expert_rows(self.expert_q5_gate.as_ref().ok_or("missing Q5 gate")?,gate,q,ids,raw,2304,9,2632,8)?;
            launch("Q5 SiTU", self.expert_situ_q8.as_ref().ok_or("missing SiTU")?, [9,8], 128,
                &mut [&mut raw,&mut scales,&mut hidden,&mut none].map(|p|ptr::from_mut(p).cast()))?;
            if self.verify_decode_experts { self.capture_down_input(hidden, 8 * 1224)?; }
            if let Some(k) = destination.and_then(|_|self.decode_attention.as_ref()?.expert_q8_rows.as_ref()) {
                let mut down_ptr = down;
                let args = [&mut down_ptr,&mut hidden,&mut ids,&mut raw]
                    .map(|p|ptr::from_mut(p).cast());
                let (mut rows,mut blocks,mut pitch) = (2304i32,36i32,1224i32);
                let mut params = [args[0],args[1],args[2],args[3],ptr::from_mut(&mut rows).cast(),
                    ptr::from_mut(&mut blocks).cast(),ptr::from_mut(&mut pitch).cast()];
                decode_trace::module(k,"Q8_0 Down",[(rows as u32).div_ceil(4),8],128,0,&mut params)?;
            } else {
                self.launch_expert_rows(self.expert_q8_down.as_ref().ok_or("missing Q8 Down")?,down,hidden,ids,raw,2304,36,1224,8)?;
            }
            launch("Q5 mix", mix, [18,1], 128, &mut [&mut raw,&mut scales,&mut out].map(|p|ptr::from_mut(p).cast()))?;
            self.end_decode_event(1)?;
            if destination.is_some() { return Ok(Vec::new()); }
            let mut output = vec![0.; 2304];
            self.finish_projection(out, &mut output)?;
            Ok(output)
        })
    }

    pub(crate) fn routed_experts(&self, weights:[&[u8];3], bias:&[f32], scales:[Option<&[f32]>;2],
        input:&[f32], half:Option<&[u16]>, expected:Option<&[(usize,f32)]>, device:Option<&ResidentFfn>, validated_tile4: bool, output_ring:Option<ExpertOutput<'_>>, profile:Option<&hip_events::BatchProfile>) -> Result<Vec<f32>> {
        let tokens=device.map_or(input.len()/2304, |batch| batch.tokens);
        let slots=tokens*8;
        let strides=[2304*4,2304*2304/64*36,2304*1152/64*36];
        let width_one = tokens == 1 && (device.is_none() || matches!(output_ring,Some(ExpertOutput::Row(..))));
        let d2_half_gate = width_one && device.is_some() && !self.verify_decode_experts
            && self.decode_attention.as_ref().is_some_and(|p| p.d2_fast.is_some());
        let decode_expand = self.decode_experts.as_ref().filter(|_| width_one && !d2_half_gate).map(|k| &k[2]);
        let shared = decode_expand.is_some() || self.shared_route_fp32();
        if !(1..=MAX_PREFILL_BATCH).contains(&tokens) || ((device.is_none() || !input.is_empty()) && input.len()!=tokens*2304) ||
            half.is_some_and(|h|h.len()!=input.len()) || (device.is_none() && !shared && half.is_none()) || bias.len()!=128 || scales.iter().flatten().any(|s|s.len()!=128) ||
            weights.iter().zip(strides).any(|(w,n)|w.len()!=128*n) { return Err("invalid device route dimensions".into()); }
        let [scores_kernel,route_kernel]=self.route_modules.as_ref().ok_or("missing route kernels")?;
        let mut router=self.resident_view(weights[0])?.raw;
        let experts=bias.len();
        let mut gate=self.resident_view(weights[1])?.raw;
        let mut down=self.resident_view(weights[2])?.raw;
        let mut bias=self.resident_view(bias)?.raw;
        let lookup=|s:Option<&[f32]>| -> Result<*mut c_void> {
            Ok(match s {Some(v)=>self.resident_view(v)?.raw,None=>ptr::null_mut()})
        };
        let mut gs=lookup(scales[0])?;
        let mut ds=lookup(scales[1])?;
        self.with_expert_scratch(|scratch| {
            let (mut x,expert_source)=if let Some(device)=device {
                let x=device.normalized.as_ref().ok_or("missing normalized FFN input")?.raw;
                let h=device.half.as_ref().ok_or("missing FP16 FFN input")?.raw;
                if !input.is_empty() {
                    let mut actual=vec![0.;input.len()];
                    self.finish_projection(x,&mut actual)?;
                    if let Some(i)=actual.iter().zip(input).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                        return Err(format!("normalized FFN component {i}: GPU {:08x}, CPU {:08x}",actual[i].to_bits(),input[i].to_bits()).into());
                    }
                }
                (x, if decode_expand.is_some() { x } else { h })
            } else {
                let raw_input=self.scratch_buffer(&mut scratch.activation,size_of_val(input))?;
                let host_half=half.filter(|_|!shared);
                let expert_input=host_half.map(|h| self.scratch_buffer(&mut scratch.batch_input,size_of_val(h))).transpose()?;
                let started=self.expert_seen.as_ref().map(|_|std::time::Instant::now());
                self.copy_to_device(raw_input,input)?;
                if let Some((buffer,values))=expert_input.as_deref().zip(host_half) { self.copy_to_device(buffer,values)?; }
                if let Some(start)=started {
                    let mut transfers=self.expert_transfers.borrow_mut();
                    transfers.input_seconds+=start.elapsed().as_secs_f64();
                    transfers.input_calls+=1+u64::from(host_half.is_some());
                    transfers.input_bytes+=(size_of_val(input)+host_half.map_or(0,size_of_val)) as u64;
                }
                (raw_input.raw,expert_input.map_or(raw_input.raw,|b|b.raw))
            };
            let mut scores=self.scratch_buffer(&mut scratch.route_scores,tokens*128*4)?.raw;
            let mut g=self.scratch_buffer(&mut scratch.resident_gates,slots*size_of::<ExpertMatrix>())?.raw;
            let mut d=self.scratch_buffer(&mut scratch.resident_down,slots*size_of::<ExpertMatrix>())?.raw;
            let mut coef=self.scratch_buffer(&mut scratch.resident_scales,slots*8)?.raw;
            let mut args=[ptr::from_mut(&mut router).cast(),ptr::from_mut(&mut x).cast(),ptr::from_mut(&mut scores).cast()];
            self.start_decode_event()?;
            if let Some(fast) = self.verify_stage_fast.as_ref().filter(|_| matches!(tokens, 7 | 8)) {
                let k = &fast[if tokens == 7 { 2 } else { 3 }];
                decode_trace::module(k,"verify route scores",[128,2],32,0,&mut args)?;
            } else if let Some(k) = self.decode_attention.as_ref().and_then(|d| d.d2_fast.as_ref()).filter(|_| tokens == 1).map(|f| &f.route_scores) {
                decode_trace::module(k,"d2 route scores",[128,1],32,0,&mut args)?;
            } else {
                decode_trace::module(scores_kernel,"route scores",[32,tokens as u32],128,0,&mut args)?;
            }
            let mut args=[&mut scores,&mut bias,&mut gate,&mut down,&mut gs,&mut ds,&mut g,&mut d,&mut coef]
                .map(|p|ptr::from_mut(p).cast());
            decode_trace::module(route_kernel,"route experts",[tokens as u32,1],128,0,&mut args)?;
            if let Some(expected)=expected {
                let mut matrices=vec![ExpertMatrix::default();slots];
                let mut probs=vec![0.;slots];
                unsafe { status("verify route ids",self.copy_counted(matrices.as_mut_ptr().cast(),g,slots*size_of::<ExpertMatrix>(),2))?; }
                self.finish_projection(coef.cast::<f32>().wrapping_add(slots).cast(),&mut probs)?;
                for ((m,p),&(id,reference)) in matrices.iter().zip(probs).zip(expected) {
                    if m.data!=gate.cast::<u8>().wrapping_add(id*strides[1]) || p.to_bits()!=reference.to_bits() {
                        return Err(format!("route mismatch: expected id={id} coefficient={reference:?} got {p:?}").into());
                    }
                }
            }
            if let Some(timer) = profile { timer.mark("nvfp4_route")?; }
            self.run_resident_experts(scratch,tokens,g,d,coef,expert_source,None,((self.force_expert_gate_tile4 || validated_tile4) &&
                (tokens >= 4 || (tokens>=2 && self.batch_down.is_some()))).then_some((gate,down,experts)),
                decode_expand.or(self.route_fp32_expand.as_ref().filter(|_|device.is_none())),half.filter(|_| device.is_some() || (expected.is_some() && shared)),output_ring,profile)
        })
    }

    pub(crate) fn nvfp4_batch(
        &self,
        model: u64,
        rows: usize,
        cols: usize,
        weights: &[&[u8]],
        x: &[u16],
        operation: Nvfp4Batch<'_>,
    ) -> Result<Vec<f32>> {
        let weight_bytes = rows
            .checked_mul(cols / 64 * 36)
            .ok_or("NVFP4 size overflow")?;
        let slots = weights.len();
        if rows == 0
            || cols == 0
            || cols % 64 != 0
            || slots == 0
            || slots > EXPERT_IDS.len() * MAX_PREFILL_BATCH
            || (slots > EXPERT_IDS.len() && !matches!(operation, Nvfp4Batch::Projection | Nvfp4Batch::PrefillWeighted(_)))
            || weights.iter().any(|weight| weight.len() != weight_bytes)
        {
            return Err("invalid NVFP4 matrix dimensions".into());
        }
        let rows_i32 = i32::try_from(rows)?;
        let cols_i32 = i32::try_from(cols)?;
        let stride = if x.len() == cols {
            0
        } else if Some(x.len()) == cols.checked_mul(slots) {
            cols_i32
        } else {
            return Err("invalid NVFP4 activation dimensions".into());
        };
        let output_len = match operation {
            Nvfp4Batch::PrefillWeighted(pairs) => {
                if pairs.len() != slots || slots <= 8 || slots % 8 != 0 || stride != cols_i32 {
                    return Err("invalid batched weighted Down dimensions".into());
                }
                rows.checked_mul(slots / 8).ok_or("Down output size overflow")?
            }
            Nvfp4Batch::WeightedDown(pairs) if pairs.len() == slots => rows,
            Nvfp4Batch::WeightedDown(_) => {
                return Err("invalid NVFP4 scale and router weights".into());
            }
            Nvfp4Batch::GateUp(scales) => {
                if scales.len() != slots || rows % 2 != 0 || stride != 0 {
                    return Err("invalid fused NVFP4 Gate+Up dimensions".into());
                }
                (rows / 2)
                    .checked_mul(slots)
                    .ok_or("NVFP4 output size overflow")?
            }
            Nvfp4Batch::Projection => rows
                .checked_mul(slots)
                .ok_or("NVFP4 output size overflow")?,
        };
        let buffers = weights
            .iter()
            .map(|weight| self.cached_weights(model, weight, true))
            .collect::<Result<Vec<_>>>()?;
        // Hold every selected allocation until the kernel and output copy finish.
        let mut header = ExpertBatchHeader::default();
        let mut multi_bank = Vec::new();
        for (slot, buffer) in buffers.iter().enumerate() {
            let mut matrix = ExpertMatrix {
                data: buffer.raw.cast(),
                scales: ptr::null(),
                row_step: 1,
                scale: 1.,
            };
            match operation {
                Nvfp4Batch::Projection => {}
                Nvfp4Batch::PrefillWeighted(pairs) => matrix.scale = pairs[slot].0,
                Nvfp4Batch::WeightedDown(pairs) => {
                    matrix.scale = pairs[slot].0;
                    header.router[slot] = pairs[slot].1;
                }
                Nvfp4Batch::GateUp(scales) => {
                    matrix.scale = scales[slot];
                    // The packed tensor contains all Gate rows followed by all Up rows.
                    header.up_bank[slot] = ExpertMatrix {
                        data: matrix.data.wrapping_add(weight_bytes / 2),
                        ..matrix
                    };
                }
            }
            if slots <= EXPERT_IDS.len() {
                header.bank[slot] = matrix;
            } else {
                multi_bank.push(matrix);
            }
        }
        self.with_expert_scratch(|scratch| {
            let activation_offset = if multi_bank.is_empty() {
                header.pack(x, &mut scratch.batch_staging);
                size_of::<ExpertBatchHeader>()
            } else {
                let bytes = size_of_val(multi_bank.as_slice());
                let staging = &mut scratch.batch_staging;
                staging.resize(bytes + size_of_val(x), 0);
                // ExpertMatrix is padding-free and holds device pointers kept alive by buffers.
                unsafe {
                    ptr::copy_nonoverlapping(multi_bank.as_ptr().cast::<u8>(), staging.as_mut_ptr(), bytes);
                    ptr::copy_nonoverlapping(x.as_ptr().cast::<u8>(), staging.as_mut_ptr().add(bytes), size_of_val(x));
                }
                if let Nvfp4Batch::PrefillWeighted(pairs) = operation {
                    for &(_, prob) in pairs {
                        staging.extend_from_slice(&prob.to_ne_bytes());
                    }
                }
                bytes
            };
            let input = self
                .upload_scratch(&mut scratch.batch_input, &scratch.batch_staging)?
                .cast::<u8>();
            let bank = input.wrapping_add(offset_of!(ExpertBatchHeader, bank));
            let input_bytes = size_of_val(x);
            let x = input.wrapping_add(activation_offset);
            if scratch.ids.is_none() {
                let ids: Vec<i32> = (0..8 * self.prefill_width as i32).collect();
                scratch.ids = Some(self.upload(&ids)?);
            }
            let ids = scratch
                .ids
                .as_ref()
                .expect("expert ID buffer allocated")
                .raw;
            let mut output = vec![f32::NAN; output_len];
            // Each projection overwrites its entire output, including the final partial block.
            let y = self.scratch_buffer(&mut scratch.output, size_of_val(output.as_slice()))?.raw;
            self.start_decode_event()?;
            match operation {
                Nvfp4Batch::PrefillWeighted(_) => {
                    let module = self.prefill_weighted.as_ref().ok_or("prefill weighted Down unavailable")?;
                    let mut matrices = bank;
                    let mut activations = x;
                    let mut router = x.wrapping_add(input_bytes);
                    let mut dest = y;
                    let mut columns = cols_i32;
                    let mut args = [
                        ptr::from_mut(&mut matrices).cast(),
                        ptr::from_mut(&mut activations).cast(),
                        ptr::from_mut(&mut router).cast(),
                        ptr::from_mut(&mut dest).cast(),
                        ptr::from_mut(&mut columns).cast(),
                    ];
                    unsafe {
                        status("inkling_prefill_weighted_down", (module.launch)(
                            module.kernel, rows_i32 as u32, (slots / 8) as u32, 1,
                            128, 1, 1, 0, step_graph::stream(), args.as_mut_ptr(), ptr::null_mut(),
                        ))?;
                    }
                }
                Nvfp4Batch::WeightedDown(_) => {
                    let kernel = self
                        .weighted_down
                        .ok_or("NVFP4 weighted Down unavailable")?;
                    let router = input.wrapping_add(offset_of!(ExpertBatchHeader, router));
                    unsafe {
                        status(
                            "nvfp4_weighted_down",
                            kernel(
                                bank.cast(),
                                ids.cast(),
                                rows_i32,
                                cols_i32,
                                slots as i32,
                                x.cast(),
                                stride,
                                router.cast(),
                                y.cast(),
                                ptr::null_mut(),
                            ),
                        )?;
                    }
                }
                Nvfp4Batch::GateUp(_) => {
                    let kernel = self
                        .fused_gate_up
                        .ok_or("NVFP4 fused Gate+Up unavailable")?;
                    let up = input.wrapping_add(offset_of!(ExpertBatchHeader, up_bank));
                    const SITU: i32 = 1;
                    unsafe {
                        status(
                            "nvfp4_gate_up",
                            kernel(
                                bank.cast(),
                                up.cast(),
                                ids.cast(),
                                rows_i32 / 2,
                                cols_i32,
                                slots as i32,
                                x.cast(),
                                SITU,
                                4.,
                                25.,
                                y.cast(),
                                ptr::null_mut(),
                            ),
                        )?;
                    }
                }
                Nvfp4Batch::Projection => unsafe {
                    let kernel = self.nvfp4_lib()?.get::<Expert>(b"nvfp4_expert_gemv")?;
                    status(
                        "nvfp4_expert_gemv",
                        kernel(
                            bank.cast(),
                            ids.cast(),
                            rows_i32,
                            cols_i32,
                            slots as i32,
                            x.cast(),
                            stride,
                            y.cast(),
                            ptr::null_mut(),
                        ),
                    )?;
                },
            }
            self.end_decode_event(1)?;
            self.finish_projection(y, &mut output)?;
            Ok(output)
        })
    }

    fn mxfp4(&self, rows: i32, weights: &[u8], x: &[u16]) -> Result<Vec<f32>> {
        let cols = i32::try_from(x.len())?;
        if rows <= 0 || cols == 0 || cols % 32 != 0 ||
            weights.len() != rows as usize * (x.len() / 32) * 17 {
            return Err("Invalid MXFP4 dimensions".into());
        }
        let weights = self.upload(weights)?;
        let x = self.upload(x)?;
        let mut output = vec![f32::NAN; rows as usize];
        let y = self.upload(&output)?;
        // GGUF MXFP4 = 39, stride 0 selects packed rows. Null selects the default stream.
        unsafe {
            let gemv = self.gemv.ok_or("rdna_gguf_gemv requires nvfp4_hip.dll")?;
            status("rdna_gguf_gemv", gemv(39, weights.raw.cast(), 0, rows, cols,
                x.raw.cast(), y.raw.cast(), ptr::null_mut()))?;
            status("hipDeviceSynchronize", (self.sync)())?;
            self.explicit_waits.set(self.explicit_waits.get() + 1);
            status("hipMemcpy D2H", self.copy_counted(output.as_mut_ptr().cast(), y.raw, size_of_val(output.as_slice()), 2))?;
        }
        Ok(output)
    }
}

// All consumer kernels and copies use the same default stream. Reuse therefore
// preserves submission order without forcing a device-wide wait on every drop.
struct Workspace {
    free: RefCell<Vec<(usize,usize)>>,
    backing: Buffer,
}
impl Workspace {
    fn take(self:&Rc<Self>,bytes:usize)->Option<Buffer> {
        let size=bytes.max(1).checked_next_multiple_of(256)?;
        let mut ranges=self.free.borrow_mut();
        let i=ranges.iter().position(|&(_,len)|len>=size)?;
        let (offset,len)=ranges[i];
        if len==size {ranges.remove(i);} else {ranges[i]=(offset+size,len-size);}
        Some(Buffer {raw:self.backing.raw.cast::<u8>().wrapping_add(offset).cast(),bytes,
            parent:None,free:self.backing.free,lease:Some((Rc::clone(self),offset,size))})
    }
    fn release(&self,mut offset:usize,mut size:usize) {
        let mut ranges=self.free.borrow_mut();
        let mut i=ranges.partition_point(|&(start,_)|start<offset);
        if i>0 && ranges[i-1].0+ranges[i-1].1==offset {
            i-=1; let left=ranges.remove(i); offset=left.0; size+=left.1;
        }
        if i<ranges.len() && offset+size==ranges[i].0 {size+=ranges.remove(i).1;}
        ranges.insert(i,(offset,size));
    }
}
#[derive(Clone,Copy,PartialEq)]
pub(crate) enum LogitsMode { LastArgmax, AllArgmax, LastLogits, AllLogits }
impl LogitsMode {
    pub(crate) fn logits(self)->bool {matches!(self,Self::LastLogits|Self::AllLogits)}
    fn last(self)->bool {matches!(self,Self::LastArgmax|Self::LastLogits)}
}

pub(crate) enum TokenOutputs { Ids(Vec<u32>), Logits(Vec<f32>) }

pub(crate) struct ForwardOutput {
    buffer: Buffer,
    mode: LogitsMode,
    tokens: usize,
    vocab: usize,
    copy_async: unsafe extern "C" fn(*mut c_void,*const c_void,usize,i32,*mut c_void)->i32,
    sync: unsafe extern "C" fn()->i32,
    pending: std::cell::Cell<bool>,
}

impl ForwardOutput {
    pub(crate) fn new(rt:&Runtime, mode:LogitsMode, tokens:usize, vocab:usize)->Result<Self> {
        if !(1..=16).contains(&tokens) || vocab==0 {return Err("invalid forward output shape".into());}
        let rows=if mode.last() {1} else {tokens};
        let cols=if mode.logits() {vocab} else {1};
        let bytes=rows.checked_mul(cols).and_then(|n|n.checked_mul(4)).ok_or("forward output size overflow")?;
        Ok(Self {buffer:rt.allocate(bytes)?,mode,tokens,vocab,copy_async:unsafe{*rt._hip.get(b"hipMemcpyAsync")?},
            sync:rt.sync,pending:Default::default()})
    }
    fn store(&self, row:usize, src:*mut c_void)->Result<()> {
        if row>=self.tokens {return Err("invalid candidate row".into());}
        if self.mode.last() && row+1<self.tokens {return Ok(());}
        let index=if self.mode.last() {0} else {row};
        let bytes=if self.mode.logits() {4*self.vocab} else {4};
        let dst=self.buffer.raw.cast::<u8>().wrapping_add(index*bytes).cast();
        unsafe {status("retain candidate output",(self.copy_async)(dst,src,bytes,3,ptr::null_mut()))?;}
        self.pending.set(true);
        Ok(())
    }
    pub(crate) fn read(self,rt:&Runtime)->Result<TokenOutputs> {
        let output=if self.mode.logits() {
            let rows=if self.mode.last() {1} else {self.tokens};
            let mut values=vec![0.;rows*self.vocab];
            rt.finish_projection(self.buffer.raw,&mut values)?;
            TokenOutputs::Logits(values)
        } else {
            let mut ids=vec![u32::MAX;if self.mode.last() {1} else {self.tokens}];
            unsafe {status("read candidate IDs",rt.copy_counted(ids.as_mut_ptr().cast(),self.buffer.raw,ids.len()*4,2))?;}
            self.pending.set(false);
            if ids.iter().any(|&id|id as usize>=self.vocab){return Err("invalid candidate argmax".into());}
            TokenOutputs::Ids(ids)
        };
        self.pending.set(false);
        Ok(output)
    }
}
impl Drop for ForwardOutput {
    fn drop(&mut self) {if self.pending.get(){unsafe{(self.sync)();}}}
}

struct Buffer {
    lease: Option<(Rc<Workspace>,usize,usize)>,
    parent: Option<Rc<Buffer>>,
    raw: *mut c_void,
    bytes: usize,
    free: Free,
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some((pool,offset,size))=self.lease.take() {pool.release(offset,size);return;}
        if self.parent.is_none() { unsafe { (self.free)(self.raw) }; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_reclaims_aligned_suballocations_in_any_drop_order() {
        unsafe extern "C" fn mock_free(_: *mut c_void) -> i32 { 0 }
        let backing=Buffer {lease:None,parent:None,raw:ptr::null_mut(),bytes:1024,free:mock_free};
        let pool=Rc::new(Workspace {free:RefCell::new(vec![(0,1024)]),backing});
        let first=pool.take(1).unwrap();
        let second=pool.take(257).unwrap();
        let last=pool.take(256).unwrap();
        assert!(pool.take(1).is_none());
        drop(second);
        assert!(pool.take(513).is_none());
        drop(first);
        let joined=pool.take(768).unwrap();
        drop(last);
        drop(joined);
        assert_eq!(&*pool.free.borrow(), &[(0,1024)]);
    }

    #[test]
    fn reuses_expert_buffers_and_reclaims_oldest_entries() {
        unsafe extern "C" fn mock_free(_: *mut c_void) -> i32 {
            0
        }
        let buffer = Rc::new(Buffer {
            lease: None,
            parent: None,
            raw: ptr::null_mut(),
            bytes: 4,
            free: mock_free,
        });
        let key = WeightKey {
            model: 1,
            address: 1,
            bytes: 4,
        };
        let older = WeightKey { address: 2, ..key };
        let mut cache = WeightCache {
            limit: 8,
            ..Default::default()
        };
        assert!(cache.make_room(key.bytes));
        cache.insert(key, Rc::clone(&buffer));
        cache.insert(older, Rc::clone(&buffer));

        assert!(cache.get(WeightKey { model: 2, ..key }).is_none());
        let in_flight = cache.get(key).unwrap();
        assert!(Rc::ptr_eq(&buffer, &in_flight));
        assert!(cache.make_room(4));
        assert!(cache.get(older).is_none());
        assert!(!cache.make_room(9));
        assert!(cache.evict_oldest());
        assert_eq!(cache.bytes, 0);
        assert!(Rc::ptr_eq(&buffer, &in_flight));
    }
}

fn compare(runtime: &Runtime, rows: i32, cols: usize) -> Result<Value> {
    // Each FP16 bit pattern is paired with its independently specified FP64 value.
    let inputs = [(0x3800, 0.5), (0xbc00, -1.0), (0x4200, 3.0), (0xb400, -0.25),
                  (0x3e00, 1.5), (0xc000, -2.0), (0x0000, 0.0)];
    let x: Vec<_> = (0..cols).map(|i| inputs[(i + i / 5) % inputs.len()]).collect();
    let mut packed = Vec::new();
    let mut reference = Vec::new();
    let mut row_magnitudes = Vec::new();
    let magnitudes = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    for row in 0..rows as usize {
        let mut sum = 0.;
        let mut magnitude = 0.;
        for block in 0..cols / 32 {
            let exponent = ((row + 2 * block) % 7) as i32 - 3;
            packed.push((127 + exponent) as u8);
            let mut payload = [0u8; 16];
            for i in 0..32 {
                let code = (i * 7 + i / 9 + row * 3 + block * 5) % 16;
                payload[i % 16] |= (code as u8) << (4 * (i / 16));
                let sign = if code >= 8 { -1. } else { 1. };
                let product = sign * magnitudes[code % 8] * 2f64.powi(exponent) * x[block * 32 + i].1;
                sum += product;
                magnitude += product.abs();
            }
            packed.extend(payload);
        }
        reference.push(sum);
        row_magnitudes.push(magnitude);
    }
    let bits: Vec<_> = x.iter().map(|&(bits, _)| bits).collect();
    let gpu = runtime.mxfp4(rows, &packed, &bits)?;
    // Use the same row-wise error bound as tests/gguf_gemv_gpu.hip.
    let mut max_abs_error = 0.0f64;
    let mut max_normalized_error = 0.0f64;
    for (row, (&actual, &expected)) in gpu.iter().zip(&reference).enumerate() {
        let error = (f64::from(actual) - expected).abs();
        if !actual.is_finite() || error > 4e-6 * row_magnitudes[row] {
            return Err(format!("{rows}x{cols}, row {row}: GPU {actual}, FP64 {expected}").into());
        }
        max_abs_error = max_abs_error.max(error);
        if row_magnitudes[row] > 0.0 {
            max_normalized_error = max_normalized_error.max(error / row_magnitudes[row]);
        }
    }
    Ok(json!({"rows":rows,"cols":cols,"gpu":gpu,"cpu_fp64":reference,"sum_abs_products":row_magnitudes,
              "max_abs_error":max_abs_error,"max_normalized_error":max_normalized_error}))
}

pub fn check(directory: &Path) -> Result<()> {
    let runtime = Runtime::load(directory)?;
    let cases = [(1, 32), (7, 96), (17, 1056)].into_iter()
        .map(|(rows, cols)| compare(&runtime, rows, cols)).collect::<Result<Vec<_>>>()?;
    println!("{}", serde_json::to_string_pretty(&json!({"device":runtime.device,"capabilities":runtime.capabilities,"abi":1,
        "kernel":"rdna_gguf_gemv","format":"MXFP4","cases":cases}))?);
    Ok(())
}
