pub(crate) use graph::DeviceVisit;
use graph::ResidentGraph;
use super::{Buffer, DeviceProjection, ExpertOutput, KernelModule, ResidentFfn, Result, Runtime, c_void, ptr, status};
use std::{borrow::Cow, cell::RefCell, collections::VecDeque};

const HEADS: usize = 24;
const WIDTH: usize = HEADS * 128;
const KV: usize = WIDTH / 3;
const MODEL: usize = 2304;
const PACKED_BYTES: usize = MODEL / 32 * 34;
const PACKED_STRIDE_BYTES: usize = 2464;
const PARAMS: usize = HEADS * 17;

pub(super) struct D2FastKernels {
    pub(super) ordered_mix: KernelModule,
    pub(super) mix_norm_pack: KernelModule,
    pub(super) mix_norm_half: KernelModule,
    pub(super) control_down_3ch: KernelModule,
    pub(super) control_gain_3ch: KernelModule,
    pub(super) attn_norm_pack_3ch: KernelModule,
    pub(super) relative_sink_clip: KernelModule,
    pub(super) q8_rows: KernelModule,
    pub(super) kv_q8_2in: KernelModule,
    pub(super) vocab_rows: KernelModule,
    pub(super) qk: KernelModule,
    pub(super) qk_graph: KernelModule,
    pub(super) bsv_gate_pack: KernelModule,
    pub(super) bsv_gate_pack_graph: KernelModule,
    pub(super) route_scores: KernelModule,
    pub(super) conv_params: KernelModule,
    pub(super) nvfp4_gate_situ_half: KernelModule,
}

#[derive(Default)]
struct History {
    prefix: Option<(Buffer, Buffer, usize)>,
    data: DeviceProjection,
    o_history: Option<Buffer>,
    cached_rows: Option<usize>,
    end: usize,
}

#[derive(Default)]
struct Storage {
    slots: Vec<History>,
    staging: Vec<u8>,
    work: Option<Buffer>,
    ffn: ResidentFfn,
}

#[derive(Default)]
pub(crate) struct LayerHistory {
    kv: DeviceProjection,
    raw_kv: Option<Buffer>,
    device_range: Option<std::ops::Range<usize>>,
    rows: Option<Buffer>,
    count: Option<usize>,
    next: usize,
}

impl LayerHistory {
    // The immutable prompt view owns the planar KV until decode returns.
    pub(crate) fn from_batch(rt:&Runtime,h:&mut super::BatchHistory,len:usize)->Result<(Self,super::PromptKv)> {
        if len!=h.values.uploaded || h.keys.raw.rows!=KV || h.o_ring.rows!=MODEL || h.ffn_ring.rows!=MODEL ||
            h.keys.clipped.is_none() || h.values.buffer.is_none() {return Err("invalid decode prefix".into());}
        let raw_kv=rt.allocate(8*KV*4)?;
        let rows=rt.allocate(8*MODEL*4)?;
        let seed=len.min(3);
        for (index,plane) in [&h.keys.raw,&h.raw_values,&h.o_ring,&h.ffn_ring].into_iter().enumerate() {
            let buffer=plane.buffer.as_ref().ok_or("missing accepted convolution rows")?;
            let (target,width)=if index<2 {(&raw_kv,KV)} else {(&rows,MODEL)};
            for pos in len-seed..len {
                let src=if index<2 {pos} else {pos%rt.conv_ring_rows()};
                let dst=(index%2)*4+pos%4;
                unsafe {status("seed decode convolution rows",rt.copy_counted(target.raw.cast::<f32>().add(dst*width).cast(),
                    buffer.raw.cast::<f32>().add(src*width).cast(),width*4,3))?;}
            }
        }
        Ok((Self{raw_kv:Some(raw_kv),rows:Some(rows),count:Some(seed),next:len%4,device_range:Some(len..len),..Default::default()},
            super::PromptKv{keys:h.keys.clipped.take().unwrap(),values:h.values.buffer.take().unwrap(),tokens:len,columns:KV}))
    }
    // Convert the D2 prefix and interleaved committed suffix to the planar
    // arrays consumed by resident prefill. Convolution needs just three raw rows.
    pub(crate) fn import_batch(&self, rt:&Runtime, prefix:Option<&super::PromptKv>,
        host:[&[Vec<f32>];2], tails:[&VecDeque<Vec<f32>>;4], capacity:usize)
        ->Result<(super::ResidentKeys,DeviceProjection,super::QkHistory,DeviceProjection,DeviceProjection)> {
        let len=host[0].len();
        let prefix_len=prefix.map_or(0,|p|p.tokens);
        let suffix=self.device_range.clone().unwrap_or(len..len);
        if len==0 || len>capacity || host[1].len()!=len || prefix_len>suffix.start || suffix.end!=len ||
            prefix.is_some_and(|p|p.columns!=KV) {return Err("incompatible decode history for batching".into());}
        let planar=||rt.allocate(capacity*KV*4);
        let keys=planar()?;
        let values=planar()?;
        for (channel,target) in [&keys,&values].into_iter().enumerate() {
            if let Some(p)=prefix {
                let src=[p.keys.raw,p.values.raw][channel];
                unsafe {status("retain planar prefix",rt.copy_counted(target.raw,src,p.tokens*KV*4,3))?;}
            }
            let slice=&host[channel][prefix_len..suffix.start];
            if !slice.is_empty() {
                if slice.iter().any(|r|r.len()!=KV) {return Err("missing committed host KV".into());}
                let flat=slice.concat();
                let dst=target.raw.cast::<f32>().wrapping_add(prefix_len*KV);
                unsafe {status("retain host KV",rt.copy_counted(dst.cast(),flat.as_ptr().cast(),flat.len()*4,1))?;}
            }
            if !suffix.is_empty() {
                type Copy2D=unsafe extern "C" fn(*mut c_void,usize,*const c_void,usize,usize,usize,i32)->i32;
                let src=self.kv.buffer.as_ref().ok_or("missing interleaved suffix")?.raw.cast::<f32>()
                    .wrapping_add((2*suffix.start+channel)*KV);
                let dst=target.raw.cast::<f32>().wrapping_add(suffix.start*KV);
                unsafe {let copy=rt._hip.get::<Copy2D>(b"hipMemcpy2D")?;
                    status("retain interleaved suffix",copy(dst.cast(),KV*4,src.cast(),2*KV*4,KV*4,suffix.len(),3))?;}
            }
        }
        let raw_k=planar()?;
        let raw_v=planar()?;
        let o=rt.allocate(rt.conv_ring_storage()*MODEL*4)?;
        let ffn=rt.allocate(rt.conv_ring_storage()*MODEL*4)?;
        for (channel,target) in [&raw_k,&raw_v,&o,&ffn].into_iter().enumerate() {
            let is_kv=channel<2;
            let width=if is_kv {KV} else {MODEL};
            for lag in 1..=len.min(3) {
                let pos=len-lag;
                let row=if is_kv {pos} else {pos%rt.conv_ring_rows()};
                let dst=target.raw.cast::<f32>().wrapping_add(row*width);
                let src=if is_kv && !suffix.is_empty() {
                    Some((self.raw_kv.as_ref().ok_or("missing decode KV tail")?,4*channel+pos%4))
                } else if !is_kv && self.count.is_some() {
                    Some((self.rows.as_ref().ok_or("missing decode convolution tail")?,4*(channel-2)+(self.next+4-lag)%4))
                } else {None};
                let (ptr,kind)=if let Some((buffer,index))=src {
                    (buffer.raw.cast::<f32>().wrapping_add(index*width).cast_const(),3)
                } else {
                    let history=tails[channel].get(lag-1).filter(|v|v.len()==width).ok_or("incomplete convolution tail")?;
                    (history.as_ptr(),1)
                };
                unsafe {status("retain convolution tail",rt.copy_counted(dst.cast(),ptr.cast(),width*4,kind))?;}
            }
        }
        let projection=|b,rows|DeviceProjection {buffer:Some(b),rows,..Default::default()};
        Ok((super::ResidentKeys{raw:projection(raw_k,KV),clipped:Some(keys),..Default::default()},
            projection(raw_v,KV),super::QkHistory{buffer:Some(values),uploaded:len},projection(o,MODEL),projection(ffn,MODEL)))
    }
    pub(crate) fn restore_kv(&mut self,rt:&Runtime,keys:&mut [Vec<f32>],values:&mut [Vec<f32>],
        k:&mut VecDeque<Vec<f32>>,v:&mut VecDeque<Vec<f32>>) -> Result<()> {
        let Some(range)=self.device_range.clone() else {return Ok(());};
        let src=self.kv.buffer.as_ref().ok_or("missing retained KV")?.raw.cast::<f32>();
        let raw=self.raw_kv.as_ref().ok_or("missing raw KV ring")?.raw.cast::<f32>();
        let mut suffix=vec![0.;range.len()*2*KV];
        rt.finish_projection(src.wrapping_add(range.start*2*KV).cast(),&mut suffix)?;
        for (i,row) in range.clone().zip(suffix.chunks_exact(2*KV)) {
            keys[i]=row[..KV].to_vec(); values[i]=row[KV..].to_vec();
        }
        for (channel,history) in [k,v].into_iter().enumerate() {
            history.clear();
            for lag in 1..=range.end.min(3) {
                let offset=(channel*4+(range.end-lag)%4)*KV;
                let mut row=vec![0.;KV];
                rt.finish_projection(raw.wrapping_add(offset).cast(),&mut row)?;
                history.push_back(row);
            }
        }
        self.device_range=None;
        Ok(())
    }
    pub(crate) fn restore(&mut self, rt: &Runtime, o: &mut VecDeque<Vec<f32>>, ffn: &mut VecDeque<Vec<f32>>) -> Result<()> {
        if let Some(count) = self.count {
            let base = self.rows.as_ref().ok_or("missing committed layer history")?.raw.cast::<f32>();
            for (j, target) in [o,ffn].into_iter().enumerate() {
                target.clear();
                for lag in 1..=count {
                    let mut row = vec![0.; MODEL];
                    let offset = (4*j + (self.next+4-lag)%4)*MODEL;
                    rt.finish_projection(base.wrapping_add(offset).cast(), &mut row)?;
                    target.push_back(row);
                }
            }
            self.count = None;
        }
        Ok(())
    }
    pub(crate) fn graph_binding(&self) -> Option<[usize;3]> {
        Some([self.kv.buffer.as_ref()?.raw as usize,self.raw_kv.as_ref()?.raw as usize,self.rows.as_ref()?.raw as usize])
    }
    pub(crate) fn graph_position(&self, pos: usize) -> Option<(usize,usize)> {
        self.device_range.as_ref().filter(|r|r.end==pos)?;
        Some((self.count?,self.next))
    }
    pub(crate) fn commit_replay(&mut self, end: usize) {
        self.device_range.as_mut().unwrap().end=end;
        self.count=Some((self.count.unwrap()+1).min(3));
        self.next=(self.next+1)%4;
    }
    pub(crate) fn active(&self) -> bool { self.count.is_some() }
}

pub(crate) struct AdjacentKv<'a> {
    pub dynamic: Option<[&'a [u8];2]>,
    pub weights: [&'a [u8];4],
    pub clip: Cow<'a,[f32]>,
    pub conv: [Cow<'a,[f32]>;2],
    pub seeds: [&'a VecDeque<Vec<f32>>;2],
}

pub(crate) struct DecodeFfn<'a> {
    pub(crate) device: Option<DeviceVisit>,
    pub(crate) kv: Option<AdjacentKv<'a>>,
    pub(crate) adjacent: Option<[Cow<'a,[f32]>;2]>,
    pub(crate) tail: Option<(&'a VecDeque<Vec<f32>>, Cow<'a,[f32]>)>,
    pub(crate) q5: bool,
    pub(crate) control: Option<(&'a [f32], [&'a [u8]; 3])>,
    pub(crate) past: &'a VecDeque<Vec<f32>>,
    pub(crate) blocks: &'a [Vec<f32>],
    pub(crate) residual: Option<&'a [f32]>,
    pub(crate) conv: Cow<'a, [f32]>,
    pub(crate) query: Cow<'a, [f32]>,
    pub(crate) norm: Cow<'a, [f32]>,
    pub(crate) weights: [&'a [u8]; 3],
    pub(crate) bias: Cow<'a, [f32]>,
    pub(crate) scales: [Option<Cow<'a, [f32]>>; 2],
}

#[derive(Clone, Copy, Default, serde::Serialize)]
pub(crate) struct LoopSample {
    visits: usize,
    block_bytes: usize,
    residual_bytes: usize,
    message_bytes: usize,
    past_bytes: usize,
    staging_ms: f64,
    upload_ms: f64,
    pub(crate) cpu_control_ms: f64,
    control_gpu_ms: [f64; 3],
}

pub(crate) struct DecodeAttention {
    graph: Option<ResidentGraph>,
    q8_rows: Option<KernelModule>,
    fused_value: Option<KernelModule>,
    pub(super) gate_situ: Option<KernelModule>,
    pub(super) d2_fast: Option<D2FastKernels>,
    pub(super) gpu_sample: Option<[KernelModule; 2]>,
    pub(super) expert_q8_rows: Option<KernelModule>,
    ordered_scores: Option<KernelModule>,
    fused_state: Option<[KernelModule;2]>,
    parallel_norm: Option<KernelModule>,
    kv_events: Option<super::hip_events::Events<7>>,
    split_relative_profile: bool,
    relative_rows: Option<(KernelModule, KernelModule, bool)>,
    relative_reference: Option<(KernelModule, KernelModule)>,
    markers: Option<super::hip_events::Events<4>>,
    pub(crate) sample: std::cell::Cell<Option<LoopSample>>,
    loop_control: Option<[KernelModule;3]>,
    gain_blocks: u32,
    q5_pack: Option<KernelModule>,
    matrix: KernelModule,
    clip: KernelModule,
    qk: KernelModule,
    bias: KernelModule,
    softmax: KernelModule,
    value: KernelModule,
    gate: KernelModule,
    post: KernelModule,
    cached_post: Option<KernelModule>,
    layer_conv: Option<KernelModule>,
    pub(crate) adjacent_inputs: bool,
    pub(crate) chain_kv: bool,
    snapshots: std::cell::Cell<*mut c_void>,
    adjacent_kv: Option<[KernelModule;3]>,
    // Owned by the preceding visit's dedicated buffer, valid until the next visit.
    handoff: std::cell::Cell<Option<(usize,usize,*mut c_void,*mut c_void)>>,
    mix_scores: KernelModule,
    mix_rows: KernelModule,
    normalize: KernelModule,
    storage: RefCell<Storage>,
    pub(crate) verify: bool,
    pub(crate) joined_host_ms: std::cell::Cell<f64>,
}

// hipModuleLaunchKernel copies the C argument values during the call.
macro_rules! args {
    ($($arg:expr),+ $(,)?) => { &mut [$(ptr::from_ref(&$arg).cast_mut().cast::<c_void>()),+] };
}

#[path = "hip_decode_graph.rs"]
mod graph;

fn launch(kernel: &KernelModule, name: &'static str, grid: [u32; 2], block: u32, shared: u32,
    args: &mut [*mut c_void]) -> Result<()> {
    super::decode_trace::module(kernel,name,grid,block,shared,args)
}

fn append_floats(dst: &mut Vec<u8>, row: &[f32]) {
    dst.extend_from_slice(unsafe { std::slice::from_raw_parts(row.as_ptr().cast(), size_of_val(row)) });
}

impl DecodeAttention {
    pub(crate) fn begin_sample(&self, step: usize) {
        self.sample.set((self.markers.is_some() && (step == 7 || step % 64 == 0)).then(LoopSample::default));
    }

    pub(crate) fn finishes_layer(&self) -> bool { self.layer_conv.is_some() }
    pub(crate) fn profiles_kv(&self)->bool {self.kv_events.is_some()}
    pub(crate) fn d1a(&self) -> bool { self.adjacent_kv.is_some() }
    pub(crate) fn incoming(&self,visit:usize,end:usize) -> bool {
        self.handoff.get().is_some_and(|(v,e,_,_)| v==visit && e==end)
    }
    pub(crate) fn recover_input(&self,rt:&Runtime) -> Result<Vec<f32>> {
        let (_,_,src,_) = self.handoff.take().ok_or("missing adjacent residual")?;
        let mut row=vec![0.;MODEL];
        rt.finish_projection(src,&mut row)?;
        Ok(row)
    }
    pub(crate) fn joins_q5(&self) -> bool { self.q5_pack.is_some() }
    pub(crate) fn joins_loop(&self) -> bool { self.loop_control.is_some() }
    pub(crate) fn supports_gpu_sample(&self) -> bool { self.gpu_sample.is_some() }
    pub(super) fn load(rt: &Runtime, verify: bool) -> Result<Self> {
        let gain4 = match std::env::var("INKLING_DECODE_GAIN4").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("INKLING_DECODE_GAIN4 expects 0 or 1".into()),
        };
        let resident=match std::env::var("INKLING_DECODE_RESIDENT").as_deref(){
            Ok("layers")=>Some(false),Ok("full")=>Some(true),
            Ok("0")|Err(std::env::VarError::NotPresent)=>None,
            _=>return Err("INKLING_DECODE_RESIDENT expects layers, full or 0".into()),
        };
        let required=|name:&str|if resident.is_some(){Ok(String::from("1"))}else{std::env::var(name)};
        let ordered = match std::env::var("INKLING_DECODE_D2A").as_deref() {
            Ok("1") => resident.is_some() && rt.capabilities.wave_size == 32,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("INKLING_DECODE_D2A expects 0 or 1".into()),
        };
        let split_q8 = match std::env::var("INKLING_DECODE_D2B").as_deref() {
            Ok("1") => resident.is_some() && rt.capabilities.wave_size == 32,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("INKLING_DECODE_D2B expects 0 or 1".into()),
        };
        let image = crate::hip_core::hip_images!("decode-q8-rows");
        let fused_state = match std::env::var("INKLING_DECODE_FUSED_STATE").as_deref() {
            Ok("1") if ordered => {
                let image=crate::hip_core::hip_images!("decode-ordered-mix");
                Some([rt.load_module(image,c"decode_ordered_mix")?,rt.load_module(image,c"decode_norm_down")?])
            }
            Ok("1") => return Err("fused decode state requires D2a".into()),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("INKLING_DECODE_FUSED_STATE expects 0 or 1".into()),
        };
        let d2_fast = match std::env::var("INKLING_DECODE_D2_FAST").as_deref() {
            Ok("1") if ordered && split_q8 && fused_state.is_some() && resident == Some(true) && rt.capabilities.wave_size == 32 => {
                let fast_img = crate::hip_core::hip_images!("decode-d2-fast");
                let nvfp4_img = crate::hip_core::hip_images!("decode-d2-nvfp4");
                Some(D2FastKernels {
                    ordered_mix: rt.load_module(fast_img, c"d2_ordered_mix_fast")?,
                    mix_norm_pack: rt.load_module(fast_img, c"d2_mix_norm_pack")?,
                    mix_norm_half: rt.load_module(fast_img, c"d2_mix_norm_half")?,
                    control_down_3ch: rt.load_module(fast_img, c"d2_control_down_3ch")?,
                    control_gain_3ch: rt.load_module(fast_img, c"d2_control_gain_3ch")?,
                    attn_norm_pack_3ch: rt.load_module(fast_img, c"d2_attn_norm_pack_3ch")?,
                    relative_sink_clip: rt.load_module(fast_img, c"d2_relative_sink_clip")?,
                    q8_rows: rt.load_module(fast_img, c"d2_q8_rows_sdot4")?,
                    kv_q8_2in: rt.load_module(fast_img, c"d2_kv_q8_2in_sdot4")?,
                    vocab_rows: rt.load_module(fast_img, c"d2_vocab_rows_sdot4")?,
                    qk: rt.load_module(fast_img, c"d2_qk_fast")?,
                    qk_graph: rt.load_module(fast_img, c"d2_qk_fast_graph")?,
                    bsv_gate_pack: rt.load_module(fast_img, c"d2_bias_softmax_value_gate_pack")?,
                    bsv_gate_pack_graph: rt.load_module(fast_img, c"d2_bias_softmax_value_gate_pack_graph")?,
                    route_scores: rt.load_module(fast_img, c"d2_route_scores_fast")?,
                    conv_params: rt.load_module(fast_img, c"d2_conv_params_fast")?,
                    nvfp4_gate_situ_half: rt.load_module(nvfp4_img, c"d2_nvfp4_gate_situ_half")?,
                })
            }
            Ok("1") => None,
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("INKLING_DECODE_D2_FAST expects 0 or 1".into()),
        };
        let gpu_sample = match std::env::var("INKLING_DECODE_GPU_SAMPLE").as_deref() {
            Ok("1") if resident == Some(true) && rt.capabilities.wave_size == 32 => {
                let sample_img = crate::hip_core::hip_images!("decode-gpu-sample");
                Some([
                    rt.load_module(sample_img, c"d2_gpu_sample_pass1")?,
                    rt.load_module(sample_img, c"d2_gpu_sample_pass2")?,
                ])
            }
            Ok("1") => None,
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("INKLING_DECODE_GPU_SAMPLE expects 0 or 1".into()),
        };
        Ok(Self {
            fused_state,
            d2_fast,
            gpu_sample,
            fused_value: split_q8.then(||rt.load_module(crate::hip_core::hip_images!("bias-softmax-value"),c"inkling_bias_softmax_value")).transpose()?,
            gate_situ: split_q8.then(||rt.load_module(crate::hip_core::hip_images!("decode-nvfp4-gate-situ"),c"decode_nvfp4_gate_situ")).transpose()?,
            q8_rows: split_q8.then(||rt.load_module(image,c"decode_q8_rows")).transpose()?,
            expert_q8_rows: split_q8.then(||rt.load_module(image,c"decode_expert_q8_rows")).transpose()?,
            ordered_scores: ordered.then(||rt.load_module(crate::hip_core::hip_images!("parallel-residual-scores"),c"residual_ordered")).transpose()?,
            parallel_norm: ordered.then(||rt.load_module(crate::hip_core::hip_images!("parallel-ffn"),c"normalize_ffn_parallel")).transpose()?,
            graph:resident.map(|complete|ResidentGraph::new(rt,complete)).transpose()?,
            markers: if std::env::var("INKLING_DECODE_LOOP_PROFILE").as_deref()==Ok("1") {
                Some(super::hip_events::Events::new(&rt._hip)?)
            } else { None },
            sample: Default::default(),
            q5_pack: match required("INKLING_DECODE_JOIN_Q5").as_deref() {
                Ok("1") => Some(rt.load_module(crate::hip_core::hip_images!("prefill-q5-input"), c"pack_q8_k")?),
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => return Err("INKLING_DECODE_JOIN_Q5 expects 0 or 1".into()),
            },
            gain_blocks: if gain4 { 72 } else { 576 },
            loop_control: match required("INKLING_DECODE_LOOP_FFN").as_deref() {
                Ok("1") => Some([
                    rt.load_module(if ordered {crate::hip_core::hip_images!("loop-planar-fast-rms")} else {crate::hip_core::hip_images!("loop-planar")},c"loop_planar_norm")?,
                    rt.load_module(crate::hip_core::hip_images!("control"),c"inkling_control")?,
                    if gain4 {
                        rt.load_module(crate::hip_core::hip_images!("decode-gain4"),c"decode_gain4")?
                    } else {
                        rt.load_module(crate::hip_core::hip_images!("loop-planar"),c"loop_planar_gain")?
                    },
                ]),
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => return Err("INKLING_DECODE_LOOP_FFN expects 0 or 1".into()),
            },
            matrix: rt.load_module(crate::hip_core::hip_images!("attention-q-gate"), c"inkling_attention_q_gate")?,
            clip: rt.load_module(crate::hip_core::hip_images!("prepare-qk"), c"inkling_prepare_qk")?,
            qk: rt.load_module(crate::hip_core::hip_images!("qk-batch"), c"inkling_qk_batch")?,
            bias: rt.load_module(crate::hip_core::hip_images!("attention-score-bias"), c"inkling_attention_score_bias")?,
            softmax: rt.load_module(crate::hip_core::hip_images!("attention-softmax"), c"inkling_attention_softmax")?,
            value: rt.load_module(crate::hip_core::hip_images!("value-batch"), c"inkling_value_batch")?,
            gate: rt.load_module(crate::hip_core::hip_images!("attention-gate-q8"), c"inkling_gate_q8")?,
            split_relative_profile: std::env::var("INKLING_DECODE_KV_PROFILE").as_deref()==Ok("1"),
            relative_rows: match (if resident.is_some(){Ok("strict".to_owned())}else{std::env::var("INKLING_DECODE_RELATIVE_ROWS")}).as_deref() {
                Ok(mode @ ("strict" | "wave")) => {
                    let image=crate::hip_core::hip_images!("decode-relative-rows");
                    Some((rt.load_module(image,c"decode_relative_rows")?,rt.load_module(image,c"decode_relative_clip")?,mode=="wave"))
                }
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => return Err("INKLING_DECODE_RELATIVE_ROWS expects 0, strict or wave".into()),
            },
            relative_reference: if std::env::var("INKLING_DECODE_KV_PROFILE").as_deref()==Ok("1") {
                let image=crate::hip_core::hip_images!("decode-relative-rows");
                Some((rt.load_module(image,c"decode_relative_reference")?,rt.load_module(image,c"decode_sink_reference")?))
            } else { None },
            kv_events: if matches!(std::env::var("INKLING_DECODE_KV_PROFILE").as_deref(),Ok("1"|"combined")) {Some(super::hip_events::Events::new(&rt._hip)?)}else{None},
            handoff: Default::default(),
            adjacent_kv: match required("INKLING_DECODE_D1A").as_deref() {
                Ok("1") => Some([
                    rt.load_module(crate::hip_core::hip_images!("decode-adjacent-kv"),c"decode_pack_input")?,
                    rt.load_module(crate::hip_core::hip_images!("decode-adjacent-kv"),c"decode_append_swa_kv")?,
                    rt.load_module(crate::hip_core::hip_images!("relative-sink"),c"inkling_relative_sink")?,
                ]),
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => return Err("INKLING_DECODE_D1A expects 0 or 1".into()),
            },
            chain_kv: match required("INKLING_DECODE_CHAIN_KV").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => return Err("INKLING_DECODE_CHAIN_KV expects 0 or 1".into()),
            },
            snapshots: Default::default(),
            adjacent_inputs: match std::env::var("INKLING_DECODE_ADJACENT_INPUT").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => return Err("INKLING_DECODE_ADJACENT_INPUT expects 0 or 1".into()),
            },
            layer_conv: match required("INKLING_DECODE_LAYER_OUT").as_deref() {
                Ok("1") => Some(rt.load_module(crate::hip_core::hip_images!("decode-layer-conv"),c"decode_layer_conv")?),
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => return Err("INKLING_DECODE_LAYER_OUT expects 0 or 1".into()),
            },
            cached_post: match std::env::var("INKLING_DECODE_O_HISTORY").as_deref() {
                Ok("1") => Some(rt.load_module(crate::hip_core::hip_images!("decode-post-o-history"), c"decode_post_o_history")?),
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => return Err("INKLING_DECODE_O_HISTORY expects 0 or 1".into()),
            },
            post: rt.load_module(crate::hip_core::hip_images!("post-o"), c"inkling_post_o")?,
            mix_scores: rt.load_module(crate::hip_core::hip_images!("ffn-mix"), c"ffn_mix_scores")?,
            mix_rows: rt.load_module(crate::hip_core::hip_images!("ffn-mix"), c"ffn_mix_rows")?,
            normalize: rt.load_module(crate::hip_core::hip_images!("normalize-ffn"), c"normalize_ffn")?,
            storage: Default::default(), verify, joined_host_ms: Default::default(),
        })
    }

    pub(crate) fn retain_prefix(&self, visit: usize, keys: &mut super::ResidentKeys, values: &mut super::QkHistory, end: usize) {
        let mut storage = self.storage.borrow_mut();
        storage.slots.resize_with(48, History::default);
        if let (Some(k),Some(v)) = (keys.clipped.take(), values.buffer.take()) {
            storage.slots[visit].prefix = Some((k,v,end));
        }
    }

    pub(crate) fn begin_generation(&self, retained: bool) {
        self.invalidate_capture();
        self.handoff.set(None);
        // Prompt reuse and cancellation can replace the host KV prefix.
        for slot in &mut self.storage.borrow_mut().slots {
            slot.end = 0;
            slot.cached_rows = None;
            if !retained { slot.prefix = None; }
        }
    }

    fn q8_projection(&self, label: &'static str, weights: [*mut c_void; 2], input: *mut c_void,
        output: *mut c_void, blocks: i32, rows: [i32; 2]) -> Result<()> {
        let [first, second] = weights;
        let [n, m] = rows;
        let (kernel, grid, block) = if let Some(k) = self.d2_fast.as_ref().filter(|_| (4..=96).contains(&blocks)).map(|f| &f.q8_rows) {
            (k, ((n+m) as u32).div_ceil(4), 128)
        } else if let Some(k) = self.q8_rows.as_ref().filter(|_| blocks >= 4) {
            (k, ((n+m) as u32).div_ceil(4), 128)
        } else {
            (&self.matrix, (n.max(m) as u32).div_ceil(8), 64)
        };
        launch(kernel,label,[grid,1],block,0,args!(first,second,input,output,blocks,n,m))
    }

    pub(crate) fn project(&self, rt: &Runtime, visit: usize, capacity: usize, window: usize,
        keys: &[Vec<f32>], values: &[Vec<f32>], prompt: Option<&super::PromptKv>, packed: &[u64], rel: &[f32], sinks: &[f32],
        matrices: [&[u8]; 3], q_scale: &[f32], table: &[f32], ffn: Option<&DecodeFfn<'_>>, tail_history: &mut LayerHistory) -> Result<Vec<f32>> {
        let adjacent = ffn.and_then(|f|f.kv.as_ref());
        let device=ffn.and_then(|f|f.device);
        let incoming = device.map(|d|(visit,keys.len()+1,d.residual,d.inputs[0])).or_else(||
            self.handoff.get().filter(|(v,e,_,_)|*v==visit && *e==keys.len()+1));
        if incoming.is_some()!=adjacent.is_some(){return Err("adjacent visit mismatch".into());}
        let resident=self.chain_kv && incoming.is_some();
        let seeded=resident && tail_history.device_range.is_some();
        let end = keys.len()+usize::from(incoming.is_some());
        if end == 0 || end > capacity || keys.len() != values.len() || window == 0 || visit >= 48
            || (adjacent.is_none() && (size_of_val(packed) != PACKED_BYTES || rel.len() != 16 * HEADS || sinks.len() != HEADS))
            || q_scale.len() != WIDTH || table.is_empty() || table.len() % 16 != 0
            || matrices[0].len() != WIDTH * PACKED_BYTES || matrices[1].len() != WIDTH * PACKED_BYTES
            || matrices[2].len() != MODEL * (WIDTH / 32 * 34)
        {
            return Err("invalid width-one Attention shape".into());
        }
        let mut storage = self.storage.borrow_mut();
        let Storage { slots, staging, work, ffn: normalized } = &mut *storage;
        if slots.len() <= visit { slots.resize_with(visit + 1, History::default); }
        let history = &mut slots[visit];
        if history.end != 0 && history.end + 1 != end { return Err("unexpected width-one KV position".into()); }
        let retained = history.prefix.take().filter(|(k,v,n)| *n+1==end && k.bytes>=n*KV*4 && v.bytes>=n*KV*4);
        let prefix = if history.end == 0 && let Some(prompt) = prompt {
            if prompt.tokens + 1 != end || prompt.columns != KV {
                return Err("unexpected GPU prompt prefix shape".into());
            }
            Some((&prompt.keys, &prompt.values, prompt.tokens))
        } else {
            retained.as_ref().map(|(k,v,n)| (k,v,*n))
        };
        let first = if prefix.is_some() {end-1} else {history.end.max(end.saturating_sub(window))};
        let mut sample = self.sample.get().filter(|_| visit >= 24);
        let staging_start = sample.map(|_| std::time::Instant::now());
        staging.clear();
        for (k, v) in keys[first..].iter().zip(&values[first..]) {
            if k.len() != KV || v.len() != KV { return Err("invalid width-one KV row".into()); }
            append_floats(staging, k);
            append_floats(staging, v);
        }
        // Write this step's temporary inputs just past the last KV pair. The next
        // step overwrites them with its KV row after the blocking result read.
        if seeded {
            // No host payload for a steady-state receiver.
        } else if adjacent.is_some() {
            staging.resize(staging.len()+2*KV*4+PARAMS*4+PACKED_BYTES,0);
        } else {
        append_floats(staging, rel);
        append_floats(staging, sinks);
        staging.extend_from_slice(unsafe { std::slice::from_raw_parts(packed.as_ptr().cast(),PACKED_BYTES) });
        }
        let recording = self.graph.as_ref().and_then(|g|g.capture.as_ref()).filter(|c|c.recording());
        let scratch_pos = if recording.is_some() {capacity} else {end};
        let extra = scratch_pos * 2 * KV + PARAMS + PACKED_BYTES / 4;
        let tail = ffn.and_then(|f| f.tail.as_ref());
        let cached_post = self.cached_post.as_ref().filter(|_| tail.is_none() && ffn.is_some_and(|f| f.control.is_some()));
        let cached_rows = history.cached_rows.take();
        let reuse_past = (tail.is_some() && tail_history.active()) || (cached_post.is_some() && ffn.is_some_and(|f| cached_rows == Some(f.past.len())));
        let mut original_o = 0;
        let mut past_start = 0;
        let mut residual_start = 0;
        let mut seed_start = 0;
        if let Some(f) = ffn {
            if !(1..=4).contains(&device.map_or(f.blocks.len(),|d|d.depth)) || f.past.len()>3 ||
                f.blocks.iter().chain(f.past).any(|row|row.len()!=MODEL) ||
                (adjacent.is_none() && f.residual.is_some_and(|row|row.len()!=MODEL)) || f.conv.len()!=4*MODEL ||
                f.query.len()!=MODEL || f.norm.len()!=MODEL {
                return Err("invalid decode FFN inputs".into());
            }
            if !seeded {for row in f.blocks { append_floats(staging,row); }}
            residual_start = extra + f.blocks.len() * MODEL;
            if adjacent.is_none() && let Some(r) = f.residual { append_floats(staging,r); }
            past_start = residual_start + usize::from(adjacent.is_none() && f.residual.is_some()) * MODEL;
            if let Some((message,weights)) = &f.control {
                if (device.is_none() && message.len()!=MODEL) || weights.iter().map(|w|w.len()).ne([2*MODEL*64*4,64*MODEL*4,64*MODEL*4]) {
                    return Err("invalid width-one FFN control dimensions".into());
                }
                if device.is_none(){append_floats(staging,message);past_start += MODEL;}
            }
            original_o = past_start;
            if !reuse_past {
                for row in f.past.iter().rev() { append_floats(staging,row); }
                original_o += f.past.len() * MODEL;
                if let Some((past, weight)) = tail {
                    if past.len()!=f.past.len() || past.iter().any(|r|r.len()!=MODEL) || weight.len()!=4*MODEL {
                        return Err("invalid layer convolution seed".into());
                    }
                    for row in past.iter().rev() { append_floats(staging,row); }
                    original_o += past.len()*MODEL;
                }
            }
        }
        if let Some(k)=adjacent.filter(|_|!seeded) {
            seed_start=original_o;
            let n=k.seeds[0].len();
            if n>3 || k.seeds[1].len()!=n || k.seeds.iter().flat_map(|s|s.iter()).any(|r|r.len()!=KV) ||
                k.conv.iter().any(|w|w.len()!=4*KV) || k.clip.len()!=16*HEADS ||
                k.weights.iter().map(|w|w.len()).ne([KV*PACKED_BYTES,KV*PACKED_BYTES,16*HEADS*PACKED_BYTES,HEADS*MODEL*2]) {
                return Err("invalid adjacent KV shape".into());
            }
            for rows in k.seeds { for r in rows { append_floats(staging,r); } }
            original_o+=2*n*KV;
        }
        if let (Some(p),Some(start)) = (&mut sample,staging_start) {
            p.visits += 1;
            p.staging_ms += start.elapsed().as_secs_f64()*1000.;
            if let Some(f) = ffn {
                p.block_bytes += f.blocks.len()*MODEL*4;
                p.residual_bytes += usize::from(f.residual.is_some())*MODEL*4;
                p.message_bytes += usize::from(f.control.is_some())*MODEL*4;
                if !reuse_past { p.past_bytes += f.past.len()*MODEL*4; }
            }
        }
        // Up to four snapshots, residual, three previous O rows and two results.
        let reserved = ffn.map_or(0,|f|(10 + usize::from(f.control.is_some()) + if tail.is_some() {4} else {0} + usize::from(f.adjacent.is_some())) * MODEL);
        let allocation_bytes = (capacity * 2 * KV + PARAMS + reserved + usize::from(adjacent.is_some())*8*KV) * 4 + PACKED_BYTES;
        let data=if resident { &mut tail_history.kv } else { &mut history.data };
        let kv = rt.scratch_buffer(&mut data.buffer, allocation_bytes)?.raw.cast::<f32>();
        let at = |i| kv.wrapping_add(i).cast::<c_void>();
        if let Some((k,v,n)) = prefix {
            type Copy2D = unsafe extern "C" fn(*mut c_void,usize,*const c_void,usize,usize,usize,i32,*mut c_void)->i32;
            let start = end.saturating_sub(window);
            unsafe {
                let copy = rt._hip.get::<Copy2D>(b"hipMemcpy2DAsync")?;
                for (offset,src) in [(0,k),(KV,v)] {
                    status("interleave retained decode KV",copy(at(start*2*KV+offset),2*KV*4,
                        src.raw.cast::<f32>().wrapping_add(start*KV).cast(),KV*4,KV*4,n-start,3,ptr::null_mut()))?;
                }
            }
        }
        let upload_start = sample.map(|_| std::time::Instant::now());
        if !seeded { unsafe { status("upload width-one Attention inputs", rt.copy_counted(at(first*2*KV),
            staging.as_ptr().cast(), staging.len(), 1))?; } }
        if let (Some(p),Some(start)) = (&mut sample,upload_start) {
            p.upload_ms += start.elapsed().as_secs_f64()*1000.;
        }
        let markers = self.markers.as_ref().filter(|_| sample.is_some() && ffn.is_some_and(|f|f.control.is_some()));
        let snapshots=device.map_or_else(||if resident {self.snapshots.get()}else{at(extra)},|d|d.snapshots);
        let key = at(0);
        let value = at(KV);
        let params = at(scratch_pos*2*KV);
        let packed_q = at(scratch_pos*2*KV+PARAMS);

        let length = end.min(window);
        let scores_len = capacity*HEADS;
        // Q+gate, clipped Q, scores, probabilities (including sinks), values,
        // packed O input, and O output have distinct aligned ranges.
        let o_pack_words = (WIDTH/32*34).div_ceil(4);
        let total = 4*WIDTH + 2*scores_len + HEADS + o_pack_words + MODEL;
        let base = rt.scratch_buffer(work, total*4)?.raw.cast::<f32>();
        let addr = |i| base.wrapping_add(i).cast::<c_void>();
        let entry = device.and_then(|d| d.entry_projections);
        let fused = entry.map_or(addr(0),|rows|rows[0]);
        let q = addr(2*WIDTH);
        let scores = addr(3*WIDTH);
        let probs = addr(3*WIDTH + scores_len);
        let attended = addr(3*WIDTH + 2*scores_len + HEADS);
        let packed_o = addr(4*WIDTH + 2*scores_len + HEADS);
        let entry_o=device.and_then(|d|d.entry_o);
        let out = entry_o.unwrap_or_else(||if ffn.is_some() { at(original_o) } else { addr(total - MODEL) });
        let gate_w = rt.resident_view(matrices[0])?.raw;
        let query_w = rt.resident_view(matrices[1])?.raw;
        let o_w = rt.resident_view(matrices[2])?.raw;
        let scale = rt.resident_view(q_scale)?.raw;
        let table_ptr = rt.resident_view(table)?.raw;
        let null = ptr::null_mut::<c_void>();
        let e = end as i32;
        let w = window as i32;
        let h = HEADS as i32;
        let width = WIDTH as i32;
        let stride = (2*KV) as i32;
        let heads = [HEADS as u32, 1];
        let packed_in = device.and_then(|d| d.packed_inputs);
        let packed_q = packed_in.map_or(packed_q, |p| p[0]);
        rt.start_decode_event()?;
        if let (Some(k),Some((_,_,_,input)))=(adjacent,incoming) {
            let [pack,append,rel]=self.adjacent_kv.as_ref().unwrap();
            let [kw,vw,rw,sw]=k.weights.map(|w|rt.resident_view(w));
            let (kw,vw,rw,sw)=(kw?.raw,vw?.raw,rw?.raw,sw?.raw);
            let clip=rt.resident_view(&*k.clip)?.raw;
            let kc=rt.resident_view(&*k.conv[0])?.raw;
            let vc=rt.resident_view(&*k.conv[1])?.raw;
            let raw=entry.map_or_else(||if resident {addr(5*MODEL)} else {at(original_o+3*MODEL)},|rows|rows[1]);
            let ring=if resident {rt.scratch_buffer(&mut tail_history.raw_kv,8*KV*4)?.raw} else {null};
            let seed=if seeded {null} else {at(seed_start)};
            let events=self.kv_events.as_ref().filter(|_|visit==1);
            if let Some(e)=events { e.mark(0)?; }
            if entry_o.is_none() && packed_in.is_none() {launch(pack,"adjacent pack",[(MODEL/32) as u32,1],32,0,args!(input,packed_q))?;}
            if let Some(e)=events { e.mark(1)?; }
            let dynamic=if let Some(tables)=k.dynamic {
                if tables.iter().any(|w|w.len()!=MODEL*32*2){return Err("invalid dynamic KV projection layout".into());}
                let g=self.graph.as_ref().ok_or("dynamic KV needs resident inputs")?;
                let d=device.ok_or("missing device QKV rows")?;
                let params=g.row(22);
                if let Some(fast) = &self.d2_fast {
                    launch(&fast.conv_params,"d2 dynamic convolution",[32,2],64,0,args!(
                        rt.resident_view(tables[0])?.raw,rt.resident_view(tables[1])?.raw,
                        d.inputs[1],d.inputs[2],params))?;
                } else {
                    launch(&g.dynamic,"decode dynamic convolution",[32,2],128,1024,args!(rt.resident_view(tables[0])?.raw,
                        rt.resident_view(tables[1])?.raw,d.inputs[1],d.inputs[2],params,MODEL as i32,32i32))?;
                }
                params
            }else{null};
            if entry.is_none() {
            if let (Some(fast), Some(p)) = (&self.d2_fast, packed_in.filter(|p| p[1] != p[2])) {
                launch(&fast.kv_q8_2in, "d2 split KV projection", [(2 * KV).div_ceil(4) as u32, 1], 128, 0,
                    args!(kw, vw, p[1], p[2], raw, (MODEL / 32) as i32, KV as i32))?;
            } else if let Some(p) = packed_in {
                self.q8_projection("adjacent K and V",[kw,vw],p[1],raw,(MODEL/32) as i32,[KV as i32;2])?;
            } else if let Some(d)=device.filter(|d|d.inputs[1]!=input || d.inputs[2]!=input){
                let packed=self.graph.as_ref().unwrap().row(20);
                for (i,w) in [kw,vw].into_iter().enumerate(){
                    launch(pack,"decode KV pack",[(MODEL/32) as u32,1],32,0,args!(d.inputs[i+1],packed))?;
                    self.q8_projection("decode KV projection",[w,null],packed,raw.cast::<f32>().wrapping_add(i*KV).cast(),(MODEL/32) as i32,[KV as i32,0])?;
                }
            }else{
            self.q8_projection("adjacent K and V",[kw,vw],packed_q,raw,(MODEL/32) as i32,[KV as i32;2])?;
            }
            }
            if let Some(e)=events { e.mark(2)?; }
            if let Some(c) = recording {
                let step = self.graph.as_ref().unwrap().row(26);
                launch(&c.append,"graph KV update",[(KV/128) as u32,2],128,128*4,
                    args!(raw,null,kc,vc,at(0),0i32,KV as i32,22.627417f32,ring,0i32,dynamic,step))?;
            } else {
                launch(append,"adjacent KV update",[(KV/128) as u32,2],128,128*4,
                    args!(raw,seed,kc,vc,at((end-1)*2*KV),(end-1).min(3) as i32,KV as i32,22.627417f32,ring,(end-1) as i32,dynamic))?;
            }
            if let Some(e)=events { e.mark(3)?; }
            if entry_o.is_none() {
            if let Some(fast) = self.d2_fast.as_ref().filter(|_| self.relative_rows.as_ref().is_some_and(|(_,_,wave)| !*wave) && events.is_none()) {
                launch(&fast.relative_sink_clip, "d2 relative sink clip", [48, 1], 128, 0,
                    args!(rw, packed_q, sw, input, clip, params))?;
            } else if let Some((rows,clip_rows,wave))=&self.relative_rows {
                let n=(16*HEADS) as u32;
                let lds=((MODEL/32*9).max(256)*4) as u32;
                let run_rows=|first:u32,count:u32|launch(rows,"decode relative rows",[count,1],128,lds,
                    args!(rw,packed_q,sw,input,clip,params,MODEL as i32,n as i32,first as i32,i32::from(*wave)));
                if let Some(e)=events.filter(|_|self.split_relative_profile) {
                    run_rows(0,n)?;
                    e.mark(4)?;
                    run_rows(n,HEADS as u32)?;
                    e.mark(5)?;
                } else {
                    run_rows(0,n+HEADS as u32)?;
                }
                launch(clip_rows,"decode relative clip",heads,32,16*4,args!(params,16i32))?;
                if let Some(e)=events { e.mark(6)?; }
            } else if let (Some(e),Some((relative,sink)))=(events,&self.relative_reference) {
                launch(relative,"reference relative",heads,128,0,args!(rw,sw,clip,input,params,null,h))?;
                e.mark(4)?;
                launch(sink,"reference sink",heads,128,0,args!(sw,input,at(end*2*KV+HEADS*16),MODEL as i32))?;
                e.mark(5)?;
                e.mark(6)?;
            } else {
                launch(rel,"adjacent relative and sink",heads,128,0,args!(rw,sw,clip,input,params,null,h))?;
                if let Some(e)=events { e.mark(6)?; }
            }
        }
        }
        if entry_o.is_none() {
        if entry.is_none(){self.q8_projection("decode Q and gate",[gate_w,query_w],packed_q,fused,(MODEL/32) as i32,[width;2])?;}
        // Only Q workgroups are launched. K and its convolution were prepared on the host.
        launch(&self.clip,"decode clip Q",heads,128,0,
            args!(fused,null,scale,null,null,q,null,0i32,width,KV as i32,width))?;
        if let Some(fast) = self.d2_fast.as_ref().filter(|_| self.fused_value.is_some()) {
            if recording.is_some() {
                let step = self.graph.as_ref().unwrap().row(26);
                let span = capacity.min(window);
                launch(&fast.qk_graph, "d2 graph QK", [span.div_ceil(32) as u32, (HEADS / 3) as u32], 96, 0,
                    args!(key, q, scores, stride, e, w, step))?;
                launch(&fast.bsv_gate_pack_graph, "d2 graph bsv gate pack", heads, 128, ((span + 1) * 4) as u32,
                    args!(scores, table_ptr, params, value, fused, packed_o, (table.len() / 16) as i32,
                        e, w, stride, 1.0 / 128f32.sqrt(), step))?;
            } else {
                launch(&fast.qk, "d2 QK", [length.div_ceil(32) as u32, (HEADS / 3) as u32], 96, 0,
                    args!(key, q, scores, stride, e, w))?;
                launch(&fast.bsv_gate_pack, "d2 bsv gate pack", heads, 128, ((length + 1) * 4) as u32,
                    args!(scores, table_ptr, params, value, fused, packed_o, (table.len() / 16) as i32,
                        e, w, stride, 1.0 / 128f32.sqrt()))?;
            }
        } else if let Some(c) = recording {
            let step = self.graph.as_ref().unwrap().row(26);
            let span=capacity.min(window);
            launch(&c.qk,"graph QK",[span.div_ceil(32) as u32,h as u32],128,0,
                args!(key,q,scores,stride,e,w,1i32,step))?;
            if self.fused_value.is_some() {
                launch(&c.fused_value,"graph bias softmax value",heads,128,((span+1)*4) as u32,
                    args!(scores,table_ptr,params,value,attended,(table.len()/16) as i32,e,w,stride,
                        (WIDTH/HEADS) as i32,(WIDTH/KV) as i32,1.0/128f32.sqrt(),step))?;
            } else {
                launch(&c.bias,"graph bias",[span.div_ceil(128) as u32,h as u32],128,0,
                    args!(scores,table_ptr,params,(table.len()/16) as i32,e,w,1.0/128f32.sqrt(),step))?;
                launch(&c.softmax,"graph softmax",heads,128,((span+1).max(128)*4) as u32,
                    args!(scores,probs,e,w,0i32,step))?;
                launch(&c.value,"graph value",heads,128,0,args!(value,probs,attended,e,w,h,stride,step))?;
            }
            launch(&self.gate,"decode gate and pack",heads,128,0,args!(attended,fused,packed_o,width))?;
        } else {
            launch(&self.qk,"decode QK",[length.div_ceil(32) as u32,HEADS as u32],128,0,
                args!(key,q,scores,stride,e,w,1i32))?;
            if let Some(k)=&self.fused_value {
                launch(k,"decode bias softmax value",heads,128,((length+1)*4) as u32,
                    args!(scores,table_ptr,params,value,attended,(table.len()/16) as i32,e,w,stride,
                        (WIDTH/HEADS) as i32,(WIDTH/KV) as i32,1.0/128f32.sqrt()))?;
            } else {
                launch(&self.bias,"decode score bias",[length.div_ceil(128) as u32,HEADS as u32],128,0,
                    args!(scores,table_ptr,params,(table.len()/16) as i32,e,w,1.0/128f32.sqrt()))?;
                launch(&self.softmax,"decode softmax",heads,128,((length+1).max(128)*4) as u32,
                    args!(scores,probs,e,w,(length*HEADS) as i32))?;
                launch(&self.value,"decode attention value",heads,128,0,args!(value,probs,attended,e,w,h,stride))?;
            }
            launch(&self.gate,"decode gate and pack",heads,128,0,args!(attended,fused,packed_o,width))?;
        }
        self.q8_projection("decode O",[o_w,null],packed_o,out,(WIDTH/32) as i32,[MODEL as i32,0])?;
        }
        rt.end_decode_event(0)?;
        let joined_start = (ffn.is_some() && rt.decode_events_active.get()).then(std::time::Instant::now);
        if let Some(f) = ffn {
            // All earlier Attention temporaries can now be reused by the FFN.
            let stream = if tail.is_some() { addr(4*MODEL) } else { addr(0) };
            let current = addr(MODEL);
            let mix_scores = addr(2*MODEL);
            let depth = device.map_or(f.blocks.len(),|d|d.depth) as i32;
            let residual = incoming.map_or_else(||f.residual.map_or(null, |_| at(residual_start)),|(_,_,x,_)|x);
            let conv = rt.resident_view(&*f.conv)?.raw;
            let query = rt.resident_view(&*f.query)?.raw;
            let norm = rt.resident_view(&*f.norm)?.raw;
            let normalized_fp32 = rt.scratch_buffer(&mut normalized.normalized,MODEL*4)?.raw;
            let normalized_half = rt.scratch_buffer(&mut normalized.half,MODEL*2)?.raw;
            rt.start_decode_event()?;
            let tail_ring = if tail.is_some() {
                rt.scratch_buffer(&mut tail_history.rows,8*MODEL*4)?.raw.cast::<f32>()
            } else { ptr::null_mut() };
            let count = tail_history.count.unwrap_or(f.past.len()) as i32;
            let next = tail_history.next as i32;
            if tail.is_some() {
                let seed = if reuse_past { null } else { at(past_start) };
                if let Some(c)=recording {
                    let step=self.graph.as_ref().unwrap().row(26);
                    launch(&c.conv,"graph O convolution",[(MODEL/128) as u32,1],128,0,args!(out,seed,tail_ring,conv,residual,stream,count,next,step))?;
                } else {
                    launch(self.layer_conv.as_ref().unwrap(),"decode retained O convolution",[18,1],128,0,
                        args!(out,seed,tail_ring,conv,residual,stream,count,next))?;
                }
            } else if let Some(kernel) = cached_post {
                let cache = rt.scratch_buffer(&mut history.o_history, 3*MODEL*4)?.raw;
                let seed = if reuse_past { null } else { at(past_start) };
                launch(kernel,"decode post-O with retained history",[(MODEL/128) as u32,1],128,0,
                    args!(out,seed,cache,conv,residual,stream,f.past.len() as i32,MODEL as i32))?;
            } else {
                launch(&self.post,"decode post-O",[(MODEL/128) as u32,1],128,0,
                    args!(at(past_start),conv,residual,stream,f.past.len() as i32,MODEL as i32))?;
            }
            let mixed = if f.control.is_some() {addr(3*MODEL)} else {normalized_fp32};
            if let Some(fast) = self.d2_fast.as_ref().filter(|_| f.control.is_none() && depth <= 4) {
                let lds = ((depth as usize + 1) * 2308 + 8) * 4;
                launch(&fast.mix_norm_half, "d2 FFN mix norm half", [1, 1], 256, lds as u32,
                    args!(stream, snapshots, query, norm, normalized_fp32, normalized_half, depth))?;
            } else if let (Some(fast), Some((_, weights)), Some(_)) = (
                self.d2_fast.as_ref().filter(|_| markers.is_none() && depth <= 4),
                &f.control,
                device,
            ) {
                let g_ref = self.graph.as_ref().unwrap();
                let inv_base = g_ref.row(18).cast::<f32>();
                let inv_ffn = inv_base.wrapping_add(264).cast::<c_void>();
                let inv_msg3 = inv_base.wrapping_add(259).cast::<c_void>();
                let lds = ((depth as usize + 1) * 2308 + 8) * 4;
                launch(&fast.ordered_mix, "d2 FFN ordered mix", [1, 1], 256, lds as u32,
                    args!(stream, snapshots, query, mixed, inv_ffn, depth, MODEL as i32))?;
                let msg = device.unwrap().message;
                let rank = addr(2 * MODEL);
                let w = rt.resident_view(weights[0])?.raw;
                let g = rt.resident_view(weights[1])?.raw;
                let forget = rt.resident_view(weights[2])?.raw;
                launch(&fast.control_down_3ch, "d2 FFN control down", [64, 1], 32, 0,
                    args!(mixed, null, null, msg, null, null, w, null, null, inv_ffn, inv_msg3, rank))?;
                launch(&fast.control_gain_3ch, "d2 FFN control gain", [288, 1], 256, 0,
                    args!(g, null, null, forget, null, null, rank, mixed, null, null, msg, null, null, normalized_fp32, null, null))?;
                self.normalize_row("decode FFN normalize", normalized_fp32, normalized_half, norm)?;
            } else {
                if !self.mix_fused(stream,snapshots,query,mixed,depth,1,MODEL)? {
                    self.score_rows("decode residual scores",stream,snapshots,query,current,mix_scores,depth,1)?;
                    launch(&self.mix_rows,"decode FFN mix",[1,1],256,4*(depth as u32+1),
                        args!(current,snapshots,mix_scores,mixed,depth))?;
                }
                if let Some((_,weights)) = &f.control {
                    let [norm_inputs, down, gain] = self.loop_control.as_ref().ok_or("missing decode loop control")?;
                    let msg = device.map_or_else(||at(past_start-MODEL),|d|d.message);
                    let joined = addr(0);
                    let rank = addr(2*MODEL);
                    let w = rt.resident_view(weights[0])?.raw;
                    let g = rt.resident_view(weights[1])?.raw;
                    let forget = rt.resident_view(weights[2])?.raw;
                    if let Some(m) = markers { m.mark(0)?; }
                    if !self.norm_down(mixed,msg,w,rank,weights[0].len()/(2*MODEL*4))? {
                        launch(norm_inputs,"decode control input",[2,1],256,0,args!(mixed,msg,joined))?;
                        if let Some(m) = markers { m.mark(1)?; }
                        launch(down,"decode control Down",[16,1],128,0,args!(w,null,joined,null,rank,4608i32,64i32))?;
                    } else if let Some(m)=markers {m.mark(1)?;}
                    if let Some(m) = markers { m.mark(2)?; }
                    launch(gain,"decode control gain/forget",[self.gain_blocks,1],128,0,args!(g,forget,rank,mixed,msg,normalized_fp32))?;
                    if let Some(m) = markers { m.mark(3)?; }
                }
                self.normalize_row("decode FFN normalize",normalized_fp32,normalized_half,norm)?;
            }
            rt.end_decode_event(1)?;
            normalized.tokens = 1;
            let scales = [f.scales[0].as_deref(),f.scales[1].as_deref()];
            if f.q5 {
                let pack = self.q5_pack.as_ref().ok_or("missing decode Q8_K pack kernel")?;
                rt.run_decode_q5(f.weights, super::DecodeQ5Input::Joined {
                    normalized: normalized_fp32, pack, destination: at(original_o+MODEL),
                }, &f.bias, scales, None)?;
            } else {
                rt.routed_experts(f.weights,&f.bias,scales,&[],None,None,Some(normalized),false,
                    Some(ExpertOutput::Row(data,original_o+MODEL)),None)?;
            }
            if let Some((_,weight)) = tail {
                let seed = if reuse_past { null } else { at(past_start + f.past.len()*MODEL) };
                let conv = rt.resident_view(&**weight)?.raw;
                if let Some(c)=recording {
                    let step=self.graph.as_ref().unwrap().row(26);
                    launch(&c.conv,"graph FFN convolution",[(MODEL/128) as u32,1],128,0,args!(at(original_o+MODEL),seed,tail_ring.wrapping_add(4*MODEL),conv,stream,at(original_o+2*MODEL),count,next,step))?;
                } else {
                    launch(self.layer_conv.as_ref().unwrap(),"decode retained FFN convolution",[18,1],128,0,
                        args!(at(original_o+MODEL),seed,tail_ring.wrapping_add(4*MODEL),conv,stream,at(original_o+2*MODEL),count,next))?;
                }
            }
            if let Some([query,norm]) = &f.adjacent {
                let query = rt.resident_view(&**query)?.raw;
                let norm = rt.resident_view(&**norm)?.raw;
                let layer = at(original_o+2*MODEL);
                let next_input = at(original_o+3*MODEL);
                launch(&self.mix_scores,"decode next Attention scores",[depth as u32+1,1],256,0,
                    args!(layer,snapshots,query,current,mix_scores,depth))?;
                launch(&self.mix_rows,"decode next Attention mix",[1,1],256,4*(depth as u32+1),
                    args!(current,snapshots,mix_scores,next_input,depth))?;
                launch(&self.normalize,"decode next Attention norm",[1,1],256,0,
                    args!(next_input,normalized_half,norm))?;
            }
        }
        // Verification additionally reads both raw inputs to check the final layer row.
        let (source,rows) = match (tail.is_some(), self.verify, ffn.is_some()) {
            (true,false,_) => (at(original_o+2*MODEL),1),
            (true,true,_) => (out,3),
            (_,_,true) => (out,2),
            _ => (out,1),
        };
        let rows = rows + usize::from(ffn.is_some_and(|f| f.adjacent.is_some()));
        let defer = self.d1a() && ffn.is_some_and(|f|f.adjacent.is_some());
        let mut projected=Vec::new();
        if device.is_none() && (!defer || self.verify) {
            projected.resize(rows*MODEL+usize::from(adjacent.is_some() && !resident)*2*KV,0.);
            rt.finish_projection(source,&mut projected)?;
            if visit==1 && adjacent.is_some() && let Some(e)=&self.kv_events {
                if self.split_relative_profile {
                    eprintln!("KV_GPU {} {:?}",end,[e.interval(0)?,e.interval(1)?,e.interval(2)?,e.interval(3)?,e.interval(4)?,e.interval(5)?]);
                } else { eprintln!("REL_COMBINED {} {}",end,e.between(3,6)?); }
            }
        }
        if resident {
            tail_history.device_range.get_or_insert(end-1..end).end=end;
        }
        if device.is_some(){self.graph.as_ref().unwrap().output.set(at(original_o+2*MODEL));}
        if defer {
            self.snapshots.set(snapshots);
            self.handoff.set(Some((visit+1,end,at(original_o+2*MODEL),at(original_o+3*MODEL))));
        } else { self.handoff.set(None); }
        if let Some((past,_)) = tail {
            tail_history.count = Some((tail_history.count.unwrap_or(past.len())+1).min(3));
            tail_history.next = (tail_history.next+1)%4;
        }
        if let Some(t) = joined_start { self.joined_host_ms.set(t.elapsed().as_secs_f64()*1000.); }
        if let Some(mut p) = sample {
            if let Some(m) = markers {
                for (i,t) in p.control_gpu_ms.iter_mut().enumerate() { *t += m.interval(i)?; }
            }
            self.sample.set(Some(p));
        }
        if cached_post.is_some() {
            history.cached_rows = ffn.map(|f| (f.past.len()+1).min(3));
        }
        history.end = end;
        Ok(projected)
    }
}
