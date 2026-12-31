//! Rows are contiguous within each scratch buffer. Recurrent scans update
//! the same state as decode, and the final prompt row stays on the scalar
//! path to keep the pre-generation checkpoint at exactly n-1.
use super::*;

const HEAD_GROUPS: i32 = 1024;
#[cfg(feature="qwen4-logits-test")]
const AUDIT_OFFSET: usize = 8 * HEAD_GROUPS as usize * 8;

#[derive(Clone,Copy,Default,Debug,PartialEq,Eq)]
struct B3Config {
    hc_tile:usize,
    ple_tile:usize,
    router_tile:usize,
    dense16:bool,
}
impl B3Config {
    // Keep short prompts, cache tails and small verification batches on B-2.
    fn for_rows(self, rows:usize)->Self {
        if rows >= 64 { self } else { Self::default() }
    }

    fn parse(raw:Option<&str>)->Self {
        let mut cfg=Self::default();
        let Some(s)=raw else {return cfg};
        for part in s.split(',').map(str::trim).filter(|p|!p.is_empty()) {
            match part {
                "0"|"off" => return Self::default(),
                "1"|"8" => { cfg.hc_tile=8; cfg.ple_tile=8; cfg.router_tile=8; }
                "16" => { cfg.hc_tile=16; cfg.ple_tile=16; cfg.router_tile=16; cfg.dense16=true; }
                "hc"|"hc8" => cfg.hc_tile=8,
                "hc16" => cfg.hc_tile=16,
                "ple"|"ple8" => cfg.ple_tile=8,
                "ple16" => cfg.ple_tile=16,
                "router"|"router8" => cfg.router_tile=8,
                "router16" => cfg.router_tile=16,
                "tile16"|"dense16" => cfg.dense16=true,
                _ => {}
            }
        }
        cfg
    }
}

pub(super) struct BatchMultimodal<'a> {
    pub embeds: &'a [(usize, &'a [f32])],
    pub pos_3d: Ptr,
    pub freq_base: f32,
}

/// Phase 26-D live PLE descriptor: GPU waits for CPU-gathered mapped pinned PLE bytes right
/// before Layer 1 (`idx == pl.layer`), hiding 100% of CPU PLE gather behind Layer 0 execution.
#[derive(Clone, Copy)]
pub(super) struct LivePle {
    pub wait_ready: Ptr,
    pub unpack_coherent: Ptr,
    pub ctrl_seq_dev: Ptr,
    pub ple_ready_dev: Ptr,
    pub timeout_flag_dev: Ptr,
    pub host_ple_dev: Ptr,
    pub wait_live: bool,
}

impl<'a> Batch<'a> {
    pub fn enable_vision_funcs(&mut self, hc_embed_f32: Ptr, mrope_kv: Ptr) {
        self.ops.funcs.insert("hc_embed_f32", hc_embed_f32);
        self.ops.funcs.insert("qwen_gqa_qknorm_mrope_kv", mrope_kv);
    }
}

pub(super) struct Batch<'a> {
    pub width:usize,
    tiles:bool,
    b3:B3Config,
    full:u8,
    decode_bw:u8,
    dedup_moe:u8,
    int8:Option<LoadedModule>,
    marlin:Option<LoadedModule>,
    detail_profile:bool,
    score_wave:Option<LoadedModule>,
    gemm:Option<Gemm>,
    trace_experts:bool,
    b3c: WideKernels,
    moe_width:usize,
    ops:Ops<'a>,
    arena:DeviceBuffer,
    stride:usize,
    groups:DeviceBuffer,
    paired:DeviceBuffer,
    gathered:DeviceBuffer,
    attention:DeviceBuffer,
    value_pairs:Option<DeviceBuffer>,
    io_ids:Option<crate::qwen35::hip_ctx::PinnedBox<[u32; 8]>>,
    journal:Option<Journal<'a>>,
}
// The last row stays live. Earlier rows are saved directly by the
// convolution and DeltaNet kernels, without an inverse recurrence.
enum Saved<'a> {
    Owned(DeviceBuffer),
    Scratch(&'a DeviceBuffer,usize),
}
impl Saved<'_>{
    fn offset(&self,n:usize)->Ptr{
        match self{
            Self::Owned(b)=>b.offset(n),
            Self::Scratch(b,at)=>b.offset(at+n),
        }
    }
}
struct Journal<'a> {
    fast:bool,
    delta:Vec<(Saved<'a>,Saved<'a>)>,
    ple:DeviceBuffer,
    width:usize,
    gdn_s0:bool,
    gdn_lazy:bool,
    split_elim:bool,
    gdn_descs:Option<DeviceBuffer>,
    lazy_dev:Option<DeviceBuffer>,
}
// No shared/routed experts, BF16 indexer, or MTP journal enter this path.
struct Gemm {
    _modules: [LoadedModule;2],
    hc:bool, delta:bool, attn:bool,
}

impl Gemm {
    fn load(o:&mut Ops,mode:&str)->Result<Self>{
        let core=LoadedModule::from_image(&o.hip.api,crate::hip_core::hip_images!("rdna3-fp16-gemm"))?;
        let extra=LoadedModule::from_image(&o.hip.api,crate::hip_core::hip_images!("qwen4-gemm"))?;
        for name in ["gemm_input","dequant_8","gemm_128x128"] {
            o.funcs.insert(name,core.func(&CString::new(name)?)?);
        }
        for name in ["dequant_14","hc_finish"] {
            o.funcs.insert(name,extra.func(&CString::new(name)?)?);
        }
        Ok(Self{_modules:[core,extra],hc:matches!(mode,"1"|"hc"|"hc+delta"|"hc+attn"),
            delta:matches!(mode,"1"|"delta"|"hc+delta"|"delta+attn"),attn:matches!(mode,"1"|"attn"|"hc+attn"|"delta+attn")})
    }
}

// A full chunk uses the new product only above the measured crossover.
// Keep 64-column beta/alpha on the ordered Q8 path.
fn eligible(m:usize,k:usize,n:usize)->bool{
    match (k,n) {
        (256,8192)|(2048,12288|8192)=>m>=128,
        (4096,2048)=>m>=192,
        (8192,260)|(2048,512)=>m==512,
        _=>false,
    }
}

#[test]
fn projection_widths(){
    for m in 1..128 {assert!(!eligible(m,2048,12288));}
    for m in [128,192,256,274,512] {
        assert!(eligible(m,256,8192));
        assert!(!eligible(m,2048,64));
        assert_eq!(eligible(m,4096,2048),m>=192);
        assert_eq!(eligible(m,8192,260),m==512);
    }
}

#[derive(Default,Debug,PartialEq)]
struct WideKernels {
    score: bool,
    value: bool,
    sparse: bool,
    branchless_v: bool,
    shared_fast: bool,
    moe16: bool,
    iq3s: bool,
}

impl WideKernels {
    fn select(auto: bool, gqa: Option<&str>, tile: Option<&str>) -> Self {
        let gqa = gqa.or(if auto {Some("sparse-v")} else {None});
        let both = matches!(gqa, Some("1" | "both"));
        Self {
            score: both || gqa == Some("score"),
            value: both || matches!(gqa,Some("value"|"value-sparse"|"sparse-v")),
            sparse: matches!(gqa,Some("sparse"|"value-sparse"|"sparse-v")),
            branchless_v: gqa == Some("sparse-v"),
            shared_fast:false,
            moe16: tile == Some("1"),
            iq3s: tile == Some("iq3s"),
        }
    }
}

#[test]
fn b3c_controls() {
    assert_eq!(WideKernels::select(true,Some("0"),Some("0")),WideKernels::default());
    assert_eq!(WideKernels::select(false,None,None),WideKernels::default());
    assert!(WideKernels::select(false,Some("score"),None).score);
    assert!(!WideKernels::select(false,Some("score"),None).value);
    assert!(WideKernels::select(false,Some("value"),Some("1")).moe16);
    let combined=WideKernels::select(false,Some("value-sparse"),None);
    assert!(combined.sparse && combined.value && !combined.score && !combined.moe16);
    assert!(!WideKernels::select(false,Some("sparse"),None).value);
    // Replacing pairs of 8-row tiles cannot increase the launch bound.
    for n in 1usize..=512 {
        let rem = n%16;
        assert!(n/16 + rem.div_ceil(8) <= n.div_ceil(8));
        assert!(n/16*16 + (rem/8)*8 + (rem%8).next_power_of_two() <= 2*n);
    }
}

// Only the fixed-K, bit-identical kernels qualified in the microbench.
// Full changes FP32 block reduction order. Keep exact kernels for every
// projection outside the selected groups, including all sub-threshold tails.
const QZ:u8=1;
const OUT:u8=2;
const HC:u8=4;
const GQA:u8=8;
fn full_groups(mode:Option<&str>)->u8{
    match mode {
        Some("full")=>QZ|OUT|HC|GQA,
        Some("full-qz")=>QZ,
        Some("full-delta")=>QZ|OUT,
        Some("full-hc")=>HC,
        Some("full-gqa")=>GQA,
        Some("full-dh")=>QZ|OUT|HC,
        Some("full-dg")=>QZ|OUT|GQA,
        Some("full-hg")=>HC|GQA,
        _=>0,
    }
}
fn full_dense(mask:u8,delta:bool,fmt:usize,k:usize,n:usize,m:usize)->bool{
    if m<64{return false}
    match (delta,fmt,k,n) {
        (true,8|13|14,2048,12288)=>mask&QZ!=0,
        (true,8,4096,2048)=>mask&OUT!=0,
        (false,8,2048,512)=>mask&GQA!=0 && m>=128,
        (false,8,2048,8192)|(false,8,4096,2048)=>mask&GQA!=0,
        _=>false,
    }
}
#[test]
fn full_thresholds(){
    assert_eq!(int8_targets(true,Some("exact")),(true,true));
    for mode in [None,Some("1"),Some("exact"),Some("0")]{assert_eq!(full_groups(mode),0);}
    assert_eq!(full_groups(Some("full")),15);
    for m in [1,2,63,64,127,128,256,512]{
        assert_eq!(full_dense(15,true,14,2048,12288,m),m>=64);
        assert_eq!(full_dense(GQA,false,8,2048,512,m),m>=128);
        assert!(!full_dense(GQA,true,8,4096,2048,m));
        assert!(!full_dense(15,true,8,2048,64,m));
    }
}
// Only the QZ and attention Q shapes won across the full width sweep.
fn ordered_projection(delta:bool,fmt:usize,k:usize,n:usize,m:usize)->Option<&'static str>{
    match (delta,fmt,k,n,m) {
        (true,8,2048,12288,64..=1024)=>Some("i8_v2_2048"),
        (true,13,2048,12288,64..=1024)=>Some("i8_v2_qz_q5k"),
        (true,14,2048,12288,64..=1024)=>Some("i8_v2_qz"),
        (false,8,2048,8192,64..=1024)=>Some("i8_v2_2048"),
        _=>None,
    }
}
#[test]
fn ordered_controls(){
    let g=WideKernels::select(false,Some("sparse-v"),None);
    assert!(g.sparse && g.value && g.branchless_v);
    assert_eq!(g,WideKernels::select(true,None,None));
    assert_eq!(WideKernels::select(true,Some("0"),None),WideKernels::default());
    for m in [1,2,25,63,1025]{
        assert_eq!(ordered_projection(true,13,2048,12288,m),None);
        assert_eq!(ordered_projection(true,14,2048,12288,m),None);
    }
    for m in [64,65,128,512]{
        assert_eq!(ordered_projection(true,8,2048,12288,m),Some("i8_v2_2048"));
        assert_eq!(ordered_projection(true,13,2048,12288,m),Some("i8_v2_qz_q5k"));
        assert_eq!(ordered_projection(true,14,2048,12288,m),Some("i8_v2_qz"));
        assert_eq!(ordered_projection(false,8,2048,8192,m),Some("i8_v2_2048"));
        assert_eq!(ordered_projection(false,8,2048,512,m),None);
        assert_eq!(ordered_projection(true,8,4096,2048,m),None);
    }
}
// Only the XTX wide-Prefill constructor calls this selector. An explicit
// earlier mode also keeps its original MoE path unless requested separately.

// Only the grouped prefill module owns these symbols. Down IQ3_S
// remains controlled independently by QWEN4_MOE_DOWN_FAST.
const EXPERT_WMMA: [(bool,usize,&str);6]=[
    (false,18,"gu_iq3xxs"), (false,21,"gu_iq3s"), (false,23,"gu_iq4xs"),
    (true,23,"down_iq4xs"), (true,12,"down_q4k"), (true,21,"down_iq3s"),
];
const EXPERT_WINNERS:&str="gu_iq3xxs,gu_iq3s,gu_iq4xs,down_iq4xs,down_q4k,down_iq3s";

fn expert_wmma(auto:bool,value:Option<&str>)->Result<Vec<&'static str>>{
    let mut enabled=Vec::new();
    let mode=value.unwrap_or(if auto {"1"} else {"0"});
    if mode=="0"{return Ok(enabled)}
    if mode=="all"{return Ok(EXPERT_WMMA.iter().map(|e|e.2).collect())}
    let mode=if mode=="1"{EXPERT_WINNERS}else{mode};
    for item in mode.split(',').map(str::trim){
        let name=EXPERT_WMMA.iter().find(|e|e.2==item)
            .ok_or_else(||format!("invalid QWEN4_MOE_WMMA_EXPS selection: {item}"))?.2;
        if !enabled.contains(&name){enabled.push(name);}
    }
    Ok(enabled)
}
#[test]
fn expert_prefill_switches()->Result<()>{
    assert_eq!(expert_wmma(true,None)?.join(","),EXPERT_WINNERS);
    assert!(expert_wmma(true,Some("0"))?.is_empty());
    assert!(expert_wmma(false,None)?.is_empty());
    assert_eq!(expert_wmma(true,Some("all"))?.len(),6);
    assert_eq!(expert_wmma(true,Some("1"))?.join(","),EXPERT_WINNERS);
    assert_eq!(expert_wmma(true,Some("gu_iq4xs,down_q4k"))?,["gu_iq4xs","down_q4k"]);
    assert!(expert_wmma(true,Some("unknown_exp")).is_err());
    Ok(())
}

fn ordered_defaults<'a>(auto:bool, mode:Option<&'a str>, down:Option<&str>)->(Option<&'a str>,bool){
    let mode=mode.or(auto.then_some("exact-v3"));
    (mode,down.map_or(auto && mode==Some("exact-v3"),|v|v=="1"))
}

fn v3_targets(mode:Option<&str>)->(bool,bool){
    (matches!(mode,Some("exact-v3"|"exact-v3-qz")),
     matches!(mode,Some("exact-v3"|"exact-v3-q8")))
}

#[test]
fn ordered_v3_switches(){
    assert_eq!(ordered_defaults(true,None,None),(Some("exact-v3"),true));
    assert_eq!(ordered_defaults(false,None,None),(None,false));
    assert_eq!(ordered_defaults(true,Some("exact-v2"),Some("0")),(Some("exact-v2"),false));
    assert_eq!(ordered_defaults(true,Some("0"),None),(Some("0"),false));
    assert_eq!(ordered_defaults(true,None,Some("0")),(Some("exact-v3"),false));
    assert_eq!(ordered_defaults(true,Some("exact-v2"),Some("1")),(Some("exact-v2"),true));
    assert_eq!(v3_targets(Some("exact-v2")),(false,false));
    assert_eq!(v3_targets(Some("exact-v3")),(true,true));
    assert_eq!(v3_targets(Some("exact-v3-qz")),(true,false));
    assert_eq!(v3_targets(Some("exact-v3-q8")),(false,true));
}

fn int8_targets(wide_auto: bool, mode: Option<&str>) -> (bool,bool) {

    match mode {
        None if wide_auto => (true,true),
        Some("1"|"all"|"exact"|"exact-v2"|"exact-v2-qz"|"exact-v2-q8") => (true,true),
        _ if full_groups(mode)!=0 => (true,true),
        Some("qz"|"delta") => (true,false),
        Some("hc"|"q8") => (false,true),
        _ => (false,false),
    }
}

#[test]
fn int8_subset_and_rollback(){
    assert_eq!(int8_targets(true, None), (true,true));
    assert_eq!(int8_targets(true, Some("0")), (false,false));
    assert_eq!(int8_targets(false, None), (false,false));
    assert_eq!(int8_targets(false, Some("1")), (true,true));
    assert_eq!(int8_targets(true, Some("hc")), (false,true));
    assert_eq!(int8_targets(true, Some("qz")), (true,false));
}

pub(super) fn audit_row(hip:&QwenHip,dir:&std::path::Path,pos:usize,layer:usize,label:&str,p:Ptr,n:usize)->Result<()>{
    hip.sync()?;
    let mut data=vec![0;n*4];
    hip.copy_d2h_sync(&mut data,p)?;
    std::fs::write(dir.join(format!("{pos}-{layer}-{label}")),data)?;
    Ok(())
}
impl<'a> Batch<'a>{
 pub fn new(hip:&'a QwenHip,x:&'a Dims,width:usize,stride:usize,fast:bool,wave:bool,moe_width:usize,wide_auto:bool,xtx:bool)->Result<Self>{
    let mut batch=Self::allocate(hip,x,width,stride,None,fast,wave,wide_auto,xtx,0)?;
    let cfg=batch.b3;
    if xtx && fast && width>=64 && batch.gemm.is_none(){
        let gqa=std::env::var("QWEN4_GQA_V3").ok();
        let tile=std::env::var("QWEN4_MOE_TILE16").ok();
        batch.b3c=WideKernels::select(wide_auto,gqa.as_deref(),tile.as_deref());
        batch.b3c.shared_fast=std::env::var("QWEN4_SHARED_FAST")
            .map_or(wide_auto, |s| s=="1");
        eprintln!("qwen4_b3c {:?}",batch.b3c);
        let fast_wmma=std::env::var("QWEN4_PREFILL_FAST_WMMA").as_deref()==Ok("1");
        let fast_v2=fast_wmma && std::env::var("QWEN4_FAST_V2").as_deref()!=Ok("0");
        let mode=std::env::var("QWEN4_INT8_WMMA").ok().or_else(||fast_wmma.then(||"full".to_string()));
        if fast_wmma {
            crate::startup::set("prefill_mode", "fast");
            for name in ["qsa_score_stride","qsa_select_compact","qsa_gqa_scores_compact","qsa_gqa_probs_compact","qsa_gqa_values_compact","qsa_gqa_scores_wmma","qsa_gqa_values_wmma","qsa_gqa_flash_wmma","gu_iq3xxs_fast","gu_iq3s_fast","gu_iq4xs_fast","down_iq4xs_fast","down_q4k_fast","down_iq3s_fast"] {
                if !batch.ops.funcs.contains_key(name) {
                    batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
                }
            }
            if fast_v2 {
                for name in ["moe_tiles_wmma","moe_project_small","qsa_gqa_values_wmma_v2",
                             "qsa_gqa_flash_splitk","qsa_gqa_flash_reduce",
                             "q4_gdn_wy_prep","q4_gdn_wy_sweep",
                             "gu_q4k_fast_v2","gu_q5k_fast_v2","gu_iq3xxs_fast_v2","gu_iq3s_fast_v2","gu_iq4xs_fast_v2",
                             "down_q4k_fast_v2","down_q5k_fast_v2","down_q6k_fast_v2","down_iq3s_fast_v2","down_iq4xs_fast_v2"] {
                    if !batch.ops.funcs.contains_key(name) {
                        batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
                    }
                }
                if std::env::var("QWEN4_P6_A2").as_deref()!=Ok("0") {
                    for name in ["ple_bf16_wmma","q4_router_wmma_bf16","qsa_score_stride_wmma"] {
                        if !batch.ops.funcs.contains_key(name) {
                            batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
                        }
                    }
                }
                if std::env::var("QWEN4_GU_FUSED").as_deref()!=Ok("0") {
                    for name in ["gu_q4k_fused_fast_v2","gu_q5k_fused_fast_v2","gu_iq3xxs_fused_fast_v2","gu_iq3s_fused_fast_v2","gu_iq4xs_fused_fast_v2","moe_small_silu_mul","q4_pack_paired_q8"] {
                        if !batch.ops.funcs.contains_key(name) {
                            batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
                        }
                    }
                }
                let need_moe_v3 = std::env::var("QWEN4_MOE_FAST_V3").as_deref()!=Ok("0");
                let need_qsa_v3 = std::env::var("QWEN4_QSA_FLASH_V3").as_deref()!=Ok("0");
                let need_dense_v3 = std::env::var("QWEN4_DENSE_F16_V3").as_deref()!=Ok("0");
                if need_moe_v3 || need_qsa_v3 || need_dense_v3 {
                    let mm = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("marlin-rdna3-q4k"))?;
                    if need_moe_v3 {
                        for name in ["moe_tiles_wmma_64","down_q4k_fast_v3","gu_iq4xs_fused_fast_v3"] {
                            if let Ok(f) = mm.func(&CString::new(name)?) {
                                batch.ops.funcs.insert(name, f);
                            }
                        }
                    }
                    if need_qsa_v3 {
                        if let Ok(f) = mm.func(c"qsa_gqa_flash_v3") {
                            batch.ops.funcs.insert("qsa_gqa_flash_v3", f);
                        }
                    }
                    if need_dense_v3 {
                        for name in ["mr_q4_q5k_f16_m128","mr_q4_q5k_f16_m64","mr_q4_q6k_f16_m128","mr_q4_q6k_f16_m64","mr_q4_q8_f16_m128","mr_q4_q8_f16_m64","mr_q4_q8_f16_splitk_m64"] {
                            if let Ok(f) = mm.func(&CString::new(name)?) {
                                batch.ops.funcs.insert(name, f);
                            }
                        }
                    }
                    batch.marlin = Some(mm);
                }
            }
        }
        let (requested,fast_down)=ordered_defaults(wide_auto,mode.as_deref(),
            std::env::var("QWEN4_MOE_DOWN_FAST").ok().as_deref());
        let (v3_qz,v3_q8)=v3_targets(requested);
        let mode=if v3_qz || v3_q8 {Some("exact-v2")} else {requested};
        let v4=std::env::var("QWEN4_PREFILL_V4").as_deref()!=Ok("0");
        let exps=expert_wmma(wide_auto,std::env::var("QWEN4_MOE_WMMA_EXPS").ok().as_deref())?;
        for &name in &exps {
            let fun=batch.ops._module.func(&CString::new(name)?)?;
            batch.ops.funcs.insert(name,fun);
        }
        if v4 {
            for name in ["q4_gdn_conv_parallel","q4_gdn_conv_state_tail"] {
                batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
            }
            if std::env::var("QWEN4_GDN_LDS").as_deref()!=Ok("0") {
                batch.ops.funcs.insert("q4_gdn_state_lds",batch.ops._module.func(c"q4_gdn_state_lds")?);
            }
            if batch.ops.compact_sparse {
                for name in ["qsa_gqa_scores_compact_v2","qsa_gqa_values_compact_v2"] {
                    batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
                }
            }
        }
        let b32_exact = !fast_wmma && match std::env::var("QWEN4_B32_EXACT").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => hip.api.verified_xtx,
        };
        if b32_exact {
            for name in [
                "q4_b32_q5k_wave1","q4_b32_q5k_m2","q4_b32_q5k_m3","q4_b32_q5k_m4","q4_b32_q5k_m8",
                "q4_b32_q5k_lds_m3","q4_b32_q5k_lds_m4","q4_b32_q5k_lds_m8",
                "q4_b32_q4k_wave1","q4_b32_dense_any_q5k","q4_b32_dense_any_q4k",
                "q4_b32_moe_down_q4k","q4_b32_moe_down_q5k","q4_b32_moe_down_q4k_dedup",
                "q4_b32_moe_down_shared_q4k_m2","q4_b32_moe_down_shared_q4k_m3",
                "q4_b32_moe_down_shared_q4k_m4","q4_b32_moe_down_shared_q4k_m8",
                "q4_b32_moe_project_small_k","q4_b32_batch_pair_k",
                "q4_b32_q8_wave1","q4_b32_q8_m2","q4_b32_q8_m3","q4_b32_q8_m4","q4_b32_q8_m8",
                "q4_b32_dense_any_q8","q4_b32_q8_pair_cta256",
                "q4_b32_q8_pair_m2","q4_b32_q8_pair_m3","q4_b32_q8_pair_m4","q4_b32_q8_pair_m8",
                "q4_b32_hc_down_split4","q4_b32_hc_down_reduce","q4_b32_hc_down_m1",
                "q4_b32_hc_down_m2","q4_b32_hc_down_m3","q4_b32_hc_down_m4","q4_b32_hc_down_m8",
                "q4_b32_hc_down_any",
                "q4_b32_q6_wave1","q4_b32_q6_m2","q4_b32_q6_m3","q4_b32_q6_m4","q4_b32_q6_m8",
                "q4_b32_dense_any_q6","q4_b32_hc_up_mix_q6_wide","q4_b32_hc_up_mix_q8_wide",
                "q4_b32_moe_gu_iq4xs","q4_b32_moe_gu_dedup_iq4xs",
                "q4_b32_moe_project_small_iq4xs","q4_b32_moe_gu_small_iq4xs","q4_b32_batch_pair_iq4xs",
                "q4_b32_route_shared",
            ] {
                if let Ok(f) = batch.ops._module.func(&CString::new(name)?) {
                    batch.ops.funcs.insert(name, f);
                }
            }
        }
        if v4 && !fast_wmma {
            let need_exact_q5k = std::env::var("QWEN4_EXACT_Q5K_V3").as_deref() != Ok("0");
            let need_exact_moe = std::env::var("QWEN4_EXACT_MOE_V3").as_deref() != Ok("0");
            let need_exact_dense = std::env::var("QWEN4_EXACT_DENSE_V3").as_deref() != Ok("0");
            let need_exact_gqa = std::env::var("QWEN4_EXACT_GQA_V3").as_deref() != Ok("0");
            if b32_exact || need_exact_q5k || need_exact_moe || need_exact_dense || need_exact_gqa {
                let mm = LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("marlin-rdna3-q4k"))?;
                if b32_exact {
                    for name in [
                        "mr_q5k_b32_m64n128", "mr_down_q4k_b32",
                        "mr_q8_b32_m64n128", "mr_q8_b32_m64n64",
                        "mr_q8_b32_splitk_m64n64", "mr_q8_b32_hc_reduce",
                        "mr_q6k_b32_m64n128", "moe_tiles_wmma_64", "gu_iq4xs_fused_fast_v3", "mr_gu_iq4xs_b32_w32",
                    ] {
                        if let Ok(f) = mm.func(&CString::new(name)?) {
                            batch.ops.funcs.insert(name, f);
                        }
                    }
                }
                if need_exact_q5k {
                    if let Ok(f) = mm.func(c"mr_q5k_exact_d1") {
                        batch.ops.funcs.insert("mr_q5k_exact_d1", f);
                    }
                }
                if need_exact_moe {
                    if let Ok(f) = mm.func(c"mr_down_q4k_exact_d2") {
                        batch.ops.funcs.insert("mr_down_q4k_exact_d2", f);
                    }
                }
                if need_exact_dense {
                    for name in ["mr_q8_exact_out_8x4", "mr_q8_exact_k2048_8x4", "mr_q8_exact_k512_d5", "mr_q6k_exact_hc_d5"] {
                        if let Ok(f) = mm.func(&CString::new(name)?) {
                            batch.ops.funcs.insert(name, f);
                        }
                    }
                }
                if need_exact_gqa {
                    if let Ok(f) = mm.func(c"mr_qsa_values_exact_d4") {
                        batch.ops.funcs.insert("mr_qsa_values_exact_d4", f);
                    }
                }
                batch.marlin = Some(mm);
            }
        }
        if v4 && !fast_wmma && !exps.is_empty() {
            batch.ops.funcs.insert("moe_tiles_wmma",batch.ops._module.func(c"moe_tiles_wmma")?);
            batch.ops.funcs.insert("moe_project_small",batch.ops._module.func(c"moe_project_small")?);
            for (base,v2) in [("gu_iq3xxs","gu_iq3xxs_v2"),("gu_iq3s","gu_iq3s_v2"),("gu_iq4xs","gu_iq4xs_v2"),
                              ("down_iq4xs","down_iq4xs_v2"),("down_q4k","down_q4k_v2"),("down_iq3s","down_iq3s_v2")] {
                if exps.contains(&base) {
                    batch.ops.funcs.insert(v2,batch.ops._module.func(&CString::new(v2)?)?);
                }
            }
            for v2 in ["gu_q4k_v2","gu_q5k_v2","down_q5k_v2","down_q6k_v2"] {
                batch.ops.funcs.insert(v2,batch.ops._module.func(&CString::new(v2)?)?);
            }
            if std::env::var("QWEN4_P9B").as_deref()==Ok("1") {
                for name in ["down_q4k_v2_r2_16k","down_q5k_v2_r2_16k"] {
                    batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
                }
            }
            if std::env::var("QWEN4_EXACT_GU_FUSED").as_deref()!=Ok("0") {
                for name in ["gu_iq3xxs_fused_exact_v2","gu_iq3s_fused_exact_v2","gu_iq4xs_fused_exact_v2","moe_small_silu_mul","q4_pack_paired_q8"] {
                    if !batch.ops.funcs.contains_key(name) {
                        batch.ops.funcs.insert(name,batch.ops._module.func(&CString::new(name)?)?);
                    }
                }
            }
        }
        eprintln!("qwen4_moe_wmma={exps:?}");
        if fast_down {
            let fun=batch.ops._module.func(c"moe_down_matrix")?;
            batch.ops.funcs.insert("moe_down_matrix",fun);
        }
        eprintln!("qwen4_ordered v3_qz={v3_qz} v3_q8={v3_q8} fast_down={fast_down}");
        let (qz,hc)=int8_targets(wide_auto,mode);
        let qz=qz && cfg.dense16;
        let hc=hc && cfg.hc_tile==16;
        if qz || hc || batch.b3c.shared_fast {
            let module=LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("qwen4-int8"))?;
            if qz {batch.ops.funcs.insert("i8_fixed_q6",module.func(c"i8_fixed_q6")?);}
            if hc {batch.ops.funcs.insert("i8_fixed_hc",module.func(c"i8_fixed_hc")?);}
            if qz && hc {batch.full=full_groups(mode);}
            if batch.full!=0{
                for name in ["i8_full_q5k","i8_full_q6","i8_full_q8"]{
                    batch.ops.funcs.insert(name,module.func(&CString::new(name)?)?);
                }
                if fast_v2 {
                    for name in ["i8_full64_q5k","i8_full64_q6","i8_full64_q8"]{
                        batch.ops.funcs.insert(name,module.func(&CString::new(name)?)?);
                    }
                    if std::env::var("QWEN4_P6_A2").as_deref()!=Ok("0") {
                        for name in ["i8_full64_q8_splitk","hc_down_splitk_reduce"] {
                            batch.ops.funcs.insert(name,module.func(&CString::new(name)?)?);
                        }
                    }
                    if std::env::var("QWEN4_FULL128").as_deref()!=Ok("0") {
                        for name in ["i8_full128_q5k","i8_full128_q6","i8_full128_q8","i8_shared_gu_pack"] {
                            batch.ops.funcs.insert(name,module.func(&CString::new(name)?)?);
                        }
                    }
                }
                eprintln!("qwen4 full integer WMMA mask={} fast_v2={fast_v2}",batch.full);
            }
            let v4=std::env::var("QWEN4_PREFILL_V4").as_deref()!=Ok("0");
            let v2_qz=qz && matches!(mode, Some("exact-v2"|"exact-v2-qz"));
            let v2_q8=hc && cfg.dense16 && matches!(mode, Some("exact-v2"|"exact-v2-q8"));
            let exact_hc=hc && cfg.dense16 && batch.full!=0 && batch.full&HC==0;
            for (enabled,name) in [(v3_qz && v2_qz,"i8_qz2"),
                                   (v4 && v2_qz,"i8_v2_qz_q5k"),
                                   (v4 && v2_qz && std::env::var("QWEN4_P9B").as_deref()==Ok("1"),"i8_v2_qz_q5k_r2"),
                                   (v4 && (v2_q8 || exact_hc),"i8_v2_hc_q6k"),
                                   (v3_q8 && v2_q8,"i8_out8x2"),((v3_q8 && v2_q8) || exact_hc,"i8_hc8x2"),
                                   (v2_qz,"i8_v2_qz"),(v2_q8,"i8_v2_2048"),
                                   (v2_q8 || exact_hc,"i8_v2_256"),(batch.b3c.shared_fast,"i8_v2_512")] {
                if enabled {batch.ops.funcs.insert(name,module.func(&CString::new(name)?)?);}
            }
            eprintln!("qwen4_ordered v2_qz={v2_qz} v2_q8={v2_q8}");
            batch.int8=Some(module);
        }
        eprintln!("qwen4_int8 qz={qz} hc={hc} mode={requested:?}");
    }
    eprintln!("qwen4_b3 hc={} ple={} router={} dense16={} min=64",
        cfg.hc_tile,cfg.ple_tile,cfg.router_tile,cfg.dense16);
    if fast && x.ne==256 && x.top==8 && width<=1024 {
        batch.moe_width=moe_width;
    }
    Ok(batch)
 }
 pub fn verifier(hip:&'a QwenHip,x:&'a Dims,width:usize,stride:usize,layers:&[Layer],pl:&PleLayer,
                 fast:bool,decode_bw:u8,scratch:Option<&'a Self>)->Result<Self>{
    // Verification and prompt batching are serialized on one stream.
    // Never borrow the verifier's own arena (also used for draft catch-up).
    let mut cursor=0;
    let mut save=|len:usize|->Result<Saved<'a>>{
        let bytes=(width-1)*len;
        if let Some(b)=scratch{
            if cursor+bytes<=b.arena.len(){
                let at=cursor;
                cursor+=bytes;
                return Ok(Saved::Scratch(&b.arena,at));
            }
        }
        Ok(Saved::Owned(hip.alloc(bytes)?))
    };
    let mut delta=Vec::new();
    let mut desc_words: Vec<u64> = Vec::new();
    for l in layers {
        if let Mixer::Delta{history,state,..}=&l.mix{
            let h_saved = save(history.len())?;
            let s_saved = save(state.len())?;
            desc_words.push(history.ptr() as usize as u64);
            desc_words.push(h_saved.offset(0) as usize as u64);
            desc_words.push(state.ptr() as usize as u64);
            desc_words.push(s_saved.offset(0) as usize as u64);
            delta.push((h_saved, s_saved));
        }
    }
    let gdn_s0 = phase20_flag(hip, "QWEN4_P20_GDN_JOURNAL")
        && decode_bw != 0
        && width >= 3
        && x.kh <= x.vh
        && x.vh % 4 == 0
        && x.vd == 128
        && !delta.is_empty();
    let gdn_lazy = phase24_flag(hip, "QWEN4_P24_GDN_LAZY")
        && gdn_s0
        && width >= 7;
    let split_elim = phase24_flag(hip, "QWEN4_P24_SPLIT_ELIM")
        && gdn_lazy;
    let gdn_descs = if gdn_s0 {
        let bytes: Vec<u8> = desc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let buf = hip.alloc(bytes.len())?;
        hip.copy_h2d_sync(buf.ptr(), &bytes)?;
        Some(buf)
    } else {
        None
    };
    let lazy_dev = if gdn_lazy { Some(hip.alloc(16)?) } else { None };
    let ple_bytes = if gdn_lazy { pl.history.len().max(2 * 8 * x.hidden * 4) } else { pl.history.len() };
    Self::allocate(hip,x,64,stride,Some(Journal{fast,delta,ple:hip.alloc(ple_bytes)?,width,gdn_s0,gdn_lazy,split_elim,gdn_descs,lazy_dev}),false,false,false,false,decode_bw)
 }
 fn allocate(hip:&'a QwenHip,x:&'a Dims,width:usize,stride:usize,journal:Option<Journal<'a>>,fast:bool,wave:bool,wide_auto:bool,xtx:bool,decode_bw:u8)->Result<Self>{
    let module=LoadedModule::from_image(&hip.api,if journal.is_some(){crate::hip_core::hip_images!("qwen4-mtp")}else{crate::hip_core::hip_images!("qwen4-batch")})?;
    let mut funcs=BTreeMap::new();
    for name in "dense_batch_8_8 dense_batch_8_13 dense_batch_8_14 batch_embed batch_embed_q5k batch_ple_conv batch_split batch_group batch_gather batch_pair batch_shared batch_scatter hc_norm hc_norm_pack hc_down_act hc_up_wave hc_mix_pack hc_add ple_bf16 ple_gate qwen_pack_q8 dense_proj qwen_gdn_conv_silu_l2 qwen_gdn_state_step qwen_gdn_norm_gate_pack qwen_gqa_qknorm_rope_kv qsa_store qsa_norm qsa_score qsa_select qsa_mask qwen_gqa_scores qwen_gqa_probs qwen4_gqa_values q4_router_rows q4_router_select q4_product_pack q4_merge_add".split_whitespace(){
        funcs.insert(name,module.func(&CString::new(name)?)?);
    }
    if journal.is_some(){
        for &name in decode_graph::SYMBOLS{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    if xtx && journal.is_none() && fast && width>=64 {
        for name in ["batch_score_shared","batch_value_shared","batch_score_skip","batch_prob_skip","batch_v_both","batch_v_skip","batch_pair_64_8","batch_pair_16_8","moe_tiles16","moe_project16"]{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    if journal.is_none(){
        for name in ["moe_tiles","moe_gather","moe_project","q4_merge_add_direct"]{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    let b3=if journal.is_none() {
        let explicit=std::env::var("QWEN4_PREFILL_B3").ok();
        B3Config::parse(crate::autoconfig::q4_b3_mode(wide_auto,explicit.as_deref()))
    }else{B3Config::default()};
    if b3.dense16 {
        for name in ["dense_batch_16_8","dense_batch_16_13","dense_batch_16_14"] {
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    if b3.hc_tile==8 {
        for name in ["hc_down_tile_8","hc_up_tile_8"] { funcs.insert(name,module.func(&CString::new(name)?)?); }
    }else if b3.hc_tile==16 {
        for name in ["hc_down_tile_16","hc_up_tile_16"] { funcs.insert(name,module.func(&CString::new(name)?)?); }
    }
    if b3.ple_tile==8 {
        funcs.insert("ple_bf16_tile_8",module.func(c"ple_bf16_tile_8")?);
    }else if b3.ple_tile==16 {
        funcs.insert("ple_bf16_tile_16",module.func(c"ple_bf16_tile_16")?);
    }
    if b3.router_tile==8 {
        funcs.insert("q4_router_tile_8",module.func(c"q4_router_tile_8")?);
    }else if b3.router_tile==16 {
        funcs.insert("q4_router_tile_16",module.func(c"q4_router_tile_16")?);
    }
    debug_assert!(!fast || journal.is_none());
    let compact_sparse=match std::env::var("QWEN4_SPARSE_COMPACT").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => x.limit>4096,
    };
    if compact_sparse {
        for name in ["qsa_score_stride","qsa_select_compact","qsa_gqa_scores_compact","qsa_gqa_probs_compact","qsa_gqa_values_compact"] {
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    let value_pairs=if !compact_sparse && fast && x.limit%2==0 {
        for name in ["batch_v_pairs","batch_v_reduce"]{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
        Some(hip.alloc(x.limit*x.kv*x.hd*2)?)
    } else { None };
    if journal.as_ref().is_some_and(|j|j.fast){
        for name in ["mtp_split","mtp_q8_pair","mtp_down"]{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    if journal.is_some(){
        for name in ["mtp_pair","mtp_rank","mtp_groups","qwen_vocab_argmax","dense_batch_8_12"]{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
        if decode_bw!=0 {
            for name in BW_SYMBOLS {
                funcs.insert(name,module.func(&CString::new(name)?)?);
            }
            for name in BW_MTP_SYMBOLS {
                #[cfg(feature="qwen4-logits-test")]
                let symbol = name.replace("q4_bw_q6_argmax_", "q4_audit_argmax_");
                #[cfg(not(feature="qwen4-logits-test"))]
                let symbol = name;
                funcs.insert(name,module.func(&CString::new(symbol)?)?);
            }
            let b32_exact = match std::env::var("QWEN4_B32_EXACT").ok().as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => hip.api.verified_xtx,
            };
            if b32_exact {
                for name in [
                    "q4_b32_q5k_wave1","q4_b32_q5k_m2","q4_b32_q5k_m3","q4_b32_q5k_m4","q4_b32_q5k_m8",
                    "q4_b32_q5k_lds_m3","q4_b32_q5k_lds_m4","q4_b32_q5k_lds_m8",
                    "q4_b32_q4k_wave1","q4_b32_dense_any_q5k","q4_b32_dense_any_q4k",
                    "q4_b32_moe_down_q4k","q4_b32_moe_down_q5k","q4_b32_moe_down_q4k_dedup",
                    "q4_b32_moe_down_shared_q4k_m2","q4_b32_moe_down_shared_q4k_m3",
                    "q4_b32_moe_down_shared_q4k_m4","q4_b32_moe_down_shared_q4k_m8",
                    "q4_b32_moe_down_shared_iq4xs_m2","q4_b32_moe_down_shared_iq4xs_m3",
                    "q4_b32_moe_down_shared_iq4xs_m4","q4_b32_moe_down_shared_iq4xs_m8",
                    "q4_b32_moe_down_shared_iq3s_m2","q4_b32_moe_down_shared_iq3s_m3",
                    "q4_b32_moe_down_shared_iq3s_m4","q4_b32_moe_down_shared_iq3s_m8",
                    "q4_b32_batch_pair_k",
                    "q4_b32_q8_wave1","q4_b32_q8_m2","q4_b32_q8_m3","q4_b32_q8_m4","q4_b32_q8_m8",
                    "q4_b32_dense_any_q8","q4_b32_q8_pair_cta256",
                    "q4_b32_q8_pair_m2","q4_b32_q8_pair_m3","q4_b32_q8_pair_m4","q4_b32_q8_pair_m8",
                    "q4_b32_hc_down_split4","q4_b32_hc_down_reduce","q4_b32_hc_down_m1",
                    "q4_b32_hc_down_m2","q4_b32_hc_down_m3","q4_b32_hc_down_m4","q4_b32_hc_down_m8",
                    "q4_b32_hc_down_any",
                    "q4_b32_q6_wave1","q4_b32_q6_m2","q4_b32_q6_m3","q4_b32_q6_m4","q4_b32_q6_m8",
                    "q4_b32_dense_any_q6","q4_b32_hc_up_mix_q6_wide","q4_b32_hc_up_mix_q8_wide",
                    "q4_b32_moe_gu_iq4xs","q4_b32_moe_gu_dedup_iq4xs",
                    "q4_b32_batch_pair_iq4xs","q4_b32_route_shared",
                    "q4_b32_gdn_conv_silu_l2_ba_lazy",
                    "q4_b32_router_shared_gu_m2","q4_b32_router_shared_gu_m3",
                    "q4_b32_router_shared_gu_m4","q4_b32_router_shared_gu_m8",
                ] {
                    if let Ok(f) = module.func(&CString::new(name)?) {
                        funcs.insert(name, f);
                    }
                }
            }
        }
    }
    let stride=stride*width;
    let arena_bytes = 23 * stride;
    #[cfg(feature="qwen4-logits-test")]
    let arena_bytes = arena_bytes + if journal.is_some() {
        AUDIT_OFFSET + 8 * 248_320 * 4
    } else { 0 };
    let arena=hip.alloc(arena_bytes)?;
    let [packed,normed,low,gates,mixed]=std::array::from_fn(|i|arena.offset(i*stride));
    let qsa_scores=if x.limit>65536 {Some(hip.alloc(width*(x.limit/POOL)*4)?)}else{None};
    let ops=Ops{hip,x,hc_fused:true,compact_sparse,qsa_scores,funcs,_module:module,packed,normed,low,gates,mixed};
    let slots=x.top*width;
    let score_wave=if journal.is_none() && wave{
        let image=LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("qwen4-score"))?;
        Some(image)
    }else{None};
    let mut ops=ops;
    if let Some(image)=&score_wave {
        ops.funcs.insert("q4_scores_wave",image.func(c"q4_scores_wave")?);
    }
    let trace_experts=journal.is_none() && std::env::var("QWEN4_EXPERT_TRACE").as_deref()==Ok("1");
    let detail_profile=(journal.is_none() && std::env::var("QWEN4_PROFILE").as_deref()==Ok("detail"))
        || (journal.is_some() && std::env::var("QWEN4_DFLASH_PROF_DETAIL").as_deref()==Ok("1"));
    let gemm=if fast && width>128 && journal.is_none() {
        match std::env::var("QWEN4_GEMM_PREFILL").as_deref() {
            Ok(mode @ ("1"|"hc"|"delta"|"attn"|"hc+delta"|"hc+attn"|"delta+attn"))=>Some(Gemm::load(&mut ops,mode)?),
            _=>None,
        }
    }else{None};
    let min_attention=if gemm.is_some(){16<<20}else{0};
    let attn_stride=if compact_sparse {2056} else {x.limit};
    let full_attn_bytes = x.heads * attn_stride * width * 4;
    let qsa_flash_v3_active = journal.is_none()
        && hip.api.verified_xtx
        && compact_sparse
        && x.hd == 256
        && x.heads == x.kv * 8
        && std::env::var("QWEN4_PREFILL_FAST_WMMA").as_deref() == Ok("1")
        && std::env::var("QWEN4_FAST_V2").as_deref() != Ok("0")
        && std::env::var("QWEN4_QSA_FLASH_V3").as_deref() != Ok("0");
    let attn_bytes = if qsa_flash_v3_active {
        // Phase C3 qsa_gqa_flash_v3 uses 0 B of self.attention; size only for q4_gdn_wy_prep,
        // m < 64 tail compact QSA, and optional gemm (-94.5 MiB at width=1024).
        let wy_bytes = 4 * x.vh * width * 128 * 2 + x.vh * width * 32 * 2 + x.vh * (width / 32) * 4;
        let tail_bytes = x.heads * attn_stride * width.min(64) * 4;
        wy_bytes.max(tail_bytes).max(min_attention).min(full_attn_bytes)
    } else {
        full_attn_bytes.max(min_attention)
    };
    let dedup_moe=if journal.is_some() && decode_bw!=0 {
        match std::env::var("QWEN4_MOE_DEDUP").as_deref() {
            Ok("0") => 0u8,
            Ok("pair") => 1u8,
            Ok("moe") => 2u8,
            _ => 3u8,
        }
    } else { 0u8 };
    let io_ids = optional_pinned(
        journal.is_some() && phase20_flag(hip, "QWEN4_P20_PINNED_READ"),
        "verify IDs", || hip.pinned([0u32; 8]),
    );
    Ok(Self{b3c:WideKernels::default(),full:0,decode_bw,dedup_moe,int8:None,marlin:None,moe_width:0,io_ids,journal,value_pairs,score_wave,trace_experts,detail_profile,b3,gemm,tiles:std::env::var("QWEN4_PREFILL_TILES").as_deref()!=Ok("0"),ops,width,arena,stride,groups:hip.alloc((4*slots+2)*4)?,
        paired:hip.alloc((2*slots+width)*x.d.max(x.ff)*4)?,
        gathered:hip.alloc((2*slots+width)*x.d.max(x.ff)/32*40)?,
        attention:hip.alloc(attn_bytes)?})
 }

 // Resolve E7 once before graph capture, only on the DFlash verifier.
 pub fn configure_e7(&mut self)->Result<()> {
    let o=&mut self.ops;
    if !o.hip.api.verified_xtx || !o.funcs.contains_key("q4_b32_q8_m2") {return Ok(())}
    for (flag, names) in [
        ("QWEN4_E7_HC", &[("q4_b32_hc_down_m2","q4_e7_hc_m2"),("q4_b32_hc_down_m3","q4_e7_hc_m3"),("q4_b32_hc_down_m4","q4_e7_hc_m4")][..]),
        ("QWEN4_E7_Q8", &[("q4_b32_q8_m2","q4_e7_q8_m2"),("q4_b32_q8_m3","q4_e7_q8_m3"),("q4_b32_q8_m4","q4_e7_q8_m4")][..]),
        ("QWEN4_E7_H8", &[("q4_b32_hc_down_m8","q4_e7_hc_m8")][..]),
        ("QWEN4_E7_Q8_WIDE", &[("q4_b32_q8_m8","q4_e7_q8_m8")][..]),
        ("QWEN4_E7_UP", &[("q4_e7_hc_up_pair","q4_e7_hc_up_pair")][..]),
    ] {
        if std::env::var(flag).as_deref()!=Ok("0") {
            for &(key,symbol) in names {
                o.funcs.insert(key,o._module.func(&CString::new(symbol)?)?);
            }
            eprintln!("{flag}=1");
        }
    }
    Ok(())
 }
 pub fn residual(&self)->Ptr{ self.arena.offset(5*self.stride) }
 pub fn scratch_logits(&self)->Ptr{ self.arena.offset(0) }
 pub fn sample_workspace(&self)->Ptr{ self.arena.offset(22*self.stride) }
 pub fn decode_bw(&self)->u8{ self.decode_bw }
 pub fn gdn_lazy(&self)->bool{ self.journal.as_ref().is_some_and(|j|j.gdn_lazy) }
 pub fn draft_eh(&self, eh:Matrix, en:Ptr, hn:Ptr, packed:Ptr, out:Ptr)->Result<()>{
    let o=&self.ops;
    go!(o,"mtp_pair",(16,4,1),64,0;en,hn,packed);
    go!(o,"dense_proj",(grid(eh.n,16).0,4,1),128,0;eh.w,eh.fmt,packed,out,eh.k,eh.n,0,0);
    Ok(())
 }

 pub fn run(&self,layers:&[Layer],pl:&PleLayer,embed:Ptr,embed_fmt:u32,tokens:&[u32],features:Ptr,
            pos:usize,position:Ptr,events:&mut Option<PrefillEvents>,audit:Option<&std::path::Path>,
            graph:bool,fused:bool,tap:Option<&super::dflash::TapSink<'_>>)->Result<()>{
    self.run_inner(layers,pl,embed,embed_fmt,tokens,features,pos,position,events,audit,graph,fused,tap,None,None,0,None)
 }

 pub fn run_lazy(&self,layers:&[Layer],pl:&PleLayer,embed:Ptr,embed_fmt:u32,tokens:&[u32],features:Ptr,
            pos:usize,position:Ptr,lazy:[i32;4],lazy_ptr:Option<Ptr>,events:&mut Option<PrefillEvents>,
            audit:Option<&std::path::Path>,graph:bool,fused:bool,tap:Option<&super::dflash::TapSink<'_>>)->Result<()>{
    let cur_split = ((lazy[3] >> 8) & 0xFF) as usize;
    let lp = if let Some(p) = lazy_ptr {
        Some(p)
    } else if let Some(dev) = self.journal.as_ref().and_then(|j| j.lazy_dev.as_ref()) {
        let mut raw = [0u8; 16];
        for i in 0..4 { raw[i*4..i*4+4].copy_from_slice(&lazy[i].to_le_bytes()); }
        self.ops.hip.copy_h2d_sync(dev.ptr(), &raw)?;
        Some(dev.ptr())
    } else {
        None
    };
    self.run_inner(layers,pl,embed,embed_fmt,tokens,features,pos,position,events,audit,graph,fused,tap,None,lp,cur_split,None)
 }

 /// Phase 26-D: Records the verify graph with deferred Layer-1 live PLE wait+unpack and
 /// dynamic GPU-selected 2-branch tree QSA (`*_split_lazy` reading `cur_split` from `lazy_ptr`).
 #[allow(clippy::too_many_arguments)]
 pub fn run_lazy_live(
    &self,
    layers: &[Layer],
    pl: &PleLayer,
    embed: Ptr,
    embed_fmt: u32,
    m: usize,
    features: Ptr,
    pos: usize,
    position: Ptr,
    lazy_ptr: Ptr,
    fused: bool,
    tap: Option<&super::dflash::TapSink<'_>>,
    live_ple: LivePle,
 ) -> Result<()> {
    let dummy_toks = [0u32; 8];
    self.run_inner(
        layers,
        pl,
        embed,
        embed_fmt,
        &dummy_toks[..m],
        features,
        pos,
        position,
        &mut None,
        None,
        true,
        fused,
        tap,
        None,
        Some(lazy_ptr),
        0,
        Some(live_ple),
    )
 }

 pub fn p26d_load_stage(&self, host_stage_dev: Ptr, dev_stage: Ptr) -> Result<()> {
    let o = &self.ops;
    go!(o, "q4_p26d_load_stage", (1, 1, 1), 32, 0; host_stage_dev, dev_stage);
    Ok(())
 }

 pub fn p26d_publish_ids(&self, m: usize, ctrl_seq_dev: Ptr, mailbox_ver_dev: Ptr) -> Result<()> {
    let o = &self.ops;
    let result = self.arena.offset(22 * self.stride + 2048);
    go!(o, "q4_p26d_publish_ids", (1, 1, 1), 32, 0; result, m as i32, ctrl_seq_dev, mailbox_ver_dev);
    Ok(())
 }

 pub fn flush_lazy(&self,pl:&PleLayer,prev_keep:usize,prev_pos:usize,prev_parity:i32,prev_split:usize)->Result<()>{
    if prev_keep == 0 { return Ok(()); }
    let j = self.journal.as_ref().ok_or("missing journal")?;
    if !j.gdn_lazy { return Ok(()); }
    let o = &self.ops;
    let x = o.x;
    let h = x.hidden;
    let hist = x.dil * (x.kern - 1);
    let parity_and_split = (prev_parity & 1) | ((prev_split as i32 & 0xFF) << 8);
    go!(o,"q4_ple_flush",grid(h,256),256,0;
        pl.history.ptr(),j.ple.ptr(),h as i32,hist as i32,prev_pos as i32,prev_keep as i32,parity_and_split);
    let descs = j.gdn_descs.as_ref().ok_or("missing gdn_descs")?;
    go!(o,"q4_gdn_flush_all",(x.vh as u32,8,j.delta.len() as u32),128,0;
        descs.ptr(),x.conv as i32,x.kh as i32,x.vh as i32,prev_keep as i32,parity_and_split);
    Ok(())
 }

 /// Phase 26-B: Compacts Branch B KV rows (`kc`, `vc`, `w.raw`) from `pos + split` -> `pos + 1`
 /// and refreshes any completed 4-token QSA `w.pool` slot on Branch B wins (`keep >= 2`),
 /// maintaining 100% 0-bit exactness with M1 scalar decode across all 10 QSA attention layers.
 pub fn compact_branch_b_kv(&self, layers: &[Layer], pos: usize, split: usize, keep: usize) -> Result<()> {
    if keep <= 1 || split == 0 {
        return Ok(());
    }
    let o = &self.ops;
    let x = o.x;
    let hip = o.hip;
    let n_copy = keep - 1;
    debug_assert!(split >= 1 + n_copy, "Branch B KV compaction must be non-overlapping");
    let kv_row_bytes = x.kv * x.hd * 2;
    let raw_row_bytes = 128 * 2;
    let recompute_pool = index_grid(pos, keep).0;
    for l in layers {
        if let Mixer::Attn { index, kc, vc, .. } = &l.mix {
            mtp::copy(
                hip,
                kc.offset((pos + 1) * kv_row_bytes),
                kc.offset((pos + split) * kv_row_bytes),
                n_copy * kv_row_bytes,
            )?;
            mtp::copy(
                hip,
                vc.offset((pos + 1) * kv_row_bytes),
                vc.offset((pos + split) * kv_row_bytes),
                n_copy * kv_row_bytes,
            )?;
            if let Some(w) = index {
                mtp::copy(
                    hip,
                    w.raw.offset((pos + 1) * raw_row_bytes),
                    w.raw.offset((pos + split) * raw_row_bytes),
                    n_copy * raw_row_bytes,
                )?;
                if recompute_pool {
                    go!(o, "qsa_norm", (1, keep as u32, 1), 128, 0;
                        o.low, w.raw.ptr(), w.pool.ptr(), w.qn, w.kn, pos, x.eps.to_bits(), x.theta.to_bits());
                }
            }
        }
    }
    Ok(())
 }

 pub fn run_mm(&self,layers:&[Layer],pl:&PleLayer,embed:Ptr,embed_fmt:u32,tokens:&[u32],features:Ptr,
               pos:usize,position:Ptr,events:&mut Option<PrefillEvents>,
               tap:Option<&super::dflash::TapSink<'_>>,
               mm:&BatchMultimodal<'_>)->Result<()>{
    self.run_inner(layers,pl,embed,embed_fmt,tokens,features,pos,position,events,None,false,false,tap,Some(mm),None,0,None)
 }

 #[allow(clippy::too_many_arguments)]
 fn run_inner(&self,layers:&[Layer],pl:&PleLayer,embed:Ptr,embed_fmt:u32,tokens:&[u32],features:Ptr,
            pos:usize,position:Ptr,events:&mut Option<PrefillEvents>,audit:Option<&std::path::Path>,
            graph:bool,fused:bool,tap:Option<&super::dflash::TapSink<'_>>,
            mm:Option<&BatchMultimodal<'_>>,lazy_ptr:Option<Ptr>,cur_split:usize,live_ple:Option<LivePle>)->Result<()>{
    let step=graph.then_some(position);
    let o=&self.ops;
    let x=o.x;
    let d=x.d;
    let h=x.hidden;
    let m=tokens.len();
    let verify_fast=self.journal.as_ref().is_some_and(|j|j.fast);
    let bw=if self.journal.is_some() && matches!(m,2|3|4|8) {self.decode_bw}else{0};
    let use_lazy = lazy_ptr.is_some()
        && self.journal.as_ref().is_some_and(|j| j.gdn_lazy)
        && o.funcs.contains_key("q4_gdn_state_step_lazy")
        && o.funcs.contains_key("graph_ple_conv_lazy");
    let mut delta_idx=0;
    if let Some(j)=&self.journal{
        if m<2 || m>j.width{return Err("bad verification width".into())}
        if !use_lazy {
            mtp::copy(o.hip,j.ple.ptr(),pl.history.ptr(),pl.history.len())?;
        }
    }
    let z=m as u32;
    let [state,qz,k,v,qn,kn,gate,branch,scores,ids,weights,up,down,qkv,zout,controls,tok]=
        std::array::from_fn(|i|self.arena.offset((i+5)*self.stride));
    let Ops{low,normed,packed,mixed,gates,..}=*o;
    let inject=low.wrapping_byte_add(m*x.r*4);
    let gz=|n:usize,t:usize|(n.div_ceil(t) as u32,1,z);
    let gy=|n:usize,t:usize|(n.div_ceil(t) as u32,z,1);
    let b3=self.b3.for_rows(m);
    let tile=self.tiles && m>=8;
    let matrix=|w:Matrix,input:Ptr,out:Ptr|->Result<()>{
        if w.fmt==13 && o.funcs.contains_key("q4_b32_dense_any_q5k") {
            if m>=16 && w.k%256==0 && o.funcs.contains_key("mr_q5k_b32_m64n128") {
                go!(o,"mr_q5k_b32_m64n128",(grid(w.n,128).0,grid(m,64).0,1),256,0;w.w,input,out,w.k,w.n,m);
            }else{
                go!(o,"q4_b32_dense_any_q5k",(grid(w.n,4).0,m as u32,1),128,0;w.w,input,out,w.k,w.n,m);
            }
            return Ok(());
        }
        if w.fmt==12 && o.funcs.contains_key("q4_b32_dense_any_q4k") {
            go!(o,"q4_b32_dense_any_q4k",(grid(w.n,4).0,m as u32,1),128,0;w.w,input,out,w.k,w.n,m);
            return Ok(());
        }
        if w.fmt==8 && o.funcs.contains_key("q4_b32_dense_any_q8") {
            if m>=32 && w.n>=1024 && w.n%128==0 && o.funcs.contains_key("mr_q8_b32_m64n128") {
                go!(o,"mr_q8_b32_m64n128",(grid(w.n,128).0,grid(m,64).0,1),256,0;w.w,input,out,w.k,w.n,m);
            }else if m>=16 && w.n>=256 && w.n%64==0 && o.funcs.contains_key("mr_q8_b32_m64n64") {
                go!(o,"mr_q8_b32_m64n64",(grid(w.n,64).0,grid(m,64).0,1),128,0;w.w,input,out,w.k,w.n,m);
            }else{
                go!(o,"q4_b32_dense_any_q8",(grid(w.n,4).0,m as u32,1),128,0;w.w,input,out,w.k,w.n,m);
            }
            return Ok(());
        }
        if tile && matches!(w.fmt,8|13|14){
            if b3.dense16 && m>=16 {
                let name=match w.fmt{8=>"dense_batch_16_8",13=>"dense_batch_16_13",_=>"dense_batch_16_14"};
                go!(o,name,(grid(w.n,4).0,grid(m,16).0,1),128,0;w.w,w.fmt,input,out,w.k,w.n,0,0,m);
            }else{
                let name=match w.fmt{8=>"dense_batch_8_8",13=>"dense_batch_8_13",_=>"dense_batch_8_14"};
                go!(o,name,(grid(w.n,4).0,grid(m,8).0,1),128,0;w.w,w.fmt,input,out,w.k,w.n,0,0,m);
            }
        }else{
            go!(o,"dense_proj",gy(w.n,16),128,0;w.w,w.fmt,input,out,w.k,w.n,0,0);
        }
        Ok(())
    };
    // Plane 22 is outside the live [0,21] range. Score storage is idle
    // before QK and after value reduction on this same stream.
    let product=|w:Matrix,out:Ptr|->Result<()>{
        let a=self.arena.offset(22*self.stride);
        let b=self.attention.ptr();
        let stripe=4096.min(w.n);
        if m>self.width || (m*w.k).div_ceil(1024)*2048>self.stride ||
           stripe*w.k*2>self.attention.len(){return Err("Q4 GEMM bounds".into())}
        // HC rank 256 may round up by at most three rows inside the same plane.
        go!(o,"gemm_input",grid(m*w.k,1024),128,0;packed,a);
        for first in (0..w.n).step_by(stripe){
            let count=stripe.min(w.n-first);
            let name=if w.fmt==14{"dequant_14"}else{"dequant_8"};
            go!(o,name,grid(count*w.k,1024),128,0;w.w,b,w.k,first,count);
            go!(o,"gemm_128x128",(count.div_ceil(128) as u32,m.div_ceil(128) as u32,1),128,0;a,b,out,m,count,w.k,w.n,first);
        }
        Ok(())
    };
    let gemm=self.gemm.as_ref().filter(|_|m>=128);
    let p20_q6_lds_m8 = phase20_flag(o.hip, "QWEN4_P20_Q6_LDS_M8");
    let p20_router_fuse = phase20_flag(o.hip, "QWEN4_P20_ROUTER_FUSE");
    let p20_down_fuse = phase20_flag(o.hip, "QWEN4_P20_DOWN_FUSE");
    let p20_merge_fuse = phase20_flag(o.hip, "QWEN4_P20_MERGE_FUSE");
    let p20_hc_up_wide = phase20_flag(o.hip, "QWEN4_P20_HC_UP_WIDE");
    let p24_verify_k = phase24_flag(o.hip, "QWEN4_P24_VERIFY_KERNELS");
    let p30_moe_pack_fuse = o.hip.api.verified_xtx
        && std::env::var("QWEN4_PHASE30").as_deref() != Ok("0")
        && std::env::var("QWEN4_P30_MOE_PACK_FUSE").as_deref() == Ok("1");
    let dense=|w:Matrix,out:Ptr,delta:bool|{
        if bw&BW_DENSE!=0 {
            if delta && (w.fmt,w.k,w.n)==(14,2048,12288) {
                if m == 8 && p20_q6_lds_m8 && o.funcs.contains_key("q4_bw_q6_lds_m8") {
                    go!(o,"q4_bw_q6_lds_m8",(384,1,1),128,0;w.w,packed,out,w.k as i32,w.n as i32);
                } else {
                    match m {
                        2 => { go!(o,"q4_bw_q6_m2",(grid(w.n,4).0,1,1),128,0;w.w,packed,packed.wrapping_byte_add((w.k/32)*40),out,out.wrapping_byte_add(w.n*4),w.k,w.n); }
                        3 => { go!(o,"q4_bw_q6_m3",(grid(w.n,4).0,1,1),128,0;w.w,packed,out,w.k,w.n); }
                        4 => { go!(o,"q4_bw_q6_m4",(grid(w.n,4).0,1,1),128,0;w.w,packed,out,w.k,w.n); }
                        8 => { go!(o,"q4_bw_q6_m8",(grid(w.n,4).0,1,1),128,0;w.w,packed,out,w.k,w.n); }
                        _ => unreachable!(),
                    }
                }
                return Ok(())
            } else if delta && (w.fmt,w.k,w.n)==(13,2048,12288) {
                let b32 = o.funcs.contains_key("q4_b32_q5k_m2");
                let kname=match (b32, m) {
                    (true, 2)=>"q4_b32_q5k_m2", (true, 3)=>"q4_b32_q5k_m3", (true, 4)=>"q4_b32_q5k_m4", (true, _)=>"q4_b32_q5k_m8",
                    (false, 2)=>"q4_bw_q5k_m2", (false, 3)=>"q4_bw_q5k_m3", (false, 4)=>"q4_bw_q5k_m4", (false, _)=>"q4_bw_q5k_m8",
                };
                go!(o,kname,(grid(w.n,4).0,1,1),128,0;w.w,packed,out,w.k,w.n);
                return Ok(())
            } else if w.fmt==8 && matches!((w.k,w.n),(4096,2048)|(2048,8192)|(2048,12288)) {
                let b32 = o.funcs.contains_key("q4_b32_q8_m2");
                let kname=match (b32, m) {
                    (true, 2)=>"q4_b32_q8_m2", (true, 3)=>"q4_b32_q8_m3", (true, 4)=>"q4_b32_q8_m4", (true, _)=>"q4_b32_q8_m8",
                    (false, 2)=>"q4_bw_q8_m2", (false, 3)=>"q4_bw_q8_m3", (false, 4)=>"q4_bw_q8_m4", (false, _)=>"q4_bw_q8_m8",
                };
                go!(o,kname,(grid(w.n,4).0,1,1),128,0;w.w,packed,out,w.k,w.n,w.k/32,w.n);
                return Ok(())
            }
        }
        if self.full!=0 && full_dense(self.full,delta,w.fmt as usize,w.k,w.n,m){
            if w.fmt==13 && m>=128 && w.k%256==0 && o.funcs.contains_key("mr_q4_q5k_f16_m128") {
                go!(o,"mr_q4_q5k_f16_m128",(grid(w.n,64).0,grid(m,128).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else if w.fmt==13 && m>=64 && w.k%256==0 && o.funcs.contains_key("mr_q4_q5k_f16_m64") {
                go!(o,"mr_q4_q5k_f16_m64",(grid(w.n,64).0,grid(m,64).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else if w.fmt==14 && m>=128 && w.k%256==0 && o.funcs.contains_key("mr_q4_q6k_f16_m128") {
                go!(o,"mr_q4_q6k_f16_m128",(grid(w.n,64).0,grid(m,128).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else if w.fmt==14 && m>=64 && w.k%256==0 && o.funcs.contains_key("mr_q4_q6k_f16_m64") {
                go!(o,"mr_q4_q6k_f16_m64",(grid(w.n,64).0,grid(m,64).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else if m>=64 && w.n>=1024 && w.n%128==0 && o.funcs.contains_key("i8_full128_q8") {
                let name=match w.fmt{13=>"i8_full128_q5k",14=>"i8_full128_q6",_=>"i8_full128_q8"};
                go!(o,name,(grid(w.n,128).0,grid(m,64).0,1),256,0;w.w,packed,out,w.k,w.n,m);
            }else if m>=64 && w.n>=512 && o.funcs.contains_key("i8_full64_q8") {
                let name=match w.fmt{13=>"i8_full64_q5k",14=>"i8_full64_q6",_=>"i8_full64_q8"};
                go!(o,name,(grid(w.n,64).0,grid(m,64).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else{
                let name=match w.fmt{13=>"i8_full_q5k",14=>"i8_full_q6",_=>"i8_full_q8"};
                go!(o,name,(grid(w.n,32).0,grid(m,32).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }
            Ok(())
        }else if (64..=1024).contains(&m) && (w.fmt,w.k,w.n)==(8,4096,2048)
            && o.funcs.contains_key("i8_out8x2"){
            if o.funcs.contains_key("mr_q8_b32_m64n128") {
                go!(o,"mr_q8_b32_m64n128",(grid(w.n,128).0,grid(m,64).0,1),256,0;w.w,packed,out,w.k,w.n,m);
            }else if o.funcs.contains_key("mr_q8_exact_out_8x4") {
                go!(o,"mr_q8_exact_out_8x4",(128,grid(m,8).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else{
                go!(o,"i8_out8x2",(256,grid(m,8).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }
            Ok(())
        }else if let Some(name)=ordered_projection(delta,w.fmt as usize,w.k,w.n,m)
            .filter(|name|o.funcs.contains_key(*name)){
            if name=="i8_v2_qz_q5k" && o.funcs.contains_key("mr_q5k_b32_m64n128") {
                go!(o,"mr_q5k_b32_m64n128",(grid(w.n,128).0,grid(m,64).0,1),256,0;w.w,packed,out,w.k,w.n,m);
            }else if name=="i8_v2_qz_q5k" && o.funcs.contains_key("mr_q5k_exact_d1") {
                go!(o,"mr_q5k_exact_d1",(grid(w.n,16).0,grid(m,32).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else if name=="i8_v2_2048" && w.n>=1024 && w.n%128==0 && o.funcs.contains_key("mr_q8_b32_m64n128") {
                go!(o,"mr_q8_b32_m64n128",(grid(w.n,128).0,grid(m,64).0,1),256,0;w.w,packed,out,w.k,w.n,m);
            }else if name=="i8_v2_2048" && w.n>=2048 && m>=64 && o.funcs.contains_key("mr_q8_exact_k2048_8x4") {
                go!(o,"mr_q8_exact_k2048_8x4",(grid(w.n,16).0,grid(m,8).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else if name=="i8_v2_qz_q5k" && w.n%32==0 && o.funcs.contains_key("i8_v2_qz_q5k_r2") {
                go!(o,"i8_v2_qz_q5k_r2",(grid(w.n,32).0,grid(m,32).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }else{
                let name=if m>=192 && name=="i8_v2_qz" && o.funcs.contains_key("i8_qz2"){"i8_qz2"}else{name};
                go!(o,name,(grid(w.n,16).0,grid(m,32).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            }
            Ok(())
        }else if m>=256 && delta && (w.fmt,w.k,w.n)==(14,2048,12288) && o.funcs.contains_key("i8_fixed_q6"){
            go!(o,"i8_fixed_q6",(768,grid(m,16).0,1),128,0;w.w,packed,out,w.k,w.n,m);
            Ok(())
        }else if gemm.is_some_and(|g|if delta{g.delta}else{g.attn}) && matches!(w.fmt,8|14) && eligible(m,w.k,w.n){
            product(w,out)
        }else{matrix(w,packed,out)}
    };
    let detail=self.detail_profile;
    let hc=|a:&Hc,events:&mut Option<PrefillEvents>,add:bool,skip_norm:bool|->Result<()>{
        if !skip_norm {
            if add{
                go!(o,"hc_add_norm_pack",gz(x.h,1),d/4,d*4;state,branch,inject,a.norm,normed,packed,d,x.eps.to_bits());
            }else{
                go!(o,"hc_norm_pack",gz(x.h,1),d/4,d*4;state,a.norm,normed,packed,d,x.eps.to_bits());
            }
            if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_norm_pack")?;} }
        }
        let fast=gemm.is_some_and(|g|g.hc);
        if self.full&HC!=0 && m>=256 && (a.down.fmt,h,a.down.n)==(8,8192,260){
            if m>=512 && o.funcs.contains_key("mr_q4_q8_f16_splitk_m64") && o.funcs.contains_key("hc_down_splitk_reduce") {
                let split_k=4usize;
                let partials=self.arena.offset(22*self.stride);
                go!(o,"mr_q4_q8_f16_splitk_m64",(grid(a.down.n,64).0,grid(m,64).0,split_k as u32),128,0;a.down.w,packed,partials,h,a.down.n,m,split_k);
                go!(o,"hc_down_splitk_reduce",grid(m*a.down.n,256),256,0;partials,low,a.down.n,m,split_k);
            }else if o.funcs.contains_key("i8_full64_q8_splitk") {
                let split_k=4usize;
                let partials=self.arena.offset(22*self.stride);
                go!(o,"i8_full64_q8_splitk",(grid(a.down.n,64).0,grid(m,64).0,split_k as u32),128,0;a.down.w,packed,partials,h,a.down.n,m,split_k);
                go!(o,"hc_down_splitk_reduce",grid(m*a.down.n,256),256,0;partials,low,a.down.n,m,split_k);
            }else{
                // n=260 already fuses SiLU and inject sigmoid into split low storage.
                go!(o,"i8_full_q8",(9,grid(m,32).0,1),128,0;a.down.w,packed,low,h,a.down.n,m);
            }
        }else if (a.down.fmt,h,a.down.n)==(8,8192,260) && o.funcs.contains_key("q4_b32_hc_down_any") {
            if m>=64 && o.funcs.contains_key("mr_q8_b32_splitk_m64n64") && o.funcs.contains_key("mr_q8_b32_hc_reduce") {
                let split_k=4usize;
                let partials=self.arena.offset(22*self.stride);
                go!(o,"mr_q8_b32_splitk_m64n64",(grid(a.down.n,64).0,grid(m,64).0,split_k as u32),128,0;a.down.w,packed,partials,h,a.down.n,m,split_k);
                go!(o,"mr_q8_b32_hc_reduce",grid(m*a.down.n,256),256,0;partials,low,a.down.n,m,split_k);
            }else if bw&BW_DENSE!=0 && matches!(m,2|3|4|8) {
                let kname=match m { 2=>"q4_b32_hc_down_m2", 3=>"q4_b32_hc_down_m3", 4=>"q4_b32_hc_down_m4", _=>"q4_b32_hc_down_m8" };
                let blk = if m == 8 { 128 } else { 256 };
                go!(o,kname,(a.down.n as u32,1,1),blk,0;a.down.w,packed,low,h,x.r,x.h);
            }else if bw&BW_HC!=0 {
                let partials=self.arena.offset(22*self.stride);
                go!(o,"q4_b32_hc_down_split4",(a.down.n as u32,4,z),32,0;a.down.w,packed,partials,h,a.down.n);
                go!(o,"q4_b32_hc_down_reduce",(grid(a.down.n,32).0,1,z),32,0;partials,low,a.down.n,x.r,x.h);
            }else{
                go!(o,"q4_b32_hc_down_any",(a.down.n as u32,m as u32,1),128,0;a.down.w,packed,low,h,x.r,x.h,m);
            }
        }else if (256..=1024).contains(&m) && (a.down.fmt,h,a.down.n)==(8,8192,260)
            && o.funcs.contains_key("i8_hc8x2"){
            go!(o,"i8_hc8x2",(33,grid(m,8).0,1),128,0;a.down.w,packed,low,h,a.down.n,m);
        }else if fast && eligible(m,h,a.down.n){
            product(a.down,gates)?;
            go!(o,"hc_finish",grid(m*a.down.n,128),128,0;gates,low,x.r,x.h,m);
        }else if b3.hc_tile>0 && m>=b3.hc_tile {
            let name=if b3.hc_tile==16{"hc_down_tile_16"}else{"hc_down_tile_8"};
            go!(o,name,(grid(a.down.n,4).0,grid(m,b3.hc_tile).0,1),128,0;a.down.w,packed,low,h,x.r,x.h,m);
        }else if bw&BW_DENSE!=0 && (a.down.fmt,h,a.down.n)==(8,8192,260) {
            let kname=match m { 2=>"q4_bw_hc_down_m2", 3=>"q4_bw_hc_down_m3", 4=>"q4_bw_hc_down_m4", _=>"q4_bw_hc_down_m8" };
            go!(o,kname,(a.down.n as u32,1,1),256,0;a.down.w,packed,low,h,x.r,x.h);
        }else if bw&BW_HC!=0 && (a.down.fmt,h,a.down.n)==(8,8192,260) {
            let partials=self.arena.offset(22*self.stride);
            go!(o,"q4_bw_hc_down_split4",(a.down.n as u32,4,z),64,0;a.down.w,packed,partials,h,a.down.n);
            go!(o,"q4_bw_hc_down_reduce",(a.down.n as u32,1,z),32,0;partials,low,a.down.n,x.r,x.h);
        }else{
            go!(o,"hc_down_act",gz(a.down.n,1),256,0;a.down.w,packed,low,h,x.r,x.h);
        }
        if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_down")?;} }
        if bw&BW_DENSE!=0 && matches!(m,2|3|4|8) && (x.r,x.h,h)==(256,4,8192)
            && std::env::var("QWEN4_HC_UP_FUSED").as_deref()!=Ok("0") {
            if a.up.fmt==14 && o.funcs.contains_key("q4_b32_hc_up_mix_q6_wide") {
                if m % 2 == 0 && o.funcs.contains_key("q4_e7_hc_up_pair") {
                    go!(o,"q4_e7_hc_up_pair",((d/32) as u32,(m/2) as u32,1),256,0;a.up.w,low,normed,mixed,packed,d);
                } else {
                    go!(o,"q4_b32_hc_up_mix_q6_wide",((d/32) as u32,m as u32,1),256,0;a.up.w,low,normed,mixed,packed,d);
                }
                if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_up_mix_pack")?;} }
                return Ok(());
            } else if a.up.fmt==8 && o.funcs.contains_key("q4_b32_hc_up_mix_q8_wide") {
                go!(o,"q4_b32_hc_up_mix_q8_wide",((d/32) as u32,m as u32,1),256,0;a.up.w,low,normed,mixed,packed,d);
                if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_up_mix_pack")?;} }
                return Ok(());
            } else if p20_hc_up_wide && a.up.fmt==14 && !o.funcs.contains_key("q4_b32_q6_wave1") && o.funcs.contains_key("q4_bw_hc_up_mix_q6_wide") {
                go!(o,"q4_bw_hc_up_mix_q6_wide",((d/32) as u32,m as u32,1),256,0;a.up.w,low,normed,mixed,packed,d);
                if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_up_mix_pack")?;} }
                return Ok(());
            } else if a.up.fmt==14 && !o.funcs.contains_key("q4_b32_q6_wave1") && o.funcs.contains_key("q4_bw_hc_up_mix_q6_m2") {
                let kname=match m {
                    2=>"q4_bw_hc_up_mix_q6_m2",
                    3=>"q4_bw_hc_up_mix_q6_m3",
                    4=>"q4_bw_hc_up_mix_q6_m4",
                    _=>"q4_bw_hc_up_mix_q6_m8",
                };
                go!(o,kname,((d/32) as u32,1,1),256,0;a.up.w,low,normed,mixed,packed,d);
                if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_up_mix_pack")?;} }
                return Ok(());
            } else if p24_verify_k && a.up.fmt==8 && !o.funcs.contains_key("q4_b32_q8_wave1") && o.funcs.contains_key("q4_bw_hc_up_mix_q8_wide") {
                go!(o,"q4_bw_hc_up_mix_q8_wide",((d/32) as u32,m as u32,1),256,0;a.up.w,low,normed,mixed,packed,d);
                if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_up_mix_pack")?;} }
                return Ok(());
            } else if a.up.fmt==8
                && !o.funcs.contains_key("q4_b32_q8_wave1")
                && std::env::var("QWEN4_HC_UP_Q8_FUSED").as_deref()==Ok("1")
                && o.funcs.contains_key("q4_bw_hc_up_mix_q8_m8") {
                let kname=match m {
                    2=>"q4_bw_hc_up_mix_q8_m2",
                    3=>"q4_bw_hc_up_mix_q8_m3",
                    4=>"q4_bw_hc_up_mix_q8_m4",
                    _=>"q4_bw_hc_up_mix_q8_m8",
                };
                go!(o,kname,((d/32) as u32,1,1),256,0;a.up.w,low,normed,mixed,packed,d);
                if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_up_mix_pack")?;} }
                return Ok(());
            }
        }
        go!(o,"qwen_pack_q8",gy(x.r,1024),256,0;low,packed,x.r);
        if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_pack_low")?;} }
        if a.up.fmt==14 {
            if self.full&HC!=0 && m>=64 && (x.r,h)==(256,8192){
                if m>=128 && o.funcs.contains_key("mr_q4_q6k_f16_m128") {
                    go!(o,"mr_q4_q6k_f16_m128",(128,grid(m,128).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
                }else if o.funcs.contains_key("mr_q4_q6k_f16_m64") {
                    go!(o,"mr_q4_q6k_f16_m64",(128,grid(m,64).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
                }else if o.funcs.contains_key("i8_full128_q6") {
                    go!(o,"i8_full128_q6",(64,grid(m,64).0,1),256,0;a.up.w,packed,gates,x.r,h,m);
                }else if o.funcs.contains_key("i8_full64_q6") {
                    go!(o,"i8_full64_q6",(128,grid(m,64).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
                }else{
                    go!(o,"i8_full_q6",(256,grid(m,32).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
                }
            }else if (x.r,h)==(256,8192) && o.funcs.contains_key("q4_b32_dense_any_q6") {
                if m>=16 && o.funcs.contains_key("mr_q6k_b32_m64n128") {
                    go!(o,"mr_q6k_b32_m64n128",(grid(h,128).0,grid(m,64).0,1),256,0;a.up.w,packed,gates,x.r,h,m);
                }else if bw&BW_DENSE!=0 && matches!(m,2|3|4|8) && o.funcs.contains_key("q4_b32_q6_m2") {
                    let kname=match m { 2=>"q4_b32_q6_m2", 3=>"q4_b32_q6_m3", 4=>"q4_b32_q6_m4", _=>"q4_b32_q6_m8" };
                    let blk = if m == 2 { 64 } else { 128 };
                    go!(o,kname,(grid(h,4).0,1,1),blk,0;a.up.w,packed,gates,x.r,h);
                }else{
                    go!(o,"q4_b32_dense_any_q6",(grid(h,8).0,m as u32,1),64,0;a.up.w,packed,gates,x.r,h,m);
                }
            }else if m>=64 && (x.r,h)==(256,8192) && o.funcs.contains_key("i8_v2_hc_q6k"){
                if o.funcs.contains_key("mr_q6k_exact_hc_d5") {
                    go!(o,"mr_q6k_exact_hc_d5",(512,grid(m,64).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
                }else{
                    go!(o,"i8_v2_hc_q6k",(512,grid(m,64).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
                }
            }else if bw&BW_DENSE!=0 && (x.r,h)==(256,8192) {
                match m {
                    2 => { go!(o,"q4_bw_q6_m2",(grid(h,4).0,1,1),128,0;a.up.w,packed,packed.wrapping_byte_add((x.r/32)*40),gates,gates.wrapping_byte_add(h*4),x.r,h); }
                    3 => { go!(o,"q4_bw_q6_m3",(grid(h,4).0,1,1),128,0;a.up.w,packed,gates,x.r,h); }
                    4 => { go!(o,"q4_bw_q6_m4",(grid(h,4).0,1,1),128,0;a.up.w,packed,gates,x.r,h); }
                    8 => { go!(o,"q4_bw_q6_m8",(grid(h,4).0,1,1),128,0;a.up.w,packed,gates,x.r,h); }
                    _ => unreachable!(),
                }
            }else{
                matrix(a.up,packed,gates)?;
            }
        }else if self.full&HC!=0 && m>=64 && (a.up.fmt,x.r,h)==(8,256,8192){
            if m>=1024 && o.funcs.contains_key("mr_q4_q8_f16_m64") {
                go!(o,"mr_q4_q8_f16_m64",(128,grid(m,64).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
            }else if o.funcs.contains_key("i8_full128_q8") {
                go!(o,"i8_full128_q8",(64,grid(m,64).0,1),256,0;a.up.w,packed,gates,x.r,h,m);
            }else if o.funcs.contains_key("i8_full64_q8") {
                go!(o,"i8_full64_q8",(128,grid(m,64).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
            }else{
                go!(o,"i8_full_q8",(256,grid(m,32).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
            }
        }else if (a.up.fmt,x.r,h)==(8,256,8192) && o.funcs.contains_key("q4_b32_dense_any_q8") {
            if m>=16 && o.funcs.contains_key("mr_q8_b32_m64n128") {
                go!(o,"mr_q8_b32_m64n128",(grid(h,128).0,grid(m,64).0,1),256,0;a.up.w,packed,gates,x.r,h,m);
            }else if bw&BW_DENSE!=0 && matches!(m,2|3|4|8) && o.funcs.contains_key("q4_b32_q8_m2") {
                let kname=match m { 2=>"q4_b32_q8_m2", 3=>"q4_b32_q8_m3", 4=>"q4_b32_q8_m4", _=>"q4_b32_q8_m8" };
                go!(o,kname,(grid(h,4).0,1,1),128,0;a.up.w,packed,gates,x.r,h,x.r/32,h);
            }else{
                go!(o,"q4_b32_dense_any_q8",(grid(h,4).0,m as u32,1),128,0;a.up.w,packed,gates,x.r,h,m);
            }
        }else if m>=128 && (a.up.fmt,x.r,h)==(8,256,8192) && o.funcs.contains_key("i8_v2_256"){
            go!(o,"i8_v2_256",(512,grid(m,32).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
        }else if m>=64 && (a.up.fmt,x.r,h)==(8,256,8192) && o.funcs.contains_key("i8_fixed_hc"){
            go!(o,"i8_fixed_hc",(512,grid(m,16).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
        }else if fast && eligible(m,x.r,h){product(a.up,gates)?;}else if b3.hc_tile>0 && m>=b3.hc_tile {
            let name=if b3.hc_tile==16{"hc_up_tile_16"}else{"hc_up_tile_8"};
            go!(o,name,(grid(h,4).0,grid(m,b3.hc_tile).0,1),128,0;a.up.w,packed,gates,x.r,h,m);
        }else if bw&BW_DENSE!=0 && (a.up.fmt,x.r,h)==(8,256,8192) {
            let kname=match m { 2=>"q4_bw_q8_m2", 3=>"q4_bw_q8_m3", 4=>"q4_bw_q8_m4", _=>"q4_bw_q8_m8" };
            go!(o,kname,(grid(h,4).0,1,1),128,0;a.up.w,packed,gates,x.r,h,x.r/32,h);
        }else{
            go!(o,"hc_up_wave",gz(h,4),128,0;a.up.w,packed,gates,x.r);
        }
        if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_up")?;} }
        go!(o,"hc_mix_pack",gz(d,256),256,0;normed,gates,mixed,packed,d,x.h);
        if detail { if let Some(ev)=events.as_mut(){ev.mark("hc_mix_pack")?;} }
        Ok(())
    };
    let grouped=self.moe_width>0 && m>=64;
    let hybrid=|fmt| grouped && self.moe_width==8 &&
        (self.b3c.moe16 || (self.b3c.iq3s && m>=256 && fmt==21));
    let groups=self.groups.ptr();
    let slots=x.top*m;
    let inverse=self.groups.offset((3*slots+1)*4);
    let paired=self.paired.ptr();
    let gathered=self.gathered.ptr();
    let gather=|cols:usize,is_down:bool|->Result<()>{
        go!(o,if grouped{"moe_gather"}else{"batch_gather"},grid(2*slots+if tile && is_down{m}else{0},1),64,0;packed,gathered,groups,x.top,cols/32,is_down,slots);
        Ok(())
    };
    let split_shared=self.detail_profile && std::env::var("QWEN4_SHARED_PROFILE").as_deref()==Ok("1");
    let direct_merge=tile && self.journal.is_none()
        && std::env::var("QWEN4_DIRECT_MERGE").as_deref()!=Ok("0")
        && o.funcs.contains_key("q4_merge_add_direct");
    let project=|pair_shared:bool,use16:bool,wmma_v2:bool,w:Matrix,shared:Matrix,out:Ptr,is_down:bool,events:&mut Option<PrefillEvents>|->Result<()>{
        if wmma_v2 {
            let fast_moe=o.funcs.contains_key("down_q4k_fast_v2");
            let (v2_name, row_tile) = if fast_moe {
                (match (is_down,w.fmt) {
                    (false,12)=>"gu_q4k_fast_v2",
                    (false,13)=>"gu_q5k_fast_v2",
                    (false,18)=>"gu_iq3xxs_fast_v2",
                    (false,21)=>"gu_iq3s_fast_v2",
                    (false,23)=>"gu_iq4xs_fast_v2",
                    (true,12)=>if o.funcs.contains_key("down_q4k_fast_v3"){"down_q4k_fast_v3"}else{"down_q4k_fast_v2"},
                    (true,13)=>"down_q5k_fast_v2",
                    (true,14)=>"down_q6k_fast_v2",
                    (true,21)=>"down_iq3s_fast_v2",
                    (true,23)=>"down_iq4xs_fast_v2",
                    _=>unreachable!(),
                }, 64usize)
            }else if is_down && w.fmt==12 && o.funcs.contains_key("mr_down_q4k_b32") {
                ("mr_down_q4k_b32", 64usize)
            }else if is_down && w.fmt==12 && o.funcs.contains_key("mr_down_q4k_exact_d2") {
                ("mr_down_q4k_exact_d2", 16usize)
            }else if is_down && w.fmt==12 && o.funcs.contains_key("down_q4k_v2_r2_16k") {
                ("down_q4k_v2_r2_16k", 32usize)
            }else if is_down && w.fmt==13 && o.funcs.contains_key("down_q5k_v2_r2_16k") {
                ("down_q5k_v2_r2_16k", 32usize)
            }else{
                let kname = match (is_down,w.fmt) {
                    (false,12)=>"gu_q4k_v2",
                    (false,13)=>"gu_q5k_v2",
                    (false,18)=>"gu_iq3xxs_v2",
                    (false,21)=>"gu_iq3s_v2",
                    (false,23)=>"gu_iq4xs_v2",
                    (true,12)=>"down_q4k_v2",
                    (true,13)=>"down_q5k_v2",
                    (true,14)=>"down_q6k_v2",
                    (true,21)=>"down_iq3s_v2",
                    (true,23)=>"down_iq4xs_v2",
                    _=>unreachable!(),
                };
                (kname, if is_down && matches!(w.fmt,21|23) {64} else {16})
            };
            let max_wmma=(slots/5).max(1) as u32;
            let max_small=x.ne.min(slots) as u32;
            go!(o,v2_name,(grid(w.n,row_tile).0,1,max_wmma),128,0;w.w,w.fmt,gathered,paired,w.k,w.n,groups,w.stride,slots);
            let small_k = if !fast_moe && is_down && w.fmt == 12 && o.funcs.contains_key("q4_b32_moe_project_small_k") {
                "q4_b32_moe_project_small_k"
            } else if !fast_moe && !is_down && w.fmt == 23 && o.funcs.contains_key("q4_b32_moe_project_small_iq4xs") {
                "q4_b32_moe_project_small_iq4xs"
            } else {
                "moe_project_small"
            };
            go!(o,small_k,(grid(w.n,4).0,1,max_small),128,0;w.w,w.fmt,gathered,paired,w.k,w.n,groups,w.stride,slots);
        }else{
            // At most one unmatched slot per expert.
            let pairs=if grouped{tile_bound(slots,x.ne,self.moe_width)}else if self.value_pairs.is_some(){pair_bound(slots,x.ne)}else{slots};
            let fast_down=grouped && !use16 && self.moe_width==8 && is_down && m>=64
                && (w.fmt,w.k,w.n)==(21,512,2048) && o.funcs.contains_key("moe_down_matrix");
            let expert=if grouped && !use16 && self.moe_width==8 &&
                (w.k,w.n)==(if is_down{(512,2048)}else{(2048,512)}) &&
                (is_down || w.fmt==23 || m>=256) {
                EXPERT_WMMA.iter().find(|&&(down,fmt,name)|down==is_down && fmt==w.fmt as usize &&
                    o.funcs.contains_key(name)).map(|e|e.2)
            }else{None};
            let kernel=if !grouped && is_down && w.fmt==12 && o.funcs.contains_key("q4_b32_batch_pair_k"){"q4_b32_batch_pair_k"}
                       else if !grouped && !is_down && w.fmt==23 && o.funcs.contains_key("q4_b32_batch_pair_iq4xs"){"q4_b32_batch_pair_iq4xs"}
                       else if let Some(name)=expert{name}else if use16{"moe_project16"}else if fast_down{"moe_down_matrix"}
                       else if grouped{"moe_project"}else{"batch_pair"};
            go!(o,kernel,(grid(w.n,4).0,1,pairs as u32),128,0;w.w,w.fmt,gathered,paired,w.k,w.n,groups,w.stride,slots);
        }
        if let Some(ev)=events.as_mut(){
            ev.mark(match (is_down,w.fmt){
                (false,18)=>"gate_up_iq3xxs",(true,18)=>"down_iq3xxs",
                (false,21)=>"gate_up_iq3s",(true,21)=>"down_iq3s",
                (false,23)=>"gate_up_iq4xs",(true,23)=>"down_iq4xs",
                (false,12)=>"gate_up_q4k",(true,12)=>"down_q4k",
                (false,13)=>"gate_up_q5k",(true,13)=>"down_q5k",
                (true,14)=>"down_q6k",
                _=>"moe_other"
            })?;
        }
        if tile{
            let input=if is_down{gathered.wrapping_byte_add(2*slots*(w.k/32)*40)}else{packed};
            let dest=paired.wrapping_byte_add(2*slots*w.n*4);
            if self.full!=0 && m>=64 && shared.fmt==8 && matches!((shared.k,shared.n),(2048,512)|(512,2048)) && o.funcs.contains_key("i8_full_q8"){
                if shared.n==2048 && m>=512 && o.funcs.contains_key("mr_q4_q8_f16_m128") {
                    go!(o,"mr_q4_q8_f16_m128",(grid(shared.n,64).0,grid(m,128).0,1),128,0;shared.w,input,dest,shared.k,shared.n,m);
                }else if o.funcs.contains_key("i8_full64_q8") {
                    go!(o,"i8_full64_q8",(grid(shared.n,64).0,grid(m,64).0,1),128,0;shared.w,input,dest,shared.k,shared.n,m);
                }else{
                    go!(o,"i8_full_q8",(grid(shared.n,32).0,grid(m,32).0,1),128,0;shared.w,input,dest,shared.k,shared.n,m);
                }
            }else if shared.fmt==8 && o.funcs.contains_key("q4_b32_dense_any_q8") {
                if is_down && m>=32 && shared.n>=1024 && shared.n%128==0 && o.funcs.contains_key("mr_q8_b32_m64n128") {
                    go!(o,"mr_q8_b32_m64n128",(grid(shared.n,128).0,grid(m,64).0,1),256,0;shared.w,input,dest,shared.k,shared.n,m);
                }else if !is_down && m>=16 && shared.n>=256 && shared.n%64==0 && o.funcs.contains_key("mr_q8_b32_m64n64") {
                    go!(o,"mr_q8_b32_m64n64",(grid(shared.n,64).0,grid(m,64).0,1),128,0;shared.w,input,dest,shared.k,shared.n,m);
                }else{
                    go!(o,"q4_b32_dense_any_q8",(grid(shared.n,4).0,m as u32,1),128,0;shared.w,input,dest,shared.k,shared.n,m);
                }
            }else if self.b3c.shared_fast && m>=64 && shared.fmt==8 && matches!((shared.k,shared.n),(2048,512)|(512,2048)){
                if is_down {
                    if o.funcs.contains_key("mr_q8_exact_k512_d5") {
                        go!(o,"mr_q8_exact_k512_d5",(128,grid(m,32).0,1),128,0;shared.w,input,dest,shared.k,shared.n,m);
                    }else{
                        go!(o,"i8_v2_512",(128,grid(m,16).0,1),128,0;shared.w,input,dest,shared.k,shared.n,m);
                    }
                }else{
                    go!(o,"batch_pair_64_8",(grid(w.n,8).0,grid(m,8).0,1),128,0;shared.w,input,dest,m);
                }
            }else{matrix(shared,input,dest)?;}
        }else if bw&BW_SMALL!=0 && is_down && shared.fmt==8 {
            let kname = if o.funcs.contains_key("q4_b32_q8_wave1") { "q4_b32_q8_wave1" } else { "q4_bw_q8_wave1" };
            go!(o,kname,(grid(shared.n,4).0,z,1),128,0;
                shared.w,packed.wrapping_byte_add(x.top*(shared.k/32)*40),
                out.wrapping_byte_add(x.top*shared.n*4),
                shared.k,shared.n,(x.top+1)*(shared.k/32),(x.top+1)*shared.n);
        }else if verify_fast && is_down && shared.fmt==8 && w.n%128==0 && !o.funcs.contains_key("q4_b32_q8_wave1") {
            go!(o,"mtp_down",gy(w.n*(x.top+8),128),128,0;paired,out,inverse,shared.w,packed,w.k,w.n,x.top);
            return Ok(())
        }else if !pair_shared && shared.fmt==8 && o.funcs.contains_key("q4_b32_q8_wave1") {
            let in_off = if is_down { x.top*(shared.k/32)*40 } else { 0 };
            let in_stride = if is_down { (x.top+1)*(shared.k/32) } else { shared.k/32 };
            go!(o,"q4_b32_q8_wave1",(grid(shared.n,4).0,z,1),128,0;
                shared.w,packed.wrapping_byte_add(in_off),
                out.wrapping_byte_add(x.top*shared.n*4),
                shared.k,shared.n,in_stride,(x.top+1)*shared.n);
        }else if !pair_shared{
            go!(o,"batch_shared",gy(w.n,16),128,0;shared.w,shared.fmt,packed,out,w.k,w.n,x.top,is_down);
        }
        if let Some(ev)=events.as_mut(){
            ev.mark(if !split_shared{"shared_expert"}else if is_down{"shared_down"}else if out==gate{"shared_gate"}else{"shared_up"})?;
        }
        if is_down && direct_merge {
            return Ok(());
        }
        let count=slots+if tile{m}else{0};
        go!(o,"batch_scatter",(grid(w.n,256).0,count as u32,1),256,0;paired,out,inverse,w.n,x.top,slots);
        Ok(())
    };
    if let Some(ev)=events.as_mut(){ev.mark("ple_upload_unpack")?;}
    let tok=if graph{position.wrapping_byte_add(decode_graph::TOK_OFFSET)}else{
        o.hip.copy_h2d_sync(tok,&tokens.iter().flat_map(|t|t.to_le_bytes()).collect::<Vec<_>>())?;
        tok
    };
    go!(o,if embed_fmt==13{"batch_embed_q5k"}else{"batch_embed"},(grid(d,256).0,x.h as u32,z),256,0;embed,state,tok,d);
    if let Some(mm_in) = mm {
        if !mm_in.embeds.is_empty() {
            let d_emb = o.hip.alloc(d * 4)?;
            for &(local_i, slice) in mm_in.embeds {
                let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 4) };
                o.hip.copy_h2d_sync(d_emb.ptr(), bytes)?;
                let dst = state.wrapping_byte_add(local_i * h * 4);
                go!(o, "hc_embed_f32", (grid(d, 256).0, x.h as u32, 1), 256, 0; d_emb.ptr(), dst, d);
            }
            o.hip.sync()?;
        }
    }
    macro_rules! stage {($s:expr)=>{if let Some(ev)=events.as_mut(){ev.mark($s)?;}}}
    stage!("tokens_embed");
    let mut skip_attn_norm = false;
    let use_tap_copy = std::env::var("QWEN4_P26D_TAP_COPY").as_deref() == Ok("1")
        && phase26d_flag(o.hip, "QWEN4_P26D_TAP_COPY")
        && o.funcs.contains_key("q4_tap_copy");
    let tap_copy_fn = use_tap_copy.then(|| o.funcs["q4_tap_copy"]);
    let dynamic_split_lazy = live_ple.is_some()
        && use_lazy
        && pos + m < FIRST_SPARSE
        && o.funcs.contains_key("q4_gqa_qknorm_rope_kv_split_lazy");
    for (idx,l) in layers.iter().enumerate(){
        if idx==pl.layer{
            if let Some(lp) = live_ple {
                if lp.wait_live {
                    let mut a0 = lp.ctrl_seq_dev;
                    let mut a1 = lp.ple_ready_dev;
                    let mut a2 = lp.timeout_flag_dev;
                    let mut args_w = [
                        std::ptr::addr_of_mut!(a0).cast(),
                        std::ptr::addr_of_mut!(a1).cast(),
                        std::ptr::addr_of_mut!(a2).cast(),
                    ];
                    unsafe {
                        o.hip.launch(lp.wait_ready, (1, 1, 1), (32, 1, 1), 0, o.hip.stream, &mut args_w)?;
                    }
                }
                let mut u0 = lp.host_ple_dev;
                let mut u1 = features;
                let mut args_u = [
                    std::ptr::addr_of_mut!(u0).cast(),
                    std::ptr::addr_of_mut!(u1).cast(),
                ];
                unsafe {
                    o.hip.launch(lp.unpack_coherent, (m as u32, 1, 1), (256, 1, 1), 0, o.hip.stream, &mut args_u)?;
                }
            }
            if m>=64 && o.funcs.contains_key("ple_bf16_wmma") {
                go!(o,"ple_bf16_wmma",(grid(h,32).0,grid(m,64).0,1),128,0;pl.key,features,k,d,h,m);
                go!(o,"ple_bf16_wmma",(grid(d,32).0,grid(m,64).0,1),128,0;pl.value,features,v,d,d,m);
            }else if b3.ple_tile>0 && m>=b3.ple_tile {
                let name=if b3.ple_tile==16{"ple_bf16_tile_16"}else{"ple_bf16_tile_8"};
                go!(o,name,(grid(h,4).0,grid(m,b3.ple_tile).0,1),128,0;pl.key,features,k,d,h,m);
                go!(o,name,(grid(d,4).0,grid(m,b3.ple_tile).0,1),128,0;pl.value,features,v,d,d,m);
            }else{
                go!(o,"ple_bf16",gz(h,4),128,0;pl.key,features,k,d,h);
                go!(o,"ple_bf16",gz(d,4),128,0;pl.value,features,v,d,d);
            }
            if detail { stage!("ple_bf16"); }
            go!(o,"hc_norm",gz(x.h,1),256,0;k,pl.nk,kn,d,x.eps.to_bits());
            go!(o,"hc_norm",gz(x.h,1),256,0;state,pl.nq,qn,d,x.eps.to_bits());
            go!(o,"ple_gate",gz(x.h,1),256,0;qn,kn,v,gate,d);
            go!(o,"hc_norm",gz(x.h,1),256,0;gate,pl.nc,normed,d,x.eps.to_bits());
            if use_lazy {
                let j=self.journal.as_ref().unwrap();
                go!(o,"graph_ple_conv_lazy",grid(h,256),256,0;state,normed,gate,pl.conv,pl.history.ptr(),j.ple.ptr(),position,lazy_ptr.unwrap(),h as i32,x.kern as i32,x.dil as i32,m as i32);
            }else{
                go!(o,if graph{"graph_ple_conv"}else{"batch_ple_conv"},grid(h,256),256,0;state,normed,gate,pl.conv,pl.history.ptr(),h,x.kern,x.dil,step.map_or(pos,|p|p as usize),m);
            }
            stage!(if detail{"ple_gate_conv"}else{"ple"});
        }
        hc(&l.attn,events,false,skip_attn_norm)?;
        skip_attn_norm = false;
        if let Some(t)=tap { t.record_batch_with_kernel(o.hip,idx,mixed,m,tap_copy_fn)?; }
        if let Some(dir)=audit.filter(|_|pos==0 && idx<4){
            audit_row(o.hip,dir,pos,idx,"low",low,m*x.r)?;
            audit_row(o.hip,dir,pos,idx,"up",gates,m*h)?;
        }
        if !detail { stage!("hc"); }
        match &l.mix{
            Mixer::Delta{qz:w,ba,conv,bias,a,norm,out,history,state:memory}=>{
                dense(*w,qz,true)?;
                if let Some(dir)=audit.filter(|_|pos==0 && idx<4){audit_row(o.hip,dir,pos,idx,"qz",qz,m*w.n)?;}
                if detail { stage!("delta_proj_qz"); }
                let width=x.vh*x.vd;
                let b32_split_k = o.funcs.contains_key("q4_b32_gdn_conv_silu_l2_ba_lazy");
                let use_split_elim = use_lazy
                    && self.journal.as_ref().is_some_and(|j| j.split_elim)
                    && verify_fast
                    && ba.fmt == 8
                    && (b32_split_k || !o.funcs.contains_key("q4_b32_q8_wave1"))
                    && x.conv % 128 == 0
                    && width <= x.conv
                    && ba.n == 2 * x.vh
                    && (b32_split_k || o.funcs.contains_key("q4_gdn_conv_silu_l2_ba_lazy"))
                    && o.funcs.contains_key("q4_gdn_norm_gate_pack_strided");
                if use_split_elim {
                    let j = self.journal.as_ref().unwrap();
                    let (hist, states) = &j.delta[delta_idx];
                    delta_idx += 1;
                    let lp = lazy_ptr.unwrap();
                    let conv_ba_k = if b32_split_k { "q4_b32_gdn_conv_silu_l2_ba_lazy" } else { "q4_gdn_conv_silu_l2_ba_lazy" };
                    go!(o,conv_ba_k,((x.conv/128 + x.vh) as u32,1,1),128,0;
                        qz,*conv,history.ptr(),v,hist.offset(0),ba.w,packed,*a,*bias,controls,lp,
                        x.conv as i32,(x.conv+width) as i32,(2*x.kh*x.vd) as i32,x.vh as i32,ba.k as i32,m as i32,x.eps.to_bits());
                    if detail { stage!("delta_conv"); }
                    go!(o,"q4_gdn_state_step_lazy",(x.vh as u32,8,1),128,0;
                        v,controls.wrapping_byte_add(m*x.vh*4),controls,memory.ptr(),qn,states.offset(0),lp,
                        x.conv as i32,x.kh as i32,x.vh as i32,m as i32);
                    if detail { stage!("delta_state"); }
                    go!(o,"q4_gdn_norm_gate_pack_strided",gy(x.vh,1),128,0;
                        qn,qz,*norm,packed,x.vh as i32,(x.conv+width) as i32,x.conv as i32,x.eps.to_bits());
                    if detail { stage!("delta_norm_pack"); }
                    dense(*out,branch,true)?;
                    stage!(if detail{"delta_proj_out"}else{"delta"});
                }else{
                if verify_fast && ba.fmt==8 && !o.funcs.contains_key("q4_b32_q8_wave1") && x.conv%256==0 && width<=x.conv && ba.n==2*x.vh {
                    go!(o,"mtp_split",gy(x.conv+16*x.vh,256),256,0;qz,ba.w,packed,*a,*bias,qkv,zout,controls,x.conv,width,x.vh,ba.k);
                }else{
                    dense(*ba,k,true)?;
                    if detail { stage!("delta_proj_ba"); }
                    go!(o,"batch_split",gy(x.conv.max(width),256),256,0;qz,k,*a,*bias,qkv,zout,controls,x.conv,width,x.vh);
                }
                if detail { stage!("delta_split"); }
                if let Some(j)=&self.journal{
                    let (hist,states)=&j.delta[delta_idx];
                    delta_idx+=1;
                    if use_lazy && o.funcs.contains_key("q4_gdn_conv_silu_l2_ba_lazy") {
                        let lp = lazy_ptr.unwrap();
                        go!(o,"q4_gdn_conv_silu_l2_ba_lazy",((x.conv/128) as u32,1,1),128,0;
                            qkv,*conv,history.ptr(),v,hist.offset(0),ba.w,packed,*a,*bias,controls,lp,
                            x.conv as i32,x.conv as i32,(2*x.kh*x.vd) as i32,x.vh as i32,ba.k as i32,m as i32,x.eps.to_bits());
                        if detail { stage!("delta_conv"); }
                        go!(o,"q4_gdn_state_step_lazy",(x.vh as u32,8,1),128,0;
                            v,controls.wrapping_byte_add(m*x.vh*4),controls,memory.ptr(),qn,states.offset(0),lp,
                            x.conv as i32,x.kh as i32,x.vh as i32,m as i32);
                        if detail { stage!("delta_state"); }
                    }else{
                        go!(o,"qwen_gdn_conv_silu_l2",grid(x.conv,128),128,0;qkv,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,m,x.eps.to_bits(),hist.offset(0));
                        if detail { stage!("delta_conv"); }
                        let gdn_k = if j.gdn_s0 && o.funcs.contains_key("q4_gdn_state_step_s0") { "q4_gdn_state_step_s0" } else { "qwen_gdn_state_step" };
                        go!(o,gdn_k,(x.vh as u32,8,1),128,0;v,controls.wrapping_byte_add(m*x.vh*4),controls,memory.ptr(),qn,x.conv,x.kh,x.vh,m,states.offset(0));
                        if detail { stage!("delta_state"); }
                    }
                }else{
                if m>=16 && o.funcs.contains_key("q4_gdn_conv_parallel") {
                    go!(o,"q4_gdn_conv_parallel",(grid(x.conv,128).0,z,1),128,0;qkv,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,m,x.eps.to_bits());
                    go!(o,"q4_gdn_conv_state_tail",grid(x.conv,128),128,0;qkv,history.ptr(),x.conv,m);
                }else{
                    go!(o,"qwen_gdn_conv_silu_l2",grid(x.conv,128),128,0;qkv,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,m,x.eps.to_bits());
                }
                if detail { stage!("delta_conv"); }
                let wy_bytes = 4 * x.vh * m * 128 * 2 + x.vh * m * 32 * 2 + x.vh * (m / 32) * 4;
                let use_gdn_wy = m >= 32 && m % 32 == 0
                    && self.attention.len() >= wy_bytes
                    && o.funcs.contains_key("q4_gdn_wy_prep")
                    && std::env::var("QWEN4_GDN_WY").as_deref() != Ok("0");
                if use_gdn_wy {
                    let wy_buf = self.attention.ptr();
                    go!(o,"q4_gdn_wy_prep",((m/32) as u32,x.vh as u32,1),128,0;v,controls.wrapping_byte_add(m*x.vh*4),controls,wy_buf,x.conv,x.kh,x.vh,m);
                    go!(o,"q4_gdn_wy_sweep",(x.vh as u32,8,1),128,0;wy_buf,memory.ptr(),qn,x.vh,m);
                }else{
                    let gdn_k=if m>=16 && o.funcs.contains_key("q4_gdn_state_lds"){"q4_gdn_state_lds"}else{"qwen_gdn_state_step"};
                    go!(o,gdn_k,(x.vh as u32,8,1),128,0;v,controls.wrapping_byte_add(m*x.vh*4),controls,memory.ptr(),qn,x.conv,x.kh,x.vh,m);
                }
                if detail { stage!("delta_state"); }
                }
                go!(o,"qwen_gdn_norm_gate_pack",gy(x.vh,1),128,0;qn,zout,*norm,packed,x.vh,x.eps.to_bits());
                if detail { stage!("delta_norm_pack"); }
                dense(*out,branch,true)?;
                stage!(if detail{"delta_proj_out"}else{"delta"});
                }
            }
            Mixer::Attn{index,q,k:wk,v:wv,qn:nq,kn:nk,out,kc,vc}=>{
                if let Some(w)=index {
                    o.index_profiled(w,pos,m,up,down,scores,ids,step,events.as_mut())?;
                    stage!("indexer");
                }
                dense(*q,qz,false)?;
                if let Some(dir)=audit.filter(|_|pos==0 && idx<4){audit_row(o.hip,dir,pos,idx,"q",qz,m*q.n)?;}
                if bw&BW_SMALL!=0 && (wk.fmt,wk.k,wk.n,wv.fmt)==(8,wv.k,wv.n,8){
                    let b32 = o.funcs.contains_key("q4_b32_q8_pair_cta256");
                    if self.dedup_moe&1!=0 {
                        let kname=match (b32, m) {
                            (true, 2)=>"q4_b32_q8_pair_m2", (true, 3)=>"q4_b32_q8_pair_m3", (true, 4)=>"q4_b32_q8_pair_m4", (true, _)=>"q4_b32_q8_pair_m8",
                            (false, 2)=>"q4_bw_q8_pair_m2", (false, 3)=>"q4_bw_q8_pair_m3", (false, 4)=>"q4_bw_q8_pair_m4", (false, _)=>"q4_bw_q8_pair_m8",
                        };
                        go!(o,kname,(wk.n as u32,2,1),256,0;wk.w,wv.w,packed,k,v,wk.k,wk.n,wk.n,0);
                    }else{
                        let kname = if b32 { "q4_b32_q8_pair_cta256" } else { "q4_bw_q8_pair_cta256" };
                        go!(o,kname,(wk.n as u32,2,z),256,0;wk.w,wv.w,packed,k,v,wk.k,wk.n,wk.n,0);
                    }
                }else if verify_fast && (wk.fmt,wk.k,wk.n,wv.fmt)==(8,wv.k,wv.n,8) && !o.funcs.contains_key("q4_b32_q8_wave1"){
                    go!(o,"mtp_q8_pair",(grid(wk.n,16).0,z,2),128,0;wk.w,wv.w,packed,k,v,wk.k,wk.n,0);
                }else{
                    dense(*wk,k,false)?;
                    dense(*wv,v,false)?;
                }
                if let Some(mm_in) = mm {
                    go!(o,"qwen_gqa_qknorm_mrope_kv",((x.heads+x.kv) as u32,z,1),256,0;
                        qz,k,v,*nq,*nk,mm_in.pos_3d,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,mm_in.freq_base.to_bits(),x.eps.to_bits());
                }else if dynamic_split_lazy {
                    go!(o,"q4_gqa_qknorm_rope_kv_split_lazy",gy(x.heads+x.kv,1),256,0;
                        qz,k,v,*nq,*nk,position,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits(),lazy_ptr.unwrap());
                }else if cur_split > 0 {
                    go!(o,"q4_gqa_qknorm_rope_kv_split",gy(x.heads+x.kv,1),256,0;
                        qz,k,v,*nq,*nk,position,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits(),cur_split as i32);
                }else{
                    go!(o,"qwen_gqa_qknorm_rope_kv",gy(x.heads+x.kv,1),256,0;qz,k,v,*nq,*nk,position,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits());
                }
                stage!("qkv_rope");
                let heads=x.heads as u32;
                let buf=self.attention.ptr();
                let scale=(x.hd as f32).sqrt().recip().to_bits();
                let use_wmma_gqa=cur_split==0 && !dynamic_split_lazy && !graph && m>=64 && o.funcs.contains_key("qsa_gqa_scores_wmma") && o.funcs.contains_key("qsa_gqa_values_wmma");
                let use_flash_v3=use_wmma_gqa && x.hd==256 && x.heads==x.kv*8
                    && o.funcs.contains_key("qsa_gqa_flash_v3")
                    && std::env::var("QWEN4_QSA_FLASH_V3").as_deref()!=Ok("0");
                let use_flash_v2=use_wmma_gqa && x.hd==256 && x.heads==x.kv*8
                    && self.attention.len()>=m*x.kv*2064*4
                    && o.funcs.contains_key("qsa_gqa_flash_splitk")
                    && std::env::var("QWEN4_QSA_FLASH_V2").as_deref()!=Ok("0");
                let use_flash_gqa=use_wmma_gqa && o.funcs.contains_key("qsa_gqa_flash_wmma") && std::env::var("QWEN4_QSA_FLASH").as_deref()==Ok("1");
                if dynamic_split_lazy {
                    debug_assert!(pos + m < FIRST_SPARSE, "dynamic lazy tree QSA requires pos + m < FIRST_SPARSE");
                    let lp = lazy_ptr.unwrap();
                    if o.compact_sparse {
                        let parts = if graph { 128u32 } else { (pos + m).min(2051).div_ceil(4).min(128) as u32 };
                        go!(o,"q4_qsa_scores_compact_split_lazy",(parts,heads/4,z),128,0;qn,kc.ptr(),position,buf,x.kv,x.hd,scale,lp);
                        stage!("score_dot");
                        stage!("score_mask");
                        go!(o,"q4_qsa_probs_compact_split_lazy",(heads,1,z),256,0;buf,position,lp);
                        stage!("score_softmax");
                        go!(o,"q4_qsa_values_compact_split_lazy",((x.hd/32) as u32,heads/4,z),256,0;buf,gate,vc.ptr(),position,packed,x.kv,x.hd,lp);
                        stage!("value_reduce");
                    } else {
                        go!(o,"q4_gqa_scores_split_lazy",(if graph{128}else{(pos+m).min(128) as u32},heads,z),x.hd/2,0;qn,kc.ptr(),position,buf,x.kv,x.hd,x.limit,scale,lp);
                        stage!("score_dot");
                        stage!("score_mask");
                        go!(o,"q4_gqa_probs_split_lazy",(heads,1,z),x.hd,0;buf,position,x.limit,lp);
                        stage!("score_softmax");
                        go!(o,"q4_gqa_values_split_lazy",((x.hd/32) as u32,heads,z),256,0;buf,gate,vc.ptr(),position,packed,x.kv,x.hd,x.limit,lp);
                        stage!("value_reduce");
                    }
                }else if cur_split > 0 {
                    debug_assert!(pos + m < FIRST_SPARSE, "2-branch tree QSA requires pos + m < FIRST_SPARSE");
                    if o.compact_sparse {
                        let parts = if graph { 128u32 } else { (pos + m).min(2051).div_ceil(4).min(128) as u32 };
                        go!(o,"q4_qsa_scores_compact_split",(parts,heads/4,z),128,0;qn,kc.ptr(),position,buf,x.kv,x.hd,scale,cur_split as i32);
                        stage!("score_dot");
                        stage!("score_mask");
                        go!(o,"q4_qsa_probs_compact_split",(heads,1,z),256,0;buf,position,cur_split as i32);
                        stage!("score_softmax");
                        go!(o,"q4_qsa_values_compact_split",((x.hd/32) as u32,heads/4,z),256,0;buf,gate,vc.ptr(),position,packed,x.kv,x.hd,cur_split as i32);
                        stage!("value_reduce");
                    } else {
                        go!(o,"q4_gqa_scores_split",(if graph{128}else{(pos+m).min(128) as u32},heads,z),x.hd/2,0;qn,kc.ptr(),position,buf,x.kv,x.hd,x.limit,scale,cur_split as i32);
                        stage!("score_dot");
                        stage!("score_mask");
                        go!(o,"q4_gqa_probs_split",(heads,1,z),x.hd,0;buf,position,x.limit,cur_split as i32);
                        stage!("score_softmax");
                        go!(o,"q4_gqa_values_split",((x.hd/32) as u32,heads,z),256,0;buf,gate,vc.ptr(),position,packed,x.kv,x.hd,x.limit,cur_split as i32);
                        stage!("value_reduce");
                    }
                }else if use_flash_v3 {
                    go!(o,"qsa_gqa_flash_v3",(z,x.kv as u32,1),256,0;qn,gate,kc.ptr(),vc.ptr(),position,ids,packed,x.kv,x.hd,scale);
                    stage!("score_dot");
                    stage!("score_mask");
                    stage!("score_softmax");
                    stage!("value_reduce");
                }else if use_flash_v2 {
                    let max_sk = (self.attention.len() / (m * x.kv * 2064 * 4)).min(4) as i32;
                    let split_k: i32 = (if pos + m >= 512 { 4 } else if pos + m >= 128 { 2 } else { 1 }).min(max_sk).max(1);
                    go!(o,"qsa_gqa_flash_splitk",(split_k as u32,x.kv as u32,z),256,0;qn,kc.ptr(),vc.ptr(),position,ids,buf,x.kv,x.hd,scale,split_k);
                    stage!("score_dot");
                    stage!("score_mask");
                    stage!("score_softmax");
                    go!(o,"qsa_gqa_flash_reduce",((x.hd/32) as u32,x.kv as u32,z),256,0;buf,gate,packed,x.kv,x.hd,split_k);
                    stage!("value_reduce");
                }else if use_flash_gqa {
                    go!(o,"qsa_gqa_flash_wmma",(1,x.kv as u32,z),256,0;qn,gate,kc.ptr(),vc.ptr(),position,ids,packed,x.kv,x.hd,scale);
                    stage!("score_dot");
                    stage!("score_mask");
                    stage!("score_softmax");
                    stage!("value_reduce");
                }else if use_wmma_gqa {
                    let parts=(pos+m).min(2051).div_ceil(64) as u32;
                    go!(o,"qsa_gqa_scores_wmma",(parts,x.kv as u32,z),128,0;qn,kc.ptr(),position,buf,ids,x.kv,x.hd,scale);
                    stage!("score_dot");
                    stage!("score_mask");
                    go!(o,"qsa_gqa_probs_compact",(heads,1,z),256,0;buf,position);
                    stage!("score_softmax");
                    let v_k=if o.funcs.contains_key("qsa_gqa_values_wmma_v2"){"qsa_gqa_values_wmma_v2"}else{"qsa_gqa_values_wmma"};
                    go!(o,v_k,((x.hd/32) as u32,x.kv as u32,z),128,0;buf,gate,vc.ptr(),position,ids,packed,x.kv,x.hd);
                    stage!("value_reduce");
                }else if o.compact_sparse {
                    if !graph && m>=16 && x.heads==x.kv*8 && o.funcs.contains_key("qsa_gqa_scores_compact_v2") {
                        let parts=(pos+m).min(2051).div_ceil(32).min(16) as u32;
                        go!(o,"qsa_gqa_scores_compact_v2",(z,x.kv as u32,parts),128,0;qn,kc.ptr(),position,buf,ids,x.kv,x.hd,scale);
                        stage!("score_dot");
                        stage!("score_mask");
                        go!(o,"qsa_gqa_probs_compact",(heads,1,z),256,0;buf,position);
                        stage!("score_softmax");
                        if x.hd%64==0 && o.funcs.contains_key("mr_qsa_values_exact_d4") {
                            go!(o,"mr_qsa_values_exact_d4",(z,x.kv as u32,(x.hd/64) as u32),256,0;buf,gate,vc.ptr(),position,ids,packed,x.kv,x.hd);
                        }else{
                            go!(o,"qsa_gqa_values_compact_v2",(z,x.kv as u32,(x.hd/32) as u32),256,0;buf,gate,vc.ptr(),position,ids,packed,x.kv,x.hd);
                        }
                        stage!("value_reduce");
                    }else{
                        let parts=if graph { 128u32 } else { (pos+m).min(2051).div_ceil(4).min(128) as u32 };
                        go!(o,"qsa_gqa_scores_compact",(parts,heads/4,z),128,0;qn,kc.ptr(),position,buf,ids,x.kv,x.hd,scale);
                        stage!("score_dot");
                        stage!("score_mask");
                        go!(o,"qsa_gqa_probs_compact",(heads,1,z),256,0;buf,position);
                        stage!("score_softmax");
                        go!(o,"qsa_gqa_values_compact",((x.hd/32) as u32,heads/4,z),256,0;buf,gate,vc.ptr(),position,ids,packed,x.kv,x.hd);
                        stage!("value_reduce");
                    }
                }else{
                    let sparse=self.b3c.sparse && m>=64 && index.is_some() && pos+m>=FIRST_SPARSE && self.score_wave.is_some();
                    if sparse {
                        go!(o,"batch_score_skip", (128,heads,z),128,0;qn,kc.ptr(),position,buf,x.limit,scale,ids);
                    }else if self.score_wave.is_some() && m>=64 && pos+m>=256 {
                        let shared=self.b3c.score;
                        go!(o,if shared{"batch_score_shared"}else{"q4_scores_wave"},((pos+m).div_ceil(4).min(128) as u32,if shared{heads/4}else{heads},z),128,0;qn,kc.ptr(),position,buf,x.limit,scale);
                    }else{
                        go!(o,"qwen_gqa_scores",(if graph{128}else{(pos+m).min(128) as u32},heads,z),x.hd/2,0;qn,kc.ptr(),position,buf,x.kv,x.hd,x.limit,scale);
                    }
                    stage!("score_dot");
                    if !sparse {o.mask_at(buf,ids,pos,m,step)?;}
                    stage!("score_mask");
                    go!(o,if sparse{"batch_prob_skip"}else{"qwen_gqa_probs"},(heads,1,z),x.hd,0;buf,position,x.limit);
                    stage!("score_softmax");
                    let (kernel,values)=if let Some(tmp)=self.value_pairs.as_ref().filter(|_|m>=16) {
                        let stride=x.kv*x.hd;
                        go!(o,"batch_v_pairs",(grid(stride,256).0,(pos+m).div_ceil(2) as u32,1),256,0;vc.ptr(),tmp.ptr(),stride,pos+m,x.limit);
                        ("batch_v_reduce",tmp.ptr())
                    }else{("qwen4_gqa_values",vc.ptr())};
                    let shared=self.b3c.value && m>=64 && self.value_pairs.is_some();
                    let kernel=match (sparse && !self.b3c.branchless_v && self.value_pairs.is_some(),shared){
                        (true,true)=>"batch_v_both",(true,false)=>"batch_v_skip",
                        (false,true)=>"batch_value_shared",_=>kernel,
                    };
                    go!(o,kernel,((x.hd/32) as u32,if shared{heads/2}else{heads},z),256,0;buf,gate,values,position,packed,x.kv,x.hd,x.limit);
                    stage!("value_reduce");
                }
                dense(*out,branch,false)?;
                stage!("output_projection");
            }
        }
        if !fused{go!(o,"hc_add",(grid(d,256).0,x.h as u32,z),256,0;state,branch,inject,d);}
        hc(&l.ffn,events,fused,false)?;
        if !detail { stage!("hc"); }
        let route_b32 = o.funcs.contains_key("q4_b32_route_shared");
        let route=fused && verify_fast && bw&BW_SMALL==0 && (l.sg.fmt,l.su.fmt)==(8,8) && (route_b32 || !o.funcs.contains_key("q4_b32_q8_wave1"));
        let bw_moe=bw&BW_MOE!=0 && l.gate.fmt==l.up.fmt && matches!(l.gate.fmt,12|13|18|21|23)
            && l.gate.stride==l.up.stride && l.down.k==512 && matches!(l.down.fmt,12|13|14|21|23);
        let use_moe_dedup = bw_moe && self.dedup_moe & 2 != 0 && slots <= 64
            && matches!(l.gate.fmt, 18 | 21 | 23) && matches!(l.down.fmt, 12 | 21 | 23)
            && (self.dedup_moe == 2 || m >= 3 || matches!(l.gate.fmt, 18 | 21));
        let b32_router_k = o.funcs.contains_key("q4_b32_router_shared_gu_m8");
        let fuse_router_shared = p20_router_fuse
            && use_moe_dedup
            && !route
            && bw & BW_SMALL != 0
            && self.dedup_moe & 1 != 0
            && (l.sg.fmt, l.su.fmt) == (8, 8)
            && (b32_router_k || !o.funcs.contains_key("q4_b32_q8_wave1"))
            && !self.trace_experts
            && audit.is_none()
            && m < 64
            && (b32_router_k || o.funcs.contains_key("q4_bw_router_shared_gu_m8"))
            && o.funcs.contains_key("q4_router_select_dedup");
        let fuse_moe_pack = p30_moe_pack_fuse
            && fuse_router_shared
            && !b32_router_k
            && matches!(l.gate.fmt, 21 | 23)
            && matches!(m, 2 | 3 | 4 | 8)
            && x.ff % 32 == 0
            && o.funcs.contains_key("q4_bw_router_shared_gu_pack_m8")
            && o.funcs.contains_key("q4_bw_moe_gu_pack_dedup_iq4xs");
        if fuse_router_shared {
            if fuse_moe_pack {
                let rk = match m { 2=>"q4_bw_router_shared_gu_pack_m2", 3=>"q4_bw_router_shared_gu_pack_m3", 4=>"q4_bw_router_shared_gu_pack_m4", _=>"q4_bw_router_shared_gu_pack_m8" };
                go!(o,rk,((x.ne + 1 + x.ff / 32) as u32,1,1),256,0;
                    l.router,l.shared_router,mixed,scores,l.sg.w,l.su.w,packed,gate,d as i32,x.ne as i32,x.ff as i32,x.top as i32);
            } else {
                let rk = match (b32_router_k, m) {
                    (true, 2)=>"q4_b32_router_shared_gu_m2", (true, 3)=>"q4_b32_router_shared_gu_m3",
                    (true, 4)=>"q4_b32_router_shared_gu_m4", (true, _)=>"q4_b32_router_shared_gu_m8",
                    (false, 2)=>"q4_bw_router_shared_gu_m2", (false, 3)=>"q4_bw_router_shared_gu_m3",
                    (false, 4)=>"q4_bw_router_shared_gu_m4", (false, _)=>"q4_bw_router_shared_gu_m8",
                };
                go!(o,rk,((x.ne + 1 + 2 * x.ff) as u32,1,1),256,0;
                    l.router,l.shared_router,mixed,scores,l.sg.w,l.su.w,packed,gate,up,d as i32,x.ne as i32,x.ff as i32,x.top as i32);
            }
            go!(o,"q4_router_select_dedup",(1,1,1),m*32,0;scores,ids,weights,groups,x.ne as i32,x.top as i32,m as i32);
            stage!("router_top8");
        } else {
            if m>=64 && o.funcs.contains_key("q4_router_wmma_bf16") {
                go!(o,"q4_router_wmma_bf16",(grid(x.ne+1,32).0,grid(m,64).0,1),128,0;l.router,l.shared_router,mixed,scores,d,x.ne,m);
            }else if b3.router_tile>0 && m>=b3.router_tile {
                let name=if b3.router_tile==16{"q4_router_tile_16"}else{"q4_router_tile_8"};
                go!(o,name,((x.ne+1) as u32,grid(m,b3.router_tile).0,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne,m);
            }else if bw&BW_MOE!=0 && self.dedup_moe&1!=0 {
                let kname=match m { 2=>"q4_bw_router_m2", 3=>"q4_bw_router_m3", 4=>"q4_bw_router_m4", _=>"q4_bw_router_m8" };
                go!(o,kname,((x.ne+1) as u32,1,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne);
            }else{
                go!(o,"q4_router_rows",gz(x.ne+1,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne);
            }
            if route{
                let rk = if route_b32 { "q4_b32_route_shared" } else { "q4_route_shared" };
                go!(o,rk,gz(1+2*x.ff/16,1),128,0;scores,ids,weights,x.ne,x.top,l.sg.w,l.su.w,packed,gate,up,d,x.ff);
            }else{
                go!(o,"q4_router_select",gz(1,1),32,0;scores,ids,weights,x.ne,x.top);
            }
            if let Some(dir)=audit {audit_row(o.hip,dir,pos,idx,"ids",ids,m*x.top)?;}
            stage!("router_top8");
            if self.trace_experts {
                // Separate untimed capture: do not insert readbacks into event runs.
                o.hip.sync()?;
                let mut bytes=vec![0u8;slots*4];
                o.hip.copy_d2h_sync(&mut bytes,ids)?;
                let mut counts=vec![0u32;x.ne];
                for word in bytes.chunks_exact(4) {
                    let e=u32::from_le_bytes(word.try_into().unwrap()) as usize;
                    *counts.get_mut(e).ok_or("bad expert ID")?+=1;
                }
                eprintln!("Q4_EXPERT {pos} {m} {idx} {} {} {} {counts:?}",l.gate.fmt,l.up.fmt,l.down.fmt);
            }
        }
        if bw_moe {
            if !route && !fuse_router_shared {
                if bw&BW_SMALL!=0 && (l.sg.fmt,l.su.fmt)==(8,8) {
                    let b32 = o.funcs.contains_key("q4_b32_q8_pair_cta256");
                    if self.dedup_moe&1!=0 {
                        let kname=match (b32, m) {
                            (true, 2)=>"q4_b32_q8_pair_m2", (true, 3)=>"q4_b32_q8_pair_m3", (true, 4)=>"q4_b32_q8_pair_m4", (true, _)=>"q4_b32_q8_pair_m8",
                            (false, 2)=>"q4_bw_q8_pair_m2", (false, 3)=>"q4_bw_q8_pair_m3", (false, 4)=>"q4_bw_q8_pair_m4", (false, _)=>"q4_bw_q8_pair_m8",
                        };
                        go!(o,kname,(x.ff as u32,2,1),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
                    }else{
                        let kname = if b32 { "q4_b32_q8_pair_cta256" } else { "q4_bw_q8_pair_cta256" };
                        go!(o,kname,(x.ff as u32,2,z),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
                    }
                }else if verify_fast && (l.sg.fmt,l.su.fmt)==(8,8) && !o.funcs.contains_key("q4_b32_q8_wave1") {
                    go!(o,"mtp_q8_pair",(grid(x.ff,16).0,z,2),128,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,x.top);
                }else if (l.sg.fmt,l.su.fmt)==(8,8) && o.funcs.contains_key("q4_b32_q8_pair_cta256") {
                    go!(o,"q4_b32_q8_pair_cta256",(x.ff as u32,2,z),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
                }else{
                    go!(o,"batch_shared",gy(x.ff,16),128,0;l.sg.w,l.sg.fmt,packed,gate,d,x.ff,x.top,false);
                    go!(o,"batch_shared",gy(x.ff,16),128,0;l.su.w,l.su.fmt,packed,up,d,x.ff,x.top,false);
                }
            }
            if !fuse_router_shared { stage!("bw_shared_gu"); }
            let mut down_shared_fused = false;
            if use_moe_dedup {
                if !fuse_router_shared {
                    if slots <= 32 {
                        go!(o,"q4_bw_moe_dedup_small",(1,1,1),32,0;ids,groups,slots);
                    } else {
                        go!(o,"q4_bw_moe_dedup_64",(1,1,1),64,0;ids,groups,slots);
                    }
                }
                let moe_down_in = if fuse_moe_pack {
                    let gu_pack_name = if l.gate.fmt == 23 {
                        "q4_bw_moe_gu_pack_dedup_iq4xs"
                    } else {
                        "q4_bw_moe_gu_pack_dedup_iq3s"
                    };
                    go!(o,gu_pack_name,((x.ff / 32) as u32,1,slots as u32),256,0;
                        l.gate.w,l.up.w,packed,gate,d,x.ff,groups,l.gate.stride,x.top);
                    stage!("bw_moe_gu");
                    gate
                } else {
                    let gu_name = match l.gate.fmt {
                        18 => "q4_bw_moe_gu_dedup_iq3xxs",
                        23 => if o.funcs.contains_key("q4_b32_moe_gu_dedup_iq4xs") { "q4_b32_moe_gu_dedup_iq4xs" } else { "q4_bw_moe_gu_dedup_iq4xs" },
                        _ => "q4_bw_moe_gu_dedup_iq3s",
                    };
                    go!(o,gu_name,(grid(x.ff,4).0,1,slots as u32),128,0;
                        l.gate.w,l.up.w,packed,gate,up,d,x.ff,groups,l.gate.stride,x.top);
                    stage!("bw_moe_gu");
                    go!(o,"q4_product_pack",grid(m*(x.top+1)*x.ff,256),256,0;gate,up,packed);
                    stage!("bw_moe_pack");
                    packed
                };
                let b32_down_k = o.funcs.contains_key("q4_b32_moe_down_shared_q4k_m8");
                if p20_down_fuse && bw&BW_SMALL!=0 && l.sd.fmt==8
                    && (b32_down_k || !o.funcs.contains_key("q4_b32_q8_wave1"))
                    && matches!(l.down.fmt, 12 | 21 | 23)
                    && l.sd.k==l.down.k && l.sd.n==l.down.n
                    && (b32_down_k || o.funcs.contains_key("q4_bw_moe_down_shared_iq4xs_m8")) {
                    let (dname, moe_gx) = match (b32_down_k, l.down.fmt, m) {
                        (true, 23, 2) => ("q4_b32_moe_down_shared_iq4xs_m2", grid(l.down.n, 8).0),
                        (true, 23, 3) => ("q4_b32_moe_down_shared_iq4xs_m3", grid(l.down.n, 8).0),
                        (true, 23, 4) => ("q4_b32_moe_down_shared_iq4xs_m4", grid(l.down.n, 8).0),
                        (true, 23, _) => ("q4_b32_moe_down_shared_iq4xs_m8", grid(l.down.n, 8).0),
                        (true, 21, 2) => ("q4_b32_moe_down_shared_iq3s_m2", grid(l.down.n, 8).0),
                        (true, 21, 3) => ("q4_b32_moe_down_shared_iq3s_m3", grid(l.down.n, 8).0),
                        (true, 21, 4) => ("q4_b32_moe_down_shared_iq3s_m4", grid(l.down.n, 8).0),
                        (true, 21, _) => ("q4_b32_moe_down_shared_iq3s_m8", grid(l.down.n, 8).0),
                        (true, _, 2) => ("q4_b32_moe_down_shared_q4k_m2", grid(l.down.n, 16).0),
                        (true, _, 3) => ("q4_b32_moe_down_shared_q4k_m3", grid(l.down.n, 16).0),
                        (true, _, 4) => ("q4_b32_moe_down_shared_q4k_m4", grid(l.down.n, 16).0),
                        (true, _, _) => ("q4_b32_moe_down_shared_q4k_m8", grid(l.down.n, 16).0),
                        (false, 23, 2) => ("q4_bw_moe_down_shared_iq4xs_m2", grid(l.down.n, 8).0),
                        (false, 23, 3) => ("q4_bw_moe_down_shared_iq4xs_m3", grid(l.down.n, 8).0),
                        (false, 23, 4) => ("q4_bw_moe_down_shared_iq4xs_m4", grid(l.down.n, 8).0),
                        (false, 23, _) => ("q4_bw_moe_down_shared_iq4xs_m8", grid(l.down.n, 8).0),
                        (false, 21, 2) => ("q4_bw_moe_down_shared_iq3s_m2", grid(l.down.n, 8).0),
                        (false, 21, 3) => ("q4_bw_moe_down_shared_iq3s_m3", grid(l.down.n, 8).0),
                        (false, 21, 4) => ("q4_bw_moe_down_shared_iq3s_m4", grid(l.down.n, 8).0),
                        (false, 21, _) => ("q4_bw_moe_down_shared_iq3s_m8", grid(l.down.n, 8).0),
                        (false, _, 2) => ("q4_bw_moe_down_shared_q4k_m2", grid(l.down.n, 16).0),
                        (false, _, 3) => ("q4_bw_moe_down_shared_q4k_m3", grid(l.down.n, 16).0),
                        (false, _, 4) => ("q4_bw_moe_down_shared_q4k_m4", grid(l.down.n, 16).0),
                        (false, _, _) => ("q4_bw_moe_down_shared_q4k_m8", grid(l.down.n, 16).0),
                    };
                    let extra_z = grid(l.sd.n, 4).0.div_ceil(moe_gx);
                    go!(o,dname,(moe_gx,1,slots as u32 + extra_z),128,0;
                        l.down.w,l.sd.w,moe_down_in,down,l.down.k as i32,l.down.n as i32,groups,l.down.stride as i32,x.top as i32,slots as i32);
                    down_shared_fused = true;
                } else {
                    match l.down.fmt {
                        23 => {
                            go!(o,"q4_bw_moe_down_sub16_dedup_iq4xs",(grid(l.down.n,8).0,1,slots as u32),128,0;
                                l.down.w,moe_down_in,down,l.down.k,l.down.n,groups,l.down.stride,x.top);
                        }
                        21 => {
                            go!(o,"q4_bw_moe_down_sub16_dedup_iq3s",(grid(l.down.n,8).0,1,slots as u32),128,0;
                                l.down.w,moe_down_in,down,l.down.k,l.down.n,groups,l.down.stride,x.top);
                        }
                        _ => {
                            let kname = if o.funcs.contains_key("q4_b32_moe_down_q4k_dedup") { "q4_b32_moe_down_q4k_dedup" } else { "q4_bw_moe_down_q4k_dedup" };
                            go!(o,kname,(grid(l.down.n,16).0,1,slots as u32),128,0;
                                l.down.w,moe_down_in,down,l.down.k,l.down.n,groups,l.down.stride,x.top);
                        }
                    }
                }
                stage!("bw_moe_down");
            } else {
                if l.gate.fmt==23 && o.funcs.contains_key("q4_b32_moe_gu_iq4xs") {
                    go!(o,"q4_b32_moe_gu_iq4xs",(grid(x.ff,4).0,1,slots as u32),128,0;
                        l.gate.w,l.up.w,packed,gate,up,d,x.ff,ids,l.gate.stride,x.top);
                }else{
                    let gu_k=if matches!(l.gate.fmt,12|13){"q4_bw_moe_gu_fused_k"}else{"q4_bw_moe_gu_fused"};
                    go!(o,gu_k,(grid(x.ff,4).0,1,slots as u32),128,0;
                        l.gate.w,l.up.w,l.gate.fmt,packed,gate,up,d,x.ff,ids,l.gate.stride,x.top);
                }
                stage!("bw_moe_gu");
                go!(o,"q4_product_pack",grid(m*(x.top+1)*x.ff,256),256,0;gate,up,packed);
                stage!("bw_moe_pack");
                if matches!(l.down.fmt,21|23) {
                    go!(o,"q4_bw_moe_down_sub16",(grid(l.down.n,8).0,1,slots as u32),128,0;
                        l.down.w,l.down.fmt,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
                }else if l.down.fmt==12 {
                    let kname = if o.funcs.contains_key("q4_b32_moe_down_q4k") { "q4_b32_moe_down_q4k" } else { "q4_bw_moe_down_q4k" };
                    go!(o,kname,(grid(l.down.n,16).0,1,slots as u32),128,0;
                        l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
                }else if l.down.fmt==13 {
                    go!(o,"q4_bw_moe_down_q5k",(grid(l.down.n,16).0,1,slots as u32),128,0;
                        l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
                }else{
                    go!(o,"q4_bw_moe_down_q6k",(grid(l.down.n,4).0,1,slots as u32),128,0;
                        l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
                }
                stage!("bw_moe_down");
            }
            if !down_shared_fused {
                if bw&BW_SMALL!=0 && l.sd.fmt==8 {
                    let b32 = o.funcs.contains_key("q4_b32_q8_m2");
                    let kname=match (b32, m) {
                        (true, 2)=>"q4_b32_q8_m2", (true, 3)=>"q4_b32_q8_m3", (true, 4)=>"q4_b32_q8_m4", (true, _)=>"q4_b32_q8_m8",
                        (false, 2)=>"q4_bw_q8_m2", (false, 3)=>"q4_bw_q8_m3", (false, 4)=>"q4_bw_q8_m4", (false, _)=>"q4_bw_q8_m8",
                    };
                    go!(o,kname,(grid(l.sd.n,4).0,1,1),128,0;
                        l.sd.w,packed.wrapping_byte_add(x.top*(l.sd.k/32)*40),
                        down.wrapping_byte_add(x.top*l.sd.n*4),
                        l.sd.k,l.sd.n,(x.top+1)*(l.sd.k/32),(x.top+1)*l.sd.n);
                }else if l.sd.fmt==8 && o.funcs.contains_key("q4_b32_q8_wave1") {
                    go!(o,"q4_b32_q8_wave1",(grid(l.sd.n,4).0,z,1),128,0;
                        l.sd.w,packed.wrapping_byte_add(x.top*(l.sd.k/32)*40),
                        down.wrapping_byte_add(x.top*l.sd.n*4),
                        l.sd.k,l.sd.n,(x.top+1)*(l.sd.k/32),(x.top+1)*l.sd.n);
                }else{
                    go!(o,"batch_shared",gy(l.sd.n,16),128,0;l.sd.w,l.sd.fmt,packed,down,l.sd.k,l.sd.n,x.top,true);
                }
                stage!("bw_shared_down");
            }
        }else{
            let gate16=hybrid(l.gate.fmt) && hybrid(l.up.fmt);
            let down16=hybrid(l.down.fmt);
            let fast_moe=o.funcs.contains_key("down_q4k_fast_v2");
            let wmma_v2=grouped && !gate16 && !down16 && self.moe_width==8
                && o.funcs.contains_key("moe_tiles_wmma")
                && (l.gate.k,l.gate.n,l.down.k,l.down.n)==(2048,512,512,2048)
                && matches!(l.gate.fmt,12|13|18|21|23) && matches!(l.up.fmt,12|13|18|21|23) && matches!(l.down.fmt,12|13|14|21|23)
                && (fast_moe || (
                    o.funcs.contains_key(match l.gate.fmt {12=>"gu_q4k_v2",13=>"gu_q5k_v2",18=>"gu_iq3xxs_v2",21=>"gu_iq3s_v2",_=>"gu_iq4xs_v2"})
                    && o.funcs.contains_key(match l.up.fmt {12=>"gu_q4k_v2",13=>"gu_q5k_v2",18=>"gu_iq3xxs_v2",21=>"gu_iq3s_v2",_=>"gu_iq4xs_v2"})
                    && o.funcs.contains_key(match l.down.fmt {12=>"down_q4k_v2",13=>"down_q5k_v2",14=>"down_q6k_v2",21=>"down_iq3s_v2",_=>"down_iq4xs_v2"})
                ));
            let use_moe_v3_64 = wmma_v2 && fast_moe && tile
                && l.gate.fmt == 23 && l.up.fmt == 23 && l.down.fmt == 12
                && l.gate.stride == l.up.stride
                && o.funcs.contains_key("moe_tiles_wmma_64")
                && o.funcs.contains_key("gu_iq4xs_fused_fast_v3")
                && o.funcs.contains_key("down_q4k_fast_v3");
            let use_gu_b32_iq4xs = wmma_v2 && !fast_moe && tile
                && l.gate.fmt == 23 && l.up.fmt == 23
                && l.gate.stride == l.up.stride
                && o.funcs.contains_key("mr_gu_iq4xs_b32_w32")
                && o.funcs.contains_key("q4_b32_moe_gu_small_iq4xs");
            let use_moe_b32_64 = use_gu_b32_iq4xs
                && l.down.fmt == 12
                && o.funcs.contains_key("moe_tiles_wmma_64")
                && o.funcs.contains_key("mr_down_q4k_b32");
            if wmma_v2 {
                go!(o,if use_moe_v3_64 || use_moe_b32_64{"moe_tiles_wmma_64"}else{"moe_tiles_wmma"},grid(1,1),256,0;ids,groups,slots);
            }else if grouped {
                go!(o,if gate16{"moe_tiles16"}else{"moe_tiles"},grid(1,1),256,0;ids,groups,slots,self.moe_width);
            }else{
                go!(o,"batch_group",grid(1,1),x.ne,0;ids,groups,inverse,slots,x.ne);
            }
            stage!("moe_group");
            gather(d,false)?;
            stage!("moe_route_gather");
            let bw_pair=bw&BW_SMALL!=0 && (l.sg.fmt,l.su.fmt)==(8,8);
            let pair_shared=bw_pair || (verify_fast && (l.sg.fmt,l.su.fmt)==(8,8));
            if bw_pair && !route {
                let b32 = o.funcs.contains_key("q4_b32_q8_pair_cta256");
                let kname = if b32 { "q4_b32_q8_pair_cta256" } else { "q4_bw_q8_pair_cta256" };
                go!(o,kname,(x.ff as u32,2,z),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
            }else if pair_shared && !route && !o.funcs.contains_key("q4_b32_q8_wave1") {
                go!(o,"mtp_q8_pair",(grid(x.ff,16).0,z,2),128,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,x.top);
            }else if pair_shared && !route && o.funcs.contains_key("q4_b32_q8_pair_cta256") {
                go!(o,"q4_b32_q8_pair_cta256",(x.ff as u32,2,z),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
            }
            let use_gu_fused = wmma_v2 && fast_moe && tile
                && l.gate.fmt == l.up.fmt && l.gate.stride == l.up.stride
                && o.funcs.contains_key("gu_iq4xs_fused_fast_v2");
            let use_exact_gu_fused = wmma_v2 && !fast_moe && tile
                && l.gate.fmt == l.up.fmt && l.gate.stride == l.up.stride
                && matches!(l.gate.fmt, 18 | 21 | 23)
                && o.funcs.contains_key("gu_iq4xs_fused_exact_v2");
            if use_gu_fused || use_exact_gu_fused {
                let (fused_name, gu_row_tile, gu_threads) = if use_gu_fused {
                    (match l.gate.fmt {
                        12 => "gu_q4k_fused_fast_v2",
                        13 => "gu_q5k_fused_fast_v2",
                        18 => "gu_iq3xxs_fused_fast_v2",
                        21 => "gu_iq3s_fused_fast_v2",
                        _  => if use_moe_v3_64 { "gu_iq4xs_fused_fast_v3" } else { "gu_iq4xs_fused_fast_v2" },
                    }, 64usize, 128usize)
                } else if use_gu_b32_iq4xs {
                    ("mr_gu_iq4xs_b32_w32", 16usize, 32usize)
                } else {
                    (match l.gate.fmt {
                        18 => "gu_iq3xxs_fused_exact_v2",
                        21 => "gu_iq3s_fused_exact_v2",
                        _  => "gu_iq4xs_fused_exact_v2",
                    }, 16usize, 128usize)
                };
                let max_wmma = (slots / 5).max(1) as u32;
                let max_small = x.ne.min(slots) as u32;
                let paired_u = paired.wrapping_byte_add(2 * slots * x.ff * 4);
                go!(o, fused_name, (grid(x.ff, gu_row_tile).0, 1, max_wmma), gu_threads, 0;
                    l.gate.w, l.up.w, gathered, paired, groups, l.gate.stride, slots);
                if use_gu_b32_iq4xs {
                    go!(o, "q4_b32_moe_gu_small_iq4xs", (grid(x.ff, 4).0, 1, max_small), 128, 0;
                        l.gate.w, l.up.w, gathered, paired, d, x.ff, groups, l.gate.stride, slots);
                } else {
                    let small_gu = "moe_project_small";
                    go!(o, small_gu, (grid(x.ff, 4).0, 1, max_small), 128, 0;
                        l.gate.w, l.gate.fmt, gathered, paired, d, x.ff, groups, l.gate.stride, slots);
                    go!(o, small_gu, (grid(x.ff, 4).0, 1, max_small), 128, 0;
                        l.up.w, l.up.fmt, gathered, paired_u, d, x.ff, groups, l.up.stride, slots);
                    go!(o, "moe_small_silu_mul", (grid(4 * x.ff, 256).0, 1, max_small), 256, 0;
                        paired, paired_u, x.ff, groups, slots);
                }
                stage!(match l.gate.fmt {
                    18=>"gate_up_iq3xxs", 21=>"gate_up_iq3s", 23=>"gate_up_iq4xs",
                    12=>"gate_up_q4k", _=>"gate_up_q5k"
                });
                // Shared gate & up -> gate/up scratch -> pack directly to gathered[2*slots].
                let fused_shared = self.full!=0 && m>=64 && l.sg.fmt==8 && l.su.fmt==8 && x.ff%32==0
                    && o.funcs.contains_key("i8_shared_gu_pack");
                if fused_shared {
                    go!(o,"i8_shared_gu_pack",(grid(x.ff,32).0,grid(m,64).0,1),128,0;
                        l.sg.w,l.su.w,packed,gathered.wrapping_byte_add(2*slots*(x.ff/32)*40),d,x.ff,m);
                } else if self.full!=0 && m>=64 && l.sg.fmt==8 && o.funcs.contains_key("i8_full64_q8") {
                    go!(o,"i8_full64_q8",(grid(x.ff,64).0,grid(m,64).0,1),128,0;l.sg.w,packed,gate,d,x.ff,m);
                    go!(o,"i8_full64_q8",(grid(x.ff,64).0,grid(m,64).0,1),128,0;l.su.w,packed,up,d,x.ff,m);
                } else if l.sg.fmt==8 && l.su.fmt==8 && m>=16 && x.ff>=256 && x.ff%64==0 && o.funcs.contains_key("mr_q8_b32_m64n64") {
                    go!(o,"mr_q8_b32_m64n64",(grid(x.ff,64).0,grid(m,64).0,1),128,0;l.sg.w,packed,gate,d,x.ff,m);
                    go!(o,"mr_q8_b32_m64n64",(grid(x.ff,64).0,grid(m,64).0,1),128,0;l.su.w,packed,up,d,x.ff,m);
                } else if self.b3c.shared_fast && m>=64 && l.sg.fmt==8 && l.su.fmt==8 && (l.sg.k,l.sg.n)==(2048,512) {
                    go!(o,"batch_pair_64_8",(grid(x.ff,8).0,grid(m,8).0,1),128,0;l.sg.w,packed,gate,m);
                    go!(o,"batch_pair_64_8",(grid(x.ff,8).0,grid(m,8).0,1),128,0;l.su.w,packed,up,m);
                } else {
                    matrix(l.sg,packed,gate)?;
                    matrix(l.su,packed,up)?;
                }
                stage!("shared_expert");
                let max_padded = slots + x.ne * 4;
                go!(o, "q4_pack_paired_q8", grid(max_padded * x.ff, 256), 256, 0;
                    paired, gathered, groups, x.ff, slots);
                if !fused_shared {
                    go!(o, "q4_product_pack", grid(m * x.ff, 256), 256, 0;
                        gate, up, gathered.wrapping_byte_add(2 * slots * (x.ff / 32) * 40));
                }
                stage!("moe_activation_pack");
                project(false,down16,wmma_v2,l.down,l.sd,down,true,events)?;
                stage!("down_scatter");
            } else {
            project(pair_shared,gate16,wmma_v2,l.gate,l.sg,gate,false,events)?;
            stage!("gate_scatter");
            project(pair_shared,gate16,wmma_v2,l.up,l.su,up,false,events)?;
            stage!("up_scatter");
            go!(o,"q4_product_pack",grid(m*(x.top+1)*x.ff,256),256,0;gate,up,packed);
            // After both scatters no consumer needs the previous inverse map.
            // Reuse its storage only when the two projection formats disagree.
            if !wmma_v2 && gate16 != down16 {
                go!(o,if down16{"moe_tiles16"}else{"moe_tiles"},grid(1,1),256,0;ids,groups,slots,self.moe_width);
            }
            stage!("moe_activation_pack");
            gather(x.ff,true)?;
            stage!("moe_pack_gather");
            project(false,down16,wmma_v2,l.down,l.sd,down,true,events)?;
            stage!("down_scatter");
            }
        }
        if !bw_moe && direct_merge {
            go!(o,"q4_merge_add_direct",gz(d,128),128,0;branch,paired,inverse,weights,state,inject,d,x.top,x.h,slots);
        }else if p20_merge_fuse && bw_moe && idx + 1 < layers.len() && idx + 1 != pl.layer
            && o.funcs.contains_key("q4_merge_add_norm_pack") {
            go!(o,"q4_merge_add_norm_pack",gz(x.h,1),d/4,d*4;
                down,weights,state,inject,layers[idx + 1].attn.norm,normed,packed,d as i32,x.top as i32,x.eps.to_bits());
            skip_attn_norm = true;
        }else{
            go!(o,"q4_merge_add",gz(d,128),128,0;branch,down,weights,state,inject,d,x.top,x.h);
        }
        stage!("moe_down_merge");
    }
    Ok(())
 }

 pub fn restore(&self,layers:&[Layer],pl:&PleLayer,pos:usize,m:usize,keep:usize)->Result<()>{
    let j=self.journal.as_ref().ok_or("missing journal")?;
    if keep==0 || keep>=m || m>j.width{return Err("invalid accepted prefix".into())}
    let hip=self.ops.hip;
    if j.gdn_s0 {
        if let (Some(descs), true) = (&j.gdn_descs, self.ops.funcs.contains_key("q4_gdn_restore_all")) {
            let o = &self.ops;
            let x = o.x;
            go!(o,"q4_gdn_restore_all",(x.vh as u32,8,j.delta.len() as u32),128,0;
                descs.ptr(),x.conv as i32,x.kh as i32,x.vh as i32,keep as i32);
        } else {
            return Err("missing q4_gdn_restore_all".into());
        }
    } else {
        let mut idx=0;
        for l in layers{
            if let Mixer::Delta{history,state,..}=&l.mix{
                let (hist,states)=&j.delta[idx];
                mtp::copy(hip,history.ptr(),hist.offset((keep-1)*history.len()),history.len())?;
                mtp::copy(hip,state.ptr(),states.offset((keep-1)*state.len()),state.len())?;
                idx+=1;
            }
        }
    }
    // Only discarded positions overwrite these ring slots (width <= 4, ring = 9).
    let row=self.ops.x.hidden*4;
    let ring=pl.history.len()/row;
    for i in keep..m{
        let at=(pos+i)%ring*row;
        mtp::copy(hip,pl.history.offset(at),j.ple.offset(at),row)?;
    }
    Ok(())
 }

 // Phase 20-B2 / Track E5: Batched 0-ULP output-head HC for DFlash 2 verify (replaces 36-72 scalar ops + 4-8 copies).
 pub fn dflash_head_hc(&self,head:&Hc,dst_q8:Ptr,m:usize)->Result<bool>{
    let o=&self.ops;
    let x=o.x;
    let b32 = o.funcs.contains_key("q4_b32_hc_down_m2")
        && o.funcs.contains_key("q4_b32_q6_m2")
        && o.funcs.contains_key("q4_b32_q8_m2");
    if !matches!(m,2|3|4|8)
        || self.decode_bw&BW_DENSE==0
        || head.down.fmt!=8
        || !matches!(head.up.fmt,8|14)
        || head.down.k!=8192
        || head.down.n!=256
        || (x.r,x.h,x.d)!=(256,4,2048)
        || !phase20_flag(o.hip, "QWEN4_P20_HEAD_HC_BATCH")
        || (!b32 && o.funcs.contains_key("q4_b32_q8_wave1"))
        || !o.funcs.contains_key("q4_bw_hc_head_mix_pack")
    {
        return Ok(false);
    }
    let z = m as u32;
    let state = self.residual();
    go!(o,"hc_norm_pack",(x.h as u32,1,z),x.d/4,x.d*4;state,head.norm,o.normed,o.packed,x.d,x.eps.to_bits());
    let down_k = match (b32, m) {
        (true, 2)=>"q4_b32_hc_down_m2", (true, 3)=>"q4_b32_hc_down_m3", (true, 4)=>"q4_b32_hc_down_m4", (true, _)=>"q4_b32_hc_down_m8",
        (false, 2)=>"q4_bw_hc_down_m2", (false, 3)=>"q4_bw_hc_down_m3", (false, 4)=>"q4_bw_hc_down_m4", (false, _)=>"q4_bw_hc_down_m8",
    };
    go!(o,down_k,(head.down.n as u32,1,1),if b32 && m == 8 { 128 } else { 256 },0;head.down.w,o.packed,o.low,x.hidden,x.r,x.h);
    go!(o,"qwen_pack_q8",(1,z,1),256,0;o.low,o.packed,x.r);
    if head.up.fmt == 14 {
        if b32 {
            let up_k = match m { 2=>"q4_b32_q6_m2", 3=>"q4_b32_q6_m3", 4=>"q4_b32_q6_m4", _=>"q4_b32_q6_m8" };
            go!(o,up_k,(grid(x.hidden,4).0,1,1),if m == 2 { 64 } else { 128 },0;head.up.w,o.packed,o.gates,x.r,x.hidden);
        } else {
            match m {
                2 => { go!(o,"q4_bw_q6_m2",(grid(x.hidden,4).0,1,1),128,0;head.up.w,o.packed,o.packed.wrapping_byte_add((x.r/32)*40),o.gates,o.gates.wrapping_byte_add(x.hidden*4),x.r,x.hidden); }
                3 => { go!(o,"q4_bw_q6_m3",(grid(x.hidden,4).0,1,1),128,0;head.up.w,o.packed,o.gates,x.r,x.hidden); }
                4 => { go!(o,"q4_bw_q6_m4",(grid(x.hidden,4).0,1,1),128,0;head.up.w,o.packed,o.gates,x.r,x.hidden); }
                _ => { go!(o,"q4_bw_q6_m8",(grid(x.hidden,4).0,1,1),128,0;head.up.w,o.packed,o.gates,x.r,x.hidden); }
            }
        }
    } else {
        let up_k = match (b32, m) {
            (true, 2)=>"q4_b32_q8_m2", (true, 3)=>"q4_b32_q8_m3", (true, 4)=>"q4_b32_q8_m4", (true, _)=>"q4_b32_q8_m8",
            (false, 2)=>"q4_bw_q8_m2", (false, 3)=>"q4_bw_q8_m3", (false, 4)=>"q4_bw_q8_m4", (false, _)=>"q4_bw_q8_m8",
        };
        go!(o,up_k,(grid(x.hidden,4).0,1,1),128,0;head.up.w,o.packed,o.gates,x.r,x.hidden,x.r/32,x.hidden);
    }
    go!(o,"q4_bw_hc_head_mix_pack",(grid(x.d,256).0,1,z),256,0;o.normed,o.gates,dst_q8,x.d as i32,x.h as i32);
    Ok(true)
 }

 // Slot 22 is unused by run(). Keep all target IDs on device until the whole
 // verification batch is complete. Both reductions prefer the lowest ID.
 pub fn reduce(&self,logits:Ptr,vocab:usize,slot:usize)->Result<()>{
    let o=&self.ops;
    let groups=self.arena.offset(22*self.stride);
    let result=self.arena.offset(22*self.stride+2048+4*slot);
    go!(o,"mtp_groups",(256,1,1),256,0;logits,groups,vocab);
    go!(o,"qwen_vocab_argmax",(1,1,1),256,0;groups,256,result);
    Ok(())
 }

 // Phase 19-D: 100% 0-ULP bit-exact fused LDS-cached Q6_K lm_head + batched argmax.
 // Skips writing 4-8 MB full-vocab logits and replaces M*2 reduction launches with 2 launches.
 pub fn dflash_q6_argmax(&self,output:Matrix,x_q8:Ptr,m:usize,vocab:usize)->Result<bool>{
    let o=&self.ops;
    if !matches!(m,2|3|4|8)
        || self.decode_bw&BW_DENSE==0
        || output.fmt!=14
        || output.k!=2048
        || std::env::var("QWEN4_HEAD_ARGMAX_FUSED").as_deref()==Ok("0")
        || !o.funcs.contains_key("q4_bw_q6_argmax_m8")
        || !o.funcs.contains_key("q4_bw_argmax_batch_pass2")
    {
        return Ok(false);
    }
    let kname=match m {
        2=>"q4_bw_q6_argmax_m2",
        3=>"q4_bw_q6_argmax_m3",
        4=>"q4_bw_q6_argmax_m4",
        _=>"q4_bw_q6_argmax_m8",
    };
    let groups_n = HEAD_GROUPS;
    #[cfg(not(feature="qwen4-logits-test"))]
    let groups_buf=self.scratch_logits();
    #[cfg(feature="qwen4-logits-test")]
    let groups_buf = {
        if vocab != 248_320 { return Err("unexpected Qwen4 audit vocabulary".into()); }
        self.arena.offset(23*self.stride)
    };
    let result=self.arena.offset(22*self.stride+2048);
    go!(o,kname,(groups_n as u32,1,1),128,0;output.w,x_q8,groups_buf,output.k as i32,vocab as i32);
    go!(o,"q4_bw_argmax_batch_pass2",(m as u32,1,1),256,0;groups_buf,groups_n,result);
    Ok(true)
 }
 #[cfg(feature="qwen4-logits-test")]
 pub fn audit_logits(&self)->Ptr { self.arena.offset(23*self.stride + AUDIT_OFFSET) }

 pub fn read_ids(&self,n:usize,vocab:usize)->Result<[u32;8]>{
    if !(1..=8).contains(&n) { return Err("invalid GPU argmax width".into()); }
    let mut fast_ids = [0u32; 8];
    let ids = if self.ops.hip.read_u32_fast(self.arena.offset(22*self.stride+2048), &mut fast_ids[..n])? {
        fast_ids
    } else if let Some(pinned) = &self.io_ids {
        self.ops.hip.copy_d2h_async(pinned.ptr(), self.arena.offset(22*self.stride+2048), 4*n)?;
        self.ops.hip.sync()?;
        pinned.get()
    } else {
        let mut raw=[0u8;32];
        self.ops.hip.sync()?;
        self.ops.hip.copy_d2h_sync(&mut raw[..4*n],self.arena.offset(22*self.stride+2048))?;
        std::array::from_fn(|i|u32::from_le_bytes(raw[4*i..4*i+4].try_into().unwrap()))
    };
    if ids[..n].iter().any(|&v|v as usize>=vocab){return Err("invalid GPU argmax".into())}
    Ok(ids)
 }

 pub fn dflash_embed_on(&self,stream:Ptr,embed:Ptr,embed_fmt:u32,tok:Ptr,out:Ptr,d:usize,m:usize)->Result<()>{
    let o=&self.ops;
    let func=o.funcs[if embed_fmt==13{"batch_embed_q5k"}else{"batch_embed"}];
    let mut a0=embed; let mut a1=out; let mut a2=tok; let mut a3=d;
    let mut args=[std::ptr::addr_of_mut!(a0).cast(),std::ptr::addr_of_mut!(a1).cast(),
        std::ptr::addr_of_mut!(a2).cast(),std::ptr::addr_of_mut!(a3).cast()];
    unsafe { o.hip.launch(func,(grid(d,256).0,1,m as u32),(256,1,1),0,stream,&mut args)?; }
    Ok(())
 }

 pub fn dflash_vocab_proj_on(&self,stream:Ptr,output:Matrix,x:Ptr,packed:Ptr,out:Ptr,d:usize,m:usize)->Result<()>{
    let o=&self.ops;
    {
        let func=o.funcs["qwen_pack_q8"];
        let mut a0=x; let mut a1=packed; let mut a2=d;
        let mut args=[std::ptr::addr_of_mut!(a0).cast(),std::ptr::addr_of_mut!(a1).cast(),std::ptr::addr_of_mut!(a2).cast()];
        unsafe { o.hip.launch(func,(grid(d,1024).0,m as u32,1),(256,1,1),0,stream,&mut args)?; }
    }
    if output.fmt==14 && m==2 && o.funcs.contains_key("q4_bw_q6_m2") {
        let func=o.funcs["q4_bw_q6_m2"];
        let mut a0=output.w; let mut a1=packed; let mut a2=packed.wrapping_byte_add((output.k/32)*40);
        let mut a3=out; let mut a4=out.wrapping_byte_add(output.n*4); let mut a5=output.k as i32; let mut a6=output.n as i32;
        let mut args=[std::ptr::addr_of_mut!(a0).cast(),std::ptr::addr_of_mut!(a1).cast(),std::ptr::addr_of_mut!(a2).cast(),
            std::ptr::addr_of_mut!(a3).cast(),std::ptr::addr_of_mut!(a4).cast(),std::ptr::addr_of_mut!(a5).cast(),std::ptr::addr_of_mut!(a6).cast()];
        unsafe { o.hip.launch(func,(grid(output.n,4).0,1,1),(128,1,1),0,stream,&mut args)?; }
    }else if output.fmt==14 && matches!(m,3|4|7) && o.funcs.contains_key(match m { 3=>"q4_bw_q6_m3", 4=>"q4_bw_q6_m4", _=>"q4_bw_q6_m7" }) {
        let func=o.funcs[match m { 3=>"q4_bw_q6_m3", 4=>"q4_bw_q6_m4", _=>"q4_bw_q6_m7" }];
        let mut a0=output.w; let mut a1=packed; let mut a2=out; let mut a3=output.k as i32; let mut a4=output.n as i32;
        let mut args=[std::ptr::addr_of_mut!(a0).cast(),std::ptr::addr_of_mut!(a1).cast(),
            std::ptr::addr_of_mut!(a2).cast(),std::ptr::addr_of_mut!(a3).cast(),std::ptr::addr_of_mut!(a4).cast()];
        unsafe { o.hip.launch(func,(grid(output.n,4).0,1,1),(128,1,1),0,stream,&mut args)?; }
    }else if output.fmt==14 {
        let func=o.funcs["dense_batch_8_14"];
        let mut a0=output.w; let mut a1=output.fmt; let mut a2=packed; let mut a3=out;
        let mut a4=output.k; let mut a5=output.n; let mut a6=0usize; let mut a7=0usize; let mut a8=m;
        let mut args=[std::ptr::addr_of_mut!(a0).cast(),std::ptr::addr_of_mut!(a1).cast(),std::ptr::addr_of_mut!(a2).cast(),
            std::ptr::addr_of_mut!(a3).cast(),std::ptr::addr_of_mut!(a4).cast(),std::ptr::addr_of_mut!(a5).cast(),
            std::ptr::addr_of_mut!(a6).cast(),std::ptr::addr_of_mut!(a7).cast(),std::ptr::addr_of_mut!(a8).cast()];
        unsafe { o.hip.launch(func,(grid(output.n,4).0,grid(m,8).0,1),(128,1,1),0,stream,&mut args)?; }
    }else if output.fmt==8 {
        let func=o.funcs["dense_batch_8_8"];
        let mut a0=output.w; let mut a1=output.fmt; let mut a2=packed; let mut a3=out;
        let mut a4=output.k; let mut a5=output.n; let mut a6=0usize; let mut a7=0usize; let mut a8=m;
        let mut args=[std::ptr::addr_of_mut!(a0).cast(),std::ptr::addr_of_mut!(a1).cast(),std::ptr::addr_of_mut!(a2).cast(),
            std::ptr::addr_of_mut!(a3).cast(),std::ptr::addr_of_mut!(a4).cast(),std::ptr::addr_of_mut!(a5).cast(),
            std::ptr::addr_of_mut!(a6).cast(),std::ptr::addr_of_mut!(a7).cast(),std::ptr::addr_of_mut!(a8).cast()];
        unsafe { o.hip.launch(func,(grid(output.n,4).0,grid(m,8).0,1),(128,1,1),0,stream,&mut args)?; }
    }else{
        let func=o.funcs["dense_proj"];
        let mut a0=output.w; let mut a1=output.fmt; let mut a2=packed; let mut a3=out;
        let mut a4=output.k; let mut a5=output.n; let mut a6=0usize; let mut a7=0usize;
        let mut args=[std::ptr::addr_of_mut!(a0).cast(),std::ptr::addr_of_mut!(a1).cast(),std::ptr::addr_of_mut!(a2).cast(),
            std::ptr::addr_of_mut!(a3).cast(),std::ptr::addr_of_mut!(a4).cast(),std::ptr::addr_of_mut!(a5).cast(),
            std::ptr::addr_of_mut!(a6).cast(),std::ptr::addr_of_mut!(a7).cast()];
        unsafe { o.hip.launch(func,(grid(output.n,16).0,m as u32,1),(128,1,1),0,stream,&mut args)?; }
    }
    Ok(())
 }

 // Populate only K, V and pooled index keys. Reuse pre-mixer target residuals,
 // never evaluate the trunk, attention scores or experts during catch-up.
 pub fn history_chunk(&self,a:&mtp::Draft,embed:Ptr,embed_fmt:u32,tokens:&[u32],residual:Ptr,pos:usize,pos_buf:&DeviceBuffer)->Result<()>{
    let h=self.ops.x.hidden;
    let row=h*4;
    let len=tokens.len();
    if len==0 {return Ok(())}
    let first=len.min(64);
    mtp::copy(self.ops.hip,a.hc_stage.ptr(),a.hc_carry.ptr(),row)?;
    if first>1 {
        mtp::copy(self.ops.hip,a.hc_stage.offset(row),residual,(first-1)*row)?;
    }
    self.history(a,embed,embed_fmt,&tokens[..first],a.hc_stage.ptr(),pos,pos_buf.offset(pos*4))?;
    let mut off=first;
    while off<len {
        let end=(off+64).min(len);
        let hc_ptr=residual.wrapping_byte_add((off-1)*row);
        self.history(a,embed,embed_fmt,&tokens[off..end],hc_ptr,pos+off,pos_buf.offset((pos+off)*4))?;
        off=end;
    }
    mtp::copy(self.ops.hip,a.hc_carry.ptr(),residual.wrapping_byte_add((len-1)*row),row)
 }

 pub fn history(&self,a:&mtp::Draft,embed:Ptr,embed_fmt:u32,tokens:&[u32],hc_ptr:Ptr,pos:usize,position:Ptr)->Result<()>{
    let o=&self.ops;
    let x=o.x;
    let m=tokens.len();
    if !(1..=64).contains(&m){return Err("invalid draft history width".into())}
    let z=m as u32;
    let [tok,e,en,hn,state,q,k,v,qn,gate,raw]=std::array::from_fn(|i|self.arena.offset((i+5)*self.stride));
    let Ops{low,normed,packed,mixed,gates,..}=*o;
    let proj=|w:Matrix,out:Ptr,n:usize|->Result<()>{
        if w.fmt==12 && o.funcs.contains_key("q4_b32_dense_any_q4k") {
            go!(o,"q4_b32_dense_any_q4k",(grid(w.n,4).0,n as u32,1),128,0;w.w,packed,out,w.k,w.n,n);
        }else if w.fmt==13 && o.funcs.contains_key("q4_b32_dense_any_q5k") {
            go!(o,"q4_b32_dense_any_q5k",(grid(w.n,4).0,n as u32,1),128,0;w.w,packed,out,w.k,w.n,n);
        }else if w.fmt==8 && o.funcs.contains_key("q4_b32_dense_any_q8") {
            go!(o,"q4_b32_dense_any_q8",(grid(w.n,4).0,n as u32,1),128,0;w.w,packed,out,w.k,w.n,n);
        }else if w.fmt==12 && n>=8{
            go!(o,"dense_batch_8_12",(grid(w.n,4).0,grid(n,8).0,1),128,0;w.w,w.fmt,packed,out,w.k,w.n,0,0,n);
        }else if w.fmt==13 && n>=8{
            go!(o,"dense_batch_8_13",(grid(w.n,4).0,grid(n,8).0,1),128,0;w.w,w.fmt,packed,out,w.k,w.n,0,0,n);
        }else if w.fmt==8 && n>=8{
            go!(o,"dense_batch_8_8",(grid(w.n,4).0,grid(n,8).0,1),128,0;w.w,w.fmt,packed,out,w.k,w.n,0,0,n);
        }else{
            go!(o,"dense_proj",(grid(w.n,16).0,n as u32,1),128,0;w.w,w.fmt,packed,out,w.k,w.n,0,0);
        }
        Ok(())
    };
    let d=x.d;
    let eps=x.eps.to_bits();
    o.hip.copy_h2d_sync(tok,&tokens.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>())?;
    go!(o,if embed_fmt==13{"batch_embed_q5k"}else{"batch_embed"},(8,1,z),256,0;embed,e,tok,d);
    go!(o,"hc_norm",(1,1,z),256,0;e,a.enorm,en,d,eps);
    go!(o,"hc_norm",(4,1,z),256,0;hc_ptr,a.hnorm,hn,d,eps);
    go!(o,"mtp_pair",(16,z*4,1),64,0;en,hn,packed);
    proj(a.eh,state,4*m)?;
    let att=&a.block.attn;
    go!(o,"hc_norm_pack",(4,1,z),512,d*4;state,att.norm,normed,packed,d,eps);
    proj(att.down,low,m)?;
    go!(o,"mtp_rank",(z,1,1),256,0;low,packed);
    proj(att.up,gates,m)?;
    go!(o,"hc_mix_pack",(8,1,z),256,0;normed,gates,mixed,packed,d,x.h);
    let Mixer::Attn{index,q:wq,k:wk,v:wv,qn:nq,kn:nk,kc,vc,..}=&a.block.mix else{unreachable!()};
    if let Some(w)=index{
        go!(o,"ple_bf16",(32,1,z),128,0;w.k,mixed,raw,d,128);
        go!(o,"qsa_store",(z,1,1),128,0;raw,w.raw.ptr(),pos);
        if index_grid(pos,m).0{
            go!(o,"qsa_norm",(1,z,1),128,0;q,w.raw.ptr(),w.pool.ptr(),w.qn,w.kn,pos,eps,x.theta.to_bits());
        }
    }
    proj(*wk,k,m)?;
    proj(*wv,v,m)?;
    // Only KV heads participate. The position kernel addresses K/V via
    // idx - n_head, so no query projection or normalization is needed.
    debug_assert_eq!(wq.n,2*x.heads*x.hd);
    go!(o,"qwen_gqa_qknorm_rope_kv",(x.kv as u32,z,1),256,0;q,k,v,*nq,*nk,position,qn,gate,kc.ptr(),vc.ptr(),0,x.kv,x.rope,x.theta.to_bits(),eps);
    Ok(())
 }
}


// Sum of ceil(n_e/B) across experts. Each final tile wastes at most B-1 rows.
fn tile_bound(slots:usize,experts:usize,b:usize)->usize{
    slots.min((slots+experts*(b-1))/b)
}

#[test]
fn grouped_scratch_bounds(){
    for b in [4usize,8] {
        for n in 1usize..=512 {
            let tail=(n-1)%b+1;
            let extent=n-tail+tail.next_power_of_two().max(2);
            assert!(extent>=n && extent<=2*n);
            assert!(n.div_ceil(b)<=tile_bound(n,1,b));
        }
        assert!(tile_bound(4096,256,b)<=4096);
    }
}

// Each full pair consumes two slots. Only an odd expert count can leave
// a singleton, so the number of groups never exceeds this bound.
fn pair_bound(slots: usize, experts: usize) -> usize {
    slots.min((slots + experts) / 2)
}

#[test]
fn grouped_prefill_launch_covers_every_singleton() {
    for counts in [[0,0,1,0], [1,1,1,1], [5,0,2,3], [127,1,0,0]] {
        let slots = counts.iter().sum();
        let groups: usize = counts.into_iter().map(|n: usize| n.div_ceil(2)).sum();
        assert!(groups <= pair_bound(slots, counts.len()));
    }
    assert_eq!(pair_bound(1024,256),640);
}

#[test]
fn b3_short_and_tail_guard() {
    let opt=B3Config::parse(Some("16"));
    for rows in [1,2,8,16,19,37,47,60,63] {
        assert_eq!(opt.for_rows(rows),B3Config::default());
    }
    for rows in [64,65,511,512] {assert_eq!(opt.for_rows(rows),opt);}
}

#[test]
fn b3_config_parsing() {
    assert_eq!(B3Config::parse(None), B3Config::default());
    assert_eq!(B3Config::parse(Some("0")), B3Config::default());
    assert_eq!(B3Config::parse(Some("1")), B3Config{hc_tile:8,ple_tile:8,router_tile:8,dense16:false});
    assert_eq!(B3Config::parse(Some("16")), B3Config{hc_tile:16,ple_tile:16,router_tile:16,dense16:true});
    assert_eq!(B3Config::parse(Some("hc16,ple8,router16,tile16")), B3Config{hc_tile:16,ple_tile:8,router_tile:16,dense16:true});
}
