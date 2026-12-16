//! Single-sequence Qwen4 with causal batched prefill and pooled QSA.
use crate::inkling::Sampler;
use super::{Ple, PleGpu, LoadedModule, Result, Shards, QwenHip, DeviceBuffer, TABLE};
use crate::gguf::Model;
use crate::qwen35::hip_ctx::PrefillEvents;
use serde_json::json;
use std::{collections::BTreeMap, ffi::{CString,c_void}, path::PathBuf, time::Instant};
use crate::forward_mem;
#[path="prefix.rs"]
mod prefix;
use prefix::{Prefix, Resume, Snapshot};
type Ptr = *mut c_void;

struct Trunk<'a> {
    model:&'a Model,
    regions:Vec<(u64,DeviceBuffer)>,
}

impl Trunk<'_> {
    fn get(&self, name:&str, shape:&[usize], types:&[u32])->Result<(Ptr,u32)> {
        let t=self.model.info(name)?;
        if t.dims!=shape || !types.contains(&t.format) {
            return Err(format!("unsupported {name}: {:?} type {}",t.dims,t.format).into());
        }
        for (start,buf) in &self.regions {
            if let Some(off)=t.offset.checked_sub(*start) {
                if off+(t.byte_len()? as u64)<=buf.len() as u64 {
                    return Ok((buf.offset(off as usize),t.format))
                }
            }
        }
        Err(format!("{name} outside the loaded trunk").into())
    }
}

#[derive(Clone,Copy)]
struct Matrix { w:Ptr, fmt:u32, k:usize, n:usize, experts:usize, stride:i32 }
impl Trunk<'_> {
    fn matrix(&self,name:&str,k:usize,n:usize,experts:usize)->Result<Matrix> {
        let shape=[k,n,experts];
        let (w,fmt)=if experts==1 {
            self.get(name,&shape[..2],&[8,12,14])?
        } else {
            self.get(name,&shape,&[12,18,21,23])?
        };
        let stride=i32::try_from(self.model.info(name)?.byte_len()?/experts)?;
        Ok(Matrix{w,fmt,k,n,experts,stride})
    }
    fn norm(&self,name:&str,n:usize)->Result<Ptr>{Ok(self.get(name,&[n],&[0])?.0)}
}

struct Hc {norm:Ptr,down:Matrix,up:Matrix}
struct Layer {
    attn:Hc,ffn:Hc,mix:Mixer,router:Ptr,shared_router:Ptr,
    gate:Matrix,up:Matrix,down:Matrix,sg:Matrix,su:Matrix,sd:Matrix,
}
const CONTEXT:usize=4096;
const POOL:usize=4;
const BUDGET:usize=2048;
const FIRST_SPARSE:usize=BUDGET+POOL;

fn index_grid(pos:usize, rows:usize)->(bool,bool){
    let end=pos+rows;
    (pos/POOL!=end/POOL, end>=FIRST_SPARSE)
}

#[cfg(test)]
mod qsa_tests {
    use super::*;

    #[test]
    fn pool_completion_and_selection_are_independent(){
        assert_eq!(index_grid(2046,1),(false,false));
        assert_eq!(index_grid(2047,1),(true,false));
        assert_eq!(index_grid(2048,1),(false,false));
        assert_eq!(index_grid(2050,1),(false,false));
        assert_eq!(index_grid(2051,1),(true,true));
        assert_eq!(index_grid(2052,1),(false,true));
        for width in [1,32,64,128] {
            for start in 0..=CONTEXT-width {
                let visible=start+1..=start+width;
                assert_eq!(index_grid(start,width),(
                    visible.clone().any(|n|n%4==0),
                    visible.clone().any(|n|n/4>512)));
            }
        }
    }

    #[test]
    #[ignore = "requires the two Qwen4 shards"]
    fn qsa_real_layout()->Result<()> {
        let paths=["Q4_FIRST","Q4_SECOND"].map(|k|PathBuf::from(std::env::var_os(k).unwrap()));
        let files=Shards::open(&paths)?;
        let m=&files.files[0];
        let x=Dims::read(m,CONTEXT)?;
        for i in 0..x.layers {
            let p=format!("blk.{i}.indexer.");
            assert_eq!(m.tensors.contains_key(&(p.clone()+"k_proj.weight")),i%4==3);
            if i%4!=3 {continue}
            for (name,fmt,shape) in [
                ("k_proj",30,vec![2048,128]),("q_proj",30,vec![2048,512]),
                ("k_norm",0,vec![128]),("q_norm",0,vec![128])]{
                let t=m.info(&format!("{p}{name}.weight"))?;
                assert_eq!(t.format,fmt);
                assert_eq!(t.dims,shape);
            }
        }
        Ok(())
    }
}

struct Indexer {
    q:Ptr,k:Ptr,qn:Ptr,kn:Ptr,raw:DeviceBuffer,pool:DeviceBuffer,
}
enum Mixer {
    Delta {qz:Matrix,ba:Matrix,conv:Ptr,bias:Ptr,a:Ptr,norm:Ptr,out:Matrix,history:DeviceBuffer,state:DeviceBuffer},
    Attn {index:Option<Indexer>,q:Matrix,k:Matrix,v:Matrix,qn:Ptr,kn:Ptr,out:Matrix,kc:DeviceBuffer,vc:DeviceBuffer},
}
struct PleLayer { key:Ptr,value:Ptr,nk:Ptr,nq:Ptr,nc:Ptr,conv:Ptr,history:DeviceBuffer,layer:usize }
struct Dims {
    d:usize,h:usize,r:usize,hidden:usize,ff:usize,ne:usize,top:usize,
    kh:usize,vh:usize,vd:usize,conv:usize,heads:usize,kv:usize,hd:usize,
    eps:f32,rope:usize,theta:f32,dil:usize,kern:usize,limit:usize,layers:usize
}

impl Dims {
    fn read(m:&Model,limit:usize)->Result<Self>{
        let num=|key:&str|->Result<usize>{
            let n=m.meta_u64(key).ok_or_else(||format!("missing {key}"))?;
            if n==0 || n>1_048_576 {return Err(format!("bad {key}").into())}
            Ok(n as usize)
        };
        let d=num("embedding_length")?;
        let h=num("hyper_connection.count")?;
        let kh=num("ssm.group_count")?;
        let vh=num("ssm.time_step_rank")?;
        let vd=num("ssm.state_size")?;
        let rope=num("rope.dimension_count")?;
        let ff=num("expert_feed_forward_length")?;
        let layers=num("block_count")?.checked_sub(num("nextn_predict_layers")?).ok_or("bad MTP count")?;
        let x=Self{d,h,r:num("hyper_connection.low_rank")?,hidden:d*h,ff,
            ne:num("expert_count")?,top:num("expert_used_count")?,kh,vh,vd,conv:(2*kh+vh)*vd,
            heads:num("attention.head_count")?,kv:num("attention.head_count_kv")?,hd:num("attention.key_length")?,
            eps:m.meta_f32("attention.layer_norm_rms_epsilon").ok_or("missing epsilon")?,
            rope,theta:m.meta_f32("rope.freq_base").ok_or("missing rope base")?.powf(-2./rope as f32),
            dil:num("ple.ngram_size")?,kern:num("ple.conv_kernel")?,limit,layers};
        let ratios:Vec<_>=(0..=layers).map(|i|if i%4==3 || i==layers{4}else{0}).collect();
        if (num("attention.indexer.top_k")?,num("attention.indexer.head_count")?,num("attention.indexer.key_length")?)!=(2048,4,128)
            || m.meta.get("qwen4exp.attention.compress_ratios")!=Some(&json!(ratios)){
            return Err("unsupported Qwen4 indexer layout".into())
        }
        // Bounds for the existing fixed-shape DeltaNet, GQA and top-8 kernels.
        if (d,h,x.r,kh,vh,vd,x.heads,x.kv,x.hd,ff)!=(2048,4,256,16,32,128,16,2,256,512)
            || (x.ne,x.top,rope,x.kern,x.dil,layers)!=(256,8,64,4,3,40)
            || num("ssm.conv_kernel")?!=4 || num("expert_shared_feed_forward_length")?!=ff
            || num("attention.value_length")?!=x.hd || m.vocab_size()!=248320 {
            return Err("unsupported qwen4exp dimensions".into())
        }
        Ok(x)
    }
}

fn zero(hip:&QwenHip,size:usize)->Result<DeviceBuffer>{
    let buf=hip.alloc(size)?;
    buf.zero_async(hip.stream)?;
    Ok(buf)
}

fn layer(t:&Trunk,hip:&QwenHip,x:&Dims,i:usize)->Result<Layer>{
    let p=|s:&str|format!("blk.{i}.{s}");
    let mat=|s:&str,k,n|t.matrix(&p(s),k,n,1);
    let norm=|s:&str,n|t.norm(&p(s),n);
    let hc=|tag:&str|->Result<Hc>{
        Ok(Hc{norm:norm(&format!("hc_{tag}_norm.weight"),x.hidden)?,
            down:mat(&format!("hc_{tag}_down_inject.weight"),x.hidden,x.r+x.h)?,
            up:mat(&format!("hc_{tag}_up.weight"),x.r,x.hidden)?})
    };
    let d=x.d;
    let mix=if t.model.tensors.contains_key(&p("attn_qkv_gate.weight")){
        let v=x.vd*x.vh;
        Mixer::Delta{qz:mat("attn_qkv_gate.weight",d,x.conv+v)?,ba:mat("ssm_beta_alpha.weight",d,2*x.vh)?,
            conv:t.get(&p("ssm_conv1d.weight"),&[4,x.conv],&[0])?.0,
            bias:norm("ssm_dt.bias",x.vh)?,a:norm("ssm_a",x.vh)?,norm:norm("ssm_norm.weight",x.vd)?,
            out:mat("ssm_out.weight",v,d)?,history:zero(hip,3*x.conv*4)?,state:zero(hip,v*x.vd*4)?}
    } else {
        let n=x.heads*x.hd;
        let kv=x.kv*x.hd;
        let index=if x.limit>=FIRST_SPARSE {
            Some(Indexer{
                q:t.get(&p("indexer.q_proj.weight"),&[d,512],&[30])?.0,
                k:t.get(&p("indexer.k_proj.weight"),&[d,128],&[30])?.0,
                qn:norm("indexer.q_norm.weight",128)?,kn:norm("indexer.k_norm.weight",128)?,
                raw:hip.alloc(x.limit*128*2)?,pool:hip.alloc(x.limit/4*128*2)?,
            })
        }else{None};
        Mixer::Attn{index,q:mat("attn_q.weight",d,2*n)?,k:mat("attn_k.weight",d,kv)?,v:mat("attn_v.weight",d,kv)?,
            qn:norm("attn_q_norm.weight",x.hd)?,kn:norm("attn_k_norm.weight",x.hd)?,
            out:mat("attn_output.weight",n,d)?,kc:hip.alloc(x.limit*kv*2)?,vc:hip.alloc(x.limit*kv*2)?}
    };
    let exp=|s:&str,k,n|t.matrix(&p(s),k,n,x.ne);
    let down=exp("ffn_down_exps.weight",x.ff,d)?;
    if down.fmt==18{return Err("IQ3_XXS routed Down unavailable".into())}
    Ok(Layer{mix,attn:hc("attn")?,ffn:hc("ffn")?,
        router:t.get(&p("ffn_gate_inp.weight"),&[d,x.ne],&[0])?.0,
        shared_router:norm("ffn_gate_inp_shexp.weight",d)?,
        gate:exp("ffn_gate_exps.weight",d,x.ff)?,up:exp("ffn_up_exps.weight",d,x.ff)?,down,
        sg:mat("ffn_gate_shexp.weight",d,x.ff)?,su:mat("ffn_up_shexp.weight",d,x.ff)?,
        sd:mat("ffn_down_shexp.weight",x.ff,d)?})
}

fn grid(n:usize,t:usize)->(u32,u32,u32){(n.div_ceil(t) as u32,1,1)}
// HIP copies the parameter's declared size from each aligned little-endian
// slot. Float parameters are passed as their u32 bit patterns.
macro_rules! go {
 ($o:expr,$name:expr,$grid:expr,$block:expr,$lds:expr; $($arg:expr),*)=>{{
    let mut slots=[$($arg as u64),*];
    let mut args=slots.each_mut().map(|s|std::ptr::addr_of_mut!(*s).cast::<c_void>());
    unsafe{$o.hip.launch($o.funcs[$name],$grid,($block as u32,1,1),$lds as u32,$o.hip.stream,&mut args)}?;
 }};
}
#[path="batch.rs"]
mod batch;
#[path="mtp.rs"]
mod mtp;

pub(crate) fn mtp_bytes(m:&Model)->Option<usize>{
    mtp::inventory(m).ok()?.iter().try_fold(640usize<<20,|n,s|n.checked_add(s.1))
}
struct Ops<'a>{
    hc_fused:bool,
    hip:&'a QwenHip, _module:LoadedModule,funcs:BTreeMap<&'static str,Ptr>,
    x:&'a Dims,packed:Ptr,normed:Ptr,low:Ptr,gates:Ptr,mixed:Ptr,
}
impl Ops<'_>{
 // Scratch is borrowed from the subsequent MoE stage, before routing.
 fn index(&self,w:&Indexer,pos:usize,m:usize,q:Ptr,k:Ptr,scores:Ptr,keep:Ptr)->Result<()>{
    let z=m as u32;
    let x=self.x;
    go!(self,"ple_bf16",(32,1,z),128,0;w.k,self.mixed,k,x.d,128);
    go!(self,"qsa_store",(z,1,1),128,0;k,w.raw.ptr(),pos);
    let (complete,sparse)=index_grid(pos,m);
    if sparse {
        go!(self,"ple_bf16",(128,1,z),128,0;w.q,self.mixed,q,x.d,512);
    }
    if sparse || complete {
        go!(self,"qsa_norm",(if sparse{5}else{1},z,1),128,0;
            q,w.raw.ptr(),w.pool.ptr(),w.qn,w.kn,pos,x.eps.to_bits(),x.theta.to_bits());
    }
    if sparse {
        go!(self,"qsa_score",((pos+m).div_ceil(16) as u32,z,1),128,0;q,w.pool.ptr(),scores,pos);
        go!(self,"qsa_select",(z,1,1),1024,0;scores,keep,pos);
    }
    Ok(())
 }
 fn mask(&self,buf:Ptr,keep:Ptr,pos:usize,m:usize)->Result<()>{
    if pos+m>=FIRST_SPARSE {
        go!(self,"qsa_mask",((pos+m).div_ceil(256) as u32,self.x.heads as u32,m as u32),256,0;
            buf,keep,pos,self.x.limit);
    }
    Ok(())
 }
 fn dense(&self,w:Matrix,input:Ptr,out:Ptr)->Result<()>{
    go!(self,"dense_proj",grid(w.n,16),128,0;w.w,w.fmt,input,out,w.k,w.n,0,0);
    Ok(())
 }
 fn pack(&self,input:Ptr,n:usize)->Result<()>{
    go!(self,"qwen_pack_q8",grid(n,1024),256,0;input,self.packed,n);
    Ok(())
 }
 fn norm(&self,input:Ptr,w:Ptr,out:Ptr)->Result<()>{
    let x=self.x;
    go!(self,"hc_norm",grid(x.h,1),256,0;input,w,out,x.d,x.eps.to_bits());
    Ok(())
 }
 fn hc(&self,state:Ptr,h:&Hc)->Result<()>{
    let x=self.x;
    // The output head requires separate rounding and has no injection rows.
    if self.hc_fused && h.down.n==x.r+x.h && h.down.fmt==8 && h.up.fmt==8
        && x.d%256==0 && x.d<=4096 && x.r%32==0 && x.r<=256 {
        go!(self,"hc_norm_pack",grid(x.h,1),x.d/4,x.d*4;state,h.norm,self.normed,self.packed,x.d,x.eps.to_bits());
        go!(self,"hc_down_act",grid(h.down.n,1),256,0;h.down.w,self.packed,self.low,x.hidden,x.r,x.h);
        self.pack(self.low,x.r)?;
        go!(self,"hc_up_wave",grid(x.hidden,4),128,0;h.up.w,self.packed,self.gates,x.r);
        go!(self,"hc_mix_pack",grid(x.d,256),256,0;self.normed,self.gates,self.mixed,self.packed,x.d,x.h);
        return Ok(())
    }
    self.norm(state,h.norm,self.normed)?;
    self.pack(self.normed,x.hidden)?;
    self.dense(h.down,self.packed,self.low)?;
    go!(self,"hc_low",grid(h.down.n,256),256,0;self.low,x.r,x.h);
    self.pack(self.low,x.r)?;
    self.dense(h.up,self.packed,self.gates)?;
    // A head has no per-stream injection rows.
    let mix=if h.down.n==x.r {"hc_head_mix"}else{"hc_mix"};
    go!(self,mix,grid(x.d,256),256,0;self.normed,self.gates,self.mixed,x.d,x.h);
    self.pack(self.mixed,x.d)
 }
 fn add(&self,state:Ptr,branch:Ptr)->Result<()>{
    let x=self.x;
    go!(self,"hc_add",(grid(x.d,256).0,x.h as u32,1),256,0;state,branch,self.low.wrapping_byte_add(x.r*4),x.d);
    Ok(())
 }
 fn experts(&self,w:Matrix,shared:Matrix,ids:Ptr,down:bool,out:Ptr)->Result<()>{
    let top=self.x.top;
    let gx=grid(w.n,4).0;
    if w.fmt==18 {
        go!(self,"iq3_mmvq",(gx,top as u32,1),128,0;w.w,self.packed,out,w.k,w.n,ids,w.experts);
    }else{
        go!(self,"routed_projection",(gx,1,top as u32),128,0;w.w,w.fmt,self.packed,out,w.k,w.n,ids,down,w.stride);
    }
    let input=if down {self.packed.wrapping_byte_add(top*w.k/32*40)}else{self.packed};
    self.dense(shared,input,out.wrapping_byte_add(top*w.n*4))
 }
}
pub(crate) fn run()->Result<()>{
    let boot=Instant::now();
    let mut args=std::env::args().skip(2);
    let runtime=PathBuf::from(args.next().ok_or("missing HIP runtime")?);
    let count=args.next().ok_or("missing count")?.parse::<usize>()?;
    let history=args.next().ok_or("missing IDs")?.split(',').map(str::parse::<u32>).collect::<std::result::Result<Vec<_>,_>>()?;
    let paths=args.map(PathBuf::from).collect::<Vec<_>>();
    let repeats=std::env::var("QWEN4_PLE_REPEAT").unwrap_or_else(|_|"1".into()).parse::<usize>()?;
    if !(1..=10).contains(&repeats) {return Err("expected QWEN4_PLE_REPEAT=1..10".into())}
    // Local regression harness: one worker, multiple consecutive requests.
    if let Some(path)=std::env::var_os("QWEN4_TEST_CASES"){
        let cases:Vec<(Vec<u32>,usize)>=serde_json::from_slice(&std::fs::read(path)?)?;
        return with_engine(runtime,&paths,CONTEXT,false,boot,|generate|{
            let startup=boot.elapsed().as_secs_f64()*1000.;
            let mut reports=Vec::new();
            for (prompt,n) in cases{
                let now=Instant::now();
                let mut first=None;
                let mut r=generate(prompt,n,&mut Sampler::new(0.,1.,None),&mut |id|{
                    if id.is_some() && first.is_none(){first=Some(now.elapsed().as_secs_f64()*1000.)}
                    Ok(true)
                })?.report;
                r["e2e_ms"]=json!(now.elapsed().as_secs_f64()*1000.);
                r["ttft_ms"]=json!(first);
                reports.push(r);
            }
            println!("{}",json!({"startup_ms":startup,"cases":reports}));
            Ok(())
        });
    }
    let max_pos=history.len().saturating_add(count).saturating_sub(1);
    with_engine(runtime, &paths, max_pos, false, boot, |generate| {
        let mut trials=Vec::new();
        for _ in 0..repeats {
            if std::env::var("QWEN4_EXTEND").as_deref()==Ok("1"){
                if history.len()<=23{return Err("extension requires >23 tokens".into())}
                generate(history[..history.len()-23].to_vec(),1,&mut Sampler::new(0.,1.,None),&mut |_| Ok(true))?;
            }
            trials.push(generate(history.clone(),count,&mut Sampler::new(0.,1.,None),&mut |_| Ok(true))?.report);
        }
        if repeats==1 { println!("{}",trials[0]); } else { println!("{}",json!({"trials":trials})); }
        Ok(())
    })
}

pub(crate) struct Completion {
    pub cache_n: usize,
    pub prompt: std::time::Duration,
    pub decode: std::time::Duration,
    pub finish: &'static str,
    report: serde_json::Value,
}

// None polls cancellation during prefill. Some(id) delivers a generated token.
pub(crate) type Generate<'a> = dyn FnMut(Vec<u32>, usize, &mut Sampler, &mut dyn FnMut(Option<usize>)->Result<bool>)->Result<Completion> + 'a;

// Keep mapped files, GPU allocations and their borrowed views on the worker stack.
pub(crate) fn with_engine(runtime: PathBuf, paths: &[PathBuf], max_pos: usize, server: bool,
    boot: Instant, serve: impl FnOnce(&mut Generate<'_>)->Result<()>) -> Result<()> {
    let headers=Instant::now();
    let files=Shards::open(paths)?;
    let m=&files.files[0];
    if m.architecture()!="qwen4exp"{return Err("expected qwen4exp".into())}
    if !(1..=CONTEXT).contains(&max_pos){return Err("Qwen4 context outside 1..4096".into())}
    let x=Dims::read(m,max_pos.max(2048))?;
    let vocab=m.vocab_size();
    let ends=m.end_tokens()?;
    let table=files.owner(TABLE)?;
    let t=table.info(TABLE)?;
    let ple=Ple::load(m,*t.dims.get(1).ok_or("bad PLE shape")?)?;
    if t.dims[0]*ple.sizes.len()!=x.d || m.meta.get("qwen4exp.ple.layers")!=Some(&json!([1])){
        return Err("unsupported PLE layout".into())
    }
    crate::startup::add("gguf_open_ms",headers.elapsed());
    let init=Instant::now();
    let hip=QwenHip::new(&runtime,true)?;
    let (caps,_lib)=crate::hip_core::probe_device(&runtime)?;
    crate::startup::add("hip_init_ms",init.elapsed());
    let weights_at=Instant::now();
    let spans=super::iq3::segments(m,x.layers)?;
    let total=spans.iter().map(|s|s.1).sum::<usize>();
    if caps.wave_size!=32 || !caps.has_dp4a{
        return Err("need RDNA3/4 Wave32 and dp4a".into())
    }
    let setting=std::env::var_os("QWEN4_MTP");
    let auto=setting.is_none() && server && crate::autoconfig::autoconfig_enabled()
        && crate::autoconfig::qwen4_mtp_default(&caps)
        && ["QWEN4_HC_FUSED","QWEN4_MOE_WAVE"].iter().all(|key|std::env::var(key).map_or(true,|v|v=="1"));
    let batch_override=std::env::var("QWEN4_PREFILL_BATCH");
    let requested=std::env::var("QWEN4_PREFILL_FAST");
    let fast=requested.as_deref().map_or_else(
        |_| server && crate::autoconfig::autoconfig_enabled() && crate::autoconfig::verified_xtx(&caps),
        |v|v=="1");
    // Extra prompt scratch and transposed V. No change to the verification journal.
    let wide=batch_override.as_deref()==Ok("128") || (batch_override.is_err() && fast);
    let total_budget=total+if wide {160<<20} else if fast {8<<20} else {0};
    let extra=||mtp::inventory(m).map(|spans|spans.iter().map(|s|s.1).sum::<usize>()+640*1024*1024);
    let reserve=if setting.as_deref()==Some(std::ffi::OsStr::new("1")){
        extra()?
    }else if auto{
        extra().ok().filter(|n|crate::autoconfig::budget("qwen4exp",caps.vram_free_bytes,
            total_budget+n,max_pos,true,false).is_ok()).unwrap_or(0)
    }else{0};
    let use_mtp=reserve!=0;
    crate::autoconfig::budget("qwen4exp",caps.vram_free_bytes,total_budget+reserve,max_pos,true,false)?;
    let mut regions=Vec::new();
    for (off,len) in spans { regions.push((off,hip.upload_file_region(m.path(),off,len)?)); }
    let mut trunk=Trunk{model:m,regions};
    let layers=(0..x.layers).map(|i|layer(&trunk,&hip,&x,i)).collect::<Result<Vec<_>>>()?;
    let d=x.d;
    let h=x.hidden;
    let embed=trunk.get("token_embd.weight",&[d,vocab],&[20])?.0;
    let output=trunk.matrix("output.weight",d,vocab,1)?;
    let head=Hc{norm:trunk.norm("output_hc_norm.weight",h)?,down:trunk.matrix("output_hc_down.weight",h,x.r,1)?,up:trunk.matrix("output_hc_up.weight",x.r,h,1)?};
    let pl=PleLayer{layer:1,key:trunk.get("blk.1.ple_key.weight",&[d,h],&[30])?.0,
        value:trunk.get("blk.1.ple_value.weight",&[d,d],&[30])?.0,
        nk:trunk.norm("blk.1.ple_norm_key.weight",h)?,nq:trunk.norm("blk.1.ple_norm_query.weight",h)?,
        nc:trunk.norm("blk.1.ple_norm_conv.weight",h)?,
        conv:trunk.get("blk.1.ple_conv1d.weight",&[x.kern,h],&[1])?.0,
        history:zero(&hip,x.dil*(x.kern-1)*h*4)?};
    let image=crate::hip_core::hip_images!("qwen4-forward");
    let module=LoadedModule::from_image(&hip.api,image)?;
    let mut funcs=BTreeMap::new();
    for name in "q4_router_rows q4_router_select q4_product_pack q4_merge_add hc_norm_pack hc_down_act hc_up_wave hc_mix_pack dense_proj qwen_pack_q8 hc_norm hc_low hc_mix hc_head_mix hc_add iq3_mmvq routed_projection hc_embed ple_bf16 ple_gate ple_conv delta_controls qwen_gdn_conv_silu_l2 qwen_gdn_state_step qwen_gdn_norm_gate_pack qwen_gqa_qknorm_rope_kv qwen_gqa_half_v qsa_store qsa_norm qsa_score qsa_select qsa_mask qwen_gqa_scores qwen_gqa_probs qwen4_gqa_values qwen_moe_router_scores qwen_moe_top8_select moe_product moe_merge".split_whitespace(){
        funcs.insert(name,module.func(&CString::new(name)?)?);
    }
    let stride=4*((x.top+1)*d).max(x.conv+x.vd*x.vh).max(h);
    let _sample_module=if server {
        if stride < 8192 || vocab > 128*256*8 {return Err("unsupported GPU sampler dimensions".into())}
        let sm=LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("decode-gpu-sample"))?;
        for name in ["qwen_full_pass1","qwen_full_pass2","qwen_sample_groups","d2_gpu_sample_pass1","d2_gpu_sample_pass2"] {
            funcs.insert(name,sm.func(&CString::new(name)?)?);
        }
        Some(sm)
    } else {None};
    let arena=hip.alloc(18*stride)?;
    let [state,packed,normed,low,gates,mixed,qz,k,v,qn,kn,gate,branch,scores,ids,weights,up,down]=std::array::from_fn(|i|arena.offset(i*stride));
    let hc_fused=std::env::var("QWEN4_HC_FUSED").map_or(server||use_mtp,|v|v=="1");
    let moe_wave=std::env::var("QWEN4_MOE_WAVE").map_or(server||use_mtp,|v|v=="1");
    let o=Ops{hc_fused,hip:&hip,x:&x,_module:module,funcs,packed,normed,low,gates,mixed};
    let pos_buf=hip.alloc(x.limit*4)?;
    hip.copy_h2d_sync(pos_buf.ptr(),&(0..x.limit as u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>())?;
    let logits=hip.alloc(vocab*4)?;
    // Qwen4's projection has no fused Choice output. Reuse the dead
    // projection workspace after the head (one stride per temporary).
    let sample_gpu = |params:crate::hip::GpuSampleParams| -> Result<i32> {
        let [ctrl,groups,mass,top,maximum,out] = [packed,normed,low,gates,mixed,qz];
        let bytes: [u8;24] = unsafe { std::mem::transmute(params) };
        hip.copy_h2d_sync(ctrl,&bytes)?;
        if params.top_p==1. {
            go!(o,"qwen_full_pass1",(128,1,1),256,0; logits.ptr(),vocab,ctrl,mass,top);
            go!(o,"qwen_full_pass2",(1,1,1),256,0; logits.ptr(),vocab,ctrl,mass,top,out);
        } else {
        go!(o,"qwen_sample_groups",(128,1,1),256,0; logits.ptr(),vocab,groups);
        go!(o,"d2_gpu_sample_pass1",(128,1,1),256,0;
            groups,128,logits.ptr(),vocab,ctrl,mass,top,maximum);
        go!(o,"d2_gpu_sample_pass2",(1,1,1),256,0; mass,top,maximum,ctrl,out);
        }
        hip.sync()?;
        let mut result=[0;4];
        hip.copy_d2h_sync(&mut result,out)?;
        Ok(i32::from_le_bytes(result))
    };

    if server && std::env::var("QWEN_SAMPLE_CHECK").as_deref()==Ok("1") {
        Sampler::check_full(vocab,|bytes,params|{
            hip.copy_h2d_sync(logits.ptr(),bytes)?;
            sample_gpu(params)
        })?;
        // Repeat on real device buffers with a fixed draw, including
        // a nucleus fitting globally but overflowing a single block.
        for (case,p) in [("small",0.9),("flat",0.9),("edge",8./vocab as f64),
                         ("cluster",0.95),("below",7.5/vocab as f64)] {
            let mut scores=vec![0f32;vocab];
            if case=="small" || case=="cluster" {
                scores.fill(-100.);
                scores[..if case=="small" {3} else {12}].fill(0.);
            }
            let bytes:Vec<_>=scores.iter().flat_map(|v|v.to_le_bytes()).collect();
            hip.copy_h2d_sync(logits.ptr(),&bytes)?;
            let mut cpu=Sampler::new(0.7,p,Some(42));
            let mut gpu=Sampler::new(0.7,p,Some(42));
            for _ in 0..4 {
                let params=gpu.gpu_sample_params();
                let id=sample_gpu(params)?;
                let expected=cpu.select(&scores);
                let actual=if id == -2 {
                    gpu.select_with_draw(&scores,params.u)
                } else { id as usize };
                if expected!=actual || (id == -2)!=matches!(case,"flat"|"edge"|"cluster") {
                    return Err(format!("sample check {case} expected={expected} actual={actual} raw={id}").into());
                }
                eprintln!("QWEN_SAMPLE_CHECK {case} {expected} {actual} {id}");
            }
        }
    }

    let mut host=vec![0u8;vocab*4];
    let mut rows=Vec::new();
    let mut bytes=Vec::new();
    let width=match batch_override.as_deref(){
        Ok("32")=>32, Ok("64")=>64, Ok("128")=>128,
        Err(_) if fast && hc_fused && moe_wave=>128,
        Err(_) if server && crate::autoconfig::autoconfig_enabled()
            && hc_fused && moe_wave && caps.name.eq_ignore_ascii_case("AMD Radeon RX 7900 XTX")
            && layers.iter().all(|l| [&l.attn,&l.ffn].iter().all(|a|a.down.fmt==8 && a.up.fmt==8))=>64,
        Ok("0"|"1")|Err(_)=>1,
        _=>return Err("expected QWEN4_PREFILL_BATCH=0|1|32|64|128".into())
    };
    let batch=if width>1 && max_pos>2{
        if !layers.iter().all(|l| [&l.attn,&l.ffn].iter().all(|a|a.down.fmt==8 && a.up.fmt==8)){
            return Err("batch HC requires Q8_0".into())
        }
        Some(batch::Batch::new(&hip,&x,width,stride,fast)?)
    }else{None};
    let gpu=PleGpu::new(&hip,t,ple.sizes.len()*if use_mtp{width.max(4)}else{width})?;
    // Keep the single launch for short histories. Reuse one FP32 score
    // buffer across all attention layers and positions on this stream.
    const SPLIT_AFTER: usize = 64;
    let parallel=max_pos>=FIRST_SPARSE || std::env::var("QWEN4_GQA_PARALLEL").map_or(server||use_mtp,|v|v=="1");
    let attention=if parallel && max_pos>SPLIT_AFTER {
        Some(hip.alloc(x.heads*x.limit*4)?)
    }else{None};
    let coarse=!server && std::env::var("QWEN4_PROFILE").as_deref()==Ok("coarse");
    let profile=coarse || !server && std::env::var("QWEN4_PROFILE").as_deref()==Ok("1");
    let mut events=if profile{Some(PrefillEvents::new(&hip.api,hip.stream,14*x.layers+8)?)}else{None};
    let mode=std::env::var("QWEN4_PLE_MODE").unwrap_or_else(|_|"mmap".into());
    if !matches!(mode.as_str(),"mmap"|"ram") {return Err("expected QWEN4_PLE_MODE=mmap|ram".into())}
    let bench=!server && std::env::var("QWEN4_PLE_BENCH").as_deref()==Ok("1");
    let disk=bench.then(||forward_mem::volume(table.path())).transpose()?;
    let sample=||disk.as_ref().map(forward_mem::sample).transpose();
    hip.sync()?;
    let before=sample()?;
    let load=Instant::now();
    let mapped=table.rows(TABLE,0,t.dims[1])?;
    let mut ram=Vec::new();
    let data=if mode=="ram" {
        use std::io::{Seek,SeekFrom,Read};
        let mut file=std::fs::File::open(table.path())?;
        file.seek(SeekFrom::Start(t.offset))?;
        ram.try_reserve_exact(mapped.len())?;
        while ram.len()<mapped.len() {
            let at=ram.len();
            ram.resize((at+(8<<20)).min(mapped.len()),0);
            file.read_exact(&mut ram[at..])?;
        }
        ram.as_slice()
    }else{mapped};
    let preload_ms=load.elapsed().as_secs_f64()*1000.;
    let ready=sample()?;
    let mut prefix = Prefix::default();
    let snapshot = if (server && std::env::var("QWEN4_PREFIX_CACHE").as_deref() != Ok("0")) || (!server && std::env::var("QWEN4_EXTEND").as_deref()==Ok("1")) {
        let mut buffers = vec![&pl.history];
        for layer in &layers {
            if let Mixer::Delta { history, state, .. } = &layer.mix {
                buffers.extend([history, state]);
            }
        }
        Some(Snapshot::new(&hip, buffers)?)
    } else { None };
    crate::startup::add("weight_transfer_ms",weights_at.elapsed());
    let mtp_start=Instant::now();
    let draft=if use_mtp{Some(crate::startup::draft(||mtp::Draft::load(&mut trunk,&hip,&x))?)}else{None};
    let mut valid=0usize;
    let verify=if let Some(a)=&draft{
        for l in &layers{
            if [&l.attn,&l.ffn].iter().any(|h|h.down.fmt!=8 || h.up.fmt!=8){
                return Err("NextN verification requires Q8 HC".into())
            }
        }
        let b=batch::Batch::verifier(&hip,&x,a.width,stride,&layers,&pl)?;
        if !server && std::env::var_os("QWEN4_LOGITS").is_some(){
            let mut tie=vec![0u8;vocab*4];
            for id in [vocab-1,1,254,65536]{tie[id*4..id*4+4].copy_from_slice(&1f32.to_le_bytes());}
            hip.copy_h2d_sync(logits.ptr(),&tie)?;
            b.reduce(logits.ptr(),vocab,0)?;
            if b.read_ids(1,vocab)?[0]!=1{return Err("argmax tie mismatch".into())}
        }
        Some(b)
    }else{None};
    let load_ms=if use_mtp{hip.sync()?;mtp_start.elapsed().as_secs_f64()*1000.}else{0.};
    crate::startup::set("mtp_load_ms",load_ms);
    crate::startup::set("mtp",use_mtp);
    let mut calls=0usize;
    serve(&mut |mut history:Vec<u32>,count:usize,sampler:&mut Sampler,emit:&mut dyn FnMut(Option<usize>)->Result<bool>| {
    let n=history.len();
    if n==0 || count==0 || count>max_pos || n+count-1>max_pos || history.iter().any(|&i|i as usize>=vocab){
        return Err("invalid IDs or length beyond all-visible QSA range".into())
    }
    let trial=calls;
    calls+=1;
    let request_start = Instant::now();
    let cache_n = match prefix.begin(&history) {
        Resume::Reset => 0,
        Resume::Live(n) => n,
        Resume::Restore(n) => {
            snapshot.as_ref().ok_or("missing Qwen4 checkpoint")?.transfer(&hip,true)?;
            n
        }
    };
    if trial!=0 && cache_n==0 {
        pl.history.zero_async(hip.stream)?;
        for l in &layers {
            if let Mixer::Delta{history,state,..}=&l.mix {
                history.zero_async(hip.stream)?;
                state.zero_async(hip.stream)?;
            }
            // Causal attention overwrites KV at the current position before reading it.
        }
    }
    valid=valid.min(cache_n);
    let enabled=use_mtp && sampler.greedy() && hc_fused && moe_wave;
    let recover=std::env::var("QWEN4_MTP_FALLBACK").as_deref()!=Ok("0");
    let oracle=std::env::var("QWEN4_MTP_ORACLE").ok().filter(|_|!server && enabled)
        .map(|s|s.split(',').map(str::parse::<u32>).collect::<std::result::Result<Vec<_>,_>>()).transpose()?;
    if oracle.as_ref().is_some_and(|ids|ids.iter().any(|&id|id as usize>=vocab)){return Err("bad oracle IDs".into())}
    let mut draft_trace=std::env::var_os("QWEN4_MTP_TRACE").filter(|_|!server && enabled).map(std::fs::File::create).transpose()?;
    let (mut rounds,mut accepts,mut proposals,mut restores)=(0usize,0usize,0usize,0usize);
    let (mut draft_ms,mut verify_ms,mut catchup_ms,mut base_ms)=(0.,0.,0.,0.);
    let mut recovered=false;
    let skipped=recover && enabled && mtp::skip(n-valid,count);
    let mut catchup_rows=0;
    let mut initial_ms=0.;
    let scalar_history=!server && std::env::var("QWEN4_MTP_SCALAR_HISTORY").as_deref()==Ok("1");
    let mut sums=[BTreeMap::<&str,f64>::new(),BTreeMap::new()];

    hip.sync()?;
    // Raw FP32 checkpoint rows for verification without layer callbacks.
    let mut output_rows=std::env::var_os("QWEN4_LOGITS").filter(|_|!server).map(|path|{
        if std::env::var_os("QWEN4_TEST_CASES").is_some(){
            std::fs::File::create(PathBuf::from(path).join(format!("{trial}.bin")))
        }else{std::fs::File::create(path)}
    }).transpose()?;
    let trace_history=std::env::var_os("QWEN4_HISTORY").is_some() && n<=64;
    let mut trace=std::env::var_os("QWEN4_TRACE").filter(|_|!server).map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
    let trial_before=sample()?;
    let mut gather_us=if bench{Vec::with_capacity(n+count)}else{Vec::new()};
    let startup_ms=boot.elapsed().as_secs_f64()*1000.;
    let start=if server {request_start} else {Instant::now()};
    let mut prompt_ms=0.;
    let mut finish="length";
    let mut gather_ms=[0.;2];
    let mut cursor=cache_n;
    if let Some(b)=batch.as_ref().filter(|_|trace.is_none()) {
        while cursor+2<n {
            let end=(cursor+b.width).min(n-1);
            bytes.clear();
            let gather=Instant::now();
            for pos in cursor..end {
                ple.indices(&history[..pos],history[pos],&mut rows);
                for &row in &rows {
                    let off=row*t.row_bytes;
                    bytes.extend_from_slice(&data[off..off+t.row_bytes]);
                }
            }
            gather_ms[0]+=gather.elapsed().as_secs_f64()*1000.;
            if let Some(ev)=&mut events{ev.restart()?;}
            let features=gpu.upload(&bytes)?;
            b.run(&layers,&pl,embed,&history[cursor..end],features,cursor,pos_buf.offset(cursor*4),&mut events)?;
            if let Some(a)=&draft{
                mtp::copy(&hip,a.hc.offset((cursor+1)*h*4),b.residual(),(end-cursor)*h*4)?;
            }
            if let Some(ev)=&events{
                for (label,ms) in ev.totals()?{*sums[0].entry(label).or_default()+=f64::from(ms);}
            }
            cursor=end;
            if server && !emit(None)? {
                hip.sync()?;
                return Ok(Completion{cache_n,prompt:start.elapsed(),decode:std::time::Duration::ZERO,
                    finish:"cancelled",report:serde_json::Value::Null});
            }
        }
    }
    let mut next=cursor;
    let mut baseline_steps=0;
    'decode: for pos in cursor..n+count-1{
        if pos<next{continue}
        let mut single=None;
        if let Some(a)=draft.as_ref().filter(|_|enabled && !skipped && !recovered && (!recover || baseline_steps>=3) && pos>=n && n+count-1-pos>=2){
            let b=verify.as_ref().unwrap();
            let begin=Instant::now();
            let missing=pos-valid;
            catchup_rows+=missing;
            while valid<pos{
                if server && !emit(None)?{finish="cancelled";hip.sync()?;break 'decode}
                if scalar_history || (valid<2 && draft_trace.is_some()){
                    a.step(b,false,&o,&arena,stride,embed,output,&pos_buf,attention.as_ref(),valid,history[valid],
                        a.hc.offset(valid*h*4),logits.ptr(),&mut host,false,if valid<2{draft_trace.as_mut()}else{None})?;
                    valid+=1;
                }else{
                    let end=(valid+64).min(pos);
                    b.history(a,embed,&history[valid..end],valid,pos_buf.offset(valid*4))?;
                    valid=end;
                }
            }
            if missing>0{
                hip.sync()?;
                catchup_ms+=begin.elapsed().as_secs_f64()*1000.;
                if rounds==0{initial_ms=catchup_ms;}
            }
            let start_round=Instant::now();
            let m=a.width.min(n+count-1-pos);
            let mut inputs=vec![history[pos]];
            for j in 0..m-1{
                let hidden=if j==0{a.hc.offset(pos*h*4)}else{state};
                let predicted=a.step(b,output_rows.is_some(),&o,&arena,stride,embed,output,&pos_buf,attention.as_ref(),pos+j,inputs[j],
                    hidden,logits.ptr(),&mut host,true,if j==0 && pos<2{draft_trace.as_mut()}else{None})?;
                inputs.push(oracle.as_ref().and_then(|v|v.get(pos+j+1-n)).copied().unwrap_or(predicted));
            }
            // Chained rows used draft residuals. Only the first row used target HC.
            valid=pos+1;
            draft_ms+=start_round.elapsed().as_secs_f64()*1000.;
            let verifying=Instant::now();
            let mut staged=history.clone();
            staged.extend_from_slice(&inputs[1..]);
            bytes.clear();
            for j in pos..pos+m{
                ple.indices(&staged[..j],staged[j],&mut rows);
                for &row in &rows{
                    let off=row*t.row_bytes;
                    bytes.extend_from_slice(&data[off..off+t.row_bytes]);
                }
            }
            let features=gpu.upload(&bytes)?;
            b.run(&layers,&pl,embed,&inputs,features,pos,pos_buf.offset(pos*4),&mut None)?;
            let mut saved=Vec::new();
            for j in 0..m{
                o.hc(b.residual().wrapping_byte_add(j*h*4),&head)?;
                o.dense(output,packed,logits.ptr())?;
                b.reduce(logits.ptr(),vocab,j)?;
                if output_rows.is_some(){
                    hip.sync()?;
                    hip.copy_d2h_sync(&mut host,logits.ptr())?;
                    saved.push(host.clone());
                }
            }
            let ids=b.read_ids(m,vocab)?;
            let predicted=&ids[..m];
            for (j,row) in saved.iter().enumerate(){
                if mtp::argmax(row)?!=predicted[j]{return Err("verification argmax mismatch".into())}
            }
            let mut keep=mtp::accepted(&inputs,predicted)+1;
            if let Some(end)=predicted[..keep].iter().position(|&v|v as u64==ple.eos||ends.contains(&(v as usize))){keep=end+1;}
            if keep<m{
                // Append-only KV and pooled keys above the cursor are never read before overwrite.
                b.restore(&layers,&pl,pos,m,keep)?;
                restores+=1;
            }
            mtp::copy(&hip,a.hc.offset((pos+1)*h*4),b.residual(),keep*h*4)?;
            verify_ms+=verifying.elapsed().as_secs_f64()*1000.;
            rounds+=1; proposals+=m-1; accepts+=keep-1;
            if recover && mtp::fallback(a.width,rounds,accepts,draft_ms+verify_ms+(catchup_ms-initial_ms),base_ms/3.){recovered=true;}
            for (j,&token) in predicted[..keep].iter().enumerate(){
                if let Some(file)=&mut output_rows{use std::io::Write;file.write_all(&saved[j])?;}
                history.push(token);
                if !emit(Some(token as usize))?{finish="cancelled";break 'decode}
                if token as u64==ple.eos || ends.contains(&(token as usize)){finish="eog";break 'decode}
            }
            next=pos+keep;
            continue;
        }
        if enabled && pos>=n && baseline_steps<3{single=Some(Instant::now());}

        if pos+1==n {
            if let Some(saved) = &snapshot { saved.transfer(&hip,false)?; }
        }
        let part=usize::from(pos>=n);
        let id=history[pos];

        let sample_row=!coarse || pos>=n-1 || (pos<n-1 && (pos-cursor)%64==0);
        let mut events=events.as_mut().filter(|_|sample_row);
        macro_rules! mark{($name:expr)=>{if let Some(ev)=&mut events{
            if !coarse || matches!($name,"indexer"|"hc_attn"|"hc_ffn"|"delta_out"|"gqa_out"|"merge"|"ple"){ev.mark($name)?;}
        }}}
        macro_rules! dump {
            ($tag:expr,$ptr:expr,$len:expr)=>{{
                if let Some(f)=trace.as_mut().filter(|_|pos+1==n || trace_history){
                    use std::io::Write;
                    let name=$tag;
                    let mut buf=vec![0u8;4*($len)];
                    hip.sync()?;
                    hip.copy_d2h_sync(&mut buf,$ptr)?;
                    for v in [pos,name.len(),buf.len()/4]{f.write_all(&(v as u32).to_le_bytes())?;}
                    f.write_all(name.as_bytes())?;
                    f.write_all(&buf)?;
                }
            }}
        }
        let now=Instant::now();
        bytes.clear();
        ple.indices(&history[..pos],id,&mut rows);
        for &row in &rows {
            let off=row*t.row_bytes;
            bytes.extend_from_slice(&data[off..off+t.row_bytes]);
        }
        let gathered=now.elapsed().as_secs_f64()*1000.;
        gather_ms[part]+=gathered;
        if bench {gather_us.push(gathered*1000.);}
        if let Some(ev)=&mut events{ev.restart()?;}
        let features=gpu.upload(&bytes)?;
        dump!("ple_embd",features,d);
        go!(o,"hc_embed",(grid(d,256).0,x.h as u32,1),256,0;embed,state,id,d);
        mark!("input");
            dump!("hc_init",state,h);

        for (idx,l) in layers.iter().enumerate(){
            if idx==pl.layer{
                go!(o,"ple_bf16",grid(h,4),128,0;pl.key,features,k,d,h);
                go!(o,"ple_bf16",grid(d,4),128,0;pl.value,features,v,d,d);
                o.norm(k,pl.nk,kn)?;
                o.norm(state,pl.nq,qn)?;
                go!(o,"ple_gate",grid(x.h,1),256,0;qn,kn,v,gate,d);
                o.norm(gate,pl.nc,normed)?;
                go!(o,"ple_conv",grid(h,256),256,0;state,normed,gate,pl.conv,pl.history.ptr(),h,x.kern,x.dil,pos);
                mark!("ple");
            dump!(format!("ple_gated_value-{idx}"),gate,h);
            dump!(format!("ple_out-{idx}"),state,h);
            }
            o.hc(state,&l.attn)?;
            mark!("hc_attn");
            dump!(format!("inject-{idx}"),low.wrapping_byte_add(x.r*4),x.h);
            dump!(format!("hc_mixed-{idx}"),mixed,d);
            dump!(format!("hc_gate-{idx}"),gates,h);
            dump!(format!("hc_norm-{idx}"),normed,h);
            match &l.mix{
                Mixer::Delta{qz:w,ba,conv,bias,a,norm,out,history,state:memory}=>{
                    o.dense(*w,packed,qz)?;
                    o.dense(*ba,packed,k)?;
                    go!(o,"delta_controls",grid(1,1),x.vh,0;k,*a,*bias,x.vh);
                    mark!("delta_in");
            dump!(format!("linear_attn_qkv_mixed-{idx}"),qz,x.conv);
                    go!(o,"qwen_gdn_conv_silu_l2",grid(x.conv,128),128,0;qz,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,1,x.eps.to_bits());
                    go!(o,"qwen_gdn_state_step",(x.vh as u32,8,1),128,0;v,k.wrapping_byte_add(x.vh*4),k,memory.ptr(),qn,x.conv,x.kh,x.vh,1);
                    go!(o,"qwen_gdn_norm_gate_pack",grid(x.vh,1),128,0;qn,qz.wrapping_byte_add(x.conv*4),*norm,packed,x.vh,x.eps.to_bits());
                    mark!("delta_state");
            dump!(format!("raw-{idx}"),qn,x.vh*x.vd);
                    o.dense(*out,packed,branch)?;
                    mark!("delta_out");
            dump!(format!("linear_attn_out-{idx}"),branch,d);
                }
                Mixer::Attn{index,q,k:wk,v:wv,qn:nq,kn:nk,out,kc,vc}=>{
                    if let Some(w)=index {
                        o.index(w,pos,1,up,down,scores,ids)?;
                        mark!("indexer");
                    }
                    o.dense(*q,packed,qz)?;
                    o.dense(*wk,packed,k)?;
                    o.dense(*wv,packed,v)?;
                    let pos_ptr=pos_buf.offset(pos*4);
                    go!(o,"qwen_gqa_qknorm_rope_kv",grid(x.heads+x.kv,1),256,0;qz,k,v,*nq,*nk,pos_ptr,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits());
                    mark!("gqa_qkv");
            dump!(format!("Qcur-{idx}"),qn,x.hd*x.heads);
                    let scale=(x.hd as f32).sqrt().recip().to_bits();
                    if let Some(buf)=attention.as_ref().filter(|_|pos>=SPLIT_AFTER){
                        let parts=(pos+1).min(128) as u32;
                        let heads=x.heads as u32;
                        go!(o,"qwen_gqa_scores",(parts,heads,1),x.hd/2,0;
                            qn,kc.ptr(),pos_ptr,buf.ptr(),x.kv,x.hd,x.limit,scale);
                        o.mask(buf.ptr(),ids,pos,1)?;
                        go!(o,"qwen_gqa_probs",(heads,1,1),x.hd,0;
                            buf.ptr(),pos_ptr,x.limit);
                        go!(o,"qwen4_gqa_values",((x.hd/32) as u32,heads,1),256,0;
                            buf.ptr(),gate,vc.ptr(),pos_ptr,packed,x.kv,x.hd,x.limit);
                    }else{
                        go!(o,"qwen_gqa_half_v",grid(x.heads,1),x.hd,(x.limit+x.hd+2)*4;
                            qn,gate,kc.ptr(),vc.ptr(),pos_ptr,packed,x.heads,x.kv,scale);
                    }
                    mark!("attention");
                    o.dense(*out,packed,branch)?;
                    mark!("gqa_out");
            dump!(format!("attn_out-{idx}"),branch,d);
                }
            }
            o.add(state,branch)?;
            o.hc(state,&l.ffn)?;
            mark!("hc_ffn");
            dump!(format!("moe_input-{idx}"),mixed,d);
            dump!(format!("hc_combine-{idx}"),state,h);
            if moe_wave {
                go!(o,"q4_router_rows",grid(x.ne+1,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne);
                go!(o,"q4_router_select",grid(1,1),32,0;scores,ids,weights,x.ne,x.top);
            }else{
                go!(o,"qwen_moe_router_scores",grid(x.ne+1,4),128,0;l.router,l.shared_router,mixed,scores,d,x.ne);
                go!(o,"qwen_moe_top8_select",grid(1,1),256,0;scores,ids,weights,1f32.to_bits());
            }
            mark!("router");
            dump!(format!("weights-{idx}"),weights,x.top+1);
            dump!(format!("ids-{idx}"),ids,x.top);
            dump!(format!("ffn_moe_logits-{idx}"),scores,x.ne);
            o.experts(l.gate,l.sg,ids,false,gate)?;
            o.experts(l.up,l.su,ids,false,up)?;
            mark!("gate_up");
            dump!(format!("ffn_moe_up-{idx}"),up,x.top*x.ff);
            dump!(format!("ffn_moe_gate-{idx}"),gate,x.top*x.ff);
            let len=(x.top+1)*x.ff;
            if moe_wave {
                go!(o,"q4_product_pack",grid(len,256),256,0;gate,up,packed);
            }else{
                go!(o,"moe_product",grid(len,256),256,0;gate,up,len);
                o.pack(gate,len)?;
            }
            mark!("activation");
            o.experts(l.down,l.sd,ids,true,down)?;
            mark!("down");
            dump!(format!("projected-{idx}"),down,(x.top+1)*d);
            if moe_wave {
                go!(o,"q4_merge_add",grid(d,128),128,0;branch,down,weights,state,low.wrapping_byte_add(x.r*4),d,x.top,x.h);
            }else{
                go!(o,"moe_merge",grid(d,256),256,0;branch,down,weights,d,x.top);
                o.add(state,branch)?;
            }
            mark!("merge");
            dump!(format!("l_last-{idx}"),state,h);
            dump!(format!("ffn_out-{idx}"),branch,d);
        }
        if let Some(a)=&draft{mtp::copy(&hip,a.hc.offset((pos+1)*h*4),state,h*4)?;}
        if pos+1>=n{
            o.hc(state,&head)?;
            mark!("head");
            dump!("result_norm",mixed,d);
            o.dense(output,packed,logits.ptr())?;
            mark!("logits");
            dump!("result_output",logits.ptr(),vocab);
            let gpu_greedy=enabled && output_rows.is_none();
            if !gpu_greedy{hip.sync()?;}
            let draw=if sampler.greedy() { None } else { Some(sampler.gpu_sample_params()) };
            let picked=match draw {
                None if gpu_greedy=>{
                    let b=verify.as_ref().unwrap();
                    b.reduce(logits.ptr(),vocab,0)?;
                    b.read_ids(1,vocab)?[0] as i32
                }
                Some(params) if sampler.qwen_gpu() => sample_gpu(params)?,
                _ => -2,
            };
            let token=if picked == -2 {
                if sampler.qwen_gpu() && draw.is_some_and(|p|p.top_p==1.)
                    && std::env::var("QWEN_SAMPLE_TRACE").as_deref()==Ok("1") {
                    eprintln!("QWEN_FULL_FALLBACK");
                }
                hip.copy_d2h_sync(&mut host,logits.ptr())?;
                if let Some(file)=&mut output_rows{
                    use std::io::Write;
                    file.write_all(&host)?;
                }
                let mut best=f32::NEG_INFINITY;
                let mut token=0;
                for (i,b) in host.chunks_exact(4).enumerate(){
                    let v=f32::from_le_bytes(b.try_into()?);
                    if !v.is_finite(){return Err(format!("nonfinite logit {i} at {pos}").into())}
                    if v>best{best=v;token=i as u32;}
                }
                if let Some(params)=draw {
                    let scores:Vec<_>=host.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                    token=sampler.select_with_draw(&scores,params.u) as u32;
                }
                token
            } else if (picked as usize)<vocab {
                picked as u32
            } else {
                return Err(format!("invalid sampled token {picked} at {pos}").into());
            };
            history.push(token);
            if let Some(timer)=single{baseline_steps+=1;base_ms+=timer.elapsed().as_secs_f64()*1000.;}
        }
        if let Some(ev)=&events{
            for (label,ms) in ev.totals()?{*sums[part].entry(label).or_default()+=f64::from(ms);}
        }
        if pos+1==n{prompt_ms=start.elapsed().as_secs_f64()*1000.;}
        if pos+1>=n {
            let id=history[pos+1] as usize;
            if !emit(Some(id))? { finish="cancelled"; break; }
            if id as u64==ple.eos || ends.contains(&id) {finish="eog";break}
        }else if server && !emit(None)? {
            hip.sync()?;
            return Ok(Completion{cache_n,prompt:start.elapsed(),decode:std::time::Duration::ZERO,
                finish:"cancelled",report:serde_json::Value::Null});
        }
    }
    let decode_ms=start.elapsed().as_secs_f64()*1000.-prompt_ms;
    let mut report=json!({"tiles":width>1 && std::env::var("QWEN4_PREFILL_TILES").as_deref()!=Ok("0"),"batch":width,"cache_n":cache_n,"prompt":n,"finish_reason":finish,"generated":&history[n..],"prompt_ms":prompt_ms,"decode_ms":decode_ms,
        "decode_steps":history.len()-n-1,"profile":profile,"moe_wave":moe_wave,"hc_fused":hc_fused,"parallel":parallel,"split_steps":if parallel{(history.len()-1).saturating_sub(SPLIT_AFTER)}else{0},"hip_ms":sums,"gather_ms":gather_ms,"trunk_bytes":total});
    if let Some(a)=&draft{
        report["mtp"]=json!({"enabled":enabled,"width":a.width,"mtp_load_ms":load_ms,"draft_ms":draft_ms,
            "verify_ms":verify_ms,"catchup_ms":catchup_ms,"accepted":accepts,"proposals":proposals,
            "rounds":rounds,"replays":0,"restores":restores,"skipped":skipped,
            "catchup_rows":catchup_rows,"initial_ms":initial_ms,"scalar_history":scalar_history,"fallback":recovered,"base_ms":base_ms});
        if server{eprintln!("{}",json!({"event":"qwen4_mtp","stats":report["mtp"]}));}
    }
    if bench {
        report["ple"]=json!({"mode":mode,"trial":trial,"bytes":data.len(),"startup_ms":startup_ms,
            "preload_ms":preload_ms,"before":before,"ready":ready,"trial_before":trial_before,
            "after":sample()?,"gather_us":gather_us});
    }
    if snapshot.is_some() && finish!="cancelled" {
        prefix.publish(&history,n);
    }
    Ok(Completion{
        cache_n,
        prompt:std::time::Duration::from_secs_f64(prompt_ms/1000.),
        decode:std::time::Duration::from_secs_f64(decode_ms/1000.),
        finish,report,
    })
    })
}
