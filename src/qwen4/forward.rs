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
#[path="dflash.rs"]
mod dflash;
use prefix::{KvRegion, PrefixPool, Snapshot};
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
            self.get(name,&shape[..2],&[8,12,13,14])?
        } else {
            self.get(name,&shape,&[12,13,14,18,21,23])?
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
const CONTEXT:usize=131072;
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
        for width in [1,32,64,128,192,256,274,512] {
            for start in (0..=4096-width).chain(std::iter::once(CONTEXT-width)) {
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
#[path="config.rs"]
mod config;
use config::*;
// Only pinning is optional. Never suppress DMA, graph or synchronization errors.
fn optional_pinned<T>(enabled: bool, purpose: &str, alloc: impl FnOnce() -> Result<T>) -> Option<T> {
    if !enabled { return None; }
    match alloc() {
        Ok(value) => Some(value),
        Err(err) => {
            eprintln!("Qwen4 {purpose}: pinned allocation failed ({err}); using synchronous copies");
            None
        }
    }
}
#[path="mtp.rs"]
mod mtp;
#[path="decode_graph.rs"]
mod decode_graph;
const SPLIT_AFTER:usize=64;


pub(crate) fn mtp_bytes(m:&Model)->Option<usize>{
    mtp::inventory(m).ok()?.iter().try_fold(640usize<<20,|n,s|n.checked_add(s.1))
}

struct ArenaViews {
    state:Ptr,packed:Ptr,normed:Ptr,low:Ptr,gates:Ptr,mixed:Ptr,
    qz:Ptr,k:Ptr,v:Ptr,qn:Ptr,kn:Ptr,gate:Ptr,branch:Ptr,
    scores:Ptr,ids:Ptr,weights:Ptr,up:Ptr,down:Ptr,
}
impl ArenaViews {
    fn from_arena(arena:&DeviceBuffer,stride:usize)->Self{
        let [state,packed,normed,low,gates,mixed,qz,k,v,qn,kn,gate,branch,scores,ids,weights,up,down]=
            std::array::from_fn(|i|arena.offset(i*stride));
        Self{state,packed,normed,low,gates,mixed,qz,k,v,qn,kn,gate,branch,scores,ids,weights,up,down}
    }
}

struct ScalarStep<'a> {
    layers:&'a [Layer], pl:&'a PleLayer, embed:Ptr, embed_fmt:u32, head:&'a Hc, output:Matrix,
    vocab:usize, pos:usize, n:usize, id:u32,
    scalar:u8, bw:u8, fuse:bool, moe_wave:bool, coarse:bool,
    local_top:bool, gpu_greedy:bool,
    pos_buf:&'a DeviceBuffer, attention:Option<&'a DeviceBuffer>,
    logits:&'a DeviceBuffer, verify:Option<&'a batch::Batch<'a>>,
    audit:Option<&'a std::path::Path>, trace_history:bool,
    embed_override:Option<Ptr>,
    mrope_pos:Option<(Ptr, f32)>,
}

fn gather_ple_rows(ple:&Ple, row_bytes:usize, data:&[u8], history:&[u32], pos:usize, id:u32,
                   rows:&mut Vec<usize>, bytes:&mut Vec<u8>) {
    ple.indices(&history[..pos],id,rows);
    for &row in rows.iter() {
        let off=row*row_bytes;
        bytes.extend_from_slice(&data[off..off+row_bytes]);
    }
}

fn pick_token(
    o:&Ops<'_>, av:&ArenaViews, logits:&DeviceBuffer, vocab:usize, pos:usize,
    gpu_greedy:bool, local_top:bool, verify:Option<&batch::Batch<'_>>,
    sampler:&mut Sampler, host:&mut [u8], output_rows:&mut Option<std::fs::File>,
) -> Result<u32> {
    let hip=o.hip;
    if !gpu_greedy && !local_top{hip.sync()?;}
    let draw=if sampler.greedy() { None } else { Some(sampler.gpu_sample_params()) };
    let picked=match draw {
        None if local_top=>{
            hip.sync()?;
            let mut id=[0u8;4];
            hip.copy_d2h_sync(&mut id,av.qz)?;
            let id=u32::from_le_bytes(id);
            if id as usize>=vocab{return Err(format!("invalid logit at {pos}").into())}
            id as i32
        }
        None if gpu_greedy=>{
            verify.unwrap().read_ids(1,vocab)?[0] as i32
        }
        Some(params) if sampler.qwen_gpu() => o.sample_gpu(av,logits.ptr(),vocab,params)?,
        _ => -2,
    };
    if picked == -2 {
        if sampler.qwen_gpu() && draw.is_some_and(|p|p.top_p==1.)
            && std::env::var("QWEN_SAMPLE_TRACE").as_deref()==Ok("1") {
            eprintln!("QWEN_FULL_FALLBACK");
        }
        hip.copy_d2h_sync(host,logits.ptr())?;
        if let Some(file)=output_rows{
            use std::io::Write;
            file.write_all(host)?;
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
        sampler.observe(token as usize);
        Ok(token)
    } else if (picked as usize)<vocab {
        sampler.observe(picked as usize);
        Ok(picked as u32)
    } else {
        Err(format!("invalid sampled token {picked} at {pos}").into())
    }
}

struct Ops<'a>{
    hc_fused:bool,
    compact_sparse:bool,
    qsa_scores:Option<DeviceBuffer>,
    hip:&'a QwenHip, _module:LoadedModule,funcs:BTreeMap<&'static str,Ptr>,
    x:&'a Dims,packed:Ptr,normed:Ptr,low:Ptr,gates:Ptr,mixed:Ptr,
}
impl Ops<'_>{
 // Scratch is borrowed from the subsequent MoE stage, before routing.
 fn index(&self,w:&Indexer,pos:usize,m:usize,q:Ptr,k:Ptr,scores:Ptr,keep:Ptr)->Result<()>{
    self.index_profiled(w,pos,m,q,k,scores,keep,None,None)
 }
 fn index_profiled(&self,w:&Indexer,pos:usize,m:usize,q:Ptr,k:Ptr,scores:Ptr,keep:Ptr,step:Option<Ptr>,mut profile:Option<&mut PrefillEvents>)->Result<()>{
    let z=m as u32;
    let x=self.x;
    let use_ple_wmma=m>=64 && self.funcs.contains_key("ple_bf16_wmma");
    let use_bf16_m=matches!(m,2..=4) && self.funcs.contains_key("q4_bw_bf16_m2") && std::env::var("QWEN4_P6_B1").as_deref()!=Ok("0");
    let bf16_tile=if m>=64 && self.funcs.contains_key("ple_bf16_tile_16") {Some(("ple_bf16_tile_16",16usize))}
        else if m>=64 && self.funcs.contains_key("ple_bf16_tile_8") {Some(("ple_bf16_tile_8",8usize))}
        else {None};
    if use_ple_wmma {
        go!(self,"ple_bf16_wmma",(grid(128,32).0,grid(m,64).0,1),128,0;w.k,self.mixed,k,x.d,128,m);
    }else if use_bf16_m {
        let kname=match m { 2=>"q4_bw_bf16_m2", 3=>"q4_bw_bf16_m3", _=>"q4_bw_bf16_m4" };
        go!(self,kname,(32,1,1),128,0;w.k,self.mixed,k,x.d,128);
    }else if let Some((name,tile))=bf16_tile {
        go!(self,name,(32,grid(m,tile).0,1),128,0;w.k,self.mixed,k,x.d,128,m);
    }else{
        go!(self,"ple_bf16",(32,1,z),128,0;w.k,self.mixed,k,x.d,128);
    }
    let at=step.map_or(pos,|p|p as usize);
    go!(self,if step.is_some(){"graph_qsa_store"}else{"qsa_store"},(z,1,1),128,0;k,w.raw.ptr(),at);
    let (complete,sparse)=index_grid(pos,m);
    if sparse {
        if use_ple_wmma {
            go!(self,"ple_bf16_wmma",(grid(512,32).0,grid(m,64).0,1),128,0;w.q,self.mixed,q,x.d,512,m);
        }else if use_bf16_m {
            let kname=match m { 2=>"q4_bw_bf16_m2", 3=>"q4_bw_bf16_m3", _=>"q4_bw_bf16_m4" };
            go!(self,kname,(128,1,1),128,0;w.q,self.mixed,q,x.d,512);
        }else if let Some((name,tile))=bf16_tile {
            go!(self,name,(128,grid(m,tile).0,1),128,0;w.q,self.mixed,q,x.d,512,m);
        }else{
            go!(self,"ple_bf16",(128,1,z),128,0;w.q,self.mixed,q,x.d,512);
        }
    }
    if sparse || complete || step.is_some() {
        go!(self,if step.is_some(){"graph_qsa_norm"}else{"qsa_norm"},(if sparse{5}else{1},z,1),128,0;
            q,w.raw.ptr(),w.pool.ptr(),w.qn,w.kn,at,x.eps.to_bits(),x.theta.to_bits());
    }
    if sparse {
        if let Some(ev)=profile.as_mut(){ev.mark("index_projection_norm")?;}
        let use_compact_index=step.is_none() && (self.compact_sparse || (m>=64 && self.funcs.contains_key("qsa_gqa_scores_wmma")));
        if use_compact_index {
            let max_pools=x.limit/POOL;
            let sptr=self.qsa_scores.as_ref().map_or(scores,|b|b.ptr());
            if m>=64 && self.funcs.contains_key("qsa_score_stride_wmma") {
                go!(self,"qsa_score_stride_wmma",(((pos+m)/4).div_ceil(64) as u32,z.div_ceil(4),1),128,0;q,w.pool.ptr(),sptr,pos,max_pools,m);
            }else{
                go!(self,"qsa_score_stride",((pos+m).div_ceil(16) as u32,z.div_ceil(4),1),128,0;q,w.pool.ptr(),sptr,pos,max_pools,m);
            }
            if let Some(ev)=profile.as_mut(){ev.mark("index_score")?;}
            go!(self,"qsa_select_compact",(z,1,1),256,0;sptr,keep,pos,max_pools);
        }else{
            go!(self,if step.is_some(){"graph_qsa_score"}else{"qsa_score"},((if step.is_some(){self.x.limit}else{pos+m}).div_ceil(16) as u32,z,1),128,0;q,w.pool.ptr(),scores,at);
            if let Some(ev)=profile.as_mut(){ev.mark("index_score")?;}
            go!(self,if step.is_some(){"graph_qsa_select"}else{"qsa_select"},(z,1,1),1024,0;scores,keep,at);
        }
    }
    Ok(())
 }
 fn mask(&self,buf:Ptr,keep:Ptr,pos:usize,m:usize)->Result<()>{
    self.mask_at(buf,keep,pos,m,None)
 }
 fn mask_at(&self,buf:Ptr,keep:Ptr,pos:usize,m:usize,step:Option<Ptr>)->Result<()>{
    let at=step.map_or(pos,|p|p as usize);
    if pos+m>=FIRST_SPARSE {
        go!(self,if step.is_some(){"graph_qsa_mask"}else{"qsa_mask"},((if step.is_some(){self.x.limit}else{pos+m}).div_ceil(256) as u32,self.x.heads as u32,m as u32),256,0;
            buf,keep,at,self.x.limit);
    }
    Ok(())
 }
 fn dense(&self,w:Matrix,input:Ptr,out:Ptr)->Result<()>{
    go!(self,"dense_proj",grid(w.n,16),128,0;w.w,w.fmt,input,out,w.k,w.n,0,0);
    Ok(())
 }
 fn pair(&self,a:Matrix,b:Matrix,u:Ptr,v:Ptr)->Result<()>{
    debug_assert_eq!((a.k,a.n,a.fmt,b.fmt),(b.k,b.n,8,8));
    go!(self,"q4_decode_pair",(grid(a.n,16).0,2,1),128,0;a.w,b.w,self.packed,u,v,a.k,a.n);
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
    self.hc_after(state,h,None,None)
 }
 fn hc_after(&self,state:Ptr,h:&Hc,residual:Option<Ptr>,hc_scratch:Option<Ptr>)->Result<()>{
    let x=self.x;
    // The output head requires separate rounding and has no injection rows.
    if self.hc_fused && h.down.n==x.r+x.h && h.down.fmt==8 && matches!(h.up.fmt,8|14)
        && x.d%256==0 && x.d<=4096 && x.r%32==0 && x.r<=256 {
        if let Some(branch)=residual {
            go!(self,"hc_add_norm_pack",grid(x.h,1),x.d/4,x.d*4;state,branch,self.low.wrapping_byte_add(x.r*4),h.norm,self.normed,self.packed,x.d,x.eps.to_bits());
        }else{
            go!(self,"hc_norm_pack",grid(x.h,1),x.d/4,x.d*4;state,h.norm,self.normed,self.packed,x.d,x.eps.to_bits());
        }
        if let Some(partials)=hc_scratch {
            go!(self,"q4_bw_hc_down_split4",(h.down.n as u32,4,1),64,0;h.down.w,self.packed,partials,x.hidden,h.down.n);
            go!(self,"q4_bw_hc_down_reduce",(h.down.n as u32,1,1),32,0;partials,self.low,h.down.n,x.r,x.h);
        }else{
            go!(self,"hc_down_act",grid(h.down.n,1),256,0;h.down.w,self.packed,self.low,x.hidden,x.r,x.h);
        }
        if x.r==256 && x.h==4 && h.up.fmt==14 && std::env::var("QWEN4_HC_UP_FUSED").as_deref()!=Ok("0")
            && self.funcs.contains_key("q4_bw_hc_up_mix_q6_m1") {
            go!(self,"q4_bw_hc_up_mix_q6_m1",((x.d/32) as u32,1,1),256,0;h.up.w,self.low,self.normed,self.mixed,self.packed,x.d);
            return Ok(())
        }
        self.pack(self.low,x.r)?;
        if h.up.fmt==14 {
            if self.funcs.contains_key("q4_bw_q6_wave1") {
                go!(self,"q4_bw_q6_wave1",(grid(x.hidden,4).0,1,1),128,0;h.up.w,self.packed,self.gates,x.r,x.hidden);
            }else{
                self.dense(h.up,self.packed,self.gates)?;
            }
        }else{
            go!(self,"hc_up_wave",grid(x.hidden,4),128,0;h.up.w,self.packed,self.gates,x.r);
        }
        go!(self,"hc_mix_pack",grid(x.d,256),256,0;self.normed,self.gates,self.mixed,self.packed,x.d,x.h);
        return Ok(())
    }
    if let Some(branch)=residual{self.add(state,branch)?;}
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
 fn routed(&self,w:Matrix,ids:Ptr,down:bool,out:Ptr)->Result<()>{
    let top=self.x.top;
    let gx=grid(w.n,4).0;
    if w.fmt==18 {
        go!(self,"iq3_mmvq",(gx,top as u32,1),128,0;w.w,self.packed,out,w.k,w.n,ids,w.experts);
    }else{
        go!(self,"routed_projection",(gx,1,top as u32),128,0;w.w,w.fmt,self.packed,out,w.k,w.n,ids,down,w.stride);
    }
    Ok(())
 }
 // Qwen4's projection has no fused Choice output. Reuse the dead
 // projection workspace after the head (one stride per temporary).
 fn sample_gpu(&self,av:&ArenaViews,logits:Ptr,vocab:usize,params:crate::hip::GpuSampleParams)->Result<i32>{
    let [ctrl,groups,mass,top,maximum,out]=[av.packed,av.normed,av.low,av.gates,av.mixed,av.qz];
    let bytes:[u8;24]=unsafe{std::mem::transmute(params)};
    self.hip.copy_h2d_sync(ctrl,&bytes)?;
    if params.top_p==1. {
        go!(self,"qwen_full_pass1",(128,1,1),256,0; logits,vocab,ctrl,mass,top);
        go!(self,"qwen_full_pass2",(1,1,1),256,0; logits,vocab,ctrl,mass,top,out);
    } else {
        go!(self,"qwen_sample_groups",(128,1,1),256,0; logits,vocab,groups);
        go!(self,"d2_gpu_sample_pass1",(128,1,1),256,0;
            groups,128,logits,vocab,ctrl,mass,top,maximum);
        go!(self,"d2_gpu_sample_pass2",(1,1,1),256,0; mass,top,maximum,ctrl,out);
    }
    self.hip.sync()?;
    let mut result=[0;4];
    self.hip.copy_d2h_sync(&mut result,out)?;
    Ok(i32::from_le_bytes(result))
 }
 fn forward_scalar_step(
    &self, av:&ArenaViews, s:&ScalarStep<'_>, step:Option<Ptr>, features:Ptr,
    events:&mut Option<&mut PrefillEvents>,
    trace:&mut Option<std::io::BufWriter<std::fs::File>>,
    tap:Option<&dflash::TapSink<'_>>,
 ) -> Result<()> {
    let x=self.x;
    let (d,h)=(x.d,x.hidden);
    let hip=self.hip;
    let ArenaViews{state,packed,normed,low,gates,mixed,qz,k,v,qn,kn,gate,branch,scores,ids,weights,up,down}=*av;
    let (pos,n,scalar,bw,fuse,moe_wave,coarse)=(s.pos,s.n,s.scalar,s.bw,s.fuse,s.moe_wave,s.coarse);
    macro_rules! mark{($name:expr)=>{if let Some(ev)=events.as_mut(){
        if !coarse || matches!($name,"indexer"|"hc_attn"|"hc_ffn"|"delta_out"|"gqa_out"|"merge"|"ple"){ev.mark($name)?;}
    }}}
    macro_rules! dump {
        ($tag:expr,$ptr:expr,$len:expr)=>{{
            if let Some(f)=trace.as_mut().filter(|_|pos+1==n || s.trace_history){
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
    dump!("ple_embd",features,d);
    if let Some(emb)=s.embed_override {
        go!(self,"hc_embed_f32",(grid(d,256).0,x.h as u32,1),256,0;emb,state,d);
    }else if let Some(p)=step{
        go!(self,if s.embed_fmt==13{"batch_embed_q5k"}else{"batch_embed"},(grid(d,256).0,x.h as u32,1),256,0;s.embed,state,p.wrapping_byte_add(decode_graph::TOK_OFFSET),d);
    }else{
        go!(self,if s.embed_fmt==13{"hc_embed_q5k"}else{"hc_embed"},(grid(d,256).0,x.h as u32,1),256,0;s.embed,state,s.id,d);
    }
    mark!("input");
    dump!("hc_init",state,h);

    for (idx,l) in s.layers.iter().enumerate(){
        if idx==s.pl.layer{
            go!(self,"ple_bf16",grid(h,4),128,0;s.pl.key,features,k,d,h);
            go!(self,"ple_bf16",grid(d,4),128,0;s.pl.value,features,v,d,d);
            self.norm(k,s.pl.nk,kn)?;
            self.norm(state,s.pl.nq,qn)?;
            go!(self,"ple_gate",grid(x.h,1),256,0;qn,kn,v,gate,d);
            self.norm(gate,s.pl.nc,normed)?;
            if let Some(p)=step{
                go!(self,"graph_ple_conv",grid(h,256),256,0;state,normed,gate,s.pl.conv,s.pl.history.ptr(),h,x.kern,x.dil,p,1);
            }else{
                go!(self,"ple_conv",grid(h,256),256,0;state,normed,gate,s.pl.conv,s.pl.history.ptr(),h,x.kern,x.dil,pos);
            }
            mark!("ple");
            dump!(format!("ple_gated_value-{idx}"),gate,h);
            dump!(format!("ple_out-{idx}"),state,h);
        }
        self.hc_after(state,&l.attn,None,(bw&BW_HC!=0).then_some(scores))?;
        if let Some(t)=tap { t.record_scalar(hip, idx, mixed)?; }
        mark!("hc_attn");
        dump!(format!("inject-{idx}"),low.wrapping_byte_add(x.r*4),x.h);
        dump!(format!("hc_mixed-{idx}"),mixed,d);
        dump!(format!("hc_gate-{idx}"),gates,h);
        dump!(format!("hc_norm-{idx}"),normed,h);
        match &l.mix{
            Mixer::Delta{qz:w,ba,conv,bias,a,norm,out,history,state:memory}=>{
                if bw&BW_DENSE!=0 && w.fmt==14 {
                    go!(self,"q4_bw_q6_wave1",(grid(w.n,4).0,1,1),128,0;w.w,packed,qz,w.k,w.n);
                }else if bw&BW_DENSE!=0 && w.fmt==13 {
                    go!(self,"q4_bw_q5k_wave1",(grid(w.n,4).0,1,1),128,0;w.w,packed,qz,w.k,w.n);
                }else if bw&BW_DENSE!=0 && w.fmt==8 {
                    go!(self,"q4_bw_q8_wave1",(grid(w.n,4).0,1,1),128,0;w.w,packed,qz,w.k,w.n,w.k/32,w.n);
                }else{
                    self.dense(*w,packed,qz)?;
                }
                if scalar&1!=0 && ba.fmt==8 {
                    go!(self,"q4_decode_ba",grid(ba.n,16),128,0;ba.w,packed,k,*a,*bias,ba.k,x.vh);
                }else{
                    self.dense(*ba,packed,k)?;
                    go!(self,"delta_controls",grid(1,1),x.vh,0;k,*a,*bias,x.vh);
                }
                mark!("delta_in");
                dump!(format!("linear_attn_qkv_mixed-{idx}"),qz,x.conv);
                go!(self,"qwen_gdn_conv_silu_l2",grid(x.conv,128),128,0;qz,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,1,x.eps.to_bits());
                go!(self,"qwen_gdn_state_step",(x.vh as u32,8,1),128,0;v,k.wrapping_byte_add(x.vh*4),k,memory.ptr(),qn,x.conv,x.kh,x.vh,1);
                go!(self,"qwen_gdn_norm_gate_pack",grid(x.vh,1),128,0;qn,qz.wrapping_byte_add(x.conv*4),*norm,packed,x.vh,x.eps.to_bits());
                mark!("delta_state");
                dump!(format!("raw-{idx}"),qn,x.vh*x.vd);
                if bw&BW_DENSE!=0 && out.fmt==8 {
                    go!(self,"q4_bw_q8_wave1",(grid(out.n,4).0,1,1),128,0;out.w,packed,branch,out.k,out.n,out.k/32,out.n);
                }else{
                    self.dense(*out,packed,branch)?;
                }
                mark!("delta_out");
                dump!(format!("linear_attn_out-{idx}"),branch,d);
            }
            Mixer::Attn{index,q,k:wk,v:wv,qn:nq,kn:nk,out,kc,vc}=>{
                if let Some(w)=index {
                    self.index_profiled(w,pos,1,up,down,scores,ids,step,None)?;
                    mark!("indexer");
                }
                if bw&BW_DENSE!=0 && q.fmt==8 {
                    go!(self,"q4_bw_q8_wave1",(grid(q.n,4).0,1,1),128,0;q.w,packed,qz,q.k,q.n,q.k/32,q.n);
                }else{
                    self.dense(*q,packed,qz)?;
                }
                if bw&BW_SMALL!=0 && wk.fmt==8 && wv.fmt==8 && wk.k==wv.k && wk.n==wv.n {
                    go!(self,"q4_bw_q8_pair_cta256",(wk.n as u32,2,1),256,0;wk.w,wv.w,packed,k,v,wk.k,wk.n,wk.n,0);
                }else if scalar&2!=0 && wk.fmt==8 && wv.fmt==8 {
                    self.pair(*wk,*wv,k,v)?;
                }else{
                    self.dense(*wk,packed,k)?;
                    self.dense(*wv,packed,v)?;
                }
                let pos_ptr=step.unwrap_or_else(||s.pos_buf.offset(pos*4));
                if let Some((p3_ptr, freq_base))=s.mrope_pos {
                    go!(self,"qwen_gqa_qknorm_mrope_kv",((x.heads+x.kv) as u32,1,1),256,0;
                        qz,k,v,*nq,*nk,p3_ptr,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,freq_base.to_bits(),x.eps.to_bits());
                }else{
                    go!(self,"qwen_gqa_qknorm_rope_kv",grid(x.heads+x.kv,1),256,0;qz,k,v,*nq,*nk,pos_ptr,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits());
                }
                mark!("gqa_qkv");
                dump!(format!("Qcur-{idx}"),qn,x.hd*x.heads);
                let scale=(x.hd as f32).sqrt().recip().to_bits();
                if let Some(buf)=s.attention.filter(|_|pos>=SPLIT_AFTER){
                    let heads=x.heads as u32;
                    if self.compact_sparse && step.is_none() {
                        let parts=(pos+1).min(2051).div_ceil(4).min(128) as u32;
                        go!(self,"qsa_gqa_scores_compact",(parts,heads/4,1),128,0;
                            qn,kc.ptr(),pos_ptr,buf.ptr(),ids,x.kv,x.hd,scale);
                        go!(self,"qsa_gqa_probs_compact",(heads,1,1),256,0;
                            buf.ptr(),pos_ptr);
                        go!(self,"qsa_gqa_values_compact",((x.hd/32) as u32,heads/4,1),256,0;
                            buf.ptr(),gate,vc.ptr(),pos_ptr,ids,packed,x.kv,x.hd);
                    }else{
                        let parts=if step.is_some(){128}else{(pos+1).min(128) as u32};
                        go!(self,"qwen_gqa_scores",(parts,heads,1),x.hd/2,0;
                            qn,kc.ptr(),pos_ptr,buf.ptr(),x.kv,x.hd,x.limit,scale);
                        self.mask_at(buf.ptr(),ids,pos,1,step)?;
                        if let Some(dir)=s.audit.filter(|_|pos+1==n && n==2052){batch::audit_row(hip,dir,pos,idx,"mask",ids,513)?;}
                        go!(self,"qwen_gqa_probs",(heads,1,1),x.hd,0;
                            buf.ptr(),pos_ptr,x.limit);
                        go!(self,"qwen4_gqa_values",((x.hd/32) as u32,heads,1),256,0;
                            buf.ptr(),gate,vc.ptr(),pos_ptr,packed,x.kv,x.hd,x.limit);
                    }
                }else{
                    go!(self,"qwen_gqa_half_v",grid(x.heads,1),x.hd,(SPLIT_AFTER+x.hd+2)*4;
                        qn,gate,kc.ptr(),vc.ptr(),pos_ptr,packed,x.heads,x.kv,scale);
                }
                mark!("attention");
                if bw&BW_DENSE!=0 && out.fmt==8 {
                    go!(self,"q4_bw_q8_wave1",(grid(out.n,4).0,1,1),128,0;out.w,packed,branch,out.k,out.n,out.k/32,out.n);
                }else{
                    self.dense(*out,packed,branch)?;
                }
                mark!("gqa_out");
                dump!(format!("attn_out-{idx}"),branch,d);
            }
        }
        if !fuse {self.add(state,branch)?;}
        self.hc_after(state,&l.ffn,fuse.then_some(branch),(bw&BW_HC!=0).then_some(scores))?;
        let route=fuse && moe_wave && scalar&2!=0 && bw&BW_SMALL==0 && (l.sg.fmt,l.su.fmt)==(8,8);
        mark!("hc_ffn");
        dump!(format!("moe_input-{idx}"),mixed,d);
        dump!(format!("hc_combine-{idx}"),state,h);
        if moe_wave {
            go!(self,"q4_router_rows",grid(x.ne+1,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne);
            if route {
                go!(self,"q4_route_shared",grid(1+2*x.ff/16,1),128,0;scores,ids,weights,x.ne,x.top,l.sg.w,l.su.w,packed,gate,up,d,x.ff);
            }else{
                go!(self,"q4_router_select",grid(1,1),32,0;scores,ids,weights,x.ne,x.top);
            }
        }else{
            go!(self,"qwen_moe_router_scores",grid(x.ne+1,4),128,0;l.router,l.shared_router,mixed,scores,d,x.ne);
            go!(self,"qwen_moe_top8_select",grid(1,1),256,0;scores,ids,weights,1f32.to_bits());
        }
        mark!("router");
        if let Some(dir)=s.audit.filter(|_|pos+1==n){batch::audit_row(hip,dir,pos,idx,"ids",ids,x.top)?;}
        dump!(format!("weights-{idx}"),weights,x.top+1);
        dump!(format!("ids-{idx}"),ids,x.top);
        dump!(format!("ffn_moe_logits-{idx}"),scores,x.ne);
        if bw&BW_MOE!=0 && l.gate.fmt==l.up.fmt && matches!(l.gate.fmt,18|21|23) && l.gate.stride==l.up.stride {
            go!(self,"q4_bw_moe_gu_fused",(grid(x.ff,4).0,1,x.top as u32),128,0;
                l.gate.w,l.up.w,l.gate.fmt,packed,gate,up,d,x.ff,ids,l.gate.stride,x.top);
        }else if bw&BW_MOE!=0 && l.gate.fmt==l.up.fmt && matches!(l.gate.fmt,12|13) && l.gate.stride==l.up.stride {
            go!(self,"q4_bw_moe_gu_fused_k",(grid(x.ff,4).0,1,x.top as u32),128,0;
                l.gate.w,l.up.w,l.gate.fmt,packed,gate,up,d,x.ff,ids,l.gate.stride,x.top);
        }else{
            self.routed(l.gate,ids,false,gate)?;
            self.routed(l.up,ids,false,up)?;
        }
        if !route {
            let off=x.top*x.ff*4;
            if bw&BW_SMALL!=0 && l.sg.fmt==8 && l.su.fmt==8 {
                go!(self,"q4_bw_q8_pair_cta256",(x.ff as u32,2,1),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
            }else if scalar&2!=0 && l.sg.fmt==8 && l.su.fmt==8 {
                self.pair(l.sg,l.su,gate.wrapping_byte_add(off),up.wrapping_byte_add(off))?;
            }else{
                self.dense(l.sg,packed,gate.wrapping_byte_add(off))?;
                self.dense(l.su,packed,up.wrapping_byte_add(off))?;
            }
        }
        mark!("gate_up");
        dump!(format!("ffn_moe_up-{idx}"),up,x.top*x.ff);
        dump!(format!("ffn_moe_gate-{idx}"),gate,x.top*x.ff);
        let len=(x.top+1)*x.ff;
        if moe_wave {
            go!(self,"q4_product_pack",grid(len,256),256,0;gate,up,packed);
        }else{
            go!(self,"moe_product",grid(len,256),256,0;gate,up,len);
            self.pack(gate,len)?;
        }
        mark!("activation");
        if bw&BW_MOE!=0 && l.down.k==512 && matches!(l.down.fmt,21|23) {
            go!(self,"q4_bw_moe_down_sub16",(grid(l.down.n,8).0,1,x.top as u32),128,0;
                l.down.w,l.down.fmt,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
        }else if bw&BW_MOE!=0 && l.down.fmt==12 {
            go!(self,"q4_bw_moe_down_q4k",(grid(l.down.n,16).0,1,x.top as u32),128,0;
                l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
        }else if bw&BW_MOE!=0 && l.down.fmt==13 {
            go!(self,"q4_bw_moe_down_q5k",(grid(l.down.n,16).0,1,x.top as u32),128,0;
                l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
        }else if bw&BW_MOE!=0 && l.down.fmt==14 {
            go!(self,"q4_bw_moe_down_q6k",(grid(l.down.n,4).0,1,x.top as u32),128,0;
                l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
        }else{
            self.routed(l.down,ids,true,down)?;
        }
        let sd_in=packed.wrapping_byte_add(x.top*l.sd.k/32*40);
        let sd_out=down.wrapping_byte_add(x.top*l.sd.n*4);
        if bw&BW_SMALL!=0 && l.sd.fmt==8 {
            go!(self,"q4_bw_q8_wave1",(grid(l.sd.n,4).0,1,1),128,0;l.sd.w,sd_in,sd_out,l.sd.k,l.sd.n,l.sd.k/32,l.sd.n);
        }else{
            self.dense(l.sd,sd_in,sd_out)?;
        }
        mark!("down");
        dump!(format!("projected-{idx}"),down,(x.top+1)*d);
        if moe_wave {
            go!(self,"q4_merge_add",grid(d,128),128,0;branch,down,weights,state,low.wrapping_byte_add(x.r*4),d,x.top,x.h);
        }else{
            go!(self,"moe_merge",grid(d,256),256,0;branch,down,weights,d,x.top);
            self.add(state,branch)?;
        }
        mark!("merge");
        if let Some(dir)=s.audit.filter(|_|pos+1==n){batch::audit_row(hip,dir,pos,idx,"state",state,h)?;}
        dump!(format!("l_last-{idx}"),state,h);
        dump!(format!("ffn_out-{idx}"),branch,d);
    }

    if pos+1>=n{
        self.hc(state,s.head)?;
        mark!("head");
        dump!("result_norm",mixed,d);
        if s.output.fmt==14 && self.funcs.contains_key("q4_bw_q6_rp_wave1") {
            go!(self,"q4_bw_q6_rp_wave1",(grid(s.output.n,4).0,1,1),128,0;
                s.output.w,packed,s.logits.ptr(),s.output.k,s.output.n);
        }else if bw&BW_DENSE!=0 && s.output.fmt==14 {
            go!(self,"q4_bw_q6_wave1",(grid(s.output.n,4).0,1,1),128,0;
                s.output.w,packed,s.logits.ptr(),s.output.k,s.output.n);
        }else if bw&BW_DENSE!=0 && s.output.fmt==8 {
            go!(self,"q4_bw_q8_wave1",(grid(s.output.n,4).0,1,1),128,0;
                s.output.w,packed,s.logits.ptr(),s.output.k,s.output.n,s.output.k/32,s.output.n);
        }else{
            self.dense(s.output,packed,s.logits.ptr())?;
        }
        mark!("logits");
        dump!("result_output",s.logits.ptr(),s.vocab);
        if s.local_top{
            go!(self,"mtp_groups",(256,1,1),256,0;s.logits.ptr(),packed,s.vocab);
            go!(self,"qwen_vocab_argmax",(1,1,1),256,0;packed,256,qz);
        }else if s.gpu_greedy{
            s.verify.unwrap().reduce(s.logits.ptr(),s.vocab,0)?;
        }
    }
    Ok(())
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
        let case_ctx=cases.iter().map(|(p,n)|p.len().saturating_add(*n).saturating_sub(1)).max().unwrap_or(4096).max(4096);
        return with_engine(runtime,&paths,case_ctx,false,None,None,boot,|generate,_|{
            let startup=boot.elapsed().as_secs_f64()*1000.;
            let mut reports=Vec::new();
            for (prompt,n) in cases{
                let now=Instant::now();
                let mut first=None;
                let mut r=generate(prompt,None,None,n,&mut Sampler::new(0.,1.,None),&mut |id|{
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
    with_engine(runtime, &paths, max_pos, false, None, None, boot, |generate,_| {
        let mut trials=Vec::new();
        for _ in 0..repeats {
            if std::env::var("QWEN4_EXTEND").as_deref()==Ok("1"){
                if history.len()<=23{return Err("extension requires >23 tokens".into())}
                generate(history[..history.len()-23].to_vec(),None,None,1,&mut Sampler::new(0.,1.,None),&mut |_| Ok(true))?;
            }
            trials.push(generate(history.clone(),None,None,count,&mut Sampler::new(0.,1.,None),&mut |_| Ok(true))?.report);
        }
        if repeats==1 { println!("{}",trials[0]); } else { println!("{}",json!({"trials":trials})); }
        Ok(())
    })
}

pub(crate) struct MultimodalInput<'a> {
    pub pos_3d: &'a [[i32; 4]],
    pub embeds: &'a [(usize, &'a [f32])],
    pub mrope_delta: i32,
    pub mm_key: u64,
    pub vision_end_pos: usize,
}

pub(crate) type EncodeImage<'a> = dyn FnMut(&crate::vision::image::RgbImage) -> Result<crate::vision::qwen3vl::EncodedImage> + 'a;

pub(crate) struct Completion {
    pub cache_n: usize,
    pub prompt: std::time::Duration,
    pub decode: std::time::Duration,
    pub finish: &'static str,
    report: serde_json::Value,
}

// None polls cancellation during prefill. Some(id) delivers a generated token.
pub(crate) type Generate<'a> = dyn FnMut(Vec<u32>, Option<usize>, Option<MultimodalInput<'_>>, usize, &mut Sampler, &mut dyn FnMut(Option<usize>)->Result<bool>)->Result<Completion> + 'a;

// Keep mapped files, GPU allocations and their borrowed views on the worker stack.
pub(crate) fn with_engine(runtime: PathBuf, paths: &[PathBuf], max_pos: usize, server: bool,
    draft_path: Option<PathBuf>, mmproj_path: Option<PathBuf>, boot: Instant,
    serve: impl FnOnce(&mut Generate<'_>, Option<&mut EncodeImage<'_>>)->Result<()>) -> Result<()> {
    let headers=Instant::now();
    let files=Shards::open(paths)?;
    let m=&files.files[0];
    if m.architecture()!="qwen4exp"{return Err("expected qwen4exp".into())}
    if !(1..=CONTEXT).contains(&max_pos){return Err("Qwen4 context outside 1..131072".into())}
    let x=Dims::read(m,max_pos.max(2048))?;
    let freq_base=m.meta_f32("rope.freq_base").unwrap_or(10_000_000.0);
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
    let dflash_path=std::env::var_os("QWEN4_DFLASH_GGUF")
        .or_else(|| (std::env::var("QWEN4_DFLASH").as_deref()!=Ok("0") && std::env::var("INKLING_SPEC_DFLASH2").as_deref()!=Ok("0"))
            .then(|| draft_path.map(PathBuf::into_os_string).or_else(||std::env::var_os("INKLING_SPEC_DRAFT_GGUF"))).flatten())
        .filter(|s|!s.is_empty()).map(PathBuf::from);
    let dflash_bytes=if let Some(ref p)=dflash_path {
        Some(usize::try_from(std::fs::metadata(p)?.len())?.saturating_add(640*1024*1024))
    } else { None };
    let extra=||mtp::inventory(m).map(|spans|spans.iter().map(|s|s.1).sum::<usize>()+640*1024*1024);
    let cfg=Qwen4Config::load(&caps,server,max_pos,total,dflash_bytes,extra)?;
    let use_mtp=cfg.use_mtp && dflash_path.is_none();
    crate::autoconfig::budget("qwen4exp",caps.vram_free_bytes,cfg.total_budget+cfg.reserve,max_pos,true,false)?;
    let mut regions=Vec::new();
    for (off,len) in spans { regions.push((off,hip.upload_file_region(m.path(),off,len)?)); }
    let mut trunk=Trunk{model:m,regions};
    let layers=(0..x.layers).map(|i|layer(&trunk,&hip,&x,i)).collect::<Result<Vec<_>>>()?;
    let d=x.d;
    let h=x.hidden;
    let (embed,embed_fmt)=trunk.get("token_embd.weight",&[d,vocab],&[13,20])?;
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
    for name in "q4_router_rows q4_router_select q4_product_pack q4_merge_add hc_norm_pack hc_down_act hc_up_wave hc_mix_pack dense_proj qwen_pack_q8 hc_norm hc_low hc_mix hc_head_mix hc_add iq3_mmvq routed_projection hc_embed hc_embed_q5k ple_bf16 ple_gate ple_conv delta_controls qwen_gdn_conv_silu_l2 qwen_gdn_state_step qwen_gdn_norm_gate_pack qwen_gqa_qknorm_rope_kv qwen_gqa_half_v qsa_store qsa_norm qsa_score qsa_select qsa_mask qwen_gqa_scores qwen_gqa_probs qwen4_gqa_values qwen_moe_router_scores qwen_moe_top8_select moe_product moe_merge".split_whitespace(){
        funcs.insert(name,module.func(&CString::new(name)?)?);
    }
    let (fused,scalar_graph)=(cfg.fused,cfg.scalar_graph);
    // Explicit QWEN4_VERIFY_GRAPH=0/1 takes authoritative precedence over legacy QWEN4_MTP_VERIFY_GRAPH.
    // When QWEN4_VERIFY_GRAPH is unset, explicit QWEN4_MTP_VERIFY_GRAPH=0 disables MTP verify graph.
    let verify_graph_env = std::env::var("QWEN4_VERIFY_GRAPH").ok();
    let legacy_mtp_env = std::env::var("QWEN4_MTP_VERIFY_GRAPH").ok();
    let multi_verify_graph = match verify_graph_env.as_deref() {
        Some("0") => false,
        Some("1") => cfg.xtx,
        _ => cfg.xtx,
    };
    let mtp_verify_graph = match verify_graph_env.as_deref() {
        Some("0") => false,
        Some("1") => cfg.xtx,
        _ => if legacy_mtp_env.is_some() { cfg.verify_graph } else { cfg.xtx },
    };
    let verify_graph = mtp_verify_graph;
    let _decode_module=if fused || scalar_graph || multi_verify_graph || mtp_verify_graph {
        let aux=LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("qwen4-mtp"))?;
        for &name in decode_graph::SYMBOLS.iter().chain(["batch_embed","batch_embed_q5k"].iter()){
            funcs.insert(name,aux.func(&CString::new(name)?)?);
        }
        Some(aux)
    }else{None};
    eprintln!("Q4 decode fused={fused} graph={scalar_graph} verify_graph={verify_graph} multi_verify_graph={multi_verify_graph}");
    let (decode_fast,decode_bw)=(cfg.decode_fast,cfg.decode_bw);
    if decode_fast!=0 {
        for name in ["q4_decode_pair","q4_decode_ba","mtp_groups","qwen_vocab_argmax"] {
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    let repack_requested = std::env::var("QWEN4_REPACK").as_deref()==Ok("1");
    validate_repack_compat(repack_requested, dflash_path.is_some())?;
    let output_repack = dflash_path.is_none() && decode_bw&BW_DENSE!=0 && output.fmt==14 && output.k==2048
        && (output.w as usize)%16==0 && repack_requested;
    if decode_bw!=0 {
        for name in BW_SYMBOLS {
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
        if output_repack {
            for name in ["q4_repack_q6k_inplace","q4_bw_q6_rp_wave1","q4_bw_q6_rp_m2","q4_bw_q6_rp_m3","q4_bw_q6_rp_m4"] {
                funcs.insert(name,module.func(&CString::new(name)?)?);
            }
        }
    }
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
    let (vision_encoder, _vision_module) = if let Some(mm_path) = mmproj_path {
        let vt = Instant::now();
        let vis = crate::vision::qwen3vl::Qwen3VlVision::load(&mm_path, d)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let vm = hip.load_vision_module()?;
        funcs.insert("hc_embed_f32", vm.func(c"hc_embed_f32")?);
        funcs.insert("qwen_gqa_qknorm_mrope_kv", vm.func(c"qwen_gqa_qknorm_mrope_kv")?);
        crate::startup::add("vision_load_ms", vt.elapsed());
        crate::startup::set("vision", true);
        (Some(vis), Some(vm))
    } else {
        (None, None)
    };
    eprintln!("QWEN4 decode mask={decode_fast} bw={decode_bw} compact_sparse={compact_sparse}");
    let stride=4*((x.top+1)*d).max(x.conv+x.vd*x.vh).max(h);
    let _sample_module=if server {
        if stride < 10276 || vocab > 128*256*8 {return Err("unsupported GPU sampler dimensions".into())}
        let sm=LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("decode-gpu-sample"))?;
        for name in ["qwen_full_pass1","qwen_full_pass2","qwen_sample_groups","d2_gpu_sample_pass1","d2_gpu_sample_pass2"] {
            funcs.insert(name,sm.func(&CString::new(name)?)?);
        }
        Some(sm)
    } else {None};
    let arena=hip.alloc(18*stride)?;
    let av=ArenaViews::from_arena(&arena,stride);
    let (hc_fused,moe_wave)=(cfg.hc_fused,cfg.moe_wave);
    let qsa_scores=if x.limit>65536 {Some(hip.alloc((x.limit/POOL)*4)?)}else{None};
    let o=Ops{hc_fused,compact_sparse,qsa_scores,hip:&hip,x:&x,_module:module,funcs,packed:av.packed,normed:av.normed,low:av.low,gates:av.gates,mixed:av.mixed};
    if output_repack {
        go!(o,"q4_repack_q6k_inplace",(output.n as u32,1,1),256,0;output.w,output.k/256,output.n);
    }
    let pos_buf=hip.alloc(x.limit*4)?;
    hip.copy_h2d_sync(pos_buf.ptr(),&(0..x.limit as u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>())?;
    let logits=hip.alloc(vocab*4)?;

    if server && std::env::var("QWEN_SAMPLE_CHECK").as_deref()==Ok("1") {
        Sampler::check_full(vocab,|bytes,params|{
            hip.copy_h2d_sync(logits.ptr(),bytes)?;
            o.sample_gpu(&av,logits.ptr(),vocab,params)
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
                let id=o.sample_gpu(&av,logits.ptr(),vocab,params)?;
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
    let mut spec_buf=[0u8;1024+8192+4];
    let mut rows=Vec::new();
    let mut bytes=Vec::new();
    let all_q8_hc=layers.iter().all(|l| [&l.attn,&l.ffn].iter().all(|a|a.down.fmt==8 && matches!(a.up.fmt,8|14)));
    let width=cfg.prefill_width(&caps,server,all_q8_hc)?;
    let batch=if width>1 && max_pos>2{
        if !all_q8_hc{
            return Err("batch HC requires Q8_0".into())
        }
        let wave=cfg.wide_auto || std::env::var("QWEN4_PREFILL_V2").as_deref()==Ok("1");
        eprintln!("qwen4_prefill width={width} wave32={wave} auto={}",cfg.wide_auto);
        let moe_width=if cfg.use_wide {
            crate::autoconfig::q4_moe_width(cfg.wide_auto,std::env::var("QWEN4_MOE_GROUPED").ok().as_deref())
        }else{0};
        eprintln!("qwen4_moe grouped={moe_width} min=64");
        let mut b = batch::Batch::new(&hip,&x,width,stride,cfg.fast,wave,moe_width,cfg.wide_auto,cfg.use_wide && cfg.xtx)?;
        if vision_encoder.is_some() {
            b.enable_vision_funcs(o.funcs["hc_embed_f32"], o.funcs["qwen_gqa_qknorm_mrope_kv"]);
        }
        Some(b)
    }else{None};
    let gpu=PleGpu::new(&hip,t,ple.sizes.len()*if dflash_path.is_some(){width.max(8)}else if use_mtp{width.max(4)}else{width})?;
    // Keep the single launch for short histories. Reuse one FP32 score
    // buffer across all attention layers and positions on this stream.

    let parallel=cfg.parallel;
    let attention=if parallel && max_pos>SPLIT_AFTER {
        Some(hip.alloc(x.heads*(if compact_sparse{2056}else{x.limit})*4)?)
    }else{None};
    let (coarse,detail,profile)=(cfg.coarse,cfg.detail,cfg.profile);
    let mut events=if profile{Some(PrefillEvents::new(&hip.api,hip.stream,if detail{48*x.layers+16}else{28*x.layers+8})?)}else{None};
    let mode=cfg.ple_mode.clone();
    let bench=cfg.ple_bench;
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
    crate::startup::add("weight_transfer_ms",weights_at.elapsed());
    let mtp_start=Instant::now();
    let draft=if use_mtp{Some(crate::startup::draft(||mtp::Draft::load(&mut trunk,&hip,&x))?)}else{None};
    let mut dflash_draft=if let Some(ref p)=dflash_path {
        let df=crate::startup::draft(||dflash::Qwen4Draft::load(&hip, m, p, x.layers, width.max(64)))?;
        crate::startup::add("draft_load_ms",mtp_start.elapsed());
        crate::startup::set("dflash2",true);
        Some(df)
    }else{None};
    let snapshot = if cfg.prefix_cache {
        let mut buffers = vec![&pl.history];
        for layer in &layers {
            if let Mixer::Delta { history, state, .. } = &layer.mix {
                buffers.extend([history, state]);
            }
        }
        if let Some(a)=&draft { buffers.push(&a.hc_carry); }
        Some(Snapshot::new(&hip, buffers)?)
    } else { None };
    let kv_regions = if cfg.prefix_cache {
        let kv_row_bytes = x.kv * x.hd * 2;
        let mut regions = Vec::new();
        for layer in &layers {
            if let Mixer::Attn { index, kc, vc, .. } = &layer.mix {
                regions.push(KvRegion { buf: kc, bytes_per_unit: kv_row_bytes, unit_div: 1 });
                regions.push(KvRegion { buf: vc, bytes_per_unit: kv_row_bytes, unit_div: 1 });
                if let Some(idx) = index {
                    regions.push(KvRegion { buf: &idx.raw, bytes_per_unit: 128 * 2, unit_div: 1 });
                    regions.push(KvRegion { buf: &idx.pool, bytes_per_unit: 128 * 2, unit_div: 4 });
                }
            }
        }
        if let Some(a) = &draft {
            if let Mixer::Attn { index, kc, vc, .. } = &a.block.mix {
                regions.push(KvRegion { buf: kc, bytes_per_unit: kv_row_bytes, unit_div: 1 });
                regions.push(KvRegion { buf: vc, bytes_per_unit: kv_row_bytes, unit_div: 1 });
                if let Some(idx) = index {
                    regions.push(KvRegion { buf: &idx.raw, bytes_per_unit: 128 * 2, unit_div: 1 });
                    regions.push(KvRegion { buf: &idx.pool, bytes_per_unit: 128 * 2, unit_div: 4 });
                }
            }
        }
        regions
    } else {
        Vec::new()
    };
    let fast_wmma_tag = std::env::var("QWEN4_PREFILL_FAST_WMMA").as_deref() == Ok("1");
    let disk_cache = if cfg.prefix_cache && !kv_regions.is_empty() {
        let mode_tag = format!(
            "fast={}|mtp={}|df={}|kv={}|snap={}",
            fast_wmma_tag,
            use_mtp,
            dflash_path.is_some(),
            kv_regions.len(),
            snapshot.as_ref().map_or(0, Snapshot::total_bytes)
        );
        let fp = crate::kv_disk_cache::compute_fingerprint("qwen4exp", paths, dflash_path.as_deref(), &mode_tag);
        crate::kv_disk_cache::KvDiskCache::from_env(fp)
    } else {
        None
    };
    let mut prefix = PrefixPool::from_env_with_disk(cfg.prefix_cache, disk_cache);
    if cfg.prefix_cache && !kv_regions.is_empty() {
        eprintln!(
            "Qwen4 prefix pool slots={} ram_budget={} MiB kv_regions={}",
            prefix.max_slots(),
            prefix.ram_budget_mib(),
            kv_regions.len()
        );
    }
    let mut valid=0usize;
    let (verify_fast,calibrated)=(cfg.verify_fast,cfg.calibrated);
    let adaptive=cfg.adaptive_requested && width>=192 && batch.is_some();
    let verify=if let Some(df)=&mut dflash_draft{
        eprintln!("Qwen4 DFlash2 verifier width={} verify_fast={verify_fast}",df.block);
        let mut b=batch::Batch::verifier(&hip,&x,df.block,stride,&layers,&pl,
            verify_fast,decode_bw,batch.as_ref())?;
        if vision_encoder.is_some() {
            b.enable_vision_funcs(o.funcs["hc_embed_f32"], o.funcs["qwen_gqa_qknorm_mrope_kv"]);
        }
        // Pre-capture DFlash 2 propose HIP Graphs once at load so request #1 pays 0 ms capture overhead.
        df.warmup_graphs(&hip, &b, embed, embed_fmt, output)?;
        Some(b)
    }else if let Some(a)=&draft{
        eprintln!("Qwen4 MTP verify_fast={verify_fast} calibrated={calibrated} adaptive={adaptive}");
        for l in &layers{
            if [&l.attn,&l.ffn].iter().any(|h|h.down.fmt!=8 || !matches!(h.up.fmt,8|14)){
                return Err("NextN verification requires Q8/Q6 HC".into())
            }
        }
        let b=batch::Batch::verifier(&hip,&x,if adaptive{4}else{a.width},stride,&layers,&pl,
            verify_fast,decode_bw,batch.as_ref().filter(|_|adaptive))?;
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
    let mut graphs=decode_graph::Graphs::new(&hip);
    let mut calls=0usize;
    let mut encode_fn = |rgb: &crate::vision::image::RgbImage| -> Result<crate::vision::qwen3vl::EncodedImage> {
        let vis = vision_encoder.as_ref().ok_or("Qwen4 vision mmproj not loaded")?;
        vis.encode_on_hip(&hip, rgb).map_err(|e| std::io::Error::other(e.to_string()).into())
    };
    let mut generate_fn = |mut history:Vec<u32>,checkpoint:Option<usize>,mm:Option<MultimodalInput<'_>>,count:usize,sampler:&mut Sampler,emit:&mut dyn FnMut(Option<usize>)->Result<bool>| {
    let n=history.len();
    if n==0 || count==0 || count>max_pos || n+count-1>max_pos || history.iter().any(|&i|i as usize>=vocab){
        return Err("invalid IDs or length beyond all-visible QSA range".into())
    }
    let is_mm = mm.is_some();
    let mm_key = mm.as_ref().map_or(0u64, |m| m.mm_key);
    let builds=graphs.builds.len();
    let launches=graphs.launches;
    let trial=calls;
    calls+=1;
    let request_start = Instant::now();
    let cache_n = prefix.begin_mm(&history, mm_key, &hip, snapshot.as_ref(), &kv_regions, dflash_draft.as_mut().map(dflash::Qwen4Draft::ring_state))?;
    if cache_n==0 {
        if let Some(a)=&draft { a.hc_carry.zero_async(hip.stream)?; }
        if let Some(df)=&mut dflash_draft { df.reset(); }
    }
    if (trial!=0 || is_mm) && cache_n==0 {
        pl.history.zero_async(hip.stream)?;
        for l in &layers {
            if let Mixer::Delta{history,state,..}=&l.mix {
                history.zero_async(hip.stream)?;
                state.zero_async(hip.stream)?;
            }
            // Causal attention overwrites KV at the current position before reading it.
        }
    }
    valid=cache_n;
    let spec_sample=!is_mm && !sampler.greedy() && sampler.use_nucleus() && decode_bw&BW_DENSE!=0 && output.fmt==14 && o.funcs.contains_key("d2_gpu_sample_pass1") && std::env::var("QWEN4_MTP_SAMPLE").as_deref()!=Ok("0");
    let enabled=!is_mm && use_mtp && (sampler.greedy() || spec_sample) && hc_fused && moe_wave;
    let recover=std::env::var("QWEN4_MTP_FALLBACK").as_deref()!=Ok("0");
    let oracle=std::env::var("QWEN4_MTP_ORACLE").ok().filter(|_|!server && enabled)
        .map(|s|s.split(',').map(str::parse::<u32>).collect::<std::result::Result<Vec<_>,_>>()).transpose()?;
    if oracle.as_ref().is_some_and(|ids|ids.iter().any(|&id|id as usize>=vocab)){return Err("bad oracle IDs".into())}
    let mut draft_trace=std::env::var_os("QWEN4_MTP_TRACE").filter(|_|!server && enabled).map(std::fs::File::create).transpose()?;
    let (mut rounds,mut accepts,mut proposals,mut restores)=(0usize,0usize,0usize,0usize);
    let (mut draft_ms,mut verify_ms,mut catchup_ms,mut base_ms)=(0.,0.,0.,0.);
    let mut policy=mtp::Adaptive::from_env();
    let use_prompt_lookup=std::env::var("QWEN4_PROMPT_LOOKUP").as_deref()!=Ok("0");
    let mut pl_cooldown=0usize;
    let (mut df_rounds,mut df_accepts,mut df_proposals,mut df_restores,mut df_pl_hits)=(0usize,0usize,0usize,0usize,0usize);
    let (mut df_draft_ms,mut df_verify_ms,mut df_inject_ms)=(0.,0.,0.);
    let df_adaptive = std::env::var("QWEN4_DFLASH_ADAPTIVE").as_deref() != Ok("0");
    let df_cost_width = std::env::var("QWEN4_DFLASH_COST_WIDTH").as_deref() == Ok("1");
    let df_use_pl = std::env::var("QWEN4_DFLASH_PL").as_deref() == Ok("1");
    let df_trace = std::env::var("QWEN4_DFLASH_TRACE").as_deref() == Ok("1");
    let df_policy = DflashPolicy::from_env();
    let df_spec_sample = spec_sample && std::env::var("QWEN4_DFLASH_SAMPLE").as_deref() != Ok("0");
    let df_max_override: Option<usize> = std::env::var("QWEN4_DFLASH_VERIFY_MAX").ok().and_then(|s| s.parse().ok());
    let (mut df_ewma_hits, mut df_ewma_trials) = (0.0f64, 0.0f64);
    let mut df_last_keep = 0usize;
    let mut df_last_m = 0usize;
    let mut df_full_streak = 0usize;
    let mut df_cost_ms = DFLASH_COST_PRIOR_MS;
    let mut df_cost_seen = [false; 4];
    let mut df_w_counts = [0usize; 4];
    let (mut df_w4_rounds, mut df_w8_rounds) = (0usize, 0usize);
    let mut df_mm_fallback = false;
    let mut widths=[0usize;3];
    let mut kept=[[0usize;4];3];
    let mut recovered=false;
    let mut catchup_rows=0;
    let mut initial_ms=0.;
    let scalar_history=!server && std::env::var("QWEN4_MTP_SCALAR_HISTORY").as_deref()==Ok("1");
    let mut sums=[BTreeMap::<&str,f64>::new(),BTreeMap::new()];

    hip.sync()?;
    // Raw FP32 checkpoint rows for verification without layer callbacks.
    if !server && dflash_draft.is_some() && std::env::var_os("QWEN4_LOGITS").is_some()
        && !cfg!(feature="qwen4-logits-test") {
        return Err("DFlash 2 logits require the qwen4-logits-test build (tools/test_qwen4_logits.ps1)".into());
    }
    let mut output_rows=std::env::var_os("QWEN4_LOGITS").filter(|_|!server).map(|path|{
        if std::env::var_os("QWEN4_TEST_CASES").is_some(){
            std::fs::File::create(PathBuf::from(path).join(format!("{trial}.bin")))
        }else{std::fs::File::create(path)}
    }).transpose()?;
    let audit=std::env::var_os("QWEN4_LAYER_AUDIT").filter(|_|!server).map(std::path::PathBuf::from);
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
    let snap_at = checkpoint
        .filter(|&c| c > 0 && c < n && c >= cache_n)
        .unwrap_or(n - 1);
    let batch_stop = snap_at;
    let mm_snap_pos = mm
        .as_ref()
        .map(|m| m.vision_end_pos)
        .filter(|&v| v > 0 && v < n - 1);
    let mut mm_snapped = mm_snap_pos.is_some_and(|v| v <= cache_n);
    let (mm_emb_buf, mm_pos_buf, mm_verify_pos_buf, mm_embed_map) = if let Some(mm_in) = &mm {
        let emb_buf = hip.alloc(d * 4)?;
        let pos_buf_3d = hip.alloc(16)?;
        let verify_pos_3d = hip.alloc(16 * 16)?;
        let mut map = std::collections::HashMap::with_capacity(mm_in.embeds.len());
        for &(p, slice) in mm_in.embeds {
            map.insert(p, slice);
        }
        (Some(emb_buf), Some(pos_buf_3d), Some(verify_pos_3d), map)
    } else {
        (None, None, None, std::collections::HashMap::new())
    };
    if let Some(b)=batch.as_ref().filter(|_|trace.is_none()) {
        while cursor+2<=batch_stop {
            let mut end=(cursor+b.width).min(batch_stop);
            if let Some(v) = mm_snap_pos {
                if !mm_snapped && cursor < v && end > v {
                    end = v;
                }
            }
            if end - cursor < 2 {
                break;
            }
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
            if let Some(mm_in) = &mm {
                let chunk_len = end - cursor;
                let p3_slice = &mm_in.pos_3d[cursor..end];
                let d_p3 = hip.alloc(chunk_len * 16)?;
                let p3_bytes = unsafe { std::slice::from_raw_parts(p3_slice.as_ptr().cast::<u8>(), chunk_len * 16) };
                hip.copy_h2d_sync(d_p3.ptr(), p3_bytes)?;
                let mut chunk_embeds: Vec<(usize, &[f32])> = Vec::new();
                for p in cursor..end {
                    if let Some(&slice) = mm_embed_map.get(&p) {
                        chunk_embeds.push((p - cursor, slice));
                    }
                }
                let df_win_start = dflash_draft.as_ref().map_or(usize::MAX, |df| n.saturating_sub(df.window));
                let df_tap_count = if end > df_win_start { end - cursor.max(df_win_start) } else { 0 };
                let df_tap_skip = cursor.max(df_win_start).saturating_sub(cursor);
                let bmm = batch::BatchMultimodal { embeds: &chunk_embeds, pos_3d: d_p3.ptr(), freq_base };
                {
                    let tap_sink = dflash_draft.as_ref().filter(|_| df_tap_count > 0).map(|df| df.tap_sink(df_tap_skip, df_tap_count));
                    b.run_mm(&layers,&pl,embed,embed_fmt,&history[cursor..end],features,cursor,pos_buf.offset(cursor*4),&mut events,tap_sink.as_ref(),&bmm)?;
                }
                hip.sync()?;
                if df_tap_count > 0 {
                    if let Some(df) = &mut dflash_draft {
                        let t0 = Instant::now();
                        df.inject(&hip, df_tap_count)?;
                        df_inject_ms += t0.elapsed().as_secs_f64() * 1000.;
                    }
                }
                if let Some(v) = mm_snap_pos {
                    if !mm_snapped && end == v {
                        if let Some(saved) = &snapshot { saved.transfer(&hip, false)?; }
                        mm_snapped = true;
                    }
                }
            } else {
                let df_win_start = dflash_draft.as_ref().map_or(usize::MAX, |df| n.saturating_sub(df.window));
                let df_tap_count = if end > df_win_start { end - cursor.max(df_win_start) } else { 0 };
                let df_tap_skip = cursor.max(df_win_start).saturating_sub(cursor);
                {
                    let tap_sink = dflash_draft.as_ref().filter(|_| df_tap_count > 0).map(|df| df.tap_sink(df_tap_skip, df_tap_count));
                    b.run(&layers,&pl,embed,embed_fmt,&history[cursor..end],features,cursor,pos_buf.offset(cursor*4),&mut events,audit.as_deref(),false,false,tap_sink.as_ref())?;
                }
                if df_tap_count > 0 {
                    if let Some(df) = &mut dflash_draft {
                        let t0 = Instant::now();
                        df.inject(&hip, df_tap_count)?;
                        df_inject_ms += t0.elapsed().as_secs_f64() * 1000.;
                    }
                }
                if let (Some(a),Some(v))=(&draft,&verify){
                    if !scalar_history && draft_trace.is_none() {
                        v.history_chunk(a,embed,embed_fmt,&history[cursor..end],b.residual(),cursor,&pos_buf)?;
                        valid=end;
                    }else{
                        for p in cursor..end {
                            let hc_ptr=if p==cursor{a.hc_carry.ptr()}else{b.residual().wrapping_byte_add((p-cursor-1)*h*4)};
                            a.step(v,false,&o,&arena,stride,embed,embed_fmt,output,&pos_buf,attention.as_ref(),p,history[p],
                                hc_ptr,logits.ptr(),&mut host,false,if p<2{draft_trace.as_mut()}else{None})?;
                        }
                        mtp::copy(&hip,a.hc_carry.ptr(),b.residual().wrapping_byte_add((end-cursor-1)*h*4),h*4)?;
                        valid=end;
                    }
                }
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
    let skipped=recover && enabled && mtp::skip(n.saturating_sub(valid),count);
    let mut capture_cost=0.;
    let mut tracker=mtp::RecoveryTracker::default();
    let mut next=cursor;
    let mut baseline_steps=0;
    let df_mm_ok = std::env::var("QWEN4_DFLASH_MM").as_deref() != Ok("0");
    'decode: for pos in cursor..n+count-1{
        if pos<next{continue}
        if let Some(df)=dflash_draft.as_mut().filter(|_|(!is_mm || (df_mm_ok && !df_mm_fallback)) && (sampler.greedy() || df_spec_sample) && pos>=n && n+count-1-pos>=2) {
            let b=verify.as_ref().unwrap();
            let target_w = if let Some(ov) = df_max_override {
                ov.clamp(2, df.block)
            } else if df_adaptive && df_cost_width && df_rounds >= 1 && df_ewma_trials >= 1.0 {
                let p_hat = df_ewma_hits / df_ewma_trials;
                if is_mm && df_rounds >= 4 && p_hat < 0.48 {
                    df_mm_fallback = true;
                    3
                } else {
                    dflash_cost_width(p_hat, &df_cost_ms, df.block)
                }
            } else if df_adaptive {
                if is_mm && df_rounds >= 4 && df_ewma_trials >= 2.0 && (df_ewma_hits / df_ewma_trials) < 0.48 {
                    df_mm_fallback = true;
                    3
                } else if is_mm && df_rounds < 2 {
                    4
                } else {
                    df_policy.select(df_rounds, df_ewma_hits, df_ewma_trials, df_last_m, df_last_keep, df_full_streak, df.block)
                }
            } else if is_mm {
                4
            } else {
                df.block
            };
            let rem = n + count - 1 - pos;
            let max_rem = if rem >= target_w { target_w } else if rem >= 4 { 4 } else { rem };
            let t_draft = Instant::now();
            let mut inputs = vec![history[pos]];
            let lookup_slice = if df_use_pl && !df_spec_sample && pl_cooldown==0 && max_rem>=2 {
                let want = dflash_pl_want(max_rem);
                mtp::prompt_lookup(&history, want).filter(|s| s.len() >= 5 || s.len() + 1 >= max_rem)
            } else { None };
            let lookup_used = lookup_slice.is_some();
            if let Some(s) = lookup_slice {
                inputs.extend_from_slice(&s[..s.len().min(max_rem - 1)]);
                df_pl_hits += 1;
            } else {
                let prop = df.propose(&hip, b, embed, embed_fmt, output, history[pos], max_rem - 1, events.as_mut())?;
                inputs.extend_from_slice(&prop[..(max_rem - 1).min(prop.len())]);
            }
            let round_draft_ms = t_draft.elapsed().as_secs_f64() * 1000.;
            df_draft_ms += round_draft_ms;
            let m = inputs.len();
            if m <= 4 { df_w4_rounds += 1; } else { df_w8_rounds += 1; }
            if let Some(slot) = dflash_width_slot(m) { df_w_counts[slot] += 1; }
            let t_verify = Instant::now();
            let mut staged = history.clone();
            staged.extend_from_slice(&inputs[1..]);
            bytes.clear();
            for j in pos..pos+m {
                gather_ple_rows(&ple, t.row_bytes, data, &staged, j, staged[j], &mut rows, &mut bytes);
            }
            let out_all = b.scratch_logits();
            // Multi-width verify HIP Graph (m=2,3,4,8); requires PinnedBox async I/O in dflash.rs
            // to avoid WDDM command-ring stalls. Controlled by QWEN4_VERIFY_GRAPH=0 or
            // QWEN4_DFLASH_VERIFY_GRAPH=0.
            let df_capture = std::env::var("QWEN4_DFLASH_VERIFY_GRAPH").as_deref() != Ok("0")
                && multi_verify_graph
                && !is_mm
                && !df_spec_sample
                && matches!(m, 2 | 3 | 4 | 8)
                && !(o.compact_sparse && pos + m >= FIRST_SPARSE)
                && count >= 16
                && !profile
                && trace.is_none()
                && audit.is_none();
            let df_hc_add_fuse = phase20_flag(&hip, "QWEN4_P20_HC_ADD_FUSE")
                && decode_bw & BW_DENSE != 0;
            #[cfg(feature="qwen4-logits-test")]
            if output_rows.is_some() && (!matches!(m,2|3|4|8) || df_spec_sample
                || decode_bw & BW_DENSE == 0 || output.fmt != 14 || output.k != 2048
                || std::env::var("QWEN4_HEAD_ARGMAX_FUSED").as_deref() == Ok("0")) {
                return Err("audit requires the greedy fused Q6 head".into());
            }
            let run_df_heads = |greedy: bool| -> Result<bool> {
                if matches!(m, 2 | 3 | 4 | 8) && decode_bw & BW_DENSE != 0 && output.fmt == 14 {
                    if !b.dflash_head_hc(&head, av.up, m)? {
                        let q8_bytes = (d / 32) * 40;
                        for j in 0..m {
                            o.hc(b.residual().wrapping_byte_add(j * h * 4), &head)?;
                            mtp::copy(&hip, av.up.wrapping_byte_add(j * q8_bytes), av.packed, q8_bytes)?;
                        }
                    }
                    if greedy && b.dflash_q6_argmax(output, av.up, m, vocab)? {
                        return Ok(true);
                    }
                    if m == 8 {
                        go!(o, "q4_bw_q6_m8", (grid(output.n, 4).0, 1, 1), 128, 0;
                            output.w, av.up, out_all, output.k, output.n);
                    } else if m == 2 {
                        let q8_bytes = (d / 32) * 40;
                        let rp = o.funcs.contains_key("q4_bw_q6_rp_m2");
                        let kname = if rp { "q4_bw_q6_rp_m2" } else { "q4_bw_q6_m2" };
                        let lp1 = out_all.wrapping_byte_add(vocab * 4);
                        go!(o, kname, (grid(output.n, 4).0, 1, 1), 128, 0;
                            output.w, av.up, av.up.wrapping_byte_add(q8_bytes), out_all, lp1, output.k, output.n);
                    } else {
                        let rp = o.funcs.contains_key("q4_bw_q6_rp_m4");
                        let kname = match (rp, m) {
                            (true, 3) => "q4_bw_q6_rp_m3",
                            (true, _) => "q4_bw_q6_rp_m4",
                            (false, 3) => "q4_bw_q6_m3",
                            _ => "q4_bw_q6_m4",
                        };
                        go!(o, kname, (grid(output.n, 4).0, 1, 1), 128, 0;
                            output.w, av.up, out_all, output.k, output.n);
                    }
                } else {
                    for j in 0..m {
                        o.hc(b.residual().wrapping_byte_add(j * h * 4), &head)?;
                        o.dense(output, av.packed, out_all.wrapping_byte_add(j * vocab * 4))?;
                    }
                }
                Ok(false)
            };
            if df_capture {
                let sink = df.tap_sink(0, m);
                graphs.run_tagged(1, true, true, pos, &inputs, &bytes, &gpu, |step, features| {
                    b.run(&layers, &pl, embed, embed_fmt, &inputs, features, pos, step.unwrap_or_else(|| pos_buf.offset(pos * 4)), &mut None, None, step.is_some(), df_hc_add_fuse, Some(&sink))?;
                    if !run_df_heads(true)? {
                        for j in 0..m {
                            b.reduce(out_all.wrapping_byte_add(j * vocab * 4), vocab, j)?;
                        }
                    }
                    Ok(())
                })?;
            } else {
                if let Some(ev) = &mut events { ev.restart()?; }
                let features = gpu.upload(&bytes)?;
                {
                    let sink = df.tap_sink(0, m);
                    if let Some(mm_in) = &mm {
                        let vp = mm_verify_pos_buf.as_ref().unwrap();
                        let mut p3_v = Vec::with_capacity(m);
                        for j in 0..m {
                            let p = (pos + j) as i32;
                            let rp = p - mm_in.mrope_delta;
                            p3_v.push([p, rp, rp, rp]);
                        }
                        let p3_bytes = unsafe { std::slice::from_raw_parts(p3_v.as_ptr().cast::<u8>(), m * 16) };
                        hip.copy_h2d_sync(vp.ptr(), p3_bytes)?;
                        let bmm = batch::BatchMultimodal { embeds: &[], pos_3d: vp.ptr(), freq_base };
                        b.run_mm(&layers, &pl, embed, embed_fmt, &inputs, features, pos, pos_buf.offset(pos*4), &mut events, Some(&sink), &bmm)?;
                    } else {
                        b.run(&layers, &pl, embed, embed_fmt, &inputs, features, pos, pos_buf.offset(pos*4), &mut events, None, false, df_hc_add_fuse, Some(&sink))?;
                    }
                }
                let fused_argmax = run_df_heads(!df_spec_sample)?;
                if let Some(ev) = &mut events { ev.mark("df_heads")?; }
                if !df_spec_sample && !fused_argmax {
                    for j in 0..m {
                        b.reduce(out_all.wrapping_byte_add(j * vocab * 4), vocab, j)?;
                    }
                    if let Some(ev) = &mut events { ev.mark("df_reduce")?; }
                }
            }
            let (out_tokens, keep) = if df_spec_sample {
                let mut accepted_toks = Vec::with_capacity(m);
                let ctrl = av.down;
                let groups = ctrl.wrapping_byte_add(32);
                let mass = ctrl.wrapping_byte_add(1056);
                let top = ctrl.wrapping_byte_add(2080);
                let maximum = ctrl.wrapping_byte_add(10272);
                let mut params = [0u8; 24];
                params[8..16].copy_from_slice(&sampler.temperature().to_le_bytes());
                hip.copy_h2d_sync(ctrl, &params)?;
                for j in 0..m {
                    let lp = out_all.wrapping_byte_add(j * vocab * 4);
                    go!(&o, "qwen_sample_groups", (128, 1, 1), 256, 0; lp, vocab, groups);
                    go!(&o, "d2_gpu_sample_pass1", (128, 1, 1), 256, 0;
                        groups, 128, lp, vocab, ctrl, mass, top, maximum);
                    hip.copy_d2h_sync(&mut spec_buf, mass)?;
                    let dist = if let Some(d_sparse) = sampler.certified_nucleus(&spec_buf, vocab)? {
                        d_sparse
                    } else {
                        hip.copy_d2h_sync(&mut host, lp)?;
                        sampler.full_distribution(&host)?
                    };
                    if j + 1 < m {
                        let (tok, ok) = sampler.verify_exact_proposal_sparse(&dist, inputs[j + 1] as usize);
                        accepted_toks.push(tok);
                        if !ok || tok as u64 == ple.eos || ends.contains(&(tok as usize)) {
                            break;
                        }
                    } else {
                        let bonus = sampler.sample_sparse(&dist) as u32;
                        accepted_toks.push(bonus);
                    }
                }
                let k = accepted_toks.len();
                (accepted_toks, k)
            } else {
                let ids = b.read_ids(m, vocab)?;
                let mut k = mtp::accepted(&inputs, &ids[..m]) + 1;
                if let Some(end) = ids[..k].iter().position(|&v| v as u64 == ple.eos || ends.contains(&(v as usize))) {
                    k = end + 1;
                }
                (ids[..k].to_vec(), k)
            };
            // Read only committed rows, outside graph capture, before rollback.
            #[cfg(feature="qwen4-logits-test")]
            if let Some(file) = output_rows.as_mut() {
                use std::io::Write;
                for j in 0..keep {
                    hip.copy_d2h_sync(&mut host, b.audit_logits().wrapping_byte_add(j*vocab*4))?;
                    file.write_all(&host)?;
                }
                eprintln!("AUD pos={pos} width={m} keep={keep} graph={df_capture}");
            }
            if keep < m {
                b.restore(&layers, &pl, pos, m, keep)?;
                df_restores += 1;
                if let Some(ev) = &mut events { ev.mark("df_restore")?; }
            }
            if let Some(ev) = &events {
                for (label, ms) in ev.totals()? { *sums[1].entry(label).or_default() += f64::from(ms); }
            }
            let round_verify_ms = t_verify.elapsed().as_secs_f64() * 1000.;
            df_verify_ms += round_verify_ms;
            let t_inj = Instant::now();
            df.inject(&hip, keep)?;
            let round_inject_ms = t_inj.elapsed().as_secs_f64() * 1000.;
            df_inject_ms += round_inject_ms;
            if lookup_used {
                if keep == 1 { pl_cooldown = 2; }
            } else {
                if pl_cooldown > 0 { pl_cooldown -= 1; }
                let hits = (keep - 1) as f64;
                let trials = if keep < m { keep as f64 } else { (m - 1) as f64 };
                df_ewma_hits = df_ewma_hits * df_policy.decay + hits;
                df_ewma_trials = df_ewma_trials * df_policy.decay + trials;
                if keep == m { df_full_streak += 1; } else { df_full_streak = 0; }
                df_last_m = m;
                df_last_keep = keep;
                dflash_update_cost(&mut df_cost_ms, &mut df_cost_seen, m, round_draft_ms + round_verify_ms + round_inject_ms);
            }
            if df_trace {
                eprintln!("DF_RD pos={pos} m={m} keep={keep} rd_ms={:.2}", round_draft_ms + round_verify_ms + round_inject_ms);
            }
            df_rounds += 1;
            df_proposals += m - 1;
            df_accepts += keep - 1;
            for &token in &out_tokens[..keep] {
                history.push(token);
                if !emit(Some(token as usize))? { finish = "cancelled"; break 'decode }
                if token as u64 == ple.eos || ends.contains(&(token as usize)) { finish = "eog"; break 'decode }
            }
            next = pos + keep;
            continue;
        }
        let mut single=None;
        if let Some(a)=draft.as_ref().filter(|_|enabled && !skipped && !recovered && (!recover || baseline_steps>=3) && pos>=n && n+count-1-pos>=2){
            let b=verify.as_ref().unwrap();
            let begin=Instant::now();
            let mut inputs=vec![history[pos]];
            let mut draft_dist=Vec::new();
            let max_rem = (n+count-1-pos).min(4);
            let lookup_slice = if use_prompt_lookup && pl_cooldown==0 && !spec_sample && oracle.is_none() && draft_trace.is_none() && max_rem>=2 {
                mtp::prompt_lookup(&history, max_rem-1)
            } else { None };
            let lookup_used = lookup_slice.is_some();
            if let Some(s)=lookup_slice {
                inputs.extend_from_slice(s);
            }
            if !lookup_used || pos-valid >= 60 {
                let missing=pos-valid;
                catchup_rows+=missing;
                if valid<pos{
                    if server && !emit(None)?{finish="cancelled";hip.sync()?;break 'decode}
                    if scalar_history || (valid<2 && draft_trace.is_some()){
                        for p in valid..pos {
                            a.step(b,false,&o,&arena,stride,embed,embed_fmt,output,&pos_buf,attention.as_ref(),p,history[p],
                                a.hc_stage.offset((p-valid)*h*4),logits.ptr(),&mut host,false,if p<2{draft_trace.as_mut()}else{None})?;
                        }
                    }else{
                        b.history(a,embed,embed_fmt,&history[valid..pos],a.hc_stage.ptr(),valid,pos_buf.offset(valid*4))?;
                    }
                    valid=pos;
                }
                if missing>0{
                    if rounds==0{
                        hip.sync()?;
                        initial_ms=begin.elapsed().as_secs_f64()*1000.;
                        catchup_ms+=initial_ms;
                    }else{
                        catchup_ms+=begin.elapsed().as_secs_f64()*1000.;
                    }
                }
            }
            let start_round=Instant::now();
            let m=if lookup_used { inputs.len() } else if spec_sample {2} else {(if adaptive{policy.width()}else{a.width}).min(n+count-1-pos)};
            // Reuse the idle Down workspace. Keep both verification logits
            // intact while reading a contiguous mass/top-8/maximum summary.
            let mut extract_dist=|s:&Sampler,lptr:Ptr,host_tmp:&mut [u8]|->Result<Vec<(usize,f64)>>{
                let ctrl=av.down;
                let groups=ctrl.wrapping_byte_add(32);
                let mass=ctrl.wrapping_byte_add(1056);
                let top=ctrl.wrapping_byte_add(2080);
                let maximum=ctrl.wrapping_byte_add(10272);
                let mut params=[0u8;24];
                params[8..16].copy_from_slice(&s.temperature().to_le_bytes());
                hip.copy_h2d_sync(ctrl,&params)?;
                go!(&o,"qwen_sample_groups",(128,1,1),256,0;lptr,vocab,groups);
                go!(&o,"d2_gpu_sample_pass1",(128,1,1),256,0;
                    groups,128,lptr,vocab,ctrl,mass,top,maximum);
                hip.copy_d2h_sync(&mut spec_buf,mass)?;
                if let Some(dist) = s.certified_nucleus(&spec_buf,vocab)? {
                    return Ok(dist);
                }
                hip.copy_d2h_sync(host_tmp,lptr)?;
                s.full_distribution(host_tmp)
            };
            if !lookup_used {
                for j in 0..m-1{
                    let hidden=if j==0{a.hc_carry.ptr()}else{av.state};
                    let predicted=a.step(b,output_rows.is_some(),&o,&arena,stride,embed,embed_fmt,output,&pos_buf,attention.as_ref(),pos+j,inputs[j],
                        hidden,logits.ptr(),&mut host,true,if j==0 && pos<2{draft_trace.as_mut()}else{None})?;
                    if spec_sample {
                        draft_dist=extract_dist(sampler,logits.ptr(),&mut host)?;
                        inputs.push(sampler.sample_sparse(&draft_dist) as u32);
                    }else{
                        inputs.push(oracle.as_ref().and_then(|v|v.get(pos+j+1-n)).copied().unwrap_or(predicted));
                    }
                }
                // Chained rows used draft residuals. Only the first row used target HC.
                valid=pos+1;
            }
            let round_draft_ms=start_round.elapsed().as_secs_f64()*1000.;
            draft_ms+=round_draft_ms;
            let verifying=Instant::now();
            let mut staged=history.clone();
            staged.extend_from_slice(&inputs[1..]);
            bytes.clear();
            for j in pos..pos+m{
                gather_ple_rows(&ple,t.row_bytes,data,&staged,j,staged[j],&mut rows,&mut bytes);
            }
            let graph_m_ok = mtp_verify_graph && matches!(m, 2 | 3 | 4);
            let compact_safe = !(o.compact_sparse && pos + m >= FIRST_SPARSE);
            let capture = graph_m_ok && compact_safe && count >= 16 && !profile && trace.is_none() && audit.is_none();
            let mut saved=Vec::new();
            let mut heads=||->Result<()>{
                if (2..=4).contains(&m) && decode_bw&BW_DENSE!=0 && output.fmt==14 {
                    if m==2 {
                        o.hc(b.residual(),&head)?;
                        mtp::copy(&hip,av.up,av.packed,(d/32)*40)?;
                        o.hc(b.residual().wrapping_byte_add(h*4),&head)?;
                        let logits1=b.scratch_logits();
                        let kname=if o.funcs.contains_key("q4_bw_q6_rp_m2"){"q4_bw_q6_rp_m2"}else{"q4_bw_q6_m2"};
                        go!(o,kname,(grid(output.n,4).0,1,1),128,0;output.w,av.up,av.packed,logits.ptr(),logits1,output.k,output.n);
                        b.reduce(logits.ptr(),vocab,0)?;
                        b.reduce(logits1,vocab,1)?;
                        if output_rows.is_some(){
                            hip.sync()?;
                            hip.copy_d2h_sync(&mut host,logits.ptr())?;
                            saved.push(host.clone());
                            hip.copy_d2h_sync(&mut host,logits1)?;
                            saved.push(host.clone());
                        }
                    }else{
                        let q8_bytes=(d/32)*40;
                        for j in 0..m{
                            o.hc(b.residual().wrapping_byte_add(j*h*4),&head)?;
                            mtp::copy(&hip,av.up.wrapping_byte_add(j*q8_bytes),av.packed,q8_bytes)?;
                        }
                        let out_all=b.scratch_logits();
                        let rp=o.funcs.contains_key("q4_bw_q6_rp_m3");
                        let kname=match (rp,m) { (true,3)=>"q4_bw_q6_rp_m3", (true,_)=>"q4_bw_q6_rp_m4", (false,3)=>"q4_bw_q6_m3", _=>"q4_bw_q6_m4" };
                        go!(o,kname,(grid(output.n,4).0,1,1),128,0;output.w,av.up,out_all,output.k,output.n);
                        for j in 0..m{
                            let lp=out_all.wrapping_byte_add(j*vocab*4);
                            b.reduce(lp,vocab,j)?;
                            if output_rows.is_some(){
                                hip.sync()?;
                                hip.copy_d2h_sync(&mut host,lp)?;
                                saved.push(host.clone());
                            }
                        }
                    }
                    return Ok(())
                }
                for j in 0..m{
                    o.hc(b.residual().wrapping_byte_add(j*h*4),&head)?;
                    if output.fmt==14 && o.funcs.contains_key("q4_bw_q6_rp_wave1") {
                        go!(o,"q4_bw_q6_rp_wave1",(grid(output.n,4).0,1,1),128,0;output.w,av.packed,logits.ptr(),output.k,output.n);
                    }else{
                        o.dense(output,av.packed,logits.ptr())?;
                    }
                    b.reduce(logits.ptr(),vocab,j)?;
                    if let Some(_) = output_rows.as_ref(){
                        hip.sync()?;
                        hip.copy_d2h_sync(&mut host,logits.ptr())?;
                        saved.push(host.clone());
                    }
                }
                Ok(())
            };
            // Logit dumps need the same head scratch once per row. Keep their
            // synchronous copies outside capture; this mode is fixed per engine.
            let save_rows=output_rows.is_some();
            let before=graphs.builds.len();
            graphs.run(capture,true,pos,&inputs,&bytes,&gpu,|step,features|{
                b.run(&layers,&pl,embed,embed_fmt,&inputs,features,pos,step.unwrap_or_else(||pos_buf.offset(pos*4)),&mut None,None,step.is_some(),fused && m==2,None)?;
                if !save_rows {heads()?;}
                Ok(())
            })?;
            if save_rows {heads()?;}
            let build_ms=graphs.builds[before..].iter().map(|v|v.1).sum::<f64>();
            let (pred_vec, mut keep)=if spec_sample {
                let t0_dist=extract_dist(sampler,logits.ptr(),&mut host)?;
                let t1_dist=extract_dist(sampler,b.scratch_logits(),&mut host)?;
                let (t0,t1)=sampler.speculative_verify_dists(&draft_dist,inputs[1] as usize,&t0_dist,&t1_dist);
                if let Some(bonus)=t1 { (vec![t0,bonus],2usize) } else { (vec![t0,0],1usize) }
            }else{
                let ids=b.read_ids(m,vocab)?;
                for (j,row) in saved.iter().enumerate(){
                    if mtp::argmax(row)?!=ids[j]{return Err("verification argmax mismatch".into())}
                }
                let k=mtp::accepted(&inputs,&ids[..m])+1;
                (ids[..m].to_vec(),k)
            };
            let predicted=&pred_vec[..m];
            if let Some(end)=predicted[..keep].iter().position(|&v|v as u64==ple.eos||ends.contains(&(v as usize))){keep=end+1;}
            if keep<m{
                // Append-only KV and pooled keys above the cursor are never read before overwrite.
                b.restore(&layers,&pl,pos,m,keep)?;
                restores+=1;
            }
            if lookup_used {
                let base_off = (pos - valid) * h * 4;
                mtp::copy(&hip, a.hc_stage.offset(base_off), a.hc_carry.ptr(), h * 4)?;
                if keep > 1 {
                    mtp::copy(&hip, a.hc_stage.offset(base_off + h * 4), b.residual(), (keep - 1) * h * 4)?;
                }
                if keep == 1 { pl_cooldown = 2; }
            } else {
                if keep>1 {
                    mtp::copy(&hip,a.hc_stage.ptr(),b.residual(),(keep-1)*h*4)?;
                }
                if pl_cooldown > 0 { pl_cooldown -= 1; }
            }
            mtp::copy(&hip,a.hc_carry.ptr(),b.residual().wrapping_byte_add((keep-1)*h*4),h*4)?;
            capture_cost+=build_ms;
            let round_verify_ms=verifying.elapsed().as_secs_f64()*1000.;
            verify_ms+=round_verify_ms;
            rounds+=1; proposals+=m-1; accepts+=keep-1;
            widths[m-2]+=1;
            kept[m-2][keep-1]+=1;
            let round_ms=(round_draft_ms+round_verify_ms-build_ms).max(0.0);
            tracker.record(round_ms,keep-1);
            if adaptive && !lookup_used {policy.record_timed(m,keep,round_ms);}
            if recover {
                let cost=draft_ms+verify_ms-capture_cost+(catchup_ms-initial_ms);
                recovered=if calibrated{
                    tracker.should_fallback(base_ms/3.)
                }else{
                    mtp::fallback(if adaptive{2}else{a.width},rounds,accepts,cost,base_ms/3.)
                };
                if recovered && calibrated {
                    tracker.enter_fallback();
                }
            }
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

        if !is_mm && (pos==snap_at || pos+1==n) {
            if let (Some(a),Some(v))=(&draft,&verify) {
                if valid<pos {
                    if scalar_history || draft_trace.is_some() {
                        for p in valid..pos {
                            a.step(v,false,&o,&arena,stride,embed,embed_fmt,output,&pos_buf,attention.as_ref(),p,history[p],
                                a.hc_stage.offset((p-valid)*h*4),logits.ptr(),&mut host,false,if p<2{draft_trace.as_mut()}else{None})?;
                        }
                    }else{
                        v.history(a,embed,embed_fmt,&history[valid..pos],a.hc_stage.ptr(),valid,pos_buf.offset(valid*4))?;
                    }
                    valid=pos;
                }
            }
            if pos==snap_at {
                if let Some(saved) = &snapshot { saved.transfer(&hip,false)?; }
            }
        }
        let part=usize::from(pos>=n);
        let scalar=if pos>=n {decode_fast}else{0};
        let bw=if pos>=n {decode_bw}else{0};
        let id=history[pos];

        let sample_row=!coarse || pos>=n-1 || (pos<n-1 && (pos-cursor)%64==0);
        let mut events=events.as_mut().filter(|_|sample_row);
        let now=Instant::now();
        bytes.clear();
        gather_ple_rows(&ple,t.row_bytes,data,&history,pos,id,&mut rows,&mut bytes);
        let gathered=now.elapsed().as_secs_f64()*1000.;
        gather_ms[part]+=gathered;
        if bench {gather_us.push(gathered*1000.);}
        if let Some(ev)=&mut events{ev.restart()?;}
        let gpu_greedy=enabled && sampler.greedy() && output_rows.is_none();
        let local_top=scalar&4!=0 && sampler.greedy() && !enabled && output_rows.is_none();
        let capture=!is_mm && scalar_graph && pos>=n && count>=16 && sampler.greedy() && !profile && trace.is_none() && audit.is_none();
        let before=graphs.builds.len();
        let (embed_override, mrope_pos) = if let Some(mm_in) = &mm {
            let p3 = if pos < n {
                mm_in.pos_3d[pos]
            } else {
                let tp = (pos as i32) - mm_in.mrope_delta;
                [pos as i32, tp, tp, tp]
            };
            let pb = mm_pos_buf.as_ref().unwrap();
            let p3_bytes = unsafe { std::slice::from_raw_parts(p3.as_ptr().cast::<u8>(), 16) };
            hip.copy_h2d_sync(pb.ptr(), p3_bytes)?;
            let emb_ptr = if pos < n {
                if let Some(&slice) = mm_embed_map.get(&pos) {
                    let eb = mm_emb_buf.as_ref().unwrap();
                    let eb_bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 4) };
                    hip.copy_h2d_sync(eb.ptr(), eb_bytes)?;
                    Some(eb.ptr())
                } else { None }
            } else { None };
            (emb_ptr, Some((pb.ptr(), freq_base)))
        } else {
            (None, None)
        };
        let step_ctx=ScalarStep{
            layers:&layers,pl:&pl,embed,embed_fmt,head:&head,output,vocab,pos,n,id,
            scalar,bw,fuse:fused && pos>=n,moe_wave,coarse,local_top,gpu_greedy,
            pos_buf:&pos_buf,attention:attention.as_ref(),logits:&logits,
            verify:verify.as_ref(),audit:audit.as_deref(),trace_history,
            embed_override,mrope_pos,
        };
        let df_tap_scalar = dflash_draft.is_some() && !capture;
        graphs.run(capture,attention.is_some(),pos,&[id],&bytes,&gpu,|step,features|{
            let sink = dflash_draft.as_ref().filter(|_| df_tap_scalar).map(|df| df.tap_sink(0, 1));
            o.forward_scalar_step(&av,&step_ctx,step,features,&mut events,&mut trace,sink.as_ref())
        })?;
        if df_tap_scalar {
            if let Some(df) = &mut dflash_draft {
                let t0 = Instant::now();
                df.inject(&hip, 1)?;
                df_inject_ms += t0.elapsed().as_secs_f64() * 1000.;
            }
        }
        if !is_mm {
        if let (Some(a),Some(v))=(&draft,&verify){
            let off=(pos-valid)*h*4;
            mtp::copy(&hip,a.hc_stage.offset(off),a.hc_carry.ptr(),h*4)?;
            mtp::copy(&hip,a.hc_carry.ptr(),av.state,h*4)?;
            if pos+1-valid==64 {
                if scalar_history || draft_trace.is_some() {
                    for p in valid..pos+1 {
                        a.step(v,false,&o,&arena,stride,embed,embed_fmt,output,&pos_buf,attention.as_ref(),p,history[p],
                            a.hc_stage.offset((p-valid)*h*4),logits.ptr(),&mut host,false,if p<2{draft_trace.as_mut()}else{None})?;
                    }
                }else{
                    v.history(a,embed,embed_fmt,&history[valid..pos+1],a.hc_stage.ptr(),valid,pos_buf.offset(valid*4))?;
                }
                valid=pos+1;
            }
        }
        }
        if pos+1>=n{
            let token=pick_token(&o,&av,&logits,vocab,pos,gpu_greedy,local_top,verify.as_ref(),sampler,&mut host,&mut output_rows)?;
            history.push(token);
            if let Some(timer)=single{baseline_steps+=1;base_ms+=timer.elapsed().as_secs_f64()*1000.-graphs.builds[before..].iter().map(|v|v.1).sum::<f64>();}
            if recovered && calibrated && tracker.tick_scalar_step() {
                recovered=false;
            }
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
    let mut report=json!({"graph_builds":&graphs.builds[builds..],"graph_launches":[graphs.launches[0]-launches[0],graphs.launches[1]-launches[1]],"tiles":width>1 && std::env::var("QWEN4_PREFILL_TILES").as_deref()!=Ok("0"),"batch":width,"cache_n":cache_n,"prompt":n,"finish_reason":finish,"generated":&history[n..],"prompt_ms":prompt_ms,"decode_ms":decode_ms,
        "decode_steps":history.len()-n-1,"profile":profile,"moe_wave":moe_wave,"hc_fused":hc_fused,"parallel":parallel,"split_steps":if parallel{(history.len()-1).saturating_sub(SPLIT_AFTER)}else{0},"hip_ms":sums,"gather_ms":gather_ms,"trunk_bytes":total});
    if let Some(df)=&mut dflash_draft{
        let al = if df_rounds > 0 { (df_accepts + df_rounds) as f64 / df_rounds as f64 } else { 0.0 };
        report["dflash"]=json!({"block":df.block,"taps":df.taps,"rounds":df_rounds,"w4_rounds":df_w4_rounds,"w8_rounds":df_w8_rounds,
            "widths":df_w_counts,"cost_ms":df_cost_ms,"proposals":df_proposals,"accepted":df_accepts,"al":al,"draft_ms":df_draft_ms,"verify_ms":df_verify_ms,
            "inject_ms":df_inject_ms,"restores":df_restores,"pl_hits":df_pl_hits});
        if server {
            eprintln!("{}", json!({"event":"qwen4_dflash","stats":report["dflash"]}));
            if profile {
                eprintln!("{}", json!({"event":"qwen4_dflash_prof","verify_hip_ms":sums[1],"draft_hip_ms":df.take_profile()}));
            }
        }
    }
    if let Some(a)=&draft{
        report["mtp"]=json!({"enabled":enabled,"width":a.width,"mtp_load_ms":load_ms,"draft_ms":draft_ms,
            "verify_ms":verify_ms,"catchup_ms":catchup_ms,"accepted":accepts,"proposals":proposals,
            "rounds":rounds,"widths":widths,"kept":kept,"adaptive":adaptive,"verify_fast":verify_fast,"calibrated":calibrated,"replays":0,"restores":restores,"skipped":skipped,
            "catchup_rows":catchup_rows,"initial_ms":initial_ms,"scalar_history":scalar_history,"fallback":recovered,"base_ms":base_ms});
        if server{eprintln!("{}",json!({"event":"qwen4_mtp","stats":report["mtp"]}));}
    }
    if bench {
        report["ple"]=json!({"mode":mode,"trial":trial,"bytes":data.len(),"startup_ms":startup_ms,
            "preload_ms":preload_ms,"before":before,"ready":ready,"trial_before":trial_before,
            "after":sample()?,"gather_us":gather_us});
    }
    if snapshot.is_some() && finish!="cancelled" {
        if !is_mm {
            if let (Some(a),Some(v))=(&draft,&verify) {
                let end=history.len().saturating_sub(1);
                if valid<end {
                    v.history(a,embed,embed_fmt,&history[valid..end],a.hc_stage.ptr(),valid,pos_buf.offset(valid*4))?;
                    valid=end;
                }
            }
        }
        let pub_cp = if is_mm {
            if mm_snapped { mm_snap_pos.unwrap_or(0).saturating_add(1) } else { 1 }
        } else {
            snap_at + 1
        };
        prefix.publish_mm(&history, pub_cp, mm_key);
        let df_snap = dflash_draft.as_mut().map(|df| {
            let (r, l) = df.ring_state();
            (r, *l)
        });
        prefix.maybe_persist_active(&hip, snapshot.as_ref(), &kv_regions, df_snap);
    }
    Ok(Completion{
        cache_n,
        prompt:std::time::Duration::from_secs_f64(prompt_ms/1000.),
        decode:std::time::Duration::from_secs_f64(decode_ms/1000.),
        finish,report,
    })
    };
    let serve_res = if vision_encoder.is_some() {
        serve(&mut generate_fn, Some(&mut encode_fn))
    } else {
        serve(&mut generate_fn, None)
    };
    let df_flush = dflash_draft.as_mut().map(|df| {
        let (r, l) = df.ring_state();
        (r, *l)
    });
    prefix.flush_active_to_disk(&hip, snapshot.as_ref(), &kv_regions, df_flush);
    serve_res
}

fn validate_repack_compat(repack_requested: bool, has_dflash: bool) -> Result<()> {
    if repack_requested && has_dflash {
        return Err("QWEN4_REPACK=1 is incompatible with Qwen4 DFlash 2 (width 7/8 lm_head requires unrepacked Q6_K weights)".into());
    }
    Ok(())
}

#[inline]
fn dflash_pl_want(max_rem: usize) -> usize {
    max_rem.saturating_sub(1)
}

const DFLASH_WIDTHS: [usize; 4] = [2, 3, 4, 8];
// Empirical RX 7900 XTX round times (ms) with Phase 19-B/C/D active; ratios [0.86, 0.96, 1.00, 1.34].
const DFLASH_COST_PRIOR_MS: [f64; 4] = [10.5, 11.7, 12.2, 16.4];

#[derive(Clone, Copy)]
struct DflashPolicy {
    start_w: usize,
    lo: f64,
    hi: f64,
    decay: f64,
    brake: bool,
    streak_up: usize,
    min_rounds: usize,
}

impl DflashPolicy {
    fn from_env() -> Self {
        let mut p = Self {
            start_w: 8,
            lo: 0.58,
            hi: 0.83,
            decay: 0.85,
            brake: false,
            streak_up: 0,
            min_rounds: 2,
        };
        if let Ok(raw) = std::env::var("QWEN4_DFLASH_POLICY") {
            let parts: Vec<&str> = raw.split(':').collect();
            if parts.first().copied() == Some("emp") && parts.len() >= 7 {
                if let Ok(v) = parts[1].parse() { p.start_w = v; }
                if let Ok(v) = parts[2].parse() { p.lo = v; }
                if let Ok(v) = parts[3].parse() { p.hi = v; }
                if let Ok(v) = parts[4].parse() { p.decay = v; }
                p.brake = parts[5] == "1";
                if let Ok(v) = parts[6].parse() { p.streak_up = v; }
                p.min_rounds = parts.get(7).and_then(|s| s.parse().ok()).unwrap_or(1);
            }
        }
        p
    }

    #[inline]
    fn select(&self, rounds: usize, hits: f64, trials: f64, last_m: usize, last_keep: usize, full_streak: usize, max_block: usize) -> usize {
        if rounds < self.min_rounds || trials < 1.0 {
            if rounds >= 1 && self.streak_up > 0 && full_streak >= self.streak_up && last_m >= 4 {
                return max_block;
            }
            return self.start_w.min(max_block);
        }
        let p_hat = hits / trials;
        let mut w = if p_hat < self.lo {
            3
        } else if p_hat < self.hi {
            4
        } else {
            max_block
        };
        if self.streak_up > 0 && full_streak >= self.streak_up && last_m >= 4 {
            w = max_block;
        }
        if self.brake && last_keep <= 1 && w > 4 {
            w = 4;
        }
        w.min(max_block)
    }
}

#[inline]
fn dflash_width_slot(w: usize) -> Option<usize> {
    match w {
        2 => Some(0),
        3 => Some(1),
        4 => Some(2),
        8 => Some(3),
        _ => None,
    }
}

/// Phase 19-E: Cost-aware speculative width selection maximizing E[AL(w, p)] / T_round(w)
/// using the geometric acceptance model E[AL(w, p)] = (1 - p^w) / (1 - p).
fn dflash_cost_width(p_hat: f64, cost_ms: &[f64; 4], max_block: usize) -> usize {
    let p = p_hat.clamp(0.05, 0.995);
    let mut best_w = 4usize.min(max_block);
    let mut best_tps = -1.0f64;
    for (slot, &w) in DFLASH_WIDTHS.iter().enumerate() {
        if w > max_block {
            continue;
        }
        let expected_al = if (1.0 - p).abs() < 1e-6 {
            w as f64
        } else {
            (1.0 - p.powi(w as i32)) / (1.0 - p)
        };
        let t = cost_ms[slot].max(0.5);
        let tps = expected_al / t;
        if tps > best_tps {
            best_tps = tps;
            best_w = w;
        }
    }
    best_w
}

/// Updates live EWMA round cost for width `w` with outlier clamping and monotonic ratio floors
/// so single-round jitter or async inject billing cannot trap the controller in a suboptimal width.
fn dflash_update_cost(cost_ms: &mut [f64; 4], seen: &mut [bool; 4], w: usize, round_ms: f64) {
    let Some(slot) = dflash_width_slot(w) else { return };
    if !(round_ms.is_finite() && round_ms > 0.5 && round_ms < 2000.0) {
        return;
    }
    if !seen[slot] {
        cost_ms[slot] = round_ms;
        seen[slot] = true;
        let ratio = round_ms / DFLASH_COST_PRIOR_MS[slot];
        for i in 0..4 {
            if !seen[i] {
                cost_ms[i] = (DFLASH_COST_PRIOR_MS[i] * ratio).clamp(1.0, 2000.0);
            }
        }
    } else {
        let clamped = round_ms.clamp(cost_ms[slot] * 0.75, cost_ms[slot] * 1.35);
        cost_ms[slot] = cost_ms[slot] * 0.85 + clamped * 0.15;
    }
    // Enforce realistic monotonic ratios anchored to w=4 so unvisited slots stay calibrated.
    let base4 = cost_ms[2].max(1.0);
    cost_ms[0] = cost_ms[0].clamp(base4 * 0.84, base4 * 0.94);
    cost_ms[1] = cost_ms[1].clamp(base4 * 0.94, base4 * 0.99);
    cost_ms[3] = cost_ms[3].clamp(base4 * 1.25, base4 * 1.65);
}

#[cfg(test)]
mod audit_tests {
    use super::*;

    #[test]
    fn repack_is_rejected_with_dflash2() {
        assert!(validate_repack_compat(false, false).is_ok());
        assert!(validate_repack_compat(true, false).is_ok());
        assert!(validate_repack_compat(false, true).is_ok());
        assert!(validate_repack_compat(true, true).is_err());
    }

    #[test]
    fn dflash_prompt_lookup_respects_max_rem() {
        assert_eq!(dflash_pl_want(3), 2);
        assert_eq!(dflash_pl_want(4), 3);
        assert_eq!(dflash_pl_want(8), 7);
        assert_eq!(dflash_pl_want(1), 0);
    }

    #[test]
    fn dflash_cost_width_maximizes_expected_throughput() {
        let costs = [10.5, 11.7, 12.2, 16.4];
        assert_eq!(dflash_cost_width(0.25, &costs, 8), 2);
        assert_eq!(dflash_cost_width(0.50, &costs, 8), 4);
        assert_eq!(dflash_cost_width(0.70, &costs, 8), 4);
        assert_eq!(dflash_cost_width(0.82, &costs, 8), 8);
        assert_eq!(dflash_cost_width(0.96, &costs, 8), 8);
        // Rescaling unmeasured slots tracks longer-context latency proportionally
        let mut live = DFLASH_COST_PRIOR_MS;
        let mut seen = [false; 4];
        dflash_update_cost(&mut live, &mut seen, 8, 32.8);
        assert!((live[3] - 32.8).abs() < 1e-6);
        assert!((live[2] - 24.4).abs() < 1e-6);
    }

    #[test]
    fn phase20_master_toggle_and_overrides() {
        assert!(phase20_flag_from(true, true, None, None));
        assert!(!phase20_flag_from(true, false, None, None));
        assert!(phase20_flag_from(true, false, Some("1"), None));
        assert!(phase20_flag_from(true, false, None, Some("1")));
        for master in [None, Some("0"), Some("1"), Some("invalid")] {
            for specific in [None, Some("0"), Some("1"), Some("invalid")] {
                assert!(!phase20_flag_from(false, true, master, specific));
                if matches!(master, Some("0" | "invalid")) || matches!(specific, Some("0" | "invalid")) {
                    assert!(!phase20_flag_from(true, true, master, specific));
                }
            }
        }
    }

    #[test]
    fn pinned_allocation_is_optional() {
        assert_eq!(optional_pinned::<u32>(false, "test", || panic!("disabled")), None);
        assert_eq!(optional_pinned::<u32>(true, "test", || Err("hipHostMalloc".into())), None);
        assert_eq!(optional_pinned(true, "test", || Ok(42)), Some(42));
    }

    #[test]
    fn dflash_policy_select_defaults_and_brake() {
        let p = DflashPolicy {
            start_w: 8, lo: 0.58, hi: 0.83, decay: 0.85,
            brake: false, streak_up: 0, min_rounds: 2,
        };
        assert_eq!(p.select(0, 0.0, 0.0, 0, 0, 0, 8), 8);
        assert_eq!(p.select(1, 2.0, 7.0, 8, 3, 0, 8), 8);
        assert_eq!(p.select(2, 4.0, 10.0, 8, 3, 0, 8), 3);
        assert_eq!(p.select(2, 7.0, 10.0, 4, 3, 0, 8), 4);
        assert_eq!(p.select(2, 9.0, 10.0, 4, 4, 1, 8), 8);
        let mut pb = p;
        pb.brake = true;
        assert_eq!(pb.select(2, 9.0, 10.0, 8, 1, 0, 8), 4);
    }
}
