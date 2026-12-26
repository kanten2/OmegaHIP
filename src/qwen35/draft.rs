//! Greedy Qwen dense DFlash path. Only committed features enter the draft ring.
use super::*;
use crate::inkling::fallback::FallbackPolicy;

pub(super) fn fallback_policy() -> Result<Option<(FallbackPolicy, bool)>> {
    match std::env::var("QWEN35_DFLASH_FALLBACK").as_deref() {
        Ok("0") => return Ok(None),
        Ok("1") | Err(std::env::VarError::NotPresent) => (),
        _ => return Err("QWEN35_DFLASH_FALLBACK must be 0 or 1".into()),
    }
    let early = match std::env::var("QWEN35_DFLASH_EARLY").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => return Err("QWEN35_DFLASH_EARLY must be 0 or 1".into()),
    };
    let points = match std::env::var_os("QWEN35_D2_PROFILE") {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None if early && std::env::var("QWEN35_DENSE_GEMV").as_deref() == Ok("iq4") =>
            serde_json::from_str(include_str!("../../decode-qwen38-gemv-calibration.json"))?,
        None => serde_json::from_str(include_str!("../../decode-qwen38-calibration.json"))?,
    };
    Ok(Some((FallbackPolicy::calibrated(points, if early { 2 } else { 4 }, 1.10, 0)?, early)))
}

use crate::hip::FeaturePoint;
use hip_ctx::LoadedModule;
use std::collections::HashMap;
type Ptr = *mut c_void;

pub(super) struct Draft {
    _modules: [LoadedModule;2],
    _weights: DeviceBuffer,
    weights: HashMap<String,(Ptr,i32)>,
    ops: HashMap<&'static str,Ptr>,
    taps: Vec<FeaturePoint>,
    features: DeviceBuffer,
    journal: Option<DeviceBuffer>,
    record_bytes: usize,
    ring: DeviceBuffer,
    undo:[DeviceBuffer;2],
    tmp: DeviceBuffer,
    packed: DeviceBuffer,
    scores: DeviceBuffer,
    tiles: DeviceBuffer,
    mask: usize,
    layers: usize, block: usize, window: usize, width: usize, vocab: usize,
    head:usize, heads:usize, kv:usize, ff:usize, rank:usize, top:usize, group:usize,
    eps:f32, base:f32, stride:usize,
}
impl Draft {
    fn new(e:&Qwen35Engine, target:&GgufModel, path:&Path)->Result<Self>{
        let h=&e.hip;
        if target.architecture()!="qwen35" || h.kernels.dense.is_none(){return Err("expected dense Qwen".into());}
        let spec=crate::inkling::dflash::DraftModel::open(path,target,e.d.n_layer)?;
        let m=&spec.weights;
        let get=|name:&str| -> Result<usize> {Ok(m.meta_u64(name).ok_or("missing draft metadata")? as usize)};
        let (head,heads,kv)=(get("attention.key_length")?,get("attention.head_count")?,get("attention.head_count_kv")?);
        let (ff,rank,top,group)=(get("feed_forward_length")?,get("selector_rank")?,get("selector_top_k")?,get("conv_group_size")?);
        let (layers,block,width,window,vocab)=(spec.layers,spec.block,spec.width,spec.window,e.d.vocab);
        if (head,heads,kv,ff,rank,top,group)!=(128,32,8,17408,256,16,16)
            || (layers,block,width,window)!=(5,8,e.d.n_embd,2048) || get("conv_kernel_size")?!=2
            || spec.taps.len()!=5 || spec.taps.iter().any(|p|!matches!(p,FeaturePoint::VisitInput(_)))
            || m.tensors.contains_key("token_embd_norm.weight") || m.vocab_len!=vocab
            || m.meta.get("dflash.attention.causal").and_then(|v|v.as_bool())!=Some(false) {
            return Err("unsupported Qwen draft geometry".into());
        }
        for name in ["selector_predecessor.weight","selector_successor.weight"] {
            if m.info(name)?.format!=12 {return Err("expected Q4_K selector".into());}
        }
        let (file,start,bytes)=m.tensor_region_source()?;
        let resident=h.upload_file_region(file,start,bytes.len())?;
        let weights=m.tensors.iter().map(|(key,t)|(key.clone(),(resident.offset((t.offset-start) as usize),t.format as i32))).collect();
        let df=LoadedModule::from_image(&h.api,crate::hip_core::hip_images!("dflash"))?;
        let q=LoadedModule::from_image(&h.api,crate::hip_core::hip_images!("qwen38"))?;
        let mut ops=HashMap::new();
        for name in ["draft_rms_copy","draft_rope","draft_store_kv","draft_conv_residual","draft_attention",
                     "draft_tile_sort","draft_merge_parallel","draft_walk","dense_lattice","dense_tap"] {
            let module=if name.starts_with("dense"){&q}else{&df};
            ops.insert(name,module.func(&std::ffi::CString::new(name)?)?);
        }
        let d=&e.d;
        let record_bytes=(d.conv_dim+d.key_dim+d.h_v+d.val_dim)*4;
        let journal=match std::env::var("QWEN35_DFLASH_STATE").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            Ok("1") => {
                ops.insert("dense_gdn_record",q.func(c"dense_gdn_record")?);
                ops.insert("dense_gdn_commit",q.func(c"dense_gdn_commit")?);
                let slots=(0..d.n_layer).filter(|&i|d.is_recurrent(i)).count();
                Some(h.alloc(slots*block*record_bytes)?)
            }
            _ => return Err("QWEN35_DFLASH_STATE must be 0 or 1".into()),
        };
        let cols=width*spec.taps.len();
        let stride=(MAX_BATCH*width).max(block*ff);
        let st=e.active.as_ref().ok_or("missing active state")?;
        let undo=[h.alloc(st.recurrent_bytes[0])?,h.alloc(st.recurrent_bytes[1])?];
        Ok(Self{undo,_modules:[df,q],_weights:resident,weights,ops,taps:spec.taps,journal,record_bytes,
            features:h.alloc(e.prefill_width.max(MAX_BATCH)*cols*4)?,ring:h.alloc(layers*2*window*kv*head*2)?,
            tmp:h.alloc(12*stride*4)?,packed:h.alloc(MAX_BATCH*cols/32*Q8_BLOCK_BYTES)?,
            scores:h.alloc(block*vocab*4)?,tiles:h.alloc(block*vocab.div_ceil(256)*top*4)?,
            mask:spec.mask,layers,block,window,width,vocab,head,heads,kv,ff,rank,top,group,
            eps:m.meta_f32("attention.layer_norm_rms_epsilon").ok_or("missing draft epsilon")?,
            base:m.meta_f32("rope.freq_base").ok_or("missing draft RoPE base")?,stride})
    }
    pub(super) fn record_slot(&self,slot:usize,m:usize)->Option<(Ptr,Ptr)>{
        self.journal.as_ref().map(|buf| {
            debug_assert!(m<=self.block);
            (self.ops["dense_gdn_record"],buf.offset(slot*m*self.record_bytes))
        })
    }
    fn at(&self,i:usize)->Ptr{self.tmp.offset(i*self.stride*4)}
    fn rings(&self,l:usize)->[Ptr;2]{
        let bytes=self.window*self.kv*self.head*2;
        [self.ring.offset(2*l*bytes),self.ring.offset((2*l+1)*bytes)]
    }
    // Each K/V plane starts at a fixed offset. Before the first wrap only
    // the prefix is initialized. After wrapping, preserve physical slot order.
    fn plane_bytes(&self, len:usize)->usize {
        len.min(self.window)*self.kv*self.head*2
    }

    pub(super) fn save_ring(&self, hip:&QwenHip, len:usize)->Result<Vec<u8>> {
        let n=self.plane_bytes(len);
        let mut bytes=vec![0;2*self.layers*n];
        if n!=0 {
            for (dst,src) in bytes.chunks_exact_mut(n).zip((0..self.layers).flat_map(|l|self.rings(l))) {
                hip.copy_d2h_sync(dst,src)?;
            }
        }
        Ok(bytes)
    }

    pub(super) fn expected_ring_bytes(&self, len: usize) -> usize {
        2 * self.layers * self.plane_bytes(len)
    }

    pub(super) fn restore_ring(&self, hip:&QwenHip, len:usize, bytes:&[u8])->Result<()> {
        let n=self.plane_bytes(len);
        if n==0 || bytes.len()!=2*self.layers*n { return Err("invalid parked draft ring".into()) }
        for (src,dst) in bytes.chunks_exact(n).zip((0..self.layers).flat_map(|l|self.rings(l))) {
            hip.copy_h2d_sync(dst,src)?;
        }
        Ok(())
    }
    pub(super) fn tap(&self,h:&QwenHip,i:usize,hidden:Ptr,m:u32)->Result<()>{
        if let Some(slot)=self.taps.iter().position(|p|*p==FeaturePoint::VisitInput(i)) {
            launch!(h,self.ops["dense_tap"],(self.width.div_ceil(256) as u32,m,1),(256,1,1),0,h.stream;
                hidden,self.features.ptr(),self.width as i32,self.taps.len() as i32,slot as i32)?;
        }
        Ok(())
    }
    fn mm(&self,h:&QwenHip,w:(Ptr,i32),x:Ptr,y:Ptr,k:usize,n:usize,m:usize,op:i32)->Result<()>{
        let [_,proj,_,pack]=h.kernels.dense.unwrap();
        launch!(h,pack,(k.div_ceil(1024) as u32,m as u32,1),(256,1,1),0,h.stream;
            x,self.packed.ptr(),k as i32)?;
        launch!(h,proj,(n.div_ceil(16) as u32,m as u32,1),(128,1,1),0,h.stream;
            w.0,w.1,self.packed.ptr(),y,k as i32,n as i32,std::ptr::null_mut::<c_void>(),op)
    }
    fn norm(&self,h:&QwenHip,x:Ptr,y:Ptr,key:&str,n:usize,m:usize)->Result<()>{
        launch!(h,self.ops["draft_rms_copy"],(m as u32,1,1),(256,1,1),0,h.stream;
            x,y,self.weights[key].0,n as i32,self.eps)
    }
    fn rotate(&self,h:&QwenHip,x:Ptr,key:&str,heads:usize,pos:usize,m:usize)->Result<()>{
        self.norm(h,x,x,key,self.head,m*heads)?;
        launch!(h,self.ops["draft_rope"],((m*heads) as u32,1,1),(64,1,1),0,h.stream;
            x,heads as i32,self.head as i32,pos as i32,self.base)
    }
    pub(super) fn inject(&self,h:&QwenHip,pos:usize,m:usize)->Result<()>{
        // Preserve the original draft projection width and scratch allocation.
        for start in (0..m).step_by(MAX_BATCH) {
            self.inject_slice(h,pos+start,(m-start).min(MAX_BATCH),start)?;
        }
        Ok(())
    }
    fn inject_slice(&self,h:&QwenHip,pos:usize,m:usize,start:usize)->Result<()>{
        let (w,kd)=(self.width,self.kv*self.head);
        let (x,k,v)=(self.at(0),self.at(1),self.at(2));
        self.mm(h,self.weights["fc.weight"],self.features.offset(start*w*self.taps.len()*4),x,w*self.taps.len(),w,m,0)?;
        self.norm(h,x,x,"enc.output_norm.weight",w,m)?;
        for l in 0..self.layers {
            for (name,y) in [("k",k),("v",v)]{
                self.mm(h,self.weights[&format!("blk.{l}.attn_{name}.weight")],x,y,w,kd,m,0)?;
            }
            self.rotate(h,k,&format!("blk.{l}.attn_k_norm.weight"),self.kv,pos,m)?;
            let [hk,hv]=self.rings(l);
            launch!(h,self.ops["draft_store_kv"],(m as u32,1,1),(256,1,1),0,h.stream;
                k,v,hk,hv,kd as i32,pos as i32,self.window as i32)?;
        }
        Ok(())
    }
    fn propose(&self,e:&Qwen35Engine,pos:usize,anchor:usize)->Result<Vec<usize>>{
        let h=&e.hip;
        let (m,w,qd,kd)=(self.block,self.width,self.heads*self.head,self.kv*self.head);
        let [x,norm,coeff,conv,q,k,v,ctx,tmp,best,out]=std::array::from_fn(|i|self.at(i));
        let nc=4*(w/self.group);
        let mut ids=vec![self.mask;m];ids[0]=anchor;
        write_ids(h,e.scratch.tokens.ptr(),&ids)?;
        launch!(h,h.kernels.dense.unwrap()[0],(w.div_ceil(256) as u32,m as u32,1),(256,1,1),0,h.stream;
            e.token_embd,e.scratch.tokens.ptr(),x,w as i32,self.vocab as i32)?;
        for l in 0..self.layers {
            let wt=|key:&str|self.weights[&format!("blk.{l}.{key}.weight")];
            let apply=|src:Ptr,dst:Ptr,stage:&str,side:i32|->Result<()>{
                launch!(h,self.ops["draft_conv_residual"],(w.div_ceil(256) as u32,m as u32,1),(256,1,1),0,h.stream;
                    src,coeff,self.weights[&format!("blk.{l}.{stage}_conv_base")].0,dst,w as i32,self.group as i32,2i32,side,side)
            };
            self.norm(h,x,norm,&format!("blk.{l}.attn_norm.weight"),w,m)?;
            self.mm(h,wt("attn_conv_proj"),norm,coeff,w,nc,m,0)?;
            apply(norm,conv,"attn",0)?;
            for (name,y,d) in [("attn_q",q,qd),("attn_k",k,kd),("attn_v",v,kd)]{
                self.mm(h,wt(name),conv,y,w,d,m,0)?;
            }
            self.rotate(h,q,&format!("blk.{l}.attn_q_norm.weight"),self.heads,pos,m)?;
            self.rotate(h,k,&format!("blk.{l}.attn_k_norm.weight"),self.kv,pos,m)?;
            let [hk,hv]=self.rings(l);
            launch!(h,self.ops["draft_attention"],(self.heads as u32,m as u32,1),(256,1,1),((self.window+m)*4) as u32,h.stream;
                q,hk,hv,k,v,ctx,self.heads as i32,self.kv as i32,self.head as i32,pos as i32,m as i32,self.window as i32)?;
            self.mm(h,wt("attn_output"),ctx,tmp,qd,w,m,0)?;
            apply(tmp,x,"attn",1)?;
            self.norm(h,x,norm,&format!("blk.{l}.ffn_norm.weight"),w,m)?;
            self.mm(h,wt("ffn_conv_proj"),norm,coeff,w,nc,m,0)?;
            apply(norm,conv,"ffn",0)?;
            self.mm(h,wt("ffn_gate"),conv,k,w,self.ff,m,0)?;
            self.mm(h,wt("ffn_up"),conv,k,w,self.ff,m,2)?;
            self.mm(h,wt("ffn_down"),k,tmp,self.ff,w,m,0)?;
            apply(tmp,x,"ffn",1)?;
        }
        self.norm(h,x,x,"output_norm.weight",w,m)?;
        let (scores,tiles)=(self.scores.ptr(),self.tiles.ptr());
        self.mm(h,(e.output,e.output_fmt),x,scores,w,self.vocab,m,0)?;
        self.mm(h,self.weights["selector_hidden.weight"],x,q,w,self.rank,m,0)?;
        let groups=self.vocab.div_ceil(256);
        launch!(h,self.ops["draft_tile_sort"],(groups as u32,m as u32,1),(256,1,1),2048,h.stream;
            scores,tiles,self.vocab as i32,self.top as i32,groups as i32)?;
        launch!(h,self.ops["draft_merge_parallel"],(m as u32,1,1),(256,1,1),(4*groups) as u32,h.stream;
            scores,tiles,best,self.vocab as i32,self.top as i32,groups as i32)?;
        launch!(h,self.ops["dense_lattice"],((self.top*self.top).div_ceil(128) as u32,(m-1) as u32,1),(128,1,1),0,h.stream;
            scores,best,q,self.weights["selector_predecessor.weight"].0,self.weights["selector_successor.weight"].0,
            ctx,self.vocab as i32,self.rank as i32,self.top as i32,anchor as i32)?;
        launch!(h,self.ops["draft_walk"],(1,1,1),(1,1,1),0,h.stream;
            best,ctx,out,self.top as i32,m as i32)?;
        read_ids(h,out,m-1,self.vocab)
    }
}

fn write_ids(h:&QwenHip,dst:Ptr,ids:&[usize])->Result<()>{
    let bytes:Vec<_>=ids.iter().flat_map(|&id|(id as i32).to_le_bytes()).collect();
    h.sync()?;
    h.copy_h2d_sync(dst,&bytes)
}
fn read_ids(h:&QwenHip,src:Ptr,n:usize,vocab:usize)->Result<Vec<usize>>{
    let mut bytes=vec![0;4*n];
    h.sync()?;
    h.copy_d2h_sync(&mut bytes,src)?;
    let ids:Vec<_>=bytes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap()) as usize).collect();
    if ids.iter().any(|&id|id>=vocab){return Err("invalid projected token".into());}
    Ok(ids)
}

impl Qwen35Engine {
    fn verify_rows(&self,st:&Qwen35State,df:&Draft,ids:&[usize],pos:usize,all:bool,mrope_delta:Option<i32>)->Result<Vec<usize>>{
        let h=&self.hip;
        let s=&self.scratch;
        let k=&h.kernels;
        let d=&self.d;
        write_ids(h,s.tokens.ptr(),ids)?;
        h.copy_h2d_sync(s.ctrl.offset(4),&(pos as i32).to_le_bytes())?;
        let vision_override = if let Some(delta) = mrope_delta {
            let d_pos3d = self.pos_3d_buf.as_ref().ok_or("vision M-RoPE buffer not initialized")?.ptr();
            let mut p3_bytes = Vec::with_capacity(ids.len() * 16);
            for j in 0..ids.len() {
                let p = (pos + j) as i32;
                let rp = p - delta;
                for v in [p, rp, rp, rp] {
                    p3_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            h.copy_h2d_sync(d_pos3d, &p3_bytes)?;
            Some((&[][..], d_pos3d))
        } else {
            None
        };
        self.record_forward(st,h.stream,ids.len(),s.tokens.ptr(),s.ctrl.offset(4),None,None,Some((df,all && ids.len()>1)),vision_override)?;
        let groups=d.vocab.div_ceil(16) as u32;
        let start=if all{0}else{ids.len()-1};
        for i in start..ids.len(){
            launch!(h,k.rmsnorm_q8,(1,1,1),(256,1,1),0,h.stream;
                s.hidden.offset(i*d.n_embd*4),self.output_norm,std::ptr::null_mut::<c_void>(),s.final_q8.ptr(),d.n_embd as i32,d.eps)?;
            launch!(h,k.vocab_proj,(groups,1,1),(128,1,1),(d.n_embd/32*Q8_BLOCK_BYTES) as u32,h.stream;
                self.output,self.output_fmt,s.final_q8.ptr(),s.logits.ptr(),s.groups.ptr(),d.vocab as i32,d.n_embd as i32)?;
            launch!(h,k.vocab_argmax,(1,1,1),(256,1,1),0,h.stream;
                s.groups.ptr(),groups as i32,df.tmp.offset((i-start)*4))?;
        }
        read_ids(h,df.tmp.ptr(),ids.len()-start,d.vocab)
    }

    // Single-use CLI session. Uncommitted KV rows are hidden by the causal limit.
    pub(crate) fn generate_dflash(mut self,target:&Path,path:&Path,prompt:&[usize],limit:usize,end:&[usize])->Result<serde_json::Value>{
        let mut policy=fallback_policy()?;
        let pad_tail = match std::env::var("QWEN35_DFLASH_PAD_TAIL").as_deref() {
            Ok("1") => self.hip.kernels.dense_tile.is_some(),
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("QWEN35_DFLASH_PAD_TAIL must be 0 or 1".into()),
        };
        let mut trace=SwitchLogits::configured()?;
        let mut fallback=None;
        let model=GgufModel::open_architecture(target,"qwen35")?;
        let df=Draft::new(&self,&model,path)?;
        let h=&self.hip;
        let st=self.active.as_ref().ok_or("missing active state")?;
        if prompt.is_empty() || limit==0 || limit>self.context.saturating_sub(prompt.len()) {return Err("invalid generation bounds".into());}
        let start=Instant::now();
        let mut pos=0;
        let mut anchor=0;
        while pos < prompt.len() {
            let chunk=&prompt[pos..pos+chunk_len(prompt.len()-pos,self.prefill_width)];
            anchor=self.verify_rows(st,&df,chunk,pos,false,None)?[0];
            df.inject(h,pos,chunk.len())?;
            pos+=chunk.len();
        }
        h.sync()?;
        let prompt_ms=start.elapsed().as_secs_f64()*1000.;
        let start=Instant::now();
        let mut generated=vec![anchor];
        let mut rounds=Vec::new();
        while generated.len()<limit && !end.contains(&anchor){
            let round_start=Instant::now();
            let Round{inputs,verified,physical,used,accepted,propose_ms,verify_ms,restore_ms}=
                self.verify_round(st,&df,pos,anchor,limit-generated.len(),end,pad_tail,false)?;
            generated.extend_from_slice(&verified[..used]);
            anchor=verified[used-1];
            let finished=end.contains(&anchor)||generated.len()==limit;
            rounds.push(serde_json::json!({"position":pos,"inputs":inputs,"verified":verified,"consumed":used,
                "physical":physical,"accepted":accepted,"propose_ms":propose_ms,"verify_ms":verify_ms,"restore_inject_ms":restore_ms}));
            let elapsed_ms=round_start.elapsed().as_secs_f64()*1000.;
            let switch=!finished && policy.as_mut().is_some_and(|(p, early)| {
                if *early {
                    p.observe_early(pos, used, elapsed_ms)
                } else {
                    p.observe(pos, used, elapsed_ms)
                }
            });
            pos+=used;
            if switch {
                let transition=Instant::now();
                let emitted=generated.len();
                let switch_pos=pos;
                // The accepted prefix has already been restored. The last emitted ID
                // is the unconsumed anchor at pos, exactly as in normal decode.
                let mut sampler=crate::inkling::Sampler::new(0.,1.,None);
                self.ensure_graph(false)?;
                let graph_ms=transition.elapsed().as_secs_f64()*1000.;
                let mut first_ms=0.;
                while generated.len()<limit && !end.contains(&anchor) {
                    anchor=self.decode_step(anchor,pos,&mut sampler)?;
                    generated.push(anchor);
                    if pos==switch_pos { first_ms=transition.elapsed().as_secs_f64()*1000.; }
                    if let Some(t)=&mut trace { t.record(&self,pos)?; }
                    pos+=1;
                }
                fallback=Some(serde_json::json!({"round":rounds.len(),"position":switch_pos,
                    "emitted":emitted,"normal_tokens":generated.len()-emitted,"graph_ms":graph_ms,
                    "first_ms":first_ms}));
                break;
            }
        }
        Ok(serde_json::json!({"prompt_tokens":prompt,"generated_tokens":generated,"finish_reason":if end.contains(&anchor){"eog"}else{"length"},
            "prompt_ms":prompt_ms,"predicted_ms":start.elapsed().as_secs_f64()*1000.,"rounds":rounds,"fallback":fallback,"fallback_enabled":policy.is_some(),"journal_bytes":df.journal.as_ref().map_or(0, |b| b.len())}))
    }
}


pub(super) struct Round {
    pub inputs:Vec<usize>, pub verified:Vec<usize>, pub physical:usize, pub used:usize,
    pub accepted:usize, propose_ms:f64, verify_ms:f64, restore_ms:f64,
}

// The previous anchor is consumed. Each matching proposal permits exactly
// one more input row. Never consume the final prediction or a padding row.
fn committed(inputs:&[usize],verified:&[usize],end:&[usize])->usize {
    for (i,&id) in verified.iter().enumerate() {
        if end.contains(&id) || inputs.get(i+1)!=Some(&id) {return i+1}
    }
    verified.len()
}

#[test]
fn committed_prefix_excludes_rejection_eos_and_tail(){
    let x=[1,2,3,4,5,6,7,8];
    for n in 1..=8{
        let mut y=[2,3,4,5,6,7,8,9];
        assert_eq!(committed(&x[..n],&y[..n],&[]),n);
        for i in 0..n {
            assert_eq!(committed(&x[..n],&y[..n],&[y[i]]),i+1);
        }
        y[n-1]=0;
        assert_eq!(committed(&x,&y,&[]),n);
    }
}

impl Qwen35Engine {
    pub(crate) fn preload_dflash(&mut self,target:&Path,path:&Path)->Result<()>{
        let model=GgufModel::open_architecture(target,"qwen35")?;
        let _=fallback_policy()?;
        let df=Draft::new(self,&model,path)?;
        self.hip.sync()?;
        eprintln!("QWEN_DRAFT ready block={} journal={} window={}",df.block,df.journal.is_some(),df.window);
        self.draft=Some(df);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_round(&self,st:&Qwen35State,df:&Draft,pos:usize,anchor:usize,
        remaining:usize,end:&[usize],pad_tail:bool,retain:bool)->Result<Round>{
        self.verify_round_mm(st, df, pos, anchor, remaining, end, pad_tail, retain, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_round_mm(&self,st:&Qwen35State,df:&Draft,pos:usize,anchor:usize,
        remaining:usize,end:&[usize],pad_tail:bool,retain:bool,mrope_delta:Option<i32>)->Result<Round>{
        let h=&self.hip;
        let checkpoint=|restore:bool|->Result<()>{
            for (buf,saved) in [&st.conv,&st.ssm].into_iter().zip(&df.undo){
                let (dst,src)=if restore{(buf,saved)}else{(saved,buf)};
                unsafe{hip_ctx_d2d(h,dst.ptr(),src.ptr(),buf.len())?;}
            }
            Ok(())
        };
            let t=Instant::now();
            let mut inputs=vec![anchor];
            if remaining>1{
                let proposals=df.propose(self,pos,anchor)?;
                inputs.extend(proposals.into_iter().take(remaining-1));
            }
            let propose_ms=t.elapsed().as_secs_f64()*1000.;
            let t=Instant::now();
            if inputs.len()>1 {checkpoint(false)?;}
            // Pad only the final block-minus-one tail. Causal attention hides
            // the duplicate from all real rows. On rejection the journal uses
            // the physical stride, while acceptance only sees the logical rows.
            let logical=inputs.len();
            let padded=pad_tail && logical+1==df.block && remaining==logical
                && df.block<=self.context.saturating_sub(pos);
            if padded { inputs.push(anchor); }
            let physical=inputs.len();
            let mut verified=self.verify_rows(st,df,&inputs,pos,true,mrope_delta)?;
            verified.truncate(logical);
            inputs.truncate(logical);
            let verify_ms=t.elapsed().as_secs_f64()*1000.;
            let t=Instant::now();

            let used=committed(&inputs,&verified,end);
            let finished=end.contains(&verified[used-1]) || used==remaining;
            if retain || !finished {
                if used<physical{
                    if let Some(journal)=&df.journal {
                        let d=&self.d;
                        let slots=d.n_layer-st.n_attn;
                        let count=(d.h_v*d.s*d.s).max(d.conv_dim);
                        launch!(h,df.ops["dense_gdn_commit"],(count.div_ceil(256) as u32,slots as u32,1),
                            (256,1,1),0,h.stream;
                            journal.ptr(),df.undo[0].ptr(),df.undo[1].ptr(),st.conv.ptr(),st.ssm.ptr(),
                            physical as i32,used as i32,d.conv_dim as i32,d.h_k as i32,d.h_v as i32,d.s as i32)?;
                    } else {
                        checkpoint(true)?;
                        self.verify_rows(st,df,&inputs[..used],pos,false,mrope_delta)?;
                    }
                }
                df.inject(h,pos,used)?;
                h.sync()?;
            }

            let accepted=inputs[1..].iter().zip(&verified).take(used).take_while(|(a,b)|a==b).count();
            Ok(Round{inputs,verified,physical,used,accepted,propose_ms,verify_ms,restore_ms:t.elapsed().as_secs_f64()*1000.})
    }
}
