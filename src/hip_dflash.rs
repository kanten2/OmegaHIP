use super::*;
use crate::inkling::{dflash::DraftModel,gguf::Model};
use std::cell::Cell;
use std::collections::BTreeMap;

macro_rules! params {
    ($($value:expr),+)=>{ &mut [$(ptr::from_ref(&$value).cast_mut().cast::<c_void>()),+] };
}

struct Ops {
    module: *mut c_void,
    unload: Free,
    launch: ModuleLaunch,
    kernels: BTreeMap<&'static str, *mut c_void>,
}
impl Drop for Ops {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe { (self.unload)(self.module); }
        }
    }
}
impl Ops {
    fn load(rt: &Runtime, image: crate::hip_core::Images, symbols: &[(&'static str, &CStr)]) -> Result<Self> {
        let image=rt.capabilities.target.image(image);
        if image.len() < 64 || &image[..4] != b"\x7fELF" {
            return Err("expected an AMDGPU ELF code object for HIP kernel".into());
        }
        unsafe {
            let load = rt._hip.get::<unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32>(b"hipModuleLoadData")?;
            let get_kernel = rt._hip.get::<unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32>(b"hipModuleGetFunction")?;
            let unload = *rt._hip.get::<Free>(b"hipModuleUnload")?;
            let launch = *rt._hip.get::<ModuleLaunch>(b"hipModuleLaunchKernel")?;
            let mut module = ptr::null_mut();
            status("hipModuleLoadData", load(&mut module, image.as_ptr().cast()))?;
            let mut ops = Self { module, unload, launch, kernels: BTreeMap::new() };
            for &(name, symbol) in symbols {
                let mut kernel = ptr::null_mut();
                status("hipModuleGetFunction", get_kernel(&mut kernel, module, symbol.as_ptr()))?;
                ops.kernels.insert(name, kernel);
            }
            Ok(ops)
        }
    }
    fn run(&self,name:&'static str,x:usize,y:usize,threads:u32,shared:usize,args:&mut[*mut c_void])->Result<()> {
        self.run_on(ptr::null_mut(),name,x,y,threads,shared,args)
    }
    fn run_on(&self,stream:*mut c_void,name:&'static str,x:usize,y:usize,threads:u32,shared:usize,args:&mut[*mut c_void])->Result<()> {
        let kernel=self.kernels[name];
        unsafe {status(name,(self.launch)(kernel,x.try_into()?,y.try_into()?,1,threads,1,1,shared.try_into()?,
            stream,args.as_mut_ptr(),ptr::null_mut()))}
    }
}

type GraphEnd = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type GraphInstantiate = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut *mut c_void, *mut i8, usize) -> i32;

struct DraftGraph {
    begin: unsafe extern "C" fn(*mut c_void, i32) -> i32,
    end: GraphEnd,
    instantiate: GraphInstantiate,
    launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    free_graph: Free,
    free_exec: Free,
    free_stream: Free,
    stream: *mut c_void,
    exec: Cell<*mut c_void>,
}

impl DraftGraph {
    fn new(rt: &Runtime) -> Result<Self> {
        let lib: &Library = &rt._hip;
        unsafe {
            let create = *lib.get::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(b"hipStreamCreate")?;
            let mut graph = Self {
                begin: *lib.get(b"hipStreamBeginCapture")?,
                end: *lib.get(b"hipStreamEndCapture")?,
                instantiate: *lib.get(b"hipGraphInstantiate")?,
                launch: *lib.get(b"hipGraphLaunch")?,
                free_graph: *lib.get(b"hipGraphDestroy")?,
                free_exec: *lib.get(b"hipGraphExecDestroy")?,
                free_stream: *lib.get(b"hipStreamDestroy")?,
                stream: ptr::null_mut(),
                exec: Cell::new(ptr::null_mut()),
            };
            status("create draft capture stream", create(&mut graph.stream))?;
            Ok(graph)
        }
    }
    fn ready(&self) -> bool { !self.exec.get().is_null() }
    fn replay(&self) -> Result<()> {
        unsafe { status("replay draft graph", (self.launch)(self.exec.get(), ptr::null_mut())) }
    }
    fn capture_and_run(&self, record: impl FnOnce(*mut c_void) -> Result<()>) -> Result<()> {
        unsafe { status("begin draft graph", (self.begin)(self.stream, 1))?; }
        let recorded = record(self.stream);
        let mut graph = ptr::null_mut();
        unsafe {
            let end_code = (self.end)(self.stream, &mut graph);
            if let Err(err) = recorded {
                if !graph.is_null() { (self.free_graph)(graph); }
                return Err(err);
            }
            status("finish draft graph", end_code)?;
            let mut exec = ptr::null_mut();
            let code = (self.instantiate)(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0);
            (self.free_graph)(graph);
            status("instantiate draft graph", code)?;
            self.exec.set(exec);
        }
        self.replay()
    }
}

impl Drop for DraftGraph {
    fn drop(&mut self) {
        unsafe {
            let exec = self.exec.replace(ptr::null_mut());
            if !exec.is_null() { (self.free_exec)(exec); }
            if !self.stream.is_null() { (self.free_stream)(self.stream); }
        }
    }
}

pub(crate) struct Draft {
    spec:DraftModel,
    ops:Ops,
    vocab_top:bool,
    vocab_rows8:bool,
    draft_fast:bool,
    draft_tiled:bool,
    graph:Option<DraftGraph>,
    params_buf:Buffer,
    profile:Option<hip_events::BatchProfile>,
    _weight_bank:Buffer,
    weights:BTreeMap<String,*mut c_void>,
    embedding:Buffer, output:Buffer,
    ring:Buffer, scratch:Buffer, len:usize,
    head:usize,heads:usize,kv:usize,ff:usize,rank:usize,top:usize,group:usize,kernel:usize,vocab:usize,
    eps:f32,base:f32,cap:f32,wave:usize,lane:usize,
}

pub(crate) struct DraftRingSnapshot {
    pub(crate) len: usize,
    pub(crate) bytes: Vec<u8>,
}

impl Draft {
    pub(crate) fn points(&self)->&[FeaturePoint]{&self.spec.taps}
    pub(crate) fn block(&self)->usize{self.spec.block}
    pub(crate) fn window(&self)->usize{self.spec.window}
    pub(crate) fn position(&self)->usize{self.len}
    pub(crate) fn rewind(&mut self,len:usize)->Result<()>{
        if len>self.len || (len!=0 && self.len>self.spec.window) {return Err("draft prefix is no longer resident".into());}
        self.len=len;
        Ok(())
    }
    pub(crate) fn snapshot_ring(&self, rt: &Runtime) -> Result<DraftRingSnapshot> {
        let mut bytes = vec![0u8; self.ring.bytes];
        unsafe {
            status(
                "snapshot draft ring",
                rt.copy_counted(bytes.as_mut_ptr().cast(), self.ring.raw, self.ring.bytes, 2),
            )?;
        }
        Ok(DraftRingSnapshot { len: self.len, bytes })
    }
    pub(crate) fn restore_ring(&mut self, rt: &Runtime, snap: &DraftRingSnapshot) -> Result<()> {
        if snap.bytes.len() != self.ring.bytes {
            return Err("draft ring snapshot size mismatch".into());
        }
        unsafe {
            status(
                "restore draft ring",
                rt.copy_counted(self.ring.raw, snap.bytes.as_ptr().cast(), self.ring.bytes, 1),
            )?;
        }
        self.len = snap.len;
        Ok(())
    }
    pub(crate) fn new(rt:&Runtime,spec:DraftModel,target:&Model)->Result<Self> {
        let m=&spec.weights;
        let int=|key:&str|m.meta[key].as_u64().unwrap() as usize;
        let float=|key:&str|->Result<f32>{Ok(m.meta.get(key).and_then(|x|x.as_f64()).ok_or_else(||format!("missing {key}"))? as f32)};
        let (head,heads,kv,ff,rank,top,group,kernel)=(int("dflash.attention.key_length"),int("dflash.attention.head_count"),
            int("dflash.attention.head_count_kv"),int("dflash.feed_forward_length"),int("dflash.selector_rank"),int("dflash.selector_top_k"),
            int("dflash.conv_group_size"),int("dflash.conv_kernel_size"));
        let (eps,base,cap)=(float("dflash.attention.layer_norm_rms_epsilon")?,float("dflash.rope.freq_base")?,float("dflash.final_logit_softcapping")?);
        let vocab=m.info("selector_successor.weight")?.dims[1];
        let wave=usize::try_from(rt.capabilities.wave_size)?;
        if !matches!(wave,32|64) || head%2!=0 || top>256 || spec.window+spec.block>8192 {
            return Err("unsupported draft wave, head, selector or window dimensions".into());
        }
        let image=crate::hip_core::hip_images!("dflash");
        let ops=Ops::load(rt, image, &[("q8",c"draft_q8"),("rms",c"draft_rms"),("rope",c"draft_rope"),
            ("store",c"draft_store_kv"),("embedding",c"draft_embedding"),("conv",c"draft_conv"),
            ("elementwise",c"draft_elementwise"),("attention",c"draft_attention"),("top",c"draft_top"),
            ("vocab8",c"draft_vocab_q8_rows8"),("tile_sort",c"draft_tile_sort"),("parallel_merge",c"draft_merge_parallel"),
            ("merge",c"draft_merge_top"),("lattice",c"draft_lattice"),("walk",c"draft_walk"),
            ("q8_fast",c"draft_q8_fast"),("gate_up_silu",c"draft_q8_gate_up_silu"),("rms_copy",c"draft_rms_copy"),
            ("conv_res",c"draft_conv_residual"),("rms_rope",c"draft_rms_rope"),("embed_param",c"draft_embedding_param"),
            ("attn_fast",c"draft_attention_fast"),("lattice_param",c"draft_lattice_param"),
            ("q8_tiled_m8_r1",c"draft_q8_tiled_m8_r1"),("q8_tiled_m8_r2",c"draft_q8_tiled_m8_r2"),
            ("q8_tiled_m7_r1",c"draft_q8_tiled_m7_r1"),("q8_tiled_m7_r2",c"draft_q8_tiled_m7_r2"),
            ("qkv_tiled_m8",c"draft_qkv_tiled_m8"),("gate_up_silu_tiled_m8",c"draft_gate_up_silu_tiled_m8"),
            ("attn_fast2",c"draft_attention_fast2")])?;
        let shared=|name:&str|rt.resident_view(target.rows(name,0,vocab)?);
        let embedding=shared("token_embd.weight")?;
        let output=shared("output.weight")?;
        let (draft_path, first_offset, region) = m.tensor_region_source()?;
        let weight_bank = rt.allocate(region.len())?;
        if rt.upload_file_region(weight_bank.raw, draft_path, first_offset, region.len())?.is_none() {
            let chunk_size = 64 * MIB;
            for (i, chunk) in region.chunks(chunk_size).enumerate() {
                unsafe { status("upload draft GGUF", rt.copy_counted(weight_bank.raw.cast::<u8>().add(i * chunk_size).cast(), chunk.as_ptr().cast(), chunk.len(), 1))?; }
            }
        }
        let mut weights=BTreeMap::new();
        for (n,t) in &m.tensors {
            let rel = usize::try_from(t.offset - first_offset)?;
            weights.insert(n.clone(), unsafe { weight_bank.raw.cast::<u8>().add(rel).cast() });
        }
        let ring=rt.allocate(spec.layers*2*spec.window*head*kv*2)?;
        let lane=spec.width.max(ff).max(head*heads).max(head*kv).max(2*kernel*(spec.width/group)).max(rank).max(top*top);
        let proposal=spec.block*(9*lane+vocab+vocab.div_ceil(256)*top+top+1);
        let scratch=rt.allocate(4*proposal.max(64*(spec.width+2*head*kv)))?;
        let params_buf=rt.allocate(8)?;
        let profile=std::env::var_os("INKLING_SPEC_STAGE_EVENTS").map(|_|hip_events::BatchProfile::new());
        let selection=std::env::var("INKLING_SPEC_VOCAB_TOP").ok();
        let vocab_top=matches!(selection.as_deref(),Some("1"|"rows8")) && top<=vocab && target.info("output.weight")?.format==8;
        let vocab_rows8=vocab_top && selection.as_deref()==Some("rows8");
        let fast_env=std::env::var("INKLING_SPEC_DRAFT_FAST").ok();
        let fast_shape=wave==32 && head==128 && spec.width%32==0 && ff%32==0 && rank%32==0 && spec.block<=8;
        let draft_fast=fast_shape && matches!(fast_env.as_deref(),Some("1"|"nograph"));
        let draft_tiled=draft_fast
            && spec.block==8
            && spec.width%128==0
            && (head*heads)%128==0
            && ff%128==0
            && (head*heads)%16==0
            && (head*kv)%16==0
            && spec.window.is_power_of_two()
            && std::env::var("INKLING_SPEC_DRAFT_TILED").as_deref()==Ok("1");
        let graph=if draft_fast && fast_env.as_deref()==Some("1") && rt.capabilities.supports_graph {
            Some(DraftGraph::new(rt)?)
        } else { None };
        Ok(Self{spec,vocab_top,vocab_rows8,draft_fast,draft_tiled,graph,params_buf,profile,ops,_weight_bank:weight_bank,weights,embedding,output,ring,scratch,len:0,
            head,heads,kv,ff,rank,top,group,kernel,vocab,eps,base,cap,wave,lane})
    }
    fn w(&self,n:&str)->*mut c_void{self.weights[n]}
    fn ptr(&self,offset:usize)->*mut c_void{self.scratch.raw.cast::<f32>().wrapping_add(offset).cast()}
    fn rings(&self,layer:usize)->[*mut c_void;2] {
        let stride=self.spec.window*self.head*self.kv;
        [2*layer,2*layer+1].map(|i|self.ring.raw.cast::<u16>().wrapping_add(i*stride).cast())
    }
    fn mm(&self,w:*mut c_void,x:*mut c_void,y:*mut c_void,k:usize,n:usize,m:usize)->Result<()>{
        self.ops.run("q8",n.div_ceil(256/self.wave),m.div_ceil(4),256,0,params![w,x,y,k as i32,n as i32,m as i32])
    }
    fn mm_fast(&self,stream:*mut c_void,w:*mut c_void,x:*mut c_void,y:*mut c_void,k:usize,n:usize,m:usize)->Result<()>{
        self.ops.run_on(stream,"q8_fast",n.div_ceil(4),m.div_ceil(8),128,0,params![w,x,y,k as i32,n as i32,m as i32])
    }
    fn mm_tiled(&self,stream:*mut c_void,w:*mut c_void,x:*mut c_void,y:*mut c_void,k:usize,n:usize,m:usize)->Result<()>{
        let (op,rows_per_block)=match (m, n>=4096) {
            (8,true) => ("q8_tiled_m8_r2",16usize),
            (8,false) => ("q8_tiled_m8_r1",8usize),
            (7,true) => ("q8_tiled_m7_r2",16usize),
            (7,false) => ("q8_tiled_m7_r1",8usize),
            _ => return self.mm_fast(stream,w,x,y,k,n,m),
        };
        self.ops.run_on(stream,op,n.div_ceil(rows_per_block),1,256,0,params![w,x,y,k as i32,n as i32])
    }
    fn rms(&self,x:*mut c_void,scale:*mut c_void,width:usize,m:usize)->Result<()>{
        self.ops.run("rms",m,1,256,1024,params![x,scale,width as i32,self.eps])
    }
    fn rms_copy(&self,stream:*mut c_void,src:*mut c_void,dst:*mut c_void,scale:*mut c_void,width:usize,m:usize)->Result<()>{
        self.ops.run_on(stream,"rms_copy",m,1,256,0,params![src,dst,scale,width as i32,self.eps])
    }
    fn rope(&self,x:*mut c_void,heads:usize,m:usize,pos:usize)->Result<()>{
        self.ops.run("rope",m*heads,1,128,0,params![x,heads as i32,self.head as i32,pos as i32,self.base])
    }
    pub(crate) fn inject(&mut self,feedback:&TargetFeedback)->Result<()>{
        self.inject_checked(feedback,None)
    }
    pub(crate) fn inject_checked(&mut self,feedback:&TargetFeedback,diagnostic:Option<(&Runtime,&std::path::Path)>)->Result<()>{
        if feedback.position()!=self.len {return Err("draft feedback position mismatch".into());}
        let w=self.spec.width;
        let rows=feedback.rows;
        let features=feedback.input(&self.spec.taps,w)?;
        let cols=w*self.spec.taps.len();
        let proj=|wt:*mut c_void,x:*mut c_void,y:*mut c_void,k:usize,n:usize,m:usize| -> Result<()> {
            if self.draft_fast { self.mm_fast(ptr::null_mut(),wt,x,y,k,n,m) } else { self.mm(wt,x,y,k,n,m) }
        };
        for offset in (0..rows).step_by(64){
            let m=(rows-offset).min(64);
            let x=self.ptr(0);
            proj(self.w("fc.weight"),features.cast::<f32>().wrapping_add(offset*cols).cast(),x,cols,w,m)?;
            if let Some((rt,dir))=diagnostic {self.dump(rt,x,m*w*4,dir.join(format!("fc{offset}.f32")))?;}
            if self.draft_fast { self.rms_copy(ptr::null_mut(),x,x,self.w("enc.output_norm.weight"),w,m)?; }
            else { self.rms(x,self.w("enc.output_norm.weight"),w,m)?; }
            if let Some((rt,dir))=diagnostic {self.dump(rt,x,m*w*4,dir.join(format!("enc{offset}.f32")))?;}
            let kv=self.head*self.kv;
            let (k,v)=(self.ptr(m*w),self.ptr(m*(w+kv)));
            for layer in 0..self.spec.layers {
                let weight=|n:&str|self.w(&format!("blk.{layer}.{n}.weight"));
                proj(weight("attn_k"),x,k,w,kv,m)?;
                proj(weight("attn_v"),x,v,w,kv,m)?;
                self.rms(k,weight("attn_k_norm"),self.head,m*self.kv)?;
                self.rope(k,self.kv,m,self.len+offset)?;
                let [hk,hv]=self.rings(layer);
                self.ops.run("store",m,1,256,0,params![k,v,hk,hv,kv as i32,(self.len+offset) as i32,self.spec.window as i32])?;
            }
        }
        self.len+=rows;
        Ok(())
    }
    pub(crate) fn propose(&self,rt:&Runtime,anchor:usize)->Result<Vec<usize>>{
        self.propose_checked(rt,anchor,None,None)
    }
    fn launch_fast(&self,stream:*mut c_void,rt:&Runtime,dir:Option<&std::path::Path>,skip_row0:bool)->Result<()> {
        let (w,m)=(self.spec.width,self.spec.block);
        let at=|i:usize|self.ptr(i*m*self.lane);
        let [x,norm,coeff,conv,q,k,v,context,temp]=std::array::from_fn(at);
        let mark=|stage|if let Some(p)=&self.profile {p.mark(stage)} else {Ok(())};
        let d_params=self.params_buf.raw;
        self.ops.run_on(stream,"embed_param",m,1,256,0,params![self.embedding.raw,x,w as i32,d_params,self.spec.mask as i32])?;
        self.rms_copy(stream,x,x,self.w("token_embd_norm.weight"),w,m)?;
        mark("embedding_norm")?;
        let (qd,kd)=(self.head*self.heads,self.head*self.kv);
        let nc=2*self.kernel*(w/self.group);
        for layer in 0..self.spec.layers {
            let wt=|n:&str|self.w(&format!("blk.{layer}.{n}.weight"));
            let conv_op=|src:*mut c_void,dst:*mut c_void,stage:&str,side:i32,add:i32|self.ops.run_on(
                stream,"conv_res",w.div_ceil(256),m,256,0,
                params![src,coeff,self.w(&format!("blk.{layer}.{stage}_conv_base")),dst,w as i32,self.group as i32,self.kernel as i32,side,add]);
            // Attention stage
            self.rms_copy(stream,x,norm,wt("attn_norm"),w,m)?;
            self.mm_fast(stream,wt("attn_conv_proj"),norm,coeff,w,nc,m)?;
            conv_op(norm,conv,"attn",0,0)?;
            mark("norm_conv_projection_preconv")?;
            self.mm_fast(stream,wt("attn_q"),conv,q,w,qd,m)?;
            self.mm_fast(stream,wt("attn_k"),conv,k,w,kd,m)?;
            self.mm_fast(stream,wt("attn_v"),conv,v,w,kd,m)?;
            self.ops.run_on(stream,"rms_rope",m*self.heads,1,64,0,params![q,wt("attn_q_norm"),self.heads as i32,d_params,self.base,self.eps])?;
            self.ops.run_on(stream,"rms_rope",m*self.kv,1,64,0,params![k,wt("attn_k_norm"),self.kv as i32,d_params,self.base,self.eps])?;
            let [hk,hv]=self.rings(layer);
            self.ops.run_on(stream,"attn_fast",self.heads,m,256,(self.spec.window+m)*4,
                params![q,hk,hv,k,v,context,self.heads as i32,self.kv as i32,d_params,m as i32,self.spec.window as i32])?;
            self.mm_fast(stream,wt("attn_output"),context,temp,qd,w,m)?;
            mark("attention")?;
            conv_op(temp,x,"attn",1,1)?;
            mark("postconv_residual")?;
            // FFN stage
            self.rms_copy(stream,x,norm,wt("ffn_norm"),w,m)?;
            self.mm_fast(stream,wt("ffn_conv_proj"),norm,coeff,w,nc,m)?;
            conv_op(norm,conv,"ffn",0,0)?;
            mark("norm_conv_projection_preconv")?;
            self.ops.run_on(stream,"gate_up_silu",self.ff.div_ceil(4),m.div_ceil(8),128,0,
                params![wt("ffn_gate"),wt("ffn_up"),conv,k,w as i32,self.ff as i32,m as i32])?;
            self.mm_fast(stream,wt("ffn_down"),k,temp,self.ff,w,m)?;
            mark("ffn")?;
            conv_op(temp,x,"ffn",1,1)?;
            mark("postconv_residual")?;
            if let Some(dir)=dir {self.dump(rt,x,m*w*4,dir.join(format!("layer{layer}.f32")))?;}
        }
        self.rms_copy(stream,x,x,self.w("output_norm.weight"),w,m)?;
        let scores=at(9);
        let groups=self.vocab.div_ceil(256);
        let tiles=self.ptr(m*(9*self.lane+self.vocab));
        let best=self.ptr(m*(9*self.lane+self.vocab+groups*self.top));
        let (row0,active)=if skip_row0 {(1usize,m-1)} else {(0usize,m)};
        let x_sub=x.cast::<f32>().wrapping_add(row0*w).cast::<c_void>();
        let scores_sub=scores.cast::<f32>().wrapping_add(row0*self.vocab).cast::<c_void>();
        let q_sub=q.cast::<f32>().wrapping_add(row0*self.rank).cast::<c_void>();
        let tiles_sub=tiles.cast::<i32>().wrapping_add(row0*groups*self.top).cast::<c_void>();
        let best_sub=best.cast::<i32>().wrapping_add(row0*self.top).cast::<c_void>();
        self.mm_fast(stream,self.output.raw,x_sub,scores_sub,w,self.vocab,active)?;
        mark("output_norm_vocab")?;
        self.mm_fast(stream,self.w("selector_hidden.weight"),x_sub,q_sub,w,self.rank,active)?;
        self.ops.run_on(stream,if self.vocab_top {"tile_sort"}else{"top"},groups,active,256,
            if self.vocab_top {2048}else{1024},params![scores_sub,tiles_sub,self.vocab as i32,self.top as i32,groups as i32])?;
        self.ops.run_on(stream,if self.vocab_top {"parallel_merge"}else{"merge"},active,1,256,
            4*groups,params![scores_sub,tiles_sub,best_sub,self.vocab as i32,self.top as i32,groups as i32])?;
        if let Some(dir)=dir {
            self.dump(rt,scores,m*self.vocab*4,dir.join("logits.f32"))?;
            self.dump(rt,best,m*self.top*4,dir.join("top.i32"))?;
            let valid=self.len.min(self.spec.window)*self.head*self.kv*2;
            for i in 0..self.spec.layers {
                let [key,value]=self.rings(i);
                self.dump(rt,key,valid,dir.join(format!("k{i}.f16")))?;
                self.dump(rt,value,valid,dir.join(format!("v{i}.f16")))?;
            }
        }
        self.ops.run_on(stream,"lattice_param",(self.top*self.top).div_ceil(128),m-1,128,0,
            params![scores,best,q,self.w("selector_predecessor.weight"),self.w("selector_successor.weight"),
                    context,self.vocab as i32,self.rank as i32,self.top as i32,d_params,self.cap])?;
        if let Some(dir)=dir {self.dump(rt,context,(m-1)*self.top*self.top*4,dir.join("lattice.f32"))?;}
        self.ops.run_on(stream,"walk",1,1,1,0,params![best,context,k,self.top as i32,m as i32])?;
        mark("selector_top16_walk")?;
        Ok(())
    }
    fn launch_tiled(&self,stream:*mut c_void,rt:&Runtime,dir:Option<&std::path::Path>,skip_row0:bool)->Result<()> {
        let (w,m)=(self.spec.width,self.spec.block);
        let at=|i:usize|self.ptr(i*m*self.lane);
        let [x,norm,coeff,conv,q,k,v,context,temp]=std::array::from_fn(at);
        let mark=|stage|if let Some(p)=&self.profile {p.mark(stage)} else {Ok(())};
        let d_params=self.params_buf.raw;
        self.ops.run_on(stream,"embed_param",m,1,256,0,params![self.embedding.raw,x,w as i32,d_params,self.spec.mask as i32])?;
        self.rms_copy(stream,x,x,self.w("token_embd_norm.weight"),w,m)?;
        mark("embedding_norm")?;
        let (qd,kd)=(self.head*self.heads,self.head*self.kv);
        let nc=2*self.kernel*(w/self.group);
        let qkv_total=qd+2*kd;
        for layer in 0..self.spec.layers {
            let wt=|n:&str|self.w(&format!("blk.{layer}.{n}.weight"));
            let conv_op=|src:*mut c_void,dst:*mut c_void,stage:&str,side:i32,add:i32|self.ops.run_on(
                stream,"conv_res",w.div_ceil(256),m,256,0,
                params![src,coeff,self.w(&format!("blk.{layer}.{stage}_conv_base")),dst,w as i32,self.group as i32,self.kernel as i32,side,add]);
            // Attention stage (FP32 LDS-tiled QKV/output + vectorized attention)
            self.rms_copy(stream,x,norm,wt("attn_norm"),w,m)?;
            self.mm_tiled(stream,wt("attn_conv_proj"),norm,coeff,w,nc,m)?;
            conv_op(norm,conv,"attn",0,0)?;
            mark("norm_conv_projection_preconv")?;
            self.ops.run_on(stream,"qkv_tiled_m8",qkv_total.div_ceil(16),1,256,0,
                params![wt("attn_q"),wt("attn_k"),wt("attn_v"),conv,q,k,v,w as i32,qd as i32,kd as i32])?;
            self.ops.run_on(stream,"rms_rope",m*self.heads,1,64,0,params![q,wt("attn_q_norm"),self.heads as i32,d_params,self.base,self.eps])?;
            self.ops.run_on(stream,"rms_rope",m*self.kv,1,64,0,params![k,wt("attn_k_norm"),self.kv as i32,d_params,self.base,self.eps])?;
            let [hk,hv]=self.rings(layer);
            self.ops.run_on(stream,"attn_fast2",self.heads,m,256,(self.spec.window+m)*4,
                params![q,hk,hv,k,v,context,self.heads as i32,self.kv as i32,d_params,m as i32,self.spec.window as i32])?;
            self.mm_tiled(stream,wt("attn_output"),context,temp,qd,w,m)?;
            mark("attention")?;
            conv_op(temp,x,"attn",1,1)?;
            mark("postconv_residual")?;
            // FFN stage (FP32 LDS-tiled Gate+Up+SiLU + Down)
            self.rms_copy(stream,x,norm,wt("ffn_norm"),w,m)?;
            self.mm_tiled(stream,wt("ffn_conv_proj"),norm,coeff,w,nc,m)?;
            conv_op(norm,conv,"ffn",0,0)?;
            mark("norm_conv_projection_preconv")?;
            self.ops.run_on(stream,"gate_up_silu_tiled_m8",self.ff.div_ceil(8),1,256,0,
                params![wt("ffn_gate"),wt("ffn_up"),conv,k,w as i32,self.ff as i32])?;
            self.mm_tiled(stream,wt("ffn_down"),k,temp,self.ff,w,m)?;
            mark("ffn")?;
            conv_op(temp,x,"ffn",1,1)?;
            mark("postconv_residual")?;
            if let Some(dir)=dir {self.dump(rt,x,m*w*4,dir.join(format!("layer{layer}.f32")))?;}
        }
        let scores=at(9);
        let groups=self.vocab.div_ceil(256);
        let tiles=self.ptr(m*(9*self.lane+self.vocab));
        let best=self.ptr(m*(9*self.lane+self.vocab+groups*self.top));
        let (row0,active)=if skip_row0 {(1usize,m-1)} else {(0usize,m)};
        let x_sub=x.cast::<f32>().wrapping_add(row0*w).cast::<c_void>();
        let scores_sub=scores.cast::<f32>().wrapping_add(row0*self.vocab).cast::<c_void>();
        let q_sub=q.cast::<f32>().wrapping_add(row0*self.rank).cast::<c_void>();
        let tiles_sub=tiles.cast::<i32>().wrapping_add(row0*groups*self.top).cast::<c_void>();
        let best_sub=best.cast::<i32>().wrapping_add(row0*self.top).cast::<c_void>();
        self.rms_copy(stream,x_sub,x_sub,self.w("output_norm.weight"),w,active)?;
        self.mm_tiled(stream,self.output.raw,x_sub,scores_sub,w,self.vocab,active)?;
        mark("output_norm_vocab")?;
        self.mm_tiled(stream,self.w("selector_hidden.weight"),x_sub,q_sub,w,self.rank,active)?;
        self.ops.run_on(stream,if self.vocab_top {"tile_sort"}else{"top"},groups,active,256,
            if self.vocab_top {2048}else{1024},params![scores_sub,tiles_sub,self.vocab as i32,self.top as i32,groups as i32])?;
        self.ops.run_on(stream,if self.vocab_top {"parallel_merge"}else{"merge"},active,1,256,
            4*groups,params![scores_sub,tiles_sub,best_sub,self.vocab as i32,self.top as i32,groups as i32])?;
        if let Some(dir)=dir {
            self.dump(rt,scores,m*self.vocab*4,dir.join("logits.f32"))?;
            self.dump(rt,best,m*self.top*4,dir.join("top.i32"))?;
            let valid=self.len.min(self.spec.window)*self.head*self.kv*2;
            for i in 0..self.spec.layers {
                let [key,value]=self.rings(i);
                self.dump(rt,key,valid,dir.join(format!("k{i}.f16")))?;
                self.dump(rt,value,valid,dir.join(format!("v{i}.f16")))?;
            }
        }
        self.ops.run_on(stream,"lattice_param",(self.top*self.top).div_ceil(128),m-1,128,0,
            params![scores,best,q,self.w("selector_predecessor.weight"),self.w("selector_successor.weight"),
                    context,self.vocab as i32,self.rank as i32,self.top as i32,d_params,self.cap])?;
        if let Some(dir)=dir {self.dump(rt,context,(m-1)*self.top*self.top*4,dir.join("lattice.f32"))?;}
        self.ops.run_on(stream,"walk",1,1,1,0,params![best,context,k,self.top as i32,m as i32])?;
        mark("selector_top16_walk")?;
        Ok(())
    }
    pub(crate) fn propose_checked(&self,rt:&Runtime,anchor:usize,dir:Option<&std::path::Path>,mut timing:Option<&mut f64>)->Result<Vec<usize>>{
        if anchor>=self.vocab{return Err("invalid draft anchor".into());}
        let (w,m)=(self.spec.width,self.spec.block);
        let at=|i:usize|self.ptr(i*m*self.lane);
        let [x,norm,coeff,conv,q,k,v,context,temp]=std::array::from_fn(at);
        let profile_start=std::time::Instant::now();
        if let Some(p)=&self.profile {p.start(&rt._hip,16+8*self.spec.layers)?;}
        let mark=|stage|if let Some(p)=&self.profile {p.mark(stage)} else {Ok(())};
        let events=timing.as_ref().map(|_|hip_events::Events::<2>::new(&rt._hip)).transpose()?;
        if let Some(e)=&events {e.mark(0)?;}
        if self.draft_fast {
            let host_params=[anchor as i32,self.len as i32];
            unsafe {status("upload draft params",rt.copy_counted(self.params_buf.raw,host_params.as_ptr().cast(),8,1))?;}
            let launch=|stream:*mut c_void,diag:Option<&std::path::Path>,skip_row0:bool| {
                if self.draft_tiled { self.launch_tiled(stream,rt,diag,skip_row0) }
                else { self.launch_fast(stream,rt,diag,skip_row0) }
            };
            if let Some(graph)=self.graph.as_ref().filter(|_|dir.is_none() && self.profile.is_none()) {
                if graph.ready() {
                    graph.replay()?;
                } else {
                    graph.capture_and_run(|stream|launch(stream,None,true))?;
                }
            } else {
                launch(ptr::null_mut(),dir,dir.is_none())?;
            }
            let mut ids=vec![0i32;m-1];
            if let Some(e)=&events {e.mark(1)?;}
            let submitted_ms=profile_start.elapsed().as_secs_f64()*1000.;
            unsafe {status("read draft proposal",rt.copy_counted(ids.as_mut_ptr().cast(),k,ids.len()*4,2))?;}
            if let Some(p)=&self.profile {eprintln!("DRAFT_HOST position={} submitted_ms={} readback_ms={}",self.len,submitted_ms,profile_start.elapsed().as_secs_f64()*1000.-submitted_ms);p.report_named("DRAFT_PROFILE",profile_start,self.len,m)?;}
            if let Some((e,t))=events.as_ref().zip(timing.as_mut()){**t=e.interval(0)?;}
            return ids.into_iter().map(|id|usize::try_from(id).ok().filter(|&i|i<self.vocab).ok_or_else(||"invalid proposed ID".into())).collect();
        }
        self.ops.run("embedding",m,1,256,0,params![self.embedding.raw,x,w as i32,anchor as i32,self.spec.mask as i32])?;
        self.rms(x,self.w("token_embd_norm.weight"),w,m)?;
        mark("embedding_norm")?;
        let (qd,kd)=(self.head*self.heads,self.head*self.kv);
        let nc=2*self.kernel*(w/self.group);
        for layer in 0..self.spec.layers {
            let wt=|n:&str|self.w(&format!("blk.{layer}.{n}.weight"));
            let convolution=|src:*mut c_void,dst:*mut c_void,stage:&str,side:i32|self.ops.run("conv",w.div_ceil(256),m,256,0,
                params![src,coeff,self.w(&format!("blk.{layer}.{stage}_conv_base")),dst,w as i32,self.group as i32,self.kernel as i32,side]);
            for stage in ["attn","ffn"] {
                unsafe {status("copy draft residual",rt.copy_counted(norm,x,m*w*4,3))?;}
                self.rms(norm,wt(&format!("{stage}_norm")),w,m)?;
                self.mm(wt(&format!("{stage}_conv_proj")),norm,coeff,w,nc,m)?;
                convolution(norm,conv,stage,0)?;
                mark("norm_conv_projection_preconv")?;
                if stage=="attn" {
                    self.mm(wt("attn_q"),conv,q,w,qd,m)?;
                    self.mm(wt("attn_k"),conv,k,w,kd,m)?;
                    self.mm(wt("attn_v"),conv,v,w,kd,m)?;
                    self.rms(q,wt("attn_q_norm"),self.head,m*self.heads)?;
                    self.rms(k,wt("attn_k_norm"),self.head,m*self.kv)?;
                    self.rope(q,self.heads,m,self.len)?;
                    self.rope(k,self.kv,m,self.len)?;
                    let [hk,hv]=self.rings(layer);
                    self.ops.run("attention",self.heads,m,256,(self.spec.window+m)*4,
                        params![q,hk,hv,k,v,context,self.heads as i32,self.kv as i32,self.head as i32,self.len as i32,m as i32,self.spec.window as i32])?;
                    self.mm(wt("attn_output"),context,temp,qd,w,m)?;
                }else{
                    self.mm(wt("ffn_gate"),conv,q,w,self.ff,m)?;
                    self.mm(wt("ffn_up"),conv,k,w,self.ff,m)?;
                    self.ops.run("elementwise",(m*self.ff).div_ceil(256),1,256,0,params![q,k,(m*self.ff) as i32,1i32])?;
                    self.mm(wt("ffn_down"),k,temp,self.ff,w,m)?;
                }
                mark(if stage=="attn" {"attention"}else{"ffn"})?;
                convolution(temp,conv,stage,1)?;
                self.ops.run("elementwise",(m*w).div_ceil(256),1,256,0,params![conv,x,(m*w) as i32,0i32])?;
                mark("postconv_residual")?;
            }
            if let Some(dir)=dir {self.dump(rt,x,m*w*4,dir.join(format!("layer{layer}.f32")))?;}
        }
        self.rms(x,self.w("output_norm.weight"),w,m)?;
        let scores=at(9);
        if self.vocab_rows8 {
            self.ops.run("vocab8",self.vocab.div_ceil(256/self.wave),m.div_ceil(8),256,0,
                params![self.output.raw,x,scores,w as i32,self.vocab as i32,m as i32])?;
        } else {self.mm(self.output.raw,x,scores,w,self.vocab,m)?;}
        mark("output_norm_vocab")?;
        self.mm(self.w("selector_hidden.weight"),x,q,w,self.rank,m)?;
        let groups=self.vocab.div_ceil(256);
        let tiles=self.ptr(m*(9*self.lane+self.vocab));
        let best=self.ptr(m*(9*self.lane+self.vocab+groups*self.top));
        self.ops.run(if self.vocab_top {"tile_sort"}else{"top"},groups,m,256,if self.vocab_top {2048}else{1024},params![scores,tiles,self.vocab as i32,self.top as i32,groups as i32])?;
        self.ops.run(if self.vocab_top {"parallel_merge"}else{"merge"},m,1,256,4*groups,params![scores,tiles,best,self.vocab as i32,self.top as i32,groups as i32])?;
        if let Some(dir)=dir {
            self.dump(rt,scores,m*self.vocab*4,dir.join("logits.f32"))?;
            self.dump(rt,best,m*self.top*4,dir.join("top.i32"))?;
            let valid=self.len.min(self.spec.window)*self.head*self.kv*2;
            for i in 0..self.spec.layers {
                let [key,value]=self.rings(i);
                self.dump(rt,key,valid,dir.join(format!("k{i}.f16")))?;
                self.dump(rt,value,valid,dir.join(format!("v{i}.f16")))?;
            }
        }
        self.ops.run("lattice",(self.top*self.top).div_ceil(128),m-1,128,0,params![scores,best,q,self.w("selector_predecessor.weight"),
            self.w("selector_successor.weight"),context,self.vocab as i32,self.rank as i32,self.top as i32,anchor as i32,self.cap])?;
        if let Some(dir)=dir {self.dump(rt,context,(m-1)*self.top*self.top*4,dir.join("lattice.f32"))?;}
        self.ops.run("walk",1,1,1,0,params![best,context,k,self.top as i32,m as i32])?;
        mark("selector_top16_walk")?;
        let mut ids=vec![0i32;m-1];
        if let Some(e)=&events {e.mark(1)?;}
        let submitted_ms=profile_start.elapsed().as_secs_f64()*1000.;
        unsafe {status("read draft proposal",rt.copy_counted(ids.as_mut_ptr().cast(),k,ids.len()*4,2))?;}
        if let Some(p)=&self.profile {eprintln!("DRAFT_HOST position={} submitted_ms={} readback_ms={}",self.len,submitted_ms,profile_start.elapsed().as_secs_f64()*1000.-submitted_ms);p.report_named("DRAFT_PROFILE",profile_start,self.len,m)?;}
        if let Some((e,t))=events.as_ref().zip(timing.as_mut()){**t=e.interval(0)?;}
        ids.into_iter().map(|id|usize::try_from(id).ok().filter(|&i|i<self.vocab).ok_or_else(||"invalid proposed ID".into())).collect()
    }
    fn dump(&self,rt:&Runtime,src:*mut c_void,bytes:usize,path:std::path::PathBuf)->Result<()>{
        let mut output=vec![0u8;bytes];
        unsafe {status("read draft diagnostic",rt.copy_counted(output.as_mut_ptr().cast(),src,bytes,2))?;}
        std::fs::write(path,output)?;
        Ok(())
    }
}
