use super::*;

#[derive(Clone, Copy)]
pub(crate) struct DeviceVisit {
    pub(super) entry_projections: Option<[*mut c_void;2]>,
    pub(super) entry_o: Option<*mut c_void>,
    pub(super) inputs: [*mut c_void;3],
    pub(super) packed_inputs: Option<[*mut c_void;3]>,
    pub(super) residual: *mut c_void,
    pub(super) snapshots: *mut c_void,
    pub(super) depth: usize,
    pub(super) message: *mut c_void,
}

pub(super) struct ResidentGraph {
    pub(super) capture: Option<super::super::step_graph::StepGraph>,
    arena: RefCell<Option<Buffer>>,
    entry: RefCell<Option<Buffer>>,
    entry_active: std::cell::Cell<bool>,
    entry_params: std::cell::Cell<[[u32;4];16]>,
    selected_params: std::cell::Cell<Option<[u32;4]>>,
    entry_enabled: bool,
    entry_kernels: Option<[KernelModule;3]>,
    entry_o: RefCell<Option<Buffer>>,
    attention_work: RefCell<Option<Buffer>>,
    o_active: std::cell::Cell<bool>,
    copy_row: KernelModule,
    pub(super) dynamic: KernelModule,
    embedding: KernelModule,
    vocabulary: [KernelModule;2],
    pub(super) complete: bool,
    timer: Option<super::super::hip_events::Events>,
    sums: std::cell::Cell<[f64;4]>,
    pub(super) output: std::cell::Cell<*mut c_void>,
}

impl ResidentGraph {
    pub(super) fn new(rt:&Runtime,complete:bool)->Result<Self>{
        let image=crate::hip_core::hip_images!("decode-state");
        let vocab=crate::hip_core::hip_images!("decode-vocab");
        let timer=if std::env::var_os("INKLING_DECODE_DETAIL").is_some(){
            Some(super::super::hip_events::Events::new(&rt._hip)?)
        }else{None};
        let capture = match std::env::var("INKLING_DECODE_D2C").as_deref() {
            Ok("1") if super::super::decode_launch_profile_enabled()? || ["INKLING_DECODE_DETAIL","INKLING_DECODE_KV_PROFILE"].iter().any(|k|std::env::var_os(k).is_some()) =>
                return Err("HIP Graph capture requires per-kernel diagnostic events disabled".into()),
            Ok("1") if complete && rt.capabilities.supports_graph => Some(super::super::step_graph::StepGraph::new(rt)?),
            Ok("1") => return Err("D2c requires full resident decode and HIP Graph support".into()),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("INKLING_DECODE_D2C expects 0 or 1".into()),
        };
        Ok(Self{capture,timer,sums:Default::default(),arena:Default::default(),output:Default::default(),complete,
            entry:Default::default(),entry_active:Default::default(),entry_params:Default::default(),selected_params:Default::default(),
            entry_enabled:std::env::var("INKLING_D3A_ENTRY_QKV").as_deref()==Ok("1"),
            entry_kernels:if std::env::var("INKLING_D3A_ENTRY_O").as_deref()==Ok("1") {
                let relative=crate::hip_core::hip_images!("decode-batch-relative");
                Some([rt.load_module(crate::hip_core::hip_images!("decode-batch-kv"),c"decode_batch_swa_kv")?,
                    rt.load_module(relative,c"decode_relative_rows")?,rt.load_module(relative,c"decode_relative_clip")?])
            }else{None},entry_o:Default::default(),attention_work:Default::default(),o_active:Default::default(),
            copy_row:rt.load_module(image,c"decode_state_row")?,dynamic:rt.load_module(image,c"decode_conv_params")?,
            embedding:rt.load_module(crate::hip_core::hip_images!("prefill-embedding"),c"embed_q8")?,
            vocabulary:[rt.load_module(vocab,c"vocab_rows")?,rt.load_module(vocab,c"vocab_select")?]})
    }
    fn start(&self,rt:&Runtime)->Result<()> {
        if let Some(e)=self.timer.as_ref().filter(|_|rt.decode_events_active.get()){e.start()?;}
        Ok(())
    }
    fn end(&self,rt:&Runtime,bucket:usize)->Result<()> {
        if let Some(e)=self.timer.as_ref().filter(|_|rt.decode_events_active.get()){
            let mut sums=self.sums.get();sums[bucket]+=e.finish()?;self.sums.set(sums);
        }
        Ok(())
    }
    pub(super) fn row(&self,i:usize)->*mut c_void {
        self.arena.borrow().as_ref().unwrap().raw.cast::<f32>().wrapping_add(i*MODEL).cast()
    }
    fn copy(&self,src:*mut c_void,dst:*mut c_void,norm:bool)->Result<()> {
        launch(&self.copy_row,"decode snapshot",[1,1],256,if norm {(MODEL*4) as u32}else{0},
            args!(src,dst,MODEL as i32,i32::from(norm)))
    }
}

// The arena lives across steps. Rows 0..4 hold normalized snapshots, 4 the
// prelude, 5..7 the previous pass, 7..11 its messages, and 11..14 Q/K/V.
// The remaining rows hold non-overlapping projection and mixing temporaries.
impl DecodeAttention {
    pub(crate) fn supports_entry_batch(&self,rt:&Runtime)->bool {
        self.graph.as_ref().is_some_and(|g|g.entry_enabled && g.complete)
            && rt.small_batch_q8.is_some() && rt.control_projection.is_some()
    }
    pub(crate) fn set_entry_batch(&self,active:bool) {
        let g=self.graph.as_ref().unwrap();
        if !active {self.set_entry_o(false);}
        if !active {g.selected_params.set(None);}
        if g.entry_active.replace(active)!=active {self.invalidate_capture();}
    }
    pub(crate) fn set_entry_o(&self,active:bool) {
        if self.graph.as_ref().unwrap().o_active.replace(active)!=active {self.invalidate_capture();}
    }
    pub(crate) fn supports_entry_o(&self,rt:&Runtime)->bool {
        self.graph.as_ref().is_some_and(|g|g.entry_kernels.is_some()) && self.relative_rows.is_some()
            && rt.small_batch_qk.is_some() && rt.small_batch_value.is_some()
    }
    pub(crate) fn prepare_entry_batch(&self,rt:&Runtime,ids:&[usize],embedding:&[u8],
        embedding_norm:&[f32],attn_norm:&[f32],weights:[&[u8];4],position:usize,history:(usize,usize),
        seed:Option<[&std::collections::VecDeque<Vec<f32>>;2]>)->Result<()> {
        let count=ids.len();
        let blocks=MODEL/32;
        if !(2..=16).contains(&count) || embedding_norm.len()!=MODEL || attn_norm.len()!=MODEL ||
            ids.iter().any(|&id|id>=embedding.len()/(blocks*34)) ||
            weights.iter().zip([WIDTH,WIDTH,KV,KV]).any(|(w,n)|w.len()!=n*blocks*34) {
            return Err("invalid entry projection layout".into());
        }
        let g=self.graph.as_ref().unwrap();
        // Captured visits reference only the two fixed destination rows at the front.
        // Reserve the maximum once so changing candidate count never moves them.
        let pair=2*(WIDTH+KV);
        rt.scratch_buffer(&mut g.arena.borrow_mut(),28*MODEL*4)?;
        let seed_space=if g.entry_kernels.is_some(){8*KV}else{0};
        let base=rt.scratch_buffer(&mut g.entry.borrow_mut(),(17*pair+16*MODEL+80+seed_space)*4+16*blocks*34)?.raw;
        let at=|offset|base.cast::<f32>().wrapping_add(offset).cast::<c_void>();
        let rows=at(17*pair);
        let token_ids=at(17*pair+16*MODEL);
        let packed=at(17*pair+16*MODEL+80+seed_space);
        let mut words=[0u32;80];
        let mut params=[[0u32;4];16];
        for (i,&id) in ids.iter().enumerate(){
            words[i]=id.try_into()?;
            params[i]=[words[i],(position+i+1).try_into()?,(history.0+i).min(3) as u32,((history.1+i)%4) as u32];
            words[count+4*i..count+4*(i+1)].copy_from_slice(&params[i]);
        }
        let mut seeded;
        let payload=if let Some(seeds)=seed {
            if seeds.iter().any(|s|s.len()!=position.min(3) || s.iter().any(|r|r.len()!=KV)){
                return Err("missing entry convolution seed".into());
            }
            seeded=vec![0u32;5*count+8*KV];
            seeded[..5*count].copy_from_slice(&words[..5*count]);
            for (ch,rows) in seeds.iter().enumerate(){for (lag,row) in rows.iter().enumerate(){
                let offset=5*count+(4*ch+(position-1-lag)%4)*KV;
                for (dst,v) in seeded[offset..offset+KV].iter_mut().zip(row){*dst=v.to_bits();}
            }}
            seeded.as_slice()
        }else{&words[..5*count]};
        unsafe{status("upload entry tokens and step arguments",rt.copy_counted(token_ids,payload.as_ptr().cast(),size_of_val(payload),1))?;}
        g.entry_params.set(params);
        launch(&g.embedding,"entry batch embedding",[count as u32,1],256,0,
            args!(rt.resident_view(embedding)?.raw,token_ids,rt.resident_view(embedding_norm)?.raw,rows))?;
        let norm=rt.resident_view(attn_norm)?.raw;
        launch(&rt.control_projection.as_ref().unwrap()[0],"entry batch norm and pack",[count as u32,1],256,0,
            args!(rows,packed,norm,norm,norm))?;
        let kernel=rt.small_batch_q8.as_ref().unwrap();
        for (bank,n,out) in [(0,WIDTH,at(pair)),(2,KV,at(pair+16*2*WIDTH))] {
            launch(kernel,"entry batch Q8 projection",[(2*n).div_ceil(4) as u32,1],128,0,
                args!(rt.resident_view(weights[bank])?.raw,rt.resident_view(weights[bank+1])?.raw,
                      packed,out,blocks as i32,n as i32,n as i32,count as i32))?;
        }
        Ok(())
    }
    pub(crate) fn select_entry_row(&self,output:&crate::hip::ForwardOutput,row:usize)->Result<()> {
        let g=self.graph.as_ref().unwrap();
        let buf=g.entry.borrow();
        let base=buf.as_ref().ok_or("missing entry projection rows")?.raw.cast::<f32>();
        let pair=2*(WIDTH+KV);
        if g.o_active.get() {
            let o=g.entry_o.borrow();
            let dst=o.as_ref().unwrap().raw;
            unsafe {status("select entry O row",(output.copy_async)(dst,
                dst.cast::<f32>().wrapping_add((row+1)*MODEL).cast(),MODEL*4,3,ptr::null_mut()))?;}
        }
        for (src,dst,n) in [(pair+row*2*WIDTH,base.cast(),if g.o_active.get(){0}else{2*WIDTH}),(pair+16*2*WIDTH+row*2*KV,base.wrapping_add(2*WIDTH).cast(),2*KV),
            (17*pair+16*MODEL+output.tokens+4*row,g.row(26),4)] {
            if n==0 {continue;}
            unsafe {status("select entry projection row",(output.copy_async)(dst,
                base.wrapping_add(src).cast(),n*4,3,ptr::null_mut()))?;}
        }
        g.selected_params.set(Some(g.entry_params.get()[row]));
        Ok(())
    }

    pub(crate) fn prepare_entry_o(&self,rt:&Runtime,count:usize,position:usize,capacity:usize,window:usize,
        prompt:&crate::hip::PromptKv,history:&LayerHistory,
        conv:[&[f32];2],q_clip:&[f32],relative:&[u8],sink:&[u8],rel_clip:&[f32],table:&[f32],o:&[u8])->Result<()> {
        let channels=WIDTH/HEADS;
        let group=WIDTH/KV;
        let span=rel_clip.len()/HEADS;
        if !(2..=16).contains(&count) || position+count>capacity || window==0 || prompt.columns!=KV ||
            prompt.tokens>position || conv.iter().any(|w|w.len()!=4*KV) || q_clip.len()!=WIDTH ||
            span!=16 || rel_clip.len()!=span*HEADS || relative.len()!=span*HEADS*(MODEL/32)*34 ||
            sink.len()!=HEADS*MODEL*2 || table.is_empty() || table.len()%span!=0 || o.len()!=MODEL*(WIDTH/32)*34 {
            return Err("invalid entry attention layout".into());
        }
        let prefix_end=prompt.tokens;
        if prefix_end<position && !history.device_range.as_ref().is_some_and(|r|r.start<=prefix_end && r.end==position) {
            return Err("noncontiguous entry KV history".into());
        }
        let g=self.graph.as_ref().unwrap();
        let null=ptr::null_mut::<c_void>();
        let pair=2*(WIDTH+KV);
        let entry=g.entry.borrow();
        let base=entry.as_ref().ok_or("missing entry projections")?.raw.cast::<f32>();
        let entry_word=|offset|base.wrapping_add(offset).cast::<c_void>();
        let packed=entry_word(17*pair+16*MODEL+80+8*KV).cast::<u8>();
        let max_len=(position+count).min(window);
        let score_words=max_len*count*HEADS;
        let param_words=(span+1)*HEADS;
        let packed_pitch=WIDTH/32*34;
        let words=count*(2*KV+2*WIDTH+param_words)+score_words;
        let scratch=rt.scratch_buffer(&mut g.attention_work.borrow_mut(),words*4+count*packed_pitch)?.raw.cast::<f32>();
        let at=|offset|scratch.wrapping_add(offset).cast::<c_void>();
        let kv_at=0;
        let query_at=kv_at+count*2*KV;
        let params_at=query_at+count*WIDTH;
        let scores_at=params_at+count*param_words;
        let attended_at=scores_at+score_words;
        let o_input=at(words).cast::<u8>();
        let ring=if let Some(b)=&history.raw_kv {b.raw} else {
            if prefix_end!=position {return Err("missing entry convolution history".into());}
            entry_word(17*pair+16*MODEL+5*count)
        };
        let [k,rows,clip]=g.entry_kernels.as_ref().unwrap();
        unsafe{status("entry batch convolved KV",(k.launch)(k.kernel,(KV/channels) as u32,2,count as u32,channels as u32,1,1,
            (channels*4) as u32,ptr::null_mut(),args!(entry_word(pair+16*2*WIDTH),ring,rt.resident_view(conv[0])?.raw,
            rt.resident_view(conv[1])?.raw,at(kv_at),position as i32,KV as i32,22.627417f32,null).as_mut_ptr(),ptr::null_mut()))?;}
        let wave=self.relative_rows.as_ref().unwrap().2;
        let (rw,sw,rc,qc)=(rt.resident_view(relative)?.raw,rt.resident_view(sink)?.raw,rt.resident_view(rel_clip)?.raw,rt.resident_view(q_clip)?.raw);
        let grid=[HEADS as u32,count as u32];
        launch(rows,"entry relative and sink",[param_words as u32,count as u32],128,((MODEL/32*9).max(256)*4) as u32,
            args!(rw,packed,sw,entry_word(17*pair),rc,at(params_at),MODEL as i32,(span*HEADS) as i32,0i32,i32::from(wave)))?;
        launch(clip,"entry relative clip",grid,32,(span*4) as u32,args!(at(params_at),span as i32))?;
        launch(&self.clip,"entry query clip",grid,channels as u32,0,args!(entry_word(pair),null,qc,null,null,
            at(query_at),null,0i32,WIDTH as i32,KV as i32,WIDTH as i32))?;
        let committed=history.kv.buffer.as_ref().map_or(null,|b|b.raw);
        let start=(position+1).saturating_sub(window);
        launch(rt.small_batch_qk.as_ref().unwrap(),"entry causal QK",[(position+count-start).div_ceil(32) as u32,HEADS as u32],
            128,(channels*33*4) as u32,args!(prompt.keys.raw,committed,at(kv_at),at(query_at),at(scores_at),
            prefix_end as i32,position as i32,capacity as i32,KV as i32,(2*KV) as i32,(2*KV) as i32,group as i32,
            channels as i32,count as i32,window as i32))?;
        launch(rt.small_batch_value.as_ref().unwrap(),"entry causal value",[HEADS as u32,count as u32],128,((max_len+1)*4) as u32,
            args!(at(scores_at),rt.resident_view(table)?.raw,at(params_at),prompt.values.raw,committed.cast::<f32>().wrapping_add(KV),
            at(kv_at+KV),at(attended_at),(table.len()/span) as i32,(position+1) as i32,window as i32,prefix_end as i32,
            capacity as i32,KV as i32,(2*KV) as i32,(2*KV) as i32,channels as i32,group as i32,1./(channels as f32).sqrt(),span as i32))?;
        launch(&self.gate,"entry gate and pack",grid,channels as u32,0,
            args!(at(attended_at),entry_word(pair),o_input,WIDTH as i32))?;
        let dst=rt.scratch_buffer(&mut g.entry_o.borrow_mut(),17*MODEL*4)?.raw.cast::<f32>().wrapping_add(MODEL);
        launch(rt.small_batch_q8.as_ref().unwrap(),"entry batch O projection",[MODEL.div_ceil(4) as u32,1],128,0,
            args!(rt.resident_view(o)?.raw,null,o_input,dst,(WIDTH/32) as i32,MODEL as i32,0i32,count as i32))
    }
    pub(crate) fn state_gpu_ms(&self)->Option<[f64;4]>{self.graph.as_ref().map(|g|g.sums.get())}
    pub(crate) fn resident_mode(&self)->Option<bool>{self.graph.as_ref().map(|g|g.complete)}

    pub(crate) fn uses_capture(&self) -> bool {
        self.graph.as_ref().is_some_and(|g|g.capture.is_some())
    }
    pub(crate) fn capture_primed(&self) -> bool {
        self.graph.as_ref().and_then(|g|g.capture.as_ref()).is_some_and(|c|c.primed.get())
    }
    pub(crate) fn bind_capture(&self, bindings: impl Iterator<Item=Option<[usize;3]>>) -> bool {
        let c=self.graph.as_ref().unwrap().capture.as_ref().unwrap();
        if c.ready() {
            if bindings.ne(c.bindings.borrow().iter().copied().map(Some)) {
                c.clear();
                return false;
            }
        } else {
            let Some(rows)=bindings.collect::<Option<Vec<_>>>() else {return false;};
            c.bindings.replace(rows);
        }
        true
    }
    pub(crate) fn prime_capture(&self) {
        if let Some(c)=self.graph.as_ref().and_then(|g|g.capture.as_ref()){c.primed.set(true);}
    }
    pub(crate) fn invalidate_capture(&self) {
        if let Some(capture) = self.graph.as_ref().and_then(|g|g.capture.as_ref()) { capture.clear(); }
    }
    pub(crate) fn replay_token(&self, rt: &Runtime, params: &[u32;4], greedy: bool,
        sample: Option<crate::hip::GpuSampleParams>, vocab: usize,
        batch:Option<(&crate::hip::ForwardOutput,usize)>)
        -> Result<Option<(Vec<f32>,Option<usize>)>> {
        let g = self.graph.as_ref().unwrap();
        let Some(capture) = g.capture.as_ref().filter(|c|c.ready()) else {return Ok(None);};
        let use_gpu_sample = batch.is_none() && sample.is_some() && self.gpu_sample.is_some();
        let mode = if use_gpu_sample { 2u8 } else { u8::from(greedy) };
        if capture.mode.get()!=mode {capture.clear();return Ok(None);}
        if use_gpu_sample {
            #[repr(C)]
            struct StepAndSample { step: [u32; 4], sample: crate::hip::GpuSampleParams }
            let payload = StepAndSample { step: *params, sample: sample.unwrap() };
            unsafe {status("upload decode step and sample",rt.copy_counted(g.row(26),ptr::from_ref(&payload).cast(),size_of_val(&payload),1))?;}
        } else if g.selected_params.get().as_ref()!=Some(params) {
            unsafe {status("upload decode step",rt.copy_counted(g.row(26),params.as_ptr().cast(),size_of_val(params),1))?;}
        }
        capture.replay()?;
        let output = capture.output.get();
        let result = if let Some((dest,i))=batch {dest.store(i,output)?; (Vec::new(),None)} else if use_gpu_sample {
            let mut id = -1i32;
            unsafe {status("read graph sampled token",rt.copy_counted(ptr::from_mut(&mut id).cast(),output,4,2))?;}
            if id == -2 {
                let mut logits=vec![0.;vocab];
                rt.finish_projection(capture.scores.get(),&mut logits)?;
                (logits,None)
            } else if let Some(idx) = usize::try_from(id).ok().filter(|&i| i < vocab) {
                (Vec::new(),Some(idx))
            } else {
                return Err("invalid replayed GPU sampled vocabulary ID".into());
            }
        } else if greedy {
            let mut id = u32::MAX;
            unsafe {status("read graph token",rt.copy_counted(ptr::from_mut(&mut id).cast(),output,4,2))?;}
            if id as usize >= vocab {return Err("invalid replayed vocabulary ID".into());}
            (Vec::new(),Some(id as usize))
        } else {
            let mut logits=vec![0.;vocab];
            rt.finish_projection(output,&mut logits)?;
            (logits,None)
        };
        for slot in &mut self.storage.borrow_mut().slots {slot.end=params[1] as usize;}
        Ok(Some(result))
    }

    pub(crate) fn start_token(&self,rt:&Runtime,id:u32,embedding:&[u8],scale:&[f32],host:&[f32],
        step:Option<[u32;4]>,sample:Option<crate::hip::GpuSampleParams>)->Result<()>{
        let g=self.graph.as_ref().unwrap();
        let row_bytes=MODEL/32*34;
        if scale.len()!=MODEL || embedding.len()/row_bytes<=id as usize {
            return Err("invalid resident embedding layout or token ID".into());
        }
        rt.scratch_buffer(&mut g.arena.borrow_mut(),28*MODEL*4)?;
        g.sums.set([0.;4]);
        let x=g.row(25);
        if g.complete {
            let token=g.row(26);
            if let Some(params) = step {
                if let Some(sp) = sample.filter(|_| self.gpu_sample.is_some()) {
                    #[repr(C)]
                    struct StepAndSample { step: [u32; 4], sample: crate::hip::GpuSampleParams }
                    let payload = StepAndSample { step: params, sample: sp };
                    unsafe {status("upload decode step and sample",rt.copy_counted(token,ptr::from_ref(&payload).cast(),size_of_val(&payload),1))?;}
                } else if g.selected_params.get()!=Some(params) {
                    unsafe {status("upload decode step",rt.copy_counted(token,params.as_ptr().cast(),size_of_val(&params),1))?;}
                }
                g.capture.as_ref().unwrap().begin()?;
            } else {
                if let Some(sp) = sample.filter(|_| self.gpu_sample.is_some()) {
                    let sp_dst = token.cast::<u8>().wrapping_add(16).cast::<c_void>();
                    unsafe {status("upload decode sample params",rt.copy_counted(sp_dst,ptr::from_ref(&sp).cast(),size_of_val(&sp),1))?;}
                }
                if g.selected_params.get().map(|p|p[0])!=Some(id) {
                    unsafe {status("decode token ID",rt.copy_counted(token,ptr::from_ref(&id).cast(),4,1))?;}
                }
            }
            launch(&g.embedding,"decode embedding",[1,1],256,0,
                args!(rt.resident_view(embedding)?.raw,token,rt.resident_view(scale)?.raw,x))?;
        }else{
            if host.len()!=MODEL{return Err("invalid embedding row".into());}
            unsafe{status("upload decode embedding",rt.copy_counted(x,host.as_ptr().cast(),MODEL*4,1))?;}
        }
        g.output.set(x);
        Ok(())
    }

    pub(super) fn normalize_row(&self, name: &'static str, row: *mut c_void, half: *mut c_void, scale: *mut c_void) -> Result<()> {
        if let Some(kernel) = &self.parallel_norm {
            launch(kernel,name,[1,1],256,0,args!(row,half,scale,MODEL as i32))
        } else {
            launch(&self.normalize,name,[1,1],256,0,args!(row,half,scale))
        }
    }

    pub(super) fn score_rows(&self, name: &'static str, row: *mut c_void, history: *mut c_void,
        query: *mut c_void, current: *mut c_void, scores: *mut c_void, depth: i32, queries: usize) -> Result<()> {
        let grid = [depth as u32+1,1];
        if let Some(kernel) = &self.ordered_scores {
            launch(kernel,name,grid,256,(MODEL*queries*4) as u32,args!(row,history,query,current,scores,
                depth,MODEL as i32,queries as i32,(MODEL as f32).sqrt()))
        } else {
            debug_assert_eq!(queries,1);
            launch(&self.mix_scores,name,grid,256,0,args!(row,history,query,current,scores,depth))
        }
    }

    pub(super) fn mix_fused(&self,x:*mut c_void,history:*mut c_void,q:*mut c_void,out:*mut c_void,
        depth:i32,queries:usize,stride:usize)->Result<bool> {
        let Some([kernel,_])=&self.fused_state else {return Ok(false);};
        let scratch=(MODEL+1)*(depth as usize+1)*4;
        if scratch>48*1024 {return Ok(false);}
        launch(kernel,"decode ordered residual mix",[queries as u32,1],256,scratch as u32,
            args!(x,history,q,out,MODEL as i32,depth,stride as i32,(MODEL as f32).sqrt()))?;
        Ok(true)
    }
    pub(super) fn norm_down(&self,x:*mut c_void,msg:*mut c_void,w:*mut c_void,rank:*mut c_void,rows:usize)->Result<bool>{
        let Some([_,kernel])=&self.fused_state else {return Ok(false);};
        let scratch=4*MODEL*4;
        if scratch>48*1024 {return Ok(false);}
        launch(kernel,"decode normalized control Down",[rows as u32,1],256,scratch as u32,
            args!(x,msg,w,rank,MODEL as i32))?;
        Ok(true)
    }

    fn mix_one(&self,src:*mut c_void,snap:*mut c_void,depth:usize,q:*mut c_void,dst:*mut c_void)->Result<()>{
        let g=self.graph.as_ref().unwrap();
        if self.mix_fused(src,snap,q,dst,depth as i32,1,MODEL)? {return Ok(());}
        let cur=g.row(14);
        let scores=g.row(15);
        self.score_rows("decode state scores",src,snap,q,cur,scores,depth as i32,1)?;
        launch(&self.mix_rows,"decode state mix",[1,1],256,4*(depth as u32+1),args!(cur,snap,scores,dst,depth as i32))
    }

    pub(crate) fn prepare_visit(&self,rt:&Runtime,visit:usize,layer:usize,queries:Option<&[f32]>,
        scales:[&[f32];3],messages:Option<&[f32]>,controls:Option<[[&[u8];3];3]>)->Result<DeviceVisit>{
        let g=self.graph.as_ref().unwrap();
        g.start(rt)?;
        if scales.iter().any(|row|row.len()!=MODEL) || queries.is_some_and(|q|q.len()!=MODEL && q.len()!=3*MODEL)
            || controls.as_ref().is_some_and(|sets|sets.iter().any(|w|w.iter().map(|r|r.len()).ne([2*MODEL*64*4,64*MODEL*4,64*MODEL*4]))) {
            return Err("invalid resident attention or control weights".into());
        }
        let mut x=g.output.get();
        if visit==6{g.copy(x,g.row(4),false)?;}
        if matches!(visit,18|30){
            g.copy(g.row(2),g.row(5),false)?;
            g.copy(x,g.row(6),false)?;
            x=g.row(4);
        }
        if let Some(w)=messages {
            if w.len()!=4*MODEL{return Err("invalid loop message queries".into());}
            if let Some(fast) = &self.d2_fast {
                let inv_msg = g.row(18).cast::<f32>().wrapping_add(256).cast::<c_void>();
                let lds = (2 * 2308 + 8) * 4;
                launch(&fast.ordered_mix, "d2 loop message mix", [4, 1], 256, lds as u32,
                    args!(g.row(6), g.row(5), rt.resident_view(w)?.raw, g.row(7), inv_msg, 1i32, MODEL as i32))?;
            } else {
                let fused=self.fused_state.is_some() && self.mix_fused(g.row(6),g.row(5),rt.resident_view(w)?.raw,g.row(7),1,w.len()/MODEL,MODEL)?;
                if !fused && self.ordered_scores.is_some() {
                    let scores = g.row(15).cast::<f32>();
                    self.score_rows("decode message scores",g.row(6),g.row(5),rt.resident_view(w)?.raw,
                        g.row(14),scores.cast(),1,w.len()/MODEL)?;
                    for c in 0..w.len()/MODEL {
                        launch(&self.mix_rows,"decode state mix",[1,1],256,8,args!(g.row(14),g.row(5),
                            scores.wrapping_add(2*c),g.row(7+c),1i32))?;
                    }
                } else if !fused {
                    for (c,query) in w.chunks_exact(MODEL).enumerate(){
                        self.mix_one(g.row(6),g.row(5),1,rt.resident_view(query)?.raw,g.row(7+c))?;
                    }
                }
            }
        }
        let depth=layer.div_ceil(6);
        let mut inputs=[ptr::null_mut();3];
        let mut packed_inputs = None;
        let fast_ready = self.d2_fast.is_some() && !(visit == 0 && g.o_active.get()) && depth <= 4;
        if let Some(fast) = self.d2_fast.as_ref().filter(|_| fast_ready && controls.is_none()) {
            let count = if queries.is_some_and(|w| w.len() > MODEL) || scales.iter().any(|s| s.as_ptr() != scales[0].as_ptr()) { 3 } else { 1 };
            let q_ptr = match queries {
                Some(w) => rt.resident_view(w)?.raw,
                None => ptr::null_mut(),
            };
            let q_stride = if queries.is_some_and(|w| w.len() == MODEL) { 0i32 } else { MODEL as i32 };
            let s0 = rt.resident_view(scales[0])?.raw;
            let s1 = rt.resident_view(scales[1])?.raw;
            let s2 = rt.resident_view(scales[2])?.raw;
            let packed_base = g.row(20).cast::<u8>();
            let lds = ((depth + 1) * 2308 + 8).max(2308) * 4;
            launch(&fast.mix_norm_pack, "d2 attn mix norm pack", [count as u32, 1], 256, lds as u32,
                args!(x, g.row(0), q_ptr, s0, s1, s2, g.row(11), packed_base.cast::<c_void>(), depth as i32, q_stride))?;
            if count == 1 {
                inputs = [g.row(11); 3];
                packed_inputs = Some([packed_base.cast(); 3]);
            } else {
                inputs = [g.row(11), g.row(12), g.row(13)];
                packed_inputs = Some([
                    packed_base.cast(),
                    packed_base.wrapping_add(PACKED_STRIDE_BYTES).cast(),
                    packed_base.wrapping_add(2 * PACKED_STRIDE_BYTES).cast(),
                ]);
            }
        } else if let (Some(fast), Some(tables), Some(w)) = (self.d2_fast.as_ref().filter(|_| fast_ready), controls, queries) {
            let inv_base = g.row(18).cast::<f32>();
            let inv_msg = inv_base.wrapping_add(256).cast::<c_void>();
            let inv_st = inv_base.wrapping_add(260).cast::<c_void>();
            let rank = g.row(18);
            let lds = ((depth + 1) * 2308 + 8) * 4;
            let q_stride = if w.len() == MODEL { 0i32 } else { MODEL as i32 };
            launch(&fast.ordered_mix, "d2 QKV ordered mix", [3, 1], 256, lds as u32,
                args!(x, g.row(0), rt.resident_view(w)?.raw, g.row(11), inv_st, depth as i32, q_stride))?;
            let (dw0, gw0, fw0) = (rt.resident_view(tables[0][0])?.raw, rt.resident_view(tables[0][1])?.raw, rt.resident_view(tables[0][2])?.raw);
            let (dw1, gw1, fw1) = (rt.resident_view(tables[1][0])?.raw, rt.resident_view(tables[1][1])?.raw, rt.resident_view(tables[1][2])?.raw);
            let (dw2, gw2, fw2) = (rt.resident_view(tables[2][0])?.raw, rt.resident_view(tables[2][1])?.raw, rt.resident_view(tables[2][2])?.raw);
            g.end(rt, 0)?; g.start(rt)?;
            launch(&fast.control_down_3ch, "d2 QKV control down 3ch", [64, 3], 32, 0,
                args!(g.row(11), g.row(12), g.row(13), g.row(7), g.row(8), g.row(9),
                    dw0, dw1, dw2, inv_st, inv_msg, rank))?;
            g.end(rt, 1)?; g.start(rt)?;
            launch(&fast.control_gain_3ch, "d2 QKV control gain 3ch", [288, 3], 256, 0,
                args!(gw0, gw1, gw2, fw0, fw1, fw2, rank,
                    g.row(11), g.row(12), g.row(13), g.row(7), g.row(8), g.row(9),
                    g.row(11), g.row(12), g.row(13)))?;
            g.end(rt, 2)?; g.start(rt)?;
            let s0 = rt.resident_view(scales[0])?.raw;
            let s1 = rt.resident_view(scales[1])?.raw;
            let s2 = rt.resident_view(scales[2])?.raw;
            let packed_base = g.row(20).cast::<u8>();
            launch(&fast.attn_norm_pack_3ch, "d2 QKV norm pack 3ch", [3, 1], 256, 0,
                args!(g.row(11), g.row(12), g.row(13), s0, s1, s2, packed_base.cast::<c_void>()))?;
            inputs = [g.row(11), g.row(12), g.row(13)];
            packed_inputs = Some([
                packed_base.cast(),
                packed_base.wrapping_add(PACKED_STRIDE_BYTES).cast(),
                packed_base.wrapping_add(2 * PACKED_STRIDE_BYTES).cast(),
            ]);
        } else {
            let mut prepared=false;
            if let Some(w)=queries.filter(|_|self.fused_state.is_some()) {
                let count=if controls.is_some() || w.len()>MODEL || scales.iter().any(|s|s.as_ptr()!=scales[0].as_ptr()) {3} else {1};
                prepared=self.mix_fused(x,g.row(0),rt.resident_view(w)?.raw,g.row(11),depth as i32,count,
                    if w.len()==MODEL {0} else {MODEL})?;
            }
            for c in 0..3 {
                if visit==0 && g.o_active.get(){inputs[c]=x;continue;}
                if c>0 && controls.is_none() && queries.is_none_or(|w|w.len()==MODEL) && scales[c].as_ptr()==scales[0].as_ptr(){
                    inputs[c]=inputs[0];continue;
                }
                let dst=g.row(11+c);
                if !prepared {
                    if let Some(w)=queries {
                        let offset=if w.len()==MODEL{0}else{c*MODEL};
                        let query=w.get(offset..offset+MODEL).ok_or("invalid attention mix shape")?;
                        self.mix_one(x,g.row(0),depth,rt.resident_view(query)?.raw,dst)?;
                    } else { g.copy(x,dst,false)?; }
                }
                if let Some(tables)=controls {
                    let [norm,down,gain]=self.loop_control.as_ref().ok_or("missing loop control")?;
                    let msg=g.row(7+c);
                    let joined=g.row(16);let rank=g.row(18);
                    let [dw,gw,fw]=tables[c];
                    let null=ptr::null_mut::<c_void>();
                    g.end(rt,0)?;g.start(rt)?;
                    let down_weights=rt.resident_view(dw)?.raw;
                    if !self.norm_down(dst,msg,down_weights,rank,dw.len()/(2*MODEL*4))? {
                        launch(norm,"decode QKV control norm",[2,1],256,0,args!(dst,msg,joined))?;
                        launch(down,"decode QKV control down",[16,1],128,0,args!(down_weights,null,joined,null,rank,4608i32,64i32))?;
                    }
                    g.end(rt,1)?;g.start(rt)?;
                    launch(gain,"decode QKV control gain",[self.gain_blocks,1],128,0,
                        args!(rt.resident_view(gw)?.raw,rt.resident_view(fw)?.raw,rank,dst,msg,dst))?;
                    g.end(rt,2)?;g.start(rt)?;
                }
                self.normalize_row("decode attention input RMS",dst,g.row(19),rt.resident_view(scales[c])?.raw)?;
                inputs[c]=dst;
            }
        }
        let boundary=layer%6==0;
        if boundary {g.copy(x,g.row(depth),true)?;}
        g.end(rt,0)?;
        let entry_projections=(visit==0 && g.entry_active.get()).then(||{
            let base=g.entry.borrow().as_ref().unwrap().raw;
            [base,base.cast::<f32>().wrapping_add(2*WIDTH).cast()]
        });
        let entry_o=(visit==0 && g.o_active.get()).then(||g.entry_o.borrow().as_ref().unwrap().raw);
        Ok(DeviceVisit{inputs,packed_inputs,entry_projections,entry_o,depth:depth+usize::from(boundary),snapshots:g.row(0),
            residual:if boundary{ptr::null_mut()}else{x},message:g.row(10)})
    }

    pub(crate) fn capture_visit_input(&self, tap:&mut crate::hip::TargetFeatureTap, visit:usize)->Result<()> {
        let g=self.graph.as_ref().ok_or("missing resident decode state")?;
        let src=if matches!(visit,18|30) {g.row(4)} else {g.output.get()};
        tap.write(crate::hip::FeaturePoint::VisitInput(visit),0,1,src)
    }
    pub(crate) fn finish_token(&self,rt:&Runtime,query:&[f32],norm:&[f32],weight:&[u8],vocab:usize,
        greedy:bool,sample:Option<crate::hip::GpuSampleParams>,
        batch:Option<(&crate::hip::ForwardOutput,usize)>,tap:Option<&mut crate::hip::TargetFeatureTap>)->Result<(Vec<f32>,Option<usize>)>{
        let g=self.graph.as_ref().unwrap();
        g.start(rt)?;
        if query.len()!=MODEL || norm.len()!=MODEL || weight.len()!=vocab.checked_mul(MODEL/32*34).ok_or("vocabulary size overflow")? {
            return Err("invalid resident output weights".into());
        }
        let out=g.row(11);
        let packed=g.row(20);
        if let Some(fast) = self.d2_fast.as_ref().filter(|_| g.complete) {
            let norm_raw = rt.resident_view(norm)?.raw;
            let lds = (5 * 2308 + 8) * 4;
            launch(&fast.mix_norm_pack, "d2 vocab mix norm pack", [1, 1], 256, lds as u32,
                args!(g.output.get(), g.row(0), rt.resident_view(query)?.raw, norm_raw, norm_raw, norm_raw,
                    out, packed, 4i32, 0i32))?;
            if let Some(tap)=tap { tap.write(crate::hip::FeaturePoint::OutputNorm,0,1,out)?; }
            g.end(rt,0)?;
            g.start(rt)?;
        } else {
            self.mix_one(g.output.get(),g.row(0),4,rt.resident_view(query)?.raw,out)?;
            self.normalize_row("decode vocabulary RMS",out,g.row(19),rt.resident_view(norm)?.raw)?;
            if let Some(tap)=tap { tap.write(crate::hip::FeaturePoint::OutputNorm,0,1,out)?; }
            g.end(rt,0)?;
            if !g.complete {
                let mut row=vec![0.;MODEL];rt.finish_projection(out,&mut row)?;return Ok((row,None));
            }
            g.start(rt)?;
            let pack=&self.adjacent_kv.as_ref().unwrap()[0];
            launch(pack,"decode vocabulary pack",[(MODEL/32) as u32,1],32,0,args!(out,packed))?;
        }
        let use_gpu_sample = sample.is_some() && batch.is_none() && g.complete && self.gpu_sample.is_some();
        let count=vocab.div_ceil(32);
        rt.with_expert_scratch(|s|{
            let groups=rt.scratch_buffer(&mut s.vocab_groups,count*8)?.raw;
            let scores=if greedy && !use_gpu_sample {ptr::null_mut()}else{rt.scratch_buffer(&mut s.output,vocab*4)?.raw};
            let vocab_kernel = self.d2_fast.as_ref().map_or(&g.vocabulary[0], |f| &f.vocab_rows);
            launch(vocab_kernel,"decode vocabulary rows",[count as u32,1],256,0,
                args!(rt.resident_view(weight)?.raw,packed,(MODEL/32) as i32,vocab as i32,groups,scores))?;
            if use_gpu_sample {
                let [pass1, pass2] = self.gpu_sample.as_ref().unwrap();
                let id_ptr = g.row(26);
                let sp_ptr = id_ptr.cast::<u8>().wrapping_add(16).cast::<c_void>();
                let top_out = g.row(23);
                let block_mass = g.row(24);
                let max_out = block_mass.cast::<u8>().wrapping_add(1024).cast::<c_void>();
                launch(pass1, "d2 gpu sample pass1", [128, 1], 256, 0,
                    args!(groups, count as i32, scores, vocab as i32, sp_ptr, block_mass, top_out, max_out))?;
                launch(pass2, "d2 gpu sample pass2", [1, 1], 256, 0,
                    args!(block_mass, top_out, max_out, sp_ptr, id_ptr))?;
                g.end(rt, 3)?;
                if let Some(c) = g.capture.as_ref().filter(|c|c.recording()) { c.finish_mode(id_ptr, scores, 2)?; }
                let mut id = -1i32;
                unsafe { status("decode GPU sampled ID", rt.copy_counted(ptr::from_mut(&mut id).cast(), id_ptr, 4, 2))?; }
                if id == -2 {
                    let mut values = vec![0.; vocab];
                    rt.finish_projection(scores, &mut values)?;
                    return Ok((values, None));
                }
                let id = usize::try_from(id).ok().filter(|&i| i < vocab).ok_or("invalid GPU sampled vocabulary ID")?;
                Ok((Vec::new(), Some(id)))
            } else if greedy {
                let id_ptr=g.row(26);
                launch(&g.vocabulary[1],"decode argmax",[1,1],256,0,args!(groups,count as i32,id_ptr))?;
                g.end(rt,3)?;
                if let Some(c) = g.capture.as_ref().filter(|c|c.recording()) { c.finish(id_ptr,true)?; }
                if let Some((dest,i))=batch { dest.store(i,id_ptr)?;return Ok((Vec::new(),None)); }
                let mut id=-1i32;
                unsafe{status("decode selected ID",rt.copy_counted(ptr::from_mut(&mut id).cast(),id_ptr,4,2))?;}
                let id=usize::try_from(id).ok().filter(|i|*i<vocab).ok_or("invalid vocabulary ID")?;
                Ok((Vec::new(),Some(id)))
            }else{
                g.end(rt,3)?;
                if let Some(c) = g.capture.as_ref().filter(|c|c.recording()) { c.finish(scores,false)?; }
                if let Some((dest,i))=batch { dest.store(i,scores)?;return Ok((Vec::new(),None)); }
                let mut values=vec![0.;vocab];rt.finish_projection(scores,&mut values)?;Ok((values,None))
            }
        })
    }
}
