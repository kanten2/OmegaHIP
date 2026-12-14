use super::*;

pub(super) trait RollbackableState: Sized {
    type State: ?Sized;
    type Checkpoint<'a>: StagedForward where Self:'a, Self::State:'a;
    fn checkpoint<'a>(&'a mut self,state:&'a mut Self::State,width:usize)->Result<Self::Checkpoint<'a>>;
}

pub(super) trait StagedForward: Sized {
    fn forward_tokens(&mut self,ids:&[usize],mode:crate::hip::LogitsMode)->Result<crate::hip::TokenOutputs>;
    fn commit_and_rollback(self,accepted:usize)->Result<Option<crate::hip::TargetFeedback>>;
}

pub(super) struct StateCheckpoint<'a> {
    engine:&'a mut Engine,
    committed: &'a mut [Slot],
    candidates: Vec<Slot>,
    len: usize,
    width: usize,
    verified: bool,
    tap: Option<crate::hip::TargetFeatureTap>,
    graphed: bool,
}

impl StagedForward for StateCheckpoint<'_> {
    fn forward_tokens(&mut self,ids:&[usize],mode:crate::hip::LogitsMode)->Result<crate::hip::TokenOutputs> {
        if self.verified || ids.len()!=self.width || ids.iter().any(|&id|id>=VOCAB_SIZE) {return Err("invalid checkpoint input".into());}
        if self.graphed && mode == crate::hip::LogitsMode::AllArgmax {
            let visits = self.committed.len();
            let tap_points = self.tap.as_ref().map_or(&[][..], |t| t.points());
            let (key, can_replay) = {
                let gpu = self.engine.math.gpu.as_ref().ok_or("missing resident backend")?;
                let committed_refs: Vec<_> = self.committed.iter()
                    .map(|s| s.batch_history.as_ref().ok_or_else(|| "missing committed history".into()))
                    .collect::<Result<_>>()?;
                gpu.verify_graph_prepare_round(&committed_refs, self.len, ids, self.engine.context, tap_points)?
            };
            if can_replay {
                let out_ids = self.engine.math.gpu.as_ref().unwrap().verify_graph_replay(self.width, VOCAB_SIZE)?;
                if let Some(t) = &mut self.tap { t.mark_all_written(); }
                self.verified = true;
                return Ok(crate::hip::TokenOutputs::Ids(out_ids));
            }
            let (should_capture, histories) = {
                let gpu = self.engine.math.gpu.as_ref().unwrap();
                (gpu.verify_graph_is_primed(&key), gpu.verify_graph_take_candidates()?)
            };
            let mut cand_slots: Vec<Slot> = histories.into_iter().map(|mut h| {
                h.publish(3);
                let mut s = Slot::default();
                s.batch_history = Some(h);
                s.keys.resize_with(3, Vec::new);
                s.values.resize_with(3, Vec::new);
                s
            }).collect();
            let position = self.engine.position;
            let result = if should_capture {
                let allocs_before = self.engine.math.gpu.as_ref().unwrap().verify_graph_begin_capture(&key)?;
                let rec = (|| -> Result<()> {
                    self.engine.math.gpu.as_ref().unwrap().verify_graph_stage_seeds(visits)?;
                    self.engine.run_prefill_with_taps(ids, &mut cand_slots, || false, Some(mode), true, Some(self.committed), self.tap.as_mut())?.ok_or("verification cancelled")?;
                    Ok(())
                })();
                self.engine.position = position;
                let returned: Vec<_> = cand_slots.into_iter().filter_map(|mut s| s.batch_history.take()).collect();
                let gpu = self.engine.math.gpu.as_ref().unwrap();
                gpu.verify_graph_return_candidates(returned);
                gpu.verify_graph_finish_capture(key, allocs_before, VOCAB_SIZE, rec).map(crate::hip::TokenOutputs::Ids)
            } else {
                self.engine.math.gpu.as_ref().unwrap().verify_graph_begin_ids(self.width)?;
                let res = (|| -> Result<crate::hip::TokenOutputs> {
                    self.engine.math.gpu.as_ref().unwrap().verify_graph_stage_seeds(visits)?;
                    let out = self.engine.run_prefill_with_taps(ids, &mut cand_slots, || false, Some(mode), true, Some(self.committed), self.tap.as_mut())?.ok_or("verification cancelled")?;
                    Ok(out)
                })();
                self.engine.position = position;
                let returned: Vec<_> = cand_slots.into_iter().filter_map(|mut s| s.batch_history.take()).collect();
                let gpu = self.engine.math.gpu.as_ref().unwrap();
                gpu.verify_graph_end_ids();
                gpu.verify_graph_return_candidates(returned);
                if res.is_ok() { gpu.verify_graph_mark_primed(key); }
                res
            };
            let output = result?;
            self.verified = true;
            return Ok(output);
        }
        if self.graphed {
            let gpu = self.engine.math.gpu.as_ref().ok_or("staging requires HIP")?;
            let mut candidates = Vec::with_capacity(self.committed.len());
            for slot in self.committed.iter() {
                let mut candidate = Slot::default();
                candidate.batch_history = Some(slot.batch_history.as_ref().ok_or("missing committed history")?.staging(gpu, self.len, self.width)?);
                candidate.keys.resize_with(self.len.min(3), Vec::new);
                candidate.values.resize_with(self.len.min(3), Vec::new);
                candidates.push(candidate);
            }
            self.candidates = candidates;
            self.graphed = false;
        }
        let engine=&mut self.engine;
        let position=engine.position;
        let output=engine.run_prefill_with_taps(ids,&mut self.candidates,||false,Some(mode),true,Some(self.committed),self.tap.as_mut());
        engine.position=position;
        let output=output?.ok_or("verification cancelled")?;
        self.verified=true;
        Ok(output)
    }

    fn commit_and_rollback(self,accepted:usize)->Result<Option<crate::hip::TargetFeedback>> {
        let Self{engine,candidates,committed,len,width,verified,tap,graphed}=self;
        if !verified || accepted>width {return Err("invalid checkpoint acceptance".into());}
        let feedback=tap.map(|t| t.committed(accepted)).transpose()?;
        let gpu=engine.math.gpu.as_ref().ok_or("missing resident backend")?;
        let end=if graphed {
            if std::env::var("INKLING_D3B_TIMING").as_deref()==Ok("1") {
                let (end,host,event)=gpu.time_commit(||Self::copy_and_publish_graphed(gpu,committed,len,accepted))?;
                eprintln!("COMMIT_TIME host_ms={host} event_ms={event}");
                end
            } else {Self::copy_and_publish_graphed(gpu,committed,len,accepted)?}
        } else if std::env::var("INKLING_D3B_TIMING").as_deref()==Ok("1") {
            let (end,host,event)=gpu.time_commit(||Self::copy_and_publish(gpu,candidates,committed,len,accepted))?;
            eprintln!("COMMIT_TIME host_ms={host} event_ms={event}");
            end
        } else {Self::copy_and_publish(gpu,candidates,committed,len,accepted)?};
        engine.position=end.saturating_sub(1);
        Ok(feedback)
    }
}

impl StateCheckpoint<'_> {
    pub(super) fn capture_features(&mut self, points:&[crate::hip::FeaturePoint])->Result<()> {
        if self.verified || self.tap.is_some() {return Err("checkpoint already configured or verified".into());}
        if self.graphed {
            let cols = self.engine.m.info("output_norm.weight")?.dims[0];
            let gpu = self.engine.math.gpu.as_ref().ok_or("feature capture requires HIP")?;
            self.tap = Some(gpu.verify_graph_tap(points, self.len, self.width, cols)?);
        } else {
            self.tap=Some(self.engine.feature_tap(points,self.len,self.width)?);
        }
        Ok(())
    }
    fn copy_and_publish_graphed(gpu:&crate::hip::Runtime,committed:&mut [Slot],len:usize,accepted:usize)->Result<usize> {
        if accepted==0 {return Ok(len);}
        let committed_refs: Vec<_> = committed.iter()
            .map(|s| s.batch_history.as_ref().ok_or_else(|| "missing committed history".into()))
            .collect::<Result<_>>()?;
        gpu.verify_graph_copy_accepted(&committed_refs, len, accepted)?;
        let end=len+accepted;
        for slot in committed {
            slot.batch_history.as_mut().unwrap().publish(end);
            slot.keys.resize_with(end,Vec::new);
            slot.values.resize_with(end,Vec::new);
        }
        Ok(end)
    }
    fn copy_and_publish(gpu:&crate::hip::Runtime,candidates:Vec<Slot>,committed:&mut [Slot],len:usize,accepted:usize)->Result<usize> {
        if accepted==0 {return Ok(len);}
        for (src,dst) in candidates.iter().zip(committed.iter()) {
            src.batch_history.as_ref().ok_or("missing candidate history")?.copy_accepted(gpu,
                dst.batch_history.as_ref().ok_or("missing committed history")?,len,accepted)?;
        }
        // Publish the new length only after every visit copied the accepted prefix.
        let end=len+accepted;
        for slot in committed {
            slot.batch_history.as_mut().unwrap().publish(end);
            slot.keys.resize_with(end,Vec::new);
            slot.values.resize_with(end,Vec::new);
        }
        Ok(end)
    }
}

impl RollbackableState for Engine {
    type State=[Slot];
    type Checkpoint<'a>=StateCheckpoint<'a>;
    fn checkpoint<'a>(&'a mut self,slots:&'a mut [Slot],width:usize)->Result<StateCheckpoint<'a>> {
        let gpu=self.math.gpu.as_ref().ok_or("staging requires HIP")?;
        let len=slots.first().ok_or("missing visit histories")?.keys.len();
        if !gpu.has_segmented_attention(width) || width>self.context.saturating_sub(len) ||
            slots.iter().any(|s|s.keys.len()!=len || s.values.len()!=len) {
            return Err("invalid checkpoint dimensions or missing segmented kernels".into());
        }
        Self::ensure_batch_history(gpu,slots,self.context)?;
        if gpu.verify_graph_enabled(width, len) && self.trace.is_none() && self.replay.is_empty() {
            let committed_refs: Vec<_> = slots.iter()
                .map(|s| s.batch_history.as_ref().ok_or_else(|| "missing committed history".into()))
                .collect::<Result<_>>()?;
            gpu.verify_graph_ensure_workspace(&committed_refs, width, self.context)?;
            return Ok(StateCheckpoint{engine:self,committed:slots,candidates:Vec::new(),len,width,verified:false,tap:None,graphed:true});
        }
        let mut candidates=Vec::with_capacity(slots.len());
        for slot in slots.iter() {
            let mut candidate=Slot::default();
            candidate.batch_history=Some(slot.batch_history.as_ref().ok_or("missing committed history")?.staging(gpu,len,width)?);
            candidate.keys.resize_with(len.min(3),Vec::new);
            candidate.values.resize_with(len.min(3),Vec::new);
            candidates.push(candidate);
        }
        Ok(StateCheckpoint{engine:self,committed:slots,candidates,len,width,verified:false,tap:None,graphed:false})
    }
}
impl Engine {
    pub(super) fn feature_tap(&self, points:&[crate::hip::FeaturePoint], position:usize, rows:usize)->Result<crate::hip::TargetFeatureTap> {
        let width=self.m.info("output_norm.weight")?.dims[0];
        crate::hip::TargetFeatureTap::new(self.math.gpu.as_ref().ok_or("feature capture requires HIP")?,points,position,rows,width)
    }
    pub(super) fn forward_with_features(&mut self, ids:&[usize], slots:&mut [Slot], mode:crate::hip::LogitsMode,
        points:&[crate::hip::FeaturePoint])->Result<(crate::hip::TokenOutputs,crate::hip::TargetFeedback)> {
        let position=slots.first().ok_or("missing feature history")?.keys.len();
        if ids.is_empty() || ids.len()>16 || ids.len()>self.context.saturating_sub(position) || ids.iter().any(|&id|id>=VOCAB_SIZE) {
            return Err("invalid feature batch".into());
        }
        let mut tap=self.feature_tap(points,position,ids.len())?;
        let output=if let [id]=ids {
            let (logits,chosen)=self.resident_token_with_taps::<true>(*id,slots,!mode.logits(),None,None,Some(&mut tap))?;
            if mode.logits(){crate::hip::TokenOutputs::Logits(logits)} else {
                crate::hip::TokenOutputs::Ids(vec![chosen.ok_or("missing tapped ID")?.try_into()?])
            }
        } else {
            Self::ensure_batch_history(self.math.gpu.as_ref().unwrap(),slots,self.context)?;
            self.run_prefill_with_taps(ids,slots,||false,Some(mode),true,None,Some(&mut tap))?.ok_or("feature batch cancelled")?
        };
        Ok((output,tap.committed(ids.len())?))
    }
    pub(super) fn ensure_batch_history(gpu:&crate::hip::Runtime,slots:&mut [Slot],context:usize)->Result<()> {
        if slots[0].batch_history.is_none() {
            let mut imported=Vec::with_capacity(slots.len());
            for slot in slots.iter() {
                let (keys,raw_values,values,o_ring,ffn_ring)=slot.layer_history.import_batch(gpu,slot.device_prefix.as_ref(),
                    [&slot.keys,&slot.values],[&slot.conv.k,&slot.conv.v,&slot.conv.attention,&slot.conv.ffn],context)?;
                imported.push(super::BatchHistory{keys,raw_values,values,o_ring,ffn_ring});
            }
            gpu.decode_attention.as_ref().unwrap().begin_generation(false);
            for (slot,history) in slots.iter_mut().zip(imported) {
                slot.batch_history=Some(history);
                slot.device_prefix=None;
                slot.layer_history=Default::default();
            }
        }
        Ok(())
    }
    pub(super) fn forward_tokens(&mut self,ids:&[usize],slots:&mut [Slot],mode:crate::hip::LogitsMode)->Result<crate::hip::TokenOutputs> {
        let gpu=self.math.gpu.as_ref().ok_or("forward_tokens requires HIP")?;
        if gpu.decode_attention.as_ref().and_then(|p|p.resident_mode())!=Some(true) {
            return Err("forward_tokens requires full resident decode".into());
        }
        if ids.iter().any(|&id|id>=VOCAB_SIZE) || slots.first().is_none_or(|s|
            ids.len()>self.context.saturating_sub(s.keys.len())) {return Err("invalid candidate tokens or context".into());}
        if let [id]=ids {
            let (logits,chosen)=self.resident_token(*id,slots,!mode.logits(),None)?;
            return if mode.logits() {Ok(crate::hip::TokenOutputs::Logits(logits))}
                else {Ok(crate::hip::TokenOutputs::Ids(vec![chosen.ok_or("missing GPU argmax")?.try_into()?]))};
        }
        if std::env::var("INKLING_D3A_FULL").as_deref()==Ok("1") {
            if !(2..=16).contains(&ids.len()) {return Err("small batch must contain 2..16 candidates".into());}
            Self::ensure_batch_history(gpu,slots,self.context)?;
            return self.run_prefill_chunks(ids,slots,||false,Some(mode),true,None)?.ok_or_else(||"batch cancelled".into());
        }
        let output=crate::hip::ForwardOutput::new(gpu,mode,ids.len(),VOCAB_SIZE)?;
        let path=gpu.decode_attention.as_ref().unwrap();
        // Only the first visit consumes the embedding independently for every
        // candidate. Subsequent visits consume causal state from earlier visits.
        let names=["blk.0.attn_gate.weight","blk.0.attn_q.weight","blk.0.attn_k.weight","blk.0.attn_v.weight"];
        let entry=path.supports_entry_batch(gpu) && self.m.tensors.contains_key("blk.0.attn_norm.weight")
            && !self.m.tensors.contains_key("blk.0.attn_res_query.weight")
            && names.iter().all(|n|self.m.tensors.get(*n).is_some_and(|t|t.format==8 && t.dims.len()==2));
        let entry_o=entry && path.supports_entry_o(gpu) && slots[0].device_prefix.is_some();
        if entry {
            let rows=|n:&str|self.m.rows(n,0,self.m.info(n)?.dims[1]);
            path.prepare_entry_batch(gpu,ids,rows("token_embd.weight")?,&self.m.floats("token_embd_norm.weight")?,
                &self.m.floats("blk.0.attn_norm.weight")?,
                [rows(names[0])?,rows(names[1])?,rows(names[2])?,rows(names[3])?],slots[0].keys.len(),
                slots[0].layer_history.graph_position(slots[0].keys.len()).unwrap_or((slots[0].conv.attention.len(),0)),
                (entry_o && slots[0].layer_history.graph_position(slots[0].keys.len()).is_none())
                    .then_some([&slots[0].conv.k,&slots[0].conv.v]))?;
            if entry_o {
                let floats=|n:&str|self.m.floats(n);
                let slot=&slots[0];
                path.prepare_entry_o(gpu,ids.len(),slot.keys.len(),self.context,self.attention_window(0)?,
                    slot.device_prefix.as_ref().unwrap(),&slot.layer_history,
                    [&floats("blk.0.attn_k_conv.weight")?,&floats("blk.0.attn_v_conv.weight")?],
                    &floats("blk.0.attn_q_clip.weight")?,rows("blk.0.attn_rel.weight")?,rows("blk.0.attn_sink_proj.weight")?,
                    &floats("blk.0.attn_rel_clip.weight")?,&floats("blk.0.attn_rel_bias.weight")?,rows("blk.0.attn_output.weight")?)?;
                if std::env::var_os("INKLING_DECODE_TIMING").is_some(){eprintln!("ENTRY_ATTENTION_O rows={} qk=1 value=1 o=1",ids.len());}
            }
            if std::env::var_os("INKLING_DECODE_TIMING").is_some(){eprintln!("ENTRY_QKV rows={} launches=2",ids.len());}
        }
        path.set_entry_batch(entry);
        path.set_entry_o(entry_o);
        for (i,&id) in ids.iter().enumerate() {
            if entry {self.math.gpu.as_ref().unwrap().decode_attention.as_ref().unwrap().select_entry_row(&output,i)?;}
            self.resident_token(id,slots,!mode.logits(),Some((&output,i)))?;
        }
        output.read(self.math.gpu.as_ref().unwrap())
    }
    pub(super) fn resident_token(&mut self,id:usize,slots:&mut [Slot],greedy:bool,
        batch:Option<(&crate::hip::ForwardOutput,usize)>)->Result<(Vector,Option<usize>)> {
        self.resident_token_with_taps::<false>(id,slots,greedy,None,batch,None)
    }
    pub(super) fn resident_token_sampled(&mut self,id:usize,slots:&mut [Slot],
        sample:crate::hip::GpuSampleParams)->Result<(Vector,Option<usize>)> {
        self.resident_token_with_taps::<false>(id,slots,false,Some(sample),None,None)
    }
    pub(super) fn resident_token_with_taps<const TAPPED:bool>(&mut self,id:usize,slots:&mut [Slot],greedy:bool,
        sample:Option<crate::hip::GpuSampleParams>,
        batch:Option<(&crate::hip::ForwardOutput,usize)>,mut tap:Option<&mut crate::hip::TargetFeatureTap>)->Result<(Vector,Option<usize>)> {
        if TAPPED != tap.is_some() {return Err("inconsistent decode tap plan".into());}
        let gpu=self.math.gpu.as_ref().ok_or("resident decode requires HIP")?;
        if slots[0].batch_history.is_some() {
            for slot in slots.iter_mut() {slot.finish_batch_history(gpu)?;}
        }
        let path=gpu.decode_attention.as_ref().ok_or("missing resident decode path")?;
        let complete=path.resident_mode().ok_or("resident decode is disabled")?;
        if batch.is_none(){path.set_entry_batch(false);}
        let position=slots[0].keys.len();
        self.position=position;
        let step = if !TAPPED && path.capture_primed() && path.bind_capture(slots.iter().map(|s|s.layer_history.graph_binding())) {
            let history = slots[0].layer_history.graph_position(position);
            if position >= self.context {return Err("decode graph context exhausted".into());}
            history.filter(|&h|slots.iter().all(|s|s.keys.len()==position && s.values.len()==position &&
                s.layer_history.graph_position(position)==Some(h))).map(|(count,next)|
                [id as u32,(position+1) as u32,count as u32,next as u32])
        } else { None };
        if let Some(params)=step {
            if let Some(value)=path.replay_token(gpu,&params,greedy,sample,VOCAB_SIZE,batch)? {
                self.decode_attention_calls+=slots.len();
                self.decode_joined_calls+=slots.len();
                for slot in slots {
                    slot.layer_history.commit_replay(position+1);
                    slot.keys.push(Vec::new());slot.values.push(Vec::new());
                }
                self.decode_path_calls[2]+=usize::from(greedy || sample.is_some());
                return Ok(value);
            }
        } else if path.uses_capture() {path.invalidate_capture();}
        let host=if complete {Vec::new()}else{self.embedding(id)?};
        path.start_token(gpu,id.try_into()?,self.m.rows("token_embd.weight",0,self.m.info("token_embd.weight")?.dims[1])?,
            &self.m.floats("token_embd_norm.weight")?,&host,step,sample)?;
        for (visit,slot) in slots.iter_mut().enumerate(){
            if TAPPED {
                if let Some(t)=tap.as_deref_mut().filter(|t|t.requests(crate::hip::FeaturePoint::VisitInput(visit))) {
                    path.capture_visit_input(t,visit)?;
                }
            }
            let controlled=(18..42).contains(&visit);
            let layer=match visit{0..18=>visit,18..42=>6+(visit-18)%12,_=>visit-24};
            let graph_slot=match visit{0..18=>layer,18..42=>visit+6,_=>layer};
            let prefix=format!("blk.{layer}.");
            let name=|suffix:&str|format!("{prefix}{suffix}.weight");
            let floats=|suffix:&str|self.m.floats(&name(suffix));
            let rows=|suffix:&str,n:usize|self.m.rows(&name(suffix),0,n);
            let optional=|suffix:&str|self.m.tensors.contains_key(&name(suffix)).then(||floats(suffix)).transpose();
            let scale=|suffix:&str|{
                let key=format!("{prefix}{suffix}.scale");
                self.m.tensors.contains_key(&key).then(||self.m.floats(&key)).transpose()
            };
            let ctrl=|c:&str|->Result<[&[u8];3]>{Ok([rows(&format!("loop_{c}_ctrl_down"),64)?,
                rows(&format!("loop_{c}_ctrl_gain"),2304)?,rows(&format!("loop_{c}_ctrl_forget"),2304)?])};
            let shared=optional("attn_norm")?;
            let separate=if shared.is_none(){Some([floats("attn_q_inp_norm")?,floats("attn_k_inp_norm")?,floats("attn_v_inp_norm")?])}else{None};
            let scales=if let Some(norm)=&shared{[norm.as_ref();3]}else{separate.as_ref().unwrap().each_ref().map(|s|s.as_ref())};
            let msg=controlled.then(||floats("loop_msg_query")).transpose()?;
            let controls=if controlled{Some([ctrl("q")?,ctrl("k")?,ctrl("v")?])}else{None};
            let device=path.prepare_visit(gpu,visit,layer,optional("attn_res_query")?.as_deref(),scales,msg.as_deref(),controls)?;
            let dynamic=if shared.is_none(){Some([rows("attn_k_conv_proj",32)?,rows("attn_v_conv_proj",32)?])}else{None};
            let q5=match (self.m.info(&name("ffn_gate_up_exps"))?.format,self.m.info(&name("ffn_down_exps"))?.format){
                (40,40)=>false,(13,8)=>true,_=>return Err("unsupported resident MoE types".into())
            };
            let f=crate::hip::DecodeFfn{
                device:Some(device),kv:Some(crate::hip::AdjacentKv{dynamic,weights:[rows("attn_k",1024)?,rows("attn_v",1024)?,
                    rows("attn_rel",384)?,rows("attn_sink_proj",24)?],clip:floats("attn_rel_clip")?,
                    conv:[floats("attn_k_conv")?,floats("attn_v_conv")?],seeds:[&slot.conv.k,&slot.conv.v]}),
                adjacent:None,tail:Some((&slot.conv.ffn,floats("ffn_post_conv")?)),q5,
                control:if controlled{Some((&[],ctrl("ffn")?))}else{None},past:&slot.conv.attention,
                blocks:&[],residual:None,conv:floats("attn_post_conv")?,query:floats("ffn_res_query")?,
                norm:floats("ffn_norm")?,weights:[rows("ffn_gate_inp",128)?,rows("ffn_gate_up_exps",128*2304)?,
                    rows("ffn_down_exps",128*2304)?],bias:self.m.floats(&format!("{prefix}exp_probs_b.bias"))?,
                scales:[scale("ffn_gate_up_exps")?,scale("ffn_down_exps")?]};
            path.project(gpu,graph_slot,self.context,self.attention_window(layer)?,&slot.keys,&slot.values,slot.device_prefix.as_ref(),
                &[],&[],&[],[rows("attn_gate",3072)?,rows("attn_q",3072)?,rows("attn_output",2304)?],
                &floats("attn_q_clip")?,&floats("attn_rel_bias")?,Some(&f),&mut slot.layer_history)?;
            slot.keys.push(Vec::new());slot.values.push(Vec::new());
            self.decode_path_calls[usize::from(q5)]+=1;
            self.decode_attention_calls+=1;self.decode_joined_calls+=1;
        }
        let (out,chosen)=path.finish_token(gpu,&self.m.floats("output_res_query.weight")?,&self.m.floats("output_norm.weight")?,
            self.m.rows("output.weight",0,VOCAB_SIZE)?,VOCAB_SIZE,greedy,sample,batch,tap)?;
        if path.uses_capture() {path.prime_capture();}
        if complete {
            self.decode_path_calls[2]+=usize::from(chosen.is_some());
            Ok((out,chosen))
        }else{
            let mut logits=self.mm("output.weight",&out)?;
            softcap_logits(&mut logits);Ok((logits,None))
        }
    }
}
