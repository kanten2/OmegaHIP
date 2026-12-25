use super::*;
use crate::hip::{FeaturePoint,LogitsMode,Runtime,TargetFeedback,TokenOutputs};
use std::time::Instant;

pub(super) struct DraftRequirements<'a> {
    pub taps:Option<&'a [FeaturePoint]>,
    pub max_candidates:usize,
}
pub(super) struct AcceptedInputs<'a> {
    pub position:usize,
    pub ids:&'a [usize],
    pub feedback:Option<&'a TargetFeedback>,
}
pub(super) struct Proposal {pub ids:Vec<usize>}
pub(super) struct VerifyResult<'a> {
    pub accepted:usize,
    pub inputs:AcceptedInputs<'a>,
}
pub(super) trait DraftGenerator {
    fn requirements(&self)->DraftRequirements<'_>;
    fn position(&self)->usize;
    fn window(&self)->usize { usize::MAX }
    fn reset(&mut self,position:usize)->Result<()>;
    fn snapshot_state(&self,_rt:&Runtime)->Result<Option<crate::hip::dflash::DraftRingSnapshot>> { Ok(None) }
    fn restore_state(&mut self,_rt:&Runtime,_snap:&crate::hip::dflash::DraftRingSnapshot)->Result<()> { Ok(()) }
    fn on_prefill_accepted(&mut self,inputs:AcceptedInputs<'_>)->Result<()>;
    fn propose(&mut self,rt:&Runtime,anchor:usize,limit:usize)->Result<Proposal>;
    fn on_verify_result(&mut self,result:VerifyResult<'_>)->Result<()>;
}
impl DraftGenerator for crate::hip::dflash::Draft {
    fn requirements(&self)->DraftRequirements<'_>{DraftRequirements{taps:Some(self.points()),max_candidates:self.block()-1}}
    fn position(&self)->usize{self.position()}
    fn window(&self)->usize{self.window()}
    fn reset(&mut self,position:usize)->Result<()>{self.rewind(position)}
    fn snapshot_state(&self,rt:&Runtime)->Result<Option<crate::hip::dflash::DraftRingSnapshot>>{Ok(Some(self.snapshot_ring(rt)?))}
    fn restore_state(&mut self,rt:&Runtime,snap:&crate::hip::dflash::DraftRingSnapshot)->Result<()>{self.restore_ring(rt,snap)}
    fn propose(&mut self,rt:&Runtime,anchor:usize,limit:usize)->Result<Proposal>{
        let mut ids=crate::hip::dflash::Draft::propose(self,rt,anchor)?;
        ids.truncate(limit);
        Ok(Proposal{ids})
    }
    fn on_prefill_accepted(&mut self,inputs:AcceptedInputs<'_>)->Result<()> {
        let feedback=inputs.feedback.ok_or("missing required draft feedback")?;
        if feedback.position()!=inputs.position || feedback.rows!=inputs.ids.len(){return Err("draft input interval mismatch".into());}
        self.inject(feedback)
    }
    fn on_verify_result(&mut self,result:VerifyResult<'_>)->Result<()> {
        if result.inputs.ids.len()!=1+result.accepted{return Err("invalid draft verification result".into());}
        self.on_prefill_accepted(result.inputs)
    }
}

struct AdaptiveWidth {
    enabled: bool,
    cap: usize,
    round: usize,
    low_streak: usize,
    high_streak: usize,
}

impl AdaptiveWidth {
    fn new(enabled: bool, forced7: bool) -> Self {
        Self {
            enabled: enabled && !forced7,
            cap: if forced7 { 6 } else { 15 },
            round: 0,
            low_streak: 0,
            high_streak: 0,
        }
    }

    fn configured() -> Self {
        let forced7 = std::env::var_os("INKLING_SPEC_PROFILE_WIDTH7").is_some();
        let enabled = std::env::var("INKLING_SPEC_ADAPTIVE_WIDTH").as_deref() == Ok("1");
        Self::new(enabled, forced7)
    }

    fn cap(&self) -> usize {
        self.cap
    }

    fn observe(&mut self, proposed: usize, accepted: usize) {
        if !self.enabled {
            return;
        }
        let r = self.round;
        self.round += 1;
        if self.cap != 6 {
            // Fast downshift on round 0 before width-8 graph instantiation when acceptance is low.
            if r == 0 && proposed >= 7 && accepted <= 3 {
                self.cap = 6;
                self.low_streak = 0;
                self.high_streak = 0;
                return;
            }
            if proposed >= 7 && accepted <= 3 {
                self.low_streak += 1;
                if self.low_streak >= 3 {
                    self.cap = 6;
                    self.low_streak = 0;
                    self.high_streak = 0;
                }
            } else {
                self.low_streak = 0;
            }
        } else if proposed >= 6 && accepted >= 6 {
            self.high_streak += 1;
            if self.high_streak >= 2 {
                self.cap = 15;
                self.high_streak = 0;
                self.low_streak = 0;
            }
        } else {
            self.high_streak = 0;
        }
    }
}

impl Engine {
    pub(super) fn speculative_chat(&mut self,cache:&mut PromptCachePool,prompt:Vec<usize>,limit:usize,ends:&[usize],
        sampler:&mut Sampler,timings:&mut super::server::GenerationTimings,cancel:impl Fn()->bool,emit:impl FnMut(usize)->Result<bool>)->Result<Option<&'static str>> {
        self.speculative_chat_mm(cache, prompt, 0, limit, ends, sampler, timings, cancel, emit)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn speculative_chat_mm(&mut self,cache:&mut PromptCachePool,prompt:Vec<usize>,mm_key:u64,limit:usize,ends:&[usize],
        sampler:&mut Sampler,timings:&mut super::server::GenerationTimings,cancel:impl Fn()->bool,emit:impl FnMut(usize)->Result<bool>)->Result<Option<&'static str>> {
        let mut draft=match self.draft.take(){
            Some(d)=>d,
            None=>{
                let t0=Instant::now();
                let path=std::env::var_os("INKLING_SPEC_DRAFT_GGUF").ok_or("set INKLING_SPEC_DRAFT_GGUF")?;
                let spec=dflash::DraftModel::open(Path::new(&path),&self.m,48)?;
                let t_open=t0.elapsed();
                let d=Box::new(crate::hip::dflash::Draft::new(self.math.gpu.as_ref().ok_or("draft requires HIP")?,spec,&self.m)?);
                if std::env::var_os("INKLING_STARTUP_TIMING").is_some() {
                    eprintln!("STARTUP_DRAFT open_ms={:.2} hip_ms={:.2} total_ms={:.2}",
                        t_open.as_secs_f64()*1000., (t0.elapsed()-t_open).as_secs_f64()*1000., t0.elapsed().as_secs_f64()*1000.);
                }
                d
            }
        };
        let input_start=Instant::now();
        let epoch=self.draft_epoch;
        self.draft_epoch=self.draft_epoch.checked_add(1).ok_or("draft generation counter overflow")?;
        let (mut next,reuse,hits)={
            let g=self.math.gpu.as_ref().ok_or("draft requires HIP")?;
            cache.checkout_mm(&prompt,mm_key,Some(g),Some(&mut *draft),epoch,self.context,true)?
        };
        let reuse = if mm_key != 0 && self.image_embeds.as_ref().is_some_and(|m| m.keys().any(|&p| p >= reuse)) {
            0
        } else {
            reuse
        };
        if reuse==0 {
            next = super::cache::PromptCache {
                mm_key,
                slots: (0..48).map(|_| super::Slot::default()).collect(),
                ..Default::default()
            };
            draft.reset(0)?;
        }
        let taps=draft.requirements().taps.map(ToOwned::to_owned);
        let g=self.math.gpu.as_ref().unwrap();
        g.decode_attention.as_ref().ok_or("missing resident decode")?.begin_generation(false);
        if reuse<prompt.len() {
            let extension=&prompt[reuse..];
            if reuse==0 {
                let mut tap=taps.as_deref().map(|p|self.feature_tap(p,0,extension.len())).transpose()?;
                let output=self.run_prefill_with_taps(extension,&mut next.slots,&cancel,None,true,None,tap.as_mut())?;
                self.image_embeds = None;
                let Some(TokenOutputs::Logits(logits))=output else{return Ok(None)};
                next.logits=logits;
                let feedback=tap.map(|t|t.committed(extension.len())).transpose()?;
                draft.on_prefill_accepted(AcceptedInputs{position:0,ids:extension,feedback:feedback.as_ref()})?;
            } else {
                self.image_embeds = None;
                let mut pos=reuse;
                while pos<prompt.len(){
                    if cancel(){return Ok(None);}
                    let left=prompt.len()-pos;
                    let count=if left==17{15}else{left.min(16)};
                    let ids=&prompt[pos..pos+count];
                    let mode=if count==left{LogitsMode::LastLogits}else{LogitsMode::LastArgmax};
                    let (out,fb)=if let Some(p)=&taps {
                        let (out,fb)=self.forward_with_features(ids,&mut next.slots,mode,p)?;
                        (out,Some(fb))
                    }else{(self.forward_tokens(ids,&mut next.slots,mode)?,None)};
                    if let TokenOutputs::Logits(logits)=out{next.logits=logits;}
                    draft.on_prefill_accepted(AcceptedInputs{position:pos,ids,feedback:fb.as_ref()})?;
                    pos+=count;
                }
            }
        }
        let gpu=self.math.gpu.as_ref().unwrap();
        Self::ensure_batch_history(gpu,&mut next.slots,self.context)?;
        let seeds=next.slots.iter().map(|s|s.batch_history.as_ref().unwrap().staging(gpu,prompt.len(),2)).collect::<Result<Vec<_>>>()?;
        let draft_prompt_snap=if prompt.len()+limit>draft.window() {
            draft.snapshot_state(gpu)?
        } else {
            None
        };
        if std::env::var_os("INKLING_PREFILL_TIMING").is_some(){
            eprintln!("PREFILL seconds={} reused={} count={}",input_start.elapsed().as_secs_f64(),reuse,prompt.len());
        }
        if reuse!=0 {eprintln!("Inkling prefill reused={reuse} prompt_tokens={}",prompt.len());}
        let mut converted=Vec::new();
        timings.cache_n = reuse;
        timings.prompt = input_start.elapsed();
        let decode_start = Instant::now();
        let finish=self.verify_greedy(&mut *draft,&mut next.slots,&next.logits,limit,ends,sampler,cancel,emit,&mut converted)?;
        timings.predicted = decode_start.elapsed();
        let gpu=self.math.gpu.as_ref().unwrap();
        for (slot,mut history) in next.slots.iter_mut().zip(converted) {
            history.recover_prefix(slot.device_prefix.take().ok_or("missing D2 handoff prefix")?);
            slot.batch_history=Some(history);
            slot.layer_history=Default::default();
        }
        // A scalar terminal step can convert the state representation. In that case
        // the next request reconstructs its prefix with the same feature plan.
        let draft_restored=if draft.reset(prompt.len()).is_ok() {
            true
        } else if let Some(snap)=&draft_prompt_snap {
            draft.restore_state(gpu,snap).is_ok()
        } else {
            false
        };
        if next.slots.iter().all(|s|s.batch_history.is_some()) && draft_restored {
            for (slot,seed) in next.slots.iter_mut().zip(seeds){
                slot.batch_history.as_mut().unwrap().restore_prompt(gpu,&seed,prompt.len())?;
                slot.keys.truncate(prompt.len());
                slot.values.truncate(prompt.len());
            }
            next.mm_key=mm_key;
            next.tokens=prompt;
            next.draft_epoch=Some(self.draft_epoch);
            cache.checkin(next,hits);
        }
        self.draft=Some(draft);
        Ok(finish)
    }

    fn verify_greedy(&mut self,draft:&mut dyn DraftGenerator,slots:&mut [Slot],initial:&[f32],limit:usize,ends:&[usize],
        sampler:&mut Sampler,cancel:impl Fn()->bool,mut emit:impl FnMut(usize)->Result<bool>,
        converted:&mut Vec<crate::hip::BatchHistory>)->Result<Option<&'static str>>{
        let mut policy=super::fallback::FallbackPolicy::configured()?;
        let mut width_ctrl=AdaptiveWidth::configured();
        if limit==0{return Ok(Some("length"));}
        check_logits(initial)?;
        let mut anchor=sampler.select(initial);
        let timing=std::env::var_os("INKLING_DECODE_TIMING").is_some();
        if timing {eprintln!("DECODE_FIRST {anchor}");}
        if cancel() || !emit(anchor)?{return Ok(None);}
        if ends.contains(&anchor){return Ok(Some("eog"));}
        let mut remaining=limit-1;
        while remaining>0 {
            if cancel(){return Ok(None);}
            let pos=slots[0].keys.len();
            let available=self.context.saturating_sub(pos);
            if available==0{return Ok(Some("length"));}
            let req=draft.requirements();
            let max=req.max_candidates.min(width_ctrl.cap()).min(15).min(available-1).min(remaining-1);
            let round=Instant::now();
            let counters=|gpu:&Runtime|(gpu.copy_calls.get(),gpu.transfer_bytes.get());
            let before=counters(self.math.gpu.as_ref().unwrap());
            let proposed=if max>0{draft.propose(self.math.gpu.as_ref().unwrap(),anchor,max)?.ids}else{Vec::new()};
            if proposed.len()>max || proposed.iter().any(|&id|id>=VOCAB_SIZE){return Err("invalid draft proposal".into());}
            let proposal_ms=round.elapsed().as_secs_f64()*1000.;
            if cancel(){return Ok(None);}
            let ids=std::iter::once(anchor).chain(proposed.iter().copied()).collect::<Vec<_>>();
            let start=Instant::now();
            let taps=draft.requirements().taps;
            let (out,mut cp,single)=if ids.len()>1{
                let mut cp=self.checkpoint(slots,ids.len())?;
                if let Some(points)=taps{cp.capture_features(points)?;}
                (cp.forward_tokens(&ids,LogitsMode::AllArgmax)?,Some(cp),None)
            }else if let Some(points)=taps{
                let (out,feedback)=self.forward_with_features(&ids,slots,LogitsMode::LastArgmax,points)?;
                (out,None,Some(feedback))
            }else{(self.forward_tokens(&ids,slots,LogitsMode::LastArgmax)?,None,None)};
            let verify_ms=start.elapsed().as_secs_f64()*1000.;
            let TokenOutputs::Ids(predictions)=out else{return Err("missing target verification IDs".into())};
            if predictions.len()!=ids.len(){return Err("invalid verification width".into());}
            let a=predictions.iter().zip(&proposed).take_while(|(p,d)|**p as usize==**d).count();
            let mut finish=None;
            let mut emitted=Vec::new();
            for &id in &predictions[..=a]{
                if cancel() || !emit(id as usize)?{return Ok(None);}
                emitted.push(id);
                remaining-=1;
                anchor=id as usize;
                if ends.contains(&anchor){finish=Some("eog");break;}
                if remaining==0{finish=Some("length");break;}
            }
            let start=Instant::now();
            let consumed=emitted.len();
            let accepted=consumed-1;
            let feedback=if let Some(cp)=cp.take(){cp.commit_and_rollback(consumed)?}else{single};
            drop(cp);
            let commit_ms=start.elapsed().as_secs_f64()*1000.;
            let start=Instant::now();
            let inject=||draft.on_verify_result(VerifyResult{accepted,inputs:AcceptedInputs{position:pos,
                ids:&ids[..consumed],feedback:feedback.as_ref()}});
            let inject_event=if std::env::var_os("INKLING_SPEC_PROFILE").is_some(){
                Some(self.math.gpu.as_ref().unwrap().time_commit(inject)?.2)
            }else{let mut inject=inject;inject()?;None};
            let round_end=Instant::now();
            let elapsed=round_end.duration_since(round).as_secs_f64()*1000.;
            width_ctrl.observe(proposed.len(), accepted);
            let switch=finish.is_none() && policy.as_mut().is_some_and(|p|p.observe(pos,consumed,elapsed));
            if timing {
                let after=counters(self.math.gpu.as_ref().unwrap());
                eprintln!("SPEC_ROUND {}",serde_json::json!({"pos":pos,"proposed":proposed.len(),"accepted":accepted,"consumed":consumed,"emitted":emitted,
                    "h2d":after.0[0]-before.0[0],"d2h":after.0[1]-before.0[1],"h2d_bytes":after.1[0]-before.1[0],"d2h_bytes":after.1[1]-before.1[1],
                    "proposal_ms":proposal_ms,"verify_ms":verify_ms,"commit_host_ms":commit_ms,"inject_host_ms":start.elapsed().as_secs_f64()*1000.,
                    "inject_event_ms":inject_event,"round_ms":round.elapsed().as_secs_f64()*1000.}));
            }
            if let Some(reason)=finish{return Ok(Some(reason));}
            if switch {
                let start=round_end;
                let layout_start=Instant::now();
                let gpu=self.math.gpu.as_ref().unwrap();
                let position=slots[0].keys.len();
                for slot in slots.iter_mut(){
                    let mut history=slot.batch_history.take().ok_or("missing committed history at D2 handoff")?;
                    let (layer,prefix)=crate::hip::LayerHistory::from_batch(gpu,&mut history,position)?;
                    slot.layer_history=layer;
                    slot.device_prefix=Some(prefix);
                    converted.push(history);
                }
                let layout_ms=layout_start.elapsed().as_secs_f64()*1000.;
                let reset=Instant::now();
                gpu.decode_attention.as_ref().unwrap().begin_generation(false);
                let reset_ms=reset.elapsed().as_secs_f64()*1000.;
                let dump=std::env::var_os("INKLING_SPEC_SWITCH_ROWS").map(std::path::PathBuf::from);
                let ready_ms=start.elapsed().as_secs_f64()*1000.;
                for i in 0..remaining.min(self.context-position) {
                    if cancel(){return Ok(None);}
                    let t=Instant::now();
                    let diagnostic=dump.as_ref().filter(|_|i<4);
                    let (row,id)=self.resident_token(anchor,slots,diagnostic.is_none(),None)?;
                    if let Some(dir)=diagnostic {
                        let mut out=BufWriter::new(std::fs::File::create(dir.join(format!("switch-{}-{}.bin",position,i)))?);
                        for x in &row {out.write_all(&x.to_le_bytes())?;}
                        out.flush()?;
                        anchor=sampler.select(&row);
                    }else{anchor=id.ok_or("missing fallback ID")?;}
                    let ms=if i==0{start.elapsed()}else{t.elapsed()}.as_secs_f64()*1000.;
                    if timing {
                        if i==0 {eprintln!("D2_SWITCH {}",serde_json::json!({"pos":position,"layout_ms":layout_ms,
                            "graph_reset_ms":reset_ms,"first_forward_ms":ms-ready_ms,"to_first_id_ms":ms}));}
                        eprintln!("FALLBACK_STEP {}",serde_json::json!({"id":anchor,"ms":ms}));
                    }
                    if !emit(anchor)?{return Ok(None);}
                    if ends.contains(&anchor){return Ok(Some("eog"));}
                }
                return Ok(Some("length"));
            }
        }
        Ok(Some("length"))
    }
}

// Force every candidate position independently of the quality of any draft.
// This uses the production verification loop, including its terminal anchor.
struct ForcedDraft<'a> {
    position:usize, reference:&'a [usize], schedule:std::slice::Iter<'a,usize>, width:usize,
}
impl DraftGenerator for ForcedDraft<'_> {
    fn requirements(&self)->DraftRequirements<'_>{DraftRequirements{taps:None,max_candidates:self.width-1}}
    fn position(&self)->usize{self.position}
    fn reset(&mut self,pos:usize)->Result<()>{self.position=pos;Ok(())}
    fn on_prefill_accepted(&mut self,input:AcceptedInputs<'_>)->Result<()>{self.position+=input.ids.len();Ok(())}
    fn on_verify_result(&mut self,r:VerifyResult<'_>)->Result<()>{
        if r.inputs.position!=self.position || r.accepted+1!=r.inputs.ids.len(){return Err("incorrect forced commit interval".into());}
        self.on_prefill_accepted(r.inputs)
    }
    fn propose(&mut self,_:&Runtime,anchor:usize,limit:usize)->Result<Proposal>{
        if self.reference[self.position]!=anchor{return Err("forced anchor differs from reference".into());}
        let mut ids=self.reference[self.position+1..self.position+1+limit].to_vec();
        let a=self.schedule.next().copied().unwrap_or(limit).min(limit);
        if a<limit{ids[a]=(ids[a]+1)%VOCAB_SIZE;}
        Ok(Proposal{ids})
    }
}

pub(super) fn continuation_case(engine:&mut Engine,ids:&[usize],prefix:usize,width:usize,
    schedule:&[usize],dest:&Path,reference:bool)->Result<()> {
    let limit=12usize;
    if prefix==0 || ids.len()<prefix+limit || !(2..=16).contains(&width){return Err("invalid continuation case".into());}
    let (mut slots,logits)=engine.prefill(&ids[..prefix],||false)?.ok_or("cancelled test")?;
    let retained=std::mem::take(&mut slots[0].retained_decode_prefix);
    engine.math.gpu.as_ref().unwrap().decode_attention.as_ref().unwrap().begin_generation(retained);
    let mut sampler=Sampler::new(0.,1.,Some(0));
    let mut anchor=sampler.select(&logits);
    if reference{
        for i in 1..limit {
            if let Some(dir)=std::env::var_os("INKLING_SPEC_SWITCH_ROWS") {
                let TokenOutputs::Logits(row)=engine.forward_tokens(&[anchor],&mut slots,LogitsMode::AllLogits)? else{return Err("missing reference logits".into())};
                let path=std::path::PathBuf::from(dir).join(format!("reference-{}.bin",prefix+i-1));
                let mut out=BufWriter::new(std::fs::File::create(path)?);
                for x in &row {out.write_all(&x.to_le_bytes())?;}
                out.flush()?;
                anchor=sampler.select(&row);
                continue;
            }
            let TokenOutputs::Ids(out)=engine.forward_tokens(&[anchor],&mut slots,LogitsMode::LastArgmax)? else{return Err("missing reference ID".into())};
            anchor=out[0] as usize;
        }
    }else{
        let mut draft=ForcedDraft{position:prefix,reference:ids,schedule:schedule.iter(),width};
        let mut emitted=Vec::new();
        engine.verify_greedy(&mut draft,&mut slots,&logits,limit,&[],&mut sampler,||false,|id|{emitted.push(id);Ok(true)},&mut Vec::new())?;
        if emitted!=ids[prefix..prefix+limit] || slots[0].keys.len()!=prefix+limit-1 {return Err("forced verification sequence or position mismatch".into());}
        anchor=*emitted.last().unwrap();
    }
    let mut out=BufWriter::new(std::fs::File::create(dest)?);
    for _ in 0..4 {
        let TokenOutputs::Logits(row)=engine.forward_tokens(&[anchor],&mut slots,LogitsMode::AllLogits)? else{return Err("missing continuation row".into())};
        check_logits(&row)?;
        anchor=sampler.select(&row);
        for x in row {out.write_all(&x.to_le_bytes())?;}
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::AdaptiveWidth;

    #[test]
    fn adaptive_width_fast_downshifts_on_round_zero_low_accept() {
        let mut w = AdaptiveWidth::new(true, false);
        assert_eq!(w.cap(), 15);
        w.observe(7, 2);
        assert_eq!(w.cap(), 6);
    }

    #[test]
    fn adaptive_width_stays_wide_on_high_accept_and_uses_hysteresis() {
        let mut w = AdaptiveWidth::new(true, false);
        // Round 0 high accept (like ja_route): stay at width 8 (cap=15)
        w.observe(7, 7);
        assert_eq!(w.cap(), 15);
        // Two low rounds are not enough to downshift after round 0
        w.observe(7, 2);
        w.observe(7, 3);
        assert_eq!(w.cap(), 15);
        // A medium round resets the low streak
        w.observe(7, 4);
        assert_eq!(w.cap(), 15);
        // Three consecutive low rounds trigger downshift to width 7 (cap=6)
        w.observe(7, 1);
        w.observe(7, 2);
        assert_eq!(w.cap(), 15);
        w.observe(7, 3);
        assert_eq!(w.cap(), 6);
        // One saturated width-7 round is not enough to upshift
        w.observe(6, 6);
        assert_eq!(w.cap(), 6);
        // A non-saturated round resets the high streak
        w.observe(6, 5);
        assert_eq!(w.cap(), 6);
        // Two consecutive saturated width-7 rounds upshift back to width 8 (cap=15)
        w.observe(6, 6);
        assert_eq!(w.cap(), 6);
        w.observe(6, 6);
        assert_eq!(w.cap(), 15);
    }

    #[test]
    fn adaptive_width_respects_disabled_and_forced_width7() {
        let mut off = AdaptiveWidth::new(false, false);
        off.observe(7, 0);
        assert_eq!(off.cap(), 15);

        let mut forced7 = AdaptiveWidth::new(true, true);
        assert_eq!(forced7.cap(), 6);
        forced7.observe(6, 6);
        forced7.observe(6, 6);
        assert_eq!(forced7.cap(), 6);
    }
}
