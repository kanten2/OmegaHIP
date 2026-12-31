//! Qwen4exp NextN. Private KV/index state, target HC rows before the output mixer.
use super::*;
use std::io::Write;

pub(super) struct Draft {
    pub block:Layer, head:Hc, pub enorm:Ptr, pub hnorm:Ptr, pub eh:Matrix,
    pub hc_stage:DeviceBuffer, pub hc_carry:DeviceBuffer, pub width:usize,
}

pub(super) fn copy(hip:&QwenHip,dst:Ptr,src:Ptr,n:usize)->Result<()> {
    let rc=unsafe{(hip.api.memcpy_async)(dst,src,n,3,hip.stream)};
    if rc!=0{return Err(format!("NextN D2D failed: {rc}").into())}
    Ok(())
}

pub(super) fn inventory(m:&Model)->Result<Vec<(u64,usize)>>{
    if m.meta_u64("nextn_predict_layers")!=Some(1){return Err("expected one NextN layer".into())}
    let mut spans=Vec::new();
    for (name,t) in &m.tensors{
        if name.starts_with("blk.40."){spans.push((t.offset,t.byte_len()?));}
    }
    spans.sort_unstable();
    if spans.len()!=30 || spans.windows(2).any(|w|w[0].0+w[0].1 as u64>w[1].0){
        return Err("expected 30 distinct NextN tensors".into())
    }
    Ok(spans)
}
impl Draft {
 pub fn load(t:&mut Trunk,hip:&QwenHip,x:&Dims)->Result<Self>{
    let width=std::env::var("QWEN4_MTP_WIDTH").unwrap_or_else(|_|"2".into()).parse::<usize>()?;
    if !(2..=4).contains(&width){return Err("QWEN4_MTP_WIDTH must be 2..4".into())}
    let mut spans=inventory(t.model)?;
    if crate::weight_io::fast(){
        // Merge adjacent NextN tensors, never bridge unrelated data.
        let mut runs:Vec<(u64,usize)>=Vec::new();
        for (off,len) in spans{
            if let Some((_,size))=runs.last_mut().filter(|(s,n)|*s+*n as u64==off){
                *size+=len;
            }else{runs.push((off,len));}
        }
        spans=runs;
    }
    for (off,len) in spans{
        t.regions.push((off,hip.upload_file_region(t.model.path(),off,len)?));
    }
    let block=layer(t,hip,x,x.layers)?;
    if !matches!(block.mix,Mixer::Attn{..}){return Err("expected QSA draft".into())}
    let norm=|s:&str,n|t.norm(&format!("blk.40.nextn.{s}.weight"),n);
    let mat=|s:&str,k,n|t.matrix(&format!("blk.40.nextn.{s}.weight"),k,n,1);
    let head=Hc{norm:norm("hc_head_norm",x.hidden)?,down:mat("hc_head_down",x.hidden,x.r)?,up:mat("hc_head_up",x.r,x.hidden)?};
    let eh=mat("eh_proj",2*x.d,x.d)?;
    let enorm=norm("enorm",x.d)?;
    let hnorm=norm("hnorm",x.hidden)?;
    // Compact 64-row staging buffer (2 MiB) + 1-row carry (32 KiB, zero at BOS).
    let hc_stage=zero(hip,64*x.hidden*4)?;
    let hc_carry=zero(hip,x.hidden*4)?;
    hip.sync()?;
    Ok(Self{block,head,enorm,hnorm,eh,hc_stage,hc_carry,width})
 }
 pub fn step(&self,b:&batch::Batch,check:bool,o:&Ops,arena:&DeviceBuffer,stride:usize,embed:Ptr,embed_fmt:u32,output:Matrix,
    positions:&DeviceBuffer,attention:Option<&DeviceBuffer>,pos:usize,id:u32,prev:Ptr,
    logits:Ptr,host:&mut [u8],predict:bool,mut trace:Option<&mut std::fs::File>)->Result<u32>{
    let x=o.x;
    let hip=o.hip;
    let d=x.d;
    let h=x.hidden;
    let [state,packed,normed,low,_,mixed,qz,k,v,qn,_,gate,branch,scores,ids,weights,up,down]=
        std::array::from_fn(|i|arena.offset(i*stride));
    macro_rules! save {($p:expr,$n:expr)=>{if let Some(f)=trace.as_mut(){
        let mut b=vec![0;4*($n)];hip.sync()?;hip.copy_d2h_sync(&mut b,$p)?;f.write_all(&b)?;
    }}}
    let bw=b.decode_bw();
    go!(o,if embed_fmt==13{"hc_embed_q5k"}else{"hc_embed"},(grid(d,256).0,1,1),256,0;embed,k,id,d);
    go!(o,"hc_norm",(1,1,1),256,0;k,self.enorm,v,d,x.eps.to_bits());
    o.norm(prev,self.hnorm,normed)?;
    save!(prev,h);
    if bw!=0 {
        b.draft_eh(self.eh,v,normed,packed,state)?;
    }else{
        for s in 0..x.h{
            copy(hip,v.wrapping_byte_add(d*4),normed.wrapping_byte_add(s*d*4),d*4)?;
            o.pack(v,2*d)?;
            let dst=state.wrapping_byte_add(s*d*4);
            let p6b1=std::env::var("QWEN4_P6_B1").as_deref()!=Ok("0");
            if p6b1 && bw&BW_DENSE!=0 && self.eh.fmt==13 && o.funcs.contains_key("q4_bw_q5k_wave1") {
                let kname = if o.funcs.contains_key("q4_b32_q5k_wave1") { "q4_b32_q5k_wave1" } else { "q4_bw_q5k_wave1" };
                go!(o,kname,(grid(self.eh.n,4).0,1,1),128,0;self.eh.w,packed,dst,self.eh.k,self.eh.n);
            }else if p6b1 && bw&BW_DENSE!=0 && self.eh.fmt==12 && o.funcs.contains_key("q4_bw_q4k_wave1") {
                let kname = if o.funcs.contains_key("q4_b32_q4k_wave1") { "q4_b32_q4k_wave1" } else { "q4_bw_q4k_wave1" };
                go!(o,kname,(grid(self.eh.n,4).0,1,1),128,0;self.eh.w,packed,dst,self.eh.k,self.eh.n);
            }else{
                o.dense(self.eh,packed,dst)?;
            }
        }
    }
    save!(state,h);
    let l=&self.block;
    o.hc(state,&l.attn)?;
    let Mixer::Attn{index,q,k:wk,v:wv,qn:nq,kn:nk,out,kc,vc}=&l.mix else{unreachable!()};
    if let Some(w)=index{o.index(w,pos,1,up,down,scores,ids)?;}
    let p6b1=std::env::var("QWEN4_P6_B1").as_deref()!=Ok("0");
    if bw&BW_DENSE!=0 && q.fmt==8 {
        let kname = if o.funcs.contains_key("q4_b32_q8_wave1") { "q4_b32_q8_wave1" } else { "q4_bw_q8_wave1" };
        go!(o,kname,(grid(q.n,4).0,1,1),128,0;q.w,packed,qz,q.k,q.n,q.k/32,q.n);
    }else if bw&BW_DENSE!=0 && q.fmt==13 {
        let kname = if o.funcs.contains_key("q4_b32_q5k_wave1") { "q4_b32_q5k_wave1" } else { "q4_bw_q5k_wave1" };
        go!(o,kname,(grid(q.n,4).0,1,1),128,0;q.w,packed,qz,q.k,q.n);
    }else if p6b1 && bw&BW_DENSE!=0 && q.fmt==12 && o.funcs.contains_key("q4_bw_q4k_wave1") {
        let kname = if o.funcs.contains_key("q4_b32_q4k_wave1") { "q4_b32_q4k_wave1" } else { "q4_bw_q4k_wave1" };
        go!(o,kname,(grid(q.n,4).0,1,1),128,0;q.w,packed,qz,q.k,q.n);
    }else{
        o.dense(*q,packed,qz)?;
    }
    if bw&BW_SMALL!=0 && wk.fmt==8 && wv.fmt==8 && wk.k==wv.k && wk.n==wv.n {
        if o.funcs.contains_key("q4_b32_q8_pair_cta256") {
            go!(o,"q4_b32_q8_pair_cta256",(wk.n as u32,2,1),256,0;wk.w,wv.w,packed,k,v,wk.k,wk.n,wk.n,0);
        }else{
            go!(o,"q4_bw_q8_pair_cta256",(wk.n as u32,2,1),256,0;wk.w,wv.w,packed,k,v,wk.k,wk.n,wk.n,0);
        }
    }else if p6b1 && bw&BW_DENSE!=0 && wk.fmt==13 && wv.fmt==13 {
        let kname = if o.funcs.contains_key("q4_b32_q5k_wave1") { "q4_b32_q5k_wave1" } else { "q4_bw_q5k_wave1" };
        go!(o,kname,(grid(wk.n,4).0,1,1),128,0;wk.w,packed,k,wk.k,wk.n);
        go!(o,kname,(grid(wv.n,4).0,1,1),128,0;wv.w,packed,v,wv.k,wv.n);
    }else if p6b1 && bw&BW_DENSE!=0 && wk.fmt==12 && wv.fmt==12 && o.funcs.contains_key("q4_bw_q4k_wave1") {
        let kname = if o.funcs.contains_key("q4_b32_q4k_wave1") { "q4_b32_q4k_wave1" } else { "q4_bw_q4k_wave1" };
        go!(o,kname,(grid(wk.n,4).0,1,1),128,0;wk.w,packed,k,wk.k,wk.n);
        go!(o,kname,(grid(wv.n,4).0,1,1),128,0;wv.w,packed,v,wv.k,wv.n);
    }else{
        o.dense(*wk,packed,k)?;
        o.dense(*wv,packed,v)?;
    }
    let p=positions.offset(pos*4);
    go!(o,"qwen_gqa_qknorm_rope_kv",grid(x.heads+x.kv,1),256,0;qz,k,v,*nq,*nk,p,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits());
    // During catch-up only K, V and the index survive this row.
    if !predict && trace.is_none(){return Ok(0)}
    let scale=(x.hd as f32).sqrt().recip().to_bits();
    if let Some(buf)=attention.filter(|_|o.compact_sparse || pos>=64){
        let heads=x.heads as u32;
        if o.compact_sparse {
            let parts=(pos+1).min(2051).div_ceil(4).min(128) as u32;
            go!(o,"qsa_gqa_scores_compact",(parts,heads/4,1),128,0;qn,kc.ptr(),p,buf.ptr(),ids,x.kv,x.hd,scale);
            go!(o,"qsa_gqa_probs_compact",(heads,1,1),256,0;buf.ptr(),p);
            go!(o,"qsa_gqa_values_compact",((x.hd/32) as u32,heads/4,1),256,0;buf.ptr(),gate,vc.ptr(),p,ids,packed,x.kv,x.hd);
        }else{
            go!(o,"qwen_gqa_scores",((pos+1).min(128) as u32,heads,1),x.hd/2,0;qn,kc.ptr(),p,buf.ptr(),x.kv,x.hd,x.limit,scale);
            o.mask(buf.ptr(),ids,pos,1)?;
            go!(o,"qwen_gqa_probs",(heads,1,1),x.hd,0;buf.ptr(),p,x.limit);
            go!(o,"qwen4_gqa_values",((x.hd/32) as u32,heads,1),256,0;buf.ptr(),gate,vc.ptr(),p,packed,x.kv,x.hd,x.limit);
        }
    }else{
        go!(o,"qwen_gqa_half_v",grid(x.heads,1),x.hd,(64+x.hd+2)*4;qn,gate,kc.ptr(),vc.ptr(),p,packed,x.heads,x.kv,scale);
    }
    if bw&BW_DENSE!=0 && out.fmt==8 {
        let kname = if o.funcs.contains_key("q4_b32_q8_wave1") { "q4_b32_q8_wave1" } else { "q4_bw_q8_wave1" };
        go!(o,kname,(grid(out.n,4).0,1,1),128,0;out.w,packed,branch,out.k,out.n,out.k/32,out.n);
    }else if bw&BW_DENSE!=0 && out.fmt==13 {
        let kname = if o.funcs.contains_key("q4_b32_q5k_wave1") { "q4_b32_q5k_wave1" } else { "q4_bw_q5k_wave1" };
        go!(o,kname,(grid(out.n,4).0,1,1),128,0;out.w,packed,branch,out.k,out.n);
    }else if p6b1 && bw&BW_DENSE!=0 && out.fmt==12 && o.funcs.contains_key("q4_bw_q4k_wave1") {
        let kname = if o.funcs.contains_key("q4_b32_q4k_wave1") { "q4_b32_q4k_wave1" } else { "q4_bw_q4k_wave1" };
        go!(o,kname,(grid(out.n,4).0,1,1),128,0;out.w,packed,branch,out.k,out.n);
    }else{
        o.dense(*out,packed,branch)?;
    }
    o.add(state,branch)?;
    save!(state,h);
    o.hc(state,&l.ffn)?;
    go!(o,"q4_router_rows",grid(x.ne+1,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne);
    go!(o,"q4_router_select",grid(1,1),32,0;scores,ids,weights,x.ne,x.top);
    if l.gate.fmt==23 && l.up.fmt==23 && l.gate.stride==l.up.stride && o.funcs.contains_key("q4_b32_moe_gu_iq4xs") {
        go!(o,"q4_b32_moe_gu_iq4xs",(grid(x.ff,4).0,1,x.top as u32),128,0;
            l.gate.w,l.up.w,packed,gate,up,d,x.ff,ids,l.gate.stride,x.top);
    }else if bw&BW_MOE!=0 && l.gate.fmt==l.up.fmt && matches!(l.gate.fmt,18|21|23) && l.gate.stride==l.up.stride {
        go!(o,"q4_bw_moe_gu_fused",(grid(x.ff,4).0,1,x.top as u32),128,0;
            l.gate.w,l.up.w,l.gate.fmt,packed,gate,up,d,x.ff,ids,l.gate.stride,x.top);
    }else if p6b1 && bw&BW_MOE!=0 && l.gate.fmt==l.up.fmt && matches!(l.gate.fmt,12|13) && l.gate.stride==l.up.stride {
        go!(o,"q4_bw_moe_gu_fused_k",(grid(x.ff,4).0,1,x.top as u32),128,0;
            l.gate.w,l.up.w,l.gate.fmt,packed,gate,up,d,x.ff,ids,l.gate.stride,x.top);
    }else{
        o.routed(l.gate,ids,false,gate)?;
        o.routed(l.up,ids,false,up)?;
    }
    if bw&BW_SMALL!=0 && l.sg.fmt==8 && l.su.fmt==8 {
        if o.funcs.contains_key("q4_b32_q8_pair_cta256") {
            go!(o,"q4_b32_q8_pair_cta256",(x.ff as u32,2,1),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
        }else{
            go!(o,"q4_bw_q8_pair_cta256",(x.ff as u32,2,1),256,0;l.sg.w,l.su.w,packed,gate,up,d,x.ff,(x.top+1)*x.ff,x.top*x.ff);
        }
    }else if p6b1 && bw&BW_DENSE!=0 && l.sg.fmt==13 && l.su.fmt==13 {
        let off=x.top*x.ff*4;
        let kname = if o.funcs.contains_key("q4_b32_q5k_wave1") { "q4_b32_q5k_wave1" } else { "q4_bw_q5k_wave1" };
        go!(o,kname,(grid(l.sg.n,4).0,1,1),128,0;l.sg.w,packed,gate.wrapping_byte_add(off),l.sg.k,l.sg.n);
        go!(o,kname,(grid(l.su.n,4).0,1,1),128,0;l.su.w,packed,up.wrapping_byte_add(off),l.su.k,l.su.n);
    }else if p6b1 && bw&BW_DENSE!=0 && l.sg.fmt==12 && l.su.fmt==12 && o.funcs.contains_key("q4_bw_q4k_wave1") {
        let off=x.top*x.ff*4;
        let kname = if o.funcs.contains_key("q4_b32_q4k_wave1") { "q4_b32_q4k_wave1" } else { "q4_bw_q4k_wave1" };
        go!(o,kname,(grid(l.sg.n,4).0,1,1),128,0;l.sg.w,packed,gate.wrapping_byte_add(off),l.sg.k,l.sg.n);
        go!(o,kname,(grid(l.su.n,4).0,1,1),128,0;l.su.w,packed,up.wrapping_byte_add(off),l.su.k,l.su.n);
    }else{
        let off=x.top*x.ff*4;
        o.dense(l.sg,packed,gate.wrapping_byte_add(off))?;
        o.dense(l.su,packed,up.wrapping_byte_add(off))?;
    }
    go!(o,"q4_product_pack",grid((x.top+1)*x.ff,256),256,0;gate,up,packed);
    if bw&BW_MOE!=0 && l.down.k==512 && matches!(l.down.fmt,21|23) {
        go!(o,"q4_bw_moe_down_sub16",(grid(l.down.n,8).0,1,x.top as u32),128,0;
            l.down.w,l.down.fmt,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
    }else if bw&BW_MOE!=0 && l.down.fmt==12 {
        let kname = if o.funcs.contains_key("q4_b32_moe_down_q4k") { "q4_b32_moe_down_q4k" } else { "q4_bw_moe_down_q4k" };
        go!(o,kname,(grid(l.down.n,16).0,1,x.top as u32),128,0;
            l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
    }else if p6b1 && bw&BW_MOE!=0 && l.down.fmt==13 {
        go!(o,"q4_bw_moe_down_q5k",(grid(l.down.n,16).0,1,x.top as u32),128,0;
            l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
    }else if p6b1 && bw&BW_MOE!=0 && l.down.fmt==14 {
        go!(o,"q4_bw_moe_down_q6k",(grid(l.down.n,4).0,1,x.top as u32),128,0;
            l.down.w,packed,down,l.down.k,l.down.n,ids,l.down.stride,x.top);
    }else{
        o.routed(l.down,ids,true,down)?;
    }
    let sd_in=packed.wrapping_byte_add(x.top*l.sd.k/32*40);
    let sd_out=down.wrapping_byte_add(x.top*l.sd.n*4);
    if bw&BW_SMALL!=0 && l.sd.fmt==8 {
        let kname = if o.funcs.contains_key("q4_b32_q8_wave1") { "q4_b32_q8_wave1" } else { "q4_bw_q8_wave1" };
        go!(o,kname,(grid(l.sd.n,4).0,1,1),128,0;l.sd.w,sd_in,sd_out,l.sd.k,l.sd.n,l.sd.k/32,l.sd.n);
    }else if p6b1 && bw&BW_DENSE!=0 && l.sd.fmt==13 {
        let kname = if o.funcs.contains_key("q4_b32_q5k_wave1") { "q4_b32_q5k_wave1" } else { "q4_bw_q5k_wave1" };
        go!(o,kname,(grid(l.sd.n,4).0,1,1),128,0;l.sd.w,sd_in,sd_out,l.sd.k,l.sd.n);
    }else if p6b1 && bw&BW_DENSE!=0 && l.sd.fmt==12 && o.funcs.contains_key("q4_bw_q4k_wave1") {
        let kname = if o.funcs.contains_key("q4_b32_q4k_wave1") { "q4_b32_q4k_wave1" } else { "q4_bw_q4k_wave1" };
        go!(o,kname,(grid(l.sd.n,4).0,1,1),128,0;l.sd.w,sd_in,sd_out,l.sd.k,l.sd.n);
    }else{
        o.dense(l.sd,sd_in,sd_out)?;
    }
    go!(o,"q4_merge_add",grid(d,128),128,0;branch,down,weights,state,low.wrapping_byte_add(x.r*4),d,x.top,x.h);
    save!(state,h);
    o.hc(state,&self.head)?;
    save!(mixed,d);
    if bw&BW_DENSE!=0 && output.fmt==14 {
        let kname=if o.funcs.contains_key("q4_bw_q6_rp_wave1"){"q4_bw_q6_rp_wave1"}else{"q4_bw_q6_wave1"};
        go!(o,kname,(grid(output.n,4).0,1,1),128,0;output.w,packed,logits,output.k,output.n);
    }else{
        o.dense(output,packed,logits)?;
    }
    b.reduce(logits,output.n,0)?;
    let id=b.read_ids(1,output.n)?[0];
    if check || trace.is_some(){
        hip.copy_d2h_sync(host,logits)?;
        if argmax(host)?!=id{return Err("draft argmax mismatch".into())}
        if let Some(f)=trace{f.write_all(host)?;}
    }
    Ok(id)
 }
}
pub fn argmax(host:&[u8])->Result<u32>{
    let mut best=f32::NEG_INFINITY;
    let mut id=0;
    for (i,b) in host.chunks_exact(4).enumerate(){
        let v=f32::from_le_bytes(b.try_into()?);
        if !v.is_finite(){return Err("nonfinite verification logits".into())}
        if v>best{best=v;id=i as u32}
    }
    Ok(id)
}

pub fn accepted(input:&[u32],pred:&[u32])->usize{
    input[1..].iter().zip(pred).take_while(|(a,b)|a==b).count()
}
// Compare one-time setup only against the number of future opportunities.
// A restored or live prefix does not pay for already valid rows.
pub fn skip(missing:usize,limit:usize)->bool{
    limit<8 || missing>limit.saturating_mul(64)
}
pub fn fallback(width:usize,rounds:usize,accepted:usize,ms:f64,base:f64)->bool{
    // Width two breaks even at ~0.4 accepted tokens per round on gfx1100.
    // Avoid deciding a mixed prompt on its first few misses, but bail out
    // quickly on near-zero acceptance. Wider chains cost more per round.
    let slow=accepted<rounds && ms>base*(rounds+accepted) as f64*1.03;
    if width==2{
        (rounds>=4 && accepted*4<rounds) || (rounds>=12 && (accepted*3<rounds || slow))
    }else{
        rounds>=4 && (accepted*2<rounds || slow)
    }
}

#[cfg(test)]
mod tests{
 use super::*;
 #[test]
 fn rollback_lengths(){
    for (pred,n) in [([0,3,4],0),([2,0,4],1),([2,3,4],2)]{
        assert_eq!(accepted(&[1,2,3],&pred),n);
    }
 }
 #[test]
 fn guard(){
    assert!(skip(4081,16));
    assert!(!skip(2501,64));
    assert!(!skip(8,16));
    assert!(skip(1,4));
 }
 #[test]
 fn recovery(){
    assert!(!fallback(2,3,0,90.,9.));
    assert!(fallback(2,4,0,52.,9.));
    assert!(!fallback(2,5,2,65.,9.));
    assert!(!fallback(2,7,3,92.,9.));
    assert!(fallback(2,12,4,156.,9.));
    assert!(!fallback(2,12,7,156.,9.));
    assert!(fallback(3,4,3,90.,9.));
    assert!(!fallback(2,12,12,240.,9.));
 }
 #[test]
 #[ignore="requires Qwen4 GGUF shards"]
 fn real_inventory()->Result<()>{
    let paths=["Q4_FIRST","Q4_SECOND"].map(|k|PathBuf::from(std::env::var_os(k).unwrap()));
    let files=Shards::open(&paths)?;
    let m=&files.files[0];
    let spans=inventory(m)?;
    assert_eq!(spans.iter().map(|(_,n)|n).sum::<usize>(),486792192);
    for (a,n) in super::super::super::iq3::segments(m,40)?{
        assert!(spans.iter().all(|&(b,k)|b+k as u64<=a || a+n as u64<=b));
    }
    Ok(())
 }
}

// Delay the timing decision until the measured prefix is representative.
// A run with almost no useful proposals still leaves speculation promptly.
#[cfg(test)]
pub fn recalibrated(rounds:usize,accepted:usize,ms:f64,base:f64)->bool {
    (rounds>=5 && accepted*4<rounds) ||
    (rounds>=20 && accepted<rounds && ms>base*(rounds+accepted) as f64*1.05)
}

/// Spike-resilient windowed MTP fallback tracker (16-round sliding window, drops top-2 OS/WDDM spikes)
/// with exponential-backoff auto-reprobe (32 -> 64 -> 128 -> 256 scalar steps).
#[derive(Default)]
pub struct RecoveryTracker {
    window: Vec<(f64, usize)>,
    cursor: usize,
    total_rounds: usize,
    total_accepted: usize,
    cooldown_left: usize,
    next_cooldown: usize,
}
impl RecoveryTracker {
    const CAP: usize = 16;
    pub fn record(&mut self, round_ms: f64, accepted: usize) {
        self.total_rounds += 1;
        self.total_accepted += accepted;
        if self.window.len() < Self::CAP {
            self.window.push((round_ms, accepted));
        } else {
            self.window[self.cursor] = (round_ms, accepted);
            self.cursor = (self.cursor + 1) % Self::CAP;
        }
    }
    pub fn enter_fallback(&mut self) {
        let cd = if self.next_cooldown == 0 { 32 } else { self.next_cooldown };
        self.cooldown_left = cd;
        self.next_cooldown = (cd * 2).min(256);
    }
    pub fn tick_scalar_step(&mut self) -> bool {
        if self.cooldown_left == 0 {
            return false;
        }
        self.cooldown_left -= 1;
        if self.cooldown_left == 0 {
            self.window.clear();
            self.cursor = 0;
            self.total_rounds = 0;
            self.total_accepted = 0;
            return true;
        }
        false
    }
    pub fn should_fallback(&self, base: f64) -> bool {
        if self.total_rounds >= 5 && self.total_accepted * 4 < self.total_rounds {
            return true;
        }
        if self.window.len() < Self::CAP {
            return false;
        }
        // Never permanently kill MTP on a transient 16-round terminology dip when overall acceptance is strong (>=50%).
        if self.total_accepted * 2 >= self.total_rounds {
            return false;
        }
        let win_acc: usize = self.window.iter().map(|&(_, a)| a).sum();
        if win_acc * 4 < Self::CAP {
            return true;
        }
        // At >=50% recent acceptance, Phase A width-2 verification is always net-positive;
        // never permanently demote due to transient OS/WDDM latency spikes.
        if win_acc * 2 >= Self::CAP {
            return false;
        }
        // Trimmed mean over the 14 fastest rounds (drops top-2 OS/WDDM spikes).
        let mut times: [f64; Self::CAP] = [0.0; Self::CAP];
        for (i, &(t, _)) in self.window.iter().enumerate() { times[i] = t; }
        times.sort_by(|a, b| a.total_cmp(b));
        let trimmed_ms: f64 = times[..Self::CAP - 2].iter().sum::<f64>() * (Self::CAP as f64 / (Self::CAP - 2) as f64);
        trimmed_ms > base * (Self::CAP + win_acc) as f64 * 1.05
    }
}

#[derive(Default)]
pub struct Adaptive {
    streak:usize,
    w2_rounds:usize,
    w2_tokens:usize,
    w2_ms:f64,
    wide_rounds:usize,
    wide_misses:usize,
    wide_tokens:usize,
    wide_ms:f64,
    locked_w2:bool,
    use_ewma:bool,
    ewma_hits:f64,
    ewma_trials:f64,
}
impl Adaptive {
    pub fn from_env()->Self {
        let mut a = Self::default();
        a.use_ewma = std::env::var("QWEN4_MTP_EWMA").as_deref() != Ok("0");
        a
    }
    pub fn width(&self)->usize {
        if self.use_ewma {
            if self.ewma_trials < 2.0 { return 2; }
            let p = self.ewma_hits / self.ewma_trials;
            return if p >= 0.80 { 4 } else if p >= 0.65 { 3 } else { 2 };
        }
        if self.locked_w2 { return 2; }
        match self.streak {0..=7=>2,8=>3,_=>4}
    }
    #[cfg(test)]
    pub fn record(&mut self,m:usize,keep:usize){
        self.streak=if keep==m{self.streak+1}else{0};
    }
    pub fn record_timed(&mut self,m:usize,keep:usize,round_ms:f64){
        if self.use_ewma {
            let hits = (keep - 1) as f64;
            let trials = ((keep - 1) + usize::from(keep < m)) as f64;
            const DECAY: f64 = 0.85;
            self.ewma_hits = self.ewma_hits * DECAY + hits;
            self.ewma_trials = self.ewma_trials * DECAY + trials;
            return;
        }
        if m==2 {
            self.w2_rounds+=1;
            self.w2_tokens+=keep;
            self.w2_ms+=round_ms;
        } else {
            self.wide_rounds+=1;
            self.wide_tokens+=keep;
            self.wide_ms+=round_ms;
            if keep<m { self.wide_misses+=1; }
            if (self.wide_rounds<=4 && self.wide_misses>=2)
                || (self.wide_rounds>=4 && self.w2_rounds>=8 && self.wide_tokens>0 && self.w2_tokens>0
                    && (self.wide_ms/self.wide_tokens as f64) > (self.w2_ms/self.w2_tokens as f64)*1.02)
            {
                self.locked_w2=true;
            }
        }
        self.streak=if !self.locked_w2 && keep==m{self.streak+1}else{0};
    }
}

/// Phase 7-B1: Zero-cost 4-gram prompt/history suffix lookup.
/// Searches the most recent 16,384 tokens backwards for an exact 4-gram match and returns
/// up to `max_draft` continuation tokens (0.0 ms GPU cost, 100% lossless after target verify).
pub fn prompt_lookup(history: &[u32], max_draft: usize) -> Option<&[u32]> {
    let n = history.len();
    const NGRAM: usize = 4;
    if max_draft == 0 || n <= NGRAM { return None; }
    let min_start = n.saturating_sub(16384);
    let pat = &history[n - NGRAM..n];
    let mut i = n - NGRAM;
    while i > min_start {
        i -= 1;
        if &history[i..i + NGRAM] == pat {
            let start = i + NGRAM;
            let end = (start + max_draft).min(n);
            if end > start {
                return Some(&history[start..end]);
            }
        }
    }
    None
}

/// Phase 26-B: Zero-dependency O(1)-amortized Suffix Automaton (SAM) for exact longest-suffix
/// matching across arbitrary context lengths (0 B GPU VRAM, ~O(N) compact CPU RAM).
/// Each `push_and_match(tok)` returns `(match_len, end_pos)` of the longest suffix ending at
/// the newly pushed token that occurred strictly earlier in the stream, then updates the SAM.
struct SamState {
    len: u32,
    link: i32,
    latest_pos: u32,
    next: Vec<(u32, u32)>,
}

impl SamState {
    #[inline]
    fn get(&self, tok: u32) -> Option<u32> {
        self.next.iter().find(|&&(k, _)| k == tok).map(|&(_, v)| v)
    }

    #[inline]
    fn set(&mut self, tok: u32, dst: u32) {
        if let Some(entry) = self.next.iter_mut().find(|(k, _)| *k == tok) {
            entry.1 = dst;
        } else {
            self.next.push((tok, dst));
        }
    }
}

pub struct SuffixAutomaton {
    states: Vec<SamState>,
    last: usize,
    synced: usize,
    last_match: (usize, usize),
}

impl SuffixAutomaton {
    pub fn with_capacity(tokens: usize) -> Self {
        let mut states = Vec::with_capacity((tokens * 2).max(16));
        states.push(SamState { len: 0, link: -1, latest_pos: 0, next: Vec::new() });
        Self { states, last: 0, synced: 0, last_match: (0, 0) }
    }

    /// Extends the automaton with `tok` at 0-based stream index `idx` and returns
    /// `(match_len, prev_end_pos)` for the longest suffix of `history[0..=idx]` that
    /// occurred strictly earlier (`prev_end_pos < idx`).
    pub fn push_and_match(&mut self, tok: u32, idx: usize) -> (usize, usize) {
        let cur = self.states.len();
        let new_len = self.states[self.last].len + 1;
        self.states.push(SamState {
            len: new_len,
            link: 0,
            latest_pos: idx as u32,
            next: Vec::new(),
        });
        let mut p = self.last as i32;
        while p != -1 && self.states[p as usize].get(tok).is_none() {
            self.states[p as usize].set(tok, cur as u32);
            p = self.states[p as usize].link;
        }
        let matched = if p == -1 {
            self.states[cur].link = 0;
            (0, 0)
        } else {
            let q = self.states[p as usize].get(tok).unwrap() as usize;
            let match_len = self.states[p as usize].len as usize + 1;
            let prev_end = self.states[q].latest_pos as usize;
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
                self.states[q].latest_pos = idx as u32;
            } else {
                let clone = self.states.len();
                let clone_next = self.states[q].next.clone();
                let clone_link = self.states[q].link;
                self.states.push(SamState {
                    len: self.states[p as usize].len + 1,
                    link: clone_link,
                    latest_pos: idx as u32,
                    next: clone_next,
                });
                while p != -1 && self.states[p as usize].get(tok) == Some(q as u32) {
                    self.states[p as usize].set(tok, clone as u32);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
            (match_len, prev_end)
        };
        self.last = cur;
        self.synced = idx + 1;
        self.last_match = matched;
        matched
    }

    /// Synchronizes the SAM up to and including `history[pos]` and returns `(match_len, cont)`
    /// containing up to `max_draft` continuation tokens (wrapping periodic suffixes when `end_pos`
    /// is close to `pos`, always drawing strictly from `history[..=pos]`).
    pub fn sync_and_query(&mut self, history: &[u32], pos: usize, max_draft: usize) -> (usize, Vec<u32>) {
        if pos >= history.len() {
            return (0, Vec::new());
        }
        if self.synced > pos + 1 {
            *self = Self::with_capacity(pos + 64);
        }
        while self.synced <= pos {
            let idx = self.synced;
            let _ = self.push_and_match(history[idx], idx);
        }
        let (match_len, end_pos) = self.last_match;
        if match_len == 0 || max_draft == 0 || end_pos >= pos {
            return (0, Vec::new());
        }
        let period = pos - end_pos;
        let mut out = Vec::with_capacity(max_draft);
        for k in 0..max_draft {
            let src = if end_pos + 1 + k <= pos {
                end_pos + 1 + k
            } else {
                end_pos + 1 + (k % period)
            };
            out.push(history[src]);
        }
        (match_len, out)
    }
}

#[test]
fn suffix_automaton_matches_bruteforce_reference() {
    // Exhaustive verification against O(N^2) longest-suffix reference on random, code-like, and periodic inputs.
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_u32 = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut cases: Vec<Vec<u32>> = vec![
        vec![1, 1, 1, 1, 1, 1, 1, 1],
        vec![10, 20, 30, 10, 20, 30, 10, 20, 30, 40],
        vec![10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40],
        vec![1, 2, 1, 2, 3, 1, 2, 1, 2, 1, 2, 3],
    ];
    for alphabet in [2u32, 4, 16] {
        let seq: Vec<u32> = (0..180).map(|_| next_u32() % alphabet).collect();
        cases.push(seq);
    }
    for seq in &cases {
        let mut sam = SuffixAutomaton::with_capacity(seq.len());
        for pos in 0..seq.len() {
            let (mlen, cont) = sam.sync_and_query(seq, pos, 7);
            // Reference: exact maximum suffix length matching any earlier end_pos < pos.
            let mut ref_len = 0usize;
            for e in 0..pos {
                let mut l = 0usize;
                while l <= e && seq[e - l] == seq[pos - l] {
                    l += 1;
                }
                if l > ref_len {
                    ref_len = l;
                }
            }
            assert_eq!(mlen, ref_len, "pos={pos} seq_len={}", seq.len());
            if mlen > 0 {
                let end_pos = sam.last_match.1;
                assert!(end_pos < pos);
                assert_eq!(&seq[end_pos + 1 - mlen..=end_pos], &seq[pos + 1 - mlen..=pos]);
                assert_eq!(cont.len(), 7);
                assert_eq!(cont[0], seq[end_pos + 1]);
            } else {
                assert!(cont.is_empty());
            }
        }
    }
}

#[test]
fn ewma_and_prompt_lookup_behavior() {
    let h = vec![10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40];
    assert_eq!(prompt_lookup(&h, 3), Some(&[50, 60, 70][..]));
    let h3 = vec![1, 2, 3, 4, 5, 9, 2, 3, 4];
    assert_eq!(prompt_lookup(&h3, 2), None); // 3-gram ignored to avoid prose/number false positives
    assert_eq!(prompt_lookup(&[1, 2, 3, 4, 5], 3), None);

    let mut a = Adaptive { use_ewma: true, ..Default::default() };
    assert_eq!(a.width(), 2);
    for _ in 0..4 { a.record_timed(2, 2, 7.0); }
    assert_eq!(a.width(), 4);
    for _ in 0..8 { a.record_timed(4, 1, 9.0); }
    assert_eq!(a.width(), 2);
    for _ in 0..6 { a.record_timed(2, 2, 7.0); }
    assert!(a.width() >= 3);
}
#[test]
fn adaptive_rejection_and_calibration(){
    for keep in 1..=4 {
        let mut policy=Adaptive::default();
        for _ in 0..8 {assert_eq!(policy.width(),2);policy.record(2,2)}
        assert_eq!(policy.width(),3);
        policy.record(3,3);
        assert_eq!(policy.width(),4);
        policy.record(4,keep);
        assert_eq!(policy.width(),if keep==4{4}else{2});
    }
    // Cost-aware auto-fallback: repeated misses on wide probes lock to fixed width 2.
    let mut p=Adaptive::default();
    for _ in 0..8 { p.record_timed(2,2,10.0); }
    assert_eq!(p.width(),3);
    p.record_timed(3,1,12.0);
    for _ in 0..8 { p.record_timed(2,2,10.0); }
    assert_eq!(p.width(),3);
    p.record_timed(3,2,12.0);
    for _ in 0..10 { p.record_timed(2,2,10.0); }
    assert_eq!(p.width(),2);
    assert!(!recalibrated(12,4,170.,9.));
    assert!(recalibrated(5,0,65.,9.));
    assert!(recalibrated(20,8,275.,9.));
    // High cumulative acceptance (>=50%) must survive a transient 16-round terminology dip.
    let mut rt=RecoveryTracker::default();
    for _ in 0..120 { rt.record(9.0, 1); }
    for _ in 0..13 { rt.record(10.0, 0); }
    for _ in 0..3 { rt.record(9.0, 1); }
    assert!(!rt.should_fallback(7.0));
    assert!(!recalibrated(20,14,260.,9.));

    // Spike-resilient tracker: 2 huge WDDM spikes with 75% acceptance must NOT fallback.
    let mut tr=RecoveryTracker::default();
    for i in 0..20 {
        let ms = if i==3 || i==11 { 120.0 } else { 9.0 };
        let acc = usize::from(i % 4 != 0);
        tr.record(ms, acc);
        assert!(!tr.should_fallback(7.5));
    }
    // Sustained low acceptance (<25%) still bails out at round 5.
    let mut low=RecoveryTracker::default();
    for _ in 0..5 { low.record(9.0, 0); }
    assert!(low.should_fallback(7.5));
    // Sustained genuinely slow 31% acceptance (5/16) falls back even without spikes.
    let mut slow=RecoveryTracker::default();
    for i in 0..16 { slow.record(16.0, usize::from(i < 5)); }
    assert!(slow.should_fallback(7.5));
    // Exponential-backoff auto-reprobe: 32 -> 64 scalar steps, then resets window cleanly.
    slow.enter_fallback();
    for _ in 0..31 { assert!(!slow.tick_scalar_step()); }
    assert!(slow.tick_scalar_step());
    assert!(!slow.should_fallback(7.5));
    slow.enter_fallback();
    for _ in 0..63 { assert!(!slow.tick_scalar_step()); }
    assert!(slow.tick_scalar_step());
}
