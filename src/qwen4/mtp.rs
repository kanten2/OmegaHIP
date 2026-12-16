//! Qwen4exp NextN. Private KV/index state, target HC rows before the output mixer.
use super::*;
use std::io::Write;

pub(super) struct Draft {
    pub block:Layer, head:Hc, pub enorm:Ptr, pub hnorm:Ptr, pub eh:Matrix,
    pub hc:DeviceBuffer, pub width:usize,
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
    // Row 0 is the zero carry for BOS. Row p+1 is the target output at p.
    let hc=zero(hip,(x.limit+1)*x.hidden*4)?;
    hip.sync()?;
    Ok(Self{block,head,enorm,hnorm,eh,hc,width})
 }
 pub fn step(&self,b:&batch::Batch,check:bool,o:&Ops,arena:&DeviceBuffer,stride:usize,embed:Ptr,output:Matrix,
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
    go!(o,"hc_embed",(grid(d,256).0,1,1),256,0;embed,k,id,d);
    go!(o,"hc_norm",(1,1,1),256,0;k,self.enorm,v,d,x.eps.to_bits());
    o.norm(prev,self.hnorm,normed)?;
    save!(prev,h);
    for s in 0..x.h{
        copy(hip,v.wrapping_byte_add(d*4),normed.wrapping_byte_add(s*d*4),d*4)?;
        o.pack(v,2*d)?;
        o.dense(self.eh,packed,state.wrapping_byte_add(s*d*4))?;
    }
    save!(state,h);
    let l=&self.block;
    o.hc(state,&l.attn)?;
    let Mixer::Attn{index,q,k:wk,v:wv,qn:nq,kn:nk,out,kc,vc}=&l.mix else{unreachable!()};
    if let Some(w)=index{o.index(w,pos,1,up,down,scores,ids)?;}
    o.dense(*q,packed,qz)?;
    o.dense(*wk,packed,k)?;
    o.dense(*wv,packed,v)?;
    let p=positions.offset(pos*4);
    go!(o,"qwen_gqa_qknorm_rope_kv",grid(x.heads+x.kv,1),256,0;qz,k,v,*nq,*nk,p,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits());
    // During catch-up only K, V and the index survive this row.
    if !predict && trace.is_none(){return Ok(0)}
    let scale=(x.hd as f32).sqrt().recip().to_bits();
    if let Some(buf)=attention.filter(|_|pos>=64){
        let heads=x.heads as u32;
        go!(o,"qwen_gqa_scores",((pos+1).min(128) as u32,heads,1),x.hd/2,0;qn,kc.ptr(),p,buf.ptr(),x.kv,x.hd,x.limit,scale);
        o.mask(buf.ptr(),ids,pos,1)?;
        go!(o,"qwen_gqa_probs",(heads,1,1),x.hd,0;buf.ptr(),p,x.limit);
        go!(o,"qwen4_gqa_values",((x.hd/32) as u32,heads,1),256,0;buf.ptr(),gate,vc.ptr(),p,packed,x.kv,x.hd,x.limit);
    }else{
        go!(o,"qwen_gqa_half_v",grid(x.heads,1),x.hd,(x.limit+x.hd+2)*4;qn,gate,kc.ptr(),vc.ptr(),p,packed,x.heads,x.kv,scale);
    }
    o.dense(*out,packed,branch)?;
    o.add(state,branch)?;
    save!(state,h);
    o.hc(state,&l.ffn)?;
    go!(o,"q4_router_rows",grid(x.ne+1,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne);
    go!(o,"q4_router_select",grid(1,1),32,0;scores,ids,weights,x.ne,x.top);
    o.experts(l.gate,l.sg,ids,false,gate)?;
    o.experts(l.up,l.su,ids,false,up)?;
    go!(o,"q4_product_pack",grid((x.top+1)*x.ff,256),256,0;gate,up,packed);
    o.experts(l.down,l.sd,ids,true,down)?;
    go!(o,"q4_merge_add",grid(d,128),128,0;branch,down,weights,state,low.wrapping_byte_add(x.r*4),d,x.top,x.h);
    save!(state,h);
    o.hc(state,&self.head)?;
    save!(mixed,d);
    o.dense(output,packed,logits)?;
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
