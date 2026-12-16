//! Rows are contiguous within each scratch buffer. Recurrent scans update
//! the same state as decode, and the final prompt row stays on the scalar
//! path to keep the pre-generation checkpoint at exactly n-1.
use super::*;

pub(super) struct Batch<'a> {
    pub width:usize,
    tiles:bool,
    ops:Ops<'a>,
    arena:DeviceBuffer,
    stride:usize,
    groups:DeviceBuffer,
    paired:DeviceBuffer,
    gathered:DeviceBuffer,
    attention:DeviceBuffer,
    value_pairs:Option<DeviceBuffer>,
    journal:Option<Journal>,
}
// The last row stays live. Earlier rows are saved directly by the
// convolution and DeltaNet kernels, without an inverse recurrence.
struct Journal {
    delta:Vec<(DeviceBuffer,DeviceBuffer)>,
    ple:DeviceBuffer,
    width:usize,
}
impl<'a> Batch<'a>{
 pub fn new(hip:&'a QwenHip,x:&'a Dims,width:usize,stride:usize,fast:bool)->Result<Self>{
    Self::allocate(hip,x,width,stride,None,fast)
 }
 pub fn verifier(hip:&'a QwenHip,x:&'a Dims,width:usize,stride:usize,layers:&[Layer],pl:&PleLayer)->Result<Self>{
    let mut delta=Vec::new();
    for l in layers {
        if let Mixer::Delta{history,state,..}=&l.mix{
            delta.push((hip.alloc((width-1)*history.len())?,hip.alloc((width-1)*state.len())?));
        }
    }
    Self::allocate(hip,x,64,stride,Some(Journal{delta,ple:hip.alloc(pl.history.len())?,width}),false)
 }
 fn allocate(hip:&'a QwenHip,x:&'a Dims,width:usize,stride:usize,journal:Option<Journal>,fast:bool)->Result<Self>{
    let module=LoadedModule::from_image(&hip.api,if journal.is_some(){crate::hip_core::hip_images!("qwen4-mtp")}else{crate::hip_core::hip_images!("qwen4-batch")})?;
    let mut funcs=BTreeMap::new();
    for name in "dense_batch_8_8 dense_batch_8_14 batch_embed batch_ple_conv batch_split batch_group batch_gather batch_pair batch_shared batch_scatter hc_norm hc_norm_pack hc_down_act hc_up_wave hc_mix_pack hc_add ple_bf16 ple_gate qwen_pack_q8 dense_proj qwen_gdn_conv_silu_l2 qwen_gdn_state_step qwen_gdn_norm_gate_pack qwen_gqa_qknorm_rope_kv qsa_store qsa_norm qsa_score qsa_select qsa_mask qwen_gqa_scores qwen_gqa_probs qwen4_gqa_values q4_router_rows q4_router_select q4_product_pack q4_merge_add".split_whitespace(){
        funcs.insert(name,module.func(&CString::new(name)?)?);
    }
    debug_assert!(!fast || journal.is_none());
    let value_pairs=if fast && x.limit%2==0 {
        for name in ["batch_v_pairs","batch_v_reduce"]{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
        Some(hip.alloc(x.limit*x.kv*x.hd*2)?)
    } else { None };
    if journal.is_some(){
        for name in ["mtp_pair","mtp_rank","mtp_groups","qwen_vocab_argmax","dense_batch_8_12"]{
            funcs.insert(name,module.func(&CString::new(name)?)?);
        }
    }
    let stride=stride*width;
    let arena=hip.alloc(23*stride)?;
    let [packed,normed,low,gates,mixed]=std::array::from_fn(|i|arena.offset(i*stride));
    let ops=Ops{hip,x,hc_fused:true,funcs,_module:module,packed,normed,low,gates,mixed};
    let slots=x.top*width;
    Ok(Self{journal,value_pairs,tiles:std::env::var("QWEN4_PREFILL_TILES").as_deref()!=Ok("0"),ops,width,arena,stride,groups:hip.alloc((4*slots+1)*4)?,
        paired:hip.alloc((2*slots+width)*x.d.max(x.ff)*4)?,
        gathered:hip.alloc((2*slots+width)*x.d.max(x.ff)/32*40)?,
        attention:hip.alloc(x.heads*x.limit*width*4)?})
 }

 pub fn residual(&self)->Ptr{ self.arena.offset(5*self.stride) }

 pub fn run(&self,layers:&[Layer],pl:&PleLayer,embed:Ptr,tokens:&[u32],features:Ptr,
            pos:usize,position:Ptr,events:&mut Option<PrefillEvents>)->Result<()>{
    let o=&self.ops;
    let x=o.x;
    let d=x.d;
    let h=x.hidden;
    let m=tokens.len();
    let mut delta_idx=0;
    if let Some(j)=&self.journal{
        if m<2 || m>j.width{return Err("bad verification width".into())}
        mtp::copy(o.hip,j.ple.ptr(),pl.history.ptr(),pl.history.len())?;
    }
    let z=m as u32;
    let [state,qz,k,v,qn,kn,gate,branch,scores,ids,weights,up,down,qkv,zout,controls,tok]=
        std::array::from_fn(|i|self.arena.offset((i+5)*self.stride));
    let Ops{low,normed,packed,mixed,gates,..}=*o;
    let inject=low.wrapping_byte_add(m*x.r*4);
    let gz=|n:usize,t:usize|(n.div_ceil(t) as u32,1,z);
    let gy=|n:usize,t:usize|(n.div_ceil(t) as u32,z,1);
    let tile=self.tiles && m>=8;
    let matrix=|w:Matrix,input:Ptr,out:Ptr|->Result<()>{
        if tile && matches!(w.fmt,8|14){
            let name=if w.fmt==8{"dense_batch_8_8"}else{"dense_batch_8_14"};
            go!(o,name,(grid(w.n,4).0,grid(m,8).0,1),128,0;w.w,w.fmt,input,out,w.k,w.n,0,0,m);
        }else{
            go!(o,"dense_proj",gy(w.n,16),128,0;w.w,w.fmt,input,out,w.k,w.n,0,0);
        }
        Ok(())
    };
    let dense=|w:Matrix,out:Ptr|matrix(w,packed,out);
    let hc=|a:&Hc|->Result<()>{
        go!(o,"hc_norm_pack",gz(x.h,1),d/4,d*4;state,a.norm,normed,packed,d,x.eps.to_bits());
        go!(o,"hc_down_act",gz(a.down.n,1),256,0;a.down.w,packed,low,h,x.r,x.h);
        go!(o,"qwen_pack_q8",gy(x.r,1024),256,0;low,packed,x.r);
        go!(o,"hc_up_wave",gz(h,4),128,0;a.up.w,packed,gates,x.r);
        go!(o,"hc_mix_pack",gz(d,256),256,0;normed,gates,mixed,packed,d,x.h);
        Ok(())
    };
    let groups=self.groups.ptr();
    let slots=x.top*m;
    let inverse=self.groups.offset((3*slots+1)*4);
    let paired=self.paired.ptr();
    let gathered=self.gathered.ptr();
    let gather=|cols:usize,is_down:bool|->Result<()>{
        go!(o,"batch_gather",grid(2*slots+if tile && is_down{m}else{0},1),64,0;packed,gathered,groups,x.top,cols/32,is_down,slots);
        Ok(())
    };
    let project=|w:Matrix,shared:Matrix,out:Ptr,is_down:bool|->Result<()>{
        // At most one unmatched slot per expert.
        let pairs=if self.value_pairs.is_some(){pair_bound(slots,x.ne)}else{slots};
        go!(o,"batch_pair",(grid(w.n,4).0,1,pairs as u32),128,0;w.w,w.fmt,gathered,paired,w.k,w.n,groups,w.stride,slots);
        if tile{
            let input=if is_down{gathered.wrapping_byte_add(2*slots*(w.k/32)*40)}else{packed};
            matrix(shared,input,paired.wrapping_byte_add(2*slots*w.n*4))?;
        }else{
            go!(o,"batch_shared",gy(w.n,16),128,0;shared.w,shared.fmt,packed,out,w.k,w.n,x.top,is_down);
        }
        let count=slots+if tile{m}else{0};
        go!(o,"batch_scatter",(grid(w.n,256).0,count as u32,1),256,0;paired,out,inverse,w.n,x.top,slots);
        Ok(())
    };
    if let Some(ev)=events.as_mut(){ev.mark("ple_upload_unpack")?;}
    o.hip.copy_h2d_sync(tok,&tokens.iter().flat_map(|t|t.to_le_bytes()).collect::<Vec<_>>())?;
    go!(o,"batch_embed",(grid(d,256).0,x.h as u32,z),256,0;embed,state,tok,d);
    macro_rules! stage {($s:expr)=>{if let Some(ev)=events.as_mut(){ev.mark($s)?;}}}
    stage!("tokens_embed");
    for (idx,l) in layers.iter().enumerate(){
        if idx==pl.layer{
            go!(o,"ple_bf16",gz(h,4),128,0;pl.key,features,k,d,h);
            go!(o,"ple_bf16",gz(d,4),128,0;pl.value,features,v,d,d);
            go!(o,"hc_norm",gz(x.h,1),256,0;k,pl.nk,kn,d,x.eps.to_bits());
            go!(o,"hc_norm",gz(x.h,1),256,0;state,pl.nq,qn,d,x.eps.to_bits());
            go!(o,"ple_gate",gz(x.h,1),256,0;qn,kn,v,gate,d);
            go!(o,"hc_norm",gz(x.h,1),256,0;gate,pl.nc,normed,d,x.eps.to_bits());
            go!(o,"batch_ple_conv",grid(h,256),256,0;state,normed,gate,pl.conv,pl.history.ptr(),h,x.kern,x.dil,pos,m);
            stage!("ple");
        }
        hc(&l.attn)?;
        stage!("hc");
        match &l.mix{
            Mixer::Delta{qz:w,ba,conv,bias,a,norm,out,history,state:memory}=>{
                dense(*w,qz)?;
                dense(*ba,k)?;
                let width=x.vh*x.vd;
                go!(o,"batch_split",gy(x.conv.max(width),256),256,0;qz,k,*a,*bias,qkv,zout,controls,x.conv,width,x.vh);
                if let Some(j)=&self.journal{
                    let (hist,states)=&j.delta[delta_idx];
                    delta_idx+=1;
                    go!(o,"qwen_gdn_conv_silu_l2",grid(x.conv,128),128,0;qkv,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,m,x.eps.to_bits(),hist.ptr());
                    go!(o,"qwen_gdn_state_step",(x.vh as u32,8,1),128,0;v,controls.wrapping_byte_add(m*x.vh*4),controls,memory.ptr(),qn,x.conv,x.kh,x.vh,m,states.ptr());
                }else{
                go!(o,"qwen_gdn_conv_silu_l2",grid(x.conv,128),128,0;qkv,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,m,x.eps.to_bits());
                go!(o,"qwen_gdn_state_step",(x.vh as u32,8,1),128,0;v,controls.wrapping_byte_add(m*x.vh*4),controls,memory.ptr(),qn,x.conv,x.kh,x.vh,m);
                }
                go!(o,"qwen_gdn_norm_gate_pack",gy(x.vh,1),128,0;qn,zout,*norm,packed,x.vh,x.eps.to_bits());
                dense(*out,branch)?;
                stage!("delta");
            }
            Mixer::Attn{index,q,k:wk,v:wv,qn:nq,kn:nk,out,kc,vc}=>{
                if let Some(w)=index {
                    o.index(w,pos,m,up,down,scores,ids)?;
                    stage!("indexer");
                }
                dense(*q,qz)?;
                dense(*wk,k)?;
                dense(*wv,v)?;
                go!(o,"qwen_gqa_qknorm_rope_kv",gy(x.heads+x.kv,1),256,0;qz,k,v,*nq,*nk,position,qn,gate,kc.ptr(),vc.ptr(),x.heads,x.kv,x.rope,x.theta.to_bits(),x.eps.to_bits());
                let heads=x.heads as u32;
                let buf=self.attention.ptr();
                let scale=(x.hd as f32).sqrt().recip().to_bits();
                go!(o,"qwen_gqa_scores",((pos+m).min(128) as u32,heads,z),x.hd/2,0;qn,kc.ptr(),position,buf,x.kv,x.hd,x.limit,scale);
                o.mask(buf,ids,pos,m)?;
                go!(o,"qwen_gqa_probs",(heads,1,z),x.hd,0;buf,position,x.limit);
                stage!("gqa_scores");
                let (kernel,values)=if let Some(tmp)=self.value_pairs.as_ref().filter(|_|m>=16) {
                    let stride=x.kv*x.hd;
                    go!(o,"batch_v_pairs",(grid(stride,256).0,(pos+m).div_ceil(2) as u32,1),256,0;vc.ptr(),tmp.ptr(),stride,pos+m,x.limit);
                    ("batch_v_reduce",tmp.ptr())
                }else{("qwen4_gqa_values",vc.ptr())};
                go!(o,kernel,((x.hd/32) as u32,heads,z),256,0;buf,gate,values,position,packed,x.kv,x.hd,x.limit);
                dense(*out,branch)?;
                stage!("gqa");
            }
        }
        go!(o,"hc_add",(grid(d,256).0,x.h as u32,z),256,0;state,branch,inject,d);
        hc(&l.ffn)?;
        stage!("hc");
        go!(o,"q4_router_rows",gz(x.ne+1,1),256,0;l.router,l.shared_router,mixed,scores,d,x.ne);
        go!(o,"q4_router_select",gz(1,1),32,0;scores,ids,weights,x.ne,x.top);
        go!(o,"batch_group",grid(1,1),x.ne,0;ids,groups,inverse,slots,x.ne);
        gather(d,false)?;
        stage!("moe_route_gather");
        project(l.gate,l.sg,gate,false)?;
        project(l.up,l.su,up,false)?;
        stage!("moe_gate_up");
        go!(o,"q4_product_pack",grid(m*(x.top+1)*x.ff,256),256,0;gate,up,packed);
        gather(x.ff,true)?;
        stage!("moe_pack_gather");
        project(l.down,l.sd,down,true)?;
        go!(o,"q4_merge_add",gz(d,128),128,0;branch,down,weights,state,inject,d,x.top,x.h);
        stage!("moe_down_merge");
    }
    Ok(())
 }

 pub fn restore(&self,layers:&[Layer],pl:&PleLayer,pos:usize,m:usize,keep:usize)->Result<()>{
    let j=self.journal.as_ref().ok_or("missing journal")?;
    if keep==0 || keep>=m || m>j.width{return Err("invalid accepted prefix".into())}
    let hip=self.ops.hip;
    let mut idx=0;
    for l in layers{
        if let Mixer::Delta{history,state,..}=&l.mix{
            let (hist,states)=&j.delta[idx];
            mtp::copy(hip,history.ptr(),hist.offset((keep-1)*history.len()),history.len())?;
            mtp::copy(hip,state.ptr(),states.offset((keep-1)*state.len()),state.len())?;
            idx+=1;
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
 pub fn read_ids(&self,n:usize,vocab:usize)->Result<[u32;4]>{
    let mut raw=[0u8;16];
    self.ops.hip.sync()?;
    self.ops.hip.copy_d2h_sync(&mut raw[..4*n],self.arena.offset(22*self.stride+2048))?;
    let ids=std::array::from_fn(|i|u32::from_le_bytes(raw[4*i..4*i+4].try_into().unwrap()));
    if ids[..n].iter().any(|&v|v as usize>=vocab){return Err("invalid GPU argmax".into())}
    Ok(ids)
 }

 // Populate only K, V and pooled index keys. Reuse pre-mixer target residuals,
 // never evaluate the trunk, attention scores or experts during catch-up.
 pub fn history(&self,a:&mtp::Draft,embed:Ptr,tokens:&[u32],pos:usize,position:Ptr)->Result<()>{
    let o=&self.ops;
    let x=o.x;
    let m=tokens.len();
    if !(1..=64).contains(&m){return Err("invalid draft history width".into())}
    let z=m as u32;
    let [tok,e,en,hn,state,q,k,v,qn,gate,raw]=std::array::from_fn(|i|self.arena.offset((i+5)*self.stride));
    let Ops{low,normed,packed,mixed,gates,..}=*o;
    let proj=|w:Matrix,out:Ptr,n:usize|->Result<()>{
        if w.fmt==12 && n>=8{
            go!(o,"dense_batch_8_12",(grid(w.n,4).0,grid(n,8).0,1),128,0;w.w,w.fmt,packed,out,w.k,w.n,0,0,n);
        }else{
            go!(o,"dense_proj",(grid(w.n,16).0,n as u32,1),128,0;w.w,w.fmt,packed,out,w.k,w.n,0,0);
        }
        Ok(())
    };
    let d=x.d;
    let h=x.hidden;
    let eps=x.eps.to_bits();
    o.hip.copy_h2d_sync(tok,&tokens.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>())?;
    go!(o,"batch_embed",(8,1,z),256,0;embed,e,tok,d);
    go!(o,"hc_norm",(1,1,z),256,0;e,a.enorm,en,d,eps);
    go!(o,"hc_norm",(4,1,z),256,0;a.hc.offset(pos*h*4),a.hnorm,hn,d,eps);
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
