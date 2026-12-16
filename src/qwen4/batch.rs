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
}
impl<'a> Batch<'a>{
 pub fn new(hip:&'a QwenHip,x:&'a Dims,width:usize,stride:usize)->Result<Self>{
    let module=LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("qwen4-batch"))?;
    let mut funcs=BTreeMap::new();
    for name in "dense_batch_8_8 dense_batch_8_14 batch_embed batch_ple_conv batch_split batch_group batch_gather batch_pair batch_shared batch_scatter hc_norm hc_norm_pack hc_down_act hc_up_wave hc_mix_pack hc_add ple_bf16 ple_gate qwen_pack_q8 dense_proj qwen_gdn_conv_silu_l2 qwen_gdn_state_step qwen_gdn_norm_gate_pack qwen_gqa_qknorm_rope_kv qsa_store qsa_norm qsa_score qsa_select qsa_mask qwen_gqa_scores qwen_gqa_probs qwen4_gqa_values q4_router_rows q4_router_select q4_product_pack q4_merge_add".split_whitespace(){
        funcs.insert(name,module.func(&CString::new(name)?)?);
    }
    let stride=stride*width;
    let arena=hip.alloc(23*stride)?;
    let [packed,normed,low,gates,mixed]=std::array::from_fn(|i|arena.offset(i*stride));
    let ops=Ops{hip,x,hc_fused:true,funcs,_module:module,packed,normed,low,gates,mixed};
    let slots=x.top*width;
    Ok(Self{tiles:std::env::var("QWEN4_PREFILL_TILES").as_deref()!=Ok("0"),ops,width,arena,stride,groups:hip.alloc((4*slots+1)*4)?,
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
        go!(o,"batch_pair",(grid(w.n,4).0,1,slots as u32),128,0;w.w,w.fmt,gathered,paired,w.k,w.n,groups,w.stride);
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
    o.hip.copy_h2d_sync(tok,&tokens.iter().flat_map(|t|t.to_le_bytes()).collect::<Vec<_>>())?;
    go!(o,"batch_embed",(grid(d,256).0,x.h as u32,z),256,0;embed,state,tok,d);
    macro_rules! stage {($s:expr)=>{if let Some(ev)=events.as_mut(){ev.mark($s)?;}}}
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
                go!(o,"qwen_gdn_conv_silu_l2",grid(x.conv,128),128,0;qkv,*conv,history.ptr(),v,x.conv,2*x.kh*x.vd,m,x.eps.to_bits());
                go!(o,"qwen_gdn_state_step",(x.vh as u32,8,1),128,0;v,controls.wrapping_byte_add(m*x.vh*4),controls,memory.ptr(),qn,x.conv,x.kh,x.vh,m);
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
                go!(o,"qwen4_gqa_values",((x.hd/32) as u32,heads,z),256,0;buf,gate,vc.ptr(),position,packed,x.kv,x.hd,x.limit);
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
        project(l.gate,l.sg,gate,false)?;
        project(l.up,l.su,up,false)?;
        go!(o,"q4_product_pack",grid(m*(x.top+1)*x.ff,256),256,0;gate,up,packed);
        gather(x.ff,true)?;
        project(l.down,l.sd,down,true)?;
        go!(o,"q4_merge_add",gz(d,128),128,0;branch,down,weights,state,inject,d,x.top,x.h);
        stage!("moe");
    }
    Ok(())
 }
}
