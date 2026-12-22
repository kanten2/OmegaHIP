use super::{Model, Result};
use crate::hip::FeaturePoint;
use std::path::Path;

pub(crate) struct DraftModel {
    pub weights: Model,
    pub layers: usize,
    pub width: usize,
    pub block: usize,
    pub window: usize,
    pub mask: usize,
    pub taps: Vec<FeaturePoint>,
}

impl DraftModel {
    pub fn open(path: &Path, target: &Model, visits: usize) -> Result<Self> {
        let weights = Model::open_architecture(path, "dflash")?;
        let integer = |key:&str| -> Result<usize> {
            let n=weights.meta.get(key).and_then(|v|v.as_u64()).ok_or_else(||format!("missing {key}"))?;
            if n==0 || n>i32::MAX as u64 {return Err(format!("invalid {key}").into());}
            Ok(n as usize)
        };
        let width=integer("dflash.embedding_length")?;
        let layers=integer("dflash.block_count")?;
        let block=integer("dflash.block_size")?;
        let window=integer("dflash.attention.sliding_window")?;
        let group=integer("dflash.conv_group_size")?;
        let kernel=integer("dflash.conv_kernel_size")?;
        let rank=integer("dflash.selector_rank")?;
        let top=integer("dflash.selector_top_k")?;
        let mask=integer("tokenizer.ggml.mask_token_id")?;
        let head=integer("dflash.attention.key_length")?;
        let heads=integer("dflash.attention.head_count")?;
        let kv=integer("dflash.attention.head_count_kv")?;
        let ff=integer("dflash.feed_forward_length")?;
        let vocab=weights.vocab_len;
        if vocab==0 {return Err("missing draft vocabulary".into());}
        if block<2 || block>16 || mask>=vocab || group>width || width%group!=0 || heads%kv!=0 ||
            top>vocab || head!=integer("dflash.attention.value_length")? ||
            target.vocab_len!=weights.vocab_len || target.vocab_hash!=weights.vocab_hash {
            return Err("incompatible draft layout or tokenizer".into());
        }
        let mut taps=Vec::new();
        for v in weights.meta.get("dflash.target_layers").and_then(|v|v.as_array()).ok_or("missing target visits")? {
            let i=usize::try_from(v.as_u64().ok_or("invalid target visit")?)?;
            if i>visits {return Err("target visit outside schedule".into());}
            let point=if i==visits {FeaturePoint::OutputNorm} else {FeaturePoint::VisitInput(i)};
            if taps.contains(&point){return Err("duplicate target feature point".into());}
            taps.push(point);
        }
        let dense=target.architecture()=="qwen35";
        let muse=target.architecture()=="muse-glimmer";
        let expect=|name:&str,format:u32,dims:&[usize]|->Result<()> {
            let t=weights.info(name)?;
            let format_ok=if dense && format==8 {
                matches!(t.format,12|14)
            } else if muse && format==8 {
                matches!(t.format,12|30)
            } else {
                t.format==format
            };
            if !format_ok || t.dims!=dims {return Err(format!("unexpected {name} shape/type").into());}
            Ok(())
        };
        for n in ["output.weight","token_embd.weight"] {
            let t=target.info(n)?;
            let expected=if muse {12} else if !dense {8} else if n=="token_embd.weight" {12} else {14};
            if t.format!=expected || t.dims.len()!=2 || t.dims[0]!=width || t.dims[1]<vocab || weights.tensors.contains_key(n) {
                return Err(format!("incompatible shared {n}").into());
            }
        }
        expect("fc.weight",8,&[width*taps.len(),width])?;
        if (!dense && !muse) || weights.tensors.contains_key("token_embd_norm.weight") {expect("token_embd_norm.weight",0,&[width])?;}
        for n in ["enc.output_norm.weight","output_norm.weight"] {expect(n,0,&[width])?;}
        expect("selector_hidden.weight",8,&[width,rank])?;
        for n in ["selector_predecessor.weight","selector_successor.weight"] {expect(n,8,&[rank,vocab])?;}
        for i in 0..layers {
            let check=|n:&str,f,d:&[usize]|expect(&format!("blk.{i}.{n}"),f,d);
            for prefix in ["attn","ffn"] {
                check(&format!("{prefix}_norm.weight"),0,&[width])?;
                check(&format!("{prefix}_conv_base"),0,&[width,kernel,2])?;
                check(&format!("{prefix}_conv_proj.weight"),8,&[width,(width/group)*kernel*2])?;
            }
            for n in ["attn_q_norm.weight","attn_k_norm.weight"] {check(n,0,&[head])?;}
            check("attn_q.weight",8,&[width,head*heads])?;
            for n in ["attn_k.weight","attn_v.weight"] {check(n,8,&[width,head*kv])?;}
            check("attn_output.weight",8,&[head*heads,width])?;
            for n in ["ffn_gate.weight","ffn_up.weight"] {check(n,8,&[width,ff])?;}
            check("ffn_down.weight",8,&[ff,width])?;
        }
        Ok(Self{weights,layers,width,block,window,mask,taps})
    }
}

pub fn inspect()->Result<()> {
    let mut args=std::env::args_os().skip(2);
    let first=args.next().ok_or("expected target GGUF")?;
    if first=="--hip" {
        let args=args.collect::<Vec<_>>();
        if args.len()!=6{return Err("expected runtime target draft features.f32 anchor output-dir".into());}
        let engine=super::Engine::load(Path::new(&args[0]),Path::new(&args[1]),true)?;
        let model=DraftModel::open(Path::new(&args[2]),&engine.m,48)?;
        let rt=engine.math.gpu.as_ref().ok_or("missing HIP")?;
        let features=crate::hip::TargetFeedback::from_fixture(rt,&model.taps,model.width,&std::fs::read(&args[3])?)?;
        let mut draft=crate::hip::dflash::Draft::new(rt,model,&engine.m)?;
        let dir=Path::new(&args[5]);
        std::fs::create_dir_all(dir)?;
        let anchor=args[4].to_str().ok_or("invalid anchor")?.parse()?;
        let (_,_,inject_ms)=rt.time_commit(||draft.inject(&features))?;
        draft.rewind(0)?;
        draft.inject_checked(&features,Some((rt,dir)))?;
        let ids=draft.propose_checked(rt,anchor,Some(dir),None)?;
        std::fs::write(dir.join("ids.json"),serde_json::to_vec(&ids)?)?;
        let start=std::time::Instant::now();
        let mut gpu_ms=0.;
        let repeated=draft.propose_checked(rt,anchor,None,Some(&mut gpu_ms))?;
        if ids!=repeated{return Err("unstable draft at unchanged position".into());}
        println!("greedy={ids:?} proposal_wall_ms={} proposal_event_ms={gpu_ms} inject_event_ms={inject_ms}",start.elapsed().as_secs_f64()*1000.);
        return Ok(());
    }
    let target=Model::open_any(Path::new(&first))?;
    let visits=match target.architecture() {
        "inkling2_loop"=>48,
        "qwen35"=>target.meta_u64("block_count").and_then(|n|n.checked_sub(target.meta_u64("nextn_predict_layers").unwrap_or(0))).ok_or("invalid active layer count")? as usize,
        "muse-glimmer"=>target.meta_u64("block_count").ok_or("missing block_count")? as usize,
        _=>return Err("unsupported draft target".into()),
    };
    let path=args.next().or_else(||std::env::var_os("INKLING_SPEC_DRAFT_GGUF")).ok_or("expected draft GGUF")?;
    let d=DraftModel::open(Path::new(&path),&target,visits)?;
    println!("layers={} width={} block={} window={} mask={} tensors={} taps={:?}",d.layers,d.width,d.block,d.window,d.mask,d.weights.tensors.len(),d.taps);
    Ok(())
}
