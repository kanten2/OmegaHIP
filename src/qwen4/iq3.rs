//! Width-one routed expert projection and real-weight verification.
use super::{DeviceBuffer, LoadedModule, QwenHip, Result, Shards, TABLE};
use crate::gguf::{Model, Tensor};
use serde_json::json;
use std::{ffi::c_void, io::Write, path::{Path, PathBuf}};

struct Region {
    offset: u64,
    data: DeviceBuffer,
}

// Offsets in the file are not offsets in a single allocation: the MTP
// weights can be between the final transformer layer and the vocab matrices.
pub(crate) fn segments(m: &Model, active: usize) -> Result<Vec<(u64,usize)>> {
    let mut spans: Vec<(u64,usize)> = Vec::new();
    let mut entries: Vec<_> = m.tensors.iter().collect();
    entries.sort_by_key(|(_,t)| t.offset);
    for (name,t) in entries {
        if name == TABLE || crate::gguf::is_mtp_block_tensor(name,active) { continue; }
        let size = t.byte_len()?;
        if let Some((start,len)) = spans.last_mut() {
            if *start + *len as u64 == t.offset {
                *len = len.checked_add(size).ok_or("segment overflow")?;
                continue;
            }
        }
        spans.push((t.offset,size));
    }
    Ok(spans)
}

struct Iq3<'a> {
    hip: &'a QwenHip,
    _module: LoadedModule,
    gemv: *mut c_void,
    unpack: *mut c_void,
}

impl<'a> Iq3<'a> {
    fn load(hip: &'a QwenHip, caps: &crate::hip_core::DeviceInfo) -> Result<Self> {
        if caps.wave_size != 32 || !caps.has_dp4a {
            return Err("IQ3_XXS diagnostic requires Wave32 and dp4a".into());
        }
        let module=LoadedModule::from_image(&hip.api, crate::hip_core::hip_images!("qwen4-iq3"))?;
        Ok(Self { hip, gemv:module.func(c"iq3_mmvq")?, unpack:module.func(c"iq3_unpack")?, _module:module })
    }

    // Slots are indexed by [token, expert rank]. Replace this dispatch for
    // multi-token weight sharing without changing the routed batch layout.
    fn project(&self, t: &Tensor, region: &Region, input: &DeviceBuffer,
               ids: &DeviceBuffer, output: &DeviceBuffer, tokens: u32, slots: u32,
               diagnostic: Option<&DeviceBuffer>) -> Result<()> {
        let &[k,n,e] = t.dims.as_slice() else { return Err("expected routed matrix".into()) };
        if t.format!=18 || k%256!=0 || tokens==0 || slots==0 || slots as usize>e
            || k*n>i32::MAX as usize || e>i32::MAX as usize || tokens>65535 || slots>65535
            || ids.len()/4 < tokens as usize*slots as usize
            || input.len()/40 < tokens as usize*(k/32)
            || output.len()/4 < tokens as usize*slots as usize*n {
            return Err("unsupported IQ3_XXS dimensions or buffers".into());
        }
        let offset = usize::try_from(t.offset.checked_sub(region.offset).ok_or("bad segment")?)?;
        if offset.checked_add(t.byte_len()?).is_none_or(|end| end>region.data.len()) {
            return Err("IQ3 tensor exceeds segment".into());
        }
        let mut w = region.data.offset(offset);
        let mut x = input.ptr();
        let mut y = output.ptr();
        let mut selected = ids.ptr();
        let (mut cols,mut rows,mut experts)=(k as i32,n as i32,e as i32);
        macro_rules! args {
            ($($v:ident),*) => { &mut [$(std::ptr::addr_of_mut!($v).cast::<c_void>()),*] };
        }
        unsafe {
            self.hip.launch(self.gemv,(n.div_ceil(4) as u32,slots,tokens),(128,1,1),0,self.hip.stream,
                args!(w,x,y,cols,rows,selected,experts))?;
            if let Some(dst)=diagnostic {
                if tokens!=1 || dst.len()/4 < slots as usize*n*k {return Err("bad diagnostic shape".into());}
                let mut expanded=dst.ptr();
                self.hip.launch(self.unpack,((n*k).div_ceil(256) as u32,slots,1),(256,1,1),0,self.hip.stream,
                    args!(w,expanded,cols,rows,selected,experts))?;
            }
        }
        Ok(())
    }
}

pub(crate) fn inspect() -> Result<()> {
    let mut args=std::env::args_os().skip(2).map(PathBuf::from);
    let runtime=args.next().ok_or("expected runtime directory")?;
    let dump=args.next().ok_or("expected diagnostic file")?;
    let files=Shards::open(&args.collect::<Vec<_>>())?;
    let m=&files.files[0];
    if m.architecture()!="qwen4exp" { return Err("expected qwen4exp".into()); }
    let layers=m.meta_u64("block_count").ok_or("missing block_count")?;
    let mtp=m.meta_u64("nextn_predict_layers").unwrap_or(0);
    let active=usize::try_from(layers.checked_sub(mtp).ok_or("bad layer count")?)?;
    let spans=segments(m,active)?;
    let total:usize=spans.iter().map(|s|s.1).sum();
    let hip=QwenHip::new(Path::new(&runtime),true)?;
    let (caps,_lib)=crate::hip_core::probe_device(&runtime)?;
    let iq=Iq3::load(&hip,&caps)?;
    if total + (128<<20) > caps.vram_free_bytes || total>22usize<<30 {
        return Err("insufficient VRAM for trunk check".into());
    }
    let mut regions=Vec::new();
    for &(offset,len) in &spans {
        regions.push(Region{offset,data:hip.upload_file_region(m.path(),offset,len)?});
    }
    let mut log=Vec::new();
    let mut file=std::io::BufWriter::new(std::fs::File::create(dump)?);
    for (name,t) in &m.tensors {
        if t.format!=18 || crate::gguf::is_mtp_block_tensor(name,active) {continue;}
        let &[k,n,e]=t.dims.as_slice() else {return Err("expected expert weights".into())};
        let region=regions.iter().find(|r|t.offset>=r.offset && t.offset-r.offset<r.data.len() as u64)
            .ok_or("unmapped expert")?;
        let mut bytes=Vec::new();
        for g in 0..k/32 {
            let d=((g%7)+1) as f32/512.;
            let qs:Vec<_>=(0..32).map(|j| (((g*29+j*71+11)%255) as i32-127) as i8).collect();
            bytes.extend(d.to_le_bytes());
            bytes.extend(qs.iter().map(|&v|i32::from(v)).sum::<i32>().to_le_bytes());
            bytes.extend(qs.iter().map(|&v|v as u8));
        }
        let chosen=[e-1,0];
        let ids=hip.alloc(8)?;
        hip.copy_h2d_sync(ids.ptr(),&chosen.iter().flat_map(|&v|(v as i32).to_le_bytes()).collect::<Vec<_>>())?;
        let x=hip.alloc(bytes.len())?;
        hip.copy_h2d_sync(x.ptr(),&bytes)?;
        let y=hip.alloc(n*2*4)?;
        let decoded=hip.alloc(n*k*2*4)?;
        iq.project(t,region,&x,&ids,&y,1,2,Some(&decoded))?;
        hip.sync()?;
        for buf in [&y,&decoded] {
            let mut values=vec![0u8;buf.len()];
            hip.copy_d2h_sync(&mut values,buf.ptr())?;
            file.write_all(&values)?;
        }
        log.push(json!({"name":name,"experts":chosen}));
    }
    file.flush()?;
    if log.is_empty(){return Err("no IQ3_XXS tensors".into());}
    println!("{}",json!({"device":caps,"active":active,"mtp":mtp,"segments":spans,
        "resident_bytes":total,"matrices":log}));
    Ok(())
}
