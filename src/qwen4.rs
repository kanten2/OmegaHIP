//! Split qwen4exp weights and GPU kernel diagnostics.
pub(crate) mod iq3;
pub(crate) mod forward;
use crate::gguf::{Model, Shards};
use serde_json::{Value, json};
use std::{error::Error, path::PathBuf};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const TABLE: &str = "per_layer_token_embd.weight";

struct Ple {
    eos: u64,
    per: usize,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
}

impl Ple {
    fn load(m: &Model, rows: usize) -> Result<Self> {
        let number = |suffix| m.meta_u64(suffix).ok_or("missing PLE integer");
        let array = |suffix: &str| -> Result<Vec<u64>> {
            m.meta.get(&format!("{}.ple.{suffix}",m.architecture()))
                .and_then(Value::as_array).ok_or("missing PLE array")?.iter()
                .map(|v|v.as_u64().ok_or_else(||"invalid PLE value".into())).collect()
        };
        let p=Self {
            eos:number("ple.eos_token_id")?,
            per:usize::try_from(number("ple.heads_per_ngram")?)?,
            multipliers:array("layer_multipliers")?,
            offsets:array("head_offsets")?,
            sizes:array("head_vocab_sizes")?,
        };
        let n=usize::try_from(number("ple.ngram_size")?)?;
        if n<2 || p.per==0 || n!=p.multipliers.len() || p.eos>=m.vocab_size() as u64
            || (n-1).checked_mul(p.per)!=Some(p.sizes.len()) || p.offsets.len()!=p.sizes.len()
            || p.offsets.iter().zip(&p.sizes).any(|(&o,&s)| s==0 || o.checked_add(s).is_none_or(|e|e>rows as u64)) {
            return Err("invalid PLE dimensions or row ranges".into());
        }
        Ok(p)
    }

    // Pass only committed predecessors, oldest first. No implicit state to roll back.
    fn indices(&self, prev: &[u32], token: u32, out: &mut Vec<usize>) {
        out.clear();
        let mut mixed=u64::from(token).wrapping_mul(self.multipliers[0]);
        let mut history=prev.iter().rev();
        let mut cut=false;
        for (i,&mul) in self.multipliers[1..].iter().enumerate() {
            let id=history.next().map_or(self.eos,|&x|u64::from(x));
            cut |= id==self.eos;
            mixed ^= (if cut {self.eos} else {id}).wrapping_mul(mul);
            for h in i*self.per..(i+1)*self.per {
                out.push((mixed%self.sizes[h]+self.offsets[h]) as usize);
            }
        }
    }

    fn append(&self, table: &Model, prev:&[u32], id:u32, rows:&mut Vec<usize>, packed:&mut Vec<u8>) -> Result<()> {
        self.indices(prev,id,rows);

        for &row in rows.iter() {
            packed.extend_from_slice(table.rows(TABLE,row,1)?);
        }
        Ok(())
    }
}

pub fn inspect() -> Result<()> {
    let mut args=std::env::args_os().skip(2).peekable();
    let gpu = if args.peek().map(|v|v.as_os_str())==Some(std::ffi::OsStr::new("--hip")) {
        args.next();
        Some((PathBuf::from(args.next().ok_or("missing runtime")?),
              PathBuf::from(args.next().ok_or("missing output file")?)))
    } else {None};
    let ids: Vec<u32>=serde_json::from_str(&args.next().ok_or("inspect-qwen4 '[token,...]' shard1 shard2 ...")?
        .into_string().map_err(|_|"invalid token list")?)?;
    let files=Shards::open(&args.map(PathBuf::from).collect::<Vec<_>>())?;
    let m=&files.files[0];
    if m.architecture()!="qwen4exp" || ids.is_empty() || ids.iter().any(|&id|id as usize>=m.vocab_size()) {
        return Err("expected qwen4exp and valid token IDs".into());
    }
    let table=files.owner(TABLE)?;
    let t=table.info(TABLE)?;
    if t.dims.len()!=2 {return Err("expected matrix PLE".into());}
    let ple=Ple::load(m,t.dims[1])?;
    if let Some((runtime,output))=gpu {
        return check_gpu(&runtime,&output,&files,&ple,&ids);
    }
    let mut rows=Vec::new();
    let mut packed=Vec::new();
    let mut fixture=Vec::new();
    for (i,&id) in ids.iter().enumerate() {
        packed.clear();
        ple.append(table,&ids[..i],id,&mut rows,&mut packed)?;
        fixture.push(json!({"token":id,"rows":rows,"packed":packed}));
    }
    println!("{}",json!({"files":files.files.iter().map(|f|json!({"count":f.tensors.len(),"bytes":f.total_tensor_bytes()})).collect::<Vec<_>>(),
        "row_bytes":t.row_bytes,"format":t.format,"fixture":fixture}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eos_cuts_only_predecessors_and_products_wrap() {
        let p=Ple{eos:9,per:1,multipliers:vec![u64::MAX,2,3],offsets:vec![0,10],sizes:vec![10,11]};
        let calc=|a:&[u32],id| {let mut r=vec![];p.indices(a,id,&mut r);r};
        assert_eq!(calc(&[4,9],2),calc(&[],2));
        assert_eq!(calc(&[4,9,1],2),calc(&[1],2));
        assert_ne!(calc(&[4],9),calc(&[],9));
        assert_eq!(calc(&[4,1],2),vec![((u64::MAX-1)^2)%10,10+(((u64::MAX-1)^2^12)%11)].into_iter().map(|v|v as usize).collect::<Vec<_>>());
    }
}

use crate::qwen35::hip_ctx::{DeviceBuffer, LoadedModule, QwenHip};
use std::ffi::c_void;
use std::path::Path;

struct PleGpu<'a> {
    hip: &'a QwenHip,
    _module: LoadedModule,
    unpack: *mut c_void,
    wait_ready: *mut c_void,
    unpack_coherent: *mut c_void,
    input: DeviceBuffer,
    output: DeviceBuffer,
    row_bytes: usize,
}

impl<'a> PleGpu<'a> {
    fn new(hip: &'a QwenHip, tensor: &crate::gguf::Tensor, capacity: usize) -> Result<Self> {
        if tensor.format != 20 || tensor.dims.len()!=2 || tensor.dims[0]%32!=0 || capacity==0 {
            return Err("expected nonempty IQ4_NL PLE batch".into());
        }
        let input = capacity.checked_mul(tensor.row_bytes).ok_or("PLE input overflow")?;
        let output = capacity.checked_mul(tensor.dims[0]).ok_or("PLE output overflow")?;
        if output > u32::MAX as usize - 255 {return Err("PLE grid overflow".into());}
        let module = LoadedModule::from_image(&hip.api,crate::hip_core::hip_images!("qwen4-ple"))?;
        Ok(Self {
            hip,
            unpack: module.func(c"ple_unpack_iq4_nl")?,
            wait_ready: module.func(c"ple_wait_ready")?,
            unpack_coherent: module.func(c"ple_unpack_iq4_nl_coherent")?,
            _module: module,
            input:hip.alloc(input)?, output:hip.alloc(output*4)?, row_bytes:tensor.row_bytes,
        })
    }

    // One upload per batch. Leave the result on the device for the projection kernels.
    fn upload(&self, packed: &[u8]) -> Result<*mut c_void> {
        if packed.is_empty() || packed.len()>self.input.len() || packed.len()%self.row_bytes!=0 {
            return Err("invalid PLE upload size".into());
        }
        let mut src = self.input.ptr();
        let mut dst = self.output.ptr();
        let mut blocks = u32::try_from(packed.len()/18)?;
        self.hip.copy_h2d_sync(src,packed)?;
        let mut args = [std::ptr::addr_of_mut!(src).cast(), std::ptr::addr_of_mut!(dst).cast(),
                        std::ptr::addr_of_mut!(blocks).cast()];
        unsafe {
            self.hip.launch(self.unpack,(blocks.div_ceil(8),1,1),(256,1,1),0,self.hip.stream,&mut args)?;
        }
        Ok(dst)
    }
}

fn check_gpu(runtime: &Path, output: &Path, files: &Shards, ple: &Ple, ids: &[u32]) -> Result<()> {
    let table = files.owner(TABLE)?;
    let t = table.info(TABLE)?;
    if files.files.iter().any(|file| file.tensors.contains_key("per_layer_token_embd.scale")) {
        return Err("scaled PLE tables require an additional scale".into());
    }
    let hip=QwenHip::new(runtime,true)?;
    let capacity=ids.len().min(64);
    let heads=ple.sizes.len();
    let gpu=PleGpu::new(&hip,t,capacity.checked_mul(heads).ok_or("row count overflow")?)?;
    let mut packed=Vec::with_capacity(gpu.input.len());
    let mut rows=Vec::with_capacity(heads);
    let mut decoded=vec![0u8;gpu.output.len()];
    let mut dump=std::io::BufWriter::new(std::fs::File::create(output)?);
    use std::io::Write;
    let mut chunks=Vec::new();
    for start in (0..ids.len()).step_by(capacity) {
        let end=ids.len().min(start+capacity);
        packed.clear();
        for i in start..end {
            ple.append(table,&ids[..i],ids[i],&mut rows,&mut packed)?;
        }
        let dst=gpu.upload(&packed)?;
        let bytes=(end-start)*heads*t.dims[0]*4;
        // Diagnostic readback only. Synchronize before reusing the buffers.
        hip.copy_d2h_async(decoded.as_mut_ptr().cast(),dst,bytes)?;
        hip.sync()?;
        dump.write_all(&decoded[..bytes])?;
        chunks.push(json!({"width":end-start,"h2d_count":1,"h2d_bytes":packed.len(),
            "diagnostic_d2h_bytes":bytes}));
    }
    dump.flush()?;
    println!("{}",json!({"head_dim":t.dims[0],"heads":heads,"chunks":chunks}));
    Ok(())
}
