use super::*;
use crate::qwen35::hip_ctx::{CapturedGraph, PinnedBox};

pub(super) const SYMBOLS: &[&str] = &[
    "graph_ple_conv", "graph_qsa_store", "graph_qsa_norm", "graph_qsa_score",
    "graph_qsa_select", "graph_qsa_mask", "hc_add_norm_pack", "q4_route_shared",
];

// Two positions, two token IDs, then up to two packed IQ4_NL PLE vectors.
// A completed greedy readback fences the staging slot before its next use.
const SIZE: usize = 16 + 2 * 1152;
pub(super) struct Graphs<'a> {
    hip: &'a QwenHip,
    cached: BTreeMap<u8,CapturedGraph>,
    slot: Option<(PinnedBox<[u8;SIZE]>,DeviceBuffer)>,
    pub builds: Vec<(u8,f64)>,
    pub launches: [usize;2],
}
fn regime(pos:usize,m:usize,parallel:bool)->u8 {
    match m {
        1 if parallel && pos>=SPLIT_AFTER => if pos+1>=FIRST_SPARSE {2} else {1},
        1=>0,
        2 if pos+2>=FIRST_SPARSE=>4,
        2=>3,
        _=>unreachable!()
    }
}
impl<'a> Graphs<'a> {
    pub fn new(hip:&'a QwenHip)->Self {
        Self{hip,cached:BTreeMap::new(),slot:None,builds:Vec::new(),launches:[0;2]}
    }
    pub fn run(&mut self,enabled:bool,parallel:bool,pos:usize,ids:&[u32],bytes:&[u8],
        gpu:&PleGpu,record:impl FnOnce(Option<Ptr>,Ptr)->Result<()>)->Result<()> {
        if !enabled {return record(None,gpu.upload(bytes)?)}
        let m=ids.len();
        if !(1..=2).contains(&m) || bytes.len()!=m*1152 || gpu.output.len()<m*2048*4 {
            return Err("invalid Qwen4 graph stage".into())
        }
        let key=regime(pos,m,parallel);
        let hip=self.hip;
        if self.slot.is_none(){
            self.slot=Some((PinnedBox::new(&hip.api,[0;SIZE])?,hip.alloc(SIZE)?));
        }
        let (host,dev)=self.slot.as_mut().unwrap();
        let mut stage=[0u8;SIZE];
        for (i,id) in ids.iter().enumerate(){
            stage[4*i..4*i+4].copy_from_slice(&((pos+i)as u32).to_le_bytes());
            stage[8+4*i..12+4*i].copy_from_slice(&id.to_le_bytes());
        }
        stage[16..16+bytes.len()].copy_from_slice(bytes);
        host.set(stage);
        hip.copy_h2d_async(dev.ptr(),host.ptr(),16+bytes.len())?;
        if let std::collections::btree_map::Entry::Vacant(entry)=self.cached.entry(key){
            let start=Instant::now();
            let exec=CapturedGraph::capture(&hip.api,hip.stream,|stream|{
                let mut src=dev.offset(16);
                let mut dst=gpu.output.ptr();
                let mut n=(bytes.len()/18) as u32;
                let mut args=[std::ptr::addr_of_mut!(src).cast(),std::ptr::addr_of_mut!(dst).cast(),
                    std::ptr::addr_of_mut!(n).cast()];
                unsafe{ hip.launch(gpu.unpack,(n.div_ceil(8),1,1),(256,1,1),0,stream,&mut args)?; }
                record(Some(dev.ptr()),dst)
            })?;
            let ms=start.elapsed().as_secs_f64()*1000.;
            eprintln!("Q4 graph regime={key} capture_ms={ms:.3}");
            self.builds.push((key,ms));
            entry.insert(exec);
        }
        self.launches[m-1]+=1;
        self.cached[&key].launch(hip.stream)
    }
}
impl Drop for Graphs<'_>{
    fn drop(&mut self){
        if self.slot.is_some(){let _=self.hip.sync();}
    }
}
#[test]
fn graph_boundaries(){
    assert_eq!(regime(63,1,true),0);
    assert_eq!(regime(64,1,true),1);
    for end in 2047..=2053 {
        assert_eq!(regime(end-1,1,true),if end>=2052{2}else{1});
        assert_eq!(regime(end-2,2,true),if end>=2052{4}else{3});
    }
    assert_eq!(regime(4094,2,true),4);
}
