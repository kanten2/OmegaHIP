//! One snapshot per model lifetime. A background vocabulary read overlaps engine load.
use serde_json::{Value,json};
use std::{time::{Duration,Instant},sync::{Mutex,atomic::{AtomicBool,Ordering}}};

static START: Mutex<Option<Instant>> = Mutex::new(None);
static DATA: Mutex<Option<Value>> = Mutex::new(None);
static READY: Mutex<Option<Value>> = Mutex::new(None);

static BEFORE: Mutex<Option<[u64;3]>> = Mutex::new(None);
fn process_io()->[u64;3]{
    use crate::forward_mem::Counters as Memory;
    use std::ffi::c_void;
    #[link(name="kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess()->*mut c_void;
        fn GetProcessIoCounters(h:*mut c_void,io:*mut [u64;6])->i32;
        fn K32GetProcessMemoryInfo(h:*mut c_void,m:*mut Memory,len:u32)->i32;
    }
    let mut io=[0;6];
    let mut m=Memory::default();
    m.size=std::mem::size_of::<Memory>() as u32;
    unsafe{
        let h=GetCurrentProcess();
        if GetProcessIoCounters(h,&mut io)==0 || K32GetProcessMemoryInfo(h,&mut m,m.size)==0{return [0;3]}
    }
    [io[0],io[3],m.faults as u64]
}
pub fn track_volume(model:&std::path::Path){
    if let Ok(file)=crate::forward_mem::volume(model){
        if let Ok(before)=crate::forward_mem::sample(&file){
            *DISK.lock().unwrap()=Some((file,before["read_bytes"].as_u64().unwrap_or_default()));
        }
    }
}
static DISK:Mutex<Option<(std::fs::File,u64)>>=Mutex::new(None);
static DONE:AtomicBool=AtomicBool::new(false);
pub fn begin() {
    *START.lock().unwrap()=Some(Instant::now());
    *BEFORE.lock().unwrap()=Some(process_io());
    *DATA.lock().unwrap()=None;
    *READY.lock().unwrap()=None;
    DONE.store(false,Ordering::Release);
}
thread_local! {static DRAFT:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};}
pub fn draft<T>(f:impl FnOnce()->T)->T{
    let prev=DRAFT.replace(true);
    let result=f();
    DRAFT.set(prev);
    result
}
pub fn transfer(read:Duration,upload:Duration,bytes:usize){
    let draft=DRAFT.get();
    add(if draft{"draft_read_ms"}else{"file_read_ms"},read);
    add(if draft{"draft_upload_ms"}else{"gpu_upload_ms"},upload);
    let mut data=DATA.lock().unwrap();
    let field=&mut data.get_or_insert_with(||json!({}))[if draft{"draft_bytes"}else{"weight_bytes"}];
    *field=json!(field.as_u64().unwrap_or(0)+bytes as u64);
}
pub fn hit(){
    let mut data=DATA.lock().unwrap();
    let n=&mut data.get_or_insert_with(||json!({}))["index_hits"];
    *n=json!(n.as_u64().unwrap_or(0)+1);
}
pub fn set(key:&str,value:impl Into<Value>){
    if DONE.load(Ordering::Acquire){return}
    DATA.lock().unwrap().get_or_insert_with(||json!({}))[key]=value.into();
}
pub fn add(key:&str,d:Duration){
    if DONE.load(Ordering::Acquire){return}
    let mut data=DATA.lock().unwrap();
    if key=="vram_alloc_ms" && DRAFT.get(){
        let draft=&mut data.get_or_insert_with(||json!({}))["draft_alloc_ms"];
        *draft=json!(draft.as_f64().unwrap_or(0.)+d.as_secs_f64()*1000.);
    }
    let field=&mut data.get_or_insert_with(||json!({}))[key];
    *field=json!(field.as_f64().unwrap_or(0.)+d.as_secs_f64()*1000.);
}
pub fn timed<T>(key:&str,f:impl FnOnce()->T)->T {
    let t=Instant::now();
    let r=f();
    add(key,t.elapsed());
    r
}
fn complete(mut d:Value,total:Duration)->Value{
    for key in ["hip_init_ms","gguf_open_ms","weight_transfer_ms","draft_load_ms","vocab_ms","module_ms","vram_alloc_ms","file_read_ms","gpu_upload_ms","draft_read_ms","draft_upload_ms","draft_alloc_ms","mtp_load_ms","index_hits"]{
        if d[key].is_null(){d[key]=json!(0.0)}
    }
    // Inkling's preload builds code objects before allocating the resident bank.
    let modules=d["module_ms"].as_f64().unwrap();
    d["hip_init_ms"]=json!(d["hip_init_ms"].as_f64().unwrap()+modules);
    d["weight_transfer_ms"]=json!((d["weight_transfer_ms"].as_f64().unwrap()-modules).max(0.));
    d["weight_wall_ms"]=d["weight_transfer_ms"].clone();
    d["gguf_open_ms"]=json!(d["gguf_open_ms"].as_f64().unwrap()+d["vocab_ms"].as_f64().unwrap());
    d["startup_total_ms"]=json!(total.as_secs_f64()*1000.);
    for (k,v) in d.as_object_mut().unwrap(){
        if k.ends_with("_ms") { *v=json!((v.as_f64().unwrap()*1000.).round()/1000.); }
    }
    d
}
pub fn finish(){
    let total=START.lock().unwrap().get_or_insert_with(Instant::now).elapsed();
    if let Some(b)=BEFORE.lock().unwrap().take(){
        let a=process_io();
        for (i,k) in ["read_ops","read_bytes","page_faults"].iter().enumerate(){set(k,a[i].saturating_sub(b[i]));}
    }
    if let Some((file,before))=DISK.lock().unwrap().take(){
        if let Ok(end)=crate::forward_mem::sample(&file){
            set("volume_read_bytes",end["read_bytes"].as_u64().unwrap_or_default().saturating_sub(before));
        }
    }
    set("fast_load",crate::weight_io::fast());
    let snapshot=complete(DATA.lock().unwrap().take().unwrap_or_else(||json!({})),total);
    eprintln!("{}",json!({"event":"startup","startup":snapshot}));
    *READY.lock().unwrap()=Some(snapshot);
    DONE.store(true,Ordering::Release);
}
pub fn snapshot()->Value{ READY.lock().unwrap().clone().unwrap_or(Value::Null) }

#[test]
fn startup_components_and_overlap(){
    let v=complete(json!({"hip_init_ms":5.0,"weight_transfer_ms":30.0,"module_ms":2.0,"vocab_ms":21.0}),Duration::from_millis(40));
    for key in ["hip_init_ms","gguf_open_ms","weight_transfer_ms","draft_load_ms","vram_alloc_ms","file_read_ms","gpu_upload_ms","draft_read_ms","draft_upload_ms","weight_wall_ms","startup_total_ms"]{assert!(v[key].is_number())}
    assert_eq!((v["hip_init_ms"].as_f64(),v["weight_transfer_ms"].as_f64(),v["draft_load_ms"].as_f64()),(Some(7.),Some(28.),Some(0.)));
}
