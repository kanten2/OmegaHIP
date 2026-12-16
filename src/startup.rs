//! One startup per server process. A background vocabulary read overlaps engine load.
use serde_json::{Value,json};
use std::{time::{Duration,Instant},sync::{Mutex,OnceLock}};

static START: OnceLock<Instant> = OnceLock::new();
static DATA: Mutex<Option<Value>> = Mutex::new(None);
static READY: OnceLock<Value> = OnceLock::new();

pub fn begin() { START.get_or_init(Instant::now); }
pub fn set(key:&str,value:impl Into<Value>){
    if READY.get().is_some(){return}
    DATA.lock().unwrap().get_or_insert_with(||json!({}))[key]=value.into();
}
pub fn add(key:&str,d:Duration){
    if READY.get().is_some(){return}
    let mut data=DATA.lock().unwrap();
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
    for key in ["hip_init_ms","gguf_open_ms","weight_transfer_ms","draft_load_ms","vocab_ms","module_ms"]{
        if d[key].is_null(){d[key]=json!(0.0)}
    }
    // Inkling's preload builds code objects before allocating the resident bank.
    let modules=d["module_ms"].as_f64().unwrap();
    d["hip_init_ms"]=json!(d["hip_init_ms"].as_f64().unwrap()+modules);
    d["weight_transfer_ms"]=json!((d["weight_transfer_ms"].as_f64().unwrap()-modules).max(0.));
    d["gguf_open_ms"]=json!(d["gguf_open_ms"].as_f64().unwrap()+d["vocab_ms"].as_f64().unwrap());
    d["startup_total_ms"]=json!(total.as_secs_f64()*1000.);
    for (k,v) in d.as_object_mut().unwrap(){
        if k.ends_with("_ms") { *v=json!((v.as_f64().unwrap()*1000.).round()/1000.); }
    }
    d
}
pub fn finish(){
    let total=START.get_or_init(Instant::now).elapsed();
    let snapshot=complete(DATA.lock().unwrap().take().unwrap_or_else(||json!({})),total);
    eprintln!("{}",json!({"event":"startup","startup":snapshot}));
    let _=READY.set(snapshot);
}
pub fn snapshot()->Value{ READY.get().cloned().unwrap_or(Value::Null) }

#[test]
fn startup_components_and_overlap(){
    let v=complete(json!({"hip_init_ms":5.0,"weight_transfer_ms":30.0,"module_ms":2.0,"vocab_ms":21.0}),Duration::from_millis(40));
    for key in ["hip_init_ms","gguf_open_ms","weight_transfer_ms","draft_load_ms","startup_total_ms"]{assert!(v[key].is_number())}
    assert_eq!((v["hip_init_ms"].as_f64(),v["weight_transfer_ms"].as_f64(),v["draft_load_ms"].as_f64()),(Some(7.),Some(28.),Some(0.)));
}
