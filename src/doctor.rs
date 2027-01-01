//! Diagnostics only emit fixed labels, family names and hardware values.
//! Never put discovered file names, command lines or loader errors into a report.
use super::*;
#[cfg(windows)]
mod driver;
use std::{path::{Path,PathBuf},process::Command};

const MUSE:&str="Muse Glimmer 1.5";
const FAMILIES:[&str;7]=["Inkling 2 Mini","Qwen3.6","Qwen3.8","Qwen4","Qwen3.5-9B","Qwen3.5-27B",MUSE];
const DLLS:[&str;10]=["amdhip64_7.dll","amdhip64_6.dll","amdhip64.dll","amd_comgr.dll",
    "rocm_kpack.dll","llama.dll","ggml.dll","ggml-base.dll","libomp.dll","nvfp4_hip.dll"];

fn family(name:&str)->&'static str{
    let lower=name.to_ascii_lowercase().replace(['-','_',' '],"");
    FAMILIES.into_iter().find(|s|lower.starts_with(&s.to_lowercase().replace([' ','-'],""))).unwrap_or("Other GGUF")
}
#[test]
fn q3km_label() {
    let name="Qwen3.5-27B-Q3_K_M.gguf";
    assert_eq!(family(name),"Qwen3.5-27B");
    assert_eq!(quant(name),"Q3_K_M");
}

#[test]
fn muse_label_and_runtime() {
    let id = "Muse-Glimmer-1.5-30B-INT4-Q4_K";
    assert_eq!(family(id), MUSE);
    assert_eq!(quant(id), "Q4_K");
    assert_eq!(quant(&format!("{id}.gguf")), "Q4_K");
    assert_eq!(quant("Qwen3.8-27B-UD-Q4_K_M.gguf"), "Q4_K_M");
    assert_eq!(quant("gpt-oss-20b-MXFP4.gguf"), "MXFP4");
    let model = json!({"family":family(id),"quant":quant(id),"draft":true,
                       "fitness":{"status":"recommended"}});
    let hip = json!({"amdhip64_7.dll":true,"amd_comgr.dll":true,"rocm_kpack.dll":true});
    let device = json!({"gfx":"gfx1100"});
    let r = report(hip, device.clone(), vec![model.clone()], 0, json!({}));
    assert_eq!(r["matrix"][MUSE]["ready"], true);
    assert!(r["markdown"].as_str().unwrap().contains("Muse Glimmer 1.5 | OK | Q4_K / paired"));
    assert_eq!(report(json!({}), device, vec![model], 0, json!({}))["matrix"][MUSE]["ready"], false);
}

pub fn quant(name:&str)->&'static str{
    let upper=name.to_ascii_uppercase();
    if upper.trim_end_matches(".GGUF").ends_with("-INT4-Q4_K"){return "Q4_K"}
    ["MXFP4","IQ3_XXS","IQ4_XS","IQ4_NL","Q4_K_XL","Q4_K_P","Q3_K_M","Q3_K_L","Q3_K_S","Q4_K_M","Q4_K_S","Q5_K_M","Q5_K_S","Q5_K_L","Q6_K_L","Q6_K","Q8_0","Q5_1","Q5_0","Q4_1","Q4_0","Q2_K","IQ3_S","IQ3_M","IQ3_XS","IQ4_S","BF16","F16","F32"]
        .into_iter().find(|q|upper.contains(q)).unwrap_or("unknown")
}
#[cfg(windows)]
fn architecture(raw: &str) -> &str {
    let arch = raw.split(':').next().unwrap_or_default();
    match arch.strip_prefix("gfx") {
        Some(s) if (3..=5).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_hexdigit()) => arch,
        _ => "unknown",
    }
}

fn hardware_label(raw:&str)->String{
    let private = ["USERNAME","COMPUTERNAME"].iter().filter_map(|k| std::env::var(k).ok())
        .any(|id| !id.is_empty() && (raw.eq_ignore_ascii_case(&id) ||
            (id.len() >= 3 && raw.to_ascii_lowercase().contains(&id.to_ascii_lowercase()))));
    if private || raw.is_empty() || raw.len()>120 || raw.contains("..") || !raw.chars().all(|c|c.is_ascii_alphanumeric() || " .-+()_".contains(c)){
        return "unknown".into()
    }
    raw.trim().to_owned()
}
pub fn system()->Value{
    let mut v=json!({"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"cpu":"unknown",
        "ram_bytes":null,"available_ram_bytes":null});
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Status {length:u32,load:u32,total:u64,available:u64,rest:[u64;5]}
        #[link(name="kernel32")]
        unsafe extern "system" {fn GlobalMemoryStatusEx(s:*mut Status)->i32;}
        let mut s=Status{length:std::mem::size_of::<Status>() as u32,load:0,total:0,available:0,rest:[0;5]};
        if unsafe{GlobalMemoryStatusEx(&mut s)}!=0{
            v["ram_bytes"]=json!(s.total);v["available_ram_bytes"]=json!(s.available);
        }
        #[cfg(target_arch="x86_64")]
        {
            let mut bytes=Vec::new();
            for leaf in 0x80000002..=0x80000004 {
                let r=std::arch::x86_64::__cpuid(leaf);
                for x in [r.eax,r.ebx,r.ecx,r.edx]{bytes.extend(x.to_le_bytes())}
            }
            v["cpu"]=json!(hardware_label(String::from_utf8_lossy(&bytes).trim_end_matches('\0')));
        }
    }
    if let Some(n)=v["ram_bytes"].as_u64(){
        let limit=limit_bytes("OMEGA_RAM_LIMIT_GIB",n);
        v["ram_bytes"]=json!(limit);
        v["available_ram_bytes"]=json!(v["available_ram_bytes"].as_u64().unwrap_or(0).min(limit));
    }
    v
}

fn limit_bytes(key:&str,n:u64)->u64{
    std::env::var(key).ok().and_then(|v|v.parse::<u64>().ok()).filter(|v|*v>0)
        .map_or(n,|v|n.min(v.saturating_mul(1<<30)))
}
pub fn device(runtime:Option<&Path>)->Value{
    #[cfg(windows)]
    if let Ok(bin)=crate::hip_core::resolve_runtime_bin(runtime){return isolated_probe(&bin)}
    json!({"error":"HIP unavailable"})
}
#[cfg(windows)]
pub fn gpu(info:&crate::hip_core::DeviceInfo)->Value{
    let name=hardware_label(&info.name);
    let gfx=architecture(&info.gcn_arch_name);
    let verified=name.contains("RX 7900 XTX") && gfx=="gfx1100" && nominal_gib(info.vram_total_bytes as u64)==24;
    let total=limit_bytes("OMEGA_VRAM_LIMIT_GIB",info.vram_total_bytes as u64);
    let tier=match nominal_gib(total){24.. =>"24+",16.. =>"16",12.. =>"12",8.. =>"8",_=>"<8"};
    json!({"name":name,"gfx":gfx,"vram_bytes":total,"tier":tier,"physical_vram_bytes":info.vram_total_bytes,"verified_xtx":verified,
        "wmma_supported":info.has_wmma,"support":if verified && nominal_gib(total)==24{"verified"}else{"experimental"}})
}
#[cfg(windows)]
fn add_inventory(v: &mut Value, scan: &crate::hip_core::Scan) {
    let cards: Vec<_> = scan.devices.iter().enumerate().map(|(pos, d)| {
        let i = &d.info;
        json!({"index":i.device_index, "name":hardware_label(&i.name),
            "gfx":architecture(&i.gcn_arch_name), "vram_bytes":i.vram_total_bytes,
            "integrated":d.integrated, "status":scan.status(pos)})
    }).collect();
    v["devices"] = json!(cards);
    v["unreadable"] = json!(scan.unreadable);
    v["selected_index"] = json!(scan.selected.as_ref().ok().map(|&pos| scan.devices[pos].info.device_index));
}

fn probe(bin:&Path)->Value {
    #[cfg(windows)]
    {
        use crate::hip_core::*;
        let Ok(_library)=load_hip_library(bin) else{return json!({"error":"HIP DLL load failed. Install matching x64 dependencies."})};
        let Ok(scan) = scan_devices(&_library) else {
            return json!({"error":"HIP enumeration failed. Check AMD driver and runtime."});
        };
        let mut v = match scan.activate(&_library) {
            Ok(info) => gpu(&info),
            Err(_) => json!({"error":scan.selected.as_ref().err().map(String::as_str)
                .unwrap_or("HIP device initialization failed")}),
        };
        add_inventory(&mut v, &scan);
        // hipRuntimeGetVersion returns an encoded number, not the SDK package version.
        let mut runtime = 0;
        unsafe {
            if let Ok(get) = _library.get::<unsafe extern "C" fn(*mut i32)->i32>(b"hipRuntimeGetVersion") {
                if get(&mut runtime) == 0 && runtime > 0 {
                    v["hip_runtime"] = json!(runtime.to_string());
                }
            }
        }
        if v["error"].is_string() { return v; }
        if matches!(v["tier"].as_str(),Some("8"|"12"|"16")){
        v["suggestion"]=json!({
            "name":"Qwen3.5-9B","quant":"Q4_K_M","bytes":5680522464u64,
            "url":"https://huggingface.co/unsloth/Qwen3.5-9B-GGUF",
            "command":"hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --revision 3885219b6810b007914f3a7950a8d1b469d598a5 --local-dir models",
            "sha256":"03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
            "validation":"simulated_on_rx7900xtx"
        });
    }
    v["nvfp4_abi"]=match load_optional_nvfp4_library(bin){Ok(Some(_))=>json!(1),Ok(None)=>Value::Null,Err(_)=>json!("invalid")};
        v
    }
    #[cfg(not(windows))]
    {let _=bin;json!({"error":"Windows x64 required"})}
}

// A broken vendor DLL can terminate its host. Isolate it from the router and CLI.
fn isolated_probe(bin:&Path)->Value{
    #[cfg(windows)]
    use std::os::windows::process::CommandExt;
    let failed=||json!({"error":"HIP probe failed or timed out. Check the driver and matching runtime DLLs."});
    let Ok(exe)=std::env::current_exe() else{return failed()};
    let mut cmd=Command::new(exe);
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    let Ok(mut child)=cmd.args(["doctor","--probe"]).arg(bin)
        .stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).spawn() else{return failed()};
    // Drain concurrently so a long device list cannot fill the child's pipe.
    let Some(stdout) = child.stdout.take() else {let _=child.kill();let _=child.wait();return failed()};
    let reader = std::thread::spawn(move || serde_json::from_reader::<_,Value>(stdout));
    let start=Instant::now();
    while start.elapsed()<Duration::from_secs(30){
        if let Ok(Some(_))=child.try_wait(){
            return reader.join().ok().and_then(Result::ok).unwrap_or_else(failed)
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    let _=child.kill();let _=child.wait();failed()
}

fn files(bin:&Path)->Value{
    let mut dlls=json!({});
    for key in DLLS{dlls[key]=json!(bin.join(key).is_file())}
    dlls["ggml-cpu-*.dll"]=json!(std::fs::read_dir(bin).into_iter().flatten().flatten().any(|p|{
        let name=p.file_name().to_string_lossy().to_ascii_lowercase();
        p.path().is_file() && name.starts_with("ggml-cpu-") && name.ends_with(".dll")
    }));
    dlls
}
fn inventory(dir:PathBuf,gpu:&Value)->(Vec<Value>,usize){
    let (models,missing)=crate::discovery::inventory(dir);
    let mut found=vec![];
    let sys=system();
    for m in models{
        let draft=matches!(m.management,Some(Management::LocalServer{ref args,..}) if args.iter().any(|s|s=="--draft"));
        let mut fam = family(&m.id);
        let mut compat_val = Value::Null;
        #[cfg(windows)]
        if let Some(Management::LocalServer{ref args,..}) = m.management {
            if let Some(file) = args.get(1) {
                if let Ok(gguf) = crate::gguf::Model::open_any(Path::new(file)) {
                    if fam == "Other GGUF" {
                        if let Some(mf) = crate::compat::metadata_family(&gguf) {
                            fam = mf;
                        }
                    }
                    let rep = crate::compat::check_path(Path::new(file)).unwrap_or_else(|_| crate::compat::check_gguf(&gguf));
                    compat_val = json!({
                        "status": rep.status,
                        "issue_count": rep.issues.len() + rep.dims_issues.len(),
                    });
                }
            }
        }
        let mut entry = json!({"fitness":crate::catalog::fitness(&m,gpu,&sys),"family":fam,"quant":quant(&m.id),"draft":draft});
        if !compat_val.is_null() {
            entry["compat"] = compat_val;
        }
        found.push(entry);
    }
    (found,missing)
}
// HIP reports usable memory after driver reservations (23.98 GiB on a 24 GiB XTX).
fn nominal_gib(bytes:u64)->u64{bytes.saturating_add(1<<29)>>30}
fn report(dlls:Value,mut device:Value,models:Vec<Value>,missing:usize,ports:Value)->Value{
    use std::fmt::Write;
    let sys=system();
    let version=env!("CARGO_PKG_VERSION");
    let mut md=format!("## OmegaHIP {version} doctor\n\n");
    let gib=|n:&Value|n.as_u64().map(|v|format!("{:.2} GiB",v as f64/1073741824.)).unwrap_or("unknown".into());
    let txt=|v:&Value|v.as_str().unwrap_or("unknown").to_owned();
    let _=writeln!(md,"- OS: {} {} / CPU: {}\n- RAM: {} total, {} available",
        sys["os"].as_str().unwrap(),sys["arch"].as_str().unwrap(),txt(&sys["cpu"]),gib(&sys["ram_bytes"]),gib(&sys["available_ram_bytes"]));
    let hip_ok=device["gfx"].is_string();
    #[cfg(windows)]
    {
        use crate::hip_core::{TARGETS,DEVICE_HINT};
        let version = driver::display(device["name"].as_str());
        let legacy = driver::legacy(&version);
        device["display_driver"] = json!(version);
        device["driver_update_suggested"] = json!(legacy);
        if device["hip_runtime"].is_null() { device["hip_runtime"] = json!("unknown"); }
        for d in device["devices"].as_array().into_iter().flatten() {
            let _ = writeln!(md, "- HIP #{} {} / {} / {}{} ({})", d["index"], txt(&d["name"]),
                txt(&d["gfx"]), gib(&d["vram_bytes"]), if d["integrated"]==true {" iGPU"} else {""}, txt(&d["status"]));
        }
        for i in device["unreadable"].as_array().into_iter().flatten() {
            let _ = writeln!(md, "- WARN: HIP #{i} query failed");
        }
        let _ = writeln!(md, "- AMD display driver: {version} / HIP runtime (encoded): {}", txt(&device["hip_runtime"]));
        md.push_str("- Setup uses matching amdhip64_7.dll, amd_comgr.dll and rocm_kpack.dll from ROCm SDK Core 10.0.0. Driver compatibility is not guaranteed.\n");
        if legacy { md.push_str("- WARN: Older driver generation. Check AMD or OEM updates.\n"); }
        if !hip_ok {
            let _ = writeln!(md, "- Supported Wave32 targets: {}. {DEVICE_HINT} If HIP fails, check matching DLLs and AMD driver updates.", TARGETS.join(", "));
        }
    }
    if !hip_ok{
        let _=writeln!(md,"- FAIL: {}",txt(&device["error"]));
    }else{
        let _=writeln!(md,"- {}: {} / {} / {} / {}",if device["support"]=="verified"{"OK"}else{"WARN"},
            txt(&device["name"]),txt(&device["gfx"]),gib(&device["vram_bytes"]),txt(&device["support"]));
        if device["wmma_supported"]==false{md.push_str("- WARN: WMMA disabled (RDNA4).\n")}
    }
    let low=device["vram_bytes"].as_u64().is_some_and(|n|nominal_gib(n)<24) && !models.is_empty();
    if let Some(cmd)=device["suggestion"]["command"].as_str(){
        let _=writeln!(md,"- Qwen3.5-9B Q4_K_M (5.68 GB, ctx 2048, no draft). Tested with simulated VRAM limits on RX 7900 XTX. Physical 8/12/16 GiB cards unverified. [Model]({})\n\n`{}`\n",txt(&device["suggestion"]["url"]),cmd);
    }
    if low && device["suggestion"].is_null(){md.push_str("- WARN: VRAM below 24 GiB. Reduce context or disable draft for large models.\n")}
    let hip_runtime=hip_ok && DLLS[..3].iter().any(|k|dlls[*k]==true)
        && DLLS[3..5].iter().all(|k|dlls[*k]==true);
    let common=hip_runtime && DLLS[5..9].iter().all(|k|dlls[*k]==true) && dlls["ggml-cpu-*.dll"]==true;
    let abi=device["nvfp4_abi"].as_u64()==Some(1);
    let _=writeln!(md,"- nvfp4 ABI: {}",device["nvfp4_abi"]);
    md.push_str("\n| Model | Prerequisites | GGUF / DFlash 2 |\n|---|---|---|\n");
    let mut matrix=json!({});
    for name in FAMILIES{
        if (name.starts_with("Qwen3.5-") || name==MUSE) && !models.iter().any(|m|m["family"]==name){continue}
        let found:Vec<_>=models.iter().filter(|v|v["family"]==name).map(|v|format!("{} / {}",txt(&v["quant"]),if v["draft"]==true{"paired"}else{"off"})).collect();
        // Muse reads its tokenizer directly from GGUF and uses only the HIP runtime.
        let runtime_ok=if name==MUSE { hip_runtime } else {
            common && (name!=FAMILIES[0] || abi) && device["nvfp4_abi"]!="invalid"
        };
        let ok=runtime_ok && models.iter().any(|m|m["family"]==name && matches!(m["fitness"]["status"].as_str(),Some("recommended"|"fits_reduced")));
        matrix[name]=json!({"runtime_ok":runtime_ok,"ready":ok});
        let _=writeln!(md,"| {name} | {} | {} |",if ok{"OK"}else{"FAIL"},if found.is_empty(){"missing: add base GGUF".into()}else{found.join(", ")});
    }
    for m in &models{if m["family"]=="Other GGUF"{let _=writeln!(md,"- WARN: Other GGUF ({}) — check architecture.",txt(&m["quant"]));}}
    let _=writeln!(md,"\nVRAM tier {} GiB (effective budget before WDDM reserve)",txt(&device["tier"]));
    for m in &models{
        let p=&m["fitness"];
        let _=writeln!(md,"- {} {} · {} · {} incl. reserve · ctx {} · {} {}",txt(&m["family"]),txt(&m["quant"]),txt(&p["status"]),gib(&p["required_bytes"]),p["context"],p["adjustments"],if p["ram_warning"]==true{"WARN ram_warning: close apps before loading, especially PLE"}else{""});
    }
    if missing>0 {let _=writeln!(md,"- WARN: {missing} incomplete split GGUF entries. Put all shards together including 00002-of-00002.");}
    md.push_str("\n### Runtime DLLs\n\n");
    for (name,ok) in dlls.as_object().unwrap(){
        let status=if *ok==true{"OK"}else if DLLS[..3].contains(&name.as_str()){"alternative"}else if name=="nvfp4_hip.dll"{"WARN (Inkling only)"}else{"FAIL"};
        let _=writeln!(md,"- {status}: {name}");
    }
    if !common || !abi{md.push_str("- Install one amdhip64 DLL and matching dependencies in runtime/bin. Inkling requires nvfp4_hip ABI 1. Check --runtime-bin.\n")}
    for (port,free) in ports.as_object().unwrap(){
        let _=writeln!(md,"- {}: loopback port {port}",if *free==true{"OK free"}else{"WARN in use or unavailable; reuse server or change --listen"});
    }
    json!({"version":version,"system":sys,"gpu":device,"dlls":dlls,"models":models,"missing_shards":missing,
        "low_vram":low,"ports_free":ports,"matrix":matrix,"markdown":md})
}
pub fn collect(runtime:Option<PathBuf>,models:Option<PathBuf>)->Value{
    let root=std::env::current_exe().ok().and_then(|p|p.parent().map(Path::to_owned)).unwrap_or_default();
    #[cfg(windows)]
    let bin=crate::hip_core::resolve_runtime_bin(runtime.as_deref()).ok();
    #[cfg(not(windows))]
    let bin:Option<PathBuf>=None;
    let device=bin.as_deref().map(isolated_probe).unwrap_or_else(||json!({"error":"HIP DLL missing. Check --runtime-bin or runtime/bin."}));
    let dlls=files(&bin.or(runtime).unwrap_or_else(||root.join("runtime/bin")));
    let (models,missing)=inventory(models.unwrap_or_else(||root.join("models")),&device);
    let mut ports=json!({});
    for port in [19488,19486]{
        ports[port.to_string()]=json!(std::net::TcpListener::bind(("127.0.0.1",port)).is_ok());
    }
    let mut result=report(dlls,device,models,missing,ports);
    #[cfg(windows)]
    if !DLLS[..3].iter().any(|name|result["dlls"][*name]==true) ||
        DLLS[3..5].iter().any(|name|result["dlls"][*name]!=true){
        let local=crate::setup::available();
        result["hip_setup"]=json!({"local":local,"amd":(!local).then(crate::setup::amd_info)});
    }
    result
}
pub fn from_server()->Value{
    let args:Vec<_>=std::env::args_os().skip(2).collect();
    let value=|key:&str|args.windows(2).find(|w|w[0]==key).map(|w|PathBuf::from(&w[1]));
    let dir=value("--models-dir").or_else(||args.first().and_then(|s|Path::new(s).parent()).map(Path::to_owned));
    collect(value("--runtime-bin"),dir)
}
pub fn cli()->Result<(),Box<dyn Error>>{
    let mut args=std::env::args_os().skip(2);
    let (mut runtime,mut models,mut json_mode,mut markdown)=(None,None,false,false);
    while let Some(arg)=args.next(){
        match arg.to_str(){
            Some("--runtime-bin")=>runtime=Some(PathBuf::from(args.next().ok_or("Missing runtime directory")?)),
            Some("--models-dir")=>models=Some(PathBuf::from(args.next().ok_or("Missing models directory")?)),
            Some("--json")=>json_mode=true,
            Some("--report")=>markdown=true,
            Some("--probe")=>{println!("{}",probe(Path::new(&args.next().ok_or("Missing probe directory")?)));return Ok(())}
            _=>return Err("doctor [--runtime-bin DIR] [--models-dir DIR] [--report | --json]".into())
        }
    }
    let result=collect(runtime,models);
    if json_mode{println!("{}",serde_json::to_string_pretty(&result)?)}else{
        if !markdown{println!("OmegaHIP environment / OK, WARN, FAIL (prerequisites only)")}
        print!("{}",result["markdown"].as_str().unwrap());
    }
    Ok(())
}

#[test]
fn doctor_missing_shards_dll_privacy_and_low_vram(){
    assert_eq!(nominal_gib(25_753_026_560),24);
    let root=std::env::temp_dir().join(format!("private-host-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    for name in ["Qwen4-00001-of-00002.gguf","Inkling-2-Mini-private-user-Q4_K_M.gguf","Inkling-2-Mini-DFlash2.gguf"]{
        std::fs::write(root.join(name),[]).unwrap();
    }
    let (models,missing)=inventory(root.clone(),&Value::Null);
    let value=report(files(&root),json!({"gfx":"gfx1101","vram_bytes":16u64<<30}),models,missing,json!({}));
    assert_eq!(value["missing_shards"],1);
    assert_eq!(value["models"][0]["draft"],true);
    assert_eq!(value["low_vram"],true);
    assert_eq!(value["matrix"]["Inkling 2 Mini"]["ready"],false);
    assert!(!value.to_string().contains("private-"));
    assert_eq!(hardware_label(concat!("C:",r"\Users",r"\secret")),"unknown");
    std::fs::remove_dir_all(root).unwrap();
}
