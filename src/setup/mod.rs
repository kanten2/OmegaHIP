//! Explicit, pinned setup for the portable Windows distribution.
mod archive;
mod local;
mod manifest;
use super::*;
use std::{fs,path::{Path,PathBuf},process::Command,os::windows::{process::CommandExt,fs::OpenOptionsExt}};
use std::io::Read;
type Result<T>=std::result::Result<T,&'static str>;
const GUIDE:&str="Install AMD HIP SDK for Windows https://rocm.docs.amd.com/projects/install-on-windows/en/latest/ or set HIP_PATH. Need amdhip64_7.dll (or _6 / unversioned), amd_comgr.dll, rocm_kpack.dll and matching dependencies.";
const CONFLICT:&str="Different DLL already present. Back up runtime/bin and use a clean folder.";
const IO:&str="Cannot stage files. Check free space, permissions and file locks.";
const HASH:&str="SHA-256 mismatch. Nothing installed. Check the pinned package.";
const NET:&str="Download failed. Check HTTPS access to the official source or use manual placement.";
const ZIP:&str="Invalid archive or missing tar.exe. Use the verified ZIP for manual placement.";
#[link(name="bcrypt")]
unsafe extern "system" {
    fn BCryptOpenAlgorithmProvider(h:*mut isize,name:*const u16,provider:*const u16,flags:u32)->i32;
    fn BCryptCloseAlgorithmProvider(h:isize,flags:u32)->i32;
    fn BCryptHash(h:isize,secret:*const u8,len:u32,data:*const u8,n:u32,out:*mut u8,size:u32)->i32;
}
fn sha(data:&[u8])->Result<String>{
    let mut h=0;
    let mut out=[0u8;32];
    let name:Vec<u16>="SHA256\0".encode_utf16().collect();
    let len=data.len().try_into().map_err(|_|HASH)?;
    unsafe{
        if BCryptOpenAlgorithmProvider(&mut h,name.as_ptr(),std::ptr::null(),0)!=0{return Err(HASH)}
        let code=BCryptHash(h,std::ptr::null(),0,data.as_ptr(),len,out.as_mut_ptr(),32);
        BCryptCloseAlgorithmProvider(h,0);
        if code!=0{return Err(HASH)}
    }
    Ok(out.iter().map(|v|format!("{v:02x}")).collect())
}
fn digest(path:&Path)->Result<String>{sha(&fs::read(path).map_err(|_|IO)?)}
struct Temp(PathBuf);
impl Temp{
    fn new(folder:&Path)->Result<Self>{
        let unique=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|_|IO)?.as_nanos();
        let p=folder.join(format!(".omega-setup-{}-{unique}",std::process::id()));
        fs::create_dir(&p).map_err(|_|IO)?;
        Ok(Self(p))
    }
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn managed(skip:bool)->Vec<(&'static str,&'static str,usize)>{
    let cpu=if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("bmi2"){
        "ggml-cpu-haswell.dll"
    }else if is_x86_feature_detected!("sse4.2"){"ggml-cpu-sse42.dll"}else{"ggml-cpu-x64.dll"};
    manifest::DLLS.iter().copied().filter(|(n,..)|(!skip||*n!="nvfp4_hip.dll")&&(!n.starts_with("ggml-cpu-")||*n==cpu)).collect()
}
pub type Progress=std::sync::Arc<std::sync::Mutex<&'static str>>;
struct Package<'a>{
    url:&'a str,
    hash:&'a str,
    bytes:u64,
    prefix:&'a str,
    files:&'a [(&'a str,&'a str,usize)],
    follow:bool,
}
fn download(stage:&Path,pkg:&Package,progress:&Progress)->Result<()>{
    let path=stage.join("bundle.zip");
    *progress.lock().unwrap()="download";
    let mut curl=Command::new(local::system().join("curl.exe"));
    curl.creation_flags(0x08000000).arg("-q");
    #[cfg(not(test))]
    curl.args(["--proto","=https","--proto-redir","=https"]);
    #[cfg(test)]
    curl.args(["--noproxy","*"]);
    if pkg.follow{curl.arg("-L");}
    let response=curl.args(["-fsS","--connect-timeout","30","--max-time","1200","--max-filesize"])
        .arg(pkg.bytes.to_string()).arg("--output").arg(&path).arg(pkg.url).output().map_err(|_|NET)?;
    if !response.status.success(){return Err(NET)}
    *progress.lock().unwrap()="verify";
    // Deny writes and deletion from verification until the last extraction.
    let mut file=fs::OpenOptions::new().read(true).share_mode(1).open(&path).map_err(|_|IO)?;
    if file.metadata().map_err(|_|IO)?.len()!=pkg.bytes{return Err(HASH)}
    let mut bytes=Vec::with_capacity(pkg.bytes as usize);
    file.read_to_end(&mut bytes).map_err(|_|IO)?;
    if sha(&bytes)?!=pkg.hash{return Err(HASH)}
    let entries=archive::inspect(&bytes)?;
    drop(bytes);
    *progress.lock().unwrap()="extract";
    for (name,hash,size) in pkg.files{
        let member=format!("{}{name}",pkg.prefix);
        if entries.get(&member)!=Some(size){return Err(ZIP)}
        let mut child=Command::new(local::system().join("tar.exe")).creation_flags(0x08000000)
            .arg("-xOf").arg(&path).arg(member).stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null()).spawn().map_err(|_|ZIP)?;
        let mut bytes=Vec::with_capacity(*size);
        let read=child.stdout.take().unwrap().take(*size as u64+1).read_to_end(&mut bytes);
        if read.is_err() || bytes.len()!=*size{let _=child.kill();let _=child.wait();return Err(ZIP)}
        if !child.wait().map_err(|_|ZIP)?.success(){return Err(ZIP)}
        if sha(&bytes)?!=*hash{return Err(HASH)}
        fs::write(stage.join(name),bytes).map_err(|_|IO)?;
    }
    drop(file);
    fs::remove_file(path).map_err(|_|IO)
}
fn publish(stage:&Path,bin:&Path,names:&[String])->Result<()>{
    let new=stage.join("bin");
    fs::create_dir(&new).map_err(|_|IO)?;
    let mut missing=vec![];
    for n in names{
        let target=bin.join(n);
        if !local::disk(&target){return Err(CONFLICT)}
        let source=stage.join(n);
        if target.try_exists().map_err(|_|IO)?{
            if digest(&source)?!=digest(&target)?{return Err(CONFLICT)}
        }else{
            fs::rename(source,new.join(n)).map_err(|_|IO)?;
            missing.push(n);
        }
    }
    if !bin.exists(){return fs::rename(new,bin).map_err(|_|IO)}
    // Atomic create-if-absent per file on existing NTFS volumes. Preserve unrelated files.
    let mut placed=Vec::new();
    for n in missing{
        let target=bin.join(n);
        if fs::hard_link(new.join(n),&target).is_err(){
            for path in placed{let _=fs::remove_file(path);}
            return Err(IO)
        }
        placed.push(target);
    }
    Ok(())
}
#[derive(Default,Clone,serde::Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct Options{
    offline:bool, skip_inkling:bool, apply:bool, confirm:bool, managed_only:bool,
    download_hip:bool, hip_only:bool,
    // Applying a fallback requires the exact AMD hash shown during preview.
    amd_sha256:Option<String>,
}
impl Options{
    fn validate(&self)->Result<()>{
        if (self.managed_only&&(self.offline||self.hip_only||self.download_hip)) ||
            (self.offline&&self.download_hip){
            return Err("Incompatible options. Offline mode cannot download files.")
        }
        Ok(())
    }
}
pub fn amd_info()->Value{
    json!({"version":"10.0.0","url":manifest::AMD_URL,"bytes":manifest::AMD_BYTES,
        "name":manifest::AMD_URL.rsplit('/').next(),"sha256":manifest::AMD_SHA,
        "files":manifest::AMD_DLLS.iter().map(|(n,h,b)|json!({"name":n,"sha256":h,"bytes":b})).collect::<Vec<_>>(),
        "notice":"Downloaded directly from AMD on this PC. OmegaHIP does not redistribute AMD binaries."})
}
pub fn available()->bool{
    local::detect(local::candidates()).is_some()
}
fn execute(root:&Path,opts:&Options,dirs:Vec<PathBuf>,progress:Progress)->Result<Value>{
    opts.validate()?;
    let runtime=root.join("runtime");
    let bin=runtime.join("bin");
    if !local::disk(&bin){return Err("Use a local, non-redirected portable directory.")}
    let local=if opts.managed_only||opts.download_hip{None}else{local::detect([vec![bin.clone()],dirs].concat())};
    let missing=local.is_none()&&!opts.managed_only;
    let official=missing&&!opts.offline;
    let managed=if opts.offline||opts.hip_only{vec![]}else{managed(opts.skip_inkling)};
    let mut pinned=managed.clone();
    if official{pinned.extend_from_slice(manifest::AMD_DLLS)}
    let mut names=local.as_ref().map(|(_,n)|n.clone()).unwrap_or_default();
    if official{names.extend(manifest::AMD_DLLS.iter().map(|(n,..)|n.to_string()))}
    names.extend(managed.iter().map(|(n,..)|n.to_string()));
    let mut conflicts=vec![];
    let mut pending=vec![];
    for name in &names{
        let dest=bin.join(name);
        if !local::disk(&dest){return Err(CONFLICT)}
        if !dest.try_exists().map_err(|_|IO)?{pending.push(name.clone());continue}
        let expected=match pinned.iter().find(|(n,..)|*n==name){
            Some((_,hash,_))=>hash.to_string(),
            None=>digest(&local.as_ref().ok_or(GUIDE)?.0.join(name))?
        };
        if digest(&dest)?!=expected{conflicts.push(name.clone())}
    }
    let needed=|files:&[(&str,&str,usize)]|files.iter().any(|(n,..)|pending.iter().any(|p|p==n));
    let fetch_amd=official&&needed(manifest::AMD_DLLS);
    let fetch_managed=needed(&managed);
    if opts.apply{
        if missing&&opts.offline{return Err(GUIDE)}
        if !conflicts.is_empty(){return Err(CONFLICT)}
        if fetch_amd&&opts.amd_sha256.as_deref()!=Some(manifest::AMD_SHA){
            return Err("Preview setup and confirm the AMD package SHA-256 first.")
        }
        if !pending.is_empty(){
            fs::create_dir_all(&runtime).map_err(|_|IO)?;
            let stage=Temp::new(&runtime)?;
            if let Some((dir,source))=&local{
                for n in source.iter().filter(|n|pending.contains(n)){
                    fs::copy(dir.join(n),stage.0.join(n)).map_err(|_|IO)?;
                    if digest(&dir.join(n))?!=digest(&stage.0.join(n))?{return Err(HASH)}
                }
            }
            if fetch_amd{
                download(&stage.0,&Package{url:manifest::AMD_URL,hash:manifest::AMD_SHA,
                    bytes:manifest::AMD_BYTES,prefix:manifest::AMD_PREFIX,files:manifest::AMD_DLLS,follow:false},&progress)?;
            }
            if fetch_managed{
                download(&stage.0,&Package{url:manifest::URL,hash:manifest::SHA,bytes:152456480,
                    prefix:manifest::PREFIX,files:&managed,follow:true},&progress)?;
            }
            *progress.lock().unwrap()="install";
            publish(&stage.0,&bin,&pending)?;
        }
    }
    Ok(json!({"hip_found":local.is_some(),"guide":(missing&&opts.offline).then_some(GUIDE),"conflicts":conflicts,
        "sdk_url":missing.then_some("https://rocm.docs.amd.com/projects/install-on-windows/en/latest/"),
        "hip_source":if opts.managed_only{"skip"}else if official{"amd"}else if missing{"missing"}else{"local"},
        "amd":fetch_amd.then(amd_info),"managed_bytes":fetch_managed.then_some(152456480),
        "files":pending,"applied":opts.apply,"url":fetch_managed.then_some(manifest::URL),
        "target":"runtime/bin","build":"gfx1100 (other GPUs experimental)"}))
}
fn run(opts:&Options,progress:Progress)->Result<Value>{
    let exe=std::env::current_exe().map_err(|_|IO)?;
    execute(exe.parent().ok_or(IO)?,opts,local::candidates(),progress)
}
pub fn cli()->std::result::Result<(),Box<dyn Error>>{
    let mut opts=Options::default();
    let mut dry=false;
    for key in std::env::args().skip(2){
        match key.as_str(){
            "--detect-hip"|"--offline"=>opts.offline=true,
            "--dry-run"=>dry=true,"--apply"=>opts.apply=true,"--yes"=>opts.confirm=true,
            "--download-hip"=>opts.download_hip=true,"--hip-only"=>opts.hip_only=true,
            "--skip-inkling"=>opts.skip_inkling=true,"--managed-only"=>opts.managed_only=true,
            _=>return Err("setup [--detect-hip | --offline | --managed-only | --download-hip] [--hip-only] [--skip-inkling] [--dry-run | --apply [--yes]]".into())
        }
    }
    if opts.managed_only&&opts.offline{return Err("Choose either offline or managed-only".into())}
    let apply=opts.apply&&!dry;
    opts.apply=false;
    let plan=run(&opts,Progress::default())?;
    println!("{}",serde_json::to_string_pretty(&plan)?);
    if apply{
        if !opts.confirm{
            eprintln!("Apply this plan? Type yes to confirm.");
            let mut answer=String::new();
            std::io::stdin().read_line(&mut answer)?;
            if answer.trim()!="yes"{return Err("Cancelled".into())}
        }
        opts.amd_sha256=plan["amd"]["sha256"].as_str().map(str::to_owned);
        opts.apply=true;
        run(&opts,Progress::default())?;
        println!("Setup complete. Run omega-hip.exe doctor.");
    }
    Ok(())
}
pub fn route(app:Router,addr:SocketAddr,c:Arc<control::Control>)->Router{
    let progress=Progress::new(std::sync::Mutex::new("idle"));
    let observe=progress.clone();
    app.route("/api/system/setup/progress",get(move |headers:axum::http::HeaderMap|{
        let observe=observe.clone();
        async move{
            if !control::allowed(&headers,addr){return error(StatusCode::FORBIDDEN,"Local origin required")}
            ([(axum::http::header::CACHE_CONTROL,"no-store")],Json(json!({"stage":*observe.lock().unwrap()}))).into_response()
        }
    })).route("/api/system/setup",post(move |headers:axum::http::HeaderMap,Json(opts):Json<Options>|{
        let c=c.clone();
        let progress=progress.clone();
        async move{
            if !control::allowed(&headers,addr){return error(StatusCode::FORBIDDEN,"Local origin required")}
            if (opts.apply&&!opts.confirm)||opts.validate().is_err(){return error(StatusCode::BAD_REQUEST,"Confirm setup")}
            let Ok(lock)=c.workload.clone().try_write_owned() else{return error(StatusCode::CONFLICT,"Worker busy")};
            let Ok(manager)=c.manager.clone().try_lock_owned() else{return error(StatusCode::CONFLICT,"Router busy")};
            match tokio::task::spawn_blocking(move||{let _hold=(lock,manager);
                *progress.lock().unwrap()="inspect";
                let result=run(&opts,progress.clone());
                *progress.lock().unwrap()="idle";
                result}).await{
                Ok(Ok(v))=>Json(v).into_response(),
                Ok(Err(e))=>error(StatusCode::BAD_REQUEST,e),
                _=>error(StatusCode::INTERNAL_SERVER_ERROR,IO)
            }
        }
    }))
}
#[cfg(test)]
mod tests;
