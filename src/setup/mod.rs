//! Explicit, pinned setup for the portable Windows distribution.
mod local;
mod manifest;
use super::*;
use std::{fs,path::{Path,PathBuf},process::Command,os::windows::{process::CommandExt,fs::OpenOptionsExt}};
use std::io::Read;
type Result<T>=std::result::Result<T,&'static str>;
const GUIDE:&str="Install AMD HIP SDK for Windows https://rocm.docs.amd.com/projects/install-on-windows/en/latest/ or set HIP_PATH. Need amdhip64_7.dll (or _6 / unversioned), amd_comgr.dll, rocm_kpack.dll and matching dependencies.";
const CONFLICT:&str="Different DLL already present. Back up runtime/bin and use a clean folder.";
const IO:&str="Cannot stage files. Check free space, permissions and file locks.";
const HASH:&str="SHA-256 mismatch. Nothing installed. Check the pinned v0.2.3 release.";
const NET:&str="Download failed. Check HTTPS access to GitHub or use manual placement.";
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
fn managed(skip:bool)->Vec<(&'static str,&'static str)>{
    let cpu=if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("bmi2"){
        "ggml-cpu-haswell.dll"
    }else if is_x86_feature_detected!("sse4.2"){"ggml-cpu-sse42.dll"}else{"ggml-cpu-x64.dll"};
    manifest::DLLS.iter().copied().filter(|(n,_)|(!skip||*n!="nvfp4_hip.dll")&&(!n.starts_with("ggml-cpu-")||*n==cpu)).collect()
}
fn download(stage:&Path,url:&str,expected:&str,files:&[(&str,&str)])->Result<()>{
    let archive=stage.join("bundle.zip");
    let mut curl=Command::new(local::system().join("curl.exe"));
    curl.creation_flags(0x08000000).arg("-q");
    #[cfg(not(test))]
    curl.args(["--proto","=https","--proto-redir","=https"]);
    let response=curl.args(["-fsSL","--max-time","240","--max-filesize","152456480","--output"]).arg(&archive)
        .arg(url).output().map_err(|_|NET)?;
    if !response.status.success(){return Err(NET)}
    // Deny writes and deletion from verification until the last extraction.
    let mut file=fs::OpenOptions::new().read(true).share_mode(1).open(&archive).map_err(|_|IO)?;
    let mut bytes=Vec::new();
    file.read_to_end(&mut bytes).map_err(|_|IO)?;
    if sha(&bytes)?!=expected{return Err(HASH)}
    drop(bytes);
    for (name,hash) in files{
        let output=Command::new(local::system().join("tar.exe")).creation_flags(0x08000000)
            .arg("-xOf").arg(&archive).arg(format!("{}{name}",manifest::PREFIX)).output().map_err(|_|ZIP)?;
        if !output.status.success(){return Err(ZIP)}
        if sha(&output.stdout)?!=*hash{return Err(HASH)}
        fs::write(stage.join(name),output.stdout).map_err(|_|IO)?;
    }
    Ok(())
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
pub struct Options{offline:bool,skip_inkling:bool,apply:bool,confirm:bool,managed_only:bool}
fn execute(root:&Path,opts:&Options,dirs:Vec<PathBuf>)->Result<Value>{
    let runtime=root.join("runtime");
    let bin=runtime.join("bin");
    if !local::disk(&bin){return Err("Use a local, non-redirected portable directory.")}
    let local=if opts.managed_only{None}else{local::detect([vec![bin.clone()],dirs].concat())};
    let mut names=local.as_ref().map(|(_,n)|n.clone()).unwrap_or_default();
    let files=if opts.offline{vec![]}else{managed(opts.skip_inkling)};
    names.extend(files.iter().map(|(name,_)|name.to_string()));
    let need=local.is_none()&&!opts.managed_only;
    let mut conflicts=vec![];
    let mut pending=vec![];
    for name in &names{
        let dest=bin.join(name);
        if !local::disk(&dest){return Err(CONFLICT)}
        if !dest.exists(){pending.push(name.clone());continue}
        let expected=match files.iter().find(|(n,_)|*n==name){
            Some((_,hash))=>hash.to_string(),
            None=>digest(&local.as_ref().ok_or(GUIDE)?.0.join(name))?
        };
        if digest(&dest)?!=expected{conflicts.push(name.clone())}
    }
    if opts.apply{
        if need{return Err(GUIDE)}
        if !conflicts.is_empty(){return Err(CONFLICT)}
        if !pending.is_empty(){
            fs::create_dir_all(&runtime).map_err(|_|IO)?;
            let stage=Temp::new(&runtime)?;
            if let Some((dir,source))=&local{
                for n in source{
                    fs::copy(dir.join(n),stage.0.join(n)).map_err(|_|IO)?;
                    if digest(&dir.join(n))?!=digest(&stage.0.join(n))?{return Err(HASH)}
                }
            }
            if files.iter().any(|(name,_)|pending.iter().any(|n|n.as_str()==*name)){
                download(&stage.0,manifest::URL,manifest::SHA,&files)?;
            }else{names.retain(|n|!files.iter().any(|(m,_)|*m==n));}
            publish(&stage.0,&bin,&names)?;
        }
    }
    Ok(json!({"hip_found":local.is_some(),"guide":need.then_some(GUIDE),"conflicts":conflicts,
        "sdk_url":need.then_some("https://rocm.docs.amd.com/projects/install-on-windows/en/latest/"),
        "files":pending,"applied":opts.apply,"url":(!opts.offline).then_some(manifest::URL),
        "target":"runtime/bin","build":"gfx1100 (other GPUs experimental)"}))
}
fn run(opts:&Options)->Result<Value>{
    let exe=std::env::current_exe().map_err(|_|IO)?;
    execute(exe.parent().ok_or(IO)?,opts,local::candidates())
}
pub fn cli()->std::result::Result<(),Box<dyn Error>>{
    let mut opts=Options::default();
    let mut dry=false;
    for key in std::env::args().skip(2){
        match key.as_str(){
            "--detect-hip"|"--offline"=>opts.offline=true,
            "--dry-run"=>dry=true,"--apply"=>opts.apply=true,"--yes"=>opts.confirm=true,
            "--skip-inkling"=>opts.skip_inkling=true,"--managed-only"=>opts.managed_only=true,
            _=>return Err("setup [--detect-hip | --offline | --managed-only] [--skip-inkling] [--dry-run | --apply [--yes]]".into())
        }
    }
    if opts.managed_only&&opts.offline{return Err("Choose either offline or managed-only".into())}
    let apply=opts.apply&&!dry;
    opts.apply=false;
    let plan=run(&opts)?;
    println!("{}",serde_json::to_string_pretty(&plan)?);
    if apply{
        if !opts.confirm{
            eprintln!("Apply this plan? Type yes to confirm.");
            let mut answer=String::new();
            std::io::stdin().read_line(&mut answer)?;
            if answer.trim()!="yes"{return Err("Cancelled".into())}
        }
        opts.apply=true;
        run(&opts)?;
        println!("Setup complete. Run omega-hip.exe doctor.");
    }
    Ok(())
}
pub fn route(app:Router,addr:SocketAddr,c:Arc<control::Control>)->Router{
    app.route("/api/system/setup",post(move |headers:axum::http::HeaderMap,Json(opts):Json<Options>|{
        let c=c.clone();
        async move{
            if !control::allowed(&headers,addr){return error(StatusCode::FORBIDDEN,"Local origin required")}
            if (opts.apply&&!opts.confirm)||(opts.offline&&opts.managed_only){return error(StatusCode::BAD_REQUEST,"Confirm setup")}
            let Ok(lock)=c.workload.clone().try_write_owned() else{return error(StatusCode::CONFLICT,"Worker busy")};
            let Ok(manager)=c.manager.clone().try_lock_owned() else{return error(StatusCode::CONFLICT,"Router busy")};
            match tokio::task::spawn_blocking(move||{let _hold=(lock,manager);run(&opts)}).await{
                Ok(Ok(v))=>Json(v).into_response(),
                Ok(Err(e))=>error(StatusCode::BAD_REQUEST,e),
                _=>error(StatusCode::INTERNAL_SERVER_ERROR,IO)
            }
        }
    }))
}
#[cfg(test)]
mod tests;
