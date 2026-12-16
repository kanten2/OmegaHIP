//! Inspect PE imports as data. Never execute code from discovery candidates.
use super::*;
use std::os::windows::fs::MetadataExt;

#[link(name="kernel32")]
unsafe extern "system" {
    fn GetDriveTypeW(root:*const u16)->u32;
    fn GetSystemDirectoryW(buf:*mut u16,size:u32)->u32;
}

pub fn system()->PathBuf {
    let mut buf=[0u16;512];
    let n=unsafe{GetSystemDirectoryW(buf.as_mut_ptr(),512)} as usize;
    assert!((1..512).contains(&n));
    PathBuf::from(String::from_utf16_lossy(&buf[..n]))
}

pub fn disk(path:&Path)->bool {
    let text=path.to_string_lossy();
    let Some(bytes)=text.as_bytes().get(..3) else{return false};
    if !bytes[0].is_ascii_alphabetic() || bytes[1]!=b':' || !matches!(bytes[2],b'\\'|b'/'){return false}
    let root=[bytes[0] as u16,58,92,0];
    if !matches!(unsafe{GetDriveTypeW(root.as_ptr())},2|3|6){return false}
    let mut dir=PathBuf::new();
    for part in path.components(){
        dir.push(part);
        if dir.has_root() && fs::symlink_metadata(&dir).is_ok_and(|s|s.file_attributes() & 0x400 !=0){return false}
    }
    true
}

pub fn candidates()->Vec<PathBuf>{
    let mut list=Vec::new();
    for var in ["HIP_PATH","ROCM_PATH"] {
        if let Some(v)=std::env::var_os(var){
            let dir=PathBuf::from(v);
            list.extend([dir.join("bin"),dir]);
        }
    }
    if let Some(p)=std::env::var_os("ProgramFiles"){
        let amd=PathBuf::from(p).join("AMD/ROCm");
        if disk(&amd){
            list.push(amd.join("bin"));
            let mut versions:Vec<_>=fs::read_dir(amd).into_iter().flatten().flatten().map(|s|s.path().join("bin")).collect();
            versions.sort();
            list.extend(versions.into_iter().rev());
        }
    }
    if let Some(v)=std::env::var_os("PATH"){list.extend(std::env::split_paths(&v))}
    list
}

fn imports(data:&[u8])->Option<Vec<String>>{
    let word=|i:usize|Some(u16::from_le_bytes(data.get(i..i+2)?.try_into().ok()?) as usize);
    let dword=|i:usize|Some(u32::from_le_bytes(data.get(i..i+4)?.try_into().ok()?) as usize);
    let pe=dword(60)?;
    if !data.starts_with(b"MZ") || dword(pe)?!=0x4550 || word(pe+4)?!=0x8664 || word(pe+24)?!=0x20b{return None}
    let table=pe+24+word(pe+20)?;
    let translate=|rva:usize|{
        for i in 0..word(pe+6)?.min(96){
            let s=table+i*40;
            let addr=dword(s+12)?;
            if (addr..addr+dword(s+16)?).contains(&rva){return Some(dword(s+20)?+rva-addr)}
        }
        None
    };
    let mut out=Vec::new();
    let start=dword(pe+24+120)?;
    if start==0{return Some(out)}
    let mut pos=translate(start)?;
    for _ in 0..1024{
        let name=dword(pos+12)?;
        if name==0{return Some(out)}
        let tail=data.get(translate(name)?..)?;
        let dll=std::str::from_utf8(&tail[..tail.iter().take(256).position(|c|*c==0)?]).ok()?.to_ascii_lowercase();
        if !dll.bytes().all(|c|c.is_ascii_alphanumeric()||b"._-".contains(&c)) || !dll.ends_with(".dll"){return None}
        out.push(dll);
        pos+=20;
    }
    None
}

pub const HIP:[&str;3]=["amdhip64_7.dll","amdhip64_6.dll","amdhip64.dll"];
pub fn detect(dirs:Vec<PathBuf>)->Option<(PathBuf,Vec<String>)>{
    dirs.into_iter().filter(|p|disk(p)).find_map(|dir|{
        let has=|name:&str|{let p=dir.join(name);disk(&p)&&p.is_file()};
        let hip=HIP.iter().find(|n|has(n))?;
        let mut list=vec![hip.to_string(),"amd_comgr.dll".into(),"rocm_kpack.dll".into()];
        let sys=system();
        let mut i=0;
        while i<list.len(){
            let name=&list[i];
            if !has(name) || list.len()>64{return None}
            for dep in imports(&fs::read(dir.join(name)).ok()?)?{
                if list.contains(&dep)||dep.starts_with("api-ms-")||dep.starts_with("ext-ms-")||sys.join(&dep).is_file(){continue}
                if !has(&dep) || dep.starts_with("ggml") || dep=="llama.dll" || dep=="nvfp4_hip.dll"{return None}
                list.push(dep);
            }
            i+=1;
        }
        Some((dir,list))
    })
}
