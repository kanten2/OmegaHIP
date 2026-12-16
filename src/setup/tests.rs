use super::*;
use std::io::Write;
fn fixture()->Temp{Temp::new(&std::env::temp_dir()).unwrap()}
#[test]
fn local_dry_run_apply_and_conflict(){
    let temp=fixture();
    let source=temp.0.join("sdk");
    fs::create_dir(&source).unwrap();
    let mut pe=vec![0u8;512];
    pe[0..2].copy_from_slice(b"MZ");
    pe[60]=64;
    pe[64..66].copy_from_slice(b"PE");
    pe[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
    pe[88..90].copy_from_slice(&0x20bu16.to_le_bytes());
    for name in ["amdhip64_7.dll","amd_comgr.dll","rocm_kpack.dll"]{
        fs::write(source.join(name),&pe).unwrap();
    }
    let check=|apply|execute(&temp.0,&Options{offline:true,apply,..Default::default()},vec![source.clone()]);
    let bin=temp.0.join("runtime/bin");
    assert_eq!(check(false).unwrap()["hip_found"],true);
    assert!(!bin.exists());
    fs::create_dir_all(&bin).unwrap();
    let conflict=bin.join("rocm_kpack.dll");
    fs::write(&conflict,b"keep").unwrap();
    assert_eq!(check(true),Err(CONFLICT));
    assert_eq!(fs::read(&conflict).unwrap(),b"keep");
    assert!(!bin.join("amd_comgr.dll").exists());
    fs::remove_file(&conflict).unwrap();
    check(true).unwrap();
    assert_eq!(check(true).unwrap()["files"],json!([]));
    assert!(managed(true).iter().all(|(name,_)|*name!="nvfp4_hip.dll"));
}
#[test]
fn pinned_archive_http_and_tamper(){
    let root=fixture();
    let dir=root.0.join(manifest::PREFIX);
    fs::create_dir_all(&dir).unwrap();
    let dll=b"abc";
    let hash="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(sha(dll).unwrap(),hash);
    fs::write(dir.join("llama.dll"),dll).unwrap();
    let zip=root.0.join("mock.zip");
    assert!(Command::new(local::system().join("tar.exe")).current_dir(&root.0)
        .arg("-caf").arg(&zip).arg(format!("{}llama.dll",manifest::PREFIX)).status().unwrap().success());
    let bin=root.0.join("bin");
    let run=|archive_ok:bool,file_ok:bool|->Result<()>{
        let temp=Temp::new(&root.0)?;
        let bytes=fs::read(&zip).unwrap();
        let archive=sha(&bytes)?;
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url=format!("http://{}/mock.zip",listener.local_addr().unwrap());
        let task=std::thread::spawn(move||{
            let (mut s,_)=listener.accept().unwrap();
            let _=s.read(&mut [0;4096]).unwrap();
            write!(s,"HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",bytes.len()).unwrap();
            s.write_all(&bytes).unwrap();
        });
        let result=download(&temp.0,&url,if archive_ok{&archive}else{"bad"},
            &[("llama.dll",if file_ok{hash}else{"bad"})]);
        task.join().unwrap();
        result?;
        publish(&temp.0,&bin,&["llama.dll".into()])
    };
    assert_eq!(run(false,true),Err(HASH));
    assert_eq!(run(true,false),Err(HASH));
    assert!(!bin.exists());
    run(true,true).unwrap();
    assert_eq!(fs::read(bin.join("llama.dll")).unwrap(),dll);
}
