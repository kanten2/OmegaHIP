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
    let check=|apply|execute(&temp.0,&Options{offline:true,apply,..Default::default()},vec![source.clone()],Progress::default());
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
    assert!(managed(true).iter().all(|(name,..)|*name!="nvfp4_hip.dll"));
}
// Stored members with the known CRC32 of "abc". No host tar metadata.
fn fixture_zip(members:&[(&str,u32)])->Vec<u8>{
    let mut data=Vec::new();
    let mut table=Vec::new();
    for &(name,attr) in members{
        let offset=data.len() as u32;
        let mut header=[0u8;30];
        header[..4].copy_from_slice(&0x04034b50u32.to_le_bytes());
        header[4]=20;
        header[14..18].copy_from_slice(&0x352441c2u32.to_le_bytes());
        header[18]=3;
        header[22]=3;
        header[26]=name.len() as u8;
        data.extend(header);
        data.extend(name.as_bytes());
        data.extend(b"abc");
        table.extend(0x02014b50u32.to_le_bytes());
        table.extend([20,3]);
        table.extend(&header[4..28]);
        table.extend([0;8]);
        table.extend(attr.to_le_bytes());
        table.extend(offset.to_le_bytes());
        table.extend(name.as_bytes());
    }
    let start=data.len() as u32;
    data.extend(&table);
    data.extend(0x06054b50u32.to_le_bytes());
    data.extend([0;4]);
    data.extend((members.len() as u16).to_le_bytes().repeat(2));
    data.extend((table.len() as u32).to_le_bytes());
    data.extend(start.to_le_bytes());
    data.extend([0;2]);
    data
}
#[test]
fn pinned_archive_http_and_tamper(){
    let root=fixture();
    let hash="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(sha(b"abc").unwrap(),hash);
    let bin=root.0.join("bin");
    let run=|mutation:&str|->Result<()>{
        let temp=Temp::new(&root.0)?;
        let extra=match mutation{
            "traversal"=>("../evil.dll",0),
            "symlink"=>("bin/other.dll",0xa1ff0000),
            "duplicate"=>("bin/AMD.dll",0),
            _=>("bin/other.dll",0)
        };
        let bytes=fixture_zip(&[("bin/amd.dll",0x81b60000),extra]);
        let size=bytes.len() as u64;
        let archive=sha(&bytes)?;
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url=format!("http://{}/mock.whl",listener.local_addr().unwrap());
        let task=std::thread::spawn(move||{
            let (mut s,_)=listener.accept().unwrap();
            let _=s.read(&mut [0;4096]).unwrap();
            write!(s,"HTTP/1.1 200 OK
Content-Length: {}
Connection: close

",bytes.len()).unwrap();
            s.write_all(&bytes).unwrap();
        });
        let result=download(&temp.0,&Package{url:&url,hash:if mutation=="archive"{"bad"}else{&archive},
            bytes:size,prefix:"bin/",follow:false,
            files:&[("amd.dll",if mutation=="dll"{"bad"}else{hash},if mutation=="size"{2}else{3})]},
            &Progress::default());
        task.join().unwrap();
        result?;
        publish(&temp.0,&bin,&["amd.dll".into()])
    };
    for (case,error) in [("archive",HASH),("dll",HASH),("traversal",ZIP),("symlink",ZIP),("duplicate",ZIP),("size",ZIP)]{
        assert_eq!(run(case),Err(error),"{case}");
        assert_eq!(fs::read_dir(&root.0).unwrap().count(),0);
    }
    run("valid").unwrap();
    assert_eq!(fs::read(bin.join("amd.dll")).unwrap(),b"abc");
    assert_eq!(fs::read_dir(&bin).unwrap().count(),1);
}
