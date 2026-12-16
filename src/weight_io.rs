//! Independent handles avoid races on Windows' shared seek cursor. Workers
//! write directly to disjoint slices of the current pinned staging slot.
use std::{fs::OpenOptions,io::{self,Read,Seek,SeekFrom},os::windows::fs::OpenOptionsExt,path::Path};

pub fn fast()->bool{std::env::var("OMEGA_FAST_LOAD").as_deref()!=Ok("0")}

type Result<T>=std::result::Result<T,Box<dyn std::error::Error>>;

// Keep staging memory bounded by the caller's two pinned slots. The caller
// waits for the corresponding HIP event before granting exclusive access.
// The scope joins every reader even if the file is truncated or a copy fails.
pub fn pipeline<'a,T>(path:&Path,offset:u64,len:usize,
    body:impl FnOnce(&mut dyn FnMut(&'a mut [u8])->io::Result<()>)->Result<T>)->Result<T>{
    let parallel=fast();
    let open=||OpenOptions::new().read(true).share_mode(1)
        .custom_flags(if parallel{0}else{0x0800_0000}).open(path);
    if !parallel || len<64<<20{
        let mut file=open()?;
        file.seek(SeekFrom::Start(offset))?;
        return body(&mut |buf|file.read_exact(buf));
    }
    std::thread::scope(|scope|{
        use std::sync::mpsc::sync_channel;
        const N:usize=4;
        let mut senders=Vec::new();
        let (done,results)=sync_channel(N);
        for _ in 0..N{
            let mut file=open()?;
            let (tx,rx)=sync_channel::<(u64,&'a mut [u8])>(1);
            let done=done.clone();
            std::thread::Builder::new().spawn_scoped(scope,move||{
                for (pos,buf) in rx{
                    let r=file.seek(SeekFrom::Start(pos)).and_then(|_|file.read_exact(buf));
                    if done.send(r).is_err(){break}
                }
            })?;
            senders.push(tx);
        }
        drop(done);
        let mut start=offset;
        body(&mut |slot|{
            if slot.is_empty(){return Ok(())}
            let size=slot.len().div_ceil(N);
            let parts=slot.len().div_ceil(size);
            for (tx,buf) in senders.iter().zip(slot.chunks_mut(size)){
                let len=buf.len();
                tx.send((start,buf)).map_err(|_|io::Error::other("reader stopped"))?;
                start+=len as u64;
            }
            for _ in 0..parts{
                results.recv().map_err(io::Error::other)??;
            }
            Ok(())
        })
    })
}

#[test]
fn parallel_reader_preserves_offsets_tail_and_eof(){
    let path=std::env::temp_dir().join(format!("omega-read-{}",std::process::id()));
    let data:Vec<u8>=(0..4099).map(|n|(n%251) as u8).collect();
    std::fs::write(&path,&data).unwrap();
    let mut a=[0;4089];
    let mut b=[0;3];
    pipeline(&path,7,64<<20,|fill|{fill(&mut a)?;fill(&mut b)?;Ok(())}).unwrap();
    assert_eq!(a,data[7..4096]);
    assert_eq!(b,data[4096..]);
    assert!(pipeline(&path,4098,64<<20,|fill|{fill(&mut b)?;Ok(())}).is_err());
    std::fs::remove_file(path).unwrap();
}
