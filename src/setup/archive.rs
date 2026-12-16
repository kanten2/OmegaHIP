//! Strict ZIP subset for pinned Windows packages. Reject ambiguous metadata
//! before asking system tar for a member's bytes. No member chooses a disk path.
use super::{Result,ZIP};
use std::collections::HashMap;

fn word(data:&[u8],pos:usize)->Result<usize>{
    Ok(u16::from_le_bytes(data.get(pos..pos+2).ok_or(ZIP)?.try_into().unwrap()) as usize)
}
fn dword(data:&[u8],pos:usize)->Result<usize>{
    Ok(u32::from_le_bytes(data.get(pos..pos+4).ok_or(ZIP)?.try_into().unwrap()) as usize)
}

pub fn inspect(data:&[u8])->Result<HashMap<String,usize>>{
    let end=data.len().checked_sub(22).ok_or(ZIP)?;
    let count=word(data,end+10)?;
    let directory=dword(data,end+16)?;
    if dword(data,end)?!=0x06054b50 || dword(data,end+4)?!=0 || word(data,end+20)?!=0 ||
        !(1..=4096).contains(&count) || word(data,end+8)?!=count || directory+dword(data,end+12)?!=end {
        return Err(ZIP)
    }
    let mut pos=directory;
    let mut entries=HashMap::new();
    let mut names=std::collections::HashSet::new();
    let mut spans=Vec::new();
    for _ in 0..count{
        if dword(data,pos)?!=0x02014b50{return Err(ZIP)}
        let len=word(data,pos+28)?;
        let flags=word(data,pos+8)?;
        let packed=dword(data,pos+20)?;
        let size=dword(data,pos+24)?;
        let attributes=dword(data,pos+38)?;
        let offset=dword(data,pos+42)?;
        if !(1..=1024).contains(&len) || word(data,pos+30)?!=0 || word(data,pos+32)?!=0 ||
            word(data,pos+34)?!=0 || flags & !0x800 != 0 || !matches!(word(data,pos+10)?,0|8) ||
            !matches!(attributes>>28,0|8) || attributes & 0x410 != 0 || size>128*1024*1024 {
            return Err(ZIP)
        }
        let path=data.get(pos+46..pos+46+len).ok_or(ZIP)?;
        let name=std::str::from_utf8(path).map_err(|_|ZIP)?;
        if !name.is_ascii() || name.contains(['\\',':']) || name.bytes().any(|c|c.is_ascii_control()) ||
            name.split('/').any(|s|s.is_empty() || s.ends_with(['.',' '])) ||
            !names.insert(name.to_ascii_lowercase()){
            return Err(ZIP)
        }
        // Require a single unambiguous local header with the same name, flags,
        // method, CRC and lengths. Disallow descriptors, ZIP64 and extra fields.
        if dword(data,offset)?!=0x04034b50 || word(data,offset+26)?!=len || word(data,offset+28)?!=0 ||
            data.get(offset+30..offset+30+len)!=Some(path) ||
            data.get(offset+6..offset+26)!=data.get(pos+8..pos+28) {
            return Err(ZIP)
        }
        spans.push((offset,offset+30+len+packed));
        entries.insert(name.to_owned(),size);
        pos+=46+len;
    }
    spans.sort_unstable();
    let mut at=0;
    for (begin,finish) in spans{
        if begin!=at{return Err(ZIP)}
        at=finish;
    }
    if at!=directory || pos!=end{return Err(ZIP)}
    Ok(entries)
}
