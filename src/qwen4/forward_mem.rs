//! Optional snapshots for the Windows PLE benchmark. Disk counters include
//! all activity on the volume. Page faults include both soft and hard faults.
use std::{fs::{File,OpenOptions}, os::windows::{io::AsRawHandle,fs::OpenOptionsExt},
          ffi::c_void,path::{Path,Component,Prefix}};
use serde_json::{Value,json};

#[repr(C)]
#[derive(Default)]
pub(crate) struct Counters {
    pub size:u32, pub faults:u32, peak:usize, working:usize, quotas:[usize;4],
    pagefile:usize, peak_pagefile:usize, private:usize,
}

#[link(name="kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess()->*mut c_void;
    fn K32GetProcessMemoryInfo(process:*mut c_void, counters:*mut Counters, size:u32)->i32;
    fn DeviceIoControl(handle:*mut c_void,code:u32,input:*const c_void,n:u32,
        output:*mut c_void,capacity:u32,actual:*mut u32,async_ptr:*mut c_void)->i32;
}

pub(super) fn volume(path:&Path)->std::io::Result<File>{
    let absolute=path.canonicalize()?;
    let drive=match absolute.components().next(){
        Some(Component::Prefix(p))=>match p.kind(){
            Prefix::Disk(d)|Prefix::VerbatimDisk(d)=>d,
            _=>return Err(std::io::Error::other("need local PLE volume")),
        },
        _=>return Err(std::io::Error::other("missing drive")),
    };
    OpenOptions::new().access_mode(0).read(true).open(format!(r"\\.\{}:",drive as char))
}

pub(super) fn sample(disk:&File)->std::io::Result<Value>{
    let mut c=Counters::default();
    let size=size_of::<Counters>() as u32;
    c.size=size;
    let mut perf=[0u64;32];
    let mut actual=0;
    // IOCTL_DISK_PERFORMANCE returns DISK_PERFORMANCE starting with
    // BytesRead, BytesWritten, ReadTime (100ns), WriteTime, IdleTime, ReadCount.
    // Both buffers stay live until the synchronous calls return.
    unsafe {
        if K32GetProcessMemoryInfo(GetCurrentProcess(),&mut c,size)==0 ||
           DeviceIoControl(disk.as_raw_handle(),0x70020,std::ptr::null(),0,
             perf.as_mut_ptr().cast(),size_of_val(&perf) as u32,&mut actual,std::ptr::null_mut())==0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    if actual<48 {return Err(std::io::Error::other("missing disk counters"))}
    Ok(json!({"read_bytes":perf[0],"read_time_100ns":perf[2],"reads":perf[5] as u32,
              "faults":c.faults,"working":c.working,"private":c.private}))
}
