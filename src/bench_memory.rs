//! Sample only this worker's dedicated bytes, across its GPU process memory instances.
use std::{ptr::{null,null_mut},sync::mpsc, time::Duration};
use windows_sys::Win32::System::Performance::*;

struct Query(PDH_HQUERY);
impl Drop for Query {
    fn drop(&mut self) {
        unsafe { PdhCloseQuery(self.0); }
    }
}

fn sample(counter: PDH_HCOUNTER, prefix: &[u16]) -> Option<i64> {
    let (mut bytes,mut count)=(0,0);
    // PDH returns both its item array and NUL-terminated names in this same buffer.
    unsafe {
        if PdhGetFormattedCounterArrayW(counter,PDH_FMT_LARGE,&mut bytes,&mut count,null_mut())!=PDH_MORE_DATA{return None}
        let mut data=vec![0u64;(bytes as usize).div_ceil(8)];
        let ptr=data.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        if PdhGetFormattedCounterArrayW(counter,PDH_FMT_LARGE,&mut bytes,&mut count,ptr)!=0{return None}
        let mut sum=0;
        for i in 0..count as usize {
            let item=&*ptr.add(i);
            if item.FmtValue.CStatus<=1 && !item.szName.is_null()
                && prefix.iter().enumerate().all(|(j,c)|*item.szName.add(j)==*c) {
                sum+=item.FmtValue.Anonymous.largeValue.max(0);
            }
        }
        (sum>0).then_some(sum)
    }
}

pub fn monitor(stop:mpsc::Receiver<()>) -> Option<f64> {
    measure(Some(stop))
}
pub fn current()->Option<f64>{measure(None)}
fn measure(stop:Option<mpsc::Receiver<()>>)->Option<f64>{
    let mut raw=null_mut();
    if unsafe { PdhOpenQueryW(null(),0,&mut raw) }!=0 {return None}
    let query=Query(raw);
    let mut counter=null_mut();
    let path:Vec<_>=r"\GPU Process Memory(*)\Dedicated Usage".encode_utf16().chain([0]).collect();
    if unsafe { PdhAddEnglishCounterW(query.0,path.as_ptr(),0,&mut counter) }!=0{return None}
    let prefix:Vec<_>=format!("pid_{}_",std::process::id()).encode_utf16().collect();
    let mut peak=None;
    loop {
        if unsafe { PdhCollectQueryData(query.0) }==0 {
            peak=peak.max(sample(counter,&prefix));
        }
        let Some(ref stop)=stop else{break};
        if !matches!(stop.recv_timeout(Duration::from_millis(100)),Err(mpsc::RecvTimeoutError::Timeout)){break}
    }
    peak.map(|bytes|bytes as f64/1048576.)
}
