use super::{Library, Result, Runtime, KernelModule, c_void, ptr, status, hip_events::Events};
use std::{cell::RefCell, collections::BTreeMap, time::Instant};

thread_local! {
    static ACTIVE: RefCell<Option<Sample>> = const { RefCell::new(None) };
}

type TimedLaunch = unsafe extern "C" fn(*mut c_void,u32,u32,u32,u32,u32,u32,usize,
    *mut c_void,*mut *mut c_void,*mut *mut c_void,*mut c_void,*mut c_void,u32) -> i32;

enum Sample {
    Count(usize),
    Span { events: Events, expected: usize, seen: usize },
    Timed { timed: TimedLaunch, events: Vec<Events>, labels: Vec<&'static str> },
}

pub(crate) fn decode_launch_profile_enabled() -> Result<bool> {
    match std::env::var("INKLING_DECODE_LAUNCH_PROFILE").as_deref() {
        Ok("1" | "device" | "span") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err("INKLING_DECODE_LAUNCH_PROFILE expects 0, 1, device or span".into()),
    }
}

fn span_submit<T>(events: &Events, expected: usize, seen: &mut usize, submit: impl FnOnce() -> Result<T>) -> Result<T> {
    if *seen == 0 { events.mark(0)?; }
    let value = submit()?;
    *seen += 1;
    if *seen == expected { events.mark(1)?; }
    Ok(value)
}

pub(super) fn launch<T>(label: &'static str, submit: impl FnOnce() -> Result<T>) -> Result<T> {
    ACTIVE.with_borrow_mut(|state| match state {
        None => submit(),
        Some(Sample::Count(n)) => { *n += 1; submit() }
        Some(Sample::Span { events, expected, seen }) => span_submit(events,*expected,seen,submit),
        Some(Sample::Timed { events, labels, .. }) => {
            let pair = events.get(labels.len()).ok_or("decode launch count increased since warm-up")?;
            pair.mark(0)?;
            let value = submit()?;
            pair.mark(1)?;
            labels.push(label);
            Ok(value)
        }
    })
}

pub(super) fn module(kernel: &KernelModule, label: &'static str, grid: [u32; 2],
    block: u32, shared: u32, args: &mut [*mut c_void]) -> Result<()> {
    ACTIVE.with_borrow_mut(|state| {
        let submit = |args: &mut [*mut c_void]| unsafe {
            status(label,(kernel.launch)(kernel.kernel,grid[0],grid[1],1,block,1,1,shared,
                super::step_graph::stream(),args.as_mut_ptr(),ptr::null_mut()))
        };
        match state {
            Some(Sample::Timed { timed, events, labels }) => {
                let pair = events.get(labels.len()).ok_or("decode launch count increased since warm-up")?;
                let global_x = grid[0].checked_mul(block).ok_or("HIP grid overflow")?;
                unsafe { status(label,timed(kernel.kernel,global_x,grid[1],1,block,1,1,shared as usize,
                    ptr::null_mut(),args.as_mut_ptr(),ptr::null_mut(),pair.handle(0),pair.handle(1),0))?; }
                labels.push(label);
                return Ok(());
            }
            Some(Sample::Span {events,expected,seen}) => return span_submit(events,*expected,seen,||submit(args)),
            Some(Sample::Count(n)) => *n += 1,
            None => {}
        }
        submit(args)
    })
}

pub(crate) struct DecodeTrace {
    started: Instant,
}

impl Runtime {
    pub(crate) fn begin_launch_trace(&self, count: Option<usize>) -> Result<DecodeTrace> {
        fn pairs(lib: &Library, n: usize) -> Result<Vec<Events>> {
            // A subsequent blocking result copy provides system visibility. The
            // device-scope diagnostic need not flush caches for every event.
            let flags = if std::env::var("INKLING_DECODE_LAUNCH_PROFILE").as_deref()==Ok("device") {
                0x2000_0000 // hipEventDisableSystemFence
            } else { 0 };
            (0..n).map(|_| Events::with_flags(lib,flags)).collect()
        }
        let sample = match count {
            None => Sample::Count(0),
            Some(n) if std::env::var("INKLING_DECODE_LAUNCH_PROFILE").as_deref()==Ok("span") =>
                Sample::Span {events:Events::new(&self._hip)?,expected:n,seen:0},
            Some(n) => Sample::Timed { timed: unsafe { *self._hip.get(b"hipExtModuleLaunchKernel")? }, events: pairs(&self._hip, n)?, labels: Vec::with_capacity(n) },
        };
        ACTIVE.set(Some(sample));
        Ok(DecodeTrace { started: Instant::now() })
    }
}

impl DecodeTrace {
    pub(crate) fn finish(self) -> Result<usize> {
        let host_ms = self.started.elapsed().as_secs_f64() * 1000.;
        match ACTIVE.take().ok_or("missing decode launch trace")? {
            Sample::Count(n) => Ok(n),
            Sample::Span {events,expected,seen} => {
                if seen!=expected {return Err("launch count changed during span sample".into());}
                let stream_ms=events.interval(0)?;
                eprintln!("DECODE_LAUNCH_PROFILE {}",serde_json::json!({
                    "step":8,"count":seen,"host_ms":host_ms,"stream_ms":stream_ms,
                    "host_minus_stream_ms":host_ms-stream_ms
                }));
                Ok(seen)
            }
            Sample::Timed { events, labels, .. } => {
                let mut groups = BTreeMap::new();
                let mut total = 0.;
                for (label, pair) in labels.iter().zip(&events) {
                    let elapsed = pair.interval(0)?;
                    let group = groups.entry(label).or_insert((0usize, 0., 0usize));
                    group.0 += 1;
                    group.1 += elapsed;
                    group.2 += usize::from(elapsed < 0.);
                    total += elapsed;
                }
                eprintln!("DECODE_LAUNCH_PROFILE {}", serde_json::json!({
                    "step": 8, "count": labels.len(), "host_ms": host_ms, "event_ms": total,
                    "host_minus_events_ms": host_ms - total, "kernels_count_ms_negative": groups
                }));
                Ok(labels.len())
            }
        }
    }
}

impl Drop for DecodeTrace {
    fn drop(&mut self) { ACTIVE.take(); }
}
