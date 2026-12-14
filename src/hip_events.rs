use super::{Free, Library, Result, c_void, ptr, status};
use std::{cell::RefCell, collections::BTreeMap, time::Instant};

pub(crate) struct BatchProfile {
    events: RefCell<Vec<Events<1>>>,
    names: RefCell<Vec<&'static str>>,
}

impl BatchProfile {
    pub(super) fn new() -> Self {
        Self { events: Default::default(), names: Default::default() }
    }

    pub(super) fn start(&self, lib: &Library, capacity: usize) -> Result<()> {
        let mut events = self.events.borrow_mut();
        while events.len() < capacity {
            events.push(Events::new(lib)?);
        }
        self.names.borrow_mut().clear();
        events[0].mark(0)
    }

    pub(crate) fn mark(&self, stage: &'static str) -> Result<()> {
        let mut names = self.names.borrow_mut();
        let events = self.events.borrow();
        events.get(names.len()+1).ok_or("insufficient batch profile markers")?.mark(0)?;
        names.push(stage);
        Ok(())
    }

    // The existing blocking output copy has already passed the last marker.
    pub(crate) fn report(&self, start: Instant, pos: usize, width: usize) -> Result<()> {
        return self.report_named("D3_BATCH_PROFILE",start,pos,width);
    }
    pub(super) fn report_named(&self,label:&str,start:Instant,pos:usize,width:usize)->Result<()> {
        let wall_ms = start.elapsed().as_secs_f64()*1000.;
        let events = self.events.borrow();
        let mut stages = BTreeMap::<&str, f64>::new();
        let names = self.names.borrow();
        for (i, name) in names.iter().enumerate() {
            let mut ms = 0.;
            unsafe { status("batch stream interval", (events[i].elapsed)(&mut ms, events[i].handle(0), events[i+1].handle(0)))?; }
            *stages.entry(name).or_default() += f64::from(ms);
        }
        eprintln!("{label} {}", serde_json::json!({"position":pos,"width":width,
            "intervals":names.len(),"wall_to_result_ms":wall_ms,"stage_stream_ms":stages}));
        Ok(())
    }
}

pub(super) struct Events<const N: usize = 2> {
    handles: [*mut c_void; N],
    destroy: Free,
    record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    wait: Free,
    elapsed: unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
}

impl<const N: usize> Events<N> {
    pub(super) fn new(lib: &Library) -> Result<Self> {
        Self::with_flags(lib, 0)
    }

    pub(super) fn with_flags(lib: &Library, flags: u32) -> Result<Self> {
        unsafe {
            let create = lib.get::<unsafe extern "C" fn(*mut *mut c_void, u32) -> i32>(b"hipEventCreateWithFlags")?;
            let mut timer = Self {
                handles: [ptr::null_mut(); N],
                destroy: *lib.get(b"hipEventDestroy")?,
                record: *lib.get(b"hipEventRecord")?,
                wait: *lib.get(b"hipEventSynchronize")?,
                elapsed: *lib.get(b"hipEventElapsedTime")?,
            };
            for handle in &mut timer.handles {
                status("create decode event", create(handle,flags))?;
            }
            Ok(timer)
        }
    }

    pub(super) fn handle(&self, index: usize) -> *mut c_void { self.handles[index] }

    pub(super) fn mark(&self, index: usize) -> Result<()> {
        unsafe { status("record decode marker", (self.record)(self.handles[index], ptr::null_mut())) }
    }

    // Read only after the result copy on this stream has completed.
    pub(super) fn interval(&self, index: usize) -> Result<f64> {
        self.between(index, index + 1)
    }
    pub(super) fn between(&self, start: usize, end: usize) -> Result<f64> {
        let mut ms = 0.;
        unsafe { status("read decode interval", (self.elapsed)(&mut ms, self.handles[start], self.handles[end]))?; }
        Ok(f64::from(ms))
    }

    pub(super) fn start(&self) -> Result<()> {
        unsafe { status("record decode start", (self.record)(self.handles[0], ptr::null_mut())) }
    }

    pub(super) fn finish(&self) -> Result<f64> {
        let mut ms = 0.;
        unsafe {
            status("record decode end", (self.record)(self.handles[1], ptr::null_mut()))?;
            status("wait for diagnostic event", (self.wait)(self.handles[1]))?;
            status("decode GPU elapsed time", (self.elapsed)(&mut ms, self.handles[0], self.handles[1]))?;
        }
        Ok(f64::from(ms))
    }
}

impl<const N: usize> Drop for Events<N> {
    fn drop(&mut self) {
        for &handle in &self.handles {
            if !handle.is_null() {
                unsafe { (self.destroy)(handle); }
            }
        }
    }
}
