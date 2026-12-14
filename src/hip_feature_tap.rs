use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FeaturePoint {
    VisitInput(usize),
    OutputNorm,
}

// Device memory is token-major, then tap-major, with contiguous FP32 channels.
// The owned allocation follows committed feedback until its consumer releases it.
pub(crate) struct TargetFeatureTap {
    storage: Rc<Buffer>,
    points: Vec<FeaturePoint>,
    written: Vec<usize>,
    pub(crate) position: usize,
    rows: usize,
    width: usize,
    copy: unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, usize, usize, i32, *mut c_void) -> i32,
}

pub(crate) struct TargetFeedback {
    tap: TargetFeatureTap,
    pub(crate) rows: usize,
}

impl TargetFeatureTap {
    pub(crate) fn new(rt: &Runtime, points: &[FeaturePoint], position: usize, rows: usize, width: usize) -> Result<Self> {
        if rows == 0 || width == 0 || points.is_empty() || points.iter().enumerate().any(|(i,p)| points[..i].contains(p)) {
            return Err("invalid target feature dimensions or duplicate point".into());
        }
        let bytes = rows.checked_mul(points.len()).and_then(|n| n.checked_mul(width))
            .and_then(|n| n.checked_mul(size_of::<f32>())).ok_or("feature allocation overflow")?;
        let copy = unsafe { *rt._hip.get(b"hipMemcpy2DAsync\0")? };
        Ok(Self { storage: Rc::new(rt.allocate(bytes)?), points: points.to_vec(), written: vec![0; points.len()],
            position, rows, width, copy })
    }

    pub(super) fn with_storage(rt: &Runtime, storage: Rc<Buffer>, points: &[FeaturePoint], position: usize, rows: usize, width: usize) -> Result<Self> {
        let bytes = rows.checked_mul(points.len()).and_then(|n| n.checked_mul(width))
            .and_then(|n| n.checked_mul(size_of::<f32>())).ok_or("feature allocation overflow")?;
        if bytes > storage.bytes { return Err("feature storage too small".into()); }
        let copy = unsafe { *rt._hip.get(b"hipMemcpy2DAsync\0")? };
        Ok(Self { storage, points: points.to_vec(), written: vec![0; points.len()], position, rows, width, copy })
    }

    pub(crate) fn points(&self) -> &[FeaturePoint] { &self.points }
    pub(crate) fn mark_all_written(&mut self) { self.written.fill(self.rows); }

    pub(crate) fn requests(&self, point: FeaturePoint) -> bool { self.points.contains(&point) }

    pub(crate) fn write_host(&mut self, rt: &Runtime, point: FeaturePoint, offset: usize, row: &[f32]) -> Result<()> {
        let Some(i) = self.points.iter().position(|&p| p == point) else { return Ok(()) };
        if row.len() != self.width || offset >= self.rows || self.written[i] != offset {
            return Err("invalid host feature row".into());
        }
        let dest = self.storage.raw.cast::<f32>().wrapping_add((offset * self.points.len() + i) * self.width);
        unsafe {status("upload target feature", rt.copy_counted(dest.cast(), row.as_ptr().cast(), size_of_val(row), 1))?;}
        self.written[i] += 1;
        Ok(())
    }

    pub(super) fn write(&mut self, point: FeaturePoint, offset: usize, count: usize, src: *const c_void) -> Result<()> {
        let Some(index) = self.points.iter().position(|&p| p == point) else { return Ok(()) };
        if self.written[index] != offset || count > self.rows.saturating_sub(offset) {
            return Err("noncontiguous target feature capture".into());
        }
        let bytes = self.width * size_of::<f32>();
        let pitch = self.points.len() * bytes;
        let dest = self.storage.raw.cast::<u8>().wrapping_add(offset * pitch + index * bytes);
        unsafe { status("capture target feature rows", (self.copy)(dest.cast(), pitch, src, bytes,
            bytes, count, 3, step_graph::stream()))?; }
        self.written[index] += count;
        Ok(())
    }

    pub(crate) fn committed(self, rows: usize) -> Result<TargetFeedback> {
        if rows > self.rows || self.written.iter().any(|&n| n != self.rows) {
            return Err("incomplete target feature capture".into());
        }
        Ok(TargetFeedback { tap: self, rows })
    }
}

impl TargetFeedback {
    pub(crate) fn from_fixture(rt:&Runtime,points:&[FeaturePoint],width:usize,bytes:&[u8])->Result<Self>{
        let stride=points.len()*width*4;
        if bytes.is_empty() || stride==0 || bytes.len()%stride!=0 {return Err("invalid feature fixture".into());}
        let rows=bytes.len()/stride;
        let mut tap=TargetFeatureTap::new(rt,points,0,rows,width)?;
        unsafe {status("upload feature fixture",rt.copy_counted(tap.storage.raw,bytes.as_ptr().cast(),bytes.len(),1))?;}
        tap.written.fill(rows);
        tap.committed(rows)
    }
    pub(super) fn input(&self, points:&[FeaturePoint],width:usize)->Result<*mut c_void>{
        if self.tap.points!=points || self.tap.width!=width {return Err("incompatible draft feedback layout".into());}
        Ok(self.tap.storage.raw)
    }
    pub(crate) fn position(&self) -> usize { self.tap.position }
    pub(crate) fn read(&self, rt: &Runtime) -> Result<Vec<f32>> {
        let mut values = vec![0.; self.rows * self.tap.points.len() * self.tap.width];
        if !values.is_empty() { rt.finish_projection(self.tap.storage.raw, &mut values)?; }
        Ok(values)
    }
}

impl Runtime {
    pub(crate) fn tap_projection(&self, tap: &mut TargetFeatureTap, visit: usize, offset: usize, rows: usize, src: &DeviceProjection) -> Result<()> {
        let buffer = src.buffer.as_ref().ok_or("missing visit input for feature capture")?;
        if rows * tap.width * size_of::<f32>() > buffer.bytes { return Err("short visit input".into()); }
        tap.write(FeaturePoint::VisitInput(visit), offset, rows, buffer.raw)
    }

    pub(crate) fn tap_final(&self, tap: &mut TargetFeatureTap, offset: usize, count: usize,
        source: &DeviceProjection, snapshots: &DeviceProjection, query: &[f32], scale: &[f32]) -> Result<()> {
        let mut mixed = self.final_mixed.borrow_mut();
        self.mix_resident_ffn(source, snapshots, 4, count, query, &mut mixed, None, false)?;
        let x = mixed.normalized.as_ref().ok_or("missing final mixed rows")?.raw;
        let width = scale.len();
        if width != tap.width { return Err("feature width differs from output norm".into()); }
        let mut half_slot = self.final_half.borrow_mut();
        let half = self.scratch_buffer(&mut half_slot, count * width * size_of::<u16>())?.raw;
        self.normalize_ffn_rows(x, half, self.resident_view(scale)?.raw, count, width)?;
        tap.write(FeaturePoint::OutputNorm, offset, count, x)
    }
}
