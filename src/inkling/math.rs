use super::{Result, gguf::Model, reduce_wave};
use crate::hip::Nvfp4Batch;
use libloading::os::windows::Library;
use std::{ffi::c_void, path::Path, thread};

type Convert = unsafe extern "C" fn(*const f32, *mut c_void, i64);
type Dot =
    unsafe extern "C" fn(i32, *mut f32, usize, *const c_void, usize, *const c_void, usize, i32);
#[repr(C)]
struct Traits {
    from_float: Option<Convert>,
    dot: Option<Dot>,
    activation: i32,
    nrows: i64,
}
struct Q8Activation {
    scale: f32,
    codes: [i8; 32],
}
enum Q8Scope {
    All,
    GateUp,
    Down,
}
pub struct Math {
    pub(super) gpu: Option<crate::hip::Runtime>,
    #[cfg(feature = "attention-profile")]
    pub(super) projection_time: [std::cell::Cell<std::time::Duration>; 2],
    q8_scope: Q8Scope,
    mmvq_graph_order: bool,
    pub(super) batch_q5_gate: bool,
    single_q_gate: bool,
    pub(super) batch_q8_down: bool,
    fused_gate_up: bool,
    output_threads: usize,
    #[cfg(target_arch = "x86_64")]
    f16c: bool,
    #[cfg(target_arch = "x86_64")]
    fma: bool,
    traits: unsafe extern "C" fn(i32) -> *const Traits,
    size: unsafe extern "C" fn(i32, i64) -> usize,
    pub half: unsafe extern "C" fn(f32) -> u16,
    pub float: unsafe extern "C" fn(u16) -> f32,
    _cpu: Library,
    _base: Library,
}
impl Math {
    pub fn load(bin: &Path, use_hip: bool, mmvq_graph_order: bool) -> Result<Self> {
        let bin = bin.canonicalize()?;
        let fused_gate_up = use_hip
            && match std::env::var_os("INKLING_HIP_FUSED_GATE_UP").as_deref() {
                None => false,
                Some(value) if value == "0" => false,
                Some(value) if value == "1" => true,
                _ => return Err("INKLING_HIP_FUSED_GATE_UP must be 0 or 1".into()),
            };
        let q8_scope = match std::env::var_os("INKLING_NVFP4_Q8_SCOPE").as_deref() {
            None => Q8Scope::All,
            Some(value) if value == "all" => Q8Scope::All,
            Some(value) if value == "gate-up" => Q8Scope::GateUp,
            Some(value) if value == "down" => Q8Scope::Down,
            _ => return Err("INKLING_NVFP4_Q8_SCOPE must be all, gate-up, or down".into()),
        };
        let timing = std::env::var_os("INKLING_STARTUP_TIMING").is_some();
        let t0 = std::time::Instant::now();
        unsafe {
            let base = Library::load_with_flags(bin.join("ggml-base.dll"), 0x1100)?;
            let cpu = Library::load_with_flags(bin.join("ggml-cpu-haswell.dll"), 0x1100)?;
            cpu.get::<unsafe extern "C" fn()>(b"ggml_cpu_init")?();
            let t_ggml = t0.elapsed();
            let gpu = if use_hip {
                let t_hip0 = std::time::Instant::now();
                let mut runtime = crate::hip::Runtime::load(&bin)?;
                let t_hip_load = t_hip0.elapsed();
                runtime.configure_weight_cache()?;
                if let Some(path) = std::env::var_os("INKLING_NVFP4_Q8_MODULE") {
                    runtime.load_nvfp4_q8(Path::new(&path))?;
                }
                let t_cfg0 = std::time::Instant::now();
                runtime.configure_prefill_weighted()?;
                let t_cfg = t_cfg0.elapsed();
                if timing {
                    eprintln!("STARTUP_MATH ggml_ms={:.2} hip_load_ms={:.2} prefill_mods_ms={:.2}",
                        t_ggml.as_secs_f64() * 1000.0, t_hip_load.as_secs_f64() * 1000.0, t_cfg.as_secs_f64() * 1000.0);
                }
                Some(runtime)
            } else {
                None
            };
            Ok(Self {
                gpu,
                #[cfg(feature = "attention-profile")]
                projection_time: Default::default(),
                q8_scope,
                mmvq_graph_order,
                single_q_gate: match std::env::var_os("INKLING_SINGLE_Q_GATE").as_deref() {
                    None => use_hip,
                    Some(v) if v == "0" => false,
                    Some(v) if v == "1" => true,
                    _ => return Err("INKLING_SINGLE_Q_GATE expects 0 or 1".into()),
                },
                batch_q5_gate: use_hip && !mmvq_graph_order && match std::env::var_os("INKLING_PREFILL_Q5_GATE_BATCH").as_deref() {
                    None => true,
                    Some(value) if value == "0" => false,
                    Some(value) if value == "1" => true,
                    _ => return Err("INKLING_PREFILL_Q5_GATE_BATCH must be 0 or 1".into()),
                },
                batch_q8_down: match std::env::var_os("INKLING_PREFILL_Q8_DOWN_BATCH").as_deref() {
                    None => true,
                    Some(v) if v == "0" => false,
                    Some(v) if v == "1" => true,
                    _ => return Err("INKLING_PREFILL_Q8_DOWN_BATCH must be 0 or 1".into()),
                },
                fused_gate_up,
                output_threads: if use_hip {
                    thread::available_parallelism().map_or(1, |count| count.get().min(8))
                } else {
                    1
                },
                #[cfg(target_arch = "x86_64")]
                f16c: use_hip
                    && is_x86_feature_detected!("avx")
                    && is_x86_feature_detected!("f16c"),
                #[cfg(target_arch = "x86_64")]
                fma: use_hip
                    && is_x86_feature_detected!("avx")
                    && is_x86_feature_detected!("fma"),
                traits: *cpu.get(b"ggml_get_type_traits_cpu")?,
                size: *base.get(b"ggml_row_size")?,
                half: *base.get(b"ggml_fp32_to_fp16")?,
                float: *base.get(b"ggml_fp16_to_fp32")?,
                _cpu: cpu,
                _base: base,
            })
        }
    }
    pub fn round(&self, x: f32) -> f32 {
        unsafe { (self.float)((self.half)(x)) }
    }

    pub(super) fn round_fp16_in_place(&self, values: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        let values = if self.f16c {
            let (blocks, tail) = values.as_chunks_mut::<8>();
            // AVX and F16C are checked when the backend is loaded.
            unsafe { round_fp16_f16c(blocks, self.half, self.float) };
            tail
        } else {
            values
        };
        for value in values {
            *value = self.round(*value);
        }
    }

    pub fn uses_hip(&self) -> bool {
        self.gpu.is_some()
    }

    pub(super) fn fp16_inputs(&self, inputs: &[&[f32]]) -> Vec<u16> {
        let mut packed = vec![0; inputs.iter().map(|input| input.len()).sum()];
        let mut remaining = packed.as_mut_slice();
        for &input in inputs {
            let (output, next) = remaining.split_at_mut(input.len());
            remaining = next;
            #[cfg(target_arch = "x86_64")]
            let (input, output) = if self.f16c {
                let (blocks, input_tail) = input.as_chunks::<8>();
                let (output_blocks, output_tail) = output.as_chunks_mut::<8>();
                // AVX and F16C are checked when the backend is loaded.
                unsafe { pack_fp16_f16c(blocks, output_blocks, self.half) };
                (input_tail, output_tail)
            } else {
                (input, output)
            };
            for (dst, &value) in output.iter_mut().zip(input) {
                *dst = unsafe { (self.half)(value) };
            }
        }
        packed
    }

    pub(super) fn can_share_attention_values(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        { self.f16c }
        #[cfg(not(target_arch = "x86_64"))]
        { false }
    }

    pub(super) fn accumulate_shared_values(
        &self, heads: &mut [[f32; 128]; 3], values: &[Vec<f32>], start: usize,
        probabilities: &[Vec<f32>; 3],
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.f16c {
            unsafe { shared_values_f16c(heads, values, start, probabilities) };
            return;
        }
        for (head, scores) in heads.iter_mut().zip(probabilities) {
            for (v, &p) in values.iter().zip(scores) {
                self.accumulate_attention_value(head, v[start..start + 128].try_into().unwrap(), p);
            }
        }
    }

    pub(super) fn accumulate_attention_value(
        &self,
        output: &mut [f32; 128],
        value: &[f32; 128],
        probability: f32,
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.f16c {
            // The backend records AVX (including OS support) and F16C at load time.
            unsafe { accumulate_attention_f16c(output, value, probability) };
            return;
        }
        if self.uses_hip() {
            for (out, &v) in output.iter_mut().zip(value) {
                *out += self.round(probability * v);
            }
        } else {
            for (out, &v) in output.iter_mut().zip(value) {
                *out += probability * v;
            }
        }
    }

    fn quantize_q8_1(&self, input: &[f32]) -> Vec<Q8Activation> {
        input
            .chunks_exact(32)
            .map(|values| {
                let peak = values.iter().map(|v| v.abs()).fold(0., f32::max);
                let scale = peak / 127.;
                let mut codes = [0; 32];
                if scale != 0. {
                    for (code, value) in codes.iter_mut().zip(values) {
                        *code = (value / scale).round() as i8;
                    }
                }
                Q8Activation {
                    scale: self.round(scale),
                    codes,
                }
            })
            .collect()
    }
    fn project_q5_mmvq(&self, weights: &[u8], row_bytes: usize, x: &[f32]) -> Vec<f32> {
        let activation = self.quantize_q8_1(x);
        weights
            .chunks_exact(row_bytes)
            .map(|row| {
                let mut lanes = [0f32; 32];
                // A Q5_K superblock holds eight 32-value groups. The gfx1100
                // MMVQ layout assigns 16 lanes to each superblock.
                for (block_index, (block, activations)) in row
                    .chunks_exact(176)
                    .zip(activation.chunks_exact(8))
                    .enumerate()
                {
                    let d = unsafe { (self.float)(u16::from_le_bytes([block[0], block[1]])) };
                    let m = unsafe { (self.float)(u16::from_le_bytes([block[2], block[3]])) };
                    let scales = &block[4..16];
                    let scales_and_mins: [(u8, u8); 8] = std::array::from_fn(|j| {
                        if j < 4 {
                            (scales[j] & 63, scales[j + 4] & 63)
                        } else {
                            (
                                (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4),
                                (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                            )
                        }
                    });
                    for lane in 0..16 {
                        let group = lane / 4 * 2;
                        let offset = lane % 4 * 4;
                        let mut scaled_dot = 0.;
                        let mut scaled_min = 0.;
                        for j in group..group + 2 {
                            let (scale, min) = scales_and_mins[j];
                            let q8 = &activations[j];
                            let (dot, sum) = q5_lane_dot(block, &q8.codes, j, offset);
                            scaled_dot = q8
                                .scale
                                .mul_add((dot * i32::from(scale)) as f32, scaled_dot);
                            scaled_min =
                                q8.scale.mul_add((sum * i32::from(min)) as f32, scaled_min);
                        }
                        lanes[(block_index % 2) * 16 + lane] +=
                            d.mul_add(scaled_dot, -m * scaled_min);
                    }
                }
                reduce_wave(lanes)
            })
            .collect()
    }
    /// Gate inputs are shared by a token's experts. Down inputs are expert-specific.
    pub(super) fn chain_routed_experts(&self, model:&Model, gate:&str, down:&str,
        inputs:&[(super::Vector,super::Vector,super::Routing)], scales:&[f32],
        ring:Option<(&mut crate::hip::DeviceProjection,usize,&[f32])>) -> Result<Vec<Vec<Vec<f32>>>> {
        let convert=unsafe { &*(self.traits)(15) }.from_float.ok_or("missing Q8_K quantizer")?;
        let mut x=vec![0u64;329*inputs.len()];
        let mut ids=Vec::new();
        let mut selected=Vec::new();
        for ((_,input,route),dst) in inputs.iter().zip(x.chunks_exact_mut(329)) {
            if input.len()!=2304 || route.ids.len()!=8 {return Err("invalid expert handoff input".into());}
            unsafe {convert(input.as_ptr(),dst.as_mut_ptr().cast(),2304);}
            for &id in &route.ids {selected.push(*scales.get(id).ok_or("invalid expert id")?);ids.push(i32::try_from(id)?);}
        }
        let verify=std::env::var_os("INKLING_VERIFY_EXPERT_SITU").is_some();
        let mut hidden=Vec::new();
        let mut blocks=Vec::new();
        let taps=if verify {
            hidden.resize(ids.len()*1152,0.);
            blocks.resize(ids.len()*1224,0);
            Some((hidden.as_mut_slice(),blocks.as_mut_slice()))
        }else{None};
        let weights=[model.rows(gate,0,128*2304)?,model.rows(down,0,128*2304)?];
        let destination = ring.map(|(ring, first, down_scales)| {
            for (_,_,route) in inputs {
                selected.extend(route.ids.iter().map(|&id|down_scales[id]));
            }
            for (_,_,route) in inputs {
                selected.extend(route.ids.iter().map(|&id|route.scores[id] / route.sum * 8.));
            }
            (ring, first)
        });
        let flat=self.gpu.as_ref().ok_or("GPU unavailable")?.chain_expert_rows(weights,crate::hip::Q5Input::Host {packed:&x,ids:&ids,scales:&selected},taps,destination)?;
        if verify {
            let cpu=self.project_routed_batch(model,gate,inputs,None,false)?;
            let convert=unsafe {&*(self.traits)(8)}.from_float.ok_or("missing Q8_0 quantizer")?;
            let mut reference=Vec::new();
            for (t,rows) in cpu.iter().enumerate() {
                let mut token=Vec::new();
                for (j,row) in rows.iter().enumerate() {
                    let slot=t*8+j;
                    let scale=selected[slot];
                    let (g,u)=row.split_at(1152);
                    let h:Vec<_>=g.iter().zip(u).map(|(g,u)|super::situ(g*scale,u*scale)).collect();
                    if let Some(i)=h.iter().zip(&hidden[slot*1152..]).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                        return Err(format!("{gate} SiTU slot {slot} component {i}: CPU {:08x} GPU {:08x} g {:08x} u {:08x}",h[i].to_bits(),hidden[slot*1152+i].to_bits(),(g[i]*scale).to_bits(),(u[i]*scale).to_bits()).into());
                    }
                    let mut q=[0u16;612];
                    unsafe {convert(h.as_ptr(),q.as_mut_ptr().cast(),1152);}
                    let bytes=unsafe {std::slice::from_raw_parts(q.as_ptr().cast::<u8>(),1224)};
                    if let Some(i)=bytes.iter().zip(&blocks[slot*1224..]).position(|(a,b)|a!=b) {
                        return Err(format!("{gate} Q8_0 slot {slot} byte {i}: CPU {} GPU {}",bytes[i],blocks[slot*1224+i]).into());
                    }
                    token.push(h);
                }
                reference.push(token);
            }
            let expected=self.project_routed_batch(model,down,inputs,Some(&reference),false)?;
            if let Some(i)=expected.iter().flatten().flatten().zip(&flat).position(|(a,b)|a.to_bits()!=b.to_bits()){
                return Err(format!("{down} Down mismatch at {i}").into());
            }
        }
        Ok(flat.chunks_exact(8*2304).map(|t|t.chunks_exact(2304).map(<[f32]>::to_vec).collect()).collect())
    }

    pub(super) fn project_routed_batch(&self, model: &Model, name: &str,
        inputs: &[(super::Vector, super::Vector, super::Routing)], hidden: Option<&[Vec<super::Vector>]>, gpu_projection: bool) -> Result<Vec<Vec<Vec<f32>>>> {
        let tensor = model.info(name)?;
        let [cols, rows, banks] = *tensor.dims.as_slice() else { return Err("invalid expert bank".into()); };
        let n = i32::try_from(cols)?;
        let row_bytes = tensor.row_bytes;
        let (format, activation_format) = if hidden.is_some() { (8, 8) } else { (13, 15) };
        let traits = unsafe { &*(self.traits)(format) };
        if tensor.format != format as u32 || traits.activation != activation_format || unsafe { (self.size)(format, n as i64) } != row_bytes {
            return Err("batched expert projection ABI mismatch".into());
        }
        let dot = traits.dot.ok_or("missing expert row kernel")?;
        let convert = unsafe { &*(self.traits)(traits.activation) }.from_float.ok_or("missing activation quantizer")?;
        let words = unsafe { (self.size)(traits.activation, n as i64) }.div_ceil(8);
        let mut packed = Vec::with_capacity(inputs.len());
        let mut outputs = Vec::with_capacity(inputs.len());
        for (token, (_, x, routing)) in inputs.iter().enumerate() {
            let vectors = match hidden {
                Some(h) => h.get(token).filter(|v| v.len()==routing.ids.len()).ok_or("invalid expert inputs")?.as_slice(),
                None => std::slice::from_ref(x),
            };
            let mut activations = Vec::with_capacity(vectors.len());
            for v in vectors {
                if v.len() != cols { return Err("invalid expert activation width".into()); }
                let mut activation = vec![0u64; words];
                unsafe { convert(v.as_ptr(), activation.as_mut_ptr().cast(), n as i64); }
                activations.push(activation);
            }
            packed.push(activations);
            outputs.push(vec![vec![0f32; rows]; routing.ids.len()]);
        }
        let mut gpu_result = None;
        if gpu_projection {
            let gpu = self.gpu.as_ref().ok_or("GPU unavailable")?;
            let x:Vec<_> = packed.iter().flatten().flatten().copied().collect();
            let ids:Vec<_> = inputs.iter().flat_map(|(_,_,r)|r.ids.iter().map(|&id|id as i32)).collect();
            let flat = gpu.routed_projection_rows(model.rows(name,0,banks*rows)?,&x,&ids,rows,cols,inputs.len(),hidden.is_some())?;
            let result:Vec<Vec<Vec<f32>>> = flat.chunks_exact(rows*8)
                .map(|token|token.chunks_exact(rows).map(<[f32]>::to_vec).collect()).collect();
            let verify = if hidden.is_some() { "INKLING_VERIFY_Q8_DOWN" } else { "INKLING_VERIFY_Q5_GATE" };
            if std::env::var_os(verify).is_none() { return Ok(result); }
            gpu_result = Some(result);
        }
        let mut groups = std::collections::BTreeMap::new();
        for (token, ((_, _, routing), output)) in inputs.iter().zip(&mut outputs).enumerate() {
            for (slot, (&id, dst)) in routing.ids.iter().zip(output).enumerate() {
                if id >= banks { return Err("invalid Q5_K expert index".into()); }
                let activation = &packed[token][if hidden.is_some() { slot } else { 0 }];
                groups.entry(id).or_insert_with(Vec::new).push((activation, dst));
            }
        }
        let mut jobs = groups.into_iter().map(|(id, routed)| {
            Ok((model.rows(name, id.checked_mul(rows).ok_or("bank overflow")?, rows)?, routed))
        }).collect::<Result<Vec<_>>>()?;
        let chunk = jobs.len().div_ceil(4).max(1);
        thread::scope(|scope| {
            for group in jobs.chunks_mut(chunk) {
                scope.spawn(move || {
                    for (weights, routed) in group {
                        for (row, weight) in weights.chunks_exact(row_bytes).enumerate() {
                            for (activation, dst) in routed.iter_mut() {
                                unsafe { dot(n, &mut dst[row], 0, weight.as_ptr().cast(), 0, activation.as_ptr().cast(), 0, 1); }
                            }
                        }
                    }
                });
            }
        });
        if let Some(actual) = gpu_result {
            for (i,(a,b)) in actual.iter().flatten().flatten().zip(outputs.iter().flatten().flatten()).enumerate() {
                if a.to_bits()!=b.to_bits() {return Err(format!("{name} component {i}: GPU {:08x}, CPU {:08x}",a.to_bits(),b.to_bits()).into());}
            }
            return Ok(actual);
        }
        Ok(outputs)
    }

    pub(super) fn supports_prefill_gate_batch(&self) -> bool {
        self.gpu.as_ref().is_some_and(|gpu| !self.fused_gate_up &&
            !(gpu.has_nvfp4_q8() && matches!(self.q8_scope, Q8Scope::All | Q8Scope::GateUp)))
    }

    pub(super) fn supports_prefill_down_batch(&self, name: &str) -> bool {
        self.gpu.as_ref().is_some_and(|gpu| !(gpu.has_nvfp4_q8() && self.q8_scope_contains(name)))
    }

    pub(super) fn prefill_weighted_on_gpu(&self) -> bool {
        self.gpu.as_ref().is_some_and(|gpu| gpu.has_prefill_weighted())
    }

    fn q8_scope_contains(&self, name: &str) -> bool {
        match self.q8_scope {
            Q8Scope::All => true,
            Q8Scope::GateUp => name.ends_with(".ffn_gate_up_exps.weight"),
            Q8Scope::Down => name.ends_with(".ffn_down_exps.weight"),
        }
    }

    pub(super) fn nvfp4_experts(
        &self,
        m: &Model,
        name: &str,
        experts: &[usize],
        inputs: &[&[f32]],
        operation: Nvfp4Batch<'_>,
    ) -> Result<Option<Vec<f32>>> {
        if experts.is_empty() || (inputs.len() != 1 && inputs.len() != experts.len()) {
            return Err("invalid expert projection inputs".into());
        }
        let t = m.info(name)?;
        if t.dims.len() != 3
            || inputs.iter().any(|x| x.len() != t.dims[0])
            || experts.iter().any(|&id| id >= t.dims[2])
        {
            return Err(format!("invalid expert matrix {name}").into());
        }
        let Some(gpu) = &self.gpu else {
            return Ok(None);
        };
        if t.format != 40
            || experts.len() < 2
            || !gpu.supports_batch(operation)
            || (gpu.has_nvfp4_q8() && self.q8_scope_contains(name))
        {
            return Ok(None);
        }
        let rows = t.dims[1];
        let weights = experts
            .iter()
            .map(|&id| m.rows(name, rows * id, rows))
            .collect::<Result<Vec<_>>>()?;
        let input = self.fp16_inputs(inputs);
        match gpu.nvfp4_batch(m.cache_id, rows, t.dims[0], &weights, &input, operation) {
            Ok(output) => Ok(Some(output)),
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.kind() == std::io::ErrorKind::OutOfMemory) =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    pub fn project_weighted_down(
        &self,
        m: &Model,
        name: &str,
        experts: &[usize],
        inputs: &[&[f32]],
        scales_and_probs: &[(f32, f32)],
    ) -> Result<Option<Vec<f32>>> {
        self.nvfp4_experts(
            m,
            name,
            experts,
            inputs,
            Nvfp4Batch::WeightedDown(scales_and_probs),
        )
    }

    pub fn project_gate_and_situ(
        &self,
        m: &Model,
        name: &str,
        experts: &[usize],
        input: &[f32],
        scales: &[f32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        if !self.fused_gate_up {
            return Ok(None);
        }
        let tensor = m.info(name)?;
        if tensor.format != 40 {
            return Ok(None);
        }
        let selected = experts
            .iter()
            .map(|&id| scales.get(id).copied().ok_or("missing expert scale"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(self
            .nvfp4_experts(m, name, experts, &[input], Nvfp4Batch::GateUp(&selected))?
            .map(|output| {
                output
                    .chunks_exact(tensor.dims[1] / 2)
                    .map(<[f32]>::to_vec)
                    .collect()
            }))
    }

    pub fn project_experts(
        &self,
        m: &Model,
        name: &str,
        experts: &[usize],
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        if let Some(output) =
            self.nvfp4_experts(m, name, experts, inputs, Nvfp4Batch::Projection)?
        {
            return Ok(output
                .chunks_exact(m.info(name)?.dims[1])
                .map(<[f32]>::to_vec)
                .collect());
        }
        experts
            .iter()
            .enumerate()
            .map(|(slot, &id)| {
                self.project(m, name, inputs.get(slot).copied().unwrap_or(inputs[0]), id)
            })
            .collect()
    }

    /// All matrices in this call consume the same normalized token inputs.
    pub(super) fn project_attention_batch<const N: usize>(
        &self, model: &Model, names: [&str; N], inputs: &[&[f32]],
    ) -> Result<[Vec<Vec<f32>>; N]> {
        self.project_attention_to(model, names, inputs, None)
    }

    pub(super) fn project_attention_to<const N: usize>(
        &self, model: &Model, names: [&str; N], inputs: &[&[f32]], mut target: Option<crate::hip::ProjectionTarget<'_>>,
    ) -> Result<[Vec<Vec<f32>>; N]> {
        let mut results = std::array::from_fn(|_| Vec::new());
        let mut packed_inputs = None;
        for (matrix, name) in names.into_iter().enumerate() {
            let output = &mut results[matrix];
            let t = model.info(name)?;
            if t.format != 8 || (N == 1 && inputs.len() < 2) {
                *output = inputs.iter().map(|x| self.project(model, name, x, 0)).collect::<Result<_>>()?;
                continue;
            }
            let [cols, rows] = *t.dims.as_slice() else { return Err(format!("invalid attention matrix {name}").into()); };
            if inputs.iter().any(|x| x.len() != cols) {
                return Err(format!("invalid attention projection dimensions for {name}").into());
            }
            let cols_i32 = i32::try_from(cols)?;
            let weights = model.rows(name, 0, rows)?;
            unsafe {
                let traits = &*(self.traits)(8);
                if traits.activation != 8 || (self.size)(8, cols as i64) != t.row_bytes {
                    return Err("ggml Q8_0 projection ABI mismatch".into());
                }
                let quantize = traits.from_float.ok_or("missing Q8_0 activation quantizer")?;
                let dot = traits.dot.ok_or("missing Q8_0 dot kernel")?;
                let packed = packed_inputs.get_or_insert_with(|| {
                    inputs.iter().map(|x| {
                        let mut row = vec![0u64; t.row_bytes.div_ceil(8)];
                        quantize(x.as_ptr(), row.as_mut_ptr().cast(), cols as i64);
                        row
                    }).collect::<Vec<_>>()
                });
                if N == 1 && let Some(gpu) = &self.gpu
                    && let Some(calls) = match name.strip_suffix(".weight").and_then(|base| base.rsplit('.').next()) {
                        Some("attn_output") if gpu.gpu_attention_output => Some(&gpu.attention_output_calls),
                        Some("attn_k") if gpu.gpu_attention_kv => Some(&gpu.key_calls),
                        Some("attn_v") if gpu.gpu_attention_kv => Some(&gpu.value_calls),
                        _ => None,
                    }
                {
                    let projected = gpu.project_attention_q8(model.cache_id, weights, None, t.row_bytes, crate::hip::ProjectionInputs::Host(packed), name, target.take())?;
                    calls.set(calls.get() + 1);
                    *output = projected.chunks_exact(rows).map(<[f32]>::to_vec).collect();
                    return Ok(results);
                }
                if N == 2 && matrix == 0 && (inputs.len() > 1 || (inputs.len() == 1 && self.single_q_gate))
                    && let Some(gpu) = self.gpu.as_ref().filter(|gpu| gpu.has_attention_q_gate())
                {
                    let q = model.info(names[1])?;
                    if q.format == 8 && q.dims.len() == 2 && q.dims[0] == cols && q.row_bytes == t.row_bytes {
                        let query_rows = q.dims[1];
                        if target.is_some() && query_rows != rows { return Err("resident Q and gate widths differ".into()); }
                        let query = model.rows(names[1], 0, query_rows)?;
                        let retained = target.is_some();
                        let fused = gpu.project_attention_q8(model.cache_id, weights, Some(query), t.row_bytes, crate::hip::ProjectionInputs::Host(packed), name, target.take())?;
                        gpu.attention_q_gate_calls.set(gpu.attention_q_gate_calls.get() + 1);
                        if retained {
                            results[0] = fused.chunks_exact(rows).map(<[f32]>::to_vec).collect();
                            return Ok(results);
                        }
                        for token in fused.chunks_exact(rows + query_rows) {
                            results[0].push(token[..rows].to_vec());
                            results[1].push(token[rows..].to_vec());
                        }
                        return Ok(results);
                    }
                }
                #[cfg(feature = "attention-profile")]
                let started = std::time::Instant::now();
                *output = vec![vec![0.; rows]; inputs.len()];
                for (i, weight) in weights.chunks_exact(t.row_bytes).enumerate() {
                    for (token, x) in output.iter_mut().zip(packed.iter()) {
                        dot(cols_i32, &mut token[i], 0, weight.as_ptr().cast(), 0, x.as_ptr().cast(), 0, 1);
                    }
                }
                #[cfg(feature = "attention-profile")]
                if N == 2 {
                    let timer = &self.projection_time[usize::from(name.ends_with(".attn_q.weight"))];
                    timer.set(timer.get() + started.elapsed());
                }
            }
        }
        if target.is_some() { return Err("requested resident projection was not dispatched".into()); }
        Ok(results)
    }

    pub(super) fn control_down_rows(&self, m: &Model, name: &str, batch: &mut [(&[f32], &[f32], Vec<f32>)]) -> Result<()> {
        let tensor = m.info(name)?;
        let &[cols, rows] = tensor.dims.as_slice() else { return Err("invalid control Down matrix".into()) };
        if cols == 0 || cols > i32::MAX as usize || batch.iter().any(|(_, _, x)| x.len() != cols) {
            return Err("invalid control Down inputs".into());
        }
        let weights = m.floats(name)?;
        let dot = unsafe { (*(self.traits)(0)).dot }.ok_or("missing F32 dot")?;
        let mut outputs = vec![vec![0.; rows]; batch.len()];
        for (row, weights) in weights.chunks_exact(cols).enumerate() {
            for ((_, _, x), out) in batch.iter().zip(&mut outputs) {
                // Reuse the current weight row across all input tokens. ggml
                // accumulates each dot in the same order as project().
                unsafe { dot(cols as i32, &mut out[row], 0, weights.as_ptr().cast(), 0, x.as_ptr().cast(), 0, 1) };
            }
        }
        for ((_, _, x), out) in batch.iter_mut().zip(outputs) { *x = out; }
        Ok(())
    }

    // Each output row uses the same two ggml dots as the scalar control path.
    // Keep the weight rows hot across tokens and consume each result immediately.
    pub(super) fn control_rows(&self, m: &Model, prefix: &str,
        tokens: &[(&[f32], &[f32], Vec<f32>)]) -> Result<Vec<Vec<f32>>> {
        let (x, _, g) = tokens.first().ok_or("empty control batch")?;
        let cols = g.len();
        let rows = x.len();
        let matrix = |suffix: &str| -> Result<_> {
            let name = format!("{prefix}_{suffix}.weight");
            if m.info(&name)?.dims != [cols, rows] {
                return Err(format!("invalid control shape {name}").into());
            }
            m.floats(&name)
        };
        let gain = matrix("gain")?;
        let forget = matrix("forget")?;
        if cols == 0 || cols > i32::MAX as usize || tokens.iter().any(|(x,msg,g)|
            x.len()!=rows || msg.len()!=rows || g.len()!=cols) { return Err("invalid control inputs".into()); }
        let dot = unsafe { (*(self.traits)(0)).dot }.ok_or("missing F32 dot")?;
        let compute = |batch: &[(&[f32], &[f32], Vec<f32>)]| {
            let mut outputs = vec![vec![0.; rows]; batch.len()];
            for (r, (a,b)) in gain.chunks_exact(cols).zip(forget.chunks_exact(cols)).enumerate() {
                for ((x,msg,g), out) in batch.iter().zip(&mut outputs) {
                    let (mut av,mut bv) = (0.,0.);
                    unsafe {
                        dot(cols as i32,&mut av,0,a.as_ptr().cast(),0,g.as_ptr().cast(),0,1);
                        dot(cols as i32,&mut bv,0,b.as_ptr().cast(),0,g.as_ptr().cast(),0,1);
                    }
                    out[r] = x[r] - bv.tanh() * x[r] + av.tanh() * msg[r];
                }
            }
            outputs
        };
        let (left,right) = tokens.split_at(tokens.len().div_ceil(2));
        thread::scope(|scope| -> Result<_> {
            let worker = thread::Builder::new().spawn_scoped(scope, || compute(right))?;
            let mut out = compute(left);
            out.extend(worker.join().map_err(|_| "control worker panicked")?);
            Ok(out)
        })
    }

    pub(super) fn compat_moe_gpu(
        &self,
        m: &Model,
        gate_name: &str,
        down_name: &str,
        x: &[f32],
        ids: &[usize],
        scores: &[f32],
        sum: f32,
        gate_table: &[f32],
        down_table: &[f32],
    ) -> Result<Option<Vec<f32>>> {
        let Some(gpu) = &self.gpu else { return Ok(None); };
        let gt = m.info(gate_name)?;
        let dt = m.info(down_name)?;
        if gt.format == 40 || dt.format == 40
            || !crate::compat::COMPAT_ANY_TYPES.contains(&gt.format)
            || !crate::compat::COMPAT_ANY_TYPES.contains(&dt.format)
            || gt.dims != [2304, 2304, 128]
            || dt.dims != [1152, 2304, 128]
        {
            return Ok(None);
        }
        let gate_w = m.rows(gate_name, 0, 128 * 2304)?;
        let down_w = m.rows(down_name, 0, 128 * 2304)?;
        let mut gate_scales = [1.0f32; 8];
        let mut down_probs = [0.0f32; 8];
        for (slot, &id) in ids.iter().enumerate() {
            gate_scales[slot] = *gate_table.get(id).ok_or("missing gate expert scale")?;
            let ds = *down_table.get(id).ok_or("missing down expert scale")?;
            down_probs[slot] = ds * (scores[id] / sum * 8.0);
        }
        gpu.compat_moe_step(
            gate_w,
            gt.format as i32,
            down_w,
            dt.format as i32,
            x,
            ids,
            &gate_scales,
            &down_probs,
        )
    }

    pub fn project(&self, m: &Model, name: &str, x: &[f32], bank: usize) -> Result<Vec<f32>> {
        let t = m.info(name)?;
        if t.dims.len() < 2 || t.dims[0] != x.len() || x.len() > i32::MAX as usize {
            return Err(format!("invalid matrix {name}").into());
        }
        let n = t.dims[1];
        let weights = m.rows(name, n.checked_mul(bank).ok_or("bank overflow")?, n)?;
        if t.format == 13 && self.mmvq_graph_order {
            if x.iter().any(|v| !v.is_finite()) {
                return Err("non-finite Q5_K activation".into());
            }
            return Ok(self.project_q5_mmvq(weights, t.row_bytes, x));
        }
        if t.format == 40 {
            if let Some(gpu) = &self.gpu {
                if self.q8_scope_contains(name) {
                    if let Some(out) = gpu.nvfp4_q8(m.cache_id, n, weights, x, |v| self.round(v))? {
                        return Ok(out);
                    }
                }
                let half = self.fp16_inputs(&[x]);
                return gpu.nvfp4(m.cache_id, n, weights, &half);
            }
        }
        if t.format == 30 && self.uses_hip() {
            // The GPU BF16-weight vector kernel keeps its activation in FP32.
            // The CPU ggml BF16 row trait instead converts the activation to BF16.
            #[cfg(target_arch = "x86_64")]
            if self.fma {
                // AVX and FMA are checked when the backend is loaded.
                return Ok(unsafe { project_bf16_fma(weights, t.row_bytes, x) });
            }
            return Ok(weights
                .chunks_exact(t.row_bytes)
                .map(|row| bf16_row_dot(row, x))
                .collect());
        }
        // The GGUF reader verifies block widths and byte lengths before invoking ggml's row ABI.
        unsafe {
            let wt = &*(self.traits)(t.format as i32);
            if (self.size)(t.format as i32, x.len() as i64) != t.row_bytes {
                return Err("ggml row ABI mismatch".into());
            }
            let dot = wt.dot.ok_or("missing ggml dot kernel")?;
            let mut packed = vec![0u64; (self.size)(wt.activation, x.len() as i64).div_ceil(8)];
            if wt.activation != 0 {
                let convert = (&*(self.traits)(wt.activation))
                    .from_float
                    .ok_or("missing activation quantizer")?;
                convert(x.as_ptr(), packed.as_mut_ptr().cast(), x.len() as i64);
            }
            let project_rows = |weights: &[u8], output: &mut [f32]| {
                let activation = if wt.activation == 0 {
                    x.as_ptr().cast()
                } else {
                    packed.as_ptr().cast()
                };
                for (v, row) in output.iter_mut().zip(weights.chunks_exact(t.row_bytes)) {
                    dot(x.len() as i32, v, 0, row.as_ptr().cast(), 0, activation, 0, 1);
                }
            };
            let mut y = vec![0.; n];
            if name == "output.weight" && t.format == 8 && n >= 16_384 && self.output_threads > 1 {
                // The Q8_0 vocabulary rows share a read-only activation and have
                // disjoint outputs. Each row still uses the same ggml dot kernel.
                let rows_per_thread = n.div_ceil(self.output_threads);
                let bytes_per_thread = rows_per_thread * t.row_bytes;
                let (first_weights, remaining_weights) = weights.split_at(bytes_per_thread);
                let (first_output, remaining_output) = y.split_at_mut(rows_per_thread);
                thread::scope(|scope| -> std::io::Result<()> {
                    for (rows, out) in remaining_weights
                        .chunks(bytes_per_thread)
                        .zip(remaining_output.chunks_mut(rows_per_thread))
                    {
                        thread::Builder::new().spawn_scoped(scope, || project_rows(rows, out))?;
                    }
                    project_rows(first_weights, first_output);
                    Ok(())
                })?;
            } else {
                project_rows(weights, &mut y);
            }
            Ok(y)
        }
    }

    pub(super) fn check_decode_down_input(&self, rows: &[&[f32]], q8: bool, actual: &[u8]) -> Result<()> {
        let mut reference = Vec::with_capacity(actual.len());
        if q8 {
            let convert = unsafe { &*(self.traits)(8) }.from_float.ok_or("missing Down input quantizer")?;
            for &row in rows {
                if row.len() != 1152 || unsafe { (self.size)(8, 1152) } != 1224 { return Err("unexpected Q8_0 Down input dimensions".into()); }
                let mut blocks = [0u16; 612];
                unsafe { convert(row.as_ptr(), blocks.as_mut_ptr().cast(), 1152); }
                reference.extend(blocks.into_iter().flat_map(u16::to_le_bytes));
            }
        } else {
            reference.extend(self.fp16_inputs(rows).into_iter().flat_map(u16::to_le_bytes));
        }
        if reference != actual {
            return Err(format!("width-one Down input differs at byte {:?}", reference.iter().zip(actual).position(|(a,b)|a!=b)).into());
        }
        Ok(())
    }

    pub(super) fn decode_q8k_input(&self, input: &[f32]) -> Result<Vec<u64>> {
        if input.len() != 2304 || unsafe { (self.size)(15, 2304) } != 9 * 292 {
            return Err("invalid Q8_K decode input ABI".into());
        }
        let mut packed = vec![0u64; (9usize * 292).div_ceil(8)];
        let convert = unsafe { &*(self.traits)(15) }.from_float.ok_or("missing Q8_K quantizer")?;
        unsafe { convert(input.as_ptr(), packed.as_mut_ptr().cast(), 2304); }
        Ok(packed)
    }

    pub(super) fn decode_q8_input(&self, input: &[f32]) -> Result<[u64; 306]> {
        // 72 Q8_0 blocks of 34 bytes fit exactly in aligned ggml input storage.
        let mut words = [0u64; 306];
        let traits = unsafe { &*(self.traits)(8) };
        if input.len() != 2304 || traits.activation != 8 || unsafe { (self.size)(8,2304) } != size_of_val(&words) {
            return Err("invalid width-one Q8_0 input ABI".into());
        }
        unsafe { traits.from_float.ok_or("missing Q8_0 quantizer")?(input.as_ptr(),words.as_mut_ptr().cast(),2304); }
        Ok(words)
    }

    pub(super) fn vocab_greedy(&self, m: &Model, x: &[f32]) -> Result<usize> {
        let gpu = self.gpu.as_ref().ok_or("missing vocabulary GPU")?;
        let tensor = m.info("output.weight")?;
        let rows = super::VOCAB_SIZE;
        if tensor.format != 8 || tensor.dims.len() != 2 || tensor.dims[0] != x.len() || tensor.dims[1] < rows {
            return Err("unsupported vocabulary projection layout".into());
        }
        let mut packed = vec![0u64; tensor.row_bytes.div_ceil(8)];
        unsafe {
            let traits = &*(self.traits)(8);
            if traits.activation != 8 || (self.size)(8, x.len() as i64) != tensor.row_bytes { return Err("vocabulary Q8_0 ABI mismatch".into()); }
            traits.from_float.ok_or("missing vocabulary quantizer")?(x.as_ptr(), packed.as_mut_ptr().cast(), x.len() as i64);
        }
        let (id, scores) = gpu.vocab_greedy(m.rows("output.weight", 0, rows)?, &packed, tensor.row_bytes, rows)?;
        if gpu.verify_vocab {
            let mut reference = self.project(m, "output.weight", x, 0)?;
            super::softcap_logits(&mut reference);
            if let Some(i) = scores.iter().zip(&reference).position(|(a,b)| a.to_bits() != b.to_bits()) {
                return Err(format!("vocabulary logits differ at {i}: GPU {:08x}, CPU {:08x}", scores[i].to_bits(), reference[i].to_bits()).into());
            }
            let expected = super::sampling::Sampler::new(0., 1., None).select(&reference);
            if id != expected { return Err("GPU greedy vocabulary selection differs".into()); }
        }
        Ok(id)
    }
}

fn bf16_row_dot(row: &[u8], x: &[f32]) -> f32 {
    row.as_chunks::<2>()
        .0
        .iter()
        .zip(x)
        .fold(0., |sum, (&weight, &activation)| {
            let bits = u32::from(u16::from_le_bytes(weight)) << 16;
            f32::from_bits(bits).mul_add(activation, sum)
        })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn project_bf16_fma(weights: &[u8], row_bytes: usize, x: &[f32]) -> Vec<f32> {
    use std::arch::x86_64::{
        _mm_castsi128_ps, _mm_fmadd_ps, _mm_set1_ps, _mm_setr_epi32, _mm_setzero_ps, _mm_storeu_ps,
    };

    let mut output = Vec::with_capacity(weights.len() / row_bytes);
    let groups = weights.chunks_exact(4 * row_bytes);
    let tail = groups.remainder();
    let bits = |weight| i32::from(u16::from_le_bytes(weight)) << 16;
    for group in groups {
        let [a, b, c, d] = std::array::from_fn(|row| {
            group[row * row_bytes..(row + 1) * row_bytes].as_chunks::<2>().0
        });
        // Separate rows occupy separate SIMD lanes. Each row still accumulates
        // FP32 fused products in its original column order.
        let mut sum = _mm_setzero_ps();
        for (((&a, &b), (&c, &d)), &activation) in a.iter().zip(b).zip(c.iter().zip(d)).zip(x) {
            let channels = _mm_castsi128_ps(_mm_setr_epi32(bits(a), bits(b), bits(c), bits(d)));
            sum = _mm_fmadd_ps(channels, _mm_set1_ps(activation), sum);
        }
        let mut scores = [0.; 4];
        // The store writes exactly the four completed rows.
        unsafe { _mm_storeu_ps(scores.as_mut_ptr(), sum) };
        output.extend_from_slice(&scores);
    }
    output.extend(tail.chunks_exact(row_bytes).map(|row| bf16_row_dot(row, x)));
    output
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn bf16_fma_preserves_scalar_row_order_and_tail() {
    if !is_x86_feature_detected!("avx") || !is_x86_feature_detected!("fma") {
        return;
    }
    let x = [1. / 3., -65536.125, 0.0001, 65536., 0.74];
    let row_bytes = 2 * x.len();
    let weights: Vec<_> = (0..5)
        .flat_map(|r| (0..x.len()).map(move |c| (0x3f80 + ((r * 3 + c) % 5) as u16).to_le_bytes()))
        .flatten()
        .collect();
    let expected: Vec<_> = weights
        .chunks_exact(row_bytes)
        .map(|row| bf16_row_dot(row, &x).to_bits())
        .collect();
    let actual = unsafe { project_bf16_fma(&weights, row_bytes, &x) };
    assert_eq!(actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(), expected);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
fn pack_fp16_f16c(
    input: &[[f32; 8]],
    output: &mut [[u16; 8]],
    scalar: unsafe extern "C" fn(f32) -> u16,
) {
    use std::arch::x86_64::{
        _CMP_UNORD_Q, _MM_FROUND_TO_NEAREST_INT, _mm_storeu_si128, _mm256_cmp_ps,
        _mm256_cvtps_ph, _mm256_loadu_ps, _mm256_movemask_ps,
    };

    for (src, dst) in input.iter().zip(output) {
        // Each chunk has exactly eight elements. The unaligned store writes
        // all eight FP16 values, preserving their original order.
        unsafe {
            let values = _mm256_loadu_ps(src.as_ptr());
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(values, values)) == 0 {
                let halves = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(values);
                _mm_storeu_si128(dst.as_mut_ptr().cast(), halves);
            } else {
                // ggml defines the NaN payload used by the scalar path.
                for (out, &value) in dst.iter_mut().zip(src) {
                    *out = scalar(value);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
fn round_fp16_f16c(
    blocks: &mut [[f32; 8]],
    half: unsafe extern "C" fn(f32) -> u16,
    float: unsafe extern "C" fn(u16) -> f32,
) {
    use std::arch::x86_64::{
        _CMP_UNORD_Q, _MM_FROUND_TO_NEAREST_INT, _mm256_cmp_ps, _mm256_cvtph_ps,
        _mm256_cvtps_ph, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_storeu_ps,
    };

    for block in blocks {
        // Each load and store covers the same eight FP32 elements.
        unsafe {
            let values = _mm256_loadu_ps(block.as_ptr());
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(values, values)) == 0 {
                let rounded = _mm256_cvtph_ps(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(values));
                _mm256_storeu_ps(block.as_mut_ptr(), rounded);
            } else {
                // Preserve ggml's NaN conversion on exceptional inputs.
                for value in block {
                    *value = float(half(*value));
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn fp16_simd_preserves_nearest_even_rounding_and_scalar_nan_fallback() {
    if !is_x86_feature_detected!("avx") || !is_x86_feature_detected!("f16c") {
        return;
    }
    unsafe extern "C" fn scalar(value: f32) -> u16 {
        if value.is_nan() { 0x7e00 } else { 0 }
    }
    let input = [
        [0., -0., 1., 1. + 1. / 2048., 1. + 3. / 2048., 1. / 16_777_216., f32::INFINITY, f32::NEG_INFINITY],
        [f32::from_bits(0x7fc0_2345); 8],
    ];
    let mut output = [[0; 8]; 2];
    unsafe { pack_fp16_f16c(&input, &mut output, scalar) };
    assert_eq!(output[0], [0, 0x8000, 0x3c00, 0x3c00, 0x3c02, 1, 0x7c00, 0xfc00]);
    assert_eq!(output[1], [0x7e00; 8]);

    unsafe extern "C" fn scalar_float(_: u16) -> f32 {
        f32::from_bits(0x7fc0_0000)
    }
    let mut rounded = input;
    unsafe { round_fp16_f16c(&mut rounded, scalar, scalar_float) };
    let expected = [
        0., -0., 1., 1., 1. + 1. / 512., 1. / 16_777_216., f32::INFINITY, f32::NEG_INFINITY,
    ];
    assert_eq!(rounded[0].map(f32::to_bits), expected.map(f32::to_bits));
    assert_eq!(rounded[1].map(f32::to_bits), [0x7fc0_0000; 8]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
fn shared_values_f16c(
    heads: &mut [[f32; 128]; 3], values: &[Vec<f32>], start: usize,
    probabilities: &[Vec<f32>; 3],
) {
    use std::arch::x86_64::{
        _MM_FROUND_TO_NEAREST_INT, _mm256_add_ps, _mm256_cvtph_ps, _mm256_cvtps_ph,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    let [a, b, c] = probabilities;
    for (((value, &pa), &pb), &pc) in values.iter().zip(a).zip(b).zip(c) {
        let weights = [pa, pb, pc].map(|p| _mm256_set1_ps(p));
        let row = &value[start..start + 128];
        for (i, chunk) in row.as_chunks::<8>().0.iter().enumerate() {
            // Share this load; round each head's product before accumulating in KV order.
            unsafe {
                let v = _mm256_loadu_ps(chunk.as_ptr());
                for (head, weight) in heads.iter_mut().zip(weights) {
                    let dst = head.as_mut_ptr().add(i * 8);
                    let product = _mm256_mul_ps(weight, v);
                    let rounded = _mm256_cvtph_ps(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(product));
                    _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), rounded));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
fn accumulate_attention_f16c(output: &mut [f32; 128], value: &[f32; 128], probability: f32) {
    use std::arch::x86_64::{
        _MM_FROUND_TO_NEAREST_INT, _mm256_add_ps, _mm256_cvtph_ps, _mm256_cvtps_ph,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    let probability = _mm256_set1_ps(probability);
    for (out, v) in output.as_chunks_mut::<8>().0.iter_mut().zip(value.as_chunks::<8>().0) {
        // Both chunks contain eight FP32 values. Round each product to FP16
        // before adding, while keeping the KV traversal order for each channel.
        unsafe {
            let product = _mm256_mul_ps(probability, _mm256_loadu_ps(v.as_ptr()));
            let rounded = _mm256_cvtph_ps(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(product));
            let sum = _mm256_add_ps(_mm256_loadu_ps(out.as_ptr()), rounded);
            _mm256_storeu_ps(out.as_mut_ptr(), sum);
        }
    }
}

fn q5_lane_dot(block: &[u8], codes: &[i8; 32], group: usize, offset: usize) -> (i32, i32) {
    let mut dot = 0;
    let mut sum = 0;
    let low = &block[48 + 32 * (group / 2)..][..32];
    let high = &block[16..48];
    // Each lane reads four codes from each half of the 32-value group.
    for start in [offset, offset + 16] {
        for i in start..start + 4 {
            let quant = ((low[i] >> (4 * (group % 2))) & 15) | (((high[i] >> group) & 1) << 4);
            dot += i32::from(quant) * i32::from(codes[i]);
            sum += i32::from(codes[i]);
        }
    }
    (dot, sum)
}
