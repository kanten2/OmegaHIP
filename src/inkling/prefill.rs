use super::{Engine, Result, Routing, Slot, Vector, mix, norm, situ};
use crate::hip::{ControlInput,Nvfp4Batch};

#[derive(Default)]
struct TokenState {
    x: Vector,
    blocks: Vec<Vector>,
    prelude: Vector,
    initial: Vec<Vector>,
    bank: Option<(Vec<Vector>, Vector)>,
}

impl Engine {
    fn finish_control_batch(&self, prefix: &str,
        prepared: &mut [(Vec<Vector>, Option<Vec<Vector>>)], batch_down: bool, norm_mode: ControlInput, grouped: Option<&mut crate::hip::QkvControlInputs>,
        group_results: bool, handoff: bool, resident_states: bool, device_messages:Option<&[crate::hip::ResidentFfn;4]>, gpu_calls: &mut usize, down_calls: &mut usize, down_time: Option<&mut std::time::Duration>) -> Result<bool> {
        let mut down_time = down_time;
        let shared_norm = format!("{prefix}.attn_norm.weight");
        let mut inputs: Vec<Vec<Vector>> = (0..prepared.len()).map(|_| Vec::with_capacity(3)).collect();
        let device_for=|c:&str| {
            let ctrl=format!("{prefix}.loop_{c}_ctrl");
            self.math.gpu.as_ref().filter(|gpu| batch_down && gpu.has_gpu_control() &&
                [("down",[4608,64]),("gain",[64,2304]),("forget",[64,2304])].iter().all(|(suffix,shape)|
                    self.m.tensors.get(&format!("{ctrl}_{suffix}.weight")).is_some_and(|t|t.format==0 && t.dims==*shape)))
        };
        let devices=["q","k","v"].map(device_for);
        let mut grouped=grouped.filter(|_|norm_mode!=ControlInput::Host && devices.iter().all(Option::is_some));
        if let Some((storage,gpu))=grouped.as_deref_mut().zip(devices[0]).filter(|_|device_messages.is_none()) {
            if resident_states { gpu.stage_loop_messages(storage,prepared)?; }
            else { gpu.upload_control_inputs(storage,prepared,group_results)?; }
        }
        let mut fused_done = false;
        if group_results && resident_states && norm_mode == ControlInput::Device {
            if let (Some(storage), Some(gpu), Some(msgs)) = (grouped.as_deref(), devices[0], device_messages) {
                if gpu.can_fuse_qkv_control(storage, prepared.len()) {
                    let ch = |c: &str| -> Result<[&[u8]; 3]> {
                        let ctrl = format!("{prefix}.loop_{c}_ctrl");
                        Ok([self.m.rows(&format!("{ctrl}_down.weight"),0,64)?,
                            self.m.rows(&format!("{ctrl}_gain.weight"),0,2304)?,
                            self.m.rows(&format!("{ctrl}_forget.weight"),0,2304)?])
                    };
                    gpu.control_qkv_fused(self.m.cache_id, [ch("q")?, ch("k")?, ch("v")?], storage, msgs)?;
                    *gpu_calls += 3;
                    fused_done = true;
                }
            }
        }
        if !fused_done {
        for (j,c) in ["q","k","v"].into_iter().enumerate() {
            let ctrl = format!("{prefix}.loop_{c}_ctrl");
            let down = format!("{ctrl}_down.weight");
            let gain = format!("{ctrl}_gain.weight");
            let forget = format!("{ctrl}_forget.weight");
            let device=devices[j];
            let mode=if device.is_some() {norm_mode} else {ControlInput::Host};
            let mut batch = Vec::with_capacity(prepared.len());
            for (mixed,messages) in prepared.iter() {
                let x: &[f32] = if resident_states || device_messages.is_some() { &[] } else { &mixed[if mixed.len()==1 {0} else {j}] };
                let msg:&[f32] = if device_messages.is_some() {&[]} else {&messages.as_ref().ok_or("missing loop message")?[j]};
                let joined=if mode==ControlInput::Device {Vec::new()} else {
                    let mut joined=norm(x,self.norm_order);
                    joined.extend(norm(msg,self.norm_order));
                    joined
                };
                batch.push((x,msg,joined));
            }
            let result = if let Some(gpu) = device {
                let matrices = [self.m.rows(&down,0,64)?,self.m.rows(&gain,0,2304)?,self.m.rows(&forget,0,2304)?];
                let result = gpu.control_batch(self.m.cache_id,matrices,&batch,None,Some(mode),grouped.as_deref().map(|storage|(storage,j)),device_messages.map(|m|&m[j]))?;
                *gpu_calls += 1;
                result
            } else {
                let started = down_time.as_ref().map(|_| std::time::Instant::now());
                if batch_down && self.m.info(&down)?.format == 0 {
                    self.math.control_down_rows(&self.m, &down, &mut batch)?;
                    *down_calls += 1;
                } else {
                    for (_, _, input) in &mut batch { *input = self.mm(&down, input)?; }
                }
                if let (Some(start), Some(total)) = (started, down_time.as_deref_mut()) { *total += start.elapsed(); }
                self.math.control_rows(&self.m,&ctrl,&batch)?
            };
            if group_results && grouped.is_some() { continue; }
            let scale = if self.m.tensors.contains_key(&shared_norm) { self.m.floats(&shared_norm)? }
                else { self.m.floats(&format!("{prefix}.attn_{c}_inp_norm.weight"))? };
            for (input,v) in inputs.iter_mut().zip(result) {
                input.push(super::multiply(norm(&v,self.norm_order),&scale));
            }
        }
        }
        if group_results {
            if let Some((storage,gpu))=grouped.zip(devices[0]) {
                if handoff {
                    let scale = |channel: &str| {
                        if self.m.tensors.contains_key(&shared_norm) {self.m.floats(&shared_norm)}
                        else {self.m.floats(&format!("{prefix}.attn_{channel}_inp_norm.weight"))}
                    };
                    let scales = [scale("q")?,scale("k")?,scale("v")?];
                    let verify = std::env::var_os("INKLING_VERIFY_CONTROL_PROJECTION").is_some();
                    let raw = if verify {gpu.read_control_results(storage)?.to_vec()} else {Vec::new()};
                    gpu.pack_control_results(storage,scales.each_ref().map(|v|v.as_ref()))?;
                    if verify {
                        let actual = gpu.read_control_results(storage)?;
                        for (row,(before,after)) in raw.chunks_exact(2304).zip(actual.chunks_exact(2304)).enumerate() {
                            let expected=super::multiply(norm(before,self.norm_order), &scales[row/prepared.len()]);
                            if let Some(col)=expected.iter().zip(after).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                                return Err(format!("normalized control mismatch at {prefix} row {row} col {col}").into());
                            }
                        }
                    }
                    return Ok(true);
                }
                let values=gpu.read_control_results(storage)?;
                for (channel,rows) in ["q","k","v"].into_iter().zip(values.chunks_exact(prepared.len()*2304)) {
                    let scale=if self.m.tensors.contains_key(&shared_norm) { self.m.floats(&shared_norm)? }
                        else { self.m.floats(&format!("{prefix}.attn_{channel}_inp_norm.weight"))? };
                    for (input,row) in inputs.iter_mut().zip(rows.chunks_exact(2304)) {
                        input.push(super::multiply(norm(row,self.norm_order),&scale));
                    }
                }
            }
        }
        for ((mixed,_),input) in prepared.iter_mut().zip(inputs) { *mixed = input; }
        Ok(false)
    }

    fn batched_ffn_control(&mut self, prefix:&str, rows:&[(Vector,Vector,Vector)], verify:bool, device:Option<&mut crate::hip::ResidentFfn>) -> Result<Vec<Vector>> {
        let control = format!("{prefix}.loop_ffn_ctrl");
        let weights = [self.m.rows(&format!("{control}_down.weight"),0,64)?,
            self.m.rows(&format!("{control}_gain.weight"),0,2304)?,
            self.m.rows(&format!("{control}_forget.weight"),0,2304)?];
        let batch:Vec<_> = rows.iter().map(|(_,ffn,msg)| {
            let mut joined = norm(ffn,self.norm_order);
            joined.extend(norm(msg,self.norm_order));
            (ffn.as_slice(),msg.as_slice(),joined)
        }).collect();
        let scale=device.as_ref().map(|_|self.m.floats(&format!("{prefix}.ffn_norm.weight"))).transpose()?;
        let target=device.zip(scale.as_deref()).map(|(device,scale)|(device,scale,verify));
        let result = self.math.gpu.as_ref().unwrap().control_batch(self.m.cache_id,weights,&batch,target,None,None,None)?;
        if verify {
            for ((_,ffn,msg),actual) in rows.iter().zip(&result) {
                let expected=self.control(&control,ffn.clone(),msg)?;
                if let Some(index)=actual.iter().zip(expected).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                    return Err(format!("FFN control mismatch in {prefix} at component {index}").into());
                }
            }
        }
        Ok(result)
    }

    fn resident_moe(&self, prefix: &str, inputs: &[(Vector, Vector, Routing)]) -> Result<Option<Vec<Vector>>> {
        let Some(gpu) = &self.math.gpu else { return Ok(None) };
        if !self.batch_down || !gpu.resident_enabled() || !(inputs.len() == 4 || (8..=gpu.prefill_width).contains(&inputs.len())) { return Ok(None); }
        let gate = format!("{prefix}.ffn_gate_up_exps");
        let down = format!("{prefix}.ffn_down_exps");
        let gw = format!("{gate}.weight");
        let dw = format!("{down}.weight");
        let gt = self.m.info(&gw)?;
        let dt = self.m.info(&dw)?;
        if gt.format != 40 || dt.format != 40 || gt.dims.get(..2) != Some(&[2304,2304]) ||
            dt.dims.get(..2) != Some(&[1152,2304]) || !self.math.supports_prefill_down_batch(&dw) ||
            inputs.iter().any(|(_, x, r)| x.len() != 2304 || r.ids.len() != 8) { return Ok(None); }
        let count = inputs[0].2.scores.len();
        let gs = self.expert_scales(&gate, count)?;
        let ds = self.expert_scales(&down, count)?;
        let (mut gates, mut downs, mut scales, mut down_scales, mut probs, mut xs) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (_, x, route) in inputs {
            if gpu.shares_expert_input() { xs.push(x.as_slice()); }
            for &id in &route.ids {
                gates.push(self.m.rows(&gw, id*2304, 2304)?);
                downs.push(self.m.rows(&dw, id*2304, 2304)?);
                scales.push(if gpu.all_weights_resident() { id as f32 } else { gs[id] });
                down_scales.push(if gpu.all_weights_resident() { 0. } else { ds[id] });
                probs.push(route.scores[id]/route.sum*8.);
                if !gpu.shares_expert_input() { xs.push(x.as_slice()); }
            }
        }
        let grouped_ids: Vec<i32>;
        let grouped_bank = if gpu.use_grouped_gate(inputs.len()) {
            grouped_ids = inputs.iter().flat_map(|(_,_,r)| r.ids.iter().map(|&id|id as i32)).collect();
            Some((self.m.rows(&gw,0,gt.dims[1]*gt.dims[2])?, grouped_ids.as_slice()))
        } else {None};
        let scale_tables = [(&gate, gs.as_ref()), (&down, ds.as_ref())].map(|(name, values)|
            self.m.tensors.contains_key(&format!("{name}.scale")).then_some(values));
        match gpu.resident_moe(self.m.cache_id, &gates, &downs, &scales, &down_scales, &probs, &self.math.fp16_inputs(&xs), scale_tables, grouped_bank) {
            Ok(out) => Ok(Some(out.chunks_exact(2304).map(<[f32]>::to_vec).collect())),
            Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind()==std::io::ErrorKind::OutOfMemory) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn prefill_down(
        &self,
        prefix: &str,
        inputs: &[(Vector, Vector, Routing)],
        gates: &[Vec<Vector>],
    ) -> Result<Option<Vec<Vector>>> {
        let down = format!("{prefix}.ffn_down_exps");
        let name = format!("{down}.weight");
        let tensor = self.m.info(&name)?;
        if tensor.format != 40 || !self.math.supports_prefill_down_batch(&name) {
            return Ok(None);
        }
        let count = inputs[0].2.scores.len();
        let gate_scales = self.expert_scales(&format!("{prefix}.ffn_gate_up_exps"), count)?;
        let down_scales = self.expert_scales(&down, count)?;
        let mut experts = Vec::new();
        let weighted = self.math.prefill_weighted_on_gpu();
        let mut pairs = Vec::new();
        let mut hidden = Vec::new();
        for ((_, _, routing), projected) in inputs.iter().zip(gates) {
            for (&id, pair) in routing.ids.iter().zip(projected) {
                let scale = *gate_scales.get(id).ok_or("missing Gate+Up scale")?;
                let (gate, up) = pair.split_at(pair.len() / 2);
                hidden.push(
                    gate.iter()
                        .zip(up)
                        .map(|(&g, &u)| situ(g * scale, u * scale))
                        .collect::<Vector>(),
                );
                if weighted {
                    let down_scale = *down_scales.get(id).ok_or("missing Down scale")?;
                    pairs.push((down_scale, routing.scores[id] / routing.sum * 8.));
                }
                experts.push(id);
            }
        }
        let activations = hidden.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let Some(projected) = self.math.nvfp4_experts(
            &self.m,
            &name,
            &experts,
            &activations,
            if weighted {
                Nvfp4Batch::PrefillWeighted(&pairs)
            } else {
                Nvfp4Batch::Projection
            },
        )?
        else {
            return Ok(None);
        };
        let rows = tensor.dims[1];
        if weighted {
            return Ok(Some(
                projected.chunks_exact(rows).map(<[f32]>::to_vec).collect(),
            ));
        }
        let mut blocks = projected.chunks_exact(rows);
        let mut outputs = Vec::with_capacity(inputs.len());
        for (_, _, routing) in inputs {
            let mut output = vec![0.; rows];
            for (&id, block) in routing.ids.iter().zip(&mut blocks) {
                let scale = *down_scales.get(id).ok_or("missing Down scale")?;
                let prob = routing.scores[id] / routing.sum * 8.;
                // Match weighted_down: scale each projection, weight it, then add in slot order.
                for (dst, &raw) in output.iter_mut().zip(block) {
                    *dst += (raw * scale) * prob;
                }
            }
            outputs.push(output);
        }
        Ok(Some(outputs))
    }

    pub(super) fn prefill_chunks(
        &mut self,
        prompt: &[usize],
        slots: &mut [Slot],
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<Vector>> {
        match self.run_prefill_chunks(prompt,slots,cancelled,None,false,None)? {
            Some(crate::hip::TokenOutputs::Logits(row))=>Ok(Some(row)),
            None=>Ok(None),
            _=>Err("expected final prompt logits".into()),
        }
    }

    pub(super) fn run_prefill_chunks(
        &mut self, prompt:&[usize], slots:&mut [Slot], cancelled:impl Fn()->bool,
        mode:Option<crate::hip::LogitsMode>, keep_history:bool, committed:Option<&[Slot]>,
    )->Result<Option<crate::hip::TokenOutputs>> {
        self.run_prefill_with_taps(prompt, slots, cancelled, mode, keep_history, committed, None)
    }

    pub(super) fn run_prefill_with_taps(
        &mut self, prompt:&[usize], slots:&mut [Slot], cancelled:impl Fn()->bool,
        mode:Option<crate::hip::LogitsMode>, keep_history:bool, committed:Option<&[Slot]>,
        mut tap:Option<&mut crate::hip::TargetFeatureTap>,
    )->Result<Option<crate::hip::TokenOutputs>> {
        use crate::hip::FeaturePoint;
        let reuse=slots[0].keys.len();
        let continuing=mode.is_some();
        if continuing && slots.iter().any(|s|s.batch_history.is_none() || s.keys.len()!=reuse || s.values.len()!=reuse) {
            return Err("incomplete resident batch history".into());
        }
        let bytes_at_entry=self.math.gpu.as_ref().map(|g|g.transfer_bytes.get()).unwrap_or_default();
        if let Some(gpu) = &mut self.math.gpu {
            gpu.expert_transfers.take();
            gpu.segmented_value_calls.set(0);
            gpu.batch_layer_conv_calls.set(0);
            gpu.configure_for_prefill(prompt.len(), slots[0].keys.len());
        }
        let qk_gpu = self.math.gpu.as_ref().filter(|gpu| gpu.use_qk_for_prefill(prompt.len()));
        let batch_qk = qk_gpu.is_some_and(|gpu| gpu.batch_qk);
        let mut qk_histories = qk_gpu.map(|_| {
            (0..slots.len()).map(|_| crate::hip::QkHistory::default()).collect::<Vec<_>>()
        });
        let batch_value = self.trace.is_none() && self.math.gpu.as_ref()
            .is_some_and(|g| g.uses_batch_values(prompt.len(), slots[0].keys.len(), batch_qk))
            && (batch_qk || qk_gpu.is_none());
        let resident = batch_qk && self.trace.is_none() && (continuing || slots[0].keys.is_empty())
            && self.math.gpu.as_ref().is_some_and(|g| {
                g.resident_qk_enabled(prompt.len(), batch_value)
                    && (g.can_split_tail_chunk() || prompt.len() % g.prefill_width != 1)
            });
        if let Some(gpu)=&self.math.gpu { gpu.q_gate_readback.take(); }
        let mut skipped_gate_reads=0usize;
        let mut value_handoffs=0;
        let reads_before = self.math.gpu.as_ref().map_or(0, |g| g.contiguous_gate_reads.get());
        let gpu_bias = batch_qk && batch_value && self.math.gpu.as_ref().is_some_and(|g|g.uses_score_bias());
        let device_probs = gpu_bias && self.math.gpu.as_ref().is_some_and(|g|g.uses_device_softmax());
        let mut boundary_file = std::env::var_os("INKLING_SCORE_BOUNDARY_DUMP")
            .map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
        let verify_bias=std::env::var_os("INKLING_VERIFY_RELATIVE_SINK").is_some();
        let mut projected_bias_batches=0usize;
        let mut verified_bias_values=0usize;
        let mut bias_states: Vec<_> = (0..if gpu_bias {slots.len()} else {0}).map(|_| crate::hip::ScoreBias::default()).collect();
        let mut resident_keys: Vec<_> = (0..if resident { slots.len() } else { 0 })
            .map(|_| crate::hip::ResidentKeys::default()).collect();
        let mut raw_queries = crate::hip::DeviceProjection::default();
        #[cfg(feature = "attention-profile")]
        let (mut path_time,mut restore_time) = (std::time::Duration::ZERO,std::time::Duration::ZERO);
        let mut value_histories = if batch_value {
            (0..slots.len()).map(|_| crate::hip::QkHistory::default()).collect()
        } else { Vec::new() };
        let mut transfers = crate::hip::ValueTransfers::default();
        if let Some(gpu)=&self.math.gpu { gpu.expert_gate_tiles.take(); gpu.control_uploads.take(); gpu.control_reads.take(); }
        #[cfg(feature = "attention-profile")]
        if let Some(gpu)=&self.math.gpu { gpu.copies.replace(Default::default()); gpu.q_submitted.take(); }
        let mut logits = Vec::new();
        let mut selected=None;
        #[cfg(feature = "attention-profile")]
        let mut query_gate_time = std::time::Duration::ZERO;
        #[cfg(feature = "attention-profile")]
        for timer in &self.math.projection_time { timer.set(std::time::Duration::ZERO); }
        let mut qk_batches = 0usize;
        let verify_routes = std::env::var_os("INKLING_VERIFY_ROUTES").is_some();
        let long_ffn = self.context >= 2048 && slots[0].keys.is_empty()
            && prompt.len() >= crate::hip::LONG_PREFILL_MIN_TOKENS
            && self.math.gpu.as_ref().is_some_and(|g| !g.shared_route_fp32());
        let enable_ffn_control = match std::env::var_os("INKLING_GPU_FFN_CONTROL").as_deref() {
            Some(v) if v=="1" => true,
            None => long_ffn,
            Some(v) if v=="0" => false,
            _ => return Err("INKLING_GPU_FFN_CONTROL must be 0 or 1".into()),
        };
        let enable_handoff = long_ffn || std::env::var_os("INKLING_FFN_DEVICE_HANDOFF").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        let verify_ffn_control=std::env::var_os("INKLING_VERIFY_FFN_CONTROL").is_some();
        let mut ffn_control_time=std::time::Duration::ZERO;
        let mut ffn_control_batches=0usize;
        let mut device_ffn=crate::hip::ResidentFfn::default();
        let mut handoff_batches=0usize;
        let mut routed_batches = 0usize;
        let mut resident_calls = 0usize;
        let mut down_calls = 0usize;
        let mut projection_calls = 0usize;
        let profile_moe = std::env::var_os("INKLING_PREFILL_MOE_TIMING").is_some();
        let timer = || profile_moe.then(std::time::Instant::now);
        let mut route_time = std::time::Duration::ZERO;
        let mut batch_time = std::time::Duration::ZERO;
        let mut route_calls = 0usize;
        let mut batch_attempts = 0usize;
        let mut individual = std::collections::BTreeMap::new();
        let mut expert_times = std::collections::BTreeMap::new();
        let (use_gpu_q5,use_gpu_q8_down,use_handoff) = self.math.gpu.as_ref().map_or((false,false,false),|gpu|gpu.prefill_expert_projections(long_ffn));
        let use_expert_mix=self.math.gpu.as_ref().is_some_and(|gpu|gpu.prefill_expert_mix()) && std::env::var_os("INKLING_VERIFY_EXPERT_SITU").is_none();
        let mut resident_q5_batches=0usize;
        let mut expert_mix_batches=0usize;
        let mut chain_batches=0usize;
        let mut chain_time=std::time::Duration::ZERO;
        let mut gpu_q8_down_batches=0usize;
        let mut gpu_q5_batches=0usize;
        let mut q5_batches = 0usize;
        let mut q8_down_batches = 0usize;
        let width = self.math.gpu.as_ref().map_or(4,|gpu|gpu.prefill_width);
        let (key_before, value_before) = self.math.gpu.as_ref().map_or((0, 0), |gpu| (gpu.key_calls.get(), gpu.value_calls.get()));
        let output_before = self.math.gpu.as_ref().map_or(0, |gpu| gpu.attention_output_calls.get());
        let tiled_o_before=self.math.gpu.as_ref().map_or(0,|g|g.tiled_o_calls.get());
        let tiled_before=self.math.gpu.as_ref().map_or(0,|g|g.tiled_q_gate_calls.get());
        let fused_before = self.math.gpu.as_ref().map_or(0, |gpu| gpu.attention_q_gate_calls.get());
        let grouped_before = self.math.gpu.as_ref().map_or(0,|gpu|gpu.grouped_calls.get());
        let long_control = width >= 8 && slots[0].keys.is_empty() && prompt.len() >= crate::hip::LONG_PREFILL_MIN_TOKENS;
        let batch_control = self.math.gpu.is_some() && match std::env::var_os("INKLING_PREFILL_BATCH_CONTROL").as_deref() {
            None => long_control,
            Some(value) if value == "1" => true,
            Some(value) if value == "0" => false,
            _ => return Err("INKLING_PREFILL_BATCH_CONTROL must be 0 or 1".into()),
        };
        let mut control_batches = 0usize;
        let batch_control_down = match std::env::var_os("INKLING_PREFILL_BATCH_CONTROL_DOWN").as_deref() {
            None => long_control,
            Some(value) if value == "1" => true,
            Some(value) if value == "0" => false,
            _ => return Err("INKLING_PREFILL_BATCH_CONTROL_DOWN must be 0 or 1".into()),
        };
        let control_norm=if width>=32 && !self.norm_order && self.math.gpu.as_ref().is_some_and(|g|g.use_control_norm(long_ffn)) {
            if std::env::var_os("INKLING_VERIFY_CONTROL_INPUT_NORM").is_some() { ControlInput::VerifyDevice } else { ControlInput::Device }
        } else {ControlInput::Host};
        let mut grouped_upload=match std::env::var_os("INKLING_CONTROL_QKV_UPLOAD").as_deref() {
            Some(v) if v=="1" => Some(crate::hip::QkvControlInputs::default()),
            None if long_ffn && control_norm!=ControlInput::Host => Some(crate::hip::QkvControlInputs::default()),
            Some(v) if v!="0" => return Err("INKLING_CONTROL_QKV_UPLOAD expects 0 or 1".into()),
            _ => None,
        };
        let group_results = match std::env::var_os("INKLING_CONTROL_QKV_READBACK").as_deref() {
            None => long_ffn && control_norm != ControlInput::Host && grouped_upload.is_some()
                && self.math.gpu.as_ref().is_some_and(|gpu| gpu.all_weights_resident() && gpu.device_routing()),
            Some(v) if v=="0" => false,
            Some(v) if v=="1" => true,
            _ => return Err("INKLING_CONTROL_QKV_READBACK expects 0 or 1".into()),
        };
        let validated_long = long_ffn && group_results && grouped_upload.is_some() && control_norm != ControlInput::Host;
        let project_bias=gpu_bias && self.trace.is_none() && self.math.gpu.as_ref().is_some_and(|g|g.projects_bias(validated_long));
        if let Some(gpu) = &self.math.gpu {
            gpu.select_q_gate_tile4(validated_long && project_bias && gpu.device_routing());
        }
        let default_handoff=self.math.gpu.as_ref()
            .is_some_and(|gpu|gpu.default_value_o_handoff(validated_long && project_bias));
        let value_handoff=resident && device_probs && self.math.gpu.as_ref()
            .is_some_and(|gpu|gpu.uses_value_o_handoff(default_handoff));
        let skip_gate_read = match std::env::var_os("INKLING_DEVICE_ONLY_Q_GATE").as_deref() {
            Some(v) if v=="1" => true,
            Some(v) if v=="0" => false,
            None => default_handoff && value_handoff,
            _ => return Err("INKLING_DEVICE_ONLY_Q_GATE expects 0 or 1".into()),
        };
        let expert_tile4_default=default_handoff && value_handoff && skip_gate_read && boundary_file.is_none();
        let use_control_projection = self.math.gpu.as_ref()
            .is_some_and(|gpu| gpu.uses_control_projection(default_handoff && width >= 32));
        let validated_resident_v = default_handoff && use_control_projection && skip_gate_read && !verify_bias;
        let resident_v = resident && batch_value && value_handoff && !self.norm_order &&
            boundary_file.is_none() && self.math.gpu.as_ref().is_some_and(|gpu|
                gpu.uses_resident_value(validated_resident_v)) &&
            (0..24).all(|layer| self.m.tensors.get(&format!("blk.{layer}.attn_v.weight"))
                .is_some_and(|t| t.format == 8 && t.dims.len() == 2 && t.dims[1] % 128 == 0));
        let mut raw_values: Vec<_> = (0..if resident_v {slots.len()} else {0})
            .map(|_| crate::hip::DeviceProjection::default()).collect();
        let post_o = resident_v && self.math.gpu.as_ref().is_some_and(|g|g.uses_post_o(validated_resident_v)) &&
            (0..24).all(|i|self.m.tensors.get(&format!("blk.{i}.attn_output.weight"))
                .is_some_and(|t|t.format==8 && t.dims==[3072,2304]) &&
                self.m.tensors.get(&format!("blk.{i}.attn_gate.weight")).is_some_and(|t|t.dims==[2304,3072]));
        let gpu_mix=post_o && !self.mmvq_graph_order && !self.norm_order && !verify_routes && !verify_ffn_control &&
            self.math.gpu.as_ref().is_some_and(|g|g.uses_ffn_mix(validated_resident_v && width >= 32)) &&
            (0..24).all(|i|self.m.tensors.get(&format!("blk.{i}.ffn_res_query.weight"))
                .is_some_and(|t| t.format==0 && t.dims.iter().product::<usize>()==2304));
        let next_attention_available = gpu_mix && use_control_projection && project_bias && grouped_upload.is_some()
            && device_probs && skip_gate_read && !verify_bias && width >= 32;
        let next_attention = match std::env::var_os("INKLING_PREFILL_NEXT_ATTENTION").as_deref() {
            None => next_attention_available && validated_resident_v &&
                self.math.gpu.as_ref().is_some_and(|gpu| gpu.all_weights_resident() && gpu.device_routing()),
            Some(v) if v == "0" => false,
            Some(v) if v == "1" => next_attention_available,
            _ => return Err("INKLING_PREFILL_NEXT_ATTENTION expects 0 or 1".into()),
        };
        let loop_handoff = match std::env::var_os("INKLING_PREFILL_LOOP_ATTENTION").as_deref() {
            None => false,
            Some(v) if v=="0" => false,
            Some(v) if v=="1" => next_attention && batch_control && batch_control_down && group_results
                && control_norm==ControlInput::Device && self.math.gpu.as_ref().is_some_and(|g|g.has_gpu_control()),
            _ => return Err("INKLING_PREFILL_LOOP_ATTENTION expects 0 or 1".into()),
        };
        // Check every visit before allowing a whole chunk to keep its snapshots on device.
        let mut direct_visits = [false; 49];
        if next_attention {
            for visit in 0..48 {
                let in_loop = (18..42).contains(&visit);
                if in_loop && !loop_handoff { continue; }
                let layer = if visit < 18 { visit } else if in_loop { 6 + (visit-18)%12 } else { visit - 24 };

                let tensor = |name: &str| self.m.tensors.get(&format!("blk.{layer}.{name}.weight"));
                let control_supported = !in_loop || ["q","k","v"].iter().all(|c|
                    [("down",[4608,64]),("gain",[64,2304]),("forget",[64,2304])].iter().all(|(suffix,shape)|
                        tensor(&format!("loop_{c}_ctrl_{suffix}")).is_some_and(|t|t.format==0 && t.dims==*shape)));
                direct_visits[visit] = control_supported && ["attn_q","attn_gate","attn_k","attn_v","attn_rel"].iter()
                    .all(|n| tensor(n).is_some_and(|t| t.format == 8 && t.dims[0] == 2304))
                    && tensor("attn_sink_proj").is_some_and(|t| t.format == 30)
                    && (tensor("attn_norm").is_some() || ["k","v"].iter().all(|c|
                        tensor(&format!("attn_{c}_conv_proj")).is_some_and(|t| t.format == 30 && t.dims == [2304,32])))
                    && tensor("attn_res_query").is_none_or(|t| t.format == 0 &&
                        matches!(t.dims.iter().product::<usize>(),2304|6912));
            }
        }
        let keep_conv_params = match std::env::var_os("INKLING_RESIDENT_KV_PARAMS").as_deref() {
            None => false, Some(v) if v=="0" => false, Some(v) if v=="1" => true,
            _ => return Err("INKLING_RESIDENT_KV_PARAMS expects 0 or 1".into()),
        };
        let gpu_snapshot = match std::env::var_os("INKLING_RESIDENT_SNAPSHOT").as_deref() {
            None => false, Some(v) if v=="0" => false,
            Some(v) if v=="1" => gpu_mix && control_norm==ControlInput::Device,
            _ => return Err("INKLING_RESIDENT_SNAPSHOT expects 0 or 1".into()),
        };
        let message_mode=match std::env::var_os("INKLING_LOOP_MESSAGES").as_deref() {
            None=>false,Some(v) if v=="0"=>false,Some(v) if v=="1"=>loop_handoff && gpu_snapshot && enable_handoff && enable_ffn_control && self.batch_down
                && self.math.gpu.as_ref().is_some_and(|g|g.has_planar_loop() && g.has_ffn_handoff() && g.device_routing())
                && (6..18).all(|l|self.m.tensors.get(&format!("blk.{l}.loop_msg_query.weight")).is_some_and(|t|t.format==0 && t.dims.iter().product::<usize>()==4*2304)
                    && self.m.tensors.get(&format!("blk.{l}.ffn_gate_up_exps.weight")).is_some_and(|t|t.format==40)
                    && self.m.tensors.get(&format!("blk.{l}.ffn_down_exps.weight")).is_some_and(|t|t.format==40)
                    && self.math.supports_prefill_down_batch(&format!("blk.{l}.ffn_down_exps.weight"))),
            _=>return Err("INKLING_LOOP_MESSAGES expects 0 or 1".into()),
        };
        let resident_boundaries = match std::env::var("INKLING_RESIDENT_BOUNDARIES").as_deref() {
            Ok("1") => message_mode && direct_visits[1..48].iter().all(|&supported| supported)
                && boundary_file.is_none(),
            Ok("0") | Err(_) => false,
            _ => return Err("INKLING_RESIDENT_BOUNDARIES expects 0 or 1".into()),
        };
        let mut boundary_chunks = 0usize;
        let mut final_logits_bytes=0usize;
        let mut final_state_bytes = 0usize;
        let mut prelude_device=crate::hip::DeviceProjection::default();
        let mut bank_block=crate::hip::DeviceProjection::default();
        let mut bank_out=crate::hip::DeviceProjection::default();
        let mut messages_gpu:[crate::hip::ResidentFfn;4]=Default::default();
        let mut message_batches=0usize;
        let mut snapshot_gpu_batches=0;
        let mut snapshot_reuse_batches=0;
        let mut conv_storage = crate::hip::DeviceProjection::default();
        let mut conv_batches = 0usize;
        let mut conv_elements = 0usize;
        let copies_at_entry = self.math.gpu.as_ref().map(|g|g.copy_calls.get()).unwrap_or_default();
        let mut planar_batches = 0usize;
        let mut loop_direct_batches = 0usize;
        let mut direct_batches = 0usize;
        let mut attention_mix_scratch = crate::hip::ResidentFfn::default();
        let mut ffn_rings:Vec<_>=(0..if gpu_mix {slots.len()} else {0}).map(|_|crate::hip::DeviceProjection::default()).collect();
        let mut stream_device=crate::hip::DeviceProjection::default();
        let mut snapshots=crate::hip::DeviceProjection::default();
        let (mut mix_batches,mut snapshot_upload,mut mix_read,mut expert_upload,mut next_read,mut ffn_tail)=(0usize,0usize,0usize,0usize,0usize,0usize);
        let mut o_rings:Vec<_>=(0..if post_o {slots.len()} else {0}).map(|_|crate::hip::DeviceProjection::default()).collect();
        let avoid_single_tail = self.math.gpu.as_ref().is_some_and(|g| g.can_split_tail_chunk());
        let chunk_list = prefill_chunk_slices(prompt, width, avoid_single_tail);
        let retain=keep_history && resident_boundaries && resident_v && gpu_mix && post_o &&
            (continuing || (reuse==0 && chunk_list.iter().all(|c|c.len()>=2)));
        if continuing && !retain {return Err("full small batch requires resident prefill kernels".into());}
        let kv_capacity=if committed.is_some() {reuse+prompt.len()} else if retain {self.context} else {prompt.len()};
        let value_capacity=if committed.is_some() {kv_capacity} else {self.context};
        if continuing {
            for (i,slot) in slots.iter_mut().enumerate() {
                let h=slot.batch_history.take().unwrap();
                resident_keys[i]=h.keys;
                raw_values[i]=h.raw_values;
                value_histories[i]=h.values;
                o_rings[i]=h.o_ring;
                ffn_rings[i]=h.ffn_ring;
            }
        }
        let mut o_residual=crate::hip::DeviceProjection::default();
        let mut residual_rows=Vec::new();
        let (mut post_batches,mut residual_bytes,mut raw_o_bytes,mut stream_bytes,mut tail_bytes)=(0usize,0usize,0usize,0usize,0usize);
        let mut resident_v_batches = 0;
        let mut control_handoffs=0;
        let mut control_gpu_calls = 0;
        let mut control_down_calls = 0;
        let mut control_down_time = std::env::var_os("INKLING_PREFILL_STAGE_TIMING").map(|_| std::time::Duration::ZERO);
        let mut chunks = chunk_list.into_iter().peekable();
        // Consecutive wall-clock intervals. Nested MoE timers are diagnostic only.
        let mut mark = std::env::var_os("INKLING_PREFILL_STAGE_TIMING").map(|_| std::time::Instant::now());
        let mut stages = std::collections::BTreeMap::<&str, std::time::Duration>::new();
        let profile = if continuing && matches!(prompt.len(),7|8) {
            self.math.gpu.as_ref().map(|gpu| gpu.start_batch_profile(slots.len())).transpose()?.flatten()
        } else { None };
        let profile_start = profile.as_ref().map(|_| std::time::Instant::now());
        let mut finish_stage = |name: &'static str| -> Result<()> {
            if let Some(timer) = &profile {
                if !matches!(name, "logits" | "cleanup" | "kv_restore") { timer.mark(name)?; }
            }
            if let Some(previous) = mark.as_mut() {
                let now = std::time::Instant::now();
                *stages.entry(name).or_default() += now - *previous;
                *previous = now;
            }
            Ok(())
        };
        let mut embedding_batches=0usize;
        let mut embedding_offset=0usize;
        let batch_min=if retain {2} else {8};
        let use_verify_scratch = self.math.gpu.as_ref().is_some_and(|g| g.verify_graph_ids_override_active());
        let verify_scratch_slot = if use_verify_scratch {
            let mut vs = self.math.gpu.as_ref().unwrap().verify_graph_take_scratch()?;
            if gpu_bias && vs.bias_states.len() == slots.len() {
                std::mem::swap(&mut bias_states, &mut vs.bias_states);
            }
            std::mem::swap(&mut raw_queries, &mut vs.raw_queries);
            std::mem::swap(&mut device_ffn, &mut vs.device_ffn);
            if grouped_upload.is_some() && vs.grouped_upload.is_some() {
                std::mem::swap(&mut grouped_upload, &mut vs.grouped_upload);
            }
            std::mem::swap(&mut prelude_device, &mut vs.prelude_device);
            std::mem::swap(&mut bank_block, &mut vs.bank_block);
            std::mem::swap(&mut bank_out, &mut vs.bank_out);
            std::mem::swap(&mut messages_gpu, &mut vs.messages_gpu);
            std::mem::swap(&mut conv_storage, &mut vs.conv_storage);
            std::mem::swap(&mut attention_mix_scratch, &mut vs.attention_mix_scratch);
            std::mem::swap(&mut stream_device, &mut vs.stream_device);
            std::mem::swap(&mut snapshots, &mut vs.snapshots);
            std::mem::swap(&mut o_residual, &mut vs.o_residual);
            Some(vs)
        } else { None };
        let run=(|| -> Result<bool> {
        let embedding_ids=if self.image_embeds.is_none() && resident_boundaries && prompt.len()>=batch_min && direct_visits[0] &&
            self.math.gpu.as_ref().is_some_and(|g|g.has_resident_embedding()) &&
            !self.m.tensors.contains_key("blk.0.attn_res_query.weight") {
            let info=self.m.info("token_embd.weight")?;
            if info.format!=8 || info.dims.len()!=2 || info.dims[0]!=2304 || info.row_bytes!=72*34 {
                return Err("invalid resident Q8_0 embedding table".into());
            }
            if use_verify_scratch {
                Some(crate::hip::DeviceProjection::default())
            } else {
                Some(self.math.gpu.as_ref().unwrap().upload_embedding_ids(prompt,info.dims[1])?)
            }
        } else {None};
        while let Some(ids) = chunks.next() {
            let mut direct_visits = direct_visits;
            let resident_chunk = resident_boundaries && ids.len() >= batch_min;
            if resident_chunk {
                boundary_chunks += 1;
                direct_visits[48] = true; // Final logits consume only the last prompt row.
            } else {
                for visit in (6..48).step_by(6) { direct_visits[visit] = false; }
            }
            if ids.len() < batch_min { direct_visits[18..42].fill(false); }
            let first_position = slots[0].keys.len();
            direct_visits[0]=resident_chunk && embedding_ids.is_some();
            let mut tokens = if let Some(storage)=embedding_ids.as_ref().filter(|_|direct_visits[0]) {
                let vocab=self.m.info("token_embd.weight")?.dims[1];
                self.math.gpu.as_ref().unwrap().embed_tokens(storage,embedding_offset,ids.len(),
                    self.m.rows("token_embd.weight",0,vocab)?,&self.m.floats("token_embd_norm.weight")?,&mut o_residual)?;
                embedding_batches+=1;
                (0..ids.len()).map(|_|TokenState::default()).collect()
            } else { ids
                .iter()
                .enumerate()
                .map(|(local_i, &id)| {
                    let x = if let Some(img_vec) = self.image_embeds.as_ref().and_then(|m| m.get(&(embedding_offset + local_i))) {
                        // Inkling 2 Mini vision spec: do NOT apply token_embd_norm to encoded image embeddings.
                        img_vec.clone()
                    } else {
                        self.embedding(id)?
                    };
                    Ok(TokenState {
                        x,
                        ..Default::default()
                    })
                })
                .collect::<Result<Vec<_>>>()? };
            embedding_offset+=ids.len();
            finish_stage("embedding")?;
            for (visit, slot) in slots.iter_mut().enumerate() {
                if cancelled() {
                    return Ok(false);
                }
                // The 12 loop layers each have independent histories on their three visits.
                let (layer, graph_slot) = match visit {
                    0..=17 => (visit, visit),
                    18..=41 => (6 + (visit - 18) % 12, visit + 6),
                    _ => (visit - 24, visit - 24),
                };
                let prefix = format!("blk.{layer}");
                let group_control = batch_control && tokens.len() >= batch_min && (18..42).contains(&visit)
                    && ["q","k","v"].iter().all(|c| ["gain","forget"].iter().all(|s|
                        self.m.tensors.get(&format!("{prefix}.loop_{c}_ctrl_{s}.weight")).is_some_and(|t| t.format==0)));
                let use_messages=message_mode && group_control;
                if message_mode && tokens.len()>=batch_min {
                    let gpu=self.math.gpu.as_ref().unwrap();
                    if visit==6 { gpu.save_loop_rows(&o_residual,0,tokens.len(),&mut prelude_device)?; }
                    if matches!(visit,18|30) {
                        gpu.save_loop_rows(&snapshots,2,tokens.len(),&mut bank_block)?;
                        gpu.save_loop_rows(&o_residual,0,tokens.len(),&mut bank_out)?;
                    }
                    if use_messages {
                        let queries=self.m.floats(&format!("{prefix}.loop_msg_query.weight"))?;
                        gpu.mix_messages(&bank_out,&bank_block,tokens.len(),&queries,&mut messages_gpu)?;
                        message_batches+=1;
                    }
                }
                if let Some(timer) = &profile { timer.mark("loop_messages")?; }
                let mut prepared = Vec::with_capacity(tokens.len());
                if direct_visits[visit] {
                    let query_name = format!("{prefix}.attn_res_query.weight");
                    let query = self.m.tensors.contains_key(&query_name).then(||self.m.floats(&query_name)).transpose()?;
                    let gpu = self.math.gpu.as_ref().unwrap();
                    let storage = grouped_upload.as_mut().unwrap();
                    // Loop revisits restart from the prelude with the first snapshot.
                    let source = if resident_chunk && matches!(visit,18|30) { &prelude_device } else { &o_residual };
                    if let Some(tap) = tap.as_deref_mut().filter(|t| t.requests(FeaturePoint::VisitInput(visit))) {
                        gpu.tap_projection(tap, visit, embedding_offset - ids.len(), ids.len(), source)?;
                    }
                    let depth = if resident_chunk { layer.div_ceil(6) } else { tokens[0].blocks.len() };
                    let planar = gpu.prepare_next_attention(source,&snapshots,depth,tokens.len(),
                        query.as_deref(),&mut attention_mix_scratch,storage,group_control)?;
                    planar_batches += usize::from(planar);
                    if use_messages { prepared.resize_with(tokens.len(),||(Vec::new(),None)); loop_direct_batches+=1; } else if group_control {
                        let query = self.m.floats(&format!("{prefix}.loop_msg_query.weight"))?;
                        for token in &tokens {
                            let (bank,out) = token.bank.as_ref().expect("loop bank initialized");
                            prepared.push((Vec::new(), Some(mix(bank,out,&query,self.mmvq_graph_order))));
                        }
                        loop_direct_batches += 1;
                    } else {
                        let shared = format!("{prefix}.attn_norm.weight");
                        let scale = |c:&str| if self.m.tensors.contains_key(&shared) { self.m.floats(&shared) }
                            else { self.m.floats(&format!("{prefix}.attn_{c}_inp_norm.weight")) };
                        let scales = [scale("q")?,scale("k")?,scale("v")?];
                        gpu.pack_control_results(storage,scales.each_ref().map(|s|s.as_ref()))?;
                        prepared.resize_with(tokens.len(), || (Vec::new(), None));
                        direct_batches += 1;
                    }
                } else { for (offset, token) in tokens.iter_mut().enumerate() {
                    self.position = first_position + offset;
                    if visit == 6 {
                        token.prelude = token.x.clone();
                        token.initial = token.blocks.clone();
                    }
                    if visit == 18 || visit == 30 {
                        token.bank = Some((
                            token.blocks[token.initial.len() + 1..].to_vec(),
                            norm(&token.x, self.norm_order),
                        ));
                        token.x.clone_from(&token.prelude);
                        token.blocks.clone_from(&token.initial);
                    }
                    if let Some(tap) = tap.as_deref_mut().filter(|t| t.requests(FeaturePoint::VisitInput(visit))) {
                        tap.write_host(self.math.gpu.as_ref().ok_or("feature capture requires HIP")?,
                            FeaturePoint::VisitInput(visit), embedding_offset - ids.len() + offset, &token.x)?;
                    }
                    let messages = if !use_messages && (18..42).contains(&visit) {
                        let (bank, out) = token.bank.as_ref().expect("loop bank initialized");
                        Some(mix(
                            bank,
                            out,
                            &self.m.floats(&format!("{prefix}.loop_msg_query.weight"))?,
                            self.mmvq_graph_order,
                        ))
                    } else {
                        None
                    };
                    let attention = if use_messages { Vec::new() } else if group_control { self.attention_mix(layer,&token.x,&token.blocks)? }
                        else { self.attention_inputs(layer, &token.x, &token.blocks, messages.as_deref())? };
                    prepared.push((attention, messages));
                }}
                if use_messages && !direct_visits[visit] {
                    let source=if matches!(visit,18|30) {&prelude_device} else {&o_residual};
                    let name=format!("{prefix}.attn_res_query.weight");
                    let query=self.m.tensors.contains_key(&name).then(||self.m.floats(&name)).transpose()?;
                    self.math.gpu.as_ref().unwrap().prepare_next_attention(source,&snapshots,tokens[0].blocks.len(),tokens.len(),
                        query.as_deref(),&mut attention_mix_scratch,grouped_upload.as_mut().unwrap(),true)?;
                }
                if post_o && !gpu_mix && layer % 6 != 0 {
                    residual_rows.clear();
                    for token in &tokens { residual_rows.extend_from_slice(&token.x); }
                    self.math.gpu.as_ref().unwrap().upload_post_o_residual(&mut o_residual,&residual_rows)?;
                    residual_bytes+=residual_rows.len()*4;
                }
                if gpu_mix && layer%6==0 {
                    let upload = !gpu_snapshot || (visit==0 && !direct_visits[0]);
                    residual_rows.clear();
                    if upload || !resident_chunk { for token in &mut tokens {
                        let snapshot=norm(&token.x,self.norm_order);
                        if upload { residual_rows.extend_from_slice(&snapshot); }
                        if !resident_chunk {token.blocks.push(snapshot);}
                    }}
                    let gpu=self.math.gpu.as_ref().unwrap();
                    let depth=if resident_chunk { layer/6+1 } else { tokens[0].blocks.len() };
                    if upload {
                        gpu.store_mix_snapshot(&mut snapshots,depth,tokens.len(),&residual_rows)?;
                        snapshot_upload+=residual_rows.len()*4;
                    } else if matches!(visit,18|30) {
                        // Both revisits restart from the prelude saved at visit 6.
                        // Later layers only write deeper snapshot slots within this chunk.
                        snapshot_reuse_batches+=1;
                    } else {
                        gpu.normalize_snapshot(&o_residual,&mut snapshots,depth,tokens.len())?;
                        snapshot_gpu_batches+=1;
                    }
                }
                let swa = self.m.tensors.contains_key(&format!("{prefix}.attn_norm.weight"));
                let handoff_requested = use_control_projection && group_control && project_bias && value_handoff && skip_gate_read && self.m.info(&format!("{prefix}.attn_output.weight"))?.format==8 && self.m.info(&format!("{prefix}.attn_output.weight"))?.dims[0]==3072 &&
                    boundary_file.is_none() && !verify_bias &&
                    ["attn_q","attn_gate","attn_k","attn_v","attn_rel"].iter().all(|name|
                        self.m.tensors.get(&format!("{prefix}.{name}.weight")).is_some_and(|t|t.format==8 && t.dims[0]==2304)) &&
                    self.m.info(&format!("{prefix}.attn_gate.weight"))?.dims[1]==3072 &&
                    self.m.info(&format!("{prefix}.attn_sink_proj.weight"))?.format==30 &&
                    (swa || ["k","v"].iter().all(|c|self.m.tensors.get(&format!("{prefix}.attn_{c}_conv_proj.weight"))
                        .is_some_and(|t|t.format==30 && t.dims==[2304,32])));
                if let Some(timer) = &profile { timer.mark("attention_residual_prepare")?; }
                let retained_control = if direct_visits[visit] && !group_control {true} else if group_control {
                    control_batches += 1;
                    self.finish_control_batch(&prefix, &mut prepared, batch_control_down,control_norm,grouped_upload.as_mut(),group_results,
                        handoff_requested, direct_visits[visit], use_messages.then_some(&messages_gpu), &mut control_gpu_calls, &mut control_down_calls, control_down_time.as_mut())?
                } else {false};
                let control = grouped_upload.as_ref().filter(|_|retained_control);
                if retained_control && group_control {control_handoffs+=1;}
                finish_stage("attention_input")?;
                #[cfg(feature = "attention-profile")]
                let started = std::time::Instant::now();
                let gate_name = format!("{prefix}.attn_gate.weight");
                let output_name=format!("{prefix}.attn_output.weight");
                let gate_width=self.m.info(&gate_name)?.dims.get(1).copied().ok_or("invalid gate matrix")?;
                let output_tensor=self.m.info(&output_name)?;
                let resident_output=value_handoff && output_tensor.format==8 && output_tensor.dims.len()==2 &&
                    output_tensor.dims[0]==gate_width;
                let device_only=skip_gate_read && resident_output && boundary_file.is_none();
                let project = |channel:usize,name:&str, second:Option<&str>,target| -> Result<Vec<f32>> {
                    let gpu=self.math.gpu.as_ref().ok_or("missing control projection backend")?;
                    let weights=|name:&str| -> Result<&[u8]> {self.m.rows(name,0,self.m.info(name)?.dims[1])};
                    let values=gpu.project_attention_q8(self.m.cache_id,weights(name)?,second.map(weights).transpose()?,
                        self.m.info(name)?.row_bytes,crate::hip::ProjectionInputs::Control(control.unwrap(),channel),name,target)?;
                    let counter=[&gpu.attention_q_gate_calls,&gpu.key_calls,&gpu.value_calls][channel];
                    counter.set(counter.get()+1);
                    Ok(values)
                };
                let qname=format!("{prefix}.attn_q.weight");
                let target=resident.then(||crate::hip::ProjectionTarget {device_only,data:&mut raw_queries,token_offset:0,capacity:width});
                let [gates,queries]=if retained_control {
                    project(0,&gate_name,Some(&qname),target)?;
                    [Vec::new(),Vec::new()]
                } else {
                    let rows:Vec<_>=prepared.iter().map(|(a,_)|a[0].as_slice()).collect();
                    self.math.project_attention_to(&self.m,[&gate_name,&qname],&rows,target)?
                };
                #[cfg(feature = "attention-profile")]
                { query_gate_time += started.elapsed(); }
                finish_stage("q_gate")?;
                let kname=format!("{prefix}.attn_k.weight");
                let target=resident.then(||crate::hip::ProjectionTarget {device_only:true,data:&mut resident_keys[visit].raw,token_offset:first_position,capacity:kv_capacity});
                let [keys]=if retained_control {
                    project(1,&kname,None,target)?;
                    [Vec::new()]
                } else {
                    let rows:Vec<_>=prepared.iter().map(|(a,_)|a[1].as_slice()).collect();
                    self.math.project_attention_to(&self.m,[&kname],&rows,target)?
                };
                finish_stage("k")?;
                let vname=format!("{prefix}.attn_v.weight");
                let target=resident_v.then(||crate::hip::ProjectionTarget {device_only:true,data:&mut raw_values[visit],
                    token_offset:first_position,capacity:kv_capacity});
                let [values]=if retained_control {
                    let flat=project(2,&vname,None,target)?;
                    [flat.chunks_exact(self.m.info(&vname)?.dims[1]).map(<[f32]>::to_vec).collect()]
                } else {
                    let rows:Vec<_>=prepared.iter().map(|(a,_)|a[2].as_slice()).collect();
                    self.math.project_attention_to(&self.m,[&vname],&rows,target)?
                };
                // KV history must advance in token order before batching the output projection.
                finish_stage("v")?;
                let mut device_output=None;
                let mut attended = Vec::with_capacity(tokens.len());
                let mut loop_messages = Vec::with_capacity(tokens.len());
                if batch_qk || batch_value {
                    let mut clipped = Vec::with_capacity(tokens.len());
                    let mut dynamic = Vec::new();
                    let keep_params = keep_conv_params && resident_v && !swa && retained_control
                        && raw_values[visit].rows == 1024 && resident_keys[visit].raw.rows == 1024;
                    if keep_params { conv_batches+=1; conv_elements+=tokens.len()*64; }
                    if resident {
                        let conv_params = if let Some(storage)=control.filter(|_|!swa) {
                            self.math.gpu.as_ref().unwrap().control_conv_params(storage,
                                self.m.rows(&format!("{prefix}.attn_k_conv_proj.weight"),0,32)?,
                                self.m.rows(&format!("{prefix}.attn_v_conv_proj.weight"),0,32)?, &mut conv_storage, keep_params)?
                        } else {Vec::new()};
                        if resident_v {
                            let mut v_dynamic=Vec::new();
                            if !swa {
                                if retained_control {
                                    for params in conv_params.chunks_exact(64) {
                                        dynamic.extend_from_slice(&params[..32]);
                                        v_dynamic.extend_from_slice(&params[32..]);
                                    }
                                } else {
                                    for (attention,_) in &prepared {
                                        dynamic.extend(self.mm(&format!("{prefix}.attn_k_conv_proj.weight"),&attention[1])?);
                                        v_dynamic.extend(self.mm(&format!("{prefix}.attn_v_conv_proj.weight"),&attention[2])?);
                                    }
                                }
                            }
                            self.math.gpu.as_ref().unwrap().prepare_values(&raw_values[visit],&mut value_histories[visit],
                                &self.m.floats(&format!("{prefix}.attn_v_conv.weight"))?,&v_dynamic,keep_params.then_some(&conv_storage),first_position,ids.len(),value_capacity)?;
                            slot.values.resize_with(first_position+ids.len(),Vec::new);
                            slot.keys.resize_with(first_position+ids.len(),Vec::new);
                            resident_v_batches+=1;
                            self.position=first_position+ids.len()-1;
                        } else {
                            for (offset, ((attention, _), value)) in prepared.iter().zip(values).enumerate() {
                                self.position = first_position + offset;
                                if retained_control {
                                    let v_params=if swa {None} else {
                                        let params=&conv_params[offset*64..][..64];
                                        dynamic.extend_from_slice(&params[..32]);
                                        Some(params[32..].to_vec())
                                    };
                                    self.append_convolved_kv(layer,slot,2,"v",value,v_params)?;
                                } else {
                                if !swa {
                                    dynamic.extend(self.mm(&format!("{prefix}.attn_k_conv_proj.weight"), &attention[1])?);
                                }
                                self.append_kv(layer,slot,attention,2,"v",value,swa)?;
                                }
                                // CPU decode receives these rows in bulk once prefill is complete.
                                slot.keys.push(Vec::new());
                            }
                        }
                    } else {
                        for (offset, (((attention, _), query), pair)) in prepared.iter().zip(queries)
                            .zip(keys.into_iter().zip(values)).enumerate() {
                            self.position = first_position + offset;
                            clipped.push(self.prepare_attention_history(layer, slot, attention, query, [pair.0, pair.1])?);
                        }
                    }
                    #[cfg(feature = "attention-profile")]
                    let started = std::time::Instant::now();
                    finish_stage("attention_history")?;
                    let window = self.attention_window(layer)?;
                    if gpu_bias {
                        let heads = gate_width/128;
                        let rel_name=format!("{prefix}.attn_rel.weight");
                        let sink_name=format!("{prefix}.attn_sink_proj.weight");
                        let supported=project_bias && heads==24 && self.m.info(&rel_name)?.format==8
                            && self.m.info(&sink_name)?.format==30;
                        if supported {
                            let inputs:Vec<_>=if retained_control {Vec::new()} else {prepared.iter().flat_map(|(v,_)|v[0].iter().copied()).collect()};
                            let result=self.math.gpu.as_ref().unwrap().project_bias(&mut bias_states[visit],
                                &self.m.floats(&format!("{prefix}.attn_rel_bias.weight"))?,
                                self.m.rows(&rel_name,0,heads*16)?,self.m.rows(&sink_name,0,heads)?,
                                &self.m.floats(&format!("{prefix}.attn_rel_clip.weight"))?,&inputs,control,heads,verify_bias)?;
                            projected_bias_batches+=1;
                            if let Some(timer) = &profile { timer.mark("relative_sink")?; }
                            if let Some((raw,params))=result {
                                for (token,(attention,_)) in prepared.iter().enumerate() {
                                    let reference=self.mm(&rel_name,&attention[0])?;
                                    let (mut clipped,sink)=self.relative_and_sink(layer,&attention[0])?;
                                    clipped.extend(sink);
                                    for (label,actual,expected) in [("raw",&raw[token*heads*16..],reference),
                                        ("clipped/sink",&params[token*heads*17..],clipped)] {
                                        if let Some(index)=actual.iter().zip(&expected).position(|(a,b)|a.to_bits()!=b.to_bits()) {
                                            return Err(format!("relative/sink {label} mismatch at layer {layer} token {token} component {index}: {} vs {}",actual[index],expected[index]).into());
                                        }
                                        verified_bias_values+=expected.len();
                                    }
                                }
                            }
                        } else {
                            let mut params = Vec::with_capacity(ids.len()*heads*17);
                            for (attention, _) in &prepared {
                                let (rel,sinks) = self.relative_and_sink(layer,&attention[0])?;
                                if rel.len()!=heads*16 || sinks.len()!=heads { return Err("invalid relative bias projections".into()); }
                                params.extend(rel);
                                params.extend(sinks);
                            }
                            self.math.gpu.as_ref().unwrap().prepare_score_bias(&mut bias_states[visit],
                                &self.m.floats(&format!("{prefix}.attn_rel_bias.weight"))?, &params)?;
                        }
                    }
                    let bias = bias_states.get(visit);
                    let fused_value = resident_v && device_probs && bias.is_some() &&
                        self.context <= 8192 && self.math.gpu.as_ref().is_some_and(|gpu| gpu.uses_fused_bias_value(ids.len()));
                    let committed_visit=committed.and_then(|slots|slots[visit].batch_history.as_ref());
                    if committed.is_some() && (!fused_value || !self.math.gpu.as_ref().is_some_and(|g|g.has_segmented_attention(ids.len())) || committed_visit.is_none()) {
                        return Err("staging requires segmented QK and value kernels".into());
                    }
                    let scores = if batch_qk {
                        let history = &mut qk_histories.as_mut().expect("batch QK histories")[visit];
                        let gpu = self.math.gpu.as_ref().expect("batch QK backend");
                        let scores = if resident {
                            gpu.resident_qk_scores(&raw_queries,&mut resident_keys[visit],
                                &self.m.floats(&format!("{prefix}.attn_q_clip.weight"))?,
                                &self.m.floats(&format!("{prefix}.attn_k_conv.weight"))?,
                                &dynamic, keep_params.then_some(&conv_storage), first_position, ids.len(), kv_capacity, window, bias, fused_value,committed_visit)?
                        } else {
                            gpu.batch_qk_scores(history, &slot.keys, &clipped, window, self.context, bias)?
                        };
                        #[cfg(feature = "attention-profile")]
                        if let Some(start) = gpu.q_submitted.take() { path_time += start.elapsed(); }
                        #[cfg(feature = "attention-profile")]
                        {
                            let elapsed = started.elapsed();
                            self.attention_profile.grouped_qk += elapsed;
                            self.attention_profile.score += elapsed;
                        }
                        qk_batches += 1;
                        scores
                    } else { Vec::new() };
                    finish_stage("attention_qk")?;
                    let mut unread = scores.as_slice();
                    let mut probs = Vec::new();
                    if device_only {
                        skipped_gate_reads+=1;
                        self.position=first_position+ids.len()-1;
                        loop_messages.extend(prepared.into_iter().map(|(_,messages)|messages));
                    } else {
                        for (offset, ((attention, messages), gate)) in prepared.into_iter().zip(&gates).enumerate() {
                            // With precomputed scores only the query shape is used by the softmax loop.
                            let q = if resident { gate.as_slice() } else { &clipped[offset] };
                            self.position = first_position + offset;
                            let end = self.position + 1;
                            let visible = if batch_qk && !device_probs {
                                let (visible, rest) = unread.split_at(end.min(window) * (q.len() / 128));
                                unread = rest;
                                Some(visible)
                            } else { None };
                            let mut captured = Vec::new();
                            let capture = boundary_file.is_some() && matches!(layer,0|5) && (1023..=1025).contains(&end);
                            if device_probs {
                                if capture {
                                    captured = self.math.gpu.as_ref().unwrap().capture_device_softmax(
                                        first_position+1,ids.len(),offset,gate.len()/128,window)?;
                                }
                            } else if gpu_bias {
                                let n=end.min(window);
                                let mut row=Vec::with_capacity(n+1);
                                for head in visible.expect("batched GPU scores").chunks_exact(n) {
                                    row.clear();
                                    row.extend_from_slice(head);
                                    row.push(0.); // Extra sink entry participates in normalization.
                                    if capture { captured.extend_from_slice(&row); }
                                    super::softmax(&mut row);
                                    if capture { captured.extend_from_slice(&row); }
                                    probs.extend_from_slice(&row[..n]);
                                }
                            } else {
                                let row = self.finish_gated_attention(layer, slot, end, &attention, gate, q, visible,
                                    batch_value.then_some(&mut probs), capture.then_some(&mut captured))?;
                                if !batch_value { attended.push(row); }
                            }
                            if capture {
                                use std::io::Write;
                                let file = boundary_file.as_mut().unwrap();
                                for header in [layer,end,end.min(window),gate.len()/128,captured.len()] {
                                    file.write_all(&(header as u32).to_le_bytes())?;
                                }
                                for v in captured { file.write_all(&v.to_le_bytes())?; }
                            }
                            loop_messages.push(messages);
                        }
                    }
                    finish_stage("attention_score_probs")?;
                    if batch_value {
                        #[cfg(feature = "attention-profile")]
                        let started = std::time::Instant::now();
                        let width = gate_width;
                        let tensor=self.m.info(&output_name)?;
                        let projection=if resident_output {
                            Some((&raw_queries,self.m.rows(&output_name,0,tensor.dims[1])?,tensor.dims[1]))
                        } else {None};
                        let conv_weights=if post_o {Some(self.m.floats(&format!("{prefix}.attn_post_conv.weight"))?)} else {None};
                        let post=conv_weights.as_deref().map(|weights|(&mut o_rings[visit],weights,(layer%6!=0).then_some(&o_residual)));
                        let out = self.math.gpu.as_ref().expect("batch value backend").batch_values(
                            &mut value_histories[visit], &slot.values, &probs, width / 128, ids.len(),
                            window, value_capacity, &mut transfers,device_probs,bias.filter(|_| fused_value).map(|b|(b,&resident_keys[visit])),projection,post,gpu_mix.then_some(&mut stream_device),committed_visit,profile.as_deref())?;
                        if post_o {post_batches+=1; stream_bytes+=out.len()*4;}
                        else if projection.is_some(){raw_o_bytes+=out.len()*4;}
                        let rows: Vec<_> = out.chunks_exact(projection.map_or(width,|(_,_,n)|n)).map(<[f32]>::to_vec).collect();
                        #[cfg(feature = "attention-profile")]
                        { self.attention_profile.value += started.elapsed(); }
                        finish_stage("attention_value")?;
                        if projection.is_some() {
                            value_handoffs+=1;
                            device_output=Some(rows);
                        } else {
                        for (offset, (row, gate)) in rows.into_iter().zip(&gates).enumerate() {
                            self.position = first_position + offset;
                            attended.push(self.apply_attention_gate(layer, row, gate)?);
                        }
                        }
                    }
                    debug_assert!(unread.is_empty());
                } else {
                    let gate_query = gates.into_iter().zip(queries);
                    let key_value = keys.into_iter().zip(values);
                    for (offset, ((attention, messages), ((gate, query), (key, value)))) in
                        prepared.into_iter().zip(gate_query.zip(key_value)).enumerate()
                    {
                        self.position = first_position + offset;
                        attended.push(self.gated_attention(layer, slot, attention, gate, query, [key, value],
                            qk_histories.as_mut().map(|histories| &mut histories[visit]))?);
                        loop_messages.push(messages);
                    }
                }
                finish_stage("attention_finish")?;
                let projected=if let Some(rows)=device_output {rows} else {
                    let rows: Vec<_> = attended.iter().map(Vec::as_slice).collect();
                    let [projected]=self.math.project_attention_batch(&self.m,[&output_name],&rows)?;
                    projected
                };
                finish_stage("o")?;
                let gate_name=format!("{prefix}.ffn_gate_up_exps.weight");
                let down_name=format!("{prefix}.ffn_down_exps.weight");
                let gpu_route=self.batch_down && !self.mmvq_graph_order && self.trace.is_none() && self.replay.is_empty()
                    && self.math.gpu.as_ref().is_some_and(|g|g.device_routing() && g.resident_enabled() && !g.use_grouped_gate(tokens.len()))
                    && self.math.supports_prefill_down_batch(&down_name)
                    && self.m.tensors.get(&gate_name).is_some_and(|t|t.format==40 && t.dims==[2304,2304,128])
                    && self.m.tensors.get(&down_name).is_some_and(|t|t.format==40 && t.dims==[1152,2304,128])
                    && self.m.tensors.get(&format!("{prefix}.ffn_gate_inp.weight")).is_some_and(|t|t.format==0 && t.dims==[2304,128])
                    && (tokens.len()==4 || tokens.len()>=batch_min);
                let batch_ffn=enable_ffn_control && gpu_route && width>=32 && (18..42).contains(&visit)
                    && self.math.gpu.as_ref().is_some_and(|g|g.has_gpu_control())
                    && [("down",[4608,64]),("gain",[64,2304]),("forget",[64,2304])].iter().all(|(name,shape)|
                        self.m.tensors.get(&format!("{prefix}.loop_ffn_ctrl_{name}.weight")).is_some_and(|t|t.format==0 && t.dims==*shape));
                let loop_visit=(18..42).contains(&visit);
                let resident_q5=resident_chunk && use_expert_mix && use_handoff &&
                    self.math.batch_q5_gate && self.math.batch_q8_down && self.replay.is_empty() && self.trace.is_none() &&
                    self.math.gpu.as_ref().is_some_and(|g|g.has_resident_q5_input()) &&
                    self.m.info(&gate_name)?.format==13 && self.m.info(&gate_name)?.dims==[2304,2304,128] &&
                    self.m.info(&down_name)?.format==8 && self.m.info(&down_name)?.dims==[1152,2304,128];
                let direct_input=resident_q5 || (gpu_mix && !loop_visit && gpu_route);
                if use_messages && !batch_ffn {return Err("resident messages require grouped FFN control".into());}
                let projected=if gpu_mix {
                    let scale=(!loop_visit).then(||self.m.floats(&format!("{prefix}.ffn_norm.weight"))).transpose()?;
                    let mixed=self.math.gpu.as_ref().unwrap().mix_resident_ffn(&stream_device,&snapshots,if resident_chunk {layer/6+1} else {tokens[0].blocks.len()},
                        tokens.len(),&self.m.floats(&format!("{prefix}.ffn_res_query.weight"))?,&mut device_ffn,scale.as_deref(),!direct_input && !use_messages)?;
                    mix_batches+=1;
                    if !direct_input && !use_messages {mix_read+=tokens.len()*2304*4;}
                    mixed
                } else {projected};
                if let Some(timer) = &profile { timer.mark("ffn_mix_prepare")?; }
                if resident_q5 {
                    finish_stage("ffn_input")?;
                    let gpu=self.math.gpu.as_ref().unwrap();
                    let router=format!("{prefix}.ffn_gate_inp.weight");
                    if self.m.info(&router)?.format!=0 || self.m.info(&router)?.dims!=[2304,128] {
                        return Err("invalid Q5 router".into());
                    }
                    let bias=self.m.floats(&format!("{prefix}.exp_probs_b.bias"))?;
                    let table=|suffix:&str| {
                        let name=format!("{prefix}.{suffix}.scale");
                        self.m.tensors.contains_key(&name).then(||self.m.floats(&name)).transpose()
                    };
                    let gs=table("ffn_gate_up_exps")?;
                    let ds=table("ffn_down_exps")?;
                    let weights=[self.m.rows(&gate_name,0,128*2304)?,self.m.rows(&down_name,0,128*2304)?];
                    let input=crate::hip::Q5Input::Device {input:&device_ffn,router:self.m.rows(&router,0,128)?,
                        bias:&bias,tables:[gs.as_deref(),ds.as_deref()]};
                    gpu.chain_expert_rows(weights,input,None,Some((&mut ffn_rings[visit],first_position)))?;
                    resident_q5_batches+=1;
                    expert_mix_batches+=1;
                    chain_batches+=1;
                    gpu_q5_batches+=1;
                    gpu_q8_down_batches+=1;
                    q5_batches+=1;
                    q8_down_batches+=1;
                    if let Some(timer) = &profile { timer.mark("moe_q5_q8")?; }
                    finish_stage("moe_experts")?;
                    gpu.finish_resident_ffn(&stream_device,&mut ffn_rings[visit],
                        &self.m.floats(&format!("{prefix}.ffn_post_conv.weight"))?,&mut o_residual,first_position,tokens.len(),None,false)?;
                    self.position=first_position+tokens.len()-1;
                    finish_stage("layer_output")?;
                    continue;
                }
                let mut control_rows=Vec::new();
                let mut pending=Vec::new();
                let mut inputs = Vec::with_capacity(tokens.len());
                for (offset, ((token, messages), output)) in
                    tokens.iter_mut().zip(loop_messages).zip(projected).enumerate()
                {
                    self.position = first_position + offset;
                    let x=std::mem::take(&mut token.x);
                    let (stream, mut ffn) = if gpu_mix {(Vec::new(),output)} else if post_o {
                        if layer%6==0 {token.blocks.push(norm(&x,self.norm_order));}
                        self.mix_ffn_stream(layer,&token.blocks,output)?
                    } else {self.mix_ffn_input(layer,x,&mut token.blocks,slot,output)?};
                    if use_messages { control_rows.push((stream,ffn,Vec::new())); continue; }
                    if let Some(mut msg)=messages {
                        if batch_ffn {
                            control_rows.push((stream,ffn,msg.swap_remove(3)));
                            continue;
                        }
                        let clock=timer();
                        ffn=self.control(&format!("{prefix}.loop_ffn_ctrl"),ffn,&msg[3])?;
                        if let Some(t)=clock { ffn_control_time+=t.elapsed(); }
                    }
                    let ffn=if gpu_mix && !loop_visit {ffn} else {self.normalize_ffn_input(layer,&ffn)?};
                    let started = timer();
                    finish_stage("ffn_input")?;
                    if gpu_route {
                        pending.push((stream,ffn));
                        continue;
                    }
                    let routing = self.route(layer, graph_slot, &prefix, &ffn)?;
                    if let Some(t) = started { route_time += t.elapsed(); route_calls += 1; }
                    inputs.push((stream, ffn, routing));
                    finish_stage("moe_route")?;
                }
                let handoff=enable_handoff && batch_ffn && !self.norm_order && self.math.gpu.as_ref().is_some_and(|g|g.has_ffn_handoff());
                if batch_ffn {
                    let clock=timer();
                    let result=if use_messages {
                        let ctrl=format!("{prefix}.loop_ffn_ctrl");
                        let weights=[self.m.rows(&format!("{ctrl}_down.weight"),0,64)?,
                            self.m.rows(&format!("{ctrl}_gain.weight"),0,2304)?,self.m.rows(&format!("{ctrl}_forget.weight"),0,2304)?];
                        let scale=self.m.floats(&format!("{prefix}.ffn_norm.weight"))?;
                        let batch=vec![(&[][..],&[][..],Vec::new());tokens.len()];
                        self.math.gpu.as_ref().unwrap().control_batch(self.m.cache_id,weights,&batch,Some((&mut device_ffn,&scale,false)),
                            Some(ControlInput::Device),None,Some(&messages_gpu[3]))?
                    } else {self.batched_ffn_control(&prefix,&control_rows,verify_ffn_control || (handoff && verify_routes),handoff.then_some(&mut device_ffn))?};
                    if let Some(t)=clock { ffn_control_time+=t.elapsed(); }
                    ffn_control_batches+=1;
                    if handoff { handoff_batches+=1; }
                    let mut result=result.into_iter();
                    for (stream,_,_) in control_rows {
                        let host=if !handoff || verify_ffn_control || verify_routes {
                            self.normalize_ffn_input(layer,&result.next().ok_or("missing FFN control output")?)?
                        } else { Vec::new() };
                        pending.push((stream,host));
                    }
                    finish_stage("ffn_input")?;
                }
                if gpu_route {
                    let mut reference=Vec::new();
                    if verify_routes {
                        for (_,x) in &pending {
                            let r=self.route(layer,graph_slot,&prefix,x)?;
                            reference.extend(r.ids.iter().map(|&id|(id,r.scores[id]/r.sum*8.)));
                        }
                    }
                    let full=|n:&str| self.m.rows(n,0,self.m.info(n)?.dims[1..].iter().product());
                    let matrices=[full(&format!("{prefix}.ffn_gate_inp.weight"))?,full(&gate_name)?,full(&down_name)?];
                    let bias=self.m.floats(&format!("{prefix}.exp_probs_b.bias"))?;
                    let table=|suffix:&str| {
                        let name=format!("{prefix}.{suffix}.scale");
                        self.m.tensors.contains_key(&name).then(||self.m.floats(&name)).transpose()
                    };
                    let gs=table("ffn_gate_up_exps")?;
                    let ds=table("ffn_down_exps")?;
                    let rows:Vec<_>=pending.iter().map(|(_,x)|x.as_slice()).collect();
                    let gpu=self.math.gpu.as_ref().unwrap();
                    let half=((!handoff && !direct_input && !gpu.shared_route_fp32()) || verify_routes || (handoff && verify_ffn_control)).then(||self.math.fp16_inputs(&rows));
                    let out=gpu.routed_experts(matrices,&bias,[gs.as_deref(),ds.as_deref()],
                        &rows.concat(),half.as_deref(),verify_routes.then_some(&reference),(handoff || direct_input).then_some(&device_ffn),expert_tile4_default,
                        if gpu_mix {Some(crate::hip::ExpertOutput::Ring(&mut ffn_rings[visit],first_position))} else {None},profile.as_deref())?;
                    routed_batches+=1;
                    resident_calls+=1;
                    projection_calls+=1;
                    down_calls+=1;
                    if let Some(timer) = &profile { timer.mark("nvfp4_down_mix")?; }
                    finish_stage("moe_experts")?;
                    if gpu_mix {
                        let next=gpu.finish_resident_ffn(&stream_device,&mut ffn_rings[visit],
                            &self.m.floats(&format!("{prefix}.ffn_post_conv.weight"))?,&mut o_residual,first_position,tokens.len(),None,!direct_visits[visit+1])?;
                        next_read+=next.len()*4;
                        for (token,row) in tokens.iter_mut().zip(next.chunks_exact(2304)) {token.x=row.to_vec();}
                        self.position=first_position+tokens.len()-1;
                    } else {
                        for (offset,((token,(stream,_)),row)) in tokens.iter_mut().zip(pending).zip(out.chunks_exact(2304)).enumerate() {
                            self.position=first_position+offset;
                            token.x=self.finish_layer(layer,stream,row.to_vec(),slot)?;
                        }
                    }
                    finish_stage("layer_output")?;
                    continue;
                }
                let started = timer();
                let name = format!("{prefix}.ffn_gate_up_exps.weight");
                let tensor = self.m.info(&name)?;
                let mut projections = Vec::new();
                let resident = self.resident_moe(&prefix, &inputs)?;
                resident_calls += usize::from(resident.is_some());
                projection_calls += usize::from(resident.is_some());
                if resident.is_none() && tensor.format == 40 && tokens.len() > 1 {
                    let mut experts = Vec::new();
                    let mut activations = Vec::new();
                    for (_, ffn, routing) in &inputs {
                        for &id in &routing.ids {
                            experts.push(id);
                            activations.push(ffn.as_slice());
                        }
                    }
                    let rows = tensor.dims[1];
                    if let Some(raw) = self.math.nvfp4_experts(
                        &self.m,
                        &name,
                        &experts,
                        &activations,
                        Nvfp4Batch::Projection,
                    )? {
                        projection_calls += 1;
                        for group in raw.chunks_exact(rows * inputs[0].2.ids.len()) {
                            projections
                                .push(group.chunks_exact(rows).map(<[f32]>::to_vec).collect());
                        }
                    }
                }
                let mut down = if resident.is_some() { resident } else if self.batch_down && !projections.is_empty() {
                    self.prefill_down(&prefix, &inputs, &projections)?
                } else {
                    None
                };
                down_calls += usize::from(down.is_some());
                if let Some(t) = started { batch_time += t.elapsed(); batch_attempts += 1; }
                let individual_key = if profile_moe && down.is_none() {
                    let down_name = format!("{prefix}.ffn_down_exps.weight");
                    let down_format = self.m.info(&down_name)?.format;
                    let reason = if tensor.format != 40 { "gate_format" }
                        else if tokens.len() == 1 { "single_token" }
                        else if projections.is_empty() { "gate_batch_unavailable" }
                        else if !self.batch_down { "down_batch_disabled" }
                        else if down_format != 40 { "down_format" }
                        else if !self.math.supports_prefill_down_batch(&down_name) { "down_q8_scope" }
                        else { "down_batch_unavailable" };
                    Some((reason, tensor.format, down_format, layer, tokens.len()))
                } else { None };
                if self.math.batch_q5_gate && tokens.len() >= 8 && (20..=23).contains(&layer)
                    && tensor.format == 13 && down.is_none() && projections.is_empty() && self.trace.is_none() {
                    let started = timer();
                    let gpu_gate=width>=32 && tensor.dims==[2304,2304,128] && inputs.iter().all(|(_,_,r)|r.ids.len()==8)
                        && use_gpu_q5;
                    let down_name = format!("{prefix}.ffn_down_exps");
                    let weight = format!("{down_name}.weight");
                    let chain=gpu_gate && use_gpu_q8_down && self.math.batch_q8_down &&
                        self.m.info(&weight)?.dims==[1152,2304,128] && self.m.info(&weight)?.format==8 &&
                        use_handoff;
                    if !chain {
                        projections = self.math.project_routed_batch(&self.m, &name, &inputs, None,gpu_gate)?;
                        gpu_q5_batches+=usize::from(gpu_gate);
                        if let Some(t) = started {
                            let elapsed = t.elapsed();
                            let times: &mut [std::time::Duration; 4] = expert_times.entry(layer).or_default();
                            times[0] += elapsed;
                        }
                    }
                    q5_batches += 1;
                    if self.math.batch_q8_down && self.m.info(&weight)?.format == 8 {
                        let count = inputs[0].2.scores.len();
                        let gate_scales = self.expert_scales(&format!("{prefix}.ffn_gate_up_exps"), count)?;
                        let down_scales = self.expert_scales(&down_name, count)?;
                        let started = timer();
                        let mut rows=if chain {
                            let direct=use_expert_mix && gpu_mix;
                            let ring=if direct {Some((&mut ffn_rings[visit],first_position,down_scales.as_ref()))} else {None};
                            let rows=self.math.chain_routed_experts(&self.m,&name,&weight,&inputs,&gate_scales,ring)?;
                            chain_batches+=1;
                            gpu_q5_batches+=1;
                            gpu_q8_down_batches+=1;
                            if let Some(t)=started {chain_time+=t.elapsed();}
                            if direct {
                                expert_mix_batches+=1;
                                q8_down_batches+=1;
                                finish_stage("moe_experts")?;
                                let next=self.math.gpu.as_ref().unwrap().finish_resident_ffn(&stream_device,&mut ffn_rings[visit],
                                    &self.m.floats(&format!("{prefix}.ffn_post_conv.weight"))?,&mut o_residual,first_position,tokens.len(),None,!direct_visits[visit+1])?;
                                next_read+=next.len()*4;
                                for (token,row) in tokens.iter_mut().zip(next.chunks_exact(2304)) {token.x=row.to_vec();}
                                self.position=first_position+tokens.len()-1;
                                finish_stage("layer_output")?;
                                continue;
                            }
                            rows
                        } else {
                            for (pairs, (_, _, route)) in projections.iter_mut().zip(&inputs) {
                                for (pair, &id) in pairs.iter_mut().zip(&route.ids) {
                                    pair.iter_mut().for_each(|v| *v *= gate_scales[id]);
                                }
                            }
                            if let Some(t) = started { expert_times.entry(layer).or_default()[0] += t.elapsed(); }
                            let started = timer();
                            let hidden: Vec<Vec<Vector>> = projections.drain(..).map(|pairs| pairs.into_iter().map(|pair| {
                                let (gate, up) = pair.split_at(pair.len()/2);
                                gate.iter().zip(up).map(|(&g,&u)| situ(g,u)).collect()
                            }).collect()).collect();
                            if let Some(t) = started { expert_times.entry(layer).or_default()[1] += t.elapsed(); }
                            let started = timer();
                            let gpu_down=width>=32 && self.m.info(&weight)?.dims==[1152,2304,128]
                                && inputs.iter().all(|(_,_,r)|r.ids.len()==8)
                                && use_gpu_q8_down;
                            let rows = self.math.project_routed_batch(&self.m, &weight, &inputs, Some(&hidden),gpu_down)?;
                            gpu_q8_down_batches+=usize::from(gpu_down);
                            if let Some(t)=started {expert_times.entry(layer).or_default()[2]+=t.elapsed();}
                            rows
                        };
                        let started=timer();
                        for (outputs, (_, _, route)) in rows.iter_mut().zip(&inputs) {
                            for (row, &id) in outputs.iter_mut().zip(&route.ids) {
                                row.iter_mut().for_each(|v| *v *= down_scales[id]);
                            }
                        }
                        if let Some(t) = started { expert_times.entry(layer).or_default()[2] += t.elapsed(); }
                        let started = timer();
                        down = Some(rows.into_iter().zip(&inputs).map(|(outputs, (_, ffn, route))| {
                            let mut sum = vec![0.; ffn.len()];
                            for (row, &id) in outputs.into_iter().zip(&route.ids) {
                                let prob = route.scores[id] / route.sum * 8.;
                                for (dst,v) in sum.iter_mut().zip(row) { *dst += v * prob; }
                            }
                            sum
                        }).collect());
                        if let Some(t) = started { expert_times.entry(layer).or_default()[3] += t.elapsed(); }
                        q8_down_batches += 1;
                    }
                }
                let mut down = down.into_iter().flatten();
                finish_stage("moe_experts")?;
                let mut host_ffn=Vec::new();
                let mut projections = projections.into_iter();
                for (offset, (token, (stream, ffn, routing))) in
                    tokens.iter_mut().zip(inputs).enumerate()
                {
                    self.position = first_position + offset;
                    let out = match down.next() {
                        Some(out) => out,
                        None => {
                            let detail = match individual_key {
                                Some((_, 13, 8, 20..=23, 8)) => Some(expert_times.entry(layer).or_default()),
                                _ => None,
                            };
                            let started = timer();
                            let output = self.moe(layer, &prefix, &ffn, routing, projections.next(), detail)?;
                            if let (Some(t), Some(key)) = (started, individual_key) {
                                let elapsed = t.elapsed();
                                let entry = individual.entry(key).or_insert((0usize, std::time::Duration::ZERO));
                                entry.0 += 1;
                                entry.1 += elapsed;
                            }
                            output
                        }
                    };
                    finish_stage("moe_experts")?;
                    if gpu_mix {host_ffn.extend(out);} else {token.x = self.finish_layer(layer, stream, out, slot)?;}
                    finish_stage("layer_output")?;
                }
                if gpu_mix {
                    expert_upload+=host_ffn.len()*4;
                    let next=self.math.gpu.as_ref().unwrap().finish_resident_ffn(&stream_device,&mut ffn_rings[visit],
                        &self.m.floats(&format!("{prefix}.ffn_post_conv.weight"))?,&mut o_residual,first_position,tokens.len(),Some(&host_ffn),!direct_visits[visit+1])?;
                    next_read+=next.len()*4;
                    for (token,row) in tokens.iter_mut().zip(next.chunks_exact(2304)) {token.x=row.to_vec();}
                    finish_stage("layer_output")?;
                }
            }
            if let Some(tap) = tap.as_deref_mut().filter(|t| t.requests(FeaturePoint::OutputNorm)) {
                let gpu = self.math.gpu.as_ref().ok_or("feature capture requires HIP")?;
                let offset = embedding_offset - ids.len();
                if resident_chunk {
                    gpu.tap_final(tap, offset, ids.len(), &o_residual, &snapshots,
                        &self.m.floats("output_res_query.weight")?, &self.m.floats("output_norm.weight")?)?;
                } else {
                    for (i, token) in tokens.iter().enumerate() {
                        tap.write_host(gpu, FeaturePoint::OutputNorm, offset+i, &self.vocab_input(&token.x, &token.blocks)?)?;
                    }
                }
            }
            if chunks.peek().is_none() {
                let output=self.m.info("output.weight")?;
                let dump=std::env::var_os("INKLING_D3A_LOGITS_DUMP");
                if resident_chunk && self.math.gpu.as_ref().is_some_and(|gpu|gpu.has_prefill_vocab())
                    && output.format==8 && output.dims.len()==2 && output.dims[0]==2304 && output.dims[1]>=super::VOCAB_SIZE {
                    let start=dump.as_ref().map(|_|std::time::Instant::now());
                    let output=self.math.gpu.as_ref().unwrap().final_logits(&o_residual,&snapshots,tokens.len(),
                        &self.m.floats("output_res_query.weight")?,&self.m.floats("output_norm.weight")?,
                        self.m.rows("output.weight",0,super::VOCAB_SIZE)?,super::VOCAB_SIZE,
                        mode.or_else(||dump.as_ref().map(|_|crate::hip::LogitsMode::AllLogits)),
                        || { if let Some(timer) = &profile { timer.mark("logits")?; } Ok(()) })?;
                    if let (Some(timer),Some(start)) = (&profile,profile_start) {
                        timer.report(start,reuse,prompt.len())?;
                    }
                    match output {
                        crate::hip::TokenOutputs::Logits(rows)=>logits=rows,
                        ids=>selected=Some(ids),
                    }
                    final_logits_bytes=logits.len()*4;
                    if let Some(path)=dump.filter(|_|mode.is_none()) {
                        use std::io::Write;
                        eprintln!("batch_vocab rows={} bytes={} seconds={}",tokens.len(),final_logits_bytes,start.unwrap().elapsed().as_secs_f64());
                        let mut file=std::io::BufWriter::new(std::fs::File::create(path)?);
                        for &value in &logits {file.write_all(&value.to_le_bytes())?;}
                        file.flush()?;
                        logits.drain(..logits.len()-super::VOCAB_SIZE);
                    }
                } else {
                    if continuing {return Err("missing resident batch vocabulary".into());}
                    if dump.is_some() {return Err("all-row logits dump requires a resident final tile and GPU vocabulary projection".into());}
                    if resident_chunk {
                        let gpu = self.math.gpu.as_ref().unwrap();
                        let count = tokens.len();
                        let last = tokens.last_mut().expect("nonempty chunk");
                        last.x = gpu.read_final_row(&o_residual,count-1)?;
                        last.blocks = (1..=4).map(|depth|gpu.read_final_row(&snapshots,depth*count-1))
                            .collect::<Result<_>>()?;
                        final_state_bytes = 5*2304*4;
                    }
                    let last = tokens.last().expect("nonempty chunk");
                    logits = self.output_logits(&last.x, &last.blocks)?;
                }
                finish_stage("logits")?;
            }
        }
        Ok(true)
        })();
        if let Some(mut vs) = verify_scratch_slot {
            if gpu_bias { std::mem::swap(&mut bias_states, &mut vs.bias_states); }
            std::mem::swap(&mut raw_queries, &mut vs.raw_queries);
            std::mem::swap(&mut device_ffn, &mut vs.device_ffn);
            if grouped_upload.is_some() { std::mem::swap(&mut grouped_upload, &mut vs.grouped_upload); }
            std::mem::swap(&mut prelude_device, &mut vs.prelude_device);
            std::mem::swap(&mut bank_block, &mut vs.bank_block);
            std::mem::swap(&mut bank_out, &mut vs.bank_out);
            std::mem::swap(&mut messages_gpu, &mut vs.messages_gpu);
            std::mem::swap(&mut conv_storage, &mut vs.conv_storage);
            std::mem::swap(&mut attention_mix_scratch, &mut vs.attention_mix_scratch);
            std::mem::swap(&mut stream_device, &mut vs.stream_device);
            std::mem::swap(&mut snapshots, &mut vs.snapshots);
            std::mem::swap(&mut o_residual, &mut vs.o_residual);
            if let Some(gpu) = &self.math.gpu { gpu.verify_graph_return_scratch(vs); }
        }
        if !matches!(run,Ok(true)) {
            if continuing {
                // A direct batch writes beyond the previous KV length. The raw O/FFN
                // ring has room for the old three rows and all candidate rows together.
                for (i,slot) in slots.iter_mut().enumerate() {
                    slot.keys.truncate(reuse);
                    slot.values.truncate(reuse);
                    value_histories[i].truncate(reuse);
                    slot.batch_history=Some(super::BatchHistory {
                        keys:std::mem::take(&mut resident_keys[i]),values:std::mem::take(&mut value_histories[i]),
                        raw_values:std::mem::take(&mut raw_values[i]),o_ring:std::mem::take(&mut o_rings[i]),
                        ffn_ring:std::mem::take(&mut ffn_rings[i]),
                    });
                }
                self.position=reuse.saturating_sub(1);
            }
            return run.map(|_|None);
        }
        finish_stage("cleanup")?;
        if let Some(file) = &mut boundary_file { std::io::Write::flush(file)?; }
        if std::env::var_os("INKLING_EXPERT_TRANSFER_TIMING").is_some() {
            if let Some(gpu) = &self.math.gpu {
                eprintln!("EXPERT_TRANSFERS {}", serde_json::to_string(&*gpu.expert_transfers.borrow())?);
            }
        }
        if profile_moe {
            eprintln!("Q5_GATE batches={q5_batches}");
            eprintln!("Q8_DOWN batches={q8_down_batches}");
            for (layer, [gate, situ, down, add]) in expert_times {
                eprintln!("MOE_WIDTH8 layer={layer} gate_s={} situ_s={} down_s={} add_s={}", gate.as_secs_f64(), situ.as_secs_f64(), down.as_secs_f64(), add.as_secs_f64());
            }
            eprintln!("MOE_STAGE routes={route_calls} route_s={} batch_attempts={batch_attempts} batch_s={} complete_batches={down_calls}", route_time.as_secs_f64(), batch_time.as_secs_f64());
            for ((reason, gate, down, layer, width), (calls, elapsed)) in individual {
                eprintln!("MOE_INDIV reason={reason} gate={gate} down={down} layer={layer} width={width} calls={calls} seconds={}", elapsed.as_secs_f64());
            }
        }
        finish_stage("cleanup")?;
        let before_restore = self.math.gpu.as_ref().map(|g|(g.transfer_bytes.get(),g.copy_calls.get())).unwrap_or_default();
        let decode_resident=self.math.gpu.as_ref().and_then(|g|g.decode_attention.as_ref()).and_then(|p|p.resident_mode()).is_some();
        let lazy_kv = (width == 512 || (width >= 32 && decode_resident)) && resident && resident_v && !self.mmvq_graph_order
            && std::env::var("INKLING_PREFILL_GPU_KV_PREFIX").as_deref() == Ok("1")
            && self.math.gpu.as_ref().and_then(|g| g.decode_attention.as_ref()).is_some_and(|p| !p.verify);
        if retain {
            for (i,slot) in slots.iter_mut().enumerate() {
                slot.batch_history=Some(super::BatchHistory {
                    keys:std::mem::take(&mut resident_keys[i]),values:std::mem::take(&mut value_histories[i]),
                    raw_values:std::mem::take(&mut raw_values[i]),o_ring:std::mem::take(&mut o_rings[i]),
                    ffn_ring:std::mem::take(&mut ffn_rings[i]),
                });
            }
        } else if lazy_kv {
            let gpu = self.math.gpu.as_ref().unwrap();
            for (((slot, k), v), raw) in slots.iter_mut().zip(&mut resident_keys).zip(&mut value_histories).zip(&raw_values) {
                slot.device_prefix = Some(gpu.take_prompt_kv(k, raw, v, prompt.len(), &mut slot.conv.k, &mut slot.conv.v)?);
            }
            if std::env::var_os("INKLING_PREFILL_TIMING").is_some() {
                eprintln!("GPU_PROMPT_KV slots={} tokens={}",slots.len(),prompt.len());
            }
        }
        if resident && !lazy_kv && !retain {
            #[cfg(feature = "attention-profile")]
            let start = std::time::Instant::now();
            let gpu = self.math.gpu.as_ref().unwrap();
            for (slot,history) in slots.iter_mut().zip(&resident_keys) {
                gpu.restore_keys(history,&mut slot.keys,&mut slot.conv.k)?;
            }
            #[cfg(feature = "attention-profile")]
            { restore_time += start.elapsed(); }
        }
        if resident_v && !lazy_kv && !retain {
            let gpu=self.math.gpu.as_ref().unwrap();
            for ((slot,raw),history) in slots.iter_mut().zip(&raw_values).zip(&value_histories) {
                gpu.restore_values(raw,history,&mut slot.values,&mut slot.conv.v)?;
            }
            if std::env::var_os("INKLING_DECODE_KV_HANDOFF").as_deref()==Some(std::ffi::OsStr::new("1"))
                && let Some(path)=&gpu.decode_attention {
                for (visit,(k,v)) in resident_keys.iter_mut().zip(&mut value_histories).enumerate() {
                    let graph_slot=match visit {0..=17=>visit,18..=41=>visit+6,_=>visit-24};
                    path.retain_prefix(graph_slot,k,v,prompt.len());
                }
                slots[0].retained_decode_prefix=true;
            }
        }
        if post_o && !retain {
            for (ring,slot) in o_rings.iter().zip(slots.iter_mut()) {
                tail_bytes+=self.math.gpu.as_ref().unwrap().restore_o_tail(ring,prompt.len(),&mut slot.conv.attention)?;
            }
        }
        if gpu_mix && !retain {
            for (ring,slot) in ffn_rings.iter().zip(slots.iter_mut()) {
                ffn_tail+=self.math.gpu.as_ref().unwrap().restore_o_tail(ring,prompt.len(),&mut slot.conv.ffn)?;
            }
        }
        if let Some(path)=std::env::var_os("INKLING_FFN_TAIL_DUMP") {
            use std::io::Write;
            let mut file=std::io::BufWriter::new(std::fs::File::create(path)?);
            for row in slots.iter().flat_map(|s| &s.conv.ffn) {
                for x in row {file.write_all(&x.to_le_bytes())?;}
            }
            file.flush()?;
        }
        finish_stage("kv_restore")?;
        if let Some(path)=std::env::var_os("INKLING_O_TAIL_DUMP") {
            use std::io::Write;
            let mut file=std::io::BufWriter::new(std::fs::File::create(path)?);
            for row in slots.iter().flat_map(|s| &s.conv.attention) {
                for x in row {file.write_all(&x.to_le_bytes())?;}
            }
            file.flush()?;
        }
        if let Some(path)=std::env::var_os("INKLING_V_CACHE_DUMP") {
            use std::io::Write;
            let mut file=std::io::BufWriter::new(std::fs::File::create(path)?);
            for slot in slots.iter_mut() {
                if lazy_kv { slot.materialize_prefix(self.math.gpu.as_ref().unwrap())?; }
                for row in slot.values.iter().chain(&slot.conv.v) {
                    for value in row {file.write_all(&value.to_le_bytes())?;}
                }
            }
            file.flush()?;
        }
        if std::env::var_os("INKLING_PREFILL_TIMING").is_some() {
            eprintln!("expert_situ_handoff_batches={chain_batches} seconds={}",chain_time.as_secs_f64());
            eprintln!("gpu_q8_down_batches={gpu_q8_down_batches}");
            eprintln!("gpu_q5_gate_batches={gpu_q5_batches}");
            eprintln!("ffn_device_handoff_batches={handoff_batches}");
            eprintln!("ffn_control_gpu_batches={ffn_control_batches} seconds={} verify={verify_ffn_control}",ffn_control_time.as_secs_f64());
            eprintln!("gpu_route_batches={routed_batches} verify={verify_routes}");
            if let Some(gpu)=&self.math.gpu {
                let (reads,read_bytes)=gpu.control_reads.get();
                eprintln!("control_result_reads calls={reads} bytes={read_bytes}");
                let (calls,bytes,device)=gpu.control_uploads.get();
                eprintln!("control_input_uploads calls={calls} bytes={bytes} gpu_norm={device}");
            }
            eprintln!("loop_control_gpu_calls={control_gpu_calls}");
            eprintln!("control_projection_handoffs={control_handoffs}");
            eprintln!("loop_control_batches={control_batches}");
            eprintln!("loop_control_down_calls={control_down_calls} seconds={}", control_down_time.unwrap_or_default().as_secs_f64());
        }
        for (name, duration) in stages {
            eprintln!("PREFILL_STAGE name={name} seconds={}", duration.as_secs_f64());
        }
        #[cfg(feature = "attention-profile")]
        if let Some(gpu)=&self.math.gpu { eprintln!("QK_COPIES {:?}",gpu.copies.borrow()); }
        #[cfg(feature = "attention-profile")]
        eprintln!("QK_PATH resident={resident} path_s={} restore_s={}",path_time.as_secs_f64(),restore_time.as_secs_f64());
        #[cfg(feature = "attention-profile")]
        eprintln!("ATTN_QUERY_GATE_BATCH seconds={} tokens={} gate_s={} q_s={}", query_gate_time.as_secs_f64(), prompt.len(), self.math.projection_time[0].get().as_secs_f64(), self.math.projection_time[1].get().as_secs_f64());
        if std::env::var_os("INKLING_PREFILL_TIMING").is_some() {
            let reads = self.math.gpu.as_ref().map_or(0, |g| g.contiguous_gate_reads.get()) - reads_before;
            eprintln!("resident_qk={resident} contiguous_gate_reads={reads}");
            eprintln!("loop_planar_batches={planar_batches}");
            eprintln!("loop_next_attention_batches={loop_direct_batches}");
            eprintln!("next_attention_batches={direct_batches}");
            if let Some(gpu)=&self.math.gpu {
                let [h2d,d2h]=gpu.transfer_bytes.get();
                let [hc,dc] = gpu.copy_calls.get();
                eprintln!("prefill_copy_split body_h2d={} body_d2h={} body_h_calls={} body_d_calls={} restore_h2d={} restore_d2h={} restore_h_calls={} restore_d_calls={}",
                    before_restore.0[0]-bytes_at_entry[0],before_restore.0[1]-bytes_at_entry[1],before_restore.1[0]-copies_at_entry[0],before_restore.1[1]-copies_at_entry[1],
                    h2d-before_restore.0[0],d2h-before_restore.0[1],hc-before_restore.1[0],dc-before_restore.1[1]);
                eprintln!("resident_kv_params batches={conv_batches} bytes={}",conv_elements*4);
                eprintln!("prefill_hip_bytes h2d={} d2h={}",h2d-bytes_at_entry[0],d2h-bytes_at_entry[1]);
            }
            eprintln!("resident_boundaries chunks={boundary_chunks} final_bytes={final_state_bytes}");
            eprintln!("prefill_vocab_bytes={final_logits_bytes}");
            eprintln!("resident_embedding_batches={embedding_batches}");
            eprintln!("resident_q5_input_batches={resident_q5_batches}");
            eprintln!("expert_mix_batches={expert_mix_batches}");
            eprintln!("loop_message_batches={message_batches}");
            eprintln!("resident_snapshot gpu={snapshot_gpu_batches} reuse={snapshot_reuse_batches}");
            eprintln!("ffn_mix batches={mix_batches} snapshot_upload={snapshot_upload} mix_read={mix_read} expert_upload={expert_upload} next_read={next_read} tail_read={ffn_tail}");
            eprintln!("post_o batches={post_batches} residual_upload={residual_bytes} raw_read={raw_o_bytes} stream_read={stream_bytes} tail_read={tail_bytes}");
            eprintln!("resident_v_batches={resident_v_batches}");
            eprintln!("value_uploads={transfers:?}");
            eprintln!("qk_batch_calls={qk_batches}");
            eprintln!("relative_sink_batches={projected_bias_batches} verified_values={verified_bias_values}");
            eprintln!("gpu_score_bias_batches={}",if gpu_bias {qk_batches} else {0});
            eprintln!("gpu_softmax_batches={}",if device_probs {qk_batches} else {0});
            let grouped = self.math.gpu.as_ref().map_or(0,|gpu|gpu.grouped_calls.get()) - grouped_before;
            let fused = self.math.gpu.as_ref().map_or(0, |gpu| gpu.attention_q_gate_calls.get()) - fused_before;
            let output_calls = self.math.gpu.as_ref().map_or(0, |gpu| gpu.attention_output_calls.get()) - output_before;
            let (k, v) = self.math.gpu.as_ref().map_or((0, 0), |gpu| (gpu.key_calls.get(), gpu.value_calls.get()));
            eprintln!("attention_kv_gpu_calls={} {}", k - key_before, v - value_before);
            eprintln!("attention_output_gpu_calls={output_calls}");
            let (calls,bytes)=self.math.gpu.as_ref().map_or((0,0),|g|g.q_gate_readback.get());
            eprintln!("q_gate_readback calls={calls} bytes={bytes} skipped={skipped_gate_reads}");
            eprintln!("expert_gate_tile4_batches={}",self.math.gpu.as_ref().map_or(0,|g|g.expert_gate_tiles.get()));
            eprintln!("value_o_handoffs={value_handoffs}");
            eprintln!("tiled_o_calls={}",self.math.gpu.as_ref().map_or(0,|g|g.tiled_o_calls.get())-tiled_o_before);
            eprintln!("tiled_q_gate_calls={}",self.math.gpu.as_ref().map_or(0,|g|g.tiled_q_gate_calls.get())-tiled_before);
            eprintln!("attention_q_gate_fused_calls={fused}");
            eprintln!("prefill_width={width} grouped_gate_calls={grouped}");
            if let Some(calls) = self.math.gpu.as_ref().map(|gpu| gpu.segmented_value_calls.get()).filter(|&n| n != 0) {
                eprintln!("segmented_value_calls={calls}");
            }
            if let Some(n) = self.math.gpu.as_ref().map(|gpu|gpu.batch_layer_conv_calls.get()).filter(|&n|n>0) {
                eprintln!("batch_layer_conv_calls={n}");
            }
            eprintln!("resident_moe calls={resident_calls} tokens={}", prompt.len());
            if self.math.prefill_weighted_on_gpu() {
                eprintln!(
                    "prefill_weighted_down_gpu calls={down_calls} tokens={}",
                    prompt.len()
                );
            }
            eprintln!(
                "prefill_down_batch calls={down_calls} tokens={}",
                prompt.len()
            );
            eprintln!(
                "prefill_gate_batch calls={projection_calls} tokens={}",
                prompt.len()
            );
        }
        Ok(Some(selected.unwrap_or(crate::hip::TokenOutputs::Logits(logits))))
    }
}

fn prefill_chunk_slices(prompt: &[usize], width: usize, avoid_single_tail: bool) -> Vec<&[usize]> {
    if !avoid_single_tail || width < 3 || prompt.len() < 2 {
        return prompt.chunks(width).collect();
    }
    let mut chunks = Vec::with_capacity(prompt.len().div_ceil(width));
    let mut rest = prompt;
    while !rest.is_empty() {
        let take = if rest.len() > width && rest.len() - width == 1 {
            width - 1
        } else {
            rest.len().min(width)
        };
        let (head, tail) = rest.split_at(take);
        chunks.push(head);
        rest = tail;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::prefill_chunk_slices;

    #[test]
    fn avoids_single_token_tail_chunks_when_splitting_enabled() {
        let ids: Vec<usize> = (0..1377).collect();
        let chunks = prefill_chunk_slices(&ids, 32, true);
        assert_eq!(chunks.iter().map(|c| c.len()).sum::<usize>(), 1377);
        assert!(chunks.iter().all(|c| (2..=32).contains(&c.len())));
        assert_eq!(chunks[chunks.len() - 2].len(), 31);
        assert_eq!(chunks[chunks.len() - 1].len(), 2);

        let ids513: Vec<usize> = (0..513).collect();
        let chunks512 = prefill_chunk_slices(&ids513, 512, true);
        assert_eq!(chunks512.iter().map(|c| c.len()).collect::<Vec<_>>(), vec![511, 2]);
    }
}
