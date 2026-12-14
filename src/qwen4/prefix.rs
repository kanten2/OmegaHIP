//! Single worker, one live prefix and one pre-generation checkpoint.
//! KV and raw/pooled Indexer keys are append-only. Only mutable recurrence
//! and convolution tails need copying; PLE n-grams use the new prompt IDs.
use super::{DeviceBuffer, QwenHip, Result};

#[derive(Default)]
pub(super) struct Prefix {
    consumed: Vec<u32>,
    checkpoint: usize,
}

#[derive(Debug, PartialEq)]
pub(super) enum Resume {
    Reset,
    Live(usize),
    Restore(usize),
}

impl Prefix {
    // Invalidate before touching state. An early return, cancellation or
    // failed copy cannot publish a partially overwritten cache.
    pub fn begin(&mut self, prompt: &[u32]) -> Resume {
        let old = std::mem::take(self);
        let n = old.consumed.len();
        // Always evaluate at least the last input to produce fresh logits.
        if n > 0 && n < prompt.len() && prompt.starts_with(&old.consumed) {
            Resume::Live(n)
        } else if old.checkpoint > 0 && old.checkpoint < prompt.len()
            && prompt.starts_with(&old.consumed[..old.checkpoint])
        {
            Resume::Restore(old.checkpoint)
        } else {
            Resume::Reset
        }
    }

    pub fn publish(&mut self, history: &[u32], prompt_len: usize) {
        // The final predicted ID (possibly EOS) was never fed back in.
        self.consumed.extend_from_slice(&history[..history.len()-1]);
        self.checkpoint = prompt_len - 1;
    }
}

pub(super) struct Snapshot<'a> {
    buffers: Vec<&'a DeviceBuffer>,
    saved: DeviceBuffer,
}

impl<'a> Snapshot<'a> {
    pub fn new(hip: &QwenHip, buffers: Vec<&'a DeviceBuffer>) -> Result<Self> {
        let saved = hip.alloc(buffers.iter().map(|b| b.len()).sum())?;
        Ok(Self { buffers, saved })
    }

    pub fn transfer(&self, hip: &QwenHip, restore: bool) -> Result<()> {
        let mut offset = 0;
        for buf in &self.buffers {
            let at = self.saved.offset(offset);
            let (dst,src) = if restore { (buf.ptr(),at) } else { (at,buf.ptr()) };
            // Disjoint device allocations owned for the worker lifetime.
            // Save, restore and model kernels are ordered by the same stream.
            let rc = unsafe { (hip.api.memcpy_async)(dst,src,buf.len(),3,hip.stream) };
            if rc != 0 { return Err(format!("Qwen4 checkpoint D2D error {rc}").into()); }
            offset += buf.len();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_requires_exact_prefix_and_a_fresh_input() {
        let mut p = Prefix::default();
        for (next,expected) in [
            (&[1,2,3,4,9][..],Resume::Live(4)),
            (&[1,2,3,4],Resume::Restore(2)),
            (&[1,2,3],Resume::Restore(2)),
            (&[1,2,7],Resume::Restore(2)),
            (&[1,2],Resume::Reset),
            (&[1,9,3,4,5],Resume::Reset),
        ] {
            p.publish(&[1,2,3,4,5],3);
            assert_eq!(p.begin(next),expected);
            // Failed/cancelled calls never publish.
            assert_eq!(p.begin(next),Resume::Reset);
        }
    }
}
