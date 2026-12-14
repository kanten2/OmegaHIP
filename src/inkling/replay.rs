//! Fixed-prefix diagnostics. Inject layer 0 tensors without changing routing or cache ownership.
use super::{Result, Vector};
use serde::Deserialize;

#[derive(Deserialize)]
struct Replay {
    prompt_tokens: Vec<usize>,
    tokens: Vec<Token>,
}

#[derive(Deserialize)]
pub(super) struct Token {
    pub(super) k: Option<Vector>,
    pub(super) gate_up: Option<ExpertProjection>,
    pub(super) down: Option<ExpertProjection>,
    pub(super) routing: Option<Routing>,
}

#[derive(Deserialize)]
pub(super) struct Routing {
    pub(super) layer: usize,
    pub(super) experts: Vec<usize>,
}

#[derive(Deserialize)]
pub(super) struct ExpertProjection {
    experts: Vec<usize>,
    scaled_values: Vector,
}

impl ExpertProjection {
    pub(super) fn expert(&self, id: usize) -> Result<&[f32]> {
        let slot = self
            .experts
            .iter()
            .position(|&expert| id == expert)
            .ok_or_else(|| format!("reference projection lacks selected expert {id}"))?;
        Ok(&self.scaled_values[slot * 2304..(slot + 1) * 2304])
    }
}

pub(super) fn load(prompt: &[usize], generate: bool) -> Result<Vec<Token>> {
    let Some(path) = std::env::var_os("INKLING_REPLAY_PATH") else {
        return Ok(Vec::new());
    };
    if generate {
        return Err("tensor replay requires first-logits with a fixed input prefix".into());
    }
    let replay: Replay =
        serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(path)?))?;
    if replay.prompt_tokens != prompt || replay.tokens.len() != prompt.len() {
        return Err("tensor replay prefix does not match the input tokens".into());
    }
    for token in &replay.tokens {
        if token
            .k
            .as_ref()
            .is_some_and(|k| k.len() != 1024 || k.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid layer 0 K projection in tensor replay".into());
        }
        if let Some(routing) = &token.routing {
            if routing.layer >= 48 || !valid_experts(&routing.experts) {
                return Err("invalid graph slot or expert IDs in tensor replay".into());
            }
        }
        for (name, projection) in [("Gate+Up", &token.gate_up), ("Down", &token.down)] {
            let Some(g) = projection else {
                continue;
            };
            if !valid_experts(&g.experts)
                || g.scaled_values.len() != 8 * 2304
                || g.scaled_values.iter().any(|v| !v.is_finite())
            {
                return Err(format!("invalid layer 0 {name} in tensor replay").into());
            }
        }
    }
    Ok(replay.tokens)
}

fn valid_experts(experts: &[usize]) -> bool {
    experts.len() == 8
        && experts.iter().all(|&id| id < 128)
        && experts
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            == 8
}
