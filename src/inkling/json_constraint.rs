//! Lightweight incremental token constraints for Open WebUI `response_format`
//! (`json_object` / `json_schema`) and `tool_choice: "required"` (multi-tool name selection).
use std::sync::Arc;

/// Flat, zero-allocation-per-token vocabulary piece table built lazily once per worker.
pub(crate) struct PieceTable {
    offsets: Vec<u32>,
    data: Vec<u8>,
    eog: Vec<usize>,
}

impl PieceTable {
    pub(crate) fn build(
        vocab_size: usize,
        eog: Vec<usize>,
        mut decode_piece: impl FnMut(usize, &mut Vec<u8>),
    ) -> Arc<Self> {
        let mut offsets = Vec::with_capacity(vocab_size + 1);
        let mut data = Vec::with_capacity(vocab_size * 8);
        offsets.push(0);
        for id in 0..vocab_size {
            decode_piece(id, &mut data);
            offsets.push(data.len() as u32);
        }
        Arc::new(Self { offsets, data, eog })
    }

    #[inline]
    pub(crate) fn get(&self, id: usize) -> &[u8] {
        if id + 1 >= self.offsets.len() {
            return &[];
        }
        let s = self.offsets[id] as usize;
        let e = self.offsets[id + 1] as usize;
        &self.data[s..e]
    }

    #[inline]
    pub(crate) fn is_eog(&self, id: usize) -> bool {
        self.eog.contains(&id)
    }

    pub(crate) fn first_eog(&self) -> Option<usize> {
        self.eog.first().copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    Zero,
    Int,
    DotStart,
    Frac,
    ExpSign,
    ExpStart,
    ExpDigits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JState {
    Start,
    ObjKeyOrEnd,
    ObjKey,
    ObjAfterKey,
    Value,
    ArrValOrEnd,
    AfterValue,
    Str { is_key: bool },
    StrEsc { is_key: bool },
    StrHex { is_key: bool, rem: u8 },
    Num(NumPhase),
    Lit { target: &'static [u8], pos: u8 },
    Done,
}

/// Incremental byte-level JSON object automaton.
/// Enforces strict RFC 8259 JSON object syntax (no markdown fences, no trailing text).
#[derive(Clone, Debug)]
pub(crate) struct JsonObjectState {
    waiting_think: bool,
    think_tail: Vec<u8>,
    state: JState,
    stack: Vec<Container>,
    utf8_rem: u8,
}

impl JsonObjectState {
    pub(crate) fn new(waiting_think: bool) -> Self {
        Self {
            waiting_think,
            think_tail: Vec::new(),
            state: JState::Start,
            stack: Vec::new(),
            utf8_rem: 0,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        !self.waiting_think && self.state == JState::Done
    }

    fn step_byte(&mut self, b: u8) -> bool {
        if self.waiting_think {
            self.think_tail.push(b);
            if self.think_tail.len() > 16 {
                let drop = self.think_tail.len() - 16;
                self.think_tail.drain(..drop);
            }
            if self.think_tail.ends_with(b"</think>") {
                self.waiting_think = false;
                self.think_tail.clear();
            }
            return true;
        }

        let ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        match self.state {
            JState::Done => false,
            JState::Start => {
                if ws {
                    true
                } else if b == b'{' {
                    self.stack.push(Container::Object);
                    self.state = JState::ObjKeyOrEnd;
                    true
                } else {
                    false
                }
            }
            JState::ObjKeyOrEnd => {
                if ws {
                    true
                } else if b == b'"' {
                    self.state = JState::Str { is_key: true };
                    true
                } else if b == b'}' {
                    self.close_container(Container::Object)
                } else {
                    false
                }
            }
            JState::ObjKey => {
                if ws {
                    true
                } else if b == b'"' {
                    self.state = JState::Str { is_key: true };
                    true
                } else {
                    false
                }
            }
            JState::ObjAfterKey => {
                if ws {
                    true
                } else if b == b':' {
                    self.state = JState::Value;
                    true
                } else {
                    false
                }
            }
            JState::ArrValOrEnd => {
                if ws {
                    true
                } else if b == b']' {
                    self.close_container(Container::Array)
                } else {
                    self.start_value(b)
                }
            }
            JState::Value => {
                if ws {
                    true
                } else {
                    self.start_value(b)
                }
            }
            JState::AfterValue => {
                if ws {
                    true
                } else if b == b',' {
                    match self.stack.last() {
                        Some(Container::Object) => {
                            self.state = JState::ObjKey;
                            true
                        }
                        Some(Container::Array) => {
                            self.state = JState::Value;
                            true
                        }
                        None => false,
                    }
                } else if b == b'}' {
                    self.close_container(Container::Object)
                } else if b == b']' {
                    self.close_container(Container::Array)
                } else {
                    false
                }
            }
            JState::Str { is_key } => {
                if self.utf8_rem > 0 {
                    if (b & 0xC0) != 0x80 {
                        return false;
                    }
                    self.utf8_rem -= 1;
                    return true;
                }
                if b == b'"' {
                    self.state = if is_key {
                        JState::ObjAfterKey
                    } else {
                        JState::AfterValue
                    };
                    true
                } else if b == b'\\' {
                    self.state = JState::StrEsc { is_key };
                    true
                } else if b < 0x20 {
                    false
                } else if b < 0x80 {
                    true
                } else if (0xC2..=0xDF).contains(&b) {
                    self.utf8_rem = 1;
                    true
                } else if (0xE0..=0xEF).contains(&b) {
                    self.utf8_rem = 2;
                    true
                } else if (0xF0..=0xF4).contains(&b) {
                    self.utf8_rem = 3;
                    true
                } else {
                    false
                }
            }
            JState::StrEsc { is_key } => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.state = JState::Str { is_key };
                    true
                }
                b'u' => {
                    self.state = JState::StrHex { is_key, rem: 4 };
                    true
                }
                _ => false,
            },
            JState::StrHex { is_key, rem } => {
                if !b.is_ascii_hexdigit() {
                    return false;
                }
                if rem <= 1 {
                    self.state = JState::Str { is_key };
                } else {
                    self.state = JState::StrHex { is_key, rem: rem - 1 };
                }
                true
            }
            JState::Num(phase) => self.step_num(phase, b),
            JState::Lit { target, pos } => {
                let idx = pos as usize;
                if idx < target.len() && b == target[idx] {
                    if idx + 1 == target.len() {
                        self.state = JState::AfterValue;
                    } else {
                        self.state = JState::Lit { target, pos: pos + 1 };
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'{' => {
                if self.stack.len() >= 32 {
                    return false;
                }
                self.stack.push(Container::Object);
                self.state = JState::ObjKeyOrEnd;
                true
            }
            b'[' => {
                if self.stack.len() >= 32 {
                    return false;
                }
                self.stack.push(Container::Array);
                self.state = JState::ArrValOrEnd;
                true
            }
            b'"' => {
                self.state = JState::Str { is_key: false };
                true
            }
            b'-' => {
                self.state = JState::Num(NumPhase::AfterMinus);
                true
            }
            b'0' => {
                self.state = JState::Num(NumPhase::Zero);
                true
            }
            b'1'..=b'9' => {
                self.state = JState::Num(NumPhase::Int);
                true
            }
            b't' => {
                self.state = JState::Lit { target: b"true", pos: 1 };
                true
            }
            b'f' => {
                self.state = JState::Lit { target: b"false", pos: 1 };
                true
            }
            b'n' => {
                self.state = JState::Lit { target: b"null", pos: 1 };
                true
            }
            _ => false,
        }
    }

    fn step_num(&mut self, phase: NumPhase, b: u8) -> bool {
        match phase {
            NumPhase::AfterMinus => match b {
                b'0' => {
                    self.state = JState::Num(NumPhase::Zero);
                    true
                }
                b'1'..=b'9' => {
                    self.state = JState::Num(NumPhase::Int);
                    true
                }
                _ => false,
            },
            NumPhase::Zero => match b {
                b'.' => {
                    self.state = JState::Num(NumPhase::DotStart);
                    true
                }
                b'e' | b'E' => {
                    self.state = JState::Num(NumPhase::ExpSign);
                    true
                }
                _ => {
                    self.state = JState::AfterValue;
                    self.step_byte(b)
                }
            },
            NumPhase::Int => match b {
                b'0'..=b'9' => true,
                b'.' => {
                    self.state = JState::Num(NumPhase::DotStart);
                    true
                }
                b'e' | b'E' => {
                    self.state = JState::Num(NumPhase::ExpSign);
                    true
                }
                _ => {
                    self.state = JState::AfterValue;
                    self.step_byte(b)
                }
            },
            NumPhase::DotStart => match b {
                b'0'..=b'9' => {
                    self.state = JState::Num(NumPhase::Frac);
                    true
                }
                _ => false,
            },
            NumPhase::Frac => match b {
                b'0'..=b'9' => true,
                b'e' | b'E' => {
                    self.state = JState::Num(NumPhase::ExpSign);
                    true
                }
                _ => {
                    self.state = JState::AfterValue;
                    self.step_byte(b)
                }
            },
            NumPhase::ExpSign => match b {
                b'+' | b'-' => {
                    self.state = JState::Num(NumPhase::ExpStart);
                    true
                }
                b'0'..=b'9' => {
                    self.state = JState::Num(NumPhase::ExpDigits);
                    true
                }
                _ => false,
            },
            NumPhase::ExpStart => match b {
                b'0'..=b'9' => {
                    self.state = JState::Num(NumPhase::ExpDigits);
                    true
                }
                _ => false,
            },
            NumPhase::ExpDigits => match b {
                b'0'..=b'9' => true,
                _ => {
                    self.state = JState::AfterValue;
                    self.step_byte(b)
                }
            },
        }
    }

    fn close_container(&mut self, expected: Container) -> bool {
        if self.stack.last() != Some(&expected) {
            return false;
        }
        self.stack.pop();
        self.state = if self.stack.is_empty() {
            JState::Done
        } else {
            JState::AfterValue
        };
        true
    }

    pub(crate) fn allows(&self, piece: &[u8], is_eog: bool) -> bool {
        if self.is_done() {
            return is_eog;
        }
        if is_eog || piece.is_empty() {
            return false;
        }
        let mut copy = self.clone();
        for &b in piece {
            if !copy.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub(crate) fn advance(&mut self, piece: &[u8]) {
        for &b in piece {
            if !self.step_byte(b) {
                break;
            }
        }
    }
}

/// Constrains the function name immediately following `<tool_call>\n<function=`
/// to one of the declared tool names followed by `>\n`, then releases all constraints.
#[derive(Clone, Debug)]
pub(crate) struct ToolNameState {
    targets: Vec<Vec<u8>>,
    emitted: Vec<u8>,
    released: bool,
}

impl ToolNameState {
    pub(crate) fn new(names: &[String]) -> Self {
        Self::with_suffix(names, ">\n")
    }

    pub(crate) fn with_suffix(names: &[String], suffix: &str) -> Self {
        let targets = names
            .iter()
            .map(|n| format!("{n}{suffix}").into_bytes())
            .collect();
        Self {
            targets,
            emitted: Vec::new(),
            released: false,
        }
    }

    pub(crate) fn allows(&self, piece: &[u8], is_eog: bool) -> bool {
        if self.released {
            return true;
        }
        if is_eog || piece.is_empty() {
            return false;
        }
        let mut cand = Vec::with_capacity(self.emitted.len() + piece.len());
        cand.extend_from_slice(&self.emitted);
        cand.extend_from_slice(piece);
        self.targets
            .iter()
            .any(|t| t.starts_with(&cand) || cand.starts_with(t))
    }

    pub(crate) fn advance(&mut self, piece: &[u8]) {
        if self.released {
            return;
        }
        self.emitted.extend_from_slice(piece);
        if self.targets.iter().any(|t| self.emitted.starts_with(t)) {
            self.released = true;
        }
    }
}

pub(crate) enum ConstraintKind {
    JsonObject(JsonObjectState),
    ToolName(ToolNameState),
}

pub(crate) struct TokenConstraint {
    pub(crate) table: Arc<PieceTable>,
    pub(crate) kind: ConstraintKind,
}

impl TokenConstraint {
    pub(crate) fn json_object(table: Arc<PieceTable>, waiting_think: bool) -> Self {
        Self {
            table,
            kind: ConstraintKind::JsonObject(JsonObjectState::new(waiting_think)),
        }
    }

    pub(crate) fn tool_name(table: Arc<PieceTable>, names: &[String]) -> Self {
        Self {
            table,
            kind: ConstraintKind::ToolName(ToolNameState::new(names)),
        }
    }

    pub(crate) fn tool_name_with_suffix(
        table: Arc<PieceTable>,
        names: &[String],
        suffix: &str,
    ) -> Self {
        Self {
            table,
            kind: ConstraintKind::ToolName(ToolNameState::with_suffix(names, suffix)),
        }
    }

    #[inline]
    pub(crate) fn allows(&self, token_id: usize) -> bool {
        let is_eog = self.table.is_eog(token_id);
        let piece = self.table.get(token_id);
        match &self.kind {
            ConstraintKind::JsonObject(s) => s.allows(piece, is_eog),
            ConstraintKind::ToolName(s) => s.allows(piece, is_eog),
        }
    }

    #[inline]
    pub(crate) fn advance(&mut self, token_id: usize) {
        let piece = self.table.get(token_id);
        match &mut self.kind {
            ConstraintKind::JsonObject(s) => s.advance(piece),
            ConstraintKind::ToolName(s) => s.advance(piece),
        }
    }

    #[inline]
    pub(crate) fn force_eog(&self) -> Option<usize> {
        match &self.kind {
            ConstraintKind::JsonObject(s) if s.is_done() => self.table.first_eog(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_object_accepts_nested_utf8_and_rejects_markdown_fences() {
        let mut st = JsonObjectState::new(false);
        assert!(!st.allows(b"```json", false));
        assert!(!st.allows(b"Here is", false));
        assert!(st.allows(b"{", false));
        st.advance(b"{\"title\": \"");
        assert!(st.allows("日本語テスト\\n\"".as_bytes(), false));
        st.advance("日本語テスト\\n\", \"tags\": [\"a\", 123, true, null, -3.5e+2]}".as_bytes());
        assert!(st.is_done());
        assert!(!st.allows(b"\n", false));
        assert!(!st.allows(b"extra", false));
        assert!(st.allows(b"", true));
    }

    #[test]
    fn json_object_waits_for_think_close_before_constraining() {
        let mut st = JsonObjectState::new(true);
        assert!(st.allows(b"Let me think...", false));
        st.advance(b"Let me think...</think>");
        assert!(!st.allows(b"Sure!", false));
        assert!(st.allows(b"\n\n{", false));
        st.advance(b"\n\n{\"ok\":true}");
        assert!(st.is_done());
    }

    #[test]
    fn tool_name_constraint_locks_declared_names_then_releases() {
        let mut st = ToolNameState::new(&["get_weather".into(), "get_time".into()]);
        assert!(st.allows(b"get_", false));
        assert!(!st.allows(b"delete_all", false));
        st.advance(b"get_");
        assert!(st.allows(b"weather>\n", false));
        assert!(st.allows(b"time>\n", false));
        assert!(!st.allows(b"foo", false));
        st.advance(b"weather>\n");
        // Released after `>\n`: arbitrary parameter tokens are allowed.
        assert!(st.allows(b"<parameter=city>\nTokyo\n</parameter>", false));
    }

    #[test]
    fn tool_name_constraint_with_json_quote_suffix_for_inkling() {
        let mut st = ToolNameState::with_suffix(
            &["get_omegahip_status".into(), "list_omegahip_models".into()],
            "\"",
        );
        assert!(st.allows(b"get_", false));
        assert!(st.allows(b"list_", false));
        assert!(!st.allows(b"unload_", false));
        st.advance(b"get_omegahip_status\"");
        assert!(st.allows(b",\"args\":{}}", false));
    }
}
