//! Lightweight incremental token constraints for OpenAI-compatible `response_format`
//! (`json_object` / strict `json_schema`) and `tool_choice: "required"` (multi-tool name selection).
//! Zero external crates; supports `$defs`/`$ref`, `object` (`properties`, `required`,
//! `additionalProperties`), `array` (`items`, `minItems`, `maxItems`), `string` (`minLength`,
//! `maxLength`), `integer`, `number`, `boolean`, `null`, `enum`, `const`, `anyOf`/`oneOf`,
//! `allOf`, and multi-type unions (e.g. `["string", "null"]`).
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Flat, zero-allocation-per-token vocabulary piece table built lazily once per worker.
pub(crate) struct PieceTable {
    offsets: Vec<u32>,
    data: Vec<u8>,
    control: Vec<u8>,
    eog: Vec<usize>,
}

impl PieceTable {
    #[allow(dead_code)]
    pub(crate) fn build(
        vocab_size: usize,
        eog: Vec<usize>,
        mut decode_piece: impl FnMut(usize, &mut Vec<u8>),
    ) -> Arc<Self> {
        Self::build_with_controls(vocab_size, eog, |id, buf| {
            decode_piece(id, buf);
            false
        })
    }

    pub(crate) fn build_with_controls(
        vocab_size: usize,
        eog: Vec<usize>,
        mut decode_piece: impl FnMut(usize, &mut Vec<u8>) -> bool,
    ) -> Arc<Self> {
        let mut offsets = Vec::with_capacity(vocab_size + 1);
        let mut data = Vec::with_capacity(vocab_size * 8);
        let mut control = Vec::with_capacity(vocab_size);
        offsets.push(0);
        for id in 0..vocab_size {
            let is_ctrl = decode_piece(id, &mut data);
            offsets.push(data.len() as u32);
            control.push(u8::from(is_ctrl));
        }
        Arc::new(Self {
            offsets,
            data,
            control,
            eog,
        })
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
    pub(crate) fn is_control(&self, id: usize) -> bool {
        self.control.get(id).copied().unwrap_or(0) != 0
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

impl NumPhase {
    #[inline]
    fn is_complete(self) -> bool {
        matches!(
            self,
            NumPhase::Zero | NumPhase::Int | NumPhase::Frac | NumPhase::ExpDigits
        )
    }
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

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Shared marker waiter: passes arbitrary tokens (including reasoning/ATEM channel markers)
/// until `marker` (e.g. `</think>` or `to=user<|message|>`) has been emitted.
#[derive(Clone, Debug)]
struct MarkerWaiter {
    marker: Vec<u8>,
    tail: Vec<u8>,
    active: bool,
}

impl MarkerWaiter {
    fn new(marker: Option<&[u8]>) -> Self {
        match marker {
            Some(m) if !m.is_empty() => Self {
                marker: m.to_vec(),
                tail: Vec::new(),
                active: true,
            },
            _ => Self {
                marker: Vec::new(),
                tail: Vec::new(),
                active: false,
            },
        }
    }

    #[inline]
    fn is_waiting(&self) -> bool {
        self.active
    }

    fn feed_byte(&mut self, b: u8) {
        if !self.active {
            return;
        }
        self.tail.push(b);
        let cap = self.marker.len().max(16);
        if self.tail.len() > cap {
            let drop = self.tail.len() - cap;
            self.tail.drain(..drop);
        }
        if self.tail.ends_with(&self.marker) {
            self.active = false;
            self.tail.clear();
        }
    }
}

/// Incremental byte-level JSON object automaton.
/// Enforces strict RFC 8259 JSON object syntax (no markdown fences, no trailing text).
#[derive(Clone, Debug)]
pub(crate) struct JsonObjectState {
    waiter: MarkerWaiter,
    state: JState,
    stack: Vec<Container>,
    utf8_rem: u8,
    ws_run: u8,
}

impl JsonObjectState {
    pub(crate) fn new(waiting_think: bool) -> Self {
        Self::with_marker(waiting_think.then_some(b"</think>".as_slice()))
    }

    pub(crate) fn with_marker(marker: Option<&[u8]>) -> Self {
        Self {
            waiter: MarkerWaiter::new(marker),
            state: JState::Start,
            stack: Vec::new(),
            utf8_rem: 0,
            ws_run: 0,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        !self.waiter.is_waiting() && self.state == JState::Done
    }

    fn step_byte(&mut self, b: u8) -> bool {
        if self.waiter.is_waiting() {
            self.waiter.feed_byte(b);
            return true;
        }

        let ws = is_ws(b);
        if ws && !matches!(self.state, JState::Str { .. } | JState::StrEsc { .. } | JState::StrHex { .. }) {
            if self.ws_run >= 32 {
                return false;
            }
            self.ws_run += 1;
        } else {
            self.ws_run = 0;
        }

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
                    self.state = JState::StrHex {
                        is_key,
                        rem: rem - 1,
                    };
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
                        self.state = JState::Lit {
                            target,
                            pos: pos + 1,
                        };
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
                self.state = JState::Lit {
                    target: b"true",
                    pos: 1,
                };
                true
            }
            b'f' => {
                self.state = JState::Lit {
                    target: b"false",
                    pos: 1,
                };
                true
            }
            b'n' => {
                self.state = JState::Lit {
                    target: b"null",
                    pos: 1,
                };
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

    #[inline]
    fn quick_may_start(&self, b: u8) -> bool {
        if self.waiter.is_waiting() {
            return true;
        }
        match self.state {
            JState::Done => false,
            JState::Start => is_ws(b) || b == b'{',
            JState::ObjKeyOrEnd => is_ws(b) || b == b'"' || b == b'}',
            JState::ObjKey => is_ws(b) || b == b'"',
            JState::ObjAfterKey => is_ws(b) || b == b':',
            JState::AfterValue => is_ws(b) || b == b',' || b == b'}' || b == b']',
            _ => true,
        }
    }

    pub(crate) fn allows(&self, piece: &[u8], is_eog: bool, is_control: bool) -> bool {
        if self.is_done() {
            return is_eog;
        }
        if is_eog || piece.is_empty() {
            return false;
        }
        if is_control && !self.waiter.is_waiting() {
            return false;
        }
        if !self.quick_may_start(piece[0]) {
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

// ============================================================================
// Strict JSON Schema Grammar Automaton
// ============================================================================

#[derive(Clone, Debug)]
enum AdditionalProps {
    Any,
    False,
    Schema(usize),
}

#[derive(Clone, Debug)]
struct PropSpec {
    /// Escaped JSON string content without outer quotes (e.g. `city` or `a\"b`).
    json_inner: Vec<u8>,
    schema: usize,
    required: bool,
}

#[derive(Clone, Debug)]
enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String {
        min_len: usize,
        max_len: Option<usize>,
    },
    Enum {
        literals: Vec<Vec<u8>>,
    },
    Object {
        props: Vec<PropSpec>,
        additional: AdditionalProps,
    },
    Array {
        items: usize,
        min_items: usize,
        max_items: Option<usize>,
    },
    Union(Vec<usize>),
}

#[derive(Clone, Debug)]
pub(crate) struct SchemaArena {
    nodes: Vec<SchemaNode>,
    root: usize,
    any_id: usize,
}

fn json_string_inner(s: &str) -> Vec<u8> {
    let encoded = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned());
    let bytes = encoded.as_bytes();
    if bytes.len() >= 2 {
        bytes[1..bytes.len() - 1].to_vec()
    } else {
        Vec::new()
    }
}

fn canonical_json_bytes(v: &Value) -> Vec<u8> {
    serde_json::to_string(v).unwrap_or_default().into_bytes()
}

impl SchemaArena {
    pub(crate) fn compile(schema: &Value) -> Arc<Self> {
        let mut defs: HashMap<String, Value> = HashMap::new();
        if let Some(obj) = schema.as_object() {
            for key in ["$defs", "definitions"] {
                if let Some(map) = obj.get(key).and_then(Value::as_object) {
                    for (k, v) in map {
                        defs.insert(format!("#/{key}/{k}"), v.clone());
                    }
                }
            }
        }
        let mut arena = Self {
            nodes: vec![SchemaNode::Any],
            root: 0,
            any_id: 0,
        };
        let mut active_refs = HashSet::new();
        let root = arena.compile_node(schema, &defs, &mut active_refs, 0);
        arena.root = root;
        Arc::new(arena)
    }

    fn push(&mut self, node: SchemaNode) -> usize {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    fn compile_node(
        &mut self,
        schema: &Value,
        defs: &HashMap<String, Value>,
        active_refs: &mut HashSet<String>,
        depth: usize,
    ) -> usize {
        if depth > 14 {
            return self.any_id;
        }
        let Some(obj) = schema.as_object() else {
            return self.any_id;
        };

        // 1. Local $ref resolution (`#/$defs/...` or `#/definitions/...`)
        if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
            if let Some(target) = defs.get(ref_str) {
                if active_refs.contains(ref_str) {
                    // Recursive reference: degrade safely to generic JSON value.
                    return self.any_id;
                }
                active_refs.insert(ref_str.to_owned());
                let id = self.compile_node(target, defs, active_refs, depth + 1);
                active_refs.remove(ref_str);
                return id;
            }
            return self.any_id;
        }

        // 2. `const`
        if let Some(c) = obj.get("const") {
            let lit = canonical_json_bytes(c);
            if !lit.is_empty() {
                return self.push(SchemaNode::Enum {
                    literals: vec![lit],
                });
            }
        }

        // 3. `enum`
        if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
            if !arr.is_empty() && arr.len() <= 128 {
                let mut literals: Vec<Vec<u8>> = Vec::with_capacity(arr.len());
                for item in arr {
                    let b = canonical_json_bytes(item);
                    if !b.is_empty() && !literals.contains(&b) {
                        literals.push(b);
                    }
                }
                if !literals.is_empty() {
                    return self.push(SchemaNode::Enum { literals });
                }
            }
        }

        // 4. `anyOf` / `oneOf`
        for key in ["anyOf", "oneOf"] {
            if let Some(arr) = obj.get(key).and_then(Value::as_array) {
                if !arr.is_empty() && arr.len() <= 16 {
                    let mut branches = Vec::with_capacity(arr.len());
                    for sub in arr {
                        branches.push(self.compile_node(sub, defs, active_refs, depth + 1));
                    }
                    if branches.len() == 1 {
                        return branches[0];
                    }
                    return self.push(SchemaNode::Union(branches));
                }
            }
        }

        // 5. `allOf` (unwrap single element or merge object schemas)
        if let Some(arr) = obj.get("allOf").and_then(Value::as_array) {
            if arr.len() == 1 {
                return self.compile_node(&arr[0], defs, active_refs, depth + 1);
            }
            if !arr.is_empty() {
                if let Some(merged) = merge_all_of(arr, defs) {
                    return self.compile_node(&merged, defs, active_refs, depth + 1);
                }
            }
        }

        // 6. Multi-type array e.g. `type: ["string", "null"]`
        if let Some(types) = obj.get("type").and_then(Value::as_array) {
            let mut branches = Vec::new();
            for ty in types {
                if let Some(s) = ty.as_str() {
                    branches.push(self.compile_typed(s, obj, defs, active_refs, depth));
                }
            }
            if branches.len() == 1 {
                return branches[0];
            }
            if !branches.is_empty() {
                return self.push(SchemaNode::Union(branches));
            }
        }

        // 7. Single `type` or inferred from `properties` / `items`
        if let Some(ty) = obj.get("type").and_then(Value::as_str) {
            return self.compile_typed(ty, obj, defs, active_refs, depth);
        }
        if obj.contains_key("properties")
            || obj.contains_key("required")
            || obj.contains_key("additionalProperties")
        {
            return self.compile_typed("object", obj, defs, active_refs, depth);
        }
        if obj.contains_key("items") {
            return self.compile_typed("array", obj, defs, active_refs, depth);
        }

        self.any_id
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &Map<String, Value>,
        defs: &HashMap<String, Value>,
        active_refs: &mut HashSet<String>,
        depth: usize,
    ) -> usize {
        match ty {
            "null" => self.push(SchemaNode::Null),
            "boolean" => self.push(SchemaNode::Bool),
            "integer" => self.push(SchemaNode::Integer),
            "number" => self.push(SchemaNode::Number),
            "string" => {
                let min_len = obj
                    .get("minLength")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).min(4096))
                    .unwrap_or(0);
                let max_len = obj
                    .get("maxLength")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).max(min_len));
                self.push(SchemaNode::String { min_len, max_len })
            }
            "array" => {
                let items = match obj.get("items") {
                    Some(v) if v.is_object() => self.compile_node(v, defs, active_refs, depth + 1),
                    _ => self.any_id,
                };
                let min_items = obj
                    .get("minItems")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).min(1024))
                    .unwrap_or(0);
                let max_items = obj
                    .get("maxItems")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).max(min_items));
                self.push(SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                })
            }
            "object" => {
                let req_set: HashSet<&str> = obj
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let mut props = Vec::new();
                let mut seen_names = HashSet::new();
                if let Some(pmap) = obj.get("properties").and_then(Value::as_object) {
                    for (k, v) in pmap {
                        let child = self.compile_node(v, defs, active_refs, depth + 1);
                        seen_names.insert(k.as_str());
                        props.push(PropSpec {
                            json_inner: json_string_inner(k),
                            schema: child,
                            required: req_set.contains(k.as_str()),
                        });
                    }
                }
                // Ensure any required key missing from `properties` is still satisfiable.
                if let Some(req_arr) = obj.get("required").and_then(Value::as_array) {
                    for r in req_arr.iter().filter_map(Value::as_str) {
                        if !seen_names.contains(r) {
                            seen_names.insert(r);
                            props.push(PropSpec {
                                json_inner: json_string_inner(r),
                                schema: self.any_id,
                                required: true,
                            });
                        }
                    }
                }
                let additional = match obj.get("additionalProperties") {
                    Some(Value::Bool(false)) => AdditionalProps::False,
                    Some(v) if v.is_object() => {
                        AdditionalProps::Schema(self.compile_node(v, defs, active_refs, depth + 1))
                    }
                    _ => AdditionalProps::Any,
                };
                self.push(SchemaNode::Object { props, additional })
            }
            _ => self.any_id,
        }
    }
}

fn merge_all_of(arr: &[Value], defs: &HashMap<String, Value>) -> Option<Value> {
    let mut props = Map::new();
    let mut required: Vec<Value> = Vec::new();
    let mut additional: Option<Value> = None;
    let mut saw_obj = false;
    for item in arr {
        let resolved = item
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|r| defs.get(r))
            .unwrap_or(item);
        let obj = resolved.as_object()?;
        if obj.get("type").and_then(Value::as_str) == Some("object")
            || obj.contains_key("properties")
            || obj.contains_key("required")
        {
            saw_obj = true;
            if let Some(pm) = obj.get("properties").and_then(Value::as_object) {
                for (k, v) in pm {
                    props.insert(k.clone(), v.clone());
                }
            }
            if let Some(ra) = obj.get("required").and_then(Value::as_array) {
                for r in ra {
                    if !required.contains(r) {
                        required.push(r.clone());
                    }
                }
            }
            if obj.get("additionalProperties") == Some(&Value::Bool(false)) {
                additional = Some(Value::Bool(false));
            }
        }
    }
    if !saw_obj {
        return None;
    }
    let mut out = Map::new();
    out.insert("type".into(), Value::String("object".into()));
    out.insert("properties".into(), Value::Object(props));
    if !required.is_empty() {
        out.insert("required".into(), Value::Array(required));
    }
    if let Some(ap) = additional {
        out.insert("additionalProperties".into(), ap);
    }
    Some(Value::Object(out))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SFrame {
    AnyObj,
    AnyArr,
    Obj {
        node_id: usize,
        seen_lo: u64,
        seen_hi: Vec<bool>,
    },
    Arr {
        node_id: usize,
        count: usize,
    },
}

impl SFrame {
    fn new_obj(node_id: usize, prop_count: usize) -> Self {
        Self::Obj {
            node_id,
            seen_lo: 0,
            seen_hi: if prop_count > 64 {
                vec![false; prop_count - 64]
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    fn is_prop_seen(&self, idx: usize) -> bool {
        match self {
            SFrame::Obj { seen_lo, seen_hi, .. } => {
                if idx < 64 {
                    (*seen_lo & (1u64 << idx)) != 0
                } else {
                    seen_hi.get(idx - 64).copied().unwrap_or(false)
                }
            }
            _ => false,
        }
    }

    #[inline]
    fn mark_prop_seen(&mut self, idx: usize) {
        if let SFrame::Obj { seen_lo, seen_hi, .. } = self {
            if idx < 64 {
                *seen_lo |= 1u64 << idx;
            } else if let Some(slot) = seen_hi.get_mut(idx - 64) {
                *slot = true;
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SPhase {
    ExpectValue(usize),
    ObjKeyOrEnd,
    ObjKey,
    ObjKeyStr {
        buf: Vec<u8>,
        esc: bool,
        hex_rem: u8,
        utf8_rem: u8,
    },
    ObjColon(usize),
    ArrValOrEnd,
    AfterValue,
    Str {
        min_len: usize,
        max_len: Option<usize>,
        chars: usize,
        esc: bool,
        hex_rem: u8,
        utf8_rem: u8,
    },
    Num {
        phase: NumPhase,
        integer_only: bool,
    },
    Lit {
        target: &'static [u8],
        pos: u8,
    },
    EnumMatch {
        node_id: usize,
        buf: Vec<u8>,
    },
    Done,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SchemaCursor {
    phase: SPhase,
    stack: Vec<SFrame>,
    ws_run: u8,
}

impl SchemaCursor {
    fn new(root: usize) -> Self {
        Self {
            phase: SPhase::ExpectValue(root),
            stack: Vec::new(),
            ws_run: 0,
        }
    }

    fn is_strict_done(&self) -> bool {
        self.phase == SPhase::Done
    }

    fn can_end_eog(&self, arena: &SchemaArena) -> bool {
        if self.phase == SPhase::Done {
            return true;
        }
        if !self.stack.is_empty() {
            return false;
        }
        match &self.phase {
            SPhase::Num { phase, .. } => phase.is_complete(),
            SPhase::EnumMatch { node_id, buf } => {
                if let SchemaNode::Enum { literals } = &arena.nodes[*node_id] {
                    literals.iter().any(|l| l == buf)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn obj_can_close(&self, arena: &SchemaArena) -> bool {
        match self.stack.last() {
            Some(SFrame::AnyObj) => true,
            Some(frame @ SFrame::Obj { node_id, .. }) => {
                if let SchemaNode::Object { props, .. } = &arena.nodes[*node_id] {
                    props
                        .iter()
                        .enumerate()
                        .all(|(i, p)| !p.required || frame.is_prop_seen(i))
                } else {
                    true
                }
            }
            _ => false,
        }
    }

    fn obj_can_add_key(&self, arena: &SchemaArena) -> bool {
        match self.stack.last() {
            Some(SFrame::AnyObj) => true,
            Some(frame @ SFrame::Obj { node_id, .. }) => {
                if let SchemaNode::Object { props, additional } = &arena.nodes[*node_id] {
                    !matches!(additional, AdditionalProps::False)
                        || (0..props.len()).any(|i| !frame.is_prop_seen(i))
                } else {
                    true
                }
            }
            _ => false,
        }
    }

    fn arr_can_close(&self, arena: &SchemaArena) -> bool {
        match self.stack.last() {
            Some(SFrame::AnyArr) => true,
            Some(SFrame::Arr { node_id, count }) => {
                if let SchemaNode::Array { min_items, .. } = &arena.nodes[*node_id] {
                    *count >= *min_items
                } else {
                    true
                }
            }
            _ => false,
        }
    }

    fn arr_can_add_item(&self, arena: &SchemaArena) -> Option<usize> {
        match self.stack.last() {
            Some(SFrame::AnyArr) => Some(arena.any_id),
            Some(SFrame::Arr { node_id, count }) => {
                if let SchemaNode::Array {
                    items, max_items, ..
                } = &arena.nodes[*node_id]
                {
                    if max_items.is_none_or(|m| *count < m) {
                        Some(*items)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.phase = SPhase::Done;
        } else {
            if let Some(SFrame::Arr { count, .. }) = self.stack.last_mut() {
                *count += 1;
            }
            self.phase = SPhase::AfterValue;
        }
    }

    fn close_top(&mut self) {
        self.stack.pop();
        self.finish_value();
    }

    /// Quick O(1) first-byte pre-check to reject impossible tokens without cloning.
    fn quick_may_start(&self, arena: &SchemaArena, b: u8) -> bool {
        match &self.phase {
            SPhase::Done => false,
            SPhase::ObjKeyOrEnd => is_ws(b) || b == b'"' || b == b'}',
            SPhase::ObjKey => is_ws(b) || b == b'"',
            SPhase::ObjColon(_) => is_ws(b) || b == b':',
            SPhase::AfterValue => is_ws(b) || b == b',' || b == b'}' || b == b']',
            SPhase::ExpectValue(node_id) => {
                if is_ws(b) {
                    return true;
                }
                quick_node_start(arena, *node_id, b, 0)
            }
            SPhase::Lit { target, pos } => {
                let idx = *pos as usize;
                idx < target.len() && b == target[idx]
            }
            _ => true,
        }
    }

    /// Step one byte, pushing resulting valid cursor(s) into `out`.
    fn step_byte(mut self, arena: &SchemaArena, b: u8, out: &mut Vec<SchemaCursor>) {
        let in_str_or_enum = matches!(
            self.phase,
            SPhase::ObjKeyStr { .. } | SPhase::Str { .. } | SPhase::EnumMatch { .. }
        );
        if is_ws(b) && !in_str_or_enum {
            if self.ws_run >= 32 {
                return;
            }
            self.ws_run += 1;
        } else {
            self.ws_run = 0;
        }

        match self.phase.clone() {
            SPhase::Done => {}
            SPhase::ExpectValue(node_id) => {
                if is_ws(b) {
                    out.push(self);
                    return;
                }
                self.start_value(arena, node_id, b, 0, out);
            }
            SPhase::ObjKeyOrEnd => {
                if is_ws(b) {
                    out.push(self);
                } else if b == b'}' && self.obj_can_close(arena) {
                    self.close_top();
                    out.push(self);
                } else if b == b'"' && self.obj_can_add_key(arena) {
                    self.phase = SPhase::ObjKeyStr {
                        buf: Vec::new(),
                        esc: false,
                        hex_rem: 0,
                        utf8_rem: 0,
                    };
                    out.push(self);
                }
            }
            SPhase::ObjKey => {
                if is_ws(b) {
                    out.push(self);
                } else if b == b'"' && self.obj_can_add_key(arena) {
                    self.phase = SPhase::ObjKeyStr {
                        buf: Vec::new(),
                        esc: false,
                        hex_rem: 0,
                        utf8_rem: 0,
                    };
                    out.push(self);
                }
            }
            SPhase::ObjKeyStr {
                mut buf,
                mut esc,
                mut hex_rem,
                mut utf8_rem,
            } => {
                let strict_closed = match self.stack.last() {
                    Some(SFrame::Obj { node_id, .. }) => matches!(
                        &arena.nodes[*node_id],
                        SchemaNode::Object {
                            additional: AdditionalProps::False,
                            ..
                        }
                    ),
                    _ => false,
                };
                if strict_closed {
                    // Exact prefix match against unseen declared property names.
                    let node_id = match self.stack.last() {
                        Some(SFrame::Obj { node_id, .. }) => *node_id,
                        _ => return,
                    };
                    let SchemaNode::Object { props, .. } = &arena.nodes[node_id] else {
                        return;
                    };
                    let top = self.stack.last().unwrap();
                    if b == b'"' {
                        let matched = props
                            .iter()
                            .enumerate()
                            .find(|(i, p)| !top.is_prop_seen(*i) && p.json_inner == buf)
                            .map(|(i, p)| (i, p.schema));
                        if let Some((idx, val_schema)) = matched {
                            self.stack.last_mut().unwrap().mark_prop_seen(idx);
                            self.phase = SPhase::ObjColon(val_schema);
                            out.push(self);
                        }
                    } else {
                        buf.push(b);
                        let has_prefix = props
                            .iter()
                            .enumerate()
                            .any(|(i, p)| !top.is_prop_seen(i) && p.json_inner.starts_with(&buf));
                        if has_prefix {
                            self.phase = SPhase::ObjKeyStr {
                                buf,
                                esc: false,
                                hex_rem: 0,
                                utf8_rem: 0,
                            };
                            out.push(self);
                        }
                    }
                    return;
                }

                // Open or additionalProperties-schema object: accept any valid JSON string key,
                // rejecting duplicates of already-seen declared properties.
                if hex_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return;
                    }
                    buf.push(b);
                    hex_rem -= 1;
                    self.phase = SPhase::ObjKeyStr {
                        buf,
                        esc: false,
                        hex_rem,
                        utf8_rem,
                    };
                    out.push(self);
                    return;
                }
                if esc {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            buf.push(b);
                            esc = false;
                        }
                        b'u' => {
                            buf.push(b);
                            esc = false;
                            hex_rem = 4;
                        }
                        _ => return,
                    }
                    self.phase = SPhase::ObjKeyStr {
                        buf,
                        esc,
                        hex_rem,
                        utf8_rem,
                    };
                    out.push(self);
                    return;
                }
                if utf8_rem > 0 {
                    if (b & 0xC0) != 0x80 {
                        return;
                    }
                    buf.push(b);
                    utf8_rem -= 1;
                    self.phase = SPhase::ObjKeyStr {
                        buf,
                        esc,
                        hex_rem,
                        utf8_rem,
                    };
                    out.push(self);
                    return;
                }
                if b == b'"' {
                    match self.stack.last().cloned() {
                        Some(SFrame::AnyObj) => {
                            self.phase = SPhase::ObjColon(arena.any_id);
                            out.push(self);
                        }
                        Some(frame @ SFrame::Obj { node_id, .. }) => {
                            if let SchemaNode::Object { props, additional } = &arena.nodes[node_id]
                            {
                                if let Some((idx, prop)) =
                                    props.iter().enumerate().find(|(_, p)| p.json_inner == buf)
                                {
                                    if frame.is_prop_seen(idx) {
                                        return; // Reject duplicate key.
                                    }
                                    self.stack.last_mut().unwrap().mark_prop_seen(idx);
                                    self.phase = SPhase::ObjColon(prop.schema);
                                    out.push(self);
                                } else {
                                    let val_schema = match additional {
                                        AdditionalProps::Any => arena.any_id,
                                        AdditionalProps::Schema(s) => *s,
                                        AdditionalProps::False => return,
                                    };
                                    self.phase = SPhase::ObjColon(val_schema);
                                    out.push(self);
                                }
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                if b == b'\\' {
                    if buf.len() >= 256 {
                        return;
                    }
                    buf.push(b);
                    self.phase = SPhase::ObjKeyStr {
                        buf,
                        esc: true,
                        hex_rem: 0,
                        utf8_rem: 0,
                    };
                    out.push(self);
                } else if b >= 0x20 {
                    if buf.len() >= 256 {
                        return;
                    }
                    if b < 0x80 {
                        buf.push(b);
                    } else if (0xC2..=0xDF).contains(&b) {
                        buf.push(b);
                        utf8_rem = 1;
                    } else if (0xE0..=0xEF).contains(&b) {
                        buf.push(b);
                        utf8_rem = 2;
                    } else if (0xF0..=0xF4).contains(&b) {
                        buf.push(b);
                        utf8_rem = 3;
                    } else {
                        return;
                    }
                    self.phase = SPhase::ObjKeyStr {
                        buf,
                        esc: false,
                        hex_rem: 0,
                        utf8_rem,
                    };
                    out.push(self);
                }
            }
            SPhase::ObjColon(val_schema) => {
                if is_ws(b) {
                    out.push(self);
                } else if b == b':' {
                    self.phase = SPhase::ExpectValue(val_schema);
                    out.push(self);
                }
            }
            SPhase::ArrValOrEnd => {
                if is_ws(b) {
                    out.push(self);
                } else if b == b']' && self.arr_can_close(arena) {
                    self.close_top();
                    out.push(self);
                } else if let Some(item_schema) = self.arr_can_add_item(arena) {
                    self.start_value(arena, item_schema, b, 0, out);
                }
            }
            SPhase::AfterValue => {
                if is_ws(b) {
                    out.push(self);
                } else if b == b',' {
                    match self.stack.last() {
                        Some(SFrame::AnyObj | SFrame::Obj { .. }) if self.obj_can_add_key(arena) => {
                            self.phase = SPhase::ObjKey;
                            out.push(self);
                        }
                        Some(SFrame::AnyArr | SFrame::Arr { .. }) => {
                            if let Some(item_schema) = self.arr_can_add_item(arena) {
                                self.phase = SPhase::ExpectValue(item_schema);
                                out.push(self);
                            }
                        }
                        _ => {}
                    }
                } else if b == b'}' && self.obj_can_close(arena) {
                    self.close_top();
                    out.push(self);
                } else if b == b']' && self.arr_can_close(arena) {
                    self.close_top();
                    out.push(self);
                }
            }
            SPhase::Str {
                min_len,
                max_len,
                mut chars,
                mut esc,
                mut hex_rem,
                mut utf8_rem,
            } => {
                if hex_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return;
                    }
                    hex_rem -= 1;
                    self.phase = SPhase::Str {
                        min_len,
                        max_len,
                        chars,
                        esc: false,
                        hex_rem,
                        utf8_rem,
                    };
                    out.push(self);
                    return;
                }
                if esc {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            esc = false;
                        }
                        b'u' => {
                            esc = false;
                            hex_rem = 4;
                        }
                        _ => return,
                    }
                    self.phase = SPhase::Str {
                        min_len,
                        max_len,
                        chars,
                        esc,
                        hex_rem,
                        utf8_rem,
                    };
                    out.push(self);
                    return;
                }
                if utf8_rem > 0 {
                    if (b & 0xC0) != 0x80 {
                        return;
                    }
                    utf8_rem -= 1;
                    self.phase = SPhase::Str {
                        min_len,
                        max_len,
                        chars,
                        esc,
                        hex_rem,
                        utf8_rem,
                    };
                    out.push(self);
                    return;
                }
                if b == b'"' {
                    if chars >= min_len {
                        self.finish_value();
                        out.push(self);
                    }
                    return;
                }
                if max_len.is_some_and(|m| chars >= m) {
                    return;
                }
                if b == b'\\' {
                    chars += 1;
                    self.phase = SPhase::Str {
                        min_len,
                        max_len,
                        chars,
                        esc: true,
                        hex_rem: 0,
                        utf8_rem: 0,
                    };
                    out.push(self);
                } else if b >= 0x20 {
                    if b < 0x80 {
                        chars += 1;
                    } else if (0xC2..=0xDF).contains(&b) {
                        chars += 1;
                        utf8_rem = 1;
                    } else if (0xE0..=0xEF).contains(&b) {
                        chars += 1;
                        utf8_rem = 2;
                    } else if (0xF0..=0xF4).contains(&b) {
                        chars += 1;
                        utf8_rem = 3;
                    } else {
                        return;
                    }
                    self.phase = SPhase::Str {
                        min_len,
                        max_len,
                        chars,
                        esc: false,
                        hex_rem: 0,
                        utf8_rem,
                    };
                    out.push(self);
                }
            }
            SPhase::Num {
                phase,
                integer_only,
            } => {
                self.step_num(arena, phase, integer_only, b, out);
            }
            SPhase::Lit { target, pos } => {
                let idx = pos as usize;
                if idx < target.len() && b == target[idx] {
                    if idx + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.phase = SPhase::Lit {
                            target,
                            pos: pos + 1,
                        };
                    }
                    out.push(self);
                }
            }
            SPhase::EnumMatch { node_id, mut buf } => {
                let SchemaNode::Enum { literals } = &arena.nodes[node_id] else {
                    return;
                };
                // Case 1: continuing a matching literal with `b`
                let mut cand = buf.clone();
                cand.push(b);
                let any_prefix = literals.iter().any(|l| l.starts_with(&cand));
                let exact_now = literals.iter().any(|l| l == &cand);
                let any_longer = literals
                    .iter()
                    .any(|l| l.len() > cand.len() && l.starts_with(&cand));
                if any_prefix {
                    if exact_now && !any_longer {
                        let mut done_cur = self.clone();
                        done_cur.finish_value();
                        out.push(done_cur);
                    } else {
                        let mut cont_cur = self.clone();
                        cont_cur.phase = SPhase::EnumMatch {
                            node_id,
                            buf: cand,
                        };
                        out.push(cont_cur);
                    }
                }
                // Case 2: `buf` was ALREADY a complete literal and `b` is a following delimiter
                if !buf.is_empty() && literals.iter().any(|l| l == &buf) {
                    buf.clear();
                    let _ = buf;
                    self.finish_value();
                    if self.phase != SPhase::Done {
                        self.step_byte(arena, b, out);
                    }
                }
            }
        }
    }

    fn start_value(
        &mut self,
        arena: &SchemaArena,
        node_id: usize,
        b: u8,
        depth: usize,
        out: &mut Vec<SchemaCursor>,
    ) {
        if depth > 8 {
            return;
        }
        match &arena.nodes[node_id] {
            SchemaNode::Union(children) => {
                for &ch in children {
                    let mut branch = self.clone();
                    branch.start_value(arena, ch, b, depth + 1, out);
                }
            }
            SchemaNode::Any => {
                self.start_any_value(b, out);
            }
            SchemaNode::Null => {
                if b == b'n' {
                    self.phase = SPhase::Lit {
                        target: b"null",
                        pos: 1,
                    };
                    out.push(self.clone());
                }
            }
            SchemaNode::Bool => match b {
                b't' => {
                    self.phase = SPhase::Lit {
                        target: b"true",
                        pos: 1,
                    };
                    out.push(self.clone());
                }
                b'f' => {
                    self.phase = SPhase::Lit {
                        target: b"false",
                        pos: 1,
                    };
                    out.push(self.clone());
                }
                _ => {}
            },
            SchemaNode::Integer | SchemaNode::Number => {
                let integer_only = matches!(&arena.nodes[node_id], SchemaNode::Integer);
                let np = match b {
                    b'-' => Some(NumPhase::AfterMinus),
                    b'0' => Some(NumPhase::Zero),
                    b'1'..=b'9' => Some(NumPhase::Int),
                    _ => None,
                };
                if let Some(phase) = np {
                    self.phase = SPhase::Num {
                        phase,
                        integer_only,
                    };
                    out.push(self.clone());
                }
            }
            SchemaNode::String { min_len, max_len } => {
                if b == b'"' {
                    self.phase = SPhase::Str {
                        min_len: *min_len,
                        max_len: *max_len,
                        chars: 0,
                        esc: false,
                        hex_rem: 0,
                        utf8_rem: 0,
                    };
                    out.push(self.clone());
                }
            }
            SchemaNode::Enum { literals } => {
                let first = [b];
                if literals.iter().any(|l| l.starts_with(&first)) {
                    let exact = literals.iter().any(|l| l.as_slice() == first);
                    let longer = literals
                        .iter()
                        .any(|l| l.len() > 1 && l.starts_with(&first));
                    if exact && !longer {
                        self.finish_value();
                    } else {
                        self.phase = SPhase::EnumMatch {
                            node_id,
                            buf: vec![b],
                        };
                    }
                    out.push(self.clone());
                }
            }
            SchemaNode::Object { props, .. } => {
                if b == b'{' && self.stack.len() < 32 {
                    self.stack.push(SFrame::new_obj(node_id, props.len()));
                    self.phase = SPhase::ObjKeyOrEnd;
                    out.push(self.clone());
                }
            }
            SchemaNode::Array { .. } => {
                if b == b'[' && self.stack.len() < 32 {
                    self.stack.push(SFrame::Arr { node_id, count: 0 });
                    self.phase = SPhase::ArrValOrEnd;
                    out.push(self.clone());
                }
            }
        }
    }

    fn start_any_value(&mut self, b: u8, out: &mut Vec<SchemaCursor>) {
        match b {
            b'{' if self.stack.len() < 32 => {
                self.stack.push(SFrame::AnyObj);
                self.phase = SPhase::ObjKeyOrEnd;
                out.push(self.clone());
            }
            b'[' if self.stack.len() < 32 => {
                self.stack.push(SFrame::AnyArr);
                self.phase = SPhase::ArrValOrEnd;
                out.push(self.clone());
            }
            b'"' => {
                self.phase = SPhase::Str {
                    min_len: 0,
                    max_len: None,
                    chars: 0,
                    esc: false,
                    hex_rem: 0,
                    utf8_rem: 0,
                };
                out.push(self.clone());
            }
            b'-' => {
                self.phase = SPhase::Num {
                    phase: NumPhase::AfterMinus,
                    integer_only: false,
                };
                out.push(self.clone());
            }
            b'0' => {
                self.phase = SPhase::Num {
                    phase: NumPhase::Zero,
                    integer_only: false,
                };
                out.push(self.clone());
            }
            b'1'..=b'9' => {
                self.phase = SPhase::Num {
                    phase: NumPhase::Int,
                    integer_only: false,
                };
                out.push(self.clone());
            }
            b't' => {
                self.phase = SPhase::Lit {
                    target: b"true",
                    pos: 1,
                };
                out.push(self.clone());
            }
            b'f' => {
                self.phase = SPhase::Lit {
                    target: b"false",
                    pos: 1,
                };
                out.push(self.clone());
            }
            b'n' => {
                self.phase = SPhase::Lit {
                    target: b"null",
                    pos: 1,
                };
                out.push(self.clone());
            }
            _ => {}
        }
    }

    fn step_num(
        mut self,
        arena: &SchemaArena,
        phase: NumPhase,
        integer_only: bool,
        b: u8,
        out: &mut Vec<SchemaCursor>,
    ) {
        let next = match phase {
            NumPhase::AfterMinus => match b {
                b'0' => Some(NumPhase::Zero),
                b'1'..=b'9' => Some(NumPhase::Int),
                _ => return,
            },
            NumPhase::Zero => match b {
                b'.' if !integer_only => Some(NumPhase::DotStart),
                b'e' | b'E' if !integer_only => Some(NumPhase::ExpSign),
                _ => None,
            },
            NumPhase::Int => match b {
                b'0'..=b'9' => Some(NumPhase::Int),
                b'.' if !integer_only => Some(NumPhase::DotStart),
                b'e' | b'E' if !integer_only => Some(NumPhase::ExpSign),
                _ => None,
            },
            NumPhase::DotStart => match b {
                b'0'..=b'9' => Some(NumPhase::Frac),
                _ => return,
            },
            NumPhase::Frac => match b {
                b'0'..=b'9' => Some(NumPhase::Frac),
                b'e' | b'E' => Some(NumPhase::ExpSign),
                _ => None,
            },
            NumPhase::ExpSign => match b {
                b'+' | b'-' => Some(NumPhase::ExpStart),
                b'0'..=b'9' => Some(NumPhase::ExpDigits),
                _ => return,
            },
            NumPhase::ExpStart => match b {
                b'0'..=b'9' => Some(NumPhase::ExpDigits),
                _ => return,
            },
            NumPhase::ExpDigits => match b {
                b'0'..=b'9' => Some(NumPhase::ExpDigits),
                _ => None,
            },
        };
        if let Some(np) = next {
            self.phase = SPhase::Num {
                phase: np,
                integer_only,
            };
            out.push(self);
        } else {
            // Re-dispatch delimiter after a completed number.
            self.finish_value();
            if self.phase != SPhase::Done {
                self.step_byte(arena, b, out);
            }
        }
    }
}

fn quick_node_start(arena: &SchemaArena, node_id: usize, b: u8, depth: usize) -> bool {
    if depth > 8 {
        return true;
    }
    match &arena.nodes[node_id] {
        SchemaNode::Any => matches!(b, b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n'),
        SchemaNode::Null => b == b'n',
        SchemaNode::Bool => b == b't' || b == b'f',
        SchemaNode::Integer | SchemaNode::Number => b == b'-' || b.is_ascii_digit(),
        SchemaNode::String { .. } => b == b'"',
        SchemaNode::Enum { literals } => literals.iter().any(|l| l.first() == Some(&b)),
        SchemaNode::Object { .. } => b == b'{',
        SchemaNode::Array { .. } => b == b'[',
        SchemaNode::Union(children) => children
            .iter()
            .any(|&ch| quick_node_start(arena, ch, b, depth + 1)),
    }
}

/// Incremental strict JSON Schema automaton supporting NFA union branches (`anyOf`/`oneOf`/nullable).
#[derive(Clone, Debug)]
pub(crate) struct JsonSchemaState {
    arena: Arc<SchemaArena>,
    waiter: MarkerWaiter,
    branches: Vec<SchemaCursor>,
}

impl JsonSchemaState {
    pub(crate) fn new(schema: &Value, marker: Option<&[u8]>) -> Self {
        let arena = SchemaArena::compile(schema);
        let root = arena.root;
        Self {
            arena,
            waiter: MarkerWaiter::new(marker),
            branches: vec![SchemaCursor::new(root)],
        }
    }

    pub(crate) fn is_strict_done(&self) -> bool {
        !self.waiter.is_waiting()
            && !self.branches.is_empty()
            && self.branches.iter().all(SchemaCursor::is_strict_done)
    }

    pub(crate) fn can_end_eog(&self) -> bool {
        !self.waiter.is_waiting()
            && self
                .branches
                .iter()
                .any(|c| c.can_end_eog(&self.arena))
    }

    fn step_byte(&mut self, b: u8) -> bool {
        if self.waiter.is_waiting() {
            self.waiter.feed_byte(b);
            return true;
        }
        let mut next = Vec::with_capacity(self.branches.len());
        let old = std::mem::take(&mut self.branches);
        for cur in old {
            cur.step_byte(&self.arena, b, &mut next);
            if next.len() >= 32 {
                break;
            }
        }
        // Deduplicate branches when multiple union paths converge.
        if next.len() > 1 {
            let mut dedup: Vec<SchemaCursor> = Vec::with_capacity(next.len());
            for c in next {
                if !dedup.contains(&c) {
                    dedup.push(c);
                }
            }
            next = dedup;
        }
        self.branches = next;
        !self.branches.is_empty()
    }

    pub(crate) fn allows(&self, piece: &[u8], is_eog: bool, is_control: bool) -> bool {
        if is_eog {
            return self.can_end_eog();
        }
        if self.is_strict_done() || piece.is_empty() {
            return false;
        }
        if is_control && !self.waiter.is_waiting() {
            return false;
        }
        if !self.waiter.is_waiting()
            && !self
                .branches
                .iter()
                .any(|c| c.quick_may_start(&self.arena, piece[0]))
        {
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

/// Constrains the function name immediately following `<tool_call>\n<function=` (or ` to=` on Muse)
/// to one of the declared tool names followed by `suffix` (`>\n` / `<|message|>` / `"`), then
/// releases all constraints so speculative decoding / GPU argmax resumes at full speed.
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

    #[inline]
    pub(crate) fn is_released(&self) -> bool {
        self.released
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
    JsonSchema(JsonSchemaState),
    ToolName(ToolNameState),
}

pub(crate) struct TokenConstraint {
    pub(crate) table: Arc<PieceTable>,
    pub(crate) kind: ConstraintKind,
}

impl TokenConstraint {
    #[allow(dead_code)]
    pub(crate) fn json_object(table: Arc<PieceTable>, waiting_think: bool) -> Self {
        Self {
            table,
            kind: ConstraintKind::JsonObject(JsonObjectState::new(waiting_think)),
        }
    }

    pub(crate) fn json_object_with_marker(
        table: Arc<PieceTable>,
        marker: Option<&[u8]>,
    ) -> Self {
        Self {
            table,
            kind: ConstraintKind::JsonObject(JsonObjectState::with_marker(marker)),
        }
    }

    pub(crate) fn json_schema_with_marker(
        table: Arc<PieceTable>,
        schema: &Value,
        marker: Option<&[u8]>,
    ) -> Self {
        Self {
            table,
            kind: ConstraintKind::JsonSchema(JsonSchemaState::new(schema, marker)),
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
    pub(crate) fn is_released(&self) -> bool {
        matches!(&self.kind, ConstraintKind::ToolName(s) if s.is_released())
    }

    #[inline]
    pub(crate) fn allows(&self, token_id: usize) -> bool {
        let is_eog = self.table.is_eog(token_id);
        let is_ctrl = self.table.is_control(token_id);
        let piece = self.table.get(token_id);
        match &self.kind {
            ConstraintKind::JsonObject(s) => s.allows(piece, is_eog, is_ctrl),
            ConstraintKind::JsonSchema(s) => s.allows(piece, is_eog, is_ctrl),
            ConstraintKind::ToolName(s) => s.allows(piece, is_eog),
        }
    }

    #[inline]
    pub(crate) fn advance(&mut self, token_id: usize) {
        let piece = self.table.get(token_id);
        match &mut self.kind {
            ConstraintKind::JsonObject(s) => s.advance(piece),
            ConstraintKind::JsonSchema(s) => s.advance(piece),
            ConstraintKind::ToolName(s) => s.advance(piece),
        }
    }

    #[inline]
    pub(crate) fn force_eog(&self) -> Option<usize> {
        match &self.kind {
            ConstraintKind::JsonObject(s) if s.is_done() => self.table.first_eog(),
            ConstraintKind::JsonSchema(s) if s.is_strict_done() => self.table.first_eog(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_object_accepts_nested_utf8_and_rejects_markdown_fences() {
        let mut st = JsonObjectState::new(false);
        assert!(!st.allows(b"```json", false, false));
        assert!(!st.allows(b"Here is", false, false));
        assert!(st.allows(b"{", false, false));
        st.advance(b"{\"title\": \"");
        assert!(st.allows("日本語テスト\\n\"".as_bytes(), false, false));
        // Control token rejected inside JSON string
        assert!(!st.allows(b"<|eot|>", false, true));
        st.advance("日本語テスト\\n\", \"tags\": [\"a\", 123, true, null, -3.5e+2]}".as_bytes());
        assert!(st.is_done());
        assert!(!st.allows(b"\n", false, false));
        assert!(!st.allows(b"extra", false, false));
        assert!(st.allows(b"", true, true));
    }

    #[test]
    fn json_object_waits_for_think_close_before_constraining() {
        let mut st = JsonObjectState::new(true);
        assert!(st.allows(b"Let me think...", false, false));
        assert!(st.allows(b"</think>", false, true));
        st.advance(b"Let me think...</think>");
        assert!(!st.allows(b"Sure!", false, false));
        assert!(st.allows(b"\n\n{", false, false));
        st.advance(b"\n\n{\"ok\":true}");
        assert!(st.is_done());
    }

    #[test]
    fn json_schema_enforces_required_additional_props_types_and_no_duplicates() {
        let schema = json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "minLength": 1 },
                "temp_c": { "type": "integer" },
                "status": { "enum": ["sunny", "rainy"] },
                "note": { "type": ["string", "null"] }
            },
            "required": ["city", "temp_c"],
            "additionalProperties": false
        });
        let mut st = JsonSchemaState::new(&schema, None);
        assert!(!st.allows(b"[]", false, false));
        assert!(st.allows(b"{", false, false));
        st.advance(b"{");
        // Cannot close early before required keys.
        assert!(!st.allows(b"}", false, false));
        // Unknown key is rejected because additionalProperties is false.
        assert!(!st.allows(b"\"unknown\"", false, false));
        // Emit city first.
        assert!(st.allows(b"\"city\": \"Tokyo\"", false, false));
        st.advance(b"\"city\": \"Tokyo\"");
        // Still missing required temp_c -> cannot close `}`.
        assert!(!st.allows(b"}", false, false));
        assert!(st.allows(b", ", false, false));
        st.advance(b", ");
        // Duplicate key `"city"` is rejected!
        assert!(!st.allows(b"\"city\"", false, false));
        // Float rejected for integer field `temp_c`!
        assert!(st.allows(b"\"temp_c\": 22", false, false));
        assert!(!st.allows(b"\"temp_c\": 22.5", false, false));
        assert!(!st.allows(b"\"temp_c\": \"22\"", false, false));
        st.advance(b"\"temp_c\": 22");
        // Required satisfied -> closing `}` is now allowed, AND optional keys are allowed!
        assert!(st.allows(b"}", false, false));
        assert!(st.allows(b", \"status\": \"sunny\"", false, false));
        assert!(!st.allows(b", \"status\": \"cloudy\"", false, false));
        st.advance(b", \"status\": \"sunny\", \"note\": null");
        // All 4 properties emitted and additionalProperties=false -> `,` rejected, only `}` allowed!
        assert!(!st.allows(b",", false, false));
        assert!(st.allows(b"}", false, false));
        st.advance(b"}");
        assert!(st.is_strict_done());
        assert!(st.allows(b"", true, true));
        assert!(!st.allows(b" ", false, false));
    }

    #[test]
    fn json_schema_supports_defs_ref_nested_arrays_anyof_and_muse_marker() {
        let schema = json!({
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "integer" },
                        "tag": { "anyOf": [{"const": "a"}, {"const": "b"}] }
                    },
                    "required": ["id", "tag"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/Item" },
                    "minItems": 1,
                    "maxItems": 2
                }
            },
            "required": ["items"],
            "additionalProperties": false
        });
        let mut st = JsonSchemaState::new(&schema, Some(b"to=user<|message|>"));
        // Passes Muse ATEM thinking channel until `to=user<|message|>`.
        assert!(st.allows(b" to=self<|message|>planning<|eom|><|start|>assistant to=user<|message|>", false, true));
        st.advance(b" to=self<|message|>planning<|eom|><|start|>assistant to=user<|message|>");
        // Reject prose after marker!
        assert!(!st.allows(b"Sure!", false, false));
        st.advance(b"{\"items\":[");
        // minItems=1 rejects empty array `]`
        assert!(!st.allows(b"]", false, false));
        st.advance(b"{\"id\":1,\"tag\":\"a\"}");
        // 1 item -> both `]` and `,` allowed
        assert!(st.allows(b"]", false, false));
        assert!(st.allows(b",", false, false));
        st.advance(b",{\"id\":2,\"tag\":\"b\"}");
        // maxItems=2 -> `,` rejected, only `]` allowed
        assert!(!st.allows(b",", false, false));
        assert!(st.allows(b"]}", false, false));
        st.advance(b"]}");
        assert!(st.is_strict_done());
    }

    #[test]
    fn json_schema_enum_prefix_ambiguity_and_string_bounds() {
        let schema = json!({
            "type": "object",
            "properties": {
                "n": { "enum": [1, 10] },
                "code": { "type": "string", "minLength": 2, "maxLength": 3 }
            },
            "required": ["n", "code"],
            "additionalProperties": false
        });
        let mut st = JsonSchemaState::new(&schema, None);
        st.advance(b"{\"n\":1");
        // Both `1` (followed by `,`) and `10` (followed by `0`) must be allowed!
        assert!(st.allows(b",", false, false));
        assert!(st.allows(b"0,", false, false));
        assert!(!st.allows(b"2", false, false));
        st.advance(b"0,\"code\":\"");
        assert!(!st.allows(b"\"", false, false)); // len 0 < 2
        assert!(!st.allows(b"a\"", false, false)); // len 1 < 2
        assert!(st.allows(b"ab\"", false, false)); // len 2 ok
        assert!(st.allows(b"abc\"", false, false)); // len 3 ok
        assert!(!st.allows(b"abcd\"", false, false)); // len 4 > 3
        st.advance(b"ab\"}");
        assert!(st.is_strict_done());
    }

    #[test]
    fn tool_name_constraint_locks_declared_names_then_releases() {
        let mut st = ToolNameState::new(&["get_weather".into(), "get_time".into()]);
        assert!(!st.is_released());
        assert!(st.allows(b"get_", false));
        assert!(!st.allows(b"delete_all", false));
        st.advance(b"get_");
        assert!(st.allows(b"weather>\n", false));
        assert!(st.allows(b"time>\n", false));
        assert!(!st.allows(b"foo", false));
        st.advance(b"weather>\n");
        assert!(st.is_released());
        // Released after `>\n`: arbitrary parameter tokens are allowed.
        assert!(st.allows(b"<parameter=city>\nTokyo\n</parameter>", false));
    }

    #[test]
    fn tool_name_constraint_with_muse_message_suffix() {
        let mut st = ToolNameState::with_suffix(
            &["read_file".into(), "run_cmd".into()],
            "<|message|>",
        );
        assert!(st.allows(b"read_", false));
        assert!(!st.allows(b"user<|message|>", false));
        st.advance(b"read_file<|message|>");
        assert!(st.is_released());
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
        assert!(st.is_released());
        assert!(st.allows(b",\"args\":{}}", false));
    }
}
