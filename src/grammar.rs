//! Makes invalid JSON impossible.
//!
//! Before each token is picked, every token that would break the JSON (or the
//! caller's schema) is forbidden. The model still chooses the content; it just
//! can't choose something malformed.
//!
//! The checker is a stack machine that reads one byte at a time: the top of
//! the stack says what may come next.

use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value as Json;
use std::{collections::HashMap, sync::Arc};

/// Blank characters allowed in one spot, so a model can't print them forever.
const MAX_BLANKS: u8 = 16;
const MAX_DIGITS: u8 = 15;
const MAX_DEPTH: usize = 100;

#[derive(Debug)]
enum Node {
    Any,
    AnyObject,
    /// Every field is written, in this order. Keys are stored as JSON text.
    Object(Vec<(Vec<u8>, usize)>),
    Array {
        item: usize,
        min: usize,
        max: usize,
    },
    String,
    Number {
        integer: bool,
    },
    /// One of these exact JSON texts.
    OneOf(Vec<Vec<u8>>),
}

#[derive(Debug)]
pub struct Grammar {
    nodes: Vec<Node>,
    root: usize,
}

const ANY: usize = 0;
const WORDS: usize = 1;

impl Grammar {
    fn base() -> Self {
        let words = [&b"true"[..], b"false", b"null"].map(|w| w.to_vec()).to_vec();
        Self { nodes: vec![Node::Any, Node::OneOf(words), Node::AnyObject], root: 2 }
    }

    /// Any JSON object.
    pub fn any_object() -> Self {
        Self::base()
    }

    /// JSON matching a schema. Rules we can't enforce are refused, because
    /// quietly ignoring them would break the promise.
    pub fn from_schema(schema: &Json) -> Result<Self> {
        let mut g = Self::base();
        g.root = g.compile(schema, 0)?;
        Ok(g)
    }

    fn add(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn compile(&mut self, schema: &Json, depth: usize) -> Result<usize> {
        ensure!(depth < 32, "schema is nested too deeply");
        let map = match schema {
            Json::Bool(true) => return Ok(ANY),
            Json::Object(m) => m,
            _ => bail!("a schema must be an object"),
        };
        let kind = map.get("type").and_then(Json::as_str);
        for key in map.keys() {
            let known = match key.as_str() {
                "type" | "title" | "description" | "default" | "examples" | "$schema" | "enum" | "const" => true,
                "properties" | "required" => kind == Some("object"),
                "additionalProperties" => kind == Some("object") && map[key] == Json::Bool(false),
                "items" | "minItems" | "maxItems" => kind == Some("array"),
                _ => false,
            };
            ensure!(known, "schema rule {key:?} is not supported here");
        }
        let one_of = map.get("enum").and_then(Json::as_array).cloned().or_else(|| map.get("const").map(|c| vec![c.clone()]));
        if let Some(values) = one_of {
            ensure!((1..=64).contains(&values.len()), "enum needs 1 to 64 values");
            ensure!(values.iter().all(|v| !v.is_object() && !v.is_array()), "enum values must be simple");
            return Ok(self.add(Node::OneOf(values.iter().map(|v| v.to_string().into_bytes()).collect())));
        }
        ensure!(!map.contains_key("enum"), "enum must be a list");
        let node = match kind {
            None if map.contains_key("type") => bail!("a list of types is not supported"),
            None => return Ok(ANY),
            Some("string") => Node::String,
            Some("number") => Node::Number { integer: false },
            Some("integer") => Node::Number { integer: true },
            Some("boolean") => Node::OneOf(vec![b"true".to_vec(), b"false".to_vec()]),
            Some("null") => Node::OneOf(vec![b"null".to_vec()]),
            Some("array") => {
                let item = map.get("items").map_or(Ok(ANY), |s| self.compile(s, depth + 1))?;
                let limit = |k: &str, default| {
                    map.get(k)
                        .map_or(Ok(default), |v| v.as_u64().map(|n| n as usize).with_context(|| format!("{k} must be a whole number")))
                };
                let (min, max) = (limit("minItems", 0)?, limit("maxItems", usize::MAX)?);
                ensure!(min <= max, "minItems is larger than maxItems");
                Node::Array { item, min, max }
            }
            Some("object") => match map.get("properties") {
                None => {
                    ensure!(!map.contains_key("required"), "required needs properties");
                    Node::AnyObject
                }
                Some(p) => {
                    let p = p.as_object().context("properties must be an object")?;
                    for r in map.get("required").and_then(Json::as_array).into_iter().flatten() {
                        ensure!(r.as_str().is_some_and(|r| p.contains_key(r)), "required field {r} is not in properties");
                    }
                    let fields = p.iter().map(|(k, s)| Ok((Json::from(k.as_str()).to_string().into_bytes(), self.compile(s, depth + 1)?)));
                    Node::Object(fields.collect::<Result<_>>()?)
                }
            },
            Some(other) => bail!("unknown type {other:?}"),
        };
        Ok(self.add(node))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Text {
    Plain,
    Escape,
    /// Hex digits left; whether the last one was "d" (would start a surrogate).
    Hex(u8, bool),
    /// Bytes left in this character, and the range the next one must be in.
    Utf8(u8, u8, u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Num {
    Sign,
    Zero,
    Whole(u8),
    Dot,
    Fraction(u8),
    E,
    ESign,
    Exponent(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Part {
    /// Just opened: an item or the closing bracket.
    Open,
    AfterItem,
    AfterComma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Frame {
    Value(usize),
    Colon,
    /// Spelling out field `.1` of object node `.0`; `.2` bytes are done.
    Key(usize, usize, usize),
    Text(Text),
    Num(Num, bool),
    /// Node, bytes done, and which options still match.
    OneOf(usize, usize, u64),
    AnyObject(Part),
    Object(usize, usize, Part),
    Array(usize, usize, Part),
}

/// How far through the JSON we are.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct State {
    stack: Vec<Frame>,
    blanks: u8,
}

fn number_step(n: Num, integer: bool, after_minus: bool, b: u8) -> Option<Num> {
    Some(match (n, b) {
        // "-0" is legal JSON, but many parsers won't read it as an integer.
        (Num::Sign, b'0') if !(integer && after_minus) => Num::Zero,
        (Num::Sign, b'1'..=b'9') => Num::Whole(1),
        (Num::Whole(d), b'0'..=b'9') if d < MAX_DIGITS => Num::Whole(d + 1),
        (Num::Zero | Num::Whole(_), b'.') if !integer => Num::Dot,
        (Num::Dot, b'0'..=b'9') => Num::Fraction(1),
        (Num::Fraction(d), b'0'..=b'9') if d < MAX_DIGITS => Num::Fraction(d + 1),
        (Num::Zero | Num::Whole(_) | Num::Fraction(_), b'e' | b'E') if !integer => Num::E,
        (Num::E, b'+' | b'-') => Num::ESign,
        (Num::E | Num::ESign, b'0'..=b'9') => Num::Exponent(1),
        (Num::Exponent(1), b'0'..=b'9') => Num::Exponent(2),
        _ => return None,
    })
}

fn number_may_end(n: Num) -> bool {
    matches!(n, Num::Zero | Num::Whole(_) | Num::Fraction(_) | Num::Exponent(_))
}

/// `None`: not allowed. `Some(None)`: the string just closed.
fn text_step(t: Text, b: u8) -> Option<Option<Text>> {
    Some(Some(match (t, b) {
        (Text::Plain, b'"') => return Some(None),
        (Text::Plain, b'\\') => Text::Escape,
        (Text::Plain, 0x20..=0x7F) => Text::Plain,
        (Text::Plain, 0xC2..=0xDF) => Text::Utf8(1, 0x80, 0xBF),
        (Text::Plain, 0xE0) => Text::Utf8(2, 0xA0, 0xBF),
        (Text::Plain, 0xED) => Text::Utf8(2, 0x80, 0x9F),
        (Text::Plain, 0xE1..=0xEF) => Text::Utf8(2, 0x80, 0xBF),
        (Text::Plain, 0xF0) => Text::Utf8(3, 0x90, 0xBF),
        (Text::Plain, 0xF1..=0xF3) => Text::Utf8(3, 0x80, 0xBF),
        (Text::Plain, 0xF4) => Text::Utf8(3, 0x80, 0x8F),
        (Text::Escape, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => Text::Plain,
        (Text::Escape, b'u') => Text::Hex(4, false),
        (Text::Hex(3, true), b'8'..=b'9' | b'a'..=b'f' | b'A'..=b'F') => return None,
        (Text::Hex(1, _), b) if b.is_ascii_hexdigit() => Text::Plain,
        (Text::Hex(n, _), b) if b.is_ascii_hexdigit() => Text::Hex(n - 1, n == 4 && b.eq_ignore_ascii_case(&b'd')),
        (Text::Utf8(n, lo, hi), b) if (lo..=hi).contains(&b) => {
            if n == 1 {
                Text::Plain
            } else {
                Text::Utf8(n - 1, 0x80, 0xBF)
            }
        }
        _ => return None,
    }))
}

impl Grammar {
    pub fn start(&self) -> State {
        State { stack: vec![Frame::Value(self.root)], blanks: 0 }
    }

    /// Reads one byte. Returns false if it isn't allowed here.
    pub fn step(&self, s: &mut State, b: u8) -> bool {
        loop {
            let Some(&top) = s.stack.last() else { return false };
            let last = s.stack.len() - 1;
            let spaced = matches!(top, Frame::Value(_) | Frame::Colon | Frame::AnyObject(_) | Frame::Object(..) | Frame::Array(..));
            if spaced && matches!(b, b' ' | b'\n' | b'\t' | b'\r') {
                s.blanks += 1;
                return s.blanks <= MAX_BLANKS;
            }
            match top {
                Frame::Value(node) => {
                    s.stack.pop();
                    s.blanks = 0;
                    if s.stack.len() > MAX_DEPTH {
                        return false;
                    }
                    return self.open(s, node, b);
                }
                Frame::Colon => {
                    s.stack.pop();
                    s.blanks = 0;
                    return b == b':';
                }
                Frame::Key(node, field, done) => {
                    let Node::Object(fields) = &self.nodes[node] else { unreachable!() };
                    let key = &fields[field].0;
                    if key[done] != b {
                        return false;
                    }
                    if done + 1 == key.len() {
                        s.stack.pop();
                    } else {
                        s.stack[last] = Frame::Key(node, field, done + 1);
                    }
                    return true;
                }
                Frame::Text(t) => {
                    match text_step(t, b) {
                        None => return false,
                        Some(None) => drop(s.stack.pop()),
                        Some(Some(t)) => s.stack[last] = Frame::Text(t),
                    }
                    return true;
                }
                Frame::Num(n, integer) => {
                    if let Some(next) = number_step(n, integer, true, b) {
                        s.stack[last] = Frame::Num(next, integer);
                        return true;
                    }
                    if !number_may_end(n) {
                        return false;
                    }
                    s.stack.pop(); // The number is over; this byte belongs to what follows.
                }
                Frame::OneOf(node, done, alive) => {
                    let Node::OneOf(options) = &self.nodes[node] else { unreachable!() };
                    let next = (0..options.len())
                        .filter(|&i| alive >> i & 1 == 1 && options[i].get(done) == Some(&b))
                        .fold(0u64, |m, i| m | 1 << i);
                    if next != 0 {
                        let finished = (0..options.len()).filter(|&i| next >> i & 1 == 1).all(|i| options[i].len() == done + 1);
                        if finished {
                            s.stack.pop();
                        } else {
                            s.stack[last] = Frame::OneOf(node, done + 1, next);
                        }
                        return true;
                    }
                    if !self.may_end(top) {
                        return false;
                    }
                    s.stack.pop();
                }
                Frame::AnyObject(part) => {
                    s.blanks = 0;
                    match (part, b) {
                        (Part::Open | Part::AfterItem, b'}') => drop(s.stack.pop()),
                        (Part::AfterItem, b',') => s.stack[last] = Frame::AnyObject(Part::AfterComma),
                        (Part::Open | Part::AfterComma, b'"') => {
                            s.stack[last] = Frame::AnyObject(Part::AfterItem);
                            s.stack.extend([Frame::Value(ANY), Frame::Colon, Frame::Text(Text::Plain)]);
                        }
                        _ => return false,
                    }
                    return true;
                }
                Frame::Object(node, field, part) => {
                    let Node::Object(fields) = &self.nodes[node] else { unreachable!() };
                    s.blanks = 0;
                    match (part, b) {
                        (Part::Open | Part::AfterItem, b'}') if field == fields.len() => drop(s.stack.pop()),
                        (Part::AfterItem, b',') if field < fields.len() => s.stack[last] = Frame::Object(node, field, Part::AfterComma),
                        (Part::Open | Part::AfterComma, b'"') if field < fields.len() => {
                            s.stack[last] = Frame::Object(node, field + 1, Part::AfterItem);
                            s.stack.extend([Frame::Value(fields[field].1), Frame::Colon, Frame::Key(node, field, 1)]);
                        }
                        _ => return false,
                    }
                    return true;
                }
                Frame::Array(node, count, part) => {
                    let (item, min, max) = match self.nodes[node] {
                        Node::Array { item, min, max } => (item, min, max),
                        _ => (ANY, 0, usize::MAX),
                    };
                    match (part, b) {
                        (Part::Open | Part::AfterItem, b']') if count >= min => {
                            s.blanks = 0;
                            s.stack.pop();
                            return true;
                        }
                        (Part::AfterItem, b',') if count < max => {
                            s.blanks = 0;
                            s.stack[last] = Frame::Array(node, count, Part::AfterComma);
                            return true;
                        }
                        (Part::Open | Part::AfterComma, _) if count < max => {
                            // Counting past `min` only matters if there is a `max`.
                            let count = if max == usize::MAX { (count + 1).min(min) } else { count + 1 };
                            s.stack[last] = Frame::Array(node, count, Part::AfterItem);
                            s.stack.push(Frame::Value(item));
                        }
                        _ => return false,
                    }
                }
            }
        }
    }

    /// The first byte of a value.
    fn open(&self, s: &mut State, node: usize, b: u8) -> bool {
        let frame = match (&self.nodes[node], b) {
            (Node::Any | Node::String, b'"') => Frame::Text(Text::Plain),
            (Node::Any | Node::AnyObject, b'{') => Frame::AnyObject(Part::Open),
            (Node::Object(_), b'{') => Frame::Object(node, 0, Part::Open),
            (Node::Any | Node::Array { .. }, b'[') => Frame::Array(node, 0, Part::Open),
            (Node::Any | Node::Number { .. }, b'-' | b'0'..=b'9') => {
                let integer = matches!(self.nodes[node], Node::Number { integer: true });
                let first = if b == b'-' { Some(Num::Sign) } else { number_step(Num::Sign, integer, false, b) };
                Frame::Num(first.expect("a digit starts a number"), integer)
            }
            (Node::Any, _) | (Node::OneOf(_), _) => {
                let node = if node == ANY { WORDS } else { node };
                let Node::OneOf(options) = &self.nodes[node] else { unreachable!() };
                s.stack.push(Frame::OneOf(node, 0, u64::MAX >> (64 - options.len().min(64))));
                return self.step(s, b);
            }
            _ => return false,
        };
        s.stack.push(frame);
        true
    }

    fn may_end(&self, f: Frame) -> bool {
        match f {
            Frame::Num(n, _) => number_may_end(n),
            Frame::OneOf(node, done, alive) => {
                let Node::OneOf(options) = &self.nodes[node] else { unreachable!() };
                (0..options.len()).any(|i| alive >> i & 1 == 1 && options[i].len() == done)
            }
            _ => false,
        }
    }

    /// Whether the text so far is one complete JSON value.
    pub fn complete(&self, s: &State) -> bool {
        match s.stack[..] {
            [] => true,
            [only] => self.may_end(only),
            _ => false,
        }
    }

    /// Whether nothing more may be added.
    pub fn finished(&self, s: &State) -> bool {
        s.stack.is_empty()
    }
}

/// Every token's bytes in sorted order, so tokens that start the same way are
/// checked together. Built once per model.
pub struct TokenTable {
    /// (token, bytes shared with the previous entry, safe inside any string)
    sorted: Vec<(u32, usize, bool)>,
    size: usize,
}

impl TokenTable {
    pub fn new(tok: &Tokenizer) -> Self {
        let mut ids: Vec<u32> = (0..tok.vocab_size() as u32).filter(|&i| !tok.token_bytes(i).is_empty()).collect();
        ids.sort_by_key(|&i| tok.token_bytes(i));
        let mut previous: &[u8] = &[];
        let sorted = ids
            .into_iter()
            .map(|i| {
                let bytes = tok.token_bytes(i);
                let shared = bytes.iter().zip(previous).take_while(|(a, b)| a == b).count();
                previous = bytes;
                let safe = std::str::from_utf8(bytes).is_ok() && bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\');
                (i, shared, safe)
            })
            .collect();
        Self { sorted, size: tok.vocab_size() }
    }

    /// Which tokens may come next, one bool per token.
    fn allowed(&self, g: &Grammar, s: &State, tok: &Tokenizer) -> Vec<bool> {
        let mut ok = vec![false; self.size];
        let in_string = s.stack.last() == Some(&Frame::Text(Text::Plain));
        // states[n] is the state after n bytes of the current token.
        let mut states = vec![s.clone()];
        for &(id, shared, safe) in &self.sorted {
            states.truncate(shared + 1);
            if in_string && safe {
                ok[id as usize] = true;
                // Not walked, so later tokens must re-check these bytes.
                continue;
            }
            let bytes = tok.token_bytes(id);
            let dead = states.len() - 1;
            if dead < shared && !in_string {
                continue; // The shared beginning was already refused.
            }
            ok[id as usize] = bytes[dead..].iter().all(|&b| {
                let mut next = states[states.len() - 1].clone();
                let good = g.step(&mut next, b);
                if good {
                    states.push(next);
                }
                good
            });
        }
        ok
    }
}

/// Follows one answer and blocks tokens that would break its JSON.
pub struct Guide {
    grammar: Arc<Grammar>,
    state: State,
    /// The same spot (such as "inside a string") comes up again and again.
    seen: HashMap<State, Vec<bool>>,
}

impl Guide {
    pub fn new(grammar: Arc<Grammar>) -> Self {
        Self { state: grammar.start(), grammar, seen: HashMap::new() }
    }

    pub fn mask(&mut self, logits: &mut [f32], table: &TokenTable, tok: &Tokenizer, end: u32) {
        let (g, s) = (&*self.grammar, &self.state);
        let end_score = logits[end as usize];
        if self.seen.len() >= 64 {
            self.seen.clear(); // Keeps memory bounded on very long answers.
        }
        let ok = self.seen.entry(s.clone()).or_insert_with(|| table.allowed(g, s, tok));
        for (i, l) in logits.iter_mut().enumerate() {
            if !ok.get(i).copied().unwrap_or(false) {
                *l = f32::NEG_INFINITY;
            }
        }
        if g.complete(s) {
            logits[end as usize] = end_score;
        }
    }

    pub fn accept(&mut self, bytes: &[u8]) {
        for &b in bytes {
            assert!(self.grammar.step(&mut self.state, b), "a forbidden token was chosen");
        }
    }

    pub fn complete(&self) -> bool {
        self.grammar.complete(&self.state)
    }

    pub fn finished(&self) -> bool {
        self.grammar.finished(&self.state)
    }
}
