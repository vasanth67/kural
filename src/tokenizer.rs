//! Byte-level BPE: turns text into token numbers and back.
//!
//! Text is cut into words, each word becomes bytes, and the most common
//! neighbouring pairs are merged again and again until no merge applies.

use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde_json::Value;
use std::{collections::HashMap, path::Path};

pub struct Tokenizer {
    /// Which token each single byte starts as (a few bytes have none).
    byte_ids: [Option<u32>; 256],
    /// (left, right) -> (priority, merged token). A lower priority merges first.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// The bytes each token stands for. Special tokens are empty.
    bytes: Vec<Vec<u8>>,
    special: HashMap<String, u32>,
    words: Regex,
}

/// The files store every byte as a printable character; this is that table.
fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256;
    for b in 0..=255u8 {
        table[b as usize] = match b {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
            _ => {
                next += 1;
                char::from_u32(next - 1).expect("valid char")
            }
        };
    }
    table
}

impl Tokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let json: Value = serde_json::from_str(&text)?;
        let model = &json["model"];
        ensure!(model["type"] == "BPE", "only BPE tokenizers are supported");

        let chars = byte_chars();
        let char_to_byte: HashMap<char, u8> = chars.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();

        let vocab: HashMap<String, u32> = serde_json::from_value(model["vocab"].clone())?;
        let size = vocab.values().max().map_or(0, |&m| m as usize + 1);
        let mut special = HashMap::new();
        for t in json["added_tokens"].as_array().context("added_tokens missing")? {
            let content = t["content"].as_str().context("bad added token")?;
            special.insert(content.to_string(), t["id"].as_u64().context("bad added token")? as u32);
        }
        let mut bytes = vec![Vec::new(); size];
        for (token, &id) in &vocab {
            if !special.contains_key(token) {
                bytes[id as usize] = token
                    .chars()
                    .map(|c| char_to_byte.get(&c).copied())
                    .collect::<Option<_>>()
                    .with_context(|| format!("unexpected character in token {token:?}"))?;
            }
        }

        let mut merges = HashMap::new();
        for (rank, m) in model["merges"].as_array().context("merges missing")?.iter().enumerate() {
            let (a, b) = m.as_str().and_then(|s| s.split_once(' ')).context("bad merge")?;
            let id = |s: &str| vocab.get(s).copied().with_context(|| format!("merge uses unknown token {s:?}"));
            merges.entry((id(a)?, id(b)?)).or_insert((rank as u32, id(&format!("{a}{b}"))?));
        }
        let byte_ids = std::array::from_fn(|b| vocab.get(chars[b].to_string().as_str()).copied());

        Ok(Self {
            byte_ids,
            merges,
            bytes,
            special,
            // GPT-2's word pattern, without the whitespace rules (see `split`).
            // Digits are always single, as this model's tokenizer asks.
            words: Regex::new(r"^(?:'(?:s|t|re|ve|m|ll|d)| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+)")?,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    pub fn special(&self, name: &str) -> Result<u32> {
        self.special.get(name).copied().with_context(|| format!("model has no {name} token"))
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    /// Cuts text into words. A run of spaces gives its last space to the next
    /// word ("a  b" -> "a", " ", " b"), which plain regex can't express.
    fn split<'t>(&self, mut rest: &'t str) -> Vec<&'t str> {
        let mut out = Vec::new();
        while !rest.is_empty() {
            let len = if let Some(m) = self.words.find(rest) {
                m.end()
            } else {
                let run = rest.find(|c: char| !c.is_whitespace()).unwrap_or(rest.len());
                let last = rest[..run].chars().next_back().map_or(0, char::len_utf8);
                // Digits are cut out before this rule runs, so before a digit
                // the whole run stays together.
                let before_digit = rest[run..].starts_with(char::is_numeric);
                if run == rest.len() || run == last || before_digit { run } else { run - last }
            };
            let (word, tail) = rest.split_at(len);
            out.push(word);
            rest = tail;
        }
        out
    }

    /// Encodes plain text. Text such as "<|im_end|>" is treated as ordinary
    /// characters, so a user can't forge the markers that separate speakers.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for word in self.split(text) {
            let mut ids: Vec<u32> = word.bytes().filter_map(|b| self.byte_ids[b as usize]).collect();
            while let Some((rank, merged)) = ids.windows(2).filter_map(|p| self.merges.get(&(p[0], p[1]))).min().copied() {
                let mut i = 0;
                let mut next = Vec::with_capacity(ids.len());
                while i < ids.len() {
                    if i + 1 < ids.len() && self.merges.get(&(ids[i], ids[i + 1])) == Some(&(rank, merged)) {
                        next.push(merged);
                        i += 2;
                    } else {
                        next.push(ids[i]);
                        i += 1;
                    }
                }
                ids = next;
            }
            out.extend(ids);
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Turns a stream of tokens into text without cutting a character in half:
/// one Tamil letter or emoji can be spread over several tokens.
#[derive(Default)]
pub struct TextStream {
    pending: Vec<u8>,
}

impl TextStream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..good]).expect("checked"));
                    let Some(bad) = e.error_len() else {
                        self.pending.drain(..good);
                        return out; // Unfinished character: wait for more bytes.
                    };
                    out.push('\u{FFFD}');
                    self.pending.drain(..good + bad);
                }
            }
        }
    }

    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}
