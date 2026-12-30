//! Lays out a conversation the way the model saw them in training (ChatML).

use crate::tokenizer::Tokenizer;
use anyhow::Result;
use serde::{Deserialize, Serialize};

const DEFAULT_SYSTEM: &str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

pub fn prompt(tok: &Tokenizer, messages: &[Message]) -> Result<Vec<u32>> {
    let (start, end) = (tok.special("<|im_start|>")?, tok.special("<|im_end|>")?);
    let mut ids = Vec::new();
    let mut add = |role: &str, content: &str| {
        ids.push(start);
        ids.extend(tok.encode(&format!("{role}\n{content}")));
        ids.push(end);
        ids.extend(tok.encode("\n"));
    };
    if messages.first().is_none_or(|m| m.role != "system") {
        add("system", DEFAULT_SYSTEM);
    }
    for m in messages {
        add(&m.role, &m.content);
    }
    ids.push(start);
    ids.extend(tok.encode("assistant\n"));
    Ok(ids)
}
