//! Builds a tiny random model on disk, so the tests need no download.
#![allow(dead_code)]

use kural::{engine::*, model::*, sample::Sampling, tokenizer::Tokenizer};
use serde_json::{Map, Value, json};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};

pub struct Dir(pub PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self, below: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % below as u64) as usize
    }
}

/// `hidden` 64 uses the fast 8-bit code; other sizes use the plain code.
pub fn tiny_model(hidden: usize) -> Dir {
    static N: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!("kural-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();

    // Tokens: 3 special, one per byte, and a few merged pairs.
    let mut vocab = Map::new();
    let special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"];
    let mut add = |t: &str| {
        let n = vocab.len();
        vocab.entry(t).or_insert(json!(n));
    };
    special.iter().for_each(|t| add(t));
    let mut extra = 256;
    for b in 0..=255u8 {
        let c = if matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
            b as char
        } else {
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        };
        add(&c.to_string());
    }
    let merges = ["h e", "l l", "he ll", "hell o", "Ġ w", "\" :", "Ġ \"", "\" ,", "Ġ {", "} }", "1 2", "t r", "u e", "tr ue"];
    merges.iter().for_each(|m| add(&m.replace(' ', "")));
    let size = vocab.len();
    let added: Vec<Value> = special.iter().enumerate().map(|(id, t)| json!({ "id": id, "content": t })).collect();
    let tok = json!({ "added_tokens": added, "model": { "type": "BPE", "vocab": vocab, "merges": merges } });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();

    let (heads, kv_heads, layers, ff) = (4, 2, 2, hidden * 2);
    let config = json!({
        "model_type": "llama", "hidden_size": hidden, "intermediate_size": ff, "num_attention_heads": heads,
        "num_key_value_heads": kv_heads, "num_hidden_layers": layers, "max_position_embeddings": 256, "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0, "vocab_size": size, "eos_token_id": 2, "tie_word_embeddings": true,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let kv = hidden / heads * kv_heads;
    let mut shapes = vec![("model.embed_tokens".to_string(), vec![size, hidden]), ("model.norm".into(), vec![hidden])];
    for i in 0..layers {
        for (name, shape) in [
            ("input_layernorm", vec![hidden]),
            ("self_attn.q_proj", vec![hidden, hidden]),
            ("self_attn.k_proj", vec![kv, hidden]),
            ("self_attn.v_proj", vec![kv, hidden]),
            ("self_attn.o_proj", vec![hidden, hidden]),
            ("post_attention_layernorm", vec![hidden]),
            ("mlp.gate_proj", vec![ff, hidden]),
            ("mlp.up_proj", vec![ff, hidden]),
            ("mlp.down_proj", vec![hidden, ff]),
        ] {
            shapes.push((format!("model.layers.{i}.{name}"), shape));
        }
    }
    let (mut header, mut data, mut random) = (Map::new(), Vec::new(), Random(42));
    for (name, shape) in shapes {
        let start = data.len();
        for _ in 0..shape.iter().product() {
            let v = if shape.len() == 1 { 1.0 } else { (random.next(20_001) as f32 / 10_000.0 - 1.0) * 0.3 };
            data.extend(v.to_le_bytes());
        }
        header.insert(format!("{name}.weight"), json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }));
    }
    let header = Value::Object(header).to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.bytes());
    file.extend(data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    Dir(dir)
}

pub fn engine(dir: &Path, options: Options) -> Engine {
    let model = Model::load(dir, Precision::Int8, 2).unwrap();
    Engine::start(model, Arc::new(Tokenizer::load(dir).unwrap()), 2, options)
}

pub fn request(engine: &Engine, prompt: &str, max_tokens: usize) -> Request {
    Request {
        prompt: engine.tokenizer.encode(prompt),
        max_tokens,
        sampling: Sampling { temperature: 0.0, top_p: 1.0, seed: 1 },
        stop: vec![],
        grammar: None,
    }
}
