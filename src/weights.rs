//! Reads `config.json` and the `.safetensors` weight file.
//!
//! A safetensors file is: 8 bytes giving the header length, a JSON header
//! saying where each tensor lives, then the raw numbers.

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use serde::Deserialize;
use std::{collections::HashMap, fs::File, path::Path};

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub model_type: String,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let c: Config = serde_json::from_str(&text)?;
        // Refuse what we don't implement instead of printing nonsense.
        ensure!(c.model_type == "llama", "unsupported model type {:?}", c.model_type);
        ensure!(c.tie_word_embeddings, "separate output weights are not supported");
        ensure!(c.rope_scaling.is_none(), "rope scaling is not supported");
        ensure!(
            c.num_attention_heads > 0
                && c.num_key_value_heads > 0
                && c.hidden_size.is_multiple_of(c.num_attention_heads)
                && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
                && c.head_dim().is_multiple_of(4),
            "inconsistent attention sizes"
        );
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

#[derive(Deserialize)]
struct Info {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (usize, usize),
}

pub struct Checkpoint {
    map: Mmap,
    data_start: usize,
    tensors: HashMap<String, Info>,
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the mapping is read-only; the file must not be changed while loading.
        let map = unsafe { Mmap::map(&file)? };
        ensure!(map.len() >= 8, "file too short");
        let header_len = u64::from_le_bytes(map[..8].try_into()?) as usize;
        let data_start = header_len.checked_add(8).filter(|&n| n <= map.len()).context("header runs past the end of the file")?;
        let mut header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&map[8..data_start])?;
        header.remove("__metadata__");
        let mut tensors = HashMap::new();
        for (name, value) in header {
            let info: Info = serde_json::from_value(value)?;
            let (a, b) = info.data_offsets;
            ensure!(a <= b && b <= map.len() - data_start, "tensor {name} runs past the end of the file");
            tensors.insert(name, info);
        }
        Ok(Self { map, data_start, tensors })
    }

    /// Copies a tensor out as f32, checking that it has the expected shape.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let info = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        ensure!(info.shape == shape, "tensor {name} has shape {:?}, expected {shape:?}", info.shape);
        let (a, b) = info.data_offsets;
        let bytes = &self.map[self.data_start + a..self.data_start + b];
        let values: Vec<f32> = match info.dtype.as_str() {
            "F32" => bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            // bf16 is simply the top half of an f32.
            "BF16" => bytes.as_chunks::<2>().0.iter().map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
            other => bail!("tensor {name} has unsupported type {other}"),
        };
        ensure!(values.len() == shape.iter().product::<usize>(), "tensor {name} has the wrong length");
        Ok(values)
    }

    /// Appends one row of a 2-D tensor to `out`, straight from the file.
    pub fn row(&self, name: &str, row: usize, cols: usize, out: &mut Vec<f32>) {
        let info = &self.tensors[name];
        let size = if info.dtype == "F32" { 4 } else { 2 };
        let start = self.data_start + info.data_offsets.0 + row * cols * size;
        let bytes = &self.map[start..start + cols * size];
        if size == 4 {
            out.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        } else {
            out.extend(bytes.as_chunks::<2>().0.iter().map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)));
        }
    }
}
