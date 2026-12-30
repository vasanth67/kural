//! The model written in the plainest way possible: no cache, no threads, no
//! tricks. It is slow on purpose. Every faster version is tested against it.

use crate::weights::{Checkpoint, Config};
use anyhow::Result;
use std::path::Path;

struct Layer {
    norm1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    norm2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

pub struct Reference {
    cfg: Config,
    embed: Vec<f32>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
}

fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// Scales a vector to a standard size, then by learned weights.
fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

/// Marks a vector with its position by rotating pairs of numbers.
fn rotate(x: &mut [f32], pos: usize, theta: f32) {
    let half = x.len() / 2;
    for i in 0..half {
        let angle = pos as f32 / theta.powf(i as f32 / half as f32);
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
}

impl Reference {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Config::load(dir)?;
        let ck = Checkpoint::open(&dir.join("model.safetensors"))?;
        let (d, f, kv) = (cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim());
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let t = |name: &str, shape: &[usize]| ck.tensor(&format!("model.layers.{i}.{name}.weight"), shape);
                Ok(Layer {
                    norm1: t("input_layernorm", &[d])?,
                    q: t("self_attn.q_proj", &[d, d])?,
                    k: t("self_attn.k_proj", &[kv, d])?,
                    v: t("self_attn.v_proj", &[kv, d])?,
                    o: t("self_attn.o_proj", &[d, d])?,
                    norm2: t("post_attention_layernorm", &[d])?,
                    gate: t("mlp.gate_proj", &[f, d])?,
                    up: t("mlp.up_proj", &[f, d])?,
                    down: t("mlp.down_proj", &[d, f])?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            embed: ck.tensor("model.embed_tokens.weight", &[cfg.vocab_size, d])?,
            norm: ck.tensor("model.norm.weight", &[d])?,
            layers,
            cfg,
        })
    }

    /// Scores every possible next token, after every position in `tokens`.
    pub fn logits(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (d, hd) = (c.hidden_size, c.head_dim());
        let share = c.num_attention_heads / c.num_key_value_heads;
        let mut xs: Vec<Vec<f32>> = tokens.iter().map(|&t| self.embed[t as usize * d..][..d].to_vec()).collect();
        for l in &self.layers {
            // Attention: each position looks back at earlier ones.
            let (mut qs, mut ks, mut vs) = (vec![], vec![], vec![]);
            for (pos, x) in xs.iter().enumerate() {
                let n = rms_norm(x, &l.norm1, c.rms_norm_eps);
                let (mut q, mut k) = (matvec(&l.q, &n), matvec(&l.k, &n));
                q.chunks_exact_mut(hd).for_each(|h| rotate(h, pos, c.rope_theta));
                k.chunks_exact_mut(hd).for_each(|h| rotate(h, pos, c.rope_theta));
                qs.push(q);
                ks.push(k);
                vs.push(matvec(&l.v, &n));
            }
            for (pos, x) in xs.iter_mut().enumerate() {
                let mut mixed = vec![0.0; d];
                for h in 0..c.num_attention_heads {
                    let kv = h / share * hd;
                    let q = &qs[pos][h * hd..][..hd];
                    let scores: Vec<f32> =
                        ks[..=pos].iter().map(|k| q.iter().zip(&k[kv..]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
                    let max = scores.iter().copied().fold(f32::MIN, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                    let total: f32 = exps.iter().sum();
                    for (e, v) in exps.iter().zip(&vs) {
                        for i in 0..hd {
                            mixed[h * hd + i] += e / total * v[kv + i];
                        }
                    }
                }
                x.iter_mut().zip(matvec(&l.o, &mixed)).for_each(|(x, y)| *x += y);
                // Feed-forward: each position is processed on its own.
                let n = rms_norm(x, &l.norm2, c.rms_norm_eps);
                let hidden: Vec<f32> = matvec(&l.gate, &n).iter().zip(matvec(&l.up, &n)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                x.iter_mut().zip(matvec(&l.down, &hidden)).for_each(|(x, y)| *x += y);
            }
        }
        xs.iter().map(|x| matvec(&self.embed, &rms_norm(x, &self.norm, c.rms_norm_eps))).collect()
    }
}
