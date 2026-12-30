//! The fast model. Same maths as `reference.rs`, but it remembers earlier
//! work (the KV cache), uses many cores, and handles many texts in one pass.

use crate::{
    math::{self, Input, Matrix},
    pool::Pool,
    weights::{Checkpoint, Config},
};
use anyhow::Result;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Int8,
}

struct Layer {
    norm1: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    norm2: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// What one text has computed so far. Attention needs a "key" and a "value"
/// from every earlier token; keeping them means each token is processed once.
#[derive(Clone)]
pub struct Cache {
    /// One list per (layer, head).
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    head_dim: usize,
    len: usize,
}

impl Cache {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// A copy holding only the first `n` tokens, with room for `room` in all.
    pub fn prefix(&self, n: usize, room: usize) -> Self {
        assert!(n <= self.len);
        let cut = |lists: &[Vec<f32>]| {
            let copy = |l: &Vec<f32>| {
                let mut new = Vec::with_capacity(room.max(n) * self.head_dim);
                new.extend_from_slice(&l[..n * self.head_dim]);
                new
            };
            lists.iter().map(copy).collect()
        };
        Self { keys: cut(&self.keys), values: cut(&self.values), head_dim: self.head_dim, len: n }
    }

    pub fn bytes(&self) -> usize {
        self.keys.iter().chain(&self.values).map(|l| l.capacity() * 4).sum()
    }
}

/// One token to process. `text` says which cache it belongs to.
#[derive(Debug, Clone, Copy)]
pub struct Row {
    pub text: usize,
    pub token: u32,
    /// Whether we need the scores for the token after this one.
    pub want_logits: bool,
}

#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    input: Input,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hidden: Vec<f32>,
    out: Vec<f32>,
}

pub struct Model {
    pub cfg: Config,
    checkpoint: Checkpoint,
    embed: Matrix,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    /// (cos, sin) for every position and pair, worked out once.
    rotations: Vec<(f32, f32)>,
    pool: Pool,
    scratch: Scratch,
}

/// Lets several threads write different parts of one buffer.
#[derive(Clone, Copy)]
struct Shared(*mut f32, usize);
// SAFETY: every user below writes a range that no other task touches.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn new(v: &mut Vec<f32>, len: usize) -> Self {
        v.clear();
        v.resize(len, 0.0);
        Self(v.as_mut_ptr(), len)
    }

    /// SAFETY: ranges handed out at the same time must not overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, start: usize, len: usize) -> &mut [f32] {
        assert!(start + len <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

const EMBED: &str = "model.embed_tokens.weight";

impl Model {
    pub fn load(dir: &Path, precision: Precision, threads: usize) -> Result<Self> {
        let cfg = Config::load(dir)?;
        let checkpoint = Checkpoint::open(&dir.join("model.safetensors"))?;
        let (d, f, kv, hd) = (cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim(), cfg.head_dim());
        let int8 = precision == Precision::Int8;
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let t = |name: &str, shape: &[usize]| checkpoint.tensor(&format!("model.layers.{i}.{name}.weight"), shape);
                let m = |name: &str, rows: usize, cols: usize| Ok::<_, anyhow::Error>(Matrix::new(cols, t(name, &[rows, cols])?, int8));
                Ok(Layer {
                    norm1: t("input_layernorm", &[d])?,
                    q: m("self_attn.q_proj", d, d)?,
                    k: m("self_attn.k_proj", kv, d)?,
                    v: m("self_attn.v_proj", kv, d)?,
                    o: m("self_attn.o_proj", d, d)?,
                    norm2: t("post_attention_layernorm", &[d])?,
                    gate: m("mlp.gate_proj", f, d)?,
                    up: m("mlp.up_proj", f, d)?,
                    down: m("mlp.down_proj", d, f)?,
                })
            })
            .collect::<Result<_>>()?;
        let rotations = (0..cfg.max_position_embeddings)
            .flat_map(|pos| (0..hd / 2).map(move |i| (pos, i)))
            .map(|(pos, i)| {
                // Worked out in f64, because f32 sin and cos differ slightly
                // between systems, enough to change answers.
                let (sin, cos) = (pos as f64 / (cfg.rope_theta as f64).powf(i as f64 / (hd / 2) as f64)).sin_cos();
                (cos as f32, sin as f32)
            })
            .collect();
        Ok(Self {
            embed: Matrix::new(d, checkpoint.tensor(EMBED, &[cfg.vocab_size, d])?, int8),
            norm: checkpoint.tensor("model.norm.weight", &[d])?,
            checkpoint,
            layers,
            rotations,
            pool: Pool::new(threads),
            scratch: Scratch::default(),
            cfg,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let l = |l: &Layer| [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down].iter().map(|m| m.bytes()).sum::<usize>();
        self.embed.bytes() + self.layers.iter().map(l).sum::<usize>()
    }

    pub fn new_cache(&self) -> Cache {
        self.new_cache_with_room(0)
    }

    /// Reserving the room up front means the lists never grow by doubling,
    /// which would use up to twice the memory.
    pub fn new_cache_with_room(&self, tokens: usize) -> Cache {
        let (n, head_dim) = (self.cfg.num_hidden_layers * self.cfg.num_key_value_heads, self.cfg.head_dim());
        let lists = || (0..n).map(|_| Vec::with_capacity(tokens * head_dim)).collect();
        Cache { keys: lists(), values: lists(), head_dim, len: 0 }
    }

    pub fn cache_bytes_per_token(&self) -> usize {
        self.cfg.num_hidden_layers * self.cfg.num_key_value_heads * self.cfg.head_dim() * 2 * size_of::<f32>()
    }

    /// Processes all rows together and adds them to their caches. Returns the
    /// scores for the rows that asked, one after another.
    ///
    /// Handling many rows at once is what makes serving many users cheap:
    /// each weight is fetched from memory once and used for every row.
    pub fn forward(&mut self, caches: &mut [&mut Cache], rows: &[Row]) -> Vec<f32> {
        let c = &self.cfg;
        let (n, d, ff, hd, eps) = (rows.len(), c.hidden_size, c.intermediate_size, c.head_dim(), c.rms_norm_eps);
        let (heads, kv_heads) = (c.num_attention_heads, c.num_key_value_heads);
        let (kv, share, half) = (kv_heads * hd, heads / kv_heads, hd / 2);
        let Scratch { x, input, q, k, v, hidden, out } = &mut self.scratch;
        let (pool, rotations) = (&mut self.pool, &self.rotations);

        let mut added = vec![0; caches.len()];
        let positions: Vec<usize> = rows
            .iter()
            .map(|r| {
                added[r.text] += 1;
                caches[r.text].len + added[r.text] - 1
            })
            .collect();
        assert!(positions.iter().all(|&p| p < c.max_position_embeddings), "text is longer than the model allows");

        x.clear();
        for r in rows {
            self.checkpoint.row(EMBED, r.token as usize, d, x);
        }

        for (li, l) in self.layers.iter().enumerate() {
            let normed = |weight: &[f32], x: &[f32], input: &mut Input| {
                input.f32s.clear();
                x.chunks_exact(d).for_each(|row| math::rms_norm(row, weight, eps, &mut input.f32s));
                l.q.prepare(input);
            };

            // 1. Queries, keys and values, one task per head.
            normed(&l.norm1, x, input);
            {
                let (qs, ks, vs, input) = (Shared::new(q, n * d), Shared::new(k, n * kv), Shared::new(v, n * kv), &*input);
                pool.run(heads + 2 * kv_heads, |t| {
                    let (m, out, width, h, turn) = if t < heads {
                        (&l.q, &qs, d, t, true)
                    } else if t < heads + kv_heads {
                        (&l.k, &ks, kv, t - heads, true)
                    } else {
                        (&l.v, &vs, kv, t - heads - kv_heads, false)
                    };
                    for i in (0..hd).step_by(4) {
                        for r in 0..n {
                            // SAFETY: each task owns one head's columns.
                            m.dots(h * hd + i, input, r, unsafe { out.slice(r * width + h * hd + i, 4.min(hd - i)) });
                        }
                    }
                    if turn {
                        for (r, &pos) in positions.iter().enumerate() {
                            // SAFETY: as above.
                            let (a, b) = unsafe { out.slice(r * width + h * hd, hd) }.split_at_mut(half);
                            for ((a, b), (cos, sin)) in a.iter_mut().zip(b).zip(&rotations[pos * half..][..half]) {
                                (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
                            }
                        }
                    }
                });
            }
            for (r, row) in rows.iter().enumerate() {
                for h in 0..kv_heads {
                    let slot = li * kv_heads + h;
                    let cache = &mut caches[row.text];
                    cache.keys[slot].extend_from_slice(&k[r * kv + h * hd..][..hd]);
                    cache.values[slot].extend_from_slice(&v[r * kv + h * hd..][..hd]);
                }
            }

            // 2. Attention: every row looks back over its own text only.
            {
                let mixed = Shared::new(&mut input.f32s, n * d);
                let (q, caches) = (&*q, &*caches);
                pool.run(n * heads, |t| {
                    let (r, h) = (t / heads, t % heads);
                    let seen = (positions[r] + 1) * hd;
                    let slot = li * kv_heads + h / share;
                    let cache = &caches[rows[r].text];
                    let query = &q[r * d + h * hd..][..hd];
                    let mut scores: Vec<f32> =
                        cache.keys[slot][..seen].chunks_exact(hd).map(|key| math::dot(query, key) / (hd as f32).sqrt()).collect();
                    math::softmax(&mut scores);
                    // SAFETY: each task owns one head of one row.
                    let out = unsafe { mixed.slice(r * d + h * hd, hd) };
                    for (s, value) in scores.iter().zip(cache.values[slot][..seen].chunks_exact(hd)) {
                        out.iter_mut().zip(value).for_each(|(o, v)| *o += s * v);
                    }
                });
            }
            l.o.prepare(input);
            multiply(pool, &l.o, d, input, n, out);
            x.iter_mut().zip(&*out).for_each(|(x, y)| *x += y);

            // 3. Feed-forward.
            normed(&l.norm2, x, input);
            {
                let (hidden, input) = (Shared::new(hidden, n * ff), &*input);
                // Working in fours keeps each group of weights in the fastest
                // memory while every row uses it.
                pool.run(ff.div_ceil(CHUNK), |t| {
                    let end = ((t + 1) * CHUNK).min(ff);
                    for i in (t * CHUNK..end).step_by(4) {
                        for r in 0..n {
                            // SAFETY: each task owns its own columns.
                            let out = unsafe { hidden.slice(r * ff + i, 4.min(end - i)) };
                            let mut up = [0.0; 4];
                            l.gate.dots(i, input, r, out);
                            l.up.dots(i, input, r, &mut up[..out.len()]);
                            out.iter_mut().zip(up).for_each(|(g, u)| *g = *g / (1.0 + math::exp(-*g)) * u);
                        }
                    }
                });
            }
            std::mem::swap(&mut input.f32s, hidden);
            l.down.prepare(input);
            multiply(pool, &l.down, d, input, n, out);
            x.iter_mut().zip(&*out).for_each(|(x, y)| *x += y);
        }
        for (cache, added) in caches.iter_mut().zip(added) {
            cache.len += added;
        }

        // Only score the rows that need it: this is a fifth of the work.
        input.f32s.clear();
        let wanted = x.chunks_exact(d).zip(rows).filter(|(_, r)| r.want_logits);
        let count = wanted.map(|(x, _)| math::rms_norm(x, &self.norm, eps, &mut input.f32s)).count();
        self.embed.prepare(input);
        let mut logits = Vec::new();
        multiply(pool, &self.embed, c.vocab_size, input, count, &mut logits);
        logits
    }
}

const CHUNK: usize = 64;

/// out[r] = matrix x input[r], splitting the matrix rows between threads.
fn multiply(pool: &mut Pool, m: &Matrix, rows: usize, input: &Input, n: usize, out: &mut Vec<f32>) {
    let out = Shared::new(out, n * rows);
    let chunk = CHUNK.max((rows / 64).next_multiple_of(4));
    pool.run(if n == 0 { 0 } else { rows.div_ceil(chunk) }, |t| {
        let end = ((t + 1) * chunk).min(rows);
        for i in (t * chunk..end).step_by(4) {
            for r in 0..n {
                // SAFETY: each task owns its own columns.
                m.dots(i, input, r, unsafe { out.slice(r * rows + i, 4.min(end - i)) });
            }
        }
    });
}
