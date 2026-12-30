//! Picks the next token from the model's scores.

use crate::math;

#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    /// 0 always takes the best token; higher is more random.
    pub temperature: f32,
    /// Only consider the most likely tokens that add up to this probability.
    pub top_p: f32,
    pub seed: u64,
}

pub struct Sampler {
    opts: Sampling,
    state: u64,
    order: Vec<(f32, u32)>,
}

pub fn argmax(logits: &[f32]) -> u32 {
    let max = math::max(logits);
    logits.iter().position(|&l| l == max).unwrap_or(0) as u32
}

impl Sampler {
    pub fn new(opts: Sampling) -> Self {
        Self { opts, state: opts.seed, order: Vec::new() }
    }

    /// SplitMix64, giving a number from 0 up to (not including) 1.
    fn random(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Tokens scored `-inf` are forbidden and never picked.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        let best = argmax(logits);
        if self.opts.temperature <= 0.0 {
            return best;
        }
        let max = logits[best as usize];
        let t = self.opts.temperature;
        self.order.clear();
        // Anything under e^-20 of the best can't matter; dropping it keeps the sort short.
        let floor = max - 20.0 * t;
        for (c, chunk) in logits.chunks(32).enumerate() {
            // Most chunks hold nothing likely and are skipped in one check.
            if chunk.iter().fold(false, |any, &l| any | (l > floor)) {
                let likely = chunk.iter().enumerate().filter(|(_, l)| **l > floor);
                self.order.extend(likely.map(|(i, &l)| (((l - max) / t).exp(), (c * 32 + i) as u32)));
            }
        }
        self.order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let total: f32 = self.order.iter().map(|p| p.0).sum();
        let mut kept = 0.0;
        let mut n = 0;
        for p in &self.order {
            kept += p.0;
            n += 1;
            if kept >= self.opts.top_p * total {
                break;
            }
        }
        let mut target = self.random() * kept;
        for p in &self.order[..n] {
            target -= p.0;
            if target < 0.0 {
                return p.1;
            }
        }
        self.order[n - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_best() {
        let mut s = Sampler::new(Sampling { temperature: 0.0, top_p: 1.0, seed: 1 });
        assert_eq!(s.pick(&[0.1, 3.0, 2.0]), 1);
    }

    #[test]
    fn follows_the_probabilities() {
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln(), f32::NEG_INFINITY];
        let mut s = Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, seed: 7 });
        let mut n = [0; 4];
        (0..100_000).for_each(|_| n[s.pick(&logits) as usize] += 1);
        for (got, want) in n.iter().zip([50_000i32, 30_000, 20_000, 0]) {
            assert!((got - want).abs() < 800, "{n:?}");
        }
        assert_eq!(n[3], 0, "forbidden token was picked");
    }

    #[test]
    fn top_p_drops_unlikely_tokens() {
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
        let mut s = Sampler::new(Sampling { temperature: 1.0, top_p: 0.7, seed: 7 });
        assert!((0..10_000).all(|_| s.pick(&logits) != 2));
    }
}
