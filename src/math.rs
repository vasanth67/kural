//! The number crunching: matrix rows times vectors, in f32 or 8-bit.

/// 8-bit numbers share one scale per block of this many values.
pub const BLOCK: usize = 64;

pub enum Matrix {
    F32 {
        cols: usize,
        data: Vec<f32>,
    },
    /// Scales are grouped by 4 rows (block 0 of rows 0-3, block 1 of rows 0-3,
    /// ...), the order in which `dot4` needs them.
    /// If `woven`, the numbers are too: 16 from row 0, 16 from row 1, ... so
    /// the fast loop reads memory in one straight line.
    I8 {
        cols: usize,
        data: Vec<i8>,
        scales: Vec<f32>,
        woven: bool,
    },
}

/// Input vectors, one after another, in the form the matrix needs.
#[derive(Default)]
pub struct Input {
    pub f32s: Vec<f32>,
    i8s: Vec<i8>,
    scales: Vec<f32>,
}

/// Shrinks values to 8 bits: the largest in each block becomes 127.
/// Rows whose length isn't a multiple of BLOCK end in a shorter block.
pub fn quantize(x: &[f32], cols: usize, data: &mut Vec<i8>, scales: &mut Vec<f32>) {
    data.clear();
    scales.clear();
    data.reserve(x.len());
    for block in x.chunks_exact(cols).flat_map(|row| row.chunks(BLOCK)) {
        let max = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = max / 127.0;
        let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
        scales.push(scale);
        data.extend(block.iter().map(|v| (v * inverse).round() as i8));
    }
}

impl Matrix {
    pub fn new(cols: usize, data: Vec<f32>, int8: bool) -> Self {
        if !int8 {
            return Matrix::F32 { cols, data };
        }
        let (mut q, mut scales) = (Vec::new(), Vec::new());
        quantize(&data, cols, &mut q, &mut scales);
        let blocks = cols.div_ceil(BLOCK);
        let mut grouped = vec![0.0; scales.len().next_multiple_of(4 * blocks)];
        for (i, s) in scales.into_iter().enumerate() {
            let (row, block) = (i / blocks, i % blocks);
            grouped[(row / 4 * blocks + block) * 4 + row % 4] = s;
        }
        let woven = cols.is_multiple_of(BLOCK) && q.len() % (4 * cols) == 0 && has_dotprod();
        if woven {
            let straight = std::mem::take(&mut q);
            q.reserve(straight.len());
            for four in straight.chunks_exact(4 * cols) {
                for i in (0..cols).step_by(16) {
                    (0..4).for_each(|r| q.extend_from_slice(&four[r * cols + i..][..16]));
                }
            }
        }
        Matrix::I8 { cols, data: q, scales: grouped, woven }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Matrix::F32 { data, .. } => data.len() * 4,
            Matrix::I8 { data, scales, .. } => data.len() + scales.len() * 4,
        }
    }

    pub fn prepare(&self, x: &mut Input) {
        if let Matrix::I8 { cols, .. } = self {
            quantize(&x.f32s, *cols, &mut x.i8s, &mut x.scales);
        }
    }

    /// Multiplies `out.len()` matrix rows, from `row` on, with one input
    /// vector. `Input` must have been `prepare`d.
    #[inline]
    pub fn dots(&self, row: usize, x: &Input, vector: usize, out: &mut [f32]) {
        match self {
            Matrix::F32 { cols, data } => {
                let x = &x.f32s[vector * cols..][..*cols];
                for (out, w) in out.iter_mut().zip(data[row * cols..].chunks_exact(*cols)) {
                    *out = dot(w, x);
                }
            }
            Matrix::I8 { cols, data, scales, woven } => {
                assert!(row.is_multiple_of(4), "int8 rows are read in groups of 4");
                let blocks = cols.div_ceil(BLOCK);
                let (xs, x) = (&x.scales[vector * blocks..][..blocks], &x.i8s[vector * cols..][..*cols]);
                let groups = data[row * cols..].chunks(4 * cols).zip(scales[row * blocks..].chunks_exact(4 * blocks));
                for (out, (w, ws)) in out.chunks_mut(4).zip(groups) {
                    let four = if *woven { dot4_woven(w, ws, x, xs) } else { dot4_plain(w, ws, x, xs) };
                    out.copy_from_slice(&four[..out.len()]);
                }
            }
        }
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 16 running sums let the compiler use vector instructions.
    let mut sums = [0.0f32; 16];
    let (a16, a_rest) = a.as_chunks::<16>();
    let (b16, b_rest) = b.as_chunks::<16>();
    for (x, y) in a16.iter().zip(b16) {
        for i in 0..16 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum::<f32>() + a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum::<f32>()
}

/// Up to 4 rows of 8-bit weights times one 8-bit vector.
fn dot4_plain(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> [f32; 4] {
    let mut out = [0.0; 4];
    for (r, row) in w.chunks_exact(x.len()).enumerate() {
        for (b, (p, q)) in row.chunks(BLOCK).zip(x.chunks(BLOCK)).enumerate() {
            let sum: i32 = p.iter().zip(q).map(|(&p, &q)| p as i32 * q as i32).sum();
            out[r] += sum as f32 * (ws[b * 4 + r] * xs[b]);
        }
    }
    out
}

fn has_dotprod() -> bool {
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    false
}

#[inline]
fn dot4_woven(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> [f32; 4] {
    assert!(x.len().is_multiple_of(BLOCK) && w.len() == 4 * x.len() && ws.len() * BLOCK == w.len() && xs.len() * BLOCK == x.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: matrices are only woven if the CPU has the instruction, and all
    // lengths were just checked.
    return unsafe { dot4_neon(w, ws, x, xs) };
    #[cfg(not(target_arch = "aarch64"))]
    unreachable!("matrices are only woven on ARM")
}

/// ARM's SDOT instruction multiplies and adds 16 pairs of 8-bit numbers at
/// once. Doing 4 rows together means their sums can be finished together too,
/// which otherwise takes longer than the multiplying.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot4_neon(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::*;
    let mut total = vdupq_n_f32(0.0);
    let mut out = [0.0; 4];
    // SAFETY: the caller checked that w holds 4 woven rows as long as x, that x
    // is a multiple of BLOCK, and that there is one scale per block.
    unsafe {
        for (b, &x_scale) in xs.iter().enumerate() {
            let mut sums = [vdupq_n_s32(0); 4];
            for i in (b * BLOCK..(b + 1) * BLOCK).step_by(16) {
                let v = vld1q_s8(x.as_ptr().add(i));
                for (r, sum) in sums.iter_mut().enumerate() {
                    *sum = vdotq_s32(*sum, vld1q_s8(w.as_ptr().add(i * 4 + r * 16)), v);
                }
            }
            let four = vpaddq_s32(vpaddq_s32(sums[0], sums[1]), vpaddq_s32(sums[2], sums[3]));
            let scale = vmulq_n_f32(vld1q_f32(ws.as_ptr().add(b * 4)), x_scale);
            total = vfmaq_f32(total, vcvtq_f32_s32(four), scale);
        }
        vst1q_f32(out.as_mut_ptr(), total);
    }
    out
}

/// e^x, accurate to about 7 digits and simple enough to vectorize.
#[inline]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_6 + r * (0.041_666_4 + r * (0.008_333_6 + r * 0.001_394)))));
    p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// The largest value. Written in lanes so the compiler can vectorize it.
pub fn max(x: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 16];
    let (chunks, rest) = x.as_chunks::<16>();
    for c in chunks {
        for i in 0..16 {
            lanes[i] = if c[i] > lanes[i] { c[i] } else { lanes[i] };
        }
    }
    lanes.iter().chain(rest).copied().fold(f32::NEG_INFINITY, f32::max)
}

pub fn softmax(x: &mut [f32]) {
    let max = max(x);
    x.iter_mut().for_each(|v| *v = exp(*v - max));
    let total: f32 = x.iter().sum();
    x.iter_mut().for_each(|v| *v /= total);
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut Vec<f32>) {
    let scale = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    out.extend(x.iter().zip(weight).map(|(v, w)| v * scale * w));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn exp_is_accurate() {
        for i in -8000..8000 {
            let x = i as f32 / 100.0;
            assert!((exp(x) / x.exp() - 1.0).abs() < 1e-5, "exp({x}) = {} not {}", exp(x), x.exp());
        }
    }

    #[test]
    fn vector_and_plain_int8_agree() {
        for n in [64, 192, 576] {
            let Matrix::I8 { data, scales, woven, .. } = Matrix::new(n, noise(4 * n, 1), true) else { unreachable!() };
            if !woven {
                return; // No fast version on this CPU.
            }
            let (mut straight, mut unused, mut x, mut xs) = (vec![], vec![], vec![], vec![]);
            quantize(&noise(4 * n, 1), n, &mut straight, &mut unused);
            quantize(&noise(n, 2), n, &mut x, &mut xs);
            for (a, b) in dot4_woven(&data, &scales, &x, &xs).iter().zip(dot4_plain(&straight, &scales, &x, &xs)) {
                assert!((a - b).abs() < 1e-4, "length {n}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn int8_is_close_to_f32_for_any_shape() {
        for (rows, cols) in [(8, 576), (7, 100), (3, 64), (1, 5)] {
            let w = noise(rows * cols, 3);
            let mut x = Input { f32s: noise(cols * 2, 4), ..Default::default() };
            let (f, q) = (Matrix::new(cols, w.clone(), false), Matrix::new(cols, w, true));
            q.prepare(&mut x);
            let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
            f.dots(0, &x, 1, &mut a);
            q.dots(0, &x, 1, &mut b);
            for (a, b) in a.iter().zip(&b) {
                assert!((a - b).abs() < 0.15, "{rows}x{cols}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn zeros_stay_zero() {
        let (mut d, mut s) = (vec![], vec![]);
        quantize(&[0.0; 64], 64, &mut d, &mut s);
        assert_eq!((d, s), (vec![0; 64], vec![0.0]));
    }
}
