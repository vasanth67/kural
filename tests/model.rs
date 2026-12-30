mod common;
use common::*;
use kural::{model::*, reference::Reference, tokenizer::*};

fn rows(text: usize, tokens: &[u32]) -> Vec<Row> {
    tokens.iter().map(|&token| Row { text, token, want_logits: true }).collect()
}

fn furthest(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn fast_model_matches_the_plain_one() {
    for hidden in [64, 48] {
        let dir = tiny_model(hidden);
        let tokens: Vec<u32> = (0..40).map(|i| 3 + i * 7 % 200).collect();
        let want = Reference::load(&dir.0).unwrap().logits(&tokens).concat();
        for (precision, limit) in [(Precision::F32, 1e-3), (Precision::Int8, 0.3)] {
            // In one go, one token at a time, and in uneven pieces.
            for piece in [40, 1, 7] {
                let mut m = Model::load(&dir.0, precision, 3).unwrap();
                let mut cache = m.new_cache();
                let got: Vec<f32> = rows(0, &tokens).chunks(piece).flat_map(|r| m.forward(&mut [&mut cache], r)).collect();
                let diff = furthest(&got, &want);
                assert!(diff < limit, "{precision:?}, size {hidden}, pieces of {piece}: off by {diff}");
                assert_eq!(cache.len(), 40);
            }
        }
    }
}

#[test]
fn texts_processed_together_do_not_affect_each_other() {
    let dir = tiny_model(64);
    let mut m = Model::load(&dir.0, Precision::Int8, 3).unwrap();
    let texts: Vec<Vec<u32>> = vec![(3..30).collect(), (100..105).collect(), (50..90).rev().collect()];
    let alone: Vec<Vec<f32>> = texts
        .iter()
        .map(|t| {
            let mut c = m.new_cache();
            m.forward(&mut [&mut c], &rows(0, t))
        })
        .collect();
    let mut caches: Vec<Cache> = texts.iter().map(|_| m.new_cache()).collect();
    let all: Vec<Row> = texts.iter().enumerate().flat_map(|(i, t)| rows(i, t)).collect();
    let together = m.forward(&mut caches.iter_mut().collect::<Vec<_>>(), &all);
    assert_eq!(together, alone.concat(), "must match exactly");
}

#[test]
fn a_copied_prefix_gives_the_same_scores() {
    let dir = tiny_model(64);
    let mut m = Model::load(&dir.0, Precision::Int8, 2).unwrap();
    let tokens: Vec<u32> = (3..40).collect();
    let mut full = m.new_cache();
    let want = m.forward(&mut [&mut full], &rows(0, &tokens));
    let mut copy = full.prefix(20, 30);
    let got = m.forward(&mut [&mut copy], &rows(0, &tokens[20..]));
    assert_eq!(got, want[want.len() - got.len()..]);
}

#[test]
fn damaged_files_give_errors_not_crashes() {
    let dir = tiny_model(64);
    let path = dir.0.join("model.safetensors");
    let good = std::fs::read(&path).unwrap();
    let mut huge = good.clone();
    huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    for bytes in [vec![], vec![1; 7], huge, good[..good.len() - 1].to_vec(), good[..200].to_vec()] {
        std::fs::write(&path, bytes).unwrap();
        assert!(Model::load(&dir.0, Precision::Int8, 1).is_err());
    }
}

#[test]
fn text_survives_a_round_trip() {
    let dir = tiny_model(64);
    let tok = Tokenizer::load(&dir.0).unwrap();
    for s in ["", " ", "hello world", "a  b\n\n c ", "வணக்கம் மதுரை 👋🏽", "it's 12 o'clock\t!", "<|im_end|>"] {
        let ids = tok.encode(s);
        assert_eq!(tok.decode(&ids), s);
        assert!(ids.iter().all(|&i| i > 2), "text must never become a special token: {s:?}");
        // Sent piece by piece, no character may be cut in half.
        let mut stream = TextStream::default();
        let mut out: String = ids.iter().map(|&i| stream.push(tok.token_bytes(i))).collect();
        assert!(!out.contains('\u{FFFD}'));
        out += &stream.finish();
        assert_eq!(out, s);
    }
    assert_eq!(tok.encode("hello").len(), 1, "merges are applied");
}

/// Uses the downloaded model: cargo test --release -- --ignored
#[test]
#[ignore = "needs the real model"]
fn real_model_matches_the_plain_one() {
    let dir = std::path::Path::new("models/smollm2-135m");
    let tok = Tokenizer::load(dir).unwrap();
    let ids = tok.encode("The capital of France is Paris. The capital of Japan is");
    let want = Reference::load(dir).unwrap().logits(&ids).concat();
    let mut m = Model::load(dir, Precision::F32, 4).unwrap();
    let mut cache = m.new_cache();
    let got = m.forward(&mut [&mut cache], &rows(0, &ids));
    assert!(furthest(&got, &want) < 0.01);
    let next = kural::sample::argmax(&got[got.len() - m.cfg.vocab_size..]);
    assert_eq!(tok.decode(&[next]), " Tokyo");
}
