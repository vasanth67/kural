mod common;
use common::*;
use kural::{grammar::*, tokenizer::Tokenizer};
use serde_json::{Value, json};
use std::sync::Arc;

fn accepts(g: &Grammar, text: &str) -> bool {
    let mut s = g.start();
    text.bytes().all(|b| g.step(&mut s, b)) && g.complete(&s)
}

#[test]
fn agrees_with_a_real_json_parser() {
    let g = Grammar::from_schema(&json!(true)).unwrap();
    for good in [
        "{}",
        "[]",
        "0",
        "-0.5e+3",
        "\"\"",
        r#""a\n\u00e9\"""#,
        "[1, 2 ,[true,false,null]]",
        r#"{"a": {"b": []}, "c": -1}"#,
        "\"தமிழ் 👋\"",
        "[ ]",
    ] {
        assert!(serde_json::from_str::<Value>(good).is_ok());
        assert!(accepts(&g, good), "should accept {good}");
    }
    for bad in [
        "",
        "{",
        "[1,]",
        "{,}",
        r#"{"a"}"#,
        r#"{"a":1,}"#,
        "01",
        "1.",
        "-",
        "+1",
        "tru",
        "truee",
        "'a'",
        r#""\x""#,
        "\"\n\"",
        r#""\ud800""#,
        "[1 2]",
        "{} {}",
        "nul",
        r#"{a:1}"#,
        "1e",
    ] {
        assert!(serde_json::from_str::<Value>(bad).is_err());
        assert!(!accepts(&g, bad), "should refuse {bad}");
    }
}

#[test]
fn enforces_the_schema() {
    let g = Grammar::from_schema(&json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" }, "age": { "type": "integer" }, "size": { "enum": ["S", "SM", 1, 12] },
            "tags": { "type": "array", "items": { "type": "boolean" }, "minItems": 1, "maxItems": 2 },
        },
        "required": ["name"], "additionalProperties": false,
    }))
    .unwrap();
    assert!(accepts(&g, r#"{"name": "A", "age": -3, "size": 1, "tags": [true]}"#));
    assert!(accepts(&g, r#"{"name":"A","age":3,"size":12,"tags":[true,false]}"#));
    for bad in [
        r#"{}"#,
        r#"{"age":3}"#,
        r#"{"name":1,"age":3,"size":"S","tags":[true]}"#,
        r#"{"name":"A","age":3.5,"size":"S","tags":[true]}"#,
        r#"{"name":"A","age":3,"size":"L","tags":[true]}"#,
        r#"{"name":"A","age":3,"size":"S","tags":[]}"#,
        r#"{"name":"A","age":3,"size":"S","tags":[true,true,true]}"#,
        r#"{"name":"A","age":3,"size":"S","tags":[true],"extra":1}"#,
    ] {
        assert!(!accepts(&g, bad), "should refuse {bad}");
    }
}

#[test]
fn refuses_rules_it_cannot_enforce() {
    for bad in [
        json!({ "type": "string", "pattern": "a+" }),
        json!({ "type": "integer", "minimum": 3 }),
        json!({ "anyOf": [{ "type": "string" }] }),
        json!({ "$ref": "#/x" }),
        json!({ "type": ["string", "null"] }),
        json!({ "type": "object", "properties": {}, "required": ["a"] }),
        json!({ "type": "object", "additionalProperties": true }),
        json!({ "enum": [] }),
        json!({ "enum": (0..65).collect::<Vec<_>>() }),
        json!({ "type": "array", "minItems": 3, "maxItems": 2 }),
        json!({ "type": "text" }),
        json!(null),
        json!([1]),
    ] {
        assert!(Grammar::from_schema(&bad).is_err(), "should refuse {bad}");
    }
}

/// Picks random allowed tokens, many times. Whatever a model does, finished
/// output must parse and follow the schema.
#[test]
fn random_choices_always_give_valid_json() {
    let dir = tiny_model(64);
    let tok = Tokenizer::load(&dir.0).unwrap();
    let table = TokenTable::new(&tok);
    let schema = json!({ "type": "object", "properties": {
        "kind": { "enum": ["cat", "car", null, 1, 12] }, "n": { "type": "integer" }, "x": { "type": "number" },
        "items": { "type": "array", "items": { "type": "object", "properties": { "ok": { "type": "boolean" }, "any": true } }, "minItems": 1, "maxItems": 3 },
    }});
    let grammars = [Arc::new(Grammar::from_schema(&schema).unwrap()), Arc::new(Grammar::any_object())];
    let mut random = Random(7);
    let mut finished = [0; 2];
    for round in 0..400 {
        let g = &grammars[round % 2];
        let mut guide = Guide::new(g.clone());
        let mut out: Vec<u8> = Vec::new();
        for _ in 0..600 {
            if guide.finished() {
                break;
            }
            let mut scores = vec![0.0; tok.vocab_size()];
            guide.mask(&mut scores, &table, &tok, 2);
            let allowed: Vec<u32> = (0..scores.len() as u32).filter(|&i| scores[i as usize] == 0.0).collect();
            assert!(!allowed.is_empty(), "stuck after {:?}", String::from_utf8_lossy(&out));
            // Prefer closing characters, or random JSON would never end.
            let closers: Vec<u32> = allowed.iter().copied().filter(|&i| matches!(tok.token_bytes(i), b"\"" | b"}" | b"]")).collect();
            let pick = if !closers.is_empty() && random.next(3) == 0 {
                closers[random.next(closers.len())]
            } else {
                allowed[random.next(allowed.len())]
            };
            guide.accept(tok.token_bytes(pick));
            out.extend(tok.token_bytes(pick));
        }
        if guide.finished() {
            finished[round % 2] += 1;
            let text = String::from_utf8(out).expect("valid UTF-8");
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
            if round % 2 == 0 {
                assert!([json!("cat"), json!("car"), json!(null), json!(1), json!(12)].contains(&v["kind"]), "{text}");
                assert!(v["n"].is_i64() && v["x"].is_number(), "{text}");
                let items = v["items"].as_array().unwrap();
                assert!((1..=3).contains(&items.len()) && items.iter().all(|i| i["ok"].is_boolean()), "{text}");
            }
        }
    }
    assert!(finished.iter().all(|&n| n > 50), "too few finished to mean anything: {finished:?}");
}

/// The fast way of finding allowed tokens must agree with trying each one.
#[test]
fn mask_matches_checking_every_token() {
    let dir = tiny_model(64);
    let tok = Tokenizer::load(&dir.0).unwrap();
    let table = TokenTable::new(&tok);
    let g = Arc::new(Grammar::any_object());
    let text = r#"{"he\"llo": [12, {"b": true, "ந": "\u00e9 x"}], "c": {}}"#;
    for end in 0..text.len() {
        let mut guide = Guide::new(g.clone());
        guide.accept(&text.as_bytes()[..end]);
        let mut scores = vec![0.0; tok.vocab_size()];
        guide.mask(&mut scores, &table, &tok, 2);
        for id in 0..tok.vocab_size() as u32 {
            let bytes = tok.token_bytes(id);
            let mut s = g.start();
            let ok = !bytes.is_empty() && text.as_bytes()[..end].iter().chain(bytes).all(|&b| g.step(&mut s, b));
            assert_eq!(scores[id as usize] == 0.0, ok, "token {id} after {:?}", &text.as_bytes()[..end]);
        }
    }
}
