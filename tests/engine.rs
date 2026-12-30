mod common;
use axum::{
    body::Body,
    http::{Request as Http, StatusCode},
};
use common::*;
use http_body_util::BodyExt;
use kural::{engine::*, grammar::Grammar, server::*};
use serde_json::{Value, json};
use std::{
    sync::{Arc, atomic::Ordering::Relaxed},
    time::{Duration, Instant},
};
use tower::ServiceExt;

const PROMPTS: [&str; 6] = ["hello world", "a", "the same beginning, then one", "the same beginning, then two", "12 12 12", "வணக்கம்"];

fn wait_until(what: &str, check: impl Fn() -> bool) {
    let start = Instant::now();
    while !check() {
        assert!(start.elapsed() < Duration::from_secs(20), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn sharing_the_engine_never_changes_an_answer() {
    let dir = tiny_model(64);
    let solo = engine(&dir.0, Options { max_active: 1, prefix_cache: 0, ..Default::default() });
    let want: Vec<_> = PROMPTS.iter().map(|p| collect(solo.submit(request(&solo, p, 40)).unwrap()).unwrap()).collect();
    assert_eq!(solo.stats.cached_tokens.load(Relaxed), 0);
    // Small chunks force long prompts to be read over several steps.
    let shared = engine(&dir.0, Options { max_active: 5, prompt_chunk: 3, ..Default::default() });
    for _ in 0..3 {
        let events: Vec<_> = PROMPTS.iter().map(|p| shared.submit(request(&shared, p, 40)).unwrap()).collect();
        for (e, want) in events.into_iter().zip(&want) {
            let got = collect(e).unwrap();
            assert_eq!((&got.0, got.1, got.2.generated), (&want.0, want.1, want.2.generated));
        }
    }
    assert!(shared.stats.cached_tokens.load(Relaxed) > 0, "nothing was reused");
}

#[test]
fn a_repeated_prompt_is_reused() {
    let dir = tiny_model(64);
    let e = engine(&dir.0, Options::default());
    let ask = || collect(e.submit(request(&e, "a fairly long prompt to remember", 5)).unwrap()).unwrap().2;
    let (first, second) = (ask(), ask());
    assert_eq!(first.cached, 0);
    assert_eq!(second.cached, second.prompt - 1, "all but the last token");
}

#[test]
fn leaving_frees_the_place() {
    let dir = tiny_model(64);
    let e = engine(&dir.0, Options { max_active: 1, ..Default::default() });
    // The tiny model rarely ends by itself, so this would run for a while.
    let mut long = request(&e, "hello", 250);
    long.grammar =
        Some(Arc::new(Grammar::from_schema(&json!({ "type": "array", "items": { "type": "integer" }, "minItems": 1000 })).unwrap()));
    drop(e.submit(long).unwrap());
    assert!(collect(e.submit(request(&e, "next", 3)).unwrap()).is_some());
    wait_until("cancel is counted", || e.stats.cancelled.load(Relaxed) == 1);
}

#[test]
fn a_full_queue_refuses_quickly() {
    let dir = tiny_model(64);
    let e = engine(&dir.0, Options { max_active: 1, max_queue: 2, ..Default::default() });
    let results: Vec<_> = (0..50).map(|_| e.submit(request(&e, "hello world", 200))).collect();
    let refused = results.iter().filter(|r| matches!(r, Err(Refused::Busy))).count();
    assert!(refused > 0 && refused < 50, "{refused} refused");
    for r in results.into_iter().flatten() {
        assert!(collect(r).is_some(), "accepted requests must finish");
    }
    assert_eq!(e.stats.queued.load(Relaxed), 0);
}

#[test]
fn limits_are_respected() {
    let dir = tiny_model(64);
    let e = engine(&dir.0, Options::default());
    assert_eq!(e.submit(request(&e, &"x ".repeat(300), 5)).unwrap_err(), Refused::TooLong { limit: 256 });
    assert_eq!(e.submit(request(&e, "", 5)).unwrap_err(), Refused::Empty);
    let small = engine(&dir.0, Options { context: 20, ..Default::default() });
    assert_eq!(small.submit(request(&small, &"x ".repeat(10), 5)).unwrap_err(), Refused::TooLong { limit: 20 });
    let (_, _, usage) = collect(small.submit(request(&small, "123456789", 200)).unwrap()).unwrap();
    assert!(usage.prompt + usage.generated <= 20, "{usage:?}");
    let mut r = request(&e, "count", 7);
    r.grammar = Some(Arc::new(Grammar::from_schema(&json!({ "type": "string" })).unwrap()));
    let (_, finish, usage) = collect(e.submit(r).unwrap()).unwrap();
    assert!(usage.generated == 7 && finish == Finish::Length || finish == Finish::Stop);
}

#[test]
fn stop_text_is_cut_off() {
    let dir = tiny_model(64);
    let e = engine(&dir.0, Options::default());
    let full = collect(e.submit(request(&e, "hello world", 60)).unwrap()).unwrap().0;
    let letters: Vec<char> = full.chars().collect();
    assert!(letters.len() > 12, "test needs a longer answer: {full:?}");
    let stop: String = letters[5..8].iter().collect();
    let mut r = request(&e, "hello world", 60);
    r.stop = vec!["never appears".into(), stop.clone()];
    let (text, finish, _) = collect(e.submit(r).unwrap()).unwrap();
    assert_eq!((text.as_str(), finish), (&full[..full.find(&stop).unwrap()], Finish::Stop));
}

async fn call(app: &axum::Router, body: Value) -> (StatusCode, String) {
    let r = Http::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let r = app.clone().oneshot(r).await.unwrap();
    let status = r.status();
    (status, String::from_utf8(r.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap())
}

#[tokio::test]
async fn the_api_works() {
    let dir = tiny_model(64);
    let app = router(App { engine: engine(&dir.0, Options::default()), model_name: "tiny".into() });
    let base = json!({ "messages": [{ "role": "user", "content": "hi" }], "temperature": 0, "max_tokens": 20 });
    let with = |k: &str, v: Value| {
        let mut b = base.clone();
        b[k] = v;
        b
    };

    let (status, body) = call(&app, base.clone()).await;
    let whole: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((status, &whole["object"]), (StatusCode::OK, &json!("chat.completion")));

    // Streaming must add up to exactly the same answer.
    let (_, body) = call(&app, with("stream", json!(true))).await;
    let lines: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(lines.last(), Some(&"[DONE]"));
    let text: String = lines[..lines.len() - 1]
        .iter()
        .filter_map(|l| serde_json::from_str::<Value>(l).unwrap()["choices"][0]["delta"]["content"].as_str().map(String::from))
        .collect();
    assert_eq!(json!(text), whole["choices"][0]["message"]["content"]);

    let format =
        json!({ "type": "json_schema", "json_schema": { "schema": { "type": "object", "properties": { "ok": { "type": "boolean" } } } } });
    let mut b = with("response_format", format);
    b["max_tokens"] = json!(80);
    let v: Value = serde_json::from_str(&call(&app, b).await.1).unwrap();
    let answer: Value = serde_json::from_str(v["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
    assert!(answer["ok"].is_boolean());

    for (k, v) in [
        ("messages", json!([])),
        ("messages", json!([{ "role": "root", "content": "x" }])),
        ("temperature", json!(9)),
        ("top_p", json!(0)),
        ("max_tokens", json!(0)),
        ("n", json!(2)),
        ("stop", json!([""])),
        ("response_format", json!({ "type": "xml" })),
        ("messages", json!([{ "role": "user", "content": "x ".repeat(400) }])),
    ] {
        let (status, body) = call(&app, with(k, v.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{k}={v}");
        assert!(serde_json::from_str::<Value>(&body).unwrap()["error"]["message"].is_string());
    }
    for (page, title) in [("/", "<title>Kural</title>"), ("/dashboard", "<title>Kural dashboard</title>")] {
        let r = app.clone().oneshot(Http::get(page).body(Body::empty()).unwrap()).await.unwrap();
        assert!(String::from_utf8_lossy(&r.into_body().collect().await.unwrap().to_bytes()).contains(title));
    }
    let r = app.clone().oneshot(Http::get("/metrics").body(Body::empty()).unwrap()).await.unwrap();
    let text = String::from_utf8(r.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(text.contains("kural_requests_total{result=\"finished\"} 3"), "{text}");
}
