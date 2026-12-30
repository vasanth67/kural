//! An HTTP API in the same format as OpenAI's, so existing apps can use it.

use crate::{
    chat::{self, Message},
    engine::{Engine, Event, FIRST_TOKEN_BUCKETS, Finish, Refused, Request, Usage, random_seed},
    grammar::Grammar,
    sample::Sampling,
};
use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::{StatusCode, header},
    response::{
        Html, IntoResponse, Response,
        sse::{self, KeepAlive, Sse},
    },
    routing::{get, post},
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    fmt::Write,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone)]
pub struct App {
    pub engine: Engine,
    pub model_name: Arc<str>,
}

pub fn router(app: App) -> Router {
    Router::new()
        .route("/", get(|| async { Html(include_str!("page.html")) }))
        .route("/dashboard", get(|| async { Html(include_str!("dashboard.html")) }))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .with_state(app)
}

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_client_error() { "invalid_request_error" } else { "server_error" };
        let mut r = (self.0, Json(json!({ "error": { "message": self.1, "type": kind } }))).into_response();
        if self.0 == StatusCode::TOO_MANY_REQUESTS {
            r.headers_mut().insert(header::RETRY_AFTER, "1".parse().expect("valid header"));
        }
        r
    }
}

fn bad(message: impl ToString) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, message.to_string())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Message>,
    max_completion_tokens: Option<usize>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    stop: Option<Stop>,
    n: Option<u32>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    response_format: Option<Value>,
}

impl ChatRequest {
    fn build(self, engine: &Engine) -> Result<Request, ApiError> {
        if self.messages.is_empty() {
            return Err(bad("messages must not be empty"));
        }
        if let Some(m) = self.messages.iter().find(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant")) {
            return Err(bad(format!("unknown role {:?}", m.role)));
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(bad("only n = 1 is supported"));
        }
        let temperature = self.temperature.unwrap_or(0.7);
        let top_p = self.top_p.unwrap_or(0.95);
        if !(0.0..=2.0).contains(&temperature) || !(top_p > 0.0 && top_p <= 1.0) {
            return Err(bad("temperature must be 0 to 2, and top_p above 0 and at most 1"));
        }
        let max_tokens = self.max_completion_tokens.or(self.max_tokens).unwrap_or(512);
        if max_tokens == 0 {
            return Err(bad("max_tokens must be at least 1"));
        }
        let stop = match self.stop {
            None => vec![],
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(s)) => s,
        };
        if stop.len() > 4 || stop.iter().any(|s| s.is_empty()) {
            return Err(bad("stop takes up to 4 non-empty texts"));
        }
        let grammar = match &self.response_format {
            None => None,
            Some(f) => match f["type"].as_str() {
                Some("text") => None,
                Some("json_object") => Some(Grammar::any_object()),
                Some("json_schema") => Some(Grammar::from_schema(&f["json_schema"]["schema"]).map_err(bad)?),
                _ => return Err(bad("response_format.type must be text, json_object or json_schema")),
            },
        };
        Ok(Request {
            prompt: chat::prompt(&engine.tokenizer, &self.messages).map_err(bad)?,
            max_tokens,
            sampling: Sampling { temperature, top_p, seed: self.seed.unwrap_or_else(random_seed) },
            stop,
            grammar: grammar.map(Arc::new),
        })
    }
}

fn reason(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "stop",
        Finish::Length => "length",
    }
}

fn usage_json(u: Usage) -> Value {
    json!({
        "prompt_tokens": u.prompt,
        "completion_tokens": u.generated,
        "total_tokens": u.prompt + u.generated,
        "prompt_tokens_details": { "cached_tokens": u.cached },
    })
}

async fn chat(State(app): State<App>, body: Result<Json<ChatRequest>, JsonRejection>) -> Result<Response, ApiError> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let Json(body) = body.map_err(|e| ApiError(e.status(), e.body_text()))?;
    let streaming = body.stream;
    let include_usage = body.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let request = body.build(&app.engine)?;
    let mut events = app.engine.submit(request).map_err(|r| match r {
        Refused::Busy => ApiError(StatusCode::TOO_MANY_REQUESTS, "the server is busy, try again shortly".into()),
        Refused::TooLong { limit } => bad(format!("the conversation is too long (limit {limit} tokens)")),
        Refused::Empty => bad("nothing to do"),
        Refused::Stopped => ApiError(StatusCode::SERVICE_UNAVAILABLE, "the engine has stopped".into()),
    })?;
    let id = format!("chatcmpl-{}", NEXT.fetch_add(1, Relaxed));
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let model = app.model_name.to_string();

    if !streaming {
        let mut text = String::new();
        while let Some(event) = events.recv().await {
            match event {
                Event::Text(t) => text.push_str(&t),
                Event::Done(finish, usage) => {
                    return Ok(Json(json!({
                        "id": id, "object": "chat.completion", "created": created, "model": model,
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": text }, "finish_reason": reason(finish) }],
                        "usage": usage_json(usage),
                    }))
                    .into_response());
                }
            }
        }
        return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "the engine stopped before finishing".into()));
    }

    let chunk = move |delta: Value, finish: Option<&str>| {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
        })
    };
    let first = vec![chunk(json!({ "role": "assistant", "content": "" }), None).to_string()];
    let chunks = stream::unfold((events, first, false), move |(mut events, mut ready, mut over)| {
        let chunk = chunk.clone();
        async move {
            if ready.is_empty() {
                if over {
                    return None;
                }
                match events.recv().await {
                    Some(Event::Text(t)) => ready.push(chunk(json!({ "content": t }), None).to_string()),
                    Some(Event::Done(finish, usage)) => {
                        ready.push(chunk(json!({}), Some(reason(finish))).to_string());
                        if include_usage {
                            let mut last = chunk(json!({}), None);
                            last["choices"] = json!([]);
                            last["usage"] = usage_json(usage);
                            ready.push(last.to_string());
                        }
                        ready.push("[DONE]".into());
                        over = true;
                    }
                    None => {
                        ready.push(json!({ "error": { "message": "the engine stopped", "type": "server_error" } }).to_string());
                        over = true;
                    }
                }
            }
            let data = ready.remove(0);
            Some((Ok::<_, Infallible>(sse::Event::default().data(data)), (events, ready, over)))
        }
    });
    Ok(Sse::new(chunks).keep_alive(KeepAlive::default()).into_response())
}

async fn models(State(app): State<App>) -> Json<Value> {
    Json(json!({ "object": "list", "data": [{ "id": &*app.model_name, "object": "model", "owned_by": "local" }] }))
}

async fn health(State(app): State<App>) -> StatusCode {
    if app.engine.is_running() { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE }
}

/// Numbers for Prometheus.
async fn metrics(State(app): State<App>) -> impl IntoResponse {
    let s = &app.engine.stats;
    let mut out = String::new();
    let mut add = |name: &str, kind: &str, help: &str, values: &[(&str, &AtomicU64)]| {
        let _ = writeln!(out, "# HELP kural_{name} {help}\n# TYPE kural_{name} {kind}");
        for (label, v) in values {
            let _ = writeln!(out, "kural_{name}{label} {}", v.load(Relaxed));
        }
    };
    add("requests_active", "gauge", "Answers being written now.", &[("", &s.active)]);
    add("requests_queued", "gauge", "Requests waiting to start.", &[("", &s.queued)]);
    add("prefix_cache_bytes", "gauge", "Memory used by remembered prompts.", &[("", &s.prefix_bytes)]);
    add("steps_total", "counter", "Model passes.", &[("", &s.steps)]);
    add(
        "requests_total",
        "counter",
        "Requests by how they ended.",
        &[("{result=\"finished\"}", &s.finished), ("{result=\"cancelled\"}", &s.cancelled), ("{result=\"refused\"}", &s.refused)],
    );
    add(
        "tokens_total",
        "counter",
        "Tokens by kind. Cached prompt tokens are also counted as prompt.",
        &[
            ("{kind=\"prompt\"}", &s.prompt_tokens),
            ("{kind=\"prompt_cached\"}", &s.cached_tokens),
            ("{kind=\"generated\"}", &s.generated_tokens),
        ],
    );
    let name = "kural_first_token_seconds";
    let _ = writeln!(out, "# HELP {name} Time from request to first token.\n# TYPE {name} histogram");
    let mut sum = 0;
    for (le, count) in FIRST_TOKEN_BUCKETS.iter().zip(&s.first_token) {
        sum += count.load(Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"{le}\"}} {sum}");
    }
    let count = s.first_token_count.load(Relaxed);
    let _ = writeln!(
        out,
        "{name}_bucket{{le=\"+Inf\"}} {count}\n{name}_sum {}\n{name}_count {count}",
        s.first_token_micros.load(Relaxed) as f64 / 1e6
    );
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], out)
}
