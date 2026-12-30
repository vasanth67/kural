use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use kural::{
    chat::{self, Message},
    engine::{Engine, Event, Options, Request, collect, random_seed},
    math,
    model::{Model, Precision, Row},
    reference::Reference,
    sample::{Sampling, argmax},
    server::{App, router},
    tokenizer::Tokenizer,
};
use serde_json::json;
use std::{
    io::{BufRead, Write},
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

#[derive(Parser)]
#[command(version, about = "A language model engine written from scratch in Rust")]
struct Cli {
    /// Folder with config.json, tokenizer.json and model.safetensors
    #[arg(long, global = true, env = "KURAL_MODEL", default_value = "models/smollm2-135m")]
    model: PathBuf,
    #[arg(long, global = true, value_enum, default_value = "int8")]
    precision: Kind,
    /// CPU threads (default: up to 8)
    #[arg(long, global = true, env = "KURAL_THREADS")]
    threads: Option<usize>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Kind {
    F32,
    Int8,
}

#[derive(Subcommand)]
enum Command {
    /// Chat in the terminal
    Chat,
    /// Start the web page and API
    Serve {
        #[arg(long, env = "KURAL_LISTEN", default_value = "127.0.0.1:8080")]
        listen: SocketAddr,
        /// Answers written at the same time
        #[arg(long, env = "KURAL_MAX_ACTIVE", default_value_t = 16)]
        max_active: usize,
        /// Requests that may wait before new ones get "busy"
        #[arg(long, env = "KURAL_MAX_QUEUE", default_value_t = 64)]
        max_queue: usize,
        /// Longest conversation in tokens. Lower uses less memory
        #[arg(long, env = "KURAL_CONTEXT", default_value_t = 8192)]
        context: usize,
        /// Memory for remembered prompts, in MB
        #[arg(long, env = "KURAL_PREFIX_CACHE_MB", default_value_t = 256)]
        prefix_cache_mb: usize,
    },
    /// Measure speed, alone and with many users
    Bench {
        /// Only the model: read 512 tokens, then write 128 (like llama-bench)
        #[arg(long)]
        raw: bool,
    },
    /// Measure how well a text is predicted, in f32 and int8
    Eval { file: PathBuf },
    /// For scripts/compare_llama.py: reads JSON lines, writes JSON lines.
    /// {"text"} gives token ids, {"chat"} a chat prompt's ids, {"ids"} the 10
    /// best next tokens after every position, {"ids", "write": n} n greedy tokens
    Inspect,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let threads = cli.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).min(8));
    let precision = match cli.precision {
        Kind::F32 => Precision::F32,
        Kind::Int8 => Precision::Int8,
    };
    let tok = Arc::new(Tokenizer::load(&cli.model)?);
    let end = tok.special("<|im_end|>")?;
    let start = |options| Ok::<_, anyhow::Error>(Engine::start(Model::load(&cli.model, precision, threads)?, tok.clone(), end, options));
    match cli.command {
        Command::Chat => {
            let engine = start(Options::default())?;
            let mut messages = Vec::new();
            loop {
                print!("\nyou> ");
                std::io::stdout().flush()?;
                let mut line = String::new();
                if std::io::stdin().lock().read_line(&mut line)? == 0 {
                    return Ok(());
                }
                if line.trim().is_empty() {
                    continue;
                }
                messages.push(Message { role: "user".into(), content: line.trim().into() });
                let sampling = Sampling { temperature: 0.7, top_p: 0.95, seed: random_seed() };
                let request = Request { prompt: chat::prompt(&tok, &messages)?, max_tokens: 1024, sampling, stop: vec![], grammar: None };
                let mut events = engine.submit(request).map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let mut answer = String::new();
                while let Some(Event::Text(t)) = events.blocking_recv() {
                    print!("{t}");
                    std::io::stdout().flush()?;
                    answer += &t;
                }
                println!();
                messages.push(Message { role: "assistant".into(), content: answer });
            }
        }
        Command::Serve { listen, max_active, max_queue, context, prefix_cache_mb } => {
            ensure!(max_active > 0 && max_queue > 0 && context > 1, "limits must be at least 1, and context at least 2");
            let options = Options { max_active, max_queue, context, prefix_cache: prefix_cache_mb << 20, ..Default::default() };
            let model = Model::load(&cli.model, precision, threads)?;
            println!("{threads} threads, up to {} MB for weights and conversations", options.most_memory(&model) >> 20);
            let engine = Engine::start(model, tok.clone(), end, options);
            let name = cli.model.file_name().context("model folder has no name")?.to_string_lossy().into_owned();
            tokio::runtime::Runtime::new()?.block_on(async {
                let listener = tokio::net::TcpListener::bind(listen).await?;
                println!("Kural is ready on http://{listen}");
                axum::serve(listener, router(App { engine, model_name: name.into() })).with_graceful_shutdown(stop_signal()).await?;
                Ok(())
            })
        }
        Command::Bench { raw: true } => {
            let mut model = Model::load(&cli.model, precision, threads)?;
            let rows: Vec<Row> = (0..512).map(|i| Row { text: 0, token: 1000 + i * 37 % 20_000, want_logits: i == 511 }).collect();
            let (mut read, mut write) = (Vec::new(), Vec::new());
            for _ in 0..6 {
                let mut cache = model.new_cache();
                let begin = Instant::now();
                rows.chunks(256).for_each(|r| drop(model.forward(&mut [&mut cache], r)));
                read.push(512.0 / begin.elapsed().as_secs_f64());
                let mut cache = model.new_cache();
                let begin = Instant::now();
                rows[..128].iter().for_each(|r| drop(model.forward(&mut [&mut cache], &[Row { want_logits: true, ..*r }])));
                write.push(128.0 / begin.elapsed().as_secs_f64());
            }
            // The first round only warms up.
            let mean = |v: &[f64]| v[1..].iter().sum::<f64>() / (v.len() - 1) as f64;
            println!("{threads} threads: read {:.0} tokens/s, write {:.0} tokens/s", mean(&read), mean(&write));
            Ok(())
        }
        Command::Bench { raw: false } => bench(&tok, || start(Options { max_active: 64, prefix_cache: 0, ..Default::default() })),
        Command::Inspect => {
            let mut model = Model::load(&cli.model, precision, threads)?;
            for line in std::io::stdin().lock().lines() {
                let ask: serde_json::Value = serde_json::from_str(&line?)?;
                if let Some(text) = ask["text"].as_str() {
                    println!("{}", json!(tok.encode(text)));
                    continue;
                }
                if let Some(text) = ask["chat"].as_str() {
                    let message = Message { role: "user".into(), content: text.into() };
                    println!("{}", json!(chat::prompt(&tok, &[message])?));
                    continue;
                }
                let ids: Vec<u32> = serde_json::from_value(ask["ids"].clone())?;
                ensure!(!ids.is_empty(), "ids must not be empty");
                let (mut cache, v) = (model.new_cache(), model.cfg.vocab_size);
                let write = ask["write"].as_u64();
                let last = ids.len() - 1;
                let rows: Vec<Row> =
                    ids.iter().enumerate().map(|(i, &token)| Row { text: 0, token, want_logits: write.is_none() || i == last }).collect();
                let mut scores = model.forward(&mut [&mut cache], &rows);
                if let Some(n) = write {
                    let mut out = Vec::new();
                    for _ in 0..n {
                        let token = argmax(&scores);
                        out.push(token);
                        if token == end {
                            break;
                        }
                        scores = model.forward(&mut [&mut cache], &[Row { text: 0, token, want_logits: true }]);
                    }
                    println!("{}", json!(out));
                    continue;
                }
                let best = scores.chunks_exact(v).map(|l| {
                    let max = math::max(l);
                    let total = l.iter().map(|&x| math::exp(x - max) as f64).sum::<f64>().ln();
                    let mut order: Vec<u32> = (0..v as u32).collect();
                    order.select_nth_unstable_by(10, |&a, &b| l[b as usize].total_cmp(&l[a as usize]));
                    order.truncate(10);
                    order.sort_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]));
                    order.into_iter().map(|i| (i, (l[i as usize] - max) as f64 - total)).collect::<Vec<_>>()
                });
                println!("{}", json!(best.collect::<Vec<_>>()));
            }
            Ok(())
        }
        Command::Eval { file } => {
            let ids = tok.encode(&std::fs::read_to_string(&file)?);
            ensure!(ids.len() > 1, "text is too short");
            let loss = |logits: &[f32], next: u32| {
                let max = logits.iter().copied().fold(f32::MIN, f32::max);
                let total: f64 = logits.iter().map(|&l| math::exp(l - max) as f64).sum();
                total.ln() - (logits[next as usize] - max) as f64
            };
            let report = |name: &str, losses: Vec<f64>| {
                let mean = losses.iter().sum::<f64>() / losses.len() as f64;
                println!("{name:<10} perplexity {:.3} over {} tokens", mean.exp(), losses.len());
            };
            for (name, p) in [("f32", Precision::F32), ("int8", Precision::Int8)] {
                let mut model = Model::load(&cli.model, p, threads)?;
                let (mut losses, v) = (Vec::new(), model.cfg.vocab_size);
                for part in ids.chunks(512).filter(|p| p.len() > 1) {
                    let mut cache = model.new_cache();
                    let rows: Vec<Row> = part.iter().map(|&token| Row { text: 0, token, want_logits: true }).collect();
                    let logits: Vec<f32> = rows.chunks(64).flat_map(|r| model.forward(&mut [&mut cache], r)).collect();
                    losses.extend(logits.chunks_exact(v).zip(&part[1..]).map(|(l, &next)| loss(l, next)));
                }
                report(&format!("{name} ({} MB)", model.weight_bytes() / 1_000_000), losses);
            }
            // The plain version is slow, so it only checks the beginning.
            let first = &ids[..ids.len().min(96)];
            let logits = Reference::load(&cli.model)?.logits(first);
            report("reference, first part", logits.iter().zip(&first[1..]).map(|(l, &n)| loss(l, n)).collect());
            Ok(())
        }
    }
}

async fn stop_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("install signal handler");
    tokio::select! {
        _ = term.recv() => {}
        _ = tokio::signal::ctrl_c() => {}
    }
}

fn bench(tok: &Tokenizer, start: impl Fn() -> Result<Engine>) -> Result<()> {
    let ask = |i: usize| {
        let messages =
            [Message { role: "user".into(), content: format!("Story number {i}: write a long story about a lighthouse keeper.") }];
        let sampling = Sampling { temperature: 0.7, top_p: 0.95, seed: i as u64 };
        Ok::<_, anyhow::Error>(Request { prompt: chat::prompt(tok, &messages)?, max_tokens: 150, sampling, stop: vec![], grammar: None })
    };
    println!("{:>6} {:>12} {:>14} {:>16}", "users", "tokens/s", "each user", "slowest first");
    for users in [1, 2, 4, 8, 16, 32] {
        let engine = start()?;
        collect(engine.submit(ask(999)?).map_err(|e| anyhow::anyhow!("{e:?}"))?); // Warm up.
        let begin = Instant::now();
        let events = (0..users).map(|i| engine.submit(ask(i)?).map_err(|e| anyhow::anyhow!("{e:?}"))).collect::<Result<Vec<_>>>()?;
        let readers: Vec<_> = events
            .into_iter()
            .map(|mut e| {
                std::thread::spawn(move || {
                    let mut first = None;
                    loop {
                        match e.blocking_recv().expect("engine is running") {
                            Event::Text(_) => drop(first.get_or_insert_with(|| begin.elapsed())),
                            Event::Done(_, u) => return (first.unwrap_or_default(), begin.elapsed(), u.generated),
                        }
                    }
                })
            })
            .collect();
        let results: Vec<_> = readers.into_iter().map(|r| r.join().expect("reader finished")).collect();
        let total: usize = results.iter().map(|r| r.2).sum();
        let each: f32 = results.iter().map(|r| r.2 as f32 / (r.1 - r.0).as_secs_f32()).sum::<f32>() / users as f32;
        let slowest = results.iter().map(|r| r.0).max().unwrap_or_default();
        println!(
            "{users:>6} {:>12.0} {each:>14.0} {:>13.0} ms",
            total as f32 / begin.elapsed().as_secs_f32(),
            slowest.as_secs_f32() * 1000.0
        );
    }
    Ok(())
}
