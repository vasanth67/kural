//! Serves many conversations with one model.
//!
//! A simple server answers one person at a time. This one runs in steps: each
//! step moves every active answer forward by one token, and new requests join
//! at the next step instead of waiting for the others to finish.

use crate::{
    grammar::{Grammar, Guide, TokenTable},
    model::{Cache, Model, Row},
    sample::{Sampler, Sampling},
    tokenizer::{TextStream, Tokenizer},
};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct Options {
    /// Answers written at the same time.
    pub max_active: usize,
    /// Requests allowed to wait before new ones are refused.
    pub max_queue: usize,
    /// Prompt tokens read per step while others are waiting for their next
    /// word. Smaller keeps answers smooth; larger starts new ones sooner.
    pub prompt_chunk: usize,
    /// Memory for remembered prompts, in bytes.
    pub prefix_cache: usize,
    /// Longest conversation, in tokens. The model has its own limit too.
    pub context: usize,
}

impl Options {
    /// The most memory the engine can use for weights and conversations.
    pub fn most_memory(&self, model: &Model) -> usize {
        let context = self.context.min(model.cfg.max_position_embeddings);
        // One more conversation, for the one being moved to the prefix cache.
        model.weight_bytes() + (self.max_active + 1) * context * model.cache_bytes_per_token() + self.prefix_cache
    }
}

impl Default for Options {
    fn default() -> Self {
        Self { max_active: 16, max_queue: 64, prompt_chunk: 64, prefix_cache: 256 << 20, context: usize::MAX }
    }
}

pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub stop: Vec<String>,
    pub grammar: Option<Arc<Grammar>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its answer, or a stop text appeared.
    Stop,
    /// It ran out of room.
    Length,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt: usize,
    /// Prompt tokens reused from earlier work.
    pub cached: usize,
    pub generated: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Text(String),
    Done(Finish, Usage),
}

#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    Busy,
    TooLong { limit: usize },
    Empty,
    Stopped,
}

pub const FIRST_TOKEN_BUCKETS: [f64; 10] = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 10.0];

#[derive(Default)]
pub struct Stats {
    pub active: AtomicU64,
    pub queued: AtomicU64,
    pub started: AtomicU64,
    pub finished: AtomicU64,
    pub cancelled: AtomicU64,
    pub refused: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub generated_tokens: AtomicU64,
    pub steps: AtomicU64,
    pub prefix_bytes: AtomicU64,
    /// Time to first token: counts per bucket, then total count and microseconds.
    pub first_token: [AtomicU64; FIRST_TOKEN_BUCKETS.len()],
    pub first_token_count: AtomicU64,
    pub first_token_micros: AtomicU64,
}

struct Job {
    request: Request,
    events: mpsc::UnboundedSender<Event>,
    arrived: Instant,
}

/// Cheap to clone; all clones talk to the same engine thread.
#[derive(Clone)]
pub struct Engine {
    jobs: mpsc::Sender<Job>,
    pub stats: Arc<Stats>,
    pub tokenizer: Arc<Tokenizer>,
    pub context: usize,
}

impl Engine {
    pub fn start(model: Model, tokenizer: Arc<Tokenizer>, end: u32, options: Options) -> Self {
        let (jobs, inbox) = mpsc::channel(options.max_queue.max(1));
        let stats = Arc::new(Stats::default());
        let engine = Self {
            jobs,
            stats: stats.clone(),
            tokenizer: tokenizer.clone(),
            context: options.context.min(model.cfg.max_position_embeddings),
        };
        let table = TokenTable::new(&tokenizer);
        let worker = Worker { model, tok: tokenizer, table, end, options, stats, inbox, active: Vec::new(), prefixes: VecDeque::new() };
        std::thread::Builder::new().name("engine".into()).spawn(move || worker.run()).expect("start engine thread");
        engine
    }

    /// Queues a request. Dropping the receiver cancels it.
    pub fn submit(&self, mut request: Request) -> Result<mpsc::UnboundedReceiver<Event>, Refused> {
        if request.prompt.is_empty() || request.max_tokens == 0 {
            return Err(Refused::Empty);
        }
        if request.prompt.len() >= self.context {
            return Err(Refused::TooLong { limit: self.context });
        }
        request.max_tokens = request.max_tokens.min(self.context - request.prompt.len());
        let (events, receiver) = mpsc::unbounded_channel();
        self.stats.queued.fetch_add(1, Relaxed);
        self.jobs.try_send(Job { request, events, arrived: Instant::now() }).map_err(|e| {
            self.stats.queued.fetch_sub(1, Relaxed);
            self.stats.refused.fetch_add(1, Relaxed);
            match e {
                mpsc::error::TrySendError::Full(_) => Refused::Busy,
                mpsc::error::TrySendError::Closed(_) => Refused::Stopped,
            }
        })?;
        Ok(receiver)
    }

    pub fn is_running(&self) -> bool {
        !self.jobs.is_closed()
    }
}

struct Active {
    cache: Cache,
    /// The prompt, then everything written so far.
    tokens: Vec<u32>,
    job: Job,
    cached: usize,
    sampler: Sampler,
    guide: Option<Guide>,
    text: TextStream,
    /// Text held back because it might be the start of a stop text.
    held: String,
}

impl Active {
    fn generated(&self) -> usize {
        self.tokens.len() - self.job.request.prompt.len()
    }

    /// Sends new text, minus anything from a stop text on. True if one was hit.
    fn send(&mut self, text: &str, last: bool) -> bool {
        self.held.push_str(text);
        let stops = &self.job.request.stop;
        let hit = stops.iter().filter_map(|s| self.held.find(s.as_str())).min();
        let ready = hit.unwrap_or_else(|| {
            let could_start = |i: &usize| stops.iter().any(|s| s.starts_with(&self.held[*i..]));
            let held_from = if last { None } else { self.held.char_indices().map(|(i, _)| i).find(could_start) };
            held_from.unwrap_or(self.held.len())
        });
        if ready > 0 {
            let _ = self.job.events.send(Event::Text(self.held.drain(..ready).collect()));
        }
        hit.is_some()
    }
}

struct Worker {
    model: Model,
    tok: Arc<Tokenizer>,
    table: TokenTable,
    end: u32,
    options: Options,
    stats: Arc<Stats>,
    inbox: mpsc::Receiver<Job>,
    active: Vec<Active>,
    /// Work kept from finished answers, most recently used last.
    prefixes: VecDeque<(Vec<u32>, Cache)>,
}

/// Shorter shared beginnings aren't worth copying.
const MIN_PREFIX: usize = 8;

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl Worker {
    fn run(mut self) {
        loop {
            while self.active.len() < self.options.max_active {
                let job = if self.active.is_empty() {
                    let Some(job) = self.inbox.blocking_recv() else { return };
                    job
                } else {
                    let Ok(job) = self.inbox.try_recv() else { break };
                    job
                };
                self.admit(job);
            }
            self.step();
            self.stats.active.store(self.active.len() as u64, Relaxed);
        }
    }

    fn admit(&mut self, job: Job) {
        self.stats.queued.fetch_sub(1, Relaxed);
        if job.events.is_closed() {
            self.stats.cancelled.fetch_add(1, Relaxed);
            return; // The caller left while waiting.
        }
        self.stats.started.fetch_add(1, Relaxed);
        self.active.push(Active {
            cache: self.model.new_cache_with_room(job.request.prompt.len() + job.request.max_tokens),
            tokens: job.request.prompt.clone(),
            sampler: Sampler::new(job.request.sampling),
            guide: job.request.grammar.clone().map(Guide::new),
            cached: 0,
            text: TextStream::default(),
            held: String::new(),
            job,
        });
    }

    /// The best place to copy the beginning of prompt `i` from: another
    /// conversation that already computed it (often a shared system message).
    /// Returns (tokens saved, whether it's a finished answer, its index).
    fn best_prefix(&self, i: usize) -> (usize, bool, usize) {
        let prompt = &self.active[i].tokens;
        let limit = prompt.len() - 1; // The last token must run to get scores.
        let saved = self.prefixes.iter().enumerate().map(|(n, (t, _))| (common(t, prompt).min(limit), true, n));
        let live = self
            .active
            .iter()
            .enumerate()
            .filter(|(n, _)| *n != i)
            .map(|(n, a)| (common(&a.tokens[..a.cache.len()], prompt).min(limit), false, n));
        saved.chain(live).max().filter(|m| m.0 >= MIN_PREFIX).unwrap_or_default()
    }

    fn copy_prefix(&mut self, i: usize, (len, is_saved, n): (usize, bool, usize)) {
        if len == 0 {
            return;
        }
        let room = self.active[i].tokens.len() + self.active[i].job.request.max_tokens;
        let cache = if is_saved {
            let entry = self.prefixes.remove(n).expect("index is valid");
            let cache = entry.1.prefix(len, room);
            self.prefixes.push_back(entry);
            cache
        } else {
            self.active[n].cache.prefix(len, room)
        };
        self.active[i].cache = cache;
        self.active[i].cached = len;
        self.stats.cached_tokens.fetch_add(len as u64, Relaxed);
    }

    fn remember(&mut self, tokens: Vec<u32>, cache: Cache) {
        // Keep only what was used, not the room reserved for a longer answer.
        let cache = cache.prefix(cache.len(), 0);
        // Drop entries this one fully covers.
        self.prefixes.retain(|(t, _)| common(t, &tokens) < t.len());
        self.prefixes.push_back((tokens, cache));
        let size = |p: &VecDeque<(Vec<u32>, Cache)>| p.iter().map(|(_, c)| c.bytes()).sum::<usize>();
        while size(&self.prefixes) > self.options.prefix_cache {
            self.prefixes.pop_front();
        }
        self.stats.prefix_bytes.store(size(&self.prefixes) as u64, Relaxed);
    }

    fn step(&mut self) {
        // Everyone already writing gets one token. Waiting prompts share a
        // limited part of the step, so a long one can't freeze the others.
        let writing = self.active.iter().any(|a| a.generated() > 0);
        let mut room = if writing { self.options.prompt_chunk.max(1) } else { self.options.prompt_chunk.max(256) };
        let mut rows = Vec::new();
        let mut reading: Vec<usize> = Vec::new();
        for text in 0..self.active.len() {
            let a = &self.active[text];
            if a.generated() == 0 {
                if room == 0 {
                    continue;
                }
                if a.cache.is_empty() {
                    let best = self.best_prefix(text);
                    // If a prompt in this same step starts the same way, wait
                    // one step and copy its work instead of repeating it.
                    if reading.iter().any(|&r| common(&self.active[r].tokens, &a.tokens) >= best.0 + MIN_PREFIX) {
                        continue;
                    }
                    self.copy_prefix(text, best);
                }
                reading.push(text);
            }
            let a = &self.active[text];
            let waiting = &a.tokens[a.cache.len()..];
            let take = if a.generated() == 0 { waiting.len().min(room) } else { 1 };
            if a.generated() == 0 {
                room -= take;
            }
            rows.extend(waiting[..take].iter().enumerate().map(|(n, &token)| Row { text, token, want_logits: n + 1 == waiting.len() }));
        }
        let mut caches: Vec<&mut Cache> = self.active.iter_mut().map(|a| &mut a.cache).collect();
        let mut logits = self.model.forward(&mut caches, &rows);
        self.stats.steps.fetch_add(1, Relaxed);

        let vocab = self.model.cfg.vocab_size;
        let mut done = Vec::new();
        for (row, scores) in rows.iter().filter(|r| r.want_logits).zip(logits.chunks_exact_mut(vocab)) {
            if let Some(finish) = self.next_token(row.text, scores) {
                done.push((row.text, finish));
            }
        }
        // Also stop reading prompts whose caller has left.
        for (i, a) in self.active.iter().enumerate() {
            if a.job.events.is_closed() && !done.iter().any(|d| d.0 == i) {
                done.push((i, None));
            }
        }
        done.sort_unstable_by_key(|d| std::cmp::Reverse(d.0));
        for (i, finish) in done {
            let mut a = self.active.remove(i);
            match finish {
                Some(finish) => {
                    let usage = Usage { prompt: a.job.request.prompt.len(), cached: a.cached, generated: a.generated() };
                    // Counted first, so whoever gets the answer also finds it in the metrics.
                    self.stats.finished.fetch_add(1, Relaxed);
                    let _ = a.job.events.send(Event::Done(finish, usage));
                }
                None => {
                    self.stats.cancelled.fetch_add(1, Relaxed);
                }
            }
            a.tokens.truncate(a.cache.len());
            if !a.tokens.is_empty() {
                self.remember(a.tokens, a.cache);
            }
        }
    }

    /// Picks and sends one token. `Some(..)` means this answer is over;
    /// the inner `None` means its caller has left.
    fn next_token(&mut self, i: usize, scores: &mut [f32]) -> Option<Option<Finish>> {
        let a = &mut self.active[i];
        if let Some(g) = &mut a.guide {
            g.mask(scores, &self.table, &self.tok, self.end);
        }
        let token = a.sampler.pick(scores);
        if a.generated() == 0 {
            let waited = a.job.arrived.elapsed();
            if let Some(b) = FIRST_TOKEN_BUCKETS.iter().position(|&b| waited.as_secs_f64() <= b) {
                self.stats.first_token[b].fetch_add(1, Relaxed);
            }
            self.stats.first_token_count.fetch_add(1, Relaxed);
            self.stats.first_token_micros.fetch_add(waited.as_micros() as u64, Relaxed);
            self.stats.prompt_tokens.fetch_add(a.tokens.len() as u64, Relaxed);
        }
        a.tokens.push(token);
        self.stats.generated_tokens.fetch_add(1, Relaxed);
        if a.job.events.is_closed() {
            return Some(None);
        }
        if token == self.end {
            let rest = a.text.finish();
            a.send(&rest, true);
            return Some(Some(Finish::Stop));
        }
        let bytes = self.tok.token_bytes(token);
        if let Some(g) = &mut a.guide {
            g.accept(bytes);
        }
        let mut text = a.text.push(bytes);
        let json_done = a.guide.as_ref().is_some_and(|g| g.finished());
        let full = a.generated() >= a.job.request.max_tokens;
        if json_done || full {
            text += &a.text.finish();
        }
        if a.send(&text, json_done || full) || json_done {
            return Some(Some(Finish::Stop));
        }
        full.then_some(Some(Finish::Length))
    }
}

/// Waits for the whole answer. For tests, benchmarks and the command line.
pub fn collect(mut events: mpsc::UnboundedReceiver<Event>) -> Option<(String, Finish, Usage)> {
    let mut all = String::new();
    loop {
        match events.blocking_recv()? {
            Event::Text(t) => all.push_str(&t),
            Event::Done(finish, usage) => return Some((all, finish, usage)),
        }
    }
}

/// A default seed that differs between requests.
pub fn random_seed() -> u64 {
    static LAST: Mutex<u64> = Mutex::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut last = LAST.lock().unwrap();
    *last = last.wrapping_add(now | 1);
    *last
}
