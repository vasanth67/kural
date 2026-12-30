# Kural

A language model engine written from scratch in Rust. It loads a real model
([SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)), runs it on the CPU and serves it to many
users through an OpenAI-style API. The tokenizer, the transformer, the 8-bit maths, the scheduler and the JSON rules are
all in this repository, with no machine learning library.

*Kural* means "voice" in Tamil. Built with an AI coding assistant (Claude).

## Results

Measured on an Apple M4 laptop (16 GB, 8 CPU threads).

| What | Before | After |
|---|---|---|
| Writing speed, one user | 0.5 tokens/s (plain version, no cache) | about 520 tokens/s |
| Writing speed, 16 users together | 520 tokens/s if served one by one | about 1,500 tokens/s |
| Model size in memory | 537 MB (32-bit) | 142 MB (8-bit) |
| Prediction quality (perplexity, lower is better) | 20.58 (32-bit) | 20.75 (8-bit) |
| Correct JSON for a given schema, 60 requests | 2 (only asked in the prompt) | 60 (an answer can still be cut off by the length limit) |
| First word after a 977-token prompt | 696 ms (new) | 17 ms (same beginning seen before) |

The quality text is short (450 tokens, `bench/text.txt`), so treat that row as a check, not a benchmark.
Speeds drop by roughly a quarter once the laptop is hot.

![The dashboard while 1, 2, 4, 8, 16 and then 30 users ask questions](docs/dashboard.jpg)

## Compared with llama.cpp

llama.cpp build 10090, same model, both on the CPU only. To repeat it, put `F16.gguf` and
`Q8_0.gguf` versions of the model in `models/gguf` and run `scripts/compare_llama.py` and `scripts/speed.py`.

**Answers.** Both split 1,019 test texts into exactly the same tokens. With full-size weights, 10 of 10 answers were word
for word the same. At 451 places in a text, the best next word matched llama.cpp's 16-bit scores this often:

| | Same best word | Typical score difference | Largest |
|---|---|---|---|
| Kural, 32-bit | 446 | 0.006 | 0.09 |
| Kural, 8-bit | 429 | 0.080 | 1.58 |
| llama.cpp, 8-bit (Q8_0) | 430 | 0.066 | 0.66 |

**Speed**, in tokens/s, for 8-bit weights. Kural shares one scale between 64 numbers and llama.cpp between 32, so Kural
does less work but its worst errors are larger. The last column is Kural rebuilt with 32 (`BLOCK` in `math.rs`), which
gives the same error sizes as llama.cpp and is the fair comparison.

| Serving over HTTP | llama.cpp, 8 threads | Kural | llama.cpp, 6 threads | Kural, equal accuracy |
|---|---|---|---|---|
| 1 user | 372 | 532 | 370 | 441 |
| 4 users | 935 | 1,202 | 850 | 976 |
| 16 users | 1,445 | 1,484 | **1,202** | 1,137 |
| Total memory | 901 MB | 1,106 MB | 892 MB | 1,128 MB |

Each pair of columns was measured in turns, 3 runs each; the second pair ran on a hotter laptop, so compare only within a
pair. Later changes to how memory is reserved are not in these numbers. For reading long prompts at equal accuracy, llama.cpp and Kural were level at 10 threads (about 1,870 tokens/s).

What this does and doesn't show: on this one laptop, with this one very small model, Kural keeps up with llama.cpp on the
CPU. llama.cpp reads prompts more than 4 times faster on the GPU (8,592 tokens/s), supports hundreds of models and many
kinds of hardware, and its overheads matter less on larger models. A newer version than the one tested exists.

## Try it

```sh
mkdir -p models/smollm2-135m
for f in config.json tokenizer.json model.safetensors; do
  curl -L -o models/smollm2-135m/$f https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/$f
done                                   # 271 MB
cargo run --release -- serve           # chat, /dashboard and API on http://127.0.0.1:8080
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Describe a student."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "student", "schema": {
    "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}}}
}'
```

Other commands: `chat` (in the terminal), `bench` (speed) and `eval FILE` (quality).

## Docker and Kubernetes

```sh
docker build -t kural . && docker run --rm -p 127.0.0.1:8080:8080 kural
./scripts/k8s-up.sh                    # needs kind and kubectl; http://127.0.0.1:8090
```

The image is 225 MB compressed, including the model, whose files are pinned by checksum. It has no shell, runs as a normal
user with a read-only disk, and on Kubernetes it may not open any connections of its own.

`scripts/k8s_test.py` changes the cluster while people ask questions, and checks every answer against the right one. One
run on a single-machine cluster:

| While | Requests | Failed |
|---|---|---|
| Replacing every pod with a new one | 131 | 0 |
| Killing one pod without warning | 143 | 6, the ones it was answering |
| 24 users arrive at once; a third pod is ready after 31 s | 636 | 0 |

Memory is limited by design: 8 conversations that each filled their whole 2,048 tokens used 1.04 GB of a pod's 1.5 GB.
`scripts/stress.py` repeats that. The limits are `KURAL_MAX_ACTIVE`, `KURAL_CONTEXT`, `KURAL_PREFIX_CACHE_MB`,
`KURAL_MAX_QUEUE` and `KURAL_THREADS`.

## How it works

```
request -> tokenizer -> queue -> scheduler -> model -> sampler -> text, sent word by word
                                    ^            |        ^
                                    +-- caches --+     JSON rules
```

- **KV cache** (`model.rs`). Each token is processed once and its keys and values are kept, instead of re-reading the
  whole text for every new word.
- **8-bit weights** (`math.rs`). Every 64 numbers share one scale. ARM's SDOT instruction multiplies 16 pairs at once.
  Four rows are stored woven together, so the loop reads memory in a straight line.
- **Thread pool** (`pool.rs`). One token needs about 150 parallel steps of a few microseconds. Workers wait actively for
  a moment before sleeping, because waking a thread costs more than a step.
- **Continuous batching** (`engine.rs`). All active answers move forward together and new requests join at the next step.
  Long prompts are read in slices, so they can't freeze other users.
- **Prefix reuse** (`engine.rs`). If a prompt starts like an earlier one, that part is copied instead of recomputed.
- **JSON rules** (`grammar.rs`). Before each token is picked, every token that would break the JSON or its schema is
  blocked. Rules it can't enforce, such as `pattern`, are refused.

## Tests

`cargo test --release` needs no download: it builds a tiny random model.

- `reference.rs` is the model written in the plainest way. The fast one must give the same scores.
- Answers must be identical whether a request runs alone or shares the engine.
- Random tokens are picked under the JSON rules 400 times, and everything that finishes must parse and fit the schema.
- Damaged model files must give errors, not crashes.

With the model downloaded, `cargo test --release -- --include-ignored` also checks the real weights.
`scripts/measure.py` repeats the JSON and prompt reuse measurements, and `scripts/load.py` sends waves of users to watch on
the dashboard. `/metrics` can also be read by Prometheus. CI runs the tests on ARM and x86, builds the image and asks it a
question.

## Limits

- Only Llama-style models with shared input and output weights. No GPU.
- The fast 8-bit code is for ARM. x86 uses a plain, slower version, which is tested in CI, but its speed hasn't been measured.
- JSON that hits the token limit is cut off, so check `finish_reason`.
- With JSON rules the shape is guaranteed, not the facts. This is a very small model and it often gets facts wrong.
- Kubernetes doesn't retry a lost answer. If a pod crashes, its users must ask again.
- No login or rate limits per user. It listens only on your own machine by default.
