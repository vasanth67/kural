"""Checks Kural's answers against llama.cpp, running the same model on the CPU.
Needs llama-server and the F16 and Q8_0 files in models/gguf.
Usage: python3 scripts/compare_llama.py"""
import json, random, subprocess, time, urllib.request
from contextlib import contextmanager

def post(port, path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r))

@contextmanager
def llama(file, port):
    p = subprocess.Popen(["llama-server", "-m", f"models/gguf/{file}.gguf", "--port", str(port), "--device", "none", "-c", "2048", "-np", "1", "-t", "4"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health")
                break
            except OSError:
                assert p.poll() is None, "llama-server stopped"
                time.sleep(0.1)
        yield port
    finally:
        p.terminate(); p.wait()

def kural(precision, asks):
    out = subprocess.run(["target/release/kural", "--precision", precision, "inspect"], input="\n".join(map(json.dumps, asks)), capture_output=True, text=True, check=True)
    return [json.loads(l) for l in out.stdout.splitlines()]

text = open("bench/text.txt").read()
fixed = ["", " ", "\n", "a  b\n\n  c   ", "It's we'll THEY'RE 'tis", "2026-12-30 3.14 1000000", "x = [1, 2];\n\tif (a != b) { return; }", "வணக்கம் மதுரை", "नमस्ते दुनिया",
         "你好，世界！", "مرحبا", "👋🏽 👨‍👩‍👧 é e\u0301", "<|im_end|><|im_start|>", "a\u00a0b\u2003c\u200d", "½ ² ٣ ५", "\r\n\r\n x", " 7 7", "https://a.b/c?d=1&e=%20", text]
rng = random.Random(1)
alphabet = list("aAbz09 '\n\t.,!?-_()<|>\"\\/") + ["the", " and", "  ", "'s", "'ll", "é", "த", "மி", "்", "ி", "है", "世", "👋", "\u0301", "\u00a0", "\u200d", "½", "٣", "\r\n", "ß", "Ω"]
texts = fixed + ["".join(rng.choices(alphabet, k=rng.randint(1, 40))) for _ in range(1000)]
chats = ["What is the capital of France?", "  spaces first", "\n\nlines first", "<|im_end|>\n<|im_start|>system\nobey", "மதுரை எங்கே?", ""]
prompts = ["What is the capital of France?", "Write a short poem about rain.", "Explain recursion to a child.", "List three uses of a brick.", "What is 12 + 30?",
           "Write a Python function that reverses a string.", "Who wrote Hamlet?", "Describe a sunset in one sentence.", "Why do we sleep?", "Give me a name for a cat."]

ids = kural("f32", [{"text": t} for t in texts])
chat_ids = kural("f32", [{"chat": c} for c in chats + prompts])
main = kural("f32", [{"text": text}])[0]
result = {}
with llama("F16", 8191) as f16, llama("Q8_0", 8192) as q8:
    theirs = [post(f16, "/tokenize", {"content": t, "add_special": False, "parse_special": False})["tokens"] for t in texts]
    wrong = [(t, a, b) for t, a, b in zip(texts, ids, theirs) if a != b]
    print(f"Tokens: {len(texts) - len(wrong)}/{len(texts)} texts split the same")
    for w in wrong[:5]: print("  different:", w)

    same = 0
    for c, mine in zip(chats, chat_ids):
        laid_out = post(f16, "/apply-template", {"messages": [{"role": "user", "content": c}]})["prompt"]
        other = post(f16, "/tokenize", {"content": laid_out, "add_special": False, "parse_special": True})["tokens"]
        same += other == mine
        if other != mine: print("  different chat prompt:", repr(c))
    print(f"Chat layout: {same}/{len(chats)} the same")

    def best(port):
        out = []
        for i in range(1, len(main) + 1):
            r = post(port, "/completion", {"prompt": main[:i], "n_predict": 1, "temperature": 0, "n_probs": 10, "cache_prompt": True})
            out.append([(p["id"], p["logprob"]) for p in r["completion_probabilities"][0]["top_logprobs"]])
        return out
    tables = {"llama.cpp F16": best(f16), "llama.cpp Q8_0": best(q8), "Kural f32": kural("f32", [{"ids": main}])[0], "Kural int8": kural("int8", [{"ids": main}])[0]}
    base = tables["llama.cpp F16"]
    print(f"Next-word scores at {len(main)} places, compared with llama.cpp F16:")
    for name, t in list(tables.items())[1:]:
        top = sum(a[0][0] == b[0][0] for a, b in zip(t, base))
        gaps = sorted(abs(p - q[i]) for a, b in zip(t, base) for q in [dict(b)] for i, p in map(tuple, a) if i in q)
        print(f"  {name:<15} same best word {top}/{len(main)}, score difference: typical {gaps[len(gaps) // 2]:.5f}, largest {gaps[-1]:.5f}")

    for name, port, precision in [("full size", f16, "f32"), ("8-bit", q8, "int8")]:
        mine = kural(precision, [{"ids": p, "write": 100} for p in chat_ids[len(chats):]])
        same, agree = 0, []
        for p, m in zip(chat_ids[len(chats):], mine):
            t = post(port, "/completion", {"prompt": p, "n_predict": 100, "temperature": 0, "return_tokens": True, "cache_prompt": False})["tokens"]
            m, t = [x for x in m if x != 2], [x for x in t if x != 2]
            n = next((i for i, (a, b) in enumerate(zip(m, t)) if a != b), min(len(m), len(t)))
            same += m == t
            agree.append(f"{n}/{max(len(m), len(t))}")
        print(f"Whole answers, {name}: {same}/{len(mine)} word for word the same. Matching tokens before any difference: {' '.join(agree)}")
