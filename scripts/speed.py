"""Compares serving speed: the same questions, over HTTP, to both servers.
Usage: python3 scripts/speed.py"""
import json, os, statistics, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SERVERS = {
    "Kural": ["target/release/kural", "serve", "--listen", "127.0.0.1:8193", "--max-active", "16"],
    "llama.cpp": ["llama-server", "-m", "models/gguf/Q8_0.gguf", "--port", "8193", "--device", "none", "-np", "16", "-c", "16384", "-t", "8"],
}

def ask(i):
    body = {"messages": [{"role": "user", "content": f"Story number {i}: write a long story about a lighthouse keeper."}], "max_tokens": 150, "temperature": 0.7, "top_p": 0.95, "seed": i}
    r = urllib.request.Request("http://127.0.0.1:8193/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r))["usage"]["completion_tokens"]

results = {}
for round in range(3):
    for name, command in SERVERS.items():
        p = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while True:
                try:
                    urllib.request.urlopen("http://127.0.0.1:8193/health"); break
                except OSError:
                    assert p.poll() is None, name + " stopped"
                    time.sleep(0.1)
            ask(999)
            for users in (1, 4, 16):
                with ThreadPoolExecutor(users) as pool:
                    begin = time.perf_counter()
                    tokens = sum(pool.map(ask, range(users * 3)))
                    results.setdefault((name, users), []).append(tokens / (time.perf_counter() - begin))
            memory = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(p.pid)])) // 1000
            results.setdefault((name, "MB"), []).append(memory)
        finally:
            p.terminate(); p.wait()
for (name, users), v in sorted(results.items(), key=lambda r: str(r[0][1])):
    what = "memory, MB" if users == "MB" else f"{users} users, tokens/s"
    print(f"{what:<20} {name:<10} {statistics.median(v):6.0f}   (runs: {', '.join(f'{x:.0f}' for x in v)})")
