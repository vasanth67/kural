"""Sends waves of requests for a minute, to watch on /dashboard.
Usage: python3 scripts/load.py http://127.0.0.1:8080"""
import json, sys, threading, time, urllib.request

def ask(i):
    body = {"messages": [{"role": "user", "content": f"Question {i}: tell me a story about the sea."}], "max_tokens": 200}
    try:
        urllib.request.urlopen(urllib.request.Request(sys.argv[1] + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})).read()
    except OSError:
        pass  # 429: the queue is full, which is part of the show.

i = 0
for wave in (1, 2, 4, 8, 16, 30, 8, 2):
    end = time.time() + 7
    while time.time() < end:
        while threading.active_count() - 1 < wave:
            threading.Thread(target=ask, args=(i,), daemon=True).start(); i += 1
        time.sleep(0.02)
