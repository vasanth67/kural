"""Worst case for memory: many conversations that all fill their whole context.
Usage: python3 scripts/stress.py http://127.0.0.1:8080 [users]"""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

users = int(sys.argv[2]) if len(sys.argv) > 2 else 8

def ask(i):
    # An endless list of numbers can't end early, so it fills the context.
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 100000}
    body = {"messages": [{"role": "user", "content": f"Person {i}. " + f"word{i} " * 600}], "max_tokens": 100000, "seed": i,
            "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": schema}}}
    r = urllib.request.Request(sys.argv[1] + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r))["usage"]["total_tokens"]

begin = time.time()
with ThreadPoolExecutor(users) as pool:
    totals = list(pool.map(ask, range(users)))
print(f"{users} conversations of {min(totals)} to {max(totals)} tokens finished in {time.time() - begin:.0f} s")
