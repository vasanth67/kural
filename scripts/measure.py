"""Measures JSON validity, prompt reuse and smoothness on a running server.
Usage: python3 scripts/measure.py http://127.0.0.1:8080"""
import json, statistics, sys, threading, time, urllib.request

URL = sys.argv[1] + "/v1/chat/completions"

def post(body):
    return urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"}))

def stream(body):
    """Times at which each piece of text arrived, and the final usage."""
    start, times, usage = time.perf_counter(), [], None
    for line in post(body | {"stream": True, "stream_options": {"include_usage": True}}):
        if line.startswith(b"data: {"):
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if d["choices"] and d["choices"][0]["delta"].get("content"):
                times.append(time.perf_counter() - start)
    return times, usage

# 1. The same 60 requests, with and without the rules.
schema = {"type": "object", "properties": {
    "name": {"type": "string"}, "age": {"type": "integer"},
    "department": {"enum": ["CSE", "AIDS", "ECE"]}, "skills": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}}}
names = ["Asha", "Kumar", "Priya", "Arun", "Divya", "Ravi"]

def fits(text):
    try:
        v = json.loads(text)
        return (list(v) == list(schema["properties"]) and type(v["name"]) is str and type(v["age"]) is int
                and v["department"] in ("CSE", "AIDS", "ECE") and 1 <= len(v["skills"]) <= 3 and all(type(s) is str for s in v["skills"]))
    except (ValueError, TypeError, KeyError):
        return False

for label, extra in [("asked nicely", {}), ("with rules", {"response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}})]:
    good = ended = 0
    begin = time.perf_counter()
    for i in range(60):
        ask = f"Reply with only a JSON object for a student named {names[i % 6]} with the fields name, age, department (CSE, AIDS or ECE) and skills (a list of up to 3 texts)."
        r = json.load(post({"messages": [{"role": "user", "content": ask}], "temperature": 0.7, "seed": i, "max_tokens": 300} | extra))["choices"][0]
        ended += r["finish_reason"] == "stop"
        good += fits(r["message"]["content"])
    print(f"JSON, {label}: {good}/60 correct, {ended}/60 finished in time, {(time.perf_counter() - begin) / 60 * 1000:.0f} ms each")

# 2. First word with a long shared system message, new and repeated.
rules = " ".join(f"Rule {i}: be polite, answer briefly and never share private details." for i in range(60))
def shared(i, fresh):
    system = (f"Desk {i}. " if fresh else "Desk A. ") + rules
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": f"Question {i}: when do you open?"}], "max_tokens": 5, "temperature": 0}
stream(shared(0, False))
for label, fresh in [("new", True), ("reused", False)]:
    runs = [stream(shared(i, fresh)) for i in range(1, 11)]
    print(f"First word, {label} prompt: {statistics.median(t[0] for t, _ in runs) * 1000:.0f} ms ({runs[0][1]['prompt_tokens']} tokens, {runs[-1][1]['prompt_tokens_details']['cached_tokens']} reused)")

# 3. Does someone's huge prompt freeze a person who is already reading?
result = {}
def reader():
    result["times"], _ = stream({"messages": [{"role": "user", "content": "Write a long story about a river."}], "max_tokens": 500, "temperature": 0.7, "seed": 1})
t = threading.Thread(target=reader); t.start(); time.sleep(0.2)
big = "x" + rules * 5
times, usage = stream({"messages": [{"role": "user", "content": big}], "max_tokens": 5, "temperature": 0})
t.join()
gaps = [b - a for a, b in zip(result["times"], result["times"][1:])]
print(f"While a {usage['prompt_tokens']}-token prompt was read ({times[0]:.2f} s): longest pause for another reader {max(gaps) * 1000:.0f} ms, typical {statistics.median(gaps) * 1000:.0f} ms")
