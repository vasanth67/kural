"""Updates, crashes and scales Kural on Kubernetes while people use it, and
checks every single answer. Needs a running cluster: scripts/k8s-up.sh
Usage: python3 scripts/k8s_test.py"""
import collections, json, subprocess, threading, time, urllib.error, urllib.request

URL = "http://127.0.0.1:8090/v1/chat/completions"
QUESTIONS = ["Explain gravity simply.", "Write a poem about rain.", "What is a database?", "List five fruits.", "Why is the sea salty?", "Who was Newton?"]

def k(*args):
    return subprocess.run(["kubectl", "--context", "kind-kural", "-n", "kural", *args], check=True, capture_output=True, text=True).stdout

def ask(q):
    body = {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 80}
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=60))["choices"][0]["message"]["content"]

right = {q: ask(q) for q in QUESTIONS}
stop, users, counts, problems, lock = threading.Event(), 0, collections.Counter(), collections.Counter(), threading.Lock()

def user(n):
    while not stop.is_set():
        if n >= users:
            time.sleep(0.1)
            continue
        q = QUESTIONS[(n + counts["right"]) % len(QUESTIONS)]
        try:
            result = "right" if ask(q) == right[q] else "WRONG ANSWER"
        except urllib.error.HTTPError as e:
            result = f"status {e.code}"
        except Exception as e:
            result = type(getattr(e, "reason", e)).__name__
        with lock:
            counts[result] += 1

def report(name, begin):
    with lock:
        done = dict(counts); counts.clear()
    total = sum(done.values())
    print(f"{name}: {total} requests, {total - done.get('right', 0)} failed {({a: b for a, b in done.items() if a != 'right'} or '')} in {time.time() - begin:.0f} s, {ready()} pods ready", flush=True)

def ready():
    return k("get", "deployment", "kural", "-o", "jsonpath={.status.readyReplicas}")

for n in range(40):
    threading.Thread(target=user, args=(n,), daemon=True).start()

t = time.time(); users = 4
time.sleep(5); report("Calm", t)

t = time.time()
k("rollout", "restart", "deployment/kural")
k("rollout", "status", "deployment/kural", "--timeout=120s")
time.sleep(8)  # The old pods are still finishing.
report("Replacing every pod", t)

t = time.time()
pod = k("get", "pods", "-l", "app=kural", "-o", "jsonpath={.items[0].metadata.name}")
# SIGKILL from the node: the pod gets no warning at all, like a real crash.
container = subprocess.run(["docker", "exec", "kural-control-plane", "crictl", "ps", "-q", "--label", f"io.kubernetes.pod.name={pod}"], check=True, capture_output=True, text=True).stdout.strip()
pid = json.loads(subprocess.run(["docker", "exec", "kural-control-plane", "crictl", "inspect", container], check=True, capture_output=True, text=True).stdout)["info"]["pid"]
subprocess.run(["docker", "exec", "kural-control-plane", "kill", "-9", str(pid)], check=True)
time.sleep(12); report("Crashing one pod", t)

t = time.time(); users = 24
while time.time() - t < 80 and int(ready() or 0) < 3:
    time.sleep(1)
grew = time.time() - t
time.sleep(5); report(f"Rush of 24 users (third pod ready after {grew:.0f} s)", t)
stop.set()
restarts = k("get", "pods", "-l", "app=kural", "-o", "jsonpath={.items[*].status.containerStatuses[0].restartCount}")
print("container restarts:", restarts)
