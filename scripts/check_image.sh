#!/usr/bin/env bash
# Starts a built image with a pod's restrictions and asks it for JSON.
# Usage: scripts/check_image.sh IMAGE
set -euo pipefail
id=$(docker run -d --read-only --cap-drop ALL --security-opt no-new-privileges --memory 1536m -p 127.0.0.1::8080 "$1")
trap 'docker rm -f "$id" >/dev/null' EXIT
url=http://$(docker port "$id" 8080 | head -1)
curl -sf --retry 30 --retry-delay 1 --retry-all-errors "$url/health" >/dev/null || { docker logs "$id"; exit 1; }
curl -sf "$url/v1/chat/completions" -H 'content-type: application/json' -d '{"max_tokens": 200, "temperature": 0,
  "messages": [{"role": "user", "content": "Describe a student."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}}}}' |
  python3 -c 'import json, sys; a = json.loads(json.load(sys.stdin)["choices"][0]["message"]["content"]); print(a); assert isinstance(a["age"], int)'
