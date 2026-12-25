#!/usr/bin/env python3
import json, urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "Mistral 5 Flash 422B"
body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "What is the capital of France? Answer with just the city name."}],
                   "temperature": 0.05, "max_tokens": 20}).encode()
req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=60) as r:
    j = json.loads(r.read().decode())
print("France:", j["choices"][0]["message"]["content"])
with urllib.request.urlopen(BASE + "/metrics", timeout=15) as r:
    txt = r.read().decode()
for line in txt.splitlines():
    if "checkpoint_captures" in line and "message" not in line and "TYPE" not in line and "HELP" not in line:
        print(line.rsplit(" ", 1)[0].strip()[:120])
