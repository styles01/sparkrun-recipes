#!/usr/bin/env python3
"""T51 vision gate: cat probe on the live lane."""
import base64, json, urllib.request, sys

BASE = "http://127.0.0.1:8000"
MODEL = "Mistral 5 Flash 422B"
PATH = "/home/jaita/cat400.jpg"
with open(PATH, "rb") as f:
    b64 = base64.b64encode(f.read()).decode()
body = json.dumps({"model": MODEL,
                   "messages": [{"role": "user", "content": [
                       {"type": "text", "text": "Describe this image in one sentence."},
                       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}],
                   "temperature": 0.0, "max_tokens": 80}).encode()
req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    j = json.loads(r.read().decode())
print(j["choices"][0]["message"].get("content"))
