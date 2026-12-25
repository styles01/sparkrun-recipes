#!/usr/bin/env python3
"""T51 prose gate: 5x300 temp 0 on the live lane."""
import json, urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "Mistral 5 Flash 422B"
PROMPTS = [
    "Write a short story about a lighthouse keeper at dawn, with a surprising detail at the end.",
    "Write a short story about a fox in a snowy forest, with a surprising detail at the end.",
    "Write a short story about two sailors repairing a mast, with a surprising detail at the end.",
    "Write a short story about a market in a desert town, with a surprising detail at the end.",
    "Write a short story about an old train crossing a bridge, with a surprising detail at the end.",
]
for idx, p in enumerate(PROMPTS, 1):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": p}],
                       "temperature": 0.0, "max_tokens": 300}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        j = json.loads(r.read().decode())
    t = j["timings"]
    content = j["choices"][0]["message"].get("content") or ""
    print(idx, round(t["predicted_per_second"], 2), round(t["prompt_ms"], 1),
          len(content.split()), content[:50].replace("\n", " "), flush=True)
