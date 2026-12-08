#!/usr/bin/env python3
# probes_ling31.py — LingSante-3.1-air-VL acceptance probes (plan 1.2)
import json, time, struct, zlib, base64, urllib.request, sys

PORT = 8000
URL = f"http://localhost:{PORT}/v1/chat/completions"
MODEL = "ling-sante31-airvl"
results = []

def png(color):
    w = h = 32
    raw = b""
    for y in range(h):
        raw += b"\x00" + bytes(color) * w
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")).decode()

def chat(payload, timeout=180):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.load(r)
    return body, time.time() - t0

def text_msg(q, thinking=False):
    return {"role": "user", "content": q}

def ask(q, max_tokens=32, thinking=False, timeout=180):
    p = {"model": MODEL, "messages": [text_msg(q)], "max_tokens": max_tokens,
         "chat_template_kwargs": {"enable_thinking": thinking}}
    b, dt = chat(p, timeout)
    m = b["choices"][0]["message"]
    return m.get("content", ""), dt, m.get("reasoning_content"), b["usage"]

# probe a: arithmetic
for q, want in [("15+27 = ? Answer with just the number.", "42"), ("17*23 = ? Answer with just the number.", "391")]:
    c, dt, rc, u = ask(q)
    ok = want in (c or "") and len(c or "") <= 12
    results.append((f"arith {want}", ok, f"'{(c or '').strip()[:40]}' {dt:.1f}s"))

# probe b: 300-tok prose no-soup + speed
q = "Write three sentences about the capital of France, then name a famous museum there."
p = {"model": MODEL, "messages": [text_msg(q)], "max_tokens": 300,
     "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0}
b, dt = chat(p, timeout=300)
c = b["choices"][0]["message"].get("content", "")
n = b["usage"]["completion_tokens"]
tps = n / dt if dt else 0
soup = (c.count("\nA:") > 10 and len(set(c.split())) < 15) or (len(c) > 100 and len(set(c.split())) < 20)
results.append(("prose 300tok no-soup", (not soup) and n >= 200, f"{n} tok in {dt:.1f}s = {tps:.1f} tok/s; head: {c[:80]!r}"))
speed_line = f"SPEED single-stream thinking-off: {tps:.1f} tok/s ({n} tok / {dt:.1f}s)"

# probe c+d: vision colors
data_url = lambda col: "data:image/png;base64," + png(col)
for name, col in [("RED", (220, 30, 30)), ("GREEN", (30, 200, 30))]:
    p = {"model": MODEL, "max_tokens": 16,
         "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(col)}},
                                                   {"type": "text", "text": "What solid color fills this image? Answer with one word."}]}],
         "chat_template_kwargs": {"enable_thinking": False}}
    b, dt = chat(p, 120)
    c = (b["choices"][0]["message"].get("content") or "").strip()[:30]
    results.append((f"vision {name}", name.lower() in c.lower(), f"'{c}'"))

# probe e: thinking smoke (parser active -> reasoning_content non-empty)
c, dt, rc, u = ask("What is 847*39? Think briefly then answer.", max_tokens=1000, thinking=True)
results.append(("thinking-parser", bool(rc) and ("33033" in (c or "") or "33033" in (rc or "")[:400]), f"reasoning_len={len(rc or '')} content_head={(c or '')[:50]!r}"))

print(speed_line)
allok = True
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    allok = allok and ok
print("PROBES:", "ALL PASS" if allok else "SOME FAIL")
sys.exit(0 if allok else 1)
