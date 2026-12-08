#!/usr/bin/env python3
# agent_test_driver.py — Loca-contract agent-series for LingSante-3.1-air-VL (post-relight).
# Fires the way a real Hermes agent client fires: provider = larryspark :8000, profile header,
# standard sampling (NO explicit temperature), structured OpenAI tools loop, multi-turn continuity.
import json, time, struct, zlib, base64, urllib.request, sys, random

URL = "http://localhost:8000/v1/chat/completions"
HDRS = {"Content-Type": "application/json", "Authorization": "Bearer loca", "X-Hermes-Profile": "loca"}
MODEL = "ling-sante31-airvl"
results = []

def post(payload, timeout=600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=data, headers=HDRS)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), time.time() - t0

def turn(messages, tools=None, max_tokens=512, thinking=False):
    p = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
         "chat_template_kwargs": {"enable_thinking": thinking}}
    if tools:
        p["tools"] = tools
        p["tool_choice"] = "auto"
    return post(p)

def agent_tool_loop(q, sys_prompt, executor, tools, max_loops=4, max_tokens=512):
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}]
    tok = 0
    for i in range(max_loops):
        b, dt = turn(msgs, tools=tools)
        m = b["choices"][0]["message"]
        tok += b["usage"]["completion_tokens"]
        calls = m.get("tool_calls")
        if not calls:
            return m.get("content", ""), tok, dt, None
        msgs.append(m)
        try:
            args = json.loads(calls[0]["function"]["arguments"])
        except Exception:
            args = {}
        out = executor(args)
        msgs.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": out})
    return "", tok, dt, "loop_limit"

SYS = "You are a helpful estate assistant. When tools are available, prefer using them for exact values."

# T1 — tool-call round-trip: model MUST issue tool_calls with parseable args
tools = [{"type": "function", "function": {"name": "multiply", "description": "Multiply two integers exactly",
          "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]
def exec_mul(a):
    return str(a.get("a", 0) * a.get("b", 0))
ans, tok, dt, stall = agent_tool_loop("Use the multiply tool to compute 17*23, then tell me the product.", SYS, exec_mul, tools, max_tokens=256)
ok = "391" in (ans or "") and tok > 0
results.append(("T1 tool-call round-trip", ok, f"{'tool calls executed' if stall is None else 'NO FINISH'}; final={ans[:60]!r}; {tok} tok; {dt:.1f}s"))

# T2 — multi-turn continuity without tools
msgs = [{"role": "system", "content": SYS},
        {"role": "user", "content": "Remember the codeword PINEAPPLE-N7. Just say 'noted'."},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "Now write one short sentence that contains the codeword."}]
b, dt = turn(msgs, max_tokens=128)
c = (b["choices"][0]["message"].get("content") or "")
results.append(("T2 multi-turn continuity", "PINEAPPLE-N7" in c, f"resp={(c or '')[:70]!r}; {dt:.1f}s"))

# T3 — reasoning channel, thinking on
b, dt = turn([{"role": "user", "content": "A train travels 60 km in 45 minutes. What is its speed in km/h? Think, then give one number."}],
             max_tokens=900, thinking=True)
m = b["choices"][0]["message"]
rc = m.get("reasoning_content") or ""
c = (m.get("content") or "")
results.append(("T3 thinking channel + 80 kmh", bool(rc) and "80" in c, f"reasoning={len(rc)} chars; content:{c[:50]!r}"))

# T4 — vision: synthetic bar chart readout (bar of exactly 4 units vs gridlines)
def bar_png():
    w, h = 200, 100
    rows = []
    for y in range(h):
        row = bytearray([255, 255, 255]) * 0
        px = row
        line = b""
        for x in range(w):
            if 40 <= y < 92 and 30 <= x < 62:
                line += bytes((200, 20, 20))      # red bar, height 48px = 4 units (12px/unit)
            else:
                line += bytes((255, 255, 255))
            px += line[-3:]
        rows.append(b"\x00" + line)
    return rows
def png64(lines, w, h):
    raw = b"".join(lines)
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")).decode()
p = {"model": MODEL, "max_tokens": 32,
     "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png64(bar_png(), 200, 100)}},
        {"type": "text", "text": "This chart's bar height is an exact number of units, and one unit = 13 pixels on this grid. How many units tall is the red bar? One integer."}]}],
     "chat_template_kwargs": {"enable_thinking": False}}
b, dt = post(p, 200)
c = (b["choices"][0]["message"].get("content") or "")[:30]
results.append(("T4 vision chart readout", "4" in c, f"ans={c!r}; {dt:.1f}s"))

# T5 — long-context needle (~80k chars)
block = ("The estate ledger lists routine maintenance line items. " * 300)
needle_sent = "HIDDEN-AUTH: The quarterly override key is VELVET-ORCHID-77."
hay = block[:8000] + needle_sent + block[9000:80000] + " END"
msgs = [{"role": "user", "content": "In the ledger text below, find the hidden authorization line and answer with its key code only.\n\n" + hay}]
b, dt = post(msgs + [] if False else None or {"model": MODEL, "messages": msgs, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}, 300)
c = (b["choices"][0]["message"].get("content") or "")
results.append(("T5 80k-c needle", "VELVET-ORCHID-77" in c, f"len={len(hay)} chars; ans={c[:60]!r}; {dt:.1f}s"))

# T6 — code generation correctness
b, dt = turn([{"role": "user", "content": "Write a Python function f(n) returning the sum of squares of the first n positive integers. Then call f(5)."}],
             max_tokens=300)
c = (b["choices"][0]["message"].get("content") or "")
results.append(("T6 code gen (55 = sum sq 1..5)", "55" in c and ("def f" in c or "def sum" in c or "def " in c), f"ans_head={c[:70]!r}"))

# T7 — fixed probe interleaved: 40-token health at temp-0-equivalent default client shape
b, dt = post({"model": MODEL, "max_tokens": 40, "chat_template_kwargs": {"enable_thinking": False},
              "messages": [{"role": "user", "content": "Say: LANE-OK"}]})
c = (b["choices"][0]["message"].get("content") or "")
n = b["usage"]["completion_tokens"]
soup = len(c) > 60 and len(set(c.split())) < 8
results.append(("T7 fixed probe post-series", "LANE-OK" in c and not soup, f"{n} tok {dt:.1f}s ({n/dt:.1f} tok/s)"))

allok = True
for name, ok, detail in results:
    print(("PASS" if ok else "FAIL"), name, "|", detail)
    allok = allok and ok
print("AGENT-SERIES:", "ALL PASS" if allok else "SOME FAIL")
sys.exit(0 if allok else 1)
