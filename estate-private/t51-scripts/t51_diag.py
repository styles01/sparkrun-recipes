#!/usr/bin/env python3
"""T51 band probe: run prompts of given sizes, capture launches + planner log offsets."""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "Mistral 5 Flash 422B"
LOG = "/tmp/flare-serve-t51diag.log"


def metrics():
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=30) as r:
            txt = r.read().decode()
    except Exception:
        return {}
    d = {}
    for line in txt.splitlines():
        if not line.startswith("flare_") or line.startswith("#"):
            continue
        k, _, v = line.rpartition(" ")
        try:
            d[k] = float(v)
        except ValueError:
            pass
    return d


def chat(content, max_tokens, temperature=0.0, timeout=900):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": content}],
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read().decode())
    return j, time.time() - t0


WORDS = ("harbor lantern copper meadow quarry tapestry abacus compass ember fiddle gable hollow ivy "
         "juniper kettle lattice mortar nectar orchard pewter quill rafter sable thistle umber vellum "
         "willow yarrow zephyr birch cedar alder aspen beech").split()


def filler(target_tokens, seed):
    out = ["Entry %d:" % seed]
    i = seed
    while len(" ".join(out)) < target_tokens * 4.2:
        out.append("%s%d" % (WORDS[i % len(WORDS)], i))
        i += 7
    return " ".join(out)


# log byte offset probe
def log_size():
    try:
        import os
        return os.path.getsize(LOG)
    except OSError:
        return -1


sizes = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1832, 1841, 1871]
base_seed = int(time.time()) % 100000
for i, n in enumerate(sizes):
    m0 = metrics()
    off0 = log_size()
    j, wall = chat(filler(n, base_seed + i * 13) + " Reply with one short sentence: what is 2+2?", 24)
    off1 = log_size()
    m1 = metrics()
    t = j["timings"]
    d = {k: m1.get(k, 0) - m0.get(k, 0) for k in set(m0) | set(m1)}
    rec = {
        "target": n, "prompt_tokens": j["usage"]["prompt_tokens"],
        "cached": j["usage"]["prompt_tokens_details"]["cached_tokens"],
        "prompt_ms": round(t["prompt_ms"], 1), "tok_s": round(t["prompt_per_second"], 1),
        "launches_prefill": d.get('flare_graph_launches_total{kind="prefill"}', 0),
        "log_off": [off0, off1],
    }
    print(json.dumps(rec), flush=True)
