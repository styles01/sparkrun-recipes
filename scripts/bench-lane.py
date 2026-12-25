#!/usr/bin/env python3
"""bench-lane.py — standardized single-concurrency decode + prefill benchmark.
Run FROM THE MAC: python3 bench-lane.py larryspark.local:8000 "Mistral 5 Flash 422B"
Decode: 3x max_tokens=256 short-prompt completions -> tok/s (median + best).
Prefill: 3x long-prompt (~3-4k tokens) max_tokens=1 -> prompt tok/s.
"""
import json, statistics, sys, time, urllib.request

def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return r, time.perf_counter() - t0

def main():
    url = "http://" + sys.argv[1]
    alias = sys.argv[2]
    filler = "Discuss the history and engineering of suspension bridges. " * 70  # ~3-4k tok
    print("== DECODE (3 x 256 tokens, short prompt, single request) ==")
    rates = []
    for i in range(3):
        r, dt = post(url + "/v1/completions",
                     {"model": alias, "prompt": "List the factors that shaped Roman aqueduct design.",
                      "max_tokens": 256, "temperature": 0.05})
        ct = r["usage"]["completion_tokens"]
        rates.append(ct / dt)
        print(f"  run{i+1}: {ct} tok in {dt:.2f}s = {ct/dt:.1f} tok/s")
    print(f"  BEST {max(rates):.1f} tok/s | MEDIAN {statistics.median(rates):.1f} tok/s")

    print("== PREFILL (3 x long prompt, 1 completion token) ==")
    prates = []
    for i in range(3):
        r, dt = post(url + "/v1/completions",
                     {"model": alias, "prompt": filler, "max_tokens": 1, "temperature": 0.05})
        pt = r["usage"]["prompt_tokens"]
        prates.append(pt / dt)
        print(f"  run{i+1}: {pt} prompt tok in {dt:.2f}s = {pt/dt:.0f} tok/s")
    print(f"  BEST {max(prates):.0f} tok/s | MEDIAN {statistics.median(prates):.0f} tok/s")

if __name__ == "__main__":
    main()
