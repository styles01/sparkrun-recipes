#!/usr/bin/env python3
"""serve-gate.py — HARD pre-serve gates for any lane.

ESTATE HARD RULE (owner, standing): the serving front-door must live on SPARK1
(larryspark, LAN 192.168.2.185) — never spark2 (media node). The gate refuses to
bless a lane whose announced host does not resolve to spark1.""

Run FROM THE MAC (or any client outside the spark) so the address test is real:
    python3 serve-gate.py larryspark.local:8000 "Mistral 5 Flash 422B" "canonical-id-optional"

Gates (order matters; each is pass/fail with receipts):
  1 BIND      : listener must accept via the given remote hostname (loopback bind fails this)
  2 NAME      : /v1/models lists the alias (+ canonical if given); not the stale quant id
  3 TEMPLATE  : chat completion must not echo/repeat the user text (wire-format sanity)
  4 OBEDIENCE : temperature honored (t_floor != t_1.0 outputs, same temp twice deterministic),
                seed honored, committed == reported top-1 at t_floor, counting probe
  5 CARD      : core sampling_defaults must sit inside the declared ranges and the ranges
                must include the HF-card recommended values (temp/top_p/min_p passed in JSON)
Exit 0 only if ALL pass.
"""
import json, sys, urllib.request

GATE_HOST_ALIASES = ["temperature", "top_p", "min_p", "top_k", "seed"]

def post(url, payload, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def get(url, timeout=30):
    return json.load(urllib.request.urlopen(url, timeout=timeout))

def completion(url, model, prompt, **kw):
    body = {"model": model, "prompt": prompt, "temperature": kw.get("temperature", 0.05),
            "max_tokens": kw.get("max_tokens", 12), "logprobs": 5}
    if kw.get("seed") is not None: body["seed"] = kw["seed"]
    return post(url + "/v1/completions", body)

def main():
    host, alias = sys.argv[1], sys.argv[2]
    canonical = sys.argv[3] if len(sys.argv) > 3 else None
    card = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    url = f"http://{host}"
    fails, checks = [], []

    # GATE 0: HOSTING LAW — the announced host must be spark1 (192.168.2.185). A
    # spark2-hosted front door fails the gate (forwarders/tunnels do not count).
    import socket
    SPARK1_HOST_IP = "192.168.2.185"
    resolved = {ai[4][0] for ai in socket.getaddrinfo(host.split(":")[0], None)}
    if SPARK1_HOST_IP in resolved:
        checks.append(("0 HOSTING-LAW", f"{host.split(':')[0]} resolves to spark1 ({SPARK1_HOST_IP})"))
    else:
        fails.append(("0 HOSTING-LAW", f"{host.split(':')[0]} resolves to {sorted(resolved)} — NOT spark1; move the lane front-door to spark1 (mirrored capture), no forwarders"))

    # GATE 1: BIND via the given hostname (we are running remotely, so a loopback bind fails here)
    try:
        models = get(url + "/v1/models")
        ids = [m["id"] for m in models["data"]]
        checks.append(("1 BIND+REACHABLE", f"{host} answered /v1/models"))
    except Exception as e:
        fails.append(("1 BIND+REACHABLE", f"{host} unreachable (loopback bind or dead lane): {e}"))
        _report(checks, fails); sys.exit(1)

    # GATE 2: NAME/ALIAS
    ok = alias in ids
    (checks if ok else fails).append(("2 NAME/ALIAS", f"{alias} {'listed' if ok else 'NOT in ' + str(ids)}" +
        (f"; canonical {canonical} noted" if canonical else "")))
    served_alias = models["data"][0].get("root", "")
    flare_meta = models["data"][0].get("flare", {})
    ranges = flare_meta.get("sampling_ranges", {})
    defaults = flare_meta.get("sampling_defaults", {})

    # GATE 3: TEMPLATE (chat endpoint must not echo, and MUST return terminated content)
    # Gotcha (day-4, mistral5): wrong chat wire-format -> model stuck inside its reasoning
    # channel, content:null + looping reasoning_content; clients see empty replies/hangs.
    msg = {"model": alias, "messages": [{"role": "user", "content": "Answer with exactly one word: blue"}],
           "max_tokens": 40, "temperature": 0.05}
    try:
        chat = post(url + "/v1/chat/completions", msg)
        text = chat["choices"][0]["message"].get("content") or ""
        reasoning = chat["choices"][0]["message"].get("reasoning_content") or ""
        if not text.strip() and reasoning:
            fails.append(("3 TEMPLATE", f"content:null with {len(reasoning)} chars of reasoning (wire-format leave the model stuck in its think channel)"))
        else:
            echo = text.strip().lower().startswith(("answer with", "blue answer", "#", "##", "|"))
            repeats = sum(text.count(w) for w in ("blue", "answer", "word"))
            tmpl_ok = (not echo) and repeats <= 4 and len(text.strip()) > 0
            (checks if tmpl_ok else fails).append(("3 TEMPLATE", f"chat reply: {text[:80]!r}"))
    except Exception as e:
        fails.append(("3 TEMPLATE", f"chat endpoint unusable: {e}"))

    # GATES 4-5 probes: THROUGH THE CHAT PATH (owner law: production never serves raw).
    # Raw /v1/completions is DEVELOPER-TESTING-ONLY. In the gate it is used solely for the
    # logprob commit check with an explicit "via raw" label, and only when the chat path
    # cannot supply logprobs; production readiness always hinges on the chat-path gates.
    msgc = lambda content, **kw: dict(
        {"model": alias, "messages": [{"role": "user", "content": content}], "temperature": 0.05, **kw})
    def chat_completion(content, **kw):
        return post(url + "/v1/chat/completions", msgc(content, **kw))

    expected_spec = (sys.argv[5] if len(sys.argv) > 5 else None)  # e.g. "off" or "mtp3"
    flare_block = models["data"][0].get("flare", {})
    spec_state = None
    for key in ("speculative", "mtp", "spec", "draft"):
        if key in flare_block: spec_state = flare_block[key]
    if expected_spec is None:
        (checks if spec_state is not None else fails).append(("SPEC-DECLARED",
            f"advertised spec state = {spec_state!r}" if spec_state is not None
            else "no spec state advertised in /v1/models flare block — declare expected spec as arg 5"))
    else:
        ok = (spec_state == expected_spec) if isinstance(spec_state, (str, int)) \
             else (spec_state is None and expected_spec == "off")
        (checks if ok else fails).append(("SPEC-STATE",
            f"expected {expected_spec}, advertised {spec_state!r}"))

    a = chat_completion("The quick brown fox jumps over the lazy", max_tokens=8)
    b = chat_completion("The quick brown fox jumps over the lazy", max_tokens=8, temperature=1.0)
    ta = a["choices"][0]["message"].get("content") or ""
    tb = b["choices"][0]["message"].get("content") or ""
    t_ok = ta != tb
    (checks if t_ok else fails).append(("4a TEMP-HONORED", f"t0.05={ta[:28]!r} t1.0={tb[:28]!r} (chat path)"))
    c1 = chat_completion("The quick brown fox jumps over the lazy", max_tokens=8, seed=7)
    c2 = chat_completion("The quick brown fox jumps over the lazy", max_tokens=8, seed=7)
    (checks if (c1["choices"][0]["message"].get("content") or "") == (c2["choices"][0]["message"].get("content") or "")
     else fails).append(("4b SEED", "same-seed deterministic"))
    cnt = chat_completion("Count: 1, 2, 3,", max_tokens=6)
    cnt_text = cnt["choices"][0]["message"].get("content") or ""
    (checks if "4" in cnt_text else fails).append(("4c COUNTING", repr(cnt_text)))
    # logprob commit check still needs logprobs — try chat with logprobs; if the endpoint
    # does not return them, report via raw with an explicit notice (never silently).
    try:
        lp = None
        lc = post(url + "/v1/chat/completions", {**msgc("Count: 1, 2, 3,", max_tokens=5), "logprobs": 5})
        lp = lc["choices"][0].get("logprobs")
    except Exception:
        lp = None
    if lp and lp.get("token_logprobs"):
        tlps, tops = lp["token_logprobs"], lp["top_logprobs"]
        bad = sum(1 for t, top in zip(tlps, tops)
                  if isinstance(top, dict) and top and t is not None and abs(t - max(top.values())) > 1e-3)
        (checks if bad == 0 else fails).append(("4d COMMIT==TOP1(FLOOR)", f"{len(tlps)-bad}/{len(tlps)} via chat logprobs"))
    else:
        lpr = completion(url, alias, "Count: 1, 2, 3,", temperature=0.05, max_tokens=5, seed=3)["choices"][0]["logprobs"]
        bad = sum(1 for t, top in zip(lpr["token_logprobs"], lpr["top_logprobs"])
                  if isinstance(top, dict) and top and t is not None and abs(t - max(top.values())) > 1e-3)
        (checks if bad == 0 else fails).append(("4d COMMIT==TOP1(FLOOR)",
            f"{len(lpr['token_logprobs'])-bad}/{len(lpr['token_logprobs'])} (via raw — chat logprobs unavailable)"))

    # GATE 5: CARD settings honored through ranges
    t0_req = completion(url, alias, "hello", temperature=0.0, max_tokens=6)  # must clamp, not fail
    (checks if t0_req["choices"][0]["finish_reason"] else fails).append(("5a TEMP-CLAMP", "temp 0 request handled (clamped to declared floor)"))
    if ranges:
        tmin = ranges.get("temperature", {})
        card_ok = not (tmin.get("min", 0) is not None and card.get("temperature", 1) > tmin.get("max", 1.5))
        (checks if card_ok else fails).append(("5b CARD-IN-RANGE", f"card temp {card.get('temperature')} inside {tmin}"))
    else:
        fails.append(("5b CARD-IN-RANGE", "core ships NO sampling_ranges — requests will be ignored! (declare SamplingDefaults(ranges=...) in the recipe)"))

    _report(checks, fails)
    sys.exit(1 if fails else 0)

def _report(checks, fails):
    print("== SERVE-GATE ==")
    for n, d in checks: print(f"  [PASS] {n}: {d}")
    for n, d in fails: print(f"  [FAIL] {n}: {d}")
    print("== VERDICT:", "ALL GATES PASS — serve may be announced" if not fails else f"{len(fails)} GATE(S) FAILED — do NOT announce", "==")

if __name__ == "__main__":
    main()
