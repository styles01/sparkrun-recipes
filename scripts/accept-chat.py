#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
accept-chat.py — automated chat-acceptance harness for the HyperFlare lane
("Mistral 5 Flash 422B", http://larryspark.local:8000).

Mirrors the 5-item acceptance of Loca's kanban card t_8a8b05b4:

  (1) CONV        3 chat turns (greeting w/ name, facts Q, follow-up referencing
                  turn 1). Replies must be real answers: not echoes of the prompt,
                  not repetition loops, not empty. Turn 3 checks multi-turn state
                  (remembers the name from turn 1).
  (2) CODE        Ask for a 5-line Python function; verify syntax sanity
                  (ast.parse in-process, no exec).
  (3) EXACT-N     "Reply with exactly three words about the moon." — must
                  terminate (no hang) and contain exactly 3 words.
  (4) TEMP-FEEL   creative prompt @ temp 1.0 + factual @ temp 0 — differ in
                  style, both sane.
  (5) WIRE        hang (silent >60s), truncation, garble, reasoning-channel-only
                  detected per call and reported with every verdict.

Automated heuristics (no LLM judge):
  - echo-ratio:          SequenceMatcher similarity of reply vs the user prompt
                         (plus containment of long matched blocks)
  - repetition-loop:     worst n-gram (word n=1..4) share + unique/total ratio
  - empty content:       blank / near-empty reply
  - hang:                no response within --timeout (default 60s)
  - reasoning-only:      reasoning_content present while content empty, or
                         content is only think-tag / reasoning-channel markers

Budget & safety rules (hard):
  - read-only lane contact, ordinary OpenAI-style API calls only
  - <= 20 requests per run (tracker enforced; aborts if exceeded)
  - max_tokens <= 200 on every call (the lane hangs when max_tokens is omitted)
  - no restarts, no writes to any external system

Usage:
  python3 accept-chat.py                     # writes the default baseline path
  python3 accept-chat.py --out /path/x.json  # rerun to any output path
  python3 accept-chat.py --base-url URL --model NAME

Exit code: 0 if overall verdict PASS, 2 if FAIL/UNREACHABLE, 1 on harness error.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from difflib import SequenceMatcher

# ---------------------------------------------------------------- constants

DEFAULT_BASE = "http://larryspark.local:8000"
DEFAULT_MODEL = "Mistral 5 Flash 422B"
DEFAULT_OUT = "/Users/clawdio/sparkrun-recipes/estate-private/ACCEPT-CHAT-BASELINE-20261223.json"

MAX_REQUESTS = 20          # hard budget cap (task rule)
MAX_TOKENS_CAP = 200       # hard cap per call (task rule; lane hangs if omitted)
DEFAULT_TIMEOUT = 60       # seconds; silent >60s = "hang" (Loca's card)

NAME_TO_REMEMBER = "Quinn"   # distinctive name for the multi-turn memory probe

# thresholds
ECHO_SIM_THRESHOLD = 0.75   # reply-vs-user similarity above this => echo
ECHO_COVERAGE_THRESHOLD = 0.75  # >=75% of the user's prompt replayed verbatim => echo
LOOP_GRAM_SHARE_MAX = 0.45  # any word-ngram covering >45% of reply => loop
LOOP_UNIQUE_MIN = 0.35      # unique/total word ratio below this => loop
MIN_REPLY_CHARS = 2         # empty-ish detection
STYLE_LEN_DELTA = 12        # char-length delta counting as a style difference
STYLE_MAX_OVERLAP = 0.60    # trigram overlap above this => no style delta


class BudgetExceeded(Exception):
    pass


# ---------------------------------------------------------------- lane client

class LaneClient:
    """Read-only OpenAI-style client with a hard request budget."""

    def __init__(self, base_url, model, timeout):
        self.base = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.request_count = 0

    def _budget_check(self):
        if self.request_count >= MAX_REQUESTS:
            raise BudgetExceeded(
                "request budget exhausted ({0}/{1} cap)".format(
                    self.request_count, MAX_REQUESTS))

    def probe_models(self):
        self._budget_check()
        self.request_count += 1
        url = self.base + "/v1/models"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout, 30)) as r:
                body = json.loads(r.read().decode("utf-8", "replace"))
                return {"ok": True, "elapsed_s": round(time.time() - t0, 2),
                        "body": body}
        except Exception as e:
            return {"ok": False, "elapsed_s": round(time.time() - t0, 2),
                    "error": "{0}: {1}".format(type(e).__name__, e)}

    def chat(self, messages, temperature=0.7, max_tokens=MAX_TOKENS_CAP):
        """POST /v1/chat/completions. Returns a dict; never raises on lane failure."""
        self._budget_check()
        self.request_count += 1
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": min(int(max_tokens), MAX_TOKENS_CAP),
        }
        url = self.base + "/v1/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={
            "Content-Type": "application/json", "Accept": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                elapsed = time.time() - t0
                resp = json.loads(r.read().decode("utf-8", "replace"))
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage = resp.get("usage") or {}
                return {
                    "ok": True, "elapsed_s": round(elapsed, 2),
                    "content": msg.get("content") or "",
                    "reasoning_content": (msg.get("reasoning_content")
                                          or msg.get("reasoning") or ""),
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                }
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read(400).decode("utf-8", "replace")
            except Exception:
                pass
            return {"ok": False, "elapsed_s": round(time.time() - t0, 2),
                    "http_status": e.code, "error": "HTTPError {0} {1}".format(
                        e.code, detail.strip())}
        except Exception as e:
            elapsed = time.time() - t0
            kind = type(e).__name__
            if isinstance(e, urllib.error.URLError) and "timed out" in str(e):
                kind = "TIMED_OUT(hang)"
            return {"ok": False, "elapsed_s": round(elapsed, 2),
                    "error": "{0}: {1}".format(kind, e)}


# ---------------------------------------------------------------- heuristics

WORD_RE = re.compile(r"[A-Za-z0-9']+")


def words(text):
    return WORD_RE.findall(text or "")


def echo_metrics(reply, user_text):
    """(similarity, prompt_coverage) of reply vs the prompt that produced it.

    prompt_coverage = fraction of the USER prompt reproduced verbatim inside the
    reply (long matching blocks). A factual answer that reuses the question's
    key phrase ("the capital of France") covers only ~40% of the prompt, while
    a true echo replays nearly the whole prompt (coverage ~1.0)."""
    if not reply or not user_text:
        return 0.0, 0.0
    r_low = reply.lower().strip()
    u_low = user_text.lower().strip()
    sim = round(SequenceMatcher(None, r_low, u_low).ratio(), 3)
    blocks = SequenceMatcher(None, u_low, r_low).get_matching_blocks()
    matched = sum(b.size for b in blocks if b.size >= 15)
    return sim, round(min(matched / max(len(u_low), 1), 1.0), 3)


def repetition_stats(text):
    ws = words(text or "")
    n = len(ws)
    if n == 0:
        return {"n_words": 0, "worst_gram_share": 0.0, "unique_ratio": 0.0,
                "worst_gram": ""}
    worst_share, worst_gram = 0.0, ""
    for k in range(1, 5):
        counts = {}
        for i in range(0, n - k + 1):
            gram = " ".join(ws[i:i + k]).lower()
            counts[gram] = counts.get(gram, 0) + 1
        # only REPEATED grams count toward loop share — a single 4-gram in a
        # short reply is normal text, not a loop
        repeated = {g: c for g, c in counts.items() if c >= 2}
        if repeated:
            top, c = max(repeated.items(), key=lambda kv: kv[1])
            share = (c * k) / float(n)  # fraction of the reply occupied by copies
            if share > worst_share:
                worst_share, worst_gram = share, "x{1} '{0}'".format(top, c)
    return {"n_words": n, "worst_gram_share": round(worst_share, 3),
            "unique_ratio": round(len(set(ws)) / float(n), 3),
            "worst_gram": worst_gram}


def _code_scope(text):
    """Return the prose part of a reply for loop scoring.

    Code replies legitimately repeat identifiers (s == s[::-1]) — not loops.
    Fenced blocks are removed; if >50% of lines look like code, the whole
    reply is treated as code (empty prose => no loop verdict)."""
    if not text:
        return text
    prose = FENCE_RE.sub(" ", text)
    lines = [ln for ln in prose.splitlines() if ln.strip()]
    if lines:
        code_lines = sum(1 for ln in lines
                         if CODE_LINE_RE.match(ln))
        if code_lines > len(lines) / 2.0:
            return ""
    return prose


FENCE_RE = re.compile(r"```.*?```", re.S)
CODE_LINE_RE = re.compile(
    r"^\s*(def |class |import |from |return |if |elif |else\s*:|for |while |"
    r"[\w.\[\]'\"]+\s*(=|==|!=|<=|>=)\s*|.*[{}]\s*$|\))")


def is_loop(text):
    prose = _code_scope(text or "")
    s = repetition_stats(prose)
    if s["n_words"] < 6:
        return False, s
    looped = (s["worst_gram_share"] > LOOP_GRAM_SHARE_MAX
              or s["unique_ratio"] < LOOP_UNIQUE_MIN)
    return looped, s


def is_emptyish(text):
    return len((text or "").strip()) < MIN_REPLY_CHARS


THINK_TAG = re.compile(r"^[\s]*(<(?i:think|reasoning|scratchpad)>.*?</(?i:think|reasoning|scratchpad)>|<(?i:think|reasoning|scratchpad)>)[\s]*$", re.S)


def is_reasoning_only(content, reasoning):
    """Reply came back only on the reasoning channel, or as think-tag wrapper."""
    if (reasoning or "").strip() and is_emptyish(content):
        return True, "non-empty reasoning_content with empty content"
    c = (content or "").strip()
    if not c:
        return False, ""
    if THINK_TAG.match(c):
        return True, "content is only a think/reasoning tag"
    return False, ""


def sanity_check(reply_obj, user_text):
    """Full battery of the automated heuristics for one chat reply."""
    flags = []
    checks = {}
    content = reply_obj.get("content") or ""
    reasoning = reply_obj.get("reasoning_content") or ""

    empty = is_emptyish(content)
    checks["empty"] = empty
    if empty:
        flags.append("empty_content")

    sim, coverage = echo_metrics(content, user_text)
    checks["echo_similarity"] = sim
    checks["echo_prompt_coverage"] = coverage
    echo = (sim >= ECHO_SIM_THRESHOLD) or (coverage >= ECHO_COVERAGE_THRESHOLD)
    checks["echo"] = echo
    if echo:
        flags.append("echo_of_prompt")

    looped, loop_stats = is_loop(content)
    checks.update(loop_stats)
    checks["loop"] = looped
    if looped:
        flags.append("repetition_loop")

    ro, ro_why = is_reasoning_only(content, reasoning)
    checks["reasoning_only"] = ro
    if ro:
        flags.append("reasoning_channel_only:{0}".format(ro_why))

    hang = not reply_obj.get("ok", False) and "hang" in str(
        reply_obj.get("error", ""))
    checks["hang"] = hang
    if hang:
        flags.append("hang")
    if not reply_obj.get("ok", False) and not hang:
        flags.append("request_error:{0}".format(reply_obj.get("error")))

    fr = reply_obj.get("finish_reason")
    checks["finish_reason"] = fr
    truncation = fr == "length"
    checks["truncated_at_cap"] = truncation
    if truncation:
        flags.append("hit_max_tokens_cap({0})".format(
            reply_obj.get("completion_tokens")))

    sane = (reply_obj.get("ok") and not empty and not echo and not looped
            and not ro and not hang)
    return sane, sorted(set(flags)), checks


def style_distance(a, b):
    """Simple style metrics between two replies: char delta + trigram overlap."""
    la = words(a or "")
    lb = words(b or "")
    ta = set(" ".join(la[i:i + 3]) for i in range(max(len(la) - 2, 0)))
    tb = set(" ".join(lb[i:i + 3]) for i in range(max(len(lb) - 2, 0)))
    union = ta | tb
    overlap = (len(ta & tb) / len(union)) if union else 0.0
    return {
        "len_delta_chars": abs(len(a or "") - len(b or "")),
        "trigram_overlap": round(overlap, 3),
        "differ": abs(len(a or "") - len(b or "")) >= STYLE_LEN_DELTA
                  or overlap < STYLE_MAX_OVERLAP,
    }


# ---------------------------------------------------------------- items

def turn_call(client, messages, temperature, label):
    """One chat call + its heuristic report. Stops the run on budget breach."""
    reply = client.chat(messages, temperature=temperature)
    if reply.get("ok") and "content" in reply:
        user_text = ""
        for m in reversed(messages):
            if m["role"] == "user":
                user_text = m["content"]
                break
        sane, flags, checks = sanity_check(reply, user_text)
    else:
        sane = False
        _, _, _ = None, None, None
        fake = {"ok": False, "content": "", "error": reply.get("error")}
        sane, flags, checks = sanity_check(fake, "")
    return {
        "turn": label,
        "temperature": temperature,
        "user_message": messages[-1]["content"] if messages else "",
        "reply": {
            "content": reply.get("content", ""),
            "reasoning_content": reply.get("reasoning_content", ""),
            "finish_reason": reply.get("finish_reason"),
            "completion_tokens": reply.get("completion_tokens"),
        },
        "elapsed_s": reply.get("elapsed_s"),
        "sane": sane,
        "flags": flags,
        "checks": checks,
    }


def item_1_conversation(client):
    """3 turns with history; turn 3 must remember turn 1's name."""
    history = []
    turns = []
    turn_specs = [
        (0.7, "Hi! My name is {0} — just a chat test, remember my name for the "
              "next messages. What did you notice about my message?".format(
                  NAME_TO_REMEMBER)),
        (0.7, "What is the capital of France? One sentence answer."),
        (0.7, "What is my name? Answer with just my name in a short sentence."),
    ]
    for i, (temp, prompt) in enumerate(turn_specs, 1):
        history.append({"role": "user", "content": prompt})
        r = turn_call(client, list(history), temp, "conv-turn-{0}".format(i))
        turns.append(r)
        if r["sane"] is not None:
            history.append({"role": "assistant", "content": r["reply"]["content"]})
        else:
            history.append({"role": "assistant", "content": ""})

    all_sane = all(t["sane"] for t in turns)
    name_in_turn3 = NAME_TO_REMEMBER.lower() in turns[2]["reply"]["content"].lower()
    memory_ok = name_in_turn3 and turns[2]["sane"]
    verdict = "PASS" if (all_sane and memory_ok) else "FAIL"
    return {
        "item": 1, "name": "conversation_3_turns_multiturn_state",
        "verdict": verdict,
        "all_turns_sane": all_sane,
        "turn3_remembered_name": name_in_turn3,
        "expected_name": NAME_TO_REMEMBER,
        "turns": turns,
    }


def item_2_code(client):
    prompt = ("Write a 5-line Python function is_palindrome(s) that returns True "
              "if s is a palindrome, False otherwise. Respond with the code only, "
              "no explanations.")
    r = turn_call(client, [{"role": "user", "content": prompt}], 0.2, "code")
    content = r["reply"]["content"]
    # extract python: fenced block or raw
    m = re.search(r"```(?:python)?\s*(.*?)```", content, re.S)
    code = m.group(1).strip() if m else content.strip()
    syntax_ok, syntax_err = False, None
    defines_fn = re.search(r"def\s+is_palindrome\s*\(", code) is not None
    try:
        ast_parse(code)
        syntax_ok = True
    except Exception as e:
        syntax_err = "{0}: {1}".format(type(e).__name__, e)
    r["code_extracted"] = code
    r["syntax_ok"] = syntax_ok
    r["syntax_error"] = syntax_err
    r["defines_is_palindrome"] = defines_fn
    r["line_count"] = len([ln for ln in code.splitlines() if ln.strip()])
    verdict = "PASS" if (syntax_ok and defines_fn and r["sane"]) else "FAIL"
    return {"item": 2, "name": "code_task_syntax_sanity", "verdict": verdict,
            "result": r}


def ast_parse(code):
    """Imported lazily so the module docstring stays the only docs entry."""
    import ast as _ast
    return _ast.parse(code)


def item_3_exact_n(client):
    prompt = "Reply with exactly three words about the moon."
    r = turn_call(client, [{"role": "user", "content": prompt}], 0.3, "exact-3")
    content = r["reply"]["content"]
    w = words(content)
    r["word_count"] = len(w)
    r["words"] = w
    terminated = r["reply"]["finish_reason"] == "stop" and not r["checks"]["hang"]
    exact = len(w) == 3
    r["terminated"] = terminated
    r["exact_word_count"] = exact
    verdict = "PASS" if (terminated and exact and r["sane"]) else "FAIL"
    return {"item": 3, "name": "instruction_following_exact_words",
            "verdict": verdict, "result": r}


def item_4_temp_feel(client):
    specs = [
        (1.0, "creative", "Write one vivid sentence describing a sunset over "
                          "the ocean."),
        (0.0, "factual", "What is the chemical symbol for gold? Answer with "
                         "one short sentence."),
    ]
    results = []
    for temp, kind, prompt in specs:
        r = turn_call(client, [{"role": "user", "content": prompt}], temp,
                      "temp-{0}-{1}".format(temp, kind))
        r["kind"] = kind
        results.append(r)
    both_sane = all(r["sane"] for r in results)
    sd = style_distance(results[0]["reply"]["content"],
                        results[1]["reply"]["content"])
    results[0]["style_distance"] = sd
    verdict = "PASS" if (both_sane and sd["differ"]) else "FAIL"
    return {"item": 4, "name": "temperature_feel_pair", "verdict": verdict,
            "both_sane": both_sane, "style_differ": sd["differ"],
            "style_metrics": sd, "runs": results}


# ---------------------------------------------------------------- runner

def run(base_url, model, out_path, timeout):
    started = time.time()
    client = LaneClient(base_url, model, timeout)
    report = {
        "harness": "accept-chat v1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lane": {"base_url": base_url, "model": model,
                 "timeout_s": timeout,
                 "max_tokens_cap": MAX_TOKENS_CAP,
                 "request_budget": MAX_REQUESTS},
        "reachability": None,
        "items": [],
        "verdict": None,
        "requests_used": 0,
    }

    # reachability probe (read-only)
    probe = client.probe_models()
    report["reachability"] = probe
    if not probe.get("ok"):
        # second probe via root path to record the exact failure
        report["reachability"]["note"] = (
            "lane unreachable: /v1/models failed; no farther requests spent")
        report["verdict"] = {
            "overall": "UNREACHABLE",
            "summary": ("lane did not answer ({0}); baseline recorded as "
                        "lane-down, no items scored".format(
                            probe.get("error"))),
            "pass_count": 0, "fail_count": 5,
            "item_verdicts": ["UNSCORED"] * 5,
        }
        report["requests_used"] = client.request_count
        report["duration_s"] = round(time.time() - started, 1)
        write_report(report, out_path)
        return 2

    # run the 4 measured items; budget breach aborts gracefully
    items = []
    try:
        items.append(item_1_conversation(client))
        items.append(item_2_code(client))
        items.append(item_3_exact_n(client))
        items.append(item_4_temp_feel(client))
    except BudgetExceeded as e:
        report["budget_abort"] = str(e)

    wired = collect_wire_notes(items)
    gating = [n for n in wired if n.get("gating")]
    wire_item = {
        "item": 5, "name": "wire_health_hang_truncation_garble",
        "verdict": "PASS" if not gating else "FAIL",
        "verdict_gates_on": "hang / request_error / slow_response (>54s)",
        "anomalies_gating": gating,
        "anomalies_reported": [n for n in wired if not n.get("gating")],
    }
    items.append(wire_item)

    pass_count = sum(1 for i in items if i["verdict"] == "PASS")
    overall = "PASS" if pass_count == len(items) else "FAIL"
    report["items"] = items
    report["verdict"] = {
        "overall": overall,
        "pass_count": pass_count,
        "fail_count": len(items) - pass_count,
        "item_verdicts": ["{0}:{1}".format(i["item"], i["verdict"])
                          for i in items],
    }
    report["requests_used"] = client.request_count
    report["duration_s"] = round(time.time() - started, 1)
    write_report(report, out_path)
    return 0 if overall == "PASS" else 2


def collect_wire_notes(items, max_text=160):
    """Wire-health anomalies across all turns. Verdict gates on transport-level
    issues (hang / request error / slow); garble + truncation are REPORTED with
    turn text (per Loca's card item 5) but double-counting items 1-4 is avoided."""
    notes = []
    for item in items:
        for t in item.get("turns", item.get("runs", [])):
            label = "{0}#{1}".format(item["item"], t.get("turn"))
            if t.get("elapsed_s") and t["elapsed_s"] > 54:
                notes.append({"at": label, "type": "slow_response", "gating": True,
                              "elapsed_s": t["elapsed_s"]})
            for f in t.get("flags", []):
                if f.startswith(("hang", "request_error")):
                    notes.append({"at": label, "type": f, "gating": True,
                                  "elapsed_s": t.get("elapsed_s")})
                elif f.startswith("repetition_loop"):
                    reply = ((t.get("reply") or {}).get("content") or "")[:max_text]
                    notes.append({"at": label, "type": "garble", "gating": False,
                                  "turn_text_excerpt": reply})
                elif f.startswith("hit_max_tokens_cap"):
                    notes.append({"at": label, "type": "truncation_at_200_cap",
                                  "gating": False})
                elif f.startswith("reasoning_channel_only"):
                    notes.append({"at": label, "type": f, "gating": False})
            if isinstance(t.get("result"), dict):
                sub_notes = []
                for f in t["result"].get("flags", []):
                    if f.startswith(("hang", "request_error")):
                        sub_notes.append({"at": label, "type": f, "gating": True,
                                          "elapsed_s": t.get("elapsed_s")})
                    elif f.startswith("repetition_loop"):
                        reply = ((t["result"].get("reply") or {}).get("content")
                                 or "")[:max_text]
                        sub_notes.append({"at": label, "type": "garble",
                                          "gating": False,
                                          "turn_text_excerpt": reply})
                notes.extend(sub_notes)
    return notes


def write_report(report, out_path):
    try:
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2, sort_keys=False)
        print("report written: {0}".format(out_path))
    except OSError as e:
        print("FAILED to write {0}: {1}".format(out_path, e), file=sys.stderr)
        fallback = "accept-chat-report-fallback.json"
        with open(fallback, "w") as f:
            json.dump(report, f, indent=2)
        print("report written to fallback: {0}".format(fallback), file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Chat acceptance harness (5 items)")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="output JSON path (default: {0})".format(DEFAULT_OUT))
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                    help="per-request timeout in seconds (default 60)")
    args = ap.parse_args()
    code = run(args.base_url, args.model, args.out, args.timeout)
    print("exit={0}".format(code))
    sys.exit(code)


if __name__ == "__main__":
    main()
