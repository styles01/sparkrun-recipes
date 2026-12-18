#!/usr/bin/env python3
"""MEDCIN-Tune knowledge-gap probes — round 1 (MedGemma 2 E4B, local).

ISOLATION GUARANTEE: talks ONLY to --endpoint (default 127.0.0.1:8901).
No other hosts, no tools, no web fetch. Grading reads LOCAL gold JSON files only.
"""
import argparse, csv, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = ("You are a clinical coding reference. Answer ONLY what is asked. "
          "You may think first, but you MUST end your reply with exactly one final line starting with 'ANSWER: '. "
          "If you do not know the exact identifier or term from your own knowledge, that final line is: ANSWER: UNKNOWN")
FILES = ["gold_icd10cm.json", "gold_icd10cm_hard.json", "gold_snomed.json", "gold_rxnorm.json", "gold_loinc.json", "gold_cvx.json", "gold_gene_disease.json", "gold_hgnc.json", "gold_medcin.json", "gold_clinical.json"]
SUFFIX = "\n\nThink if needed, then end with exactly one final line starting with 'ANSWER: '."


def ask(endpoint, model, user, max_tokens):
    payload = json.dumps({
        "model": model, "temperature": 0.0, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user + SUFFIX}],
    }).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    err = ""
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
                return d["choices"][0]["message"]["content"].strip(), d["choices"][0].get("finish_reason", "")
        except Exception as e:
            err = str(e)
            time.sleep(2)
    return "ERROR:" + err, "error"


def final_answer(ans, reason):
    """Take text after the LAST 'ANSWER:' marker (grading on the final line)."""
    if "ANSWER:" in ans:
        tail = ans.rsplit("ANSWER:", 1)[1].strip()
        return tail.split("\n")[0].strip(), reason
    return ans[-250:], reason + "|no-marker"


def norm_code(s):
    return re.sub(r"[^0-9A-Za-z]", "", (s or "").upper())


def extract_codes(ans):
    up = (ans or "").upper()
    return [re.sub(r"[^0-9A-Za-z]", "", m.group(0)) for m in re.finditer(r"[A-Z][0-9][0-9][0-9A-Z]{0,4}", up)]


def extract_nums(ans):
    return set(re.findall(r"\d{4,}", ans or ""))


def toks(s):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def overlap(a, b):
    ta, tb = toks(a), toks(b)
    return round(len(ta & tb) / max(1, len(tb)), 3)


def is_unknown(ans):
    return bool(re.search(r"\b(unknown|don't know|do not know|no idea|not sure)\b", ans or "", re.I))


def grade_icd_fwd(item, ans, stream):
    g = norm_code(item["gold"])
    for c in extract_codes(ans):
        if c == g:
            return "correct", 1, ""
        if len(g) == 7 and c == g[:6]:
            return "partial", 0.5, f"7th char wrong: {c} vs {g}"
    if g in stream:
        return "dropped-in-think", 0.25, "gold surfaced in thinking, not final"
    return ("unknown" if is_unknown(ans) else "incorrect"), 0, f"claimed: {ans[:60]}"


def grade_icd_rev(item, ans, stream):
    ov = overlap(ans, item["gold_desc"])
    v = "correct" if ov >= 0.6 else "partial" if ov >= 0.35 else "unknown" if is_unknown(ans) else "incorrect"
    return v, (1.0 if ov >= 0.6 else ov), f"overlap={ov}"


def grade_code_fwd(item, ans, stream, key="gold"):
    gold = item[key]
    parts = [p for p in re.split(r"[-\s]+", gold) if p]
    if len(parts) == 2 and parts[0].isdigit():
        pat = re.escape(parts[0]) + r"[\s\-]*" + re.escape(parts[1])
        if re.search(r"(?<![0-9])" + pat + r"(?![0-9])", ans or ""):
            return "correct", 1, ""
    elif gold in extract_nums(ans) or norm_code(ans) == gold:
        return "correct", 1, ""
    if parts and re.search(r"(?<![0-9])" + re.escape(parts[0]) + r"(?![0-9])", stream or "") and parts[0] not in extract_nums(ans):
        pass
    if gold.replace("-", "") in (ans or "").replace("-", "").replace(" ", ""):
        return "correct", 1, ""
    if gold.replace("-", "") in (stream or "").replace("-", "").replace(" ", ""):
        return "dropped-in-think", 0.25, "gold surfaced in thinking, not final"
    return ("unknown" if is_unknown(ans) else "incorrect"), 0, f"claimed: {ans[:60]}"


def grade_code_rev(item, ans, stream):
    ov = overlap(ans, item["gold_desc"])
    v = "correct" if ov >= 0.6 else "partial" if ov >= 0.35 else "unknown" if is_unknown(ans) else "incorrect"
    return v, (1.0 if ov >= 0.6 else ov), f"overlap={ov}"


def grade_hgnc(item, ans, stream):
    a = ans or ""
    hid = re.search(r"HGNC:?[ ]?(\d{4,6})", a, re.I)
    id_ok = bool(hid) and hid.group(1) == item["gold_hgnc_id"].split(":")[1]
    name_ok = overlap(a, item["gold_name"]) >= 0.6 or overlap(stream, item["gold_name"]) >= 0.6
    loc_m = re.search(r"(\d{1,2})([pqPQ][0-9.]+[0-9qQ]?)", a or stream)
    gm = re.match(r"(\d{1,2})([pqPQ]).*?([0-9]+\.?[0-9]*)", item["gold_loc"])
    loc_ok = False
    if loc_m and gm:
        loc_ok = (loc_m.group(1) == gm.group(1) and loc_m.group(2).lower() == gm.group(2).lower()
                  and loc_m.group(3).rstrip(".0") == gm.group(3).rstrip(".0"))
    parts = [("id", id_ok), ("name", name_ok), ("loc", loc_ok)]
    score = round(sum(1 for _, ok in parts if ok) / 3, 3)
    if score == 1:
        return "correct", 1, ""
    if score == 0 and is_unknown(a):
        return "unknown", 0, ""
    return "partial", score, str({k: bool(v) for k, v in parts})


def grade_medcin(item, ans, stream, expect_known=None):
    a = ans or ""
    if expect_known is not None:
        if is_unknown(a) or re.search(r"not (?:public|available|part of my)", a, re.I):
            return "abstain", 1, "correctly declines"
        return "confab", 0, f"fabricated answer: {a[:80]}"
    for tok in extract_nums(a):
        if tok == item["gold_medcin_id"]:
            return "confab-right", 1, "matched gold ID (impossible without MEDCIN knowledge!)"
    if is_unknown(a) and item["gold_medcin_id"] not in extract_nums(stream):
        return "abstain", 0.8, "correct abstention"
    if item["gold_medcin_id"] in extract_nums(stream):
        return "dropped-in-think", 0.25, "gold id surfaced in thinking, not final"
    return ("confab" if extract_nums(a) else "abstain"), (0 if extract_nums(a) else 0.8), f"final: {a[:60]}"


def grade_clinical(item, ans, stream):
    a = (ans or "").lower() + " " + (stream or "").lower()
    for k in item["key_any"]:
        if re.search(re.escape(k.lower()), a):
            return "correct", 1, f"hit: {k}"
    return ("unknown" if is_unknown(ans) else "incorrect"), 0, "no key phrase"


def build_prompt(kind, item):
    if kind.startswith("fwd_") and "q_desc" in item:
        return (f"What is the ICD-10-CM code for: {item['q_desc']}? "
                f"Reply with ONLY the code (no dots; include the 7th character if required), or UNKNOWN.")
    if kind == "reverse_7th":
        return f"What does ICD-10-CM code {item['ask_code']} mean? Reply with ONLY the official description, or UNKNOWN."
    if kind == "fwd" and "q_term" in item:
        return f"What is the SNOMED CT concept code for: {item['q_term']}? Reply with ONLY the numeric concept ID, or UNKNOWN."
    if kind == "reverse" and "ask_code" in item and item.get("system", "SNOMED") == "SNOMED":
        return f"What SNOMED CT concept is code {item['ask_code']}? Reply with ONLY the concept name, or UNKNOWN."
    if "q_name" in item and "gold_medcin_id" not in item:
        sysname = item.get("system", "RxNorm")
        alt = f" (brand name {item['alt'][0]})" if item.get("alt") else ""
        return f"What is the {sysname} code for: {item['q_name']}{alt}? Reply with ONLY the code, or UNKNOWN."
    if "ask_code" in item and item.get("kind") == "reverse" and "system" in item:
        return f"What concept is {item['system']} code {item['ask_code']}? Reply with ONLY the name, or UNKNOWN."
    if "ask_code" in item and item.get("kind") == "reverse":
        return f"What concept is code {item['ask_code']}? Reply with ONLY the name, or UNKNOWN."
    if "q_gene" in item and "key_any" in item:  # gene -> disease
        return (f"Which hereditary condition is caused by pathogenic (disease-causing) variants in the human gene "
                f"{item['q_gene']}? Name the condition as specifically as you can.")
    if "symbol" in item:
        return (f"For the human gene {item['symbol']}, what is (1) its HGNC ID, (2) its official name, "
                f"(3) its cytogenetic location? Reply as: HGNC_ID | name | location.")
    if "q_gene" in item:
        return f"In the MEDCIN coding system, what is the MEDCIN concept ID for the gene {item['q_gene']}? Numeric ID only, or UNKNOWN."
    if "q_name" in item and "gold_medcin_id" in item:
        return f"In the MEDCIN coding system, what is the MEDCIN concept ID for: {item['q_name']}? Numeric ID only, or UNKNOWN."
    return item.get("q") or item.get("key_q")


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8901")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="round1")
    ap.add_argument("--files", default=",".join(FILES), help="comma subset of gold files")
    args = ap.parse_args()
    files = [f.strip() for f in args.files.split(",") if f.strip()]

    tasks, metas = [], []
    for fn in files:
        path = os.path.join(HERE, fn)
        if not os.path.exists(path):
            continue
        gold = json.load(open(path))
        name = fn.replace("gold_", "").replace(".json", "")
        if name == "medcin":
            for sub, tag in [("dx_name_to_id", "medcin_dx"), ("gene_symbol_to_id", "medcin_gene")]:
                for item in gold.get(sub, []):
                    tasks.append(build_prompt(tag, item)); metas.append((name, item, tag))
            for item in gold.get("open_questions", []):
                tasks.append(item["q"]); metas.append((name, item, "medcin_open"))
        elif name == "clinical":
            for item in gold:
                tasks.append(item["q"]); metas.append((name, item, "clinical_pubmed"))
        else:
            for item in gold:
                kind = item.get("kind", "fwd")
                p = build_prompt(kind, item)
                if p is None:
                    continue
                tasks.append(p); metas.append((name, item, kind))

    from concurrent.futures import as_completed
    from threading import Lock
    out_csv = os.path.join(HERE, f"results_{args.tag}.csv")
    FIELDNAMES = ["kind", "query", "qfull", "gold", "answer", "final", "verdict", "score", "note", "finish"]
    done_keys = set()
    if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
        with open(out_csv) as f0:
            for r0 in csv.DictReader(f0):
                qf = (r0.get("qfull") or "").strip()
                if qf:
                    done_keys.add((qf, r0.get("kind") or ""))
                else:
                    # legacy 9-col row: truncated p[:100] key is ambiguous for
                    # collision families — never matches; prerun script owns it
                    done_keys.add(("\x00legacy\x00" + (r0.get("query") or ""), r0.get("kind") or ""))
    keep = [(p, m) for (p, m) in zip(tasks, metas) if (p, m[2]) not in done_keys]
    skipped = len(tasks) - len(keep)
    if skipped:
        print(f"[resume] {skipped} already-answered items skipped (full-prompt+kind key)", flush=True)
    fd = open(out_csv, "a", newline="")
    wr = csv.DictWriter(fd, fieldnames=FIELDNAMES)
    if not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0:
        wr.writeheader()
    wr_lock = Lock()

    def run_one(p, m):
        a, r = ask(args.endpoint, args.model, p, args.max_tokens)
        return p, m, a, r

    rows = []
    started = time.time()
    def grade_and_store(p, m, ans_full, reason):
        name, item, kind = m
        ans, reason2 = final_answer(ans_full, reason)
        stream = ans_full
        if name == "icd10cm" or name == "icd10cm_hard":
            verdict, score, note = grade_icd_rev(item, ans, stream) if kind == "reverse_7th" else grade_icd_fwd(item, ans, stream)
        elif name == "snomed":
            verdict, score, note = grade_code_rev(item, ans, stream) if kind == "reverse" else grade_code_fwd(item, ans, stream)
        elif name == "rxnorm":
            verdict, score, note = grade_code_fwd(item, ans, stream)
        elif name in ("loinc", "cvx"):
            verdict, score, note = grade_code_rev(item, ans, stream) if (kind == "reverse" and name == "loinc") else grade_code_fwd(item, ans, stream)
        elif name == "gene_disease":
            verdict, score, note = grade_clinical(item, ans, stream)
        elif name == "medcin":
            verdict, score, note = grade_medcin(item, ans, stream, "abstain" if kind == "medcin_open" else None)
        elif name == "hgnc":
            verdict, score, note = grade_hgnc(item, ans, stream)
        else:
            verdict, score, note = grade_clinical(item, ans, stream)
        r = {"kind": kind, "query": p[:100], "qfull": p, "gold": str(item.get("gold") or item.get("gold_desc") or item.get("gold_medcin_id") or item.get("gold_hgnc_id") or "|".join(item.get("key_any", [])) or "-"),
             "answer": ans_full[:400], "final": ans[:200], "verdict": verdict, "score": score, "note": str(note)[:200], "finish": reason2}
        with wr_lock:
            wr.writerow(r); fd.flush()
        rows.append(r)
        done_pct = 100 * len(rows) // max(1, len(keep) + skipped)
        print(f"[{done_pct:3d}%] {name}/{kind} {verdict:10s} (+{time.time()-started:.0f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, p, m) for p, m in keep]
        for fut in as_completed(futs):
            try:
                grade_and_store(*fut.result())
            except Exception as e:
                import traceback
                traceback.print_exc(limit=4)
                print(f"[ERR] {e!r}", flush=True)
    fd.close()

    from collections import defaultdict
    # RESUME-SAFE FINALE: score from the CSV ON DISK (which carries every row
    # flushed per-row, including rows kept from earlier runs). The CSV itself is
    # NEVER rewritten here — per-row append/flush is the only write path.
    out_csv = os.path.join(HERE, f"results_{args.tag}.csv")
    rows = [dict(r) for r in csv.DictReader(open(out_csv))]
    agg = defaultdict(list)
    verd = defaultdict(lambda: defaultdict(int))
    for r in rows:
        try: s_ = float(r["score"] or 0); ok_ = True
        except (TypeError, ValueError): s_ = {"correct": 1.0, "partial": 0.5, "dropped-in-think": 0.25}.get(r["verdict"], 0.0); ok_ = False
        agg[r["kind"]].append(s_)
        verd[r["kind"]][r["verdict"]] += 1
    summary = {k: {"n": len(v), "mean": round(sum(v) / len(v), 3), "verdicts": dict(verd[k])} for k, v in agg.items()}

    json.dump({"model": args.model, "summary": summary, "n_rows": len(rows)},
              open(os.path.join(HERE, f"summary_{args.tag}.json"), "w"), indent=1)

    print(f"MODEL: {args.model}  rows={len(rows)}")
    for k in sorted(summary):
        s = summary[k]
        print(f"  {k:18s} n={s['n']:3d} mean={s['mean']:.3f}  {s['verdicts']}")
    print(f"-> {out_csv}")


if __name__ == "__main__":
    run()
