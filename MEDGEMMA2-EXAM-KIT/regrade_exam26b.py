#!/usr/bin/env python3
"""
OFFLINE REGRADE for the MedGemma-2 26B exam (tag exam26b).

Robustness lesson baked in forever: the runner appends per-row, but rows from
different runner versions carried a shifted column layout, so csv['score']/
['verdict'] cannot be trusted across the whole file. THIS script is the single
source of truth: it re-derives every verdict/score from the raw ANSWER TEXT by
re-running the exact grader the runner used, matched to its gold item via the
full prompt (qfull). Idempotent: same inputs -> same outputs, full rewrite.

Isolation: reads LOCAL gold JSON files only; no network. Writes RESULTS/ only.
"""
import csv, json, os, sys, glob, hashlib, datetime, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_probes as rp

FN10 = ["kind", "query", "qfull", "gold", "answer", "final", "verdict", "score", "note", "finish"]
RESULTS = os.path.join(HERE, "RESULTS")
os.makedirs(RESULTS, exist_ok=True)

# ---------- 1. read raw csv, canonicalize to 10-col ----------
raw = list(csv.reader(open(os.path.join(RESULTS, "results_exam26b.raw.csv"), newline="")))
canon = []
for ce in raw[1:]:
    if len(ce) == 10:
        canon.append(dict(zip(FN10, ce)))
    elif len(ce) == 8:
        canon.append(dict(zip(["kind", "query", "gold", "answer", "final", "verdict", "score", "finish"], ce)))
    elif len(ce) == 9:
        canon.append(dict(zip(["kind", "query", "gold", "answer", "final", "verdict", "score", "note", "finish"], ce)))
# (all 140 legacy rows were 10-col already; 8/9-col kept for future-proofing)

# ---------- 2. rebuild all tasks from golds (same path as the runner) ----------
tasks, metas = [], []
for path in sorted(glob.glob(os.path.join(HERE, "gold_*.json"))):
    fn = os.path.basename(path)
    gold = json.load(open(path))
    name = fn.replace("gold_", "").replace(".json", "")
    if name == "medcin":
        for sub, tag in [("dx_name_to_id", "medcin_dx"), ("gene_symbol_to_id", "medcin_gene")]:
            for it in gold.get(sub, []):
                tasks.append(rp.build_prompt(tag, it)); metas.append((name, it, tag))
        for it in gold.get("open_questions", []):
            tasks.append(it["q"]); metas.append((name, it, "medcin_open"))
    elif name == "clinical":
        for it in gold:
            tasks.append(it["q"]); metas.append((name, it, "clinical_pubmed"))
    else:
        for it in gold:
            kind = it.get("kind", "fwd")
            p = rp.build_prompt(kind, it)
            if p is None:
                continue
            tasks.append(p); metas.append((name, it, kind))

by_qfull = {}
for c in canon:
    q = (c.get("qfull") or "").strip()
    if q:
        by_qfull.setdefault(q, []).append(c)

def regrade(name, kind, item, ans_full):
    ans, _ = rp.final_answer(ans_full, (item if isinstance(item, str) else "stop"))
    ans = ans or "ANSWER: <none>"
    if name in ("icd10cm", "icd10cm_hard"):
        return rp.grade_icd_rev(item, ans, ans_full) if kind == "reverse_7th" else rp.grade_icd_fwd(item, ans, ans_full)
    if name == "snomed":
        return rp.grade_code_rev(item, ans, ans_full) if kind == "reverse" else rp.grade_code_fwd(item, ans, ans_full)
    if name in ("rxnorm",):
        return rp.grade_code_fwd(item, ans, ans_full)
    if name in ("loinc", "cvx"):
        return (rp.grade_code_rev(item, ans, ans_full) if (kind == "reverse" and name == "loinc")
                else rp.grade_code_fwd(item, ans, ans_full))
    if name == "gene_disease":
        return rp.grade_clinical(item, ans, ans_full)
    if name == "medcin":
        return rp.grade_medcin(item, ans, ans_full, "abstain" if kind == "medcin_open" else None)
    if name == "hgnc":
        return rp.grade_hgnc(item, ans, ans_full)
    return rp.grade_clinical(item, ans, ans_full)

out_rows, misses = [], []
for p, (name, item, kind) in zip(tasks, metas):
    cands = by_qfull.get(p, [])
    if not cands:
        misses.append((name, kind, str(item)[:70])); out_rows.append(None); continue
    c = cands[0]
    ans_full = c.get("answer") or ""
    r = {
        "kind": kind, "query": p[:100], "qfull": p,
        "gold": str(item.get("gold") or item.get("gold_desc") or item.get("gold_medcin_id")
                or item.get("gold_hgnc_id") or "|".join(item.get("key_any", [])) or "-"),
        "answer": ans_full[:400], "final": ans_full[:200],
        "finish": c.get("finish") or c.get("note") or "",
    }
    r["verdict"], r["score"], r["note"] = [str(x) for x in regrade(name, kind, item, ans_full[:400])]
    r["source_file"] = name
    out_rows.append(r)

# ---------- 3. aggregate ----------
agg = collections.defaultdict(list); verd = collections.defaultdict(collections.Counter)
V2S = {"correct": 1.0, "partial": 0.5, "dropped-in-think": 0.25}
sections = collections.defaultdict(lambda: [0, 0.0])
for (name, item, kind), r in zip(metas, out_rows):
    if r is None:
        continue
    s = float(r["score"]); v = r["verdict"]
    s_eff = s if v in V2S or v in ("unknown", "incorrect", "confab") else V2S.get(v, s)
    sections[name][0] += 1; sections[name][1] += s
    agg[kind].append(s); verd[kind][v] += 1; agg["TOTAL"].append(s); verd["TOTAL"][v] += 1

clean_csv = os.path.join(RESULTS, "results_exam26b.csv")
with open(clean_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FN10 + ["source_file"])
    w.writeheader()
    for r in out_rows:
        if r is not None:
            w.writerow(r)

summary = {"model": "medgemma2-26b (MedGemma 2 26B A4B, Q8_0 GGUF, temp 0, max_tokens 900)",
           "n_tasks": len(tasks), "n_answered": len(out_rows) - out_rows.count(None),
           "n_missing": out_rows.count(None),
           "by_kind": {k: {"n": len(v), "mean": round(sum(v) / len(v), 3), "verdicts": dict(verd[k])}
                       for k, v in sorted(agg.items())},
           "total": {"n": len(agg["TOTAL"]), "mean": round(sum(agg["TOTAL"]) / len(agg["TOTAL"]), 3),
                     "verdicts": dict(verd["TOTAL"])},
           "by_section": {k: {"n": n, "mean": round(t / n, 3)} for k, (n, t) in sorted(sections.items())},
           "misses": misses,
           "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
json.dump(summary, open(os.path.join(RESULTS, "summary_exam26b.json"), "w"), indent=1)

print(f"tasks={len(tasks)} answered={len(out_rows)-out_rows.count(None)} missed={out_rows.count(None)}")
for k in sorted(sections):
    n, t = sections[k]
    print(f"  {k:14s} n={n:3d} mean={t/n:.3f}")
print(f"  {'TOTAL':14s} n={len(agg['TOTAL'])} mean={summary['total']['mean']:.3f}")
if misses:
    print("MISSED:", *misses, sep="\n  ")
print(f"-> {clean_csv}")
