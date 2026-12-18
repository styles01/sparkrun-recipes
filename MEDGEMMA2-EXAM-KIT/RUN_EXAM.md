# RUN THE MEDGEMMA 2 EXAM — Oracle runbook
James greenlit 2026-12-04 ("tell oracle to run the exam"). Base doc: `~/sparkrun-recipes/HANDOFF-MEDGEMMA2-20261204.md` — read that FIRST (model sources, staging rules, lane law). This kit is self-contained: harness (stdlib-only python3, no pip) + 10 local gold files + manifest `EXAM.md`.

## STEP 1 — Stage the lane (segregated experiment lane, announced by you)
- ONE spark (your pick; spark2 fine). Daily drivers (dsv41 TP2, sante) untouched. heat_cap discipline as usual after boot/reset/switch.
- Weights: `ggml-org/medgemma-2-26B-A4B-it-GGUF` — prefer Q8_0 or BF16 for accuracy-critical probes (Q4_K_M acceptable only if memory-pressured). Verify blob sizes before launch; mirror to spark2 per law; record as experiment lane in `LANE-REGISTRY.yaml`.
- Serve OpenAI-compatible `/v1/chat/completions`, serving name `medgemma2-26b`, your standard experiment port, temperature-capable temp 0, no tools/webui.
  - llama.cpp: include `--reasoning-budget 0` (turns thinking into plain text). vLLM: default fine — the harness extracts the final `ANSWER:` line either way.

## STEP 2 — Fire the exam (one command, ~60–110 min at 4 slots)
```
cd <this kit dir>
python3 run_probes.py --endpoint http://127.0.0.1:<PORT> --model medgemma2-26b --tag exam26b --workers 4
```
- Runs all 175 questions from `./gold_*.json` (ICD-10-CM 93 incl. FY2027 hard 35, SNOMED 16, RxNorm 16, LOINC 10, CVX 6, gene→disease 6, HGNC 6, MEDCIN 12, clinical 10), grades against LOCAL gold only, writes `results_exam26b.csv` + `summary_exam26b.json` in this dir.
- Progress prints as sections complete. Safe to re-run: whole suite is idempotent.

## STEP 3 — Dropback + down
- Move into `RESULTS/`: `results_exam26b.csv`, `summary_exam26b.json`, and `SERVING.txt` containing your EXACT lane launch command + model files used.
- Lane down; retire the experiment-lane entry in `LANE-REGISTRY.yaml`. The exam is one-shot.
- Gordon compiles the 3-bucket gap report (NO-TRAIN / FORMAT-RISK / TRAIN) for James from the results.

## FALLBACK (if you'd rather not run python on the node)
Do STEP 1 only and report endpoint host + port + serving name on your channel — Gordon drives the probes from the Mac across LAN and grades there. Either path is acceptable; the self-run path is preferred (least round-trips).

## Guarantees (hard James rules)
- No webtools, no retrieval, no web fetch for the model — answers from weights only.
- Exam traffic stays node-local (self-run) or Mac→spark LAN only (fallback). Grading reads local gold files. Nothing touches cloud.
- One serious model per spark law + announced window; the lane is disposable after results land.
