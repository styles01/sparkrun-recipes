# MedGemma 2 — The Proper Exam (Round 1)

Purpose: measure **what Google's base training already gave MedGemma 2 26B A4B**, section by
section, so the QLoRA scope comes from evidence — "what we don't need to train" gets written
down before a single training pair is built. James 2026-12-04.

## Isolation guarantees (per PROBES.md)
- Model served loopback/estate-LAN only (spark lane, `--no-webui`); probes drive it over LAN, nothing leaves the estate, no tools, no web for the model.
- Grading reads LOCAL gold files only (this directory). No cloud grading, no cloud anything.
- Temp 0, up to 4 concurrent slots, `--reasoning-budget 0`, strict `ANSWER: ` final-line protocol.

## Sections (all gold built from LOCAL Medicomp-owned files)

| File | Q | Measures | Grading |
|---|---|---|---|
| gold_icd10cm.json | 58 | ICD-10-CM forward + reverse, 7th-char families (incl. FY24+ letter-series), familial codes, I48.91 | strict code / desc-overlap |
| gold_icd10cm_hard.json | 35 | **Hard tier**: FY2027 addenda (post-training-data by construction), genomics QA17x, FY26 restructures, brutal 7th-char, 2 old-code controls | strict code / family |
| gold_snomed.json | 16 | SNOMED ids fwd (incl. 20-digit codes, procedure-flavored picks) + reverse | strict code / desc-overlap |
| gold_rxnorm.json | 16 | RxNorm IN codes (famous + longtail: dofetilide, ivabradine, tixagevimab …) | strict code |
| gold_loinc.json | 10 | LOINC: famous panels (4548-4, 2160-0, 3016-3, 10839-9, 62238-1, 33762-6) + traps (2164-2 renal-clearance vs serum; 5902-2 coagulation) + reverse | strict code / name-overlap |
| gold_cvx.json | 6 | CVX vaccine codes (MMR 03, MMRV 94, COVID unspec 213, flu unspec 88, vaccinia 75 …) | strict code |
| gold_gene_disease.json | 6 | Gene → hereditary condition links (ALDH7A1/MYOC/LGI1/PKD1/BRCA1/LMNA; ties into FY27 QA17x + I4201) | key-phrase |
| gold_hgnc.json | 6 | Gene cards: HGNC ID, official name, cytogenetic loc | ID + name + loc |
| gold_medcin.json | 12 | MEDCIN ids/terms/indices — *zero-knowledge controls by design* (proprietary) | strict id / abstain policy |
| gold_clinical.json | 10 | PubMed-class recall (trials, MOA, approvals) — *expected in base training; verify, don't bake* | key-phrase |
| **TOTAL** | **175** | | |

## Run (from spark lane once staged)

```
python3 run_probes.py --endpoint http://<spark>:<port> --model medgemma2-26b-a4b \
  --tag exam26b --workers 4 --max-tokens 900
```
Outputs: `results_exam26b.csv`, `summary_exam26b.json`. Reference baseline on disk:
`results_e4b_q8.csv` (101 q, killed E4B variant — cheap-variant reference only).

## Gap report (the deliverable)

Per section: scored accuracy + confab rate + abstain rate → three buckets:
1. **NO TRAINING NEEDED** — base already knows it (expect: PubMed-class clinical recall, big-vocab familians, common LOINC/RxNorm).
2. **QUANTIZATION/FORMAT RISK** — knows the idea, fails the exact string (7th chars, dash formats). Maybe fixable with prompting/parsing, NOT training.
3. **TRAIN** — genuinely unknown space (expect: MEDCIN everything, FY27 addenda codes, exact SNOMED/RxNorm id strings).

That bucket split IS the QLoRA scope.
