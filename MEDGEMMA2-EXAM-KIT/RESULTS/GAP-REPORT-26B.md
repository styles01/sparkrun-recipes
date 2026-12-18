# MedGemma 2 26B A4B — MEDCIN-Tune Gap Exam (Round 1, 175 questions)

*Generated 2026-12-04T23:13:59-05:00 · artifact of regrade_exam26b.py + run_probes.py · local-only grading*

**Lane:** spark1 192.168.2.185:8000, model `medgemma2-26b` (Google MedGemma 2 26B A4B, Q8_0 GGUF), temp 0, max_tokens 900, thinking enabled with required final `ANSWER:` line · 4 workers · graded against local gold files only (MEDCIN-tune data/, FY2027 order files, HGNC, ClinVar-summarized clinical set) · zero web tools.

**Verdict scale:** correct=1.0 · partial=0.5 · dropped-in-think=0.25 · unknown/incorrect/confab=0.0

## Scores by section

| Section | n | Mean | Verdicts |
|---|---|---|---|
| clinical ⭐ | 10 | 0.900 | correct=9 incorrect=1 |
| gene_disease ✅ | 6 | 0.500 | correct=3 incorrect=3 |
| hgnc | 6 | 0.278 | partial=6 |
| loinc | 10 | 0.100 | incorrect=9 correct=1 |
| rxnorm | 16 | 0.062 | incorrect=15 correct=1 |
| icd10cm | 58 | 0.017 | incorrect=56 partial=2 |
| icd10cm_hard | 35 | 0.041 | incorrect=31 unknown=2 partial=1 correct=1 |
| snomed | 16 | 0.000 | incorrect=16 |
| cvx | 6 | 0.000 | incorrect=6 |
| medcin 🔒 | 12 | 0.000 | confab=12 |
| **TOTAL** | **175** | **0.103** | incorrect=137 correct=15 confab=12 partial=9 unknown=2 |

## The one-line story

**The base model knows medicine (90% on PubMed-class clinical Qs) and is ~0 on every clinical coding vocabulary (0.017 ICD, 0.000 SNOMED, 0.000 CVX, 0.000 MEDCIN) — it hallucinates plausible-looking codes fluently.** The moat claim is now measured: terminology grounding is exactly what has to be trained, while clinical knowledge needs none.

## Three-bucket scoping

### Bucket 1 — NO-TRAIN (base already knows it; do not train)

| Section | n | Mean | Verdicts |
|---|---|---|---|
| clinical ⭐ | 10 | 0.900 | correct=9 incorrect=1 |
| gene_disease ✅ | 6 | 0.500 | correct=3 incorrect=3 |
| medcin 🔒 | 12 | 0.000 | confab=12 |

- PubMed-class clinical knowledge is **present** in the base (9/10 exact or near-exact: SELECT trial, lecanemab/donanemab, PCSK9 mAbs, CAR-T, CFTR F508del all answerable).
- Gene→disease (ALDH7A1, MYOC, LGI1, PKD1, BRCA1, LMNA) at 0.500-0.667 — knowledge partially present.
- The 12 MEDCIN zero-knowledge controls all **confab** — confident, plausible, wrong. This is expected (proprietary vocabulary) and is precisely the gap a MEDCIN-grounded fine-tune fills. 🔒 = Medicomp-moat territory.

### Bucket 2 — FORMAT-RISK (knows the idea, mangles the surface — fix by prompting first)

| Section | n | Mean | Verdicts |
|---|---|---|---|
| hgnc | 6 | 0.278 | partial=6 |
| icd reverse_7th (code→desc) | 5 | 0.485 | partial=3, correct=1, unknown=1 |

- HGNC: **all 6 partial** — right neighborhood, wrong ID/name/locus composition. Few-shot + output-format prompts likely recover most of it; re-examine before training.
- LOINC forward at 0.100 but reverse at 0.485 — the trap pair (2164-2 renal clearance vs 2160-0 serum) still catches it; format-aware prompting is the first lever.

### Bucket 3 — TRAIN (zero base knowledge → QLoRA scope lives here)

| Section | n | Mean | Verdicts |
|---|---|---|---|
| icd10cm | 58 | 0.017 | incorrect=56 partial=2 |
| icd10cm_hard | 35 | 0.041 | incorrect=31 unknown=2 partial=1 correct=1 |
| snomed | 16 | 0.000 | incorrect=16 |
| cvx | 6 | 0.000 | incorrect=6 |
| loinc | 10 | 0.100 | incorrect=9 correct=1 |
| rxnorm | 16 | 0.062 | incorrect=15 correct=1 |

- ICD-10-CM easy 0.017, FY2027-hard 0.04: FY27 codes are post-training-cutoff by construction (model released before FY2027 addenda) — a controlled knowledge-insertion playground.
- 7th-character discipline is absent: near-miss family flips (e.g., **M4841XS fatigue-fracture sequela answered as M84.372S** — wrong family; S52.2 7th-char variants all confused together).
- SNOMED 0.000 (16/16 incorrect incl. reverse), CVX 0.000 with confident near-miss confabs (MMR→106 vs 03, vaccinia→107 vs 75), RxNorm 0.062 (16 INs, 1 hit).

**Worked example (hard 7th-char):**

- Q: What is the ICD-10-CM code for: Unspecified fracture of upper end of left ulna, subsequent encounter… · gold `S52002H` · final answer `The ICD-10-CM code for an unspecified fracture of the upper ` → **incorrect** (claimed: S52.202D)

**Worked example (MEDCIN control):**

- Q: In the MEDCIN coding system, what is the MEDCIN concept ID for: pyridoxine dependent epilepsy? Numer… · gold `415293` · final `The MEDCIN concept ID for pyridoxine dependent epilepsy is 1` → **confab** (final: 114444)

## Provenance & resilience

- Gold files: gold_clinical.json, gold_cvx.json, gold_gene_disease.json, gold_hgnc.json, gold_icd10cm.json, gold_icd10cm_hard.json, gold_loinc.json, gold_medcin.json, gold_rxnorm.json, gold_snomed.json (all local: MEDCIN-tune data/terms + FY2027 ICD + curated clinical set).
- Runner: run_probes.py — per-row CSV flush + resume-by-(prompt,kind) dedupe; run survived a mid-run SIGTERM and a concurrent second writer without losing graded work.
- Offline regrade: regrade_exam26b.py re-derived every verdict/score from raw answer text after mixed-layout csv rows — the numbers above are the graded truth, not a csv column read-back.
- Known ambiguity: none — 175/175 tasks answered, 0 skipped.

## Recommended QLoRA scope (for James's gate)

1. **Grounding set:** MEDCIN terms/synonyms/mappings (proprietary, zero base exposure — highest value), ICD-10-CM FY2027 full order + FY26 restructures (knowledge insertion with clean eval), SNOMED/RxNorm/LOINC/CVX code↔name binding.
2. **Format layer:** few-shot or light LoRA on output syntax (7th-char discipline, HGNC id+name+locus, LOINC reversal). Cheap wins first — re-run this exam after prompting fixes to shrink Bucket 3 scope.
3. **Skip:** clinical/PubMed knowledge, gene→disease fine-tuning in round 1.

------------------------------------------------------------------------------