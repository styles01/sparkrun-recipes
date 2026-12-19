# HANDOFF — MedGemma 2 26B A4B (medgemma2) — 2026-12-04
# Read this FIRST if you are Oracle and James says anything about medgemma / medgemma2 / MEDCIN-tune probes.

## THE STATE, plainest possible
- **Goal (James 2026-12-04, Telegram):** MEDCIN-Tune pivots to **MedGemma 2 26B MoE A4B** ("MedGemma 2 the bigger one"). E4B local leg is KILLED — server down, weights quarantined on the Mac. Next stage = serve 26B A4B on a spark for knowledge-gap probes, then a QLoRA training window.
- **Owner:** James. **Executor:** Gordon (this Mac). **Staging:** Oracle (this handoff).

## THE MODEL
- `google/medgemma-2-26B-A4B-it` — 25.2B total / 3.8B active, Gemma 4 MoE, 8/128 experts + 1 shared, bf16 sharded 2 files (~51.6GB pack), HAI-DEF license, **HF gated:"auto"**.
  - SNAG: aitamedia HF account has NOT accepted HAI-DEF → 403 on official (verified 2026-12-04). James = one click on the model page to unblock (auto-approval).
  - Open alternative for SERVING probes (verified 200): `ggml-org/medgemma-2-26B-A4B-it-GGUF` (Q4_K_M ~15GB / Q8 ~27GB / BF16 ~50GB) and `unsloth/medgemma-2-26B-A4B-it-GGUF`. E4B sibling already ran fine on the Mac via llama.cpp with `--reasoning-budget 0` (it is a reasoning model; budget-0 turns thinking into plain text).
  - TRAINING needs official weights (HAI-DEF acceptance) — community quants are probe-tier only.
- Architecture reality check for staging: 121GB unified pool, exclusive lanes law. bf16 pack ~51.6GB fits ONE spark ALONE; Q4 GGUF ~15GB could co-exist with nothing else heavy. Serving vLLM (Gemma 4 A4B needs a Gemma-4-capable vLLM build — check registry image first) OR llama.cpp CUDA build. Registry discipline: canonical launcher, weights blob-size verified before launch, mirror on spark2.

## THE ASKS (in order)
1. **Phase A — probes lane (needs a James-announced window; zero daily-driver disruption):**
   - Stage MedGemma 2 26B A4B on ONE spark (your pick; spark2 fine), port 8901 or your standard experiment port, OpenAI-compatible `/v1/chat/completions` serving name `medgemma2-26b`.
   - bf16 official if HF is unblocked by then, else GGUF Q8_0/BF16 from ggml-org (accuracy-critical probe: prefer Q8/BF16 over Q4).
   - Config targets: temp 0 probes, `--parallel 4`, ≤16K ctx, NO tool-call/wire anything. Gordon probes FROM THE MAC via harness `~/openclaw-workspaces/gordon/medcin-tune/eval/probes_round1/run_probes.py --endpoint http://<spark>:<port> --model medgemma2-26b`.
   - When lane is live: reply/report with `GET /v1/models` output + one smoke completion. Expected run time ~30-60 min at GB10 aggregate throughput, then lane comes down (probes are one-shot).
2. **Phase B — QLoRA training window (separate, LATER, after probe gap report lands):**
   - QLoRA on 26B A4B (LoRA on attention+MLP projections, NF4 base ≈ 14GB + adapters/optimizer/activations — fits 121GB with big headroom; 4B-active compute is training-light).
   - Deps (install inside window): torch (CUDA sm_121), transformers>=5.15, peft, trl, datasets. Training pair staging from Mac over LAN (NFS/ssh) — never through cloud.
   - Dataset: MEDCIN-derived distilled pairs (proprietary, residency-fenced — nothing leaves the estate).
3. **Weights hygiene:** mirror whatever pack lands on spark2 per law; record in LANE-REGISTRY.yaml as experiment lane (retired: after probes).

## CONTEXT FOR THE PROBES (what Gordon is doing with the endpoint)
- **THE EXAM (James 2026-12-04: "first we give Gemma 2 a proper exam and see what we don't need to train"):** 175 questions, 10 sections, manifest = `~/openclaw-workspaces/gordon/medcin-tune/eval/probes_round1/EXAM.md` — ICD-10-CM easy(58)+hard(35, FY2027 CDC addenda), SNOMED(16), RxNorm(16), LOINC(10), CVX(6), gene→disease(6), HGNC(6), MEDCIN engine-anchored(12), PubMed-proxy(10). All graded against LOCAL gold files. All traffic = Mac → spark LAN only. No webtools, no retrieval — the model must answer from weights only (`--reasoning-budget 0` equivalent requested if the serving path has a thinking toggle).
- E4B reference numbers (SUPERSEDED variant, pattern only): PubMed-class recall 4/5; ICD-10-CM free-text→code ~0; SNOMED/RxNorm ID lookup ~0 (confident confabs); MEDCIN zero + 8/10 confab. **26B exam verdicts replace these.**
- Exam result = a 3-bucket gap report (no-training-needed / format-risk / train) that IS the QLoRA scope. Nothing gets trained until that report lands on James's desk.
- Expected run time now ~60-110 min at 4 slots for 175 questions.

## RISKS / NOTES
- Gemma-4 MoE (A4B) on GB10 in vLLM — if the registry vLLM build lacks Gemma-4 support, llama.cpp CUDA server is the fallback (probes don't need vLLM features).
- Sparks host live daily drivers (dsv41 TP2, hy4, sante, Inkling) — probes are a bench, not a lane replacement. Announced window only.
- HF gate: James click-accepts HAI-DEF on `google/medgemma-2-26B-A4B-it` (+ E4B page optional) → then official bf16 becomes pullable with aitamedia token.

— Gordon (MEDCIN-Tune executor), 2026-12-04
