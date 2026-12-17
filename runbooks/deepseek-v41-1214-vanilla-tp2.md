# Runbook — DeepSeek-V4.1-Flash-1214 · VANILLA reference · TP2 2x DGX Spark [PUBLISHED]

The pre-ablit reference lane (boot55-class). Used as the vanilla twin/reference: top-k agreement
reference side, refusal-behavior reference, and the arena vanilla leg.

> **Recipe contract:** [`recipes/deepseek-v41-1214-vanilla-tp2.yaml`](../recipes/deepseek-v41-1214-vanilla-tp2.yaml) — fire-ready launcher recipe for this lane (HEAD/WORKER/SPEC/KV/DOCKER_ENV as fired on boot).

## Identity
- Pack: `ablit1214-avifenesh-vanilla-assembled-20261217` (BOTH nodes; spark2 copy trash-verified):
  sha-verified reassembly vs MANIFEST.sha256.pre-ablit-20261215; 85 hardlinks from the resident pack
  (unchanged by v4) + 27 vanilla overlays from trash/ablit1214-avifenesh-vanilla-v5 + index.json
  187edaf9 (pre-ablit). 113/113 file list, 406,749,975,343 B. 0 plain-BF16 modules.
- HF card (published 2026-12-17, commit c5e8832):
  https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw — carries the Refusals &
  safety status baseline section (refusals fully present by design; pre-dose reference).
- Engine: image `dsv41-serve:v52rc-c1214` (v52rc lineage + ONLY the ~10-line compressor shim; plain
  v52rc cannot load the 1214 pack). Same mode fields as the uncensored lane.
- SERVED: `dsv41 DeepSeek-4.1-Flash vision` (no -Ablit name — truthful naming, owner order #8).

## Fire
```bash
cd /home/jaita/dsv41_recipe && HEAD=10.200.0.1 WORKER=10.200.0.2 \
MODEL_DIR=/home/jaita/trash/ablit1214-avifenesh-vanilla-assembled-20261217 TEXT_ONLY=0 \
SPEC='{"method":"dspark","num_speculative_tokens":6,"draft_parallel_config":{"tensor_parallel_size":2}}' \
UTIL=0.85 MAX_SEQS=3 KV_BYTES=1400000000 \
DOCKER_ENV='VLLM_EXL3_MOE_SMOE_SHARED=1 VLLM_EXL3_MOE_FUSED=1' \
IMAGE=dsv41-serve:v52rc-c1214 SERVED='dsv41 DeepSeek-4.1-Flash vision' \
bash scripts/launch/dsv41_tp2.sh up
```

## Notes
- Real-wire record: under Loca's real 21.6-30.6k composite wire BOTH packs failed on v52rc-c1214-era
  serving (the long-shape probe) — ablit EXONERATED. The v6 engine + patch 0039 fixes the wire-shape
  class (v6 arm battery A/A2 PASS on the same bytes); the vanilla branch on v6 exists as the arm-1
  lane (topk-ablitv6-vanbase reference).
- 1214 construction note: routed w1/w3 K=2-heavy bit plan (~61% at ~2-bit) is the known quality tax
  vs the 1017 plan; re-plan requant path is documented in HANDOFF-20261217 §11 if the owner wants it.
