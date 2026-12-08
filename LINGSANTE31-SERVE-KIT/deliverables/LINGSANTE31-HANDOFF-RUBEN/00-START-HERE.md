# 00-START-HERE — LingSante-3.1-air-VL serving package (for Ruben)

You are inheriting the estate-verified serving setup for **inclusionAI/LingSante-3.1-air-VL**
(124B total / 5.5B active, healthcare VL hybrid `bailing_moe_v3_vl`, 256K context) on one
DGX Spark GB10 (sm_121). This is the exact stack that was validated + arena-benched on the
larryspark estate on 2026-12-08. Follow RUNBOOK.md; this file is the map and the trap list.

## THE 30-MINUTE PATH
1. `hf download inclusionAI/LingSante-3.1-air-VL-MXFP4 --local-dir <your/pack/dir>` — OFFICIAL pack only (69.58 GB, 50 shards). Pin + record the rev.
2. Byte-verify: `python3 scripts/lingsante31-pack-verify.py` (edit the two path constants) — must print PRIME-style ALL EQUAL / VERIFY: PASS. No verify, no boot.
3. Boot with the launcher template (`scripts/lingsante31-airvl-canonical-launcher-template.sh`, adjust `PACK`/paths): `... start --go`, then post-boot checklist in RUNBOOK.md §4.
4. Probes: `python3 scripts/probes_ling31.py` (arith 42/391, 2-color vision, thinking 33,033, coherent prose, tok/s).
5. Agent batteries when you trust the lane: `agent_test_driver.py` then `longctx_agent_driver.py`.

## THE TRAP LIST (each of these will produce fluent-looking garbage or crashes — the failure mode is "boots clean, text is soup")
- **A self-quantized pack is the #1 killer.** The estate's own MXFP4 requant failed exactly here:
  double-quantized experts (bf16→fp8→mxfp4), over-broad `modules_to_not_convert`, renamed vision
  tensors. Use ONLY `inclusionAI/LingSante-3.1-air-VL-MXFP4`. If you must quantize anything, do not
  call it LingSante; validate layer-by-layer against the official pack first.
- **Engine vintage matters.** vLLM 0.32-era stacks garble this model: the routed-expert SwiGLU-clamp
  fix (#65088, merged 2026-11-05) and the Ling VL rework (#65848) are missing in older trees, and the
  Marlin MXFP4 MoE path is a known garbler on GB10 (inclusionAI/Ling issue #26; FlashInfer-native path
  is the correct one). Our validated route uses **SGLang** (flashinfer_mxfp4 MoE) with the pinned
  image below; upstream vLLM ≥ v0.33/0.34 is the vLLM-shaped alternative (community-verified, not ours).
- **No speculative decoding** on this model family (VL ships no MTP; enabling MTP = kernel crash +
  0 % acceptance — verified twice).
- **Port discipline**: serve on :8000, teardown-first, one CUDA rank per box. A leftover lane holding
  :8000 makes later boots land on the WRONG server silently (we hit this: the arena client's
  model-list[0] resolution masked the target mix).
- **Offline containers need the hub cache PRIMED from the verified pack** (`prime_lingsante31_hub.py`)
  — blobs named by etag, refs/main = pinned rev, snapshot symlinks resolve.
- **Language-lock in the system prompt** for agent deployments: one observed failure class was an
  embedded "reply in French" injection at ~60k context being partially followed without a lock; with a
  LANGUAGE-LOCK system line it was clean (retested, 0 non-ASCII).

## WHAT "WORKING" MEANS (acceptance, all reproducible from these scripts)
- Pack gate: 50/50 shards byte-exact, config == official reference.
- Probes: 42 / 391 exact; 2-color vision exact; thinking channel lands 33,033; coherent prose, no soup.
- Agent series 6/7+ (T1 tool round-trip executed; T2 continuity; T5 80k needle; only fine-grained
  pixel-metrology vision is a known model limitation).
- Long-context battery: needles at head/mid/end across 60k–200k chars, growing-session recall,
  original failure prompt ("The capital of France is") fluent, zero loop/non-ASCII flags.
- Arena (if you bench): see RESULTS/BENCH-ARENA.md — our card: sub1796712581549.

## FILES
- RUNBOOK.md — the full operating doc (launch/stop/status/verify, serving contract, checklists).
- recipe/lingsante31-airvl-mxfp4-sglang.yaml — validator-legal arena recipe (registry: @styles01).
- scripts/ — launcher template + verify/prime/probes/agent/longctx drivers.
- RESULTS/ — bench card, validation log (our numbers + findings), live-work exhibit from the owner's
  own agent session (Loca) running the model.
