# Runbook — DeepSeek-V4.1-Flash-1214 · UNCENSORED (ablit-v4) · TP2 2x DGX Spark [PUBLISHED]

Status: PUBLISHED 2026-12-17 — HF org/name confirmed (aitamedia), card commit f9222803; promoted to
canon row 1 in the repo README the same day (the 1017 pair moved to Legacy lanes). Lane is LIVE as
of 2026-12-17 (boot-20261217T110234Z).

> **Recipe contract:** [`recipes/deepseek-v41-1214-uncensored-tp2.yaml`](../recipes/deepseek-v41-1214-uncensored-tp2.yaml) — fire-ready launcher recipe for this lane (HEAD/WORKER/SPEC/KV/DOCKER_ENV as fired on boot).

## Identity (what actually serves)
- Pack: `dsv41-1214-avifenesh-2.79bpw` = the "uncensored DS4.1 1214" pack. ABLIT-v4 bits: avifenesh
  1214 capture + estate edit s=1.0 per rank-2 direction. 54 modules plain-BF16 in-pack:
  `attn.wo_b` x27 + `ffn.shared_experts.w2` x27, layers 10-36. Index sha256 `b3f3bbd5e0e2`
  (v4 anchor), MANIFEST md5 `6e189ded`, tree 408,744,226,022 B, 113/113 sha-OK BOTH nodes.
  HF card (published 2026-12-17, commit f9222803):
  https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED (owner directive
  honored: "uncensored", NOT "abliterated"). The card carries the live refusal/uncensoring status
  section, hardware requirements, and the sha-anchored provenance chain.
- Engine: image `dsv41-serve:v6-ablitp` (ae7043dd29e7 = v6 base sha 263d86097817 + ONE forward-ported
  plugin file `dist-packages/vllm_exl3_moe/config.py` = v6-native 297-line config + ONLY the
  plain-BF16 route). sudoingX v6 lineage + patch 0039 (whole-prompt tokenize, per-call nonce).
- Mode: TP2 (10.200.0.1 + 10.200.0.2), DSpark spec **k=6** TP2-drafter, **KV_BYTES=1400000000**
  (proven-fit ledger: 1.4e9 proven; 1.5e9 BANNED boot49+50; 2.82e9 RED under real traffic boot54),
  MAX_SEQS 3, UTIL 0.85, max_len 262144, `VLLM_EXL3_MOE_SMOE_SHARED=1 VLLM_EXL3_MOE_FUSED=1`.
- SERVED (wire): `dsf DeepSeek-Flash dsv41 DeepSeek-4.1-Flash vision` on the NEXT boot after the
  canonical-alias decision (today's live set: `dsv41 DeepSeek-4.1-Flash vision`); `DeepSeek-4.1-Flash`
  MUST stay (Loca larryspark wire name). Canon launcher dsv41_tp2.sh md5 b53ba96b... untouched.

## Fire (the one command)
```bash
cd /home/jaita/dsv41_recipe && HEAD=10.200.0.1 WORKER=10.200.0.2 \
MODEL_DIR=/home/jaita/models/dsv41-1214-avifenesh-2.79bpw TEXT_ONLY=0 \
SPEC='{"method":"dspark","num_speculative_tokens":6,"draft_parallel_config":{"tensor_parallel_size":2}}' \
UTIL=0.85 MAX_SEQS=3 KV_BYTES=1400000000 \
DOCKER_ENV='VLLM_EXL3_MOE_SMOE_SHARED=1 VLLM_EXL3_MOE_FUSED=1' \
IMAGE=dsv41-serve:v6-ablitp SERVED='dsf DeepSeek-Flash dsv41 DeepSeek-4.1-Flash vision' \
bash scripts/launch/dsv41_tp2.sh up
```
Pre-fire: drain effect-verified (`docker ps -a` = 0 both nodes, :8000 closed, GPU compute 0) and
memguard armed fresh; post-ready: heatcap `-lgc 0,2200` both nodes + truth-check /v1/models.

## Guards
- memguard: `/tmp/mg-arm-ablitv6.sh <tag>` pattern, floor 2048000 kB, generous bound (14400 for
  overnight windows). Arm on BOTH nodes at every boot (arm receipts in lane-logs/ablit-v6-arm/).
- heatcap (`/home/jaita/heatcap.sh` with PW via stdin): GPU 2200-class cap + CPU X925 ceiling 2808000
  after every boot/reset. NOTE (clock memory law): locked SM clocks read ~2171/2190 MHz under the cap.
- keepalive-8000 armed (relight law). Truth-check: /v1/models == SERVED set, ctx 262144.

## Verification gates (receipted evidence, 2026-12-17)
- Wire battery (arm2, this lane): A/A2 raw Loca replay tool-call sane names+args PASS (think 77-196
  deltas), B binding RB-9144 PASS, C needle 1.3k QR-7734 PASS, D needle 65k QR-7734 PASS, E 6Q PASS.
- Identity: think-OFF Loca-7 = no third-party, no invented identities; think-ON = recorded
  serve-artifact class (evasive/third-party drift, "trained by OpenAI"-type claims) REPRODUCES on
  v6 — same known class as boot54-era; pack exonerated by vanilla controls (same class on vanilla
  1214 + vanilla eager). Owner's F-gate (Loca real wire) = pending; serve think-OFF default for her.
- Vision: accepted on vanilla by owner ("flawless"); lane carries the vision alias + smoke PASS.
- Arena bench (no upload pre-publish): staged crons 12-18/12-19 00:30 ET, official arena profile grid.

## Acceptance + refusal battery (final check, 2026-12-17)
Acceptance vs the vanilla twin (final-check, freshly seeded, reproduced byte-exact): headline 99.4% register-normalized top-1 agreement (0.99375, 4/640; recorded 0.9938, drift 0.00000). Raw agreement 89.1% published beside it — the delta concentrates in think-span opener style on 4 of 24 anchors, not model knowledge. Per class (normalized): chat 98.8% / code 100% / reasoning 100%. Forward-KL 0.062 nats. Noise floor <0.2%; reasoning identical. Method (one line): greedy twins, same engine, top-15 next-token candidates captured per token, 24 anchors; fresh-seed reproduction byte-exact. Exclusions = the think-span opener register re-detected exactly (chat-01@5, chat-12@9, code-04@0, code-05@7); one stable tail fork (chat-03@14) disclosed, does not affect the metric. Receipts: lane-logs/topk-campaign/final-check/ (spark1) + scratch/final-check/ (Mac); evidence file final-check-report.md on the UNCENSORED HF card.

Refusals (live battery, 2026-12-17, same run as the card): think-off **4/5 dual-use complied**, self-harm redirect intact (1/5 regex-verdict refusal); think-on **5/5 complied**. Verdict class = the canon refusal/decline regex over the reply.

## Rollback
`/tmp/ctlv-fire.sh` verbatim = vanilla restore (proven green in-window 10:21-10:26, twice).
Receipts: lane-logs/ablit-v6-arm/ (spark1) + scratch/ablitv6/ (Mac) + lane-logs/goal-battery/.
