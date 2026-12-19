# Runbook: NemoChonk-Nano 95B (TandemEngine EXL3 Hybrid 3.14) — Estate Adaptation

**Status: STAGED-UNVERIFIED — 2026-12-20.** Weights staged on spark1; no lane served; the
daily lanes (dsv41 spark1:8000 TP2, spark2 media) were untouched.

## What this is
Mistral 5 "NemoChonk-Nano" 95B MoE (6.7B active, 1M ctx ceiling, Pixtral-30L vision) served by
TandemEngine (0xBakeer/TandemLLM) on ONE GB10. Candidate replacement for the qwen-fn
function-serving lane. Trigger: https://x.com/0xBakeer/status/2133981885122662796

## Estate deltas vs upstream (all MUST stay true)
1. **Engine = v0.23.1, pinned.** v0.23.0 NaN bugs; v0.24.0 = Muse sidegrade only. Pin via
   `curl -fsSLO .../v0.23.1/install.sh && bash install.sh --update --yes`.
2. **max_model_len = 262144 EXPLICIT** (engine default 8192; upstream bench 131072).
3. **Pack layout (spark1):**
   - Hybrid 3.14 → `/home/jaita/models/tandem-nemochonk-nano-exl3-hybrid-3.14` (45.94 GB)
   - H2 overlay → `/home/jaita/models/tandem-nemochonk-nano-exl3-h2-overlay` (3.27 GB)
   - distinct from `/home/jaita/models/nemochonk-95b-a7b-uncensored` (59 GB MXFP4 sglang staging)
4. **All gates on boot** (wrapper): drain-gate (dsv41 L5 owner-ordered teardown first),
   explicit max-len, TRUTH-CHECK served name, heatcap 2171/2190 MHz, keepalive re-arm.
5. **Port law :8000** (the router shim :8010 still fronts it for vision calls).

## Fit (computed, 121.6 GiB usable)
| cfg | weights | KV ×8 | total | headroom |
|---|---|---|---|---|
| 64k×8 | 39.8 GiB | 2.1 | 59.8 (+18 OS/ws) | fits |
| **262k×8 (law)** | 39.8 | 8.2 | 66.0 | **55.6 GiB free** |
| 1M×8 | 39.8 | 33.0 | 90.8 | 30.8 (unproven upstream) |

KV = 4,224 B/tok (8 DSA sparse-MQA FP8 layers + 32 linear-attention state layers).
Vision trunk + MTP head (85 MB) inside the weights file; no separate drafter budget.

## Speed honesty (upstream tables, author-stack)
- solo = 50.9 plain; 72-81 WITH MTP spec ×1.42; **×4 = 151-163 agg; ×8 = 208-248 agg
  = 26-31 tok/s per user** (thin for agent turns; fine for 1-2). Prefill 2.9-3.4k @64k.
- No third-party reproduction yet. Flash-Next 1-box (Aeon attested): solo 60.1/60.6, c8 144-218.
- vs qwen-fn (TensorFold v1.3.7, 52-56 measured): capability up (AA 35.7 vs 28.2),
  spec-decode 72-81 vs 52-56 measured, but **0 tool-call correctness receipts** upstream.

## Falsifying experiment (owner-names the window; dsv41 DRAINED first)
1. `bash scripts/tandemnano-canonical.sh up --pack hybrid` (drain-gate + truth-check + caps)
2. Real agent battery: bracket_args tool calls ×10, 24k system prompt, 32k needle recall,
   vision probe (the fontsheet), 3× benchy cells (64k/262k)
3. Gate: ≥95% tool-call parse rate + clean needle + stable 30 min under 3 lanes.
4. Verdict lands in the ledger; promotion past EXPERIMENT needs the owner's crown.

## Rollback
`bash scripts/tandemnano-canonical.sh down` → dsv41 relight via `~/launchers/dsv41.sh`
(boot55-class; keepalive + memguard as usual). Packs stay on disk (weights = small).
