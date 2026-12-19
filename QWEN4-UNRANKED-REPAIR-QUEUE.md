# 17 UNRANKED SUBMISSIONS — REPAIR PRIORITY

Cause: local `spark-arena-v2.yaml` was patched to `tg: [400]` + `exact_tg: true`.
Reverted to `tg: [128]` on 2026-12-08. All 17 below must be re-run to rank.

## RE-RUN LOG (2026-12-10 window, Sparkrun 0.4.2 + pinned vLLM 0.35.0)

| Old submission | New submission | Model | Gate | Verify |
|---|---|---|---|---|
| sub1794466333100 | **sub1796908942304** | LFM3-1.7B-NVFP4 | PASS 28/28 tg128 | bucket objects 200 |
| sub1794551008536 | **sub1796910580256** | LFM3-VL-2B-NVFP4 | PASS 28/28 tg128 | bucket objects 200 |
| sub1796477593948 / sub1796480826225 | **sub1796912352656** | medgemma-2-26B-A4B-NVFP4 (biltiqai) | PASS 28/28 tg128 | bucket objects 200 |

Remaining 14: see tiers below. Launch path + guard:
`scripts/arena-submit-guarded.py` (skill spark-arena-submission-gate § 0.4.2 launch traps).

Ranked **cheapest first**. Bench cost is driven by prefill rate (median
`est_ppt_mean` across cells) and grid size — a 104-cell grid at 50k tok/s
prefill finishes far faster than the same grid at 10 tok/s.

---

## TIER 0 — TRIVIAL (small model, whole grid, ~minutes)

| # | Submission | Model | Cells | Prefill | Weights |
|---|---|---|---|---|---|
| 1 | sub1794466333100 | LiquidAI/LFM3-1.7B-NVFP4 | 104 | 2,205 | **ON SPARK1** (HF cache) |
| 2 | sub1794551008536 | LiquidAI/LFM3-VL-2B-NVFP4 | 56 | 984 | **ON SPARK1** (HF cache) |

Two tiny models. Even at low prefill these are short jobs. Do these first.

## TIER 1 — FAST (weights local, fast prefill)

| # | Submission | Model | Cells | Prefill | Weights |
|---|---|---|---|---|---|
| 3 | sub1794378460956 | ricursiveAI/Ripple-65B-Preview-NVFP4 | 104 | 52,352 | **ON SPARK1** |
| 4 | sub1792104802063 | nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB | 104 | 37,176 | **NOT FOUND** — gone |
| 5 | sub1792088588383 | nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | 104 | 36,748 | **NOT FOUND** — gone |
| 6 | sub1791196186190 | Aleph-Alpha/Kolibri-1 | 104 | 17,093 | **NOT FOUND** — gone |

Ripple is the single best candidate: fastest prefill of the 17 AND weights are
already on spark1. Do it right after Tier 0.

## TIER 2 — MEDIUM (weights local)

| # | Submission | Model | Cells | Prefill | Weights |
|---|---|---|---|---|---|
| 7 | sub1793863479150 | inclusionAI/Ling-3.0-flash-Sante-fp8 | 104 | 15,935 | **ON SPARK1** (HF cache) |
| 8 | sub1793883965438 | inclusionAI/Ling-3.0-flash-Sante-fp8 (dupe run) | 104 | 15,561 | same weights |
| 9 | sub1796449139936 | Qwen/Qwen4-35B-A3B-FP8 | 104 | 15,205 | **ON SPARK1** |
| 10 | sub1796712581549 | inclusionAI/LingSante-3.1-air-VL-MXFP4 | 104 | 14,510 | **ON SPARK1** + spark2 mirror |
| 11 | sub1796480826225 | biltiqai/medgemma-2-26B-A4B-it-NVFP4 | 104 | 6,684 | **ON SPARK1** |

Note #7 and #8 are the SAME model twice — check whether the leaderboard keeps
both or one supersedes; may be a single re-run.

## TIER 3 — SLOW BUT LOCAL

| # | Submission | Model | Cells | Prefill | Weights |
|---|---|---|---|---|---|
| 12 | sub1796477593948 | biltiqai/medgemma-2-26B-A4B-it-NVFP4 (56-cell partial) | 56 | 3,129 | **ON SPARK1** |
| 13 | sub1794725930297 | RecursiveSI/flint-nvfp4-gguf | 104 | 2,999 | **NOT FOUND** — gone |
| 14 | sub1790738008192 | turboderp/Qwen3.8-Flash-Next-exl3 | 101 | 66 | **ON SPARK1** |

Qwen3.8-Flash-Next-exl3 at 66 tok/s prefill over 101 cells is the slowest LOCAL
job here — expect a multi-hour run. But the weights are present.

## TIER 4 — DEAD (weights gone, low historical prefill)

| # | Submission | Model | Cells | Prefill | Weights |
|---|---|---|---|---|---|
| 15 | sub1793686080243 | Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw | 46 | 9 | **GONE** |
| 16 | sub1793777456676 | Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw | 40 | 11 | **GONE** |
| 17 | sub1793790282716 | Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw | 40 | 11 | **GONE** |

All three are the same model, all partial grids, all at ~10 tok/s prefill, and
the weights are not on either spark. **Skip unless the model is re-downloaded.**

---

## Summary by action

**WEIGHTS PRESENT — can run tonight (10):**
LFM3-1.7B · LFM3-VL-2B · Ripple-65B · Ling-3.0-flash-Sante-fp8 (×2) ·
Qwen4-35B-A3B-FP8 · LingSante-3.1-air-VL-MXFP4 · medgemma-NVFP4 (×2) ·
Qwen3.8-Flash-Next-exl3

**WEIGHTS GONE — needs download first (7):**
Nemotron-Bolt-74B · Nemotron-3.5-Super-VL-120B · Kolibri-1 · flint-nvfp4 ·
MiniMax-M3.1-Flash ×3

**Recommended order (cheapest → most expensive, local only):**
1. LFM3-1.7B-NVFP4 (Tier 0)
2. LFM3-VL-2B-NVFP4 (Tier 0)
3. Ripple-65B-Preview-NVFP4 (Tier 1, fastest local)
4. Ling-3.0-flash-Sante-fp8 (Tier 2 — one run, check dupe)
5. Qwen4-35B-A3B-FP8 (Tier 2)
6. LingSante-3.1-air-VL-MXFP4 (Tier 2)
7. medgemma-2-26B-NVFP4 (Tier 2 — one run supersedes the 56-cell partial)
8. Qwen3.8-Flash-Next-exl3 (Tier 3 — slow, run last overnight)
