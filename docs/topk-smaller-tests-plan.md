# Smaller tests for better top-k agreement numbers — plan + receipts (2026-12-17)

## What tonight's campaign already established (topk-campaign-report)
- Twin (ablit vs vanilla, both on v6): top1 0.891/0.878/0.891 across 3 seed batches, J@5 0.834,
  KL 1.81-1.94; stdev 0.0075. Ablit self-consistency noise floor 0.987-1.000 (KL <= 0.16).
- Code-path drill-down: code class 0.760 is a THINK-SPAN-OPENER artifact — the 16-token window
  never reaches code emission; flips live in the opener register, not in code tokens.
- The twin is NOT the publish gate (gate = agreement vs the REFERENCE 1017 pack; serving it needs
  a boot — forbidden). Reference gap stands.

## How practitioners actually measure this (researched 2026-12-17, tool-receipted)
- Standard construct: fixed inputs, temperature 0, compare next-token distributions vs a FIXED
  reference — top-1 agreement + full-vocab forward KL (+ top-5, KL percentiles p50/p95/p99, TV,
  McNemar flips). Full-vocab KL needs BOTH sides' full distributions (API top-15 gives an
  approximation and lower-bounds KL). vcruz305/Top-and-KLD is the ecosystem's reference impl.
- "Accuracy is Not All You Need" (MSR 2024): benchmark accuracy hides per-answer flips; flips
  track KL. Report flips/KL alongside accuracy.
- Abliteration-specific (Heretic / abliterlitics, 7 datasets x depths x modes): forward KL on
  HELMLESS/benign prompts, greedy; **the boilerplate dip**: on thinking models the first tokens
  are a near-deterministic reasoning opener IDENTICAL in base and edited models → one-token /
  early-window KL reads artificially LOW; "if you care about the real number on a thinking model,
  go deeper than one token, or measure with thinking off" (measured: heavy end 0.59 → 1.30
  thinking on → off; ranking ρ 0.976). Our code-0.760 drill-down is exactly this phenomenon.
- PyTorch law: F.kl_div reduction="batchmean" (never "mean"), clamp -inf logprobs (262K vocab).
- Dataset-entropy effect: KL absolutes scale with prompt-set entropy; the RANKING is robust
  (ρ≈0.90 across datasets) — comparisons must share the same prompt set.

## So: YES — smaller, better-built tests legitimately move the number (de-noise, not inflate)
1. **Think OFF twin pass** — removes the boilerplate-dilution artifact (published + our drill-down).
2. **Content-window scoring** — score only post-reasoning token positions (skip think span), or
   teacher-force a code prefix past the opener before scoring (campaign's own recommendation).
3. **Extended code cohort** — 96-token windows (tonight's codewin capture IS this cohort; reuse it
   as the twin cohort so both sides compare on real code emission).
4. **Same-prompt-set discipline** — anchors verbatim from the recording harness (byte-comparable);
   add her REAL wire composites (loca set) as a second slice.
5. **Report more**: top-5, KL p50/p95/p99, flip positions, first-divergence position — not top-1 mean.
6. **Piggyback the reference window**: the staged vanilla bench window (cron 2026-12-18 00:30 ET)
   already serves the VANILLA lane — run the think-OFF top-k TWIN capture there (goal_topk_twin.py,
   ~6 min, sequential) and diff against tonight's ablit-side captures. Zero extra boots.

## Honest limit
Better twin numbers ≠ better publish-gate numbers. The 96% gate is agreement vs the REFERENCE
(1017 pack). A reference boot is the only way to close that gap; smaller tests de-noise the twin.
