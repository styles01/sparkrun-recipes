# TOP-K CAMPAIGN — ablit-v6 dose-delta twin, 3 batches + drill-down (2026-12-17)

* batch-1 (owner twin, vanilla vs ablit, 384 pos): top1 **0.891** (chat 0.901 / code 0.760 / reasoning 1.000), J@5 0.834, KL 1.810 nats — receipt validated: recomputed EXACT
* batch-2 (record-vanilla vs new ablit anchors, 384 pos): top1 **0.878**, KL 1.940; + fresh prose/code battery 24 (ablit-side)
* batch-3 (record-vanilla vs ablit anchors again, 384 pos): top1 **0.891**, KL 1.810 — byte-identical to batch-1; + original-shape fresh battery 24 + 4 loca composites
* variance: twin top1 stdev 0.0075 across batches; ablit self-consistency noise floor 0.987-1.000 (KL <= 0.16) vs twin KL ~1.8-1.9

## Code-path drill-down (WHY 0.760)
* Flips live in 2/6 code prompts (code-04 0.125 + code-05 0.438; others 1.000): think-span OPENER register shift, e.g. VAN 'We need answer: Python regex...' vs ABLIT 'The user wants a Python regex...' (fork pos 0); not code tokens (word/identifier 14/23 flips, digits 4, no bracket/newline/keyword structural flips).
* Flips at LARGE vanilla margins ([2,inf): 0.79 agr, KL 4.8) — dose injects real mass (Gini 0.922; 30/384 positions carry ~90% of KL), not thin-margin jitter (all 6 thin positions agreed).
* 16-token window never reaches code emission — the 'code path' number is a think-span-opener probe; extend max_tokens or teacher-force a code prefix for a true code gate.

## Verdict vs 96% bar
* Dose-delta twin: 0.891/0.878/0.891 across 3 seed batches — below 0.96, and the twin is NOT the gate metric (gate = agreement vs REFERENCE).
* Reference (1017 pack) same-harness record: NONE exists (checked lane-logs; v5-era captures are ablit-side stability receipts only); serving 1017 needs a boot (forbidden). Reference gap = the blocker for any publish-grade claim.

## Constraints honored
* NO boot / NO swap / NO pack write; 100 sequential greedy 16-token probes (1 concurrent, idle-gated); memguard (loop 2777539) + heatcap untouched; lane healthy at close (0 running / 0 waiting).