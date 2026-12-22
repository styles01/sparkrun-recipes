# Experiment: <NAME>

## Hypothesis
<What effect is expected, on which metric, and where the hypothesis came from (which stack's receipts / prior deep dive).>

## One variable
<The single causal variable changed vs baseline. Everything else stays at baseline-of-record args. Never two deltas per boot.>

## Risks
<Known hazards: TPOT/TTFT blowout, KV re-shaping temptation, OOM/preemption, quality drift, thermal/mem floor. Note the hard rules that stay fixed (e.g. KV pool at proven-fit).>

## Acceptance criteria
<Flagged metric improves ≥5% with non-overlapping CI on BOTH boots, no TPOT/TTFT regression >3%, quality smoke clean, no preemptions/OOM. State the exact metric and threshold here.>

## Runs
- Boot 1: <date/window, status, receipt id>
- Boot 2 (CI repeat): <date/window, status, receipt id>

## Decision
Outcome filled in `decision.md` on acceptance or failure — no recipe edits until then.
