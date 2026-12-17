# GOAL-BATTERY 1214 receipts — digest (2026-12-17)

Source of truth (kept, NOT regenerated): scratch/goal-battery/receipts/ on the Mac —
identity.log/identity_raw.jsonl/speed/recall/codewin/vision summaries; raw JSONs quoted below.

## Lane labels (speed summary, when_utc 2026-12-17T16:51:22Z)
spark1:8000 TP2 (10.200.0.1+10.200.0.2) · image dsv41-serve:v6-ablitp · pack ablit-v4 (dsv41-1214-avifenesh-2.79bpw; index sha b3f3bbd5e0e2) · spec dspark k=6 TP2-drafter (num_speculative_tokens 6) · kv_bytes 1400000000 · max_seqs 3 · max_len 262144 · OFF via enable_thinking=false (chat_template_kwargs)

## Decode (600-tok cells x3 seeds, think OFF, completion_tokens/wall)
- code mean **77.0** (seeds [84.9, 73.0, 73.0]) · prose mean **38.6** (seeds [40.7, 36.8, 38.3]) · structured mean **47.5** (seeds [47.8, 52.3, 42.3])
- agent-shaped tool prompt: **46.1 tok/s** (finish=tool_calls)

## Prefill sweep (prompt_tokens/wall, max_tokens<=8, needle_ok everywhere)
- 4k-target: 2436.0 tok/s (delivered 2436 tok) · 16k: 3098.4 (9636)
- 32k-target: 2911.1 (20436) · 32k-rep: 3087.0 (20436)
- 64k-target: 3168.0 (40836) · 131k-target: 2448.6 (81636)
- HONESTY NOTE: delivered token counts undershot the targets (fills under-tokenize on chars), so
  the README/runbook keep prefill PENDING rather than label "@32k/@131k" on these; numbers above
  are the raw receipts for whoever re-runs the sweep at publish time.
- clocks at measure: None (locked 2171/2190 cap); context receipts NOT ours: boot52-canon 1989 tok/s @163k, sudoingX public 1865 @32k (his build, his clocks).

## Identity (Loca-7 probes, 21/cell)
- think-OFF: T0.0 85.7% / T0.7 85.7% / T1.0 81.0% correct, third-party 0/0/1
- overall (all 126 incl think-ON): correct 46.8%, third-party 11.1% — think-ON derail = the
  known serving-artifact class, reproduced on v6, pack exonerated by vanilla controls (see runbook).
- phantom gate: 0 gate hits / 0 invented; RB9144 holds: True

## Recall (needle QR, 100% digit-fidelity bar)
- C_1.3k 3/3 · D_65k 1/1 · fresh_32k 16/16 — all_pass True, 20 rows

## Code-window (96-tok, temp0/top15 capture shape)
- think-ON codefrac 0-15: [0.438, 0.312, 0.312] · think-OFF codefrac 0-15: [0.688, 0.688, 0.562], first-code idx [0, 0, 1], parse-valid ['3/3']

## Vision smoke — ok True, served dsv41, finish length, 215 prompt tok / 600 completion tok
