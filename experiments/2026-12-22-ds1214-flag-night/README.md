# Experiment: 2026-12-22-ds1214-flag-night — DS-1214 uncensored serving-stack

STATUS: QUEUED-AWAITING-OWNER-GO. Nothing scheduled; do not fire until the owner explicitly gives the go. Plan of record: `window-briefs/2026-12-22-flag-night-plan.md`; fire brief: `window-briefs/2026-12-22-flag-night-order.md`.

## Hypothesis
The 1214-uncensored TP2 lane (baseline of record `bench_93147be9f42a`, 28/28 cells, 2h57m, zero-failed) leaves serving-stack performance on the table vs the spark-ds41f stack: prefill batch sizing, sequence concurrency, CUDA-graph mode, and TP transport/allocator env are all flag deltas identified in `docs/spark-ds41f-deep-dive-20261222.md`. One causal variable per boot, ordered cheapest-first.

## One variable
Exactly one serve-args delta per boot, carried in this experiment's `candidate-C*.json` vs baseline args. C1 → C4 in order; C5 (engram `projection_tp` + patch reviews, vllm/0001-0002 + dspark 0005-0006) parked until C1-C4 land and needs engine-fork discipline.

- **C1 — Prefill batch**: `--max-num-batched-tokens 16448` + page-aligned `--long-prefill-token-threshold 16384` (their biggest flag gap vs our 2048). Expect prefill tok/s at 8k/32k/131k up materially (origin: spark-ds41f tp2-direct).
- **C2 — Sequences**: `--max-num-seqs 8` (was 3-4). Expect aggregate decode at c5/c10 up without TPOT blowout.
- **C3 — CUDA graphs**: `--compilation-config {"cudagraph_mode":"PIECEWISE"}` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `CUDA_DEVICE_MAX_CONNECTIONS=32`. Expect step time down (their decode step_ms receipts).
- **C4 — Transport/allocator env**: NCCL Ring / `NCCL_MAX_NCHANNELS=4` / `NCCL_PROTO=^LL128` / CU_MEM on / `NCCL_BUFFSIZE` 2MiB (their 2-node direct subset — no patched NCCL), plus `MALLOC_ARENA_MAX=2`, `SAFETENSORS_FAST_GPU=1`.

## Risks
- **KV reshaping temptation**: HARD RULE — KV pool stays at proven-fit 1.4G for every candidate; no KV pool changes.
- TPOT/TTFT blowout on C2/C3; OOM or preemption from larger prefill batches (C1); NCCL instability from transport env (C4) — fall back to baseline args on any boot failure.
- Quality drift: 8 fixed prompts (2 reasoning/2 code/2 knowledge/2 rejection) spot-diffed vs baseline reference outputs every candidate.
- Thermal/mem floor: 65°C floor, MinAvailable ≥ 4G both nodes (adopted spark-ds41f floor values); check every boot.
- Lane teardown only on James's word (standing rule).

## Acceptance criteria
Per candidate: flagged metric improves ≥5% with non-overlapping CI on BOTH boots, no TPOT/TTFT regression >3%, quality smoke clean, no preemptions/OOM. Reconciliation compares per-cell decode aggregate + TPOT + prefill (8k/32k/131k) + TTFT vs baseline `bench_93147be9f42a` receipts (same schema, `manifests/benchmarks/2026-12-22-ds1214-uncensored-baseline/`).

## Runs
- Boot 1: not fired (QUEUED-AWAITING-OWNER-GO)
- Boot 2 (CI repeat): not fired (QUEUED-AWAITING-OWNER-GO)
- Per candidate (~6.5h: two 28-cell runs ≈ 2×(3h + ~12 min boot)); node footprint spark1 lane + spark2 rank, both otherwise dark.

## Decision
On ACCEPT: candidate promoted into a new recipe + baseline receipt re-established (new baseline of record); the promotion receipt identity goes into `benchmark_reference:` in the promoted recipe. On FAIL: receipts archived in `experiments/`, args reverted next boot, move to next candidate. Outcome and receipts recorded in `decision.md`. No repo/recipe change until a candidate accepts.
