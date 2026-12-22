# FLAG-NIGHT PLAN — DS-1214 uncensored serving-stack experiment (QUEUED, awaiting owner go)

*Owner order 2026-12-22: plan + queue; no fire until explicitly given. Reference: spark-ds41f deep-dive (docs/spark-ds41f-deep-dive-20261222.md). Discipline source: spark-ds41f AGENTS.md (one causal variable per experiment, candidate ≥2 boots with CIs, never remeasure a released build).*

## Baseline of record
`bench_93147be9f42a` — 28/28, 2h57m, completed 12/22 08:34 ET (clean, zero failed) on the 1214-uncensored boot55-class TP2 lane (mnbt 2048, max_seqs 4, vanilla CUDA graphs, stock RoCE NCCL path, KV proven-fit 1.4G). Receipt: `lane-logs/bench-1214-ablit/{results.yaml,results.csv}` + run-state on spark1. **Hard rule: KV pool stays at proven-fit 1.4G for every candidate — no KV reshaping.**

## Candidates (one causal variable per boot, ordered, cheapest-first)
- **C1 — Prefill batch**: `--max-num-batched-tokens 16448` + page-aligned `--long-prefill-token-threshold 16384` (their biggest flag gap vs our 2048). Hypothesis: prefill tok/s at 8k/32k/131k rises materially; hypothesis origin spark-ds41f tp2-direct.
- **C2 — Sequences**: `--max-num-seqs 8` (was 3-4). Hypothesis: aggregate decode at c5/c10 improves without TPOT blowout.
- **C3 — CUDA graphs**: `--compilation-config {"cudagraph_mode":"PIECEWISE"}` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `CUDA_DEVICE_MAX_CONNECTIONS=32`. Hypothesis: step-time drops (their decode step_ms receipts).
- **C4 — Transport/allocator env**: NCCL Ring / MAX_NCHANNELS 4 / `NCCL_PROTO=^LL128` / CU_MEM on / BUFFSIZE 2MiB (their 2-node direct subset — no patched NCCL), plus `MALLOC_ARENA_MAX=2`, `SAFETENSORS_FAST_GPU=1`.
- **C5 (parked until C1-C4 land)**: engram `projection_tp` + async-disk-rows patch review (vllm/0001-0002), dspark cost-curve/verification patches (0005-0006) — patch-level, needs engine-fork discipline.

## Protocol per candidate
1. One boot of the 1214-uncensored TP2 lane with ONLY the candidate's delta vs baseline serve args (recipe override documented in the experiment's candidate.json).
2. Run the full 28-cell official grid (`arena profile`, no upload — performance verb or guarded fire WITHOUT the arena flag; internal receipts only).
3. **Second boot** — repeat the identical run for CI (the candidate must show the effect twice; a single run is a sighting, not a result).
4. Reconciliation: same-schema receipt (new identity schema, below) vs baseline `bench_93147be9f42a`; compare per-cell decode aggregate + TPOT + prefill at 8k/32k/131k contexts + TTFT.
5. Quality smoke: 8 fixed prompts (2 reasoning/2 code/2 knowledge/2 rejection) vs baseline reference outputs — spot-diff for degeneration (no gold standard needed; catches serving drift).
6. Thermal/mem floor checks: 65°C floor, MinAvailable ≥ 4G both nodes (their floor values, adopted).
7. Acceptance: the flagged metric improves ≥5% with non-overlapping CI on BOTH boots, no TPOT/TTFT regression >3%, quality smoke clean, no preemptions/OOM. On accept → candidate promoted into a new recipe + baseline receipt re-established (that becomes the new baseline of record). On fail → receipts archived in experiments/, args reverted, next candidate.

## Costs & windows
- Each 28-cell run ≈ 3h + ~12 min boot. Two boots per candidate: ~6.5h per candidate. Two nights covers C1+C2 (or daytime windows if James is present for lane teardowns — lane tear-down only on his word per standing rule).
- Node footprint: spark1 lane + spark2 rank (both otherwise dark).

## Rollback
Every candidate is a serve-args delta carried in the experiment's candidate.json; revert = re-boot baseline args. No repo/recipe change happens until a candidate ACCEPTS. The serving recipe is only edited on promotion, with the receipt identity attached (`benchmark_reference:` field in the recipe = the qualifying bench id).

## Queued execution state
- Fire command + step-by-step brief lives in `window-briefs/2026-12-22-flag-night-order.md` — **STATUS: QUEUED-AWAITING-OWNER-GO**. Nothing scheduled. On go: run candidates in order, one per window, receipts per protocol above.
