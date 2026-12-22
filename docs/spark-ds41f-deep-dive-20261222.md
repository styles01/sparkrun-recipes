# christopherowen/spark-ds41f — deep-dive report (2026-12-22)
*Subagent audited HEAD af273365; repo pulled to /tmp. Apache-2.0, 3,673 commits, ~224 in the last month, same vLLM 0.35 major as our DS engine, serving DeepSeek-V4.1-Flash-1214 (rev 8108c1f4) on 2× DGX Spark.*

## 1. Repo fingerprint (actual layout)
`bin/spark` CLI shim · `config/` (cluster.json 37KB + suites/ + frozen releases) · `docs/` (20 topic files + Pages site) · **`experiments/` (404 dated dirs + `_template/`)** · `host/{kernel-memory,recovery}/` · `manifests/{baselines,benchmarks,evals,frozen,runtime-defaults,sources,suites}/` · `packages/spark_ds41/` (engine wheel) · `patches/{vllm,nccl,tilelang,tile_kernels}/` (44 vllm patches + series files) · `scripts/` (~50, incl. recipe.py 2,677 ln) · `tests/` (60 dirs) · README 312 ln + TODO.md 175KB + AGENTS.md change-discipline.

## 2. Structure worth stealing (adoption list)
- **`experiments/_template/`**: README (hypothesis/one-variable/risks/acceptance), `base.json` (pins), `candidate.json` (delta), `runs/` (raw receipts INCLUDING failures), `results.json`, `decision.md`. Replaces our trash/demoted sprawl; gives the nightly 28-cell grid a canonical home.
- **Receipt identity schema** in `manifests/benchmarks/*.json`: cluster-config sha256, image, client commit+dirty, prompts sha256, thermal/memory floors, discarded samples. Highest-value doc artifact to add to our lane-logs output.
- **`benchmark_reference:` field in recipes** — a shape serves only after an immutable bench run qualified it (declarative version of our PREFLIGHT gate).
- **Generated README sections** (`<!-- BEGIN GENERATED -->` + render script) so baseline/performance tables can't drift; **`docs/` topic split** + a levers-only TODO.md (open levers + dead ends with measurements).
- **AGENTS.md change-discipline**: one causal variable per experiment, ≥2 boots w/ CIs, never remeasure a released build.

## 3. Serving inventory — theirs (tp2-direct r13) vs ours (1214 boot55-class TP2)
| Area | Theirs | Ours | Verdict |
|---|---|---|---|
| Weights | native FP8/FP4, `--load-format direct` | EXL3 2.79bpw + bf16 overlay | regime difference (no apples-to-apples) |
| Prefill batch | mnbt 16,448 + lptt 16,384 + **page-aligned segments** [2,5,8,11,14,17,20], 10s prefill-yield | **mnbt 2048** | **flag-only, biggest flag gap** |
| Sequences | max_num_seqs 8 @ 1M ctx | 3-4 @ 262k | flag-only |
| KV | 3.0G GPU + **128G NVMe leaf-first offload** (block 256, QD tuning, defer-stores) | 1.4G pool (proven-fit law) | engine work — the architecture answer to our KV ceiling |
| Engram | engram_on_disk + **projection_tp** + async-disk-rows patches | cpu/disk offload | projection_tp flag-shaped; async = patch |
| Spec-decode | dspark **dyn 5↔7**, draft_quantization, adaptive verification, dead-rows | dspark k=6 fixed | patch-level (0005-0013) |
| CUDA graphs | PIECEWISE + breakable graphs + connections 32 | unset | flag-only |
| NCCL | Ring/4ch/^LL128/P2P+SHM off/CUMEM-on/2MiB buf (patched 2.32.3-1 + 4 nccl patches) | stock RoCE path | env subset portable; patches = engine work |
| Host | 64KiB pages + memory-saver DKMS, MALLOC_ARENA_MAX=2, SAFETENSORS_FAST_GPU=1, JIT on /cache | memguard by PID + heatcap | scripts portable; 64K pages = medium-risk reflash |

**Receipts (their Dec 8/9 tp2-direct manifest):** decode c1 38.8 / c2 68.7 / c4 126.9 tok/s (prose 145.1 c4), prefill 2.2k→4.9k tok/s across 2k→131k contexts, prefix replay 99%, 0 preemptions, TPOT 0.53-0.66 accept ratio, thermal 65C floor. **Ours:** decode ~40-75 t/s aggregate across the load ladder, prefill ~3-6k @ 8k tokens — **no demonstrated 2-spark blowout vs us at comparable points**; the big deltas in their docs are release-over-release against their own older builds, driven by the prefill/dataflow rework (engine work they own). README honestly admits full multi-shape suites aren't re-run on the newest release yet.

## 4. Portability verdict
- **Port now as flags/env (one variable per boot):** mnbt 2048→16,448 (+lptt 16,384 page-aligned), max_num_seqs 3→8, CUDA graphs PIECEWISE+connections32, NCCL Ring/4ch/^LL128 direct-peer env, MALLOC_ARENA_MAX=2 + SAFETENSORS_FAST_GPU=1. **Caveat: keep KV at proven-fit 1.4G — don't enlarge on the 1214 pack.**
- **Review-then-port (they own the patches, our engine shares the lineage):** vllm/0002 engram async-disk-rows, 0005/0006 dspark cost-curves + marginal verification (decode TPOT is our binding metric), 0001-0004 engram projection-TP.
- **Strategic / park:** KV NVMe leaf-first offload (the real route around our 1.4G ceiling), prefill layer-segments, 64KiB pages + memory-saver.
- **Dead ends as-built:** TileLang kernel family, SparkNet collectives, CED row-skip machinery (all fork-of-wheel).

## 5. Action queue
1. Zero-risk docs: `experiments/_template/` + receipt schema + `benchmark_reference:` in recipes + generated README perf section.
2. Flag-night candidate 1: mnbt/lptt/seqs (28-cell grid, new receipt schema, one variable).
3. Flag-night candidate 2: NCCL + allocator env batch.
4. Patch triage: 0002 + 0005/0006 first.
5. Park: NVMe KV offload + memory-saver pages.
Caveat: our results.yaml receipts live on spark1 and weren't read this audit — the "ours" column needs a same-schema reconciliation before any before/after claims.
