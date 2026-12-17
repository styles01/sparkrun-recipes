<div align="center">

# SparkRun Recipes

**Source-pinned inference recipes for the NVIDIA DGX Spark.** Native recipes, benchmark evidence, and runbooks for GB10.

[![DGX Spark](https://img.shields.io/badge/hardware-DGX%20Spark%20GB10-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Spark Arena](https://img.shields.io/badge/Spark%20Arena-native%20recipes-181717?style=for-the-badge&logo=github&logoColor=white)](https://spark-arena.com)
[![Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-support-yellow?style=for-the-badge&logo=buy-me-a-coffee&logoColor=white)](https://buymeacoffee.com/aitamedia)
[![Follow on X](https://img.shields.io/badge/Follow%20%40jaita%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/jaita)

[Production lanes](#the-canonical-lanes) · [Flavors](#the-flavors) · [Start Here](#start-here) · [Arena](#native-spark-arena-benchmarking) · [Recipe Catalog](#recipe-catalog) · [Benchmarks](#benchmark-interpretation) · [Contributing](#contributing)

</div>

> [!IMPORTANT]
> A DGX Spark has one unified 121 GB memory pool. These recipes are **exclusive lanes**: run one serious model or video workload at a time. Every production claim here belongs to a specific model revision, runtime, quantization, context, and workload. Read the linked runbook before switching anything.

---

## The canonical lanes

The six lanes we run in production today, in recommendation order. Each row gives the exact model pack (public Hugging Face link, quantization), the serving topology, and the paired runbook so the lane is reproducible on your own Spark pair. The retired 1017 pair lives in the [recipe catalog](#recipe-catalog).

| # | Model (Pack) | Runbook/Recipe | Stats/Notes |
|---|---|---|---|
| 1 | **DeepSeek-V4.1-Flash-1214 · UNCENSORED** · [`aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) · EXL3 2.79 bpw, 54 in-pack modules | [`recipes/deepseek-v41-1214-uncensored-tp2.yaml`](recipes/deepseek-v41-1214-uncensored-tp2.yaml) · [`runbooks/deepseek-v41-1214-uncensored-tp2.md`](runbooks/deepseek-v41-1214-uncensored-tp2.md) · [`…-UNCENSORED`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) | • Measured 2026-12-17, clocks locked — point-form battery: [runbook](runbooks/deepseek-v41-1214-uncensored-tp2.md) · full disclosure: [HF card](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) |
| 2 | **DeepSeek-V4.1-Flash-1214 · vanilla reference (uncensoring not applied)** · [`aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw) (EXL3 2.79 bpw, 0 plain-BF16 modules) | [`recipes/deepseek-v41-1214-vanilla-tp2.yaml`](recipes/deepseek-v41-1214-vanilla-tp2.yaml) · [`runbooks/deepseek-v41-1214-vanilla-tp2.md`](runbooks/deepseek-v41-1214-vanilla-tp2.md) · [`aitamedia/…-2.79bpw`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw) | • Boots and serves reliably on 2× DGX Spark with the same 1.4 GB KV cache as the uncensored twin (verified 2026-12-17).<br>• Scheduled Spark Arena benchmark legs run 2026-12-18 (vanilla) and 2026-12-19 (uncensored).<br>• Not a daily-use lane — it exists to be the unedited reference. |
| 3 | **GLM-5.3-Flash** · `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` (EXL3 4 bpw) | • [`recipes/glm-5.3-flash-exl3-k2.yaml`](recipes/glm-5.3-flash-exl3-k2.yaml) · [`runbooks/glm-5.3-flash-exl3-k2.md`](runbooks/glm-5.3-flash-exl3-k2.md)<br>• TP2 across 2× DGX Spark via `src/GLM-5.3-Flash-EXL3-2x-DGX-Sparks` (TensorFold stack: coop-MoE + DFlash2 + InstantTensor); the k2 recipe is the one-Spark variant of the same weights. Recipe: | • The mixed general + visual/motion work lane.<br>• Recipe/runbook pair included — re-verify on your own workload. |
| 4 | **Qwen3.8-Flash-Next (125B-A6B)** · plain **EXL3 native MTP** | • [`recipes/qwen38-flash-next-exl3-native.yaml`](recipes/qwen38-flash-next-exl3-native.yaml) · [`scripts/switch-to-qwen38-exl3.sh`](scripts/switch-to-qwen38-exl3.sh)<br>• Native ExLlamaV3 (community fork by vcruz305), run from a plain Python environment — no container; native MTP dynamic draft, 262K single-stream. Recipe: | • ~54.3 tok/s live decode, 0.70 cumulative draft acceptance (2026-09-23).<br>• The long-serving prior daily driver — still the fastest single-stream EXL3 route we measured. **NOT the TensorFold variant** (that stays arena/experimental). |
| 5 | **NVIDIA Nemotron-3.5-Super-VL-120B (A12B)** | • [`recipes/nemotron-super-120b-nvfp4.yaml`](recipes/nemotron-super-120b-nvfp4.yaml) · [`runbooks/nemotron-super-120b-nvfp4.md`](runbooks/nemotron-super-120b-nvfp4.md)<br>• NVFP4 recipe: + our EXL3 3.5 bpw community pack (`aitamedia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-EXL3-3.5bpw`, 57.8 GB — listed in TandemLLM Community via PR #63). Runbook: | • First benchmarked in October; longer-run numbers accumulate in the runbook. |
| 6 | **Ling-3.0-flash-Sante (FP4)** · our own `aitamedia/Ling-3.0-flash-Sante-FP4` (MXFP4 experts + fp8-block dense, 70.4GB, 36 shards) | • [`recipes/ling30-flash-sante-fp4-tp1.yaml`](recipes/ling30-flash-sante-fp4-tp1.yaml) · [`runbooks/ling30-flash-sante-fp4-tp1.md`](runbooks/ling30-flash-sante-fp4-tp1.md)<br>• **TP1 on ONE Spark** — first Sante quant that fits a single box. vLLM **0.32.0** required (its Ling-FP4 hybrid-loader build — our serving image pairs it with the official NVIDIA CUDA-13 aarch64 wheel; torch 2.13.0 unchanged; image details in the [runbook](runbooks/ling30-flash-sante-fp4-tp1.md)). Built with our own quantization tooling into the exact layout of the official inclusionAI/Ling-3.0-flash-fp4 pack (~59 min of CPU time beside serving). Ships generation_config.json — without it, Ling's long thinking traces drift into garbled mixed-language output. Recipe: | • LIVE 2026-10-27: 262K context, tools live (`--tool-call-parser ling3`), trace clean, ~**33 tok/s** single-stream (Marlin-emulated class) vs ~60-68 tok/s on the online-FP8 TP2 sibling — pick by whether you want one box free (FP4) or max single-stream speed (FP8-TP2, `recipes/ling30-flash-sante-fp8-tp2.yaml`). |

Everything else we have ever tested — engine swaps, draft stacks, quant variants, video lanes, the whole long tail — lives under [The flavors](#the-flavors) and the [recipe catalog](#recipe-catalog), including the retired 1017 pair (in the [recipe catalog](#recipe-catalog)).

---

## The flavors

The alternates — every other lane we have tested. Pick the one that matches the
work, then follow its runbook exactly. Production picks live in the
[canonical lanes](#the-canonical-lanes) above.

| Flavor | Best for | Shape | What's verified | Start here |
|---|---|---|---|---|
| Qwen 3.8 Flash-Next MTP3 + Draft Vocab 47K | Alternate agent lane (vLLM) | 125B-A6B NVFP4 · 262K · MTP k=3 + 47k draft vocab · FP8 KV | Passed all 28 cells of our v27 benchmark suite (Arena run 1789171536939) | [Runbook](runbooks/qwen38-flash-next-mtp3-draftvocab47k.md) · [Recipe](recipes/qwen38-flash-next-mtp3-draftvocab47k.yaml) |
| Hy4-flash EXL3 3.0-bit (vLLM TP1 + FP8-native dense) | Long-context 256K single-GPU Hy4 serving | 16.1 tok/s single · 34.3 aggregate over 3 streams · weights streamed from disk | Live on GB10 2026-11-21; speculative mode on hold until a drafter-loader fix | [Runbook](runbooks/hy4-flash-exl3-vllm-tp1.md) · [Recipe](recipes/hy4-flash-exl3-vllm-tp1.yaml) |
| **Hy4-flash EXL3 — DFly adaptive spec (production)** | **Fastest Hy4 decode; daily-driver Hy4 lane** | **21.4 tok/s single (+38.5%) · depth-3 adaptive · 256K · 3 streams** | Live on GB10 2026-11-22; verified across 3 prompts × 3 runs; drafter loader fix folded in | [Runbook](runbooks/hy4-flash-exl3-dfly-adaptive-spec.md) · [Recipe](recipes/hy4-flash-exl3-dfly-adaptive-spec.yaml) |
| Hy4-flash EXL3 — TensorFold CUDA port | Native TF engine serving Hy4 on NVIDIA (experimental) | 10.7 tok/s · loads 87.5 GiB · output loops after ~30 tokens | Port is built and serving; quality-gate NOT cleared | [Runbook](runbooks/hy4-flash-exl3-tensorfold-cuda-port.md) · [Recipe](recipes/hy4-flash-exl3-tensorfold-cuda-port.yaml) |
| Qwen 3.8 Flash-Next — DwarfStar (custom CUDA engine) | Short-context single-stream speed | ~36.7 tok/s decode @ ≤32K · single lane | Measured locally; alternate lane | [Runbook](runbooks/qwen38-flash-next-ds4.md) · [Recipe](recipes/qwen38-flash-next-ds4.yaml) |
| Qwen 3.8 Flash-Next TensorFold | Arena/experimental submission path | NVFP4 · TF stack | Experimental — not the daily driver | [Recipe](recipes/qwen38-flash-next-tensorfold.yaml) |
| Qwen 3.8 Flash-Next Q3 (3 lanes) | Deep concurrent coding agents + vision | 3 × 220K lanes · ~57 aggregate tok/s | Needs the documented qwen4exp build + regression gates | [Runbook](runbooks/qwen38-flash-next-q3-3lane.md) · [Recipe](recipes/qwen3.8-flash-next-q3-3lane.yaml) |
| Qwen 3.8 Flash-Next — llama.cpp Q3/Q4 · Mia NVFP4 · plain NVFP4 | Compatibility variants | Various | Available as catalog alternates | [Catalog](#recipe-catalog) |
| Ling 3.0 Flash INT4 | Balanced long-context agent work | 124B MoE / 5.1B active · 256K · 2 lanes | Native Arena route; FP8 KV, MTP k=1 | [Runbook](runbooks/ling-3.0-flash-int4.md) · [Recipe](recipes/ling-3.0-flash-int4.yaml) |
| DeepSeek-V4-Flash 0731 / DS4 | Hardest reasoning and very deep context | 20 tok/s single stream · 196K-1M configurations | Production DS4 CUDA route (ds4 = our custom CUDA engine); speculative drafting k=2; this was the deep-context route DeepSeek-V4.1-Flash-1017 replaced — that pair is now retired too, see [How to choose](#how-to-choose) | [Runbook](runbooks/deepseek-v4-flash-ds4.md) · [Recipe](recipes/deepseek-v4-flash-0731-ds4.yaml) |
| Qwen 3.8 27B NVFP4 | Fast general agent traffic | 256K · native MTP · multi-request | GB10-specific vLLM kernel path | [Runbook](runbooks/qwen-38-27b.md) · [Recipe](recipes/qwen-38-27b.yaml) |
| Qwen 122B DFlash v2.6 | Structured code and tool work | 3 lanes · 262K · FP8 KV + DFlash n=7 + int8 lm-head | "Production ready" per its runbook; DFlash drafting gain is workload-dependent | [Runbook](runbooks/qwen-122b-v26-fp8-kv-dflash-int8.md) · (runbook only — no recipe file exists for this lane) |
| Qwen 122B (aeon-7 vLLM 0.23) | The long-running 122B serving lane | 3 lanes | Stays valid per its runbook | [Runbook](runbooks/qwen-122b.md) · [Recipe](recipes/qwen-122b.yaml) |
| Qwen 35B NVFP4 | High-concurrency, lower-stakes work | 4+ lanes · 262K | Fast; not for deep reasoning blindly | [Runbook](runbooks/qwen-35b.md) · [Recipe](recipes/qwen-35b.yaml) |
| Laguna S 2.1 | Long-context code lane | 131K-class | Recipe/runbook pair | [Runbook](runbooks/laguna-s-2.1.md) · [Recipe](recipes/laguna-s-2.1.yaml) |
| Muse-Glimmer 30B | SGLang creative lane | 131K-class | Recipe/runbook pair | [Runbook](runbooks/muse-glimmer-30b.md) · [Recipe](recipes/muse-glimmer-30b.yaml) |
| Nemotron 3.5 Lightning 30B (A3B NVFP4) | 100K multi-agent lane | 30B A3B NVFP4 | Recipe/runbook pair | [Runbook](runbooks/nemotron-3.5-lightning-30b-a3b-nvfp4.md) · [Recipe](recipes/nemotron-3.5-lightning-30b-a3b-nvfp4.yaml) |
| Nemotron 3.5 Bolt 74B (A9B) | Mid-size reasoning lane | EXL3 sizes 2.5-6.0·available | Available | [Recipe](recipes/nemotron-3.5-bolt-74b-a9b-24gb.yaml) |
| MedGemma 27B (both variants) | Medical-domain lane | Sibling recipes, no documented ranking | Runbook pair | [Runbook](runbooks/medgemma-27b.md) |
| Puzzle 75B | Available lane | — | Runbook pair | [Runbook](runbooks/puzzle-75b.md) |

**Runbook pairings without a recipe:**
[`qwen-image-2.1-nsfw-image-gen.md`](runbooks/qwen-image-2.1-nsfw-image-gen.md) (ComfyUI image lane),
[`nvme-interrupt-coalescing.md`](runbooks/nvme-interrupt-coalescing.md) (host tuning),
[`gannotti-h3-chaining/`](runbooks/gannotti-h3-chaining/) (video chaining).

### How to choose

```text
Production picks live in the table above. For the alternates:
Need the deepest-context reasoning route (DS4)?                         → DS4 Flash 0731
Need balanced agentic context?                                          → Ling 3.0 Flash INT4
Need fast concurrent agent traffic?                                     → Qwen 3.8 27B NVFP4
Need cheap high-concurrency background work?                            → Qwen 35B NVFP4
```

> [!TIP]
> "Faster" only matters when the model still clears the task's intelligence threshold. The benchmark section records throughput, not a universal quality ranking.

---

## Start here

### 1. Install SparkRun and register this catalog

```bash
python3 -m pip install --upgrade sparkrun
python3 -m sparkrun registry add https://github.com/styles01/sparkrun-recipes.git
python3 -m sparkrun recipe list
```

### 2. Read the runbook before touching the Spark

A recipe is a machine-readable contract. A runbook explains the context budget, known failure modes, tool parsers, exact artifact provenance, and rollback path.

```text
recipes/   → structured runtime and model contract
runbooks/  → why the contract exists; launch, validation, recovery
scripts/   → canonical switching helpers where a lane has one
benchmarks/→ dated observations, not evergreen marketing numbers
```

### 3. Start only one lane

Before a switch, stop the current inference or video workload, stop any leftover services, and verify that unified memory is actually free — never assume a killed process released the memory it held.

```bash
# Inspect first. Do not use this as a blind switch command.
ssh {spark-user}@<spark-host> 'free -h; systemctl --user --no-pager list-units --type=service --state=running'
```

### 4. Validate before an Arena submission

```bash
ssh {spark-user}@<spark-host> \
  'python3 ~/verify_arena_recipe.py @styles01/<recipe-name>'
```

Only a passing gate may proceed to a native Arena benchmark.

---

## Native Spark Arena benchmarking

A one-off `llama-benchy` speed run on its own is not a Spark Arena submission. A native `sparkrun arena benchmark run` is the path that launches, measures, and uploads the result.

**Credits.** The benchmark grid, the SparkRun tooling, and the leaderboard at [spark-arena.com](https://spark-arena.com) are built and run by the [Spark Arena](https://x.com/spark_arena) community (@spark_arena on X). Arena run IDs in this readme (e.g. 1789171536939) resolve on their site — all numbers you see here came through their harness, not our own scoring scripts.

```bash
# REQUIRED: validate first. It fails closed on malformed submission metadata.
ssh {spark-user}@<spark-host> \
  'python3 ~/verify_arena_recipe.py @styles01/<recipe-name>'

# REQUIRED: launch detached on the Spark. Do not attach a multi-hour benchmark to SSH.
ssh {spark-user}@<spark-host> \
  'setsid nohup python3 -m sparkrun arena benchmark run @styles01/<recipe-name> --cluster spark \
    > /tmp/<recipe-name>-arena.log 2>&1 < /dev/null &'
```

### Submission invariants

- `model:` must be the public Hugging Face model ID—not a local path.
- `cluster_config.resolved_model_path` is not allowed in an Arena submission recipe.
- The runtime must be Arena-recognized.
- Any referenced container must be public and anonymously pullable.
- The model must fit the **entire** GB10 unified-memory budget: weights, KV cache, compile workspace, OS, and active services.
- Benchmark profiles queue concurrency; do **not** inflate server slots merely to match client concurrency. Preserve per-slot context for the deepest task.

See [SPARKRUN-REFERENCE.md](SPARKRUN-REFERENCE.md) for the CLI reference and [benchmarks/](benchmarks/) for dated evidence.

---

## Recipe catalog

One row per tracked recipe — provider first, newest first, retired lanes at the end of their family.

| Provider | Model, date | Runbook | Recipe |
|---|---|---|---|
| **DeepSeek** · **7 recipes** | | | |
| DeepSeek | DeepSeek-V4.1-Flash-1214 · uncensored TP2 · 2026-12-17 | [`deepseek-v41-1214-uncensored-tp2.md`](runbooks/deepseek-v41-1214-uncensored-tp2.md) | [`deepseek-v41-1214-uncensored-tp2.yaml`](recipes/deepseek-v41-1214-uncensored-tp2.yaml) |
| DeepSeek | DeepSeek-V4.1-Flash-1214 · vanilla TP2 · 2026-12-17 | [`deepseek-v41-1214-vanilla-tp2.md`](runbooks/deepseek-v41-1214-vanilla-tp2.md) | [`deepseek-v41-1214-vanilla-tp2.yaml`](recipes/deepseek-v41-1214-vanilla-tp2.yaml) |
| DeepSeek | DeepSeek-V4-Flash 0731 · ds4 CUDA · 2026-10-27 | — | [`deepseek-v4-flash-0731-ds4.yaml`](recipes/deepseek-v4-flash-0731-ds4.yaml) |
| DeepSeek | DeepSeek-V4-Flash 0731 · 2026-10-27 | — | [`deepseek-v4-flash-0731.yaml`](recipes/deepseek-v4-flash-0731.yaml) |
| DeepSeek | DeepSeek-V4-Flash · vision-exp (experimental) · 2026-10-27 | [`deepseek-v4-flash-vision-exp-ds4-experimental.md`](runbooks/deepseek-v4-flash-vision-exp-ds4-experimental.md) | [`deepseek-v4-flash-vision-exp-ds4-experimental.yaml`](recipes/deepseek-v4-flash-vision-exp-ds4-experimental.yaml) |
| DeepSeek | DeepSeek-V4.1-Flash-1017 · uncensoring twin · retired 2026-12-17 | [`deepseek-v41-1017-ablit-tp2.md`](runbooks/deepseek-v41-1017-ablit-tp2.md) | [`deepseek-v41-1017-ablit-tp2.yaml`](recipes/deepseek-v41-1017-ablit-tp2.yaml) |
| DeepSeek | DeepSeek-V4.1-Flash-1017 · EXL3 TP2 · retired 2026-12-17 | [`deepseek-v41-1017-exl3-tp2.md`](runbooks/deepseek-v41-1017-exl3-tp2.md) | [`deepseek-v41-1017-exl3-tp2.yaml`](recipes/deepseek-v41-1017-exl3-tp2.yaml) |
| **Qwen** · **22 recipes** | | | |
| Qwen | `qwen38-flash-next-mtp3-draftvocab47k.yaml` · 2026-12-17 | [`qwen38-flash-next-mtp3-draftvocab47k.md`](runbooks/qwen38-flash-next-mtp3-draftvocab47k.md) | [`qwen38-flash-next-mtp3-draftvocab47k.yaml`](recipes/qwen38-flash-next-mtp3-draftvocab47k.yaml) |
| Qwen | `qwen38-flash-next-tensorfold.yaml` · 2026-12-17 | [`qwen38-flash-next-tensorfold.md`](runbooks/qwen38-flash-next-tensorfold.md) | [`qwen38-flash-next-tensorfold.yaml`](recipes/qwen38-flash-next-tensorfold.yaml) |
| Qwen | `qwen-122b.yaml` · 2026-10-27 | [`qwen-122b.md`](runbooks/qwen-122b.md) | [`qwen-122b.yaml`](recipes/qwen-122b.yaml) |
| Qwen | `qwen-35b.yaml` · 2026-10-27 | [`qwen-35b.md`](runbooks/qwen-35b.md) | [`qwen-35b.yaml`](recipes/qwen-35b.yaml) |
| Qwen | `qwen-38-27b-fp8-dspark-sglang.yaml` · 2026-10-27 | — | [`qwen-38-27b-fp8-dspark-sglang.yaml`](recipes/qwen-38-27b-fp8-dspark-sglang.yaml) |
| Qwen | `qwen-38-27b-fp8-dspark.yaml` · 2026-10-27 | — | [`qwen-38-27b-fp8-dspark.yaml`](recipes/qwen-38-27b-fp8-dspark.yaml) |
| Qwen | `qwen-38-27b-fp8-eugr-leader.yaml` · 2026-10-27 | — | [`qwen-38-27b-fp8-eugr-leader.yaml`](recipes/qwen-38-27b-fp8-eugr-leader.yaml) |
| Qwen | `qwen-38-27b-nvfp4-dspark.yaml` · 2026-10-27 | — | [`qwen-38-27b-nvfp4-dspark.yaml`](recipes/qwen-38-27b-nvfp4-dspark.yaml) |
| Qwen | `qwen-38-27b-nvfp4-eagle-sglang.yaml` · 2026-10-27 | [`qwen-38-27b-nvfp4-eagle-sglang.md`](runbooks/qwen-38-27b-nvfp4-eagle-sglang.md) | [`qwen-38-27b-nvfp4-eagle-sglang.yaml`](recipes/qwen-38-27b-nvfp4-eagle-sglang.yaml) |
| Qwen | `qwen-38-27b-nvfp4-sglang.yaml` · 2026-10-27 | — | [`qwen-38-27b-nvfp4-sglang.yaml`](recipes/qwen-38-27b-nvfp4-sglang.yaml) |
| Qwen | `qwen-38-27b.yaml` · 2026-10-27 | [`qwen-38-27b.md`](runbooks/qwen-38-27b.md) | [`qwen-38-27b.yaml`](recipes/qwen-38-27b.yaml) |
| Qwen | `qwen3.8-27b-exl3-native-mtp-experimental.yaml` · 2026-10-27 | [`qwen3.8-27b-exl3-native-mtp-experimental.md`](runbooks/qwen3.8-27b-exl3-native-mtp-experimental.md) | [`qwen3.8-27b-exl3-native-mtp-experimental.yaml`](recipes/qwen3.8-27b-exl3-native-mtp-experimental.yaml) |
| Qwen | `qwen3.8-27b-nvfp4-3d-workbench.yaml` · 2026-10-27 | [`qwen3.8-27b-nvfp4-3d-workbench.md`](runbooks/qwen3.8-27b-nvfp4-3d-workbench.md) | [`qwen3.8-27b-nvfp4-3d-workbench.yaml`](recipes/qwen3.8-27b-nvfp4-3d-workbench.yaml) |
| Qwen | `qwen3.8-flash-next-image.yaml` · 2026-10-27 | — | [`qwen3.8-flash-next-image.yaml`](recipes/qwen3.8-flash-next-image.yaml) |
| Qwen | `qwen3.8-flash-next-llamacpp.yaml` · 2026-10-27 | — | [`qwen3.8-flash-next-llamacpp.yaml`](recipes/qwen3.8-flash-next-llamacpp.yaml) |
| Qwen | `qwen3.8-flash-next-mia-nvfp4-220k.yaml` · 2026-10-27 | — | [`qwen3.8-flash-next-mia-nvfp4-220k.yaml`](recipes/qwen3.8-flash-next-mia-nvfp4-220k.yaml) |
| Qwen | `qwen3.8-flash-next-nvfp4.yaml` · 2026-10-27 | — | [`qwen3.8-flash-next-nvfp4.yaml`](recipes/qwen3.8-flash-next-nvfp4.yaml) |
| Qwen | `qwen3.8-flash-next-q3-2lane.yaml` · 2026-10-27 | — | [`qwen3.8-flash-next-q3-2lane.yaml`](recipes/qwen3.8-flash-next-q3-2lane.yaml) |
| Qwen | `qwen3.8-flash-next-q3-3lane.yaml` · 2026-10-27 | — | [`qwen3.8-flash-next-q3-3lane.yaml`](recipes/qwen3.8-flash-next-q3-3lane.yaml) |
| Qwen | `qwen3.8-flash-next-vllm-nvfp4.yaml` · 2026-10-27 | — | [`qwen3.8-flash-next-vllm-nvfp4.yaml`](recipes/qwen3.8-flash-next-vllm-nvfp4.yaml) |
| Qwen | `qwen38-flash-next-ds4.yaml` · 2026-10-27 | [`qwen38-flash-next-ds4.md`](runbooks/qwen38-flash-next-ds4.md) | [`qwen38-flash-next-ds4.yaml`](recipes/qwen38-flash-next-ds4.yaml) |
| Qwen | `qwen38-flash-next-exl3-native.yaml` · 2026-10-27 | [`qwen38-flash-next-exl3-native.md`](runbooks/qwen38-flash-next-exl3-native.md) | [`qwen38-flash-next-exl3-native.yaml`](recipes/qwen38-flash-next-exl3-native.yaml) |
| **GLM** · **4 recipes** | | | |
| GLM | GLM-5.3-Flash · EXL3 K2 (one-Spark) · 2026-10-27 | [`glm-5.3-flash-exl3-k2.md`](runbooks/glm-5.3-flash-exl3-k2.md) | [`glm-5.3-flash-exl3-k2.yaml`](recipes/glm-5.3-flash-exl3-k2.yaml) |
| GLM | GLM-5.3-Flash · Q2 MTP text (experimental) · 2026-10-27 | [`glm-5.3-flash-q2-mtp-text-experimental.md`](runbooks/glm-5.3-flash-q2-mtp-text-experimental.md) | [`glm-5.3-flash-q2-mtp-text-experimental.yaml`](recipes/glm-5.3-flash-q2-mtp-text-experimental.yaml) |
| GLM | `glm53-b12x-fallback.yaml` · 2026-10-22 | — | [`glm53-b12x-fallback.yaml`](recipes/glm53-b12x-fallback.yaml) |
| GLM | `glm53-flare.yaml` · 2026-10-22 | — | [`glm53-flare.yaml`](recipes/glm53-flare.yaml) |
| **Ling** · **7 recipes** | | | |
| Ling | `ling30-flash-sante-fp4-tp1.yaml` · 2026-12-17 | [`ling30-flash-sante-fp4-tp1.md`](runbooks/ling30-flash-sante-fp4-tp1.md) | [`ling30-flash-sante-fp4-tp1.yaml`](recipes/ling30-flash-sante-fp4-tp1.yaml) |
| Ling | `lingsante31-airvl-mxfp4-sglang.yaml` · 2026-12-17 | — | [`lingsante31-airvl-mxfp4-sglang.yaml`](recipes/lingsante31-airvl-mxfp4-sglang.yaml) |
| Ling | `ling-3.0-flash-int4.yaml` · 2026-10-27 | [`ling-3.0-flash-int4.md`](runbooks/ling-3.0-flash-int4.md) | [`ling-3.0-flash-int4.yaml`](recipes/ling-3.0-flash-int4.yaml) |
| Ling | `ling-3.0-flash-sglang-dspark.yaml` · 2026-10-27 | — | [`ling-3.0-flash-sglang-dspark.yaml`](recipes/ling-3.0-flash-sglang-dspark.yaml) |
| Ling | `ling-3.0-flash-vllm.yaml` · 2026-10-27 | — | [`ling-3.0-flash-vllm.yaml`](recipes/ling-3.0-flash-vllm.yaml) |
| Ling | `ling30-flash-sante-fp4-arena.yaml` · 2026-10-27 | — | [`ling30-flash-sante-fp4-arena.yaml`](recipes/ling30-flash-sante-fp4-arena.yaml) |
| Ling | `ling30-flash-sante-fp8-tp2.yaml` · 2026-10-27 | — | [`ling30-flash-sante-fp8-tp2.yaml`](recipes/ling30-flash-sante-fp8-tp2.yaml) |
| **Nemotron** · **4 recipes** | | | |
| Nemotron | `nemotron-3.5-lightning-30b-a3b-nvfp4.yaml` · 2026-12-17 | [`nemotron-3.5-lightning-30b-a3b-nvfp4.md`](runbooks/nemotron-3.5-lightning-30b-a3b-nvfp4.md) | [`nemotron-3.5-lightning-30b-a3b-nvfp4.yaml`](recipes/nemotron-3.5-lightning-30b-a3b-nvfp4.yaml) |
| Nemotron | `nemotron-3.5-bolt-74b-a9b-24gb.yaml` · 2026-10-27 | — | [`nemotron-3.5-bolt-74b-a9b-24gb.yaml`](recipes/nemotron-3.5-bolt-74b-a9b-24gb.yaml) |
| Nemotron | `nemotron-3.5-super-vl-nvfp4.yaml` · 2026-10-27 | — | [`nemotron-3.5-super-vl-nvfp4.yaml`](recipes/nemotron-3.5-super-vl-nvfp4.yaml) |
| Nemotron | `nemotron-super-120b-nvfp4.yaml` · 2026-10-27 | [`nemotron-super-120b-nvfp4.md`](runbooks/nemotron-super-120b-nvfp4.md) | [`nemotron-super-120b-nvfp4.yaml`](recipes/nemotron-super-120b-nvfp4.yaml) |
| **MedGemma** · **2 recipes** | | | |
| MedGemma | `medgemma-27b-medicomp.yaml` · 2026-10-27 | [`medgemma-27b-medicomp.md`](runbooks/medgemma-27b-medicomp.md) | [`medgemma-27b-medicomp.yaml`](recipes/medgemma-27b-medicomp.yaml) |
| MedGemma | `medgemma-27b.yaml` · 2026-10-27 | [`medgemma-27b.md`](runbooks/medgemma-27b.md) | [`medgemma-27b.yaml`](recipes/medgemma-27b.yaml) |
| **Other** · **12 recipes** | | | |
| Other | `kolibri1-vllm-plugin.yaml` · 2026-12-17 | — | [`kolibri1-vllm-plugin.yaml`](recipes/kolibri1-vllm-plugin.yaml) |
| Other | Muse-Glimmer 30B · 2026-12-17 | [`muse-glimmer-30b.md`](runbooks/muse-glimmer-30b.md) | [`muse-glimmer-30b.yaml`](recipes/muse-glimmer-30b.yaml) |
| Other | Sage A15 · 2026-12-17 | [`sage-a15.md`](runbooks/sage-a15.md) | [`sage-a15.yaml`](recipes/sage-a15.yaml) |
| Other | Hy4-flash EXL3 · DFly adaptive spec · 2026-11-22 | [`hy4-flash-exl3-dfly-adaptive-spec.md`](runbooks/hy4-flash-exl3-dfly-adaptive-spec.md) | [`hy4-flash-exl3-dfly-adaptive-spec.yaml`](recipes/hy4-flash-exl3-dfly-adaptive-spec.yaml) |
| Other | Hy4-flash EXL3 · TensorFold CUDA port · 2026-11-21 | [`hy4-flash-exl3-tensorfold-cuda-port.md`](runbooks/hy4-flash-exl3-tensorfold-cuda-port.md) | [`hy4-flash-exl3-tensorfold-cuda-port.yaml`](recipes/hy4-flash-exl3-tensorfold-cuda-port.yaml) |
| Other | Hy4-flash EXL3 · vLLM TP1 · 2026-11-21 | [`hy4-flash-exl3-vllm-tp1.md`](runbooks/hy4-flash-exl3-vllm-tp1.md) | [`hy4-flash-exl3-vllm-tp1.yaml`](recipes/hy4-flash-exl3-vllm-tp1.yaml) |
| Other | `muse-spark-816b-1.8bpw-tp2.yaml` · 2026-10-30 | — | [`muse-spark-816b-1.8bpw-tp2.yaml`](recipes/muse-spark-816b-1.8bpw-tp2.yaml) |
| Other | Laguna S 2.1 · 2026-10-27 | [`laguna-s-2.1.md`](runbooks/laguna-s-2.1.md) | [`laguna-s-2.1.yaml`](recipes/laguna-s-2.1.yaml) |
| Other | `ornith-1.5-122b-exl3-eaq-mtp-k1.yaml` · 2026-10-27 | — | [`ornith-1.5-122b-exl3-eaq-mtp-k1.yaml`](recipes/ornith-1.5-122b-exl3-eaq-mtp-k1.yaml) |
| Other | `ornith-1.5-122b-exl3-eaq-tp1.yaml` · 2026-10-27 | — | [`ornith-1.5-122b-exl3-eaq-tp1.yaml`](recipes/ornith-1.5-122b-exl3-eaq-tp1.yaml) |
| Other | Puzzle 75B · 2026-10-27 | [`puzzle-75b.md`](runbooks/puzzle-75b.md) | [`puzzle-75b.yaml`](recipes/puzzle-75b.yaml) |
| Other | `muse-spark-open-816b-exl3-tp2.yaml` · 2026-10-26 | — | [`muse-spark-open-816b-exl3-tp2.yaml`](recipes/muse-spark-open-816b-exl3-tp2.yaml) |
## Benchmark interpretation

A benchmark row without its setup is a story, not evidence. Each published number should state:

- model revision and quantization;
- runtime, container/image digest, and critical patches;
- context depth and output length;
- requested concurrency versus actual server scheduling;
- sampling and thinking mode;
- TTFT, decode rate, tail latency, acceptance, and peak unified-memory use;
- failures, restarts, and recovery behavior.

### Common traps on GB10

| Trap | What to do instead |
|---|---|
| Treating `gpu_memory_utilization` as physical free memory | Budget the full 121 GB unified pool, including OS, compiler workspace, and KV. |
| Copying a 5090 or H200 throughput claim | Reproduce on GB10; bandwidth and runtime behavior do not transfer. |
| Disabling thinking to make a score look good | Keep thinking on for agentic quality tests unless the benchmark explicitly studies that switch. |
| Calling a 262K HTTP response “long-context correctness” | Run retrieval/needle tests and retain the actual completion. |
| Calling queued batch-1 requests “concurrency” | Record queue delay and fairness; do not advertise independent lanes. |
| Clearing compile caches during ordinary model switches | Preserve compiled assets unless the same model’s speculative configuration or runtime has changed. |
| Measuring decode with short, EOS-terminated completions (e.g. tg=128 without exact_tg) | Force full-length output: min_tokens=tg + ignore_eos (llama-benchy --exact-tg), report steady-state at tg>=400. Measured A/B on qwen3.8-flash-next NVFP4: short-completion numbers under-report the same lane by 25-275% depending on depth and concurrency (worst at deep x high-conc). See runbooks/qwen38-flash-next-mtp3-draftvocab47k.md. |

---

## Repository map

```text
sparkrun-recipes/
├── recipes/       Machine-readable SparkRun and Arena contracts
├── runbooks/      Operations notes, validation gates, recovery procedures
├── scripts/       Canonical switch/stage helpers
├── benchmarks/    Dated measurements and raw benchmark notes
├── docker/        Dockerfiles, launchers, and source patches
├── runtime/       Custom SparkRun runtime plugins
└── .sparkrun/     Registry manifest
```

---

## Contributing

Contributions are welcome when they make a lane more reproducible, safer, or better measured.

1. Open an issue with the model, quantization, runtime, GB10 hardware details, and primary source links.
2. Do not submit a benchmark screenshot alone. Include the exact command, model revision, image digest, context, concurrency, sampling, and failure state.
3. New recipes need a paired runbook and an explicit safe staging path.
4. New containers must be public before Arena use.
5. Never smuggle a local model path or a `resolved_model_path` into an Arena submission.

### Support the project

If this repository saved you a few failed boots, you can support the work at [Buy Me a Coffee](https://buymeacoffee.com/aitamedia), or follow [@jaita on X](https://x.com/jaita) for new recipes and benchmark notes.

> GitHub Sponsors is not currently active for `styles01`; the repository’s native GitHub **Sponsor** button is configured to route to the active Buy Me a Coffee page until a GitHub Sponsors profile is enabled.

---

## Credits

This repository builds on a broad set of primary sources and practitioner work. Individual runbooks cite the exact model cards, commits, papers, issues, and upstream recipes they rely on.

Special thanks to Avifenesh, @sudoingX, @spark_arena, vic305, dealignai, Drowzeys, 0xBakeer, Mia AI Lab,
Daniel Han, Bleysg, antirez, and the Qwen, DeepSeek, NVIDIA, SGLang, vLLM, and llama.cpp communities.
