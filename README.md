<div align="center">

# SparkRun Recipes

**Source-pinned inference recipes for the NVIDIA DGX Spark.** Native recipes, benchmark evidence, and runbooks for GB10.

[![DGX Spark](https://img.shields.io/badge/hardware-DGX%20Spark%20GB10-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Spark Arena](https://img.shields.io/badge/Spark%20Arena-native%20recipes-181717?style=for-the-badge&logo=github&logoColor=white)](https://spark-arena.com)
[![Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-support-yellow?style=for-the-badge&logo=buy-me-a-coffee&logoColor=white)](https://buymeacoffee.com/aitamedia)
[![Follow on X](https://img.shields.io/badge/Follow%20%40jaita%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/jaita)

[Production lanes](#the-canonical-lanes) · [Start Here](#start-here) · [Arena](#native-spark-arena-benchmarking) · [Recipe Catalog](#recipe-catalog) · [Benchmarks](#benchmark-interpretation) · [Contributing](#contributing)

</div>

> [!IMPORTANT]
> A DGX Spark has one unified 121 GB memory pool. These recipes are **exclusive lanes**: run one serious model or video workload at a time. Every production claim here belongs to a specific model revision, runtime, quantization, context, and workload. Read the linked runbook before switching anything.

---

## Release status (2026-12-17)

- **Published:** the uncensored pack and its vanilla reference are live on Hugging Face (`aitamedia`), with serving images on ghcr (`dsv41-serve:v6` + the in-pack loader build).
- **Canonical:** the seven lanes below — the uncensored lane is the daily driver; the vanilla twin exists so every claim is checkable.
- **Benchmarked:** live-lane numbers measured 2026-12-17, clocks locked — the evidence column above is the whole story.
- **Retired:** the 1017 generation lives in the `demoted/` subfolder, recipes and runbooks intact.
- **Benchmarks:** the Spark Arena grid runs nightly — vanilla results follow, uncensored results the day after.

## The canonical lanes

The lanes we run in production today, in recommendation order. Each row gives the exact model pack (public Hugging Face link, quantization), the serving topology, and the paired runbook so the lane is reproducible on your own Spark pair. The retired 1017 pair lives in the [recipe catalog](#recipe-catalog).

| # | Model (Pack) | Runbook/Recipe | Stats/Notes |
|---|---|---|---|
| 1 | **DeepSeek-V4.1-Flash-1214 · UNCENSORED** · [`aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) · EXL3 2.79 bpw, 54 in-pack modules | [`recipes/deepseek-v41-1214-uncensored-tp2.yaml`](recipes/deepseek-v41-1214-uncensored-tp2.yaml) · [`runbooks/deepseek-v41-1214-uncensored-tp2.md`](runbooks/deepseek-v41-1214-uncensored-tp2.md) · [`…-UNCENSORED`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) | • Measured 2026-12-17, clocks locked — point-form battery: [runbook](runbooks/deepseek-v41-1214-uncensored-tp2.md) · full disclosure: [HF card](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) |
| 2 | **DeepSeek-V4.1-Flash-1214 · vanilla reference (uncensoring not applied)** · [`aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw) (EXL3 2.79 bpw, 0 plain-BF16 modules) | [`recipes/deepseek-v41-1214-vanilla-tp2.yaml`](recipes/deepseek-v41-1214-vanilla-tp2.yaml) · [`runbooks/deepseek-v41-1214-vanilla-tp2.md`](runbooks/deepseek-v41-1214-vanilla-tp2.md) · [`aitamedia/…-2.79bpw`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw) | • Boots and serves reliably on 2× DGX Spark with the same 1.4 GB KV cache as the uncensored twin (verified 2026-12-17).<br>• Scheduled Spark Arena benchmark legs run 2026-12-18 (vanilla) and 2026-12-19 (uncensored).<br>• Not a daily-use lane — it exists to be the unedited reference. |
| 3 | **GLM-5.3-Flash** · `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` (EXL3 4 bpw) | [`recipes/glm-5.3-flash-exl3-k2.yaml`](recipes/glm-5.3-flash-exl3-k2.yaml) · [`runbooks/glm-5.3-flash-exl3-k2.md`](runbooks/glm-5.3-flash-exl3-k2.md) | The mixed general + visual/motion work lane. Recipe/runbook pair included — re-verify on your own workload. |
| 4 | **Qwen3.8-Flash-Next (125B-A6B)** · plain **EXL3 native MTP** | [`recipes/qwen38-flash-next-exl3-native.yaml`](recipes/qwen38-flash-next-exl3-native.yaml) · [`scripts/switch-to-qwen38-exl3.sh`](scripts/switch-to-qwen38-exl3.sh) | ~54.3 tok/s live decode, 0.70 cumulative draft acceptance (2026-09-23). The long-serving prior daily driver — still the fastest single-stream EXL3 route we measured. **NOT the TensorFold variant** (that stays arena/experimental). |
| 5 | **Hy4-Flash EXL3 — DFly adaptive spec** · `hy4-flash-exl3` | vLLM TP1 + FP8-native dense — fastest Hy4 decode, the daily-driver Hy4 lane. Recipe: [`recipes/hy4-flash-exl3-dfly-adaptive-spec.yaml`](recipes/hy4-flash-exl3-dfly-adaptive-spec.yaml) · Runbook: [`runbooks/hy4-flash-exl3-dfly-adaptive-spec.md`](runbooks/hy4-flash-exl3-dfly-adaptive-spec.md) | **21.4 tok/s single** (+38% vs the prior Hy4 lane); canonical (owner 2026-12-17). |
| 6 | **Ling-Sante VL 3.1 (MXFP4, air-VL)** | SGLang — the current canonical Ling lane, superseding the Ling-3.0 Sante pair (prior-gen rows live in the recipe catalog). Recipe: [`recipes/lingsante31-airvl-mxfp4-sglang.yaml`](recipes/lingsante31-airvl-mxfp4-sglang.yaml) · Runbook: [`runbooks/lingsante31-airvl-sglang-mxfp4.md`](runbooks/lingsante31-airvl-sglang-mxfp4.md) | Air-VL vision lane on the FP4 pack. |
| 7 | **Qwen 4 35B NVFP4** | vLLM — 4+ lanes · 262K · native MTP; the fast high-concurrency lane. Recipe: [`recipes/qwen-35b.yaml`](recipes/qwen-35b.yaml) · Runbook: [`runbooks/qwen-35b.md`](runbooks/qwen-35b.md) | Promoted canonical (owner 2026-12-17) — matches the long-running qwen4-35b serving lane. |
| 8 | **Mistral 5 Flash 422B (NemoChonk-Flash-422B-A24B, VISION)** · [`aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw`](https://huggingface.co/aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw) · EXL3 3.0 bpw + official Pixtral vision tower + MTP-3 | Runbook: [`runbooks/mistral-flash-422b-vision.md`](runbooks/mistral-flash-422b-vision.md) · Container: `ghcr.io/styles01/mistral-flash-serve:v1` | **38–41 tok/s drafted prose (peak 43.8) · 1,225–1,354 tok/s prefill · ~4 ms cached turns · vision ~250 tok/image** — photos in, correct answers out (owner-crowned 2026-12-25).<br>• Pack ships vision baked in (the publisher's base quant was text-only; tower extracted byte-exact from the official release).<br>• Multi-turn prefix cache: full shared-prefix reuse (~4 ms turn 2+). |

Everything else we have ever tested — engine swaps, draft stacks, quant variants, video lanes, the whole long tail — lives in the [recipe catalog](#recipe-catalog) below, including the retired 1017 pair.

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

One row per tracked recipe, grouped by provider. Retired and superseded recipes keep their rows —
their files live in the `demoted/` subfolder, never deleted (recipes are working IP; git history
preserves the last-verified state). Runbook-only pairings sit in their family with `runbook only`
in the Recipe column.

| Provider | Model, variant | Date | Runbook | Recipe | Notes |
|---|---|---|---|---|---|
| **DeepSeek** · **2 live + 3 archived + 2 retired (7)** | | | | | |
| DeepSeek | DeepSeek V4.1 Flash 1214 Uncensored TP2 · EXL3 2.79 bpw | 2026-12-17 | [`deepseek-v41-1214-uncensored-tp2.md`](runbooks/deepseek-v41-1214-uncensored-tp2.md) | [`deepseek-v41-1214-uncensored-tp2.yaml`](recipes/deepseek-v41-1214-uncensored-tp2.yaml) | Daily driver; 54 in-pack BF16 modules |
| DeepSeek | DeepSeek V4.1 Flash 1214 vanilla TP2 · EXL3 2.79 bpw | 2026-12-17 | [`deepseek-v41-1214-vanilla-tp2.md`](runbooks/deepseek-v41-1214-vanilla-tp2.md) | [`deepseek-v41-1214-vanilla-tp2.yaml`](recipes/deepseek-v41-1214-vanilla-tp2.yaml) | Unedited reference twin |
| DeepSeek | DeepSeek V4-Flash 0731 DS4 | 2026-10-27 | — | [`deepseek-v4-flash-0731-ds4.yaml`](recipes/deepseek-v4-flash-0731-ds4.yaml) | 100 GB DS4 pack era |
| DeepSeek | DeepSeek V4-Flash 0731 | 2026-10-27 | — | [`deepseek-v4-flash-0731.yaml`](recipes/deepseek-v4-flash-0731.yaml) | Original 0731 recipe |
| DeepSeek | DeepSeek V4-Flash 0731 vision-exp | 2026-10-27 | [`deepseek-v4-flash-vision-exp-ds4-experimental.md`](runbooks/deepseek-v4-flash-vision-exp-ds4-experimental.md) | [`deepseek-v4-flash-vision-exp-ds4-experimental.yaml`](recipes/deepseek-v4-flash-vision-exp-ds4-experimental.yaml) | Experimental vision variant |
| DeepSeek | DeepSeek V4.1 Flash 1017 EXL3 TP2 (retired 2026-12-17) | 2026-10-17 | [`deepseek-v41-1017-exl3-tp2.md`](demoted/runbooks/deepseek-v41-1017-exl3-tp2.md) | [`deepseek-v41-1017-exl3-tp2.yaml`](demoted/recipes/deepseek-v41-1017-exl3-tp2.yaml) | Vanilla 1017 generation, superseded by 1214 |
| DeepSeek | DeepSeek V4.1 Flash 1017 Ablit TP2 (retired 2026-12-17) | 2026-10-17 | [`deepseek-v41-1017-ablit-tp2.md`](demoted/runbooks/deepseek-v41-1017-ablit-tp2.md) | [`deepseek-v41-1017-ablit-tp2.yaml`](demoted/recipes/deepseek-v41-1017-ablit-tp2.yaml) | Ablit 1017 generation, superseded by 1214 |
| **Qwen** · **5 live + 8 archived + 2 runbook-only (15)** | | | | | |
| Qwen | Qwen 3.8 Flash-Next MTP3 + draftvocab47k | 2026-12-17 | [`qwen38-flash-next-mtp3-draftvocab47k.md`](runbooks/qwen38-flash-next-mtp3-draftvocab47k.md) | [`qwen38-flash-next-mtp3-draftvocab47k.yaml`](recipes/qwen38-flash-next-mtp3-draftvocab47k.yaml) | 125B-A6B NVFP4 · 262K · MTP k=3 · 47k draft vocab · FP8 KV; passed all 28 v27 suite cells (Arena 1789171536939) |
| Qwen | Qwen 3.8 Flash-Next TensorFold | 2026-12-17 | [`qwen38-flash-next-tensorfold.md`](runbooks/qwen38-flash-next-tensorfold.md) | [`qwen38-flash-next-tensorfold.yaml`](recipes/qwen38-flash-next-tensorfold.yaml) | TF stack lane |
| Qwen | Qwen 4 35B NVFP4 | 2026-10-27 | [`qwen-35b.md`](runbooks/qwen-35b.md) | [`qwen-35b.yaml`](recipes/qwen-35b.yaml) | 4+ lanes · 262K · native MTP; fast high-concurrency lane |
| Qwen | Qwen 122B DFlash v2.6 | 2026-10-27 | [`qwen-122b.md`](runbooks/qwen-122b.md) | [`qwen-122b.yaml`](recipes/qwen-122b.yaml) | Long-running 122B serving lane; 3 lanes |
| Qwen | Qwen 3.8 Flash-Next EXL3 native MTP | 2026-10-27 | [`qwen38-flash-next-exl3-native.md`](runbooks/qwen38-flash-next-exl3-native.md) | [`qwen38-flash-next-exl3-native.yaml`](recipes/qwen38-flash-next-exl3-native.yaml) | ~54.3 tok/s single, 0.70 draft acceptance; fastest single-stream EXL3 route |
| Qwen | Qwen 3.8 Flash-Next TensorFold — llama.cpp Q3/Q4 · Mia NVFP4 · plain NVFP4 | — | [`qwen38-flash-next-tensorfold.md`](runbooks/qwen38-flash-next-tensorfold.md) | runbook only | Variants measured in the TF study; no recipe |
| Qwen | Qwen 3.5 Bolt 74B (A9B) EXL3 | — | — | runbook only | EXL3 sizes 2.5–6.0 available; no recipe |
| Qwen | Qwen 3.8 Flash-Next DS4 (retired 2026-12-17) | 2026-11-01 | [`qwen38-flash-next-ds4.md`](demoted/runbooks/qwen38-flash-next-ds4.md) | [`qwen38-flash-next-ds4.yaml`](demoted/recipes/qwen38-flash-next-ds4.yaml) | DS4-pack era of the Flash-Next lane |
| Qwen | Qwen 3.8 27B NVFP4 DeepSpark (retired 2026-12-17) | 2026-11-01 | — | [`qwen-38-27b-nvfp4-dspark.yaml`](demoted/recipes/qwen-38-27b-nvfp4-dspark.yaml) | 27B NVFP4 vLLM route |
| Qwen | Qwen 3.8 27B NVFP4 Eagle SGLang (retired 2026-12-17) | 2026-11-01 | [`qwen-38-27b-nvfp4-eagle-sglang.md`](demoted/runbooks/qwen-38-27b-nvfp4-eagle-sglang.md) | [`qwen-38-27b-nvfp4-eagle-sglang.yaml`](demoted/recipes/qwen-38-27b-nvfp4-eagle-sglang.yaml) | SGLang + Eagle route |
| Qwen | Qwen 3.8 27B NVFP4 SGLang (retired 2026-12-17) | 2026-11-01 | — | [`qwen-38-27b-nvfp4-sglang.yaml`](demoted/recipes/qwen-38-27b-nvfp4-sglang.yaml) | SGLang route |
| Qwen | Qwen 3.8 27B FP8 DeepSpark SGLang (retired 2026-12-17) | 2026-11-01 | — | [`qwen-38-27b-fp8-dspark-sglang.yaml`](demoted/recipes/qwen-38-27b-fp8-dspark-sglang.yaml) | FP8 SGLang route |
| Qwen | Qwen 3.8 27B FP8 DeepSpark (retired 2026-12-17) | 2026-11-01 | — | [`qwen-38-27b-fp8-dspark.yaml`](demoted/recipes/qwen-38-27b-fp8-dspark.yaml) | FP8 vLLM route |
| Qwen | Qwen 3.8 27B FP8 EuGr (retired 2026-12-17) | 2026-11-01 | — | [`qwen-38-27b-fp8-eugr-leader.yaml`](demoted/recipes/qwen-38-27b-fp8-eugr-leader.yaml) | EuGr leaderboard era |
| Qwen | Qwen 3.8 27B (retired 2026-12-17) | 2026-11-01 | [`qwen-38-27b.md`](demoted/runbooks/qwen-38-27b.md) | [`qwen-38-27b.yaml`](demoted/recipes/qwen-38-27b.yaml) | First 27B pack lane |
| Qwen | Qwen 3.8 27B EXL3 native MTP experimental (retired 2026-12-17) | 2026-11-01 | [`qwen3.8-27b-exl3-native-mtp-experimental.md`](demoted/runbooks/qwen3.8-27b-exl3-native-mtp-experimental.md) | [`qwen3.8-27b-exl3-native-mtp-experimental.yaml`](demoted/recipes/qwen3.8-27b-exl3-native-mtp-experimental.yaml) | MTP experimental route |
| Qwen | Qwen 3.8 27B NVFP4 3D workbench (retired 2026-12-17) | 2026-11-01 | [`qwen3.8-27b-nvfp4-3d-workbench.md`](demoted/runbooks/qwen3.8-27b-nvfp4-3d-workbench.md) | [`qwen3.8-27b-nvfp4-3d-workbench.yaml`](demoted/recipes/qwen3.8-27b-nvfp4-3d-workbench.yaml) | 3D workbench lane |
| Qwen | Qwen 3.8 Flash-Next image (retired 2026-12-17) | 2026-12-05 | — | [`qwen3.8-flash-next-image.yaml`](demoted/recipes/qwen3.8-flash-next-image.yaml) | Flash-Next image route |
| Qwen | Qwen 3.8 Flash-Next llama.cpp (retired 2026-12-17) | 2026-12-05 | — | [`qwen3.8-flash-next-llamacpp.yaml`](demoted/recipes/qwen3.8-flash-next-llamacpp.yaml) | llama.cpp route |
| Qwen | Qwen 3.8 Flash-Next Mia NVFP4 220K (retired 2026-12-17) | 2026-12-05 | — | [`qwen3.8-flash-next-mia-nvfp4-220k.yaml`](demoted/recipes/qwen3.8-flash-next-mia-nvfp4-220k.yaml) | Mia NVFP4 220K ctx |
| Qwen | Qwen 3.8 Flash-Next NVFP4 (retired 2026-12-17) | 2026-12-05 | — | [`qwen3.8-flash-next-nvfp4.yaml`](demoted/recipes/qwen3.8-flash-next-nvfp4.yaml) | NVFP4 route |
| Qwen | Qwen 3.8 Flash-Next Q3 2-lane (retired 2026-12-17) | 2026-12-05 | — | [`qwen3.8-flash-next-q3-2lane.yaml`](demoted/recipes/qwen3.8-flash-next-q3-2lane.yaml) | 2-lane Q3 |
| Qwen | Qwen 3.8 Flash-Next Q3 3-lane (retired 2026-12-17) | 2026-12-05 | — | [`qwen3.8-flash-next-q3-3lane.yaml`](demoted/recipes/qwen3.8-flash-next-q3-3lane.yaml) | 3-lane Q3 |
| Qwen | Qwen 3.8 Flash-Next vLLM NVFP4 (retired 2026-12-17) | 2026-12-05 | — | [`qwen3.8-flash-next-vllm-nvfp4.yaml`](demoted/recipes/qwen3.8-flash-next-vllm-nvfp4.yaml) | vLLM NVFP4 route |
| **GLM** · **4** | | | | | |
| GLM | GLM-5.3-Flash EXL3 K2 (one-Spark) | 2026-10-27 | [`glm-5.3-flash-exl3-k2.md`](runbooks/glm-5.3-flash-exl3-k2.md) | [`glm-5.3-flash-exl3-k2.yaml`](recipes/glm-5.3-flash-exl3-k2.yaml) | Mixed general + visual work lane |
| GLM | GLM-5.3-Flash Q2 MTP text (experimental) | 2026-10-27 | [`glm-5.3-flash-q2-mtp-text-experimental.md`](runbooks/glm-5.3-flash-q2-mtp-text-experimental.md) | [`glm-5.3-flash-q2-mtp-text-experimental.yaml`](recipes/glm-5.3-flash-q2-mtp-text-experimental.yaml) | Experimental Q2 MTP |
| GLM | GLM-5.3 B12x fallback | 2026-10-22 | — | [`glm53-b12x-fallback.yaml`](recipes/glm53-b12x-fallback.yaml) | Fallback lane |
| GLM | GLM-5.3 Flare | 2026-10-22 | — | [`glm53-flare.yaml`](recipes/glm53-flare.yaml) | Flare variant |
| **Ling** · **1 live + 6 retired (7)** | | | | | |
| Ling | LingSante-3.1 air-VL MXFP4 SGLang | 2026-12-17 | [`lingsante31-airvl-sglang-mxfp4.md`](runbooks/lingsante31-airvl-sglang-mxfp4.md) | [`lingsante31-airvl-mxfp4-sglang.yaml`](recipes/lingsante31-airvl-mxfp4-sglang.yaml) | Canonical Ling lane; vision, FP4 pack |
| Ling | LingSante-3.0 FP4 TP1 (retired 2026-12-17) | 2026-12-03 | [`ling30-flash-sante-fp4-tp1.md`](demoted/runbooks/ling30-flash-sante-fp4-tp1.md) | [`ling30-flash-sante-fp4-tp1.yaml`](demoted/recipes/ling30-flash-sante-fp4-tp1.yaml) | Prior-gen Sante TP1 |
| Ling | LingSante-3.0 FP4 Arena (retired 2026-12-17) | 2026-12-03 | — | [`ling30-flash-sante-fp4-arena.yaml`](demoted/recipes/ling30-flash-sante-fp4-arena.yaml) | Arena profile of the 3.0 lane |
| Ling | LingSante-3.0 FP8 TP2 (retired 2026-12-17) | 2026-12-03 | — | [`ling30-flash-sante-fp8-tp2.yaml`](demoted/recipes/ling30-flash-sante-fp8-tp2.yaml) | FP8 TP2 variant |
| Ling | Ling 3.0 Flash INT4 (retired 2026-12-17) | 2026-11-01 | [`ling-3.0-flash-int4.md`](demoted/runbooks/ling-3.0-flash-int4.md) | [`ling-3.0-flash-int4.yaml`](demoted/recipes/ling-3.0-flash-int4.yaml) | INT4 era |
| Ling | Ling 3.0 Flash vLLM (retired 2026-12-17) | 2026-11-01 | — | [`ling-3.0-flash-vllm.yaml`](demoted/recipes/ling-3.0-flash-vllm.yaml) | vLLM route |
| Ling | Ling 3.0 Flash SGLang DeepSpark (retired 2026-12-17) | 2026-11-01 | — | [`ling-3.0-flash-sglang-dspark.yaml`](demoted/recipes/ling-3.0-flash-sglang-dspark.yaml) | SGLang DeepSpark route |
| **Hy4** · **1 live + 2 retired (3)** | | | | | |
| Hy4 | Hy4-Flash EXL3 DFly adaptive spec | 2026-11-22 | [`hy4-flash-exl3-dfly-adaptive-spec.md`](runbooks/hy4-flash-exl3-dfly-adaptive-spec.md) | [`hy4-flash-exl3-dfly-adaptive-spec.yaml`](recipes/hy4-flash-exl3-dfly-adaptive-spec.yaml) | Fastest Hy4 decode, 21.4 tok/s single (+38%); daily-driver Hy4 lane · 256K · 3 streams |
| Hy4 | Hy4-Flash EXL3 vLLM TP1 (retired 2026-11-22) | 2026-11-01 | [`hy4-flash-exl3-vllm-tp1.md`](demoted/runbooks/hy4-flash-exl3-vllm-tp1.md) | [`hy4-flash-exl3-vllm-tp1.yaml`](demoted/recipes/hy4-flash-exl3-vllm-tp1.yaml) | Superseded by DFly |
| Hy4 | Hy4-Flash EXL3 TensorFold CUDA port (retired 2026-11-22) | 2026-11-01 | [`hy4-flash-exl3-tensorfold-cuda-port.md`](demoted/runbooks/hy4-flash-exl3-tensorfold-cuda-port.md) | [`hy4-flash-exl3-tensorfold-cuda-port.yaml`](demoted/recipes/hy4-flash-exl3-tensorfold-cuda-port.yaml) | TensorFold port era |
| **Nemotron** · **1 live + 3 archived (4)** | | | | | |
| Nemotron | Nemotron 3.5 Lightning 30B A3B NVFP4 | 2026-12-17 | [`nemotron-3.5-lightning-30b-a3b-nvfp4.md`](runbooks/nemotron-3.5-lightning-30b-a3b-nvfp4.md) | [`nemotron-3.5-lightning-30b-a3b-nvfp4.yaml`](recipes/nemotron-3.5-lightning-30b-a3b-nvfp4.yaml) | 100K multi-agent lane; 30B A3B NVFP4 |
| Nemotron | Nemotron 3.5 Bolt 74B A9B 24GB | 2026-10-27 | — | [`nemotron-3.5-bolt-74b-a9b-24gb.yaml`](recipes/nemotron-3.5-bolt-74b-a9b-24gb.yaml) | Bolt 74B route |
| Nemotron | Nemotron 3.5 Super-VL NVFP4 120B | 2026-10-27 | [`nemotron-super-120b-nvfp4.md`](runbooks/nemotron-super-120b-nvfp4.md) | [`nemotron-super-120b-nvfp4.yaml`](recipes/nemotron-super-120b-nvfp4.yaml) | 120B Super-VL lane |
| Nemotron | Nemotron 3.5 Super-VL NVFP4 (compact) | 2026-10-27 | — | [`nemotron-3.5-super-vl-nvfp4.yaml`](recipes/nemotron-3.5-super-vl-nvfp4.yaml) | Compact Super-VL recipe |
| **MedGemma** · **3** | | | | | |
| MedGemma | MedGemma 2 26B A4B NVFP4 (ModelOpt, multimodal) | 2026-12-05 | runbook + [exam kit & results](MEDGEMMA2-EXAM-KIT/EXAM.md) | [`medgemma-2-26b-a4b-nvfp4.yaml`](recipes/medgemma-2-26b-a4b-nvfp4.yaml) | 262K ctx · single GB10 · vLLM v0.35.0 pinned · [`biltiqai/medgemma-2-26B-A4B-it-NVFP4`](https://huggingface.co/biltiqai/medgemma-2-26B-A4B-it-NVFP4) |
| MedGemma | MedGemma 27B MediComp | 2026-10-27 | [`medgemma-27b-medicomp.md`](runbooks/medgemma-27b-medicomp.md) | [`medgemma-27b-medicomp.yaml`](recipes/medgemma-27b-medicomp.yaml) | MediComp serving lane |
| MedGemma | MedGemma 27B | 2026-10-27 | [`medgemma-27b.md`](runbooks/medgemma-27b.md) | [`medgemma-27b.yaml`](recipes/medgemma-27b.yaml) | Medical-domain lane; sibling recipes, no documented ranking |
| **Muse** · **1 live + 2 retired (3)** | | | | | |
| Muse | Muse-Glimmer 30B | 2026-12-17 | [`muse-glimmer-30b.md`](runbooks/muse-glimmer-30b.md) | [`muse-glimmer-30b.yaml`](recipes/muse-glimmer-30b.yaml) | SGLang creative lane; 131K-class |
| Muse | Muse-Spark 816B 1.8bpw TP2 (retired 2026-12-17) | 2026-11-01 | — | [`muse-spark-816b-1.8bpw-tp2.yaml`](demoted/recipes/muse-spark-816b-1.8bpw-tp2.yaml) | 1.8bpw experimental |
| Muse | Muse-Spark Open 816B EXL3 TP2 (retired 2026-12-17) | 2026-11-01 | — | [`muse-spark-open-816b-exl3-tp2.yaml`](demoted/recipes/muse-spark-open-816b-exl3-tp2.yaml) | Open-weights 816B |
| **Miscellaneous** · **5** | | | | | |
| Kolibri | Kolibri1 vLLM plugin | 2026-12-17 | — | [`kolibri1-vllm-plugin.yaml`](recipes/kolibri1-vllm-plugin.yaml) | Plugin lane |
| Sage | Sage A15 | 2026-12-17 | [`sage-a15.md`](runbooks/sage-a15.md) | [`sage-a15.yaml`](recipes/sage-a15.yaml) | A15 lane |
| Laguna | Laguna S 2.1 | 2026-10-27 | [`laguna-s-2.1.md`](runbooks/laguna-s-2.1.md) | [`laguna-s-2.1.yaml`](recipes/laguna-s-2.1.yaml) | Long-context code lane; 131K-class |
| Ornith | Ornith 1.5 122B EXL3 EAQ MTP k=1 | 2026-10-27 | — | [`ornith-1.5-122b-exl3-eaq-mtp-k1.yaml`](recipes/ornith-1.5-122b-exl3-eaq-mtp-k1.yaml) | MTP draft route |
| Ornith | Ornith 1.5 122B EXL3 EAQ TP1 | 2026-10-27 | — | [`ornith-1.5-122b-exl3-eaq-tp1.yaml`](recipes/ornith-1.5-122b-exl3-eaq-tp1.yaml) | TP1 route |
| Puzzle | Puzzle 75B | 2026-10-27 | [`puzzle-75b.md`](runbooks/puzzle-75b.md) | [`puzzle-75b.yaml`](recipes/puzzle-75b.yaml) | Available lane |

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

<!-- BEGIN GENERATED: performance -->
<!-- Generated by scripts/render_docs.py -- do not edit between the markers. -->

| benchmark_id | date | recipe | model | display_id | image | topology | cells | wall_time | kv_pool | sparkrun | profile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bench_93147be9f42a | 2026-12-22 | deepseek-v41-1017-ablit-tp2 | DeepSeek-4.1-Flash | aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED | dsv41-serve:v6-ablitp | sparkduo-TP2 | 28 | 2h57m | 1.4G proven-fit | 0.4.4 | official-spark-arena-v2 |
<!-- END GENERATED: performance -->

## Experiment discipline

Serving changes go through experiments, not ad-hoc recipe edits (structure adopted from spark-ds41f; see `experiments/_template/`):

- **One causal variable per boot.** Every experiment changes exactly one serve-args delta vs the baseline of record; a multi-flag boot tells you nothing about cause.
- **Two boots per candidate with CIs.** A single run is a sighting, not a result: the effect must reproduce on an identical second boot, acceptance requires non-overlapping confidence intervals.
- **Receipts live in `manifests/benchmarks/`.** Each benchmark leaves a same-schema `identity.json` plus raw `results.yaml`/`results.csv`; the promoted recipe carries `benchmark_reference:` pointing at the qualifying bench id, and `scripts/render_docs.py` folds receipts into the generated README performance table.
- **Failed runs are archived in `experiments/`.** No recipe change follows from a failed candidate: args revert, receipts and the decision (Result / Promoted / Reverted / Receipts) are archived under the experiment's directory.
- **Improvements go upstream.** Generalizable wins (serving-stack, engine, tooling) are proposed upstream rather than hoarded as local forks.

## Credits

The packs we quantize, the models we serve, and the recipes we learned from
are the work of many hands. Thank you:

- **Mistral AI** — the Mistral 5 Flash 422B (NemoChonk-Flash-422B-A24B, 422B
  total / 24B active) model; its release shards donate the vision tower and MTP
  layer for the [vision-enabled EXL3 pack](https://huggingface.co/aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw).
- **raulwesche** — the EXL3 3.0bpw quantization that lane serves
  ([raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw](https://huggingface.co/raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw)).
- **rafaelcaricio**, **cantkow**, **zrresearch**, **tonyd2wild**, **ericlewis**,
  **paulbrav** — the public DGX-Spark recipe authors whose Mistral-Flash and
  DeepSeek serving recipes are the reference points for our speed targets and
  speculative-decoding work.
- **NVIDIA** — DGX Spark and the CUDA/flashinfer ecosystem.
- The **flashinfer** and **vLLM** communities — the serving-stack foundations
  several of these lanes build on.
