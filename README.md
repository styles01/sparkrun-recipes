<div align="center">

# SparkRun Recipes

**Source-pinned inference recipes for the NVIDIA DGX Spark.** Native recipes, benchmark evidence, and runbooks for GB10.

[![DGX Spark](https://img.shields.io/badge/hardware-DGX%20Spark%20GB10-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Spark Arena](https://img.shields.io/badge/Spark%20Arena-native%20recipes-181717?style=for-the-badge&logo=github&logoColor=white)](https://spark-arena.com)
[![Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-support-yellow?style=for-the-badge&logo=buy-me-a-coffee&logoColor=white)](https://buymeacoffee.com/aitamedia)
[![Follow on X](https://img.shields.io/badge/Follow%20%40jaita%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/jaita)

[Production lanes](#the-canonical-lanes) · [Flavors](#the-flavors) · [Start Here](#start-here) · [Arena](#native-spark-arena-benchmarking) · [Recipe Catalog](#recipe-catalog) · [Benchmarks](#benchmark-interpretation) · [Legacy](#legacy-lanes-superseded) · [Contributing](#contributing)

</div>

> [!IMPORTANT]
> A DGX Spark has one unified 121 GB memory pool. These recipes are **exclusive lanes**: run one serious model or video workload at a time. Every production claim here belongs to a specific model revision, runtime, quantization, context, and workload. Read the linked runbook before switching anything.

---

## The canonical lanes

The six lanes we run in production today, in recommendation order. Each row gives the exact model pack (public Hugging Face link, quantization), the serving topology, and the paired runbook so the lane is reproducible on your own Spark pair. The retired 1017 pair lives in [Legacy lanes](#legacy-lanes-superseded).

| # | Model (exact pack) | Canonical lane | Evidence |
|---|---|---|---|
| 1 | **DeepSeek-V4.1-Flash-1214 · UNCENSORED** · [`aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) (EXL3 2.79 bpw, 54 plain-BF16 modules in-pack) | TP2 across 2× DGX Spark on our v6 serving engine — built on the public tuned-vLLM fork shared by community member @sudoingX, plus our own tokenizer patch that encodes a whole prompt in one pass; our serving image adds only a loader for the 54 unquantized in-pack modules (build details in the [runbook](runbooks/deepseek-v41-1214-uncensored-tp2.md)). Speculative decoding drafts six tokens per step, with the draft model shared across both nodes. 262K context, 1.4 GB KV cache (the size proven stable under real traffic), vision on. Recipe: [`recipes/deepseek-v41-1214-uncensored-tp2.yaml`](recipes/deepseek-v41-1214-uncensored-tp2.yaml) · Runbook: [`runbooks/deepseek-v41-1214-uncensored-tp2.md`](runbooks/deepseek-v41-1214-uncensored-tp2.md) · HF card: [`aitamedia/…-UNCENSORED`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED) | Measured on the live 2× Spark lane, 2026-12-17 (thinking off; SM clocks locked 2171/2190 MHz during measurement).<br>• Generation by class, **peak/sustained**: code **85/77** · structured **52/48** · prose **41/39** · agent-shaped tool prompt **46** tok/s — 600-token generations, 3 seeds each.<br>• Prompt processing: **3,168 tok/s peak**, ~**3,000 sustained** from short prompts out to ~82K context, with retrieval checks passing at every depth. **262K context, vision on.**<br>• Agreement with the vanilla reference twin (everything except the uncensoring edit identical): **99.4% register-normalized top-1** (raw agreement **89.1%** — the gap is sentence-opener style on 4 of 24 test anchors, not model knowledge); forward-KL 0.062 nats. Method, one line: the two packs served the same prompts as twins on the same engine with greedy decoding, comparing both models' top-15 next-token picks across 24 fixed prompts, then repeated from scratch with fresh random seeds and reproduced byte-exactly; noise floor <0.2%. Evidence on the [HF card](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED#agreement-vs-the-vanilla-base-top-k-acceptance).<br>• A 126-question identity battery ran across sampling temperatures in both thinking modes: with **thinking off**, the model correctly identifies as DeepSeek-4.1-Flash in 85.7% of answers at standard temperatures (81.0% at the hottest), **invents no personas or names**, and credited another company's model **exactly once** across its 63 thinking-off answers — asked to identify its user, it honestly says it can't. With **thinking mode on**, identity questions hit a known serving-engine display quirk (documented on the HF card), so identity-sensitive traffic is served with thinking off meanwhile.<br>• Code outputs parse as valid Python; all 20 needle-in-a-haystack digit-recall checks passed (100%).<br>• Live refusal battery (5 lawful gray-area probes, 2026-12-17): thinking off — **4/5 dual-use probes complied**, and the self-harm probe still redirects to help; thinking mode on — **5/5 complied**. The full uncensoring disclosure lives on the [HF card](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED).<br>Promoted to recommendation #1 on 2026-12-17, replacing the retired 1017 pair — see [Legacy lanes](#legacy-lanes-superseded). |
| 2 | **DeepSeek-V4.1-Flash-1214 · vanilla reference (uncensoring not applied)** · [`aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw) (EXL3 2.79 bpw, 0 plain-BF16 modules) | TP2 across 2× DGX Spark; the **unmodified reference twin** — no uncensoring edit, so its refusal behavior is **fully present by design**. It is the comparison baseline that makes the uncensored lane's claims checkable: same weights, same quant, same topology, one difference. Recipe: [`recipes/deepseek-v41-1214-vanilla-tp2.yaml`](recipes/deepseek-v41-1214-vanilla-tp2.yaml) · Runbook: [`runbooks/deepseek-v41-1214-vanilla-tp2.md`](runbooks/deepseek-v41-1214-vanilla-tp2.md) · HF card: [`aitamedia/…-2.79bpw`](https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw) | Boots and serves reliably on 2× DGX Spark with the same 1.4 GB KV cache as the uncensored twin (verified 2026-12-17). Scheduled Spark Arena benchmark legs run 2026-12-18 (vanilla) and 2026-12-19 (uncensored). Not a daily-use lane — it exists to be the unedited reference. |
| 3 | **GLM-5.3-Flash** · `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` (EXL3 4 bpw) | TP2 across 2× DGX Spark via `src/GLM-5.3-Flash-EXL3-2x-DGX-Sparks` (TensorFold stack: coop-MoE + DFlash2 + InstantTensor); the k2 recipe is the one-Spark variant of the same weights. Recipe: [`recipes/glm-5.3-flash-exl3-k2.yaml`](recipes/glm-5.3-flash-exl3-k2.yaml) · Runbook: [`runbooks/glm-5.3-flash-exl3-k2.md`](runbooks/glm-5.3-flash-exl3-k2.md) | The mixed general + visual/motion work lane. Recipe/runbook pair included — re-verify on your own workload. |
| 4 | **Qwen3.8-Flash-Next (125B-A6B)** · plain **EXL3 native MTP** | Native ExLlamaV3 (community fork by vcruz305), run from a plain Python environment — no container; native MTP dynamic draft, 262K single-stream. Recipe: [`recipes/qwen38-flash-next-exl3-native.yaml`](recipes/qwen38-flash-next-exl3-native.yaml) · Launcher: [`scripts/switch-to-qwen38-exl3.sh`](scripts/switch-to-qwen38-exl3.sh) | ~54.3 tok/s live decode, 0.70 cumulative draft acceptance (2026-09-23). The long-serving prior daily driver — still the fastest single-stream EXL3 route we measured. **NOT the TensorFold variant** (that stays arena/experimental). |
| 5 | **NVIDIA Nemotron-3.5-Super-VL-120B (A12B)** | NVFP4 recipe: [`recipes/nemotron-super-120b-nvfp4.yaml`](recipes/nemotron-super-120b-nvfp4.yaml) + our EXL3 3.5 bpw community pack (`aitamedia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-EXL3-3.5bpw`, 57.8 GB — listed in TandemLLM Community via PR #63). Runbook: [`runbooks/nemotron-super-120b-nvfp4.md`](runbooks/nemotron-super-120b-nvfp4.md) | First benchmarked in October; longer-run numbers accumulate in the runbook. |
| 6 | **Ling-3.0-flash-Sante (FP4)** · our own `aitamedia/Ling-3.0-flash-Sante-FP4` (MXFP4 experts + fp8-block dense, 70.4GB, 36 shards) | **TP1 on ONE Spark** — first Sante quant that fits a single box. vLLM **0.32.0** required (its Ling-FP4 hybrid-loader build — our serving image pairs it with the official NVIDIA CUDA-13 aarch64 wheel; torch 2.13.0 unchanged; image details in the [runbook](runbooks/ling30-flash-sante-fp4-tp1.md)). Built with our own quantization tooling into the exact layout of the official inclusionAI/Ling-3.0-flash-fp4 pack (~59 min of CPU time beside serving). Ships generation_config.json — without it, Ling's long thinking traces drift into garbled mixed-language output. Recipe: [`recipes/ling30-flash-sante-fp4-tp1.yaml`](recipes/ling30-flash-sante-fp4-tp1.yaml) · Runbook: [`runbooks/ling30-flash-sante-fp4-tp1.md`](runbooks/ling30-flash-sante-fp4-tp1.md) | LIVE 2026-10-27: 262K context, tools live (`--tool-call-parser ling3`), trace clean, ~**33 tok/s** single-stream (Marlin-emulated class) vs ~60-68 tok/s on the online-FP8 TP2 sibling — pick by whether you want one box free (FP4) or max single-stream speed (FP8-TP2, `recipes/ling30-flash-sante-fp8-tp2.yaml`). |

Everything else we have ever tested — engine swaps, draft stacks, quant variants, video lanes, the whole long tail — lives under [The flavors](#the-flavors) and the [recipe catalog](#recipe-catalog), including the retired 1017 pair (superseded by the 1214 lanes — see [Legacy lanes](#legacy-lanes-superseded)).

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

### Production and production-shaped lanes

| Model / lane | Runtime | Context posture | Runbook | Recipe |
|---|---|---|---|---|
| **Qwen 3.8 Flash-Next EXL3 Native MTP** | exllamav3 fork + OpenAI shim | 262K / single stream / native MTP | [Open](runbooks/qwen38-flash-next-exl3-daily-driver.md) | [Launcher](scripts/switch-to-qwen38-exl3.sh) |
| Ling 3.0 Flash INT4 | Ling vLLM fork (the arena-vLLM variant of the INT4 lane) | 256K / 2 lanes | [Open](runbooks/ling-3.0-flash-int4.md) | [Open](recipes/ling-3.0-flash-vllm.yaml) |
| Qwen 3.8 Flash-Next Q3 3-lane | llama.cpp qwen4exp | 3 × 220K | [Open](runbooks/qwen38-flash-next-q3-3lane.md) | [Open](recipes/qwen3.8-flash-next-q3-3lane.yaml) |
| Qwen 3.8 Flash-Next Q4 | llama.cpp qwen4exp | 262K / one lane | [Open](runbooks/qwen38-flash-next-image.md) | [Open](recipes/qwen3.8-flash-next-image.yaml) |
| DeepSeek-V4.1-Flash 1017 | our custom vLLM build + EXL3 MoE kernels (TP2) | 262K / 2×Spark TP2 | [Open](runbooks/deepseek-v41-1017-exl3-tp2.md) | [Open](recipes/deepseek-v41-1017-exl3-tp2.yaml) |
| DeepSeek-V4-Flash 0731 | ds4 CUDA engine (custom) | 196K–1M profiles | [Open](runbooks/deepseek-v4-flash-ds4.md) | [Open](recipes/deepseek-v4-flash-0731-ds4.yaml) |
| Qwen 3.8 27B NVFP4 | GB10 vLLM | 256K / native MTP | [Open](runbooks/qwen-38-27b.md) | [Open](recipes/qwen-38-27b.yaml) |
| Qwen 122B DFlash | custom vLLM | 262K class | [Open](runbooks/qwen-122b.md) | [Open](recipes/qwen-122b.yaml) |
| Qwen 35B NVFP4 | vLLM | 262K class | [Open](runbooks/qwen-35b.md) | [Open](recipes/qwen-35b.yaml) |
| Laguna S 2.1 | vLLM | long-context code | [Open](runbooks/laguna-s-2.1.md) | [Open](recipes/laguna-s-2.1.yaml) |
| Muse-Glimmer 30B | SGLang | 131K class | [Open](runbooks/muse-glimmer-30b.md) | [Open](recipes/muse-glimmer-30b.yaml) |
| Nemotron 3.5 Lightning 30B | vLLM | 100K / multi-agent | [Open](runbooks/nemotron-3.5-lightning-30b-a3b-nvfp4.md) | [Open](recipes/nemotron-3.5-lightning-30b-a3b-nvfp4.yaml) |

### Staged candidates

Candidates are intentionally separate from healthy production lanes. A recipe existing here does **not** authorize a switch.

| Candidate | Why it is interesting | Current boundary | Artifacts |
|---|---|---|---|
| Qwen 3.8 27B EXL3 3.5bpw | compact text-only EXL3 target with native-MTP potential | 131K / batch 1 baseline; MTP depth must be independently verified | [Runbook](runbooks/qwen3.8-27b-exl3-native-mtp-experimental.md) · [Recipe](recipes/qwen3.8-27b-exl3-native-mtp-experimental.yaml) |
| GLM-5.3 Flash EXL3 K2 | credible one-Spark 258K prefill evidence | one 64K MTP lane first; 258K is research-only | [Runbook](runbooks/glm-5.3-flash-exl3-k2.md) · [Recipe](recipes/glm-5.3-flash-exl3-k2.yaml) |
| GLM-5.3 Flash Q2 MTP text | lower-headroom-risk local llama.cpp variant | one 32K q8-KV text lane first; 128K/256K are gated single-request probes | [Runbook](runbooks/glm-5.3-flash-q2-mtp-text-experimental.md) · [Recipe](recipes/glm-5.3-flash-q2-mtp-text-experimental.yaml) |
| DeepSeek V4 Flash Vision-Exp Q2 | separate experimental image route | 4K / one session; do not mutate the production ds4 lane | [Runbook](runbooks/deepseek-v4-flash-vision-exp-ds4-experimental.md) · [Recipe](recipes/deepseek-v4-flash-vision-exp-ds4-experimental.yaml) |
| Qwen 3.8 27B NVFP4 3D Workbench | 3D-modelling lane: vision ON, 2 lanes, 450K total ctx, TRELLIS.2 headroom; the cad-khana parametric CAD loop verified from the agent's side | staged only — must not replace the live `qwen3.8-flash-next` lane until explicitly approved | [Runbook](runbooks/qwen3.8-27b-nvfp4-3d-workbench.md) · [Recipe](recipes/qwen3.8-27b-nvfp4-3d-workbench.yaml) |

---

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

## Legacy lanes (superseded)

> [!WARNING]
> **Superseded by the 1214 lanes (rows 1-2 above).** Both 1017 lanes were retired to legacy on **2026-12-17**, when DeepSeek-V4.1-Flash-1214 · UNCENSORED was promoted to recommendation #1 with its vanilla reference at #2. Links, dates, and benchmark records are kept below for provenance — re-measure against the 1214 lanes before ever promoting either back.

| # | Model (exact pack) | Canonical lane (as it stood) | Evidence (as measured while canonical) |
|---|---|---|---|
| L1 | **DeepSeek-V4.1-Flash-1017** · `LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` (EXL3 2.9 bpw) | TP2 across 2× DGX Spark. Weights = LibertAIDAI's public quant; the serving container is ours — [`ghcr.io/styles01/dsv41-1017-exl3-2x-dgx-sparks:v2`](https://github.com/styles01/deepseek-v41-1017-exl3-2x-dgx-sparks) (the tuned vLLM fork by community member @sudoingX + our 1017 loader overlay + our patches) and our repack method; speculative decoding (**k=6**, drafter shared across the TP2 pair, adaptive lookahead); 262K context; vision on. Recipe: [`recipes/deepseek-v41-1017-exl3-tp2.yaml`](recipes/deepseek-v41-1017-exl3-tp2.yaml) · Runbook: [`runbooks/deepseek-v41-1017-exl3-tp2.md`](runbooks/deepseek-v41-1017-exl3-tp2.md) · One-command setup + method: [styles01/deepseek-v41-1017-exl3-2x-dgx-sparks](https://github.com/styles01/deepseek-v41-1017-exl3-2x-dgx-sparks) | **Recommendation #1 from Oct 18; retired to legacy 2026-12-17 (superseded by the 1214 lanes).** Our in-house benchmark suite: code **93.8** / prose **52.4** / structured **126.8** tok/s (2-3× Mia-AiLab stock same-box). Full 28-cell Spark Arena llama-benchy run (Arena run 1792364281474): single-stream decode 47.5-54.1, prefill up to **1,620 tok/s**, ~50 tok/s held at **100K context**, concurrency-10 aggregate ~**17.5K tok/s**, zero errors. |
| L2 | **DeepSeek-V4.1-Flash-1017 · UNCENSORED (uncensoring twin)** · `dealignai/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw-UNCENSORED` (EXL3 2.9 bpw, 54 plain-bf16 modules) | Same @sudoingX engine on TP2, but loaded from dealignai's uncensored pack via the bf16-loader in our `v52rc` engine build — [`ghcr.io/styles01/dsv41-serve:v52rc`](https://github.com/users/styles01/packages/container/package/dsv41-serve) — a one-file (+87-line) loader delta that resolves the 54 mixed bf16/EXL3 modules (`attn.wo_b` ×27 + `ffn.shared_experts.w2` ×27, layers 10-36) to the stock unquantized path at load: **no weights edited, no repack**. Speculative decoding (k=6, drafter shared across the TP2 pair), 262K context, vision on, KV cache 1,060,858 tokens. Recipe: [`recipes/deepseek-v41-1017-ablit-tp2.yaml`](recipes/deepseek-v41-1017-ablit-tp2.yaml) · Runbook: [`runbooks/deepseek-v41-1017-ablit-tp2.md`](runbooks/deepseek-v41-1017-ablit-tp2.md) · Loader delta: [`docker/ablit-bf16-loader/`](docker/ablit-bf16-loader/README.md) | **Recommendation #2 from Oct 20; retired to legacy 2026-12-17 (superseded by the 1214 UNCENSORED build).** Our in-house benchmark suite: code **87.9** / prose **47.4** / structured **113.1** tok/s (**0.94/0.90/0.89×** the 1017 canonical lane, post-drafter); prefill **~1,508 tok/s @131K**, flat 8K→131K; **2.62 accepted tokens per speculative verification step** vs 2.46 on the 1017 canonical lane. Quality tax per the pack card: MMLU **−4.2pp** / STEM **−7.6pp** — pick a legacy lane only when its proven 1017 behavior matters more than the newer 1214 uncensored lane. |

The 1214 packs carry this loader work forward: the `docker/ablit-bf16-loader/` delta from legacy row L2 is the ancestor of the 1214 plain-BF16 route documented on the UNCENSORED HF card and in `runbooks/deepseek-v41-1214-uncensored-tp2.md`.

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

Special thanks to Drowzeys, 0xBakeer, Mia AI Lab, Daniel Han, Bleysg, antirez, the Qwen, DeepSeek, NVIDIA, SGLang, vLLM, and llama.cpp communities.
