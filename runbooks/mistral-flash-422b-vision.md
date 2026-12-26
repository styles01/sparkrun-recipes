# Mistral 5 Flash 422B (NemoChonk-Flash-422B-A24B) — vision-enabled serving on 2× DGX Spark (TP2)

Recipe: [`recipes/mistral-flash-vision.yaml`](../recipes/mistral-flash-vision.yaml) · Pack: [`aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw`](https://huggingface.co/aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw) · Container: `ghcr.io/styles01/mistral-flash-serve:v1`

Canonical lane runbook. Status: **CANONICAL 2026-12-25 (crowned: core gb10-tp2-202612251311, the 256-row-ladder + planner-fix build)** — text+image serving,
drafted decode **38–40 tok/s sustained prose / 47 bursts**; prefill: **1,225–1,354 tok/s** on the canonical core (256-row ladder;
every measured point 1.5k–5k tokens ≥1,206; 1,290.9 tok/s at 1,990 tokens),
multi-turn prefix caching live, TTFT ~4 ms on cached turns.

Hardware: 2× NVIDIA DGX Spark (GB10), TP2 over RoCE, front-end on spark1 :8000.

## Quickstart (one click)

The published pack at `aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw` is the
corrected, vision-enabled pack — download, export, serve (steps below). The
graft/migration sections apply only if you hold the ORIGINAL text-only
Mia-AiLab base pack and want to repair that copy.

## Stack

| layer | what | where to get |
|---|---|---|
| engine | HyperFlare `flare` binary (Rust, CUDA 13, GB10) | your HyperFlare distribution — install to `~/.local/lib/flare-agent/flare` and expose the CLI on PATH. **Not redistributable by us; we never ship the binary.** |
| serving recipes | `hyperflare_recipes` + `recipes-merged` tree (chat render fixes, prefill capacity ladder, BF16 tower load) | `github.com/styles01/sparkrun-recipes` → mirrored at `/opt/mistral-flash/` in the container, or clone |
| flashinfer | patched b12x/qsa tree (direct/split launch contract + tiling) | repo `flashinfer-patched/` overlay |
| pack | `aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw-vision` on HF (patch pack) onto Mia-AiLab's 3.0bpw base | HF |
| container | `ghcr.io/styles01/mistral-flash-serve:v1` — carries the patched python stack + graft tools (engine binary NOT included, see stack table) | docker/Dockerfile.mistral-flash |

## One-time pack fixes (why: the official quant pack has two content defects)

1. **MTP/draft metadata is corrupt in local copies.** Verify your
   `model-mtp.safetensors` sha256 =
   `dce873752f689a5af6b3bc41c4d66daa0c5c4cd4c0703a3bdc71633a35223816`
   (6,521,895,112 B). A wrong copy traps every drafted request with
   `error_code=1 INVALID_DISTRIBUTION`. If it doesn't match, re-fetch the publisher-mirror capture (BeebroxAI
   revision `4aee3326`, byte-identical to the Mistral release MTP layer
   per per-tensor hashes).
2. **The 3.0bpw quant ships text-only.** Vision comes from a graft: the release
   at `5941d164b2d55751022d52304750b9878eafac29` carries the full Pixtral-family
   tower (276 BF16 tensors, 3.39 GB payload; the grafted
   `vision-tower.safetensors` artifact hashes 6aeed09a4343d7491fc9e… — verify
   after grafting) in `consolidated-00013-of-00013.safetensors`.
   Run `graft_vision.py --pack <pack>` (ranged downloads, idempotent, originals
   backed up), then rebuild the serving core.

## Build the serving core (export)

The serving core (baked CUDA graphs per capacity/depth) is built from the pack
with the engine once, then reused at serve time:

```
flare export <PACK> --gpus 0 --ranks 2 --rendezvous <host>:<port> \
  --max-concurrency 4 --prefill-chunk-size 2048 --image-concurrency 4 \
  --mtp-draft-tokens 3 --include-no-mtp --autotune-effort default --no-compile
```

Ladder capacities we ship: `256,512,1024,1280,1536,1664,1792,1920,2048,2304,2560,2816,3072`.
New core lands in `~/.cache/flare/packages/.../gb10-tp2-<ts>`; verify gates, then serve.

## Serve

```bash
# engine + recipes in place; pack at $PACK
flare run $PACK/gb10-tp2-202612251311 \
  --hosts <spark2-ip> --host 0.0.0.0 --port 8000 --tensor-parallel 2 \
  --kv-cache-limit 720896 --max-concurrency 4 \  # served max_model_len reports 720768
  --served-model-name "Mistral 5 Flash 422B" \
  --mtp-draft-tokens 3 --bypass-performance-check \
  --dangerously-approve-key <key> --dangerously-accept-publisher local-development
```

- rank 1 joins automatically on spark2 (`--hosts`); cores distribute over RoCE.
- `--mtp-draft-tokens 3` (drafted decode; verified acceptance 1.5 drafts/round).
- vision probe: POST an image_url content block; the lane advertises
  `input_modalities: ["text","image"]` and consumes ~250 tokens per 400 px image.
- GB10 compact vision caps an image at **1,024 patches (≈448×448 px)**.

## Hard-won gotchas (all verified by experiment)

1. **Tower bytes vs header offsets.** Safetensors `data_offsets` are relative to
   the data-block start (`8 + header_len`), not the file start. Our first graft
   was 331,440 B early — exactly the header length — and *every* per-tensor
   parity check passed while features were scrambled (both sides read the same
   shifted bytes). Always verify against the OFFICIAL sha256 of each tensor.
2. **Tower loads BF16.** In-memory NVFP4 tower quantization + NVFP4 activation
   kernels collapses features on GB10 ("solid black square" for every image).
   `quantize_nvfp4=False` for the vision path.
3. **Prefill capacity ladder.** Fixed 512/1024/2048-row graph rungs pad prompts
   hugely (1,548 tokens pays for 2,048). A 256-row ladder (chunk 3072;
   capacities 256…3072) lifts 1st-token throughput 1,050→1,340 tok/s.
4. **Planner anchors + sliver tails.** The checkpoint pricer compares against
   admission-time prices (stale → unnecessary mid-prompt splits), and prompts a
   few tokens above a ladder rung paid a full extra launch. Fixed server-side
   (`scheduler_checkpoint_extra_work_fraction = 0.0`) + cost-model tolerance in
   the engine build.
5. **qsa direct/split contract.** The attention launcher decided direct vs split
   from the row count while the component picked from the autotuned tactic — a
   128-row tail slice hit `rows == limit` and crashed prepare. Contract now
   explicit (`direct=…` end-to-end).
6. **Multi-turn cache continuity.** If the chat template appends a generation
   suffix (empty `[THINK][/THINK]`) at the *request* tail, earlier turns must
   include it too — otherwise turn 2 shares 28/30 tokens and the prefix cache
   silently never hits on conversations.
7. **GPU zombie memory after kill -9.** UMA telemetry goes N/A and CUDA memory
   stays held with no owning process. A power-cycle (or patience + torch-CUDA
   check) is the reliable clear; don't trust `nvidia-smi` telemetry post-boot.

## Measured (2026-12-25, this lane)

- drafted decode: 35.6–43.8 per-request, **38–40.6 sustained mean** (temp 0, 300-tok prose)
- prefill: 1,225–1,354 tok/s (1.6k–2.9k prompts, single-launch plans; every
  measured point 1.5k–5k ≥1,206)
- acceptance: 1.5 drafts/round (depth marginals 0.71/0.46/0.29)
- quality gates: France→Paris, counting, 15+27=42, vision cat portrait correct

## Honesty notes

- The engine binary is third-party; this repo ships the **python-side fixes**
  (recipes + flashinfer patches) and the graft tooling only.
- `44 tok/s prose` on this pack needs GEMM/MoE kernel work: nsys decomposition
  shows GEMM at 86.9% of the round with launch gaps capped at 2.6%; see
  our kernel campaign receipts for the economics.

## Credits

- **Mistral AI** — the NemoChonk-Flash-422B-A24B model and its official release,
  whose shards donate the vision tower and MTP layer used here.
- **raulwesche** — the EXL3 3.0bpw base quantization
  ([raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw](https://huggingface.co/raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw));
  ([raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw](https://huggingface.co/raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw));
  the publisher-mirror file set (MTP file) served as the distribution source.
- **rafaelcaricio** — [`NemoChonk-Flash-422B-A24B-EXL3-2x-DGX-Sparks`](https://github.com/rafaelcaricio/NemoChonk-Flash-422B-A24B-EXL3-2x-DGX-Sparks);
  the MTP-3 + FP8-KV reference for drafted serving on two Sparks.
- **cantkow** — [`nemochonk-flash-422b-exl3-2x-dgx-sparks`](https://github.com/cantkow/nemochonk-flash-422b-exl3-2x-dgx-sparks);
  the TensorFold reference (44–52 tok/s drafted) that set our decode target.
- **zrresearch** — [`nemochonk-flash-sparks`](https://github.com/zrresearch/nemochonk-flash-sparks);
  the concurrency-curve reference for TP2 TensorFold.
- **tonyd2wild** — [`Mistral5-NemoChonk-Flash-4x-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark);
  the TP4 reference proving the official MTP head (acceptance 2.9/3, +50%).
- **ericlewis** — [`spark-nemochonk`](https://github.com/ericlewis/spark-nemochonk);
  champion serving flags and dynamic speculative depth 3/4/3.
- **paulbrav** — [`DeepSeek-v4-Flash-DSpark-1M-NVFP4-KV-2x-DGX-Spark`](https://github.com/paulbrav/DeepSeek-v4-Flash-DSpark-1M-NVFP4-KV-2x-DGX-Spark);
  draft-sampling reference lineage.
- **NVIDIA** — the DGX Spark GB10 platform and the CUDA/flashinfer kernel
  ecosystem our serving patches build on (flashinfer is Apache-2.0).
