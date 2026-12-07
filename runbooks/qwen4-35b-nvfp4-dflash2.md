# Qwen4-35B-A3B — NVFP4 + DFlash2 on one DGX Spark (GB10)

**Status:** SERVING on spark1, :8000, 262144 ctx, TP=1.
**Verified:** 2026-12-06 — code 95.6 tok/s, prose 69.7 tok/s, median of 3 at c=1.
**Canonical launcher:** `~/launchers/qwen4-canonical.sh`
**Served name:** `Qwen4-35B-A3B`

---

## Measured numbers

All c=1, TP=1, 262144 context, spark1 (GB10, 121 GiB unified), median of 3 runs,
same two prompts (documentation continuation / Python module completion),
greedy, 300 max tokens.

| Config | Prose tok/s | Code tok/s |
|---|---|---|
| FP8 + DFlash2 k=7 (night start) | ~33 | — |
| FP8 + DFlash2 k=8 | 31.8 | — |
| FP8 + MTP k=3 | 35.5 | — |
| FP8 + MTP k=1 | 40.4 | — |
| Preston v1.6 (NVFP4, marlin, k=3) | 52.4 | 71.5 |
| **+ explicit `--kv-cache-dtype fp8 --block-size 2304`** | 66.2 | **94.7** |
| **+ `VLLM_MARLIN_USE_ATOMIC_ADD=1`** | 69.7 | **95.6** (peak run 102.3) |

Net: **33 -> 95.6 code, 2.9x**, in one night of A/B work.

## The flags that matter

```
--model /models/qwen4-nvfp4            RadixArk/Qwen4-35B-A3B-NVFP4
--served-model-name Qwen4-35B-A3B
--kv-cache-dtype fp8
--block-size 2304                      QSA ring capacity 12 must divide it
--max-num-batched-tokens 8192
--gpu-memory-utilization 0.75
--max-model-len 262144
--moe-backend marlin
--engram-config '{"disk_offload":true}'
--disable-flashinfer-autotune
--enable-prefix-caching
--quantization-config  linear_attn + shared_expert -> nvfp4_weight_only
                       self_attn                  -> fp8_per_channel
--speculative-config   method dflash, k=3, probabilistic, rejection block
+ VLLM_MARLIN_USE_ATOMIC_ADD=1
```

Weights: `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7`
(46.9 GB, 11 shards). Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` (~0.75 GB).
Image: `vllm/vllm-openai:qwen4` (digest `63a160da...`).

## Dead ends — do not re-try without new evidence

| Attempt | Result |
|---|---|
| `--linear-backend b12x` | `ValueError: B12xTensorFP8ScaledMMLinearKernel requires static per-tensor activation scales` — our `fp8_per_channel` self-attn is dynamic. Incompatible. |
| `draft_lm_head_quantization: fp8` | pydantic rejects for method `dflash` ("not supported with speculative method 'dflash'"). `DFlashSpeculatorConfig.supported_options` is empty while `EagleSpeculatorConfig` declares it. An import-time shim does **not** work — validation fires before any hook. Needs a real source patch of the validator. |
| `--block-size 2240` | QSA ring capacity 12 must divide the attention block size. 2304 works. |
| MTP instead of DFlash2 | MTP k=1 beat DFlash2 on FP8 (40.4 vs 33.2) but **loses** on NVFP4 (58.8 vs 61.3). Do not generalise the FP8 result. |
| `gpu-memory-utilization 0.68` | Cannot fit a 262144 sequence: "5.73 GiB KV needed, 3.31 available". |
| `--mem-peak-gib 108` (on the Tandem lane) | OOM'd the box. Not a qwen4 finding but recorded so it is not repeated. |

## Reporting hygiene

Community numbers to discount:
- Mia claims 79.4 single-stream; SparkModelBench scores her config ~61 equivalent.
- Blackwellboy claims 176; the downloadable repo does 135.
- Filipe claims 195 peak; his own receipts say 99.6 mean / 139 peak.
- **150+ at c=1 on stock weights has no receipts anywhere.** Do not chase it.

## Next levers (unproven here)

1. **Drafter lm_head FP8** — the one real path past 100. Needs a source patch of
   the DFlash/EAGLE validator, not a config flag. Reported +15.4% on GB10.
2. **DFlash2 tap: next-attention mixed input** rather than streams-mean.
   Reported +35% where it is not already in.
3. Re-sweep k at NVFP4 (we only tested k=3 on this stack).

## How to verify a change

Frozen prompt pair, greedy, 3 runs, take the median, log every run. A number
with no method is a rumour. Re-run the same two prompts or the comparison is
meaningless — earlier in this work a prompt change alone moved the reading by
20 tok/s.


## 2026-12-07 — DRafter k must be 8 (the `]==]` garble fix)

**MEASURED, root cause found and fixed.** Agent turns (24.5K system prompt +
tools) emitted a garbage prefix `The]==]==]==]]==]...` before the reply.
Token forensics: `]==>` is vocab id 15360, `]` is id 60 — real tokenizer ids,
so this was a logit/state problem, not a vocab mismatch.

**Cause:** the DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) declares
`block_size: 8`. We ran `num_speculative_tokens: 3`, which is outside both
legal layouts (vLLM triage: k=7 = fill-in layout, k=8 = anchor-first).
The drafter emitted tokens from an untrained regime.

**Fix:** `num_speculative_tokens: 8` in `--speculative-config`. One line.

**Verification:** k=3 garbled on every trial; k=4 garbled; k=8 clean on 10/10
boots and 25/25 sequential agent-shaped turns (tools + full system prompt +
streaming). Spec disabled is also clean — which confirms spec is the source.

**Why it looked system-prompt-specific:** the system prompt makes the turn
long enough for drafting to diverge. Short prompts never got deep enough.

**Related upstream:** vllm #72100 (closed/withdrawn, filed on our exact image
digest), #53912 (prefix-caching + MTP on hybrid GDN → degenerate output).

### Streaming reasoning channel
- Field is `delta.reasoning` — NOT `reasoning_content` (deprecated input alias).
- Verified: reasoning deltas 163-417, content deltas 0 on tool turns; on plain
  questions reasoning splits correctly and content carries the answer.

### Token budget
- `max_tokens` is billed on top of reasoning. At 600-2000 a long task can spend
  the entire budget thinking and return zero content.
- Working range: 4096+ for agent turns. 32768 matches the qwen-fn lane.
- `thinking_token_budget` is INERT on this deployment (the reasoning parser
  does not populate reasoning_config, so no masker is created).
