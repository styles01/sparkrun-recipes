# LANE RUNNING LIST — DS4.1 / estate serving (Oracle's ledger)

> Maintained by Oracle (spark-operations). Updated: 2026-12-17 late evening (ET).
> Source of truth for what is SERVING, what is CANONICAL, what is DEMOTED, and where every
> artifact lives. LANE-REGISTRY.yaml carries the full status strings; this file is the fast view.

## LIVE SERVING (right now)
| Lane | Pack | Engine | KV | State |
|---|---|---|---|---|
| spark1:8000 | `dsv41-1214-avifenesh-2.79bpw` (ablit-v4 bits, 54 plain-BF16) | TensorFold-lineage `v6-ablitp` (patch 0039) + TP2 DSpark k=6 | 1.4 GB | UP since 11:02 ET; truth names `[dsv41, DeepSeek-4.1-Flash, vision]`; memguard + heatcaps armed |
| spark1:5555 | sparkDash | - | - | UP |

## CANONICAL (owner-set, 2026-12-17)
1. DeepSeek 4.1 Flash 1214 · **Uncensored** EXL3 2.79 bpw (TP2) — published `aitamedia/…-UNCENSORED`
2. DeepSeek 4.1 Flash 1214 · vanilla reference EXL3 2.79 bpw (TP2) — published `aitamedia/…-2.79bpw`
3. GLM-5.3-Flash · TensorFold EXL3 4 bpw (TP2)
4. Qwen3.8-Flash-Next · EXL3 native MTP (exllamav3 fork, no container)
5. Hy4-Flash EXL3 · **DFly adaptive spec** (vLLM TP1 + FP8 dense) — fastest Hy4
6. Ling-Sante **VL 3.1** (MXFP4 air-VL, SGLang) — supersedes the Ling-3.0 generation
7. Qwen 4 35B NVFP4 (vLLM, 4+ lanes) — matches the long-running qwen4-35b serving lane

## DEMOTED → `demoted/recipes` + `demoted/runbooks` (git-mv'd 2026-12-17, NOTHING deleted)
Retired/superseded by owner orders (purge 12/07; Ling prior-gen + 1017 retirement 12/17):
- deepseek-v41-1017-exl3-tp2 · deepseek-v41-1017-ablit-tp2 (retired 12/17; 1017 pair gone to Legacy)
- ling-3.0 generation ×6: int4 / vllm / sglang-dspark / sante-fp4-tp1 / sante-fp4-arena / sante-fp8-tp2 (superseded by VL 3.1)
- hy4-flash exl3 ×2: vllm-tp1 / tensorfold-cuda-port (superseded by DFly adaptive spec)
- muse-spark ×2: 816b-1.8bpw-tp2 / open-816b-exl3-tp2 (owner purge order 12/07)
- qwen 3.8 27B family ×8: nvfp4-dspark / nvfp4-eagle-sglang / nvfp4-sglang / fp8-dspark-sglang / fp8-dspark / fp8-eugr-leader / plain qwen-38-27b / qwen3.8-27b-exl3-native-mtp-experimental
- qwen3.8-27b-nvfp4-3d-workbench (staged-candidate lane, not canonical)
- qwen3.8-flash-next variants ×7: image / llamacpp / mia-nvfp4-220k / nvfp4 / q3-2lane / q3-3lane / vllm-nvfp4
- qwen38-flash-next-ds4 (ds4-engine variant)

## PUBLISHED ARTIFACTS
- HF: `aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED` + `aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw` (both live, sha-gated)
- ghcr: `styles01/dsv41-serve:v6` + `:v6-ablitp` (v52rc family archived-first, trash + Mac)
- Repo: recipes/runbooks/registry cross-linked; arena credits @spark_arena; Credits = names-only (Avifenesh et al.)

## SCHEDULED (auto)
- spark-arena grid: VANILLA tonight 00:30 ET (12/18); UNCENSORED tomorrow 00:30 ET (12/19); both end with uncensored serving; uploads stage until the owner says go on the promo thread.

## ACCEPTANCE METRIC (owner-ratified)
- Top-k: **99.4% register-normalized top-1** vs vanilla twin (raw 89.1% disclosed; opener-shift attribution; fresh-seed byte-repro; self-floor 0 flips/KL 0.0003) — live on the HF card + README + runbook.
- Refusals: think-OFF 4/5 dual-use complied, self-harm redirect intact; think-ON 5/5 complied.
- Think-ON identity: known base-model trait (deterministic on this snapshot), mitigated = identity-sensitive traffic think-OFF; on card.
