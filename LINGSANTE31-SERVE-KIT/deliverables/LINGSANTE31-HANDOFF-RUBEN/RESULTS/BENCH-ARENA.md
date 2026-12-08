# RESULTS/BENCH-ARENA.md — LingSante-3.1-air-VL arena card (estate run, 2026-12-08)

Submission: **sub1796712581549** — renders at spark-arena.com/james
(entry: "LingSante-3.1-air-VL-MXFP4 · SGLang · 1 node · Dec 8, 2026"; the sub id is attached in the client log).

- Runtime: SGLang, image `lmsysorg/sglang:dev-Ling-3.0-flash-VL` @20753cb4, TP1, 1 node.
- Model: `inclusionAI/LingSante-3.1-air-VL-MXFP4` @ rev be6dd273 (official pack, byte-verified).
- Grid: 28 cells × 3 reps (depth 0..100000 × concurrency 1/2/5/10, pp 2048 / tg 400 exact_tg).
- c1 decode: 23.1 (d0) / 30.8 (d8192) / 22.8 (d100000) tok/s.
- Aggregate peaks: 80 tok/s @ d0×c5, 74 @ d0×c10; prefill to 2,850 tok/s (d0×c1).
- Deep cells d65535/d100000 × c≥2: collapsed (KV pool 904,960 tokens vs ~1.0e6 needed) — labeled collapsed.
- Context (recipe): max_model_len 262144 via the official YaRN trio; `flashinfer_mxfp4` MoE;
  attention triton + mm triton_attn; ling3 parsers; no spec decode.

Cross-checks (same day, independent):
- Ad-hoc single-stream: 35.4 tok/s @32k boot, 36.8–37.0 tok/s @262144, 37.1 tok/s in-battery (fixed workload).
- Community point of reference: @sudoingX official-MXFP4 1× Spark vLLM = 29.1–34.2 tok/s, correct output.

Provenance chain: model synced from the HF cache primed OFF the local verified pack
(`prime_lingsante31_hub.py`, 68/68 files resolvable, rev be6dd273) — pack gate
(`lingsante31-pack-verify.py`) printed ALL-EQUAL before any boot.
