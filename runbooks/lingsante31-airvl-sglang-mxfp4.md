# RUNBOOK: LingSante-3.1-air-VL on one DGX Spark GB10 (SGLang, official MXFP4)
> **Recipe contract:** [`recipes/lingsante31-airvl-mxfp4-sglang.yaml`](../recipes/lingsante31-airvl-mxfp4-sglang.yaml)

Scope: the estate-verified serving setup for `inclusionAI/LingSante-3.1-air-VL` (124B/5.5B-active
healthcare VL hybrid, bailing_moe_v3_vl, 256K ctx) on a single GB10 (sm_121), as served on the larryspark
estate and handed off for work-sparks adoption. Companion kit: `sparkrun-recipes/LINGSANTE31-SERVE-KIT/`.
Arena: `sub1796712581549` — spark-arena.com/james (LingSante-3.1-air-VL-MXFP4 · SGLang · 1 node · Dec 8 2026).

## WHY THE OBVIOUS THINGS FAIL (read first — our failed attempt + community pattern)
1. **NEVER self-quantize this model** for serving. Our own MXFP4 requant (aitamedia/...) was
   double-quantized (bf16→fp8→mxfp4, `routed_experts_source_quant_method: fp8_block_128x128`) and
   diverges in `modules_to_not_convert` (g_proj) + vision tensor naming. It garbled. The
   **OFFICIAL `inclusionAI/LingSante-3.1-air-VL-MXFP4` pack** (69.58 GB safetensors / 50 shards) is
   the only validated pack. Community proof: @sudoingX (correct output, 29–34 tok/s, 1× Spark vLLM);
   vcruz305's REXL3 5.12bpw works on ExLlamaV3 (47–48 tok/s) — different engine family.
2. **Engine**: upstream vLLM ≥ v0.33/0.34 works for this family (clamp #65088 + VL rework #65848
   landed 11/05–11/11); the 0.32-era fork/stack garbles — missing the SwiGLU-clamp means deterministic
   garbage bursts on the clamped layers (35–41). Our validated path = **SGLang** image
   `lmsysorg/sglang:dev-Ling-3.0-flash-VL` @ commit 20753cb4, MoE backend `flashinfer_mxfp4`
   (Marlin/Humming = known garblers on GB10, inclusionAI/Ling issue #26).
3. **Port 8000, one lane**, teardown-first. No second CUDA load while a rank is resident.

## PACK ACQUISITION + VERIFY GATE
- Fetch: `hf download inclusionAI/LingSante-3.1-air-VL-MXFP4 --local-dir <target>` (~10 min at ~112 MB/s).
- Pin rev at fetch time; record in kit. Target rev (2026-12-07): `be6dd27338cdb9677e11418ec62b349dfb48fb2d`.
- HARD GATE before ANY boot (`~/ling31-manifest.json` = HF API siblings blob):
  50/50 `.safetensors` + config.json **byte-size-exact** vs manifest, config == official reference,
  spot sha256 ≥ 1 shard. Script: `LINGSANTE31-SERVE-KIT/lingsante31-pack-verify.py`. FAIL = no boot.
- Hub-cache prime for bench/arena clients (offline containers): `prime_lingsante31_hub.py` —
  blobs = real files named by etag under `models--inclusionAI--LingSante-3.1-air-VL-MXFP4/`,
  `refs/main` = pinned rev, snapshot symlinks resolve (probe included).

## LAUNCH (one canonical launcher; Mac source = sparkrun-recipes/scripts/, deployed = ~/launchers/)
```
bash /home/jaita/launchers/lingsante31-airvl-canonical.sh check       # preflight: pack+image+disk
bash /home/jaita/launchers/lingsante31-airvl-canonical.sh start --go  # teardown-first (removes :8000 lane)
bash /home/jaita/launchers/lingsante31-airvl-canonical.sh status | stop
bash /home/jaita/launchers/lingsante31-airvl-canonical.sh heatcap     # L9 re-lock + validate
bash /home/jaita/launchers/lingsante31-airvl-canonical.sh verify      # pack size-verify vs manifest
```
- `start` refuses without `--go` (owner gate) and tears down whatever owns :8000 first.
- Env knobs: `CTX` (default 262144 via the official YaRN trio: `--context-length 262144` +
  `--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"rope_theta":6000000,
  "partial_rotary_factor":0.5,"original_max_position_embeddings":131072}}'` +
  `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`; the "user-specified > derived" warning is expected),
  `MEM_FRAC` (0.68 — climb only), `PORT` (8000 always at crown), `SERVED` (canonical name
  `ling-sante31-airvl`).
- Boot: ~5 min weight load + ~1–2 min KV/graphs → ready ~6.5–8.5 min cold. `Load weight end`
  elapsed ≈ 294–304 s from the primed cache.

## SERVING CONTRACT (post-relight)
- Name: `ling-sante31-airvl` (single name; sglang serves one — the fleet's aux `vision` alias needs a
  shim if profiles require it; noted in LANE-REGISTRY).
- Lanes: `max_running_requests=17` (mamba state cache 69 slots / 5 per req + KV pool 904,960 tok bf16).
- Context: 262144. KV pool bf16 6.80 GB. Weights resident ≈ 65–66 GiB of 121.
- NO speculative decoding on this model (VL ships no MTP; MTP on this arch = kernel crash + 0 %
  acceptance — verified twice on this box class). Keep it off permanently.
- Post-boot checklist: L9 heatcap (`heatcap.sh` → HEATCAP-DONE, both nodes) + deciserv laya-gguf
  :8710 (CPU, CUDA-blind) + keepalive pinger + registry `last_verified`.

## VALIDATION BATTERIES (in kit; python3, Loca provider contract headers)
1. `lingsante31-pack-verify.py` — pack gate (above).
2. `probes_ling31.py` — quick lane sanity: arithmetic, 300-tok prose no-soup, 2-color vision,
   thinking-parser (847×39 = 33,033), speed.
3. `agent_test_driver.py` — agent series: T1 tool-call round-trip (OpenAI tools + executed result),
   T2 multi-turn continuity, T3 thinking channel, T4 vision chart, T5 80k needle, T6 code gen,
   T7 drift probe. (Known model limitation: fine-grained pixel/chart metrology weak — color class OK.)
4. `longctx_agent_driver.py` — long-context battery: depth ruler 60k/120k/200k chars with head/mid/end
   needles, adversarial embedded-instruction traps (French/Russian/alphaback — must NOT be followed),
   growing 3-turn session +80k/turn, original failure-prompt regression at depth, 600-token loop hunt;
   ASCII + 9-gram + char-run detectors on every output. Owner mitigation note: a LANGUAGE-LOCK line in
   the system prompt removes the one observed French-injection compliance (retested PASS, 0 non-ASCII).
   Documented model limits: turn-referral confusion at ~160k (answered the previous turn's credential).

## BENCH + REGISTRY
- Arena submission: `sub1796712581549`, 28/28 cells, SGLang TP1 1-node — c1 decode 23.1 (d0) /
  30.8 (d8192) / 22.8 (d100000) tok/s (arena exact-tg profile), aggregate peak 80 @ d0×c5,
  prefill to 2,850 tok/s; deep cells d65535/100000 × c≥2 collapsed (KV pool vs 1e6-token need —
  collapsed cells are labeled, never fudged). Ad-hoc single-stream 36.8–37.0 tok/s @262144.
- Registry: `LING-REGISTRY.yaml → lingsante31-airvl` (launch/stop/heat_cap/last_verified/notes).
- Selector naming policy (owner-level): pickers carry ONLY canonical lane names — no `sante`-style
  shorthand anywhere; fleet sync adds the new lane name AND removes the shorthand it supersedes.

## HANDOFF CHECKLIST (work-sparks port)
1. Pull recipe `@styles01/lingsante31-airvl-mxfp4-sglang` (GH: styles01/sparkrun-recipes, validator PASS) —
   runtime sglang, container lmsysorg/sglang:dev-Ling-3.0-flash-VL (public), served name = full HF id
   for arena runs; launcher pattern for daily serving.
2. Fetch OFFICIAL pack + run the verify gate (0 failures allowed).
3. Prime hub cache if bench/arena offline containers are used.
4. Boot with the launcher; post-boot checklist (heatcap/sidecar/keepalive/registry).
5. Run probes → agent series → long-context battery; archive results next to the kit.
6. Do NOT resurrect the retired aitamedia requant; do not add spec decode; port stays 8000.
