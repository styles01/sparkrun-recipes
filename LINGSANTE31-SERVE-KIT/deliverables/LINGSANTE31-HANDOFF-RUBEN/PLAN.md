# LINGSANTE-3.1-AIR-VL SERVE KIT — PLAN-OF-RECORD (2026-12-07)

Target: `inclusionAI/LingSante-3.1-air-VL` — official MXFP4 pack (69,578,795,992 B safetensors,
50 shards `model-000XX-of-00050`, + assets). Model: 124B / 5.5B active bailing_moe_v3_vl
(KDA+gated-MLA hybrid, 42 layers, 512+1 experts, 256K ctx, qwen3_moe_vit vision tower).

Mission: serve on spark1 :8000 with NON-GARBLED text + working vision. NOT for casual staging —
every boot needs owner go + drain window (qwen4-35b resident, co-resident law).

## EVIDENCE BASE (already verified, see AIRVL-SERVE-HUNT.md in workspace/plans)
- OUR aitamedia pack = DIVERGENT REQUANT (double-quantized experts bf16->fp8->mxfp4; g_proj
  over-excluded; vision linear_proj renamed). OWNER CONFIRMED "our quant was bad". Marked bad on
  HF (undeletable). DO NOT RESURRECT IT. Kit has both manifests: off_*.json (official) / our_*.json.
- Public correct serves: @sudoingX Dec-02 (official MXFP4, 1x Spark, vLLM, 29.1-34.2 tok/s, sane;
  128k froze his box -> keep ctx <= 32k first) https://x.com/sudoingX/status/2128157251684720779;
  vcruz305 REXL3 5.12bpw 47-48 tok/s via ExLlamaV3/TabbyAPI (fallback lane)
  https://hf.co/vcruz305/LingSante-3.1-Air-VL-REXL3-SAGE-5.12bpw.
- Engine truth: upstream vLLM >= v0.33/0.34 carries #65088 (SWiGLU clamp — the missing clamp on
  layers 35-41 was our garble mechanism) + #65848 (VL rework). Our pruned fork (base 9/7) had
  NEITHER + ran Marlin MXFP4 MoE (upstream-confirmed garbler, inclusionAI/Ling #26). Surviving fork
  tree (archaeology only): spark1 /home/jaita/lingv3-extract/w/ling (12-path patch surface).
- SGLang: staged image lmsysorg/sglang:dev-Ling-3.0-flash-VL @20753cb4 (flashinfer 0.6.18, arm64)
  = ONLY ling-vl-capable engine image left on spark1; flashinfer_mxfp4 = verified-correct MoE
  back-end class on GB10.

## PHASE 0 — FETCH + VERIFY OFFICIAL PACK (no GPU, can run before window if disk exists)
0.1 Disk (measured 2026-12-07): spark1 = 228 GB free (94% of 3.7T); spark2 = 262 GB free.
    Pack fits spark1-LOCAL with ~3x margin — no trash emptying needed for the fetch. NOTE (owner
    query resolved): spark1 trash holds NO media dupes (no media dirs exist on spark1 at all);
    spark1 trash = 128.4 GB old-sante FP8 staging (118 files, trashed 12-01) + registry backups.
    spark2 trash = 141.9 GB (byte-size-identical old-sante FP8 twin + 7.1 GB aurore file 12-06 +
    6.4 GB stray shards). Trash remains OWNER-EMPTY-ONLY per standing law; deep size-verify of the
    fp8 trash pair available on request. If spark1-local chosen: bind pack ro into pilot container.
0.2 Fetch (hf CLI or snapshot_download, unauthenticated):
    repo inclusionAI/LingSante-3.1-air-VL-MXFP4, pin rev via https://huggingface.co/api/models/
    inclusionAI/LingSante-3.1-air-VL-MXFP4 (sha = current HEAD at kit time; RECORD rev in kit).
0.3 VERIFY GATE (hard): file set == kit manifest off_api.json (68 files), every shard byte-size
    equal; sha256 spot-check 3 shards against HF LFS oids (API blobs=true). FAIL = STOP, no boot.
0.4 Also fetch: config.json is in kit (off_config.json); compare remotely-served config.json to it.

## PHASE 0.5 — RECIPE PIN (no GPU)
0.5.1 Pull @sudoingX thread 2128157251684720779 flag dump if present (x_search) — his exact serve
      line for official-pack-1x-Spark-vLLM is the single most valuable unknown left.
0.5.2 Pin official cookbook: https://docs.sglang.io/cookbook/autoregressive/InclusionAI/Ling-3.0-flash-VL
      (VERIFIED DGX Spark cells). Flags in researcher sketch (tp1, --moe-runner-backend flashinfer_mxfp4,
      --mem-fraction-static 0.68 climbing, --chunked-prefill-size 2048, --page-size 64, triton
      attention + triton_attn, ling3 parsers, SGLANG_ENABLE_JIT_DEEPGEMM=0) — TRUST COOKBOOK OVER SKETCH.

## PHASE 1 — DRAIN WINDOW (owner go required at each step)
1.0 Teardown qwen4-35b (owner's "switch/teardown" say only) → verify :8000 free → L9 heatcap BOTH
    nodes (HEATCAP-DONE) → recheck spark2 ssh route (was unreachable at audit end).
1.1 PILOT A (SGLang, ~13 min ready): docker run staged image, pack bind ro, port 8000, ctx 32768
    FIRST (raise to 262144 + yarn rope_scaling override + SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
    only after 32k clean), mem-fraction 0.68 → boot → probes.
1.2 PROBE SUITE (all must pass, else STOP — no flag roulette, no rebuilds mid-window):
    (a) 15+27=42, 17x23=391  (b) 300-tok prose, no soup/degenerate repetition  (c) vision 2-color
    probe graded vs pixels  (d) reasoning-parser smoke (ling3/auto)  (e) temp 1.0 / top_p 0.95 /
    top_k 20 per card  (f) MTP/spec-decode OFF ALWAYS on this arch (verified kernel-crash + 0%
    acceptance, 2 independent reports).
1.3 PILOT B (vLLM 0.34, optional same window if A is garbled): official vllm/vllm:v0.34.0 arm64
    image (or pip wheel in nvcr base), upstream flags, spec OFF, ctx 32k. This is NOT the dead fork.
1.4 INFRA FIXES (window-only): static /etc/exports on spark2 for lingsante31-airvl-fp4 and the new
    official pack dir (fsid pin), exportfs -ra, re-verify showmount + spark1 remount; write
    launcher airvl-canonical.sh + register in build-registry; commit the 12-path fork patch surface
    at /home/jaita/lingv3-extract/w/ling to a saved diff for archaeology; clear stale
    ~/.cache/airvl-serve hf modules cache via sudo→~/trash after ANY processor change.

## PHASE 2 — CROWN OR RESTORE (owner verdict)
- On success + James's crown: teardown pilot → relight incumbent (qwen4-35b registry line) → write
  LANE-REGISTRY entry (new name: what it IS — lingsante31-airvl; supersede the 3.0 `sante` lane
  entry with pointer; old sante = text-only Ling-3.0-flash-Sante, stays benched-as-was) → keepalive
  + deciserv sidecar :8710 + EXTERNAL-RECIPE LAW checks (spark1:8000, real ctx, heatcap, sidecar).
- On failure: restore qwen4-35b canon, log blockers + probe numbers to workspace/plans/
  AIRVL-SERVE-HUNT.md, fall back to vcruz305 REXL3/ExLlamaV3 lane proposal for a later window.

## ABORT CONDITIONS
- Userland starve signature (ping/TCP alive, sshd banner dead) = DO NOT WAIT; only James's power
  button (no BMC). After any mid-CUDA-load kill: NO back-to-back CUDA loads (ghost residue law) —
  reboot required first.
- Pack verify FAIL = no boot at all. Probe FAIL = stop, do not iterate flags blind.
