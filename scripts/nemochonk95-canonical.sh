#!/usr/bin/env bash
# ============================================================================
# nemochonk95-canonical.sh — NanoChonk 95B-A7B Uncensored (Mistral 5 Nano) — CANONICAL
#
# ONE SCRIPT, STANDALONE (mirrors dsv41.sh 10-step pattern):
#   drain -> kill loaded -> verify clear -> sparkDash -> model (SGlang MXFP4, TP1) ->
#   wait ready -> heat caps -> live generation
# NO decisiv/outguard sidecars, NO keepalive-8000 (single-node lane; revisit if it
# becomes a resident lane).
#
# SERVE-ORDER LAW: running this = authorized teardown of whatever sits on :8000.
# Owner gate: James's explicit word starts this script. STAGED 2026-12-17, NOT RUN.
#
# USAGE: bash nemochonk95-canonical.sh          (from ~/launchers)
#        FORCE_CLEAR=1 bash nemochonk95-canonical.sh   — skip the drain wait
# ============================================================================
set -uo pipefail

PORT=8000
LANE=nemochonk95
PACK=/home/jaita/models/nemochonk-95b-a7b-uncensored
IMAGE=lmsysorg/sglang:dev-Ling-3.0-flash-VL
CTX=262144
SERVED_MODEL='nemochonk95'          # + alias added at boot via --served-model-name
DRAIN_WAIT_S=${DRAIN_WAIT_S:-1800}
PW_FILE=${PW_FILE:-$HOME/.switch-sudo-pw}

bash /home/jaita/launchers/estate-publish-role.sh nemochonk95 "text lane (NanoChonk 95B)" "free (independent)" \
  '{"spark1":"sglang MXFP4 TP1 on spark1:8000","spark2":"free/independent"}' || true

log()  { printf '\n=== [%s] %s\n' "$LANE" "$*"; }
note() { printf '    %s\n' "$*"; }
r()    { ssh -o BatchMode=yes -o ConnectTimeout=10 10.200.0.1 "$1" 2>/dev/null; }

# 1. DRAIN GATE — no teardown while inference is live
log "1/8 drain gate (max ${DRAIN_WAIT_S}s)"
if [ "${FORCE_CLEAR:-0}" = "1" ]; then note "SKIPPED (FORCE_CLEAR=1)";
else
  waited=0
  while :; do
    raw=$(r "curl -s -m 5 http://127.0.0.1:$PORT/metrics | grep -E '^vllm:num_requests_(running|waiting)' | grep -oE '[0-9]+\.?[0-9]*$' | paste -sd+ | bc")
    [ -z "$raw" ] && raw=0
    [ "${raw%.*}" = "0" ] && { note "no requests in flight"; break; }
    if [ "$waited" -ge "$DRAIN_WAIT_S" ]; then
      note "STILL BUSY after ${DRAIN_WAIT_S}s ($raw) — refusing to kill live work."; exit 1
    fi
    [ $((waited % 60)) -eq 0 ] && note "waiting: $raw in flight (${waited}s)"
    sleep 15; waited=$((waited+15))
  done
fi

# 2-3. TEARDOWN (both nodes) + verify clear
log "2/8 teardown (kill-lanes.sh) + verify"
bash "$HOME/launchers/kill-lanes.sh" || { note "FAIL: teardown"; exit 1; }
r "bash -c 'until ! curl -sf -m 2 http://127.0.0.1:$PORT/health >/dev/null 2>&1; do sleep 2; done; echo CLEAR'"

# 4. sparkDash up (unchanged contract)
log "4/8 sparkDash"
r 'cd ~/sparkDash && HOME=$HOME BIND_HOST=0.0.0.0 docker compose up -d >/dev/null 2>&1'
sleep 4

# 5. OOM MATH GATE (pre-boot, measured, not assumed)
log "5/8 OOM math gate (torch probe, spark1)"
free_gb=$(r "python3 - <<'PY'
import torch
free, total = torch.cuda.mem_get_info(0)
print(round(free/1e9, 1))
PY")
echo "gpu free: ${free_gb:-probe-failed} GiB"
python3 - <<'PY' || { echo "FAIL: OOM math gate"; exit 1; }
free = float("${free_gb:-0}")
# weights 63.3 GB + KV/act reserve ~25 GB + guard floor 6 GiB => need ~95 GiB free
need = 95.0
assert free >= need, f"free {free} < need {need}"
print(f"OOM MATH OK: {free} GiB free >= {need} GiB need")
PY

# 6. MODEL — load (TP1, MXFP4, capped ctx)
log "6/8 loading NanoChonk 95B (sglang MXFP4, TP1)"
docker rm -f nemochonk95-serve 2>/dev/null
docker run -d --name nemochonk95-serve --gpus all \
  -v "$PACK":/model:ro -v /home/jaita:/home/jaita \
  -p "$PORT":8000 --ipc=host \
  -e SGLANG_ENABLE_JIT_DEEPGEMM=0 \
  "$IMAGE" python -m sglang.launch_server \
    --model-path /model --port 8000 --host 0.0.0.0 \
    --context-length "$CTX" --mem-fraction-static 0.85 \
    --attention-backend flashinfer_mxfp4 --trust-remote-code \
    --served-model-name nemochonk95 NanoChonk-95B-A7B-Unc \
  || { note "FAIL: launch"; exit 1; }

# 7. WAIT READY + verify truthful names
log "7/8 wait ready (max 25 min)"
t0=$SECONDS
for _ in $(seq 1 100); do
  r "curl -sf -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null" && break
  [ $((SECONDS-t0)) -ge 1500 ] && { note "FAIL: never answered"; exit 1; }
  sleep 15
done
note "ready after $((SECONDS-t0))s — $(r "curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -o '"'"'\"id\":\"[^\"]*\"'"'"' | head -2")"

# 8. HEAT CAPS + LIVE GEN
log "8/8 heat caps + live generation"
if [ -f "$PW_FILE" ]; then
  note "heatcap: $(ssh -o BatchMode=yes 10.200.0.1 'bash ~/heatcap.sh' < "$PW_FILE" 2>&1 | grep -E 'OK|FAIL|DONE' | tr '\n' ' ')"
fi
reply=$(r "curl -s -m 180 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"nemochonk95\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: SPARK-ONLINE\"}],\"max_tokens\":64,\"temperature\":0}' | grep -o '\"content\":\"[^\"]*\"' | head -1")
[ -n "$reply" ] && { note "$reply"; log "DONE — $LANE serving"; exit 0; }
note "FAIL: no completion text"; exit 1
