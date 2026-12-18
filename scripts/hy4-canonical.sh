#!/usr/bin/env bash
# ============================================================================
# hy4-canonical.sh — Hy4-flash EXL3 3.0-bit — CANONICAL (TandemEngine v0.18.2)
#
# ONE SCRIPT, STANDALONE (mirrors dsv41.sh / qwen-canonical.sh 10-step pattern):
#   drain -> kill loaded -> verify clear -> sparkDash -> deciders ->
#   model (Tandem v0.18.2 + bakeer-3.0 pack) -> wait ready
#   -> heat caps -> keepalive -> live generation
#
# WHAT CHANGED FROM THE OLD SCRIPT (and why):
#   * engine: ghcr.io/styles01/hy4-exl3-dfly:v1  ->  TandemEngine h4d-0182
#     (v0.18.2 + our h4d adapter). The old image was a different engine on a
#     different pack and never reproduced the validated lane.
#   * pack: exl3-3.0bpw-fp8lin-local -> bakeer-3.0 (base Tencent, not ablit).
#   * --max-len 262144 added. The old line had NO --max-len, so Tandem
#     defaulted to 8192 and every real prompt 400'd "context is 8192".
#   * served name stays hy4-flash-exl3 (registry authority).
#
# MEASURED: 34.4-34.7 t/s sustained 300-token prose (v0.18.2), correct 42/391/Tokyo.
#
# USAGE:  bash hy4-canonical.sh   |   FORCE_CLEAR=1 bash hy4-canonical.sh
# ============================================================================
set -uo pipefail

HEAD=192.168.2.185
WORKER=10.200.0.2
PORT=8000
LANE=hy4-flash-exl3
DRAIN_WAIT_S=${DRAIN_WAIT_S:-1800}
PW_FILE=${PW_FILE:-$HOME/.switch-sudo-pw}
ENGINE_DIR=/home/jaita/tandem-engine
PACK=/home/jaita/MODELS/Hy4-flash/bakeer-3.0
PY=/home/jaita/tandem-venv/bin/python
LOG=/home/jaita/lane-logs/hy4.log
SERVING_NAMES="dsv41-serve sante-serve sante-fp4-tp1 tensorfold-serve qwen-serve glm-serve media-serve dsv41-exl3-nfs hy4-serve inkling2-small-tf"

bash /home/jaita/launchers/estate-publish-role.sh hy4-flash-exl3 "text lane (hy4-flash-exl3)" "free (independent)" \
  '{"spark1":"TandemEngine v0.18.2 TP1 on spark1:8000","spark2":"free/independent"}' || true

log()  { printf '\n=== [%s] %s\n' "$LANE" "$*"; }
note() { printf '    %s\n' "$*"; }
r()    { ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" "$2" 2>/dev/null; }

# ---------------------------------------------------------------- 1. drain gate
log "1/10 drain gate (max ${DRAIN_WAIT_S}s)"
if [ "${FORCE_CLEAR:-0}" = "1" ]; then
  note "SKIPPED (FORCE_CLEAR=1)"
else
  waited=0
  while :; do
    raw=$(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/metrics | grep -E '^vllm:num_requests_(running|waiting)' | grep -oE '[0-9]+\.?[0-9]*$' | paste -sd+ | bc")
    [ -z "$raw" ] && raw=0
    [ "${raw%.*}" = "0" ] && { note "no requests in flight"; break; }
    if [ "$waited" -ge "$DRAIN_WAIT_S" ]; then note "STILL BUSY ($raw) - refusing"; exit 1; fi
    [ $((waited % 60)) -eq 0 ] && note "waiting: $raw in flight (${waited}s)"
    sleep 15; waited=$((waited+15))
  done
fi

# ---------------------------------------------------------------- 2. kill loaded
log "2/10-3/10 teardown (shared: TP=2 stop.sh, containers, wait for :$PORT)"
bash "$HOME/launchers/kill-lanes.sh" || { note "FAIL: teardown"; exit 1; }

# ---------------------------------------------------------------- 4. sparkDash
log "4/10 sparkDash"
if ! r "$HEAD" "curl -sf -m 3 http://127.0.0.1:5555/ >/dev/null"; then
  note "starting sparkDash"
  r "$HEAD" "cd ~/sparkDash && docker compose up -d >/dev/null 2>&1"
fi
for try in $(seq 1 25); do sleep 2; r "$HEAD" "curl -sf -m 3 http://127.0.0.1:5555/ >/dev/null" && break; done
if r "$HEAD" "curl -sf -m 3 http://127.0.0.1:5555/ >/dev/null"; then
  note "up - $(r "$HEAD" "curl -s -m 5 http://127.0.0.1:5555/api/sparks/spark-001/llm-launchers | grep -o '\"id\"' | wc -l") launcher(s)"
else note "WARNING: not answering (not blocking the model)"; fi

# ---------------------------------------------------------------- 5. sidecars
log "5/10 decision sidecars"
r "$HEAD" 'for p in $(ps -eo pid,cmd | grep "[d]eciserv.server" | awk "{print \$1}"); do kill $p 2>/dev/null; done'
note "8710: $(r "$HEAD" "curl -s -m 4 http://127.0.0.1:8710/health 2>/dev/null | head -c 60 || echo down (expected)")"

# ---------------------------------------------------------------- 6. model
log "6/10 load TandemEngine v0.18.2 + bakeer-3.0"
if ! r "$HEAD" "test -f $PACK/model.safetensors.index.json"; then
  note "FAIL: pack missing at $PACK"; exit 1
fi
note "pack: $(r "$HEAD" "du -sh $PACK 2>/dev/null | cut -f1")"
note "engine: $(r "$HEAD" "cd $ENGINE_DIR && git log --oneline -1")"

cat > /tmp/hy4-launch.sh <<'LAUNCH'
#!/bin/bash
cd /home/jaita/tandem-engine
export QSE_HY4_BPW=3.0 MEM_CEILING_GIB=85 MEM_PEAK_GIB=88
export HY4_SELFCHECK_MODE=argmax
export QWEN38_HY4_DRAFT_FREEZE=0
export QWEN38_HY4_GRAPHS=1
export HY4_DFLY_MODEL=/home/jaita/MODELS/Hy4-flash/dfly2-b6-3.0
export PYTHONUNBUFFERED=1
setsid nohup /home/jaita/tandem-venv/bin/python -u server/app.py \
  --model /home/jaita/MODELS/Hy4-flash/bakeer-3.0 \
  --served-model hy4-flash-exl3 --max-len 262144 --host 0.0.0.0 --port 8000 \
  > /home/jaita/lane-logs/hy4.log 2>&1 < /dev/null &
LAUNCH

scp -q /tmp/hy4-launch.sh "$HEAD:/home/jaita/hy4-serve.sh.tmp" 2>/dev/null || true
r "$HEAD" "cat > /home/jaita/hy4-serve.sh <<'EOF2'
$(cat /tmp/hy4-launch.sh)
EOF2
chmod +x /home/jaita/hy4-serve.sh"
r "$HEAD" "mkdir -p /home/jaita/lane-logs"
r "$HEAD" "bash /home/jaita/hy4-serve.sh"
note "launched"

# ---------------------------------------------------------------- 7. wait ready
log "7/10 waiting for :$PORT/v1/models"
t0=$SECONDS
until r "$HEAD" "curl -sf -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null"; do
  if [ $((SECONDS-t0)) -ge 1500 ]; then note "FAIL: never answered"; r "$HEAD" "tail -5 $LOG"; exit 1; fi
  sleep 15
done
note "ready after $((SECONDS-t0))s — $(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -o '\"id\":\"[^\"]*\"' | cut -d'\"' -f4 | tr '\n' ' '")"
note "context: $(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -o '\"context_length\":[0-9]*' | head -1")"

# ---------------------------------------------------------------- 8. heat caps
log "8/10 heat caps (mandatory L9)"
if [ -f "$PW_FILE" ]; then
  for n in "$HEAD" "$WORKER"; do
    note "$n: $(ssh -o BatchMode=yes "$n" 'bash ~/heatcap.sh' < "$PW_FILE" 2>&1 | grep -E 'OK|FAIL|DONE' | tr '\n' ' ')"
  done
else
  note "WARNING: no $PW_FILE — run heatcap with sudo on both nodes"
fi

# ---------------------------------------------------------------- 9. keepalive
log "9/10 keepalive"
r "$HEAD" 'for p in $(ps -eo pid,cmd | grep "[k]eepalive-8000" | awk "{print \$1}"); do kill $p 2>/dev/null; done; sleep 1; setsid nohup ~/keepalive-8000.sh </dev/null >>~/keepalive8000.log 2>&1 &'
sleep 2
note "pingers: $(r "$HEAD" 'ps -eo pid,cmd | grep -c "[k]eepalive-8000"')"

# ---------------------------------------------------------------- 10. live gen
log "10/10 live generation"
out=$(r "$HEAD" "curl -s -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"hy4-flash-exl3\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 15 + 27? Answer with just the number.\"}],\"max_tokens\":200,\"temperature\":0}'")
ans=$(printf '%s' "$out" | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin); print((d["choices"][0]["message"].get("content") or "").strip())
except Exception: print("")' 2>/dev/null)
if [ -n "$ans" ]; then note "LIVE: $ans"; else note "FAIL: no text returned"; printf '%s\n' "$out" | head -c 300; exit 1; fi

log "DONE — $LANE serving on :$PORT"
