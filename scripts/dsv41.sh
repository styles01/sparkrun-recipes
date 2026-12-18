#!/usr/bin/env bash
# ============================================================================
# dsv41.sh — DeepSeek-V4.1-Flash 1214 UNCENSORED (EXL3 2.79bpw, v6 engine) — CANONICAL DAILY DRIVER
#
# ONE SCRIPT, STANDALONE. Running this does EVERYTHING a swap requires:
#   1. drain gate      — wait for in-flight requests to finish (never kill live work)
#   2. kill loaded     — remove EVERY serving container on BOTH nodes
#   3. verify clear    — :8000 closed, RAM actually returned
#   4. sparkDash up    — compose (correct mounts), confirm it answers + launchers
#   5. deciders        — :8710 harvest + :8712 outguard on CPU, verified
#   6. model           — load this lane's weights
#   7. wait ready      — /v1/models answers
#   8. heat caps       — GPU 2200MHz + CPU 2808000 both nodes
#   9. keepalive       — re-arm the :8000 pinger
#  10. live generation — must return text, not just a 200
#
# USAGE:  bash dsv41.sh          (or press Start in sparkDash)
#         FORCE_CLEAR=1 bash dsv41.sh   — skip the drain wait
# ============================================================================
set -uo pipefail

HEAD=10.200.0.1
WORKER=10.200.0.2
PORT=8000
LANE=dsv41
DRAIN_WAIT_S=${DRAIN_WAIT_S:-1800}
PW_FILE=${PW_FILE:-$HOME/.switch-sudo-pw}
SERVING_NAMES="dsv41-serve sante-serve sante-fp4-tp1 tensorfold-serve qwen-serve glm-serve media-serve dsv41-exl3-nfs"

bash /home/jaita/launchers/estate-publish-role.sh dsv41 "TP2 head (dsv41)" "TP2 worker" \
  '{"spark1":"dsv41-serve:v6-ablitp TP2 rank-0 on spark1:8000","spark2":"dsv41 TP2 rank-1 (worker)"}' || true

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
    raw=$(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/metrics | grep -E '^vllm:num_requests_(running|waiting)' | grep -oE '[0-9]+\\.?[0-9]*$' | paste -sd+ | bc")
    [ -z "$raw" ] && raw=0
    [ "${raw%.*}" = "0" ] && { note "no requests in flight"; break; }
    if [ "$waited" -ge "$DRAIN_WAIT_S" ]; then
      note "STILL BUSY after ${DRAIN_WAIT_S}s ($raw in flight) — refusing to kill live work."
      note "re-run when idle, or FORCE_CLEAR=1"
      exit 1
    fi
    [ $((waited % 60)) -eq 0 ] && note "waiting: $raw in flight (${waited}s)"
    sleep 15; waited=$((waited+15))
  done
fi

# ---------------------------------------------------------------- 2. kill loaded
log "2/10-3/10 teardown (shared: TP=2 stop.sh, containers, wait for :$PORT)"
bash "$HOME/launchers/kill-lanes.sh" || { note "FAIL: teardown"; exit 1; }

# ---------------------------------------------------------------- 4. sparkDash
log "4/10 sparkDash"
r "$HEAD" 'cd ~/sparkDash && HOME=$HOME BIND_HOST=0.0.0.0 docker compose up -d >/dev/null 2>&1'
for try in $(seq 1 25); do sleep 2; r "$HEAD" "curl -sf -m 3 http://127.0.0.1:5555/ >/dev/null" && break; done
if r "$HEAD" "curl -sf -m 3 http://127.0.0.1:5555/ >/dev/null"; then
  note "up — $(r "$HEAD" "curl -s -m 5 http://127.0.0.1:5555/api/sparks/spark-001/llm-launchers | grep -o '\"id\"' | wc -l") launcher(s)"
else
  note "WARNING: not answering (not blocking the model)"
fi

# ---------------------------------------------------------------- 5. deciders
log "5/10 decision sidecars"
bash "$HOME/outguard-start.sh" 2>&1 | sed 's/^/    /'
if ! r "$HEAD" "curl -sf -m 3 http://127.0.0.1:8710/health >/dev/null"; then
  note ":8710 down — starting harvest gate"
  r "$HEAD" 'mkdir -p ~/deciserv-data; cd ~/deci-serv && CUDA_VISIBLE_DEVICES="" setsid nohup python3 -m deciserv.server --provider laya-gguf --checkpoint ~/.qwen38-spark-engine/deciders/laya-gguf/laya-typed-q8_0.gguf --device cpu --port 8710 </dev/null >>~/deciserv-data/deciserv.log 2>&1 &'
  for try in $(seq 1 25); do sleep 2; r "$HEAD" "curl -sf -m 3 http://127.0.0.1:8710/health >/dev/null" && break; done
fi
for p in 8710 8712; do
  h=$(r "$HEAD" "curl -s -m 6 http://127.0.0.1:$p/health | head -c 100")
  note ":$p ${h:-FAILED}"
done

# ---------------------------------------------------------------- 6. model
log "6/10 loading DeepSeek-V4.1 weights"
cd "$HOME/dsv41_recipe" || { note "FAIL: repo missing"; exit 1; }
export HEAD WORKER PORT TEXT_ONLY=0
export MODEL_DIR=/home/jaita/models/dsv41-1214-avifenesh-2.79bpw
export SPEC='{"method":"dspark","num_speculative_tokens":6,"draft_parallel_config":{"tensor_parallel_size":2}}'
export UTIL=0.85 MAX_SEQS=3 KV_BYTES=1400000000
export IMAGE=dsv41-serve:v6-ablitp
export SERVED='dsf DeepSeek-Flash dsv41 DeepSeek-4.1-Flash vision'
bash scripts/launch/dsv41_tp2.sh up || { note "FAIL: launch returned non-zero"; exit 1; }

# ---------------------------------------------------------------- 7. wait ready
log "7/10 waiting for :$PORT/v1/models"
t0=$SECONDS
until r "$HEAD" "curl -sf -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null"; do
  if [ $((SECONDS-t0)) -ge 1500 ]; then note "FAIL: never answered"; exit 1; fi
  sleep 15
done
note "ready after $((SECONDS-t0))s — $(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -o '\"id\":\"[^\"]*\"' | cut -d'\"' -f4 | tr '\n' ' '")"

# ---------------------------------------------------------------- 8. heat caps
log "8/10 heat caps"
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
model=$(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -o '\"id\":\"[^\"]*\"' | head -1 | cut -d'\"' -f4")
for m in $model; do :; done
reply=$(r "$HEAD" "curl -s -m 180 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: SPARK-ONLINE\"}],\"max_tokens\":64,\"temperature\":0}' | grep -o '\"content\":\"[^\"]*\"' | head -1")
if [ -n "$reply" ]; then
  note "$model -> $reply"
  log "DONE — $LANE is serving"
  exit 0
fi
note "FAIL: no completion text"
exit 1
