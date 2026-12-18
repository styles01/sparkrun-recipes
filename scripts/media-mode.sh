#!/usr/bin/env bash
# ============================================================================
# media-mode.sh — MEDIA MODE (qwen-fn text LLM on spark1 + media stack on spark2)
#   Text lane: qwen-fn = TensorFold v1.3.7, container qwen38-flash-next-tf,
#   serves Qwen3.8-Flash-Next on :8000, 262144 ctx, 3 streams, bf16 KV.
#   OWNER ORDER 2026-12-06: back to qwen-fn/TensorFold. hy4-flash is NOT the
#   media text lane until its prefill latency is fixed (TTFT runs into minutes
#   on large prompts), at which point it can be reconsidered as a main lane.
#
# ONE SCRIPT, STANDALONE. Ten steps, fixed order, no judgement calls:
#   drain -> kill loaded -> verify clear -> sparkDash -> deciders ->
#   model -> wait ready -> heat caps -> keepalive -> live generation
#
# USAGE:  bash media-mode.sh   |   FORCE_CLEAR=1 bash media-mode.sh
# ============================================================================
set -uo pipefail

HEAD=10.200.0.1
WORKER=10.200.0.2
PORT=8000
LANE=media
DRAIN_WAIT_S=${DRAIN_WAIT_S:-1800}
PW_FILE=${PW_FILE:-$HOME/.switch-sudo-pw}
SERVING_NAMES="dsv41-serve sante-serve sante-fp4-tp1 tensorfold-serve qwen-serve glm-serve media-serve dsv41-exl3-nfs"

bash /home/jaita/launchers/estate-publish-role.sh media "text lane (Qwen3.8-Flash-Next)" "media node" \
  '{"spark1":"Qwen3.8-Flash-Next (TF EXL3) on spark1:8000","spark2":"TTS :8020 / image :8030 / decider :8715"}' || true

log()  { printf '\n=== [%s] %s\n' "$LANE" "$*"; }
note() { printf '    %s\n' "$*"; }
r()    { ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" "$2" 2>/dev/null; }

log "1/10 drain gate (max ${DRAIN_WAIT_S}s)"
if [ "${FORCE_CLEAR:-0}" = "1" ]; then note "SKIPPED (FORCE_CLEAR=1)"; else
  waited=0
  while :; do
    raw=$(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/metrics | grep -E '^vllm:num_requests_(running|waiting)' | grep -oE '[0-9]+\\.?[0-9]*$' | paste -sd+ | bc")
    [ -z "$raw" ] && raw=0
    [ "${raw%.*}" = "0" ] && { note "no requests in flight"; break; }
    if [ "$waited" -ge "$DRAIN_WAIT_S" ]; then note "STILL BUSY ($raw) — refusing"; exit 1; fi
    [ $((waited % 60)) -eq 0 ] && note "waiting: $raw in flight (${waited}s)"
    sleep 15; waited=$((waited+15))
  done
fi

log "2/10-3/10 teardown (shared: TP=2 stop.sh, containers, wait for :$PORT)"
bash "$HOME/launchers/kill-lanes.sh" || { note "FAIL: teardown"; exit 1; }

log "4/10 sparkDash"
r "$HEAD" 'cd ~/sparkDash && HOME=$HOME BIND_HOST=0.0.0.0 docker compose up -d >/dev/null 2>&1'
for try in $(seq 1 25); do sleep 2; r "$HEAD" "curl -sf -m 3 http://127.0.0.1:5555/ >/dev/null" && break; done
if r "$HEAD" "curl -sf -m 3 http://127.0.0.1:5555/ >/dev/null"; then
  note "up — $(r "$HEAD" "curl -s -m 5 http://127.0.0.1:5555/api/sparks/spark-001/llm-launchers | grep -o '\"id\"' | wc -l") launcher(s)"
else note "WARNING: not answering (not blocking the model)"; fi

log "5/10 decision sidecars"
bash "$HOME/outguard-start.sh" 2>&1 | sed 's/^/    /'
if ! r "$HEAD" "curl -sf -m 3 http://127.0.0.1:8710/health >/dev/null"; then
  note ":8710 down — starting harvest gate"
  r "$HEAD" 'mkdir -p ~/deciserv-data; cd ~/deci-serv && CUDA_VISIBLE_DEVICES="" setsid nohup python3 -m deciserv.server --provider laya-gguf --checkpoint ~/.qwen38-spark-engine/deciders/laya-gguf/laya-typed-q8_0.gguf --device cpu --port 8710 </dev/null >>~/deciserv-data/deciserv.log 2>&1 &'
  for try in $(seq 1 25); do sleep 2; r "$HEAD" "curl -sf -m 3 http://127.0.0.1:8710/health >/dev/null" && break; done
fi
for p in 8710 8712; do note ":$p $(r "$HEAD" "curl -s -m 6 http://127.0.0.1:$p/health | head -c 100")"; done

log "6/10 loading media mode (qwen-fn / TensorFold Qwen3.8-Flash-Next text + studio)"
# qwen-fn canonical launcher (LANE-REGISTRY canonical_engine, owner 2026-12-01):
# TensorFold v1.3.7 + FP4 pack, container qwen38-flash-next-tf. Start it with
# `docker start` so the Docker daemon supervises it -- a launcher run inside a
# transient SSH session dies with that session's process group and takes the
# model down (SIGTERM while draining).
r "$HEAD" "docker start qwen38-flash-next-tf" || { note "FAIL: qwen-fn container start failed"; exit 1; }
note "started qwen38-flash-next-tf via docker"

log "7/10 waiting for :$PORT/v1/models"
t0=$SECONDS
until r "$HEAD" "curl -sf -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null"; do
  if [ $((SECONDS-t0)) -ge 1500 ]; then
    note "FAIL: never answered after 1500s"
    note "container: $(r "$HEAD" "docker ps -a --format '{{.Names}} {{.Status}}' | grep -iE 'tf|server/app.py' || echo none")"
    exit 1
  fi
  el=$((SECONDS-t0))
  if [ "$el" -ge 30 ] && [ $((el % 30)) -lt 16 ]; then
    note "${el}s: $(r "$HEAD" "docker ps --format '{{.Names}} {{.Status}}' | grep -iE 'tf|server/app.py' || echo 'not up yet'")"
  fi
  sleep 15
done
note "ready after $((SECONDS-t0))s — $(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -o '\"id\":\"[^\"]*\"' | cut -d'\"' -f4 | tr '\n' ' '")"

log "8/10 heat caps"
if [ -f "$PW_FILE" ]; then
  for n in "$HEAD" "$WORKER"; do note "$n: $(ssh -o BatchMode=yes "$n" 'bash ~/heatcap.sh' < "$PW_FILE" 2>&1 | grep -E 'OK|FAIL|DONE' | tr '\n' ' ')"; done
else note "WARNING: no $PW_FILE"; fi

log "9/10 keepalive"
r "$HEAD" 'for p in $(ps -eo pid,cmd | grep "[k]eepalive-8000" | awk "{print \$1}"); do kill $p 2>/dev/null; done; sleep 1; setsid nohup ~/keepalive-8000.sh </dev/null >>~/keepalive8000.log 2>&1 &'
sleep 2
note "pingers: $(r "$HEAD" 'ps -eo pid,cmd | grep -c "[k]eepalive-8000"')"

log "10/10 live generation"
model=$(r "$HEAD" "curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -o '\"id\":\"[^\"]*\"' | head -1 | cut -d'\"' -f4")
r "$HEAD" "curl -sf -m 5 http://127.0.0.1:$PORT/v1/models | grep -q Qwen3.8-Flash-Next" || { note "FAIL: serving '$model', not Qwen3.8-Flash-Next"; exit 1; }
reply=$(r "$HEAD" "curl -s -m 180 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: SPARK-ONLINE\"}],\"max_tokens\":64,\"temperature\":0}' | grep -o '\"content\":\"[^\"]*\"' | head -1")
if [ -n "$reply" ]; then note "$model -> $reply"; log "DONE — $LANE is serving"; exit 0; fi
note "FAIL: no completion text"; exit 1
