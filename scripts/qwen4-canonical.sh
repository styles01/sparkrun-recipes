#!/usr/bin/env bash
# ============================================================================
# qwen4-canonical.sh — Qwen4-35B-A3B (RadixArk NVFP4 + DFlash2) on spark1
#
# MEASURED 2026-12-06 on spark1 (GB10, 121GiB), c=1, 262144 ctx, TP=1:
#   code  95.6 tok/s median of 3   (peak run 102.3)
#   prose 69.7 tok/s median of 3
#   started the night at 33.2 -> 2.9x
#
# The flags that actually moved it, in order of gain:
#   nvfp4 weights + --moe-backend marlin + --quantization-config  (55 -> 61)
#   --kv-cache-dtype fp8 + --block-size 2304 explicitly           (61 -> 94.7)
#   VLLM_MARLIN_USE_ATOMIC_ADD=1                                  (94.7 -> 95.6)
#
# DEAD ENDS (do not re-try without new evidence):
#   --linear-backend b12x        -> ValueError: requires static per-tensor
#                                   activation scales; our fp8_per_channel
#                                   self-attn uses dynamic scales.
#   draft_lm_head_quantization   -> pydantic rejects it for method 'dflash'
#                                   BEFORE any import hook runs; needs a real
#                                   source patch of the validator, not a shim.
#   --block-size 2240            -> QSA ring capacity 12 must divide it.
#   MTP instead of DFlash2       -> MTP k=1 won on FP8 (40.4 vs 33.2) but LOSES
#                                   on NVFP4 (58.8 vs 61.3).
#
# ONE SCRIPT, STANDALONE. Ten steps, fixed order, no judgement calls:
#   drain -> kill loaded -> verify clear -> sparkDash -> deciders ->
#   model -> wait ready -> heat caps -> keepalive -> live generation
#
# USAGE:  bash qwen4-canonical.sh          (start)
#         bash qwen4-canonical.sh --stop
# ============================================================================
set -uo pipefail

LANE=qwen4-35b
NAME=qw4canon
PORT=8000
IMG=vllm/vllm-openai:qwen4
BUILD=/home/jaita/qwen4-dflash/build
V=/usr/local/lib/python3.14/dist-packages/vllm
MODEL=/home/jaita/MODELS/hf/Qwen4-35B-A3B-uncensored-NVFP4
DRAFT=/home/jaita/MODELS/hf/Qwen4-35B-A3B-Dflash2
LOG=/home/jaita/lane-logs/qwen4-canonical.log
SERVED=Qwen4-35B-A3B

note() { printf '  %s\n' "$*"; }
log()  { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die()  { printf '\nFAIL: %s\n' "$*" >&2; exit 1; }

if [ "${1:-}" = "--stop" ]; then
  docker rm -f "$NAME" >/dev/null 2>&1 && echo "stopped $NAME" || echo "$NAME not running"
  exit 0
fi

bash /home/jaita/launchers/estate-publish-role.sh qwen4-35b "text lane (Qwen4-35B)" "free (independent)" \
  '{"spark1":"Qwen4-35B NVFP4 + DFlash2 TP1 on spark1:8000","spark2":"free/independent"}' || true

mkdir -p "$(dirname "$LOG")"

log "1/10 drain gate (wait for in-flight requests to finish)"
if curl -sf -m 3 "http://127.0.0.1:$PORT/metrics" >/dev/null 2>&1; then
  for _ in $(seq 1 30); do
    run=$(curl -s -m 3 "http://127.0.0.1:$PORT/metrics" 2>/dev/null | awk '/^vllm:num_requests_running/ {print $2; exit}')
    [ "${run:-0}" = "0" ] && break
    sleep 2
  done
  note "drained"
else
  note "no lane answering, nothing to drain"
fi

log "2/10 teardown any loaded lane"
docker rm -f "$NAME" >/dev/null 2>&1
docker stop qwen38-flash-next-tf >/dev/null 2>&1
pkill -f 'server/app.py' >/dev/null 2>&1
sleep 8

log "3/10 verify the GPU is clear"
avail=$(free -g | awk 'NR==2{print $7}')
note "MemAvailable ${avail}GiB"
[ "${avail:-0}" -lt 100 ] && die "only ${avail}GiB available; a lane may still be resident"
curl -sf -m 3 -o /dev/null "http://127.0.0.1:$PORT/v1/models" && die "port $PORT still answering"

log "4/10 sparkDash up?"
curl -sf -m 5 -o /dev/null http://127.0.0.1:5555/ && note "sparkDash ok" || note "sparkDash not answering (not fatal)"

log "5/10 deciders (CPU sidecar :8710)"
if ! curl -sf -m 3 -o /dev/null http://127.0.0.1:8710/health; then
  note "deciders not up; skipping (qwen4 does not require them)"
else
  note "deciders ok"
fi

log "6/10 load $LANE"
QC='{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_channel"}}'
K="${QWEN4_SPEC_K:-8}"
SPEC='{"method":"dflash","model":"/models/qwen4-dflash2","num_speculative_tokens":'"$K"',"draft_sample_method":"probabilistic","rejection_sample_method":"block"}'

docker run -d --name "$NAME" --gpus all --ipc=host --network host --shm-size 32g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e HF_HUB_OFFLINE=1 \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  -v "$MODEL":/models/qwen4-nvfp4:ro \
  -v "$DRAFT":/models/qwen4-dflash2:ro \
  -v "$BUILD/patched/vllm/models/qwen4_exp/nvidia/model.py:$V/models/qwen4_exp/nvidia/model.py:ro" \
  -v "$BUILD/patched/vllm/model_executor/models/config.py:$V/model_executor/models/config.py:ro" \
  -v "$BUILD/patched/vllm/parser/qwen3.py:$V/parser/qwen3.py:ro" \
  -v /home/jaita/.cache/vllm:/root/.cache/vllm \
  $IMG \
  --model /models/qwen4-nvfp4 \
  --served-model-name $SERVED \
  --host 0.0.0.0 --port $PORT \
  --trust-remote-code \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --block-size 2304 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 5 \
  --gpu-memory-utilization 0.75 \
  --max-model-len 262144 \
  --quantization-config "$QC" \
  --moe-backend marlin \
  --engram-config '{"disk_offload":true}' \
  --disable-flashinfer-autotune \
  --enable-prefix-caching \
  --override-generation-config '{"temperature":0.7,"top_p":0.80,"top_k":20,"min_p":0.0,"presence_penalty":1.5,"repetition_penalty":1.0,"max_tokens":32768}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --reasoning-config '{"reasoning_parser":"qwen4","reasoning_start_str":"<|think_start|>","reasoning_end_str":"<|think_end|>"}' \
  --speculative-config "$SPEC" > "$LOG" 2>&1

log "7/10 wait ready"
t0=$SECONDS
until curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  if [ $((SECONDS-t0)) -gt 1800 ]; then
    docker logs --tail 20 "$NAME" 2>&1 | tail -20
    die "not ready after 1800s"
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
    docker logs --tail 20 "$NAME" 2>&1 | grep -iE 'error|assert|ValueError|RuntimeError' | head -6
    die "container died during load"
  fi
  sleep 10
done
note "ready in $((SECONDS-t0))s"

log "8/10 heat caps"
if [ -x /home/jaita/heatcap.sh ]; then bash /home/jaita/heatcap.sh >/dev/null 2>&1 && note "heat caps applied"; else note "heatcap.sh missing"; fi

log "9/10 keepalive"
pgrep -f keepalive-8000 >/dev/null 2>&1 || { setsid nohup /home/jaita/keepalive-8000.sh >/dev/null 2>&1 & note "keepalive started"; }
note "keepalive running"

log "10/10 context guard + live generation"
bash /home/jaita/launchers/ctx-guard.sh || note "ctx-guard reported an issue"
model=$(curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4)
[ -z "$model" ] && die "no model id advertised"
reply=$(curl -s -m 180 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 12+30? Reply with the number only.\"}],\"max_tokens\":64,\"temperature\":0}" \
  | python3 -c 'import json,sys; print((json.load(sys.stdin)["choices"][0]["message"].get("content") or "").strip()[:60])' 2>/dev/null)
if [ -n "$reply" ]; then
  note "$model -> $reply"
  log "DONE - $LANE is serving on :$PORT"
  exit 0
fi
die "no completion text"
