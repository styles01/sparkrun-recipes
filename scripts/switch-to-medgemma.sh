#!/usr/bin/env bash
# switch-to-medgemma2.sh — medgemma-2-26B-A4B-it (official BF16 weights + FP8 KV) on 1x GB10.
# FINAL CONSOLIDATED CONFIG (Medhi lock 2026-12-15): --max-num-seqs 32 --max-model-len 49152
#   --gpu-memory-utilization 0.92, FP8 KV cache, prefix caching ON, vLLM, :8000, 0.0.0.0.
# NOTE: upstream ships BF16 only (no FP8 weights) -> BF16 weights (~51.6GiB) + FP8 KV.
#       GMU 0.92 leaves ~9-10GB host — AUTO-STEPS TO 0.88 if host free < 6GiB at load check.
# Fleet Rule 16: refuses to boot unless PREFLIGHT-SPARKLANE.sh passes.
# MEMCG CAP LAW: container capped at 115g (no swap headroom) so an over-budget boot
# dies as a clean in-container OOMKill instead of wedging the host (sshd/console trip).
set -u
PORT="${PORT:-8000}"
IMAGE="${IMAGE:-vllm/vllm-openai:latest}"
MEMCAP_G="${MEMCAP_G:-115}"
CONTAINER_NAME="medgemma2-spark"
MODEL_PATH="${MODEL_PATH:-$HOME/MODELS/LLMs/medgemma-2-26b-a4b-it-BF16}"
SERVED_NAME="${SERVED_NAME:-medgemma-2}"
MAX_LEN="${MAX_MODEL_LEN:-49152}"
GMU="${GPU_MEMORY_UTILIZATION-0.92}"
GMU_ARGS=()
[ -n "$GMU" ] && GMU_ARGS=(--gpu-memory-utilization "$GMU")
SEQS="${MAX_NUM_SEQS:-32}"
KV_MEMORY="${KV_CACHE_MEMORY:-}"  # optional explicit KV budget (bytes); overrides GMU-backed sizing
KV_ARGS=()
[ -n "$KV_MEMORY" ] && KV_ARGS=(--kv-cache-memory "$KV_MEMORY")
BLOCKS_OVR="${NUM_GPU_BLOCKS_OVERRIDE:-}"  # optional exact KV block cap (disables extensible KV)
BLOCKS_ARGS=()
[ -n "$BLOCKS_OVR" ] && BLOCKS_ARGS=(--num-gpu-blocks-override "$BLOCKS_OVR")
PF="$HOME/sparkrun-recipes/scripts/launch/preflight-sparklane.sh"
[ -f "$PF" ] || { echo "[m2] PREFLIGHT GATE MISSING ($PF) — refusing (Fleet Rule 16)"; exit 1; }

echo "[m2] === FLEET RULE 16 GATE ==="
HOST_IP=192.168.2.14 bash "$PF" spark2 "$MODEL_PATH" \
  PORTS="${PORT} 5555" CONTAINER="$CONTAINER_NAME" || { echo "[m2] GATE BLOCKED — no boot."; exit 1; }

# host-memory auto-step (GB10 unified: NVRM carve + host daemons need headroom)
FREE_MB=$(free -m | awk '/Mem:/{print $7}')
if [ "${FREE_MB:-0}" -lt 6144 ] && [ "$GMU" = "0.92" ]; then
  echo "[m2] host only ${FREE_MB}MiB free — auto-stepping GMU 0.92 -> 0.88 (OOM-storm guard)"
  GMU=0.88
fi

echo "[m2] === LAUNCH medgemma-2 GMU=$GMU len=$MAX_LEN seqs=$SEQS ==="
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
docker run -d \
  --name "$CONTAINER_NAME" \
  --privileged \
  --gpus all \
  --memory "${MEMCAP_G}g" --memory-swap "${MEMCAP_G}g" \
  --restart unless-stopped \
  -p "${PORT}:8000" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "${MODEL_PATH}:/model:ro" \
  -e HF_HOME=/root/.cache/huggingface \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"${IMAGE}" \
  /model \
    --served-model-name "${SERVED_NAME}" \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len "${MAX_LEN}" \
    --max-num-seqs "${SEQS}" \
    "${GMU_ARGS[@]}" \
    --kv-cache-dtype fp8 \
    --enable-prefix-caching \
    "${KV_ARGS[@]}" \
    "${BLOCKS_ARGS[@]}"

echo "[m2] container up; waiting for load + KV line (arch-check: Gemma-4 MoE on this vllm tag)"
for i in $(seq 1 90); do
  if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "[m2] CONTAINER DIED during load:"; docker logs "$CONTAINER_NAME" 2>&1 | tail -25; exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[m2] ✅ READY on :${PORT}"
    docker logs "$CONTAINER_NAME" 2>&1 | grep -iE "KV cache|Available KV|Maximum concurrency|Model loading took" | tail -6
    # === STT/diarization sidecar (STANDING ORDER 2, card t_3d38ece8) ===
    # co-resident whisper-large-v3 + NeMo sortformer diarizer on :8010, plain process.
    if [ "${STT_AUTOSTART:-1}" != "0" ] && [ -f /home/jaita/stt-server/start-stt.sh ]; then
      echo "[m2] STT sidecar autostart (:8010)"
      setsid nohup bash /home/jaita/stt-server/start-stt.sh >> /home/jaita/stt-server/logs/startup.log 2>&1 < /dev/null \
        || echo "[m2] stt sidecar launch FAILED"
    fi
    exit 0
  fi
  sleep 10
done
echo "[m2] ❌ not ready in 15 min"; docker logs "$CONTAINER_NAME" 2>&1 | tail -20; exit 1
