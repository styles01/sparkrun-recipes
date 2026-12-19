#!/bin/bash
# hy4-tp1-q4.sh — CANONICAL single-spark hy4-flash serve (Q4 engram pack, vLLM overlay route).
# Owner-verified boot 2026-12-18 (runbook: hy4-flash-exl3-q4engram-serving §RESOLVED).
#   - pack: /home/jaita/models/Hy4-flash/exl3-3.0bpw-fp8lin-q4 (95G, 4 engram shards as q4engram)
#   - the ONLY correct overlay mount: overlay-q4/engram.py (Q4 row-store loader — the prod
#     engram.py rejects the 54-byte uint8 tables; bug #2 in the runbook) + PROD model.py
#   - drop_caches before boot (ingram row streaming runs through the page cache; skipping it
#     OOMs the boot — RAM math table in the runbook)
#   - FULL env set required or the engine silently runs per-expert dispatch loops (2.4x regression)
#   - RAM guard self-kills the serve at >96% used
# Usage: hy4-tp1-q4.sh up|status|logs
set -u
CMD="${1:-up}"
NAME=hy4-serve
case "$CMD" in
up)
  PF=~/sparkrun-recipes/scripts/launch/preflight-sparklane.sh
  if [ -f "$PF" ]; then
    echo "== preflight (Fleet Rule 16)"
    bash "$PF" spark1 /home/jaita/models/Hy4-flash/exl3-3.0bpw-fp8lin-q4 || { echo "REFUSED by preflight"; exit 1; }
  fi
  sync; echo 3 > /dev/shm-dropcaches 2>/dev/null
  sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
  bash /home/jaita/heatcap.sh >/dev/null 2>&1 || true
  cat > /tmp/serve.sh <<'EOF'
#!/bin/bash
export HF_HUB_OFFLINE=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export TORCH_CUDA_ARCH_LIST='12.1a'
export CUTE_DSL_ARCH=sm_121a
export EXL3_FUSED_MOE=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_TRITON_MLA_SPARSE=1
export VLLM_FLASH_FP8_NONEXPERT=1
export VLLM_FLASH_FP8_ALL=1
set -x
exec vllm serve /home/jaita/MODELS/Hy4-flash/exl3-3.0bpw-fp8lin \
  --served-model-name hy4-flash-exl3 --trust-remote-code \
  --quantization exl3 --dtype bfloat16 \
  --enable-auto-tool-choice --tool-call-parser hy_v4 --reasoning-parser hy_v4 \
  --engram-config '{"cpu_offload":false,"disk_offload":true,"disk_threads":256}' \
  --max-model-len 262144 --max-num-seqs 2 --gpu-memory-utilization 0.80 \
  --kv-cache-memory-bytes 6500000000 --enforce-eager \
  --host 0.0.0.0 --port 8000
EOF
  docker rm -f "$NAME" 2>/dev/null || true
  docker run -d --name "$NAME" --network host --ipc host --shm-size 64g --gpus all \
    --memory=115g --memory-swap=115g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /home/jaita/models/Hy4-flash/exl3-3.0bpw-fp8lin-q4:/home/jaita/MODELS/Hy4-flash/exl3-3.0bpw-fp8lin:ro \
    -v /home/jaita/hy4serve/overlay-q4/engram.py:/home/jaita/hy4serve/site-packages/vllm/models/hy_v4_flash/nvidia/engram.py:ro \
    -v /home/jaita/hy4serve/site-packages/vllm/models/hy_v4_flash/nvidia/model.py:/home/jaita/hy4serve/site-packages/vllm/models/hy_v4_flash/nvidia/model.py:ro \
    -v /home/jaita/hy4serve/site-packages:/opt/hy4-serve/site-packages:ro \
    -v /home/jaita/cudainc:/usr/local/cuda/include:ro \
    -v /home/jaita/.cache/torch_extensions:/root/.cache/torch_extensions:rw \
    -v /tmp/serve.sh:/tmp/serve.sh:ro \
    -e HOME=/home/jaita -e PYTHONPATH=/opt/hy4-serve/site-packages \
    --entrypoint bash ghcr.io/styles01/hy4-exl3-dfly:v1 /tmp/serve.sh
  RC=$?; [ $RC -ne 0 ] && exit $RC
  echo "== RAM guard (kills at >96% used)"
  nohup bash -c 'while :; do sleep 15; U=$(free -g | awk "/Mem:/{print \\$3}"); T=$(free -g | awk "/Mem:/{print \\$2}"); [ $U -gt $((T*96/100)) ] && { docker rm -f hy4-serve; echo KILLED-at-${U}G; break; }; done' >/dev/null 2>&1 &
  echo "== up; verify: docker logs $NAME | grep -E 'SPARK-ONLINE|engine'"
  ;;
status) docker ps --format '{{.Names}} {{.Status}}' | grep hy4-serve || echo down ;;
logs) docker logs "$NAME" 2>&1 | tail -20 ;;
*) echo "usage: $0 up|status|logs";;
esac
