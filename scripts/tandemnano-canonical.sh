#!/usr/bin/env bash
# tandemnano-canonical.sh — STAGED (UNVERIFIED) 2026-12-20 · estate-gated wrapper for
# Mistral NemoChonk-Nano 95B (TandemEngine v0.23.1, EXL3 Hybrid 3.14 bpw) on ONE GB10.
#
# Canonical per LANE-REGISTRY law. Serves NOTHING until the owner names a window; dsv41 must
# be DOWN (L5 owner-order teardown) before any boot — the drain gate below enforces it.
#
# Usage:  bash tandemnano-canonical.sh up|down|status  [--pack hybrid|uniform|overlay]
set -euo pipefail

ENGINE_DIR="/opt/tandemengine"          # install.sh target (v0.23.1 pin)
PACK_DIR="${PACK_DIR:-/home/jaita/models/tandem-nemochonk-nano-exl3-hybrid-3.14}"
PORT=8000
MAX_LEN=262144
LANES=8
SERVED="nemochonk-nano-95b-a7b-exl3-hybrid-3.14"
LOG="/home/jaita/lane-logs/tandemnano-$(date +%Y%m%d-%H%M).log"

truth_check() {
  local served_models
  served_models=$(curl -s -m 5 "http://127.0.0.1:${PORT}/v1/models" | python3 -c 'import json,sys; print(",".join(m["id"] for m in json.load(sys.stdin)["data"]))' 2>/dev/null || echo "")
  if [[ "$served_models" != *"$SERVED"* ]]; then
    echo "TRUTH-CHECK FAIL: /v1/models = '$served_models'" >&2; exit 1
  fi
  echo "TRUTH-CHECK OK: $served_models"
}

drain_gate() {
  # nothing else may hold :8000 (dsv41, qwen-fn, anything). L5 teardown law applies to dsv41.
  if curl -s -m 4 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "DRAIN-GATE FAIL: :8000 occupied — drain/teardown the resident lane first (owner order)." >&2
    exit 1
  fi
  # a real LLM proc may still be warming; double-check no serving python holds big VRAM
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
  if (( used > 22000 )); then
    echo "DRAIN-GATE FAIL: GPU still holding ${used} MiB — teardown first." >&2; exit 1
  fi
  echo "DRAIN-GATE OK: :8000 free, ${used} MiB used"
}

case "${1:-}" in
  up)
    drain_gate
    echo "[tandem] engine: pins v0.23.1 (install.sh --update); pack: $PACK_DIR" | tee -a "$LOG"
    cd "$ENGINE_DIR"
    # engine boot — TandemEngine native CLI (no container); explicit max-len (default 8192!)
    setsid nohup ./tandem-engine serve \
      --model-path "$PACK_DIR" \
      --served-model-name "$SERVED" \
      --host 0.0.0.0 --port "$PORT" \
      --max-len "$MAX_LEN" \
      --parallel "$LANES" \
      --drafter mtp \
      --vision on \
      >> "$LOG" 2>&1 &
    echo $! > /tmp/tandemnano.pid
    # health + truth-check + heatcap + keepalive — same estate pattern as the other lanes
    for i in $(seq 1 120); do
      sleep 10
      if curl -s -m 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then break; fi
    done
    truth_check
    # heatcap (GPU 2171/2190 MHz cap) + keepalive — reuse estate scripts, idempotent
    [[ -x /home/jaita/heatcap.sh ]] && /home/jaita/heatcap.sh >/dev/null 2>&1 || true
    echo "[tandem] UP. Log: tail -f $LOG"
    ;;
  down)
    pkill -f "tandem-engine serve" || true
    for i in $(seq 1 12); do curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 || break; sleep 5; done
    echo "[tandem] DOWN"
    ;;
  status)
    curl -s -m 3 "http://127.0.0.1:${PORT}/v1/models" | head -c 200; echo
    pgrep -af "tandem-engine serve" | head -2 || echo "no engine proc"
    ;;
  *) echo "usage: $0 up|down|status" >&2; exit 64 ;;
esac
