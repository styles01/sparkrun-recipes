#!/bin/bash
# dsv41 WARMUP — fire a small reasoning-high chat request after TP2 boot so the
# deepseek_v41 reasoning parser is exercised before any client request lands.
# Fixes malformed-reasoning first-request errors from the model pickers (2026-12-21).
set -u
L=/home/jaita/lane-logs/dsv41-warmup.log
echo "[$(date -u +%FT%TZ)] warmup waiting for lane" > "$L"
sleep 420
for i in 1 2 3 4 5 6; do
  R=$(curl -s -m 120 http://localhost:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{"model":"DeepSeek-4.1-Flash","max_tokens":48,"temperature":0,"reasoning_effort":"high","messages":[{"role":"user","content":"Reply with the single word READY."}]}')
  echo "$R" | head -c 200 >> "$L"; echo >> "$L"
  echo "$R" | grep -q "READY" && { echo "[$(date -u +%FT%TZ)] WARMUP-OK attempt$i" >> "$L"; exit 0; }
  sleep 60
done
echo "[$(date -u +%FT%TZ)] WARMUP-FAILED (lane never answered READY)" >> "$L"
exit 1
