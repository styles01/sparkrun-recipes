#!/bin/bash
# glm53-canonical.sh — GLM-5.3-Flash (Mia RV1210 TP2, v2-4bpw EXL3) canonical lane launcher
# Source of truth: Mac /Users/clawdio/sparkrun-recipes/scripts/glm53-canonical.sh → ~/launchers/ on spark1.
# Lane: glm | port 8000 | 262144 ctx | TP2 RoCE both sparks | DFlash2 drafts | vision
# SERVE-ORDER LAW: this launcher IS the teardown + bring-up; running it = authorized swap.
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
KIT=$HOME/src/GLM-5.3-Flash-1210-DGX-Spark
PORT=8000
CTX=262144
WORKER=10.200.0.2
QUANT=4bpw
cd "$KIT" || exit 1

bash /home/jaita/launchers/estate-publish-role.sh glm "TP2 head (glm-5.3)" "TP2 worker" \
  '{"spark1":"GLM-5.3 TF EXL3 TP2 rank-0 on spark1:8000","spark2":"GLM-5.3 TP2 rank-1 (worker)"}' || true

echo "[1/10] drain gate + teardown of resident lane (SERVE-ORDER LAW)"
L=$(curl -fsS -m 5 "http://127.0.0.1:$PORT/get_load" 2>/dev/null || true)
RUN=$(echo "$L" | python3 -c "import json,sys
try:
  d=json.load(sys.stdin)
  x=d if isinstance(d,list) else [d]
  print(sum(int(i.get('num_reqs',i.get('running_reqs',0)) or 0) for i in x))
except Exception: print(0)" 2>/dev/null || echo 0)
if [ "$RUN" != "0" ]; then echo "DRAIN-GATE: $RUN in-flight — refusing; drain first"; exit 1; fi
echo "drain gate clear (0 in-flight)"
# teardown: every lane family that can hold :8000 (TensorFold ranks, sparkrun containers, NFS sidecar)
bash ./stop-tp2.sh 2>/dev/null | tail -1 || true
docker ps --format '{{.Names}}' | grep -iE 'qwen4|lex4|qw4canon|sparkrun_' | xargs -r docker rm -f >/dev/null 2>&1 || true
sleep 4
if ss -ltnH "sport = :$PORT" | grep -q .; then echo "port $PORT still busy — ABORT"; exit 1; fi
echo "[2/10] port $PORT clear, GPU/RAM sanity"
free -g | head -2 | tail -1

echo "[3/10] sparkDash up-check (do not touch it)"
docker ps --filter name=sparkDash --format '{{.Names}} {{.Status}}' | head -1

echo "[4/10] deciserv CPU sidecar :8710"
if ! curl -fsS -m 3 http://127.0.0.1:8710/health >/dev/null 2>&1; then
  C=$(docker ps -a --format '{{.Names}}' | grep -i deci | head -1)
  [ -n "$C" ] && docker start "$C" >/dev/null && echo "sidecar $C started" || echo "sidecar DOWN — start manually (deciserv laya-gguf)"
fi
curl -fsS -m 3 http://127.0.0.1:8710/health 2>/dev/null | head -c 80; echo

echo "[5/10] pack + drafter present (no fetch in serving path)"
test -s "$KIT/model-4bpw/config.json" || { echo "pack farm missing"; exit 1; }
test -d "$KIT/dflash2" || { echo "drafter missing"; exit 1; }
export -n MODEL_DIR 2>/dev/null || true

echo "[6/10] TP2 boot (rank0 here, rank1 $WORKER over NFS; RoCE with NCCL co-fallback)"
nohup setsid env PATH="$PATH" QUANT=$QUANT CONTEXT=$CTX PORT=$PORT WORKER=$WORKER \
  MODEL_SOURCE=local MODEL_DIR="$KIT/model-4bpw" DFLASH2_DIR="$KIT/dflash2" \
  bash ./start-tp2.sh > /tmp/glm53-boot.log 2>&1 < /dev/null &

echo "[7/10] wait for health (load ~2-6 min TP2)"
for i in $(seq 1 60); do
  curl -fsS -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  sleep 10
done
curl -fsS -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 || { echo "lane did not come up — see /tmp/glm53-boot.log"; exit 1; }
curl -fsS -m 4 "http://127.0.0.1:$PORT/v1/models" | python3 -c "import json,sys;m=json.load(sys.stdin)['data'][0];print('SERVING',m['id'],'ctx',m.get('max_model_len'))"

echo "[8/10] heat caps (L9 — needs sudo PW: run as PW='<pw>' or expect operator prompt)"
if [ -n "${PW:-}" ]; then
  printf '%s\n' "$PW" | sudo -S -p "" bash /home/jaita/heatcap.sh 2>&1 | grep -E "OK|DONE" | tail -3
else
  echo "PW not provided — run: PW='<pw>' bash /home/jaita/heatcap.sh  (HEATCAP-DONE expected)"
fi

echo "[9/10] keepalive rearm"
pgrep -f keepalive-8000.sh >/dev/null || (setsid nohup bash /home/jaita/keepalive-8000.sh >/dev/null 2>&1 & echo keepalive-armed)

echo "[10/10] live generation (text + tool)"
curl -fsS -m 60 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"What is 15+27 and 17x23? Numbers only."}],"max_tokens":100}' \
  | python3 -c "import json,sys;d=json.load(sys.stdin);c=d['choices'][0]['message']['content'];print('GEN:',c.strip()[:60]);sys.exit(0 if ('42' in c and '391' in c) else 1)" \
  && echo "TEXT-GEN-OK" || echo "TEXT-GEN-FAIL"
curl -fsS -m 60 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Add soda to the shopping list."}],"max_tokens":150,"tools":[{"type":"function","function":{"name":"add_shopping_item","description":"Add an item to the shopping list","parameters":{"type":"object","properties":{"item":{"type":"string"},"qty":{"type":"integer"}},"required":["item"]}}]}' \
  | python3 -c "import json,sys;d=json.load(sys.stdin);c=d['choices'];fr=c[0].get('finish_reason');m=c[0]['message'];tc=bool(m.get('tool_calls'));args=(m.get('tool_calls') or [{}])[0].get('function',{}).get('arguments','');print('TOOL finish_reason:',fr,'| parsed:',tc,args);sys.exit(0 if fr=='tool_calls' and tc else 1)" \
  && echo "TOOL-GEN-OK" || echo "TOOL-GEN-FAIL (TF rejects tool_choice:auto — tools array alone is the supported shape)"
echo "GLM53-CANONICAL-DONE — lane is the serving GLM-5.3-Flash TP2 v2-4bpw"
