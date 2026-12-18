#!/usr/bin/env bash
# lingsante31-airvl-canonical.sh — LingSante-3.1-air-VL official MXFP4 on spark1 :8000 (SGLang pilot)
# Kit: sparkrun-recipes/LINGSANTE31-SERVE-KIT (PLAN.md = contract). Owner go REQUIRED for start.
# Engine: lmsysorg/sglang:dev-Ling-3.0-flash-VL @20753cb4 (flashinfer_mxfp4 MoE auto-selected on this
# image; made explicit here). Pack: spark1-local OFFICIAL pack (byte-verified vs HF manifest).
# EXTERNAL-RECIPE LAW: port 8000, teardown-first, heatcap after boot, deciserv sidecar, 262144 ctx
# via the YaRN trio (ctx configurable — pilot guidance: first boot 32768, raise after clean probes).
# NO speculative decoding on this arch (verified kernel-crash + 0% acceptance, 2 independent reports).
set -uo pipefail

ACTION="${1:-status}"
PACK="${PACK:-/home/jaita/MODELS/lingsante31-airvl-official}"
IMAGE="${IMAGE:-lmsysorg/sglang:dev-Ling-3.0-flash-VL}"
CONT="${CONT:-ling-airvl}"
PORT="${PORT:-8000}"
CTX="${CTX:-262144}"
MEM_FRAC="${MEM_FRAC:-0.68}"
SERVED="${SERVED:-ling-sante31-airvl}"   # sglang accepts ONE name; add "vision" shim only at crown time (profile aux contract noted)
LOG="${LOG:-/home/jaita/ling31-airvl-serve.log}"
MANIFEST="/home/jaita/ling31-manifest.json"
CONF_REF="/home/jaita/ling31-official-config-reference.json"
HOSTNET="${HOSTNET:-0.0.0.0}"

hline() { printf '%s\n' "[$(date -u +%FT%TZ)] $*"; }

pack_check() {
  [ -f "$PACK/config.json" ] || { echo "MISSING: $PACK/config.json (fetch incomplete)"; return 1; }
  local files shards
  files=$(find "$PACK" -maxdepth 1 -name '*.safetensors' | wc -l)
  shards=$(python3 -c "import json;d=json.load(open('$MANIFEST'));print(sum(1 for s in d.get('siblings',[]) if s.get('rfilename','').endswith('.safetensors')))" 2>/dev/null || echo ?)
  echo "pack: $files shards on disk / $shards in manifest"
  [ "$files" = "$shards" ] || { echo "SHARD COUNT MISMATCH — fetch incomplete or wrong"; return 1; }
  python3 - "$PACK" "$MANIFEST" <<'PY'
import json, os, sys
pack, man = sys.argv[1], sys.argv[2]
d = json.load(open(man))
want = {}
for s in d.get("siblings", []):
    f = s.get("rfilename")
    if f and f.endswith(".safetensors"):
        want[f] = s.get("size") or (s.get("lfs") or {}).get("size") or 0
bad = [f for f, sz in want.items() if os.path.getsize(os.path.join(pack, f)) != sz]
print("size-verify:", "ALL EQUAL" if not bad else f"BAD {len(bad)}: {bad[:5]}")
sys.exit(1 if bad else 0)
PY
}

mrope_fixup() {  # sudoingX family fix: some 3.x VL checkpoints keep mrope_section only in text_config
  python3 - "$PACK" <<'PY'
import json, sys, shutil, time
p = sys.argv[1] + "/config.json"
c = json.load(open(p))
def dive(d):
    for v in d.values():
        if isinstance(v, dict):
            if "mrope_section" in v:
                return v["mrope_section"].copy()
            r = dive(v)
            if r: return r
    return None
if "mrope_section" not in c:
    sec = dive(c)
    if sec:
        c["mrope_section"] = sec
        b = p + ".pre-oracle-" + time.strftime("%Y%m%d-%H%M%S")
        shutil.copy(p, b)
        json.dump(c, open(p, "w"), indent=1)
        print(f"mrope_section copied to top level from text_config (backup: {b})")
    else:
        print("no text_config mrope_section found; nothing to do")
else:
    print("mrope_section already at top level")
PY
}

case "$ACTION" in
  check)
    echo "=== lingsante31-airvl pre-flight ==="
    pack_check || exit 1
    docker image inspect "$IMAGE" >/dev/null 2>&1 && echo "image: $IMAGE OK" || { echo "IMAGE MISSING: $IMAGE"; exit 1; }
    df -h / | tail -1
    ;;

  verify)
    pack_check || exit 1
    if [ -f "$CONF_REF" ]; then python3 - "$PACK/config.json" "$CONF_REF" <<'PY'
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
print("config.json == official reference:", same)
PY
    fi
    echo "window-gate reminder: full sha256 of 3 shards + probes (see PLAN.md 0.3) BEFORE first boot"
    ;;

  status)
    docker ps --filter name="$CONT" --format "{{.Names}} {{.Status}}" || true
    curl -s -m 4 "http://localhost:$PORT/v1/models" | head -c 300; echo
    ;;

  stop)
    docker rm -f "$CONT" 2>/dev/null && hline "removed $CONT" || echo "no container"
    sleep 2; curl -s -m 2 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && echo "WARN :$PORT still answering" || echo ":$PORT free"
    free -g | head -2
    ;;

  heatcap)
    : "${SUDO_PASSWORD:?export SUDO_PASSWORD first}"
    printf '%s\n' "$SUDO_PASSWORD" | sudo -S -p '' bash /home/jaita/heatcap.sh 2>&1 | tail -2
    ;;

  start)
    # teardown-first (owner go is expressed by running this with --go after the resident lane's window)
    if [ "${2:-}" != "--go" ]; then
      hline "REFUSING: owner go required — run: $0 start --go  (tears down whatever owns :8000)"; exit 1
    fi
    bash /home/jaita/launchers/estate-publish-role.sh ling-sante31-airvl "text lane (LingSante31-air-VL)" "free (independent)" \
      '{"spark1":"sglang dev-Ling-3.0-flash-VL MXFP4 TP1 on spark1:8000","spark2":"free/independent"}' || true
    if docker ps --format '{{.Names}}' | grep -q qw4canon; then
      hline "teardown-first: removing qw4canon (resident lane)"
      docker rm -f qw4canon; sleep 3
    fi
    if curl -s -m 2 "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then
      hline ":$PORT still occupied — aborting"; exit 1
    fi
    free -g | head -2
    docker rm -f "$CONT" 2>/dev/null || true
    mrope_fixup
    nohup docker run -d --name "$CONT" --gpus all --ipc=host --shm-size 32g \
      -p "$PORT:$PORT" \
      -v "$PACK:/models/lingsante31-official:ro" \
      -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
      -e SGLANG_ENABLE_JIT_DEEPGEMM=0 \
      "$IMAGE" \
      python3 -m sglang.launch_server \
        --model-path /models/lingsante31-official \
        --served-model-name $SERVED \
        --host 0.0.0.0 --port "$PORT" \
        --tp 1 \
        --mem-fraction-static "$MEM_FRAC" \
        --chunked-prefill-size 2048 \
        --page-size 64 \
        --attention-backend triton \
        --mm-attention-backend triton_attn \
        --moe-runner-backend flashinfer_mxfp4 \
        --reasoning-parser auto --tool-call-parser auto \
        --trust-remote-code \
        --enable-metrics \
        --context-length "$CTX" \
        --json-model-override-args \
          '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"rope_theta":6000000,"partial_rotary_factor":0.5,"original_max_position_embeddings":131072}}' \
      >> "$LOG" 2>&1 &
    hline "launched container $CONT (ctx=$CTX memfrac=$MEM_FRAC); log: $LOG"
    hline "health-wait (cold ~10-15 min)…"
    for i in $(seq 1 60); do
      sleep 15
      code=$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://localhost:$PORT/v1/models" || true)
      [ "$code" = "200" ] && break
    done
    if [ "${code:-000}" != "200" ]; then hline "NOT READY after 15 min — check $LOG"; exit 1; fi
    hline "UP. /v1/models:"; curl -s -m 4 "http://localhost:$PORT/v1/models" | head -c 300; echo
    hline "NEXT (manual, PLAN.md): L9 heatcap + deciserv sidecar + probe suite (42 / 391 / 300-tok no-soup / 2-color vision)"
    ;;

  *)
    echo "usage: $0 {check|verify|status|stop|heatcap|start --go}" >&2; exit 1 ;;
esac
