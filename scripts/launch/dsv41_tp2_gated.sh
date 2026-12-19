#!/usr/bin/env bash
# dsv41_tp2_gated.sh — HARD-GATED entry to dsv41_tp2.sh (PREFLIGHT-SPARKLANE is Fleet Rule 16; cannot be skipped).
# Runs the mechanical pre-flight ritual first; BLOCKED or missing gate = no boot, exit 1.
# All env/args pass through to scripts/launch/dsv41_tp2.sh unchanged.
#
# Env (same as tp2 plus): GPU_STRICT=1 to make lingering GPU procs blocking.
set -u
RECIPE="${RECIPE:-/home/jaita/dsv41_recipe}"
ABL_RECIPE="${ABL_RECIPE:-/home/jaita/dsv41_recipe_ablit}"
WD="$RECIPE"; [ -d "$ABL_RECIPE" ] && WD="$ABL_RECIPE"
PF="$HOME/sparkrun-recipes/scripts/launch/preflight-sparklane.sh"
[ -f "$PF" ] || PF="$HOME/sparkrun-recipes/PREFLIGHT-SPARKLANE.sh"

if [ ! -f "$PF" ]; then
  echo "PREFLIGHT GATE MISSING: $PF not found — refusing to boot (Fleet Rule 16)." >&2
  exit 1
fi

# The tp2 launcher demands MODEL_DIR and resolves ranks via HEAD/WORKER; preflight checks both LAN IPs.
: "${MODEL_DIR:?MODEL_DIR required for preflight gate}"

echo "[gated] pre-flight: both sparks, SERVE_PATH=$MODEL_DIR"
bash "$PF" both "$MODEL_DIR" \
  PORTS="8000 8001 8020 8030 25000 ${PORT:-8000}" \
  CONTAINER="${CONTAINER_NAME:-dsv41-serve}" \
  VENV_PATH="${VENV_PATH:-}" \
  GPU_STRICT="${GPU_STRICT:-0}"
RC=$?
if [ $RC -ne 0 ]; then
  echo "[gated] PREFLIGHT BLOCKED (rc=$RC) — boot refused. Fix the FAIL lines; no launcher runs." >&2
  exit 1
fi

cd "$WD" || exit 1
echo "[gated] pre-flight CLEAR — firing launcher: scripts/launch/dsv41_tp2.sh $*"
exec bash scripts/launch/dsv41_tp2.sh "$@"
