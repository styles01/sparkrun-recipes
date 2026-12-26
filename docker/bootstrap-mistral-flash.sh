#!/bin/bash
# Bootstrap entrypoint for the mistral-flash-serve container.
# 1. Verifies/installs the operator's HyperFlare flare engine binary (not redistributable).
# 2. Runs a preflight: pack hash checks + vision tower presence.
# 3. Hands off to the engine (operator passes the flare run argv, or FLARE_RUN_ARGS env).
set -euo pipefail

FLARE_INSTALL_DIR="${FLARE_INSTALL_DIR:-/opt/flare}"
FLARE_BIN="$FLARE_INSTALL_DIR/flare"
PACK="${PACK:-/opt/pack}"

if [ ! -x "$FLARE_BIN" ]; then
  if [ -n "${FLARE_ENGINE_URL:-}" ]; then
    mkdir -p "$FLARE_INSTALL_DIR"
    echo "fetching engine from FLARE_ENGINE_URL ..."
    curl -fsSL "$FLARE_ENGINE_URL" -o "$FLARE_BIN"
    chmod +x "$FLARE_BIN"
  else
    cat <<'MSG'
ERROR: the HyperFlare `flare` engine binary is not redistributable and is not
included in this container. Either mount your installed binary at
/opt/flare/flare, or set FLARE_ENGINE_URL to a fetch URL you are licensed for.
MSG
    exit 78
  fi
fi

"$FLARE_BIN" --version || "$FLARE_BIN" --help | head -1

# pack preflight: canonical MTP hash + vision tower presence
if [ -f "$PACK/model-mtp.safetensors" ]; then
  H=$(sha256sum "$PACK/model-mtp.safetensors" | awk '{print $1}')
  if [ "$H" != "dce873752f689a5af6b3bc41c4d66daa0c5c4cd4c0703a3bdc71633a35223816" ]; then
    echo "WARNING: pack model-mtp.safetensors sha256 mismatch (=$H) — drafted serving will trap."
    echo "         Fetch the canonical publisher file before enabling --mtp-draft-tokens."
  fi
fi
[ -f "$PACK/vision-tower.safetensors" ] || {
  echo "NOTE: no vision-tower.safetensors in pack — text-only serving. Run graft_vision.py first."
}

export PYTHONPATH=/opt/mistral-flash/recipes-merged:/opt/mistral-flash/flashinfer
if [ $# -eq 0 ]; then
  echo "usage: docker run ... <flare run argv>   (see runbooks/mistral-flash-422b-vision.md)"
  exec bash
fi
exec "$FLARE_BIN" "$@"
