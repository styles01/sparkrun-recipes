#!/bin/bash
# Bootstrap entrypoint for the mistral-flash-serve container.
#
# 1. Locates or receives the operator's HyperFlare flare engine binary
#    (third-party, NOT redistributable — see the runbook).
# 2. Applies our serving patches (docker/patches/) to the operator's
#    engine python tree: prefill capacity ladder, qsa direct/split launch
#    contract, BF16 vision tower load path, multi-turn cache-continuity render.
# 3. Preflight: pack MTP sha256 check + vision tower presence.
# 4. Hands off: pass the flare run argv after the entrypoint
#    (e.g. `docker run ... --hosts <ip> --port 8000 --tensor-parallel 2 ...`;
#    the flare binary comes first in the exec, do not type "flare" again).
#
# Environment:
#   FLARE_BIN   (optional) path to an existing flare binary. Default scans
#               /opt/flare/flare and ~/.local/lib/flare-agent/flare.
#   ENGINE_SRC  (optional) path to a flare engine python tree
#               (recipes-merged/ + flashinfer/) to patch. Unset = binary-only
#               mode with a warning (capacity ladder + cache fixes not applied).
#   PACK        (optional) the quant pack dir for preflight. Default /opt/pack.
set -euo pipefail

PATCH_DIR="/opt/mistral-flash/patches"
PACK="${PACK:-/opt/pack}"

# --- engine binary ---
FLARE_BIN="${FLARE_BIN:-}"
if [ -z "$FLARE_BIN" ]; then
  for CAND in /opt/flare/flare ~/.local/lib/flare-agent/flare /usr/local/bin/flare; do
    [ -x "$CAND" ] && FLARE_BIN="$CAND" && break
  done
fi
if [ -z "$FLARE_BIN" ] || [ ! -x "$FLARE_BIN" ]; then
  cat <<'MSG'
ERROR: the HyperFlare `flare` engine binary is not redistributable and is not
included in this container. Set FLARE_BIN=/path/to/flare, or mount your
installed binary at /opt/flare/flare. Obtain it through your HyperFlare
distribution channel.
MSG
  exit 78
fi
echo "engine: $FLARE_BIN"
"$FLARE_BIN" --version 2>/dev/null | head -1 || "$FLARE_BIN" --help 2>/dev/null | head -1 || true

# --- apply our patches to the engine's python tree ---
if [ -n "${ENGINE_SRC:-}" ] && [ -d "$ENGINE_SRC" ]; then
  # engine tree layout is upstream-specific; the two patch targets are the
  # recipes package dir and the flashinfer package dir under it.
  RDIR=$(find "$ENGINE_SRC" -maxdepth 3 -type d -name "recipes-merged" 2>/dev/null | head -1)
  FDIR=$(find "$ENGINE_SRC" -maxdepth 4 -type d -name "fi" -path "*flashinfer*" 2>/dev/null | head -1)
  if [ -n "${RDIR:-}" ] || [ -n "${FDIR:-}" ]; then
    echo "applying serving patches to $ENGINE_SRC ..."
    TDIR=$(find "$ENGINE_SRC" -maxdepth 4 -type d -path "*mistral5*" -name assets 2>/dev/null | head -1)
    for P in "$PATCH_DIR"/*.patch; do
      [ -e "$P" ] || continue
      BASE=$(basename "$P")
      if [ "$BASE" = "001-bf16-tower-load-and-ladder.patch" ] && [ -n "${RDIR:-}" ]; then
        RROOT=$(dirname "$RDIR")
        ( cd "$RROOT/hyperflare_recipes/recipes/mistral5" 2>/dev/null && patch --quiet -p1 < "$P" ) && \
          echo "  applied $BASE" || echo "  SKIPPED $BASE (not applicable)"
      elif [ "$BASE" = "t49-prefill-ladder.patch" ] && [ -n "${RDIR:-}" ]; then
        ( cd "$RDIR" && patch --quiet -p1 < "$P" ) && \
          echo "  applied $BASE" || echo "  SKIPPED $BASE (not applicable)"
      elif [ "$BASE" = "t50-qsa-direct-contract.patch" ] && [ -n "${FDIR:-}" ]; then
        ( cd "$FDIR/../../.." && patch --quiet -p1 < "$P" ) && \
          echo "  applied $BASE" || echo "  SKIPPED $BASE (not applicable)"
      else
        echo "  SKIPPED $BASE (no matching target dir)"
      fi
    done
    if [ -n "${TDIR:-}" ] && [ -f "$PATCH_DIR/002-chat-template-multiturn.jinja" ]; then
      cp "$PATCH_DIR/002-chat-template-multiturn.jinja" "$TDIR/chat_template.jinja" && \
        echo "  applied 002-chat-template-multiturn.jinja" || echo "  SKIPPED template swap"
    fi
  else
    echo "WARNING: ENGINE_SRC set but no recipes-merged/ or flashinfer tree found — patches not applied."
  fi
else
  echo "NOTE: ENGINE_SRC not set — patches not applied (binary-only mode)."
  echo "      ENGINE_SRC is required for the capacity ladder + cache continuity fixes;"
  echo "      see runbooks/mistral-flash-422b-vision.md."
fi

# --- pack preflight ---
if [ -f "$PACK/model-mtp.safetensors" ]; then
  H=$(sha256sum "$PACK/model-mtp.safetensors" | awk '{print $1}')
  if [ "$H" != "dce873752f689a5af6b3bc41c4d66daa0c5c4cd4c0703a3bdc71633a35223816" ]; then
    echo "WARNING: pack model-mtp.safetensors sha256 mismatch ($H)."
    echo "         A non-canonical MTP file traps every drafted request —"
    echo "         fetch the canonical publisher file before --mtp-draft-tokens."
  fi
fi
if [ -f "$PACK/vision-tower.safetensors" ]; then
  VT=$(sha256sum "$PACK/vision-tower.safetensors" | awk '{print $1}')
  echo "vision tower present: ${VT:0:16}…"
else
  echo "NOTE: no vision-tower.safetensors — text-only serving. Run graft_vision.py first."
fi

# --- hand off ---
export PYTHONPATH=/opt/mistral-flash/recipes-merged:/opt/mistral-flash/flashinfer${PYTHONPATH:+:$PYTHONPATH}
echo "exec: $FLARE_BIN $*"
exec "$FLARE_BIN" "$@"
