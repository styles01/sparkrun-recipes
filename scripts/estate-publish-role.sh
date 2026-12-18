#!/usr/bin/env bash
# estate-publish-role.sh — publish the estate spark-role truth to sparkDash
#
# CALLED BY: /home/jaita/switch-estate.sh (at every completing flip key) and the
# per-lane canonical launchers in /home/jaita/launchers (one publish at start).
# WRITES: /home/jaita/sparkDash/config/estate-mode.json (bind-mounted into the
# sparkDash container at /app/config); the server reads it with a 5s cache and
# merges {estateRole, estateMode} into every spark card payload server-side.
#
# USAGE:
#   estate-publish-role.sh <mode> <spark1-role|-> <spark2-role|-> [--engines <json>|-]
#
#   mode        short lane key as flipped: dsv41 | glm | qwen-fn | media | qwen4-35b |
#               hy4-flash-exl3 | ling-sante31-airvl | nemochonk95 | stopped
#   role "-"    keeps the previously published role for that node (idempotent partial update);
#               empty string clears it.
#   engines     optional JSON map merged into engines ({"spark1": ..., "spark2": ...}), or "-" to keep.
#
# IDEMPOTENT / ATOMIC: writes tmp + rename; an unchanged truth (mode+roles+engines)
# does NOT rewrite the file, so updated_utc only moves when the truth moves.
set -uo pipefail
ESTATE_MODE_FILE="${ESTATE_MODE_FILE:-/home/jaita/sparkDash/config/estate-mode.json}"

usage() { echo "usage: estate-publish-role.sh <mode> <spark1-role|-> <spark2-role|-> [--engines <json>|-]" >&2; exit 1; }

engines_arg="-"
if [ $# -eq 5 ] && [ "$4" = "--engines" ]; then
  engines_arg="$5"
elif [ $# -eq 4 ]; then
  engines_arg="$4"
elif [ $# -ne 3 ]; then
  usage
fi

MODE="${1:-}"
ROLE_S1="${2:-}"
ROLE_S2="${3:-}"

python3 - "$ESTATE_MODE_FILE" "$MODE" "$ROLE_S1" "$ROLE_S2" "$engines_arg" <<'PY'
import datetime
import json
import os
import sys
import tempfile

path, mode, r1, r2, eng = sys.argv[1:6]

prev = {}
if os.path.exists(path):
    try:
        with open(path) as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            prev = loaded
    except Exception:
        prev = {}  # corrupt/unknown file: rewrite from scratch

roles = dict(prev.get("roles") or {})
engines = dict(prev.get("engines") or {})

if r1 != "-":
    roles["spark1"] = r1 or None
if r2 != "-":
    roles["spark2"] = r2 or None
if eng != "-":
    if eng:
        merge = json.loads(eng)
        if not isinstance(merge, dict):
            raise SystemExit("engines must be a JSON object")
        engines.update({k: v for k, v in merge.items()})
    else:
        # empty-string engines arg clears the map
        engines = {}
engines = {k: v for k, v in engines.items() if v}

out = {
    "mode": mode or None,
    "roles": roles,
    "engines": engines,
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}

# Idempotency: same truth -> keep the existing file (updated_utc stays put).
if prev and all(prev.get(k) == out[k] for k in ("mode", "roles", "engines")):
    print(json.dumps(out, indent=2))
    sys.exit(0)

os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
d = os.path.dirname(path) or "."
tmp = os.path.join(d, f".estate-mode.json.tmp-{os.getpid()}")
with open(tmp, "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
os.chmod(tmp, 0o644)
os.replace(tmp, path)  # atomic: readers never see a half-written file
print(json.dumps(out, indent=2))
PY
