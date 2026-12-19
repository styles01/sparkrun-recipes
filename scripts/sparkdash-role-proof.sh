#!/usr/bin/env bash
# ==============================================================================
# sparkdash-role-proof.sh — verify Sparkdash's runtime-derived role vs reality
# ==============================================================================
# STANDING POLICY (owner, 2026-12-18, card t_c30c8d32): Sparkdash derives each
# spark's displayed ROLE from ACTUAL serving state (server RuntimeRole.js):
#   a spark live-serving its OWN engine (different model from the head, or the
#   head not serving)  -> role=standalone, roleSource=runtime-serving, runtimeIndependent=true
#   idle on LLM, or serving the same model as the head (TP2 paired rank) -> worker
#   fail-closed on missing evidence
# After EVERY mode change (lane switch, standalone-load, teardown, restore) the
# control path must READ THIS BACK and assert it matches the engines' real
# /v1/models. A dark dashboard is "policy unverifiable", not satisfied.
#
# CALLED BY: /home/jaita/switch-estate.sh verify() (every completing flip key —
# automatic), and MANUALLY after any launcher fire that bypasses switch-estate.
#
# Exit 0 = all roles agree; exit 1 = dashboard dark or a role mismatch.
# ==============================================================================
set -uo pipefail
SPARKDASH="${SPARKDASH:-http://127.0.0.1:5555}"
WORKER="${WORKER:-10.200.0.2}"

if ! curl -s -m 3 "$SPARKDASH/api/sparks" >/dev/null 2>&1; then
  echo "!! SPARKDASH DARK on :5555 — role policy unverifiable (relight: cd /home/jaita/sparkDash && HOME=/home/jaita BIND_HOST=0.0.0.0 docker compose up -d)"
  exit 1
fi

S1M=$(curl -s -m 3 http://127.0.0.1:8000/v1/models 2>/dev/null)
S2M=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER" "curl -s -m 3 http://127.0.0.1:8000/v1/models" 2>/dev/null)

SPARKDASH="$SPARKDASH" S1M="${S1M:-}" S2M="${S2M:-}" python3 - <<'PY'
import json, os, urllib.request

def models(raw):
    try:
        return sorted(m["id"] for m in json.loads(raw)["data"])
    except Exception:
        return None  # engine dark / not serving HTTP

m1, m2 = models(os.environ.get("S1M", "")), models(os.environ.get("S2M", ""))
dash = os.environ["SPARKDASH"]

def metrics(sid):
    try:
        with urllib.request.urlopen(f"{dash}/api/sparks/{sid}/metrics", timeout=4) as r:
            return json.load(r)
    except Exception:
        return {}

# Expected role re-derived here from the wire (same predicate as RuntimeRole.js):
# spark2 independent  ==  spark2 serves SOMETHING and (head dark or model set differs)
fail = 0
for sid, mine, head in (("spark-001", m1, None), ("larry-spark-2", m2, m1)):
    if mine is None:
        expect = "standalone" if sid == "spark-001" else "worker"  # head standalone even idle; idle spark2 -> worker
    elif sid == "larry-spark-2" and head is not None and set(mine) == set(head):
        expect = "worker"   # same model as the head's = paired serving, not independent
    else:
        expect = "standalone"  # live-serving its own engine (or the head itself)
    mt = metrics(sid)
    role, src = mt.get("role"), mt.get("roleSource")
    ok = role == expect
    fail |= 0 if ok else 1
    print(f"  {sid}: dash role={role!r} roleSource={src!r} indie={mt.get('runtimeIndependent')} "
          f"engine={('+'.join(mine) if mine else 'dark')} | expect {expect} -> "
          f"{'ok' if ok else 'MISMATCH'}")
if m1 is None and m2 is None:
    print("  (no engine serving on either spark — idle estate; expect all-worker/standalone-head)")
raise SystemExit(fail)
PY
