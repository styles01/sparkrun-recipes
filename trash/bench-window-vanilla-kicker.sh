#!/bin/bash
# Cron kicker — 1214 vanilla arena window (2026-12-18 00:30 ET).
# v3 (2026-12-21): mirror of the ablit kicker's hardening — self-verify side effect,
# macOS has no setsid, scheduler prunes scratch dirs. Failures exit 1 -> cron ERROR alert.
WINDOW=vanilla
DIR=/Users/clawdio/.hermes/profiles/oracle/cache/scratch/goal-battery/bench-windows
mkdir -p "$DIR"
OUT="$DIR/kicker-$WINDOW.out"
nohup bash /Users/clawdio/sparkrun-recipes/scripts/bench-window-1214.sh "$WINDOW" \
  > "$OUT" 2>&1 < /dev/null &
KICKER_PID=$!
sleep 8
if ! kill -0 "$KICKER_PID" 2>/dev/null && ! pgrep -f "bench-window-1214.sh $WINDOW" >/dev/null 2>&1; then
  echo "FAIL: 1214-$WINDOW orchestrator is not running after kick. kicker output:"
  tail -3 "$OUT"
  exit 1
fi
LOG="$(ls -t "$DIR"/window-$WINDOW-*.log 2>/dev/null | head -1)"
if [ -z "$LOG" ]; then
  echo "FAIL: 1214-$WINDOW kicked but no window log was created within 8s. kicker output:"
  tail -3 "$OUT"
  exit 1
fi
sleep 3
if ! grep -q "1214 WINDOW $WINDOW start" "$LOG" 2>/dev/null; then
  echo "FAIL: 1214-$WINDOW window log missing its start banner. log: $LOG"
  tail -3 "$LOG"
  exit 1
fi
echo "1214-$WINDOW window RUNNING: $LOG"
exit 0
