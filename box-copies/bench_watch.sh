#!/bin/bash
# bench_watch.sh v2 — report a sparkrun arena bench's REAL outcome.
#
# v1 BUG (2026-12-05): it grepped the WHOLE log for "Error: " and fired a false
# DONE after 5 of 28 cells while the run was still going. Never scan the log
# history for failure - only the last lines, and only trust terminal markers.
set -u
LOG=${1:?usage: bench_watch.sh <bench-log>}
OUT=$HOME/lane-logs/watch-$(basename "$LOG" .log).done
: > "$OUT"
start=$(date +%s)
rows() { grep -cE '^\s*[0-9]+\s+[0-9]+\s+[0-9]' "$LOG" 2>/dev/null || echo 0; }

while true; do
  # SUCCESS: the runner prints these once, at the very end.
  if grep -qE 'Results uploaded successfully|Benchmark complete' "$LOG" 2>/dev/null; then
    sub=$(grep -oE 'submission: sub[0-9]+' "$LOG" | tail -1)
    { echo "DONE after $(( $(date +%s) - start ))s"
      echo "ROWS $(rows)"
      echo "SUB ${sub:-none}"
      echo "TAIL:"; tail -6 "$LOG" | tr -d '\033'; } > "$OUT"
    exit 0
  fi
  # HARD FAILURE: only markers in the LAST 15 lines (a launch abort prints once, at the end).
  if tail -15 "$LOG" 2>/dev/null | grep -qE 'inference launch failed|Model distribution failed|Benchmark incomplete'; then
    if ! pgrep -f "sparkrun arena benchmark run|arena-submit-guarded.py" >/dev/null 2>&1; then
      { echo "FAILED after $(( $(date +%s) - start ))s"
        echo "ROWS $(rows)"
        tail -10 "$LOG" | tr -d '\033'; } > "$OUT"
      exit 1
    fi
  fi
  # CLIENT GONE with no marker = died. Give it a grace period first.
  if ! pgrep -f "sparkrun arena benchmark run|arena-submit-guarded.py" >/dev/null 2>&1 && [ $(( $(date +%s) - start )) -gt 180 ]; then
    { echo "DIED after $(( $(date +%s) - start ))s - client gone, no completion marker"
      echo "ROWS $(rows)"
      tail -8 "$LOG" 2>/dev/null | tr -d '\033'; } > "$OUT"
    exit 1
  fi
  sleep 20
done
