#!/bin/bash
# Cron kicker — 1214 ablit arena window (2026-12-19 00:30 ET). Exits fast; real work detached.
setsid nohup bash /Users/clawdio/sparkrun-recipes/scripts/bench-window-1214.sh ablit \
  > /Users/clawdio/.hermes/profiles/oracle/cache/scratch/goal-battery/bench-windows/kicker-ablit.out 2>&1 < /dev/null &
echo "1214-ablit window kicked (detached); watch scratch/goal-battery/bench-windows/"
