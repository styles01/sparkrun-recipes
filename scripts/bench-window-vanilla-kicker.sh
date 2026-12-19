#!/bin/bash
# Cron kicker — 1214 vanilla arena window (2026-12-18 00:30 ET). Exits fast; real work detached.
setsid nohup bash /Users/clawdio/sparkrun-recipes/scripts/bench-window-1214.sh vanilla \
  > /Users/clawdio/.hermes/profiles/oracle/cache/scratch/goal-battery/bench-windows/kicker-vanilla.out 2>&1 < /dev/null &
echo "1214-vanilla window kicked (detached); watch scratch/goal-battery/bench-windows/"
