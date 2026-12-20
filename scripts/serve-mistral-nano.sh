#!/bin/bash
# MISTRAL-SMALL RELIGHT — exact cmdline captured 2026-12-19 ~21:45Z from the live lane (pid 849616).
# Owner-ordered post-window resident lane ("when the bench is done let's serve mistral small").
# Teardown of the ablit TP2 lane happens BEFORE this (window phase 8). Gate: spark1 mem
# available >= 90000 MiB (engine runs with mem-peak-gib 78). Log: mistral-nano-relight.log.
set -u
cd /home/jaita/TandemLLM || exit 9
AV=$(free | awk '/Mem:/{print $7}')
if [ "$AV" -lt 90000 ]; then echo "RELIGHT-ABORT: spark1 avail ${AV}MiB < 90000"; exit 8; fi
CMD=$(cat /home/jaita/lane-logs/mistral-nano-cmdline.txt)
setsid nohup $CMD > /home/jaita/lane-logs/mistral-nano-relight.log 2>&1 < /dev/null &
echo "mistral relight fired $(date -u +%FT%TZ) avail=${AV}MiB"
