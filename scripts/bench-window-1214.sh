#!/bin/bash
# 1214 ARENA WINDOW ORCHESTRATOR (Mac-side) — 2026-12-18/19 12:30am ET windows (owner order).
# Usage: bash bench-window-1214.sh vanilla|ablit
#   vanilla = drain ablit lane, boot 1214-VANILLA, arena-profile bench, restore ABLIT after.
#   ablit   = bench the RUNNING ablit lane directly (no boot if healthy); restore = lane unchanged.
# Laws honored: drain effect-verified, proven-fit KV 1.4G ONLY, heatcap re-apply after boot,
# memguard armed at every boot, bench window ends with ABLIT serving, PW stays Mac-side (stdin only),
# NEVER ask during a window (zero decisions), telegram receipt at completion/failure.
# Receipts: /Users/clawdio/.hermes/profiles/oracle/cache/scratch/goal-battery/bench-windows/ (Mac)
#           + /home/jaita/lane-logs/bench-1214-<mode>/ (spark1)
set -u
MODE="${1:-vannila-dflt}"; MODE="${MODE//[ ]/}"
case "$MODE" in vanilla|ablit) ;; *) echo "usage: bench-window-1214.sh vanilla|ablit"; exit 9;; esac
ENVF=/Users/clawdio/.hermes/.env
S1="jaita@192.168.2.185"; S2IP=10.200.0.2
MACR=/Users/clawdio/.hermes/profiles/oracle/cache/scratch/goal-battery/bench-windows
mkdir -p "$MACR"
STAMP=$(date '+%Y%m%dT%H%M%S')
LOG="$MACR/window-$MODE-$STAMP.log"
exec > >(tee -a "$LOG") 2>&1

PW=$(grep -m1 '^SUDO_PASSWORD=' "$ENVF" | cut -d= -f2 | tr -d '"')
TG=$(grep -m1 '^TELEGRAM_BOT_TOKEN=' "$ENVF" | cut -d= -f2 | tr -d '"')
CHAT=8112145924

tg() { [ -n "$TG" ] && curl -s -m 15 -X POST "https://api.telegram.org/bot$TG/sendMessage" \
        -d chat_id="$CHAT" --data-urlencode "text=$1" >/dev/null 2>&1; }

sshx() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$S1" "$1"; }
ssh2() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$S1" "ssh -o BatchMode=yes -o ConnectTimeout=10 $S2IP \"$1\""; }

echo "== 1214 WINDOW $MODE start $(date '+%F %T %z')"
tg "1214 arena window ($MODE) started — receipts lane-logs/bench-1214-$MODE"

# ---------- 1. pre-state + memguard disarm (by PID, both nodes) + effect-verified drain ----------
pids1=$(sshx 'ps -eo pid,args | awk "/m[g]-arm/ {print \$1}"' | tr '\n' ' ')
[ -n "$pids1" ] && sshx "kill $pids1" 2>/dev/null
pids2=$(ssh2 'ps -eo pid,args | awk "/m[g]-arm/ {print \$1}"' | tr '\n' ' ')
[ -n "$pids2" ] && ssh2 "kill $pids2" 2>/dev/null
echo "memguards disarmed (s1: ${pids1:-none} s2: ${pids2:-none})"
sshx 'docker rm -f dsv41-serve >/dev/null 2>&1; echo s1-rm'
ssh2 'docker rm -f dsv41-serve >/dev/null 2>&1; echo s2-rm'
sleep 5
ct=$(sshx 'docker ps -a --filter name=dsv41-serve --format "{{.Names}}" | wc -l')
ct2=$(ssh2 'docker ps -a --filter name=dsv41-serve --format "{{.Names}}" | wc -l')
echo "containers-remaining s1=$ct s2=$ct2"
if [ "$MODE" = vanilla ]; then
  a1=$(sshx 'awk "/MemAvailable:/{print \$2}" /proc/meminfo'); a2=$(ssh2 'awk "/MemAvailable:/{print \$2}" /proc/meminfo')
  echo "avail s1=${a1}kB s2=${a2}kB (gate 95000000)"
  [ "${a1:-0}" -ge 95000000 ] || { echo DRAIN-GATE-FAIL-s1; tg "1214 window ($MODE) ABORT: drain gate fail s1"; exit 8; }
fi

# ---------- 1.5 SPARK-CLEAR GATE (added 2026-12-19 night: nanbeige + Mistral overlap) ----------
# This window boots dsv41 TP2 = BOTH nodes must be clear. Tonight's neighbors:
# (a) nanbeige FP8 arena bench serving on spark2 — client arena-submit-guarded.py on spark1;
#     watcher marker ~/lane-logs/watch-nanbeige-fp8-012918.done (0 bytes = still running).
# (b) the owner-ordered Mistral/TandemEngine NATIVE lane on spark1:8000 (not a container —
#     the drain above never touches it; stopped explicitly by exact PID from the ss owner).
echo "== spark-clear gate $(date '+%T')"
for i in $(seq 1 240); do
  # BRACKET-TRICK: a plain pattern self-matches the ssh bash -c/cmdline and the gate
  # would never see 'client gone' (proven overnight 12/19→20: the 00:30 window ran into
  # its 120-min defer and benched nothing). pgrep's own self is excluded, but the
  # wrapper shell's cmdline carries the literal pattern text — [e] breaks that match.
  A=$(sshx 'pgrep -f "arena-submit-guard[e]d" | wc -l')
  [ "$A" = "0" ] && break
  [ "$i" = "1" ] && echo "nanbeige bench still on spark2 — waiting (max 120 min)"
  [ "$i" = "240" ] && { echo "SPARK2-CLEAR-TIMEOUT after 120min"; tg "1214 window ($MODE) DEFERRED: nanbeige bench still on spark2 at +120min — not colliding, no boot fired"; exit 8; }
  sleep 30
done
sleep 45  # runner teardown grace (sparkrun tears its cluster down at client exit)
N2=$(ssh2 'docker ps -q | wc -l')
[ "${N2:-1}" != "0" ] && { ssh2 'docker ps -q | xargs -r docker rm -f >/dev/null 2>&1'; sleep 5; echo "spark2 leftover containers removed: $N2"; }
S2=$(ssh2 'curl -s -m 4 http://localhost:8000/v1/models >/dev/null 2>&1 && echo up || echo dark')
[ "$S2" = "dark" ] || { echo "SPARK2-8000-STILL-UP"; tg "1214 window ($MODE) ABORT: spark2:8000 still occupied"; exit 8; }
MP=$(sshx 'ss -ltnp 2>/dev/null | sed -n "s/.*:8000 .*pid=\([0-9]*\).*/\1/p" | head -1')
[ -n "$MP" ] && { sshx "kill $MP"; echo "mistral native lane stopped (exact pid $MP)"; sleep 20; }
UP=$(sshx 'ss -ltn 2>/dev/null | awk "\$4 ~ /:8000\$/" | wc -l')
[ "${UP:-1}" = "0" ] || { echo "SPARK1-8000-STILL-UP"; tg "1214 window ($MODE) ABORT: spark1:8000 still occupied"; exit 8; }
AV=$(sshx 'free | awk "/Mem:/{print \$7}"')
echo "gate passed: spark2 dark, spark1:8000 dark, spark1 avail=${AV}MiB"

# ---------- 2. boot lane ----------
if [ "$MODE" = vanilla ]; then
  # boot55-class vanilla fire, verbatim env from the proven vanilla control (status line 186)
  sshx 'setsid nohup bash -c "cd /home/jaita/dsv41_recipe && \
    export HEAD=10.200.0.1 WORKER=10.200.0.2 \
    MODEL_DIR=/home/jaita/trash/ablit1214-avifenesh-vanilla-assembled-20261217 TEXT_ONLY=0 \
    SPEC='\''{\"method\":\"dspark\",\"num_speculative_tokens\":6,\"draft_parallel_config\":{\"tensor_parallel_size\":2}}'\'' \
    UTIL=0.85 MAX_SEQS=3 KV_BYTES=1400000000 \
    DOCKER_ENV='\''VLLM_EXL3_MOE_SMOE_SHARED=1 VLLM_EXL3_MOE_FUSED=1'\'' \
    IMAGE=dsv41-serve:v52rc-c1214 \
    SERVED='\''dsv41 DeepSeek-4.1-Flash vision'\'' && \
    bash scripts/launch/dsv41_tp2.sh up" > /home/jaita/lane-logs/bench-1214-vanilla-fire.log 2>&1 < /dev/null & echo fired-s1'
  sshx 'setsid nohup bash /tmp/mg-arm-ablitv6.sh vanbench > /dev/null 2>&1 < /dev/null & true'
  ssh2 'setsid nohup bash /tmp/mg-arm-ablitv6.sh vanbench > /dev/null 2>&1 < /dev/null & true'
  echo "memguard vanbench armed both; fired vanilla lane $(date '+%T')"
  READY_EXPECT="boot55-class vanilla (ready ~350-420s)"
elif [ "$MODE" = ablit ]; then
  if sshx 'curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q dsv41'; then
    echo "ablit lane already serving — skip boot (bench in place)"
    sshx 'setsid nohup bash /tmp/mg-arm-ablitv6.sh ablgo1 > /dev/null 2>&1 < /dev/null & true'
    ssh2 'setsid nohup bash /tmp/mg-arm-ablitv6.sh ablgo1 > /dev/null 2>&1 < /dev/null & true'
  else
    echo "ablit lane down — restoring via arm2-fire pattern"
    sshx 'bash /home/jaita/lane-logs/goal-battery/restore-ablit-1214.sh | tail -3'
    sshx 'setsid nohup bash /tmp/mg-arm-ablitv6.sh ablgo1 > /dev/null 2>&1 < /dev/null & true'
    ssh2 'setsid nohup bash /tmp/mg-arm-ablitv6.sh ablgo1 > /dev/null 2>&1 < /dev/null & true'
  fi
fi

# ---------- 3. wait ready ----------
UP=0
for i in $(seq 1 60); do
  sleep 10
  if sshx 'curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q DeepSeek-4.1-Flash' 2>/dev/null; then UP=1; break; fi
done
if [ "$UP" != 1 ]; then
  echo "LANE-NOT-READY after wait"; tg "1214 window ($MODE): lane NOT ready after $(($i*10))s — firing ablit restore now"
  sshx 'bash /home/jaita/lane-logs/goal-battery/restore-ablit-1214.sh >/dev/null 2>&1' || true
  exit 7
fi
echo "lane ready (${READY_EXPECT:-existing lane}) after $((i*10))s"
# live-gen truth check + /v1/models receipt
sshx 'curl -s -m 20 http://127.0.0.1:8000/v1/models; echo; curl -s -m 60 http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"dsv41\",\"max_tokens\":20,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Say WINDOW-READY.\"}]}" | head -c 300' || true

# ---------- 4. heatcap re-apply (boot law; PW Mac-side, stdin-only on box) ----------
hc() { printf '%s\n' "$PW" | sshx "sudo -S -p '' nvidia-smi -lgc 0,2200" >/dev/null 2>&1; echo "hc-s1: $(sshx 'nvidia-smi --query-gpu=clocks.sm --format=csv,noheader')"; ssh2 'nvidia-smi --query-gpu=clocks.sm --format=csv,noheader' | sed "s/^/hc-s2: /"; }
hc

# ---------- 5. bench (detached on spark1, official arena profile, NO upload pre-publish) ----------
sshx "mkdir -p /home/jaita/lane-logs/bench-1214-$MODE"
sshx "setsid nohup env PATH=\$HOME/.local/bin:\$PATH bash -c '~/.local/bin/sparkrun benchmark performance @styles01/deepseek-v41-1017-ablit-tp2 --skip-run --no-stop --profile @official/spark-arena-v2 --output /home/jaita/lane-logs/bench-1214-$MODE/results.yaml -b model=DeepSeek-4.1-Flash' > /home/jaita/lane-logs/bench-1214-$MODE/bench.log 2>&1 < /dev/null & echo bench-fired"
echo "bench fired $(date '+%T'); watcher armed"
tg "1214 window ($MODE): lane up, bench fired (arena profile, upload deferred until HF publish)"

# ---------- 6. watcher (mark-based, never log-silence; 5h cap) ----------
BID=""
for i in $(seq 1 60); do
  sleep 300
  L=$(sshx 'tail -c 2000 /home/jaita/lane-logs/bench-1214-'"$MODE"'/bench.log 2>/dev/null')
  N=$(sshx 'ls /home/jaita/lane-logs/bench-1214-'"$MODE"'/runs/*.json 2>/dev/null | wc -l' 2>/dev/null || sshx 'cat /home/jaita/lane-logs/bench-1214-'"$MODE"'/bench.log | grep -c "task\|cell"' 2>/dev/null)
  echo "watch[$i]: logsize=$(echo "$L" | wc -c) markers-tail=$(echo "$L" | tail -c 160 | tr "\n" " ")"
  if echo "$L" | grep -qE "Benchmark complete|Benchmark incomplete|Error|Stopping inference"; then break; fi
done
sshx 'tail -12 /home/jaita/lane-logs/bench-1214-'"$MODE"'/bench.log' || true

# ---------- 6b. think-OFF top-k twin micro-capture against the live lane (6 min, sequential) ----------
sshx "setsid nohup python3 /tmp/goal-battery/goal_topk_twin.py --side $MODE --root /home/jaita/lane-logs/goal-battery/topk-twins > /home/jaita/lane-logs/goal-battery/topk-twin-$MODE.log 2>&1 < /dev/null & echo twin-fired"
sleep 420
sshx 'tail -2 /home/jaita/lane-logs/goal-battery/topk-twin-'"$MODE"'.log 2>/dev/null || true'

# ---------- 7. restore law: window ends with ABLIT serving ----------
echo "== restore phase $(date '+%T')"
if [ "$MODE" = vanilla ]; then
  pids1=$(sshx 'ps -eo pid,args | awk "/m[g]-arm/ {print \$1}"' | tr '\n' ' '); [ -n "$pids1" ] && sshx "kill $pids1" 2>/dev/null
  pids2=$(ssh2 'ps -eo pid,args | awk "/m[g]-arm/ {print \$1}"' | tr '\n' ' '); [ -n "$pids2" ] && ssh2 "kill $pids2" 2>/dev/null
  sshx 'docker rm -f dsv41-serve >/dev/null 2>&1; echo teardown-s1'
  ssh2 'docker rm -f dsv41-serve >/dev/null 2>&1; echo teardown-s2'
  sleep 5
  # ---------- 7a. PART-2 piggyback (owner order 2026-12-17): medgemma-2 FP8 ladder on the drained GPU ----------
  echo "== part-2: medgemma-2 FP8 ladder $(date '+%T')"
  sshx 'bash /home/jaita/dl_mia/mg2_fp8_ladder.sh'
  tg "1214 window part-2 (medgemma-2 FP8 ladder) finished — receipts lane-logs/mg2-fp8"
  sshx 'bash /home/jaita/lane-logs/goal-battery/restore-ablit-1214.sh | tail -4'
  UP2=0
  for i in $(seq 1 60); do sleep 10; sshx 'curl -s -m 5 http://127.0.0.1:8000/v1/models | grep -q DeepSeek-4.1-Flash' && { UP2=1; break; }; done
  echo "ablit restore ready=$UP2"
  hc
fi
sshx 'setsid nohup bash /tmp/mg-arm-ablitv6.sh ablgo1 > /dev/null 2>&1 < /dev/null & true'
ssh2 'setsid nohup bash /tmp/mg-arm-ablitv6.sh ablgo1 > /dev/null 2>&1 < /dev/null & true'
SUM=$(sshx 'ls -la /home/jaita/lane-logs/bench-1214-'"$MODE"' 2>/dev/null | tail -4; tail -3 /home/jaita/lane-logs/bench-1214-'"$MODE"'/bench.log 2>/dev/null')
tg "1214 arena window ($MODE) COMPLETE: $(echo "$SUM" | tr "\n" " " | head -c 600)"

# ---------- 8. OWNER-ORDER PHASE (2026-12-19 ~21:45 ET, flag-gated): post-window Mistral small ----------
# Owner: "when the bench is done let's serve mistral small though". Fires ONLY if
# /home/jaita/lane-logs/goal-battery/postwindow-mistral.flag exists — tonight's window only.
# Teardown-first (SERVE ORDER LAW), then relight Mistral small from the captured live cmdline.
# End state: spark1 = Mistral small (TandemEngine NemoChonk nano 95B EXL3-3.14), spark2 dark.
if sshx 'test -f /home/jaita/lane-logs/goal-battery/postwindow-mistral.flag'; then
  echo "== postwindow relight (owner order: mistral small) $(date '+%T')"
  sshx 'docker rm -f dsv41-serve >/dev/null 2>&1; echo teardown-s1'
  ssh2 'docker rm -f dsv41-serve >/dev/null 2>&1; echo teardown-s2'
  sleep 10
  sshx 'bash /home/jaita/lane-logs/goal-battery/serve-mistral-nano.sh | tail -2'
  UP2=0
  for i in $(seq 1 60); do
    sleep 10
    if sshx 'curl -s -m 5 http://127.0.0.1:8000/v1/models' 2>/dev/null | grep -q "Mistral 5 Nano"; then UP2=1; break; fi
  done
  M2=$(ssh2 'curl -s -m 4 http://localhost:8000/v1/models >/dev/null 2>&1 && echo up || echo dark')
  echo "mistral relight ready=$UP2 (waited $((i*10))s); spark2 now: $M2"
  tg "Post-window relight: Mistral small (NemoChonk nano 95B EXL3-3.14) on spark1:8000 — $([ "$UP2" = 1 ] && echo SERVING || echo FAILED-TO-COME-UP check lane-logs/mistral-nano-relight.log); spark2 $M2"
  sshx 'rm -f /home/jaita/lane-logs/goal-battery/postwindow-mistral.flag'
fi
echo "== window $MODE done $(date '+%F %T')"
