#!/usr/bin/env bash
# PREFLIGHT-SPARKLANE.sh — mechanical pre-flight ritual for spark lane ops. (Oracle-owned, v2)
# Boring-check gate: run BEFORE any boot/serve/launcher change on spark1/spark2.
# Exit 0 = clear; exit 1 = at least one FAIL. WARN lines never block.
# Run from mini:  ./PREFLIGHT-SPARKLANE.sh [spark1|spark2|both|<ip>] [path-under-serve-root]
# Env: PORTS (default "8000 8001 8020 8030 25000"), CONTAINER, VENV_PATH, HEAD_IP (default 192.168.2.185),
#      GPU_STRICT=1 (turn lingering-GPU WARN into FAIL)
# Causal list (every check maps to a real fleet failure):
#   disk-full (spark2 100% root, Dec 14) | missing NFS export (Dec 14) |
#   stale port listener (sparkDash :8000, Dec 3) | wrong-venv lazy-load (Dec 12-13) |
#   wedged sshd (Dec 14/15) | container name collision | GPU procs lingering | host crash-loop under load storm
set -u
ARG1="${1:-both}"
SERVE_PATH="${2:-}"
PORTS_LIST="${PORTS:-8000 8001 8020 8030 25000}"
HEAD_IP="${HEAD_IP:-192.168.2.185}"
VENV_PATH="${VENV_PATH:-}"
CONTAINER="${CONTAINER:-}"

hosts_list() {
  case "$ARG1" in
    spark1) echo "192.168.2.185";;
    spark2) echo "192.168.2.14";;
    both)   echo "192.168.2.185 192.168.2.14";;
    *)      echo "$ARG1";;   # raw ip passthrough
  esac
}

sh_() { ssh -o BatchMode=yes -o ConnectTimeout=10 "jaita@$1" "$2" 2>/dev/null; }

FAIL=0
fail()   { echo "FAIL  [$1] $2"; FAIL=1; }
pass()   { echo "PASS  [$1] $2"; }
warn()   { echo "WARN  [$1] $2"; }

check_ssd() {   # host
  local h="$1" rd
  rd=$(sh_ "$h" "df -BG --output=avail / /home 2>/dev/null | tail -2 | tr -d ' G'" | tr '\n' ' ')
  local root_free home_free
  root_free=$(echo "$rd" | awk '{print $1}')
  home_free=$(echo "$rd" | awk '{print $2}')
  case "${root_free:-0}" in ''|*[!0-9]*) root_free=0;; esac
  case "${home_free:-0}" in ''|*[!0-9]*) home_free=0;; esac
  if [ "${root_free:-0}" -lt 10 ]; then fail "$h" "root free=${root_free}G < 10G (spark2 hit 100% Dec 14)"; else pass "$h" "root free=${root_free}G"; fi
  if [ "${home_free:-0}" -lt 10 ]; then fail "$h" "/home free=${home_free}G < 10G"; else pass "$h" "/home free=${home_free}G"; fi
  if [ -n "$SERVE_PATH" ]; then
    if sh_ "$h" "test -e '$SERVE_PATH'"; then pass "$h" "serve path exists: $SERVE_PATH"
    else fail "$h" "serve path missing: $SERVE_PATH"; fi
  fi
}

check_sshd_banner() {  # host — sshd must greet within 10s (wedged = no banner)
  local h="$1" b
  b=$(sh_ "$h" "echo | nc -w 8 localhost 22 2>/dev/null | head -c 20")
  [ -n "$b" ] && pass "$h" "sshd banner ok" || fail "$h" "sshd sent no banner in 12s (wedged / load storm)"
}

check_gpu() {   # host
  local h="$1" g
  g=$(sh_ "$h" "nvidia-smi --query-compute-apps=pid,name,used_memory --format='csv,noheader'" | grep -v '^\s*$' || true)
  if [ -z "$g" ]; then pass "$h" "GPUs clear of compute procs"
  else
    if [ "${GPU_STRICT:-0}" = "1" ]; then fail "$h" "GPUs occupied — teardown/confirm first:"; else warn "$h" "GPU compute procs alive:"; fi
    echo "$g" | sed 's/^/        /'
  fi
}

check_ports() {  # host
  local h="$1" claimed="" p
  for p in $PORTS_LIST; do
    if sh_ "$h" "ss -tln | awk '{print \\\$4}' | grep -qE ':${p}\$'"; then claimed="$claimed $p"; fi
  done
  if [ -n "$claimed" ]; then warn "$h" "ports already listening:$claimed (stale teardown? stale listener died Dec 3)"
  else pass "$h" "target ports free ($PORTS_LIST)"; fi
}

check_nfs_export() {  # host — only meaningful on the serving head (ranks read via NFS)
  local h="$1"
  [ -n "$SERVE_PATH" ] || return 0
  [ "$h" = "$HEAD_IP" ] || { pass "$h" "nfs export n/a (non-head rank, local+symlink layout)"; return 0; }
  if sh_ "$h" "showmount -e localhost" | grep -Fq "$SERVE_PATH"; then
    pass "$h" "NFS export covers $SERVE_PATH"
  else fail "$h" "no NFS export for $SERVE_PATH (worker rank cannot reach the pack; Dec 14 failure)"
  fi
}

check_venv() {  # host
  local h="$1"
  [ -n "$VENV_PATH" ] || return 0
  if sh_ "$h" "test -e '$VENV_PATH' && test -x '$VENV_PATH/bin/python'"; then
    pass "$h" "venv pin exists+executable: $VENV_PATH"
  else fail "$h" "venv pin missing/not executable: $VENV_PATH (lazy-load onto wrong env class)"
  fi
}

check_container() {  # host
  local h="$1"
  [ -n "$CONTAINER" ] || return 0
  if sh_ "$h" "docker ps -a --format '{{.Names}}'" | grep -qx "$CONTAINER"; then
    fail "$h" "container name '$CONTAINER' already exists — teardown or rename first"
  else pass "$h" "container name '$CONTAINER' free"
  fi
}

for h in $(hosts_list); do
  echo "--- spark $h ---"
  if ! sh_ "$h" true; then
    fail "$h" "host unreachable via BatchMode ssh (is it up? is its sshd wedged? MINI-KEY issue?)"
    continue
  fi
  pass "$h" "ssh reachable (BatchMode)"
  check_ssd "$h"
  check_sshd_banner "$h"
  check_gpu "$h"
  check_ports "$h"
  check_nfs_export "$h"
  check_venv "$h"
  check_container "$h"
done
echo "=== PREFLIGHT RESULT: $([ "$FAIL" = 0 ] && echo CLEAR || echo BLOCKED) ==="
exit $FAIL
