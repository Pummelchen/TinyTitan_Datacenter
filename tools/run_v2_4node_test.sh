#!/bin/bash
# Distributed 4-Node TTDD v2 Hardware Test & Benchmark Harness (`node1`–`node4`).
#
# Safety & Invariants:
# 1. NEVER touches, modifies, or promotes `bin/ttdd-test` or `mistral-run/ttdd-test`.
# 2. When `--pause-prod` is passed, cleanly pauses `com.pummelchen.tinytitan-watchdog`,
#    per-node serve agents, and `ttdd serve` across `node1`–`node4` so V2 tests can
#    wire the `4,032.0 MiB` `IOGPU` arena without double-wiring `8 GiB`, and installs
#    an `EXIT` (`INT`/`TERM`/`EXIT`) trap that ALWAYS restores production `TTDD v1`
#    and verifies `http://100.121.201.101:8089/v1/models` returns `200 OK`!
#
# Usage:
#   tools/run_v2_4node_test.sh [--pause-prod] [--node1-only] [--sequential] -- <command-run-on-each-node-in-src-v2>
#
# Within `<command>`, `$TTDD_RANK` is exported as `0` (`node1`), `1` (`node2`), `2` (`node3`), `3` (`node4`).
set -euo pipefail
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

NODES=(node1 node2 node3 node4)
PAUSE_PROD=0
NODE1_ONLY=0
SEQUENTIAL=0
HEALTH_URL="${TTDD_HEALTH_URL:-http://100.121.201.101:8089/health}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pause-prod) PAUSE_PROD=1; shift ;;
    --node1-only) NODE1_ONLY=1; shift ;;
    --sequential) SEQUENTIAL=1; shift ;;
    --) shift; break ;;
    --help|-h)
      echo "Usage: $0 [--pause-prod] [--node1-only] [--sequential] -- <remote-command>"
      exit 0 ;;
    *)
      break ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "error: missing remote command after --" >&2
  exit 64
fi
REMOTE_CMD="$*"

SUDO_PASSWORD="${NODE_PASSWORD:-}"
if [[ -z "$SUDO_PASSWORD" ]] && command -v security >/dev/null 2>&1; then
  SUDO_PASSWORD="$(security find-generic-password -s NODE_PASSWORD -a nodes -w 2>/dev/null || true)"
fi

remote_sudo() {
  local node="$1" command="$2"
  if [[ -n "$SUDO_PASSWORD" ]]; then
    printf '%s\n' "$SUDO_PASSWORD" | ssh -T -o BatchMode=yes -o ConnectTimeout=8 "$node" \
      "sudo -S -p '' /bin/bash -c $(printf '%q' "$command")"
  else
    ssh -T -o BatchMode=yes -o ConnectTimeout=8 "$node" \
      "sudo -n /bin/bash -c $(printf '%q' "$command")"
  fi
}

PROD_WAS_PAUSED=0

restore_prod() {
  local exit_rc=$?
  if [[ "$PROD_WAS_PAUSED" == "1" ]]; then
    echo "[run_v2_4node_test] launching production TTDD v1 ranks 1..3 then 0 simultaneously (wrapping in subshell so SSH never blocks on open FDs!)..."
    local rank user
    for rank in 1 2 3; do
      user="node$((rank + 1))"
      ssh -T -o BatchMode=yes -o ConnectTimeout=8 "$user" \
        "cd /Users/${user}/Downloads/TTDD && ( nohup ./mistral-run/ttdd serve --engine mistral --rank ${rank} --packages /Users/${user}/Downloads/TTDD/models/mistral5nano-fast --port 8089 --timeout 300 >> /tmp/ttdd-watchdog-rank${rank}.log 2>&1 < /dev/null & ) && echo started-rank${rank}" || true
    done
    sleep 1
    ssh -T -o BatchMode=yes -o ConnectTimeout=8 node1 \
      "cd /Users/node1/Downloads/TTDD && ( nohup ./mistral-run/ttdd serve --engine mistral --rank 0 --packages /Users/node1/Downloads/TTDD/models/mistral5nano-fast --port 8089 --timeout 300 >> /tmp/ttdd-watchdog-rank0.log 2>&1 < /dev/null & ) && echo started-rank0" || true

    echo "[run_v2_4node_test] waiting for ${HEALTH_URL} to return 200 OK..."
    local ok=0
    for _ in $(seq 1 45); do
      if ssh -T -o BatchMode=yes -o ConnectTimeout=6 node1 \
        "curl -fsS --noproxy '*' --max-time 3 '$HEALTH_URL' >/dev/null 2>&1"; then
        ok=1
        break
      fi
      sleep 2
    done

    echo "[run_v2_4node_test] re-enabling production TTDD v1 watchdog on node1..."
    ssh -T -o BatchMode=yes -o ConnectTimeout=8 node1 \
      "rm -f ~/Downloads/TTDD/run/ttdd-watchdog.paused /tmp/ttdd-watchdog.lock" || true
    remote_sudo node1 \
      "launchctl bootstrap system /Library/LaunchDaemons/com.pummelchen.tinytitan-watchdog.plist 2>/dev/null || true; launchctl kickstart -k system/com.pummelchen.tinytitan-watchdog 2>/dev/null || true" || true

    if [[ "$ok" == "1" ]]; then
      echo "[run_v2_4node_test] production TTDD v1 healthy at ${HEALTH_URL}"
    else
      echo "[run_v2_4node_test] WARNING: ${HEALTH_URL} did not respond within 90s; watchdog active" >&2
    fi
  fi
  exit "$exit_rc"
}

trap restore_prod EXIT INT TERM

for node in "${NODES[@]}"; do
  ssh -T -o BatchMode=yes -o ConnectTimeout=6 "$node" true
done

if [[ "$PAUSE_PROD" == "1" ]]; then
  echo "[run_v2_4node_test] pausing production TTDD v1 across ${NODES[*]}..."
  PROD_WAS_PAUSED=1
  remote_sudo node1 \
    "touch /Users/node1/Downloads/TTDD/run/ttdd-watchdog.paused 2>/dev/null || true; launchctl bootout system/com.pummelchen.tinytitan-watchdog 2>/dev/null || true; pkill -TERM -f '[t]tdd-watchdog[.]sh' 2>/dev/null || true; rm -rf /tmp/ttdd-watchdog.lock"
  for node in "${NODES[@]}"; do
    remote_sudo "$node" \
      "launchctl bootout system/com.pummelchen.tinytitan-serve-agent 2>/dev/null || true; pkill -TERM -f '[t]tdd-serve-supervisor\\.sh --rank' 2>/dev/null || true; pkill -TERM -f '^\\./(mistral-run|bin)/ttdd serve' 2>/dev/null || true"
  done
  sleep 2
  for node in "${NODES[@]}"; do
    remote_sudo "$node" \
      "pkill -KILL -f '^\\./(mistral-run|bin)/ttdd serve' 2>/dev/null || true"
  done
  sleep 1
fi

run_on_rank() {
  local rank="$1"
  local node="${NODES[$rank]}"
  ssh -T -o BatchMode=yes -o ConnectTimeout=10 "$node" \
    "export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin TTDD_RANK=${rank}; cd ~/Downloads/TTDD/src-v2 2>/dev/null || cd ~/Downloads/TTDD; ${REMOTE_CMD}"
}

if [[ "$NODE1_ONLY" == "1" ]]; then
  echo "=== [rank 0 / node1] ==="
  run_on_rank 0
elif [[ "$SEQUENTIAL" == "1" ]]; then
  for rank in 0 1 2 3; do
    echo "=== [rank ${rank} / ${NODES[$rank]}] ==="
    run_on_rank "$rank"
  done
else
  tmpdir="$(mktemp -d /tmp/ttdd-v2-4node.XXXXXX)"
  declare -a pids=()
  for rank in 0 1 2 3; do
    (
      run_on_rank "$rank" >"${tmpdir}/rank${rank}.log" 2>&1
    ) &
    pids[$rank]=$!
  done
  overall_rc=0
  for rank in 0 1 2 3; do
    if ! wait "${pids[$rank]}"; then
      overall_rc=1
    fi
  done
  for rank in 0 1 2 3; do
    echo "=== [rank ${rank} / ${NODES[$rank]}] ==="
    cat "${tmpdir}/rank${rank}.log"
  done
  rm -rf "$tmpdir"
  exit "$overall_rc"
fi
