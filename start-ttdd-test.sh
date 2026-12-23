#!/bin/bash
# Emergency launcher for the preserved known-good ttdd-test binary.
#
# Run on node1:  ~/Downloads/TTDD/start-ttdd-test.sh [--dry-run]
#
# This script deliberately pauses the production watchdog, stops the current
# ttdd ranks on all four nodes, and starts ./mistral-run/ttdd-test on ranks 0-3
# on port 8089. It never modifies bin/ttdd-test or mistral-run/ttdd-test.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PACKAGES="/Users/node1/Downloads/TTDD/models/mistral5nano-fast"
PORT="${TTDD_TEST_PORT:-8089}"
TIMEOUT="${TTDD_TEST_TIMEOUT:-300}"
HEALTH_HOST="${TTDD_TEST_HEALTH_HOST:-100.121.201.101}"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/v1/models"
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
elif [[ -n "${1:-}" ]]; then
  echo "usage: $0 [--dry-run]" >&2
  exit 64
fi

SSH_OPTS=(
  -F /dev/null -T
  -o BatchMode=yes
  -o ConnectTimeout=6
  -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile=/Users/node1/.ssh/known_hosts
  -o IdentitiesOnly=yes
  -o LogLevel=ERROR
  -i /Users/node1/.ssh/id_ed25519
)
HOSTS=( "" "node2@10.44.12.2" "node3@10.44.23.2" "node4@10.44.41.2" )
USERS=( "node1" "node2" "node3" "node4" )

log() {
  printf '[start-ttdd-test] %s\n' "$*"
}

run_rank() {
  local rank="$1" command="$2"
  if [[ "$rank" == "0" ]]; then
    bash -c "$command"
  else
    "${SSH_OPTS[@]}" "${HOSTS[$rank]}" "$command"
  fi
}

stop_patterns=(
  '^\./mistral-run/ttdd serve'
  '^\./bin/ttdd serve'
  '^\./mistral-run/ttdd-test serve'
  '^\./bin/ttdd-test serve'
)

if [[ "$DRY_RUN" == "1" ]]; then
  log "dry-run: would pause com.pummelchen.tinytitan-watchdog on node1"
  log "dry-run: would stop existing ttdd/ttdd-test ranks on node1-node4"
  log "dry-run: would start mistral-run/ttdd-test ranks 1-3 then 0 on port ${PORT}"
  log "dry-run: would probe ${HEALTH_URL}"
  exit 0
fi

if [[ "$(id -u)" -ne 0 ]]; then
  if ! sudo -v; then
    echo "error: sudo authentication failed" >&2
    exit 1
  fi
  SUDO=( sudo -n )
else
  SUDO=()
fi

log "pausing production watchdog on node1"
"${SUDO[@]}" launchctl bootout system/com.pummelchen.tinytitan-watchdog 2>/dev/null || true
pkill -TERM -f 'ttdd-watchdog\.sh' 2>/dev/null || true
rm -rf /tmp/ttdd-watchdog.lock

for rank in 0 1 2 3; do
  for pattern in "${stop_patterns[@]}"; do
    run_rank "$rank" "pkill -TERM -f '$pattern' 2>/dev/null || true" || true
  done
done
sleep 2
for rank in 0 1 2 3; do
  for pattern in "${stop_patterns[@]}"; do
    run_rank "$rank" "pkill -KILL -f '$pattern' 2>/dev/null || true" || true
  done
done
sleep 1

for rank in 0 1 2 3; do
  node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
  packages="/Users/${USERS[$rank]}/Downloads/TTDD/models/mistral5nano-fast"
  binary="$node_root/mistral-run/ttdd-test"
  log "checking rank $rank ttdd-test at $binary"
  run_rank "$rank" "test -x '$binary' && test -d '$packages/node$((rank + 1))'" || {
    echo "error: ttdd-test binary or model shard missing for rank $rank" >&2
    exit 1
  }
done

start_rank() {
  local rank="$1"
  local node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
  local packages="/Users/${USERS[$rank]}/Downloads/TTDD/models/mistral5nano-fast"
  local logfile="/tmp/ttdd-emergency-rank${rank}.log"
  local command
  command="cd '$node_root' && ( nohup ./mistral-run/ttdd-test serve --engine mistral --rank $rank --packages '$packages' --port $PORT --timeout $TIMEOUT >> '$logfile' 2>&1 < /dev/null & echo \$! > /tmp/ttdd-emergency-rank${rank}.pid ) && echo started-rank$rank"
  log "starting rank $rank with mistral-run/ttdd-test"
  run_rank "$rank" "$command"
}

for rank in 1 2 3; do
  start_rank "$rank"
done
sleep 1
start_rank 0

log "waiting up to 180 s for ttdd-test health at ${HEALTH_URL}"
healthy=0
for _ in $(seq 1 90); do
  if curl -fsS --noproxy '*' --max-time 3 "$HEALTH_URL" >/dev/null 2>&1; then
    healthy=1
    break
  fi
  sleep 2
done

if [[ "$healthy" != "1" ]]; then
  echo "error: ttdd-test did not become healthy at ${HEALTH_URL}" >&2
  for rank in 0 1 2 3; do
    echo "--- rank $rank log ---" >&2
    run_rank "$rank" "tail -n 20 /tmp/ttdd-emergency-rank${rank}.log 2>/dev/null || true" >&2 || true
  done
  exit 1
fi

log "ttdd-test is healthy at ${HEALTH_URL}"
for rank in 0 1 2 3; do
  run_rank "$rank" "printf 'rank $rank pid: '; cat /tmp/ttdd-emergency-rank${rank}.pid 2>/dev/null || true; printf 'rank $rank process: '; pgrep -fl '^\./mistral-run/ttdd-test serve' | head -1 || true"
done
log "production watchdog remains paused while ttdd-test runs"
