#!/usr/bin/env bash
set -euo pipefail

ROUNDS="${ROUNDS:-20}"
PAYLOAD_BYTES="${PAYLOAD_BYTES:-10240}"
WARMUP="${WARMUP:-3}"
TIMEOUT="${TIMEOUT:-10}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/benchmark-results/tb4net}"
mkdir -p "$RESULT_ROOT"
SSH_OPTIONS=(-o ConnectTimeout=8 -o BatchMode=yes -o ServerAliveInterval=3 -o ServerAliveCountMax=3)

pids=()
for rank in 0 1 2 3; do
  node="node$((rank + 1))"
  remote="/Users/$node/Downloads/TTDD"
  ssh "${SSH_OPTIONS[@]}" "$node@$node.local" "
    if pgrep -x ttdd >/dev/null; then
      echo 'ttdd already running' >&2
      exit 1
    fi
    '$remote/bin/ttdd' tb4-check --rank '$rank'
  " > "$RESULT_ROOT/rank$rank.log" 2>&1 &
  pids+=("$!")
done
ready=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    ready=1
  fi
done
if [[ "$ready" -ne 0 ]]; then
  for rank in 0 1 2 3; do
    printf '\n== readiness rank %d ==\n' "$rank"
    cat "$RESULT_ROOT/rank$rank.log"
  done
  exit 1
fi

pids=()
for rank in 0 1 2 3; do
  node="node$((rank + 1))"
  remote="/Users/$node/Downloads/TTDD"
  ssh "${SSH_OPTIONS[@]}" "$node@$node.local" "
    set -e
    mkdir -p '$remote/benchmark-results'
    '$remote/bin/ttdd' bench-ring \
      --rank '$rank' --rounds '$ROUNDS' --payload-bytes '$PAYLOAD_BYTES' \
      --warmup '$WARMUP' --timeout '$TIMEOUT' \
      > '$remote/benchmark-results/tb4net-rank$rank.json'
    cat '$remote/benchmark-results/tb4net-rank$rank.json'
  " >> "$RESULT_ROOT/rank$rank.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
for rank in 0 1 2 3; do
  printf '\n== rank %d ==\n' "$rank"
  cat "$RESULT_ROOT/rank$rank.log"
done
exit "$status"
