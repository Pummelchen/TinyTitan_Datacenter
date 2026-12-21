#!/bin/bash
# Gracefully shut down all four TTDD nodes on an explicit user request.
#
# Safety: nothing happens without --yes. Without it this only prints the plan.
# Preflight all nodes before stopping any service. Stop the cluster watchdog
# and serve agents first, optionally drain an active request, TERM the ttdd
# processes, and issue shutdown -h now to nodes 2-4 before node1.
set -u
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

NODES=(node1 node2 node3 node4)
YES=0
DRAIN_SECONDS="${TTDD_SHUTDOWN_DRAIN_SECONDS:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --yes) YES=1 ;;
    --help|-h)
      cat <<'PLAN_EOF'
Usage: tools/shutdown_nodes.sh [--yes] [--drain-seconds N]

  --yes                required to actually stop services and shut down nodes
  --drain-seconds N    wait up to N seconds for an active request before TERM
                       (default 0; env: TTDD_SHUTDOWN_DRAIN_SECONDS)
PLAN_EOF
      exit 0 ;;
    --drain-seconds)
      [[ $# -ge 2 ]] || { echo "missing value for --drain-seconds" >&2; exit 64; }
      DRAIN_SECONDS="$2"
      shift ;;
    *)
      echo "unknown option: $1" >&2
      exit 64 ;;
  esac
  shift
done
if ! [[ "$DRAIN_SECONDS" =~ ^[0-9]+$ ]]; then
  echo "error: --drain-seconds must be a non-negative integer" >&2
  exit 64
fi

SUDO_PASSWORD="${NODE_PASSWORD:-}"
if [[ -z "$SUDO_PASSWORD" ]] && command -v security >/dev/null 2>&1; then
  SUDO_PASSWORD="$(security find-generic-password -s NODE_PASSWORD -a nodes -w 2>/dev/null || true)"
fi

remote_sudo() {
  local node="$1" command="$2"
  if [[ -n "$SUDO_PASSWORD" ]]; then
    printf '%s\n' "$SUDO_PASSWORD" | ssh -T -o BatchMode=yes "$node" \
      "sudo -S -p '' /bin/bash -c $(printf '%q' "$command")"
  else
    ssh -t "$node" "sudo /bin/bash -c $(printf '%q' "$command")"
  fi
}

if [[ "$YES" != "1" ]]; then
  cat <<'PLAN_EOF'
REFUSING TO ACT: this script stops TTDD on all four nodes and shuts them down.
Re-run with --yes only after the user explicitly requests a cluster shutdown.

Planned order:
  1. verify SSH to node1-node4
  2. stop node1 watchdog and per-node serve agents (prevent restarts)
  3. optionally drain an active request
  4. TERM/KILL ttdd serve processes
  5. shutdown -h now on node2, node3, node4, then node1
PLAN_EOF
  exit 1
fi

echo "[$(date '+%F %T')] preflight: checking SSH to all four nodes"
for node in "${NODES[@]}"; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=6 "$node" true; then
    echo "error: cannot reach $node; no services stopped" >&2
    exit 1
  fi
done

echo "[$(date '+%F %T')] stopping the node1 cluster watchdog"
remote_sudo node1 "launchctl bootout system/com.pummelchen.tinytitan-watchdog 2>/dev/null || true"

echo "[$(date '+%F %T')] stopping serve agents so ranks do not relaunch"
for node in "${NODES[@]}"; do
  remote_sudo "$node" "launchctl bootout system/com.pummelchen.tinytitan-serve-agent 2>/dev/null || true; pkill -TERM -f 'ttdd-serve-supervisor.sh --rank' 2>/dev/null || true"
done

if [[ "$DRAIN_SECONDS" -gt 0 ]]; then
  echo "[$(date '+%F %T')] waiting up to ${DRAIN_SECONDS}s for an active TTDD request to finish"
  deadline=$(( $(date +%s) + DRAIN_SECONDS ))
  while [[ $(date +%s) -lt $deadline ]]; do
    metrics="$(ssh -o BatchMode=yes node1 cat /Users/node1/Downloads/TTDD/run/ttdd-rank0.metrics.json 2>/dev/null || true)"
    state="$(printf '%s' "$metrics" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("state","missing"))' 2>/dev/null || echo missing)"
    if [[ "$state" != "prefill" && "$state" != "decode" ]]; then
      echo "  active request drained (state=${state:-missing})"
      break
    fi
    sleep 2
  done
fi

echo "[$(date '+%F %T')] stopping ttdd serve processes on all nodes"
for node in "${NODES[@]}"; do
  remote_sudo "$node" "pkill -TERM -f '^\\./mistral-run/ttdd serve' 2>/dev/null || true; pkill -TERM -f '^\\./bin/ttdd serve' 2>/dev/null || true"
done
sleep 2
for node in "${NODES[@]}"; do
  remote_sudo "$node" "pkill -KILL -f '^\\./mistral-run/ttdd serve' 2>/dev/null || true; pkill -KILL -f '^\\./bin/ttdd serve' 2>/dev/null || true"
done

echo "[$(date '+%F %T')] shutting down nodes 2-4"
for node in node2 node3 node4; do
  remote_sudo "$node" "shutdown -h now" >/dev/null 2>&1 &
done
wait || true
sleep 1

echo "[$(date '+%F %T')] shutting down node1"
remote_sudo node1 "shutdown -h now"
