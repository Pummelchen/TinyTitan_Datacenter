#!/bin/bash
# Gracefully shut down all four TTDD nodes on an explicit user request.
#
# Safety: nothing happens without --yes. Without it this only prints the plan.
# Preflight all nodes and non-interactive sudo before stopping any service.
# Stop the cluster watchdog and serve agents first, optionally drain an active
# request, TERM/KILL the ttdd processes, and issue shutdown -h now to nodes 2-4
# (verifying each command's exit status) before node1.
set -euo pipefail
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Source the optional gitignored cluster.env KEY=VALUE runbook (`NB-86`) WITHOUT
# overriding variables already exported by the caller (env-first precedence,
# strict KEY=VALUE parsing; mirrors tools/verify_nano_lockstep.py and the node
# scripts). Production defaults apply seamlessly when no env file exists.
load_cluster_env_file() {
  local file="$1" line key value
  [[ -r "$file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    [[ "$line" == export\ * ]] && line="${line#export }"
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"
    value="${line#*=}"
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [[ ${#value} -ge 2 && "$value" == \"*\" ]]; then value="${value:1:${#value}-2}"
    elif [[ ${#value} -ge 2 && "$value" == \'*\' ]]; then value="${value:1:${#value}-2}"
    fi
    if [[ -z "${!key+x}" ]]; then
      export "$key=$value"
    fi
  done < "$file"
  return 0
}

for _env_file in "${TTDD_CLUSTER_ENV_FILE:-}" "$ROOT/run/cluster.env" "$ROOT/cluster.env"; do
  if [[ -n "$_env_file" && -r "$_env_file" ]]; then
    load_cluster_env_file "$_env_file"
    break
  fi
done

if [[ -n "${TTDD_SHUTDOWN_NODES:-}" ]]; then
  read -r -a NODES <<<"$TTDD_SHUTDOWN_NODES"
else
  NODES=(node1 node2 node3 node4)
fi
if [[ "${#NODES[@]}" -ne 4 ]]; then
  echo "error: TTDD_SHUTDOWN_NODES must list exactly 4 nodes (got ${#NODES[@]})" >&2
  exit 64
fi
PRIMARY_NODE="${NODES[0]}"
PEER_NODES=("${NODES[@]:1}")
# Watchdog/metrics paths live under the primary node's checkout; overridable for
# non-default topologies (`NB-86`), defaulting to the proven production path.
PRIMARY_ROOT="${TTDD_PRIMARY_ROOT:-/Users/${PRIMARY_NODE}/Downloads/TTDD}"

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

# Non-interactive fail-fast remote sudo (`NB-66`): NEVER fall back to `ssh -t sudo`,
# which hangs non-interactively waiting for a TTY password prompt!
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

if [[ "$YES" != "1" ]]; then
  cat <<PLAN_EOF
REFUSING TO ACT: this script stops TTDD on all four nodes (${NODES[*]}) and shuts them down.
Re-run with --yes only after the user explicitly requests a cluster shutdown.

Planned order:
  1. verify SSH and non-interactive sudo to ${NODES[*]}
  2. stop ${PRIMARY_NODE} watchdog and per-node serve agents (prevent restarts)
  3. optionally drain an active request
  4. TERM/KILL ttdd and ttdd-test serve processes
  5. shutdown -h now on ${PEER_NODES[*]} (checked), then ${PRIMARY_NODE}
PLAN_EOF
  exit 1
fi

echo "[$(date '+%F %T')] preflight: checking SSH and non-interactive sudo on all four nodes"
for node in "${NODES[@]}"; do
  if ! ssh -T -o BatchMode=yes -o ConnectTimeout=6 "$node" true; then
    echo "error: cannot reach $node over SSH; no services stopped" >&2
    exit 1
  fi
  if ! remote_sudo "$node" "true" >/dev/null 2>&1; then
    echo "error: non-interactive sudo failed on $node (configure NODE_PASSWORD/Keychain or NOPASSWD sudo); no services stopped" >&2
    exit 1
  fi
done

echo "[$(date '+%F %T')] stopping the ${PRIMARY_NODE} cluster watchdog"
# NB-66: bracketed `[t]tdd-watchdog[.]sh` pattern — the unbracketed pattern only
# avoided self-matching the remote shell by accident (a literal backslash in the
# command text); the bracket trick makes it structurally self-match-safe.
remote_sudo "$PRIMARY_NODE" \
  "touch $(printf '%q' "$PRIMARY_ROOT/run/ttdd-watchdog.paused") 2>/dev/null || true; launchctl bootout system/com.pummelchen.tinytitan-watchdog 2>/dev/null || true; pkill -TERM -f '[t]tdd-watchdog[.]sh' 2>/dev/null || true"

echo "[$(date '+%F %T')] stopping serve agents so ranks do not relaunch"
for node in "${NODES[@]}"; do
  remote_sudo "$node" \
    "launchctl bootout system/com.pummelchen.tinytitan-serve-agent 2>/dev/null || true; pkill -TERM -f '[t]tdd-serve-supervisor\\.sh --rank' 2>/dev/null || true"
done

if [[ "$DRAIN_SECONDS" -gt 0 ]]; then
  echo "[$(date '+%F %T')] waiting up to ${DRAIN_SECONDS}s for an active TTDD request to finish"
  deadline=$(( $(date +%s) + DRAIN_SECONDS ))
  while [[ $(date +%s) -lt $deadline ]]; do
    metrics="$(ssh -T -o BatchMode=yes "$PRIMARY_NODE" cat "$(printf '%q' "$PRIMARY_ROOT/run/ttdd-rank0.metrics.json")" 2>/dev/null || true)"
    state="$(printf '%s' "$metrics" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("state","missing"))' 2>/dev/null || echo missing)"
    if [[ "$state" != "prefill" && "$state" != "decode" ]]; then
      echo "  active request drained (state=${state:-missing})"
      break
    fi
    sleep 2
  done
fi

echo "[$(date '+%F %T')] stopping ttdd / ttdd-test serve processes on all nodes"
for node in "${NODES[@]}"; do
  remote_sudo "$node" \
    "pkill -TERM -f '^\\./(mistral-run|bin)/ttdd(-test)? serve' 2>/dev/null || true"
done
sleep 2
for node in "${NODES[@]}"; do
  remote_sudo "$node" \
    "pkill -KILL -f '^\\./(mistral-run|bin)/ttdd(-test)? serve' 2>/dev/null || true"
done

echo "[$(date '+%F %T')] shutting down peer nodes (${PEER_NODES[*]})"
declare -a peer_pids=()
for idx in "${!PEER_NODES[@]}"; do
  peer="${PEER_NODES[$idx]}"
  (
    rc=0
    out="$(remote_sudo "$peer" "shutdown -h now" 2>&1)" || rc=$?
    # Note: `shutdown -h now` can legitimately close the SSH connection with exit 255
    # AFTER initiating halt if the kernel tears down sshd immediately; treat 0 as clean
    # and check if `Connection to ... closed` / EOF occurred vs an actual sudo/command error.
    if [[ "$rc" -ne 0 ]]; then
      if [[ "$rc" -eq 255 && ( "$out" == *"closed by remote host"* || "$out" == *"Shared connection"* || -z "$out" ) ]]; then
        exit 0
      fi
      echo "error: shutdown command failed on $peer (rc=$rc): $out" >&2
      exit "$rc"
    fi
  ) &
  peer_pids+=("$!")
done

shutdown_failures=0
for idx in "${!peer_pids[@]}"; do
  if ! wait "${peer_pids[$idx]}"; then
    echo "error: peer shutdown failed for ${PEER_NODES[$idx]}" >&2
    shutdown_failures=$((shutdown_failures + 1))
  fi
done
if (( shutdown_failures > 0 )); then
  echo "error: $shutdown_failures peer node(s) failed to shut down; leaving ${PRIMARY_NODE} up for recovery/inspection" >&2
  exit 1
fi
sleep 1

echo "[$(date '+%F %T')] shutting down ${PRIMARY_NODE}"
primary_rc=0
primary_out="$(remote_sudo "$PRIMARY_NODE" "shutdown -h now" 2>&1)" || primary_rc=$?
if [[ "$primary_rc" -ne 0 ]]; then
  if [[ "$primary_rc" -eq 255 && ( "$primary_out" == *"closed by remote host"* || "$primary_out" == *"Shared connection"* || -z "$primary_out" ) ]]; then
    exit 0
  fi
  echo "error: shutdown command failed on ${PRIMARY_NODE} (rc=$primary_rc): $primary_out" >&2
  exit "$primary_rc"
fi
