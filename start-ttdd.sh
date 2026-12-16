#!/bin/bash
# Start the TTDD server/worker for this Mac mini.
# Rank is derived from the fixed Thunderbolt/Wi-Fi address, not the hostname.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/bin/ttdd"
MONITOR_BIN="$ROOT/bin/ttdd-monitor"
PACKAGES="$ROOT/models/qwen38-flash-next-hybrid"
CACHE_CAPACITY="${TTDD_CACHE_CAPACITY:-3392}"
PORT="${TTDD_PORT:-8080}"
LOG_DIR="$ROOT/logs"
BIND_HOST="${TTDD_BIND_HOST:-127.0.0.1}"
STARTUP_GRACE="${TTDD_STARTUP_GRACE_SECONDS:-2}"

if [[ ! "$STARTUP_GRACE" =~ ^[0-9]+$ ]]; then
  echo "error: TTDD_STARTUP_GRACE_SECONDS must be a non-negative integer" >&2
  exit 1
fi

# The API has no authentication or TLS. Avoid exposing it on a LAN interface
# unless the operator explicitly opts in for a trusted network.
if [[ "$BIND_HOST" != "127.0.0.1" && "${TTDD_ALLOW_INSECURE_NETWORK:-0}" != "1" ]]; then
  echo "error: refusing unauthenticated bind on non-loopback host $BIND_HOST; set TTDD_ALLOW_INSECURE_NETWORK=1 for a trusted network" >&2
  exit 1
fi

rank=""
if [[ -n "${TTDD_RANK:-}" ]]; then
  case "$TTDD_RANK" in
    0|1|2|3) rank="$TTDD_RANK" ;;
    *) echo "error: TTDD_RANK must be 0, 1, 2 or 3" >&2; exit 1 ;;
  esac
fi
wifi_ip="$(ipconfig getifaddr en1 2>/dev/null || true)"
if [[ -z "$rank" ]]; then
  case "$wifi_ip" in
    10.43.1.103) rank=0 ;;
    10.43.1.178) rank=1 ;;
    10.43.0.41)  rank=2 ;;
    10.43.0.130) rank=3 ;;
  esac
fi

if [[ -z "$rank" ]]; then
  for iface in en2 en3; do
    ip="$(ifconfig "$iface" 2>/dev/null | awk '/inet /{print $2; exit}')"
    case "$ip" in
      10.44.12.1|10.44.41.1) rank=0 ;;
      10.44.12.2|10.44.23.1) rank=1 ;;
      10.44.23.2|10.44.34.1) rank=2 ;;
      10.44.34.2|10.44.41.2) rank=3 ;;
    esac
    [[ -n "$rank" ]] && break
  done
fi

if [[ -z "$rank" ]]; then
  case "$(hostname -s | tr '[:upper:]' '[:lower:]')" in
    node1) rank=0 ;;
    node2) rank=1 ;;
    node3) rank=2 ;;
    node4) rank=3 ;;
  esac
fi

if [[ -z "$rank" ]]; then
  echo "error: cannot determine TTDD rank (hostname=$(hostname -s), en1=${wifi_ip:-unknown})" >&2
  exit 1
fi

MONITOR_AGENT_LABEL="com.pummelchen.tinytitan-monitor-agent"
MONITOR_AGENT_DAEMON_MANAGED=0
if [[ "$rank" != "0" ]] && /bin/launchctl print "system/$MONITOR_AGENT_LABEL" >/dev/null 2>&1; then
  MONITOR_AGENT_DAEMON_MANAGED=1
fi

LOG="$LOG_DIR/ttdd-rank${rank}.log"
PIDFILE="$LOG_DIR/ttdd-rank${rank}.pid"
AGENT_LOG="$LOG_DIR/ttdd-monitor-agent-rank${rank}.log"
AGENT_PIDFILE="$LOG_DIR/ttdd-monitor-agent-rank${rank}.pid"
mkdir -p "$LOG_DIR"

if [[ ! -x "$BIN" ]]; then
  echo "error: TTDD binary not executable: $BIN" >&2
  exit 1
fi
if [[ ! -d "$PACKAGES/node$((rank + 1))" ]]; then
  echo "error: model package missing: $PACKAGES/node$((rank + 1))" >&2
  exit 1
fi

stop_existing() {
  local -a candidates=()
  local -a pids=()
  local candidate pid cmd
  if [[ -f "$PIDFILE" ]]; then
    candidate="$(tr -dc '0-9' < "$PIDFILE" 2>/dev/null || true)"
    if [[ -n "$candidate" ]]; then
      candidates+=("$candidate")
    fi
  fi
  while IFS= read -r candidate; do
    if [[ "$candidate" =~ ^[0-9]+$ ]]; then
      candidates+=("$candidate")
    fi
  done < <(pgrep -x "$(basename "$BIN")" 2>/dev/null || true)
  if [[ ${#candidates[@]} -eq 0 ]]; then
    echo "no running TTDD rank $rank"
    return
  fi

  while IFS= read -r candidate; do
    [[ -n "$candidate" ]] || continue
    cmd="$(ps -p "$candidate" -o command= 2>/dev/null || true)"
    case "$cmd" in
      *"ttdd serve --rank $rank "*) pids+=("$candidate") ;;
      "") ;;
      *) echo "ignoring unrelated process $candidate: $cmd" >&2 ;;
    esac
  done < <(printf '%s\n' "${candidates[@]}" | sort -u)

  if [[ ${#pids[@]} -eq 0 ]]; then
    echo "no running TTDD rank $rank"
    return
  fi

  echo "stopping TTDD rank $rank: ${pids[*]}"
  kill -TERM "${pids[@]}" 2>/dev/null || true
  for _ in {1..20}; do
    local -a alive=()
    for pid in "${pids[@]}"; do
      kill -0 "$pid" 2>/dev/null && alive+=("$pid")
    done
    [[ ${#alive[@]} -eq 0 ]] && return
    sleep 0.5
  done

  echo "forcing TTDD rank $rank to stop"
  kill -KILL "${alive[@]}" 2>/dev/null || true
  sleep 0.5
}

stop_existing_agent() {
  local -a candidates=()
  local -a pids=()
  local candidate command
  if [[ -f "$AGENT_PIDFILE" ]]; then
    candidate="$(tr -dc '0-9' < "$AGENT_PIDFILE" 2>/dev/null || true)"
    if [[ -n "$candidate" ]]; then
      candidates+=("$candidate")
    fi
  fi
  while IFS= read -r candidate; do
    if [[ "$candidate" =~ ^[0-9]+$ ]]; then
      candidates+=("$candidate")
    fi
  done < <(pgrep -f "ttdd-monitor --agent --rank $rank" 2>/dev/null || true)
  if [[ ${#candidates[@]} -eq 0 ]]; then
    rm -f "$AGENT_PIDFILE"
    return 0
  fi
  while IFS= read -r candidate; do
    [[ -n "$candidate" ]] || continue
    command="$(ps -p "$candidate" -o command= 2>/dev/null || true)"
    case "$command" in
      *"ttdd-monitor --agent --rank $rank"*) pids+=("$candidate") ;;
      "") ;;
    esac
  done < <(printf '%s\n' "${candidates[@]}" | sort -u)
  if [[ ${#pids[@]} -gt 0 ]]; then
    echo "stopping TTDD telemetry agent rank $rank: ${pids[*]}"
    kill -TERM "${pids[@]}" 2>/dev/null || true
    for _ in {1..20}; do
      local -a alive=()
      for candidate in "${pids[@]}"; do
        kill -0 "$candidate" 2>/dev/null && alive+=("$candidate")
      done
      [[ ${#alive[@]} -eq 0 ]] && break
      sleep 0.1
    done
    if [[ ${#alive[@]} -gt 0 ]]; then
      kill -KILL "${alive[@]}" 2>/dev/null || true
    fi
  fi
  rm -f "$AGENT_PIDFILE"
}

stop_existing
if [[ "$MONITOR_AGENT_DAEMON_MANAGED" -eq 0 ]]; then
  stop_existing_agent
fi

rm -f "$PIDFILE"
: > "$LOG"

cd "$ROOT"
nohup "$BIN" serve \
  --rank "$rank" \
  --packages "$PACKAGES" \
  --host "$BIND_HOST" \
  --port "$PORT" \
  --cache-capacity "$CACHE_CAPACITY" \
  >> "$LOG" 2>&1 &
pid=$!
echo "$pid" > "$PIDFILE"

if (( STARTUP_GRACE > 0 )); then
  sleep "$STARTUP_GRACE"
fi
if ! kill -0 "$pid" 2>/dev/null; then
  echo "error: TTDD rank $rank exited during startup" >&2
  tail -n 20 "$LOG" >&2 || true
  rm -f "$PIDFILE"
  exit 1
fi

echo "started TTDD rank $rank (pid $pid)"
echo "log: $LOG"
if [[ "$rank" == "0" ]]; then
  echo "endpoint: http://${BIND_HOST}:${PORT}/v1"
fi

if [[ "$MONITOR_AGENT_DAEMON_MANAGED" -eq 1 ]]; then
  echo "telemetry agent rank $rank is managed by launchd"
fi

if [[ "$rank" != "0" && -x "$MONITOR_BIN" && "${TTDD_MONITOR_AGENT:-1}" != "0" && "$MONITOR_AGENT_DAEMON_MANAGED" -eq 0 ]]; then
  stop_existing_agent
  nohup "$MONITOR_BIN" --agent --rank "$rank" >> "$AGENT_LOG" 2>&1 &
  agent_pid=$!
  echo "$agent_pid" > "$AGENT_PIDFILE"
  if ! kill -0 "$agent_pid" 2>/dev/null; then
    echo "error: TTDD telemetry agent rank $rank exited during startup" >&2
    tail -n 20 "$AGENT_LOG" >&2 || true
    rm -f "$AGENT_PIDFILE"
    exit 1
  fi
  echo "started TTDD telemetry agent rank $rank (pid $agent_pid)"
fi
