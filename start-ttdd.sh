#!/bin/bash
# Start the TTDD server/worker for this Mac mini.
# Rank is derived from the fixed Thunderbolt/Wi-Fi address, not the hostname.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/bin/ttdd"
PACKAGES="$ROOT/models/qwen38-flash-next-hybrid"
CACHE_CAPACITY="${TTDD_CACHE_CAPACITY:-3392}"
PORT="${TTDD_PORT:-8080}"
LOG_DIR="$ROOT/logs"

rank=""
wifi_ip="$(ipconfig getifaddr en1 2>/dev/null || true)"
case "$wifi_ip" in
  10.43.1.103) rank=0 ;;
  10.43.1.178) rank=1 ;;
  10.43.0.41)  rank=2 ;;
  10.43.0.130) rank=3 ;;
esac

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

if [[ ! -x "$BIN" ]]; then
  echo "error: TTDD binary not executable: $BIN" >&2
  exit 1
fi
if [[ ! -d "$PACKAGES/node$((rank + 1))" ]]; then
  echo "error: model package missing: $PACKAGES/node$((rank + 1))" >&2
  exit 1
fi

stop_existing() {
  local pids=($(pgrep -f "ttdd serve --rank ${rank}" || true))
  if [[ ${#pids[@]} -eq 0 ]]; then
    echo "no running TTDD rank $rank"
    return
  fi

  echo "stopping TTDD rank $rank: ${pids[*]}"
  kill -TERM "${pids[@]}" 2>/dev/null || true
  for _ in {1..20}; do
    local alive=()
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

stop_existing

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/ttdd-rank${rank}.log"
PIDFILE="$LOG_DIR/ttdd-rank${rank}.pid"
rm -f "$PIDFILE"
: > "$LOG"

cd "$ROOT"
nohup "$BIN" serve \
  --rank "$rank" \
  --packages "$PACKAGES" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --cache-capacity "$CACHE_CAPACITY" \
  >> "$LOG" 2>&1 &
pid=$!
echo "$pid" > "$PIDFILE"

echo "started TTDD rank $rank (pid $pid)"
echo "log: $LOG"
if [[ "$rank" == "0" ]]; then
  echo "endpoint: http://0.0.0.0:${PORT}/v1"
fi
