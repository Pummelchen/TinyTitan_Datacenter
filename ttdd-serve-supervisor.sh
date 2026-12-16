#!/bin/bash
# Persistent per-rank supervisor for the TTDD OpenAI server.
#
# Launched remotely through the node's loopback SSH LaunchDaemon. The launcher
# starts one detached ttdd rank, waits for that process to exit, then waits 60
# seconds before starting it again. The delay is deliberate: a boot-time race
# (TB4 ring, BPF permissions, SSH) must not turn into a start/exit spin loop.
set -u
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

ROOT="$(cd "$(dirname "$0")" && pwd)"
RANK="${TTDD_RANK:-}"
if [[ "${1:-}" == "--rank" ]]; then
  if [[ $# -lt 2 ]]; then
    echo "usage: ttdd-serve-supervisor.sh --rank <0..3>" >&2
    exit 64
  fi
  RANK="$2"
elif [[ $# -eq 1 ]]; then
  RANK="$1"
fi
case "$RANK" in
  0|1|2|3) ;;
  *) echo "usage: ttdd-serve-supervisor.sh --rank <0..3>" >&2; exit 64 ;;
esac

BACKOFF="${TTDD_RESTART_DELAY_SECONDS:-60}"
if [[ ! "$BACKOFF" =~ ^[0-9]+$ ]]; then
  echo "error: TTDD_RESTART_DELAY_SECONDS must be a non-negative integer" >&2
  exit 64
fi

export TTDD_RANK="$RANK"
if [[ "$RANK" == "0" ]]; then
  # The OpenCode clients use a remote IPv4 URL, so rank 0 must listen on the
  # trusted cluster LAN/Tailscale interface rather than loopback.
  export TTDD_BIND_HOST="0.0.0.0"
  export TTDD_ALLOW_INSECURE_NETWORK=1
else
  export TTDD_BIND_HOST="127.0.0.1"
fi

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/ttdd-serve-supervisor-rank$RANK.log"
exec >>"$LOG" 2>&1

PIDFILE="$LOG_DIR/ttdd-rank$RANK.pid"
echo "[$(date '+%F %T')] supervisor start rank=$RANK backoff=${BACKOFF}s root=$ROOT"

# A LaunchDaemon restart can race an older supervisor if the SSH connection
# lingers. Kill only an older supervisor for this rank; this process is exempt.
SUPERVISOR_PATH="$ROOT/ttdd-serve-supervisor.sh"
for old_pid in $(pgrep -f "^/bin/bash $SUPERVISOR_PATH --rank $RANK$" 2>/dev/null || true); do
  if [[ "$old_pid" != "$$" ]]; then
    echo "[$(date '+%F %T')] stopping older supervisor pid=$old_pid"
    kill -TERM "$old_pid" 2>/dev/null || true
  fi
done
while true; do
  "$ROOT/start-ttdd.sh"
  rc=$?
  pid=""
  if [[ -f "$PIDFILE" ]]; then
    pid="$(tr -dc '0-9' < "$PIDFILE" 2>/dev/null || true)"
  fi
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "[$(date '+%F %T')] rank $RANK running pid=$pid"
    while kill -0 "$pid" 2>/dev/null; do
      sleep 5
    done
    echo "[$(date '+%F %T')] rank $RANK pid=$pid exited"
  else
    echo "[$(date '+%F %T')] rank $RANK launcher returned $rc without a live process"
  fi
  sleep "$BACKOFF"
done
