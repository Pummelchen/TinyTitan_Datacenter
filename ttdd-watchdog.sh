#!/bin/bash
# Cluster watchdog for TTDD serve.
#
# Runs on node1. It checks all four rank processes, the rank-0 HTTP health
# endpoint, and live prefill/decode progress from TTDD's metrics file. A
# missing/crashed rank, a failed health probe, or a stalled active generation
# triggers a coordinated restart of all four ranks.
set -u
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/ttdd-watchdog.log"
MODE_FILE="$ROOT/run/ttdd-watchdog-service"
METRICS="$ROOT/run/ttdd-rank0.metrics.json"
INTERVAL="${TTDD_WATCHDOG_INTERVAL_SECONDS:-15}"
# Long-context coding agent requests (76k-1M context) can spend >180s inside a single
# uncached DCP prefill/vision pass while TTDDLiveMetrics continues updating every 0.25s.
STALL_SECONDS="${TTDD_WATCHDOG_STALL_SECONDS:-600}"
METRICS_STALE_SECONDS="${TTDD_WATCHDOG_METRICS_STALE_SECONDS:-45}"
STARTUP_TIMEOUT="${TTDD_WATCHDOG_STARTUP_TIMEOUT_SECONDS:-180}"
HEALTH_HOST="${TTDD_WATCHDOG_HOST:-100.121.201.101}"
HEALTH_FAILURES_REQUIRED="${TTDD_WATCHDOG_HEALTH_FAILURES:-2}"
DRY_RUN="${TTDD_WATCHDOG_DRY_RUN:-0}"
ONCE="${TTDD_WATCHDOG_ONCE:-0}"
SSH=(ssh -F /dev/null -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -i /Users/node1/.ssh/id_ed25519 -o LogLevel=ERROR)
HOSTS=("" "node2@10.44.12.2" "node3@10.44.23.2" "node4@10.44.41.2")
USERS=("node1" "node2" "node3" "node4")

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" >>"$LOG"
}

run_rank() {
  local rank="$1" command="$2"
  if [[ "$rank" == "0" ]]; then
    bash -c "$command"
  else
    "${SSH[@]}" "${HOSTS[$rank]}" "$command"
  fi
}

detect_mode() {
  local pid command=""
  if [[ -n "${TTDD_WATCHDOG_SERVICE:-}" ]]; then
    case "$(printf '%s' "$TTDD_WATCHDOG_SERVICE" | tr '[:upper:]' '[:lower:]')" in
      mistral) echo mistral; return ;;
      qwen) echo qwen; return ;;
    esac
  fi
  for pattern in '^\./mistral-run/ttdd serve' '^\./bin/ttdd serve'; do
    pid="$(pgrep -f "$pattern" 2>/dev/null | head -1 || true)"
    if [[ -n "$pid" ]]; then
      command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
      break
    fi
  done
  if [[ "$command" == *"mistral-run/ttdd serve"* ]]; then
    echo mistral
  elif [[ "$command" == *"bin/ttdd serve"* ]]; then
    echo qwen
  elif [[ -f "$MODE_FILE" ]]; then
    cat "$MODE_FILE"
  else
    echo "${TTDD_WATCHDOG_SERVICE:-mistral}"
  fi
}

MODE="$(detect_mode)"
case "$MODE" in
  mistral)
    BIN_REL="mistral-run/ttdd"
    EXTRA_ARGS="--engine mistral"
    PACKAGE_REL="models/mistral5nano-fast"
    PORT="${TTDD_WATCHDOG_PORT:-8089}"
    PROCESS_PATTERN='^\./mistral-run/ttdd serve'
    ;;
  qwen)
    BIN_REL="bin/ttdd"
    EXTRA_ARGS=""
    PACKAGE_REL="models/qwen38-flash-next-hybrid"
    PORT="${TTDD_WATCHDOG_PORT:-8080}"
    PROCESS_PATTERN='^\./bin/ttdd serve'
    ;;
  *)
    echo "unsupported watchdog mode: $MODE" >&2
    exit 64
    ;;
esac
mkdir -p "$ROOT/run"
printf '%s\n' "$MODE" >"$MODE_FILE"
HEALTH_URL="http://$HEALTH_HOST:$PORT/v1/models"

rank_alive() {
  local rank="$1"
  local command="pgrep -f '$PROCESS_PATTERN.*--rank $rank' >/dev/null 2>&1"
  run_rank "$rank" "$command"
}

health_ok() {
  curl -fsS --noproxy '*' --max-time 5 "$HEALTH_URL" >/dev/null 2>&1
}

read_metrics() {
  if [[ ! -f "$METRICS" ]]; then
    echo "missing 0 0"
    return
  fi
  python3 - "$METRICS" <<'PY'
import json, pathlib, sys
try:
    d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    state = str(d.get("state", "missing"))
    tokens = int(d.get("prefill_tokens", 0)) + int(d.get("decode_tokens", 0))
    updated = float(d.get("updated_at", 0))
    print(f"{state} {tokens} {updated:.3f}")
except Exception:
    print("missing 0 0")
PY
}

stop_rank() {
  local rank="$1"
  local pattern="$PROCESS_PATTERN.*--rank $rank"
  run_rank "$rank" "pkill -TERM -f '$pattern' 2>/dev/null || true"
}

start_rank() {
  local rank="$1" user="${USERS[$1]}" command
  local root_expr="$ROOT"
  if [[ "$rank" != "0" ]]; then root_expr='~/Downloads/TTDD'; fi
  command="cd $root_expr && nohup ./$BIN_REL serve $EXTRA_ARGS --rank $rank --packages /Users/$user/Downloads/TTDD/$PACKAGE_REL --port $PORT --timeout 300 >> /tmp/ttdd-watchdog-rank$rank.log 2>&1 < /dev/null &"
  if [[ "$rank" == "0" ]]; then
    bash -c "$command"
  else
    "${SSH[@]}" "${HOSTS[$rank]}" "$command"
  fi
}

restart_all() {
  local reason="$1" rank
  log "RESTART all ranks: $reason"
  for rank in 0 1 2 3; do stop_rank "$rank"; done
  sleep 3
  for rank in 0 1 2 3; do
    run_rank "$rank" "pkill -KILL -f '$PROCESS_PATTERN.*--rank $rank' 2>/dev/null || true"
  done
  sleep 2
  for rank in 1 2 3; do start_rank "$rank"; done
  sleep 1
  start_rank 0
  local deadline=$(( $(date +%s) + STARTUP_TIMEOUT ))
  while [[ $(date +%s) -lt $deadline ]]; do
    local all_alive=1
    for rank in 0 1 2 3; do
      if ! rank_alive "$rank"; then all_alive=0; break; fi
    done
    if [[ "$all_alive" == "1" ]] && health_ok; then
      log "RESTART complete: all four ranks alive and health OK"
      return 0
    fi
    sleep 2
  done
  log "RESTART failed within ${STARTUP_TIMEOUT}s"
  return 1
}

# Single-instance guard.
LOCK_DIR="/tmp/ttdd-watchdog.lock"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  if [[ -f "$LOCK_DIR/pid" ]] && kill -0 "$(cat "$LOCK_DIR/pid" 2>/dev/null)" 2>/dev/null; then
    exit 0
  fi
  rm -rf "$LOCK_DIR"
  mkdir "$LOCK_DIR" 2>/dev/null || exit 0
fi
echo $$ >"$LOCK_DIR/pid"
trap 'rm -rf "$LOCK_DIR"' EXIT

last_signature=""
last_progress=0
health_failures=0
log "watchdog start mode=$MODE port=$PORT health=$HEALTH_URL interval=${INTERVAL}s"

while true; do
  reason=""
  for rank in 0 1 2 3; do
    if ! rank_alive "$rank"; then
      reason="rank $rank process missing"
      break
    fi
  done

  if [[ -z "$reason" ]]; then
    if health_ok; then
      health_failures=0
    else
      health_failures=$((health_failures + 1))
      if [[ $health_failures -ge $HEALTH_FAILURES_REQUIRED ]]; then
        reason="health endpoint failed $health_failures times"
      fi
    fi
  fi

  if [[ -z "$reason" && -f "$METRICS" ]]; then
    read -r state tokens updated <<<"$(read_metrics)"
    now="$(date +%s)"
    if [[ "$state" == "prefill" || "$state" == "decode" ]]; then
      if awk -v now="$now" -v updated="$updated" -v max="$METRICS_STALE_SECONDS" 'BEGIN { exit !((now - updated) > max) }'; then
        reason="active metrics stale for more than ${METRICS_STALE_SECONDS}s"
      else
        signature="$state:$tokens"
        if [[ "$signature" != "$last_signature" ]]; then
          last_signature="$signature"
          last_progress="$now"
        elif awk -v now="$now" -v last="$last_progress" -v max="$STALL_SECONDS" 'BEGIN { exit !((now - last) > max) }'; then
          reason="active generation stalled for more than ${STALL_SECONDS}s"
        fi
      fi
    else
      last_signature=""
      last_progress=0
    fi
  fi

  if [[ -n "$reason" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
      log "DRY-RUN would restart: $reason"
    else
      restart_all "$reason"
    fi
  else
    last_signature="$last_signature"
  fi

  if [[ "$ONCE" == "1" ]]; then
    [[ -z "$reason" ]] && exit 0 || exit 1
  fi
  sleep "$INTERVAL"
done
