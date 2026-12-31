#!/usr/bin/env bash
# Outer macOS watchdog launcher for the zero-touch optimizer pipeline.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$ROOT_DIR/optimizer_pipeline"
PY="$PIPELINE_DIR/.venv/bin/python"
HEALTH_PROBE="$PIPELINE_DIR/health_probe.py"
DAEMON="$PIPELINE_DIR/relay_daemon.py"
LOCK_FILE="$PIPELINE_DIR/.optimizer.lock"
LOG_DIR="$PIPELINE_DIR/logs"
mkdir -p "$LOG_DIR"
RUN_LOG="$LOG_DIR/optimizer_$(date '+%Y%m%d_%H%M%S').log"

REQUESTED_LLM=""
ACTIVE_LLM=""
NO_FALLBACK=0
EXTRA_ARGS=()
LOCK_ACQUIRED=0
CAFFEINATE_PID=""
DAEMON_PID=""
CLEANED_UP=0

log() {
  local line
  line="$(date '+%Y-%m-%d %H:%M:%S') [watchdog] $*"
  printf '%s\n' "$line"
  printf '%s\n' "$line" >> "$RUN_LOG"
}

usage() {
  cat >&2 <<'EOF'
Usage: ./run_optimizer.sh --llm {colab|local} [--no-fallback] [relay_daemon.py args...]

Examples:
  ./run_optimizer.sh --llm colab
  ./run_optimizer.sh --llm local
  ./run_optimizer.sh --llm local --smoke-test --max-cycles 1
EOF
}

cleanup() {
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  if [[ -n "$DAEMON_PID" ]] && kill -0 "$DAEMON_PID" 2>/dev/null; then
    log "terminating relay daemon pid=$DAEMON_PID"
    kill "$DAEMON_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 "$DAEMON_PID" 2>/dev/null || break
      sleep 0.4
    done
    if kill -0 "$DAEMON_PID" 2>/dev/null; then
      kill -9 "$DAEMON_PID" 2>/dev/null || true
    fi
  fi
  if [[ -n "$CAFFEINATE_PID" ]] && kill -0 "$CAFFEINATE_PID" 2>/dev/null; then
    kill "$CAFFEINATE_PID" 2>/dev/null || true
  fi
  if [[ "$LOCK_ACQUIRED" -eq 1 ]]; then
    rm -f "$LOCK_FILE"
  fi
}

on_signal() {
  local code="$1"
  log "received signal; shutting down cleanly"
  cleanup
  exit "$code"
}

trap cleanup EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm)
      if [[ $# -lt 2 ]]; then usage; exit 2; fi
      REQUESTED_LLM="$2"
      shift 2
      ;;
    --llm=*)
      REQUESTED_LLM="${1#*=}"
      shift
      ;;
    --no-fallback)
      NO_FALLBACK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$REQUESTED_LLM" != "colab" && "$REQUESTED_LLM" != "local" ]]; then
  echo "ERROR: --llm {colab|local} is required" >&2
  usage
  exit 2
fi
if [[ ! -x "$PY" ]]; then
  echo "ERROR: missing optimizer venv Python at $PY" >&2
  exit 1
fi
if [[ ! -f "$DAEMON" || ! -f "$HEALTH_PROBE" ]]; then
  echo "ERROR: missing pipeline files under $PIPELINE_DIR" >&2
  exit 1
fi

# Single-instance PID lock with stale-lock detection.
if [[ -f "$LOCK_FILE" ]]; then
  OLD_PID="$(tr -dc '0-9' < "$LOCK_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "ERROR: optimizer already running (pid $OLD_PID, lock $LOCK_FILE)" >&2
    exit 1
  fi
  echo "Removing stale optimizer lock (pid ${OLD_PID:-unknown})" >&2
  rm -f "$LOCK_FILE"
fi
if ! ( set -o noclobber; printf '%s\n' "$$" > "$LOCK_FILE" ) 2>/dev/null; then
  echo "ERROR: could not acquire optimizer lock $LOCK_FILE" >&2
  exit 1
fi
LOCK_ACQUIRED=1
log "acquired lock $LOCK_FILE pid=$$ log=$RUN_LOG"

# macOS power management.
BATT_INFO="$(pmset -g batt 2>/dev/null || true)"
if printf '%s' "$BATT_INFO" | grep -qi "Battery Power"; then
  log "WARNING: running on battery power; multi-day optimizer runs should stay on AC power"
else
  log "power source: AC power (or desktop Mac)"
fi
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -dims -w "$$" &
  CAFFEINATE_PID=$!
  log "started caffeinate -dims -w $$ pid=$CAFFEINATE_PID"
else
  log "WARNING: caffeinate not found; macOS may sleep during long runs"
fi

probe_backend() {
  local backend="$1"
  local timeout="${2:-6}"
  "$PY" "$HEALTH_PROBE" "$backend" --timeout "$timeout" 2>&1 | while IFS= read -r line; do
    log "health: $line"
  done
  return "${PIPESTATUS[0]}"
}

sleep_backoff() {
  local seconds="$1"
  log "sleeping ${seconds}s before next retry"
  sleep "$seconds"
}

# Initial health probing with six consecutive exponential-backoff checks for requested backend.
probe_with_backoff() {
  local backend="$1"
  local attempt=1
  local delay=2
  while (( attempt <= 6 )); do
    if probe_backend "$backend" 5; then
      return 0
    fi
    if (( attempt < 6 )); then
      log "health check $attempt/6 failed for $backend; retrying in ${delay}s"
      sleep_backoff "$delay"
      delay=$(( delay * 2 ))
    fi
    attempt=$(( attempt + 1 ))
  done
  return 1
}

ACTIVE_LLM="$REQUESTED_LLM"
if ! probe_with_backoff "$ACTIVE_LLM"; then
  log "initial health probe failed for $ACTIVE_LLM after 6 attempts"
  if [[ "$ACTIVE_LLM" == "colab" && "$NO_FALLBACK" -eq 0 ]]; then
    log "attempting automatic fallback to local backend"
    if probe_with_backoff "local"; then
      ACTIVE_LLM="local"
      log "FALLBACK ACTIVE: switched --llm colab -> local"
    else
      log "FATAL: both colab and local backends are unhealthy"
      exit 1
    fi
  else
    log "FATAL: requested backend $ACTIVE_LLM is unhealthy (fallback disabled or not applicable)"
    exit 1
  fi
fi

export OPTIMIZER_REQUESTED_LLM="$REQUESTED_LLM"
export OPTIMIZER_NO_FALLBACK="$NO_FALLBACK"

RAPID_CRASHES=0
BACKOFF=15
while true; do
  # Between restarts/cycles, switch back to Colab if it recovered.
  if [[ "$REQUESTED_LLM" == "colab" && "$NO_FALLBACK" -eq 0 && "$ACTIVE_LLM" == "local" ]]; then
    if probe_backend "colab" 4; then
      ACTIVE_LLM="colab"
      log "Colab recovered; switching active backend back to colab"
    fi
  fi

  # After any daemon exit, re-probe the active endpoint from fresh YAML before relaunching.
  if ! probe_with_backoff "$ACTIVE_LLM"; then
    log "health probe failed for active backend $ACTIVE_LLM before relaunch"
    if [[ "$ACTIVE_LLM" == "colab" && "$NO_FALLBACK" -eq 0 ]]; then
      if probe_with_backoff "local"; then
        ACTIVE_LLM="local"
        log "FALLBACK ACTIVE: switched --llm colab -> local after probe failure"
      else
        log "FATAL: both colab and local backends are unhealthy"
        exit 1
      fi
    elif [[ "$ACTIVE_LLM" == "local" && "$REQUESTED_LLM" == "colab" && "$NO_FALLBACK" -eq 0 ]]; then
      if probe_with_backoff "colab"; then
        ACTIVE_LLM="colab"
        log "Colab recovered; switching active backend back to colab"
      else
        log "FATAL: both colab and local backends are unhealthy"
        exit 1
      fi
    else
      log "FATAL: active backend $ACTIVE_LLM is unhealthy"
      exit 1
    fi
  fi

  log "launching relay_daemon.py --llm $ACTIVE_LLM --resume ${EXTRA_ARGS[*]:-}"
  START_TS="$(date +%s)"
  "$PY" "$DAEMON" --llm "$ACTIVE_LLM" --resume "${EXTRA_ARGS[@]}" \
    > >(while IFS= read -r line; do printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$line"; done | tee -a "$RUN_LOG") 2>&1 &
  DAEMON_PID=$!
  wait "$DAEMON_PID"
  RC=$?
  DAEMON_PID=""
  END_TS="$(date +%s)"
  ELAPSED=$(( END_TS - START_TS ))
  log "relay_daemon.py exited rc=$RC after ${ELAPSED}s"

  if [[ "$RC" -eq 0 ]]; then
    log "optimizer pipeline completed successfully"
    exit 0
  fi

  if (( ELAPSED < 30 )); then
    RAPID_CRASHES=$(( RAPID_CRASHES + 1 ))
  else
    RAPID_CRASHES=0
    BACKOFF=15
  fi
  if (( RAPID_CRASHES >= 5 )); then
    log "FATAL: relay_daemon.py crashed 5 consecutive times in under 30 seconds; aborting to prevent spin-loop"
    exit 1
  fi
  log "daemon crashed; restarting from SQLite checkpoint in ${BACKOFF}s (rapid_crashes=$RAPID_CRASHES/5)"
  sleep_backoff "$BACKOFF"
  if (( BACKOFF < 600 )); then
    BACKOFF=$(( BACKOFF * 2 ))
    if (( BACKOFF > 600 )); then BACKOFF=600; fi
  fi
done
