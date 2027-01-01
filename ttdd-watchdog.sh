#!/bin/bash
# Cluster watchdog for TTDD serve.
#
# Runs on node1. It checks all four rank processes, the rank-0 HTTP health
# endpoint, and live prefill/decode progress from TTDD's metrics file. A
# missing/crashed rank, a failed health probe, or a stalled active generation
# triggers a coordinated restart of all four ranks (with exponential backoff
# on repeated restart failures and transient SSH-blip discrimination).
set -u
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

ROOT="$(cd "$(dirname "$0")" && pwd)"

# Source the optional gitignored cluster.env KEY=VALUE runbook (`NB-86`) WITHOUT
# overriding variables already exported by the caller/launchd: a misconfigured
# cluster.env must never silently override a launchd-injected TTDD_RANK/TTDD_BIND_HOST.
# Strict KEY=VALUE parsing only (values are never shell-executed), mirroring the
# env-first precedence of `_load_optional_cluster_env` in tools/verify_nano_lockstep.py.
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
    # Never override an already-set variable (caller/launchd environment wins).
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

LOG_DIR="${TTDD_WATCHDOG_LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/ttdd-watchdog.log"
MODE_FILE="$ROOT/run/ttdd-watchdog-service"
PAUSE_SENTINEL="${TTDD_WATCHDOG_PAUSE_FILE:-$ROOT/run/ttdd-watchdog.paused}"
METRICS="$ROOT/run/ttdd-rank0.metrics.json"
INTERVAL="${TTDD_WATCHDOG_INTERVAL_SECONDS:-15}"
# Long-context coding agent requests (76k-1M context) can spend >180s inside a single
# uncached DCP prefill/vision pass while TTDDLiveMetrics continues updating every 0.25s.
STALL_SECONDS="${TTDD_WATCHDOG_STALL_SECONDS:-600}"
METRICS_STALE_SECONDS="${TTDD_WATCHDOG_METRICS_STALE_SECONDS:-45}"
MISSING_METRICS_FAILURES_REQUIRED="${TTDD_WATCHDOG_MISSING_METRICS_FAILURES:-4}"
SSH_FAILURES_REQUIRED="${TTDD_WATCHDOG_SSH_FAILURES:-3}"
MAX_BACKOFF_SECONDS="${TTDD_WATCHDOG_MAX_BACKOFF_SECONDS:-300}"
STARTUP_TIMEOUT="${TTDD_WATCHDOG_STARTUP_TIMEOUT_SECONDS:-180}"
HEALTH_HOST="${TTDD_WATCHDOG_HOST:-100.121.201.101}"
HEALTH_FAILURES_REQUIRED="${TTDD_WATCHDOG_HEALTH_FAILURES:-2}"
DRY_RUN="${TTDD_WATCHDOG_DRY_RUN:-0}"
ONCE="${TTDD_WATCHDOG_ONCE:-0}"

SSH_KEY="${TTDD_WATCHDOG_SSH_KEY:-/Users/node1/.ssh/id_ed25519}"
SSH=(ssh -F /dev/null -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -i "$SSH_KEY" -o LogLevel=ERROR)
HOSTS=(
  ""
  "${TTDD_NODE2_SSH:-node2@10.44.12.2}"
  "${TTDD_NODE3_SSH:-node3@10.44.23.2}"
  "${TTDD_NODE4_SSH:-node4@10.44.41.2}"
)
USERS=(
  "${TTDD_NODE1_USER:-node1}"
  "${TTDD_NODE2_USER:-node2}"
  "${TTDD_NODE3_USER:-node3}"
  "${TTDD_NODE4_USER:-node4}"
)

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
  for pattern in '^\./bin/ttdd serve' '^\./mistral-run/ttdd serve'; do
    pid="$(pgrep -f "$pattern" 2>/dev/null | head -1 || true)"
    if [[ -n "$pid" ]]; then
      command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
      break
    fi
  done
  if [[ "$command" == *"--engine mistral"* || "$command" == *"mistral-run/ttdd serve"* ]]; then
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
    BIN_REL="bin/ttdd"
    EXTRA_ARGS="--engine mistral --max-context 1048576"
    PACKAGE_REL="models/mistral5nano-fast"
    PORT="${TTDD_WATCHDOG_PORT:-8089}"
    PROCESS_PATTERN='^\./bin/ttdd serve --engine mistral'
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
# Probe `/health` (`NB-36` auth-exempt endpoint) first, falling back to `/v1/models` with
# optional `TTDD_API_KEY` Bearer header so health checks work seamlessly whether auth is on or off!
HEALTH_PRIMARY_URL="http://$HEALTH_HOST:$PORT/health"
HEALTH_FALLBACK_URL="http://$HEALTH_HOST:$PORT/v1/models"

# Returns:
#   0 -> rank process is alive
#   1 -> rank host is reachable, process is confirmed missing
#   2 -> SSH transport error (exit 255 / unreachable) — do NOT confuse with missing process (`NB-65`)!
check_rank_status() {
  local rank="$1"
  local rc=0
  local command="pgrep -f '$PROCESS_PATTERN.*--rank $rank([[:space:]]|\$)' >/dev/null 2>&1"
  run_rank "$rank" "$command" || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    return 0
  elif [[ "$rank" != "0" && "$rc" -eq 255 ]]; then
    return 2
  else
    return 1
  fi
}

health_ok() {
  if curl -fsS --noproxy '*' --max-time 5 "$HEALTH_PRIMARY_URL" >/dev/null 2>&1; then
    return 0
  fi
  if [[ -n "${TTDD_API_KEY:-}" ]]; then
    curl -fsS --noproxy '*' --max-time 5 -H "Authorization: Bearer ${TTDD_API_KEY}" "$HEALTH_FALLBACK_URL" >/dev/null 2>&1
  else
    curl -fsS --noproxy '*' --max-time 5 "$HEALTH_FALLBACK_URL" >/dev/null 2>&1
  fi
}

read_metrics() {
  # The caller only invokes this when `$METRICS` exists (absent-file streaks are
  # counted separately); a file deleted mid-read races into the `corrupt` fallback.
  python3 - "$METRICS" <<'PY'
import json, pathlib, sys
try:
    d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    state = str(d.get("state", "missing"))
    tokens = int(d.get("prefill_tokens", 0)) + int(d.get("decode_tokens", 0))
    updated = float(d.get("updated_at", 0))
    print(f"{state} {tokens} {updated:.3f}")
except Exception:
    print("corrupt 0 0")
PY
}

stop_rank() {
  local rank="$1"
  local pattern="$PROCESS_PATTERN.*--rank $rank([[:space:]]|\$)"
  run_rank "$rank" "pkill -TERM -f '$pattern' 2>/dev/null || true"
}

start_rank() {
  local rank="$1" user="${USERS[$1]}" command
  local root_expr="$ROOT"
  if [[ "$rank" != "0" ]]; then root_expr="/Users/$user/Downloads/TTDD"; fi
  local auth_env=""
  if [[ -n "${TTDD_API_KEY:-}" ]]; then
    auth_env="TTDD_API_KEY=$(printf '%q' "$TTDD_API_KEY") "
  fi
  if [[ "${TTDD_REQUIRE_AUTH:-0}" == "1" ]]; then
    auth_env="${auth_env}TTDD_REQUIRE_AUTH=1 "
  fi
  command="cd $(printf '%q' "$root_expr") && nohup env ${auth_env}./$BIN_REL serve $EXTRA_ARGS --rank $rank --packages $(printf '%q' "/Users/$user/Downloads/TTDD/$PACKAGE_REL") --port $PORT --timeout 300 >> /tmp/ttdd-watchdog-rank$rank.log 2>&1 < /dev/null &"
  if [[ "$rank" == "0" ]]; then
    bash -c "$command"
  else
    "${SSH[@]}" "${HOSTS[$rank]}" "$command"
  fi
}

restart_all() {
  local reason="$1" rank
  log "RESTART all ranks: $reason"
  for rank in 0 1 2 3; do stop_rank "$rank" || true; done
  sleep 3
  for rank in 0 1 2 3; do
    run_rank "$rank" "pkill -KILL -f '$PROCESS_PATTERN.*--rank $rank([[:space:]]|\$)' 2>/dev/null || true" || true
  done
  sleep 2
  for rank in 1 2 3; do
    if ! start_rank "$rank"; then
      log "ALERT: failed to launch rank $rank over SSH during restart"
      return 1
    fi
  done
  sleep 1
  if ! start_rank 0; then
    log "ALERT: failed to launch rank 0 during restart"
    return 1
  fi
  local deadline=$(( $(date +%s) + STARTUP_TIMEOUT ))
  while [[ $(date +%s) -lt $deadline ]]; do
    local all_alive=1
    for rank in 0 1 2 3; do
      if ! check_rank_status "$rank"; then all_alive=0; break; fi
    done
    if [[ "$all_alive" == "1" ]] && health_ok; then
      log "RESTART complete: all four ranks alive and health OK"
      return 0
    fi
    sleep 2
  done
  log "ALERT: RESTART failed within ${STARTUP_TIMEOUT}s"
  return 1
}

# Single-instance guard (stale-pid safe: never calls `kill -0 ""` on a missing/empty pid).
LOCK_DIR="/tmp/ttdd-watchdog.lock"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  lock_pid=""
  if [[ -f "$LOCK_DIR/pid" ]]; then
    lock_pid="$(tr -dc '0-9' <"$LOCK_DIR/pid" 2>/dev/null || true)"
  fi
  if [[ -n "$lock_pid" ]] && kill -0 "$lock_pid" 2>/dev/null; then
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
ssh_failures=0
missing_metrics_ticks=0
consecutive_restart_failures=0
next_restart_allowed_at=0
log "watchdog start mode=$MODE port=$PORT health=$HEALTH_PRIMARY_URL interval=${INTERVAL}s"

while true; do
  # Respect explicit benchmark/emergency pause sentinel (`NB-44`): when `ttdd-test` or the
  # reality-check orchestrator pauses supervision without root `launchctl bootout`, stay passive
  # and never fight over port 8089!
  if [[ -f "$PAUSE_SENTINEL" ]]; then
    log "PAUSED: $PAUSE_SENTINEL present; skipping supervision tick"
    if [[ "$ONCE" == "1" ]]; then exit 0; fi
    sleep "$INTERVAL"
    continue
  fi
  # Also stand down cleanly if `ttdd-test` emergency/benchmark binary is actively serving on node1.
  if pgrep -f '^\./(mistral-run|bin)/ttdd-test serve' >/dev/null 2>&1; then
    log "PAUSED: emergency/benchmark ttdd-test serve detected on node1; skipping supervision tick"
    if [[ "$ONCE" == "1" ]]; then exit 0; fi
    sleep "$INTERVAL"
    continue
  fi

  reason=""
  ssh_blip_rank=""
  for rank in 0 1 2 3; do
    status_rc=0
    check_rank_status "$rank" || status_rc=$?
    if [[ "$status_rc" -eq 1 ]]; then
      reason="rank $rank process missing"
      break
    elif [[ "$status_rc" -eq 2 ]]; then
      ssh_blip_rank="$rank"
      break
    fi
  done

  if [[ -n "$ssh_blip_rank" ]]; then
    ssh_failures=$((ssh_failures + 1))
    log "WARN: SSH probe to rank $ssh_blip_rank failed (exit 255, streak=$ssh_failures/$SSH_FAILURES_REQUIRED)"
    if [[ "$ssh_failures" -ge "$SSH_FAILURES_REQUIRED" ]]; then
      reason="persistent SSH unreachability on rank $ssh_blip_rank ($ssh_failures consecutive failures)"
    fi
  else
    ssh_failures=0
  fi

  if [[ -z "$reason" && -z "$ssh_blip_rank" ]]; then
    if health_ok; then
      health_failures=0
    else
      health_failures=$((health_failures + 1))
      if [[ $health_failures -ge $HEALTH_FAILURES_REQUIRED ]]; then
        reason="health endpoint failed $health_failures times"
      fi
    fi
  fi

  if [[ -z "$reason" && -z "$ssh_blip_rank" ]]; then
    if [[ "${TTDD_WATCHDOG_DISABLE_STALL_CHECK:-0}" == "1" ]]; then
      missing_metrics_ticks=0
    elif [[ ! -f "$METRICS" ]]; then
      missing_metrics_ticks=$((missing_metrics_ticks + 1))
      log "WARN: rank-0 metrics file absent ($METRICS, streak=$missing_metrics_ticks/$MISSING_METRICS_FAILURES_REQUIRED)"
      if [[ "$missing_metrics_ticks" -ge "$MISSING_METRICS_FAILURES_REQUIRED" ]]; then
        reason="rank-0 metrics file absent for $missing_metrics_ticks consecutive checks ($METRICS)"
      fi
    else
      missing_metrics_ticks=0
      read -r state tokens updated <<<"$(read_metrics)"
      now="$(date +%s)"
      if [[ "$state" == "corrupt" ]]; then
        log "WARN: rank-0 metrics file could not be parsed ($METRICS)"
      elif [[ "$state" == "prefill" || "$state" == "decode" ]]; then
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
  fi

  if [[ -n "$reason" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
      log "DRY-RUN would restart: $reason"
    else
      now_ts="$(date +%s)"
      if (( now_ts < next_restart_allowed_at )); then
        log "BACKOFF: deferring restart ($reason) for $((next_restart_allowed_at - now_ts))s after $consecutive_restart_failures failed attempt(s)"
      else
        if restart_all "$reason"; then
          consecutive_restart_failures=0
          next_restart_allowed_at=0
          health_failures=0
          ssh_failures=0
          missing_metrics_ticks=0
          last_signature=""
          last_progress=0
        else
          consecutive_restart_failures=$((consecutive_restart_failures + 1))
          backoff="$INTERVAL"
          shift_exp=$((consecutive_restart_failures - 1))
          if (( shift_exp > 5 )); then shift_exp=5; fi
          backoff=$(( INTERVAL * (1 << shift_exp) ))
          if (( backoff > MAX_BACKOFF_SECONDS )); then backoff="$MAX_BACKOFF_SECONDS"; fi
          next_restart_allowed_at=$(( $(date +%s) + backoff ))
          log "ALERT: restart attempt #$consecutive_restart_failures failed; backing off for ${backoff}s"
        fi
      fi
    fi
  fi

  if [[ "$ONCE" == "1" ]]; then
    [[ -z "$reason" ]] && exit 0 || exit 1
  fi
  sleep "$INTERVAL"
done
