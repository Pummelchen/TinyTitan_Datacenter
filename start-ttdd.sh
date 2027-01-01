#!/bin/bash
# Start the TTDD server/worker for this Mac mini.
# Rank is derived from TTDD_RANK, optional gitignored cluster.env mappings,
# Thunderbolt/Wi-Fi address, or node1..node4 hostname.
set -euo pipefail
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

ROOT="$(cd "$(dirname "$0")" && pwd)"

# Source the optional gitignored cluster.env KEY=VALUE runbook (`NB-86`) WITHOUT
# overriding variables already exported by the caller/launchd: the serve-agent
# supervisor injects TTDD_RANK/TTDD_BIND_HOST/TTDD_ALLOW_INSECURE_NETWORK, and a
# misconfigured cluster.env must never silently override them. Strict KEY=VALUE
# parsing only (values are never shell-executed), mirroring the env-first
# precedence of `_load_cluster_env_file` in ttdd-watchdog.sh and the Python
# loaders in tools/verify_nano_*.py.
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

ENGINE="${TTDD_ENGINE:-qwen}"
if [[ "$ENGINE" == "mistral" ]]; then
  DEFAULT_BIN="$ROOT/mistral-run/ttdd"
  DEFAULT_PACKAGES="$ROOT/models/mistral5nano-fast"
  DEFAULT_PORT="8089"
else
  DEFAULT_BIN="$ROOT/bin/ttdd"
  DEFAULT_PACKAGES="$ROOT/models/qwen38-flash-next-hybrid"
  DEFAULT_PORT="8080"
fi
BIN="${TTDD_BIN:-$DEFAULT_BIN}"
MONITOR_BIN="${TTDD_MONITOR_BIN:-$ROOT/bin/ttdd-monitor}"
PACKAGES="${TTDD_PACKAGES:-$DEFAULT_PACKAGES}"
CACHE_CAPACITY="${TTDD_CACHE_CAPACITY:-3392}"
PORT="${TTDD_PORT:-$DEFAULT_PORT}"
LOG_DIR="${TTDD_LOG_DIR:-$ROOT/logs}"
BIND_HOST="${TTDD_BIND_HOST:-127.0.0.1}"
STARTUP_GRACE="${TTDD_STARTUP_GRACE_SECONDS:-2}"
MAX_ROTATED_LOGS="${TTDD_MAX_ROTATED_LOGS:-5}"

if [[ ! "$STARTUP_GRACE" =~ ^[0-9]+$ ]]; then
  echo "error: TTDD_STARTUP_GRACE_SECONDS must be a non-negative integer" >&2
  exit 1
fi
if [[ ! "$MAX_ROTATED_LOGS" =~ ^[0-9]+$ ]]; then
  echo "error: TTDD_MAX_ROTATED_LOGS must be a non-negative integer" >&2
  exit 1
fi

# Require either an explicit API key (`TTDD_API_KEY`) or explicit trusted-network opt-in
# (`TTDD_ALLOW_INSECURE_NETWORK=1`) before binding on a non-loopback address (`NB-36`/`NB-85`).
if [[ "$BIND_HOST" != "127.0.0.1" && "$BIND_HOST" != "localhost" && "$BIND_HOST" != "::1" ]]; then
  if [[ -z "${TTDD_API_KEY:-}" && "${TTDD_ALLOW_INSECURE_NETWORK:-0}" != "1" ]]; then
    echo "error: refusing unauthenticated bind on non-loopback host $BIND_HOST; set TTDD_API_KEY (recommended) or TTDD_ALLOW_INSECURE_NETWORK=1 for a trusted network" >&2
    exit 1
  fi
fi

rank=""
if [[ -n "${TTDD_RANK:-}" ]]; then
  case "$TTDD_RANK" in
    0|1|2|3) rank="$TTDD_RANK" ;;
    *) echo "error: TTDD_RANK must be 0, 1, 2 or 3" >&2; exit 1 ;;
  esac
fi

# Optional operator-configured rank IP mappings (`TTDD_RANK0_WIFI_IP` .. `TTDD_RANK3_WIFI_IP`,
# `TTDD_RANK0_TB_IPS` .. `TTDD_RANK3_TB_IPS` comma-separated) from gitignored `cluster.env`,
# with legacy node fallback (`NB-86`).
RANK0_WIFI="${TTDD_RANK0_WIFI_IP:-10.43.1.103}"
RANK1_WIFI="${TTDD_RANK1_WIFI_IP:-10.43.1.178}"
RANK2_WIFI="${TTDD_RANK2_WIFI_IP:-10.43.0.41}"
RANK3_WIFI="${TTDD_RANK3_WIFI_IP:-10.43.0.130}"

RANK0_TB="${TTDD_RANK0_TB_IPS:-10.44.12.1,10.44.41.1}"
RANK1_TB="${TTDD_RANK1_TB_IPS:-10.44.12.2,10.44.23.1}"
RANK2_TB="${TTDD_RANK2_TB_IPS:-10.44.23.2,10.44.34.1}"
RANK3_TB="${TTDD_RANK3_TB_IPS:-10.44.34.2,10.44.41.2}"

ip_in_csv() {
  local needle="$1" csv="$2"
  [[ -n "$needle" && ",${csv}," == *",${needle},"* ]]
}

wifi_ip="$(ipconfig getifaddr en1 2>/dev/null || true)"
if [[ -z "$rank" && -n "$wifi_ip" ]]; then
  if [[ "$wifi_ip" == "$RANK0_WIFI" ]]; then rank=0
  elif [[ "$wifi_ip" == "$RANK1_WIFI" ]]; then rank=1
  elif [[ "$wifi_ip" == "$RANK2_WIFI" ]]; then rank=2
  elif [[ "$wifi_ip" == "$RANK3_WIFI" ]]; then rank=3
  fi
fi

if [[ -z "$rank" ]]; then
  for iface in en2 en3; do
    ip="$(ifconfig "$iface" 2>/dev/null | awk '/inet /{print $2; exit}')"
    [[ -n "$ip" ]] || continue
    if ip_in_csv "$ip" "$RANK0_TB"; then rank=0; break
    elif ip_in_csv "$ip" "$RANK1_TB"; then rank=1; break
    elif ip_in_csv "$ip" "$RANK2_TB"; then rank=2; break
    elif ip_in_csv "$ip" "$RANK3_TB"; then rank=3; break
    fi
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

mkdir -p "$LOG_DIR"

# Single-launch lock (`NB-85`): prevent two concurrent `start-ttdd.sh` invocations for the
# same rank from racing pidfiles, port binding, or log rotation!
START_LOCK_DIR="${TTDD_START_LOCK_DIR:-/tmp/ttdd-start-rank${rank}.lock}"
acquire_start_lock() {
  if ! mkdir "$START_LOCK_DIR" 2>/dev/null; then
    local lock_pid=""
    if [[ -f "$START_LOCK_DIR/pid" ]]; then
      lock_pid="$(tr -dc '0-9' < "$START_LOCK_DIR/pid" 2>/dev/null || true)"
    fi
    if [[ -n "$lock_pid" ]] && kill -0 "$lock_pid" 2>/dev/null; then
      echo "error: another start-ttdd.sh (pid $lock_pid) is already launching TTDD rank $rank" >&2
      exit 1
    fi
    rm -rf "$START_LOCK_DIR"
    if ! mkdir "$START_LOCK_DIR" 2>/dev/null; then
      echo "error: could not acquire launch lock $START_LOCK_DIR for rank $rank" >&2
      exit 1
    fi
  fi
  echo "$$" > "$START_LOCK_DIR/pid"
  trap 'rm -rf "$START_LOCK_DIR"' EXIT
}
acquire_start_lock

MONITOR_AGENT_LABEL="com.pummelchen.tinytitan-monitor-agent"
MONITOR_AGENT_DAEMON_MANAGED=0
if [[ "$rank" != "0" ]] && /bin/launchctl print "system/$MONITOR_AGENT_LABEL" >/dev/null 2>&1; then
  MONITOR_AGENT_DAEMON_MANAGED=1
fi

LOG="$LOG_DIR/ttdd-rank${rank}.log"
PIDFILE="$LOG_DIR/ttdd-rank${rank}.pid"
AGENT_LOG="$LOG_DIR/ttdd-monitor-agent-rank${rank}.log"
AGENT_PIDFILE="$LOG_DIR/ttdd-monitor-agent-rank${rank}.pid"

if [[ ! -x "$BIN" ]]; then
  echo "error: TTDD binary not executable: $BIN" >&2
  exit 1
fi
if [[ ! -d "$PACKAGES/node$((rank + 1))" ]]; then
  echo "error: model package missing: $PACKAGES/node$((rank + 1))" >&2
  exit 1
fi

rotate_log_if_nonempty() {
  local log_file="$1"
  if [[ -s "$log_file" ]]; then
    local ts rotated
    ts="$(date -u '+%Y%m%dT%H%M%SZ')"
    rotated="${log_file%.log}.prev-${ts}.log"
    mv -f "$log_file" "$rotated" 2>/dev/null || cp -p "$log_file" "$rotated" 2>/dev/null || true
    if (( MAX_ROTATED_LOGS > 0 )); then
      local -a old_logs=()
      while IFS= read -r item; do
        [[ -n "$item" ]] && old_logs+=("$item")
      done < <(ls -1t "${log_file%.log}".prev-*.log 2>/dev/null || true)
      if (( ${#old_logs[@]} > MAX_ROTATED_LOGS )); then
        local idx
        for (( idx = MAX_ROTATED_LOGS; idx < ${#old_logs[@]}; idx++ )); do
          rm -f "${old_logs[$idx]}" 2>/dev/null || true
        done
      fi
    fi
  fi
  printf '=== TTDD rank %s start at %s (pid-launcher=%s) ===\n' "$rank" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$$" >> "$log_file"
}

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
      *"ttdd serve"*"--rank $rank"*|*"ttdd-test serve"*"--rank $rank"*) pids+=("$candidate") ;;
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
  kill -KILL "${pids[@]}" 2>/dev/null || true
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
    if [[ ${#pids[@]} -gt 0 ]]; then
      kill -KILL "${pids[@]}" 2>/dev/null || true
    fi
  fi
  rm -f "$AGENT_PIDFILE"
}

stop_existing
if [[ "$MONITOR_AGENT_DAEMON_MANAGED" -eq 0 ]]; then
  stop_existing_agent
fi

rm -f "$PIDFILE"
# Preserve restart history (`NB-85`): rotate previous non-empty rank log instead of `: > "$LOG"`.
rotate_log_if_nonempty "$LOG"

SERVE_ARGS=(
  serve
  --rank "$rank"
  --packages "$PACKAGES"
  --host "$BIND_HOST"
  --port "$PORT"
)
if [[ "$ENGINE" == "mistral" ]]; then
  SERVE_ARGS+=( --engine mistral --max-context 1048576 )
else
  SERVE_ARGS+=( --cache-capacity "$CACHE_CAPACITY" )
fi
if [[ "${TTDD_REQUIRE_AUTH:-0}" == "1" ]]; then
  SERVE_ARGS+=( --require-auth )
fi

cd "$ROOT"
nohup "$BIN" "${SERVE_ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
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
  rotate_log_if_nonempty "$AGENT_LOG"
  nohup "$MONITOR_BIN" --agent --rank "$rank" >> "$AGENT_LOG" 2>&1 < /dev/null &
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
