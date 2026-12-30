#!/bin/bash
# Distributed 4-Node TTDD v2 Hardware Test & Benchmark Harness (`node1`–`node4`).
#
# Safety & Invariants:
# 1. NEVER touches, modifies, or promotes `bin/ttdd-test` or `mistral-run/ttdd-test`.
# 2. Supports BOTH:
#    - Explicit command / XCTest filter mode (`--pause-prod`, `--node1-only`, `--sequential`, `<filter>` or `-- <cmd>`)
#    - Structured M1 mode (`--dry-run`, `--mode unit|arena|soak`, `--all-nodes`, `--hardware-preflight-ok`, `--soak-seconds N`)
# 3. When `--pause-prod` is passed, cleanly pauses `com.pummelchen.tinytitan-watchdog`,
#    per-node serve agents, and `ttdd serve` across `node1`–`node4` so V2 tests can
#    wire the `4,032.0 MiB` (`4,160.0 MiB` shifted) `IOGPU` arena without double-wiring `8 GiB`,
#    and installs an `EXIT` (`INT`/`TERM`/`EXIT`) trap that ALWAYS restores production
#    and verifies `/health` returns `200 OK`!
set -euo pipefail
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin

NODES=(node1 node2 node3 node4)
PAUSE_PROD=0
NODE1_ONLY=0
ALL_NODES=0
SEQUENTIAL=0
DRY_RUN=0
PREFLIGHT_OK=0
MODE=""
SOAK_SECONDS=60
ARENA_PROFILE="baseline-4032"
HEALTH_URL="${TTDD_HEALTH_URL:-http://100.121.201.101:8089/health}"
FILTER=""
EXPLICIT_COMMAND=0
SOURCE_DIR="${TTDD_V2_SOURCE_DIR:-src-v2}"
if [[ "$SOURCE_DIR" != /* ]]; then
  SOURCE_DIR="~/Downloads/TTDD/${SOURCE_DIR}"
fi

if [[ $# -gt 0 && "$1" != --* ]]; then
  FILTER="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pause-prod) PAUSE_PROD=1; shift ;;
    --node1-only) NODE1_ONLY=1; shift ;;
    --all-nodes) ALL_NODES=1; shift ;;
    --sequential) SEQUENTIAL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --hardware-preflight-ok) PREFLIGHT_OK=1; shift ;;
    --mode) MODE="${2:?missing mode}"; shift 2 ;;
    --soak-seconds) SOAK_SECONDS="${2:?missing seconds}"; shift 2 ;;
    --arena-profile) ARENA_PROFILE="${2:?missing arena profile}"; shift 2 ;;
    --) shift; EXPLICIT_COMMAND=1; break ;;
    --help|-h)
      echo "Usage: $0 [--pause-prod] [--node1-only|--all-nodes] [--sequential] [--dry-run] [--mode unit|arena|soak] [--soak-seconds N] [--arena-profile baseline-4032|shifted-4160] [-- <remote-command> | <XCTest-filter>]"
      exit 0 ;;
    *)
      break ;;
  esac
done

if [[ -n "$MODE" ]]; then
  [[ "$MODE" == "unit" || "$MODE" == "arena" || "$MODE" == "soak" ]] || {
    echo "error: invalid mode $MODE" >&2; exit 64
  }
  SEQUENTIAL=1
  if [[ "$MODE" == "unit" && "$NODE1_ONLY" == "0" && "$ALL_NODES" == "0" ]]; then
    NODE1_ONLY=1
  fi
  if [[ "$MODE" == "unit" ]]; then
    REMOTE_CMD="swift test --build-system native -c release --filter 'V2MemoryArenaTests|V2S3FIFOExpertCacheTests|V2RadixCoWStatePoolTests|V2ZeroSwapTortureTests'"
  elif [[ "$MODE" == "arena" ]]; then
    REMOTE_CMD="TTDD_V2_RUN_ARENA_GATE=1 TTDD_V2_ARENA_PROFILE=${ARENA_PROFILE} swift test --build-system native -c release --filter V2MemoryArenaTests"
  elif [[ "$MODE" == "soak" ]]; then
    REMOTE_CMD="TTDD_V2_RUN_SOAK=1 TTDD_V2_SOAK_SECONDS=${SOAK_SECONDS} TTDD_V2_ARENA_PROFILE=${ARENA_PROFILE} swift test --build-system native -c release --filter V2ZeroSwapTortureTests"
  fi
else
  if [[ "$EXPLICIT_COMMAND" == "0" && -z "$FILTER" && $# -eq 1 && "$1" != --* ]]; then
    FILTER="$1"
    shift
  fi
  if [[ $# -eq 0 ]]; then
    if [[ -n "$FILTER" ]]; then
      if [[ ! "$FILTER" =~ ^[A-Za-z0-9_.|]+$ ]]; then
        echo "error: invalid XCTest filter: $FILTER" >&2
        exit 64
      fi
      REMOTE_CMD="swift test --build-system native -c release --filter '$FILTER'"
    else
      echo "error: missing remote command after -- or XCTest filter" >&2
      exit 64
    fi
  else
    REMOTE_CMD="$*"
  fi
fi

if [[ "$NODE1_ONLY" == "1" && "$PAUSE_PROD" == "1" ]]; then
  echo "error: --node1-only cannot safely pause the four-node production ring" >&2
  exit 64
fi

ACTIVE_NODES=("${NODES[@]}")
if [[ "$NODE1_ONLY" == "1" ]]; then
  ACTIVE_NODES=(node1)
fi

if [[ "$DRY_RUN" == "1" ]]; then
  for rank in "${!ACTIVE_NODES[@]}"; do
    echo "[dry-run] ${ACTIVE_NODES[$rank]} rank=${rank} dir=${SOURCE_DIR} cmd=${REMOTE_CMD}"
  done
  exit 0
fi

SUDO_PASSWORD="${NODE_PASSWORD:-}"
if [[ -z "$SUDO_PASSWORD" ]] && command -v security >/dev/null 2>&1; then
  SUDO_PASSWORD="$(security find-generic-password -s NODE_PASSWORD -a nodes -w 2>/dev/null || true)"
fi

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

PROD_WAS_PAUSED=0

restore_prod() {
  local exit_rc=$?
  if [[ "$PROD_WAS_PAUSED" == "1" ]]; then
    echo "[run_v2_4node_test] launching production TTDD ranks 1..3 then 0 simultaneously..."
    local rank user
    for rank in 1 2 3; do
      user="node$((rank + 1))"
      ssh -T -o BatchMode=yes -o ConnectTimeout=8 "$user" \
        "cd /Users/${user}/Downloads/TTDD && ( nohup ./mistral-run/ttdd serve --engine mistral --rank ${rank} --packages /Users/${user}/Downloads/TTDD/models/mistral5nano-fast --port 8089 --timeout 300 >> /tmp/ttdd-watchdog-rank${rank}.log 2>&1 < /dev/null & ) && echo started-rank${rank}" || true
    done
    sleep 1
    ssh -T -o BatchMode=yes -o ConnectTimeout=8 node1 \
      "cd /Users/node1/Downloads/TTDD && ( nohup ./mistral-run/ttdd serve --engine mistral --rank 0 --packages /Users/node1/Downloads/TTDD/models/mistral5nano-fast --port 8089 --timeout 300 >> /tmp/ttdd-watchdog-rank0.log 2>&1 < /dev/null & ) && echo started-rank0" || true

    echo "[run_v2_4node_test] waiting for ${HEALTH_URL} to return 200 OK..."
    local ok=0
    for _ in $(seq 1 45); do
      if ssh -T -o BatchMode=yes -o ConnectTimeout=6 node1 \
        "curl -fsS --noproxy '*' --max-time 3 '$HEALTH_URL' >/dev/null 2>&1"; then
        ok=1
        break
      fi
      sleep 2
    done

    echo "[run_v2_4node_test] re-enabling production TTDD watchdog on node1..."
    ssh -T -o BatchMode=yes -o ConnectTimeout=8 node1 \
      "rm -f ~/Downloads/TTDD/run/ttdd-watchdog.paused /tmp/ttdd-watchdog.lock" || true
    remote_sudo node1 \
      "launchctl bootstrap system /Library/LaunchDaemons/com.pummelchen.tinytitan-watchdog.plist 2>/dev/null || true; launchctl kickstart -k system/com.pummelchen.tinytitan-watchdog 2>/dev/null || true" || true

    if [[ "$ok" == "1" ]]; then
      echo "[run_v2_4node_test] production TTDD healthy at ${HEALTH_URL}"
    else
      echo "[run_v2_4node_test] WARNING: ${HEALTH_URL} did not respond within 90s; watchdog active" >&2
    fi
  fi
  exit "$exit_rc"
}

trap restore_prod EXIT INT TERM

for node in "${ACTIVE_NODES[@]}"; do
  ssh -T -o BatchMode=yes -o ConnectTimeout=6 "$node" true
done

if [[ "$NODE1_ONLY" == "0" && "$PAUSE_PROD" == "0" ]]; then
  for rank in 0 1 2 3; do
    node="${NODES[$rank]}"
    if ssh -T -o BatchMode=yes -o ConnectTimeout=6 "$node" \
      "pgrep -f '^\\./(mistral-run|bin)/ttdd serve' >/dev/null 2>&1"; then
      echo "error: production ttdd serve is active on $node; use --pause-prod explicitly" >&2
      exit 1
    fi
  done
fi

if [[ "$PAUSE_PROD" == "1" ]]; then
  echo "[run_v2_4node_test] pausing production TTDD across ${NODES[*]}..."
  PROD_WAS_PAUSED=1
  remote_sudo node1 \
    "touch /Users/node1/Downloads/TTDD/run/ttdd-watchdog.paused 2>/dev/null || true; launchctl bootout system/com.pummelchen.tinytitan-watchdog 2>/dev/null || true; pkill -TERM -f '[t]tdd-watchdog[.]sh' 2>/dev/null || true; rm -rf /tmp/ttdd-watchdog.lock"
  for node in "${NODES[@]}"; do
    remote_sudo "$node" \
      "launchctl bootout system/com.pummelchen.tinytitan-serve-agent 2>/dev/null || true; pkill -TERM -f '[t]tdd-serve-supervisor\\.sh --rank' 2>/dev/null || true; pkill -TERM -f '^\\./(mistral-run|bin)/ttdd serve' 2>/dev/null || true"
  done
  sleep 2
  for node in "${NODES[@]}"; do
    remote_sudo "$node" \
      "pkill -KILL -f '^\\./(mistral-run|bin)/ttdd serve' 2>/dev/null || true"
  done
  sleep 1
fi

if [[ "$NODE1_ONLY" == "0" ]]; then
  tb4_tmp="$(mktemp -d /tmp/ttdd-v2-tb4.XXXXXX)"
  declare -a tb4_pids=()
  for rank in 0 1 2 3; do
    node="${NODES[$rank]}"
    (
      ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$node" \
        "cd ~/Downloads/TTDD && ./mistral-run/ttdd tb4-detect --rank ${rank}" \
        >"${tb4_tmp}/rank${rank}.out" 2>&1
    ) &
    tb4_pids[$rank]=$!
  done
  tb4_rc=0
  for rank in 0 1 2 3; do
    if ! wait "${tb4_pids[$rank]}"; then
      echo "error: TB4 discovery failed on ${NODES[$rank]}: $(cat "${tb4_tmp}/rank${rank}.out" 2>/dev/null || true)" >&2
      tb4_rc=1
    fi
  done
  if [[ "$tb4_rc" != "0" ]]; then
    rm -rf "$tb4_tmp"
    exit 1
  fi
  for rank in 0 1 2 3; do
    node="${NODES[$rank]}"
    peers="$(cat "${tb4_tmp}/rank${rank}.out")"
    peer_count="$(awk '/^en[0-9]+[[:space:]]+(->[[:space:]]*)?(rank)?[0-3]$/ { print $NF }' <<<"$peers" | sort -u | wc -l | tr -d ' ')"
    if [[ "$peer_count" -lt 2 ]]; then
      echo "error: $node does not report both raw-L2 ring peers: $peers" >&2
      rm -rf "$tb4_tmp"
      exit 1
    fi
  done
  rm -rf "$tb4_tmp"
fi

TB4_HOSTS=(127.0.0.1 10.44.12.2 10.44.23.2 10.44.41.2)
run_on_rank() {
  local rank="$1"
  local node="${NODES[$rank]}"
  local target_host="${TB4_HOSTS[$rank]}"
  ssh -T -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 "${node}@${target_host}" \
    "export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin TTDD_RANK=${rank} TTDD_V2_RANK=${rank} TTDD_V2_RANKS=4 TTDD_V2_NODE_DIR=\$HOME/Downloads/TTDD/models/mistral5nano-v2/node$((rank + 1)); cd ${SOURCE_DIR} || exit 78; ${REMOTE_CMD}"
}

if [[ "$NODE1_ONLY" == "1" ]]; then
  echo "=== [rank 0 / node1] ==="
  run_on_rank 0
elif [[ "$SEQUENTIAL" == "1" ]]; then
  for rank in 0 1 2 3; do
    echo "=== [rank ${rank} / ${NODES[$rank]}] ==="
    run_on_rank "$rank"
  done
else
  tmpdir="$(mktemp -d /tmp/ttdd-v2-4node.XXXXXX)"
  declare -a pids=()
  for rank in 0 1 2 3; do
    (
      run_on_rank "$rank" >"${tmpdir}/rank${rank}.log" 2>&1
    ) &
    pids[$rank]=$!
  done
  overall_rc=0
  for rank in 0 1 2 3; do
    if ! wait "${pids[$rank]}"; then
      overall_rc=1
    fi
  done
  for rank in 0 1 2 3; do
    echo "=== [rank ${rank} / ${NODES[$rank]}] ==="
    cat "${tmpdir}/rank${rank}.log"
  done
  rm -rf "$tmpdir"
  exit "$overall_rc"
fi
