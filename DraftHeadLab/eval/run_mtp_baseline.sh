#!/bin/bash
# DHT-04 / BUG-05 / BUG-06 — true Nano-engine MTP baseline measurement. RUN ON node1 ONLY.
#
# Supports:
#   - `SAMPLING_MODE=greedy` (default: `temperature=0`)
#   - `SAMPLING_MODE=stochastic` (`temperature=0.7, min_p=0.05, seed=42`, BUG-05)
#   - `SESSIONS=1` (default solo canonical prompt)
#   - `SESSIONS=2` (concurrent 2-session D=2 aggregate baseline on canonical Swift/C++ + Rust/Go prompts, BUG-06)
#   - `REPORT_PREFIX` (default: auto-derived `"K"` for greedy D=1, `"stoch_K"` for stochastic D=1, `"D2_K"` for D=2)
#
# Safety: uses `bin/ttdd-test` only; never modifies `bin/ttdd` or `bin/ttdd-test`; stops ranks at end.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # DraftHeadLab dir
TTDD_ROOT="${TTDD_ROOT:-$HOME/Downloads/TTDD}"
PORT="${TTDD_PORT:-8089}"
HEALTH_HOST="${TTDD_HEALTH_HOST:-100.121.201.101}"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/v1/models"
MAX_TOKENS="${MAX_TOKENS:-256}"
LOAD_TIMEOUT="${LOAD_TIMEOUT:-300}"
SAMPLING_MODE="${SAMPLING_MODE:-greedy}"
SESSIONS="${SESSIONS:-1}"
PROMPT_0='difference swift vs c++ in detail in 10 chapters'
PROMPT_1='difference rust vs go in detail in 10 chapters'
KS="${*:-0 1 2 3}"

if [[ -z "${REPORT_PREFIX:-}" ]]; then
  if [[ "$SESSIONS" == "2" ]]; then
    if [[ "$SAMPLING_MODE" == "stochastic" ]]; then
      REPORT_PREFIX="D2_stoch_K"
    else
      REPORT_PREFIX="D2_K"
    fi
  elif [[ "$SAMPLING_MODE" == "stochastic" ]]; then
    REPORT_PREFIX="stoch_K"
  else
    REPORT_PREFIX="K"
  fi
fi

REPORTS="$ROOT/reports/dht04"
mkdir -p "$REPORTS"

SSH=(ssh -F /dev/null -T
  -o BatchMode=yes
  -o ConnectTimeout=6
  -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile=/Users/node1/.ssh/known_hosts
  -o IdentitiesOnly=yes
  -o LogLevel=ERROR
  -i /Users/node1/.ssh/id_ed25519)
HOSTS=( "" "node2@10.44.12.2" "node3@10.44.23.2" "node4@10.44.41.2" )
USERS=( "node1" "node2" "node3" "node4" )

log() { printf '[dht04] %s\n' "$*"; }

run_rank() {
  local rank="$1" command="$2"
  if [[ "$rank" == "0" ]]; then
    bash -c "$command"
  else
    "${SSH[@]}" "${HOSTS[$rank]}" "$command"
  fi
}

stop_ranks() {
  for rank in 0 1 2 3; do
    run_rank "$rank" "pkill -TERM -f 'ttdd-dht-lab serve' 2>/dev/null || true; pkill -TERM -f '^\./bin/ttdd-test serve' 2>/dev/null || true; pkill -TERM -f '^\./bin/ttdd serve' 2>/dev/null || true" || true
  done
  sleep 2
  for rank in 0 1 2 3; do
    run_rank "$rank" "pkill -KILL -f 'ttdd-dht-lab serve' 2>/dev/null || true; pkill -KILL -f '^\./bin/ttdd-test serve' 2>/dev/null || true; pkill -KILL -f '^\./bin/ttdd serve' 2>/dev/null || true" || true
  done
  sleep 1
}

start_ranks() {
  local k="$1"
  local mtp_env
  if [[ "$k" == "0" ]]; then
    mtp_env="TTDD_NANO_MTP=0"
  else
    mtp_env="TTDD_NANO_MTP=1 TTDD_NANO_MTP_K=$k"
  fi
  if [[ "$SESSIONS" -ge 2 ]]; then
    mtp_env="$mtp_env TTDD_NANO_MAX_SESSIONS=$SESSIONS"
  fi
  for rank in 1 2 3; do
    start_one_rank "$rank" "$k" "$mtp_env"
  done
  sleep 3
  start_one_rank 0 "$k" "$mtp_env"
}

start_one_rank() {
  local rank="$1" k="$2" mtp_env="$3"
  local node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
  local logfile="/tmp/dht04-rank${rank}-${REPORT_PREFIX}${k}.log"
  local command="cd '$node_root' && rm -f '$logfile' && set -a && . '$node_root/run/cluster.env' && set +a && ( nohup env $mtp_env MISTRAL_SERVE_TRACE_TIMING=1 ./bin/ttdd-test serve --engine mistral --max-context 1048576 --rank $rank --packages '$node_root/models/mistral5nano-fast' --port $PORT --timeout 300 >> '$logfile' 2>&1 < /dev/null & echo \$! > /tmp/dht04-rank${rank}-${REPORT_PREFIX}${k}.pid )"
  run_rank "$rank" "$command" && log "started rank $rank (${REPORT_PREFIX}${k})"
}

wait_healthy() {
  local k="$1" waited=0
  while [[ $waited -lt $LOAD_TIMEOUT ]]; do
    if curl -fsS --noproxy '*' --max-time 3 "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    for rank in 0 1 2 3; do
      if ! run_rank "$rank" "pgrep -f 'ttdd-test serve.*--rank $rank' >/dev/null 2>&1"; then
        log "ERROR: rank $rank process died during ${REPORT_PREFIX}${k} startup; log tail:"
        run_rank "$rank" "tail -n 15 /tmp/dht04-rank${rank}-${REPORT_PREFIX}${k}.log 2>/dev/null" || true
        return 1
      fi
    done
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

send_wave() {
  local k="$1" tag="$2"
  local label="${REPORT_PREFIX}${k}"
  python3 - "$HEALTH_URL" "http://${HEALTH_HOST}:${PORT}/v1/chat/completions" "$SAMPLING_MODE" "$SESSIONS" "$MAX_TOKENS" "$PROMPT_0" "$PROMPT_1" "$REPORTS" "$label" "$tag" <<'PY'
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

(
    health_url,
    chat_url,
    sampling_mode,
    sessions,
    max_tokens,
    prompt_0,
    prompt_1,
    reports_dir,
    label,
    tag,
) = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
    int(sys.argv[5]),
    sys.argv[6],
    sys.argv[7],
    Path(sys.argv[8]),
    sys.argv[9],
    sys.argv[10],
)

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(health_url, timeout=10) as resp:
    model_id = json.loads(resp.read().decode("utf-8"))["data"][0]["id"]

prompts = [prompt_0] if sessions <= 1 else [prompt_0, prompt_1]

def one_req(item):
    idx, prompt = item
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if sampling_mode == "stochastic":
        body["temperature"] = 0.7
        body["min_p"] = 0.05
        body["seed"] = 42 + idx
    else:
        body["temperature"] = 0
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with opener.open(req, timeout=900) as resp:
        raw = resp.read()
    dt = time.perf_counter() - t0
    suffix = "" if sessions <= 1 else f"_s{idx}"
    out_file = reports_dir / f"{label}_{tag}{suffix}_response.json"
    out_file.write_bytes(raw)
    r = json.loads(raw.decode("utf-8"))
    usage = r.get("usage", {})
    choice = r["choices"][0]
    print(
        f"[{label} {tag}{suffix}] mode={sampling_mode} finish={choice.get('finish_reason')} "
        f"prompt_tok={usage.get('prompt_tokens')} completion_tok={usage.get('completion_tokens')} "
        f"wall={dt:.2f}s",
        flush=True,
    )

with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
    list(pool.map(one_req, enumerate(prompts)))
PY
}

collect_epoch() {
  local k="$1"
  local label="${REPORT_PREFIX}${k}"
  grep -h "NANO_CONTINUOUS4_EPOCH" "/tmp/dht04-rank0-${label}.log" > "$REPORTS/${label}_epoch.txt" || true
  local n
  n=$(wc -l < "$REPORTS/${label}_epoch.txt" | tr -d ' ')
  log "${label}: collected $n epoch line(s) -> $REPORTS/${label}_epoch.txt"
  cat "$REPORTS/${label}_epoch.txt"
}

for K in $KS; do
  log "=== config ${REPORT_PREFIX}${K} (mode=$SAMPLING_MODE, sessions=$SESSIONS) ==="
  stop_ranks
  start_ranks "$K"
  if ! wait_healthy "$K"; then
    log "ERROR: ${REPORT_PREFIX}${K} cluster did not become healthy within ${LOAD_TIMEOUT}s — aborting"
    stop_ranks
    exit 1
  fi
  log "${REPORT_PREFIX}${K} healthy"
  send_wave "$K" "cold"
  sleep 2
  send_wave "$K" "warm"
  sleep 3
  collect_epoch "$K"
  if grep -q "swapOut=[1-9]" "$REPORTS/${REPORT_PREFIX}${K}_epoch.txt"; then
    log "GATE FAIL ${REPORT_PREFIX}${K}: swapouts detected"
  else
    log "zero-swap gate PASS ${REPORT_PREFIX}${K}"
  fi
done

stop_ranks
log "all configs done; reports in $REPORTS"
log "next: python3 eval/summarize_mtp_baseline.py $REPORTS"
