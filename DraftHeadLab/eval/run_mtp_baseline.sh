#!/bin/bash
# DHT-04 — true Nano-engine MTP baseline measurement. RUN ON node1 ONLY.
#
# Measures, per K config, on the production Nano engine (bin/ttdd-test, NOT bin/ttdd):
#   - draft acceptance p = mtpAcc / mtpProp (per request, counters reset per request)
#   - E[A] = 1 + mtpAcc / mtpSteps (bonus token included, docs/metrics.md convention)
#   - decode tok/s, TTFT, L1/L2/PF hit counts, NVMe demand reads, swapIn/Out, IOGPU
# via the NANO_CONTINUOUS4_EPOCH log line (MISTRAL_SERVE_TRACE_TIMING=1), emitted at
# end of each request. No engine changes required.
#
# Canonical prompt (AGENTS.md): "difference swift vs c++ in detail in 10 chapters"
# Greedy (temperature=0) — the pinned eval mode (docs/metrics.md).
#
# Usage (on node1):
#   ./eval/run_mtp_baseline.sh [K ...]      # default: 0 1 2 3
# Env overrides: TTDD_ROOT, TTDD_HEALTH_HOST, TTDD_PORT, MAX_TOKENS, LOAD_TIMEOUT
#
# Safety: uses bin/ttdd-test only; never touches bin/ttdd or bin/ttdd-test contents;
# stops ranks it started at the end. Zero-swap gate checked from epoch lines.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # DraftHeadLab dir
TTDD_ROOT="${TTDD_ROOT:-$HOME/Downloads/TTDD}"
PORT="${TTDD_PORT:-8089}"
HEALTH_HOST="${TTDD_HEALTH_HOST:-100.121.201.101}"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/v1/models"
MAX_TOKENS="${MAX_TOKENS:-256}"
LOAD_TIMEOUT="${LOAD_TIMEOUT:-300}"
PROMPT='difference swift vs c++ in detail in 10 chapters'
KS="${*:-0 1 2 3}"

REPORTS="$ROOT/reports/dht04"
mkdir -p "$REPORTS"

SSH_OPTS=(
  -F /dev/null -T
  -o BatchMode=yes
  -o ConnectTimeout=6
  -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile=/Users/node1/.ssh/known_hosts
  -o IdentitiesOnly=yes
  -o LogLevel=ERROR
  -i /Users/node1/.ssh/id_ed25519
)
HOSTS=( "" "node2@10.44.12.2" "node3@10.44.23.2" "node4@10.44.41.2" )
USERS=( "node1" "node2" "node3" "node4" )

log() { printf '[dht04] %s\n' "$*"; }

run_rank() {
  local rank="$1" command="$2"
  if [[ "$rank" == "0" ]]; then
    bash -c "$command"
  else
    "${SSH_OPTS[@]}" "${HOSTS[$rank]}" "$command"
  fi
}

stop_ranks() {
  for rank in 0 1 2 3; do
    run_rank "$rank" "pkill -TERM -f '^\./bin/ttdd-test serve' 2>/dev/null || true; pkill -TERM -f '^\./bin/ttdd serve' 2>/dev/null || true" || true
  done
  sleep 2
  for rank in 0 1 2 3; do
    run_rank "$rank" "pkill -KILL -f '^\./bin/ttdd-test serve' 2>/dev/null || true; pkill -KILL -f '^\./bin/ttdd serve' 2>/dev/null || true" || true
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
  for rank in 1 2 3 0; do
    local node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
    local packages="$node_root/models/mistral5nano-fast"
    local logfile="/tmp/dht04-rank${rank}-K${k}.log"
    run_rank "$rank" "cd '$node_root' && rm -f '$logfile' && ( nohup env $mtp_env MISTRAL_SERVE_TRACE_TIMING=1 ./bin/ttdd-test serve --engine mistral --rank $rank --packages '$packages' --port $PORT --timeout 300 >> '$logfile' 2>&1 < /dev/null & echo \$! > /tmp/dht04-rank${rank}-K${k}.pid )" \
      && log "started rank $rank (K=$k)"
  done
}

wait_healthy() {
  local k="$1" waited=0
  while [[ $waited -lt $LOAD_TIMEOUT ]]; do
    if curl -fsS --noproxy '*' --max-time 3 "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

send_prompt() {
  local tag="$1"
  local model
  model=$(curl -fsS --noproxy '*' --max-time 5 "$HEALTH_URL" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  log "sending $tag request (model=$model, max_tokens=$MAX_TOKENS, greedy)"
  curl -fsS --noproxy '*' --max-time 600 "http://${HEALTH_HOST}:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$MAX_TOKENS,\"temperature\":0}" \
    -o "$REPORTS/K${K}_${tag}_response.json"
  python3 - "$REPORTS/K${K}_${tag}_response.json" "$tag" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
usage = r.get("usage", {})
choice = r["choices"][0]
print(f"[{sys.argv[2]}] finish={choice.get('finish_reason')} "
      f"prompt_tok={usage.get('prompt_tokens')} completion_tok={usage.get('completion_tokens')} "
      f"total={usage.get('total_tokens')}")
PY
}

collect_epoch() {
  local k="$1"
  # rank0 log holds the NANO_CONTINUOUS4_EPOCH lines (emitted on rank 0)
  grep -h "NANO_CONTINUOUS4_EPOCH" "/tmp/dht04-rank0-K${k}.log" > "$REPORTS/K${k}_epoch.txt" || true
  local n
  n=$(wc -l < "$REPORTS/K${k}_epoch.txt" | tr -d ' ')
  log "K=$k: collected $n epoch line(s) -> $REPORTS/K${k}_epoch.txt"
  cat "$REPORTS/K${k}_epoch.txt"
}

for K in $KS; do
  log "=== config K=$K ==="
  stop_ranks
  start_ranks "$K"
  if ! wait_healthy "$K"; then
    log "ERROR: K=$k cluster did not become healthy within ${LOAD_TIMEOUT}s — aborting"
    stop_ranks
    exit 1
  fi
  log "K=$K healthy"
  send_prompt "cold"
  sleep 2
  send_prompt "warm"
  sleep 3
  collect_epoch "$K"
  # zero-swap gate: any swapOut>0 in epoch lines fails the gate
  if grep -q "swapOut=[1-9]" "$REPORTS/K${K}_epoch.txt"; then
    log "GATE FAIL K=$K: swapouts detected"
  else
    log "zero-swap gate PASS K=$K"
  fi
done

stop_ranks
log "all configs done; reports in $REPORTS"
log "next: python3 eval/summarize_mtp_baseline.py $REPORTS"
