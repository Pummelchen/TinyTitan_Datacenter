#!/bin/bash
# DHT-05 — light single-point trace capture on the 4-rank cluster. RUN ON node1 ONLY.
#
# Uses the instrumented lab binary (ttdd-dht-lab, built from dht-lab-src with the
# NanoDHTCapture hook patch applied). Production bin/ttdd and bin/ttdd-test are
# NOT touched.
#
# Capture format: per-rank binary files <prefix>.rank<N>.bin in TTDD_DHT_CAPTURE dir.
# Each record: UInt64 position, Int32 tokenID, Float32 hidden[3072] = 12,300 B.
# Header: "DHT1" + UInt32 hiddenSize.
#
# Bring-up mirrors ttdd-watchdog.sh restart_all() (proven sequence):
#   stop all -> start ranks 1,2,3 over ssh -> sleep -> start rank 0 -> health wait.
#
# Capture modes (CAPTURE_MODE env var):
#   decode  — MTP OFF (TTDD_NANO_MTP=0), hook at advanceSingleToken.
#             One record per generated token. ~12-17 tok/s.
#   prefill — MTP ON (TTDD_NANO_MTP=1), hook at advancePrefillChunk.
#             N-1 records per prefill chunk (all input tokens).
#             ~49-56 tok/s, ~3-4x more data per prompt.
#   Default: decode
#
# Greedy (temperature=0). Prompts sourced from pilot shards.
#
# Usage (on node1):
#   ./eval/run_dht_capture.sh [run_name] [num_prompts]
#   CAPTURE_MODE=prefill ./eval/run_dht_capture.sh run2 3
#   default: run1, 3 prompts from pilot-00000.jsonl
#
# Safety: uses ttdd-dht-lab only; stops the ranks it started at the end.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # DraftHeadLab dir
TTDD_ROOT="${TTDD_ROOT:-$HOME/Downloads/TTDD}"
PORT="${TTDD_PORT:-8089}"
HEALTH_HOST="${TTDD_HEALTH_HOST:-100.121.201.101}"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/v1/models"
MAX_TOKENS="${MAX_TOKENS:-128}"
LOAD_TIMEOUT="${LOAD_TIMEOUT:-300}"
RUN_NAME="${1:-run1}"
NUM_PROMPTS="${2:-3}"
CAPTURE_MODE="${CAPTURE_MODE:-decode}"

if [[ "$CAPTURE_MODE" == "prefill" ]]; then
  MTP_ENV="TTDD_NANO_MTP=1"
else
  MTP_ENV="TTDD_NANO_MTP=0"
fi

CAPTURE_DIR="$TTDD_ROOT/DraftHeadLab/capture/$RUN_NAME"
LAB_BINARY="$TTDD_ROOT/ttdd-dht-lab"
REPORTS="$ROOT/reports/dht05/$RUN_NAME"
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

log() { printf '[dht05] %s\n' "$*"; }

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

start_one_rank() {
  local rank="$1"
  local node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
  local capture_prefix="$node_root/DraftHeadLab/capture/$RUN_NAME/cap"
  local logfile="/tmp/dht05-rank${rank}-${RUN_NAME}.log"
  local command="cd '$node_root' && rm -f '$logfile' '$capture_prefix'.rank${rank}.bin && set -a && . '$node_root/run/cluster.env' && set +a && ( nohup env $MTP_ENV TTDD_DHT_CAPTURE='$capture_prefix' MISTRAL_SERVE_TRACE_TIMING=1 '$node_root/ttdd-dht-lab' serve --engine mistral --max-context 1048576 --rank $rank --packages '$node_root/models/mistral5nano-fast' --port $PORT --timeout 300 >> '$logfile' 2>&1 < /dev/null & echo \$! > /tmp/dht05-rank${rank}.pid )"
  run_rank "$rank" "$command" && log "started rank $rank"
}

start_ranks() {
  for rank in 1 2 3; do
    start_one_rank "$rank"
  done
  sleep 3
  start_one_rank 0
}

wait_healthy() {
  local waited=0
  while [[ $waited -lt $LOAD_TIMEOUT ]]; do
    if curl -fsS --noproxy '*' --max-time 3 "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    for rank in 0 1 2 3; do
      if ! run_rank "$rank" "pgrep -f 'ttdd-dht-lab serve.*--rank $rank' >/dev/null 2>&1"; then
        log "ERROR: rank $rank died during startup; log tail:"
        run_rank "$rank" "tail -n 15 /tmp/dht05-rank${rank}-${RUN_NAME}.log 2>/dev/null" || true
        return 1
      fi
    done
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

# Load prompts from the first pilot shard
load_prompts() {
  local shard="$ROOT/data/shards/pilot-00000.jsonl"
  python3 - "$shard" "$NUM_PROMPTS" <<'PY'
import json, sys
shard, n = sys.argv[1], int(sys.argv[2])
prompts = []
with open(shard) as f:
    for line in f:
        if len(prompts) >= n:
            break
        rec = json.loads(line)
        prompts.append(rec["prompt"])
for i, p in enumerate(prompts):
    # Escape for JSON embedding
    escaped = p.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')
    print(f"{i}\t{escaped}")
PY
}

send_prompt() {
  local idx="$1" prompt_json="$2"
  local model
  model=$(curl -fsS --noproxy '*' --max-time 5 "$HEALTH_URL" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  log "sending prompt $idx (model=$model, max_tokens=$MAX_TOKENS, greedy)"
  curl -fsS --noproxy '*' --max-time 900 "http://${HEALTH_HOST}:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"$prompt_json\"}],\"max_tokens\":$MAX_TOKENS,\"temperature\":0}" \
    -o "$REPORTS/prompt${idx}_response.json" 2>&1 || log "WARN: prompt $idx request failed"
  sleep 1
}

verify_capture() {
  log "verifying capture files on all ranks..."
  local all_ok=1
  for rank in 0 1 2 3; do
    local node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
    local capfile="$node_root/DraftHeadLab/capture/$RUN_NAME/cap.rank${rank}.bin"
    local result
    result=$(run_rank "$rank" "ls -la '$capfile' 2>/dev/null && echo OK || echo MISSING")
    if echo "$result" | grep -q "OK"; then
      local size
      size=$(run_rank "$rank" "stat -f%z '$capfile' 2>/dev/null")
      local records=$(( (size - 8) / 12300 ))
      log "rank $rank: $size bytes, ~$records records"
    else
      log "ERROR: rank $rank capture file MISSING"
      all_ok=0
    fi
  done
  return $((1 - all_ok))
}

# Main
log "=== DHT-05 capture run: $RUN_NAME ($NUM_PROMPTS prompts, mode=$CAPTURE_MODE) ==="
stop_ranks
start_ranks
if ! wait_healthy; then
  log "ERROR: cluster did not become healthy within ${LOAD_TIMEOUT}s — aborting"
  stop_ranks
  exit 1
fi
log "cluster healthy"

# Send prompts
while IFS=$'\t' read -r idx prompt_json; do
  send_prompt "$idx" "$prompt_json"
done < <(load_prompts)

sleep 3
log "requests complete, verifying capture files..."
if verify_capture; then
  log "capture verification PASS"
else
  log "capture verification FAIL"
  stop_ranks
  exit 1
fi

stop_ranks
log "done. Capture files in $CAPTURE_DIR on each node"
log "next: copy capture files to MacBook and run pipeline/harvest/read_capture.py"
