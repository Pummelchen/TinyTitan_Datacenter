#!/bin/bash
# DHT-05 — light single-point trace capture on the 4-rank cluster. RUN ON node1 ONLY.
#
# Uses the instrumented lab binary (ttdd-dht-lab, built from dht-lab-src with the
# NanoDHTCapture DHT2 hook patch applied). Production bin/ttdd and bin/ttdd-test are
# NOT touched.
#
# Capture format (DHT2): per-rank binary files <prefix>.rank<N>.bin in TTDD_DHT_CAPTURE dir.
# Header: "DHT2" + UInt32 hiddenSize (8 bytes).
# Each record: UInt64 eaglePosition, Int32 inputTokenID, Int32 targetArgmaxID,
#              Float32 hidden[3072] = 12,304 B.
#
# Capture modes (CAPTURE_MODE env var):
#   both    — (Default) Prefill + Decode exact target-argmax EAGLE capture!
#             Leaves prefix cache ON (`TTDD_PREFIX_CACHE=1`) so the identical 970-token
#             Three-Role Agent system prompt is prefilled ONCE (not duplicated across 2,000+ prompts!)
#             and only unique user prompt tokens + decode tokens are prefilled & captured!
#             Pass `DISABLE_PREFIX_CACHE=1` if you want 100% full-prompt re-prefill.
#   prefill — Prefill-only harvest (`MAX_TOKENS=1`, `TTDD_DHT_CAPTURE_DECODE=0`):
#             Maximum unique-token harvest rate across prompts!
#   decode  — Decode-only capture (`TTDD_DHT_CAPTURE_PREFILL=0`).
#
# Multi-session concurrency (`CONCURRENCY` env var, default `2`, up to `4` with `MAX_SESSIONS=4`):
#   Runs `CONCURRENCY` parallel HTTP sessions against `continuous-four` for higher aggregate
#   harvest throughput (BUG-01 + BUG-03 fix).
#
# Usage (on node1):
#   ./eval/run_dht_capture.sh [run_name] [num_prompts]
#   CAPTURE_MODE=prefill CONCURRENCY=2 ./eval/run_dht_capture.sh run_pf 8
#   CAPTURE_MODE=both CONCURRENCY=4 MAX_SESSIONS=4 ./eval/run_dht_capture.sh run_d4 8
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # DraftHeadLab dir
TTDD_ROOT="${TTDD_ROOT:-$HOME/Downloads/TTDD}"
PORT="${TTDD_PORT:-8089}"
HEALTH_HOST="${TTDD_HEALTH_HOST:-100.121.201.101}"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/v1/models"
CAPTURE_MODE="${CAPTURE_MODE:-both}"
CONCURRENCY="${CONCURRENCY:-2}"
MAX_SESSIONS="${MAX_SESSIONS:-}"
SHARD_FILE="${SHARD_FILE:-$ROOT/data/shards/pilot-00000.jsonl}"
LOAD_TIMEOUT="${LOAD_TIMEOUT:-300}"
RUN_NAME="${1:-run1}"
NUM_PROMPTS="${2:-3}"

DISABLE_PREFIX_CACHE="${DISABLE_PREFIX_CACHE:-0}"
CACHE_OVERRIDE=""
if [[ "$DISABLE_PREFIX_CACHE" == "1" ]]; then
  CACHE_OVERRIDE="TTDD_CACHE_DISABLED=1 TTDD_PREFIX_CACHE=0"
fi

if [[ "$CAPTURE_MODE" == "prefill" ]]; then
  MAX_TOKENS="${MAX_TOKENS:-1}"
  MODE_ENV="TTDD_NANO_MTP=0 TTDD_DHT_CAPTURE_PREFILL=1 TTDD_DHT_CAPTURE_DECODE=0 $CACHE_OVERRIDE"
elif [[ "$CAPTURE_MODE" == "decode" ]]; then
  MAX_TOKENS="${MAX_TOKENS:-128}"
  MODE_ENV="TTDD_NANO_MTP=0 TTDD_DHT_CAPTURE_PREFILL=0 TTDD_DHT_CAPTURE_DECODE=1 $CACHE_OVERRIDE"
else
  MAX_TOKENS="${MAX_TOKENS:-128}"
  MODE_ENV="TTDD_NANO_MTP=0 TTDD_DHT_CAPTURE_PREFILL=1 TTDD_DHT_CAPTURE_DECODE=1 $CACHE_OVERRIDE"
fi

if [[ -n "$MAX_SESSIONS" ]]; then
  MODE_ENV="$MODE_ENV TTDD_NANO_MAX_SESSIONS=$MAX_SESSIONS"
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
  local capture_dir="$node_root/DraftHeadLab/capture/$RUN_NAME"
  local capture_prefix="$capture_dir/cap"
  local logfile="/tmp/dht05-rank${rank}-${RUN_NAME}.log"
  local command="cd '$node_root' && mkdir -p '$capture_dir' && rm -f '$logfile' '$capture_prefix'.rank${rank}.bin && set -a && . '$node_root/run/cluster.env' && set +a && ( nohup env $MODE_ENV TTDD_DHT_CAPTURE='$capture_prefix' MISTRAL_SERVE_TRACE_TIMING=1 '$node_root/ttdd-dht-lab' serve --engine mistral --max-context 1048576 --rank $rank --packages '$node_root/models/mistral5nano-fast' --port $PORT --timeout 300 >> '$logfile' 2>&1 < /dev/null & echo \$! > /tmp/dht05-rank${rank}.pid )"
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
        run_rank "$rank" "tail -n 20 /tmp/dht05-rank${rank}-${RUN_NAME}.log 2>/dev/null" || true
        return 1
      fi
    done
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

dispatch_prompts_parallel() {
  python3 - "$SHARD_FILE" "$NUM_PROMPTS" "$CONCURRENCY" "$HEALTH_URL" "http://${HEALTH_HOST}:${PORT}/v1/chat/completions" "$MAX_TOKENS" "$REPORTS" <<'PY'
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

shard_path, num_prompts, concurrency, health_url, chat_url, max_tokens, reports_dir = (
    Path(sys.argv[1]),
    int(sys.argv[2]),
    max(1, int(sys.argv[3])),
    sys.argv[4],
    sys.argv[5],
    int(sys.argv[6]),
    Path(sys.argv[7]),
)

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(health_url, timeout=10) as resp:
    model_id = json.loads(resp.read().decode("utf-8"))["data"][0]["id"]

prompts = []
with open(shard_path) as f:
    for line in f:
        if len(prompts) >= num_prompts:
            break
        rec = json.loads(line)
        prompts.append(rec.get("prompt") or rec.get("text") or "")

t0 = time.perf_counter()

def run_one(item):
    idx, prompt = item
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(chat_url, data=payload, headers={"Content-Type": "application/json"})
    req_t0 = time.perf_counter()
    with opener.open(req, timeout=900) as resp:
        body = resp.read()
    dt = time.perf_counter() - req_t0
    out_file = reports_dir / f"prompt{idx}_response.json"
    out_file.write_bytes(body)
    parsed = json.loads(body.decode("utf-8"))
    usage = parsed.get("usage", {})
    p_tok = int(usage.get("prompt_tokens", 0))
    c_tok = int(usage.get("completion_tokens", 0))
    print(f"[dht05] prompt {idx}: prompt_tok={p_tok} completion_tok={c_tok} wall={dt:.2f}s", flush=True)
    return p_tok, c_tok

total_p = 0
total_c = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
    for p_tok, c_tok in pool.map(run_one, enumerate(prompts)):
        total_p += p_tok
        total_c += c_tok

wall = max(1e-6, time.perf_counter() - t0)
summary = {
    "num_prompts": len(prompts),
    "concurrency": concurrency,
    "max_tokens": max_tokens,
    "prompt_tokens_total": total_p,
    "completion_tokens_total": total_c,
    "wall_seconds": round(wall, 3),
    "effective_prompt_plus_decode_tok_s": round((total_p + total_c) / wall, 2),
}
(reports_dir / "harvest_summary.json").write_text(json.dumps(summary, indent=2))
print(f"[dht05] harvest summary: {json.dumps(summary)}", flush=True)
PY
}

verify_capture() {
  log "verifying DHT2 capture files on all ranks..."
  local all_ok=1
  local rank0_md5=""
  for rank in 0 1 2 3; do
    local node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
    local capfile="$node_root/DraftHeadLab/capture/$RUN_NAME/cap.rank${rank}.bin"
    if run_rank "$rank" "test -f '$capfile'"; then
      local size md5 magic
      size=$(run_rank "$rank" "stat -f%z '$capfile'")
      magic=$(run_rank "$rank" "head -c 4 '$capfile'")
      md5=$(run_rank "$rank" "md5 -q '$capfile'")
      local rec_bytes=12304
      if [[ "$magic" == "DHT1" ]]; then rec_bytes=12300; fi
      local records=$(( (size - 8) / rec_bytes ))
      log "rank $rank: magic=$magic size=$size bytes records=$records md5=$md5"
      if [[ "$rank" == "0" ]]; then
        rank0_md5="$md5"
        if [[ $records -le 0 ]]; then
          log "ERROR: rank 0 captured 0 records!"
          all_ok=0
        fi
      elif [[ "$md5" != "$rank0_md5" ]]; then
        log "ERROR: rank $rank MD5 ($md5) != rank 0 MD5 ($rank0_md5)"
        all_ok=0
      fi
    else
      log "ERROR: rank $rank capture file MISSING ($capfile)"
      all_ok=0
    fi
  done
  return $((1 - all_ok))
}

log "=== DHT-05 capture run: $RUN_NAME ($NUM_PROMPTS prompts, mode=$CAPTURE_MODE, concurrency=$CONCURRENCY) ==="
stop_ranks
start_ranks
if ! wait_healthy; then
  log "ERROR: cluster did not become healthy within ${LOAD_TIMEOUT}s — aborting"
  stop_ranks
  exit 1
fi
log "cluster healthy"

dispatch_prompts_parallel

sleep 2
grep -h "NANO_CONTINUOUS4_EPOCH" "/tmp/dht05-rank0-${RUN_NAME}.log" > "$REPORTS/epoch.txt" || true
if grep -q "swapOut=[1-9]" "$REPORTS/epoch.txt" 2>/dev/null; then
  log "ERROR: swapOut detected in $REPORTS/epoch.txt!"
  cat "$REPORTS/epoch.txt"
  stop_ranks
  exit 1
fi

log "requests complete, verifying capture files..."
if verify_capture; then
  log "capture verification PASS (all 4 ranks byte-identical, zero swapouts)"
else
  log "capture verification FAIL"
  stop_ranks
  exit 1
fi

stop_ranks
log "done. Capture files in $CAPTURE_DIR on each node"
