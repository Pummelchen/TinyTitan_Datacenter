#!/bin/bash
# DHT-04 — true Nano-engine MTP baseline measurement. RUN ON node1 ONLY.
#
# Measures, per K config, on the production Nano engine config (bin/ttdd-test binary,
# same code as production; bin/ttdd itself is NOT touched — other AI owns it):
#   - draft acceptance p = mtpAcc / mtpProp (per request; counters reset per request)
#   - E[A] = 1 + mtpAcc / mtpSteps (bonus token included, docs/metrics.md convention)
#   - decode tok/s, L1/L2/PF hits, NVMe demand reads, swapIn/Out, IOGPU
# via the NANO_CONTINUOUS4_EPOCH log line (MISTRAL_SERVE_TRACE_TIMING=1), emitted at
# end of each request on rank 0. No engine changes required.
#
# Bring-up mirrors ttdd-watchdog.sh restart_all() (the proven-working sequence):
#   stop all -> start ranks 1,2,3 over ssh -> sleep -> start rank 0 -> health wait.
# Serve args mirror production: --engine mistral --max-context 1048576.
# Env: run/cluster.env sourced on every rank (production profile) + per-K MTP overrides.
#
# Canonical prompt (AGENTS.md): "difference swift vs c++ in detail in 10 chapters"
# Greedy (temperature=0) — the pinned eval mode (docs/metrics.md).
#
# Usage (on node1):
#   ./eval/run_mtp_baseline.sh [K ...]      # default: 0 1 2 3
# Env overrides: TTDD_ROOT, TTDD_HEALTH_HOST, TTDD_PORT, MAX_TOKENS, LOAD_TIMEOUT
#
# Safety: uses bin/ttdd-test only; never modifies any binary; stops the ranks it
# started at the end. Zero-swap gate checked from epoch lines.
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

# NOTE: unlike start-ttdd-test.sh (which is missing the leading `ssh` in its
# SSH_OPTS array — latent bug, reported to owner), this array is complete.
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
  # ranks 1..3 first (watchdog restart_all order), then rank 0 after a grace sleep
  for rank in 1 2 3; do
    start_one_rank "$rank" "$k" "$mtp_env"
  done
  sleep 3
  start_one_rank 0 "$k" "$mtp_env"
}

start_one_rank() {
  local rank="$1" k="$2" mtp_env="$3"
  local node_root="/Users/${USERS[$rank]}/Downloads/TTDD"
  local logfile="/tmp/dht04-rank${rank}-K${k}.log"
  # source production cluster.env (set -a exports), then apply MTP overrides
  local command="cd '$node_root' && rm -f '$logfile' && set -a && . '$node_root/run/cluster.env' && set +a && ( nohup env $mtp_env MISTRAL_SERVE_TRACE_TIMING=1 ./bin/ttdd-test serve --engine mistral --max-context 1048576 --rank $rank --packages '$node_root/models/mistral5nano-fast' --port $PORT --timeout 300 >> '$logfile' 2>&1 < /dev/null & echo \$! > /tmp/dht04-rank${rank}-K${k}.pid )"
  run_rank "$rank" "$command" && log "started rank $rank (K=$k)"
}

wait_healthy() {
  local k="$1" waited=0
  while [[ $waited -lt $LOAD_TIMEOUT ]]; do
    if curl -fsS --noproxy '*' --max-time 3 "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    # fail fast if any rank process died
    for rank in 0 1 2 3; do
      if ! run_rank "$rank" "pgrep -f 'ttdd-test serve.*--rank $rank' >/dev/null 2>&1"; then
        log "ERROR: rank $rank process died during K=$k startup; log tail:"
        run_rank "$rank" "tail -n 15 /tmp/dht04-rank${rank}-K${k}.log 2>/dev/null" || true
        return 1
      fi
    done
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

send_prompt() {
  local k="$1" tag="$2"
  local model
  model=$(curl -fsS --noproxy '*' --max-time 5 "$HEALTH_URL" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  log "K=$k sending $tag request (model=$model, max_tokens=$MAX_TOKENS, greedy)"
  curl -fsS --noproxy '*' --max-time 900 "http://${HEALTH_HOST}:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$MAX_TOKENS,\"temperature\":0}" \
    -o "$REPORTS/K${k}_${tag}_response.json"
  python3 - "$REPORTS/K${k}_${tag}_response.json" "$k" "$tag" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
usage = r.get("usage", {})
choice = r["choices"][0]
print(f"[K={sys.argv[2]} {sys.argv[3]}] finish={choice.get('finish_reason')} "
      f"prompt_tok={usage.get('prompt_tokens')} completion_tok={usage.get('completion_tokens')} "
      f"total={usage.get('total_tokens')}")
PY
}

collect_epoch() {
  local k="$1"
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
    log "ERROR: K=$K cluster did not become healthy within ${LOAD_TIMEOUT}s — aborting"
    stop_ranks
    exit 1
  fi
  log "K=$K healthy"
  send_prompt "$K" "cold"
  sleep 2
  send_prompt "$K" "warm"
  sleep 3
  collect_epoch "$K"
  if grep -q "swapOut=[1-9]" "$REPORTS/K${K}_epoch.txt"; then
    log "GATE FAIL K=$K: swapouts detected"
  else
    log "zero-swap gate PASS K=$K"
  fi
done

stop_ranks
log "all configs done; reports in $REPORTS"
log "next: python3 eval/summarize_mtp_baseline.py $REPORTS"
