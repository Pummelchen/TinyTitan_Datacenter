#!/bin/zsh
# Four-rank `ttdd serve` A/B arm runner.
#
# Usage: tools/serve_ab.sh <label> [max-tokens] [ENV=VALUE ...]
#   <label>       evidence tag; logs land in benchmark-results/<label>-rank<r>.log on each node
#   [max-tokens]  generated tokens (default 128)
#   [ENV=VALUE]   extra environment applied to every rank, e.g. TTDD_MISS_EARLY_PF=1
# Set TTDD_AB_TWICE=1 in the caller environment to send a second, warm request
# before the ranks are stopped. Both requests use the same body.
# Set TTDD_AB_BODY_FILE=<local JSON> to send an arbitrary OpenAI chat request;
# TTDD_AB_ENDPOINT overrides the endpoint (default /v1/chat/completions).
#
# Starts the four ranks, waits for readiness, sends the canonical benchmark prompt,
# captures the response and the TP4 fast-audit line, then stops the ranks. A launch,
# request, verification or fast-audit failure owns the launched ranks and stops them.

set -e
LABEL="${1:?usage: serve_ab.sh <label> [max-tokens] [ENV=VALUE ...]}"
shift
MAX_TOKENS=128
if [[ $1 == <-> ]]; then
  MAX_TOKENS=$1
  shift
fi
[[ $LABEL =~ '^[a-zA-Z0-9][a-zA-Z0-9._-]*$' ]] || { echo "invalid run label" >&2; exit 2 }
[[ $MAX_TOKENS =~ '^[1-9][0-9]{0,5}$' ]] && (( MAX_TOKENS <= 262144 )) || {
  echo "invalid token count" >&2
  exit 2
}
EXTRA_ENV=""
for assignment in "$@"; do
  [[ $assignment =~ '^[a-zA-Z_][a-zA-Z0-9_]*=' ]] || { echo "expected NAME=VALUE" >&2; exit 2 }
  EXTRA_ENV+=" ${(qq)assignment}"
done
typeset -a rank_pids

HOSTS=(node1 node2 node3 node4)
MODEL='qwen3.8-flash-next-hybrid'
PROMPT='difference swift vs c++ in detail in 10 chapters'
CAPACITY=3400
ANE_PREFILL_ARGS=""
if [[ -n ${TTDD_AB_ANE_PREFILL_ROOT:-} ]]; then
  ANE_PREFILL_ARGS=" --ane-prefill ${TTDD_AB_ANE_PREFILL_ROOT}"
fi

echo "== preflight =="
for h in $HOSTS; do
  ssh -o BatchMode=yes -o ConnectTimeout=5 $h true || { echo "node unreachable: $h" >&2; exit 1 }
  console=$(ssh -o BatchMode=yes $h 'stat -f %Su /dev/console')
  route=$(ssh -o BatchMode=yes $h 'route -n get default | awk "/interface:/{print \$2}"')
  swap=$(ssh -o BatchMode=yes $h 'sysctl -n vm.swapusage')
  stray=$(ssh -o BatchMode=yes $h 'pgrep -x ttdd | wc -l | tr -d " "')
  bpf=$(ssh -o BatchMode=yes $h '[ -r /dev/bpf0 ] && [ -w /dev/bpf0 ] && echo ok || echo deny')
  echo "   $h console=$console route=$route swap=[$swap] ttdd=$stray bpf=$bpf"
  [[ $route == en1 ]] || { echo "default route is not en1 on $h" >&2; exit 1 }
  [[ $stray == 0 ]] || { echo "stray ttdd process on $h" >&2; exit 1 }
  [[ $bpf == ok ]] || { echo "BPF access denied on $h" >&2; exit 1 }
done

echo "== launch ($LABEL, max_tokens=$MAX_TOKENS) =="
cleanup_required=0
stop_launched_ranks() {
  local r h pid failed=0
  for ((r=0; r<${#rank_pids[@]}; r++)); do
    h=$HOSTS[$((r+1))]
    pid=$rank_pids[$((r+1))]
    ssh -o BatchMode=yes $h "case \$(ps -p $pid -o command=) in
      'bin/ttdd serve --rank $r '*) kill -TERM $pid ;;
      '') exit 0 ;;
      *) echo 'refusing to stop a different process' >&2; exit 1 ;;
    esac" || failed=1
  done
  return "$failed"
}

# A failed launch, readiness check, request transport, response verification or
# fast-audit wait owns the launched ranks and stops them via this trap.
trap 'rc=$?; if (( cleanup_required )); then stop_launched_ranks || echo "rank cleanup failed" >&2; fi; exit "$rc"' EXIT
cleanup_required=1
for r in 0 1 2 3; do
  h=$HOSTS[$((r+1))]
  # --packages is the parent: loadAndConnect appends node<rank+1> itself.
  pid=$(ssh -o BatchMode=yes $h "cd \$HOME/Downloads/TTDD || exit 1; nohup env TTDD_FAST_AUDIT=1$EXTRA_ENV bin/ttdd serve --rank $r --packages \$HOME/Downloads/TTDD/models/qwen38-flash-next-hybrid --cache-capacity $CAPACITY --timeout 600$ANE_PREFILL_ARGS > benchmark-results/$LABEL-rank$r.log 2>&1 </dev/null & echo \$!")
  [[ $pid == <2-> ]] || { echo "missing rank PID from $h" >&2; exit 1 }
  rank_pids+=("$pid")
done

echo "== wait for readiness =="
ready=0
for _ in {1..120}; do
  code=$(ssh -o BatchMode=yes node1 "curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/ready || true")
  [[ $code == 200 ]] && { ready=1; break }
  sleep 5
done
[[ $ready == 1 ]] || { echo "cluster never became ready; inspect benchmark-results/$LABEL-rank*.log" >&2; exit 1 }

echo "== request =="
# Raw /v1/completions keeps the 12-token canonical prompt, matching the 12 tok/s
# campaign workload; the chat path templates it to 64 tokens and is not comparable.
# TTDD_AB_CHAT=1 selects the chat path for the sustained Class B workload.
BODY_FILE_REMOTE=""
if [[ -n ${TTDD_AB_BODY_FILE:-} ]]; then
  [[ -f $TTDD_AB_BODY_FILE ]] || { echo "request body not found: $TTDD_AB_BODY_FILE" >&2; exit 1 }
  ENDPOINT="${TTDD_AB_ENDPOINT:-/v1/chat/completions}"
  BODY_FILE_REMOTE="Downloads/TTDD/benchmark-results/$LABEL-request.json"
  scp -q "$TTDD_AB_BODY_FILE" "node1:$BODY_FILE_REMOTE"
else
  ENDPOINT="/v1/completions"
  BODY="{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"max_tokens\":$MAX_TOKENS,\"stream\":false}"
  if [[ -n ${TTDD_AB_CHAT:-} ]]; then
    ENDPOINT="/v1/chat/completions"
    BODY="{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":$MAX_TOKENS,\"stream\":false}"
  fi
  if [[ -n ${TTDD_AB_GREEDY:-} ]]; then
    BODY="${BODY%\}},\"temperature\":0}"
  fi
fi
if [[ -n $BODY_FILE_REMOTE ]]; then
  ssh -o BatchMode=yes node1 "curl -s -X POST http://127.0.0.1:8080$ENDPOINT -H 'Content-Type: application/json' --data-binary @\$HOME/Downloads/TTDD/benchmark-results/$LABEL-request.json > \$HOME/Downloads/TTDD/benchmark-results/$LABEL-response.json"
else
  ssh -o BatchMode=yes node1 "curl -s -X POST http://127.0.0.1:8080$ENDPOINT -H 'Content-Type: application/json' -d '$BODY' > \$HOME/Downloads/TTDD/benchmark-results/$LABEL-response.json"
fi
# The request returned: generation is complete, so the remaining verification
# and fast-audit failures still own and stop the launched ranks.
cleanup_required=1
# The response envelope carries a per-run id and timestamp, so invariance is checked
# on the generated text rather than the raw JSON.
HASH_CMD='import json,pathlib,sys,hashlib; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")); c=d["choices"][0]; m=c.get("message",{}); t=c.get("text") or m.get("content") or ""; r=m.get("reasoning_content") or c.get("reasoning_content") or ""; payload=r+"\x1f"+t; print("content_sha256=" + hashlib.sha256(payload.encode()).hexdigest()[:32] + " chars=" + str(len(t)) + " reasoning_chars=" + str(len(r)))'
ssh -o BatchMode=yes node1 "python3 -c '$HASH_CMD' \$HOME/Downloads/TTDD/benchmark-results/$LABEL-response.json"

echo "== wait for fast-audit line =="
fast=0
for _ in {1..60}; do
  if ssh -o BatchMode=yes node1 "grep -q 'TP4-FAST' \$HOME/Downloads/TTDD/benchmark-results/$LABEL-rank0.log"; then
    fast=1
    break
  fi
  sleep 5
done
[[ $fast == 1 ]] || { echo "no TP4-FAST line; run did not complete cleanly" >&2; exit 1 }

if [[ -n ${TTDD_AB_TWICE:-} ]]; then
  fast_before=$(ssh -o BatchMode=yes node1 "grep -c 'TP4-FAST' \$HOME/Downloads/TTDD/benchmark-results/$LABEL-rank0.log")
  echo "== warm request =="
  if [[ -n $BODY_FILE_REMOTE ]]; then
    ssh -o BatchMode=yes node1 "curl -s -X POST http://127.0.0.1:8080$ENDPOINT -H 'Content-Type: application/json' --data-binary @\$HOME/Downloads/TTDD/benchmark-results/$LABEL-request.json > \$HOME/Downloads/TTDD/benchmark-results/$LABEL-warm-response.json"
  else
    ssh -o BatchMode=yes node1 "curl -s -X POST http://127.0.0.1:8080$ENDPOINT -H 'Content-Type: application/json' -d '$BODY' > \$HOME/Downloads/TTDD/benchmark-results/$LABEL-warm-response.json"
  fi
  ssh -o BatchMode=yes node1 "python3 -c '$HASH_CMD' \$HOME/Downloads/TTDD/benchmark-results/$LABEL-warm-response.json"
  warm_fast=0
  for _ in {1..60}; do
    now=$(ssh -o BatchMode=yes node1 "grep -c 'TP4-FAST' \$HOME/Downloads/TTDD/benchmark-results/$LABEL-rank0.log")
    if [[ $now -gt $fast_before ]]; then
      warm_fast=1
      break
    fi
    sleep 5
  done
  [[ $warm_fast == 1 ]] || { echo "no second TP4-FAST line; warm request did not complete cleanly" >&2; exit 1; }
fi

echo "== stop ranks (run complete) =="
cleanup_required=0
if ! stop_launched_ranks; then
  echo "rank cleanup failed" >&2
  exit 1
fi
sleep 5
for h in $HOSTS; do
  stray=$(ssh -o BatchMode=yes $h 'pgrep -x ttdd | wc -l | tr -d " "')
  [[ $stray == 0 ]] || { echo "rank still running on $h" >&2; exit 1 }
done

echo "== metrics =="
ssh -o BatchMode=yes node1 "grep -h 'TP4-TTFT\|TP4-FAST\|TP4-CAUSAL' \$HOME/Downloads/TTDD/benchmark-results/$LABEL-rank0.log"
echo "== swap after run =="
for h in $HOSTS; do
  printf "   %s " $h
  ssh -o BatchMode=yes $h 'sysctl -n vm.swapusage'
done
