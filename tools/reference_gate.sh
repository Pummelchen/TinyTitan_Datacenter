#!/bin/zsh
# TTDD frozen-reference decode gate: pre-flight, four-rank run, evidence capture.
# MacBook orchestrates; every binary executes only on the nodes.
#
# Usage: tools/reference_gate.sh <node-binary> [tag]
#   <node-binary>  path under ~/Downloads/TTDD on each node, e.g. bin/ttdd
#   [tag]          evidence tag (default: git short rev + timestamp)
#
# Runs the frozen K=0 gate (prompt token [100], --max-tokens 12, no --mtp-k:
# historical binaries reject that flag before inference and K=0 is the default)
# and requires the exact reference sequence [3709,5513,4961,328,248044] through
# EOS on all four ranks. Prints each sequence; nonzero exit on any mismatch.

set -e
BIN="${1:?usage: reference_gate.sh <node-binary> [tag]}"
TAG="${2:-$(cd "$(dirname "$0")/.." && git rev-parse --short HEAD)-$(date +%s)}"
HOSTS=(node1 node2 node3 node4)
ROOT="Downloads/TTDD"
# Each install configuration carries its own frozen sequence: the Q8 install's
# `[3709, 5513, 4961, 328, 248044]` is a lock on that weight set, and a promoted
# install legitimately selects different experts. Set TTDD_EXPECTED to the
# sequence qualified for the package set under test.
EXPECTED="${TTDD_EXPECTED:-[3709, 5513, 4961, 328, 248044]}"
OUT="benchmark-results/gate-$TAG"
REMOTE_ENV=""
PACKAGES_ARG=""
[[ -n ${TTDD_PACKAGES:-} ]] && PACKAGES_ARG="--packages ${TTDD_PACKAGES}"
[[ -n ${TTDD_TB4_TRACE_IO:-} ]] && REMOTE_ENV+="TTDD_TB4_TRACE_IO=1 "
[[ -n ${TTDD_QSA_IK_COPY_GPU:-} ]] && REMOTE_ENV+="TTDD_QSA_IK_COPY_GPU=${TTDD_QSA_IK_COPY_GPU} "
[[ -n ${TTDD_RING_TRACE:-} ]] && REMOTE_ENV+="TTDD_RING_TRACE=1"

for h in $HOSTS; do
  ssh -o BatchMode=yes -o ConnectTimeout=5 $h true || { echo "node unreachable: $h" >&2; exit 1; }
done

# Pre-flight per AGENTS.md: console owner, en1 default route, swap usage, no stray ttdd.
for h in $HOSTS; do
  console=$(ssh -o BatchMode=yes $h 'stat -f %Su /dev/console')
  route=$(ssh -o BatchMode=yes $h 'route -n get default | awk "/interface:/{print \$2}"')
  swap=$(ssh -o BatchMode=yes $h 'sysctl -n vm.swapusage')
  stray=$(ssh -o BatchMode=yes $h 'pgrep -f "bin/ttdd" | wc -l | tr -d " "')
  bpf=$(ssh -o BatchMode=yes $h '[ -r /dev/bpf0 ] && [ -w /dev/bpf0 ] && echo ok || echo deny')
  echo "== $h: console=$console route=$route swap=[$swap] ttdd_procs=$stray bpf=$bpf"
  [[ $route == en1 ]] || { echo "default route is not en1 on $h" >&2; exit 1; }
  [[ $stray == 0 ]] || { echo "stray ttdd process on $h" >&2; exit 1; }
  [[ $bpf == ok ]] || { echo "L2 BPF access denied on $h; run: sudo chmod 666 /dev/bpf*" >&2; exit 1; }
done

for r in 0 1 2 3; do
  ssh -o BatchMode=yes $HOSTS[$((r+1))] "export $REMOTE_ENV; cd ~/$ROOT && nohup $BIN run --rank $r --prompt-tokens 100 --max-tokens 12 --timeout 600 $PACKAGES_ARG --output $OUT-rank$r.json > $OUT-rank$r.log 2>&1 & echo launched rank$r"
done

fail=0
for r in 0 1 2 3; do
  seq=""
  for _ in {1..90}; do
    seq=$(ssh -o BatchMode=yes $HOSTS[$((r+1))] "python3 -c 'import json,sys
try:
    print(json.load(open(sys.argv[1]))[\"generatedTokens\"])
except Exception:
    pass' \"\$HOME/$ROOT/$OUT-rank$r.json\"")
    [[ -n $seq ]] && break
    sleep 5
  done
  echo "rank$r $seq"
  [[ "$seq" == "$EXPECTED" ]] || fail=1
done

echo "evidence: ~\$HOME/$ROOT/$OUT-rank*.json on each node"
exit $fail
