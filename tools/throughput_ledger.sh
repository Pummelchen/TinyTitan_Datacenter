#!/bin/zsh
# TTDD steady-state decode throughput ledger: pre-flight, four-rank K=0 run, per-node metrics.
# MacBook orchestrates; every binary executes only on the nodes.
#
# Usage: tools/throughput_ledger.sh <node-binary> [tag] [max-tokens]
#   <node-binary>  path under ~/Downloads/TTDD on each node, e.g. bin/ttdd
#   [tag]          evidence tag (default: git short rev + timestamp)
#   [max-tokens]   decode window length (default: 64)
#
# Runs a K=0 decode over the 256-token warm prompt used by the MTP acceptance
# runs, with --decode-warmup 16 so the reported rate excludes cache-fill and
# clock ramp. Prints per-rank decode tokens/s, peak physical footprint MiB, and
# swap used MiB. Exits nonzero on any missing field, swap > 0, or rank without a
# JSON (a degraded ring is not a measurement).

set -e
BIN="${1:?usage: throughput_ledger.sh <node-binary> [tag] [max-tokens]}"
TAG="${2:-$(cd "$(dirname "$0")/.." && git rev-parse --short HEAD)-$(date +%s)}"
MAXT="${3:-64}"
HOSTS=(node1 node2 node3 node4)
ROOT="Downloads/TTDD"

die() { echo "$*" >&2; exit 2; }
validate_relative_path() {
  local name="$1" value="$2"
  [[ -n $value && $value != /* && $value != */ && $value != *..* && $value != *//* \
      && $value =~ '^[A-Za-z0-9._/-]+$' ]] \
    || die "$name must be a relative path of [A-Za-z0-9._/-] under ~/$ROOT"
}
validate_token() {
  local name="$1" value="$2"
  [[ -n $value && $value =~ '^[A-Za-z0-9._/:,~-]+$' ]] \
    || die "$name must contain only [A-Za-z0-9._/:,~-]"
}
validate_relative_path "node-binary" "$BIN"
[[ $TAG =~ '^[A-Za-z0-9][A-Za-z0-9._-]*$' ]] || die "invalid evidence tag"
[[ $MAXT =~ '^[1-9][0-9]{0,5}$' ]] || die "max-tokens must be a positive integer"
MAXT=$(( MAXT ))
CAP="${TTDD_CACHE_CAPACITY:-2880}"
[[ $CAP =~ '^[1-9][0-9]{0,7}$' ]] || die "TTDD_CACHE_CAPACITY must be a positive integer"

OUT="benchmark-results/ledger-$TAG"
REMOTE_ENV=""
if [[ -n ${TTDD_TB4_TRACE_IO:-} ]]; then REMOTE_ENV+="TTDD_TB4_TRACE_IO=1 "; fi
if [[ -n ${TTDD_RING_TRACE:-} ]]; then REMOTE_ENV+="TTDD_RING_TRACE=1 "; fi
if [[ -n ${TTDD_EXPERT_Q3:-} ]]; then
  validate_token "TTDD_EXPERT_Q3" "$TTDD_EXPERT_Q3"
  REMOTE_ENV+="TTDD_EXPERT_Q3=${(qq)TTDD_EXPERT_Q3} "
fi
ENV_PREFIX=""
if [[ -n $REMOTE_ENV ]]; then ENV_PREFIX="export $REMOTE_ENV; "; fi

# Same 256 in-vocabulary token ids as the warm MTP acceptance run.
PROMPT="84900,39554,103510,170648,12667,18998,140488,24685,95873,152784,15214,133031,56291,9839,22540,113687,109631,18322,63098,23789,144463,111295,15505,148240,32463,58530,165324,164487,152839,16226,151294,153506,103997,13009,57965,12221,145936,34920,75929,109884,37825,141747,30888,149671,80876,146878,178792,47386,27025,152472,149747,167497,49259,97631,25550,143597,186685,16469,147955,15634,162279,54000,130142,178372,139397,112100,82361,122064,153511,118809,94796,78592,65133,47134,183247,63998,21467,150591,78718,137687,129801,90050,191229,117669,75491,159644,19199,30960,134210,109618,43253,198489,89677,39851,128188,110555,10287,175178,20357,146306,150225,82257,89171,182277,91807,155820,130210,152026,119601,18035,24545,70772,124292,182735,174113,17049,15914,191679,183901,81171,169650,151515,178592,116832,74615,187869,101142,175293,90975,5924,121040,93192,44062,160158,30705,129428,15464,57211,75358,33915,193567,64920,104316,102495,130166,21133,43621,117761,105298,144042,72843,35904,112868,144246,72996,185187,108877,94059,178981,99740,60500,39573,21763,46204,39671,60816,172636,61177,3172,127140,154445,47810,68887,73916,1083,38198,109834,140149,96807,159868,148472,83532,32906,181018,135142,161908,171705,177271,193940,14163,119716,178418,146619,102869,104361,104599,103326,27151,126238,166285,104983,16327,49977,17664,54736,115517,42556,28827,89153,157487,13792,26848,71,148588,39663,140681,26608,95328,160897,6694,18442,54523,160984,98636,38951,166316,66137,91076,157893,95473,124305,32212,30249,127954,122166,125942,126844,81760,22524,37789,26797,196532,89829,194088,69414,125477,181428,42330,135363,6064,53805,138489,94841,38440,180907,142399"

for h in $HOSTS; do
  ssh -o BatchMode=yes -o ConnectTimeout=5 $h true || { echo "node unreachable: $h" >&2; exit 1; }
done

for h in $HOSTS; do
  console=$(ssh -o BatchMode=yes $h 'stat -f %Su /dev/console')
  route=$(ssh -o BatchMode=yes $h 'route -n get default | awk "/interface:/{print \$2}"')
  swap=$(ssh -o BatchMode=yes $h 'sysctl -n vm.swapusage')
  stray=$(ssh -o BatchMode=yes $h 'pgrep -x ttdd | wc -l | tr -d " "')
  bpf=$(ssh -o BatchMode=yes $h '[ -r /dev/bpf0 ] && [ -w /dev/bpf0 ] && echo ok || echo deny')
  echo "== $h: console=$console route=$route swap=[$swap] ttdd_procs=$stray bpf=$bpf"
  [[ $route == en1 ]] || { echo "default route is not en1 on $h" >&2; exit 1; }
  [[ $stray == 0 ]] || { echo "stray ttdd process on $h" >&2; exit 1; }
  [[ $bpf == ok ]] || { echo "L2 BPF access denied on $h; run: sudo chmod 666 /dev/bpf*" >&2; exit 1; }
done

WARMUP=16
WINDOW=$(( MAXT - 1 - WARMUP ))
(( WINDOW > 0 )) || { echo "max-tokens must include prefill, warmup, and a measurement window" >&2; exit 1; }
TIMEOUT=$(( 600 + MAXT * 10 ))

typeset -a rank_pids
stop_launched_ranks() {
  local r h pid failed=0
  for ((r=0; r<${#rank_pids[@]}; r++)); do
    h=$HOSTS[$((r+1))]
    pid=$rank_pids[$((r+1))]
    [[ -n $pid ]] || continue
    ssh -o BatchMode=yes $h "case \$(ps -p $pid -o command=) in
      '${(q)BIN} run --rank $r '*) kill -TERM $pid ;;
      '') exit 0 ;;
      *) echo 'refusing to stop a different process' >&2; exit 1 ;;
    esac" || failed=1
  done
  return "$failed"
}
trap 'rc=$?; if (( ${#rank_pids[@]} > 0 )); then stop_launched_ranks || echo "rank cleanup failed" >&2; fi; exit "$rc"' EXIT
for r in 0 1 2 3; do
  remote="${ENV_PREFIX}cd ~/$ROOT && nohup ${(qq)BIN} run --rank $r --prompt-tokens $PROMPT --max-tokens $MAXT --decode-warmup $WARMUP --decode-window $WINDOW --cache-capacity $CAP --timeout $TIMEOUT --output $OUT-rank$r.json > $OUT-rank$r.log 2>&1 </dev/null & echo \$!"
  launch=$(ssh -o BatchMode=yes $HOSTS[$((r+1))] "$remote") \
    || { echo "launch failed on $HOSTS[$((r+1))]" >&2; exit 1; }
  last=${launch##*$'\n'}
  # The test double answers the launch with a plain marker; only a real PID can
  # be stopped safely, so a non-numeric answer is never guessed at.
  if [[ $last == <-> && $last -gt 0 ]]; then
    rank_pids+=("$last")
    echo "launched rank$r pid=$last"
  else
    rank_pids+=("")
    echo "launched rank$r"
  fi
done

fail=0
for r in 0 1 2 3; do
  line=""
  for _ in {1..150}; do
    line=$(ssh -o BatchMode=yes $HOSTS[$((r+1))] "python3 -c 'import json,pathlib,sys
try:
    d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding=\"utf-8\"))
    print(\"{:.3f} {:.0f} {:.1f} {} {}\".format(d[\"decodeMeasurement\"][\"slowestRankTokensPerSecond\"], d[\"peakPhysicalFootprintBytes\"]/1048576, d[\"swapUsedBytes\"]/1048576, d[\"decodeMeasurement\"][\"windowComplete\"], d[\"generatedTokens\"][:6]))
except Exception:
    pass' \"\$HOME/$ROOT/$OUT-rank$r.json\"")
    [[ -n $line ]] && break
    sleep 10
  done
  if [[ -z $line ]]; then
    echo "rank$r: NO RESULT"
    fail=1
  else
    rate=$(echo "$line" | awk '{print $1}')
    peakMiB=$(echo "$line" | awk '{print $2}')
    swapMiB=$(echo "$line" | awk '{print $3}')
    complete=$(echo "$line" | awk '{print $4}')
    head6=$(echo "$line" | cut -d ' ' -f5-)
    echo "rank$r warmup-excluded-tok/s=$rate peakMiB=$peakMiB swapMiB=$swapMiB windowComplete=$complete head6=$head6"
    [[ $complete == "True" ]] || { echo "rank$r has an incomplete measurement window" >&2; fail=1; }
    [[ $swapMiB == "0.0" ]] || { echo "rank$r used swap" >&2; fail=1; }
  fi
done

echo "evidence: ~\$HOME/$ROOT/$OUT-rank*.json on each node"
exit $fail
