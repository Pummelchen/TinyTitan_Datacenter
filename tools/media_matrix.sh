#!/bin/zsh
# Run the multimodal corpus through `ttdd media-check` on all four nodes.
#
# The corpus is split by sorted filename into four shards, one per node, so the
# CPU vision tower runs in parallel. Each node writes a JSON report; this script
# copies them back and prints a summary.
#
# Usage: tools/media_matrix.sh [tag]
#   TTDD_HOSTS="node1 node2 node3 node4"   override host list (e.g. addresses)
#   TTDD_MEDIA_BIN=bin/ttdd-media          binary under ~/Downloads/TTDD
#
# The corpus and sidecar must already be under ~/Downloads/TTDD on every node
# (tools/extract_qwen38_vision.py produces the sidecar; media_test is committed).

set -euo pipefail

TAG="${1:-$(date +%Y%m%d-%H%M%S)}"
HOSTS_STRING="${TTDD_HOSTS:-node1 node2 node3 node4}"
HOSTS=(${=HOSTS_STRING})
BIN="${TTDD_MEDIA_BIN:-bin/ttdd-media}"
OUT="benchmark-results/media-$TAG"
ROOT="Downloads/TTDD"

die() { echo "$*" >&2; exit 2; }
[[ $TAG =~ '^[A-Za-z0-9][A-Za-z0-9._-]*$' ]] || die "invalid evidence tag"
[[ -n $BIN && $BIN != /* && $BIN != */ && $BIN != *..* && $BIN != *//* \
    && $BIN =~ '^[A-Za-z0-9._/-]+$' ]] \
  || die "TTDD_MEDIA_BIN must be a relative path of [A-Za-z0-9._/-] under ~/$ROOT"
if (( ${#HOSTS} != 4 )); then
  echo "expected four hosts, got ${#HOSTS}" >&2
  exit 1
fi
for h in $HOSTS; do
  [[ -n $h && $h != -* ]] || die "invalid host: $h"
done

mkdir -p "$OUT"
for h in $HOSTS; do
  ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 "$h" true \
    || { echo "node unreachable: $h" >&2; exit 1; }
done

pids=()
for i in 1 2 3 4; do
  h=$HOSTS[$i]
  shard=$((i - 1))
  remote="cd ~/$ROOT && ${(qq)BIN} media-check --corpus media_test --packages models/qwen38-flash-next-hybrid --encode --require-encode --shard $shard/4 --json media-rank$shard.json"
  (
    ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$h" "$remote" > "$OUT/rank$shard.log" 2>&1
    echo "node$i rc=$?"
  ) &
  pids+=($!)
done

fail=0
for pid in $pids; do
  wait $pid || fail=1
done

for i in 1 2 3 4; do
  h=$HOSTS[$i]
  scp -q -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$h:~/$ROOT/media-rank$((i - 1)).json" "$OUT/rank$((i - 1)).json" || fail=1
done

python3 - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
files = []
for path in sorted(out.glob("rank*.json")):
    data = json.loads(path.read_text())
    files.extend(data["files"])
    print(
        f"{path.name}: {len(data['files'])} files, "
        f"{data['failures']} failures, sidecar={data['sidecarAvailable']}, "
        f"backend={data.get('backend', 'unknown')}")
by_kind = {}
for entry in files:
    by_kind.setdefault(entry["kind"], []).append(entry)
for kind in sorted(by_kind):
    rows = by_kind[kind]
    ok = sum(1 for r in rows if r["ok"])
    encoded = [r for r in rows if r.get("encodeMilliseconds") is not None]
    tokens = sum(r.get("encodedTokenCount") or 0 for r in rows)
    peak = max((r.get("footprintBytes") or 0 for r in rows), default=0)
    total_ms = sum(r.get("encodeMilliseconds") or 0 for r in encoded)
    print(
        f"{kind}: {ok}/{len(rows)} ok, encoded={len(encoded)}, "
        f"tokens={tokens}, encode={total_ms/1000:.1f}s, "
        f"peak={peak/1048576:.0f}MiB")
bad = [r for r in files if not r["ok"]]
for entry in bad:
    print(f"FAIL {entry['path']}: {entry.get('error')}")
print(f"TOTAL {len(files) - len(bad)}/{len(files)} ok")
sys.exit(1 if bad else 0)
PY

echo "evidence: $OUT"
