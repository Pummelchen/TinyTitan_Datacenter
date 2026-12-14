#!/bin/bash
set -u

implementation=${1:?usage: tb4net_saturation.sh c|swift small|stream}
phase=${2:?usage: tb4net_saturation.sh c|swift small|stream}
SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=12)
source_file=".runtime/tb4-saturation-source.bin"
stamp=$(date +%Y%m%d-%H%M%S)
result_root="benchmark-results/tb4net-saturation-$implementation-$phase-$stamp"
mkdir -p "$result_root"

case "$implementation" in
  c) binary=".runtime/tb4net-saturation" ;;
  swift) binary=".runtime/ttdd-swift-saturation" ;;
  *) echo "implementation must be c or swift" >&2; exit 2 ;;
esac
case "$phase" in
  small) bytes=1048576; chunk=8000 ;;
  stream)
    bytes=1073741824
    if [ "$implementation" = c ]; then chunk=65536; else chunk=8000; fi
    ;;
  *) echo "phase must be small or stream" >&2; exit 2 ;;
esac

for node in node1 node2 node3 node4; do
  ready=0
  for attempt in 1 2 3; do
    if ssh "${SSH_OPTIONS[@]}" "$node" true; then ready=1; break; fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then exit 1; fi
done

failures=0
pids=()
labels=()

launch() {
  local label=$1 node=$2 role=$3 link=$4 reverse=$5 output=$6
  local args=("$role" --link "$link" --file "$output" --bytes "$bytes" --chunk "$chunk")
  if [ "$reverse" = 1 ]; then args+=(--reverse); fi
  ssh "${SSH_OPTIONS[@]}" "$node" "cd '/Users/$node/Downloads/TTDD' && '$binary' ${args[*]}" > "$result_root/$label.log" 2>&1 &
  pids+=("$!")
  labels+=("$label")
}

for direction in forward reverse; do
  pids=()
  labels=()
  reverse_flag=0
  if [ "$direction" = reverse ]; then reverse_flag=1; fi
  for link in 0 1 2 3; do
    client="node$((link + 1))"
    server="node$(((link + 1) % 4 + 1))"
    if [ "$direction" = forward ]; then receiver=$server; else receiver=$client; fi
    output=".runtime/tb4-saturation-received-$implementation-$phase-$link-$direction.bin"
    launch "$direction-link$link-receiver" "$receiver" receiver "$link" "$reverse_flag" "$output"
  done
  ready=0
  for _ in $(seq 1 600); do
    python3 - "$result_root" "$direction" <<'PY'
import pathlib, sys
root, direction = pathlib.Path(sys.argv[1]), sys.argv[2]
logs = [root / f"{direction}-link{link}-receiver.log" for link in range(4)]
if any("failed:" in p.read_text() for p in logs if p.exists()):
    sys.exit(2)
sys.exit(0 if all(p.exists() and "status=ready" in p.read_text() for p in logs) else 1)
PY
    rc=$?
    if [ "$rc" -eq 0 ]; then ready=1; break; fi
    if [ "$rc" -eq 2 ]; then break; fi
    sleep 0.05
  done
  if [ "$ready" -ne 1 ]; then
    for p in "${pids[@]}"; do wait "$p" || true; done
    echo "receivers did not become ready" >&2
    exit 1
  fi
  for link in 0 1 2 3; do
    client="node$((link + 1))"
    server="node$(((link + 1) % 4 + 1))"
    if [ "$direction" = forward ]; then sender=$client; else sender=$server; fi
    launch "$direction-link$link-sender" "$sender" sender "$link" "$reverse_flag" "$source_file"
  done

  for index in "${!pids[@]}"; do
    if ! wait "${pids[$index]}"; then
      failures=$((failures + 1))
      echo "FAILED ${labels[$index]}"
    fi
  done

  for link in 0 1 2 3; do
    sender_log="$result_root/$direction-link$link-sender.log"
    receiver_log="$result_root/$direction-link$link-receiver.log"
    sender_sha=$(sed -n 's/.*SHA256=\([0-9a-f]\{64\}\).*/\1/p' "$sender_log" | tail -n 1)
    receiver_sha=$(sed -n 's/.*SHA256=\([0-9a-f]\{64\}\).*/\1/p' "$receiver_log" | tail -n 1)
    if [ -z "$sender_sha" ] || [ -z "$receiver_sha" ] || [ "$sender_sha" != "$receiver_sha" ]; then
      failures=$((failures + 1))
      echo "HASH MISMATCH $direction link=$link"
    fi
  done
done

for log in "$result_root"/*.log; do
  echo "=== $log ==="
  cat "$log"
done

echo "SATURATION implementation=$implementation phase=$phase failures=$failures results=$result_root"
[ "$failures" -eq 0 ]
