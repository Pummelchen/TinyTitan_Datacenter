#!/bin/bash
set -u

BINARY=".runtime/ttdd-swift-ring-ip"
SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=2 -o ServerAliveCountMax=3)
failures=0
server_pid=""

cleanup() {
  if [ -n "$server_pid" ]; then
    kill "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

run_bounded() {
  local limit=$1
  shift
  "$@" &
  local child=$!
  trap 'kill "$child" 2>/dev/null || true' INT TERM
  local started=$SECONDS
  while kill -0 "$child" 2>/dev/null; do
    if [ $((SECONDS - started)) -ge "$limit" ]; then
      kill -TERM "$child" 2>/dev/null || true
      wait "$child" 2>/dev/null
      return 124
    fi
    sleep 0.2
  done
  wait "$child"
}

for node in node1 node2 node3 node4; do
  ssh "${SSH_OPTIONS[@]}" "$node" true || exit 1
done

for protocol in udp tcp; do
  for link in 0 1 2 3; do
    client="node$((link + 1))"
    server="node$(((link + 1) % 4 + 1))"
    echo "=== $protocol link=$link $client -> $server ==="
    run_bounded 15 ssh "${SSH_OPTIONS[@]}" "$server" "cd '/Users/$server/Downloads/TTDD' && '$BINARY' '$protocol-server' --link '$link'" &
    server_pid=$!
    sleep 1
    run_bounded 15 ssh "${SSH_OPTIONS[@]}" "$client" "cd '/Users/$client/Downloads/TTDD' && '$BINARY' '$protocol-client' --link '$link'"
    client_status=$?
    wait "$server_pid"
    server_status=$?
    server_pid=""
    echo "SWIFT-IP status protocol=$protocol link=$link client=$client_status server=$server_status"
    if [ "$client_status" -ne 0 ] || [ "$server_status" -ne 0 ]; then
      failures=$((failures + 1))
    fi
  done
done

echo "SWIFT-IP matrix failures=$failures"
[ "$failures" -eq 0 ]
