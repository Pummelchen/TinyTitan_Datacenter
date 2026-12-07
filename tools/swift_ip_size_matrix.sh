#!/bin/bash
set -u

BINARY=".runtime/ttdd-swift-ring-ip"
SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=12)
failures=0
server_pid=""

cleanup() {
  if [ -n "$server_pid" ]; then kill "$server_pid" 2>/dev/null || true; fi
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

cleanup_remote() {
  local node=$1
  ssh "${SSH_OPTIONS[@]}" "$node" 'pids=$(ps -axo pid,comm | awk "/ttdd-swift-ring-ip$/{print \$1}"); for p in ${(f)pids}; do kill -TERM $p; done; sleep 1; if ps -axo comm | awk "/ttdd-swift-ring-ip$/{found=1} END{exit found ? 0 : 1}"; then exit 1; fi'
}

for node in node1 node2 node3 node4; do
  ready=0
  for attempt in 1 2 3; do
    if ssh "${SSH_OPTIONS[@]}" "$node" true; then ready=1; break; fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then exit 1; fi
done

for protocol in udp tcp; do
  for profile in small medium big; do
    if [ "$protocol" = udp ]; then
      case "$profile" in
        small) bytes=128; rounds=100 ;;
        medium) bytes=8192; rounds=10 ;;
        big) bytes=8192; rounds=2048 ;;
      esac
    else
      case "$profile" in
        small) bytes=128; rounds=100 ;;
        medium) bytes=1048576; rounds=5 ;;
        big) bytes=16777216; rounds=3 ;;
      esac
    fi
    for link in 0 1 2 3; do
      client="node$((link + 1))"
      server="node$(((link + 1) % 4 + 1))"
      echo "=== protocol=$protocol profile=$profile bytes=$bytes rounds=$rounds link=$link $client -> $server ==="
      run_bounded 60 ssh "${SSH_OPTIONS[@]}" "$server" "cd '/Users/$server/Downloads/TTDD' && '$BINARY' '$protocol-server' --link '$link' --bytes '$bytes' --rounds '$rounds'" &
      server_pid=$!
      sleep 1
      run_bounded 60 ssh "${SSH_OPTIONS[@]}" "$client" "cd '/Users/$client/Downloads/TTDD' && '$BINARY' '$protocol-client' --link '$link' --bytes '$bytes' --rounds '$rounds'"
      client_status=$?
      wait "$server_pid"
      server_status=$?
      server_pid=""
      if [ "$client_status" -eq 124 ] || [ "$server_status" -eq 124 ]; then
        cleanup_remote "$client" || exit 1
        cleanup_remote "$server" || exit 1
        echo "remote probe cleanup completed after timeout"
        exit 1
      fi
      echo "SIZE-MATRIX protocol=$protocol profile=$profile link=$link client=$client_status server=$server_status"
      if [ "$client_status" -ne 0 ] || [ "$server_status" -ne 0 ]; then failures=$((failures + 1)); fi
    done
  done
done

echo "SIZE-MATRIX failures=$failures"
[ "$failures" -eq 0 ]
