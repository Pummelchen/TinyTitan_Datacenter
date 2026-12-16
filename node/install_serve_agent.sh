#!/bin/bash
# Install and load the pre-login TTDD serve LaunchDaemons on all four nodes.
#
# Run from the MacBook checkout. Root is required on each node. Supply the node
# account password through NODE_PASSWORD to avoid four interactive prompts, or
# leave it unset and enter it at each ssh -t prompt.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.pummelchen.tinytitan-serve-agent"
NODES=(node1 node2 node3 node4)

for n in "${NODES[@]}"; do
  case "$n" in
    node1) rank=0 ;;
    node2) rank=1 ;;
    node3) rank=2 ;;
    node4) rank=3 ;;
    *) echo "unsupported node: $n" >&2; exit 1 ;;
  esac
  user="$n"
  plist="$ROOT/node/$n/Library/LaunchDaemons/$LABEL.plist"
  [[ -f "$plist" ]] || { echo "missing plist for $n: $plist" >&2; exit 1; }

  scp -q "$ROOT/start-ttdd.sh" "$ROOT/ttdd-serve-supervisor.sh" "$n:Downloads/TTDD/"
  ssh -o BatchMode=yes "$n" 'cd ~/Downloads/TTDD && chmod 755 start-ttdd.sh ttdd-serve-supervisor.sh'
  ssh -o BatchMode=yes "$n" 'mkdir -p ~/.ssh && chmod 700 ~/.ssh; if ! ssh-keygen -F 127.0.0.1 >/dev/null 2>&1; then ssh-keyscan -t ed25519 127.0.0.1 >> ~/.ssh/known_hosts; fi'
  ssh -o BatchMode=yes "$n" 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts -i $HOME/.ssh/id_ed25519 $(whoami)@127.0.0.1 true'

  ssh -o BatchMode=yes "$n" 'mkdir -p ~/Downloads/TTDD/.runtime/launchd'
  scp -q "$plist" "$n:Downloads/TTDD/.runtime/launchd/$LABEL.plist"
  remote="install -o root -g wheel -m 0644 /Users/$user/Downloads/TTDD/.runtime/launchd/$LABEL.plist /Library/LaunchDaemons/$LABEL.plist; launchctl bootout system/$LABEL 2>/dev/null || true; launchctl bootstrap system /Library/LaunchDaemons/$LABEL.plist; launchctl print system/$LABEL >/dev/null"
  if [[ -n "${NODE_PASSWORD:-}" ]]; then
    printf '%s\n' "$NODE_PASSWORD" | ssh -T -o BatchMode=yes "$n" "sudo -S -p '' /bin/bash -c $(printf '%q' "$remote")"
  else
    ssh -t "$n" "sudo /bin/bash -c $(printf '%q' "$remote")"
  fi
  echo "installed $LABEL on $n (rank $rank)"
done
