#!/bin/bash
# Install the node1 cluster watchdog as a root LaunchDaemon.
# The watchdog itself runs as the node1 user so it can use that user's SSH keys.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.pummelchen.tinytitan-watchdog"
NODE="node1"
USER_NAME="$NODE"
PLIST="$ROOT/node/$NODE/Library/LaunchDaemons/$LABEL.plist"
[[ -f "$PLIST" ]] || { echo "missing plist: $PLIST" >&2; exit 1; }

scp -q "$ROOT/ttdd-watchdog.sh" "$NODE:Downloads/TTDD/ttdd-watchdog.sh"
ssh -o BatchMode=yes "$NODE" 'cd ~/Downloads/TTDD && chmod 755 ttdd-watchdog.sh && mkdir -p ~/Downloads/TTDD/.runtime/launchd'
scp -q "$PLIST" "$NODE:Downloads/TTDD/.runtime/launchd/$LABEL.plist"
remote="install -o root -g wheel -m 0644 /Users/$USER_NAME/Downloads/TTDD/.runtime/launchd/$LABEL.plist /Library/LaunchDaemons/$LABEL.plist; launchctl bootout system/$LABEL 2>/dev/null || true; launchctl bootstrap system /Library/LaunchDaemons/$LABEL.plist; launchctl print system/$LABEL >/dev/null"
if [[ -n "${NODE_PASSWORD:-}" ]]; then
  printf '%s\n' "$NODE_PASSWORD" | ssh -T -o BatchMode=yes "$NODE" "sudo -S -p '' /bin/bash -c $(printf '%q' "$remote")"
else
  ssh -t "$NODE" "sudo /bin/bash -c $(printf '%q' "$remote")"
fi
echo "installed $LABEL on $NODE"
