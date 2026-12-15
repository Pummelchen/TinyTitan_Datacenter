#!/bin/bash
set -u
export HOME=/var/root
mkdir -p "$HOME/.mactop"
LOG=/var/log/fan-keepalive.log
exec >>"$LOG" 2>&1

STATUS=$(/usr/local/bin/mactop --fan-status 2>/dev/null || true)
VALUES=$(printf '%s' "$STATUS" | /usr/bin/python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
    fans = data if isinstance(data, list) else data.get("fans", [])
    f = fans[0] if fans else {}
    print(f.get("rpm", 0), f.get("target_rpm", 0), f.get("mode", "unknown"))
except Exception:
    print("0 0 unknown")
')
set -- $VALUES
CUR=${1:-0}
TGT=${2:-0}
MODE=${3:-unknown}

echo "=== $(date '+%Y-%m-%d %H:%M:%S') rpm=$CUR target=$TGT mode=$MODE"

if [ "$CUR" -gt 4200 ]; then
  echo "above range; leaving thermal control alone"
  exit 0
fi

if [ "$MODE" != "manual" ] || [ "$CUR" -lt 3800 ] || [ "$TGT" -lt 3800 ]; then
  echo "outside 3800-4200 or auto; setting 4000"
  /usr/local/bin/mactop --fan-set 4000 2>&1 | tail -4
fi
