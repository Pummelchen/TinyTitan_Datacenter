#!/bin/bash
set -u
LOG=/var/log/audio-quiesce.log
exec >>"$LOG" 2>&1
CONSOLE=$(stat -f %Su /dev/console 2>/dev/null || echo unknown)

for PID in $(pgrep -x audiomxd 2>/dev/null || true); do
  if [ "$CONSOLE" = "root" ] || [ "$CONSOLE" = "_mbsetupuser" ] || [ "$CONSOLE" = "unknown" ]; then
    kill -STOP "$PID" 2>/dev/null || true
    echo "=== $(date '+%Y-%m-%d %H:%M:%S') stopped audiomxd pid=$PID console=$CONSOLE"
  else
    kill -CONT "$PID" 2>/dev/null || true
  fi
done
