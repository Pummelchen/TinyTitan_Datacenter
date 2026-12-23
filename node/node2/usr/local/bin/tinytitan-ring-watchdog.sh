#!/bin/bash
set -u
LOG=/var/log/tinytitan-ring-watchdog.log
exec >>"$LOG" 2>&1
LOCK=/var/run/tinytitan-ring-watchdog.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

OK=1
if ! /sbin/ifconfig lo0 2>/dev/null | /usr/bin/grep -q '10.44.0.2'; then
  OK=0
fi
if ! /sbin/ifconfig en2 2>/dev/null | /usr/bin/grep -q 'inet 10.44.'; then
  OK=0
fi
if ! /sbin/ifconfig en3 2>/dev/null | /usr/bin/grep -q 'inet 10.44.'; then
  OK=0
fi

if [ "$OK" -eq 0 ]; then
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') ring incomplete; applying"
  /bin/bash /usr/local/bin/tinytitan-ring.sh
else
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') ring present"
fi
