#!/bin/bash
set -u
LOG="$HOME/Library/Logs/tinytitan-ring-login.log"
mkdir -p "$HOME/Library/Logs"
exec >>"$LOG" 2>&1
echo "=== $(date '+%Y-%m-%d %H:%M:%S') ring login helper start"
if ! /bin/launchctl print system/com.pummelchen.tinytitan-ring >/dev/null 2>&1; then
  /usr/bin/sudo -n /bin/launchctl bootstrap system /Library/LaunchDaemons/com.pummelchen.tinytitan-ring.plist 2>&1 || true
fi
/usr/bin/sudo -n /bin/launchctl kickstart -k system/com.pummelchen.tinytitan-ring 2>&1 || true
echo "=== $(date '+%Y-%m-%d %H:%M:%S') ring login helper done"
