#!/bin/bash
# Build ttdd-monitor and advance its displayed build number before compiling.
#
# This is the supported monitor build path: every build gets a new vNN and the
# built binary is verified with --version. A failed build restores Version.swift
# so a broken attempt does not consume a version number.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION_FILE="$ROOT/Sources/TTDDMonitor/Version.swift"
SCRATCH="${TTDD_BUILD_SCRATCH:-$ROOT/.build/m2-release}"
TARGET="${TTDD_BUILD_TARGET:-arm64-apple-macosx27.0}"

[[ -f "$VERSION_FILE" ]] || { echo "missing $VERSION_FILE" >&2; exit 1; }
BACKUP="$(mktemp)"
cp "$VERSION_FILE" "$BACKUP"
BUILD_OK=0
restore_version() {
  if [[ "$BUILD_OK" != "1" ]]; then
    cp "$BACKUP" "$VERSION_FILE"
  fi
  rm -f "$BACKUP"
}
trap restore_version EXIT

NEW_VERSION="$(python3 - "$VERSION_FILE" <<'PY'
import pathlib
import re
import sys

path = pathlib.Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
match = re.search(r'static let current = "v([0-9]+)"', text)
if match is None:
    raise SystemExit("Version.swift does not contain static let current = \"vNN\"")
next_number = int(match.group(1)) + 1
updated = text[:match.start(1)] + str(next_number) + text[match.end(1):]
path.write_text(updated, encoding="utf-8")
print(f"v{next_number}")
PY
)"
echo "monitor version: $NEW_VERSION"

cd "$ROOT"
export SOURCE_DATE_EPOCH="$(git show -s --format=%ct HEAD 2>/dev/null || date +%s)"
export ZERO_AR_DATE=1

# NB-137: Run the monitor unit tests before shipping a new version. This must
# stay in the DEBUG configuration: `@testable import TTDDMonitor` requires
# testability enabled, and release builds disable it. `--filter` still builds
# every test target, so a broken unrelated target blocks the release too —
# intended, since node1 integration builds the whole package anyway. Skippable
# only via explicit `TTDD_MONITOR_SKIP_TESTS=1`.
if [[ "${TTDD_MONITOR_SKIP_TESTS:-0}" == "1" ]]; then
  echo "warning: TTDD_MONITOR_SKIP_TESTS=1 — skipping TTDDMonitorTests" >&2
else
  swift test \
    --filter TTDDMonitorTests \
    --scratch-path "$SCRATCH" \
    --triple "$TARGET" \
    --disable-automatic-resolution
fi

swift build \
  --configuration release \
  --product ttdd-monitor \
  --scratch-path "$SCRATCH" \
  --triple "$TARGET" \
  --disable-automatic-resolution \
  -Xswiftc -O \
  -Xswiftc -target-cpu \
  -Xswiftc apple-m2 \
  -Xswiftc -warnings-as-errors \
  -Xcc -O2 \
  -Xcc -mcpu=apple-m2 \
  -Xcxx -O2 \
  -Xcxx -mcpu=apple-m2

BINARY="$SCRATCH/out/Products/Release/ttdd-monitor"
EXPECTED="TTDD Monitor $NEW_VERSION"
ACTUAL="$("$BINARY" --version)"
if [[ "$ACTUAL" != "$EXPECTED" ]]; then
  echo "error: built monitor reports '$ACTUAL', expected '$EXPECTED'" >&2
  exit 1
fi

BUILD_OK=1
echo "built: $BINARY"
echo "version: $ACTUAL"
echo "sha256: $(shasum -a 256 "$BINARY" | awk '{print $1}')"
