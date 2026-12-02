#!/bin/bash
set -euo pipefail

# Prerequisites: a local TT checkout containing the pinned revision and a complete,
# pre-populated SwiftPM dependency cache. Remote Git transport is deliberately disabled;
# missing dependencies fail instead of triggering an unauthorized network fetch.
project=$(cd "$(dirname "$0")/../.." && pwd -P)
ttdd_root="$HOME/Downloads/TTDD"
ttdd_root=$(cd "$ttdd_root" && pwd -P)
revision=f8c996d806123af5d8d0b1ca1a09980a3d50571a
overlay="$project/tools/tt-node-reference/tensor-windows.patch"
window_implementation="$project/tools/tt-node-reference/TensorWindow.swift"
resident_implementation="$project/tools/tt-node-reference/ResidentBuffer.swift"

require_contained() {
    local candidate=$1
    local label=$2
    case "$candidate/" in
        "$ttdd_root"/*) ;;
        *)
            printf 'TTDD: %s must be contained under %s\n' "$label" "$ttdd_root" >&2
            exit 1
            ;;
    esac
}

require_contained "$project" "project"
tt_repo=${1:-"$ttdd_root/TinyTitan"}
if [[ ! -d "$tt_repo" ]]; then
    printf 'TTDD: local TT checkout does not exist: %s\n' "$tt_repo" >&2
    exit 1
fi
tt_repo=$(cd "$tt_repo" && pwd -P)
require_contained "$tt_repo" "TT checkout"

overlay_digest=$(shasum -a 256 "$overlay" | awk '{ print $1 }')
window_digest=$(shasum -a 256 "$window_implementation" | awk '{ print $1 }')
resident_digest=$(shasum -a 256 "$resident_implementation" | awk '{ print $1 }')
work="$project/.runtime/tt-node-reference/$revision-$overlay_digest-$window_digest-$resident_digest"
source_tree="$work/source"
mkdir -p "$work/tmp"
export TMPDIR="$work/tmp"
export GIT_ALLOW_PROTOCOL=file

# Recreate the expected tree on every invocation. An existing tree is retained only
# when every prepared file matches; modified, stale, or extra content is rejected.
stage=$(mktemp -d "$work/preparing.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
git -C "$tt_repo" archive "$revision" | tar -xf - -C "$stage"
(cd "$stage" && patch -s -p1 < "$overlay")
mkdir -p "$stage/sources/Engines/Qwen38FlashNext/ModelIO"
cp "$window_implementation" "$stage/sources/Engines/Qwen38FlashNext/ModelIO/TensorWindow.swift"
cp "$resident_implementation" "$stage/sources/Engines/Qwen38FlashNext/ModelIO/ResidentBuffer.swift"
if [[ -L "$source_tree" ]]; then
    printf 'TTDD: prepared source is a symlink; refusing to build it\n' >&2
    exit 1
elif [[ -d "$source_tree" ]]; then
    if ! diff -qr "$stage" "$source_tree"; then
        printf 'TTDD: prepared source is modified or stale; refusing to build it\n' >&2
        exit 1
    fi
elif [[ -e "$source_tree" ]]; then
    printf 'TTDD: prepared source is modified or not a directory\n' >&2
    exit 1
else
    mv "$stage" "$source_tree"
fi
rm -rf "$stage"
trap - EXIT

swift_build=(
    swift build
    --package-path "$source_tree"
    --scratch-path "$work/build"
    --configuration release
    --disable-automatic-resolution
    --skip-update
)
"${swift_build[@]}" -j 2 --product TinyTitanCLI
bin=$("${swift_build[@]}" --show-bin-path)
printf 'TT revision %s\nOverlay SHA-256 %s\nTensor window SHA-256 %s\nResident buffer SHA-256 %s\n' \
    "$revision" "$overlay_digest" "$window_digest" "$resident_digest"
shasum -a 256 "$bin/TinyTitanCLI"
