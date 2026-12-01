#!/bin/bash
set -euo pipefail

project=$(cd "$(dirname "$0")/../.." && pwd)
tt_repo=${1:-"$project/../TinyTitan"}
revision=f8c996d806123af5d8d0b1ca1a09980a3d50571a
overlay="$project/tools/tt-node-reference/tensor-windows.patch"
digest=$(shasum -a 256 "$overlay" | awk '{ print $1 }')
work="$project/.runtime/tt-node-reference/$digest"
source_tree="$work/source"
mkdir -p "$work/tmp"
export TMPDIR="$work/tmp"

# Publish the prepared checkout only after the pinned archive and every hunk succeed.
if [[ ! -d "$source_tree" ]]; then
    stage=$(mktemp -d "$work/preparing.XXXXXXXX")
    trap 'rm -rf "$stage"' EXIT
    git -C "$tt_repo" archive "$revision" | tar -xf - -C "$stage"
    (cd "$stage" && patch -s -p1 < "$overlay")
    mv "$stage" "$source_tree"
    trap - EXIT
fi
swift build --package-path "$source_tree" --scratch-path "$work/build" \
    -c release -j 2 --product TinyTitanCLI
bin=$(swift build --package-path "$source_tree" --scratch-path "$work/build" -c release --show-bin-path)
printf 'TT revision %s\nOverlay SHA-256 %s\n' "$revision" "$digest"
shasum -a 256 "$bin/TinyTitanCLI"
