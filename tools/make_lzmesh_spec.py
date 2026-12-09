#!/usr/bin/env python3
"""Build the pack_experts_lzmesh source spec from a node package manifest.

The packer reads `NUM_SLICES` fixed 16-byte records in `layer*512 + expert`
order:

    uint64 srcOffset        # byte offset in payloads/routed_experts.bin
    uint32 srcAlignedBytes  # 544 KiB or 816 KiB record
    uint16 channelCount     # 128 or 192 (the rank's slice)
    uint16 pad

This tool derives every record from the verified package manifest, so the
LZMESH sidecar is packed from the same bytes the runtime already uses. It does
not read or modify any weight file.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys

LAYERS = 48
EXPERTS = 512
RECORD = struct.Struct("<QIHH")
NAME = re.compile(r"^routed\.layer\.(\d+)\.expert\.(\d+)$")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    placements = [
        p for p in manifest["placements"]
        if p.get("payloadPath") == "payloads/routed_experts.bin"
    ]
    if len(placements) != LAYERS * EXPERTS:
        raise SystemExit(
            f"expected {LAYERS * EXPERTS} routed slices, got {len(placements)}")
    by_key: dict[tuple[int, int], tuple[int, int, int]] = {}
    for placement in placements:
        match = NAME.match(placement["tensor"])
        if not match:
            raise SystemExit(f"unexpected routed tensor id {placement['tensor']!r}")
        layer, expert = int(match.group(1)), int(match.group(2))
        if not (0 <= layer < LAYERS and 0 <= expert < EXPERTS):
            raise SystemExit(f"tensor out of range: {placement['tensor']}")
        payload = placement["payloadRange"]
        channels = placement["logicalRange"]["length"]
        if channels not in (128, 192):
            raise SystemExit(
                f"{placement['tensor']}: unexpected channel count {channels}")
        aligned = payload["length"]
        if aligned != (557_056 if channels == 128 else 835_584):
            raise SystemExit(
                f"{placement['tensor']}: {aligned} bytes does not match {channels} channels")
        key = (layer, expert)
        if key in by_key:
            raise SystemExit(f"duplicate routed slice {key}")
        by_key[key] = (payload["offset"], aligned, channels)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        for layer in range(LAYERS):
            for expert in range(EXPERTS):
                offset, aligned, channels = by_key[(layer, expert)]
                handle.write(RECORD.pack(offset, aligned, channels, 0))
    print(
        f"wrote {args.output} ({LAYERS * EXPERTS} slices, "
        f"{args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
