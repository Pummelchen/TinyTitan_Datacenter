#!/usr/bin/env python3
"""Extract the Mistral 5 Nano (NemoChonk) vision tower into a safetensors sidecar.

The TTDD split bundle stores vision tensors split four ways inside each node's
trunk.bin. The serving process runs the vision encoder on rank 0, so it needs a
complete sidecar next to the model package:

    <packages>/vision/vision_weights.safetensors

This script reads the official consolidated checkpoint and writes only the
vision/projector tensors (original names, BF16 bytes unchanged). It is an
offline extraction tool; it does not start or stop any service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import struct
import sys

PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
EXPECTED = 276
CHUNK = 8 * 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=str(pathlib.Path.home() / "Downloads" / "Mistral5Nano"),
        help="consolidated checkpoint directory",
    )
    parser.add_argument("--output", required=True, help="output sidecar path")
    args = parser.parse_args()

    source = pathlib.Path(args.source)
    output = pathlib.Path(args.output)
    index = json.loads((source / "consolidated.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    selected = {
        name: shard
        for name, shard in weight_map.items()
        if name.startswith(PREFIXES)
    }
    if len(selected) != EXPECTED:
        print(
            f"error: expected {EXPECTED} vision tensors, found {len(selected)}",
            file=sys.stderr,
        )
        return 1

    shards = sorted(set(selected.values()))
    headers: dict[str, dict[str, tuple[str, list[int], int, int]]] = {}
    data_starts: dict[str, int] = {}
    for shard in shards:
        with (source / shard).open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
        data_starts[shard] = 8 + header_len
        headers[shard] = {}
        for name in selected:
            if selected[name] != shard:
                continue
            entry = header[name]
            offsets = entry["data_offsets"]
            headers[shard][name] = (
                entry["dtype"],
                entry["shape"],
                int(offsets[0]),
                int(offsets[1]),
            )

    names = sorted(selected)
    out_header: dict[str, dict[str, object]] = {}
    cursor = 0
    spans: list[tuple[str, int, int]] = []
    for name in names:
        shard = selected[name]
        dtype, shape, start, end = headers[shard][name]
        length = end - start
        out_header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + length],
        }
        spans.append((shard, start, length))
        cursor += length
    header_bytes = json.dumps(
        out_header, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as out:
        prefix = struct.pack("<Q", len(header_bytes)) + header_bytes
        out.write(prefix)
        digest.update(prefix)
        open_shards: dict[str, object] = {}
        try:
            for shard, start, length in spans:
                handle = open_shards.get(shard)
                if handle is None:
                    handle = (source / shard).open("rb")
                    open_shards[shard] = handle
                handle.seek(data_starts[shard] + start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(CHUNK, remaining))
                    if not chunk:
                        raise SystemExit(f"short read in {shard}")
                    out.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
        finally:
            for handle in open_shards.values():
                handle.close()
    temporary.replace(output)
    print(f"tensors: {len(names)}")
    print(f"bytes: {cursor}")
    print(f"sha256: {digest.hexdigest()}")
    print(f"output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
