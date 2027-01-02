#!/usr/bin/env python3
"""Read DHT-05 capture files (<prefix>.rank<N>.bin) -> JSONL training records.

Binary format (NanoDHTCapture.swift):
  header: "DHT1" + UInt32 LE hiddenSize
  record: UInt64 LE position, Int32 LE tokenID, Float32 LE hidden[hiddenSize]

Pair semantics: (hidden at position-1) -> tokenID, i.e. the EAGLE training
pair the draft head must learn to predict.

Usage:
  python3 pipeline/harvest/read_capture.py <file.bin>... --out capture.jsonl
  python3 pipeline/harvest/read_capture.py <file.bin> --stats   # header only
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

MAGIC = b"DHT1"
RECORD_FIXED = 8 + 4  # position + tokenID


def read_capture(path: Path) -> tuple[int, list[dict]]:
    data = path.read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: bad magic {data[:4]!r}")
    (hidden_size,) = struct.unpack_from("<I", data, 4)
    rec_bytes = RECORD_FIXED + hidden_size * 4
    body = data[8:]
    if len(body) % rec_bytes != 0:
        raise ValueError(
            f"{path}: truncated record ({len(body)} bytes, record={rec_bytes})"
        )
    n = len(body) // rec_bytes
    records = []
    for i in range(n):
        off = 8 + i * rec_bytes
        position, token = struct.unpack_from("<Qi", data, off)
        hidden = struct.unpack_from(f"<{hidden_size}f", data, off + RECORD_FIXED)
        records.append({"position": position, "token": token, "hidden": list(hidden)})
    return hidden_size, records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", help="JSONL output path")
    ap.add_argument("--stats", action="store_true", help="print stats only")
    args = ap.parse_args()

    total = 0
    for f in args.files:
        path = Path(f)
        hidden_size, records = read_capture(path)
        total += len(records)
        toks = [r["token"] for r in records]
        print(f"{path}: hidden={hidden_size} records={len(records)} "
              f"tokens min={min(toks) if toks else '-'} max={max(toks) if toks else '-'}")
        if args.out and not args.stats:
            with open(args.out, "a") as out:
                for r in records:
                    out.write(json.dumps(r) + "\n")
    print(f"total records: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
