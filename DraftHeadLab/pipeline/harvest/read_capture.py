#!/usr/bin/env python3
"""Read DHT-05 capture files (<prefix>.rank<N>.bin) -> JSONL records.

Supports both binary capture formats:
  - DHT1 (legacy 12,300 B/rec):
      header: "DHT1" + UInt32 LE hiddenSize
      record: UInt64 LE position, Int32 LE tokenID, Float32 hidden[hiddenSize]
  - DHT2 (current self-contained EAGLE pair, 12,304 B/rec):
      header: "DHT2" + UInt32 LE hiddenSize
      record: UInt64 LE position, Int32 LE inputTokenID, Int32 LE targetArgmaxID,
              Float32 hidden[hiddenSize]

For DHT2 files, each record already encodes the exact self-contained EAGLE pair:
  {position: int, token: int, argmax: int, hidden: [float]*3072}
which can be passed directly to train_head.py or convert_capture_to_training.py!

Usage:
  python3 pipeline/harvest/read_capture.py <file.bin>... --out capture.jsonl
  python3 pipeline/harvest/read_capture.py <file.bin> --stats
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

MAGIC_V1 = b"DHT1"
MAGIC_V2 = b"DHT2"


def read_capture(path: Path) -> tuple[str, int, list[dict]]:
    data = path.read_bytes()
    magic = data[:4]
    if magic not in (MAGIC_V1, MAGIC_V2):
        raise ValueError(f"{path}: bad magic {magic!r}")
    (hidden_size,) = struct.unpack_from("<I", data, 4)
    if magic == MAGIC_V1:
        rec_fixed = 8 + 4
    else:
        rec_fixed = 8 + 4 + 4
    rec_bytes = rec_fixed + hidden_size * 4
    body = data[8:]
    if len(body) % rec_bytes != 0:
        raise ValueError(
            f"{path}: truncated record ({len(body)} bytes, record={rec_bytes})"
        )
    n = len(body) // rec_bytes
    records = []
    for i in range(n):
        off = 8 + i * rec_bytes
        if magic == MAGIC_V1:
            position, token = struct.unpack_from("<Qi", data, off)
            hidden = struct.unpack_from(f"<{hidden_size}f", data, off + rec_fixed)
            records.append(
                {"position": position, "token": token, "hidden": list(hidden)}
            )
        else:
            position, token, argmax = struct.unpack_from("<Qii", data, off)
            hidden = struct.unpack_from(f"<{hidden_size}f", data, off + rec_fixed)
            records.append(
                {
                    "position": position,
                    "token": token,
                    "argmax": argmax,
                    "hidden": list(hidden),
                }
            )
    return magic.decode("ascii"), hidden_size, records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", help="JSONL output path (overwrites if exists)")
    ap.add_argument("--append", action="store_true", help="append instead of overwrite")
    ap.add_argument("--stats", action="store_true", help="print stats only")
    args = ap.parse_args()

    if args.out and not args.stats and not args.append:
        Path(args.out).unlink(missing_ok=True)

    total = 0
    for f in args.files:
        path = Path(f)
        fmt, hidden_size, records = read_capture(path)
        total += len(records)
        toks = [r["token"] for r in records]
        args_max = [r["argmax"] for r in records if "argmax" in r]
        extra = (
            f" argmax min={min(args_max)} max={max(args_max)}"
            if args_max
            else ""
        )
        print(
            f"{path}: fmt={fmt} hidden={hidden_size} records={len(records)} "
            f"tokens min={min(toks) if toks else '-'} max={max(toks) if toks else '-'}{extra}"
        )
        if args.out and not args.stats:
            with open(args.out, "a") as out:
                for r in records:
                    out.write(json.dumps(r) + "\n")
    print(f"total records: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
