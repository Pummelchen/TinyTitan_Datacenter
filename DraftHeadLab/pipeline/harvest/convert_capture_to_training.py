#!/usr/bin/env python3
"""Convert DHT-05 capture JSONL -> DHT-07 training JSONL.

Capture record (from read_capture.py):
  {position: int, token: int, hidden: [float]*3072}
  Semantics: at `advanceSingleToken(token)` entry, finalHiddenBuf holds
  hidden_{p-1} (trunk hidden after processing up to position p-1) and
  `token` is token_p (the token sampled FROM hidden_{p-1}).

Training record (expected by train_head.py):
  {token: int, hidden: [float]*3072, argmax: int}
  Semantics: (token_{p-1}, hidden_{p-1}) -> token_p

Conversion: for each pair of consecutive records (same sequence):
  input_token  = record[p-1].token   (token_{p-1})
  input_hidden = record[p].hidden    (hidden_{p-1})
  target       = record[p].token     (token_p)

Usage:
  python3 convert_capture_to_training.py capture.jsonl --out training.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def convert(capture_path: Path, out_path: Path) -> int:
    records = []
    with open(capture_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if len(records) < 2:
        print(f"ERROR: need at least 2 records, got {len(records)}")
        return 1

    pairs = 0
    skipped_gaps = 0
    with open(out_path, "w") as out:
        for i in range(1, len(records)):
            prev = records[i - 1]
            curr = records[i]
            # Only pair consecutive positions within the same sequence
            if curr["position"] != prev["position"] + 1:
                skipped_gaps += 1
                continue
            pair = {
                "token": prev["token"],
                "hidden": curr["hidden"],
                "argmax": curr["token"],
            }
            out.write(json.dumps(pair) + "\n")
            pairs += 1

    print(f"capture records: {len(records)}")
    print(f"training pairs:  {pairs}")
    print(f"skipped (sequence gaps): {skipped_gaps}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", help="capture JSONL from read_capture.py")
    ap.add_argument("--out", required=True, help="training JSONL output")
    args = ap.parse_args()
    return convert(Path(args.capture), Path(args.out))


if __name__ == "__main__":
    sys.exit(main())
