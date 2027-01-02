#!/usr/bin/env python3
"""Convert DHT-05 capture JSONL -> DHT-07 training JSONL.

Supports both:
  1. DHT2 self-contained EAGLE records:
       {position: int, token: int, argmax: int, hidden: [float]*3072}
     Already holds exact (input_token=token_p, input_hidden=hidden_{p-1}, argmax=target_argmax_{p+1})
     per record (safe across prefill chunks and D=1..4 concurrent session slots!).
  2. DHT1 legacy single-stream decode records:
       {position: int, token: int, hidden: [float]*3072}
     Paired across consecutive positions within the same sequence.

Usage:
  python3 convert_capture_to_training.py capture.jsonl --out training.jsonl [--max-vocab 262144]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def convert(capture_path: Path, out_path: Path, max_vocab: int = 0) -> int:
    records = []
    with open(capture_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        print("ERROR: empty capture file")
        return 1

    is_dht2 = "argmax" in records[0]
    pairs = 0
    skipped_gaps = 0
    skipped_oov = 0

    with open(out_path, "w") as out:
        if is_dht2:
            for rec in records:
                tok = int(rec["token"])
                am = int(rec["argmax"])
                if tok < 0 or am < 0:
                    skipped_oov += 1
                    continue
                if max_vocab > 0 and (tok >= max_vocab or am >= max_vocab):
                    skipped_oov += 1
                    continue
                pair = {
                    "token": tok,
                    "hidden": rec["hidden"],
                    "argmax": am,
                }
                out.write(json.dumps(pair) + "\n")
                pairs += 1
        else:
            if len(records) < 2:
                print(f"ERROR: legacy DHT1 needs >= 2 records, got {len(records)}")
                return 1
            for i in range(1, len(records)):
                prev = records[i - 1]
                curr = records[i]
                if curr["position"] != prev["position"] + 1:
                    skipped_gaps += 1
                    continue
                if max_vocab > 0 and (
                    prev["token"] >= max_vocab or curr["token"] >= max_vocab
                ):
                    skipped_oov += 1
                    continue
                pair = {
                    "token": prev["token"],
                    "hidden": curr["hidden"],
                    "argmax": curr["token"],
                }
                out.write(json.dumps(pair) + "\n")
                pairs += 1

    print(f"format:          {'DHT2 (direct EAGLE pairs)' if is_dht2 else 'DHT1 (legacy consecutive)'}")
    print(f"capture records: {len(records)}")
    print(f"training pairs:  {pairs}")
    if not is_dht2:
        print(f"skipped (sequence gaps): {skipped_gaps}")
    if max_vocab > 0 or skipped_oov > 0:
        print(f"skipped (out-of-vocab >= {max_vocab}): {skipped_oov}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", help="capture JSONL from read_capture.py")
    ap.add_argument("--out", required=True, help="training JSONL output")
    ap.add_argument(
        "--max-vocab",
        type=int,
        default=0,
        help="filter records with token IDs >= this value (0=no filter; full Tekken vocab is 262144)",
    )
    args = ap.parse_args()
    return convert(Path(args.capture), Path(args.out), args.max_vocab)


if __name__ == "__main__":
    sys.exit(main())
