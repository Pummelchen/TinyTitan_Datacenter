#!/usr/bin/env python3
"""DHT-14 — eval-set hash-exclusion list builder + canary test.

Wiki §7 (audit fix §17-P): held-out eval sets are never trained on and stay real;
a persistent hash-exclusion list is applied to ALL future corpora because repos
evolve and eval content must never leak back in.

Two modes:

  build   — hash every line/segment of the eval sets into an exclusion list
            (SHA-256 of normalized text), stored as JSON.
  check   — scan candidate training shards; any segment whose hash is in the
            exclusion list is reported (and can be dropped with --drop).
  canary  — inject a known eval string into a synthetic shard and prove the
            checker filters it (self-test of the whole mechanism).

Usage:
  python3 eval/exclusion_list.py build --eval-sets eval/sets/*.txt --out eval/exclusion_list.json
  python3 eval/exclusion_list.py check --list eval/exclusion_list.json --shards data/shards/*.jsonl [--drop]
  python3 eval/exclusion_list.py canary   # self-test, exits non-zero on failure
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

NORMALIZE_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Normalize before hashing: collapse whitespace, strip, lowercase.

    Lowercasing + whitespace collapsing makes the exclusion robust to trivial
    reformatting (re-wrapping, indentation changes) while still exact on content.
    """
    return NORMALIZE_WS.sub(" ", text.strip().lower())


def seg_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def segments(text: str, min_chars: int = 40) -> list[str]:
    """Split text into hashable segments: lines, plus sliding windows for
    rewrapped content. Segments shorter than min_chars are ignored (too generic)."""
    segs = []
    for line in text.splitlines():
        if len(line.strip()) >= min_chars:
            segs.append(line)
    # sliding 80-char windows catch rewrapped paragraphs
    flat = NORMALIZE_WS.sub(" ", text)
    window = 80
    for i in range(0, max(0, len(flat) - window + 1), 40):
        segs.append(flat[i : i + window])
    return segs


def cmd_build(args) -> int:
    hashes: dict[str, str] = {}  # hash -> source file
    for pattern in args.eval_sets:
        for p in sorted(glob.glob(pattern)):
            text = Path(p).read_text(encoding="utf-8", errors="replace")
            for seg in segments(text):
                hashes[seg_hash(seg)] = str(p)
    out = {
        "version": 1,
        "normalize": "collapse-whitespace+strip+lower",
        "segment_min_chars": 40,
        "window": 80,
        "count": len(hashes),
        "hashes": sorted(hashes.keys()),
        "sources": sorted(set(hashes.values())),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"built exclusion list: {len(hashes)} hashes from {len(out['sources'])} sources -> {args.out}")
    return 0


def load_list(path: str) -> set[str]:
    data = json.loads(Path(path).read_text())
    return set(data["hashes"])


def cmd_check(args) -> int:
    excluded = load_list(args.list)
    hits = 0
    for pattern in args.shards:
        for p in sorted(glob.glob(pattern)):
            kept_lines = []
            text = Path(p).read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                # candidate texts: the raw line, plus any string values if the
                # line is JSON (shards are JSONL — hash the payload, not the
                # JSON encoding, or quoting/prefixes defeat the hash match)
                candidates = [line]
                try:
                    rec = json.loads(line)
                    if isinstance(rec, dict):
                        candidates.extend(
                            v for v in rec.values() if isinstance(v, str)
                        )
                    elif isinstance(rec, list):
                        candidates.extend(v for v in rec if isinstance(v, str))
                except (json.JSONDecodeError, ValueError):
                    pass
                line_hashes = set()
                for cand in candidates:
                    if len(cand.strip()) >= 40:
                        line_hashes |= {seg_hash(s) for s in segments(cand)}
                if line_hashes & excluded:
                    hits += 1
                    print(f"EXCLUDED: {p}: {line.strip()[:100]}")
                    if not args.drop:
                        kept_lines.append(line)
                else:
                    kept_lines.append(line)
            if args.drop:
                Path(p).write_text("\n".join(kept_lines) + "\n")
    print(f"check complete: {hits} excluded segments")
    return 1 if hits and not args.drop else 0


def cmd_canary(args) -> int:
    """Self-test: build a tiny eval set, inject one of its lines into a shard,
    verify check flags it, verify a clean line passes."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        eval_file = td / "eval.txt"
        canary_line = "The quick brown fox jumps over the lazy dog while quoting pipeline latency percentiles."
        eval_file.write_text(canary_line + "\n\nanother held-out evaluation sentence that must never be trained on.\n")

        list_file = td / "excl.json"
        rc = cmd_build(argparse.Namespace(eval_sets=[str(eval_file)], out=str(list_file)))
        assert rc == 0

        shard = td / "shard.jsonl"
        shard.write_text(
            json.dumps({"text": "completely unrelated training content about compiler optimizations."}) + "\n"
            + json.dumps({"text": canary_line}) + "\n"
        )

        # check without drop: must find the canary
        rc = cmd_check(argparse.Namespace(list=str(list_file), shards=[str(shard)], drop=False))
        if rc != 1:
            print("CANARY FAIL: checker did not flag the injected eval line")
            return 1
        # check with drop: canary removed, clean line kept
        rc = cmd_check(argparse.Namespace(list=str(list_file), shards=[str(shard)], drop=True))
        remaining = shard.read_text()
        if canary_line in remaining:
            print("CANARY FAIL: drop did not remove the canary line")
            return 1
        if "compiler optimizations" not in remaining:
            print("CANARY FAIL: drop removed a clean line")
            return 1
        print("CANARY PASS: injected eval line flagged and dropped; clean line preserved")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--eval-sets", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("check")
    c.add_argument("--list", required=True)
    c.add_argument("--shards", nargs="+", required=True)
    c.add_argument("--drop", action="store_true")
    c.set_defaults(fn=cmd_check)

    k = sub.add_parser("canary")
    k.set_defaults(fn=cmd_canary)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
