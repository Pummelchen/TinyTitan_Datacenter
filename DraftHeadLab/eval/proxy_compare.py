#!/usr/bin/env python3
"""DHT-04 offline proxy comparator (skeleton — cluster capture deferred).

Compares draft-head top-1 predictions against PRE-CAPTURED target-model argmax
and reports proxy agreement per docs/metrics.md §4. Relative-only metric
(exposure bias); cluster evals remain ground truth.

Input formats (JSONL, one position per line):
  captures:  {"pos": int, "target_argmax": int, "context_hash": str}
  drafts:    {"pos": int, "draft_top1": int, "context_hash": str}

Usage:
  .venv/bin/python eval/proxy_compare.py --captures captures.jsonl --drafts drafts.jsonl

Cluster-dependent parts (capture generation, draft inference on the real head)
are intentionally NOT implemented here — they require the 4-node cluster,
which is deferred per owner instruction 2027-01-02 (nodes busy).
"""
import argparse
import json
import sys
from collections import defaultdict


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True, help="pre-captured target argmax JSONL")
    ap.add_argument("--drafts", required=True, help="draft top-1 predictions JSONL")
    args = ap.parse_args()

    captures = {r["pos"]: r for r in load_jsonl(args.captures)}
    drafts = {r["pos"]: r for r in load_jsonl(args.drafts)}

    common = sorted(set(captures) & set(drafts))
    if not common:
        print("ERROR: no overlapping positions between captures and drafts", file=sys.stderr)
        sys.exit(1)

    # Context-hash mismatch = train/serve skew or capture bug — fail loudly.
    mismatched_ctx = sum(
        1 for p in common if captures[p].get("context_hash") != drafts[p].get("context_hash")
    )
    matches = sum(1 for p in common if captures[p]["target_argmax"] == drafts[p]["draft_top1"])
    total = len(common)

    print(f"positions compared: {total}")
    print(f"context-hash mismatches: {mismatched_ctx} (must be 0 — else captures are invalid)")
    print(f"top-1 matches: {matches}")
    print(f"proxy agreement: {matches/total:.4f}  (RELATIVE-ONLY — see docs/metrics.md §4)")
    if mismatched_ctx:
        print("WARNING: invalid comparison — context hashes differ", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
