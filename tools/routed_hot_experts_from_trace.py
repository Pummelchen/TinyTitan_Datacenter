#!/usr/bin/env python3
"""Summarize TTDD layer routing and select the hot-expert set."""

import argparse
import collections
import json
import re


LINE = re.compile(
    r"\[ROUTE-TRACE layer=(\d+) batch=(\d+) token=(\d+) routes=([^\]]+)\]"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r"))
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()

    counts = collections.Counter()
    weights = collections.defaultdict(float)
    tokens = 0
    assignments = 0
    total_weight = 0.0
    for line in args.trace:
        match = LINE.search(line)
        if not match:
            continue
        layer, batch, _token, encoded = match.groups()
        if int(layer) != args.layer or int(batch) != args.batch:
            continue
        tokens += 1
        for entry in encoded.split(","):
            expert, weight = entry.split(":")
            expert = int(expert)
            weight = float(weight)
            counts[expert] += 1
            weights[expert] += weight
            assignments += 1
            total_weight += weight
    if not assignments:
        raise SystemExit("no matching ROUTE-TRACE lines")

    ordered = counts.most_common()
    hot = ordered[: args.top]
    coverage = {}
    for k in (1, 2, 3, 4, 8, 16, 32, 64):
        if k <= len(ordered):
            selected = [expert for expert, _ in ordered[:k]]
            coverage[str(k)] = {
                "unweighted": round(sum(counts[e] for e in selected) / assignments, 6),
                "weighted": round(sum(weights[e] for e in selected) / total_weight, 6),
            }
    report = {
        "layer": args.layer,
        "batch": args.batch,
        "tokens": tokens,
        "assignments": assignments,
        "uniqueExperts": len(ordered),
        "topK": args.top,
        "topExperts": [
            {
                "expert": expert,
                "count": count,
                "unweightedShare": round(count / assignments, 6),
                "weightedShare": round(weights[expert] / total_weight, 6),
            }
            for expert, count in hot
        ],
        "coverage": coverage,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
