#!/usr/bin/env python3
"""Offline lookahead-predictor recall report for Phase 0 T0.4.

Inputs are a prefill route record JSONL (`TTDD_PREFILL_ROUTE_RECORD`) and a
GPU-predictor logits dump JSONL (`TTDD_PREFILL_PRED_DUMP`). For each requested
per-token top-k it reports union recall, precision, predicted-but-unused bytes
and routing-weight-weighted recall.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict
from typing import Any

ALIGNED_128_BYTES = 557_056
ALIGNED_192_BYTES = 835_584
EXPERTS_PER_LAYER = 512


def _is_wide(layer: int, expert: int, rank: int) -> bool:
    rotation = (layer + expert) & 3
    return rank == rotation or rank == ((rotation + 1) & 3)


def _expert_bytes(layer: int, expert: int, rank: int) -> int:
    return ALIGNED_192_BYTES if _is_wide(layer, expert, rank) else ALIGNED_128_BYTES


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _key(record: dict[str, Any]) -> tuple[int, int, int]:
    return (int(record["batchIndex"]), int(record["layer"]), int(record["startPosition"]))


def _top_k_indices(logits: list[float], k: int) -> set[int]:
    ranked = sorted(range(len(logits)), key=lambda index: (-logits[index], index))
    return {int(index) for index in ranked[:k]}


def evaluate(
    routes: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    topks: list[int],
    rank: int = 0,
) -> dict[str, Any]:
    routes_by_key = {_key(record): record for record in routes}
    predictions_by_key = {_key(record): record for record in predictions}
    results: dict[str, Any] = {}
    for topk in topks:
        total_actual = 0
        total_hit = 0
        total_predicted = 0
        total_actual_weight = 0.0
        total_hit_weight = 0.0
        total_actual_bytes = 0
        total_unused_bytes = 0
        has_weights = True
        per_layer: dict[int, dict[str, float | int]] = defaultdict(
            lambda: {
                "actual": 0,
                "hit": 0,
                "predicted": 0,
                "actual_weight": 0.0,
                "hit_weight": 0.0,
                "actual_bytes": 0,
                "unused_bytes": 0,
            }
        )
        for key in sorted(predictions_by_key.keys() & routes_by_key.keys()):
            route_record = routes_by_key[key]
            prediction_record = predictions_by_key[key]
            layer = int(route_record["layer"])
            tokens = route_record["tokens"]
            weights = route_record.get("weights")
            logits_rows = prediction_record["logits"]
            if len(tokens) != len(logits_rows):
                raise ValueError(f"token/logit count mismatch at {key}")
            actual: set[int] = set()
            predicted: set[int] = set()
            for token in tokens:
                actual.update(int(expert) for expert in token)
            for token_index in range(len(tokens)):
                predicted.update(_top_k_indices(logits_rows[token_index], topk))
            hit = actual & predicted
            unused = predicted - actual
            actual_bytes = sum(_expert_bytes(layer, expert, rank) for expert in actual)
            unused_bytes = sum(_expert_bytes(layer, expert, rank) for expert in unused)
            stats = per_layer[layer]
            stats["actual"] += len(actual)
            stats["hit"] += len(hit)
            stats["predicted"] += len(predicted)
            stats["actual_bytes"] += actual_bytes
            stats["unused_bytes"] += unused_bytes
            if weights is None:
                has_weights = False
            else:
                for token, token_weights in zip(tokens, weights, strict=True):
                    for expert, weight in zip(token, token_weights, strict=True):
                        value = float(weight)
                        stats["actual_weight"] += value
                        if int(expert) in predicted:
                            stats["hit_weight"] += value
            total_actual += len(actual)
            total_hit += len(hit)
            total_predicted += len(predicted)
            total_actual_bytes += actual_bytes
            total_unused_bytes += unused_bytes
        if has_weights:
            total_actual_weight = sum(stats["actual_weight"] for stats in per_layer.values())
            total_hit_weight = sum(stats["hit_weight"] for stats in per_layer.values())
        results[str(topk)] = {
            "per_layer": {
                str(layer): {
                    "union_recall": (stats["hit"] / stats["actual"]) if stats["actual"] else 0.0,
                    "precision": (stats["hit"] / stats["predicted"]) if stats["predicted"] else 0.0,
                    "weighted_recall": (
                        stats["hit_weight"] / stats["actual_weight"]
                        if has_weights and stats["actual_weight"]
                        else None
                    ),
                    "predicted_unused_bytes": int(stats["unused_bytes"]),
                    "actual_union_bytes": int(stats["actual_bytes"]),
                }
                for layer, stats in sorted(per_layer.items())
            },
            "overall": {
                "union_recall": (total_hit / total_actual) if total_actual else 0.0,
                "precision": (total_hit / total_predicted) if total_predicted else 0.0,
                "weighted_recall": (
                    total_hit_weight / total_actual_weight
                    if has_weights and total_actual_weight
                    else None
                ),
                "predicted_unused_bytes": total_unused_bytes,
                "actual_union_bytes": total_actual_bytes,
                "unused_to_actual_ratio": (
                    total_unused_bytes / total_actual_bytes if total_actual_bytes else 0.0
                ),
            },
        }
    return {"topk": topks, "results": results}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=pathlib.Path)
    parser.add_argument("predictions", type=pathlib.Path)
    parser.add_argument("--topk", default="10,12,14,16")
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    topks = sorted({int(part) for part in args.topk.split(",") if part})
    if any(topk < 1 or topk > EXPERTS_PER_LAYER for topk in topks):
        raise SystemExit("top-k must be within 1...512")
    result = evaluate(
        load_jsonl(args.routes),
        load_jsonl(args.predictions),
        topks,
        rank=args.rank,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
