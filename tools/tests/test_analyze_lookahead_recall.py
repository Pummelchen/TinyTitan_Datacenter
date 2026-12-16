#!/usr/bin/env python3
"""Unit tests for the Phase 0 lookahead recall analyzer."""

from __future__ import annotations

import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import analyze_lookahead_recall as recall


class LookaheadRecallTests(unittest.TestCase):
    def test_union_precision_weights_and_unused_bytes(self) -> None:
        route = {
            "batchIndex": 0,
            "layer": 1,
            "startPosition": 0,
            "tokens": [[1, 2], [2, 3]],
            "weights": [[0.6, 0.4], [0.7, 0.3]],
        }
        rows = []
        for token_logits in ((4.0, 3.0, 2.0), (4.0, 3.0, 2.0)):
            logits = [0.0] * recall.EXPERTS_PER_LAYER
            if len(rows) == 0:
                logits[1], logits[2], logits[5] = token_logits
            else:
                logits[2], logits[3], logits[5] = token_logits
            rows.append(logits)
        predictions = {
            "batchIndex": 0,
            "layer": 1,
            "startPosition": 0,
            "logits": rows,
        }
        result = recall.evaluate([route], [predictions], [1, 2, 3], rank=0)
        top1 = result["results"]["1"]["overall"]
        self.assertEqual(top1["union_recall"], 2 / 3)
        self.assertAlmostEqual(top1["weighted_recall"], 0.85)
        self.assertEqual(top1["precision"], 1.0)
        top3 = result["results"]["3"]["overall"]
        self.assertEqual(top3["union_recall"], 1.0)
        self.assertAlmostEqual(top3["precision"], 0.75)
        self.assertEqual(
            top3["predicted_unused_bytes"], recall._expert_bytes(1, 5, 0)
        )
        actual_bytes = sum(recall._expert_bytes(1, expert, 0) for expert in (1, 2, 3))
        self.assertEqual(top3["actual_union_bytes"], actual_bytes)
        self.assertAlmostEqual(
            top3["unused_to_actual_ratio"],
            recall._expert_bytes(1, 5, 0) / actual_bytes,
        )
        self.assertEqual(
            result["results"]["1"]["per_layer"]["1"]["union_recall"], 2 / 3
        )

    def test_load_jsonl(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "records.jsonl"
            path.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
            self.assertEqual(recall.load_jsonl(path), [{"a": 1}, {"a": 2}])


if __name__ == "__main__":
    unittest.main()
