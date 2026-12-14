#!/usr/bin/env python3
"""Focused tests for the golden-vs-TTDD first-draft field comparator."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import unittest

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tt-mtp-capture" / "compare_draft_fields.py"
spec = importlib.util.spec_from_file_location("compare_draft_fields", SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load comparator from {SCRIPT}")
comparator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparator)

WIDTHS = comparator.WIDTHS


def write_tt_capture(root: pathlib.Path, overrides: dict[str, list[float]] | None = None) -> None:
    manifest = {
        "format": "ttdd-tt-mtp-first-draft-v1",
        "tt_revision": comparator.TT_REVISION if hasattr(comparator, "TT_REVISION") else "x",
        "prompt_token_ids": [100],
        "boundary_token_id": 3709,
        "start_position": 0,
        "predict_next": True,
        "draft_token_id": 5513,
        "tensors": {},
    }
    for name, count in WIDTHS.items():
        values = [0.0] * count
        if overrides and name in overrides:
            values[: len(overrides[name])] = overrides[name]
        payload = (
            struct.pack("<" + "I" * count, *[int(v) for v in values])
            if name == "route_ids"
            else struct.pack("<" + "e" * count, *values)
        )
        (root / (name + ("." if name != "route_ids" else ".") + ("u32" if name == "route_ids" else "f16"))).write_bytes(
            payload
        )
    (root / "manifest.json").write_text(json.dumps(manifest))


def write_ttdd_capture(root: pathlib.Path, overrides: dict[str, list[float]] | None = None) -> None:
    manifest = {
        "format": "ttdd-mtp-draft-fields-v1",
        "boundaryToken": 3709,
        "draftToken": 5513,
        "promptTokenIDs": [100],
        "fields": [],
    }
    for name, count in WIDTHS.items():
        values = [0.0] * count
        if overrides and name in overrides:
            values[: len(overrides[name])] = overrides[name]
        ttdd_name = comparator.TTDD_NAMES.get(name, name)
        (root / (ttdd_name + ".f32")).write_bytes(struct.pack("<" + "f" * count, *values))
    (root / "manifest.json").write_text(json.dumps(manifest))


class CompareDraftFieldsTests(unittest.TestCase):
    def test_nonfinite_values_fail_on_either_side(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            for expected, actual in ((value, 0.0), (0.0, value), (value, value)):
                with self.subTest(expected=expected, actual=actual):
                    entry = comparator.compare("target_hidden", [1.0, expected], [1.0, actual])
                    check.equal(entry["status"], "nonFinite")
                    check.equal(entry["firstNonFiniteIndex"], 1)
                    json.dumps(entry, allow_nan=False)

    def test_route_ids_are_compared_without_truncation(self) -> None:
        for expected, actual in ((7.0, 7.25), (7.25, 7.25), (-1.0, -1.0), (2**32, 2**32)):
            with self.subTest(expected=expected, actual=actual):
                entry = comparator.compare("route_ids", [3.0, expected], [3.0, actual])
                check.equal(entry["status"], "routeMismatch")
                check.equal(entry["firstMismatchIndex"], 1)

    def test_nonfinite_capture_fails_the_cli_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tt = pathlib.Path(temp) / "tt"
            ttdd = pathlib.Path(temp) / "ttdd"
            tt.mkdir()
            ttdd.mkdir()
            write_tt_capture(tt)
            write_ttdd_capture(ttdd, {"attention_input": [float("nan")]})
            report = self._compare(tt, ttdd)
            check.equal(report["firstUnequalField"], "attention_input")
            json.dumps(report, allow_nan=False)

    def test_all_zero_fields_report_all_exact_and_draft_tokens_match(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tt = pathlib.Path(temp) / "tt"
            ttdd = pathlib.Path(temp) / "ttdd"
            tt.mkdir()
            ttdd.mkdir()
            write_tt_capture(tt)
            write_ttdd_capture(ttdd)
            report = self._compare(tt, ttdd)
            if report["firstUnequalField"] is not None:
                self.fail(f"Unexpected mismatch in {report['firstUnequalField']!r}")
            check.equal({f["status"] for f in report["fields"]}, {"exact"})
            check.equal(report["ttDraftToken"], report["ttddDraftToken"])

    def test_out_of_tolerance_change_names_first_unequal_field(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tt = pathlib.Path(temp) / "tt"
            ttdd = pathlib.Path(temp) / "ttdd"
            tt.mkdir()
            ttdd.mkdir()
            write_tt_capture(tt)
            write_ttdd_capture(ttdd, {"attention_input": [1.0]})
            report = self._compare(tt, ttdd)
            check.equal(report["firstUnequalField"], "attention_input")
            entry = next(f for f in report["fields"] if f["field"] == "attention_input")
            check.equal(entry["status"], "overTolerance")
            check.equal(entry["firstOverToleranceIndex"], 0)

    def test_route_id_change_is_reported_as_route_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tt = pathlib.Path(temp) / "tt"
            ttdd = pathlib.Path(temp) / "ttdd"
            tt.mkdir()
            ttdd.mkdir()
            write_tt_capture(tt)
            write_ttdd_capture(ttdd, {"route_ids": [7]})
            report = self._compare(tt, ttdd)
            check.equal(report["firstUnequalField"], "route_ids")

    def _compare(self, tt: pathlib.Path, ttdd: pathlib.Path) -> dict:
        import io
        from contextlib import redirect_stdout

        argv = sys.argv
        sys.argv = ["compare", "--tt", str(tt), "--ttdd", str(ttdd)]
        buffer = io.StringIO()
        try:
            with redirect_stdout(buffer):
                code = comparator.main()
        finally:
            sys.argv = argv
        report = json.loads(buffer.getvalue())
        check.equal(code, 0 if report["firstUnequalField"] is None else 1)
        return report


if __name__ == "__main__":
    unittest.main()
