#!/usr/bin/env python3
"""Diff the TT golden first-draft capture against the TTDD draft-field dump.

Usage: compare_draft_fields.py --tt <golden-dir> --ttdd <fields-dir>

The TT directory holds the pinned first-draft capture (f16/u32 fields + manifest)
produced by TTMTPCapture. The TTDD directory holds the production first-draft
stage dump from `ttdd run --mtp-k >= 1 --dump-mtp-draft-fields <dir>` (f32 fields).
Fields are compared in the fixed capture order; the report names the first
unequal field, the first unequal index, and per-field exact/error statistics.
Tolerance for continuous fields is the frozen FP16 boundary budget
atol=2^-10, rtol=2^-8 (values are FP16-representable by convention on both sides).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct

ORDER = [
    "target_hidden",
    "prefc_fused",
    "attention_input",
    "qpacked",
    "vraw",
    "attention_output",
    "mlp_input",
    "route_ids",
    "route_weights",
    "moe_output",
    "draft_residual",
    "mixer_output",
]
WIDTHS = {
    "target_hidden": 10240,
    "prefc_fused": 2560,
    "attention_input": 2560,
    "qpacked": 12288,
    "vraw": 512,
    "attention_output": 2560,
    "mlp_input": 2560,
    "route_ids": 10,
    "route_weights": 10,
    "moe_output": 2560,
    "draft_residual": 10240,
    "mixer_output": 2560,
}
TTDD_NAMES = {"qpacked": "qsa_q_raw", "vraw": "qsa_v_raw", "mixer_output": "mixer_input"}
ATOL = 2**-10
RTOL = 2**-8


def read_f16(path: pathlib.Path, count: int) -> list[float]:
    raw = path.read_bytes()
    return list(struct.unpack("<" + "e" * count, raw[: 2 * count]))


def read_f32(path: pathlib.Path, count: int) -> list[float]:
    raw = path.read_bytes()
    return list(struct.unpack("<" + "f" * count, raw[: 4 * count]))


def compare(name: str, expected: list[float], actual: list[float]) -> dict:
    if len(expected) != len(actual):
        return {"field": name, "status": "lengthMismatch", "expectedCount": len(expected), "actualCount": len(actual)}
    exact = 0
    worst = 0.0
    worst_index = -1
    first_over = -1
    for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
        if not math.isfinite(e) or not math.isfinite(a):
            return {"field": name, "status": "nonFinite", "count": len(expected), "firstNonFiniteIndex": i}
        if e == a:
            exact += 1
        budget = ATOL + RTOL * max(abs(e), abs(a))
        delta = abs(e - a)
        if delta > worst:
            worst, worst_index = delta, i
        if delta > budget and first_over < 0:
            first_over = i
    if name == "route_ids":
        mismatches = [
            i
            for i, (e, a) in enumerate(zip(expected, actual, strict=True))
            if e != a or not 0 <= e <= 0xFFFF_FFFF or e != math.trunc(e)
        ]
        status = "exact" if not mismatches else "routeMismatch"
        return {
            "field": name,
            "status": status,
            "exact": len(expected) - len(mismatches),
            "count": len(expected),
            "firstMismatchIndex": mismatches[0] if mismatches else None,
        }
    if first_over >= 0:
        status = "overTolerance"
    elif worst > 0:
        status = "inTolerance"
    else:
        status = "exact"
    return {
        "field": name,
        "status": status,
        "exact": exact,
        "count": len(expected),
        "maxAbsError": worst,
        "maxAbsErrorIndex": worst_index,
        "firstOverToleranceIndex": first_over,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tt", type=pathlib.Path, required=True)
    parser.add_argument("--ttdd", type=pathlib.Path, required=True)
    arguments = parser.parse_args()

    tt_manifest = json.loads((arguments.tt / "manifest.json").read_text())
    ttdd_manifest = json.loads((arguments.ttdd / "manifest.json").read_text())
    if tt_manifest.get("prompt_token_ids") != ttdd_manifest.get("promptTokenIDs"):
        raise SystemExit("prompt token mismatch between captures")
    if tt_manifest.get("boundary_token_id") != ttdd_manifest.get("boundaryToken"):
        raise SystemExit("boundary token mismatch between captures")

    report = {
        "ttDraftToken": tt_manifest.get("draft_token_id"),
        "ttddDraftToken": ttdd_manifest.get("draftToken"),
        "fields": [],
    }
    first_unequal = None
    for name in ORDER:
        tt_file = arguments.tt / (name + "." + ("u32" if name == "route_ids" else "f16"))
        if name == "route_ids":
            expected = [float(v) for v in struct.unpack("<10I", tt_file.read_bytes()[:40])]
        else:
            expected = read_f16(tt_file, WIDTHS[name])
        ttdd_name = TTDD_NAMES.get(name, name)
        ttdd_file = arguments.ttdd / (ttdd_name + ".f32")
        if not ttdd_file.exists():
            report["fields"].append({"field": name, "status": "missingTTDDField", "expectedFile": str(ttdd_file)})
            if first_unequal is None:
                first_unequal = name
            continue
        actual = read_f32(ttdd_file, WIDTHS[name])
        entry = compare(name, expected, actual)
        report["fields"].append(entry)
        if first_unequal is None and entry["status"] not in ("exact", "inTolerance"):
            first_unequal = name
    report["firstUnequalField"] = first_unequal
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if first_unequal is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
