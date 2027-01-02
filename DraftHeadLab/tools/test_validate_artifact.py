#!/usr/bin/env python3
"""Tests for tools/validate_artifact.py (DHT-26). Run: python3 tools/test_validate_artifact.py"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import validate_artifact as va  # noqa: E402


def check(name: str, cond: bool) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"{status}: {name}")
    if not cond:
        sys.exit(1)


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], str, bytes]]) -> None:
    """tensors: name -> (shape, dtype, raw_bytes)"""
    header = {}
    offset = 0
    for name, (shape, dtype, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    header_bytes = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for name, (shape, dtype, raw) in tensors.items():
            f.write(raw)


def f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # small custom schema for testing
        schema = {
            "norm_e.weight": {"shape": [4], "dtype": "F32"},
            "mtp_linear.weight": {"shape": [2, 3], "dtype": "F32"},
        }
        schema_file = td / "schema.json"
        schema_file.write_text(json.dumps(schema))

        # 1. valid file passes
        good = td / "good.safetensors"
        write_safetensors(good, {
            "norm_e.weight": ([4], "F32", f32_bytes([1.0, 2.0, 3.0, 4.0])),
            "mtp_linear.weight": ([2, 3], "F32", f32_bytes([0.1] * 6)),
        })
        r = va.validate(good, schema)
        check("valid file passes", r["valid"] is True)
        check("sha256 recorded", len(r.get("sha256", "")) == 64)

        # 2. NaN detected
        import math
        bad = td / "nan.safetensors"
        write_safetensors(bad, {
            "norm_e.weight": ([4], "F32", f32_bytes([1.0, float("nan"), 3.0, 4.0])),
            "mtp_linear.weight": ([2, 3], "F32", f32_bytes([0.1] * 6)),
        })
        r = va.validate(bad, schema)
        check("NaN detected -> invalid", r["valid"] is False)
        check("NaN error message names tensor", any("norm_e" in e for e in r["errors"]))

        # 3. wrong shape detected
        wrong = td / "wrong_shape.safetensors"
        write_safetensors(wrong, {
            "norm_e.weight": ([5], "F32", f32_bytes([1.0] * 5)),
            "mtp_linear.weight": ([2, 3], "F32", f32_bytes([0.1] * 6)),
        })
        r = va.validate(wrong, schema)
        check("wrong shape detected", r["valid"] is False and any("shape" in e for e in r["errors"]))

        # 4. missing required tensor detected
        missing = td / "missing.safetensors"
        write_safetensors(missing, {
            "norm_e.weight": ([4], "F32", f32_bytes([1.0] * 4)),
        })
        r = va.validate(missing, schema)
        check("missing required tensor detected", r["valid"] is False and any("missing" in e for e in r["errors"]))

        # 5. wrong dtype detected
        wrongdt = td / "wrong_dtype.safetensors"
        write_safetensors(wrongdt, {
            "norm_e.weight": ([4], "F16", struct.pack("<4e", 1.0, 2.0, 3.0, 4.0)),
            "mtp_linear.weight": ([2, 3], "F32", f32_bytes([0.1] * 6)),
        })
        r = va.validate(wrongdt, schema)
        check("wrong dtype detected", r["valid"] is False and any("dtype" in e for e in r["errors"]))

        # 6. missing file
        r = va.validate(td / "nope.safetensors", schema)
        check("missing file invalid", r["valid"] is False)

        # 7. bf16 NaN detection (exponent all-ones)
        bf = td / "bf16_nan.safetensors"
        schema_bf = {"w": {"shape": [4], "dtype": "BF16"}}
        # bf16 NaN = 0x7FC0; normal = 0x3F80 (1.0)
        raw = struct.pack("<4H", 0x3F80, 0x7FC0, 0x3F80, 0x3F80)
        write_safetensors(bf, {"w": ([4], "BF16", raw)})
        r = va.validate(bf, schema_bf)
        check("bf16 NaN detected", r["valid"] is False)

        # 8. bf16 clean passes
        bf2 = td / "bf16_ok.safetensors"
        raw = struct.pack("<4H", 0x3F80, 0x4000, 0x4040, 0x4080)
        write_safetensors(bf2, {"w": ([4], "BF16", raw)})
        r = va.validate(bf2, schema_bf)
        check("bf16 clean passes", r["valid"] is True)

    print("all validate_artifact tests passed")


if __name__ == "__main__":
    main()
