#!/usr/bin/env python3
"""DHT-26 — trained-head artifact validator.

Validates a re-packed draft-head artifact BEFORE it may be staged for promotion
(DHT-08/DHT-18). Checks:
  1. safetensors header parses; every tensor present in the expected schema
  2. shape/dtype match the expected draft-head geometry (DHT-23 design note §1)
  3. all values finite (no NaN/Inf — the DHT-07 smoke bug class)
  4. SHA-256 recorded for provenance + promotion verify

Usage:
  python3 tools/validate_artifact.py <file.safetensors> [--schema schema.json] [--json out.json]

Exit 0 = valid, 1 = invalid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

# Expected draft-head schema (DHT-23 design note §1/§2). Shapes are the
# single-rank (unsharded) geometry; TP4 shards are validated after all-gather.
DEFAULT_SCHEMA = {
    "embedding.weight": {"shape": [262144, 3072], "dtype": "BF16", "optional": True},
    "norm_e.weight": {"shape": [3072], "dtype": "BF16"},
    "norm_h.weight": {"shape": [3072], "dtype": "BF16"},
    "mtp_linear.weight": {"shape": [768, 6144], "dtype": "BF16"},
    "mtp_linear.bias": {"shape": [768], "dtype": "BF16", "optional": True},
    "lm_head.weight": {"shape": [16384, 768], "dtype": "BF16"},
}

DTYPE_SIZES = {
    "F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8, "U8": 1, "I8": 1,
    "F64": 8, "I16": 2, "U16": 2, "U32": 4, "U64": 8, "BOOL": 1,
}
# MLX/NumPy dtype names for the finite check
NP_DTYPES = {
    "F32": "float32", "F16": "float16", "BF16": "bfloat16", "F64": "float64",
    "I32": "int32", "I64": "int64", "I16": "int16", "U8": "uint8",
    "I8": "int8", "U16": "uint16", "U32": "uint32", "U64": "uint64", "BOOL": "bool",
}


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n_bytes = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n_bytes))
    return header, 8 + n_bytes


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_finite(path: Path, header: dict, data_start: int, tensor: str) -> tuple[bool, str]:
    """Sample-check finiteness of a float tensor (full check for small tensors,
    strided sample for large ones to keep validation fast)."""
    import array

    info = header[tensor]
    dtype = info["dtype"]
    if dtype not in ("F32", "F16", "BF16", "F64"):
        return True, "non-float dtype, finite check skipped"
    begin, end = info["data_offsets"]
    n_elems = (end - begin) // DTYPE_SIZES[dtype]
    fmt = {"F32": "f", "F16": "e", "F64": "d"}.get(dtype)
    if fmt is None:
        # BF16: read as U16 and check exponent bits manually
        with open(path, "rb") as f:
            f.seek(data_start + begin)
            raw = f.read(end - begin)
        u16 = array.array("H")
        u16.frombytes(raw)
        import math
        step = max(1, len(u16) // 100_000)
        for i in range(0, len(u16), step):
            bits = u16[i]
            exp = (bits >> 7) & 0xFF
            if exp == 0xFF:
                return False, f"NaN/Inf at element {i} (bf16 bits=0x{bits:04x})"
        return True, f"sampled {len(range(0, len(u16), step))} of {len(u16)} bf16 elements"
    with open(path, "rb") as f:
        f.seek(data_start + begin)
        raw = f.read(end - begin)
    arr = array.array(fmt)
    arr.frombytes(raw)
    import math
    step = max(1, len(arr) // 100_000)
    for i in range(0, len(arr), step):
        if not math.isfinite(arr[i]):
            return False, f"NaN/Inf at element {i}"
    return True, f"sampled {len(range(0, len(arr), step))} of {len(arr)} elements"


def validate(path: Path, schema: dict) -> dict:
    result = {"file": str(path), "valid": True, "errors": [], "warnings": [], "tensors": {}}
    if not path.exists():
        result["valid"] = False
        result["errors"].append("file does not exist")
        return result

    result["sha256"] = sha256_file(path)
    result["bytes"] = path.stat().st_size

    try:
        header, data_start = read_safetensors_header(path)
    except Exception as e:
        result["valid"] = False
        result["errors"].append(f"header parse failed: {e}")
        return result

    tensors = {k: v for k, v in header.items() if k != "__metadata__"}

    # 1+2. schema check
    for name, spec in schema.items():
        if name not in tensors:
            if spec.get("optional"):
                result["warnings"].append(f"optional tensor missing: {name}")
            else:
                result["valid"] = False
                result["errors"].append(f"required tensor missing: {name}")
            continue
        info = tensors[name]
        shape_ok = list(info["shape"]) == list(spec["shape"])
        dtype_ok = info["dtype"] == spec["dtype"]
        result["tensors"][name] = {
            "shape": info["shape"], "dtype": info["dtype"],
            "shape_ok": shape_ok, "dtype_ok": dtype_ok,
        }
        if not shape_ok:
            result["valid"] = False
            result["errors"].append(
                f"{name}: shape {info['shape']} != expected {spec['shape']}"
            )
        if not dtype_ok:
            result["valid"] = False
            result["errors"].append(
                f"{name}: dtype {info['dtype']} != expected {spec['dtype']}"
            )

    # unexpected tensors are warnings, not errors (schema may be a subset)
    for name in tensors:
        if name not in schema:
            result["warnings"].append(f"tensor not in schema: {name}")

    # 3. finite check on float tensors present in schema
    for name in schema:
        if name in tensors and tensors[name]["dtype"] in ("F32", "F16", "BF16", "F64"):
            ok, msg = check_finite(path, header, data_start, name)
            result["tensors"].setdefault(name, {})["finite"] = ok
            result["tensors"][name]["finite_msg"] = msg
            if not ok:
                result["valid"] = False
                result["errors"].append(f"{name}: {msg}")

    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file")
    ap.add_argument("--schema", help="JSON schema file (default: built-in draft-head schema)")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args()

    schema = DEFAULT_SCHEMA
    if args.schema:
        schema = json.loads(Path(args.schema).read_text())

    result = validate(Path(args.file), schema)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
