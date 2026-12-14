#!/usr/bin/env python3
"""Validate and summarize one pinned-TT first-draft capture directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct

TT_REVISION = "f8c996d806123af5d8d0b1ca1a09980a3d50571a"
CAPTURE_FIELDS = {
    "target_hidden": ("f16", 10240),
    "prefc_fused": ("f16", 2560),
    "collapsed": ("f16", 2560),
    "normalized_embedding": ("f16", 2560),
    "projected_embedding": ("f16", 2560),
    "attention_input": ("f16", 2560),
    "qpacked": ("f16", 12288),
    "vraw": ("f16", 512),
    "attention_output": ("f16", 2560),
    "mlp_input": ("f16", 2560),
    "route_ids": ("u32", 10),
    "route_weights": ("f16", 10),
    "moe_output": ("f16", 2560),
    "draft_residual": ("f16", 10240),
    "mixer_output": ("f16", 2560),
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _require_identity(manifest: dict) -> None:
    expected = {
        "format": "ttdd-tt-mtp-first-draft-v1",
        "tt_revision": TT_REVISION,
        "prompt_token_ids": [100],
        "boundary_token_id": 3709,
        "start_position": 0,
        "predict_next": True,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"capture {key} does not match the pinned prompt contract")


def validate_capture(root: pathlib.Path) -> dict:
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    _require_identity(manifest)
    tensors = manifest.get("tensors")
    if not isinstance(tensors, dict) or set(tensors) != set(CAPTURE_FIELDS):
        raise ValueError("capture tensor fields do not match the required first-draft set")
    total_bytes = 0
    for field, (dtype, count) in CAPTURE_FIELDS.items():
        descriptor = tensors[field]
        relative = descriptor.get("path")
        if (
            descriptor.get("dtype") != dtype
            or descriptor.get("count") != count
            or not isinstance(relative, str)
            or pathlib.PurePath(relative).name != relative
        ):
            raise ValueError(f"invalid descriptor for {field}")
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"missing regular capture file for {field}")
        payload = path.read_bytes()
        item_size = 2 if dtype == "f16" else 4
        if len(payload) != count * item_size:
            raise ValueError(f"wrong byte size for {field}")
        if descriptor.get("sha256") != sha256_bytes(payload):
            raise ValueError(f"SHA-256 mismatch for {field}")
        if dtype == "f16":
            values = struct.unpack("<" + "e" * count, payload)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"non-finite FP16 value in {field}")
        else:
            values = struct.unpack("<" + "I" * count, payload)
            if len(set(values)) != count or any(value >= 512 for value in values):
                raise ValueError(f"invalid route ids in {field}")
        total_bytes += len(payload)
    try:
        draft_token = int((root / "draft_token.txt").read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        raise ValueError("invalid draft token recording") from exc
    if draft_token < 0 or draft_token >= 248320 or manifest.get("draft_token_id") != draft_token:
        raise ValueError("draft token disagrees with the manifest or vocabulary")
    return {
        "format": manifest["format"],
        "tt_revision": TT_REVISION,
        "draft_token_id": draft_token,
        "tensor_payload_bytes": total_bytes,
        "tensors": tensors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=pathlib.Path)
    arguments = parser.parse_args()
    result = validate_capture(arguments.capture)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
