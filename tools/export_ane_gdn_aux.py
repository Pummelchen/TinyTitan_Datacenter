#!/usr/bin/env python3
"""Build TTDD rank-local fixed-shape GDN auxiliary projection sidecars."""

import argparse
import json
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

PROJECTION_SPECS = {
    "gdnInProjA": "linear_attn.in_proj_a.weight",
    "gdnInProjB": "linear_attn.in_proj_b.weight",
}
BATCH = 8
GLOBAL_ROWS = 48
COLUMNS = 2560
ROWS = 12
GROUPS = COLUMNS // 64


def bf16(parts):
    words = parts.copy().view("<u2").astype(np.uint32)
    return (words << 16).view(np.float32).reshape(parts.shape[:-1])


def _bf16_effective(placements, root, rows, global_columns, dimension, rank):
    """Row-sliced promoted bf16 records -> float32 weights.

    A promoted placement stores raw little-endian bf16 rows for its slice,
    padded to the 16 KiB record boundary; there is no scale/bias, so the value
    is the weight. Only row slices occur for the promoted ANE stages.
    """
    if dimension != 0:
        raise ValueError("promoted bf16 records are row-sliced only")
    root = root.resolve()
    parts = []
    coverage_start = None
    expected_start = 0
    for p in placements:
        span = p.get("logicalRange") or {"offset": 0, "length": rows}
        if not isinstance(span, dict):
            raise ValueError("invalid bf16 logical range")
        count = span.get("length")
        start = span.get("offset", 0)
        if not isinstance(count, int) or not isinstance(start, int):
            raise ValueError("invalid bf16 logical range")
        if start < 0 or count <= 0 or count > rows:
            raise ValueError("invalid bf16 slice length")
        if coverage_start is None:
            coverage_start = start
            expected_start = start
        if start != expected_start:
            raise ValueError("non-contiguous bf16 logical coverage")
        payload_path = p.get("payloadPath")
        if not isinstance(payload_path, str):
            raise ValueError("invalid bf16 payload path")
        relative = Path(payload_path)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError("payload path escapes rank package")
        path = root
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError("symlink in rank payload path")
        if not path.is_relative_to(root):
            raise ValueError("payload path escapes rank package")
        need = count * global_columns * 2
        payload_range = p.get("payloadRange")
        if not isinstance(payload_range, dict):
            raise ValueError("invalid bf16 payload extent")
        offset = payload_range.get("offset")
        length = payload_range.get("length")
        if not isinstance(offset, int) or not isinstance(length, int):
            raise ValueError("invalid bf16 payload extent")
        if not path.is_file() or offset < 0 or need > length:
            raise ValueError("invalid bf16 payload extent")
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(need)
        if len(data) != need:
            raise ValueError("truncated bf16 payload")
        words = np.frombuffer(data, dtype="<u2").reshape(count, global_columns)
        parts.append((words.astype(np.uint32) << 16).view(np.float32))
        expected_start += count
    effective = np.concatenate(parts, axis=0)
    if (
        coverage_start is None
        or effective.shape[0] != rows
        or expected_start - coverage_start != rows
    ):
        raise ValueError("incomplete bf16 logical coverage")
    return effective


def load_shard(root, layer, stage):
    manifest = json.loads((root / "manifest.json").read_bytes())
    rank = manifest["rank"]
    if rank not in range(4) or manifest["node"] != f"node{rank + 1}":
        raise ValueError("invalid rank identity")
    if manifest["formatVersion"] != 2:
        raise ValueError("requires a V3 package")
    if stage not in PROJECTION_SPECS:
        raise ValueError(f"unsupported ANE projection stage {stage}")
    if layer not in range(0, 48, 4):
        raise ValueError(f"layer {layer} is incompatible with {stage}")
    tensor = f"model.language_model.layers.{layer}.{PROJECTION_SPECS[stage]}"
    placements = sorted(
        (p for p in manifest["placements"] if p["tensor"] == tensor), key=lambda p: p["logicalRange"]["offset"]
    )
    if placements and all(p.get("precision") == "BF16" for p in placements):
        return (
            ("effective", _bf16_effective(placements, root, ROWS, COLUMNS, 0, rank)),
            rank,
            tensor,
            manifest["clusterIdentity"],
        )
    tiles = np.empty((ROWS, GROUPS, 68), dtype=np.uint8)
    logical_base = rank * ROWS
    consumed = 0
    for p in placements:
        span = p.get("logicalRange") or {}
        count = span.get("length", 0)
        replica = p.get("physicalReplicas", [])
        if (
            p["shape"]["dimensions"] != [GLOBAL_ROWS, COLUMNS]
            or p["logicalDimension"] != 0
            or (rank != p["authoritativeOwner"] and rank not in replica)
            or span.get("offset") != logical_base + consumed
            or not 0 < count <= ROWS - consumed
        ):
            raise ValueError(f"invalid ownership, shape or logical coverage in {tensor}")
        relative = Path(p["payloadPath"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("payload path escapes rank package")
        path = root
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError("symlink in rank payload path")
        byte_count = count * GROUPS * 68
        offset = p["payloadRange"]["offset"]
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or offset < 0
            or byte_count > p["payloadRange"]["length"]
        ):
            raise ValueError(f"invalid payload extent in {tensor}")
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(byte_count)
        if len(data) != byte_count:
            raise ValueError(f"truncated payload for {tensor}")
        tiles[consumed : consumed + count] = np.frombuffer(data, np.uint8).reshape((count, GROUPS, 68))
        consumed += count
    if consumed != ROWS:
        raise ValueError(f"incomplete logical coverage in {tensor}")
    return tiles, rank, tensor, manifest["clusterIdentity"]


def export(root, layer, output, stage):
    if output.suffix != ".mlpackage" or output.exists():
        raise ValueError("choose a new .mlpackage output")
    tiles, rank, tensor, identity = load_shard(root.resolve(), layer, stage)
    if isinstance(tiles, tuple):
        _, effective = tiles
    else:
        q8 = tiles[:, :, :64].reshape((ROWS, COLUMNS)).copy()
        scale = bf16(tiles[:, :, 64:66])
        bias = bf16(tiles[:, :, 66:68])
        if not np.isfinite(scale).all() or not np.isfinite(bias).all():
            raise ValueError("nonfinite affine metadata")
        effective = (q8.reshape(ROWS, GROUPS, 64).astype(np.float32) * scale[:, :, None] + bias[:, :, None]).reshape(
            ROWS, COLUMNS
        )
    weight = effective.astype(np.float16)
    residual = (effective - weight.astype(np.float32)).astype(np.float16)
    if not np.isfinite(weight).all() or not np.isfinite(residual).all():
        raise ValueError("projection weights exceed the ANE FP16 range")
    combined_weight = np.concatenate((weight, residual), axis=1)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(BATCH, 2 * COLUMNS), dtype=types.fp16)], opset_version=ct.target.macOS13
    )
    def projection(hidden):
        return mb.linear(x=hidden, weight=combined_weight, name="query_gate")

    model = ct.convert(
        projection,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    digests = [item["digest"] for item in identity["nodePackageDigests"] if item["node"] == f"node{rank + 1}"]
    if len(digests) != 1 or len(digests[0]) != 64:
        raise ValueError("missing rank package digest")
    model.user_defined_metadata.update(
        {
            "ttdd.tensor": tensor,
            "ttdd.rank": str(rank),
            "ttdd.packageDigest": digests[0],
        }
    )
    model.short_description = f"TTDD Qwen 3.8 rank-local {stage} projection"
    model.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--stage", choices=sorted(PROJECTION_SPECS), required=True)
    args = parser.parse_args()
    export(args.rank_package, args.layer, args.output, args.stage)
