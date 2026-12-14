#!/usr/bin/env python3
"""Build TTDD rank/layer/expert-local routed Q4 projection sidecars."""

import argparse
import json
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

BATCH = 8
HIDDEN = 2560
INTERMEDIATE = 640
GROUP_SIZE = 64
HIDDEN_GROUPS = HIDDEN // GROUP_SIZE
TILE_BYTES = 36
PACKED_BYTES = 32
RECORD_ALIGNMENT = 16 * 1024
STAGES = ("gate", "up", "down")
WEIGHT_ENCODING = "q4-g64-bf16-affine-fp16-high-residual"


def bf16(parts):
    words = parts.copy().view("<u2").astype(np.uint32)
    return (words << 16).view(np.float32).reshape(parts.shape[:-1])


def channel_count(layer, expert, rank):
    rotation = (layer + expert) % 4
    return 192 if (rank - rotation) % 4 in (0, 1) else 128


def channel_start(layer, expert, rank):
    return sum(channel_count(layer, expert, other) for other in range(rank))


def record_byte_counts(channels):
    gate_up = channels * 2 * HIDDEN_GROUPS * TILE_BYTES
    down = HIDDEN * (channels // GROUP_SIZE) * TILE_BYTES
    raw = gate_up + down
    aligned = ((raw + RECORD_ALIGNMENT - 1) // RECORD_ALIGNMENT) * RECORD_ALIGNMENT
    return gate_up, down, raw, aligned


def load_routed_stage(root, layer, expert, stage):
    if stage not in STAGES:
        raise ValueError(f"unsupported routed-expert stage {stage}")
    if layer not in range(48) or expert not in range(512):
        raise ValueError("layer must be in 0..<48 and expert in 0..<512")
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_bytes())
    rank = manifest["rank"]
    if (
        rank not in range(4)
        or manifest["node"] != f"node{rank + 1}"
        or manifest["formatVersion"] != 2
        or manifest["clusterIdentity"]["packageFormatVersion"] != 2
    ):
        raise ValueError("invalid rank identity or non-V3 package")

    tensor = f"routed.layer.{layer}.expert.{expert}"
    placements = [p for p in manifest["placements"] if p["tensor"] == tensor]
    if len(placements) != 1:
        raise ValueError(f"expected one {tensor} placement")
    p = placements[0]
    channels = channel_count(layer, expert, rank)
    start = channel_start(layer, expert, rank)
    span = p.get("logicalRange") or {}
    if (
        p["shape"]["dimensions"] != [INTERMEDIATE, HIDDEN]
        or p["logicalDimension"] != 0
        or span.get("offset") != start
        or span.get("length") != channels
        or (rank != p["authoritativeOwner"] and rank not in p.get("physicalReplicas", []))
    ):
        raise ValueError(f"invalid ownership, shape or channel slice in {tensor}")

    relative = Path(p["payloadPath"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("payload path escapes rank package")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("symlink in rank payload path")
    gate_up_bytes, down_bytes, raw_bytes, aligned_bytes = record_byte_counts(channels)
    offset = p["payloadRange"]["offset"]
    if (
        not path.is_relative_to(root)
        or not path.is_file()
        or offset < 0
        or offset % RECORD_ALIGNMENT != 0
        or p["payloadRange"]["length"] != aligned_bytes
        or offset + aligned_bytes > path.stat().st_size
    ):
        raise ValueError(f"invalid routed-expert payload extent in {tensor}")
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(aligned_bytes)
    if len(data) != aligned_bytes:
        raise ValueError(f"truncated routed-expert record in {tensor}")
    record = np.frombuffer(data, np.uint8)
    if record[raw_bytes:].any():
        raise ValueError(f"nonzero routed-expert alignment padding in {tensor}")

    if stage in ("gate", "up"):
        pair = 0 if stage == "gate" else 1
        tiles = record[:gate_up_bytes].reshape(channels, 2, HIDDEN_GROUPS, TILE_BYTES)[:, pair].copy()
        layout = {
            "pair": pair,
            "rowStrideBytes": 2 * HIDDEN_GROUPS * TILE_BYTES,
            "stageTileBytes": channels * HIDDEN_GROUPS * TILE_BYTES,
        }
    else:
        tiles = record[gate_up_bytes:raw_bytes].reshape(HIDDEN, channels // GROUP_SIZE, TILE_BYTES).copy()
        layout = {
            "rowStrideBytes": (channels // GROUP_SIZE) * TILE_BYTES,
            "stageTileBytes": down_bytes,
            "sectionOffset": gate_up_bytes,
        }

    digests = [
        item["digest"] for item in manifest["clusterIdentity"]["nodePackageDigests"] if item["node"] == manifest["node"]
    ]
    if len(digests) != 1 or len(digests[0]) != 64:
        raise ValueError("missing rank package digest")
    try:
        bytes.fromhex(digests[0])
    except ValueError as error:
        raise ValueError("invalid rank package digest") from error
    source = {
        "rank": rank,
        "node": manifest["node"],
        "layer": layer,
        "expert": expert,
        "stage": stage,
        "tensor": tensor,
        "packageDigest": digests[0],
        "channelStart": start,
        "channelCount": channels,
        "payloadPath": p["payloadPath"],
        "payloadOffset": offset,
        "payloadLength": aligned_bytes,
        "rawRecordBytes": raw_bytes,
    }
    source.update(layout)
    return tiles, source


def effective_weights(tiles):
    rows, groups = tiles.shape[:2]
    columns = groups * GROUP_SIZE
    packed = tiles[:, :, :PACKED_BYTES]
    q4 = np.stack((packed & 0x0F, packed >> 4), axis=-1).reshape(rows, groups, GROUP_SIZE).astype(np.float32)
    scale = bf16(tiles[:, :, 32:34])
    bias = bf16(tiles[:, :, 34:36])
    if not np.isfinite(scale).all() or not np.isfinite(bias).all():
        raise ValueError("nonfinite Q4 affine metadata")
    effective = (q4 * scale[:, :, None] + bias[:, :, None]).reshape(rows, columns)
    high = effective.astype(np.float16)
    residual = (effective - high.astype(np.float32)).astype(np.float16)
    if not np.isfinite(high).all() or not np.isfinite(residual).all():
        raise ValueError("projection weights exceed the ANE FP16 range")
    return np.concatenate((high, residual), axis=1)


def export(root, layer, expert, stage, output):
    if output.suffix != ".mlpackage" or output.exists():
        raise ValueError("choose a new .mlpackage output")
    tiles, source = load_routed_stage(root, layer, expert, stage)
    combined_weight = effective_weights(tiles)
    rows, columns = tiles.shape[0], tiles.shape[1] * GROUP_SIZE
    input_columns = 2 * columns

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(BATCH, input_columns), dtype=types.fp16)], opset_version=ct.target.macOS13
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
    model.user_defined_metadata.update(
        {
            "ttdd.tensor": source["tensor"],
            "ttdd.rank": str(source["rank"]),
            "ttdd.layer": str(layer),
            "ttdd.expert": str(expert),
            "ttdd.stage": stage,
            "ttdd.channelStart": str(source["channelStart"]),
            "ttdd.channelCount": str(source["channelCount"]),
            "ttdd.batchSize": str(BATCH),
            "ttdd.sourceTileBytes": str(TILE_BYTES),
            "ttdd.weightEncoding": WEIGHT_ENCODING,
            "ttdd.packageDigest": source["packageDigest"],
        }
    )
    model.short_description = f"TTDD rank-local routed Q4 {stage} projection, layer {layer}, expert {expert}"
    model.save(str(output))
    report = dict(source)
    report.update(
        {
            "output": str(output),
            "batchSize": BATCH,
            "sourceColumns": columns,
            "inputColumns": input_columns,
            "outputRows": rows,
            "weightEncoding": WEIGHT_ENCODING,
        }
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--expert", type=int, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args()
    export(args.rank_package, args.layer, args.expert, args.stage, args.output)
