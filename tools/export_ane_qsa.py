#!/usr/bin/env python3
"""Build a TTDD rank's fixed eight-token QSA query/gate projection sidecar."""
import argparse
import json
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

# stage -> (tensor suffix, global rows, rank-local rows, pairwise KV sharing)
PROJECTION_SPECS = {
    "qsaQProj": ("self_attn.q_proj.weight", 12288, 3072, False),
    "qsaKProj": ("self_attn.k_proj.weight", 512, 256, True),
    "qsaVProj": ("self_attn.v_proj.weight", 512, 256, True),
}


def bf16(parts):
    words = parts.copy().view("<u2").astype(np.uint32)
    return (words << 16).view(np.float32).reshape(parts.shape[:-1])


def load_shard(root, layer, stage="qsaQProj"):
    manifest = json.loads((root / "manifest.json").read_bytes())
    rank = manifest["rank"]
    if rank not in range(4) or manifest["node"] != f"node{rank + 1}":
        raise ValueError("invalid rank identity")
    if manifest["formatVersion"] != 2 or layer not in range(3, 48, 4):
        raise ValueError("requires a V3 Qwen 3.8 QSA layer")
    if stage not in PROJECTION_SPECS:
        raise ValueError(f"unsupported ANE projection stage {stage}")
    suffix, global_rows, rows, pairwise = PROJECTION_SPECS[stage]
    tensor = f"model.language_model.layers.{layer}.{suffix}"
    placements = sorted((p for p in manifest["placements"] if p["tensor"] == tensor),
                        key=lambda p: p["logicalRange"]["offset"])
    tiles = np.empty((rows, 40, 68), dtype=np.uint8)
    row_base = (rank // 2) * rows if pairwise else rank * rows
    consumed = 0
    for p in placements:
        span = p["logicalRange"]
        count = span["length"]
        replica = p.get("physicalReplicas", [])
        if (p["shape"]["dimensions"] != [global_rows, 2560] or p["logicalDimension"] != 0
                or (rank != p["authoritativeOwner"] and rank not in replica)
                or span["offset"] != row_base + consumed
                or not 0 < count <= rows - consumed):
            raise ValueError(f"invalid ownership, shape or row coverage in {tensor}")
        relative = Path(p["payloadPath"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("payload path escapes rank package")
        path = root
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError("symlink in rank payload path")
        byte_count = count * 40 * 68
        offset = p["payloadRange"]["offset"]
        if (not path.is_relative_to(root) or not path.is_file() or offset < 0
                or byte_count > p["payloadRange"]["length"]):
            raise ValueError(f"invalid payload extent in {tensor}")
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(byte_count)
        if len(data) != byte_count:
            raise ValueError(f"truncated payload for {tensor}")
        tiles[consumed:consumed + count] = np.frombuffer(data, np.uint8).reshape((count, 40, 68))
        consumed += count
    if consumed != rows:
        raise ValueError(f"incomplete row coverage in {tensor}")
    return tiles, rank, tensor, manifest["clusterIdentity"]


def export(root, layer, output, stage="qsaQProj"):
    if output.suffix != ".mlpackage" or output.exists():
        raise ValueError("choose a new .mlpackage output")
    tiles, rank, tensor, identity = load_shard(root.resolve(), layer, stage)
    rows = tiles.shape[0]
    q8 = tiles[:, :, :64].reshape((rows, 2560)).copy()
    scale = bf16(tiles[:, :, 64:66])
    bias = bf16(tiles[:, :, 66:68])
    if not np.isfinite(scale).all() or not np.isfinite(bias).all():
        raise ValueError("nonfinite affine metadata")
    # TT v6.3 materializes affine weights into FP16 constants for Core ML.
    # Perform the original unsigned group-64 affine transform in FP32, then
    # round each effective weight once. The V3 files remain the source.
    weight = (q8.reshape(rows, 40, 64).astype(np.float32) * scale[:, :, None]
              + bias[:, :, None]).astype(np.float16).reshape(rows, 2560)
    if not np.isfinite(weight).all():
        raise ValueError("projection weights exceed the ANE FP16 range")

    @mb.program(input_specs=[mb.TensorSpec(shape=(8, 2560), dtype=types.fp16)],
                opset_version=ct.target.macOS13)
    def projection(hidden):
        return mb.linear(x=hidden, weight=weight, name="query_gate")

    model = ct.convert(projection, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS13,
                       compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    digests = [item["digest"] for item in identity["nodePackageDigests"]
               if item["node"] == f"node{rank + 1}"]
    if len(digests) != 1 or len(digests[0]) != 64:
        raise ValueError("missing rank package digest")
    model.user_defined_metadata.update({
        "ttdd.tensor": tensor, "ttdd.rank": str(rank), "ttdd.packageDigest": digests[0],
    })
    model.short_description = f"TTDD Qwen 3.8 rank-local {stage} projection"
    model.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--stage", choices=sorted(PROJECTION_SPECS), default="qsaQProj")
    args = parser.parse_args()
    export(args.rank_package, args.layer, args.output, args.stage)
