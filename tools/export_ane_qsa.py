#!/usr/bin/env python3
"""Build TTDD rank-local fixed-shape QSA projection sidecars."""

import argparse
import json
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

# stage -> (suffix, global rows, global columns, local rows, local groups,
#           logical dimension, pairwise KV sharing, complete replica, contiguous)
PROJECTION_SPECS = {
    "qsaQProj": ("self_attn.q_proj.weight", 12288, 2560, 3072, 40, 0, False, False, True),
    "qsaKProj": ("self_attn.k_proj.weight", 512, 2560, 256, 40, 0, True, False, True),
    "qsaVProj": ("self_attn.v_proj.weight", 512, 2560, 256, 40, 0, True, False, True),
    "qsaOProj": ("self_attn.o_proj.weight", 2560, 6144, 2560, 24, 1, False, False, True),
    "qsaIndexQ": ("self_attn.indexer.index_q_proj.weight", 512, 2560, 512, 40, 0, False, True, True),
    "qsaIndexK": ("self_attn.indexer.index_k_proj.weight", 128, 2560, 128, 40, 0, False, True, True),
    "gdnInProjQKV": ("linear_attn.in_proj_qkv.weight", 10240, 2560, 2560, 40, 0, False, False, False),
    "gdnInProjZ": ("linear_attn.in_proj_z.weight", 6144, 2560, 1536, 40, 0, False, False, False),
    "gdnOutProj": ("linear_attn.out_proj.weight", 2560, 6144, 2560, 24, 1, False, False, True),
    "hcAttnDown": ("attn_hyper_connection.input_mix_weight_down.weight", 320, 10240, 320, 160, 0, False, True, True),
    "hcAttnUp": ("attn_hyper_connection.input_mix_weight_up.weight", 10240, 320, 10240, 5, 0, False, True, True),
    "hcMLPDown": ("mlp_hyper_connection.input_mix_weight_down.weight", 320, 10240, 320, 160, 0, False, True, True),
    "hcMLPUp": ("mlp_hyper_connection.input_mix_weight_up.weight", 10240, 320, 10240, 5, 0, False, True, True),
    "moeRouterGate": ("mlp.gate.weight", 512, 2560, 512, 40, 0, False, True, True),
    "moeSharedGate": ("mlp.shared_expert_gate.weight", 1, 2560, 1, 40, 0, False, True, True),
}


def bf16(parts):
    words = parts.copy().view("<u2").astype(np.uint32)
    return (words << 16).view(np.float32).reshape(parts.shape[:-1])


SHARED_STAGES = {"moeSharedUp": "up", "moeSharedGateProj": "gate", "moeSharedDown": "down"}


def shared_channels(layer, rank):
    rotation = layer % 4
    return 192 if (rank - rotation) % 4 in (0, 1) else 128


def shared_channel_start(layer, rank):
    return sum(shared_channels(layer, other) for other in range(rank))


def load_shared_stage(root, layer, stage):
    """Rank-local shared-expert slice: `shared.layer.L` placement, Q8 record with
    gate/up rows interleaved per channel (stride 2*40*68) and a down section
    [2560, C/64, 68] following C such rows. Channels split 192/192/128/128 by
    rotation `layer % 4`; only this rank's slice exists in its dense.bin."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    rank = manifest["rank"]
    if rank not in range(4) or manifest["node"] != f"node{rank + 1}":
        raise ValueError("invalid rank identity")
    if manifest["formatVersion"] != 2:
        raise ValueError("requires a V3 package")
    if stage not in SHARED_STAGES or layer not in range(48):
        raise ValueError("not a shared-expert stage")
    kind = SHARED_STAGES[stage]
    hf_suffix = {"up": "up_proj", "gate": "gate_proj", "down": "down_proj"}[kind]
    tensor = f"model.language_model.layers.{layer}.mlp.shared_expert.{hf_suffix}.weight"
    placements = [p for p in manifest["placements"] if p["tensor"] == f"shared.layer.{layer}"]
    if len(placements) != 1:
        raise ValueError(f"expected one shared.layer.{layer} placement")
    p = placements[0]
    span = p.get("logicalRange") or {}
    channels, start = span.get("length", 0), span.get("offset", 0)
    expected_start = shared_channel_start(layer, rank)
    if (
        p["shape"]["dimensions"] != [640, 2560]
        or p["logicalDimension"] != 0
        or (rank != p["authoritativeOwner"] and rank not in p.get("physicalReplicas", []))
        or channels != shared_channels(layer, rank)
        or start != expected_start
    ):
        raise ValueError("invalid shared-expert placement or channel slice")
    relative = Path(p["payloadPath"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("payload path escapes rank package")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("symlink in rank payload path")
    groups = 2560 // 64
    gate_up_bytes = channels * 2 * groups * 68
    down_bytes = 2560 * (channels // 64) * 68
    byte_count = gate_up_bytes + down_bytes
    offset = p["payloadRange"]["offset"]
    if not path.is_relative_to(root) or not path.is_file() or offset < 0 or byte_count > p["payloadRange"]["length"]:
        raise ValueError("invalid shared-expert payload extent")
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(byte_count)
    if len(data) != byte_count:
        raise ValueError("truncated shared-expert record")
    chunk = np.frombuffer(data, np.uint8)
    if kind == "up":
        tiles = chunk[:gate_up_bytes].reshape(channels, 2, groups, 68)[:, 1]
    elif kind == "gate":
        tiles = chunk[:gate_up_bytes].reshape(channels, 2, groups, 68)[:, 0]
    else:
        tiles = chunk[gate_up_bytes:].reshape(2560, channels // 64, 68)
    return tiles.copy(), rank, tensor, manifest["clusterIdentity"]


def load_shared_stage_cluster(root, layer, stage, rank=0):
    if rank not in range(4):
        raise ValueError("invalid artifact rank")
    root = root.resolve()
    if stage in ("moeSharedUp", "moeSharedGateProj"):
        full = np.empty((640, 40, 68), dtype=np.uint8)
    elif stage == "moeSharedDown":
        full = np.empty((2560, 10, 68), dtype=np.uint8)
    else:
        raise ValueError("not a shared-expert stage")
    tensor = None
    identity = None
    for index in range(4):
        local, _, local_tensor, local_identity = load_shared_stage(root / f"node{index + 1}", layer, stage)
        if index == 0:
            tensor = local_tensor
            identity = local_identity
        elif local_identity != identity:
            raise ValueError("shared-expert cluster identity mismatch")
        start = shared_channel_start(layer, index)
        channels = shared_channels(layer, index)
        if stage in ("moeSharedUp", "moeSharedGateProj"):
            full[start : start + channels] = local
        else:
            full[:, start // 64 : (start + channels) // 64] = local
    return full, rank, tensor, identity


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


def load_shard(root, layer, stage="qsaQProj"):
    manifest = json.loads((root / "manifest.json").read_bytes())
    rank = manifest["rank"]
    if rank not in range(4) or manifest["node"] != f"node{rank + 1}":
        raise ValueError("invalid rank identity")
    if manifest["formatVersion"] != 2:
        raise ValueError("requires a V3 package")
    if stage not in PROJECTION_SPECS:
        raise ValueError(f"unsupported ANE projection stage {stage}")
    if stage.startswith("qsa"):
        valid_layer = layer in range(3, 48, 4)
    elif stage.startswith("gdn"):
        valid_layer = layer in range(0, 48, 4)
    else:
        valid_layer = layer in range(48)
    if not valid_layer:
        raise ValueError(f"layer {layer} is incompatible with {stage}")
    suffix, global_rows, global_columns, rows, groups, dimension, pairwise, full_replica, contiguous = PROJECTION_SPECS[
        stage
    ]
    tensor = f"model.language_model.layers.{layer}.{suffix}"
    placements = sorted(
        (p for p in manifest["placements"] if p["tensor"] == tensor),
        key=lambda p: (p.get("logicalRange") or {"offset": 0})["offset"],
    )
    if full_replica:
        if len(placements) != 1 or placements[0].get("logicalRange") is not None:
            raise ValueError(f"expected one complete replica in {tensor}")
        placements = [dict(placements[0])]
        placements[0]["logicalRange"] = {"offset": 0, "length": rows}
    if placements and all(p.get("precision") == "BF16" for p in placements):
        return (
            ("effective", _bf16_effective(placements, root, rows, global_columns, dimension, rank)),
            rank,
            tensor,
            manifest["clusterIdentity"],
        )
    tiles = np.empty((rows, groups, 68), dtype=np.uint8)
    local_length = rows if dimension == 0 else groups * 64
    logical_base = (rank // 2) * rows if pairwise else 0 if full_replica else rank * local_length
    consumed = 0
    previous_end = 0
    for p in placements:
        span = p["logicalRange"]
        count = span["length"]
        replica = p.get("physicalReplicas", [])
        global_length = global_rows if dimension == 0 else global_columns
        valid_range = (
            span["offset"] == logical_base + consumed
            if contiguous
            else previous_end <= span["offset"] and span["offset"] + count <= global_length
        )
        if (
            p["shape"]["dimensions"] != [global_rows, global_columns]
            or p["logicalDimension"] != dimension
            or (rank != p["authoritativeOwner"] and rank not in replica)
            or not valid_range
            or not 0 < count <= local_length - consumed
            or (dimension == 1 and count % 64 != 0)
        ):
            raise ValueError(f"invalid ownership, shape or logical coverage in {tensor}")
        previous_end = span["offset"] + count
        relative = Path(p["payloadPath"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("payload path escapes rank package")
        path = root
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError("symlink in rank payload path")
        tile_count = count * groups if dimension == 0 else rows * (count // 64)
        byte_count = tile_count * 68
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
        chunk = np.frombuffer(data, np.uint8)
        if dimension == 0:
            tiles[consumed : consumed + count] = chunk.reshape((count, groups, 68))
        else:
            group_base = consumed // 64
            group_count = count // 64
            tiles[:, group_base : group_base + group_count] = chunk.reshape((rows, group_count, 68))
        consumed += count
    if consumed != local_length:
        raise ValueError(f"incomplete logical coverage in {tensor}")
    return tiles, rank, tensor, manifest["clusterIdentity"]


def export(root, layer, output, stage="qsaQProj", cluster=False, batch_size=None):
    if output.suffix != ".mlpackage" or output.exists():
        raise ValueError("choose a new .mlpackage output")
    stream_partition = stage.endswith("SP")
    three_way = stage.endswith("3") and not stream_partition
    pad256 = stage.endswith("Pad256")
    if pad256:
        base_stage = stage[:-6]
    elif stream_partition:
        base_stage = stage[:-2]
    elif three_way:
        base_stage = stage[:-1]
    else:
        base_stage = stage
    if (stream_partition or three_way) and base_stage not in ("hcAttnDown", "hcMLPDown"):
        raise ValueError("HC variants exist only for the HC-down stages")
    if pad256 and base_stage not in ("moeSharedUp", "moeSharedDown"):
        raise ValueError("Pad256 exists only for the shared-expert stages")
    if base_stage in SHARED_STAGES:
        if cluster:
            tiles, rank, tensor, identity = load_shared_stage_cluster(root, layer, base_stage)
        else:
            tiles, rank, tensor, identity = load_shared_stage(root.resolve(), layer, base_stage)
    else:
        tiles, rank, tensor, identity = load_shard(root.resolve(), layer, base_stage)
    if isinstance(tiles, tuple):
        _, effective = tiles
        rows, columns = effective.shape
        groups = columns // 64
    else:
        rows, groups = tiles.shape[:2]
        columns = groups * 64
        q8 = tiles[:, :, :64].reshape((rows, columns)).copy()
        scale = bf16(tiles[:, :, 64:66])
        bias = bf16(tiles[:, :, 66:68])
        if not np.isfinite(scale).all() or not np.isfinite(bias).all():
            raise ValueError("nonfinite affine metadata")
        effective = (
            q8.reshape(rows, groups, 64).astype(np.float32) * scale[:, :, None]
            + bias[:, :, None]
        ).reshape(rows, columns)
    stage = base_stage
    model_columns = 2048 if stage in ("hcAttnUp", "hcMLPUp") else 512 if pad256 and columns < 512 else columns
    batch = 16 if stage in ("qsaOProj", "gdnOutProj") else 8
    if batch_size is not None:
        batch = batch_size
    weight = effective.astype(np.float16)
    residual = (
        (effective - weight.astype(np.float32)).astype(np.float16)
        if stage.startswith("hc") or stage == "moeRouterGate"
        else None
    )
    residual2 = None
    if three_way and residual is not None:
        residual2 = (effective - weight.astype(np.float32) - residual.astype(np.float32)).astype(np.float16)
    if model_columns != columns:

        def pad(value):
            padded = np.zeros((rows, model_columns), dtype=np.float16)
            padded[:, :columns] = value
            return padded

        weight = pad(weight)
        if residual is not None:
            residual = pad(residual)
    if (
        not np.isfinite(weight).all()
        or (residual is not None and not np.isfinite(residual).all())
        or (residual2 is not None and not np.isfinite(residual2).all())
    ):
        raise ValueError("projection weights exceed the ANE FP16 range")
    if residual2 is not None:
        combined_weight = np.concatenate((weight, residual, residual2), axis=1)
    elif residual is not None:
        combined_weight = np.concatenate((weight, residual), axis=1)
    else:
        combined_weight = weight
    terms = 3 if residual2 is not None else (2 if residual is not None else 1)
    input_columns = terms * model_columns

    if stream_partition:
        streams = 4
        stream_cols = model_columns // streams
        per_stream = [
            np.concatenate(
                (
                    weight[:, s * stream_cols : (s + 1) * stream_cols],
                    residual[:, s * stream_cols : (s + 1) * stream_cols],
                ),
                axis=1,
            )
            for s in range(streams)
        ]
        specs = [mb.TensorSpec(shape=(batch, 2 * stream_cols), dtype=types.fp16) for _ in range(streams)]

        @mb.program(input_specs=specs, opset_version=ct.target.macOS13)
        def projection(h0, h1, h2, h3):
            l0 = mb.linear(x=h0, weight=per_stream[0], name="sp0")
            l1 = mb.linear(x=h1, weight=per_stream[1], name="sp1")
            l2 = mb.linear(x=h2, weight=per_stream[2], name="sp2")
            l3 = mb.linear(x=h3, weight=per_stream[3], name="sp3")
            a0 = mb.add(x=l0, y=l1, name="spa0")
            a1 = mb.add(x=l2, y=l3, name="spa1")
            return mb.add(x=a0, y=a1, name="query_gate")
    else:

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(batch, input_columns), dtype=types.fp16)], opset_version=ct.target.macOS13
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
    model.short_description = f"TTDD Qwen 3.8 {'cluster-wide' if cluster else 'rank-local'} {stage} projection"
    model.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument(
        "--stage",
        choices=sorted(
            list(PROJECTION_SPECS)
            + list(SHARED_STAGES)
            + ["hcAttnDownSP", "hcMLPDownSP", "hcAttnDown3", "hcMLPDown3", "moeSharedUpPad256", "moeSharedDownPad256"]
        ),
        default="qsaQProj",
    )
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    export(args.rank_package, args.layer, args.output, args.stage, cluster=args.cluster, batch_size=args.batch_size)
