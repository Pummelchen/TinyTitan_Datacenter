#!/usr/bin/env python3
"""Extract the Qwen 3.8 Flash Next vision tower into a sidecar.

The text converter deliberately drops `model.visual.*`; the TTDD vision engine
needs those 333 tensors, and the converted install does not carry them. This
tool fetches only the byte ranges that hold the tower from the pinned Hugging
Face checkpoint, validates every name and shape against the checkpoint's own
`vision_config`, and writes a BF16 safetensors sidecar plus a manifest.

It is a conversion/packing tool: it runs on the MacBook, never on the nodes.

    tools/extract_qwen38_vision.py \
        --output models/qwen38-flash-next-hybrid/vision

The output is `vision_weights.safetensors` (BF16, `model.visual.` names) and
`vision_manifest.json` (source pin, sha256, per-tensor shape and shard). The
file is written to a temporary name and renamed only after the full read-back
checksum matches.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import struct
import sys


import numpy as np
from safetensors.numpy import save_file

import ml_dtypes

if __package__:
    from .hub_transport import download, metadata
else:
    from hub_transport import download, metadata

REPO = "Qwen/Qwen3.8-Flash-Next"
# Pinned 2026-12-08 repository revision. The text install's own receipt records
# a content hash, not a Hub revision, so the sidecar records this pin itself.
REVISION = "812d96e10a0dd82b69d749e68693698cf6c36daa"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
# Consecutive tensor byte ranges closer than this are fetched as one request.
MERGE_GAP = 1 << 20

# The tower TTDD implements (`Sources/Runtime/Vision/Qwen38VisionEncoder.swift`).
# Every value below is asserted against the checkpoint's own vision_config, so a
# checkpoint whose tower geometry moved fails here instead of at load time.
EXPECTED_CONFIG = {
    "depth": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "num_position_embeddings": 2304,
    "out_hidden_size": 2560,
    "in_channels": 3,
}

PREFIX = "model.visual."


def fetch(url: str, start: int, end: int) -> bytes:
    return download(url, timeout=1800, span=(start, end))


def shard_header(url: str) -> tuple[int, dict]:
    prefix = fetch(url, 0, 7)
    length = struct.unpack("<Q", prefix)[0]
    header = json.loads(fetch(url, 8, 8 + length - 1))
    return length, header


def expected_shapes(config: dict) -> dict[str, list[int]]:
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    depth = config["depth"]
    heads = config["num_heads"]
    patch = config["patch_size"]
    temporal = config["temporal_patch_size"]
    channels = config["in_channels"]
    merge = config["spatial_merge_size"]
    positions = config["num_position_embeddings"]
    in_channels = channels * temporal * patch * patch
    merged = hidden * merge * merge
    shapes: dict[str, list[int]] = {
        "patch_embed.proj.weight": [hidden, channels, temporal, patch, patch],
        "patch_embed.proj.bias": [hidden],
        "pos_embed.weight": [positions, hidden],
        "merger.norm.weight": [hidden],
        "merger.norm.bias": [hidden],
        "merger.linear_fc1.weight": [merged, merged],
        "merger.linear_fc1.bias": [merged],
        "merger.linear_fc2.weight": [config["out_hidden_size"], merged],
        "merger.linear_fc2.bias": [config["out_hidden_size"]],
    }
    if config["num_heads"] * (hidden // heads) != hidden:
        raise SystemExit("vision_config num_heads does not divide hidden_size")
    for layer in range(depth):
        n = f"blocks.{layer}."
        shapes[n + "norm1.weight"] = [hidden]
        shapes[n + "norm1.bias"] = [hidden]
        shapes[n + "norm2.weight"] = [hidden]
        shapes[n + "norm2.bias"] = [hidden]
        shapes[n + "attn.qkv.weight"] = [hidden * 3, hidden]
        shapes[n + "attn.qkv.bias"] = [hidden * 3]
        shapes[n + "attn.proj.weight"] = [hidden, hidden]
        shapes[n + "attn.proj.bias"] = [hidden]
        shapes[n + "mlp.linear_fc1.weight"] = [intermediate, hidden]
        shapes[n + "mlp.linear_fc1.bias"] = [intermediate]
        shapes[n + "mlp.linear_fc2.weight"] = [hidden, intermediate]
        shapes[n + "mlp.linear_fc2.bias"] = [hidden]
    # `in_channels` only appears in the patch-embed shape checked above.
    del in_channels
    return {PREFIX + name: shape for name, shape in shapes.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument(
        "--expected-sha256",
        help="expected SHA-256 of vision_weights.safetensors; a mismatch leaves the existing sidecar untouched",
    )
    args = parser.parse_args()

    repo = args.repo
    revision = args.revision
    endpoint = args.endpoint.rstrip("/")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", revision) or ".." in revision:
        raise SystemExit(f"invalid revision {revision!r}")
    expected_sha256 = args.expected_sha256
    if expected_sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
            raise SystemExit("--expected-sha256 must be 64 hexadecimal characters")
        expected_sha256 = expected_sha256.lower()

    config_url = f"{endpoint}/{repo}/raw/{revision}/config.json"
    checkpoint_config = metadata(config_url, timeout=60).get("vision_config")
    if not isinstance(checkpoint_config, dict):
        raise SystemExit("the checkpoint config has no vision_config")
    for key, value in EXPECTED_CONFIG.items():
        if checkpoint_config.get(key) != value:
            raise SystemExit(f"vision_config.{key} is {checkpoint_config.get(key)!r}, TTDD implements {value!r}")
    print("vision_config: " + ", ".join(f"{key}={checkpoint_config[key]}" for key in EXPECTED_CONFIG))

    index_url = f"{endpoint}/{repo}/raw/{revision}/model.safetensors.index.json"
    weight_map = metadata(index_url, timeout=60)["weight_map"]
    visual = {name: shard for name, shard in weight_map.items() if name.startswith(PREFIX)}
    expected = expected_shapes(checkpoint_config)
    if set(visual) != set(expected):
        missing = sorted(set(expected) - set(visual))
        extra = sorted(set(visual) - set(expected))
        raise SystemExit(f"visual tensor set mismatch: missing={missing[:5]} extra={extra[:5]}")
    print(f"{len(visual)} visual tensors across {len(set(visual.values()))} shard(s)")

    tensors: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}
    for shard in sorted(set(visual.values())):
        url = f"{endpoint}/{repo}/resolve/{revision}/{shard}"
        header_len, header = shard_header(url)
        data_start = 8 + header_len
        names = sorted(
            (name for name, owner in visual.items() if owner == shard),
            key=lambda name: header[name]["data_offsets"][0],
        )
        groups: list[list[tuple[str, int, int]]] = []
        for name in names:
            meta = header[name]
            if meta["dtype"] != "BF16":
                raise SystemExit(f"{name}: expected BF16, got {meta['dtype']}")
            start, end = meta["data_offsets"]
            if groups and start - groups[-1][-1][2] <= MERGE_GAP:
                groups[-1].append((name, start, end))
            else:
                groups.append([(name, start, end)])
        print(f"{shard}: {len(names)} tensors in {len(groups)} range(s)")

        def get(
            group: list[tuple[str, int, int]],
            url: str = url,
            data_start: int = data_start,
        ) -> tuple[list[tuple[str, int, int]], bytes]:
            first = group[0][1]
            last = group[-1][2]
            return group, fetch(url, data_start + first, data_start + last - 1)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for group, block in pool.map(get, groups):
                base = group[0][1]
                for name, start, end in group:
                    meta = header[name]
                    raw = block[start - base : end - base]
                    array = np.frombuffer(raw, dtype=ml_dtypes.bfloat16).reshape(meta["shape"])
                    if list(array.shape) != expected[name]:
                        raise SystemExit(f"{name}: shape {list(array.shape)}, expected {expected[name]}")
                    tensors[name] = array
                    sources[name] = shard
        print(f"  fetched {len(tensors)} tensors so far")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    target = output / "vision_weights.safetensors"
    temporary = output / "vision_weights.safetensors.partial"
    save_file(tensors, str(temporary), metadata={"format": "pt", "source": revision})

    digest = hashlib.sha256()
    with open(temporary, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    size = temporary.stat().st_size
    actual_sha256 = digest.hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise SystemExit(
            f"vision sidecar SHA-256 {actual_sha256} does not match the expected {expected_sha256}; "
            "the existing sidecar was left untouched"
        )
    temporary.replace(target)
    manifest = {
        "version": 1,
        "source": {"repo": repo, "revision": revision},
        "dtype": "BF16",
        "file": target.name,
        "sha256": actual_sha256,
        "bytes": size,
        "tensors": {
            name: {"shape": list(array.shape), "shard": sources[name]} for name, array in sorted(tensors.items())
        },
    }
    manifest_path = output / "vision_manifest.json"
    manifest_temporary = output / "vision_manifest.json.partial"
    manifest_temporary.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    manifest_temporary.replace(manifest_path)
    total = sum(array.nbytes for array in tensors.values())
    print(f"wrote {target} ({len(tensors)} tensors, {total / 1e9:.3f} GB, {size} bytes, sha256 {actual_sha256})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
