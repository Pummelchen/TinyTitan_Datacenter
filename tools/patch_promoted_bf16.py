#!/usr/bin/env python3
"""Rewrite a node package so promoted placements are stored as bf16 records.

The converter promoted eight tensor stems to bf16 (`--promote router,hc,gdn,
ple,qsa`). This tool takes the converted snapshot and an existing node package
and produces a new package in which those placements are raw bf16 records and
everything else is byte-identical:

* `payloads/dense.bin` is rewritten record by record in payload-offset order;
  promoted records become the bf16 slice padded to the 16 KiB record boundary,
  every other record is copied verbatim.
* `manifest.json` gets the new `payloadRange` for every dense placement and a
  `precision: "BF16"` marker on the promoted ones, which is what the runtime
  reads to pick the bf16 kernel instead of the inline-Q8 one.
* `receipt.json` keeps its `sourceDigest` and every other file digest; only the
  `payloads/dense.bin` digest is recomputed.

`--dry-run` reports the plan and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import tempfile

import ml_dtypes
import numpy as np
from safetensors import safe_open

PROMOTED_STEMS = (
    ".mlp.gate",
    ".mlp.shared_expert_gate",
    ".block_inject_weight",
    ".linear_attn.in_proj_a",
    ".linear_attn.in_proj_b",
    ".ple.key_proj",
    ".self_attn.indexer.index_q_proj",
    ".self_attn.indexer.index_k_proj",
)
ALIGN = 16_384
PAYLOAD = "payloads/dense.bin"


def padded(length: int) -> int:
    return (length + ALIGN - 1) // ALIGN * ALIGN


def stem_of(tensor: str) -> str:
    return tensor[: -len(".weight")] if tensor.endswith(".weight") else tensor


def is_promoted(tensor: str) -> bool:
    return stem_of(tensor).endswith(PROMOTED_STEMS)


def load_snapshot(directory: pathlib.Path) -> dict[str, np.ndarray]:
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    tensors: dict[str, np.ndarray] = {}
    for shard in shards:
        with safe_open(directory / shard, framework="np") as handle:
            for name in handle.keys():
                tensors[name] = handle.get_tensor(name)
    return tensors


def slice_for(entry: dict, value: np.ndarray) -> np.ndarray:
    dims = list(entry["shape"]["dimensions"])
    axis = entry.get("logicalDimension", 0)
    logical = entry.get("logicalRange")
    if logical and 0 <= axis < len(dims):
        start = logical["offset"]
        stop = start + logical["length"]
        return np.ascontiguousarray(np.take(value, np.arange(start, stop), axis=axis))
    return np.ascontiguousarray(value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=pathlib.Path, required=True)
    ap.add_argument("--snapshot", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    package = args.package.resolve()
    output = args.output.resolve()
    if package == output:
        raise SystemExit("--output must not resolve to --package; the source package must stay intact")
    args.output = output
    manifest = json.loads((package / "manifest.json").read_text())
    receipt = json.loads((package / "receipt.json").read_text())
    snapshot = load_snapshot(args.snapshot)

    dense = [p for p in manifest["placements"] if p["payloadPath"] == PAYLOAD]
    dense.sort(key=lambda p: p["payloadRange"]["offset"])
    others = [p for p in manifest["placements"] if p["payloadPath"] != PAYLOAD]

    plan = []
    cursor = 0
    promoted = 0
    with (package / PAYLOAD).open("rb") as source:
        for entry in dense:
            old_offset = entry["payloadRange"]["offset"]
            old_length = entry["payloadRange"]["length"]
            if is_promoted(entry["tensor"]):
                name = entry["tensor"]
                if name not in snapshot:
                    raise SystemExit(f"snapshot is missing promoted tensor {name}")
                data = slice_for(entry, snapshot[name]).astype(ml_dtypes.bfloat16).tobytes()
                length = padded(len(data))
                plan.append((entry, data, length, "BF16"))
                promoted += 1
            else:
                source.seek(old_offset)
                data = source.read(old_length)
                if len(data) != old_length:
                    raise SystemExit(f"short read for {entry['tensor']}")
                plan.append((entry, data, old_length, None))
            cursor += plan[-1][2]

    old_size = (package / PAYLOAD).stat().st_size
    print(f"dense placements : {len(dense)} ({promoted} promoted to bf16)")
    print(f"dense.bin        : {old_size / 2**20:.1f} MiB -> {cursor / 2**20:.1f} MiB")
    print(f"delta            : {(cursor - old_size) / 2**20:+.1f} MiB")
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    if output.is_symlink() or output.exists():
        if output.is_symlink() or not output.is_dir() or any(output.iterdir()):
            raise SystemExit("--output already exists and is not empty; choose a new package directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = pathlib.Path(tempfile.mkdtemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent))
    published = False
    try:
        (staging / "payloads").mkdir(parents=True)
        digest = hashlib.sha256()
        offset = 0
        with (staging / PAYLOAD).open("wb") as sink:
            for entry, data, length, precision in plan:
                sink.write(data)
                if length > len(data):
                    sink.write(b"\0" * (length - len(data)))
                digest.update(data)
                if length > len(data):
                    digest.update(b"\0" * (length - len(data)))
                entry["payloadRange"] = {"offset": offset, "length": length}
                if precision:
                    entry["precision"] = precision
                offset += length

        for name in (
            "payloads/embed_tokens.bin",
            "payloads/ple_ngram.bin",
            "payloads/routed_experts.bin",
            "capabilities.json",
            "audit.jsonl",
        ):
            src = package / name
            if not src.exists():
                continue
            dst = staging / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                # Hardlink the untouched payloads: the n-gram table alone is 24 GiB
                # and a node does not have room for a second copy of the package.
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

        manifest["placements"] = dense + others
        (staging / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))

        for item in receipt["fileDigests"]:
            if item["path"] == PAYLOAD:
                item["digest"] = digest.hexdigest()
        (staging / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))

        if output.is_symlink() or output.exists():
            if output.is_symlink() or not output.is_dir() or any(output.iterdir()):
                raise SystemExit("--output already exists and is not empty; choose a new package directory")
            output.rmdir()
        os.replace(staging, output)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)

    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
