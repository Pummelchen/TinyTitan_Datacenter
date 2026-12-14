#!/usr/bin/env python3
"""Range-fetch the promoted dense tensors into the layout `prepare_qwen38.py
--local-tensors DIR` expects.

The promotion (`--promote router,hc,gdn,ple,qsa`) touches eight stems, about
250 MB of the 176 GB checkpoint. This tool fetches only those tensors from the
Hub with HTTP range requests and writes:

    DIR/index.json   {"tensors": [{"tensor", "dtype", "shape", "file", "bytes"}]}
    DIR/<name>.bin   the tensor's raw little-endian bytes

Nothing else is downloaded, and no tensor is renamed: the converter applies its
own rename/split rules, so a subset build and a full build agree tensor for
tensor (see `convert_local_tensors`).

Usage:
    tools/fetch_promoted_subset.py --output DIR [--dry-run]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import struct


if __package__:
    from .hub_transport import download, metadata
else:
    from hub_transport import download, metadata

REPO = "Qwen/Qwen3.8-Flash-Next"
REVISION = "main"
ENDPOINT = "https://huggingface.co"

# Runtime stems the promotion names, as they appear in the checkpoint. The
# indexer is fused in the source (`index_qk_proj`) and split by the converter.
PROMOTED_SUFFIXES = (
    ".mlp.gate.weight",
    ".mlp.shared_expert_gate.weight",
    ".block_inject_weight.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.in_proj_b.weight",
    ".ple.key_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight",
)

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}
MERGE_GAP = 1 << 20
SANITIZE = re.compile(r"[^A-Za-z0-9._-]+")


def fetch(url: str, start: int, end: int) -> bytes:
    return download(url, timeout=180, span=(start, end))


def shard_header(url: str) -> tuple[int, dict]:
    prefix = fetch(url, 0, 7)
    (length,) = struct.unpack("<Q", prefix)
    header = json.loads(fetch(url, 8, 8 + length - 1))
    header.pop("__metadata__", None)
    return length, header


def selected(weight_map: dict[str, str]) -> dict[str, str]:
    return {
        name: shard
        for name, shard in weight_map.items()
        if name.endswith(PROMOTED_SUFFIXES) and not name.startswith("mtp.")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="concurrent shard fetches (each Hub connection is throttled)",
    )
    args = parser.parse_args()

    endpoint = args.endpoint.rstrip("/")
    index_url = f"{endpoint}/{args.repo}/raw/{args.revision}/model.safetensors.index.json"
    weight_map = metadata(index_url, timeout=120)["weight_map"]

    wanted = selected(weight_map)
    if not wanted:
        raise SystemExit("no promoted tensors matched; check PROMOTED_SUFFIXES")
    print(f"{len(wanted)} promoted tensors across {len(set(wanted.values()))} shard(s)")

    total = 0

    def plan(shard: str) -> tuple[str, list[list[tuple[str, int, int]]], int, list[dict]]:
        entries: list[dict] = []
        url = f"{endpoint}/{args.repo}/resolve/{args.revision}/{shard}"
        header_len, header = shard_header(url)
        names = sorted(
            (name for name, owner in wanted.items() if owner == shard),
            key=lambda name: header[name]["data_offsets"][0],
        )
        groups: list[list[tuple[str, int, int]]] = []
        bytes_here = 0
        for name in names:
            meta = header[name]
            if meta["dtype"] not in DTYPE_BYTES:
                raise SystemExit(f"{name}: unsupported dtype {meta['dtype']}")
            start, end = meta["data_offsets"]
            size = end - start
            expected = DTYPE_BYTES[meta["dtype"]]
            elements = 1
            for dim in meta["shape"]:
                elements *= dim
            if size != elements * expected:
                raise SystemExit(f"{name}: {size} B does not match {meta['shape']}")
            bytes_here += size
            entries.append(
                {
                    "tensor": name,
                    "dtype": meta["dtype"],
                    "shape": list(meta["shape"]),
                    "file": SANITIZE.sub("_", name) + ".bin",
                    "bytes": size,
                }
            )
            if groups and start - groups[-1][-1][2] <= MERGE_GAP:
                groups[-1].append((name, start, end))
            else:
                groups.append([(name, start, end)])
        print(f"  {shard}: {len(names)} tensors, {len(groups)} range(s)", flush=True)
        return shard, groups, 8 + header_len, entries

    shards = sorted(set(wanted.values()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        plans = list(pool.map(plan, shards))
    entries = [item for _, _, _, items in plans for item in items]
    files = {item["tensor"]: item["file"] for item in entries}
    if len(set(files.values())) != len(entries):
        raise ValueError("duplicate promoted tensor filename")
    if args.dry_run:
        total = sum(entry["bytes"] for entry in entries)
    else:
        args.output.mkdir(parents=True, exist_ok=True)

        def transfer(planned) -> int:
            shard, groups, data_start, _ = planned
            url = f"{endpoint}/{args.repo}/resolve/{args.revision}/{shard}"
            written = 0

            def get(group):
                first, last = group[0][1], group[-1][2]
                return group, fetch(url, data_start + first, data_start + last - 1)

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for group, block in pool.map(get, groups):
                    for name, start, end in group:
                        piece = block[start - group[0][1] : end - group[0][1]]
                        if len(piece) != end - start:
                            raise ValueError("incomplete promoted tensor")
                        (args.output / files[name]).write_bytes(piece)
                        written += len(piece)
            return written

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            total = sum(pool.map(transfer, plans))

    print(f"total {total / 2**20:.1f} MiB")
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    (args.output / "index.json").write_text(
        json.dumps({"tensors": entries}, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
