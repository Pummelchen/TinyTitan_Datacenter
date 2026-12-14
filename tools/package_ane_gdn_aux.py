#!/usr/bin/env python3
"""Package the rank-local GDN auxiliary ANE models (layer-0 in_proj a/b).

Mirrors `package_ane_prefill.py`: exports each stage from the node package,
compiles it with `xcrun coremlcompiler`, verifies the stamped rank/digest/tensor,
and writes `rankN/` plus `rankN.json` under `ane-prefill-gdn-aux-<digest>`.

Usage:
    package_ane_gdn_aux.py <output_root> --rank N --source-root <node package>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess

import export_ane_gdn_aux

LAYER = 0
STAGES = ("gdnInProjA", "gdnInProjB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=pathlib.Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--source-root", type=pathlib.Path, required=True)
    args = parser.parse_args()

    if args.rank not in range(4):
        raise ValueError("rank must be in 0...3")
    prefix = "ane-prefill-gdn-aux-"
    if not args.output_root.name.startswith(prefix):
        raise ValueError(f"output root must start with {prefix}")
    digest = args.output_root.name.removeprefix(prefix)
    if len(digest) != 64:
        raise ValueError("output root must contain the 64-character package digest")
    if (args.output_root / f"rank{args.rank}").exists():
        raise ValueError("rank artifact set already exists")

    work = args.output_root.parent / f"{args.output_root.name}-work"
    if work.exists():
        raise ValueError("work root already exists")
    work.mkdir(parents=True)
    entries = []
    destinations = []
    for stage in STAGES:
        package = work / f"{LAYER}-{stage}.mlpackage"
        export_ane_gdn_aux.export(args.source_root, LAYER, package, stage)
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(package), str(work)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        compiled = package.with_suffix(".mlmodelc")
        metadata = json.loads((compiled / "metadata.json").read_text())[0]
        user = metadata["userDefinedMetadata"]
        if user["ttdd.rank"] != str(args.rank) or user["ttdd.packageDigest"] != digest:
            raise ValueError(f"rank/digest mismatch in {compiled}")
        tensor = user["ttdd.tensor"]
        expected_suffix = export_ane_gdn_aux.PROJECTION_SPECS[stage]
        if tensor != f"model.language_model.layers.{LAYER}.{expected_suffix}":
            raise ValueError(f"tensor mismatch in {compiled}")
        entries.append(
            {
                "tensor": tensor,
                "layer": LAYER,
                "stage": expected_suffix,
                "inputCols": 2 * export_ane_gdn_aux.COLUMNS,
                "outputRows": export_ane_gdn_aux.ROWS,
                "batchSize": export_ane_gdn_aux.BATCH,
                "rank": args.rank,
                "packageDigest": digest,
            }
        )
        destinations.append((compiled, f"{LAYER}-{expected_suffix}.mlmodelc"))

    rank_dir = args.output_root / f"rank{args.rank}"
    rank_dir.mkdir(parents=True)
    for source, name in destinations:
        shutil.copytree(source, rank_dir / name)
    (args.output_root / f"rank{args.rank}.json").write_text(
        json.dumps(sorted(entries, key=lambda e: e["stage"]), indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"rank": args.rank, "packageDigest": digest, "artifacts": len(entries)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
