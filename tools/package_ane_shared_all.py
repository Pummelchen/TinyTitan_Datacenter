#!/usr/bin/env python3
"""Export all-layer shared-expert gate/up ANE artifacts for one rank.

The runtime's full-M5 shared path needs moeSharedGate, moeSharedGateProj and
moeSharedUp. These are small compared with the HC-up models, so this package is
useful for exercising additional ANE placement without the full HC residency.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_ane_qsa

COMPILED_STAGES = {
    "moeSharedGate": "mlp.shared_expert_gate.weight",
    "moeSharedGateProj": "mlp.shared_expert.gate_proj.weight",
    "moeSharedUp": "mlp.shared_expert.up_proj.weight",
}


def schema_dimensions(schema):
    shape = schema["shape"]
    if isinstance(shape, list):
        return shape
    text = str(shape).strip("[]")
    return [int(part.strip()) for part in text.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--layers", default="0-47")
    args = parser.parse_args()

    if args.rank not in range(4):
        raise ValueError("rank must be 0...3")
    if not args.output_root.name.startswith("ane-prefill-"):
        raise ValueError("output root must start with ane-prefill-")
    if args.layers.count("-") != 1:
        raise ValueError("layers must be e.g. 0-47")
    first, last = (int(x) for x in args.layers.split("-"))
    layers = list(range(first, last + 1))
    if not layers or min(layers) < 0 or max(layers) > 47:
        raise ValueError("layers must be within 0...47")

    source = args.source_root.resolve()
    manifest = json.loads((source / "manifest.json").read_bytes())
    identity = manifest["clusterIdentity"]
    digests = [
        item["digest"]
        for item in identity["nodePackageDigests"]
        if item["node"] == f"node{args.rank + 1}"
    ]
    if len(digests) != 1 or len(digests[0]) != 64:
        raise ValueError("missing rank package digest")
    digest = digests[0]
    rank_dir = args.output_root / f"rank{args.rank}"
    if rank_dir.exists():
        raise ValueError("rank artifact set already exists")
    work = args.output_root.parent / f"{args.output_root.name}-work-r{args.rank}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    rank_dir.mkdir()
    entries = []
    try:
        for layer in layers:
            for alias, suffix in COMPILED_STAGES.items():
                package = work / f"{layer}-{alias}.mlpackage"
                export_ane_qsa.export(source, layer, package, alias)
                subprocess.run(
                    ["xcrun", "coremlcompiler", "compile", str(package), str(work)],
                    check=True, stdout=subprocess.DEVNULL,
                )
                compiled = package.with_suffix(".mlmodelc")
                metadata = json.loads((compiled / "metadata.json").read_text())[0]
                user = metadata["userDefinedMetadata"]
                expected = f"model.language_model.layers.{layer}.{suffix}"
                if (
                    user.get("ttdd.rank") != str(args.rank)
                    or user.get("ttdd.packageDigest") != digest
                    or user.get("ttdd.tensor") != expected
                ):
                    raise ValueError(f"metadata mismatch in {compiled}")
                input_schema = metadata["inputSchema"][0]
                output_schema = metadata["outputSchema"][0]
                input_shape = schema_dimensions(input_schema)
                output_shape = schema_dimensions(output_schema)
                if (
                    len(input_shape) != 2
                    or len(output_shape) != 2
                    or input_shape[0] != output_shape[0]
                    or input_schema["dataType"] != "Float16"
                    or output_schema["dataType"] != "Float16"
                ):
                    raise ValueError(f"unexpected schema in {compiled}: {input_shape} / {output_shape}")
                destination = rank_dir / f"{layer}-{suffix}.mlmodelc"
                shutil.copytree(compiled, destination)
                entries.append(
                    {
                        "tensor": expected,
                        "layer": layer,
                        "stage": suffix,
                        "inputCols": input_shape[1],
                        "outputRows": output_shape[1],
                        "batchSize": input_shape[0],
                    }
                )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    entries.sort(key=lambda entry: (entry["layer"], entry["stage"]))
    (args.output_root / f"rank{args.rank}.json").write_text(
        json.dumps(entries, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"rank": args.rank, "artifacts": len(entries), "digest": digest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
