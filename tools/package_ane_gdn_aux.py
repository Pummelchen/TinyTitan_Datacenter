#!/usr/bin/env python3
"""Package rank-local GDN auxiliary models and their strict sidecar index."""
import argparse
import json
from pathlib import Path
import re
import shutil

STAGES = {
    "gdnInProjA": "linear_attn.in_proj_a.weight",
    "gdnInProjB": "linear_attn.in_proj_b.weight",
}
LAYER = 0
BATCH_SIZE = 8
INPUT_COLS = 5120
OUTPUT_ROWS = 12
SHAPE_PATTERN = re.compile(r"^\[(\d+),\s*(\d+)\]$")
DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def schema_dimensions(schema):
    shape = schema.get("shape")
    if isinstance(shape, list):
        return shape
    if isinstance(shape, str):
        match = SHAPE_PATTERN.fullmatch(shape)
        if match:
            return [int(match.group(1)), int(match.group(2))]
    raise ValueError(f"unsupported model shape {shape!r}")


def validate_schema(schema, expected_name, expected_dimensions, source):
    if not isinstance(schema, dict):
        raise ValueError(f"invalid schema in {source}")
    expected = {
        "name": expected_name,
        "type": "MultiArray",
        "dataType": "Float16",
        "hasShapeFlexibility": "0",
        "isOptional": "0",
    }
    if any(schema.get(key) != value for key, value in expected.items()):
        raise ValueError(f"invalid model schema in {source}")
    if schema_dimensions(schema) != expected_dimensions:
        raise ValueError(f"invalid model dimensions in {source}")


def load_entry(source, stage, rank):
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"compiled model is not a regular directory: {source}")
    metadata_path = source / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise ValueError(f"missing regular metadata.json in {source}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, list) or len(metadata) != 1 or not isinstance(metadata[0], dict):
        raise ValueError(f"expected exactly one metadata record in {source}")
    metadata = metadata[0]
    user = metadata.get("userDefinedMetadata")
    if not isinstance(user, dict):
        raise ValueError(f"missing user-defined metadata in {source}")

    tensor = f"model.language_model.layers.{LAYER}.{stage}"
    if user.get("ttdd.tensor") != tensor:
        raise ValueError(f"tensor mismatch in {source}")
    if user.get("ttdd.rank") != str(rank):
        raise ValueError(f"rank mismatch in {source}")
    digest = user.get("ttdd.packageDigest")
    if not isinstance(digest, str) or not DIGEST_PATTERN.fullmatch(digest):
        raise ValueError(f"invalid package digest in {source}")

    inputs = metadata.get("inputSchema")
    outputs = metadata.get("outputSchema")
    if not isinstance(inputs, list) or len(inputs) != 1:
        raise ValueError(f"expected exactly one input in {source}")
    if not isinstance(outputs, list) or len(outputs) != 1:
        raise ValueError(f"expected exactly one output in {source}")
    validate_schema(inputs[0], "hidden", [BATCH_SIZE, INPUT_COLS], source)
    validate_schema(outputs[0], "query_gate", [BATCH_SIZE, OUTPUT_ROWS], source)

    return {
        "tensor": tensor,
        "layer": LAYER,
        "stage": stage,
        "rank": rank,
        "packageDigest": digest,
        "inputCols": INPUT_COLS,
        "outputRows": OUTPUT_ROWS,
        "batchSize": BATCH_SIZE,
    }, digest


def package(artifact_root, output_root, rank):
    if rank not in range(4):
        raise ValueError("rank must be in 0...3")
    if artifact_root.is_symlink() or not artifact_root.is_dir():
        raise ValueError(f"artifact root is not a regular directory: {artifact_root}")

    expected_models = {f"{name}.mlmodelc" for name in STAGES}
    actual_models = {path.name for path in artifact_root.iterdir() if path.suffix == ".mlmodelc"}
    if actual_models != expected_models:
        raise ValueError(
            f"expected exactly {sorted(expected_models)} in {artifact_root}, "
            f"found {sorted(actual_models)}"
        )

    rank_dir = output_root / f"rank{rank}"
    index_path = output_root / f"rank{rank}.json"
    if (rank_dir.exists() or rank_dir.is_symlink()
            or index_path.exists() or index_path.is_symlink()):
        raise ValueError(f"rank artifact set already exists for rank {rank}")

    entries = []
    destinations = []
    digests = set()
    for model_name, stage in STAGES.items():
        source = artifact_root / f"{model_name}.mlmodelc"
        entry, digest = load_entry(source, stage, rank)
        entries.append(entry)
        digests.add(digest)
        destinations.append((source, f"{LAYER}-{stage}.mlmodelc"))
    if len(digests) != 1:
        raise ValueError(f"package digest mismatch within rank {rank}")

    entries.sort(key=lambda entry: entry["stage"])
    output_root.mkdir(parents=True, exist_ok=True)
    rank_dir.mkdir()
    for source, name in destinations:
        shutil.copytree(source, rank_dir / name)
    with index_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    return {
        "rank": rank,
        "packageDigest": next(iter(digests)),
        "artifacts": len(entries),
        "artifactRoot": str(rank_dir),
        "index": str(index_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    args = parser.parse_args()
    try:
        result = package(args.artifact_root, args.output_root, args.rank)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
