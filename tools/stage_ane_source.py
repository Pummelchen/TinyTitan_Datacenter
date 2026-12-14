#!/usr/bin/env python3
"""Extract only placements required by the 15 qualified ANE projections."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

TENSORS = {
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.in_proj_z.weight",
    "model.language_model.layers.0.linear_attn.out_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.k_proj.weight",
    "model.language_model.layers.3.self_attn.v_proj.weight",
    "model.language_model.layers.3.self_attn.o_proj.weight",
    "model.language_model.layers.3.self_attn.indexer.index_q_proj.weight",
    "model.language_model.layers.3.self_attn.indexer.index_k_proj.weight",
    "model.language_model.layers.3.attn_hyper_connection.input_mix_weight_up.weight",
    "model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_up.weight",
    "model.language_model.layers.0.mlp.gate.weight",
    "model.language_model.layers.3.mlp.gate.weight",
    "model.language_model.layers.0.mlp.shared_expert_gate.weight",
    "shared.layer.0",
}


def _source_file(root: Path, value: object) -> Path:
    """Resolve a placement path inside `root`, refusing escapes and symlinks."""
    if not isinstance(value, str):
        raise ValueError("placement path must be a string")
    relative = Path(value)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("placement path escapes the source package")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("symlink in placement path")
    if not path.is_relative_to(root):
        raise ValueError("placement path escapes the source package")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    if args.output_root.exists() or args.output_root.is_symlink():
        raise ValueError("output root already exists")
    source_root = args.source_root.resolve()
    manifest_path = _source_file(source_root, "manifest.json")
    if not manifest_path.is_file():
        raise ValueError("source package has no manifest.json")
    manifest = json.loads(manifest_path.read_text())
    selected = []
    for placement in manifest["placements"]:
        if placement["tensor"] in TENSORS:
            selected.append(placement)
    if len({placement["tensor"] for placement in selected}) != 15:
        raise ValueError("incomplete ANE projection tensor coverage")
    output_root = args.output_root
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.", suffix=".tmp", dir=output_root.parent))
    published = False
    try:
        for index, placement in enumerate(selected):
            span = placement.get("payloadRange")
            if not isinstance(span, dict):
                raise ValueError(f"invalid payload range for {placement['tensor']}")
            offset = span.get("offset")
            length = span.get("length")
            if (
                not isinstance(offset, int)
                or not isinstance(length, int)
                or offset < 0
                or length < 0
            ):
                raise ValueError(f"invalid payload range for {placement['tensor']}")
            source = _source_file(source_root, placement.get("payloadPath"))
            if not source.is_file():
                raise ValueError(f"missing payload for {placement['tensor']}")
            with source.open("rb") as handle:
                handle.seek(offset)
                payload = handle.read(length)
            if len(payload) != length:
                raise ValueError(f"truncated payload for {placement['tensor']}")
            relative = Path(f"placements/{index}.bin")
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            placement["payloadPath"] = str(relative)
            placement["payloadRange"] = {"offset": 0, "length": length}
        manifest["placements"] = selected
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if output_root.exists() or output_root.is_symlink():
            raise ValueError("output root already exists")
        os.replace(staging, output_root)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)
    print(json.dumps({"source": args.source_root.name, "placements": len(selected)}))


if __name__ == "__main__":
    main()
