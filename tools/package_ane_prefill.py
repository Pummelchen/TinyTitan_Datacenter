#!/usr/bin/env python3
"""Package qualified ANE prefill models and their rank-local artifact index."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import export_ane_qsa

SOURCES = {
    ".runtime/ane-qsa-kv/layer0-gdn-qkv.mlmodelc": (0, "linear_attn.in_proj_qkv.weight"),
    ".runtime/ane-qsa-kv/layer0-gdn-z.mlmodelc": (0, "linear_attn.in_proj_z.weight"),
    ".runtime/ane-qsa-kv/layer0-gdn-out.mlmodelc": (0, "linear_attn.out_proj.weight"),
    ".runtime/ane-qsa-kv/layer3-q.mlmodelc": (3, "self_attn.q_proj.weight"),
    ".runtime/ane-qsa-kv/layer3-k.mlmodelc": (3, "self_attn.k_proj.weight"),
    ".runtime/ane-qsa-kv/layer3-v.mlmodelc": (3, "self_attn.v_proj.weight"),
    ".runtime/ane-qsa-kv/layer3-o-b16.mlmodelc": (3, "self_attn.o_proj.weight"),
    ".runtime/ane-qsa-kv/layer3-index-q.mlmodelc": (3, "self_attn.indexer.index_q_proj.weight"),
    ".runtime/ane-qsa-kv/layer3-index-k.mlmodelc": (3, "self_attn.indexer.index_k_proj.weight"),
    ".runtime/ane-qsa-kv/hc-attn-up-combined.mlmodelc": (3, "attn_hyper_connection.input_mix_weight_up.weight"),
    ".runtime/ane-qsa-kv/hc-mlp-up-combined.mlmodelc": (3, "mlp_hyper_connection.input_mix_weight_up.weight"),
    ".runtime/ane-qsa-kv/moe-router-residual.mlmodelc": (0, "mlp.gate.weight"),
    ".runtime/ane-qsa-kv/layer3-moe-router-residual.mlmodelc": (3, "mlp.gate.weight"),
    ".runtime/ane-qsa-kv/moe-shared-gate.mlmodelc": (0, "mlp.shared_expert_gate.weight"),
    ".runtime/ane-prefill/shared-gate-proj-l0.mlmodelc": (0, "mlp.shared_expert.gate_proj.weight"),
    ".runtime/ane-prefill/shared-up-l0.mlmodelc": (0, "mlp.shared_expert.up_proj.weight"),
}
STAGE_VALUES = {
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.index_q_proj.weight",
    "self_attn.indexer.index_k_proj.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.out_proj.weight",
    "attn_hyper_connection.input_mix_weight_down.weight",
    "attn_hyper_connection.input_mix_weight_up.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight",
    "mlp.gate.weight",
    "mlp.shared_expert_gate.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
}
EXPORT_STAGES = {spec[0]: name for name, spec in export_ane_qsa.PROJECTION_SPECS.items()}
EXPORT_STAGES.update(
    {
        "mlp.shared_expert.up_proj.weight": "moeSharedUp",
        "mlp.shared_expert.gate_proj.weight": "moeSharedGateProj",
        "mlp.shared_expert.down_proj.weight": "moeSharedDown",
    }
)
LAYER_PATTERN = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
SHAPE_PATTERN = re.compile(r"^\[(\d+),\s*(\d+)\]$")


def schema_dimensions(schema):
    shape = schema["shape"]
    if isinstance(shape, list):
        return shape
    match = SHAPE_PATTERN.match(shape)
    if not match:
        raise ValueError(f"unsupported model shape {shape}")
    return int(match.group(1)), int(match.group(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--rank", type=int, default=3)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    if args.rank not in range(4):
        raise ValueError("rank must be in 0...3")
    if (args.output_root / f"rank{args.rank}").exists() or (args.output_root / f"rank{args.rank}.json").exists():
        raise ValueError("rank artifact set already exists")
    if not args.output_root.name.startswith("ane-prefill-"):
        raise ValueError("output root must start with ane-prefill-")
    digest = args.output_root.name.removeprefix("ane-prefill-")
    if len(digest) != 64:
        raise ValueError("output root must contain the 64-character package digest")
    entries = []
    destinations = []
    if args.source_root:
        work_root = args.output_root.parent / f"{args.output_root.name}-work"
        if work_root.exists():
            raise ValueError("source build work root already exists")
        work_root.mkdir(parents=True)
    for source_name, (expected_layer, expected_stage) in SOURCES.items():
        if args.source_root:
            package = work_root / f"{expected_layer}-{expected_stage}.mlpackage"
            export_ane_qsa.export(args.source_root, expected_layer, package, EXPORT_STAGES[expected_stage])
            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(package), str(work_root)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            source = package.with_suffix(".mlmodelc")
        else:
            source = Path(source_name)
        metadata = json.loads((source / "metadata.json").read_text())[0]
        user = metadata["userDefinedMetadata"]
        if user["ttdd.rank"] != str(args.rank) or user["ttdd.packageDigest"] != digest:
            raise ValueError(f"rank/digest mismatch in {source}")
        tensor = user["ttdd.tensor"]
        match = LAYER_PATTERN.match(tensor)
        if not match or int(match.group(1)) != expected_layer:
            raise ValueError(f"layer mismatch in {source}")
        stage = tensor.removeprefix(f"model.language_model.layers.{expected_layer}.")
        if stage != expected_stage or stage not in STAGE_VALUES:
            raise ValueError(f"stage mismatch in {source}")
        input_schema = metadata["inputSchema"][0]
        output_schema = metadata["outputSchema"][0]
        batch, input_cols = schema_dimensions(input_schema)
        output_batch, output_rows = schema_dimensions(output_schema)
        if batch != output_batch or input_schema["dataType"] != "Float16" or output_schema["dataType"] != "Float16":
            raise ValueError(f"invalid model schema in {source}")
        entries.append(
            {
                "tensor": tensor,
                "layer": expected_layer,
                "stage": stage,
                "inputCols": input_cols,
                "outputRows": output_rows,
                "batchSize": batch,
            }
        )
        destinations.append((source, f"{expected_layer}-{stage}.mlmodelc"))
    args.output_root.mkdir(parents=True, exist_ok=True)
    rank_dir = args.output_root / f"rank{args.rank}"
    rank_dir.mkdir()
    for source, name in destinations:
        shutil.copytree(source, rank_dir / name)
    entries.sort(key=lambda entry: (entry["layer"], entry["stage"]))
    (args.output_root / f"rank{args.rank}.json").write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rank": args.rank, "packageDigest": digest, "artifacts": len(entries)}))


if __name__ == "__main__":
    main()
