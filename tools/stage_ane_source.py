#!/usr/bin/env python3
"""Extract only placements required by the 15 qualified ANE projections."""

import argparse
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    if args.output_root.exists():
        raise ValueError("output root already exists")
    manifest = json.loads((args.source_root / "manifest.json").read_text())
    selected = []
    for placement in manifest["placements"]:
        if placement["tensor"] in TENSORS:
            selected.append(placement)
    if len({placement["tensor"] for placement in selected}) != 15:
        raise ValueError("incomplete ANE projection tensor coverage")
    args.output_root.mkdir(parents=True)
    for index, placement in enumerate(selected):
        span = placement["payloadRange"]
        with (args.source_root / placement["payloadPath"]).open("rb") as handle:
            handle.seek(span["offset"])
            payload = handle.read(span["length"])
        if len(payload) != span["length"]:
            raise ValueError(f"truncated payload for {placement['tensor']}")
        relative = Path(f"placements/{index}.bin")
        destination = args.output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        placement["payloadPath"] = str(relative)
        placement["payloadRange"] = {"offset": 0, "length": span["length"]}
    manifest["placements"] = selected
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"source": args.source_root.name, "placements": len(selected)}))


if __name__ == "__main__":
    main()
