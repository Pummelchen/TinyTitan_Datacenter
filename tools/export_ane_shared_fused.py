#!/usr/bin/env python3
"""Export one fused shared-expert ANE model for decode proof-of-concept.

The model combines the shared scalar gate, gate projection and up projection
into one batch-1 linear, so decode needs one ANE prediction per layer instead
of three separate dispatch-bound predictions.  The output layout is
`[gate(192|128), up(192|128), scalar(1)]`.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_ane_qsa


def effective(tiles):
    rows, groups = tiles.shape[:2]
    columns = groups * 64
    q8 = tiles[:, :, :64].reshape(rows, columns).copy()
    scale = export_ane_qsa.bf16(tiles[:, :, 64:66])
    bias = export_ane_qsa.bf16(tiles[:, :, 66:68])
    return (
        q8.reshape(rows, groups, 64).astype(np.float32) * scale[:, :, None]
        + bias[:, :, None]
    ).reshape(rows, columns)


def load_scalar(root, layer):
    payload = export_ane_qsa.load_shard(root, layer, "moeSharedGate")[0]
    if isinstance(payload, tuple):
        return payload[1]
    return effective(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument(
        "--layout", choices=["single", "graph"], default="single",
        help="single concatenated GEMM (fast, parity-sensitive) or three linear ops in one graph",
    )
    args = parser.parse_args()
    if args.layer not in range(48):
        raise ValueError("layer must be within 0...47")
    if args.output.suffix != ".mlpackage":
        raise ValueError("output must end in .mlpackage")

    root = args.rank_package.resolve()
    manifest = json.loads((root / "manifest.json").read_bytes())
    gate_loaded = export_ane_qsa.load_shared_stage(
        root, args.layer, "moeSharedGateProj"
    )
    up_loaded = export_ane_qsa.load_shared_stage(root, args.layer, "moeSharedUp")
    gate = effective(gate_loaded[0])
    up = effective(up_loaded[0])
    scalar = load_scalar(root, args.layer)
    if gate.shape[1] != 2560 or up.shape[1] != 2560 or scalar.shape != (1, 2560):
        raise ValueError("unexpected shared-expert projection shape")
    weight = np.concatenate((gate, up, scalar), axis=0).astype(np.float16)
    if not np.isfinite(weight).all():
        raise ValueError("projection weights exceed the ANE FP16 range")

    if args.layout == "single":
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, 2560), dtype=types.fp16)],
            opset_version=ct.target.macOS13,
        )
        def projection(hidden):
            return mb.linear(x=hidden, weight=weight, name="query_gate")
    else:
        gateWeight = gate.astype(np.float16)
        upWeight = up.astype(np.float16)
        scalarWeight = scalar.astype(np.float16)

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, 2560), dtype=types.fp16)],
            opset_version=ct.target.macOS13,
        )
        def projection(hidden):
            g = mb.linear(x=hidden, weight=gateWeight, name="gate")
            u = mb.linear(x=hidden, weight=upWeight, name="up")
            s = mb.linear(x=hidden, weight=scalarWeight, name="scalar")
            return mb.concat(values=[g, u, s], axis=1, name="query_gate")

    model = ct.convert(
        projection,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    digest = [
        item["digest"]
        for item in manifest["clusterIdentity"]["nodePackageDigests"]
        if item["node"] == f"node{manifest['rank'] + 1}"
    ]
    if len(digest) != 1 or len(digest[0]) != 64:
        raise ValueError("missing rank package digest")
    model.user_defined_metadata.update(
        {
            "ttdd.rank": str(manifest["rank"]),
            "ttdd.packageDigest": digest[0],
            "ttdd.stage": "moeSharedFused",
            "ttdd.layout": args.layout,
            "ttdd.outputLayout": "gate,up,scalar",
            "ttdd.layer": str(args.layer),
        }
    )
    if args.output.exists():
        raise ValueError("choose a new .mlpackage output")
    model.save(str(args.output))
    print(json.dumps({"layer": args.layer, "rows": int(weight.shape[0])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
