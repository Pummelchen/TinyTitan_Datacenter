#!/usr/bin/env python3
"""Export the fused B=64 HC-MLP-up + read-mix + router ANE model with
two-term FP16 weights derived from the exact rank package Q8/BF16 records.

The stock `models/ane-prefill-b64` models use per-row INT8 weights and change
router/token output beyond the frozen FP16 tolerance. This exporter preserves
the high+residual weight decomposition used by the qualified per-stage
artifacts while keeping the fused CoreML graph and B=64 interface.
"""
import argparse
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np

import export_ane_qsa


def effective_weight(rank_package: Path, layer: int, stage: str) -> np.ndarray:
    tiles, _rank, _tensor, _identity = export_ane_qsa.load_shard(rank_package.resolve(), layer, stage)
    if isinstance(tiles, tuple):
        return tiles[1]
    rows, groups = tiles.shape[:2]
    columns = groups * 64
    q8 = tiles[:, :, :64].reshape((rows, columns))
    scale = export_ane_qsa.bf16(tiles[:, :, 64:66])
    bias = export_ane_qsa.bf16(tiles[:, :, 66:68])
    return (
        q8.reshape(rows, groups, 64).astype(np.float32) * scale[:, :, None]
        + bias[:, :, None]
    ).reshape(rows, columns)


def split_terms(effective: np.ndarray, terms: int) -> list[np.ndarray]:
    high = effective.astype(np.float16)
    if terms == 1:
        return [high]
    residual = (effective - high.astype(np.float32)).astype(np.float16)
    return [high, residual]


def build(rank_package: Path, layer: int, terms: int, B: int = 64):
    up = split_terms(effective_weight(rank_package, layer, "hcMLPUp"), terms)
    router = split_terms(effective_weight(rank_package, layer, "moeRouterGate"), terms)
    up_w = [w.reshape(w.shape[0], w.shape[1], 1, 1) for w in up]
    router_w = [w.reshape(w.shape[0], w.shape[1], 1, 1) for w in router]

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, 320, 1, B), dtype=export_ane_qsa.types.fp16),
            mb.TensorSpec(shape=(1, 10240, 1, B), dtype=export_ane_qsa.types.fp16),
        ],
        opset_version=ct.target.macOS13,
    )
    def fused(act, norm_wide):
        mixed = mb.conv(x=act, weight=up_w[0], strides=[1, 1], pad_type="valid", name="hc_up_hi")
        if terms == 2:
            mixed = mb.add(x=mixed, y=mb.conv(
                x=act, weight=up_w[1], strides=[1, 1], pad_type="valid", name="hc_up_lo"
            ), name="hc_up_sum")
        sig = mb.sigmoid(x=mixed, name="hc_sigmoid")
        weighted = mb.mul(x=sig, y=norm_wide, name="hc_mul_norm")
        scaled = mb.mul(x=weighted, y=np.float16(0.25), name="hc_scale")
        reshaped = mb.reshape(x=scaled, shape=[1, 4, 2560, B], name="hc_streams")
        reduced = mb.reduce_sum(x=reshaped, axes=[1], keep_dims=False, name="hc_sum")
        hc_out = mb.reshape(x=reduced, shape=[1, 2560, 1, B], name="hc_out")
        router_base_name = "logits" if terms == 1 else "router_hi"
        logits = mb.conv(
            x=hc_out, weight=router_w[0], strides=[1, 1], pad_type="valid", name=router_base_name
        )
        if terms == 2:
            logits = mb.add(x=logits, y=mb.conv(
                x=hc_out, weight=router_w[1], strides=[1, 1], pad_type="valid", name="router_lo"
            ), name="logits")
        return hc_out, logits

    model = ct.convert(
        fused,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    identity = export_ane_qsa.json.loads((rank_package / "manifest.json").read_bytes())
    rank = identity["rank"]
    model.user_defined_metadata["ttdd.layer"] = str(layer)
    model.user_defined_metadata["ttdd.rank"] = str(rank)
    model.user_defined_metadata["ttdd.export"] = "fused-b64-high-precision"
    model.short_description = f"TTDD fused B={B} HC-MLP-up/read-mix/router layer {layer} rank {rank} (terms={terms})"
    return model


def build_up(rank_package: Path, layer: int, terms: int, B: int = 64):
    weights = split_terms(effective_weight(rank_package, layer, "hcMLPUp"), terms)
    weights = [w.reshape(w.shape[0], w.shape[1], 1, 1) for w in weights]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 320, 1, B), dtype=export_ane_qsa.types.fp16)],
        opset_version=ct.target.macOS13,
    )
    def up(act):
        mixed = mb.conv(
            x=act, weight=weights[0], strides=[1, 1], pad_type="valid",
            name="mixed" if terms == 1 else "hc_up_hi"
        )
        if terms == 2:
            mixed = mb.add(x=mixed, y=mb.conv(
                x=act, weight=weights[1], strides=[1, 1], pad_type="valid", name="hc_up_lo"
            ), name="mixed")
        return mixed

    model = ct.convert(
        up,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    return model


def build_router(rank_package: Path, layer: int, terms: int, B: int = 64):
    weights = split_terms(effective_weight(rank_package, layer, "moeRouterGate"), terms)
    weights = [w.reshape(w.shape[0], w.shape[1], 1, 1) for w in weights]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 2560, 1, B), dtype=export_ane_qsa.types.fp16)],
        opset_version=ct.target.macOS13,
    )
    def router(hc_out):
        logits = mb.conv(
            x=hc_out, weight=weights[0], strides=[1, 1], pad_type="valid",
            name="logits" if terms == 1 else "router_hi"
        )
        if terms == 2:
            logits = mb.add(x=logits, y=mb.conv(
                x=hc_out, weight=weights[1], strides=[1, 1], pad_type="valid", name="router_lo"
            ), name="logits")
        return logits

    model = ct.convert(
        router,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    return model


def stamp(model, rank_package: Path, layer: int, role: str, terms: int, B: int) -> None:
    identity = export_ane_qsa.json.loads((rank_package / "manifest.json").read_bytes())
    rank = identity["rank"]
    model.user_defined_metadata["ttdd.layer"] = str(layer)
    model.user_defined_metadata["ttdd.rank"] = str(rank)
    model.user_defined_metadata["ttdd.export"] = "hc-b64-high-precision"
    model.user_defined_metadata["ttdd.role"] = role
    model.short_description = f"TTDD {role} B={B} layer {layer} rank {rank} (terms={terms})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--terms", type=int, choices=(1, 2), default=2)
    parser.add_argument("--mode", choices=("fused", "up", "router"), default="fused")
    parser.add_argument("--batch-size", type=int, default=64, choices=(8, 16, 32, 64))
    args = parser.parse_args()
    if not 0 <= args.layer < 48:
        raise ValueError("layer must be 0...47")
    if args.output.exists():
        raise ValueError("output already exists")
    if args.mode == "fused":
        model = build(args.rank_package, args.layer, args.terms, args.batch_size)
    elif args.mode == "up":
        model = build_up(args.rank_package, args.layer, args.terms, args.batch_size)
    else:
        model = build_router(args.rank_package, args.layer, args.terms, args.batch_size)
    stamp(model, args.rank_package, args.layer, args.mode, args.terms, args.batch_size)
    model.save(str(args.output))


if __name__ == "__main__":
    main()
