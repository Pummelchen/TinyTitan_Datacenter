#!/usr/bin/env python3
"""Export fixed-shape ANE placement probes for the nonlinear graphs M5-4 needs
(grouped RMSNorm, SwiGLU, row softmax). Each graph takes one (128,128) FP16
input named x and returns y, matching benchmark/ane_bench.swift constraints;
placement and latency are then measured on a node, never on the MacBook."""
import argparse
import pathlib

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

SIZE = 128
rng = np.random.default_rng(0)
w_proj = (rng.standard_normal((SIZE, SIZE)) * 0.05).astype(np.float16)


@mb.program(input_specs=[mb.TensorSpec(shape=(SIZE, SIZE), dtype=types.fp16)],
            opset_version=ct.target.macOS13)
def rmsnorm(x):
    sq = mb.mul(x=x, y=x, name="sq")
    ms = mb.reduce_mean(x=sq, axes=[-1], name="ms", keep_dims=True)
    eps = mb.add(x=ms, y=np.array(1e-6, dtype=np.float16), name="eps")
    r = mb.rsqrt(x=eps, name="r")
    return mb.mul(x=mb.mul(x=x, y=r, name="xn"), y=w_proj, name="y")


@mb.program(input_specs=[mb.TensorSpec(shape=(SIZE, SIZE), dtype=types.fp16)],
            opset_version=ct.target.macOS13)
def swiglu(x):
    u = mb.linear(x=x, weight=w_proj, name="u")
    neg = mb.mul(x=x, y=np.array(-1.0, dtype=np.float16), name="neg")
    exp = mb.exp(x=neg, name="exp")
    den = mb.add(x=exp, y=np.array(1.0, dtype=np.float16), name="den")
    sig = mb.real_div(x=np.array(1.0, dtype=np.float16), y=den, name="sig")
    gated = mb.mul(x=x, y=sig, name="gated")
    return mb.mul(x=gated, y=u, name="y")


@mb.program(input_specs=[mb.TensorSpec(shape=(SIZE, SIZE), dtype=types.fp16)],
            opset_version=ct.target.macOS13)
def softmax(x):
    mx = mb.reduce_max(x=x, axes=[-1], name="mx", keep_dims=True)
    sh = mb.sub(x=x, y=mx, name="sh")
    ex = mb.exp(x=sh, name="ex")
    sm = mb.reduce_sum(x=ex, axes=[-1], name="sm", keep_dims=True)
    return mb.real_div(x=ex, y=sm, name="y")


GRAPHS = {"rmsnorm": rmsnorm, "swiglu": swiglu, "softmax": softmax}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--graph", choices=sorted(GRAPHS), required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.output_dir / f"{args.graph}.mlpackage"
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; pass --force to replace")
        import shutil
        shutil.rmtree(out)
    model = ct.convert(
        GRAPHS[args.graph], convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16, skip_model_load=True,
    )
    model.short_description = f"TTDD M5-4 nonlinear placement probe: {args.graph}"
    model.save(str(out))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
