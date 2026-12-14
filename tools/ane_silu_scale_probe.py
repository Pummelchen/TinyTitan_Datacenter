#!/usr/bin/env python3
"""Export the fixed-shape FP16 HC SiLU-scale ANE qualification probe.

The graph takes one (128,320) FP16 input named x and returns y. Placement,
determinism, and production-oracle parity are qualified on a node, never on
the MacBook.
"""

import argparse
import pathlib

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

ROWS = 128
COLS = 320


@mb.program(input_specs=[mb.TensorSpec(shape=(ROWS, COLS), dtype=types.fp16)], opset_version=ct.target.macOS13)
def hc_silu_scale(x):
    scale = mb.mul(x=x, y=np.array(0.25, dtype=np.float16), name="scale")
    neg = mb.mul(x=scale, y=np.array(-1.0, dtype=np.float16), name="neg")
    exp = mb.exp(x=neg, name="exp")
    den = mb.add(x=exp, y=np.array(1.0, dtype=np.float16), name="den")
    return mb.real_div(x=scale, y=den, name="y")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.output_dir / "hc_silu_scale.mlpackage"
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; pass --force to replace")
        import shutil

        shutil.rmtree(out)
    model = ct.convert(
        hc_silu_scale,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    model.short_description = "TTDD fixed-shape FP16 HC SiLU-scale placement probe"
    model.user_defined_metadata.update(
        {
            "ttdd.graph": "hcSiLUScale",
            "ttdd.streams": "4",
            "ttdd.shape": f"{ROWS},{COLS}",
        }
    )
    model.save(str(out))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
