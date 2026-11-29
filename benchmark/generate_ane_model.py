#!/usr/bin/env python3
import argparse
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil import Program
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.block import Function
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=4)
    args = parser.parse_args()

    rng = np.random.default_rng(0x54544444)
    program = Program()
    placeholder = mb.TensorSpec(shape=(args.width, args.width), dtype=types.fp32)
    with Function(inputs={"x": placeholder}) as function:
        value = function.inputs["x"]
        for index in range(args.layers):
            weight = rng.uniform(-0.02, 0.02, size=(args.width, args.width)).astype(np.float32)
            value = mb.matmul(x=value, y=weight, name=f"matmul_{index}")
            value = mb.sigmoid(x=value, name=f"sigmoid_{index}")
        value = mb.identity(x=value, name="y")
        function.set_outputs([value])
    program.add_function("main", function)
    model = ct.convert(
        program,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    model.author = "TTDD benchmark"
    model.short_description = "Deterministic matrix chain for CPU+ANE-only measurement"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))


if __name__ == "__main__":
    main()
