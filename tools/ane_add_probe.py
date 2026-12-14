import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
import numpy as np

w = 128
out = 128
rng = np.random.default_rng(0)
w1 = (rng.standard_normal((out, w)) * 0.05).astype(np.float16)
w2 = (rng.standard_normal((out, w)) * 0.05).astype(np.float16)


@mb.program(input_specs=[mb.TensorSpec(shape=(w, w), dtype=types.fp16)], opset_version=ct.target.macOS13)
def graph(x):
    l1 = mb.linear(x=x, weight=w1, name="l0")
    l2 = mb.linear(x=x, weight=w2, name="l1")
    return mb.add(x=l1, y=l2, name="y")


m = ct.convert(
    graph,
    convert_to="mlprogram",
    minimum_deployment_target=ct.target.macOS13,
    compute_precision=ct.precision.FLOAT16,
    skip_model_load=True,
)
m.save("ane_add_probe.mlpackage")
print("saved")
