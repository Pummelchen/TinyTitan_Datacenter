#!/usr/bin/env python3
"""Export one vision-tower MLP block (fc1 + tanh-GELU + fc2) to CoreML.

The model is a fixed-row ANE-friendly MLP:
  input  x: [rows, 1152] float16
  output y: [rows, 1152] float16

Weights come from the Qwen 3.8 Flash Next vision safetensors sidecar. The
exporter is intentionally independent of the text model and can emit one layer
for placement/performance probes or all 27 layers for a full vision arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

HIDDEN = 1152
INTERMEDIATE = 4304


def read_safetensors(path: pathlib.Path):
    """Return (header, data, header_sha256). The digest covers the raw JSON
    header bytes, matching `VisionWeightStore.headerSHA256` in the runtime."""
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header_bytes = handle.read(header_size)
        if len(header_bytes) != header_size:
            raise ValueError("truncated safetensors header")
        header = json.loads(header_bytes.decode("utf-8"))
        data = memoryview(handle.read())
    return header, data, hashlib.sha256(header_bytes).hexdigest()


def tensor(header, data, name: str) -> np.ndarray:
    # The runtime resolves both stripped (`blocks.N...`) and checkpoint
    # (`model.visual.blocks.N...`) names; accept the same two spellings.
    if name not in header and name.startswith("model.visual."):
        name = name[len("model.visual."):]
    entry = header[name]
    start, end = entry["data_offsets"]
    if not (0 <= start <= end <= len(data)):
        raise ValueError(f"tensor {name} data offsets out of range")
    shape = entry["shape"]
    raw = data[start:end]
    if entry["dtype"] == "BF16":
        bits = np.frombuffer(raw, dtype="<u2")
        value = (bits.astype(np.uint32) << 16).view("<f4")
    elif entry["dtype"] == "F16":
        value = np.frombuffer(raw, dtype="<f2").astype("<f4")
    elif entry["dtype"] == "F32":
        value = np.frombuffer(raw, dtype="<f4")
    else:
        raise ValueError(f"unsupported vision dtype {entry['dtype']} for {name}")
    return value.reshape(shape)


def build_model(header, data, layer: int, rows: int):
    prefix = f"model.visual.blocks.{layer}.mlp."
    w1 = tensor(header, data, prefix + "linear_fc1.weight").astype(np.float16)
    b1 = tensor(header, data, prefix + "linear_fc1.bias").astype(np.float16)
    w2 = tensor(header, data, prefix + "linear_fc2.weight").astype(np.float16)
    b2 = tensor(header, data, prefix + "linear_fc2.bias").astype(np.float16)
    if w1.shape != (INTERMEDIATE, HIDDEN) or w2.shape != (HIDDEN, INTERMEDIATE):
        raise ValueError(f"layer {layer} MLP weight shape mismatch: {w1.shape} {w2.shape}")

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(rows, HIDDEN), dtype=types.fp16)],
        opset_version=ct.target.macOS13,
    )
    def graph(x):
        h = mb.linear(x=x, weight=w1, name="fc1")
        h = mb.add(x=h, y=b1, name="fc1_bias")
        x2 = mb.mul(x=h, y=h, name="gelu_x2")
        x3 = mb.mul(x=x2, y=h, name="gelu_x3")
        inner = mb.add(
            x=h, y=mb.mul(x=x3, y=np.float16(0.044715), name="gelu_cubic"),
            name="gelu_sum",
        )
        inner = mb.mul(x=inner, y=np.float16(0.7978845608028654), name="gelu_scale")
        tanh = mb.tanh(x=inner, name="gelu_tanh")
        one_plus = mb.add(x=tanh, y=np.float16(1.0), name="gelu_one_plus")
        gelu = mb.mul(
            x=mb.mul(x=h, y=np.float16(0.5), name="gelu_half"), y=one_plus, name="gelu"
        )
        y = mb.linear(x=gelu, weight=w2, name="fc2")
        return mb.add(x=y, y=b2, name="y")

    return ct.convert(
        graph,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecar", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rows", type=int, default=512)
    args = parser.parse_args()
    if not 0 <= args.layer < 27:
        raise SystemExit("layer must be 0...26")
    if args.rows <= 0:
        raise SystemExit("rows must be positive")
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")
    header, data, header_sha256 = read_safetensors(args.sidecar)
    model = build_model(header, data, args.layer, args.rows)
    # Bind the artifact to its layer, row chunk and source sidecar; the runtime
    # rejects a model whose stamps do not match (VisionANEMLP.checkBinding).
    model.user_defined_metadata.update({
        "ttdd.vision.layer": str(args.layer),
        "ttdd.vision.rows": str(args.rows),
        "ttdd.vision.sidecarHeaderSHA256": header_sha256,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
