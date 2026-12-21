#!/usr/bin/env python3
"""Convert Mistral 5 Nano (NemoChonk) into a four-way TTDD split bundle.

The source is the official Mistral consolidated safetensors checkpoint. The
converter is deliberately offline: it never starts, restarts or talks to a
TTDD server. It writes a self-describing split bundle that a later TTDD model
loader can consume.

Profiles:

  fast    The source BF16 trunk plus the native MXFP4 routed experts. This is
          the maximum-speed Mac profile: no BF16 -> FP8 load conversion and no
          per-token FP8 trunk decode. KV/indexer caches use BF16.
  parity  The official Mistral vLLM serving quantization: the 112 qscaled
          trunk matrices are converted BF16 -> MXFP8 (E4M3 + E8M0), routed
          experts stay MXFP4, and KV/indexer caches are FP8.

Every profile preserves the routed-expert MXFP4 codes and E8M0 scales exactly.
Experts are split by intermediate channel: every node stores one quarter of
all 512 experts per MoE block, not 128 whole experts. That matches TTDD's
proven four-way expert-parallel schedule and avoids all-to-all weight routing.

The output is a split bundle, not a runnable TTDD package yet:

  <output>/cluster.json
  <output>/node1/experts.bin
  <output>/node1/mtp_experts.bin
  <output>/node1/trunk.bin
  <output>/node1/manifest.json
  ... node2..node4 ...

Experts are packed as 816 KiB records: w1 for the node's 1024 intermediate
channels followed by w2, both block-32 interleaved as 16 weight bytes + 1
E8M0 scale byte. 816 KiB is exactly 51 * 16 KiB.

Use:

  tools/convert_mistral5nano.py --plan
  tools/convert_mistral5nano.py --profile fast --output DIR
  tools/convert_mistral5nano.py --profile parity --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import ml_dtypes
except ImportError as exc:  # pragma: no cover - environment, not logic
    raise SystemExit(
        f"missing dependency: {exc}\n"
        "  install numpy and ml_dtypes for this interpreter:\n"
        f"    {sys.executable} -m pip install numpy ml_dtypes"
    ) from exc


MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
EXPECTED_SHARDS = {
    "consolidated-00001-of-00004.safetensors": ("f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e"),
    "consolidated-00002-of-00004.safetensors": ("6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e"),
    "consolidated-00003-of-00004.safetensors": ("c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5"),
    "consolidated-00004-of-00004.safetensors": ("259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54"),
}
DTYPE_BYTES = {"U8": 1, "BF16": 2, "F32": 4, "F16": 2, "U16": 2, "U32": 4}
DTYPE_NUMPY = {
    "U8": np.uint8,
    "BF16": np.uint16,  # raw bits; no numpy bfloat16 dtype
    "F32": np.float32,
    "F16": np.uint16,
    "U16": np.uint16,
    "U32": np.uint32,
}
RANKS = 4
EXPERT_RECORD_BYTES = 835_584
EXPERT_W1_BYTES = 417_792
EXPERT_W2_BYTES = 417_792
EXPERT_BLOCK_SIZE = 32
TRUNK_ALIGN = 16 * 1024


class ConversionError(Exception):
    """A source/geometry/layout contract was violated."""


def fail(message: str) -> None:
    raise ConversionError(message)


def checked_product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def bytes_of(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array).tobytes()


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """Turn raw BF16 uint16 bits into float32 values."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Mirror Mistral's ``parse_hybrid_layer_pattern``.

    Each character is a sublayer. A feed-forward symbol belongs to the mixer
    immediately before it. A mixer followed by another mixer has no FFN.
    """
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in "M*":
            mixers.append("gdp" if symbol == "M" else "sparse")
            ffns.append("none")
        elif symbol in "-E":
            if not ffns or ffns[-1] != "none":
                fail(f"unexpected FFN symbol {symbol!r} at pattern position {index}")
            ffns[-1] = "dense" if symbol == "-" else "moe"
        else:
            fail(f"unexpected pattern symbol {symbol!r} at position {index}")
    return mixers, ffns


def sublayer_blocks(pattern: str) -> list[int]:
    """Map each raw sublayer index to its decoder-block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in "M*":
            block += 1
        blocks.append(block)
    return blocks


@dataclass(frozen=True)
class Geometry:
    pattern: str
    mixers: list[str]
    ffns: list[str]
    sublayer_to_block: list[int]
    blocks: list[dict[str, Any]]

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Geometry":
        pattern = params.get("hybrid_layer_pattern")
        n_layers = int(params.get("n_layers", 0))
        if not isinstance(pattern, str) or not pattern:
            fail("params.json has no hybrid_layer_pattern")
        if n_layers != len(pattern):
            fail(f"n_layers={n_layers} is not the length of hybrid_layer_pattern ({len(pattern)})")
        mixers, ffns = parse_hybrid_layer_pattern(pattern)
        sublayer_map = sublayer_blocks(pattern)
        if subset_counts(mixers, ffns) != {
            "mixers": 40,
            "gdp": 32,
            "sparse": 8,
            "ffn": 32,
            "moe": 28,
            "dense": 4,
            "no_ffn": 8,
        }:
            fail(f"unexpected NemoChonk block pattern: {subset_counts(mixers, ffns)}")
        blocks = []
        for block in range(len(mixers)):
            blocks.append(
                {
                    "block": block,
                    "mixer": mixers[block],
                    "ffn": ffns[block],
                    "sublayers": [i for i, mapped in enumerate(sublayer_map) if mapped == block],
                }
            )
        return cls(
            pattern=pattern,
            mixers=mixers,
            ffns=ffns,
            sublayer_to_block=sublayer_map,
            blocks=blocks,
        )

    @property
    def moe_blocks(self) -> list[int]:
        return [b["block"] for b in self.blocks if b["ffn"] == "moe"]

    @property
    def sparse_blocks(self) -> list[int]:
        return [b["block"] for b in self.blocks if b["mixer"] == "sparse"]


def subset_counts(mixers: Sequence[str], ffns: Sequence[str]) -> dict[str, int]:
    return {
        "mixers": len(mixers),
        "gdp": sum(m == "gdp" for m in mixers),
        "sparse": sum(m == "sparse" for m in mixers),
        "ffn": sum(f != "none" for f in ffns),
        "moe": sum(f == "moe" for f in ffns),
        "dense": sum(f == "dense" for f in ffns),
        "no_ffn": sum(f == "none" for f in ffns),
    }


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    payload_offset: int
    byte_length: int

    @property
    def bytes_per_element(self) -> int:
        return DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class SplitSpec:
    """How one logical tensor maps to four nodes.

    ``dim is None`` means replicate; otherwise the tensor is sliced on that
    dimension into four equal shards. A source weight with a paired qscale is
    handled by the profile, not by a separate SplitSpec for the qscale.
    """

    dim: int | None
    reason: str = ""

    @property
    def replicated(self) -> bool:
        return self.dim is None


class SourceCheckpoint:
    """Header-addressed raw reader for the official consolidated shards."""

    def __init__(self, root: Path, verify_source: bool = False):
        self.root = root.resolve()
        self.params = read_json(self.root / "params.json")
        self.index = read_json(self.root / "consolidated.safetensors.index.json")
        weight_map = self.index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            fail("source index has no weight_map")
        self.weight_map: dict[str, str] = weight_map
        self.tensors: dict[str, TensorInfo] = {}
        self.bytes_read = 0
        self._file_handles: list[Any] = []
        self._mmaps: dict[str, mmap.mmap] = {}
        self.shard_sizes: dict[str, int] = {}
        self._open_shards(default=set(weight_map.values()))
        if verify_source:
            self.verify_source_hashes()

    def verify_source_hashes(self) -> None:
        for name, expected in EXPECTED_SHARDS.items():
            path = self.root / name
            if not path.is_file():
                fail(f"missing source shard {name}")
            actual = sha256_file(path)
            if actual != expected:
                fail(f"source sha256 mismatch for {name}: {actual} != {expected}")

    def _open_shards(self, default: set[str]) -> None:
        names = sorted(set(default) | set(EXPECTED_SHARDS))
        for name in names:
            path = self.root / name
            if not path.is_file():
                fail(f"missing source shard {name}")
            file = path.open("rb")
            self._file_handles.append(file)
            mm = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmaps[name] = mm
            self.shard_sizes[name] = path.stat().st_size
            header, data_start = read_safetensors_header(mm)
            self._index_shard(name, header, data_start)
        if len(self.tensors) != len(self.weight_map):
            fail(
                f"source tensor inventory has {len(self.tensors)} headers but {len(self.weight_map)} weight_map entries"
            )
        for name, shard in self.weight_map.items():
            info = self.tensors.get(name)
            if info is None:
                fail(f"weight_map references missing tensor {name}")
            if info.shard != shard:
                fail(f"weight_map shard mismatch for {name}: {shard} != {info.shard}")

    def _index_shard(self, shard: str, header: dict[str, Any], data_start: int) -> None:
        shard_size = self.shard_sizes[shard]
        max_end = 0
        for name, value in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(value, dict):
                fail(f"malformed header entry {name} in {shard}")
            dtype = value.get("dtype")
            shape = value.get("shape")
            offsets = value.get("data_offsets")
            if dtype not in DTYPE_BYTES:
                fail(f"unsupported dtype {dtype!r} for {name}")
            if not isinstance(shape, list) or not shape or any(not isinstance(x, int) or x <= 0 for x in shape):
                fail(f"invalid shape for {name}: {shape!r}")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(x, int) and x >= 0 for x in offsets)
            ):
                fail(f"invalid data_offsets for {name}")
            start, end = offsets
            expected = checked_product(shape) * DTYPE_BYTES[dtype]
            if end < start or end - start != expected:
                fail(
                    f"shape/dtype/offset mismatch for {name}: shape={shape}, "
                    f"dtype={dtype}, payload={end - start}, expected={expected}"
                )
            absolute = data_start + start
            if absolute + expected > shard_size:
                fail(f"payload out of bounds for {name} in {shard}")
            max_end = max(max_end, end)
            if name in self.tensors:
                fail(f"duplicate source tensor {name}")
            self.tensors[name] = TensorInfo(
                name=name,
                shard=shard,
                dtype=dtype,
                shape=tuple(shape),
                payload_offset=absolute,
                byte_length=expected,
            )
        if data_start + max_end > shard_size:
            fail(f"source shard {shard} has trailing/truncated payload")

    def read(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        if info.dtype not in DTYPE_NUMPY:
            fail(f"cannot read dtype {info.dtype} for {name}")
        count = checked_product(info.shape)
        array = np.frombuffer(
            self._mmaps[info.shard],
            dtype=DTYPE_NUMPY[info.dtype],
            count=count,
            offset=info.payload_offset,
        )
        self.bytes_read += info.byte_length
        return array.reshape(info.shape)

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except BufferError:
                # A caller may still hold a numpy view over the mapped shard.
                # The process is exiting or the object is being discarded; the
                # kernel releases the mapping when the last reference drops.
                pass
        self._mmaps.clear()
        for file in self._file_handles:
            file.close()
        self._file_handles.clear()

    def __enter__(self) -> "SourceCheckpoint":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"{path} is not a JSON object")
    return value


def read_safetensors_header(mm: mmap.mmap) -> tuple[dict[str, Any], int]:
    if len(mm) < 8:
        fail("source shard is too short for a safetensors header")
    header_size = struct.unpack("<Q", mm[:8])[0]
    if header_size == 0 or header_size > 128 * 1024 * 1024:
        fail(f"invalid safetensors header size {header_size}")
    data_start = 8 + header_size
    if data_start > len(mm):
        fail("truncated safetensors header")
    try:
        header = json.loads(mm[8:data_start])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"safetensors header is not valid JSON: {exc}")
    if not isinstance(header, dict):
        fail("safetensors header is not a JSON object")
    return header, data_start


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(16 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class AlignedWriter:
    """A single payload writer with explicit alignment and progress."""

    def __init__(self, path: Path, purpose: str, counters: "Counters"):
        self.path = path
        self.purpose = purpose
        self.counters = counters
        self.file = path.open("wb", buffering=16 * 1024 * 1024)
        self.position = 0

    def write(self, data: np.ndarray | bytes, align: int = 1) -> tuple[int, int]:
        if align > 1:
            pad = (-self.position) % align
            if pad:
                self.file.write(b"\0" * pad)
                self.position += pad
        start = self.position
        if isinstance(data, np.ndarray):
            payload = np.ascontiguousarray(data)
            view = memoryview(payload).cast("B")
            self.file.write(view)
            length = view.nbytes
        else:
            self.file.write(data)
            length = len(data)
        self.position += length
        self.counters.written += length
        return start, length

    def close(self) -> None:
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()

    def size(self) -> int:
        return self.position


@dataclass
class Counters:
    written: int = 0


@dataclass
class ShardRecord:
    name: str
    source_name: str
    block: int | None
    component: str
    source_shape: tuple[int, ...]
    shape: tuple[int, ...]
    split_dim: int | None
    source_range: tuple[int, int] | None
    replicated: bool
    source_dtype: str
    output_dtype: str
    layout: str
    byte_length: int
    offset: int | None = None
    quant: dict[str, Any] | None = None

    def metadata(self, file: str) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": self.name,
            "source_name": self.source_name,
            "block": self.block,
            "component": self.component,
            "source_shape": list(self.source_shape),
            "shape": list(self.shape),
            "split_dim": self.split_dim,
            "source_range": list(self.source_range) if self.source_range else None,
            "replicated": self.replicated,
            "source_dtype": self.source_dtype,
            "output_dtype": self.output_dtype,
            "layout": self.layout,
            "file": file,
            "offset": self.offset,
            "length": self.byte_length,
        }
        if self.quant:
            result["quant"] = self.quant
        return result


@dataclass
class ExpertBlock:
    block: int
    raw_sublayer: int
    kind: str = "routed"
    file: str = "experts.bin"
    record_count: int = 512

    def metadata(self, index: int) -> dict[str, Any]:
        return {
            "index": index,
            "block": self.block,
            "raw_sublayer": self.raw_sublayer,
            "kind": self.kind,
            "file": self.file,
            "record_count": self.record_count,
            "record_bytes": EXPERT_RECORD_BYTES,
            "offset": index * self.record_count * EXPERT_RECORD_BYTES,
        }


TOKEN_ROW = re.compile(r"^layers\.(\d+)\.(.+)$")


def is_vision_tensor(name: str) -> bool:
    return (
        name.startswith("vision_encoder.")
        or name.startswith("patch_merger.")
        or name.startswith("pre_mm_projector_norm.")
        or name.startswith("vision_language_adapter.")
    )


def is_mtp_tensor(name: str) -> bool:
    return name.startswith("mtp_") or name.startswith("mtp_layers.")


def split_spec_for(
    name: str,
    shape: tuple[int, ...],
    geometry: Geometry,
    *,
    sparse_attention: bool | None = None,
) -> SplitSpec:
    """Return the four-way placement rule for one non-expert tensor.

    The raw layer indices are sublayer indices. ``geometry.sublayer_to_block``
    is used only for metadata; it does not alter the tensor's data layout.
    """
    if name in ("tok_embeddings.weight", "output.weight"):
        return SplitSpec(0, "vocabulary")
    if name in ("norm.weight", "wide_residual_readout.read_logit"):
        return SplitSpec(None, "small replicated")
    if name in (
        "patch_merger.merging_layer.weight",
        "pre_mm_projector_norm.weight",
        "vision_language_adapter.w_in.weight",
        "vision_language_adapter.w_out.weight",
    ):
        return SplitSpec(None, "small multimodal projection replicated")

    match = TOKEN_ROW.match(name)
    if match:
        raw_layer = int(match.group(1))
        rest = match.group(2)
        if raw_layer < 0 or raw_layer >= len(geometry.sublayer_to_block):
            fail(f"raw layer index {raw_layer} is outside the pattern for {name}")
        if sparse_attention is None:
            sparse_attention = geometry.pattern[raw_layer] == "*"
        if rest.startswith("attention_connection."):
            return SplitSpec(None, "attention connection replicated")
        if rest.startswith("attention_norm.weight"):
            return SplitSpec(None, "RMSNorm replicated")
        if rest.startswith("ffn_connection."):
            return SplitSpec(None, "FFN connection replicated")
        if rest.startswith("ffn_norm.weight"):
            return SplitSpec(None, "RMSNorm replicated")
        if rest.startswith("attention.indexer."):
            return SplitSpec(None, "DSA indexer replicated for identical top-k")
        if rest.startswith("attention."):
            leaf = rest.removeprefix("attention.")
            if leaf in ("wq.weight", "wo_gate.weight"):
                return SplitSpec(0, "attention query/gate heads")
            if leaf == "wo.weight":
                return SplitSpec(1, "attention output heads")
            if leaf in ("wk.weight", "wv.weight"):
                if sparse_attention:
                    return SplitSpec(None, "single sparse KV head replicated")
                return SplitSpec(0, "GDP key/value heads")
            if leaf in (
                "q_conv1d.weight",
                "k_conv1d.weight",
                "v_conv1d.weight",
                "w_beta.weight",
                "w_decay.weight",
                "o_norm.weight",
                "decay.A_log",
                "decay.dt_bias",
            ):
                return SplitSpec(0, "GDP head-local state/projection")
            fail(f"unclassified attention tensor {name}")
        if rest.startswith("ffn.ffn.w1.weight"):
            return SplitSpec(0, "dense FFN intermediate")
        if rest.startswith("ffn.ffn.w2.weight"):
            return SplitSpec(1, "dense FFN intermediate")
        if rest.startswith("shared_experts.w1.weight"):
            return SplitSpec(0, "shared expert intermediate")
        if rest.startswith("shared_experts.w2.weight"):
            return SplitSpec(1, "shared expert intermediate")
        if rest in (
            "gate.weight",
            "router_biases",
            "routed_expert_down_proj.weight",
            "routed_expert_norm.weight",
            "routed_expert_up_proj.weight",
            "shortcut_moe_pre_norm.weight",
            "shortcut_moe_reader.read_logit",
        ):
            return SplitSpec(None, "router/latent/control replicated")
        fail(f"unclassified tensor {name}")

    mtp_match = re.match(r"^mtp_layers\.\d+\.(.+)$", name)
    if mtp_match:
        rest = mtp_match.group(1)
        if rest.startswith("attention_connection.") or rest.startswith("attention_norm.weight"):
            return SplitSpec(None, "MTP norm/connection replicated")
        if rest.startswith("ffn_norm.weight"):
            return SplitSpec(None, "MTP norm replicated")
        if rest.startswith("attention.indexer."):
            return SplitSpec(None, "MTP DSA indexer replicated")
        if rest.startswith("attention."):
            leaf = rest.removeprefix("attention.")
            if leaf == "wq.weight":
                return SplitSpec(0, "MTP query heads")
            if leaf == "wo.weight":
                return SplitSpec(1, "MTP output heads")
            if leaf in ("wk.weight", "wv.weight"):
                return SplitSpec(None, "MTP single sparse KV head replicated")
            fail(f"unclassified MTP attention tensor {name}")
        if rest.startswith("shared_experts.w1.weight"):
            return SplitSpec(0, "MTP shared expert intermediate")
        if rest.startswith("shared_experts.w2.weight"):
            return SplitSpec(1, "MTP shared expert intermediate")
        if rest in (
            "gate.weight",
            "router_biases",
            "routed_expert_down_proj.weight",
            "routed_expert_norm.weight",
            "routed_expert_up_proj.weight",
            "shortcut_moe_pre_norm.weight",
            "shortcut_moe_reader.read_logit",
        ):
            return SplitSpec(None, "MTP router/latent/control replicated")
        fail(f"unclassified MTP tensor {name}")

    vision_match = re.match(r"^vision_encoder\.transformer\.layers\.\d+\.(.+)$", name)
    if vision_match:
        rest = vision_match.group(1)
        if rest.startswith("attention_norm.weight") or rest.startswith("ffn_norm.weight"):
            return SplitSpec(None, "vision norm replicated")
        if rest.startswith("attention."):
            leaf = rest.removeprefix("attention.")
            if leaf in ("wq.weight", "wk.weight", "wv.weight"):
                return SplitSpec(0, "vision attention heads")
            if leaf == "wo.weight":
                return SplitSpec(1, "vision attention heads")
            fail(f"unclassified vision attention tensor {name}")
        if rest.startswith("feed_forward.w1.weight") or rest.startswith("feed_forward.w3.weight"):
            return SplitSpec(0, "vision FFN intermediate")
        if rest.startswith("feed_forward.w2.weight"):
            return SplitSpec(1, "vision FFN intermediate")
        fail(f"unclassified vision transformer tensor {name}")
    if name.startswith("vision_encoder."):
        return SplitSpec(None, "vision stem/embedding replicated")

    if name.startswith("mtp_linear.") or name.startswith("mtp_"):
        return SplitSpec(None, "MTP projection/control replicated")
    fail(f"unclassified tensor {name}")


def make_mxfp8(weight_bits: np.ndarray, qscale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce Mistral's BF16+qscale -> MXFP8 + E8M0 load conversion.

    The official implementation asserts positive power-of-two F32 scales and
    clamps the divided BF16 values to the E4M3 range before casting. The
    resulting weight and scale are returned as U8 arrays; the packed layout is
    produced later by ``pack_mxfp8``.
    """
    if weight_bits.ndim != 2 or qscale.ndim != 2:
        fail("MXFP8 conversion expects 2-D weight and scale tensors")
    rows, cols = weight_bits.shape
    scale_rows, scale_cols = qscale.shape
    if scale_rows != rows or scale_cols <= 0 or cols % scale_cols != 0:
        fail(f"incompatible MXFP8 shapes: weight={weight_bits.shape}, qscale={qscale.shape}")
    block = cols // scale_cols
    if block != 32:
        fail(f"expected MXFP8 block size 32, got {block}")
    scale_f32 = np.asarray(qscale, dtype=np.float32)
    bits = scale_f32.view(np.uint32)
    if np.any((bits & np.uint32(0x807FFFFF)) != 0):
        fail("MXFP8 qscale contains a value that is not a positive power of two")
    exponents = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.uint8)
    if np.any(exponents == 0) or np.any(exponents == 255):
        fail("MXFP8 qscale exponent is outside the E8M0 range")
    values = bf16_to_f32(weight_bits).reshape(rows, scale_cols, block)
    normalized = values / scale_f32[:, :, None]
    normalized = np.clip(normalized, -448.0, 448.0)
    qweight = normalized.reshape(rows, cols).astype(ml_dtypes.float8_e4m3fn)
    return qweight.view(np.uint8), exponents


def pack_mxfp8(qweight: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    """Pack a quantized matrix as rows x blocks x [32 FP8 bytes, E8M0 byte]."""
    if qweight.dtype != np.uint8 or exponents.dtype != np.uint8:
        fail("MXFP8 packing expects U8 qweight and E8M0 exponents")
    if qweight.ndim != 2 or exponents.ndim != 2:
        fail("MXFP8 packing expects 2-D arrays")
    rows, cols = qweight.shape
    if exponents.shape[0] != rows or exponents.shape[1] == 0:
        fail("MXFP8 packing shape mismatch")
    if cols % exponents.shape[1] != 0 or cols // exponents.shape[1] != 32:
        fail("MXFP8 packing expects block size 32")
    blocks = exponents.shape[1]
    packed = np.empty((rows, blocks, 33), dtype=np.uint8)
    packed[:, :, :32] = qweight.reshape(rows, blocks, 32)
    packed[:, :, 32] = exponents
    return packed.reshape(rows, blocks * 33)


def split_array(array: np.ndarray, dim: int | None, rank: int) -> np.ndarray:
    if dim is None:
        return array
    extent = array.shape[dim]
    if extent % RANKS != 0:
        fail(f"cannot split axis {dim} of shape {array.shape} into {RANKS} equal shards")
    width = extent // RANKS
    index = [slice(None)] * array.ndim
    index[dim] = slice(rank * width, (rank + 1) * width)
    return array[tuple(index)]


def shard_shape(shape: tuple[int, ...], dim: int | None) -> tuple[int, ...]:
    if dim is None:
        return shape
    if dim < 0 or dim >= len(shape):
        fail(f"split dimension {dim} outside shape {shape}")
    if shape[dim] % RANKS != 0:
        fail(f"shape {shape} is not divisible by {RANKS} on axis {dim}")
    result = list(shape)
    result[dim] //= RANKS
    return tuple(result)


def quant_output_bytes(shape: tuple[int, ...]) -> int:
    if len(shape) != 2:
        fail(f"MXFP8 output expects a 2-D shape, got {shape}")
    rows, cols = shape
    if cols % 32 != 0:
        fail(f"MXFP8 output columns {cols} are not a multiple of 32")
    return rows * (cols // 32) * 33


def output_bytes(shape: tuple[int, ...], dtype: str) -> int:
    return checked_product(shape) * DTYPE_BYTES[dtype]


def source_dtype_for(info: TensorInfo) -> str:
    if info.dtype not in ("BF16", "F32", "U8"):
        fail(f"unsupported source dtype {info.dtype} for {info.name}")
    return info.dtype


@dataclass(frozen=True)
class ExpertGroup:
    kind: str
    raw_layer: int
    block: int
    expert: int
    w1: str
    w1_scale: str
    w2: str
    w2_scale: str


@dataclass
class TensorPlan:
    name: str
    info: TensorInfo
    spec: SplitSpec
    block: int | None
    component: str
    paired_qscale: str | None
    output_dtype: str
    layout: str
    use_mxfp8: bool
    records: list[ShardRecord] = None

    def __post_init__(self) -> None:
        if self.records is None:
            self.records = []


def component_for(name: str) -> str:
    if name.startswith("vision_encoder.") or name.startswith("vision_language_adapter."):
        return "vision"
    if name.startswith("patch_merger.") or name.startswith("pre_mm_projector_norm."):
        return "vision"
    if name.startswith("tok_embeddings.weight"):
        return "embedding"
    if name == "output.weight":
        return "lm_head"
    if name.startswith("mtp_") or name.startswith("mtp_layers."):
        return "mtp"
    if ".attention" in name:
        return "attention"
    if ".shared_experts." in name:
        return "shared_expert"
    if ".ffn." in name:
        return "dense_ffn"
    if name.startswith("layers.") or name.startswith("vision_encoder."):
        return "control"
    return "control"


@dataclass
class Plan:
    source: SourceCheckpoint
    geometry: Geometry
    profile: str
    skip_vision: bool
    skip_mtp: bool
    tensors: list[TensorPlan]
    expert_groups: list[ExpertGroup]
    expert_blocks: list[ExpertBlock]
    mtp_expert_blocks: list[ExpertBlock]
    qscale_weights: dict[str, str]
    ignored_qscales: list[str]
    source_bytes: int


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def plan_output_bytes(plan: Plan) -> tuple[list[int], list[int]]:
    """Return (trunk bytes per rank, expert bytes plus MTP experts per rank)."""
    trunk = [0] * RANKS
    for tensor in plan.tensors:
        for rank in range(RANKS):
            trunk[rank] = align_up(trunk[rank], TRUNK_ALIGN) + tensor.records[rank].byte_length
    expert_bytes = len(plan.expert_blocks) * 512 * EXPERT_RECORD_BYTES
    mtp_bytes = len(plan.mtp_expert_blocks) * 512 * EXPERT_RECORD_BYTES
    return trunk, [expert_bytes + mtp_bytes] * RANKS


def print_plan(plan: Plan) -> None:
    trunk, experts = plan_output_bytes(plan)
    print(f"model:       {MODEL_ID}")
    print(f"profile:     {plan.profile}")
    print(f"blocks:      {len(plan.geometry.blocks)}")
    print(f"  GDP:       {sum(b['mixer'] == 'gdp' for b in plan.geometry.blocks)}")
    print(f"  sparse:    {sum(b['mixer'] == 'sparse' for b in plan.geometry.blocks)}")
    print(f"  MoE:       {len(plan.expert_blocks)}")
    print(f"  dense FFN: {sum(b['ffn'] == 'dense' for b in plan.geometry.blocks)}")
    print(f"  no FFN:    {sum(b['ffn'] == 'none' for b in plan.geometry.blocks)}")
    print(f"source tensors: {len(plan.source.tensors)}")
    print(f"routed expert groups: {len([g for g in plan.expert_groups if g.kind == 'layers'])}")
    print(f"MTP expert groups:    {len([g for g in plan.expert_groups if g.kind == 'mtp_layers'])}")
    print(f"four-way trunk tensors: {len(plan.tensors)}")
    print(f"four-way expert record: {EXPERT_RECORD_BYTES} bytes")
    print(f"four-way expert blocks: {len(plan.expert_blocks)}")
    for rank in range(RANKS):
        total = trunk[rank] + experts[rank]
        print(
            f"node{rank + 1}: trunk={trunk[rank] / 1e9:.3f} GB "
            f"experts={experts[rank] / 1e9:.3f} GB total={total / 1e9:.3f} GB"
        )
    print(f"qscaled weights: {len(plan.qscale_weights)}")
    print(f"qscales ignored in this profile: {len(plan.ignored_qscales)}")


def expert_records_for_rank(
    w1: np.ndarray,
    w1_scale: np.ndarray,
    w2: np.ndarray,
    w2_scale: np.ndarray,
    rank: int,
) -> bytes:
    """Pack one rank's 816 KiB slice of one routed expert."""
    if w1.shape != (4096, 384) or w1_scale.shape != (4096, 24):
        fail(f"unexpected routed w1 shapes: {w1.shape}, {w1_scale.shape}")
    if w2.shape != (768, 2048) or w2_scale.shape != (768, 128):
        fail(f"unexpected routed w2 shapes: {w2.shape}, {w2_scale.shape}")
    w1_blocks = w1.reshape(4096, 24, 16)
    w1_scale_blocks = w1_scale.reshape(4096, 24, 1)
    upper = np.concatenate((w1_blocks, w1_scale_blocks), axis=2)
    upper = upper[rank * 1024 : (rank + 1) * 1024, :, :]

    w2_blocks = w2.reshape(768, 128, 16)
    w2_scale_blocks = w2_scale.reshape(768, 128, 1)
    lower = np.concatenate((w2_blocks, w2_scale_blocks), axis=2)
    lower = lower[:, rank * 32 : (rank + 1) * 32, :]
    record = np.concatenate((np.ascontiguousarray(upper).reshape(-1), np.ascontiguousarray(lower).reshape(-1)))
    if record.nbytes != EXPERT_RECORD_BYTES:
        fail(f"expert record is {record.nbytes}, expected {EXPERT_RECORD_BYTES}")
    return record.tobytes()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record_metadata(record: ShardRecord, node: str, index: int) -> dict[str, Any]:
    metadata = record.metadata("trunk.bin")
    metadata["rank"] = index
    metadata["node"] = node
    return metadata


def expert_block_metadata(block: ExpertBlock, index: int) -> dict[str, Any]:
    return block.metadata(index)


def validate_plan_coverage(plan: Plan) -> None:
    source_names = set(plan.source.tensors)
    covered = set(plan.qscale_weights) | set(plan.qscale_weights.values())
    for group in plan.expert_groups:
        covered |= {group.w1, group.w1_scale, group.w2, group.w2_scale}
    covered |= {tensor.name for tensor in plan.tensors}
    covered |= set(plan.ignored_qscales)
    # If vision or MTP was skipped, those tensors are intentionally absent.
    if plan.skip_vision:
        covered |= {name for name in source_names if is_vision_tensor(name)}
    if plan.skip_mtp:
        covered |= {name for name in source_names if is_mtp_tensor(name)}
    missing = source_names - covered
    if missing:
        sample = ", ".join(sorted(missing)[:8])
        fail(f"plan does not cover {len(missing)} source tensors: {sample}")


def convert(
    plan: Plan,
    output: Path,
    *,
    verify_source: bool,
    progress: bool = True,
) -> dict[str, Any]:
    if output.exists():
        fail(f"output path already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".mistral5nano-", dir=output.parent))
    counters = Counters()
    t0 = time.perf_counter()
    verify_seconds = 0.0
    plan.source.bytes_read = 0
    try:
        if verify_source:
            tv = time.perf_counter()
            plan.source.verify_source_hashes()
            verify_seconds = time.perf_counter() - tv

        nodes = [f"node{rank + 1}" for rank in range(RANKS)]
        for node in nodes:
            (temp / node).mkdir()
        (temp / "metadata").mkdir()
        for name in ("params.json", "tekken.json", "README.md", "LICENSE.md"):
            source_path = plan.source.root / name
            if source_path.is_file():
                shutil.copy2(source_path, temp / "metadata" / name)

        expert_writers = [
            AlignedWriter(temp / nodes[rank] / "experts.bin", "expert", counters) for rank in range(RANKS)
        ]
        mtp_writers = (
            [AlignedWriter(temp / nodes[rank] / "mtp_experts.bin", "mtp_expert", counters) for rank in range(RANKS)]
            if plan.mtp_expert_blocks
            else []
        )

        routed_by_block: dict[int, dict[int, ExpertGroup]] = {block: {} for block in plan.geometry.moe_blocks}
        mtp_by_expert: dict[int, ExpertGroup] = {}
        for group in plan.expert_groups:
            if group.kind == "layers":
                routed_by_block[group.block][group.expert] = group
            else:
                mtp_by_expert[group.expert] = group

        expert_start = time.perf_counter()
        for block_index, block in enumerate(plan.expert_blocks):
            groups = routed_by_block[block.block]
            for expert in range(512):
                group = groups[expert]
                w1 = plan.source.read(group.w1)
                w1s = plan.source.read(group.w1_scale)
                w2 = plan.source.read(group.w2)
                w2s = plan.source.read(group.w2_scale)
                for rank in range(RANKS):
                    record = expert_records_for_rank(w1, w1s, w2, w2s, rank)
                    start, length = expert_writers[rank].write(record)
                    expected = (block_index * 512 + expert) * EXPERT_RECORD_BYTES
                    if start != expected or length != EXPERT_RECORD_BYTES:
                        fail(
                            f"expert layout mismatch at block {block.block} expert "
                            f"{expert} rank {rank}: {start}/{length}"
                        )
            if progress:
                print(
                    f"experts: {block_index + 1}/{len(plan.expert_blocks)} blocks (MoE block {block.block})",
                    file=sys.stderr,
                )

        for _block in plan.mtp_expert_blocks:
            for expert in range(512):
                group = mtp_by_expert[expert]
                w1 = plan.source.read(group.w1)
                w1s = plan.source.read(group.w1_scale)
                w2 = plan.source.read(group.w2)
                w2s = plan.source.read(group.w2_scale)
                for rank in range(RANKS):
                    record = expert_records_for_rank(w1, w1s, w2, w2s, rank)
                    start, length = mtp_writers[rank].write(record)
                    expected = expert * EXPERT_RECORD_BYTES
                    if start != expected or length != EXPERT_RECORD_BYTES:
                        fail(f"MTP expert layout mismatch at expert {expert}")
        expert_seconds = time.perf_counter() - expert_start
        for writer in expert_writers + mtp_writers:
            writer.close()

        trunk_writers = [AlignedWriter(temp / nodes[rank] / "trunk.bin", "trunk", counters) for rank in range(RANKS)]
        trunk_start = time.perf_counter()
        for index, tensor in enumerate(plan.tensors):
            source_array = plan.source.read(tensor.name)
            if tensor.use_mxfp8:
                if tensor.paired_qscale is None:
                    fail(f"{tensor.name} is MXFP8 without a qscale")
                qscale = plan.source.read(tensor.paired_qscale)
                qweight, exponents = make_mxfp8(source_array, qscale)
            elif tensor.paired_qscale is not None:
                # Fast profile: the source BF16 weight is already the payload.
                qweight = None
                exponents = None
            else:
                qweight = None
                exponents = None

            for rank in range(RANKS):
                if tensor.use_mxfp8:
                    if qweight is None or exponents is None:
                        fail(f"missing MXFP8 conversion for {tensor.name}")
                    weight_shard = split_array(qweight, tensor.spec.dim, rank)
                    scale_shard = split_array(exponents, tensor.spec.dim, rank)
                    if tensor.records[rank].shape != tuple(weight_shard.shape):
                        fail(
                            f"MXFP8 shard shape mismatch for {tensor.name}/rank{rank}: "
                            f"{tensor.records[rank].shape} != {weight_shard.shape}"
                        )
                    payload = pack_mxfp8(weight_shard, scale_shard)
                else:
                    payload = np.ascontiguousarray(split_array(source_array, tensor.spec.dim, rank))
                    if tensor.output_dtype == "BF16":
                        # Keep raw BF16 bits.
                        expected = output_bytes(tuple(payload.shape), tensor.output_dtype)
                    else:
                        expected = output_bytes(tuple(payload.shape), tensor.output_dtype)
                    if payload.nbytes != expected:
                        fail(f"payload size mismatch for {tensor.name}: {payload.nbytes}")
                start, length = trunk_writers[rank].write(payload, TRUNK_ALIGN)
                if length != tensor.records[rank].byte_length:
                    fail(
                        f"tensor record mismatch for {tensor.name}/rank{rank}: "
                        f"{length} != {tensor.records[rank].byte_length}"
                    )
                tensor.records[rank].offset = start
            if progress and (index + 1 == len(plan.tensors) or (index + 1) % 64 == 0):
                print(f"trunk: {index + 1}/{len(plan.tensors)} tensors", file=sys.stderr)
        trunk_seconds = time.perf_counter() - trunk_start
        for writer in trunk_writers:
            writer.close()

        output_payload_bytes = 0
        for rank, node in enumerate(nodes):
            files = []
            for file_name in ("experts.bin", "mtp_experts.bin", "trunk.bin"):
                path = temp / node / file_name
                if path.is_file():
                    size = path.stat().st_size
                    files.append({"path": file_name, "size": size})
                    output_payload_bytes += size
            records = [record_metadata(tensor.records[rank], node, rank) for tensor in plan.tensors]
            expert_metadata = [expert_block_metadata(block, index) for index, block in enumerate(plan.expert_blocks)]
            mtp_metadata = [expert_block_metadata(block, index) for index, block in enumerate(plan.mtp_expert_blocks)]
            manifest = {
                "format": "ttdd.mistral5nano.node",
                "version": 1,
                "model": MODEL_ID,
                "profile": plan.profile,
                "rank": rank,
                "node": node,
                "files": files,
                "tensor_shards": records,
                "expert_blocks": expert_metadata,
                "mtp_expert_blocks": mtp_metadata,
            }
            write_json(temp / node / "manifest.json", manifest)

        cluster = {
            "format": "ttdd.mistral5nano.split",
            "version": 1,
            "model": MODEL_ID,
            "profile": plan.profile,
            "ranks": RANKS,
            "nodes": nodes,
            "source": {
                "shards": {
                    name: {
                        "size": plan.source.shard_sizes.get(name),
                        "sha256": expected,
                    }
                    for name, expected in EXPECTED_SHARDS.items()
                },
                "tensor_count": len(plan.source.tensors),
                "qscale_pairs": len(plan.qscale_weights),
                "verified_sha256": verify_source,
                "params_sha256": sha256_file(plan.source.root / "params.json"),
                "index_sha256": sha256_file(plan.source.root / "consolidated.safetensors.index.json"),
            },
            "architecture": {
                "params": plan.source.params,
                "blocks": plan.geometry.blocks,
                "raw_layer_to_block": plan.geometry.sublayer_to_block,
                "block_count": len(plan.geometry.blocks),
                "moe_blocks": plan.geometry.moe_blocks,
                "sparse_blocks": plan.geometry.sparse_blocks,
            },
            "profile_semantics": {
                "fast": {
                    "trunk": "BF16/F32 source values",
                    "routed_experts": "MXFP4 (native U8 codes + E8M0 scales)",
                    "kv_cache_dtype": "BF16",
                    "indexer_cache_dtype": "BF16",
                },
                "parity": {
                    "trunk": "MXFP8 E4M3 + E8M0 for 112 qscaled matrices; BF16 otherwise",
                    "routed_experts": "MXFP4 (native U8 codes + E8M0 scales)",
                    "kv_cache_dtype": "FP8",
                    "indexer_cache_dtype": "FP8",
                },
            }[plan.profile],
            "expert_layout": {
                "record_bytes": EXPERT_RECORD_BYTES,
                "w1_bytes": EXPERT_W1_BYTES,
                "w2_bytes": EXPERT_W2_BYTES,
                "block_size": EXPERT_BLOCK_SIZE,
                "intermediate_size": 4096,
                "channels_per_rank": 1024,
                "experts_per_block": 512,
                "routed_blocks": [
                    expert_block_metadata(block, index) for index, block in enumerate(plan.expert_blocks)
                ],
                "mtp_blocks": [
                    expert_block_metadata(block, index) for index, block in enumerate(plan.mtp_expert_blocks)
                ],
                "layout": "w1(1024 rows, 24 blocks) then w2(768 rows, 32 blocks); each block is 16 weight bytes + 1 E8M0 scale byte",
            },
            "qscale": {
                "source_pairs": sorted(plan.qscale_weights),
                "ignored_in_profile": plan.ignored_qscales,
            },
            "skipped": {
                "vision": plan.skip_vision,
                "mtp": plan.skip_mtp,
            },
            "four_way_policy": {
                "routed_expert_channels": "intermediate dimension split 4096 -> 4 x 1024",
                "routed_experts_per_block": "all 512 experts, local 1024-channel slice",
                "shared_experts": "intermediate dimension split",
                "dense_ffn": "intermediate dimension split",
                "sparse_attention": "query and output heads split; one KV head replicated",
                "indexer": "replicated for identical top-k",
                "gdp": "QK/V heads split",
                "embeddings_lm_head": "vocabulary split",
                "vision": "attention heads and FFN intermediate split when included",
                "router_latent_norms": "replicated",
            },
            "node_manifests": {node: f"{node}/manifest.json" for node in nodes},
        }
        write_json(temp / "cluster.json", cluster)

        source_bytes_read = plan.source_bytes
        elapsed = time.perf_counter() - t0
        conversion = {
            "profile": plan.profile,
            "elapsed_seconds": elapsed,
            "verify_source_seconds": verify_seconds,
            "expert_seconds": expert_seconds,
            "trunk_seconds": trunk_seconds,
            "source_bytes_selected": source_bytes_read,
            "source_bytes_read": plan.source.bytes_read,
            "output_payload_bytes": output_payload_bytes,
            "input_mb_per_s": (plan.source.bytes_read / 1e6 / elapsed) if elapsed else 0,
            "output_mb_per_s": (output_payload_bytes / 1e6 / elapsed) if elapsed else 0,
        }
        write_json(temp / "conversion.json", conversion)
        if output.resolve().exists():
            fail(f"output path already exists: {output}")
        os.replace(temp, output.resolve())
    except Exception:
        # Leave a failed attempt nowhere near the final path.
        shutil.rmtree(temp, ignore_errors=True)
        raise
    if progress:
        print(
            f"converted {MODEL_ID} profile={plan.profile} in {conversion['elapsed_seconds']:.2f}s",
            file=sys.stderr,
        )
    return {"conversion": conversion, "cluster": cluster}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path.home() / "Downloads" / "Mistral5Nano",
        help="directory containing the official consolidated safetensors files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output split-bundle directory",
    )
    parser.add_argument(
        "--profile",
        choices=("fast", "parity"),
        default="fast",
        help="fast = BF16 trunk + native MXFP4; parity = official MXFP8 trunk",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="validate the source and print the four-way split plan without writing",
    )
    parser.add_argument(
        "--verify-source",
        action="store_true",
        help="verify all four source shard SHA-256 hashes before converting",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="omit the Pixtral vision encoder and adapters",
    )
    parser.add_argument(
        "--skip-mtp",
        action="store_true",
        help="omit the MTP weights and MTP experts",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="suppress per-block/per-tensor progress lines",
    )
    args = parser.parse_args(argv)
    if not args.plan and args.output is None:
        parser.error("--output is required unless --plan is used")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        with SourceCheckpoint(args.source, verify_source=args.verify_source) as source:
            geometry = Geometry.from_params(source.params)
            plan = build_plan(
                source,
                geometry,
                profile=args.profile,
                skip_vision=args.skip_vision,
                skip_mtp=args.skip_mtp,
            )
            validate_plan_coverage(plan)
            print_plan(plan)
            if args.plan:
                return 0
            if args.output is None:
                fail("--output is required unless --plan is used")
            convert(
                plan,
                args.output,
                verify_source=args.verify_source,
                progress=not args.no_progress,
            )
        return 0
    except ConversionError as exc:
        print(f"conversion failed: {exc}", file=sys.stderr)
        return 1


def build_plan(
    source: SourceCheckpoint,
    geometry: Geometry,
    *,
    profile: str,
    skip_vision: bool,
    skip_mtp: bool,
) -> Plan:
    if profile not in ("fast", "parity"):
        fail(f"unknown profile {profile}")
    tensors = source.tensors
    qscales = {name for name in tensors if name.endswith(".qscale_weight")}
    qscale_weights: dict[str, str] = {}
    for qname in sorted(qscales):
        weight = qname.removesuffix("qscale_weight") + "weight"
        if weight not in tensors:
            fail(f"qscale {qname} has no paired weight {weight}")
        if tensors[weight].dtype != "BF16":
            fail(f"qscaled weight {weight} is not BF16")
        qscale_weights[weight] = qname
    if len(qscale_weights) != 112:
        fail(f"expected 112 qscaled trunk weights, found {len(qscale_weights)}")

    expert_case = re.compile(r"^(layers|mtp_layers)\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
    expert_parts: dict[tuple[str, int, int], dict[str, str]] = {}
    for name in tensors:
        if ".experts." not in name:
            continue
        match = expert_case.match(name)
        if match is None:
            fail(f"unclassified expert tensor {name}")
        kind, raw, expert, matrix, suffix = match.groups()
        key = (kind, int(raw), int(expert))
        expert_parts.setdefault(key, {})
        part = f"{matrix}_{suffix}"
        if part in expert_parts[key]:
            fail(f"duplicate expert tensor {name}")
        expert_parts[key][part] = name

    expert_groups: list[ExpertGroup] = []
    expert_blocks: list[ExpertBlock] = []
    mtp_expert_blocks: list[ExpertBlock] = []
    routed_sublayers: set[int] = set()
    mtp_layers: set[int] = set()
    for (kind, raw, expert), parts in sorted(expert_parts.items()):
        if len(parts) != 4 or set(parts) != {
            "w1_weight",
            "w1_weight_scale",
            "w2_weight",
            "w2_weight_scale",
        }:
            fail(f"expert {kind}/{raw}/{expert} does not have four expected tensors")
        if kind == "layers":
            if raw < 0 or raw >= len(geometry.sublayer_to_block):
                fail(f"expert raw layer {raw} outside pattern")
            block = geometry.sublayer_to_block[raw]
            if geometry.ffns[block] != "moe":
                fail(f"expert raw layer {raw} maps to non-MoE block {block}")
            routed_sublayers.add(raw)
            if skip_mtp:
                pass
        else:
            if skip_mtp:
                continue
            mtp_layers.add(raw)
            block = 0
        for matrix, expected_shape, expected_scale_shape in (
            ("w1", (4096, 384), (4096, 24)),
            ("w2", (768, 2048), (768, 128)),
        ):
            weight_name = parts[f"{matrix}_weight"]
            scale_name = parts[f"{matrix}_weight_scale"]
            weight_info = tensors[weight_name]
            scale_info = tensors[scale_name]
            if weight_info.dtype != "U8" or scale_info.dtype != "U8":
                fail(f"expert {weight_name} is not U8 + U8 scales")
            if tuple(weight_info.shape) != expected_shape:
                fail(f"unexpected {matrix} shape for {weight_name}: {weight_info.shape} != {expected_shape}")
            if tuple(scale_info.shape) != expected_scale_shape:
                fail(f"unexpected {matrix} scale shape for {scale_name}: {scale_info.shape} != {expected_scale_shape}")
        expert_groups.append(
            ExpertGroup(
                kind=kind,
                raw_layer=raw,
                block=block,
                expert=expert,
                w1=parts["w1_weight"],
                w1_scale=parts["w1_weight_scale"],
                w2=parts["w2_weight"],
                w2_scale=parts["w2_weight_scale"],
            )
        )
    if len(routed_sublayers) != 28:
        fail(f"expected 28 routed-expert sublayers, found {sorted(routed_sublayers)}")
    if not skip_mtp and len(mtp_layers) != 1:
        fail(f"expected one MTP expert layer, found {sorted(mtp_layers)}")

    for raw in sorted(routed_sublayers):
        block = geometry.sublayer_to_block[raw]
        expert_blocks.append(ExpertBlock(block=block, raw_sublayer=raw, kind="routed"))
    expert_blocks.sort(key=lambda b: b.block)
    if [b.block for b in expert_blocks] != geometry.moe_blocks:
        fail("expert block map disagrees with the layer pattern")
    if not skip_mtp:
        for raw in sorted(mtp_layers):
            mtp_expert_blocks.append(
                ExpertBlock(
                    block=0,
                    raw_sublayer=raw,
                    kind="mtp",
                    file="mtp_experts.bin",
                    record_count=512,
                )
            )

    # Every expert key must appear exactly once per block.
    for block in geometry.moe_blocks:
        groups = [g for g in expert_groups if g.kind == "layers" and g.block == block]
        if len(groups) != 512:
            fail(f"MoE block {block} has {len(groups)} expert groups, expected 512")
        if sorted(g.expert for g in groups) != list(range(512)):
            fail(f"MoE block {block} expert IDs are not 0..511")
    mtp_groups = [g for g in expert_groups if g.kind == "mtp_layers"]
    if not skip_mtp:
        if len(mtp_groups) != 512:
            fail(f"MTP has {len(mtp_groups)} expert groups, expected 512")
        if sorted(g.expert for g in mtp_groups) != list(range(512)):
            fail("MTP expert IDs are not 0..511")

    expert_names = {name for group in expert_groups for name in (group.w1, group.w1_scale, group.w2, group.w2_scale)}
    active_expert_groups = expert_groups
    if skip_mtp:
        active_expert_groups = [g for g in expert_groups if g.kind == "layers"]

    tensor_plans: list[TensorPlan] = []
    source_bytes = 0
    for name in sorted(tensors):
        info = tensors[name]
        if name in expert_names:
            if skip_mtp and name.startswith("mtp_"):
                continue
            continue
        if name.endswith(".qscale_weight"):
            # Consumed by the paired weight, or deliberately omitted in fast.
            continue
        if skip_vision and is_vision_tensor(name):
            continue
        if skip_mtp and is_mtp_tensor(name):
            continue
        spec = split_spec_for(
            name,
            tuple(info.shape),
            geometry,
        )
        matched_qscale = qscale_weights.get(name)
        use_mxfp8 = profile == "parity" and matched_qscale is not None
        if use_mxfp8:
            output_dtype = "MXFP8"
            layout = "block32_interleaved"
        else:
            output_dtype = source_dtype_for(info)
            layout = "row_major"
        if output_dtype == "U8":
            fail(f"unexpected U8 tensor outside experts: {name}")
        if spec.dim is not None:
            if spec.dim >= len(info.shape):
                fail(f"split dimension outside shape for {name}")
            if info.shape[spec.dim] % RANKS != 0:
                fail(f"shape {info.shape} of {name} is not 4-way divisible on dimension {spec.dim}")
        if matched_qscale is not None:
            if len(info.shape) != 2:
                fail(f"qscaled weight {name} is not 2-D")
            qinfo = tensors[matched_qscale]
            weight_rows, weight_cols = info.shape
            qrows, qcols = qinfo.shape
            if qrows != weight_rows or weight_cols != qcols * 32:
                fail(f"qscale {matched_qscale} shape {qinfo.shape} does not match {name} shape {info.shape}")
            if qinfo.dtype != "F32":
                fail(f"qscale {matched_qscale} is not F32")
            if spec.dim is not None:
                qshape = qinfo.shape
                if spec.dim == 0:
                    if qshape[0] % RANKS != 0:
                        fail(f"qscale rows not divisible for {matched_qscale}")
                else:
                    if qshape[1] % RANKS != 0:
                        fail(f"qscale columns not divisible for {matched_qscale}")
            if use_mxfp8 and not (qcols * 32 == weight_cols):
                fail(f"qscale {matched_qscale} is not block-32")
        source_bytes += info.byte_length
        tensor_plans.append(
            TensorPlan(
                name=name,
                info=info,
                spec=spec,
                block=(
                    geometry.sublayer_to_block[int(name.split(".")[1])]
                    if name.startswith("layers.") and name.split(".")[1].isdigit()
                    else None
                ),
                component=component_for(name),
                paired_qscale=matched_qscale,
                output_dtype=output_dtype,
                layout=layout,
                use_mxfp8=use_mxfp8,
            )
        )

    # Build the records once for all four ranks so both plan and conversion
    # derive their byte sizes from the same code path.
    for plan in tensor_plans:
        shape = tuple(plan.info.shape)
        shard = shard_shape(shape, plan.spec.dim)
        if plan.use_mxfp8:
            length = quant_output_bytes(shard)
        else:
            length = output_bytes(shard, plan.output_dtype)
        for rank in range(RANKS):
            if plan.spec.replicated:
                source_range = None
                shard_start = 0
            else:
                dim_size = shape[plan.spec.dim]  # type: ignore[index]
                width = dim_size // RANKS
                shard_start = rank * width
                source_range = (shard_start, shard_start + width)
            plan.records.append(
                ShardRecord(
                    name=plan.name,
                    source_name=plan.name,
                    block=plan.block,
                    component=plan.component,
                    source_shape=shape,
                    shape=shard,
                    split_dim=plan.spec.dim,
                    source_range=source_range,
                    replicated=plan.spec.replicated,
                    source_dtype=plan.info.dtype,
                    output_dtype=plan.output_dtype,
                    layout=plan.layout,
                    byte_length=length,
                    quant=(
                        {
                            "weight": "FP8_E4M3",
                            "scale": "E8M0",
                            "group_size": 32,
                        }
                        if plan.use_mxfp8
                        else None
                    ),
                )
            )

    ignored_qscales = []
    for qname in sorted(qscales):
        weight = qname.removesuffix("qscale_weight") + "weight"
        if skip_mtp and is_mtp_tensor(weight):
            ignored_qscales.append(qname)
        elif skip_vision and is_vision_tensor(weight):
            ignored_qscales.append(qname)
        elif profile == "fast":
            ignored_qscales.append(qname)
    return Plan(
        source=source,
        geometry=geometry,
        profile=profile,
        skip_vision=skip_vision,
        skip_mtp=skip_mtp,
        tensors=tensor_plans,
        expert_groups=active_expert_groups,
        expert_blocks=expert_blocks,
        mtp_expert_blocks=mtp_expert_blocks,
        qscale_weights=qscale_weights,
        ignored_qscales=ignored_qscales,
        source_bytes=source_bytes,
    )


if __name__ == "__main__":
    raise SystemExit(main())
