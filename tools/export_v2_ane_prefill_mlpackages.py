#!/usr/bin/env python3
"""Offline ANE `.mlpackage` / CoreML 1x1-convolution weight exporter for TTDD v2 (`V2-M5.2`).

Reads and validates a packed `V2NodeManifest` (`manifest_v2.json`) and `trunk_v2.bin` from a
node package directory (`models/mistral5nano-v2/node<1..4>`), dequantizes every target `Q8_G32`
trunk linear projection back to IEEE 754 `Float16` `[outChannels, inChannels, 1, 1]` `1x1`
convolution weights matching `V2ANEPrefillHelper.ProjectionSpec`:
  - `inputName = "hidden"`, static FP16 shape `[1, inChannels, 1, 512]`
  - `outputName = "output"`, static FP16 shape `[1, outChannels, 1, 512]`

Verification & Emission:
  1. Strictly validates `manifest_v2.json` schema, `trunk_v2.bin` size/SHA-256 (unless
     `--skip-trunk-sha256` is explicitly requested), 256-byte tensor alignment, `Q8_G32` planar
     byte geometry (`qs` + `Float16` scales), finiteness, and exact FP16-vs-`Q8_G32` cosine
     similarity (`>= 0.9999`, default hard floor).
  2. When `coremltools` is available, converts a static FP16 MIL `conv` (`1x1`) program into
     `<output-dir>/<modelName>.mlpackage`.
  3. When `coremltools` is absent (for example on lightweight node Python installs), emits a
     self-contained, deterministic `.mlpackage` bundle (`Manifest.json` + `Data/com.apple.CoreML/`
     `weights/weight.bin` + CoreML NeuralNetwork / MIL protobuf `model.mlmodel` spec) whose binary
     `model.mlmodel` is directly compilable by `MLModel.compileModel(at:)` inside
     `tools/compile_v2_ane_prefill_chunks.swift` into `<modelName>.mlmodelc`!
  4. Always writes a deterministic `ane_export_manifest.json` recording SHA-256 digests, tensor
     offsets, static I/O shapes, and exact FP16-vs-`Q8_G32` cosine similarities.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import uuid
from typing import Any, Callable, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - stdlib fallback covered in tests too
    np = None  # type: ignore[assignment]

try:
    import coremltools as ct  # type: ignore[import-not-found]
    from coremltools.converters.mil.mil import Builder as mb, types as mil_types  # type: ignore[import-not-found]
except ModuleNotFoundError:
    ct = None  # type: ignore[assignment]
    mb = None  # type: ignore[assignment]
    mil_types = None  # type: ignore[assignment]


FIXED_TOKENS = 512
Q8_GROUP_SIZE = 32
TENSOR_ALIGN = 256
PAGE_SIZE = 16_384
INPUT_FEATURE_NAME = "hidden"
OUTPUT_FEATURE_NAME = "output"
DEFAULT_MIN_FP16_COSINE = 0.9999
TOTAL_TARGET_BLOCKS = 40

# Exact 40-block Mistral 5 Nano (`NemoChonk`) topology matching `V2MacroBlockExecutor.canonical40BlockTopology()`.
DENSE_BLOCKS = frozenset({0, 1, 38, 39})
NO_FFN_BLOCKS = frozenset({2, 6, 11, 16, 21, 26, 31, 35})
SPARSE_BLOCKS = frozenset({3, 7, 12, 17, 22, 27, 32, 36})

# Supported V2-M5.2 Q8_G32 trunk linear projection kinds and their canonical tensor suffixes.
# Note: `layers.<L>.*` uses sublayer indices (`mixerLayer` for attention, `ffnLayer` for FFN/MoE).
ATTENTION_PROJECTION_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("wq", "attention.wq.weight"),
    ("wk", "attention.wk.weight"),
    ("wv", "attention.wv.weight"),
    ("wo_gate", "attention.wo_gate.weight"),
    ("wo", "attention.wo.weight"),
)

FFN_PROJECTION_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("dense.w1", "ffn.ffn.w1.weight"),
    ("dense.w2", "ffn.ffn.w2.weight"),
    ("routed_expert_down_proj", "routed_expert_down_proj.weight"),
    ("shared_experts.w1", "shared_experts.w1.weight"),
    ("shared_experts.w2", "shared_experts.w2.weight"),
    ("routed_expert_up_proj", "routed_expert_up_proj.weight"),
)

ALL_PROJECTION_KINDS: tuple[str, ...] = tuple(
    k for k, _ in (ATTENTION_PROJECTION_SUFFIXES + FFN_PROJECTION_SUFFIXES)
)


class ExportValidationError(ValueError):
    """Raised when V2 manifest/trunk validation or cosine verification fails closed."""


@dataclasses.dataclass(frozen=True)
class BlockTopologyEntry:
    block_index: int
    mixer: str          # "gdp" or "sparseMQA"
    ffn: str            # "dense", "moe", or "none"
    mixer_layer: int
    ffn_layer: int | None


@dataclasses.dataclass(frozen=True)
class ProjectionCandidate:
    block_index: int
    sublayer_index: int
    projection_kind: str
    tensor_name: str
    model_name: str
    out_channels: int
    in_channels: int
    qs_offset: int
    scales_offset: int
    byte_count: int

    @property
    def input_shape(self) -> list[int]:
        return [1, self.in_channels, 1, FIXED_TOKENS]

    @property
    def output_shape(self) -> list[int]:
        return [1, self.out_channels, 1, FIXED_TOKENS]

    @property
    def weight_shape(self) -> list[int]:
        return [self.out_channels, self.in_channels, 1, 1]


def canonical_40_block_topology() -> list[BlockTopologyEntry]:
    """Reproduces `V2MacroBlockExecutor.canonical40BlockTopology()` bit-for-bit."""
    entries: list[BlockTopologyEntry] = []
    sub_cursor = 0
    for block_idx in range(TOTAL_TARGET_BLOCKS):
        mixer = "sparseMQA" if block_idx in SPARSE_BLOCKS else "gdp"
        if block_idx in DENSE_BLOCKS:
            ffn = "dense"
        elif block_idx in NO_FFN_BLOCKS:
            ffn = "none"
        else:
            ffn = "moe"

        mixer_layer = sub_cursor
        if ffn == "none":
            ffn_layer = None
            sub_cursor += 1
        elif ffn == "moe":
            ffn_layer = mixer_layer
            sub_cursor += 2
        else:
            ffn_layer = mixer_layer + 1
            sub_cursor += 2

        entries.append(
            BlockTopologyEntry(
                block_index=block_idx,
                mixer=mixer,
                ffn=ffn,
                mixer_layer=mixer_layer,
                ffn_layer=ffn_layer,
            )
        )
    if sub_cursor != 72:
        raise AssertionError(f"expected 72 sublayers, got {sub_cursor}")
    return entries


def parse_block_selection(spec: str, available_blocks: Sequence[int] | None = None) -> list[int]:
    """Parses `--blocks all` or a comma-separated list/ranges (`0,1,3-5`) into sorted unique blocks."""
    cleaned = spec.strip()
    if not cleaned:
        raise ExportValidationError("--blocks cannot be empty")
    allowed = set(range(TOTAL_TARGET_BLOCKS)) if available_blocks is None else set(available_blocks)
    if cleaned.lower() == "all":
        return sorted(allowed)

    selected: set[int] = set()
    for token in cleaned.split(","):
        part = token.strip()
        if not part:
            raise ExportValidationError(f"empty token in --blocks={spec!r}")
        if "-" in part:
            pieces = part.split("-", 1)
            try:
                lo = int(pieces[0].strip())
                hi = int(pieces[1].strip())
            except ValueError as exc:
                raise ExportValidationError(f"invalid block range {part!r} in --blocks") from exc
            if lo > hi:
                raise ExportValidationError(f"descending block range {part!r} in --blocks")
            for b in range(lo, hi + 1):
                if not (0 <= b < TOTAL_TARGET_BLOCKS):
                    raise ExportValidationError(f"block index {b} outside 0..39")
                selected.add(b)
        else:
            try:
                b = int(part)
            except ValueError as exc:
                raise ExportValidationError(f"invalid block index {part!r} in --blocks") from exc
            if not (0 <= b < TOTAL_TARGET_BLOCKS):
                raise ExportValidationError(f"block index {b} outside 0..39")
            selected.add(b)
    return sorted(selected)


def sanitize_projection_slug(kind: str) -> str:
    return kind.replace(".", "_")


def make_model_name(block_index: int, projection_kind: str) -> str:
    return f"block{block_index:02d}_{sanitize_projection_slug(projection_kind)}"


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory_deterministic(directory: Path) -> str:
    """Computes a canonical SHA-256 over relative POSIX paths and file contents inside a bundle."""
    digest = hashlib.sha256()
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    for file_path in files:
        rel = file_path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(struct.pack("<I", len(rel)))
        digest.update(rel)
        size = file_path.stat().st_size
        digest.update(struct.pack("<Q", size))
        with file_path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def load_and_validate_node_manifest(
    node_dir: Path,
    verify_trunk_sha256: bool = True,
) -> tuple[dict[str, Any], Path, int]:
    """Validates `manifest_v2.json` and `trunk_v2.bin` on disk, returning `(manifest, trunk_path, trunk_size)`."""
    if not node_dir.is_dir():
        raise ExportValidationError(f"node directory does not exist: {node_dir}")
    manifest_path = node_dir / "manifest_v2.json"
    trunk_path = node_dir / "trunk_v2.bin"
    if not manifest_path.is_file():
        raise ExportValidationError(f"missing manifest_v2.json in {node_dir}")
    if not trunk_path.is_file():
        raise ExportValidationError(f"missing trunk_v2.bin in {node_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportValidationError(f"invalid JSON in {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ExportValidationError("manifest_v2.json top-level value must be an object")
    if manifest.get("schemaVersion") != 1:
        raise ExportValidationError(
            f"unsupported manifest_v2.json schemaVersion={manifest.get('schemaVersion')!r} (expected 1)"
        )
    rank = manifest.get("rank")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank not in range(4):
        raise ExportValidationError(f"invalid rank {rank!r} in manifest_v2.json (expected 0..3)")
    expected_node_name = f"node{rank + 1}"
    if manifest.get("nodeName") != expected_node_name:
        raise ExportValidationError(
            f"manifest nodeName {manifest.get('nodeName')!r} != expected {expected_node_name!r}"
        )
    source_digest = manifest.get("sourceManifestDigest")
    if not isinstance(source_digest, str) or not source_digest:
        raise ExportValidationError("manifest sourceManifestDigest must be a non-empty string")

    trunk_raw = manifest.get("trunkRawBytes")
    trunk_aligned = manifest.get("trunkAlignedBytes")
    if (
        not isinstance(trunk_raw, int)
        or not isinstance(trunk_aligned, int)
        or trunk_raw <= 0
        or trunk_raw > trunk_aligned
    ):
        raise ExportValidationError(
            f"invalid trunk byte counts ({trunk_raw!r}, {trunk_aligned!r}) in manifest_v2.json"
        )

    trunk_size = trunk_path.stat().st_size
    if trunk_size < trunk_aligned:
        raise ExportValidationError(
            f"trunk_v2.bin size ({trunk_size} B) is smaller than trunkAlignedBytes ({trunk_aligned} B)"
        )

    files = manifest.get("files")
    if not isinstance(files, list):
        raise ExportValidationError("manifest_v2.json 'files' must be a list")
    trunk_entry = None
    for entry in files:
        if isinstance(entry, dict) and entry.get("name") == "trunk_v2.bin":
            if trunk_entry is not None:
                raise ExportValidationError("duplicate trunk_v2.bin entry in manifest_v2.json")
            trunk_entry = entry
    if trunk_entry is None:
        raise ExportValidationError("manifest_v2.json 'files' is missing trunk_v2.bin")

    expected_trunk_bytes = trunk_entry.get("byteCount")
    expected_sha = trunk_entry.get("sha256")
    if not isinstance(expected_trunk_bytes, int) or expected_trunk_bytes != trunk_size:
        raise ExportValidationError(
            f"trunk_v2.bin size mismatch: manifest={expected_trunk_bytes!r} vs disk={trunk_size}"
        )
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ExportValidationError("trunk_v2.bin sha256 in manifest_v2.json must be 64 hex chars")
    try:
        bytes.fromhex(expected_sha)
    except ValueError as exc:
        raise ExportValidationError("trunk_v2.bin sha256 in manifest_v2.json is not valid hex") from exc

    if verify_trunk_sha256:
        actual_sha = sha256_file(trunk_path)
        if actual_sha.lower() != expected_sha.lower():
            raise ExportValidationError(
                f"trunk_v2.bin SHA-256 mismatch: expected {expected_sha.lower()}, got {actual_sha.lower()}"
            )

    tensors = manifest.get("trunkTensors")
    if not isinstance(tensors, list) or not tensors:
        raise ExportValidationError("manifest_v2.json 'trunkTensors' must be a non-empty list")

    seen_names: set[str] = set()
    for rec in tensors:
        if not isinstance(rec, dict):
            raise ExportValidationError("trunkTensors entry must be an object")
        name = rec.get("name")
        fmt = rec.get("format")
        shape = rec.get("shape")
        offset = rec.get("offset")
        byte_count = rec.get("byteCount")
        if not isinstance(name, str) or not name:
            raise ExportValidationError("trunkTensors record missing name")
        if name in seen_names:
            raise ExportValidationError(f"duplicate trunk tensor {name!r} in manifest_v2.json")
        seen_names.add(name)
        if fmt not in {"Q8_G32", "BF16", "F32"}:
            raise ExportValidationError(f"tensor {name!r} has unsupported format {fmt!r}")
        if not isinstance(shape, list) or not shape or any(not isinstance(d, int) or d <= 0 for d in shape):
            raise ExportValidationError(f"tensor {name!r} has invalid shape {shape!r}")
        if not isinstance(offset, int) or offset < 0 or offset % TENSOR_ALIGN != 0:
            raise ExportValidationError(
                f"tensor {name!r} offset {offset!r} is negative or not {TENSOR_ALIGN}-byte aligned"
            )
        if not isinstance(byte_count, int) or byte_count <= 0 or offset + byte_count > trunk_size:
            raise ExportValidationError(
                f"tensor {name!r} extent [{offset}, {int(offset) + int(byte_count) if isinstance(byte_count, int) else '?'}] exceeds trunk_v2.bin ({trunk_size} B)"
            )
        if fmt == "Q8_G32":
            if len(shape) != 2 or shape[1] % Q8_GROUP_SIZE != 0:
                raise ExportValidationError(
                    f"Q8_G32 tensor {name!r} must be 2-D with cols % 32 == 0, got {shape!r}"
                )
            rows, cols = shape
            qs_bytes = rows * cols
            scale_bytes = rows * (cols // Q8_GROUP_SIZE) * 2
            if byte_count != qs_bytes + scale_bytes:
                raise ExportValidationError(
                    f"Q8_G32 tensor {name!r} byteCount {byte_count} != expected {qs_bytes + scale_bytes}"
                )
            q8_scales_off = rec.get("q8ScalesOffset")
            if q8_scales_off is not None and q8_scales_off != offset + qs_bytes:
                raise ExportValidationError(
                    f"Q8_G32 tensor {name!r} q8ScalesOffset {q8_scales_off} != {offset + qs_bytes}"
                )

    return manifest, trunk_path, trunk_size


def discover_block_projections(
    manifest: dict[str, Any],
    selected_blocks: Sequence[int],
) -> list[ProjectionCandidate]:
    """Discovers all requested `V2-M5.2` `Q8_G32` trunk linear projections in deterministic block/stage order."""
    records_by_name: dict[str, dict[str, Any]] = {
        rec["name"]: rec for rec in manifest["trunkTensors"]
    }
    topology = {entry.block_index: entry for entry in canonical_40_block_topology()}

    candidates: list[ProjectionCandidate] = []
    for block_idx in selected_blocks:
        if block_idx not in topology:
            raise ExportValidationError(f"unsupported block index {block_idx}")
        blk = topology[block_idx]

        # 1. Mixer / Attention linear projections (`layers.<mixerLayer>.attention.*`)
        for kind, suffix in ATTENTION_PROJECTION_SUFFIXES:
            tensor_name = f"layers.{blk.mixer_layer}.{suffix}"
            rec = records_by_name.get(tensor_name)
            if rec is None:
                continue
            if rec["format"] != "Q8_G32":
                raise ExportValidationError(
                    f"expected {tensor_name!r} to be Q8_G32, found {rec['format']!r}"
                )
            rows, cols = rec["shape"]
            qs_off = int(rec["offset"])
            candidates.append(
                ProjectionCandidate(
                    block_index=block_idx,
                    sublayer_index=blk.mixer_layer,
                    projection_kind=kind,
                    tensor_name=tensor_name,
                    model_name=make_model_name(block_idx, kind),
                    out_channels=int(rows),
                    in_channels=int(cols),
                    qs_offset=qs_off,
                    scales_offset=qs_off + int(rows) * int(cols),
                    byte_count=int(rec["byteCount"]),
                )
            )

        # 2. FFN / Shortcut-MoE linear projections (`layers.<ffnLayer>.*`)
        if blk.ffn_layer is not None:
            for kind, suffix in FFN_PROJECTION_SUFFIXES:
                tensor_name = f"layers.{blk.ffn_layer}.{suffix}"
                rec = records_by_name.get(tensor_name)
                if rec is None:
                    continue
                if rec["format"] != "Q8_G32":
                    raise ExportValidationError(
                        f"expected {tensor_name!r} to be Q8_G32, found {rec['format']!r}"
                    )
                rows, cols = rec["shape"]
                qs_off = int(rec["offset"])
                candidates.append(
                    ProjectionCandidate(
                        block_index=block_idx,
                        sublayer_index=blk.ffn_layer,
                        projection_kind=kind,
                        tensor_name=tensor_name,
                        model_name=make_model_name(block_idx, kind),
                        out_channels=int(rows),
                        in_channels=int(cols),
                        qs_offset=qs_off,
                        scales_offset=qs_off + int(rows) * int(cols),
                        byte_count=int(rec["byteCount"]),
                    )
                )

    if not candidates:
        raise ExportValidationError(
            f"no matching Q8_G32 trunk linear projections found for blocks {list(selected_blocks)}"
        )
    return candidates


def dequantize_q8_g32_to_fp16_and_verify(
    raw_bytes: bytes | memoryview,
    rows: int,
    cols: int,
    min_cosine: float = DEFAULT_MIN_FP16_COSINE,
    force_pure_python: bool = False,
) -> tuple[bytes, float, float]:
    """Dequantizes planar `Q8_G32` (`Int8[rows*cols]` + `Float16[rows*(cols/32)]`) to IEEE FP16 bytes.

    Matches `Q8G32Codec.dequantizePlanarReference` (`Float(q) * Float(Float16(scale))`), converts
    each weight to IEEE 754 binary16 `[outChannels, inChannels, 1, 1]` (row-major contiguous),
    verifies every scale and FP16 value is finite, and computes exact double-accumulated cosine
    similarity and max absolute error between FP32-dequantized `Q8_G32` and the rounded FP16 tensor.
    """
    if rows <= 0 or cols <= 0 or cols % Q8_GROUP_SIZE != 0:
        raise ExportValidationError(f"invalid Q8_G32 matrix dimensions [{rows}, {cols}]")
    qs_bytes_len = rows * cols
    groups = rows * (cols // Q8_GROUP_SIZE)
    expected_len = qs_bytes_len + groups * 2
    if len(raw_bytes) != expected_len:
        raise ExportValidationError(
            f"Q8_G32 slice length mismatch: got {len(raw_bytes)} B, expected {expected_len} B"
        )

    view = memoryview(raw_bytes)
    qs_slice = view[:qs_bytes_len]
    sc_slice = view[qs_bytes_len:]

    if np is not None and not force_pure_python:
        qs_i8 = np.frombuffer(qs_slice, dtype=np.int8).reshape(groups, Q8_GROUP_SIZE)
        scales_f16 = np.frombuffer(sc_slice, dtype="<f2")
        if not bool(np.isfinite(scales_f16).all()):
            raise ExportValidationError("non-finite Float16 group scale in Q8_G32 tensor")
        deq_f32 = qs_i8.astype(np.float32) * scales_f16.astype(np.float32)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            weights_f16 = deq_f32.astype("<f2")
        if not bool(np.isfinite(weights_f16).all()):
            raise ExportValidationError("dequantized Q8_G32 weights overflowed IEEE Float16 range")

        ref_f64 = deq_f32.reshape(-1).astype(np.float64)
        cand_f64 = weights_f16.reshape(-1).astype(np.float64)
        norm_ref = float(np.dot(ref_f64, ref_f64))
        norm_cand = float(np.dot(cand_f64, cand_f64))
        if norm_ref == 0.0 and norm_cand == 0.0:
            cosine = 1.0
        elif norm_ref == 0.0 or norm_cand == 0.0:
            cosine = 0.0
        else:
            cosine = float(np.dot(ref_f64, cand_f64) / math.sqrt(norm_ref * norm_cand))
        max_abs_diff = float(np.max(np.abs(ref_f64 - cand_f64))) if ref_f64.size else 0.0
        fp16_bytes = weights_f16.reshape(rows, cols, 1, 1).tobytes(order="C")
    else:
        qs_vals = struct.unpack(f"<{qs_bytes_len}b", qs_slice)
        sc_vals = struct.unpack(f"<{groups}e", sc_slice)
        out_f16: list[float] = [0.0] * qs_bytes_len
        dot = 0.0
        norm_ref = 0.0
        norm_cand = 0.0
        max_abs_diff = 0.0
        for g in range(groups):
            s = sc_vals[g]
            if not math.isfinite(s):
                raise ExportValidationError("non-finite Float16 group scale in Q8_G32 tensor")
            base = g * Q8_GROUP_SIZE
            for i in range(Q8_GROUP_SIZE):
                ref_val = float(qs_vals[base + i]) * float(s)
                try:
                    packed = struct.pack("<e", ref_val)
                except OverflowError as exc:
                    raise ExportValidationError(
                        "dequantized Q8_G32 weight overflowed IEEE Float16 range"
                    ) from exc
                cand_val = struct.unpack("<e", packed)[0]
                if not math.isfinite(cand_val):
                    raise ExportValidationError(
                        "dequantized Q8_G32 weight overflowed IEEE Float16 range"
                    )
                out_f16[base + i] = cand_val
                dot += ref_val * cand_val
                norm_ref += ref_val * ref_val
                norm_cand += cand_val * cand_val
                diff = abs(ref_val - cand_val)
                if diff > max_abs_diff:
                    max_abs_diff = diff
        if norm_ref == 0.0 and norm_cand == 0.0:
            cosine = 1.0
        elif norm_ref == 0.0 or norm_cand == 0.0:
            cosine = 0.0
        else:
            cosine = dot / math.sqrt(norm_ref * norm_cand)
        fp16_bytes = struct.pack(f"<{qs_bytes_len}e", *out_f16)

    if not math.isfinite(cosine) or cosine < min_cosine:
        raise ExportValidationError(
            f"FP16 vs Q8_G32 cosine {cosine:.8f} fell below required floor {min_cosine:.6f}"
        )
    return fp16_bytes, cosine, max_abs_diff


# ---------------------------------------------------------------------------
# Minimal Deterministic CoreML Protobuf + `.mlpackage` Emitter (Zero External Deps)
# ---------------------------------------------------------------------------
# CoreML `Model.proto` / `FeatureTypes.proto` / `NeuralNetwork.proto` wire tags:
#   Model:
#     1: int32 specificationVersion (= 4 for iOS 13 / macOS 10.15 FP16 NeuralNetwork)
#     2: ModelDescription description
#     500: NeuralNetwork neuralNetwork
#   ModelDescription:
#     1: repeated FeatureDescription input
#     10: repeated FeatureDescription output
#     100: Metadata metadata
#   FeatureDescription:
#     1: string name
#     3: FeatureType type
#   FeatureType:
#     5: ArrayFeatureType multiArrayType
#   ArrayFeatureType:
#     1: repeated int64 shape
#     2: ArrayDataType dataType (FLOAT16 = 65552)
#   Metadata:
#     1: string shortDescription
#     100: map<string, string> userDefined (Entry: 1=key, 2=value)
#   NeuralNetwork:
#     1: repeated NeuralNetworkLayer layers
#   NeuralNetworkLayer:
#     1: string name
#     2: repeated string input
#     3: repeated string output
#     104: ConvolutionLayerParams convolution
#   ConvolutionLayerParams:
#     1: uint64 outputChannels
#     2: uint64 kernelChannels
#     3: uint64 nGroups (= 1)
#     4: repeated uint64 kernelSize ([1, 1])
#     5: repeated uint64 stride ([1, 1])
#     6: repeated uint64 dilationFactor ([1, 1])
#     50: ValidPadding valid (empty message)
#     20: bool isDeconvolution (= false, default omitted)
#     21: bool hasBias (= false, default omitted)
#     30: WeightParams weights
#   WeightParams:
#     3: bytes float16Value

ARRAY_DATA_TYPE_FLOAT16 = 65552
COREML_SPEC_VERSION_FP16_NN = 4


def _pb_varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            out.append(bits | 0x80)
        else:
            out.append(bits)
            break
    return bytes(out)


def _pb_tag(field_number: int, wire_type: int) -> bytes:
    return _pb_varint((field_number << 3) | wire_type)


def _pb_uint_field(field_number: int, value: int) -> bytes:
    return _pb_tag(field_number, 0) + _pb_varint(value)


def _pb_bytes_field(field_number: int, payload: bytes) -> bytes:
    return _pb_tag(field_number, 2) + _pb_varint(len(payload)) + payload


def _pb_str_field(field_number: int, text: str) -> bytes:
    return _pb_bytes_field(field_number, text.encode("utf-8"))


def _pb_packed_uints(field_number: int, values: Sequence[int]) -> bytes:
    packed = b"".join(_pb_varint(v) for v in values)
    return _pb_bytes_field(field_number, packed)


def _build_array_feature_description(name: str, shape_4d: Sequence[int]) -> bytes:
    if len(shape_4d) != 4:
        raise ValueError(f"expected 4D static shape, got {shape_4d}")
    array_type = (
        _pb_packed_uints(1, shape_4d)
        + _pb_uint_field(2, ARRAY_DATA_TYPE_FLOAT16)
    )
    feature_type = _pb_bytes_field(5, array_type)
    return _pb_str_field(1, name) + _pb_bytes_field(3, feature_type)


def build_coreml_conv1x1_fp16_mlmodel_bytes(
    in_channels: int,
    out_channels: int,
    fp16_weight_bytes: bytes,
    user_metadata: dict[str, str],
    short_description: str,
    input_name: str = INPUT_FEATURE_NAME,
    output_name: str = OUTPUT_FEATURE_NAME,
) -> bytes:
    """Serializes a valid CoreML `Model` protobuf for a static `[1, C, 1, 512]` FP16 1x1 conv."""
    expected_bytes = out_channels * in_channels * 2
    if len(fp16_weight_bytes) != expected_bytes:
        raise ValueError(
            f"FP16 weight byte count {len(fp16_weight_bytes)} != expected {expected_bytes}"
        )

    input_desc = _build_array_feature_description(input_name, [1, in_channels, 1, FIXED_TOKENS])
    output_desc = _build_array_feature_description(output_name, [1, out_channels, 1, FIXED_TOKENS])

    meta_parts = [_pb_str_field(1, short_description)]
    for key in sorted(user_metadata):
        entry = _pb_str_field(1, key) + _pb_str_field(2, user_metadata[key])
        meta_parts.append(_pb_bytes_field(100, entry))
    metadata_msg = b"".join(meta_parts)

    model_desc = (
        _pb_bytes_field(1, input_desc)
        + _pb_bytes_field(10, output_desc)
        + _pb_bytes_field(100, metadata_msg)
    )

    weights_msg = _pb_bytes_field(3, fp16_weight_bytes)
    conv_params = (
        _pb_uint_field(1, out_channels)
        + _pb_uint_field(2, in_channels)
        + _pb_uint_field(3, 1)  # nGroups = 1
        + _pb_packed_uints(4, [1, 1])  # kernelSize = [1, 1]
        + _pb_packed_uints(5, [1, 1])  # stride = [1, 1]
        + _pb_packed_uints(6, [1, 1])  # dilationFactor = [1, 1]
        + _pb_bytes_field(30, weights_msg)
        + _pb_bytes_field(50, b"")  # ValidPadding {}
    )
    conv_layer = (
        _pb_str_field(1, "conv1x1_fp16")
        + _pb_str_field(2, input_name)
        + _pb_str_field(3, output_name)
        + _pb_bytes_field(104, conv_params)
    )
    nn_msg = _pb_bytes_field(1, conv_layer)

    return (
        _pb_uint_field(1, COREML_SPEC_VERSION_FP16_NN)
        + _pb_bytes_field(2, model_desc)
        + _pb_bytes_field(500, nn_msg)
    )


def build_mil_text_spec(
    in_channels: int,
    out_channels: int,
    input_name: str = INPUT_FEATURE_NAME,
    output_name: str = OUTPUT_FEATURE_NAME,
) -> str:
    """Builds a deterministic human-readable MIL 1x1 conv program specification."""
    return (
        'program(1.0)\n'
        '[buildInfo = dict<string, string>({{"coremlc-version", "3505.4.1"}})]\n'
        '{\n'
        f'    func main<ios16>(tensor<fp16, [1, {in_channels}, 1, {FIXED_TOKENS}]> {input_name}) {{\n'
        f'        tensor<fp16, [{out_channels}, {in_channels}, 1, 1]> W = const()[name = string("W"), '
        f'val = tensor<fp16, [{out_channels}, {in_channels}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(64)))];\n'
        '        string pad_type = const()[name = string("pad_type"), val = string("valid")];\n'
        '        tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];\n'
        '        tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n'
        '        tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];\n'
        '        int32 groups = const()[name = string("groups"), val = int32(1)];\n'
        f'        tensor<fp16, [1, {out_channels}, 1, {FIXED_TOKENS}]> {output_name} = conv('
        f'dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = W, x = {input_name})'
        f'[name = string("{output_name}")];\n'
        f'    }} -> ({output_name});\n'
        '}\n'
    )


def build_mil_weight_blob(fp16_weight_bytes: bytes) -> bytes:
    """Builds a 128-byte CoreML MIL `BLOBFILE` weight container (`offset = 64` -> 64B blob header + payload)."""
    # Standard CoreML weight.bin header:
    #   0..64:  file header (count=1, version=2)
    #   64..128: chunk metadata (magic=0xDEADBEEF, dtype=1 (FP16), size=len, data_offset=128)
    file_header = struct.pack("<II56x", 1, 2)
    chunk_header = struct.pack("<IIQQ40x", 0xDEADBEEF, 1, len(fp16_weight_bytes), 128)
    return file_header + chunk_header + fp16_weight_bytes


def _deterministic_uuid(seed_label: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"ttdd.v2.ane.{seed_label}")).upper()


def write_fallback_mlpackage(
    package_path: Path,
    candidate: ProjectionCandidate,
    fp16_weight_bytes: bytes,
    user_metadata: dict[str, str],
) -> None:
    """Writes a self-contained, deterministic `.mlpackage` bundle without `coremltools`."""
    if package_path.exists():
        raise ExportValidationError(f"refusing to overwrite existing package {package_path}")

    data_dir = package_path / "Data" / "com.apple.CoreML"
    weights_dir = data_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=False)

    short_desc = (
        f"TTDD v2 ANE prefill 1x1 FP16 projection {candidate.model_name} "
        f"({candidate.tensor_name}, [{candidate.out_channels}, {candidate.in_channels}])"
    )
    mlmodel_bytes = build_coreml_conv1x1_fp16_mlmodel_bytes(
        in_channels=candidate.in_channels,
        out_channels=candidate.out_channels,
        fp16_weight_bytes=fp16_weight_bytes,
        user_metadata=user_metadata,
        short_description=short_desc,
    )
    (data_dir / "model.mlmodel").write_bytes(mlmodel_bytes)
    (data_dir / "model.mil").write_text(
        build_mil_text_spec(
            in_channels=candidate.in_channels,
            out_channels=candidate.out_channels,
        ),
        encoding="utf-8",
    )
    (weights_dir / "weight.bin").write_bytes(build_mil_weight_blob(fp16_weight_bytes))

    model_id = _deterministic_uuid(f"{user_metadata.get('ttdd.sourceManifestDigest', '')}:{candidate.model_name}:model")
    weights_id = _deterministic_uuid(f"{user_metadata.get('ttdd.sourceManifestDigest', '')}:{candidate.model_name}:weights")
    mil_id = _deterministic_uuid(f"{user_metadata.get('ttdd.sourceManifestDigest', '')}:{candidate.model_name}:mil")

    pkg_manifest = {
        "fileFormatVersion": "1.0.0",
        "itemInfoEntries": {
            model_id: {
                "author": "com.apple.CoreML",
                "description": "CoreML Model Specification",
                "name": "model.mlmodel",
                "path": "com.apple.CoreML/model.mlmodel",
            },
            mil_id: {
                "author": "com.apple.CoreML",
                "description": "CoreML MIL Program",
                "name": "model.mil",
                "path": "com.apple.CoreML/model.mil",
            },
            weights_id: {
                "author": "com.apple.CoreML",
                "description": "CoreML Model Weights",
                "name": "weights",
                "path": "com.apple.CoreML/weights",
            },
        },
        "rootModelIdentifier": model_id,
    }
    (package_path / "Manifest.json").write_text(
        json.dumps(pkg_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_coremltools_mlpackage(
    package_path: Path,
    candidate: ProjectionCandidate,
    fp16_weight_bytes: bytes,
    user_metadata: dict[str, str],
) -> None:
    """Converts a static `[1, C_in, 1, 512]` FP16 1x1 conv MIL program via `coremltools`."""
    if ct is None or mb is None or mil_types is None or np is None:
        raise RuntimeError("coremltools/numpy are not installed")
    if package_path.exists():
        raise ExportValidationError(f"refusing to overwrite existing package {package_path}")

    weight_np = (
        np.frombuffer(fp16_weight_bytes, dtype="<f2")
        .reshape(candidate.out_channels, candidate.in_channels, 1, 1)
        .copy()
    )
    in_shape = (1, candidate.in_channels, 1, FIXED_TOKENS)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=in_shape, dtype=mil_types.fp16)],
        opset_version=ct.target.macOS13,
    )
    def conv_projection(hidden):
        return mb.conv(
            x=hidden,
            weight=weight_np,
            pad_type="valid",
            strides=[1, 1],
            dilations=[1, 1],
            groups=1,
            name=OUTPUT_FEATURE_NAME,
        )

    model = ct.convert(
        conv_projection,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
        outputs=[ct.TensorType(name=OUTPUT_FEATURE_NAME, dtype=np.float16)],
        skip_model_load=True,
    )
    model.short_description = (
        f"TTDD v2 ANE prefill 1x1 FP16 projection {candidate.model_name} ({candidate.tensor_name})"
    )
    model.user_defined_metadata.update(user_metadata)
    package_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(package_path))


def export_node_ane_mlpackages(
    node_dir: Path,
    output_dir: Path,
    blocks_spec: str = "all",
    dry_run: bool = False,
    min_cosine: float = DEFAULT_MIN_FP16_COSINE,
    verify_trunk_sha256: bool = True,
    backend: str = "auto",
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Validates `node_dir`, verifies `Q8_G32` -> FP16 cosines, and emits `.mlpackage` bundles + manifest."""
    if backend not in {"auto", "coremltools", "spec"}:
        raise ExportValidationError(f"unsupported backend {backend!r} (expected auto|coremltools|spec)")
    if backend == "coremltools" and (ct is None or np is None):
        raise ExportValidationError("backend='coremltools' requested, but coremltools/numpy is not installed")

    use_coremltools = (backend == "coremltools") or (backend == "auto" and ct is not None and np is not None)
    effective_backend = "coremltools" if use_coremltools else "self_contained_coreml_spec"

    manifest, trunk_path, trunk_size = load_and_validate_node_manifest(
        node_dir=node_dir,
        verify_trunk_sha256=verify_trunk_sha256,
    )
    selected_blocks = parse_block_selection(blocks_spec)
    candidates = discover_block_projections(manifest, selected_blocks)

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        for cand in candidates:
            pkg_dst = output_dir / f"{cand.model_name}.mlpackage"
            if pkg_dst.exists():
                raise ExportValidationError(
                    f"refusing to overwrite existing output bundle {pkg_dst}"
                )

    rank = int(manifest["rank"])
    node_name = str(manifest["nodeName"])
    source_digest = str(manifest["sourceManifestDigest"])
    trunk_sha256 = next(
        str(f["sha256"]).lower()
        for f in manifest["files"]
        if isinstance(f, dict) and f.get("name") == "trunk_v2.bin"
    )

    exported_records: list[dict[str, Any]] = []
    min_observed_cosine = 1.0
    max_observed_abs_diff = 0.0

    with trunk_path.open("rb") as trunk_file:
        for cand in candidates:
            trunk_file.seek(cand.qs_offset)
            raw = trunk_file.read(cand.byte_count)
            if len(raw) != cand.byte_count:
                raise ExportValidationError(
                    f"short read for {cand.tensor_name}: got {len(raw)} B, expected {cand.byte_count} B"
                )
            fp16_bytes, cosine, max_abs_diff = dequantize_q8_g32_to_fp16_and_verify(
                raw_bytes=raw,
                rows=cand.out_channels,
                cols=cand.in_channels,
                min_cosine=min_cosine,
            )
            min_observed_cosine = min(min_observed_cosine, cosine)
            max_observed_abs_diff = max(max_observed_abs_diff, max_abs_diff)
            weights_sha256 = hashlib.sha256(fp16_bytes).hexdigest()

            user_meta = {
                "ttdd.schema": "v2-m5.2",
                "ttdd.rank": str(rank),
                "ttdd.nodeName": node_name,
                "ttdd.sourceManifestDigest": source_digest,
                "ttdd.trunkSHA256": trunk_sha256,
                "ttdd.blockIndex": str(cand.block_index),
                "ttdd.sublayerIndex": str(cand.sublayer_index),
                "ttdd.projectionKind": cand.projection_kind,
                "ttdd.tensor": cand.tensor_name,
                "ttdd.inputChannels": str(cand.in_channels),
                "ttdd.outputChannels": str(cand.out_channels),
                "ttdd.fixedTokens": str(FIXED_TOKENS),
                "ttdd.weightsFP16SHA256": weights_sha256,
            }

            package_rel_name = f"{cand.model_name}.mlpackage"
            package_sha256: str | None = None
            if not dry_run:
                package_path = output_dir / package_rel_name
                if use_coremltools:
                    write_coremltools_mlpackage(package_path, cand, fp16_bytes, user_meta)
                else:
                    write_fallback_mlpackage(package_path, cand, fp16_bytes, user_meta)
                package_sha256 = sha256_directory_deterministic(package_path)
                if progress_cb is not None:
                    progress_cb(
                        f"exported {package_rel_name} [{cand.out_channels}, {cand.in_channels}, 1, 1] "
                        f"cos={cosine:.7f}"
                    )

            exported_records.append(
                {
                    "blockIndex": cand.block_index,
                    "sublayerIndex": cand.sublayer_index,
                    "projectionKind": cand.projection_kind,
                    "tensorName": cand.tensor_name,
                    "modelName": cand.model_name,
                    "packageName": package_rel_name,
                    "compiledModelName": f"{cand.model_name}.mlmodelc",
                    "inputName": INPUT_FEATURE_NAME,
                    "outputName": OUTPUT_FEATURE_NAME,
                    "inputShape": cand.input_shape,
                    "outputShape": cand.output_shape,
                    "weightShape": cand.weight_shape,
                    "dataType": "float16",
                    "q8Offset": cand.qs_offset,
                    "q8ScalesOffset": cand.scales_offset,
                    "q8ByteCount": cand.byte_count,
                    "fp16WeightBytes": len(fp16_bytes),
                    "fp16WeightSHA256": weights_sha256,
                    "packageSHA256": package_sha256,
                    "fp16CosineVsQ8G32": round(cosine, 10),
                    "fp16MaxAbsDiffVsQ8G32": round(max_abs_diff, 10),
                }
            )

    summary: dict[str, Any] = {
        "schemaVersion": 1,
        "task": "V2-M5.2",
        "mode": "dry-run" if dry_run else "export",
        "backend": effective_backend,
        "rank": rank,
        "nodeName": node_name,
        "sourceManifestDigest": source_digest,
        "trunkFileBytes": trunk_size,
        "trunkSHA256": trunk_sha256,
        "fixedTokens": FIXED_TOKENS,
        "inputFeatureName": INPUT_FEATURE_NAME,
        "outputFeatureName": OUTPUT_FEATURE_NAME,
        "selectedBlocks": selected_blocks,
        "minRequiredCosine": min_cosine,
        "minObservedCosine": round(min_observed_cosine, 10),
        "maxObservedAbsDiff": round(max_observed_abs_diff, 10),
        "projectionCount": len(exported_records),
        "projections": exported_records,
    }

    if not dry_run:
        export_manifest_path = output_dir / "ane_export_manifest.json"
        export_manifest_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export V2-M5.2 Q8_G32 trunk projections to static [1, C, 1, 512] FP16 CoreML .mlpackage bundles."
    )
    parser.add_argument(
        "--node-dir",
        type=Path,
        required=True,
        help="Path to packed V2 node directory (e.g., models/mistral5nano-v2/node1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for <modelName>.mlpackage bundles and ane_export_manifest.json",
    )
    parser.add_argument(
        "--blocks",
        default="all",
        help="Target block selection: 'all' or comma-separated indices/ranges such as '0,1,3-5' (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest_v2.json + trunk_v2.bin and verify all FP16 cosines without writing files",
    )
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=DEFAULT_MIN_FP16_COSINE,
        help=f"Minimum required FP16 vs Q8_G32 cosine similarity (default: {DEFAULT_MIN_FP16_COSINE})",
    )
    parser.add_argument(
        "--skip-trunk-sha256",
        action="store_true",
        help="Skip full trunk_v2.bin SHA-256 sweep when pre-verified by V2ArtifactLoader",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "coremltools", "spec"),
        default="auto",
        help="Package emitter backend: auto (default), coremltools, or self-contained CoreML spec",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = export_node_ane_mlpackages(
            node_dir=args.node_dir,
            output_dir=args.output_dir,
            blocks_spec=args.blocks,
            dry_run=args.dry_run,
            min_cosine=args.min_cosine,
            verify_trunk_sha256=not args.skip_trunk_sha256,
            backend=args.backend,
        )
    except ExportValidationError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2

    trace_payload = {
        "task": "V2-M5.2-export",
        "mode": summary["mode"],
        "backend": summary["backend"],
        "rank": summary["rank"],
        "node": summary["nodeName"],
        "projections": summary["projectionCount"],
        "min_fp16_cosine": summary["minObservedCosine"],
        "max_abs_diff": summary["maxObservedAbsDiff"],
        "fixed_tokens": FIXED_TOKENS,
    }
    print(f"[V2-TRACE] {json.dumps(trace_payload, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
