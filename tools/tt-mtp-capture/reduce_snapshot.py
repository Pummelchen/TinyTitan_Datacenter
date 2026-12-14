#!/usr/bin/env python3
"""Build a reduced affine snapshot for the pinned TT Qwen3.8 MTP capture."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import struct

MTP_SHAPES = {
    "mtp.fc_embedding.weight": [2560, 2560],
    "mtp.fc_hidden.weight": [2560, 2560],
    "mtp.hyper_connection_mixer.hc_norm.weight": [10240],
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": [320, 10240],
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": [10240, 320],
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": [4, 10240],
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight": [10240],
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": [320, 10240],
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": [10240, 320],
    "mtp.layers.0.mlp.experts.down_proj": [512, 2560, 640],
    "mtp.layers.0.mlp.experts.gate_up_proj": [512, 1280, 2560],
    "mtp.layers.0.mlp.gate.weight": [512, 2560],
    "mtp.layers.0.mlp.shared_expert.down_proj.weight": [2560, 640],
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight": [640, 2560],
    "mtp.layers.0.mlp.shared_expert.up_proj.weight": [640, 2560],
    "mtp.layers.0.mlp.shared_expert_gate.weight": [1, 2560],
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": [4, 10240],
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": [10240],
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": [320, 10240],
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": [10240, 320],
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": [640, 2560],
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight": [128],
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight": [128],
    "mtp.layers.0.self_attn.k_norm.weight": [256],
    "mtp.layers.0.self_attn.k_proj.weight": [512, 2560],
    "mtp.layers.0.self_attn.o_proj.weight": [2560, 6144],
    "mtp.layers.0.self_attn.q_norm.weight": [256],
    "mtp.layers.0.self_attn.q_proj.weight": [12288, 2560],
    "mtp.layers.0.self_attn.v_proj.weight": [512, 2560],
    "mtp.pre_fc_norm_embedding.weight": [2560],
    "mtp.pre_fc_norm_hidden.weight": [10240],
}

TARGET_TENSORS = ("model.language_model.embed_tokens.weight", "lm_head.weight")
NORM_SUFFIXES = (
    ".hc_norm",
    ".self_attn.q_norm",
    ".self_attn.k_norm",
    ".self_attn.indexer.q_layernorm",
    ".self_attn.indexer.k_layernorm",
    ".pre_fc_norm_embedding",
    ".pre_fc_norm_hidden",
)


@dataclasses.dataclass(frozen=True)
class TensorPlan:
    source_name: str
    name: str
    shape: list[int]
    byte_offset: int
    byte_count: int


@dataclasses.dataclass(frozen=True)
class ResidentEntry:
    name: str
    dtype: int
    file_offset: int
    size_bytes: int
    shape: tuple[int, int, int, int]
    scale_offset: int
    scale_size: int
    bias_offset: int
    bias_size: int


@dataclasses.dataclass(frozen=True)
class ResidentIndex:
    index_size: int
    resident_size: int
    entries: dict[str, ResidentEntry]


@dataclasses.dataclass(frozen=True)
class ByteRange:
    name: str
    dtype: str
    shape: list[int]
    offset: int
    size: int

    def read(self, path: pathlib.Path) -> bytes:
        with path.open("rb") as handle:
            handle.seek(self.offset)
            data = handle.read(self.size)
        if len(data) != self.size:
            raise ValueError(f"short read for {self.name}")
        return data


def _stripped_norm_name(name: str) -> str:
    for suffix in NORM_SUFFIXES:
        marker = suffix + ".weight"
        if name.endswith(marker):
            return name[: -len(".weight")]
    return name


def plan_mtp_tensors(descriptors: dict[str, dict]) -> list[TensorPlan]:
    names = set(descriptors) - {"__metadata__"}
    missing = sorted(set(MTP_SHAPES) - names)
    unexpected = sorted(names - set(MTP_SHAPES))
    if missing:
        raise ValueError(f"missing MTP tensors: {missing}")
    if unexpected:
        raise ValueError(f"unexpected target tensors in reduced source: {unexpected}")
    plans = []
    for source_name, expected_shape in MTP_SHAPES.items():
        descriptor = descriptors[source_name]
        if descriptor["dtype"] != "BF16" or list(descriptor["shape"]) != expected_shape:
            raise ValueError(f"wrong dtype or shape for {source_name}")
        expected_bytes = math.prod(expected_shape) * 2
        offsets = descriptor["data_offsets"]
        if len(offsets) != 2 or offsets[0] < 0 or offsets[1] - offsets[0] != expected_bytes:
            raise ValueError(f"wrong byte range for {source_name}")
        renamed = _stripped_norm_name(source_name)
        if source_name.endswith(".mlp.experts.gate_up_proj"):
            stem = source_name.removesuffix("experts.gate_up_proj") + "switch_mlp."
            split_bytes = 512 * 640 * 2560 * 2
            plans.extend(
                [
                    TensorPlan(source_name, stem + "gate_proj.weight", [512, 640, 2560], 0, split_bytes),
                    TensorPlan(source_name, stem + "up_proj.weight", [512, 640, 2560], split_bytes, split_bytes),
                ]
            )
        elif source_name.endswith(".mlp.experts.down_proj"):
            name = source_name.removesuffix("experts.down_proj") + "switch_mlp.down_proj.weight"
            plans.append(TensorPlan(source_name, name, expected_shape, 0, expected_bytes))
        elif source_name.endswith(".self_attn.indexer.index_qk_proj.weight"):
            stem = source_name.removesuffix("index_qk_proj.weight")
            split_bytes = 512 * 2560 * 2
            plans.extend(
                [
                    TensorPlan(source_name, stem + "index_q_proj.weight", [512, 2560], 0, split_bytes),
                    TensorPlan(source_name, stem + "index_k_proj.weight", [128, 2560], split_bytes, 128 * 2560 * 2),
                ]
            )
        else:
            plans.append(TensorPlan(source_name, renamed, expected_shape, 0, expected_bytes))
    return plans


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _bf16_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def _float_to_bf16(value: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded >> 16


def fold_norm_bytes(name: str, payload: bytes) -> bytes:
    if len(payload) % 2:
        raise ValueError("BF16 payload has an odd byte count")
    stem = name.removesuffix(".weight")
    if not stem.endswith(NORM_SUFFIXES):
        return payload
    values = struct.unpack("<" + "H" * (len(payload) // 2), payload)
    folded = [_float_to_bf16(_float32(_bf16_to_float(value) + 1.0)) for value in values]
    return struct.pack("<" + "H" * len(folded), *folded)


def read_resident_index(path: pathlib.Path) -> ResidentIndex:
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(24)
        if len(prefix) != 24:
            raise ValueError("truncated resident header")
        index_size, resident_size, count = struct.unpack("<QQQ", prefix)
        if index_size < 24 or index_size > file_size or index_size % 16384:
            raise ValueError("invalid resident index size")
        if index_size + resident_size != file_size or 24 + count * 72 > index_size:
            raise ValueError("invalid resident payload or entry table")
        index_bytes = handle.read(index_size - 24)
    if len(index_bytes) != index_size - 24:
        raise ValueError("truncated resident index")
    entries = {}
    for position in range(count):
        offset = position * 72
        entry = index_bytes[offset : offset + 72]
        name_offset, name_length = struct.unpack_from("<IH", entry, 0)
        dtype = entry[6]
        file_offset, size_bytes = struct.unpack_from("<QQ", entry, 8)
        shape = struct.unpack_from("<IIII", entry, 24)
        scale_offset, scale_size, bias_offset, bias_size = struct.unpack_from("<QQQQ", entry, 40)
        string_offset = name_offset - 24
        if string_offset < 0 or string_offset + name_length > len(index_bytes):
            raise ValueError("resident name lies outside the string table")
        try:
            name = index_bytes[string_offset : string_offset + name_length].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid resident tensor name") from exc
        for start, size in ((file_offset, size_bytes), (scale_offset, scale_size), (bias_offset, bias_size)):
            if size and (start < index_size or start + size > file_size):
                raise ValueError(f"resident range for {name} lies outside the payload")
        if name in entries:
            raise ValueError(f"duplicate resident tensor {name}")
        entries[name] = ResidentEntry(
            name,
            dtype,
            file_offset,
            size_bytes,
            shape,
            scale_offset,
            scale_size,
            bias_offset,
            bias_size,
        )
    return ResidentIndex(index_size, resident_size, entries)


def q8_safetensors(path: pathlib.Path, index: ResidentIndex, name: str) -> dict[str, ByteRange]:
    entry = index.entries.get(name)
    if entry is None:
        raise ValueError(f"missing verified Q8 tensor {name}")
    rows, columns = entry.shape[:2]
    if not rows or not columns or columns % 64:
        raise ValueError(f"invalid Q8 logical shape for {name}")
    expected_weight = rows * columns
    expected_aux = rows * (columns // 64) * 2
    if (
        entry.dtype != 0
        or entry.size_bytes != expected_weight
        or entry.scale_size != expected_aux
        or entry.bias_size != expected_aux
        or not entry.scale_offset
        or not entry.bias_offset
    ):
        raise ValueError(f"{name} is not a complete group-64 Q8 resident tensor")
    stem = name.removesuffix(".weight")
    return {
        name: ByteRange(name, "U32", [rows, columns // 4], entry.file_offset, entry.size_bytes),
        stem + ".scales": ByteRange(
            stem + ".scales", "BF16", [rows, columns // 64], entry.scale_offset, entry.scale_size
        ),
        stem + ".biases": ByteRange(
            stem + ".biases", "BF16", [rows, columns // 64], entry.bias_offset, entry.bias_size
        ),
    }


def _write_json(path: pathlib.Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_snapshot_metadata(
    *,
    output: pathlib.Path,
    config_source: pathlib.Path,
    mtp_source: pathlib.Path,
    base_weights: pathlib.Path,
    tensor_names: list[str],
    q8_digests: dict[str, str],
) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(config_source.read_text(encoding="utf-8"))
    quantization = {"bits": 4, "group_size": 64, "mode": "affine"}
    for name in TARGET_TENSORS:
        quantization[name.removesuffix(".weight")] = {"bits": 8, "group_size": 64}
    for name in (
        "mtp.layers.0.mlp.gate",
        "mtp.layers.0.mlp.shared_expert_gate",
    ):
        if name + ".weight" in tensor_names:
            quantization[name] = {"bits": 8, "group_size": 64}
    config["quantization"] = quantization
    _write_json(output / "config.json", config)
    weight_map = {name: "model-00001-of-00001.safetensors" for name in sorted(tensor_names)}
    _write_json(
        output / "model.safetensors.index.json",
        {
            "metadata": {"total_size": 0},
            "weight_map": weight_map,
        },
    )
    _write_json(
        output / "reduction.json",
        {
            "format": "ttdd-reduced-tt-mtp-v1",
            "mtp_source": mtp_source.name,
            "verified_base_weights": base_weights.name,
            "q8_byte_preservation": "copied-resident-ranges",
            "q8_sha256": q8_digests,
            "target_decoder_tensors": 0,
            "tokenizer_included": False,
            "ple_included": False,
        },
    )
    return config


def _sha256_ranges(path: pathlib.Path, ranges: dict[str, ByteRange]) -> str:
    digest = hashlib.sha256()
    for name in sorted(ranges):
        digest.update(ranges[name].read(path))
    return digest.hexdigest()


def convert_snapshot(
    *,
    mtp_source: pathlib.Path,
    base_weights: pathlib.Path,
    config_source: pathlib.Path,
    output: pathlib.Path,
) -> dict:
    import ml_dtypes
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file

    import conversion_math

    base_index = read_resident_index(base_weights)
    q8 = {name: q8_safetensors(base_weights, base_index, name) for name in TARGET_TENSORS}
    digests = {name: _sha256_ranges(base_weights, ranges) for name, ranges in q8.items()}
    tensors = {}
    with safe_open(mtp_source, framework="np") as source:
        keys = list(source.keys())
        descriptors = {}
        for name in keys:
            item = source.get_slice(name)
            shape = item.get_shape()
            dtype = item.get_dtype()
            count = math.prod(shape)
            descriptors[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0, count * 2],
            }
        plans = plan_mtp_tensors(descriptors)
        current_name = None
        current_value = None
        for plan in plans:
            if plan.name in TARGET_TENSORS:
                continue
            if current_name != plan.source_name:
                current_name = plan.source_name
                current_value = source.get_tensor(current_name)
            value = current_value
            if plan.name.endswith("switch_mlp.gate_proj.weight"):
                value = value[:, : value.shape[1] // 2, :]
            elif plan.name.endswith("switch_mlp.up_proj.weight"):
                value = value[:, value.shape[1] // 2 :, :]
            elif plan.name.endswith("indexer.index_q_proj.weight"):
                value = value[:512]
            elif plan.name.endswith("indexer.index_k_proj.weight"):
                value = value[512:]
            value = np.ascontiguousarray(value)
            if value.nbytes != plan.byte_count or list(value.shape) != plan.shape:
                raise ValueError(f"split produced the wrong shape for {plan.name}")
            bits = conversion_math.quant_bits(plan.name)
            if bits is None:
                tensors[plan.name] = np.ascontiguousarray(conversion_math.fold_unit_offset(plan.name, value))
            else:
                stem = plan.name.removesuffix(".weight")
                packed, scales, biases = conversion_math.quantize_affine(value, bits)
                tensors[stem + ".weight"] = packed
                tensors[stem + ".scales"] = scales
                tensors[stem + ".biases"] = biases
        for name in TARGET_TENSORS:
            for output_name, byte_range in q8[name].items():
                raw = byte_range.read(base_weights)
                dtype = np.uint32 if byte_range.dtype == "U32" else ml_dtypes.bfloat16
                tensors[output_name] = np.frombuffer(raw, dtype=dtype).reshape(byte_range.shape)
        write_snapshot_metadata(
            output=output,
            config_source=config_source,
            mtp_source=mtp_source,
            base_weights=base_weights,
            tensor_names=list(tensors),
            q8_digests=digests,
        )
        save_file(tensors, str(output / "model-00001-of-00001.safetensors"))
    total_size = (output / "model-00001-of-00001.safetensors").stat().st_size
    index_path = output / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    with (output / "model-00001-of-00001.safetensors").open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
    index["metadata"]["total_size"] = total_size - 8 - header_size
    _write_json(index_path, index)
    return {"tensor_count": len(tensors), "logical_mtp_tensors": 33, "q8_sha256": digests}


def verify_q8_identity(base_weights: pathlib.Path, reduced_weights: pathlib.Path) -> dict[str, str]:
    base = read_resident_index(base_weights)
    reduced = read_resident_index(reduced_weights)
    result = {}
    for name in TARGET_TENSORS:
        source_ranges = q8_safetensors(base_weights, base, name)
        entry = reduced.entries.get(name)
        if entry is None:
            raise ValueError(f"reduced install is missing {name}")
        output_ranges = q8_safetensors(reduced_weights, reduced, name)
        for component in source_ranges:
            if source_ranges[component].read(base_weights) != output_ranges[component].read(reduced_weights):
                raise ValueError(f"Q8 bytes differ for {component}")
        result[name] = _sha256_ranges(base_weights, source_ranges)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", type=pathlib.Path)
    parser.add_argument("--base", type=pathlib.Path, help="verified base model_weights.bin")
    parser.add_argument("--config", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--verify-reduced", type=pathlib.Path)
    arguments = parser.parse_args()
    if arguments.verify_reduced:
        if not arguments.base or arguments.mtp or arguments.config or arguments.output:
            parser.error("--verify-reduced requires --base and excludes conversion arguments")
        print(json.dumps(verify_q8_identity(arguments.base, arguments.verify_reduced), indent=2))
        return 0
    if not all((arguments.mtp, arguments.base, arguments.config, arguments.output)):
        parser.error("conversion requires --mtp, --base, --config, and --output")
    if arguments.output.exists():
        parser.error("--output must not exist")
    result = convert_snapshot(
        mtp_source=arguments.mtp,
        base_weights=arguments.base,
        config_source=arguments.config,
        output=arguments.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
