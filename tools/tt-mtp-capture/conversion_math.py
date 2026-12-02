from __future__ import annotations

import ml_dtypes
import numpy as np

GROUP_SIZE = 64
UNIT_OFFSET_NORM_SUFFIXES = (
    ".hc_norm",
    ".self_attn.q_norm",
    ".self_attn.k_norm",
    ".self_attn.indexer.q_layernorm",
    ".self_attn.indexer.k_layernorm",
    ".pre_fc_norm_embedding",
    ".pre_fc_norm_hidden",
)


def fold_unit_offset(out_name: str, value: np.ndarray) -> np.ndarray:
    stem = out_name.removesuffix(".weight")
    if stem.endswith(UNIT_OFFSET_NORM_SUFFIXES):
        return (value.astype(np.float32) + 1.0).astype(value.dtype)
    return value


def quant_bits(name: str) -> int | None:
    if not name.endswith(".weight"):
        return None
    if name.endswith("conv1d.weight") or name.endswith("norm.weight"):
        return None
    if name.endswith("embed_tokens.weight") or name == "lm_head.weight":
        return 8
    if name.endswith(".mlp.gate.weight") or name.endswith(".shared_expert_gate.weight"):
        return 8
    return 4


def quantize_affine(value: np.ndarray, bits: int) -> tuple[np.ndarray, ...]:
    value = value.astype(np.float32)
    if value.shape[-1] % GROUP_SIZE:
        raise ValueError(f"last dimension {value.shape[-1]} is not group-aligned")
    shape = (*value.shape[:-1], value.shape[-1] // GROUP_SIZE, GROUP_SIZE)
    grouped = value.reshape(shape)
    bias = grouped.min(axis=-1)
    high = grouped.max(axis=-1)
    levels = (1 << bits) - 1
    scale = np.where(high == bias, np.float32(1), (high - bias) / levels)
    scale = scale.astype(ml_dtypes.bfloat16)
    bias = bias.astype(ml_dtypes.bfloat16)
    quantized = (
        np.rint(
            (grouped - bias.astype(np.float32)[..., None])
            / scale.astype(np.float32)[..., None]
        )
        .clip(0, levels)
        .astype(np.uint32)
        .reshape(value.shape)
    )
    lanes = 32 // bits
    words = quantized.reshape(*quantized.shape[:-1], quantized.shape[-1] // lanes, lanes)
    packed = np.zeros(words.shape[:-1], dtype=np.uint32)
    for lane in range(lanes):
        packed |= words[..., lane] << np.uint32(bits * lane)
    return packed, scale, bias
