#!/usr/bin/env python3
"""DHT-08 / BUG-09 — MXFP4 <-> BF16/F32 converter & MTP artifact extractor/repacker.

Matches the exact TTDD Mistral 5 Nano expert record layout in:
  - `V3/tools/convert_mistral5nano.py:expert_records_for_rank`
  - `V3/Sources/Mistral5Nano/NanoMetalPipelines.swift:nano_mxfp4_alu` / `nano_e8m0_scale`

Expert record layout (per rank `0..3`, 512 experts x 835,584 B = 427,819,008 B = 408.0 MiB):
  - `w1` upper half (`417,792` B): shape `[1024, 24, 17]` uint8
      1,024 intermediate rows (rank slice `rank*1024 ..< (rank+1)*1024` of 4,096) x
      24 groups of 32 input channels (`24 * 32 = 768` latent cols).
      Each 17-byte block = 16 packed E2M1 nibble bytes (low nibble = even col `2*j`,
      high nibble = odd col `2*j + 1`) + 1 E8M0 exponent byte (`scale = 2^(exp - 127)`).
  - `w2` lower half (`417,792` B): shape `[768, 32, 17]` uint8
      768 latent output rows x 32 groups of 32 intermediate channels
      (rank slice `rank*1024 ..< (rank+1)*1024` of 4,096).

Safety invariant (wiki §19-D):
  `repack` writes ONLY to an explicit `--staging-dir` (refuses live `models/mistral5nano*` paths!).

Commands:
  python3 pipeline/repack/mxfp4_repack.py self-test
  python3 pipeline/repack/mxfp4_repack.py extract-trunk \
      --node-dir ~/Downloads/TTDD/models/mistral5nano-fast/node1 \
      --out staging/mtp_trunk_rank0.npz
  python3 pipeline/repack/mxfp4_repack.py dequant-experts \
      --mtp-experts ~/Downloads/TTDD/models/mistral5nano-fast/node1/mtp_experts.bin \
      --experts 0,1 --out staging/experts_0_1_bf16.npz
  python3 pipeline/repack/mxfp4_repack.py repack-trunk \
      --base-node-dir ~/Downloads/TTDD/models/mistral5nano-fast/node1 \
      --weights-npz reports/train/ckpt-latest.npz \
      --staging-dir staging/node1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

EXPERT_RECORD_BYTES = 835_584
EXPERT_W1_BYTES = 417_792
EXPERT_W2_BYTES = 417_792
NUM_EXPERTS = 512

# Exact E2M1 lookup table matching `nano_mxfp4_alu(code)` in `NanoMetalPipelines.swift:500-505`:
# codes 0..7:  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
# codes 8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_POS_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# Midpoints between consecutive positive E2M1 magnitudes for nearest-code quantization:
E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def e8m0_to_f32(exp_u8: np.ndarray) -> np.ndarray:
    """Exact `as_type<float>(uint(exponent) << 23)` matching Metal `nano_e8m0_scale`."""
    bits = exp_u8.astype(np.uint32) << np.uint32(23)
    return bits.view(np.float32)


def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> raw BF16 uint16 bits."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs cleanly without overflowing into +/-0
    nan_mask = np.isnan(f32)
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(nan_mask):
        rounded = np.where(nan_mask, np.uint16(0x7FC0), rounded)
    return rounded


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Exact raw BF16 uint16 bits -> FP32."""
    u32 = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def dequantize_block32_mxfp4(blocks_u8: np.ndarray) -> np.ndarray:
    """Dequantize `[..., G, 17]` uint8 interleaved MXFP4 blocks -> `[..., G * 32]` float32."""
    if blocks_u8.shape[-1] != 17:
        raise ValueError(f"expected trailing block size 17, got {blocks_u8.shape}")
    packed = blocks_u8[..., :16]
    scales = e8m0_to_f32(blocks_u8[..., 16:17])  # [..., G, 1]
    lo = E2M1_LUT[packed & 0x0F]
    hi = E2M1_LUT[(packed >> 4) & 0x0F]
    # Interleave even (`2*j` = lo) and odd (`2*j+1` = hi) lanes
    vals = np.empty(packed.shape[:-1] + (32,), dtype=np.float32)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    out = vals * scales
    return out.reshape(blocks_u8.shape[:-2] + (blocks_u8.shape[-2] * 32,))


def quantize_block32_mxfp4(weights_f32: np.ndarray) -> np.ndarray:
    """Quantize `[..., K]` float32 (`K % 32 == 0`) -> `[..., K // 32, 17]` uint8 interleaved MXFP4."""
    w = np.asarray(weights_f32, dtype=np.float32)
    if w.shape[-1] % 32 != 0:
        raise ValueError(f"last dim must be divisible by 32, got {w.shape}")
    g_shape = w.shape[:-1] + (w.shape[-1] // 32, 32)
    wg = w.reshape(g_shape)
    amax = np.max(np.abs(wg), axis=-1)  # [..., G]

    # Largest E2M1 value is 6.0; choose power-of-2 E8M0 scale = 2^ceil(log2(amax / 6.0))
    # For all-zero blocks, use exponent 127 (scale = 1.0) and codes = 0.
    safe_ratio = np.where(amax > 0.0, amax / 6.0, 1.0)
    exp_unbiased = np.ceil(np.log2(safe_ratio)).astype(np.int32)
    exp_biased = np.clip(exp_unbiased + 127, 1, 254).astype(np.uint8)
    exp_biased = np.where(amax > 0.0, exp_biased, np.uint8(127))

    scales = e8m0_to_f32(exp_biased)[..., None]  # [..., G, 1]
    normed = wg / scales
    sign_bit = np.where(normed < 0.0, np.uint8(8), np.uint8(0))
    mag_idx = np.searchsorted(E2M1_MIDPOINTS, np.abs(normed)).astype(np.uint8)
    codes = np.where(np.abs(normed) == 0.0, np.uint8(0), sign_bit | mag_idx)

    lo = codes[..., 0::2] & np.uint8(0x0F)
    hi = (codes[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    packed = lo | hi  # [..., G, 16]
    return np.concatenate([packed, exp_biased[..., None]], axis=-1)


def dequantize_expert_record(record_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode one 835,584-byte rank-local expert record into `(w1_f32 [1024, 768], w2_f32 [768, 1024])`."""
    if len(record_bytes) != EXPERT_RECORD_BYTES:
        raise ValueError(f"expected {EXPERT_RECORD_BYTES} B, got {len(record_bytes)}")
    buf = np.frombuffer(record_bytes, dtype=np.uint8)
    w1_blocks = buf[:EXPERT_W1_BYTES].reshape(1024, 24, 17)
    w2_blocks = buf[EXPERT_W1_BYTES:].reshape(768, 32, 17)
    return dequantize_block32_mxfp4(w1_blocks), dequantize_block32_mxfp4(w2_blocks)


def quantize_expert_record(w1_f32: np.ndarray, w2_f32: np.ndarray) -> bytes:
    """Pack `(w1_f32 [1024, 768], w2_f32 [768, 1024])` into an 835,584-byte rank-local expert record."""
    if w1_f32.shape != (1024, 768) or w2_f32.shape != (768, 1024):
        raise ValueError(f"unexpected expert shard shapes: {w1_f32.shape}, {w2_f32.shape}")
    upper = quantize_block32_mxfp4(w1_f32).reshape(-1)
    lower = quantize_block32_mxfp4(w2_f32).reshape(-1)
    rec = np.concatenate([upper, lower])
    assert rec.nbytes == EXPERT_RECORD_BYTES
    return rec.tobytes()


def assert_safe_staging_dir(staging_dir: Path) -> None:
    resolved = str(staging_dir.resolve())
    forbidden_tokens = ("/models/mistral5nano-fast", "/models/mistral5nano-parity", "/bin/")
    for tok in forbidden_tokens:
        if tok in resolved:
            raise SystemExit(
                f"REFUSED (§19-D write-path isolation): {resolved} points inside a live directory ({tok})"
            )


def cmd_self_test(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(42)
    # 1. Exact lossless round-trip on already-representable MXFP4 grid values!
    exps = rng.integers(120, 132, size=(1024, 24), dtype=np.uint8)
    codes = rng.integers(0, 16, size=(1024, 24, 32), dtype=np.uint8)
    codes[codes == 8] = 0  # canonical +0.0
    lo = codes[..., 0::2]
    hi = codes[..., 1::2] << np.uint8(4)
    w1_blocks = np.concatenate([lo | hi, exps[..., None]], axis=-1)

    exps2 = rng.integers(120, 132, size=(768, 32), dtype=np.uint8)
    codes2 = rng.integers(0, 16, size=(768, 32, 32), dtype=np.uint8)
    codes2[codes2 == 8] = 0
    w2_blocks = np.concatenate(
        [codes2[..., 0::2] | (codes2[..., 1::2] << np.uint8(4)), exps2[..., None]], axis=-1
    )
    raw = np.concatenate([w1_blocks.reshape(-1), w2_blocks.reshape(-1)]).tobytes()
    w1, w2 = dequantize_expert_record(raw)
    repacked = quantize_expert_record(w1, w2)
    w1_rt, w2_rt = dequantize_expert_record(repacked)
    max_diff_w1 = float(np.max(np.abs(w1 - w1_rt)))
    max_diff_w2 = float(np.max(np.abs(w2 - w2_rt)))
    if max_diff_w1 != 0.0 or max_diff_w2 != 0.0:
        print(f"SELF-TEST FAIL: grid round-trip diff w1={max_diff_w1} w2={max_diff_w2}")
        return 1

    # 2. Continuous Gaussian FP32 quantization SNR / cosine check
    g_w1 = rng.normal(0.0, 0.02, size=(1024, 768)).astype(np.float32)
    g_w2 = rng.normal(0.0, 0.02, size=(768, 1024)).astype(np.float32)
    g_rec = quantize_expert_record(g_w1, g_w2)
    dq_w1, dq_w2 = dequantize_expert_record(g_rec)
    cos_w1 = float(np.sum(g_w1 * dq_w1) / (np.linalg.norm(g_w1) * np.linalg.norm(dq_w1)))
    cos_w2 = float(np.sum(g_w2 * dq_w2) / (np.linalg.norm(g_w2) * np.linalg.norm(dq_w2)))
    if cos_w1 < 0.985 or cos_w2 < 0.985:
        print(f"SELF-TEST FAIL: Gaussian MXFP4 cosine too low ({cos_w1:.4f}, {cos_w2:.4f})")
        return 1

    # 3. BF16 bit round-trip
    bf = f32_to_bf16_bits(g_w1)
    rt = bf16_bits_to_f32(bf)
    assert bf.shape == g_w1.shape and np.all(np.isfinite(rt))

    print(
        f"SELF-TEST PASS: exact MXFP4 grid max_diff=0.0, "
        f"Gaussian MXFP4 cosine=(w1={cos_w1:.5f}, w2={cos_w2:.5f}), record={len(g_rec)} B"
    )
    return 0


def cmd_extract_trunk(args: argparse.Namespace) -> int:
    node_dir = Path(args.node_dir)
    manifest = json.loads((node_dir / "manifest.json").read_text())
    trunk_path = node_dir / "trunk.bin"
    wanted_components = {"mtp"}
    if args.include_embeddings_and_head:
        wanted_components |= {"embedding", "lm_head"}

    arrays: dict[str, np.ndarray] = {}
    with open(trunk_path, "rb") as f:
        for rec in manifest.get("tensor_shards", []):
            comp = rec.get("component")
            if comp not in wanted_components:
                continue
            name = rec["name"]
            off = int(rec["offset"])
            length = int(rec["length"])
            dtype = rec["output_dtype"]
            shape = tuple(rec["shape"])
            f.seek(off)
            raw = f.read(length)
            if dtype == "BF16":
                arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
                if not args.raw_bf16:
                    arr = bf16_bits_to_f32(arr)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"unsupported dtype {dtype} on {name}")
            arrays[name] = arr
            print(f"extracted {name}: shape={shape} src_dtype={dtype} -> {arr.dtype}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    print(f"saved {len(arrays)} tensors -> {out_path}")
    return 0


def cmd_dequant_experts(args: argparse.Namespace) -> int:
    exp_path = Path(args.mtp_experts)
    if args.experts == "all":
        eids = list(range(NUM_EXPERTS))
    else:
        eids = [int(x) for x in args.experts.split(",") if x.strip()]
    arrays: dict[str, np.ndarray] = {}
    with open(exp_path, "rb") as f:
        for eid in eids:
            if not (0 <= eid < NUM_EXPERTS):
                raise ValueError(f"expert ID {eid} out of range 0..511")
            f.seek(eid * EXPERT_RECORD_BYTES)
            raw = f.read(EXPERT_RECORD_BYTES)
            w1, w2 = dequantize_expert_record(raw)
            if args.raw_bf16:
                arrays[f"expert_{eid}.w1_bf16"] = f32_to_bf16_bits(w1)
                arrays[f"expert_{eid}.w2_bf16"] = f32_to_bf16_bits(w2)
            else:
                arrays[f"expert_{eid}.w1"] = w1
                arrays[f"expert_{eid}.w2"] = w2
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    print(f"dequantized {len(eids)} experts from {exp_path} -> {out_path}")
    return 0


def cmd_repack_trunk(args: argparse.Namespace) -> int:
    """Patch updated MTP tensors (`mtp_linear.weight`, `mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_norm.weight`, etc.)
    into a staged copy of `trunk.bin` + `manifest.json` (never modifying live `models/` in place!)."""
    base_dir = Path(args.base_node_dir)
    staging_dir = Path(args.staging_dir)
    assert_safe_staging_dir(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    manifest_src = base_dir / "manifest.json"
    trunk_src = base_dir / "trunk.bin"
    manifest = json.loads(manifest_src.read_text())
    shutil.copy2(manifest_src, staging_dir / "manifest.json")
    staged_trunk = staging_dir / "trunk.bin"
    shutil.copy2(trunk_src, staged_trunk)

    ckpt = np.load(args.weights_npz)
    # Map either direct manifest names or train_head.py parameter keys (`w.norm_e.weight`, `w.mtp_linear.weight`, etc.)
    key_aliases = {
        "mtp_norm_e.weight": ["mtp_norm_e.weight", "w.norm_e.weight", "norm_e.weight"],
        "mtp_norm_h.weight": ["mtp_norm_h.weight", "w.norm_h.weight", "norm_h.weight"],
        "mtp_norm.weight": ["mtp_norm.weight", "w.mtp_norm.weight", "mtp_norm.weight"],
        "mtp_linear.weight": ["mtp_linear.weight", "w.mtp_linear.weight"],
    }

    patched = 0
    with open(staged_trunk, "r+b") as f:
        for rec in manifest.get("tensor_shards", []):
            if rec.get("component") != "mtp":
                continue
            name = rec["name"]
            candidates = key_aliases.get(name, [name, f"w.{name}"])
            matched_key = next((k for k in candidates if k in ckpt), None)
            if matched_key is None:
                continue
            arr = ckpt[matched_key]
            expected_shape = tuple(rec["shape"])
            if tuple(arr.shape) != expected_shape:
                raise ValueError(
                    f"{name} ({matched_key}): shape {arr.shape} != manifest shape {expected_shape}"
                )
            dtype = rec["output_dtype"]
            if dtype == "BF16":
                raw = (
                    arr.astype(np.uint16).tobytes()
                    if arr.dtype == np.uint16
                    else f32_to_bf16_bits(arr).tobytes()
                )
            elif dtype == "F32":
                raw = np.asarray(arr, dtype=np.float32).tobytes()
            else:
                raise ValueError(f"unsupported target dtype {dtype} for {name}")
            if len(raw) != int(rec["length"]):
                raise ValueError(f"{name}: encoded bytes {len(raw)} != {rec['length']}")
            f.seek(int(rec["offset"]))
            f.write(raw)
            patched += 1
            print(f"patched {name} from {matched_key} at offset {rec['offset']} ({len(raw)} B)")

    h = hashlib.sha256()
    with open(staged_trunk, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    receipt = {
        "staged_trunk": str(staged_trunk),
        "patched_tensors": patched,
        "sha256": h.hexdigest(),
    }
    (staging_dir / "repack_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("self-test")
    st.set_defaults(fn=cmd_self_test)

    ex = sub.add_parser("extract-trunk")
    ex.add_argument("--node-dir", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--raw-bf16", action="store_true", help="keep BF16 as raw uint16 bits")
    ex.add_argument(
        "--include-embeddings-and-head",
        action="store_true",
        help="also extract rank's 65,536-row tok_embeddings.weight and output.weight shards",
    )
    ex.set_defaults(fn=cmd_extract_trunk)

    dq = sub.add_parser("dequant-experts")
    dq.add_argument("--mtp-experts", required=True)
    dq.add_argument("--experts", default="0,1", help="comma-separated expert IDs 0..511 or 'all'")
    dq.add_argument("--out", required=True)
    dq.add_argument("--raw-bf16", action="store_true", help="store dequantized weights as BF16 uint16 bits")
    dq.set_defaults(fn=cmd_dequant_experts)

    rp = sub.add_parser("repack-trunk")
    rp.add_argument("--base-node-dir", required=True)
    rp.add_argument("--weights-npz", required=True)
    rp.add_argument("--staging-dir", required=True)
    rp.set_defaults(fn=cmd_repack_trunk)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
