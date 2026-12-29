#!/usr/bin/env python3
"""Unit tests for `tools/export_v2_ane_prefill_mlpackages.py` (`V2-M5.2`)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout


SCRIPT_PATH = Path(__file__).resolve().parent / "export_v2_ane_prefill_mlpackages.py"
SPEC = importlib.util.spec_from_file_location("export_v2_ane_prefill_mlpackages", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORTER)


def quantize_planar_q8_g32(weights_f32: list[float], rows: int, cols: int) -> tuple[bytes, bytes]:
    """Reference `Q8G32Codec.quantizePlanar` encoder in Python for synthetic V2 trunk fixtures."""
    assert cols % 32 == 0 and len(weights_f32) == rows * cols
    groups = rows * (cols // 32)
    qs = bytearray(rows * cols)
    scales = bytearray(groups * 2)
    for g in range(groups):
        base = g * 32
        max_abs = max(abs(weights_f32[base + i]) for i in range(32))
        scale_f16_bytes = struct.pack("<e", max_abs / 127.0)
        scales[g * 2 : (g + 1) * 2] = scale_f16_bytes
        d = struct.unpack("<e", scale_f16_bytes)[0]
        if d > 0.0:
            inv = 1.0 / d
            for i in range(32):
                q = int(round(weights_f32[base + i] * inv))
                q = max(-127, min(127, q))
                qs[base + i] = q & 0xFF
    return bytes(qs), bytes(scales)


def build_synthetic_v2_node_fixture(
    node_dir: Path,
    rank: int = 0,
    include_non_q8_controls: bool = True,
) -> dict[str, list[float]]:
    """Builds a valid 256B-aligned / 16KiB-padded `trunk_v2.bin` + `manifest_v2.json` covering:
      - Block 0 (`GDP + Dense`, sublayers 0, 1): `wq`, `wk`, `wv`, `wo_gate`, `wo`, `dense.w1`, `dense.w2`
      - Block 2 (`GDP + NoFFN`, sublayer 4): `wq`, `wo`
      - Block 3 (`SparseMQA + MoE`, sublayers 5, 6 -> `mixerLayer=5`, `ffnLayer=5`):
          `wq`, `wk`, `wv`, `wo`, `routed_expert_down_proj`, `shared_experts.w1`,
          `shared_experts.w2`, `routed_expert_up_proj`
    """
    node_dir.mkdir(parents=True, exist_ok=True)

    # Use compact multiples-of-32 shapes so unit tests run in < 100 ms while exercising all 11 projection kinds.
    q8_specs: list[tuple[str, int, int]] = [
        # Block 0: mixerLayer=0, ffnLayer=1
        ("layers.0.attention.wq.weight", 64, 96),
        ("layers.0.attention.wk.weight", 96, 96),
        ("layers.0.attention.wv.weight", 64, 96),
        ("layers.0.attention.wo_gate.weight", 32, 96),
        ("layers.0.attention.wo.weight", 96, 32),
        ("layers.1.ffn.ffn.w1.weight", 96, 96),
        ("layers.1.ffn.ffn.w2.weight", 96, 96),
        # Block 2: mixerLayer=4, ffnLayer=None
        ("layers.4.attention.wq.weight", 64, 96),
        ("layers.4.attention.wo.weight", 96, 32),
        # Block 3: mixerLayer=5, ffnLayer=5 (SparseMQA + Shortcut-MoE)
        ("layers.5.attention.wq.weight", 64, 96),
        ("layers.5.attention.wk.weight", 32, 96),
        ("layers.5.attention.wv.weight", 32, 96),
        ("layers.5.attention.wo.weight", 96, 64),
        ("layers.5.routed_expert_down_proj.weight", 64, 96),
        ("layers.5.shared_experts.w1.weight", 32, 96),
        ("layers.5.shared_experts.w2.weight", 96, 32),
        ("layers.5.routed_expert_up_proj.weight", 96, 32),
    ]

    trunk = bytearray()
    tensor_records: list[dict] = []
    reference_weights: dict[str, list[float]] = {}
    raw_bytes_sum = 0

    def pad_to(align: int) -> None:
        rem = len(trunk) % align
        if rem:
            trunk.extend(b"\x00" * (align - rem))

    for idx, (name, rows, cols) in enumerate(q8_specs):
        pad_to(EXPORTER.TENSOR_ALIGN)
        offset = len(trunk)
        vals = [
            math.sin((idx + 1) * 0.37 + r * 0.11 + c * 0.07) * 0.25
            for r in range(rows)
            for c in range(cols)
        ]
        qs, sc = quantize_planar_q8_g32(vals, rows, cols)
        trunk.extend(qs)
        trunk.extend(sc)
        byte_count = len(qs) + len(sc)
        raw_bytes_sum += byte_count
        reference_weights[name] = vals
        tensor_records.append(
            {
                "name": name,
                "format": "Q8_G32",
                "shape": [rows, cols],
                "offset": offset,
                "byteCount": byte_count,
                "q8ScalesOffset": offset + len(qs),
            }
        )

    if include_non_q8_controls:
        # Router gate (`BF16`) and router_biases (`F32`) must NEVER be exported as Q8_G32 projections.
        pad_to(EXPORTER.TENSOR_ALIGN)
        gate_off = len(trunk)
        gate_bytes = b"\x00\x3c" * (16 * 96)
        trunk.extend(gate_bytes)
        raw_bytes_sum += len(gate_bytes)
        tensor_records.append(
            {
                "name": "layers.5.gate.weight",
                "format": "BF16",
                "shape": [16, 96],
                "offset": gate_off,
                "byteCount": len(gate_bytes),
            }
        )

        pad_to(EXPORTER.TENSOR_ALIGN)
        bias_off = len(trunk)
        bias_bytes = struct.pack("<16f", *[0.01 * i for i in range(16)])
        trunk.extend(bias_bytes)
        raw_bytes_sum += len(bias_bytes)
        tensor_records.append(
            {
                "name": "layers.5.router_biases",
                "format": "F32",
                "shape": [16],
                "offset": bias_off,
                "byteCount": len(bias_bytes),
            }
        )

    pad_to(EXPORTER.TENSOR_ALIGN)
    aligned_bytes = len(trunk)
    pad_to(EXPORTER.PAGE_SIZE)
    trunk_bytes = bytes(trunk)

    trunk_path = node_dir / "trunk_v2.bin"
    trunk_path.write_bytes(trunk_bytes)
    trunk_sha = hashlib.sha256(trunk_bytes).hexdigest()

    manifest = {
        "schemaVersion": 1,
        "rank": rank,
        "nodeName": f"node{rank + 1}",
        "sourceManifestDigest": "a" * 64,
        "trunkRawBytes": raw_bytes_sum,
        "trunkAlignedBytes": aligned_bytes,
        "files": [
            {
                "name": "trunk_v2.bin",
                "byteCount": len(trunk_bytes),
                "sha256": trunk_sha,
            }
        ],
        "trunkTensors": tensor_records,
        "hotExpertSlots": [],
    }
    (node_dir / "manifest_v2.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return reference_weights


class ExportV2ANEPrefillMLPackagesTests(unittest.TestCase):
    def test_canonical_40_block_topology_matches_v2_executor(self) -> None:
        topo = EXPORTER.canonical_40_block_topology()
        self.assertEqual(len(topo), 40)
        self.assertEqual([b.block_index for b in topo if b.ffn == "dense"], [0, 1, 38, 39])
        self.assertEqual(
            [b.block_index for b in topo if b.ffn == "none"],
            [2, 6, 11, 16, 21, 26, 31, 35],
        )
        self.assertEqual(sum(1 for b in topo if b.ffn == "moe"), 28)
        self.assertEqual(sum(1 for b in topo if b.mixer == "gdp"), 32)
        self.assertEqual(sum(1 for b in topo if b.mixer == "sparseMQA"), 8)
        # Verify block 3 has sublayer 5 for both mixerLayer and ffnLayer (`Section 6.1.C.1`).
        self.assertEqual(topo[3].mixer_layer, 5)
        self.assertEqual(topo[3].ffn_layer, 5)

    def test_block_selection_parser(self) -> None:
        self.assertEqual(len(EXPORTER.parse_block_selection("all")), 40)
        self.assertEqual(EXPORTER.parse_block_selection("3, 0, 1-2, 3"), [0, 1, 2, 3])
        for bad in ("", "40", "-1", "5-2", "abc", "1,,2"):
            with self.subTest(bad=bad):
                with self.assertRaises(EXPORTER.ExportValidationError):
                    EXPORTER.parse_block_selection(bad)

    def test_q8_g32_dequantize_numpy_and_pure_python_are_bit_identical(self) -> None:
        rows, cols = 16, 64
        vals = [math.cos(i * 0.19) * 1.75 for i in range(rows * cols)]
        qs, sc = quantize_planar_q8_g32(vals, rows, cols)
        raw = qs + sc

        b_py, cos_py, diff_py = EXPORTER.dequantize_q8_g32_to_fp16_and_verify(
            raw, rows, cols, force_pure_python=True
        )
        b_auto, cos_auto, diff_auto = EXPORTER.dequantize_q8_g32_to_fp16_and_verify(
            raw, rows, cols, force_pure_python=False
        )
        self.assertEqual(b_py, b_auto)
        self.assertGreaterEqual(cos_py, 0.9999)
        self.assertAlmostEqual(cos_py, cos_auto, places=12)
        self.assertAlmostEqual(diff_py, diff_auto, places=12)

        # Zero tensor edge case -> cosine == 1.0
        zero_raw = bytes(rows * cols) + bytes((rows * (cols // 32)) * 2)
        b_zero, cos_zero, _ = EXPORTER.dequantize_q8_g32_to_fp16_and_verify(
            zero_raw, rows, cols, force_pure_python=True
        )
        self.assertEqual(cos_zero, 1.0)
        self.assertEqual(b_zero, bytes(rows * cols * 2))

    def test_non_finite_scale_and_overflow_fail_closed(self) -> None:
        rows, cols = 2, 32
        qs = bytes([127] * (rows * cols))
        # NaN FP16 scale (0x7E00)
        nan_scales = struct.pack("<2H", 0x7E00, 0x3C00)
        with self.assertRaises(EXPORTER.ExportValidationError):
            EXPORTER.dequantize_q8_g32_to_fp16_and_verify(qs + nan_scales, rows, cols)

        # Max FP16 scale = 65504.0 (0x7BFF) * 127 -> overflows FP16 65504 ceiling!
        huge_scales = struct.pack("<2H", 0x7BFF, 0x7BFF)
        with self.assertRaises(EXPORTER.ExportValidationError):
            EXPORTER.dequantize_q8_g32_to_fp16_and_verify(qs + huge_scales, rows, cols)
        with self.assertRaises(EXPORTER.ExportValidationError):
            EXPORTER.dequantize_q8_g32_to_fp16_and_verify(
                qs + huge_scales, rows, cols, force_pure_python=True
            )

    def test_full_export_emits_all_11_projection_kinds_and_deterministic_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            node_dir = root / "node1"
            out_dir_a = root / "out_a"
            out_dir_b = root / "out_b"
            build_synthetic_v2_node_fixture(node_dir, rank=0)

            # 1. Dry-run writes nothing on disk
            dry_out = root / "dry_out"
            dry_summary = EXPORTER.export_node_ane_mlpackages(
                node_dir=node_dir,
                output_dir=dry_out,
                blocks_spec="0,2,3",
                dry_run=True,
                backend="spec",
            )
            self.assertFalse(dry_out.exists())
            self.assertEqual(dry_summary["mode"], "dry-run")
            self.assertEqual(dry_summary["projectionCount"], 17)
            self.assertGreaterEqual(dry_summary["minObservedCosine"], 0.9999)

            # Verify all 11 required projection kinds are covered across Blocks 0, 2, 3
            observed_kinds = {p["projectionKind"] for p in dry_summary["projections"]}
            self.assertEqual(observed_kinds, set(EXPORTER.ALL_PROJECTION_KINDS))

            # 2. Export twice to separate directories and verify 100% deterministic SHA-256 digests
            sum_a = EXPORTER.export_node_ane_mlpackages(
                node_dir=node_dir,
                output_dir=out_dir_a,
                blocks_spec="0,2,3",
                dry_run=False,
                backend="spec",
            )
            sum_b = EXPORTER.export_node_ane_mlpackages(
                node_dir=node_dir,
                output_dir=out_dir_b,
                blocks_spec="0,2,3",
                dry_run=False,
                backend="spec",
            )
            self.assertEqual(sum_a, sum_b)
            self.assertEqual(
                (out_dir_a / "ane_export_manifest.json").read_text(encoding="utf-8"),
                (out_dir_b / "ane_export_manifest.json").read_text(encoding="utf-8"),
            )

            for proj in sum_a["projections"]:
                pkg_dir = out_dir_a / proj["packageName"]
                self.assertTrue((pkg_dir / "Manifest.json").is_file())
                mlmodel_file = pkg_dir / "Data" / "com.apple.CoreML" / "model.mlmodel"
                mil_file = pkg_dir / "Data" / "com.apple.CoreML" / "model.mil"
                weight_bin = pkg_dir / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
                self.assertTrue(mlmodel_file.is_file())
                self.assertTrue(mil_file.is_file())
                self.assertTrue(weight_bin.is_file())
                self.assertEqual(proj["inputName"], "hidden")
                self.assertEqual(proj["outputName"], "output")
                in_c = proj["weightShape"][1]
                out_c = proj["weightShape"][0]
                self.assertEqual(proj["inputShape"], [1, in_c, 1, 512])
                self.assertEqual(proj["outputShape"], [1, out_c, 1, 512])
                self.assertEqual(proj["weightShape"], [out_c, in_c, 1, 1])
                self.assertEqual(weight_bin.stat().st_size, 128 + out_c * in_c * 2)
                mil_text = mil_file.read_text(encoding="utf-8")
                self.assertIn(f"tensor<fp16, [1, {in_c}, 1, 512]> hidden", mil_text)
                self.assertIn(f"tensor<fp16, [1, {out_c}, 1, 512]> output = conv(", mil_text)

            # 3. Refuses to overwrite existing `.mlpackage` bundles
            with self.assertRaises(EXPORTER.ExportValidationError):
                EXPORTER.export_node_ane_mlpackages(
                    node_dir=node_dir,
                    output_dir=out_dir_a,
                    blocks_spec="0",
                    dry_run=False,
                    backend="spec",
                )

    def test_cli_entrypoint_and_tampered_trunk_sha256_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            node_dir = root / "node2"
            out_dir = root / "ane_pkgs"
            build_synthetic_v2_node_fixture(node_dir, rank=1)

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                rc = EXPORTER.main(
                    [
                        "--node-dir",
                        str(node_dir),
                        "--output-dir",
                        str(out_dir),
                        "--blocks",
                        "3",
                        "--backend",
                        "spec",
                    ]
                )
            self.assertEqual(rc, 0)
            out_line = stdout_buf.getvalue().strip()
            self.assertTrue(out_line.startswith("[V2-TRACE] "))
            trace = json.loads(out_line[len("[V2-TRACE] ") :])
            self.assertEqual(trace["rank"], 1)
            self.assertEqual(trace["node"], "node2")
            self.assertEqual(trace["projections"], 8)
            self.assertGreaterEqual(trace["min_fp16_cosine"], 0.9999)

            # Corrupt 1 byte in trunk_v2.bin and confirm CLI fails closed with exit code 2
            trunk_path = node_dir / "trunk_v2.bin"
            corrupted = bytearray(trunk_path.read_bytes())
            corrupted[0] ^= 0xFF
            trunk_path.write_bytes(bytes(corrupted))

            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                bad_rc = EXPORTER.main(
                    [
                        "--node-dir",
                        str(node_dir),
                        "--output-dir",
                        str(root / "out_bad"),
                        "--blocks",
                        "3",
                        "--dry-run",
                    ]
                )
            self.assertEqual(bad_rc, 2)
            err_payload = json.loads(stderr_buf.getvalue().strip())
            self.assertEqual(err_payload["status"], "FAIL")
            self.assertIn("SHA-256 mismatch", err_payload["error"])


if __name__ == "__main__":
    unittest.main()
