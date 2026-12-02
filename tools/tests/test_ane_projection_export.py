#!/usr/bin/env python3
"""Node-side placement tests for the generalized ANE QSA projection exporter."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path.home() / "Downloads/TTDD/models/qwen38-flash-next-hybrid/node3"
EXPORTER = pathlib.Path(__file__).resolve().parents[1] / "export_ane_qsa.py"

# The placement reader does not use Core ML. Stub only that unused import so the
# node test does not need a compiler/converter installation.
coreml = types.ModuleType("coremltools")
coreml.target = types.SimpleNamespace(macOS13="macOS13")
coreml.precision = types.SimpleNamespace(FLOAT16="fp16")
coreml.__path__ = []
converters = types.ModuleType("coremltools.converters")
mil = types.ModuleType("coremltools.converters.mil")
mil_mil = types.ModuleType("coremltools.converters.mil.mil")
mil_mil.Builder = object
mil_mil.types = types.SimpleNamespace(fp16="fp16")
sys.modules.setdefault("coremltools", coreml)
sys.modules.setdefault("coremltools.converters", converters)
sys.modules.setdefault("coremltools.converters.mil", mil)
sys.modules.setdefault("coremltools.converters.mil.mil", mil_mil)
spec = importlib.util.spec_from_file_location("export_ane_qsa", EXPORTER)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ANEProjectionPlacementTests(unittest.TestCase):
    def test_query_projection_preserves_rank_shard(self) -> None:
        tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, "qsaQProj")
        self.assertEqual(rank, 2)
        self.assertEqual(tiles.shape, (3072, 40, 68))
        self.assertTrue(tensor.endswith("q_proj.weight"))

    def test_key_and_value_projections_use_pairwise_kv_shard(self) -> None:
        for stage, suffix in (("qsaKProj", "k_proj.weight"), ("qsaVProj", "v_proj.weight")):
            with self.subTest(stage=stage):
                tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, stage)
                self.assertEqual(rank, 2)
                self.assertEqual(tiles.shape, (256, 40, 68))
                self.assertTrue(tensor.endswith(suffix))

    def test_output_projection_uses_column_shard(self) -> None:
        tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, "qsaOProj")
        self.assertEqual(rank, 2)
        self.assertEqual(tiles.shape, (2560, 24, 68))
        self.assertTrue(tensor.endswith("o_proj.weight"))

    def test_index_projections_use_complete_replica(self) -> None:
        for stage, suffix, rows in (
            ("qsaIndexQ", "index_q_proj.weight", 512),
            ("qsaIndexK", "index_k_proj.weight", 128),
        ):
            with self.subTest(stage=stage):
                tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, stage)
                self.assertEqual(rank, 2)
                self.assertEqual(tiles.shape, (rows, 40, 68))
                self.assertTrue(tensor.endswith(suffix))

    def test_gdn_projections_use_rank_shards(self) -> None:
        for stage, suffix, rows, groups in (
            ("gdnInProjQKV", "in_proj_qkv.weight", 2560, 40),
            ("gdnInProjZ", "in_proj_z.weight", 1536, 40),
            ("gdnOutProj", "out_proj.weight", 2560, 24),
        ):
            with self.subTest(stage=stage):
                tiles, rank, tensor, _ = exporter.load_shard(ROOT, 0, stage)
                self.assertEqual(rank, 2)
                self.assertEqual(tiles.shape, (rows, groups, 68))
                self.assertTrue(tensor.endswith(suffix))

    def test_hc_and_router_projections_use_complete_replicas(self) -> None:
        cases = (
            ("hcAttnDown", 3, "input_mix_weight_down.weight", 320, 160),
            ("hcAttnUp", 3, "input_mix_weight_up.weight", 10240, 5),
            ("hcMLPDown", 3, "input_mix_weight_down.weight", 320, 160),
            ("hcMLPUp", 3, "input_mix_weight_up.weight", 10240, 5),
            ("moeRouterGate", 0, "gate.weight", 512, 40),
            ("moeSharedGate", 0, "shared_expert_gate.weight", 1, 40),
        )
        for stage, layer, suffix, rows, groups in cases:
            with self.subTest(stage=stage):
                tiles, rank, tensor, _ = exporter.load_shard(ROOT, layer, stage)
                self.assertEqual(rank, 2)
                self.assertEqual(tiles.shape, (rows, groups, 68))
                self.assertTrue(tensor.endswith(suffix))

    def test_projection_stage_is_rejected_for_wrong_layer_family(self) -> None:
        with self.assertRaises(ValueError):
            exporter.load_shard(ROOT, 0, "qsaKProj")
        with self.assertRaises(ValueError):
            exporter.load_shard(ROOT, 3, "gdnInProjQKV")


if __name__ == "__main__":
    unittest.main()
