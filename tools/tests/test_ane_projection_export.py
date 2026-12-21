#!/usr/bin/env python3
"""Node-side placement tests for the generalized ANE QSA projection exporter."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types
import unittest

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


# The tile assertions below exercise the preserved Q8 layout.
EXPLICIT_CLUSTER_ROOT = os.environ.get("TTDD_TEST_CLUSTER_ROOT")
CLUSTER_ROOT = pathlib.Path(
    EXPLICIT_CLUSTER_ROOT or (pathlib.Path.home() / "Downloads/TTDD/models/qwen38-flash-next-hybrid-q8")
)
ROOT = CLUSTER_ROOT / "node3"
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
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load module spec for {EXPORTER}")
exporter = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(exporter)
    DEPS_ERROR = ""
except ModuleNotFoundError as exc:  # pragma: no cover - environment, not logic
    if exc.name == "numpy":
        exporter = None
        DEPS_ERROR = str(exc)
    else:
        raise


class ANEProjectionPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if DEPS_ERROR:
            raise unittest.SkipTest(f"missing optional dependency: {DEPS_ERROR}")
        if not EXPLICIT_CLUSTER_ROOT and not (ROOT / "manifest.json").is_file():
            raise unittest.SkipTest(f"Qwen 3.8 Q8 package fixture not installed at {ROOT}")
    def test_query_projection_preserves_rank_shard(self) -> None:
        tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, "qsaQProj")
        check.equal(rank, 2)
        check.equal(tiles.shape, (3072, 40, 68))
        if not tensor.endswith("q_proj.weight"):
            self.fail(f"Expected q_proj.weight suffix on {tensor!r}")

    def test_key_and_value_projections_use_pairwise_kv_shard(self) -> None:
        for stage, suffix in (("qsaKProj", "k_proj.weight"), ("qsaVProj", "v_proj.weight")):
            with self.subTest(stage=stage):
                tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, stage)
                check.equal(rank, 2)
                check.equal(tiles.shape, (256, 40, 68))
                if not tensor.endswith(suffix):
                    self.fail(f"Expected {suffix!r} suffix on {tensor!r}")

    def test_output_projection_uses_column_shard(self) -> None:
        tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, "qsaOProj")
        check.equal(rank, 2)
        check.equal(tiles.shape, (2560, 24, 68))
        if not tensor.endswith("o_proj.weight"):
            self.fail(f"Expected o_proj.weight suffix on {tensor!r}")

    def test_index_projections_use_complete_replica(self) -> None:
        for stage, suffix, rows in (
            ("qsaIndexQ", "index_q_proj.weight", 512),
            ("qsaIndexK", "index_k_proj.weight", 128),
        ):
            with self.subTest(stage=stage):
                tiles, rank, tensor, _ = exporter.load_shard(ROOT, 3, stage)
                check.equal(rank, 2)
                check.equal(tiles.shape, (rows, 40, 68))
                if not tensor.endswith(suffix):
                    self.fail(f"Expected {suffix!r} suffix on {tensor!r}")

    def test_gdn_projections_use_rank_shards(self) -> None:
        for stage, suffix, rows, groups in (
            ("gdnInProjQKV", "in_proj_qkv.weight", 2560, 40),
            ("gdnInProjZ", "in_proj_z.weight", 1536, 40),
            ("gdnOutProj", "out_proj.weight", 2560, 24),
        ):
            with self.subTest(stage=stage):
                tiles, rank, tensor, _ = exporter.load_shard(ROOT, 0, stage)
                check.equal(rank, 2)
                check.equal(tiles.shape, (rows, groups, 68))
                if not tensor.endswith(suffix):
                    self.fail(f"Expected {suffix!r} suffix on {tensor!r}")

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
                check.equal(rank, 2)
                check.equal(tiles.shape, (rows, groups, 68))
                if not tensor.endswith(suffix):
                    self.fail(f"Expected {suffix!r} suffix on {tensor!r}")

    def test_shared_stage_cluster_assembles_full_gate_up_and_down(self) -> None:
        cluster = CLUSTER_ROOT
        for stage, shape in (
            ("moeSharedUp", (640, 40, 68)),
            ("moeSharedGateProj", (640, 40, 68)),
            ("moeSharedDown", (2560, 10, 68)),
        ):
            with self.subTest(stage=stage):
                full, rank, tensor, _ = exporter.load_shared_stage_cluster(cluster, 0, stage)
                check.equal(rank, 0)
                check.equal(full.shape, shape)
                suffix = {
                    "moeSharedUp": "shared_expert.up_proj.weight",
                    "moeSharedGateProj": "shared_expert.gate_proj.weight",
                    "moeSharedDown": "shared_expert.down_proj.weight",
                }[stage]
                if not tensor.endswith(suffix):
                    self.fail(f"Expected {suffix!r} suffix on {tensor!r}")
                for rank_index in range(4):
                    local, _, _, _ = exporter.load_shared_stage(cluster / f"node{rank_index + 1}", 0, stage)
                    start = exporter.shared_channel_start(0, rank_index)
                    channels = exporter.shared_channels(0, rank_index)
                    if stage in ("moeSharedUp", "moeSharedGateProj"):
                        assembled = full[start : start + channels]
                    else:
                        assembled = full[:, start // 64 : (start + channels) // 64]
                    if not (assembled == local).all():
                        self.fail(f"rank {rank_index} shard mismatch")

    def test_projection_stage_is_rejected_for_wrong_layer_family(self) -> None:
        with check.raises(ValueError):
            exporter.load_shard(ROOT, 0, "qsaKProj")
        with check.raises(ValueError):
            exporter.load_shard(ROOT, 3, "gdnInProjQKV")


if __name__ == "__main__":
    unittest.main()
