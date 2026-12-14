#!/usr/bin/env python3
"""Offline tests for the reduced pinned-TT MTP snapshot converter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import pathlib
import struct
import tempfile
import unittest

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


TOOLS = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = TOOLS / "tt-mtp-capture" / "reduce_snapshot.py"


def load_module():
    spec = importlib.util.spec_from_file_location("tt_mtp_reduce_snapshot", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ReducedSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.capture = load_module()

    def test_exact_production_inventory_has_31_inputs_and_33_outputs(self) -> None:
        descriptors = {
            name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, math.prod(shape) * 2]}
            for name, shape in self.capture.MTP_SHAPES.items()
        }
        check.equal(len(descriptors), 31)
        outputs = self.capture.plan_mtp_tensors(descriptors)
        check.equal(len(outputs), 33)
        check.equal(len({output.name for output in outputs}), 33)
        for suffix in (
            "switch_mlp.gate_proj.weight",
            "switch_mlp.up_proj.weight",
            "indexer.index_q_proj.weight",
            "indexer.index_k_proj.weight",
        ):
            if not any(output.name.endswith(suffix) for output in outputs):
                self.fail(f"Missing output with suffix {suffix!r}")
        if any(".layers.1." in output.name for output in outputs):
            self.fail("Unexpected layer 1 tensor in the single-layer MTP snapshot")

    def test_inventory_rejects_missing_extra_and_wrong_shape_tensors(self) -> None:
        descriptors = {
            name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, math.prod(shape) * 2]}
            for name, shape in self.capture.MTP_SHAPES.items()
        }
        missing = dict(descriptors)
        missing.pop("mtp.fc_hidden.weight")
        with check.raises(ValueError, match="missing"):
            self.capture.plan_mtp_tensors(missing)
        extra = dict(descriptors)
        extra["model.language_model.layers.0.self_attn.q_proj.weight"] = {
            "dtype": "BF16",
            "shape": [1],
            "data_offsets": [0, 2],
        }
        with check.raises(ValueError, match="unexpected"):
            self.capture.plan_mtp_tensors(extra)
        wrong = dict(descriptors)
        wrong["mtp.pre_fc_norm_hidden.weight"] = {"dtype": "BF16", "shape": [2560], "data_offsets": [0, 5120]}
        with check.raises(ValueError, match="shape"):
            self.capture.plan_mtp_tensors(wrong)

    def test_zero_centred_norm_fold_is_bf16_round_to_nearest_even(self) -> None:
        original = struct.pack("<HHHH", 0x0000, 0x3F80, 0xBF80, 0x3F00)
        folded = self.capture.fold_norm_bytes("mtp.pre_fc_norm_hidden", original)
        bits = struct.unpack("<HHHH", folded)
        values = [struct.unpack("<f", struct.pack("<I", value << 16))[0] for value in bits]
        check.equal(values, [1.0, 2.0, 0.0, 1.5])
        unchanged = self.capture.fold_norm_bytes("mtp.layers.0.self_attn.q_proj.weight", original)
        check.equal(unchanged, original)
        with check.raises(ValueError, match="odd"):
            self.capture.fold_norm_bytes("mtp.pre_fc_norm_hidden", b"x")

    def test_gate_up_and_index_qk_splits_preserve_source_bytes(self) -> None:
        descriptors = {
            name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, math.prod(shape) * 2]}
            for name, shape in self.capture.MTP_SHAPES.items()
        }
        outputs = {output.name: output for output in self.capture.plan_mtp_tensors(descriptors)}
        gate_name = "mtp.layers.0.mlp.switch_mlp.gate_proj.weight"
        up_name = "mtp.layers.0.mlp.switch_mlp.up_proj.weight"
        gate = outputs[gate_name]
        up = outputs[up_name]
        check.equal(gate.source_name, "mtp.layers.0.mlp.experts.gate_up_proj")
        check.equal(up.source_name, gate.source_name)
        check.equal(gate.shape, [512, 640, 2560])
        check.equal(up.shape, gate.shape)
        check.equal(gate.byte_offset, 0)
        check.equal(up.byte_offset, 512 * 640 * 2560 * 2)
        q = outputs["mtp.layers.0.self_attn.indexer.index_q_proj.weight"]
        k = outputs["mtp.layers.0.self_attn.indexer.index_k_proj.weight"]
        check.equal(q.shape, [512, 2560])
        check.equal(k.shape, [128, 2560])
        check.equal(k.byte_offset, 512 * 2560 * 2)

    def test_resident_index_extracts_raw_q8_weight_scales_and_biases(self) -> None:
        capture = self.capture
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            path = root / "model_weights.bin"
            names = ["lm_head.weight", "model.language_model.embed_tokens.weight"]
            payloads = {
                name: (bytes([index + 1]) * 512, bytes([index + 3]) * 16, bytes([index + 5]) * 16)
                for index, name in enumerate(names)
            }
            index_size = 16384
            cursor = index_size
            entries = bytearray()
            string_table = bytearray()
            body = bytearray()
            for name in names:
                weight, scale, bias = payloads[name]
                name_offset = 24 + 2 * 72 + len(string_table)
                string_table.extend(name.encode())
                offsets = []
                for value in (weight, scale, bias):
                    offsets.append(cursor)
                    body.extend(value)
                    cursor += len(value)
                entries.extend(
                    struct.pack(
                        "<IHBBQQIIIIQQQQ",
                        name_offset,
                        len(name),
                        0,
                        0,
                        offsets[0],
                        len(weight),
                        8,
                        64,
                        0,
                        0,
                        offsets[1],
                        len(scale),
                        offsets[2],
                        len(bias),
                    )
                )
            header = struct.pack("<QQQ", index_size, len(body), 2)
            path.write_bytes(
                header + entries + string_table + bytes(index_size - 24 - len(entries) - len(string_table)) + body
            )
            index = capture.read_resident_index(path)
            check.equal(set(index.entries), set(names))
            for name in names:
                weight, scale, bias = payloads[name]
                tensors = capture.q8_safetensors(path, index, name)
                check.equal(tensors[name].shape, [8, 16])
                check.equal(tensors[name].read(path), weight)
                check.equal(tensors[name.removesuffix(".weight") + ".scales"].read(path), scale)
                check.equal(tensors[name.removesuffix(".weight") + ".biases"].read(path), bias)

    def test_q8_reuse_refuses_non_q8_or_incomplete_entries(self) -> None:
        entry = self.capture.ResidentEntry(
            name="lm_head.weight",
            dtype=1,
            file_offset=0,
            size_bytes=2,
            shape=(1, 1, 0, 0),
            scale_offset=0,
            scale_size=0,
            bias_offset=0,
            bias_size=0,
        )
        index = self.capture.ResidentIndex(24, 2, {"lm_head.weight": entry})
        with tempfile.TemporaryDirectory() as temporary:
            path = pathlib.Path(temporary) / "weights.bin"
            path.write_bytes(b"\0\0")
            with check.raises(ValueError, match="Q8"):
                self.capture.q8_safetensors(path, index, "lm_head.weight")

    def test_snapshot_manifest_has_only_reduced_sources_and_q8_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            config = root / "config.json"
            config.write_text(json.dumps({"text_config": {"vocab_size": 248320}}))
            output = root / "out"
            result = self.capture.write_snapshot_metadata(
                output=output,
                config_source=config,
                mtp_source=root / "mtp.safetensors",
                base_weights=root / "base.bin",
                tensor_names=["mtp.fc_hidden.weight", "lm_head.weight"],
                q8_digests={"lm_head.weight": hashlib.sha256(b"head").hexdigest()},
            )
            check.equal(result["quantization"]["bits"], 4)
            check.equal(result["quantization"]["lm_head"]["bits"], 8)
            check.equal(result["quantization"]["model.language_model.embed_tokens"]["bits"], 8)
            index = json.loads((output / "model.safetensors.index.json").read_text())
            check.equal(set(index["weight_map"].values()), {"model-00001-of-00001.safetensors"})
            provenance = json.loads((output / "reduction.json").read_text())
            check.equal(provenance["q8_byte_preservation"], "copied-resident-ranges")


if __name__ == "__main__":
    unittest.main()
