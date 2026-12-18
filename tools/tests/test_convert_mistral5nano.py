#!/usr/bin/env python3
"""Offline tests for the Mistral 5 Nano converter/splitter."""

from __future__ import annotations

import unittest

import ml_dtypes
import numpy as np

from tools import convert_mistral5nano as convert


PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


class GeometryTests(unittest.TestCase):
    def test_pattern_collapses_seventy_two_sublayers_to_forty_blocks(self) -> None:
        geometry = convert.Geometry.from_params({"n_layers": 72, "hybrid_layer_pattern": PATTERN})
        self.assertEqual(len(geometry.blocks), 40)
        self.assertEqual(len(geometry.sublayer_to_block), 72)
        self.assertEqual(len(geometry.moe_blocks), 28)
        self.assertEqual(len(geometry.sparse_blocks), 8)
        self.assertEqual(
            convert.subset_counts(geometry.mixers, geometry.ffns),
            {
                "mixers": 40,
                "gdp": 32,
                "sparse": 8,
                "ffn": 32,
                "moe": 28,
                "dense": 4,
                "no_ffn": 8,
            },
        )
        self.assertEqual(geometry.sublayer_to_block[0], 0)
        self.assertEqual(geometry.sublayer_to_block[1], 0)
        self.assertEqual(geometry.sublayer_to_block[5], 3)
        self.assertEqual(geometry.sublayer_to_block[6], 3)
        self.assertEqual(geometry.sublayer_to_block[12], 7)
        self.assertEqual(geometry.sublayer_to_block[-1], 39)


class SplitPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geometry = convert.Geometry.from_params({"n_layers": 72, "hybrid_layer_pattern": PATTERN})

    def spec(self, name: str, shape: tuple[int, ...]) -> convert.SplitSpec:
        return convert.split_spec_for(name, shape, self.geometry)

    def test_expert_and_ffn_splits(self) -> None:
        self.assertEqual(self.spec("layers.34.shared_experts.w1.weight", (4096, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.34.shared_experts.w2.weight", (3072, 4096)).dim, 1)
        self.assertEqual(self.spec("layers.1.ffn.ffn.w1.weight", (12288, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.1.ffn.ffn.w2.weight", (3072, 12288)).dim, 1)
        self.assertEqual(self.spec("tok_embeddings.weight", (262144, 3072)).dim, 0)

    def test_sparse_attention_replicates_the_single_kv_head(self) -> None:
        self.assertEqual(self.spec("layers.5.attention.wk.weight", (256, 3072)).dim, None)
        self.assertEqual(self.spec("layers.5.attention.wv.weight", (256, 3072)).dim, None)
        self.assertEqual(self.spec("layers.5.attention.wq.weight", (4096, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.5.attention.wo.weight", (3072, 4096)).dim, 1)
        self.assertEqual(
            self.spec("layers.5.attention.indexer.wq_b.weight", (512, 3072)).dim,
            None,
        )

    def test_gdp_attention_splits_heads_and_o_projection(self) -> None:
        self.assertEqual(self.spec("layers.7.attention.wq.weight", (3072, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.7.attention.wk.weight", (9216, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.7.attention.wv.weight", (4608, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.7.attention.wo.weight", (3072, 1536)).dim, 1)
        self.assertEqual(self.spec("layers.7.attention.wo_gate.weight", (1536, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.7.attention.w_beta.weight", (72, 3072)).dim, 0)
        self.assertEqual(self.spec("layers.7.attention.w_decay.weight", (24, 3072)).dim, 0)

    def test_mtp_and_vision(self) -> None:
        self.assertEqual(self.spec("mtp_layers.0.attention.wq.weight", (4096, 3072)).dim, 0)
        self.assertEqual(self.spec("mtp_layers.0.attention.wo.weight", (3072, 4096)).dim, 1)
        self.assertEqual(self.spec("mtp_layers.0.attention.wk.weight", (256, 3072)).dim, None)
        self.assertEqual(self.spec("mtp_linear.weight", (3072, 6144)).dim, None)
        self.assertEqual(
            self.spec(
                "vision_encoder.transformer.layers.0.attention.wq.weight",
                (2048, 2048),
            ).dim,
            0,
        )
        self.assertEqual(
            self.spec(
                "vision_encoder.transformer.layers.0.feed_forward.w2.weight",
                (2048, 6144),
            ).dim,
            1,
        )
        self.assertEqual(
            self.spec("vision_encoder.patch_conv.weight", (2048, 3, 14, 14)).dim,
            None,
        )


class ExpertRecordTests(unittest.TestCase):
    def test_record_is_816_kib_and_keeps_block_scales(self) -> None:
        rng = np.random.default_rng(7)
        w1 = rng.integers(0, 256, size=(4096, 384), dtype=np.uint8)
        w1_scale = rng.integers(0, 256, size=(4096, 24), dtype=np.uint8)
        w2 = rng.integers(0, 256, size=(768, 2048), dtype=np.uint8)
        w2_scale = rng.integers(0, 256, size=(768, 128), dtype=np.uint8)
        for rank in range(4):
            record = convert.expert_records_for_rank(w1, w1_scale, w2, w2_scale, rank)
            self.assertEqual(len(record), convert.EXPERT_RECORD_BYTES)
            self.assertEqual(record[:16], w1[rank * 1024, :16].tobytes())
            self.assertEqual(record[16], w1_scale[rank * 1024, 0])
            self.assertEqual(record[17:33], w1[rank * 1024, 16:32].tobytes())
            w2_offset = convert.EXPERT_W1_BYTES
            self.assertEqual(
                record[w2_offset : w2_offset + 16],
                w2[0, rank * 512 : rank * 512 + 16].tobytes(),
            )
            self.assertEqual(
                record[w2_offset + 16],
                w2_scale[0, rank * 32],
            )


class MXFP8Tests(unittest.TestCase):
    def test_quantization_and_block_packing(self) -> None:
        values = np.array(
            [[0.25, -0.5, 1.0, 2.0] + [0.0] * 28, [0.5, -0.25, 3.0, 1.5] + [0.0] * 28],
            dtype=np.float32,
        )
        bf16 = values.astype(ml_dtypes.bfloat16).view(np.uint16)
        qscale = np.array([[0.5], [2.0]], dtype=np.float32)
        qweight, exponents = convert.make_mxfp8(bf16, qscale)
        self.assertEqual(qweight.shape, (2, 32))
        self.assertEqual(qweight.dtype, np.uint8)
        self.assertEqual(exponents.shape, (2, 1))
        self.assertEqual(exponents.dtype, np.uint8)
        np.testing.assert_array_equal(exponents, np.array([[126], [128]], np.uint8))
        packed = convert.pack_mxfp8(qweight, exponents)
        self.assertEqual(packed.shape, (2, 33))
        np.testing.assert_array_equal(packed[:, :32], qweight)
        np.testing.assert_array_equal(packed[:, 32], exponents[:, 0])

    def test_non_power_of_two_scale_is_rejected(self) -> None:
        values = np.zeros((2, 32), dtype=np.uint16)
        with self.assertRaises(convert.ConversionError):
            convert.make_mxfp8(values, np.array([[0.6], [1.0]], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
