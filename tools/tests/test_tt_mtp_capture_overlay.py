#!/usr/bin/env python3
"""Offline contract tests for the pinned-TT capture overlay and artifact validator."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import re
import struct
import tempfile
import unittest

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


TOOLS = pathlib.Path(__file__).resolve().parents[1]
CAPTURE = TOOLS / "tt-mtp-capture"
VALIDATOR_PATH = CAPTURE / "validate_capture.py"


def load_validator():
    spec = importlib.util.spec_from_file_location("tt_mtp_validate_capture", VALIDATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class CaptureOverlayTests(unittest.TestCase):
    def test_overlay_is_scoped_to_required_tt_diagnostics(self) -> None:
        patch = (CAPTURE / "capture.patch").read_text()
        changed = {line[6:].strip() for line in patch.splitlines() if line.startswith("+++ b/")}
        check.equal(
            changed,
            {
                "sources/Engines/Qwen38FlashNext/Runtime/Inference/Model+Loading.swift",
                "sources/Engines/Qwen38FlashNext/Runtime/Inference/RealForwardRunner+MTP38.swift",
                "sources/Engines/Qwen38FlashNext/Runtime/Inference/RealForwardRunner+PrefillProjection.swift",
                "sources/Engines/Qwen38FlashNext/Runtime/Inference/GoldenCaptureStore.swift",
                "sources/TinyTitanRepack/Core/Planning/RepackPlanner.swift",
                "Package.swift",
            },
        )
        check.contains("guard loadFamily == .qwen38flash || loadFamily == .qwen38flashMTP", patch)
        check.contains('name == "model.language_model.embed_tokens.weight" || name == "lm_head.weight"', patch)
        entry = (CAPTURE / "swift/TTMTPCapture.swift").read_text()
        check.contains("captureFirstDraftMTP38", patch)
        check.contains("prefillChunkTokens: 32", entry)
        check.contains("forceLogitsHead: true", entry)
        check.contains("recordDraftToken", patch)

    def test_overlay_reuses_existing_activation_and_router_hooks(self) -> None:
        patch = (CAPTURE / "capture.patch").read_text()
        for existing in (
            '"L\\(L)_in"',
            '"L\\(L)_qpacked"',
            '"L\\(L)_vraw"',
            '"L\\(layer)_attn_out"',
            '"L\\(layer)_mlp_in"',
            '"L\\(layer)_mlp_out"',
            '"L\\(L)_rows_after"',
            "capturePrefillRouters",
        ):
            check.contains("+" + existing, patch, absent=True)
        compact = " ".join(re.sub(r"(?m)^\+", "", patch).split())
        check.contains('dumpActivationPrivate( "target_hidden"', compact)
        check.contains('dumpActivationPrivate( "prefc_fused"', compact)
        check.contains('dumpActivationPrivate( "mixer_output"', compact)


class CaptureArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = load_validator()

    def write_valid_capture(self, root: pathlib.Path) -> dict:
        tensors = {}
        for field, (dtype, count) in self.validator.CAPTURE_FIELDS.items():
            name = field + "." + dtype
            if dtype == "f16":
                payload = struct.pack("<" + "e" * count, *([0.25] * count))
            elif dtype == "u32":
                payload = struct.pack("<" + "I" * count, *range(count))
            else:
                raise AssertionError(dtype)
            (root / name).write_bytes(payload)
            tensors[field] = {
                "path": name,
                "dtype": dtype,
                "count": count,
                "sha256": self.validator.sha256_bytes(payload),
            }
        (root / "draft_token.txt").write_text("5513\n")
        manifest = {
            "format": "ttdd-tt-mtp-first-draft-v1",
            "tt_revision": self.validator.TT_REVISION,
            "prompt_token_ids": [100],
            "boundary_token_id": 3709,
            "start_position": 0,
            "predict_next": True,
            "draft_token_id": 5513,
            "tensors": tensors,
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    def test_valid_capture_has_every_field_and_expected_shape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            manifest = self.write_valid_capture(root)
            result = self.validator.validate_capture(root)
            check.equal(result["draft_token_id"], 5513)
            check.equal(set(result["tensors"]), set(self.validator.CAPTURE_FIELDS))
            check.equal(result["tensors"]["qpacked"]["count"], 12288)
            check.equal(result["tensors"]["vraw"]["count"], 512)
            check.equal(result["tensors"]["target_hidden"]["count"], 10240)
            check.equal(manifest["boundary_token_id"], 3709)

    def test_capture_rejects_missing_nonfinite_truncated_or_wrong_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            manifest = self.write_valid_capture(root)
            (root / manifest["tensors"]["vraw"]["path"]).unlink()
            with check.raises(ValueError, match="vraw"):
                self.validator.validate_capture(root)
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            manifest = self.write_valid_capture(root)
            path = root / manifest["tensors"]["mlp_input"]["path"]
            payload = struct.pack("<e", math.inf) * 2560
            path.write_bytes(payload)
            manifest["tensors"]["mlp_input"]["sha256"] = self.validator.sha256_bytes(payload)
            (root / "manifest.json").write_text(json.dumps(manifest))
            with check.raises(ValueError, match="non-finite|sha256|size"):
                self.validator.validate_capture(root)
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            manifest = self.write_valid_capture(root)
            manifest["prompt_token_ids"] = [101]
            (root / "manifest.json").write_text(json.dumps(manifest))
            with check.raises(ValueError, match="prompt"):
                self.validator.validate_capture(root)
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            manifest = self.write_valid_capture(root)
            path = root / manifest["tensors"]["route_ids"]["path"]
            path.write_bytes(path.read_bytes()[:-4])
            with check.raises(ValueError, match="route_ids"):
                self.validator.validate_capture(root)

    def test_capture_rejects_draft_token_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            self.write_valid_capture(root)
            (root / "draft_token.txt").write_text("3709\n")
            with check.raises(ValueError, match="draft token"):
                self.validator.validate_capture(root)


if __name__ == "__main__":
    unittest.main()
