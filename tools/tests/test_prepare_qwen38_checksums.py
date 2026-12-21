#!/usr/bin/env python3
"""Reproducible offline tests for SHA-256 + UTC timestamp logging in `tools/prepare_qwen38.py`.

Exercises `prepare_qwen38.main()` end-to-end against a synthetic Qwen 3.8 Flash Next
checkpoint served from a local loopback HTTP server on 127.0.0.1 over real `curl`
fetches, with `OUTPUT_SHARD_BYTES = 1` so `release_durable_sources()` deletes the
first source shard immediately after its tensors flush — proving `INPUT` checksums
are recorded before conversion/deletion and `OUTPUT` checksums match the finished
snapshot files on disk.

    python3 -m unittest tools.tests.test_prepare_qwen38_checksums -v
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


try:
    import ml_dtypes
    import numpy as np
    from safetensors.numpy import save_file

    DEPS_ERROR = ""
except ImportError as exc:  # pragma: no cover - environment, not logic
    ml_dtypes = np = save_file = None
    DEPS_ERROR = str(exc)

THIRD_PARTY_DEPENDENCIES = {"ml_dtypes", "numpy", "safetensors"}
IMPORT_FAILURE = ""
try:
    with mock.patch.object(sys, "path", [str(pathlib.Path(__file__).resolve().parents[2]), *sys.path]):
        from tools import prepare_qwen38 as prepare

    PREPARE_ERROR = ""
except SystemExit as exc:
    prepare = None
    message = str(exc)
    missing = re.match(r"^missing dependency: No module named ['\"]?([A-Za-z0-9_.]+)", message)
    if missing is not None and missing.group(1).split(".")[0] in THIRD_PARTY_DEPENDENCIES:
        PREPARE_ERROR = message
    else:
        PREPARE_ERROR = ""
        IMPORT_FAILURE = f"prepare_qwen38 import raised SystemExit: {message}"
except Exception as exc:
    prepare = None
    PREPARE_ERROR = ""
    IMPORT_FAILURE = f"prepare_qwen38 import failed: {exc!r}"

UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def requires_deps(obj):
    reason = DEPS_ERROR or PREPARE_ERROR
    return unittest.skipIf(reason, f"prepare_qwen38 or deps unavailable: {reason}")(obj)


class PrepareQwen38ImportTests(unittest.TestCase):
    @unittest.skipUnless(IMPORT_FAILURE, "prepare_qwen38 imported cleanly")
    def test_prepare_module_import_failure_is_reported(self) -> None:
        self.fail(IMPORT_FAILURE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_checksum_log(path: pathlib.Path) -> list[tuple[str, str, str, int, str]]:
    entries = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        if len(parts) != 5:
            raise ValueError(f"malformed checksum line: {raw!r}")
        stamp, stage, digest, size_str, name = parts
        entries.append((stamp, stage, digest, int(size_str), name))
    return entries


class _FixtureHandler(http.server.BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _lookup(self) -> bytes | None:
        return self.files.get(self.path)

    def do_HEAD(self) -> None:  # noqa: N802
        data = self._lookup()
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        data = self._lookup()
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            spec = rng[len("bytes=") :]
            start_s, _, end_s = spec.partition("-")
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else len(data) - 1
            end = min(end, len(data) - 1)
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _start_server(files: dict[str, bytes]):
    handler = type("FixtureHandler", (_FixtureHandler,), {"files": files})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _build_fixture(scratch: pathlib.Path) -> dict[str, bytes]:
    rng = np.random.default_rng(42)

    def bf16(shape):
        return (rng.random(shape, dtype=np.float32) * 0.5).astype(ml_dtypes.bfloat16)

    shard1_path = scratch / "src-1.safetensors"
    shard2_path = scratch / "src-2.safetensors"
    shard1_tensors = {
        "model.language_model.layers.0.hc_norm.weight": bf16((64,)),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": bf16((2, 128, 64)),
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": bf16((30, 4)),
    }
    shard2_tensors = {
        "model.language_model.layers.0.mlp.experts.down_proj": bf16((2, 64, 64)),
        "model.language_model.layers.0.linear_attn.norm.weight": bf16((64,)),
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight": bf16((30, 4)),
    }
    save_file(shard1_tensors, str(shard1_path))
    save_file(shard2_tensors, str(shard2_path))

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    weight_map = {}
    for key in shard1_tensors:
        weight_map[key] = s1_name
    for key in shard2_tensors:
        weight_map[key] = s2_name

    s1_bytes = shard1_path.read_bytes()
    s2_bytes = shard2_path.read_bytes()
    index_bytes = json.dumps(
        {
            "metadata": {"total_size": len(s1_bytes) + len(s2_bytes)},
            "weight_map": weight_map,
        }
    ).encode("utf-8")
    config_bytes = json.dumps(
        {
            "model_type": "qwen4_exp",
            "text_config": {
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 10,
                "make_ngram_vocab_size_divisible_by": 8,
                "vocab_size": 128,
                "ngram_size": 3,
                "ple_embed_dim": 16,
                "eos_token_id": 2,
            },
        }
    ).encode("utf-8")
    tok_json = b'{"version": "1.0", "model": {"vocab": {"<eos>": 2}}}'
    tok_cfg = b'{"eos_token": "<eos>"}'

    repo_prefix = f"/{prepare.REPO}"
    return {
        f"{repo_prefix}/raw/main/model.safetensors.index.json": index_bytes,
        f"{repo_prefix}/raw/main/config.json": config_bytes,
        f"{repo_prefix}/resolve/main/{s1_name}": s1_bytes,
        f"{repo_prefix}/resolve/main/{s2_name}": s2_bytes,
        f"{repo_prefix}/resolve/main/tokenizer.json": tok_json,
        f"{repo_prefix}/resolve/main/tokenizer_config.json": tok_cfg,
    }


@requires_deps
class PrepareQwen38ChecksumTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="tt-qwen38-cksum-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.fixture_dir = self.root / "fixture"
        self.fixture_dir.mkdir()
        self.files = _build_fixture(self.fixture_dir)
        self.server, self.base_url = _start_server(self.files)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)

    def test_end_to_end_logs_inputs_before_deletion_and_outputs_after_finish(self) -> None:
        snap = self.root / "snapshot"
        work = self.root / "work"
        log_path = self.root / "logs" / "qwen38.checksums.log"

        argv = [
            "prepare_qwen38.py",
            "--bits",
            "4",
            "--rest-8bit",
            "--fetch-workers",
            "1",
            "--endpoint",
            self.base_url,
            "--output",
            str(snap),
            "--work",
            str(work),
            "--checksum-log",
            str(log_path),
        ]
        # Force a flush after shard 1 so release_durable_sources deletes src-1 before finish.
        with (
            mock.patch.object(prepare, "OUTPUT_SHARD_BYTES", 1),
            mock.patch.object(sys, "argv", argv),
        ):
            rc = prepare.main()

        check.equal(rc, 0)
        if not log_path.is_file():
            self.fail(f"Missing checksum log at {log_path}")
        if (snap / "qwen38.checksums.log").exists():
            self.fail(f"Unexpected checksum log inside {snap}")

        # Both source shards were deleted from --work after conversion.
        check.equal(list(work.glob("*.safetensors")), [])

        entries = parse_checksum_log(log_path)
        for stamp, stage, digest, size, name in entries:
            if UTC_RE.search(stamp) is None:
                self.fail(f"non-UTC timestamp for {name}: {stamp}")
            check.contains(stage, ("INPUT", "OUTPUT"))
            if SHA256_RE.search(digest) is None:
                self.fail(f"invalid SHA-256 for {name}: {digest}")
            if size <= 0:
                self.fail(f"Expected positive size for {name}, got {size}")

        inputs = {
            name: (idx, digest, size) for idx, (_, stage, digest, size, name) in enumerate(entries) if stage == "INPUT"
        }

        outputs = {
            name: (idx, digest, size) for idx, (_, stage, digest, size, name) in enumerate(entries) if stage == "OUTPUT"
        }

        repo_prefix = f"/{prepare.REPO}"
        expected_inputs = {
            "model.safetensors.index.json": self.files[f"{repo_prefix}/raw/main/model.safetensors.index.json"],
            "config.json": self.files[f"{repo_prefix}/raw/main/config.json"],
            "model-00001-of-00002.safetensors": self.files[
                f"{repo_prefix}/resolve/main/model-00001-of-00002.safetensors"
            ],
            "model-00002-of-00002.safetensors": self.files[
                f"{repo_prefix}/resolve/main/model-00002-of-00002.safetensors"
            ],
            "tokenizer.json": self.files[f"{repo_prefix}/resolve/main/tokenizer.json"],
            "tokenizer_config.json": self.files[f"{repo_prefix}/resolve/main/tokenizer_config.json"],
        }
        check.equal(set(inputs.keys()), set(expected_inputs.keys()))
        for name, raw in expected_inputs.items():
            _, digest, size = inputs[name]
            check.equal(digest, sha256_bytes(raw), name)
            check.equal(size, len(raw), name)

        # Every input shard must be logged before any output file is finalized.
        max_input_idx = max(idx for idx, _, _ in inputs.values())
        min_output_idx = min(idx for idx, _, _ in outputs.values())
        if max_input_idx >= min_output_idx:
            self.fail(f"Inputs must precede outputs, got {max_input_idx=} and {min_output_idx=}")

        disk_outputs = {p.name: p.read_bytes() for p in snap.iterdir() if p.is_file()}
        check.contains("model.safetensors.index.json", disk_outputs)
        check.contains("ngram_table.bin", disk_outputs)
        check.contains("ple_constants.json", disk_outputs)
        check.contains("config.json", disk_outputs)
        check.contains("conversion.json", disk_outputs)
        check.contains("tokenizer.json", disk_outputs)
        check.contains("tokenizer_config.json", disk_outputs)
        if not any(name.endswith(".safetensors") for name in disk_outputs):
            self.fail(f"No safetensors outputs in {snap}")

        check.equal(set(outputs.keys()), set(disk_outputs.keys()))
        for name, raw in disk_outputs.items():
            _, digest, size = outputs[name]
            check.equal(digest, sha256_bytes(raw), name)
            check.equal(size, len(raw), name)

    def test_default_checksum_log_stays_outside_snapshot_dir(self) -> None:
        snap = self.root / "snap-default"
        work = self.root / "work-default"
        default_log = self.root / "snap-default.checksums.log"

        argv = [
            "prepare_qwen38.py",
            "--bits",
            "4",
            "--endpoint",
            self.base_url,
            "--output",
            str(snap),
            "--work",
            str(work),
        ]
        with mock.patch.object(sys, "argv", argv):
            rc = prepare.main()

        check.equal(rc, 0)
        if not default_log.is_file():
            self.fail(f"Missing default checksum log at {default_log}")
        check.equal([p.name for p in snap.glob("*.log")], [])

    def test_resumed_complete_shard_still_logs_input_checksum(self) -> None:
        work = self.root / "work-resume"
        work.mkdir()
        shard_name = "model-00001-of-00002.safetensors"
        raw = self.files[f"/{prepare.REPO}/resolve/main/{shard_name}"]
        (work / shard_name).write_bytes(raw)
        log_path = self.root / "resume.checksums.log"
        logger = prepare.ChecksumLogger(log_path)

        got = prepare.download(shard_name, work, expected_size=len(raw), logger=logger)
        check.equal(got, work / shard_name)
        entries = parse_checksum_log(log_path)
        check.equal(len(entries), 1)
        stamp, stage, digest, size, name = entries[0]
        if UTC_RE.search(stamp) is None:
            self.fail(f"Invalid stamp: {stamp!r}")
        check.equal(stage, "INPUT")
        check.equal(digest, sha256_bytes(raw))
        check.equal(size, len(raw))
        check.equal(name, shard_name)

    def test_checksum_logger_is_thread_safe_and_utc_under_berlin_tz(self) -> None:
        import time as _time

        saved_tz = os.environ.get("TZ")
        os.environ["TZ"] = "Europe/Berlin"
        _time.tzset()
        try:
            log_path = self.root / "threaded.checksums.log"
            logger = prepare.ChecksumLogger(log_path)

            def worker(idx: int) -> None:
                logger.log_bytes("INPUT", f"payload-{idx}".encode("utf-8"), f"shard-{idx}.bin")

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            entries = parse_checksum_log(log_path)
            check.equal(len(entries), 16)
            for stamp, stage, digest, _size, name in entries:
                if UTC_RE.search(stamp) is None:
                    self.fail(f"Invalid stamp: {stamp!r}")
                check.equal(stage, "INPUT")
                if SHA256_RE.search(digest) is None:
                    self.fail(f"Invalid digest: {digest!r}")
                if not name.startswith("shard-"):
                    self.fail(f"Invalid shard name {name!r}")
        finally:
            if saved_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = saved_tz
            _time.tzset()

    def test_index_shard_names_are_restricted_to_one_filename(self) -> None:
        for bad in (
            "",
            ".",
            "..",
            "../escape.safetensors",
            "/absolute.safetensors",
            "nested/shard.safetensors",
            "nested\\shard.safetensors",
            "shard.safetensors?query",
            "shard.safetensors#fragment",
            "shard.safetensors\n",
            "shard\x00.safetensors",
        ):
            with self.subTest(shard=bad):
                with check.raises(ValueError):
                    prepare.validated_shard_name(bad)
        check.equal(
            prepare.validated_shard_name("model-00001-of-00002.safetensors"),
            "model-00001-of-00002.safetensors",
        )

    def test_partial_n_of_m_publication_is_rejected(self) -> None:
        out = self.root / "publication"
        out.mkdir()
        save_file(
            {"tensor.one": np.arange(4, dtype=np.float32)},
            str(out / "model-00001-of-00002.safetensors"),
        )
        with check.raises(ValueError):
            prepare.rebuild_finished_index(out)

        save_file(
            {"tensor.two": np.arange(4, dtype=np.float32)},
            str(out / "model-00002-of-00002.safetensors"),
        )
        index = prepare.rebuild_finished_index(out)
        check.equal(set(index["weight_map"]), {"tensor.one", "tensor.two"})

        (out / "model-00002-of-00002.safetensors").unlink()
        if prepare.snapshot_completion_problem(out, index) is None:
            self.fail("expected missing second shard to be reported incomplete")

    def test_shipped_manifest_covers_the_pinned_checkpoint(self) -> None:
        manifest = json.loads(
            pathlib.Path(prepare.__file__).resolve().with_name("qwen38_shards.sha256.json").read_text()
        )
        expected = {
            f"model-{index:05d}-of-00131.safetensors" for index in range(1, 132)
        }
        check.equal(set(manifest), expected)
        for name, digest in manifest.items():
            if SHA256_RE.match(digest) is None:
                self.fail(f"invalid manifest digest for {name}: {digest!r}")


if __name__ == "__main__":
    unittest.main()
