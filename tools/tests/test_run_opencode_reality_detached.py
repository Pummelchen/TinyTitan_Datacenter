"""Offline tests for the detached OpenCode CLI reality-check orchestrator."""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


TOOLS_DIR = Path(__file__).resolve().parents[1]
SCRIPT = TOOLS_DIR / "run_opencode_reality_detached.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("run_opencode_reality_detached", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


runner = load_runner()


class CellCompletionTests(unittest.TestCase):
    def test_complete_only_when_all_streams_exit_zero_with_output(self):
        complete = {
            "n_streams": 2,
            "total_output_tokens": 20,
            "streams": [
                {"exit_code": 0, "output_tokens": 10},
                {"exit_code": 0, "output_tokens": 10},
            ],
        }
        interrupted = {
            "n_streams": 2,
            "total_output_tokens": 0,
            "streams": [
                {"exit_code": 143, "output_tokens": 0},
                {"exit_code": 143, "output_tokens": 0},
            ],
        }
        missing_stream = {
            "n_streams": 2,
            "total_output_tokens": 10,
            "streams": [{"exit_code": 0, "output_tokens": 10}],
        }
        assert runner.cell_is_complete(complete)
        assert not runner.cell_is_complete(interrupted)
        assert not runner.cell_is_complete(missing_stream)


class BackfillTests(unittest.TestCase):
    def test_backfill_uses_opencode_event_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            replies = out_dir / "full_replies"
            replies.mkdir()
            jsonl = replies / "loss0_streams1_s1_swift_vs_cpp.jsonl"
            events = [
                {"type": "step_start", "timestamp": 1_000_000},
                {"type": "reasoning", "timestamp": 1_400_000},
                {"type": "step_finish", "timestamp": 1_400_000},
            ]
            jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            stream = {
                "wall_s": 450.0,
                "output_tokens": 400,
                "ttft_s": 450.0,
                "tok_per_s_decode": 999.0,
                "markdown_file": "full_replies/loss0_streams1_s1_swift_vs_cpp.md",
            }
            runner.backfill_stream_event_metrics(out_dir, stream)
            assert abs(stream["decode_s"] - 400.0) < 5e-4
            assert abs(stream["prefill_s"] - 50.0) < 5e-4
            assert abs(stream["ttft_s"] - 50.0) < 5e-4
            assert abs(stream["tok_per_s_decode"] - 1.0) < 5e-4


class TestConfigTests(unittest.TestCase):
    def test_prepare_test_opencode_config_disables_mcp_and_keeps_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "opencode.jsonc"
            target = root / "opencode-test.json"
            source.write_text(
                json.dumps(
                    {
                        "provider": {"ttdd-mistral": {"name": "TTDD"}},
                        "mcp": {"gitea": {"enabled": True}},
                    }
                ),
                encoding="utf-8",
            )
            out = runner.prepare_test_opencode_config(source=source, target=target)
            assert out == target
            cfg = json.loads(target.read_text(encoding="utf-8"))
            assert cfg["mcp"] == {}
            assert cfg["provider"] == {"ttdd-mistral": {"name": "TTDD"}}


class V2ProfileSafetyTests(unittest.TestCase):
    def test_v2_command_is_explicit_and_never_uses_fallback(self):
        with self.assertRaises(ValueError):
            runner.validate_profile_binary("v2", "./mistral-run/ttdd-test")
        command = runner.serve_command_for_tier(
            0, "./mistral-run/ttdd", 0, "node1", "/tmp/v2.log", profile="v2"
        )
        self.assertIn("--engine mistral-v2", command)
        self.assertIn("--mistral-serving continuous-sixteen", command)
        self.assertIn("--v2-artifacts", command)
        self.assertNotIn("continuous-four", command)
        self.assertNotIn("ttdd-test", command)
        v1 = runner.serve_command_for_tier(
            0, "./mistral-run/ttdd-test", 0, "node1", "/tmp/v1.log", profile="v1"
        )
        self.assertIn("--engine mistral", v1)
        self.assertIn("continuous-four", v1)
        self.assertEqual(runner.reality_log_path("v1", 0, 0), "/tmp/oc_reality_loss0_r0.log")
        self.assertEqual(runner.reality_log_path("v2", 0, 0), "/tmp/oc_reality_v2_loss0_r0.log")

    def test_profile_resume_selection_and_eight_prompt_swarm(self):
        v1 = {"loss_pct": 0, "n_streams": 1}
        v2 = {"profile": "v2", "loss_pct": 0, "n_streams": 1}
        self.assertEqual(runner.select_profile_cells([v1], "v1"), [v1])
        self.assertEqual(runner.select_profile_cells([v2], "v2"), [v2])
        with self.assertRaises(RuntimeError):
            runner.select_profile_cells([v1], "v2")
        self.assertEqual(len(runner.STREAMS_SPEC), 8)
        self.assertEqual(
            [item[0] for item in runner.STREAMS_SPEC[:4]],
            ["swift_vs_cpp", "rust_vs_c99", "python_vs_csharp", "go_vs_java"],
        )

    def test_worker_cmdline_propagates_v2(self):
        args = argparse.Namespace(
            tiers="0", streams="1,2", stagger_sec=15.0,
            test_binary="./mistral-run/ttdd", v2=True,
            stream_timeout_sec=10.0, stream_idle_timeout_sec=5.0,
            wave_join_grace_sec=2.0,
        )
        command = runner._worker_cmdline(args, Path("/tmp/v2-out"))
        self.assertIn("--v2", command)
        self.assertIn("./mistral-run/ttdd", command)
        self.assertNotIn("./mistral-run/ttdd-test", command)

    def test_v2_hash_guard_checks_all_ranks_and_detects_mismatch(self):
        def fake_hash(rank, path):
            if "ttdd-test" in path:
                return runner.V2_FALLBACK_SHA256
            return "c" * 64

        with mock.patch.object(runner, "_rank_sha256", side_effect=fake_hash) as hash_mock:
            result = runner.verify_v2_hashes("./mistral-run/ttdd")
            self.assertEqual(result, {rank: "c" * 64 for rank in range(4)})
            self.assertEqual(hash_mock.call_count, 12)
        with mock.patch.object(runner, "_rank_sha256", return_value="0" * 64):
            with self.assertRaises(RuntimeError):
                runner.verify_v2_hashes("./mistral-run/ttdd")

    def test_emit_v2_m54_trace_summary_matches_gate_driver_schema(self):
        cells = [
            {
                "profile": "v2",
                "loss_pct": 0,
                "n_streams": 1,
                "total_output_tokens": 900,
                "aggregate_tok_per_s": 33.4,
                "swap_before": "0,0,0,0",
                "swap_after": "0,0,0,0",
                "swapins_before": "0,0,0,0",
                "swapins_after": "0,0,0,0",
                "streams": [{"slot": 1, "exit_code": 0, "output_tokens": 900, "ttft_s": 0.21}],
            },
            {
                "profile": "v2",
                "loss_pct": 0,
                "n_streams": 4,
                "total_output_tokens": 3600,
                "aggregate_tok_per_s": 96.2,
                "swap_before": "0,0,0,0",
                "swap_after": "0,0,0,0",
                "swapins_before": "0,0,0,0",
                "swapins_after": "0,0,0,0",
                "streams": [
                    {"slot": i + 1, "exit_code": 0, "output_tokens": 900, "ttft_s": 0.18}
                    for i in range(4)
                ],
            },
            {
                "profile": "v2",
                "loss_pct": 0,
                "n_streams": 8,
                "total_output_tokens": 7200,
                "aggregate_tok_per_s": 118.5,
                "swap_before": "0,0,0,0",
                "swap_after": "0,0,0,0",
                "swapins_before": "0,0,0,0",
                "swapins_after": "0,0,0,0",
                "streams": [
                    {"slot": i + 1, "exit_code": 0, "output_tokens": 900, "ttft_s": 0.19}
                    for i in range(8)
                ],
            },
        ]
        payload = runner.emit_v2_m54_trace_summary(cells)
        self.assertEqual(payload["task"], "V2-M5.4")
        self.assertAlmostEqual(payload["s1_opencode_tok_s"], 33.4)
        self.assertAlmostEqual(payload["s4_opencode_tok_s"], 96.2)
        self.assertAlmostEqual(payload["s8_swarm_tok_s"], 118.5)
        self.assertAlmostEqual(payload["staggered_ttft_ms"], 180.0)
        self.assertEqual(payload["swapouts_delta"], 0)
        self.assertEqual(payload["ttdd_test_sha256"], runner.V2_FALLBACK_SHA256)


if __name__ == "__main__":
    unittest.main()
