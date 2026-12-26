"""Offline tests for the detached OpenCode CLI reality-check orchestrator."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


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
        self.assertTrue(runner.cell_is_complete(complete))
        self.assertFalse(runner.cell_is_complete(interrupted))
        self.assertFalse(runner.cell_is_complete(missing_stream))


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
            self.assertAlmostEqual(stream["decode_s"], 400.0, places=3)
            self.assertAlmostEqual(stream["prefill_s"], 50.0, places=3)
            self.assertAlmostEqual(stream["ttft_s"], 50.0, places=3)
            self.assertAlmostEqual(stream["tok_per_s_decode"], 1.0, places=3)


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
            self.assertEqual(out, target)
            cfg = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(cfg["mcp"], {})
            self.assertEqual(cfg["provider"], {"ttdd-mistral": {"name": "TTDD"}})


if __name__ == "__main__":
    unittest.main()
