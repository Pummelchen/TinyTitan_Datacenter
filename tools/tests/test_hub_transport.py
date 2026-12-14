"""Offline regression checks for TTDD model downloads."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2]), *sys.path]):
    from tools import fetch_promoted_subset as subset
    from tools import hub_transport


class HubTransferTests(unittest.TestCase):
    def test_https_is_required_before_any_network_io(self):
        with patch.object(subprocess, "run") as run:
            for endpoint in ("http://example.org", "file:///local", "https:///empty"):
                with self.assertRaises(ValueError):
                    hub_transport.metadata(endpoint, timeout=1)
            run.assert_not_called()

    def test_exact_range_and_redirect_protocol(self):
        with patch.object(subprocess, "run") as run:
            run.return_value.stdout = b"ab"
            data = hub_transport.download("https://example.org/model", timeout=10, span=(8, 9))
            self.assertEqual(data, b"ab")
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--proto-redir") + 1], "=https")
            self.assertEqual(command[command.index("--range") + 1], "8-9")
            run.return_value.stdout = b"a"
            with self.assertRaises(ValueError):
                hub_transport.download("https://example.org/model", timeout=10, span=(8, 9))

    def test_concurrent_shards_and_dry_run(self):
        names = ["a.mlp.gate.weight", "b.mlp.gate.weight"]
        index = {"weight_map": {name: str(i) for i, name in enumerate(names)}}
        header = {name: {"dtype": "BF16", "data_offsets": [0, 2], "shape": [1]} for name in names}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(subset, "metadata", return_value=index),
            patch.object(subset, "shard_header", return_value=(32, header)),
            patch.object(subset, "fetch", return_value=b"ab") as fetch,
        ):
            output = Path(directory) / "new"
            args = ["fetch_promoted_subset", "--output", str(output)]
            with patch.object(sys, "argv", [*args, "--dry-run"]):
                self.assertEqual(subset.main(), 0)
            self.assertFalse(output.exists())
            fetch.assert_not_called()
            with patch.object(sys, "argv", args):
                self.assertEqual(subset.main(), 0)
            self.assertEqual(fetch.call_count, 2)
            for call in fetch.call_args_list:
                self.assertEqual(call.args[1:], (40, 41))
            for name in names:
                self.assertEqual((output / f"{name}.bin").read_bytes(), b"ab")


if __name__ == "__main__":
    unittest.main()
