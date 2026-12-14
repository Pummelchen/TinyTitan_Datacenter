import os
from pathlib import Path
import subprocess
import tempfile
import unittest


if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


class ThroughputLedgerTests(unittest.TestCase):
    def test_ledger_requests_full_warmup_window_and_reports_slowest_rank_rate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_ssh = root / "ssh"
            ssh_log = root / "ssh.log"
            fake_ssh.write_text(
                """#!/usr/bin/python3
import os
import sys

command = " ".join(sys.argv[1:])
with open(os.environ["SSH_LOG"], "a", encoding="utf-8") as stream:
    stream.write(command + "\\n")
if command.endswith(" true"):
    raise SystemExit(0)
if "stat -f %Su" in command:
    print("root")
elif "route -n get default" in command:
    print("en1")
elif "sysctl -n vm.swapusage" in command:
    print("total = 0.00M used = 0.00M free = 0.00M")
elif "pgrep -x ttdd" in command:
    print("0")
elif "[ -r /dev/bpf0 ]" in command and "[ -w /dev/bpf0 ]" in command:
    print("ok")
elif "nohup" in command:
    print("launched")
elif "python3 -c" in command:
    if "slowestRankTokensPerSecond" in command:
        print("2.331 4066.0 0.0 True [5513, 6, 220, 220, 104980, 109120]")
    else:
        print("2.244 4066.0 0.0 [5513, 6, 220, 220, 104980, 109120]")
else:
    raise SystemExit(2)
""",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = f"{root}:{environment['PATH']}"
            environment["SSH_LOG"] = str(ssh_log)
            script = Path(__file__).resolve().parents[1] / "throughput_ledger.sh"
            result = subprocess.run(
                ["zsh", str(script), "bin/ttdd-test", "harness-test", "64"],
                text=True,
                capture_output=True,
                env=environment,
                timeout=15,
                check=False,
            )
            check.equal(result.returncode, 0, result.stdout + result.stderr)
            check.equal(result.stdout.count("2.331"), 4, result.stdout)
            check.contains("2.244", result.stdout, absent=True)
            check.equal(result.stdout.count("windowComplete=True"), 4, result.stdout)
            launches = [line for line in ssh_log.read_text(encoding="utf-8").splitlines() if "nohup" in line]
            check.equal(len(launches), 4)
            for launch in launches:
                check.contains("--max-tokens 64 --decode-warmup 16 --decode-window 47", launch)


if __name__ == "__main__":
    unittest.main()
