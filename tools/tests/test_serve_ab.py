"""Offline harness checks. Only the test double handles SSH calls."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check

SCRIPT = Path(__file__).resolve().parents[1] / "serve_ab.sh"
FAKE_SSH = r"""#!/bin/sh
printf '%s\0' "$*" >>"$AUDIT_SSH_LOG"
if [ -n "$AUDIT_FAIL_MATCH" ]; then
  case "$*" in *"$AUDIT_FAIL_MATCH"*) exit 42 ;; esac
fi
case "$*" in
  *"stat -f"*) echo root ;;
  *"route -n"*) echo en1 ;;
  *"vm.swapusage"*) echo clean ;;
  *"pgrep -x"*) echo 0 ;;
  *"/dev/bpf0"*) echo ok ;;
  *"nohup"*) echo 12345 ;;
  *"/ready"*) echo 200 ;;
esac
"""


class ServeABTests(unittest.TestCase):
    def run_harness(self, *args, fail_match=""):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "log"
            log.touch()
            for name, body in [("ssh", FAKE_SSH), ("sleep", "#!/bin/sh\nexit 0\n")]:
                path = root / name
                path.write_text(body, encoding="utf-8")
                path.chmod(0o700)
            env = dict(os.environ, PATH=f"{root}:/usr/bin:/bin", AUDIT_SSH_LOG=str(log))
            env["AUDIT_FAIL_MATCH"] = fail_match
            result = subprocess.run(
                ["/bin/zsh", "-f", str(SCRIPT), *args],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return result, log.read_text(encoding="utf-8").split("\0")[:-1]

    def test_invalid_arguments_stop_before_preflight(self):
        for args in [("bad label",), ("trial", "0"), ("trial", "not-an-assignment")]:
            result, commands = self.run_harness(*args)
            if result.returncode == 0:
                self.fail(f"invalid arguments accepted: {args}")
            check.equal(commands, [])

    def test_partial_launch_releases_only_started_ranks(self):
        result, commands = self.run_harness("trial", fail_match="bin/ttdd serve --rank 2 --packages")
        check.equal(result.returncode, 42)
        stops = [command for command in commands if "kill -TERM 12345" in command]
        check.equal(len(stops), 2)
        for rank, command in enumerate(stops):
            check.contains(f"node{rank + 1}", command)
            check.contains(f"serve --rank {rank} ", command)

    def test_stop_failure_does_not_abandon_other_ranks(self):
        result, commands = self.run_harness("trial", fail_match="node1 case")
        if result.returncode == 0:
            self.fail("shutdown failure was hidden")
        check.equal(sum("kill -TERM 12345" in command for command in commands), 4)

    def test_request_transport_failure_stops_launched_ranks(self):
        result, commands = self.run_harness("trial", fail_match="/v1/completions")
        check.equal(result.returncode, 42)
        stops = [command for command in commands if "kill -TERM 12345" in command]
        check.equal(len(stops), 4)
        for rank, command in enumerate(stops):
            check.contains(f"node{rank + 1}", command)
            check.contains(f"serve --rank {rank} ", command)

    def test_shutdown_is_specific_to_each_launched_rank(self):
        result, commands = self.run_harness("trial", "128", "TTDD_TEST_OPTION=1")
        check.equal(result.returncode, 0, result.stderr)
        check.equal(sum("nohup" in command for command in commands), 4)
        check.equal(sum("pkill" in command for command in commands), 0)
        stops = [command for command in commands if "kill -TERM 12345" in command]
        check.equal(len(stops), 4)
        for rank, command in enumerate(stops):
            check.contains(f"node{rank + 1}", command)
            check.contains(f"serve --rank {rank} ", command)
            check.contains("ps -p 12345", command)
