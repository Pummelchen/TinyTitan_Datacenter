"""Offline unit tests for the TTDD ops/verification scripts (Worker R2, NB-07..NB-86).

Covers, without any cluster/network access:
- JSONC parsing (comments inside vs outside strings, trailing commas, fail-closed
  on invalid JSONC) and the fail-closed isolated-HOME preparation (`NB-63`).
- The `spawn_detached` single-instance lock / liveness guard (`NB-61`).
- Per-stream absolute/idle timeouts and wedged-subprocess termination in the
  reality runner, plus bounded wave joins (`NB-62`).
- Self-match-safe remote process stop command construction and SSH exit-255
  handling (`NB-44`, `NB-64`).
- `verify_nano_lockstep.py` restore-tuple agreement (`proposed`/`all`/`restored`,
  event-count mismatch, `-1 == -1` sentinel rejection, all-rank swap checks) and
  the real `nano-kv-rank<N>` KV directory naming (`NB-07`, `NB-08`, `NB-25`).
- `verify_nano_shared_kv.py` telemetry parsing (the engine emits no closing
  bracket) and spilled-file ownership/size/zero-content validation (`NB-09`).
- `bash -n` syntax checks plus the `tools/shutdown_nodes.sh` no-`--yes` dry-run
  refusal guard (`NB-66`), and the non-overriding `cluster.env` loader
  precedence in all three shell scripts (`NB-86`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    from . import ttdd_checks as check
except ImportError:
    import ttdd_checks as check

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent
RUNTIME_TMP = REPO_ROOT / ".runtime" / "test-tmp-ops-r2"
RUNTIME_TMP.mkdir(parents=True, exist_ok=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


runner = load_module("run_opencode_reality_detached", TOOLS_DIR / "run_opencode_reality_detached.py")
lockstep = load_module("verify_nano_lockstep", TOOLS_DIR / "verify_nano_lockstep.py")
# verify_nano_shared_kv does `import verify_nano_lockstep as v`; the instance is
# already registered in sys.modules so both share one module object.
sharedkv = load_module("verify_nano_shared_kv", TOOLS_DIR / "verify_nano_shared_kv.py")

BASH = "/bin/bash"


def temp_subdir(prefix: str = "t") -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(RUNTIME_TMP))


def restore_line(rank: int, proposed: int, all_flag: int, restored: int,
                 role: str = "worker") -> str:
    return (
        f"MISTRAL_LOCKSTEP role={role} rank={rank} action=restore slot=0 "
        f"proposed={proposed} all={all_flag} restored={restored}\n"
    )


def logs_with_events(events_per_rank: dict[int, list[tuple[int, int, int]]]) -> dict[int, str]:
    logs: dict[int, str] = {}
    for rank in range(4):
        logs[rank] = "".join(
            restore_line(rank, p, a, r) for (p, a, r) in events_per_rank.get(rank, [])
        )
    return logs


# ---------------------------------------------------------------------------
# NB-63: JSONC stripping + fail-closed isolated HOME
# ---------------------------------------------------------------------------


class JsoncStripperTests(unittest.TestCase):
    def test_line_comments_outside_strings_stripped_urls_preserved(self):
        text = (
            '{\n'
            '  // leading comment\n'
            '  "baseURL": "http://100.121.201.101:8089/v1", // trailing comment\n'
            '  "model": "ttdd/mistral-5-nano"\n'
            '}\n'
        )
        cfg = json.loads(runner.strip_jsonc(text))
        assert cfg["baseURL"] == "http://100.121.201.101:8089/v1"
        assert cfg["model"] == "ttdd/mistral-5-nano"

    def test_block_comments_stripped_including_multiline(self):
        text = '{\n  /* block\n     comment */\n  "a": 1 /* inline */, "b": 2\n}\n'
        cfg = json.loads(runner.strip_jsonc(text))
        assert cfg == {"a": 1, "b": 2}

    def test_comment_like_text_inside_string_is_literal(self):
        text = '{"a": "// not a comment /* neither */", "b": 1}'
        cfg = json.loads(runner.strip_jsonc(text))
        assert cfg["a"] == "// not a comment /* neither */"

    def test_trailing_commas_removed_before_braces(self):
        text = '{"a": [1, 2,], "b": {"c": 3,},}\n'
        cfg = json.loads(runner.strip_jsonc(text))
        assert cfg == {"a": [1, 2], "b": {"c": 3}}

    def test_trailing_comma_followed_by_comment_then_brace(self):
        text = '{"a": 1, // why\n}\n'
        cfg = json.loads(runner.strip_jsonc(text))
        assert cfg == {"a": 1}

    def test_non_trailing_commas_preserved(self):
        text = '{"a": 1, "b": 2}'
        assert json.loads(runner.strip_jsonc(text)) == {"a": 1, "b": 2}

    def test_escaped_quotes_do_not_desynchronize_scanner(self):
        text = r'{"a": "quote \" and backslash \\ , not-a-comma", "b": 2,}'
        cfg = json.loads(runner.strip_jsonc(text))
        assert cfg == {"a": 'quote " and backslash \\ , not-a-comma', "b": 2}

    def test_unterminated_string_fails_closed(self):
        with check.raises(ValueError):
            runner.strip_jsonc('{"a": "unterminated}')

    def test_unterminated_block_comment_fails_closed(self):
        with check.raises(ValueError):
            runner.strip_jsonc('{"a": 1 /* unclosed')

    def test_plain_json_round_trip(self):
        text = '{"provider": {"ttdd-mistral": {"name": "TTDD"}}, "mcp": {"gitea": {}}}'
        assert json.loads(runner.strip_jsonc(text)) == json.loads(text)


class PrepareTestConfigTests(unittest.TestCase):
    def test_jsonc_source_pinned_mcp_and_preserves_other_keys(self):
        with temp_subdir("cfg") as directory:
            root = Path(directory)
            source = root / "opencode.jsonc"
            target = root / "out" / "opencode-test.json"
            source.write_text(
                '{\n'
                '  // pin the deterministic reality-check prompt\n'
                '  "model": "ttdd/mistral-5-nano",\n'
                '  "provider": {"ttdd-mistral": {"name": "TTDD"}},\n'
                '  "mcp": {"gitea": {"enabled": true}, "browse": {}},\n'
                '}\n',
                encoding="utf-8",
            )
            out = runner.prepare_test_opencode_config(source=source, target=target)
            assert out == target
            cfg = json.loads(target.read_text(encoding="utf-8"))
            assert cfg["mcp"] == {}
            assert cfg["provider"] == {"ttdd-mistral": {"name": "TTDD"}}
            assert cfg["model"] == "ttdd/mistral-5-nano"

    def test_missing_source_fails_closed(self):
        with temp_subdir("cfg") as directory:
            root = Path(directory)
            with check.raises(FileNotFoundError):
                runner.prepare_test_opencode_config(
                    source=root / "missing.jsonc", target=root / "out.json")

    def test_invalid_jsonc_fails_closed(self):
        with temp_subdir("cfg") as directory:
            root = Path(directory)
            source = root / "bad.jsonc"
            source.write_text("{a: 1,}", encoding="utf-8")
            with check.raises(ValueError):
                runner.prepare_test_opencode_config(source=source, target=root / "out.json")

    def test_non_object_top_level_fails_closed(self):
        with temp_subdir("cfg") as directory:
            root = Path(directory)
            source = root / "arr.jsonc"
            source.write_text("[1, 2, 3]", encoding="utf-8")
            with check.raises(ValueError):
                runner.prepare_test_opencode_config(source=source, target=root / "out.json")

    def test_isolated_home_fails_closed_when_config_missing(self):
        with temp_subdir("home") as directory:
            root = Path(directory)
            with check.raises(FileNotFoundError):
                runner.prepare_test_opencode_home(
                    source=root / "missing.jsonc", home=root / "iso-home")

    def test_opencode_test_env_never_falls_back_to_real_home(self):
        runner.reset_opencode_test_env_cache()
        try:
            with mock.patch.object(
                runner, "prepare_test_opencode_home",
                side_effect=FileNotFoundError("no config"),
            ):
                with check.raises(FileNotFoundError):
                    runner.opencode_test_env()
        finally:
            runner.reset_opencode_test_env_cache()

    def test_opencode_test_env_sets_isolated_home_and_caches(self):
        runner.reset_opencode_test_env_cache()
        try:
            with temp_subdir("home") as directory:
                fake_home = Path(directory)
                with mock.patch.object(
                    runner, "prepare_test_opencode_home", return_value=fake_home
                ) as prep:
                    env = runner.opencode_test_env()
                    assert env["HOME"] == str(fake_home)
                    assert env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
                    for key in ("OPENCODE", "OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT",
                                "AI_AGENT", "OPENCODE_SESSION_ID"):
                        assert key not in env
                    # Second call is cached (no second preparation).
                    env2 = runner.opencode_test_env()
                    assert prep.call_count == 1
                    assert env2["HOME"] == str(fake_home)
        finally:
            runner.reset_opencode_test_env_cache()


# ---------------------------------------------------------------------------
# NB-61: spawn_detached single-instance lock / liveness guard
# ---------------------------------------------------------------------------


class FakePopen:
    last_cmd: list[str] | None = None
    last_kwargs: dict = {}

    def __init__(self, cmd, **kwargs):
        FakePopen.last_cmd = list(cmd)
        FakePopen.last_kwargs = kwargs
        self.pid = os.getpid()  # "worker" is alive for the liveness check


def spawn_args(out_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        out_dir=str(out_dir),
        tiers="0",
        streams="1",
        stagger_sec=15.0,
        test_binary="./mistral-run/ttdd-test",
        stream_timeout_sec=7200.0,
        stream_idle_timeout_sec=900.0,
        wave_join_grace_sec=120.0,
    )


class SpawnDetachedLockTests(unittest.TestCase):
    def _dead_pid(self) -> int:
        proc = subprocess.Popen(["/usr/bin/true"])
        proc.wait()
        return proc.pid

    def test_live_runner_pid_refuses_duplicate_launch(self):
        FakePopen.last_cmd = None
        with temp_subdir("spawn") as directory:
            out_dir = Path(directory)
            (out_dir / "runner.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
            with mock.patch.object(runner.subprocess, "Popen", FakePopen), \
                 mock.patch("time.sleep"):
                rc = runner.spawn_detached(spawn_args(out_dir))
            assert rc == 2
            assert FakePopen.last_cmd is None

    def test_live_spawn_lock_holder_refuses_concurrent_spawn(self):
        FakePopen.last_cmd = None
        with temp_subdir("spawn") as directory:
            out_dir = Path(directory)
            lock = out_dir / "runner.spawn.lock"
            lock.write_text(f"{os.getpid()}\n", encoding="utf-8")
            with mock.patch.object(runner.subprocess, "Popen", FakePopen), \
                 mock.patch("time.sleep"):
                rc = runner.spawn_detached(spawn_args(out_dir))
            assert rc == 2
            assert FakePopen.last_cmd is None

    def test_stale_lock_and_dead_pid_allows_spawn_and_cleans_lock(self):
        FakePopen.last_cmd = None
        dead_pid = self._dead_pid()
        if runner._pid_alive(dead_pid):
            self.skipTest("dead pid was recycled; cannot test stale-lock recovery")
        with temp_subdir("spawn") as directory:
            out_dir = Path(directory)
            (out_dir / "runner.pid").write_text(f"{dead_pid}\n", encoding="utf-8")
            lock = out_dir / "runner.spawn.lock"
            lock.write_text(f"{dead_pid}\n", encoding="utf-8")
            old = time.time() - 400.0
            os.utime(lock, (old, old))
            with mock.patch.object(runner.subprocess, "Popen", FakePopen), \
                 mock.patch("time.sleep"):
                rc = runner.spawn_detached(spawn_args(out_dir))
            assert rc == 0
            assert FakePopen.last_cmd is not None
            assert not (lock.exists())
            assert (out_dir / "runner.pid").read_text().strip() == str(os.getpid())

    def test_worker_cmdline_carries_stream_timeout_args(self):
        cmd = runner._worker_cmdline(spawn_args(Path("/tmp/x")), Path("/tmp/x"))
        assert "--stream-timeout-sec" in cmd
        assert "--stream-idle-timeout-sec" in cmd
        assert "--wave-join-grace-sec" in cmd

    def test_pid_alive(self):
        assert runner._pid_alive(os.getpid())
        assert not (runner._pid_alive(-1))
        assert not (runner._pid_alive(0))
        dead = self._dead_pid()
        if not runner._pid_alive(dead):
            assert not (runner._pid_alive(dead))


# ---------------------------------------------------------------------------
# NB-62: per-stream deadlines, wedged CLI termination, bounded wave joins
# ---------------------------------------------------------------------------


class StreamTimeoutTests(unittest.TestCase):
    def _patched_env(self, tmp: Path) -> dict:
        return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp)}

    def _write_fake_cli(self, root: Path, name: str, body: str) -> Path:
        script = root / name
        script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        script.chmod(0o755)
        return script

    def test_wedged_cli_hits_absolute_deadline_and_is_terminated(self):
        with temp_subdir("stream") as directory:
            root = Path(directory)
            pid_file = root / "child.pid"
            script = self._write_fake_cli(
                root, "wedged-cli.sh",
                f'echo "$$" > {pid_file}\n'
                'echo \'{"type":"step_start","timestamp":1000,"sessionID":"sess-w"}\'\n'
                "exec sleep 300\n",
            )
            out_dir = root / "out"
            with mock.patch.object(runner, "OPENCODE_BIN", str(script)), \
                 mock.patch.object(runner, "NEUTRAL_ROOT", root / "neutral"), \
                 mock.patch.object(runner, "opencode_test_env",
                                   return_value=self._patched_env(root)):
                result = runner.run_single_opencode_stream(
                    pct=0, n_streams=1, slot_idx=0, delay_sec=0.0, out_dir=out_dir,
                    stream_timeout_sec=2.0, idle_timeout_sec=120.0,
                )
            assert result["exit_code"] == 124
            assert result["timed_out"]
            assert result["session_id"] == "sess-w"
            child_pid = int(pid_file.read_text().strip())
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    break  # terminated and reaped
                time.sleep(0.1)
            else:
                self.fail(f"wedged child pid {child_pid} survived termination")

    def test_silent_cli_hits_idle_timeout(self):
        with temp_subdir("stream") as directory:
            root = Path(directory)
            script = self._write_fake_cli(root, "silent-cli.sh", "exec sleep 300\n")
            with mock.patch.object(runner, "OPENCODE_BIN", str(script)), \
                 mock.patch.object(runner, "NEUTRAL_ROOT", root / "neutral"), \
                 mock.patch.object(runner, "opencode_test_env",
                                   return_value=self._patched_env(root)):
                started = time.monotonic()
                result = runner.run_single_opencode_stream(
                    pct=0, n_streams=1, slot_idx=0, delay_sec=0.0, out_dir=root / "out",
                    stream_timeout_sec=60.0, idle_timeout_sec=1.5,
                )
                elapsed = time.monotonic() - started
            assert result["timed_out"]
            assert result["exit_code"] == 124
            assert elapsed < 30.0

    def test_clean_completion_parses_events(self):
        with temp_subdir("stream") as directory:
            root = Path(directory)
            script = self._write_fake_cli(
                root, "good-cli.sh",
                'echo \'{"type":"step_start","timestamp":1000,"sessionID":"sess-g"}\'\n'
                'echo \'{"type":"text","part":{"text":"Chapter one"}}\'\n'
                'echo \'{"type":"step_finish","timestamp":2000,'
                '"part":{"tokens":{"input":10,"output":5,"cache":{"read":3}}}}\'\n'
                "exit 0\n",
            )
            out_dir = root / "out"
            with mock.patch.object(runner, "OPENCODE_BIN", str(script)), \
                 mock.patch.object(runner, "NEUTRAL_ROOT", root / "neutral"), \
                 mock.patch.object(runner, "opencode_test_env",
                                   return_value=self._patched_env(root)):
                result = runner.run_single_opencode_stream(
                    pct=0, n_streams=1, slot_idx=0, delay_sec=0.0, out_dir=out_dir,
                    stream_timeout_sec=30.0, idle_timeout_sec=10.0,
                )
            assert result["exit_code"] == 0
            assert not (result["timed_out"])
            assert result["session_id"] == "sess-g"
            assert result["output_tokens"] == 5
            assert result["text_chars"] > 0
            md = out_dir / "full_replies" / "loss0_streams1_s1_swift_vs_cpp.md"
            assert md.exists()

    def test_timed_out_stream_marks_cell_incomplete_for_retry(self):
        cell = {
            "n_streams": 1,
            "total_output_tokens": 0,
            "streams": [{"exit_code": 124, "output_tokens": 0, "timed_out": True}],
        }
        assert not (runner.cell_is_complete(cell))

    def test_join_worker_threads_is_bounded(self):
        blocker = threading.Thread(target=time.sleep, args=(5.0,), daemon=True)
        blocker.start()
        started = time.monotonic()
        stuck = runner.join_worker_threads([blocker], budget_sec=0.5)
        elapsed = time.monotonic() - started
        assert stuck == [0]
        assert elapsed < 3.0

    def test_join_worker_threads_returns_empty_when_threads_finish(self):
        finisher = threading.Thread(target=lambda: None, daemon=True)
        finisher.start()
        finisher.join()
        assert runner.join_worker_threads([finisher], budget_sec=2.0) == []

    def test_terminate_child_reaps_wedged_process(self):
        proc = subprocess.Popen(["/bin/sh", "-c", "exec sleep 300"])
        runner.terminate_child(proc, grace_sec=2.0)
        assert proc.poll() is not None
        try:
            os.kill(proc.pid, 0)
            self.fail("terminated child still exists")
        except ProcessLookupError:
            pass


# ---------------------------------------------------------------------------
# NB-44 / NB-64: self-match-safe patterns + SSH exit-255 handling
# ---------------------------------------------------------------------------


class StopCommandSafetyTests(unittest.TestCase):
    def test_serve_pattern_matches_both_ttdd_variants_and_absolute_paths(self):
        pat = runner.SERVE_PROCESS_PATTERN
        for cmdline in (
            "./mistral-run/ttdd serve --engine mistral --mistral-serving continuous-four --rank 0 --port 8089",
            "./mistral-run/ttdd-test serve --engine mistral --rank 1 --port 8089",
            "./bin/ttdd serve --rank 2 --port 8080",
            "/Users/node1/Downloads/TTDD/mistral-run/ttdd serve --rank 0 --port 8089",
        ):
            assert re.search(pat, cmdline)

    def test_serve_pattern_never_self_matches_remote_shell_wrappers(self):
        pat = runner.SERVE_PROCESS_PATTERN
        for cmdline in (
            "/bin/zsh -c pkill -KILL -f '^([.]/|/Users/[^/]+/Downloads/TTDD/)(mistral-run|bin)/ttdd(-test)? serve' 2>/dev/null || true",
            "ssh -T -o BatchMode=yes node2@10.44.12.2 pkill -TERM -f '^([.]/|/Users/[^/]+/Downloads/TTDD/)(mistral-run|bin)/ttdd(-test)? serve'",
            "python3 -c import subprocess; subprocess.run(['pkill', '-f', '^([.]/)mistral-run/ttdd serve'])",
            "/bin/bash /Users/node1/Downloads/TTDD/ttdd-watchdog.sh",
        ):
            assert not re.search(pat, cmdline)

    def test_production_pattern_does_not_confuse_ttdd_and_ttdd_test(self):
        pat = runner.PRODUCTION_SERVE_PATTERN
        assert re.search(pat, "./mistral-run/ttdd serve --rank 0")
        assert not re.search(pat, "./mistral-run/ttdd-test serve --rank 0")
        assert not re.search(pat, "./bin/ttdd-test serve --rank 0")

    def test_bracketed_supervisor_and_watchdog_patterns_are_self_match_safe(self):
        sup = runner.SUPERVISOR_PROCESS_PATTERN
        wd = runner.WATCHDOG_PROCESS_PATTERN
        assert re.search(sup, "/bin/bash /Users/node1/Downloads/TTDD/ttdd-serve-supervisor.sh --rank 0")
        assert re.search(sup, "/usr/bin/ssh -T node1@127.0.0.1 exec /Users/node1/Downloads/TTDD/ttdd-serve-supervisor.sh --rank 0")
        assert not re.search(sup, "/bin/zsh -c pkill -TERM -f '[t]tdd-serve-supervisor[.]sh --rank' 2>/dev/null || true")
        assert re.search(wd, "/bin/bash /Users/node1/Downloads/TTDD/ttdd-watchdog.sh")
        assert not re.search(wd, "/bin/zsh -c pkill -TERM -f '[t]tdd-watchdog[.]sh'")

    def test_stop_cluster_ranks_raises_on_ssh_255(self):
        with mock.patch.object(runner, "run_rank_rc", return_value=255), \
             mock.patch("time.sleep"):
            with check.raises(RuntimeError, match="255"):
                runner.stop_cluster_ranks()

    def test_stop_cluster_ranks_raises_when_processes_survive(self):
        with mock.patch.object(runner, "run_rank_rc", return_value=0), \
             mock.patch.object(runner, "count_matching_processes", return_value=1), \
             mock.patch("time.sleep"):
            with check.raises(RuntimeError):
                runner.stop_cluster_ranks()

    def test_stop_cluster_ranks_clean_path(self):
        with mock.patch.object(runner, "run_rank_rc", return_value=0) as rc_mock, \
             mock.patch.object(runner, "count_matching_processes", return_value=0), \
             mock.patch("time.sleep"):
            runner.stop_cluster_ranks()
        # TERM + KILL passes over 4 ranks each.
        assert rc_mock.call_count == 8
        for call in rc_mock.call_args_list:
            assert "pkill" in call.args[1]
            assert "2>/dev/null || true" in call.args[1]

    def test_count_matching_processes_rejects_unparseable_output(self):
        with mock.patch.object(runner, "run_rank", return_value="not-a-number"):
            with check.raises(RuntimeError):
                runner.count_matching_processes(0, "whatever")

    def test_supervision_pause_failure_leaves_cluster_untouched(self):
        # pause_production_supervision must raise (fail closed) when a supervisor
        # survives; run_suite then never sets cluster_touched.
        with mock.patch.object(runner, "launchd_is_loaded", return_value=True), \
             mock.patch.object(runner, "node_sudo", return_value=(0, "ok")), \
             mock.patch.object(runner, "run_rank_rc", return_value=0), \
             mock.patch.object(runner, "count_matching_processes", return_value=1), \
             mock.patch("time.sleep"):
            with check.raises(RuntimeError):
                runner.pause_production_supervision()


# ---------------------------------------------------------------------------
# NB-07 / NB-08 / NB-25: verify_nano_lockstep restore + swap + KV dir checks
# ---------------------------------------------------------------------------


class RestoreAgreementTests(unittest.TestCase):
    def test_full_tuple_agreement_happy_path(self):
        events = [(128, 1, 128), (0, 0, 0)]
        logs = logs_with_events({r: events for r in range(4)})
        agreed = lockstep.assert_restores_agree(logs, "happy")
        assert len(agreed) == 2
        assert agreed[0][0]["restored"] == 128

    def test_event_count_mismatch_fails(self):
        logs = logs_with_events({
            0: [(128, 1, 128)],
            1: [(128, 1, 128)],
            2: [(128, 1, 128)],
            3: [(128, 1, 128), (0, 0, 0)],
        })
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "count-mismatch")

    def test_expected_count_mismatch_fails(self):
        events = [(128, 1, 128)]
        logs = logs_with_events({r: events for r in range(4)})
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "expected-count", expected_count=2)

    def test_tuple_divergence_at_event_index_fails(self):
        logs = logs_with_events({
            0: [(128, 1, 128), (64, 1, 64)],
            1: [(128, 1, 128), (64, 1, 64)],
            2: [(128, 1, 128), (64, 1, 32)],  # rank2 restored less
            3: [(128, 1, 128), (64, 1, 64)],
        })
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "tuple-divergence")

    def test_restored_minus_one_sentinel_never_compares_equal(self):
        # NB-25: `-1 == -1` across all four ranks MUST fail closed.
        logs = logs_with_events({r: [(-1, 0, -1)] for r in range(4)})
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "sentinel-equality")

    def test_legitimate_single_role_no_propose_sentinel_passes(self):
        logs = logs_with_events({r: [(-1, 0, 0)] for r in range(4)}, )
        for rank in range(4):
            logs[rank] = restore_line(rank, -1, 0, 0, role="single")
        agreed = lockstep.assert_restores_agree(logs, "single-no-propose")
        assert len(agreed) == 1

    def test_no_propose_sentinel_with_all_flag_fails(self):
        logs = {r: restore_line(r, -1, 1, 0, role="single") for r in range(4)}
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "sentinel-all-flag")

    def test_no_propose_sentinel_with_nonzero_restored_fails(self):
        logs = {r: restore_line(r, -1, 0, 7, role="single") for r in range(4)}
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "sentinel-restored")

    def test_all_zero_but_restored_nonzero_fails(self):
        logs = {r: restore_line(r, 128, 0, 128) for r in range(4)}
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "all0-restored")

    def test_all_one_partial_restore_fails(self):
        logs = {r: restore_line(r, 128, 1, 64) for r in range(4)}
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "partial-restore")

    def test_invalid_all_flag_fails(self):
        logs = {r: restore_line(r, 0, 2, 0) for r in range(4)}
        with check.raises(AssertionError):
            lockstep.assert_restores_agree(logs, "bad-all-flag")

    def test_missing_restore_lines_fail(self):
        with check.raises(AssertionError):
            lockstep.assert_restores_agree({r: "" for r in range(4)}, "empty")

    def test_parse_prefill_cursor_sentinel_fails_closed(self):
        line = ("MISTRAL_LOCKSTEP role=worker rank=1 action=prefill slot=0 "
                "cursor=-1 n=64 first=1 media=0 mediaStart=0\n")
        with check.raises(AssertionError):
            lockstep.parse_lockstep_prefill(line)

    def test_parse_prefill_normal(self):
        line = ("MISTRAL_LOCKSTEP role=worker rank=1 action=prefill slot=0 "
                "cursor=128 n=64 first=1 media=0 mediaStart=0\n")
        assert lockstep.parse_lockstep_prefill(line) == [(128, 64)]


class SwapCheckTests(unittest.TestCase):
    def test_zero_swap_delta_happy(self):
        lockstep.assert_zero_swap_delta([10, 10, 10, 10], [10, 10, 10, 10], "ok")

    def test_zero_swap_delta_length_mismatch_fails(self):
        with check.raises(AssertionError):
            lockstep.assert_zero_swap_delta([10, 10, 10], [10, 10, 10, 10], "len")

    def test_zero_swap_delta_negative_sentinel_fails_even_if_equal(self):
        # NB-25: `-1 == -1` swap readings must never pass as "zero delta".
        with check.raises(AssertionError):
            lockstep.assert_zero_swap_delta([-1, -1, -1, -1], [-1, -1, -1, -1], "sentinel")

    def test_zero_swap_delta_rank_divergence_fails(self):
        with check.raises(AssertionError):
            lockstep.assert_zero_swap_delta([10, 10, 10, 10], [10, 11, 10, 10], "diverge")

    def test_log_scan_covers_all_four_ranks(self):
        logs = {
            0: "kv swapOut=0 decode swapOut=0\n",
            1: "kv swapOut=0\n",
            2: "kv swapOut=3\n",  # rank 2 must be caught, not just rank 0
            3: "kv swapOut=0\n",
        }
        with check.raises(AssertionError):
            lockstep.assert_logs_zero_swapout(logs, "rank2-swap")

    def test_log_scan_happy_returns_per_rank_max(self):
        logs = {r: "swapOut=0 swapOut=0\n" for r in range(4)}
        result = lockstep.assert_logs_zero_swapout(logs, "ok")
        assert result == {0: 0, 1: 0, 2: 0, 3: 0}

    def test_log_scan_unavailable_telemetry_fails(self):
        logs = {0: "vmStatsUnavailable\n", 1: "", 2: "", 3: ""}
        with check.raises(AssertionError):
            lockstep.assert_logs_zero_swapout(logs, "unavailable")


class KvDirectoryNamingTests(unittest.TestCase):
    def test_kv_dir_matches_engine_nano_kv_rank_directory(self):
        # NB-07: `NanoDistributedBackend` resolves `~/Downloads/TTDD/run/nano-kv-rank<N>`
        # (no serve-path override exists), so the verifier must target exactly that.
        assert lockstep.DEFAULT_KV_DIR_PREFIX == "nano-kv-rank"
        for rank in range(4):
            expected = f"/Users/{lockstep.USERS[rank]}/Downloads/TTDD/run/nano-kv-rank{rank}"
            assert lockstep.kv_dir(rank) == expected
            assert lockstep.kv_dir(rank).endswith(f"nano-kv-rank{rank}")

    def test_cache_dir_uses_verify_namespace(self):
        assert "ttdd-cache-verify" in lockstep.cache_dir(0)


# ---------------------------------------------------------------------------
# NB-09 / NB-10: verify_nano_shared_kv telemetry + spilled-file validation
# ---------------------------------------------------------------------------


class SharedKvTelemetryTests(unittest.TestCase):
    ENGINE_LINE = (
        "[nano-shared-kv rank=2 shared_kv=1 mode=dcp-local context=1048576 sessions=4 "
        "kv=8bit kv_node_4s=4352.00MiB kv_cluster_4s=17408.00MiB indexer_bits=8 "
        "indexer_node_4s=1056.00MiB indexer_alloc=1056.00MiB l1=2048 l2=0 mtp=0\n"
    )

    def test_parses_engine_line_without_closing_bracket(self):
        # Regression for the regex that required a trailing `]` the engine never emits.
        fields = sharedkv.parse_shared_kv(self.ENGINE_LINE, 2)
        assert fields["shared_kv"] == "1"
        assert fields["context"] == "1048576"
        assert fields["sessions"] == "4"
        assert fields["kv_node_4s"] == "4352.00MiB"
        assert fields["kv_cluster_4s"] == "17408.00MiB"
        assert fields["indexer_bits"] == "8"
        assert fields["indexer_alloc"] == "1056.00MiB"
        assert fields["l2"] == "0"
        assert fields["mtp"] == "0"

    def test_filters_other_ranks(self):
        text = self.ENGINE_LINE + self.ENGINE_LINE.replace("rank=2", "rank=3")
        fields = sharedkv.parse_shared_kv(text, 3)
        assert fields["shared_kv"] == "1"
        with check.raises(AssertionError):
            sharedkv.parse_shared_kv(text, 1)

    def test_missing_telemetry_fails(self):
        with check.raises(AssertionError):
            sharedkv.parse_shared_kv("[nano-engine rank=0] trunk=...\n", 0)


def _synth_kv_entry(name: str, size: int, zero: bool = False) -> dict:
    if zero:
        edge = sharedkv._zeros_digest(size, "edge")
    else:
        h = hashlib.sha256()
        h.update(b"\x5a" * min(size, 65536))
        if size > 65536:
            h.update(b"\x5a" * 65536)
        edge = h.hexdigest()
    return {"name": name, "bytes": size, "edge_sha256": edge}


def _synth_rank_files(rank: int, size: int = 544 * 8) -> list[dict]:
    files = []
    for slot in range(4):
        for block in sharedkv.SPARSE_BLOCKS:
            fname = (
                f"nano-kv-r{rank}-b{block}.bin" if slot == 0
                else f"nano-kv-s{slot}-r{rank}-b{block}.bin"
            )
            files.append(_synth_kv_entry(fname, size))
    return files


class SpilledKvFileValidationTests(unittest.TestCase):
    def _validate(self, files_by_rank: dict[int, list[dict]]):
        def fake_inspect(rank: int, directory=None, full_hash_max_bytes: int = 0):
            return files_by_rank[rank]

        with mock.patch.object(lockstep, "inspect_rank_kv_files", fake_inspect):
            return sharedkv.validate_spilled_kv_files(expected_slots=4)

    def test_happy_path(self):
        summary = self._validate({r: _synth_rank_files(r) for r in range(4)})
        for rank in range(4):
            assert summary[rank]["spilled_slots"] == 4
            assert summary[rank]["total_disk_bytes"] > 0

    def test_missing_file_fails(self):
        files = {r: _synth_rank_files(r) for r in range(4)}
        files[2] = files[2][:-1]
        with check.raises(AssertionError):
            self._validate(files)

    def test_non_row_aligned_size_fails(self):
        files = {r: _synth_rank_files(r) for r in range(4)}
        files[1][0]["bytes"] = 543
        with check.raises(AssertionError):
            self._validate(files)

    def test_all_zero_backing_file_rejected(self):
        files = {r: _synth_rank_files(r) for r in range(4)}
        files[0][3] = _synth_kv_entry(files[0][3]["name"], 544, zero=True)
        with check.raises(AssertionError):
            self._validate(files)

    def test_foreign_rank_file_rejected(self):
        files = {r: _synth_rank_files(r) for r in range(4)}
        files[0].append(_synth_kv_entry("nano-kv-r1-b3.bin", 544))
        with check.raises(AssertionError):
            self._validate(files)

    def test_partial_slot_spill_fails(self):
        files = {r: _synth_rank_files(r) for r in range(4)}
        # slot 1 of rank 3: only 4 of 8 sparse blocks non-zero
        idx = 0
        for slot in range(4):
            for block in sharedkv.SPARSE_BLOCKS:
                if slot == 1:
                    files[3][idx]["bytes"] = 0 if block != sharedkv.SPARSE_BLOCKS[0] else 544
                    if block == sharedkv.SPARSE_BLOCKS[0]:
                        files[3][idx] = _synth_kv_entry(
                            f"nano-kv-s1-r3-b{block}.bin", 544)
                    else:
                        files[3][idx] = {"name": f"nano-kv-s1-r3-b{block}.bin",
                                         "bytes": 0, "edge_sha256": ""}
                idx += 1
        with check.raises(AssertionError):
            self._validate(files)

    def test_zeros_digest_modes_differ_for_large_files(self):
        assert sharedkv._zeros_digest(100_000, "edge") != sharedkv._zeros_digest(100_000, "full")
        assert sharedkv._zeros_digest(544, "edge") == hashlib.sha256(b"\x00" * 544).hexdigest()


# ---------------------------------------------------------------------------
# NB-86: cluster.env config loader (Python + shell) with production defaults
# ---------------------------------------------------------------------------


class ClusterEnvConfigTests(unittest.TestCase):
    def _defaults_safe(self) -> bool:
        if (REPO_ROOT / "run" / "cluster.env").exists() or (REPO_ROOT / "cluster.env").exists():
            return False
        return not any(k.startswith("TTDD_") for k in os.environ)

    def test_reality_runner_production_defaults(self):
        if not self._defaults_safe():
            self.skipTest("cluster.env or TTDD_* env present; defaults not assertable")
        assert runner.CLUSTER_BASE_URL == "http://100.121.201.101:8089"
        assert runner.CLUSTER_PORT == 8089
        assert runner.NODE1_SSH == "node1"
        assert runner.NODES[1] == "node2@10.44.12.2"
        assert runner.NODES[2] == "node3@10.44.23.2"
        assert runner.NODES[3] == "node4@10.44.41.2"
        assert runner.USERS == ["node1", "node2", "node3", "node4"]
        assert runner.RANK_SSH_TARGETS[0] == "node1"

    def test_lockstep_production_defaults(self):
        if not self._defaults_safe():
            self.skipTest("cluster.env or TTDD_* env present; defaults not assertable")
        assert lockstep.PRIMARY_SSH_HOST == "node1"
        assert lockstep.HEALTH_HOST == "100.121.201.101"
        assert lockstep.NODES[1] == "node2@10.44.12.2"
        assert lockstep.USERS == ["node1", "node2", "node3", "node4"]

    def test_python_loader_environment_wins_over_file(self):
        with temp_subdir("env") as directory:
            env_file = Path(directory) / "cluster.env"
            env_file.write_text(
                "TTDD_TEST_FILEONLY=fileonly\nexport TTDD_TEST_PREC=fileval\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {
                "TTDD_CLUSTER_ENV_FILE": str(env_file),
                "TTDD_TEST_PREC": "envval",
            }):
                merged = runner._load_optional_cluster_env()
                merged_ls = lockstep._load_optional_cluster_env()
            assert merged["TTDD_TEST_FILEONLY"] == "fileonly"
            assert merged["TTDD_TEST_PREC"] == "envval"
            assert merged_ls["TTDD_TEST_FILEONLY"] == "fileonly"
            assert merged_ls["TTDD_TEST_PREC"] == "envval"


def extract_shell_loader(script_text: str) -> str:
    start = script_text.index("load_cluster_env_file() {")
    end = script_text.index("\n}\n", start) + len("\n}\n")
    return script_text[start:end]


class ShellEnvLoaderTests(unittest.TestCase):
    SCRIPTS = {
        "start-ttdd.sh": REPO_ROOT / "start-ttdd.sh",
        "ttdd-watchdog.sh": REPO_ROOT / "ttdd-watchdog.sh",
        "shutdown_nodes.sh": REPO_ROOT / "tools" / "shutdown_nodes.sh",
    }

    def _run_loader(self, script: Path, env_file: Path, extra_env: dict[str, str]) -> str:
        loader = extract_shell_loader(script.read_text(encoding="utf-8"))
        harness = (
            "#!/bin/bash\n"
            "set -u\n"
            f"{loader}\n"
            'load_cluster_env_file "$1"\n'
            'printf "A=%s\\nB=%s\\nC=%s\\nBAD=%s\\nPRE=%s\\n" '
            '"${TTDD_TEST_A:-unset-mark}" "${TTDD_TEST_B:-unset-mark}" '
            '"${TTDD_TEST_C:-unset-mark}" "${TTDD_9BAD:-unset-mark}" '
            '"${TTDD_TEST_PRE:-unset-mark}"\n'
        )
        with tempfile.TemporaryDirectory(prefix="harness", dir=str(RUNTIME_TMP)) as tmp:
            harness_path = Path(tmp) / "h.sh"
            harness_path.write_text(harness, encoding="utf-8")
            env = dict(os.environ)
            env.update(extra_env)
            proc = subprocess.run(
                [BASH, str(harness_path), str(env_file)],
                capture_output=True, text=True, timeout=30, check=False, env=env,
            )
        assert proc.returncode == 0
        return proc.stdout

    def test_all_scripts_parse_key_value_pairs_and_precedence(self):
        for name, script in self.SCRIPTS.items():
            with self.subTest(script=name):
                assert script.is_file()
                with temp_subdir("loader") as directory:
                    env_file = Path(directory) / "cluster.env"
                    env_file.write_text(
                        "# comment\n"
                        "\n"
                        "TTDD_TEST_A=1\n"
                        'export TTDD_TEST_B="quoted value"\n'
                        "TTDD_TEST_C='single'\n"
                        "this is not valid\n"
                        "=novalue\n"
                        "9TTDD_BAD=x\n",
                        encoding="utf-8",
                    )
                    out = self._run_loader(script, env_file, {"TTDD_TEST_PRE": "pre-set"})
                assert "A=1" in out
                assert "B=quoted value" in out
                assert "C=single" in out
                assert "BAD=unset-mark" in out
                # NB-86: caller/launchd environment must win over the file.
                assert "PRE=pre-set" in out

    def test_missing_env_file_is_noop(self):
        for name, script in self.SCRIPTS.items():
            with self.subTest(script=name):
                with temp_subdir("loader") as directory:
                    out = self._run_loader(
                        script, Path(directory) / "does-not-exist.env", {})
                assert "A=unset-mark" in out


# ---------------------------------------------------------------------------
# NB-66 + NB-85: shell syntax, shutdown dry-run guard, launch lock/rotation
# ---------------------------------------------------------------------------


def code_only(text: str) -> str:
    """Script text with full-line comments removed (so static assertions never
    trip over prose that mentions a forbidden construct)."""
    return "\n".join(
        line for line in text.splitlines()
        if not line.lstrip().startswith("#")
    )


class ShellScriptStaticTests(unittest.TestCase):
    SCRIPTS = [
        REPO_ROOT / "start-ttdd.sh",
        REPO_ROOT / "ttdd-watchdog.sh",
        REPO_ROOT / "tools" / "shutdown_nodes.sh",
    ]

    def test_bash_syntax(self):
        for script in self.SCRIPTS:
            with self.subTest(script=script.name):
                proc = subprocess.run(
                    [BASH, "-n", str(script)], capture_output=True, text=True,
                    timeout=30, check=False,
                )
                assert proc.returncode == 0

    def test_shutdown_dry_run_refuses_without_yes_and_touches_nothing(self):
        script = REPO_ROOT / "tools" / "shutdown_nodes.sh"
        proc = subprocess.run(
            [BASH, str(script)], capture_output=True, text=True, timeout=60, check=False,
        )
        # Dry-run must refuse (exit 1) and print the plan WITHOUT running preflight.
        assert proc.returncode == 1
        assert "REFUSING TO ACT" in proc.stdout
        assert "preflight" not in proc.stdout
        assert "shutting down" not in proc.stdout.lower()

    def test_start_ttdd_has_launch_lock_and_log_rotation(self):
        text = code_only((REPO_ROOT / "start-ttdd.sh").read_text(encoding="utf-8"))
        # NB-85: single-launch lock + rotated (not truncated) logs.
        assert "acquire_start_lock" in text
        assert "START_LOCK_DIR" in text
        assert "rotate_log_if_nonempty" in text
        assert ': > "$LOG"' not in text

    def test_watchdog_distinguishes_ssh_255_and_backs_off(self):
        text = (REPO_ROOT / "ttdd-watchdog.sh").read_text(encoding="utf-8")
        # NB-65: SSH transport errors must not be confused with missing processes.
        assert '"$rc" -eq 255' in text
        assert "SSH_FAILURES_REQUIRED" in text
        assert "MAX_BACKOFF_SECONDS" in text
        assert "MISSING_METRICS_FAILURES_REQUIRED" in text
        assert "PAUSE_SENTINEL" in text
        # Dead no-op removed.
        assert 'last_signature="$last_signature"' not in text

    def test_shutdown_script_uses_noninteractive_sudo_and_bracket_patterns(self):
        text = code_only((REPO_ROOT / "tools" / "shutdown_nodes.sh").read_text(encoding="utf-8"))
        # NB-66: never `ssh -t sudo` (hangs non-interactively); fail fast instead.
        assert "ssh -t " not in text
        assert "sudo -n" in text
        assert "sudo -S -p ''" in text
        assert "[t]tdd-watchdog[.]sh" in text
        # Bracketed `[t]` prefix makes the supervisor pattern self-match-safe
        # (the script escapes the dot as `\\.` inside the double-quoted string).
        assert "[t]tdd-serve-supervisor" in text
        # --yes dry-run guard intact.
        assert 'if [[ "$YES" != "1" ]]; then' in text


if __name__ == "__main__":
    unittest.main()
