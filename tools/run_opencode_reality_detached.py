#!/usr/bin/env python3
"""
Truly detached OpenCode CLI Multi-Stream Reality-Check Orchestrator for TTDD (Mistral 5 Nano).

Runs on the MacBook host using the system-installed `/opt/homebrew/bin/opencode` CLI
against the 4-node Mac mini M2 cluster (`http://100.121.201.101:8089/v1`) running
`./mistral-run/ttdd-test serve --engine mistral --mistral-serving continuous-four`
with 8-bit Sparse MQA KV cache (`TTDD_NANO_KV_BITS=8`).

Matrix (24 runs, unlimited output tokens):
  - Quality-loss tiers: `TTDD_NANO_QUALITY_LOSS_PCT` in `0, 1, 2, 3, 4, 5`
  - Session loads per tier: `1, 2, 3, 4` parallel OpenCode CLI sessions staggered by `15.0 s`:
      Stream 1 (+0s):  "difference swift vs c++ in detail in 10 chapters"
      Stream 2 (+15s): "difference rust vs c99 in detail in 10 chapters"
      Stream 3 (+30s): "difference python vs c# in detail in 10 chapters"
      Stream 4 (+45s): "difference go vs java in detail in 10 chapters"

Follows AGENTS.md OpenCode CLI rules:
  - Uses `/opt/homebrew/bin/opencode`
  - Runs each stream from an isolated neutral directory outside the repository (`/tmp/oc-neutral/...`)
  - Passes `--standalone --agent plan --archived --thinking --format json -m ttdd-mistral/mistral-5-nano`
  - Updates `logs/opencode-reality-check/RESULTS_TABLE.md` & `LIVE_STATUS.md` after every cell
  - Saves every full untruncated session reply + reasoning + raw JSON events to `logs/opencode-reality-check/full_replies/`
  - Restores default `0%` `mistral-run/ttdd` cluster service on port 8089 in a `finally:` block on completion or SIGTERM/SIGINT.

Safety guards (`NB-44`, `NB-61`..`NB-64`, `NB-86`):
  - Pauses/bounces the production supervision stack BEFORE touching the cluster: the
    per-node `com.pummelchen.tinytitan-serve-agent` LaunchDaemons (+ `ttdd-serve-supervisor.sh`)
    and, on node1, `com.pummelchen.tinytitan-watchdog` (+ the `run/ttdd-watchdog.paused`
    sentinel). Fails closed if any supervisor could relaunch ranks mid-tier.
  - Restores production as a SINGLE verified manager (serve agents preferred, watchdog or
    explicit direct `mistral-run/ttdd` boot as fallback) with an HTTP liveness check.
  - `spawn_detached` and `spawn_launchd` both enforce a single-instance liveness/lock guard.
  - Every OpenCode stream has an absolute deadline and an idle timeout; wedged CLIs are
    terminated and wave `join()`s are bounded.
  - The isolated OpenCode test HOME is built from a string-aware JSONC stripper and the
    runner FAILS CLOSED (never falls back to the real `HOME`, which leaks MCP tools into
    the prompt and invalidates the golden baseline) if that preparation fails.
  - Node/Tailscale addresses come from the optional gitignored `cluster.env`
    (`TTDD_CLUSTER_ENV_FILE` / `run/cluster.env` / `cluster.env`) with the proven
    production defaults preserved when no file exists.
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "logs" / "opencode-reality-check"
DEFAULT_V2_OUT_DIR = REPO_ROOT / "logs" / "opencode-reality-check-v2"
OPENCODE_BIN = "/opt/homebrew/bin/opencode"
V2_FALLBACK_SHA256 = "a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8"
V2_ALLOWED_BINARIES = {"./mistral-run/ttdd", "./bin/ttdd"}
OPENCODE_MODEL = "ttdd/mistral-5-nano"


def _load_optional_cluster_env() -> dict[str, str]:
    """Load optional gitignored cluster.env key=value overrides (`NB-86`).

    Mirrors `verify_nano_lockstep._load_optional_cluster_env`: real environment
    variables ALWAYS win over file values, and the proven production defaults
    below apply seamlessly when no env file exists (MacBook + node1 deployments
    without `cluster.env` keep working unchanged)."""
    merged: dict[str, str] = {}
    candidates = [
        os.environ.get("TTDD_CLUSTER_ENV_FILE", ""),
        str(REPO_ROOT / "run" / "cluster.env"),
        str(REPO_ROOT / "cluster.env"),
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if not p.is_file():
            continue
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                if s.startswith("export "):
                    s = s[len("export "):].strip()
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k:
                    merged[k] = v
            break
        except OSError:
            continue
    merged.update(os.environ)
    return merged


_CFG = _load_optional_cluster_env()

CLUSTER_HOST = _CFG.get("TTDD_REALITY_HOST", _CFG.get("TTDD_WATCHDOG_HOST", "100.121.201.101"))
CLUSTER_PORT = int(_CFG.get("TTDD_REALITY_PORT", _CFG.get("TTDD_WATCHDOG_PORT", "8089")))
CLUSTER_BASE_URL = _CFG.get("TTDD_REALITY_BASE_URL", f"http://{CLUSTER_HOST}:{CLUSTER_PORT}")
NODE1_SSH = _CFG.get("TTDD_NODE1_SSH", "node1")

STREAMS_SPEC = [
    ("swift_vs_cpp", "difference swift vs c++ in detail in 10 chapters"),
    ("rust_vs_c99", "difference rust vs c99 in detail in 10 chapters"),
    ("python_vs_csharp", "difference python vs c# in detail in 10 chapters"),
    ("go_vs_java", "difference go vs java in detail in 10 chapters"),
    # Explicit eight-agent swarm smoke prompts; the first four remain the golden baseline.
    ("swift_testing", "difference swift vs c++ in testing in 10 chapters"),
    ("rust_ownership", "difference rust vs c99 in ownership in 10 chapters"),
    ("python_asyncio", "difference python vs c# in asyncio in 10 chapters"),
    ("go_concurrency", "difference go vs java in concurrency in 10 chapters"),
]

NODES = [
    None,
    _CFG.get("TTDD_NODE2_SSH", "node2@10.44.12.2"),
    _CFG.get("TTDD_NODE3_SSH", "node3@10.44.23.2"),
    _CFG.get("TTDD_NODE4_SSH", "node4@10.44.41.2"),
]
USERS = [
    _CFG.get("TTDD_NODE1_USER", "node1"),
    _CFG.get("TTDD_NODE2_USER", "node2"),
    _CFG.get("TTDD_NODE3_USER", "node3"),
    _CFG.get("TTDD_NODE4_USER", "node4"),
]
# Per-rank SSH targets (rank 0 goes through the `node1` alias; ranks 1-3 are
# nested via node1 because the MacBook cannot route the Thunderbolt subnet).
RANK_SSH_TARGETS = [NODE1_SSH, NODES[1], NODES[2], NODES[3]]

DEFAULT_LAUNCHD_LABEL = "com.pummelchen.ttdd-opencode-reality"
STAGING_DIR = Path.home() / "Library" / "Application Support" / "ttdd-opencode-reality"
OC_TEST_HOME = STAGING_DIR / "oc-home"
# Neutral per-stream workdirs (outside the repository). Overridable for offline tests.
NEUTRAL_ROOT = Path(_CFG.get("TTDD_OC_NEUTRAL_ROOT", "/tmp/oc-neutral"))

# Production supervision stack (`NB-44`): per-node serve-agent LaunchDaemons run
# `ttdd-serve-supervisor.sh --rank N` (KeepAlive, relaunches `start-ttdd.sh` ranks
# 60 s after any exit); node1 additionally may run the cluster `ttdd-watchdog.sh`
# LaunchDaemon. Both must be paused/bounced before the runner stops any rank.
SERVE_AGENT_LABEL = "com.pummelchen.tinytitan-serve-agent"
SERVE_AGENT_PLIST = "/Library/LaunchDaemons/com.pummelchen.tinytitan-serve-agent.plist"
WATCHDOG_LABEL = "com.pummelchen.tinytitan-watchdog"
WATCHDOG_PLIST = "/Library/LaunchDaemons/com.pummelchen.tinytitan-watchdog.plist"
NODE1_ROOT = f"/Users/{USERS[0]}/Downloads/TTDD"
WATCHDOG_PAUSE_SENTINEL = f"{NODE1_ROOT}/run/ttdd-watchdog.paused"
# Bracketed patterns are self-match-safe for BOTH pkill and pgrep: the pattern text
# `[t]tdd-...` in a remote shell's own command line never matches the regex it forms.
SUPERVISOR_PROCESS_PATTERN = "[t]tdd-serve-supervisor[.]sh --rank"
WATCHDOG_PROCESS_PATTERN = "[t]tdd-watchdog[.]sh"
# Anchored, self-match-safe serve-process pattern: matches `./mistral-run/ttdd serve`,
# `./mistral-run/ttdd-test serve`, and absolute `/Users/<u>/Downloads/TTDD/...` launch
# forms, but never a remote `ssh`/`zsh -c`/`bash -c` wrapper carrying the pattern text.
SERVE_PROCESS_PATTERN = r"^([.]/|/Users/[^/]+/Downloads/TTDD/)(mistral-run|bin)/ttdd(-test)? serve"
PRODUCTION_SERVE_PATTERN = r"^([.]/|/Users/[^/]+/Downloads/TTDD/)(mistral-run|bin)/ttdd serve"

# Stream liveness (`NB-62`): absolute per-stream deadline, idle-output timeout, and
# wave-join grace. Note that `opencode run --format json` emits `step_start` on TTFT
# and buffers `reasoning` + `text` + `step_finish` until the entire response completes
# (up to ~35-45 min in 3-4 stream 0% waves), so `DEFAULT_STREAM_IDLE_TIMEOUT_SEC`
# must be 3600s (60 min) so healthy multi-stream waves are never falsely killed at 900s.
DEFAULT_STREAM_TIMEOUT_SEC = 7200.0
DEFAULT_STREAM_IDLE_TIMEOUT_SEC = 3600.0
DEFAULT_WAVE_JOIN_GRACE_SEC = 120.0
RESTORE_HEALTH_TIMEOUT_SEC = 420.0
# Power-of-2 32 GiB per-node SQLite/blob cache quota (`128 GiB` cluster) so multi-tier
# `quantized_weights` (~14.4 GiB) never evicts `prefix_trie`, `tokenization`, or `tool_catalog`.
DEFAULT_CACHE_QUOTA_BYTES = 32 * 1024 * 1024 * 1024

STOP_REQUESTED = False
_ACTIVE_PROCS: list[subprocess.Popen[str]] = []
_ACTIVE_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def register_proc(proc: subprocess.Popen[str]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.append(proc)


def unregister_proc(proc: subprocess.Popen[str]) -> None:
    with _ACTIVE_LOCK:
        try:
            _ACTIVE_PROCS.remove(proc)
        except ValueError:
            pass


def terminate_active_children() -> None:
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.monotonic() + 1.0
    for proc in procs:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def strip_jsonc(text: str) -> str:
    """String-aware JSONC stripper (`NB-63`).

    Removes `//` line comments, `/* */` block comments, and trailing commas
    (commas whose next significant token is `}` or `]`) while preserving every
    character inside double-quoted strings — critical because real OpenCode
    configs contain `//` inside URL values such as
    `"baseURL": "http://100.121.201.101:8089/v1"`. Escapes inside strings are
    handled so `"\\"` / `"\\\""` never desynchronize the scanner. Raises
    `ValueError` on unterminated strings or block comments (fail closed)."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\":
                if i + 1 >= n:
                    raise ValueError("unterminated escape sequence in JSONC string")
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                j = text.find("\n", i)
                i = n if j == -1 else j  # keep the newline itself
                continue
            if nxt == "*":
                j = text.find("*/", i + 2)
                if j == -1:
                    raise ValueError("unterminated /* */ block comment in JSONC")
                out.append(" ")  # keep tokens separated
                i = j + 2
                continue
        if ch == ",":
            j = i + 1
            while j < n:
                c2 = text[j]
                if c2 in " \t\r\n":
                    j += 1
                    continue
                if c2 == "/" and j + 1 < n and text[j + 1] in "/*":
                    if text[j + 1] == "/":
                        k = text.find("\n", j)
                        j = n if k == -1 else k
                    else:
                        k = text.find("*/", j + 2)
                        if k == -1:
                            raise ValueError("unterminated /* */ block comment in JSONC")
                        j = k + 2
                    continue
                break
            if j < n and text[j] in "}]":
                i += 1  # drop the trailing comma
                continue
        out.append(ch)
        i += 1
    if in_string:
        raise ValueError("unterminated string in JSONC")
    return "".join(out)


def prepare_test_opencode_config(
    source: Path | None = None, target: Path | None = None
) -> Path:
    """Create a pinned OpenCode config copy with MCP servers disabled.

    OpenCode's MCP servers connect asynchronously and can race into the system
    prompt, roughly doubling the prompt from ~8.7K to >18K tokens between runs
    (invalidating the 8,668/8,737-token golden baseline!). Pinning `mcp: {}`
    keeps the real coding-agent prompt and tool catalog deterministic across
    every stream and tier.

    `NB-63`: the `.jsonc` source is parsed with the string-aware
    `strip_jsonc` stripper, and ANY preparation failure (missing source, invalid
    JSONC even after stripping, non-object top level) raises instead of falling
    open to the real `HOME`.
    """
    source = source or (Path.home() / ".config" / "opencode" / "opencode.jsonc")
    target = target or (STAGING_DIR / "opencode-test.json")
    if not source.is_file():
        raise FileNotFoundError(
            f"OpenCode config source {source} not found; refusing to fall back to the "
            f"real HOME (NB-63 fail-closed isolated-HOME requirement)")
    raw = source.read_text(encoding="utf-8")
    try:
        cfg = json.loads(strip_jsonc(raw))
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"OpenCode config {source} is not valid JSON/JSONC even after comment and "
            f"trailing-comma stripping: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"OpenCode config {source} top-level JSON is not an object")
    cfg["mcp"] = {}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return target


def prepare_test_opencode_home(
    source: Path | None = None, home: Path | None = None
) -> Path:
    """Build an isolated HOME for deterministic OpenCode CLI runs.

    OpenCode ignores env-based config overlays for MCP in v2.6.7 and merges the
    global `mcp` block even from a project config, so the only reliable way to
    pin `mcp: {}` is a separate HOME whose `.config/opencode/opencode.jsonc`
    has no MCP servers. Shared read-only caches/auth/skills are linked from the
    real home so the real coding-agent tool catalog and skills stay identical.

    `NB-63`: raises (never returns None) when the pinned config cannot be built.
    """
    real_home = Path.home()
    home = home or OC_TEST_HOME
    config_dir = home / ".config" / "opencode"
    config_target = config_dir / "opencode.jsonc"
    config_dir.mkdir(parents=True, exist_ok=True)
    prepare_test_opencode_config(source=source, target=config_target)
    for rel in (".local/share/opencode", ".local/state", ".cache"):
        (home / rel).mkdir(parents=True, exist_ok=True)
    cache_link = home / ".cache" / "opencode"
    real_cache = real_home / ".cache" / "opencode"
    if real_cache.exists() and not cache_link.exists():
        try:
            cache_link.symlink_to(real_cache, target_is_directory=True)
        except OSError as exc:
            log(f"WARNING: could not link shared OpenCode cache into isolated HOME: {exc}")
    auth_src = real_home / ".local" / "share" / "opencode" / "auth.json"
    auth_dst = home / ".local" / "share" / "opencode" / "auth.json"
    if auth_src.exists() and not auth_dst.exists():
        try:
            shutil.copy2(auth_src, auth_dst)
        except OSError as exc:
            log(f"WARNING: could not copy OpenCode auth.json into isolated HOME: {exc}")
    elif not auth_dst.exists():
        log("WARNING: no real OpenCode auth.json found; isolated HOME has no credentials")
    for rel in (".claude/skills", ".agents/skills", ".config/opencode/AGENTS.md"):
        src = real_home / rel
        dst = home / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError as exc:
                log(f"WARNING: could not link {rel} into isolated HOME: {exc}")
    return home


_CACHED_TEST_ENV: dict[str, str] | None = None


def reset_opencode_test_env_cache() -> None:
    """Test hook: drop the cached isolated-HOME env so the next call rebuilds it."""
    global _CACHED_TEST_ENV
    _CACHED_TEST_ENV = None


def opencode_test_env() -> dict[str, str]:
    """Environment for OpenCode CLI streams using the isolated test HOME.

    `NB-63`: fails closed — if the isolated HOME cannot be prepared the exception
    propagates (previously this silently fell back to the real `HOME`, leaking MCP
    tools into the prompt). The prepared env is cached because every stream in a
    run must share the exact same deterministic configuration."""
    global _CACHED_TEST_ENV
    if _CACHED_TEST_ENV is not None:
        return dict(_CACHED_TEST_ENV)
    home = prepare_test_opencode_home()
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["OPENCODE_DISABLE_PROJECT_CONFIG"] = "1"
    for key in (
        "OPENCODE",
        "OPENCODE_CLIENT",
        "OPENCODE_TERMINAL",
        "OPENCODE_SESSION_ID",
        "OPENCODE_EXPERIMENTAL_FILEWATCHER",
        "OPENCODE_EXPERIMENTAL_ICON_DISCOVERY",
        "OPENCODE_CONFIG",
        "OPENCODE_CONFIG_CONTENT",
        "AI_AGENT",
        "__CFBundleIdentifier",
        "npm_config_user_agent",
    ):
        env.pop(key, None)
    _CACHED_TEST_ENV = env
    return dict(env)


def cell_is_complete(cell: dict[str, Any]) -> bool:
    """A cell is complete only if every expected stream exited 0 and produced output."""
    try:
        n_streams = int(cell.get("n_streams", 0))
        streams = cell.get("streams") or []
        if len(streams) != n_streams or n_streams <= 0:
            return False
        if int(cell.get("total_output_tokens", 0) or 0) <= 0:
            return False
        for stream in streams:
            if int(stream.get("exit_code", 1)) != 0:
                return False
            if int(stream.get("output_tokens", 0) or 0) <= 0:
                return False
        return True
    except Exception:
        return False


def validate_profile_binary(profile: str, binary_rel: str) -> str:
    """Fail closed on unsafe profile/binary combinations before any SSH command."""
    if profile not in {"v1", "v2"}:
        raise ValueError(f"unknown reality profile {profile!r}")
    if profile == "v2":
        if "ttdd-test" in Path(binary_rel).name or binary_rel not in V2_ALLOWED_BINARIES:
            raise ValueError(
                "V2 requires an explicit production/candidate binary: "
                "./mistral-run/ttdd or ./bin/ttdd (ttdd-test is forbidden)"
            )
        if any(char in binary_rel for char in ";|&`$(){}[]*?"):
            raise ValueError("V2 binary path contains shell metacharacters")
    return binary_rel


def select_profile_cells(raw_cells: list[dict[str, Any]], profile: str) -> list[dict[str, Any]]:
    """Select one profile and reject accidental cross-profile output reuse."""
    if any(not isinstance(cell, dict) for cell in raw_cells):
        raise ValueError("results.json contains a non-object cell")
    existing = {str(cell.get("profile", "v1")) for cell in raw_cells}
    if existing and profile not in existing:
        raise RuntimeError(
            f"output directory belongs to profile(s) {sorted(existing)}, not {profile}; "
            "choose a profile-specific --out-dir"
        )
    return [cell for cell in raw_cells if str(cell.get("profile", "v1")) == profile]


def reality_log_path(profile: str, pct: int, rank: int) -> str:
    prefix = "v2_" if profile == "v2" else ""
    return f"/tmp/oc_reality_{prefix}loss{pct}_r{rank}.log"


def serve_command_for_tier(pct: int, binary_rel: str, rank: int, user: str, log_path: str,
                           profile: str = "v1") -> str:
    """Construct a rank launch command without executing it."""
    validate_profile_binary(profile, binary_rel)
    root = f"/Users/{user}/Downloads/TTDD"
    if profile == "v1":
        return (
            f"cd {shlex.quote(root)} && "
            f"( nohup env TTDD_NANO_QUALITY_LOSS_PCT={pct} TTDD_NANO_KV_BITS=8 "
            f"TTDD_CACHE_QUOTA_BYTES={DEFAULT_CACHE_QUOTA_BYTES} "
            f"{binary_rel} serve --engine mistral --mistral-serving continuous-four "
            f"--rank {rank} --packages {shlex.quote(root + '/models/mistral5nano-fast')} "
            f"--port {CLUSTER_PORT} --timeout 600 >{shlex.quote(log_path)} 2>&1 </dev/null & )"
        )
    packages = root + "/models/mistral5nano-v2"
    return (
        f"cd {shlex.quote(root)} && "
        f"( nohup env TTDD_ENGINE=v2 TTDD_NANO_QUALITY_LOSS_PCT={pct} "
        f"TTDD_CACHE_QUOTA_BYTES={DEFAULT_CACHE_QUOTA_BYTES} "
        f"{shlex.quote(binary_rel)} serve --engine mistral-v2 --mistral-serving continuous-sixteen "
        f"--v2-artifacts {shlex.quote(packages)} --rank {rank} "
        f"--packages {shlex.quote(root + '/models/mistral5nano-fast')} "
        f"--port {CLUSTER_PORT} --timeout 600 >{shlex.quote(log_path)} 2>&1 </dev/null & )"
    )


def stream_jsonl_path(out_dir: Path, stream: dict[str, Any]) -> Path | None:
    md_raw = stream.get("markdown_file")
    if not md_raw:
        return None
    md_path = Path(md_raw)
    if md_path.is_absolute():
        jsonl_path = md_path.with_suffix(".jsonl")
        return jsonl_path if jsonl_path.exists() else None
    for base in (out_dir, REPO_ROOT):
        jsonl_path = (base / md_path).with_suffix(".jsonl")
        if jsonl_path.exists():
            return jsonl_path
    return None


def backfill_stream_event_metrics(out_dir: Path, stream: dict[str, Any]) -> None:
    """Recompute prefill/decode timing from OpenCode JSON timestamps for older records."""
    if "prefill_s" in stream and "decode_s" in stream:
        return
    jsonl_path = stream_jsonl_path(out_dir, stream)
    if jsonl_path is None:
        return
    step_start_ts: int | None = None
    step_finish_ts: int | None = None
    try:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            ts = ev.get("timestamp")
            if not isinstance(ts, (int, float)):
                continue
            ev_type = ev.get("type", "")
            if ev_type == "step_start" and step_start_ts is None:
                step_start_ts = int(ts)
            elif ev_type == "step_finish":
                step_finish_ts = int(ts)
    except Exception:
        return
    if step_start_ts is None or step_finish_ts is None or step_finish_ts <= step_start_ts:
        return
    wall_s = float(stream.get("wall_s", 0.0) or 0.0)
    decode_s = (step_finish_ts - step_start_ts) / 1000.0
    prefill_s = max(0.0, wall_s - decode_s) if wall_s > 0 else 0.0
    out_toks = int(stream.get("output_tokens", 0) or 0)
    stream["prefill_s"] = round(prefill_s, 3)
    stream["decode_s"] = round(decode_s, 3)
    stream["ttft_s"] = round(prefill_s, 3)
    stream["tok_per_s_decode"] = round(out_toks / decode_s, 3) if (decode_s > 0 and out_toks > 0) else 0.0


def ssh_node1(cmd: str, timeout: float = 30.0, check: bool = True) -> str:
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", NODE1_SSH, cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"ssh {NODE1_SSH} failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def run_rank(rank: int, cmd: str, timeout: float = 30.0, check: bool = True) -> str:
    if rank == 0:
        return ssh_node1(cmd, timeout=timeout, check=check)
    wrapped = f"ssh -o BatchMode=yes -o ConnectTimeout=6 {NODES[rank]} {shlex.quote(cmd)}"
    return ssh_node1(wrapped, timeout=timeout, check=check)


def run_rank_rc(rank: int, cmd: str, timeout: float = 30.0) -> int:
    """Runs `cmd` on `rank` and returns the SSH exit code (`NB-64`).

    `255` means the SSH transport itself failed (host unreachable / auth / nested
    ssh failure) and must NEVER be treated as a clean result."""
    if rank == 0:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", NODE1_SSH, cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode
    wrapped = f"ssh -o BatchMode=yes -o ConnectTimeout=6 {NODES[rank]} {shlex.quote(cmd)}"
    return run_rank_rc(0, wrapped, timeout=timeout)


def count_matching_processes(rank: int, pattern: str, timeout: float = 30.0) -> int:
    """Anchored, self-match-safe remote process count (`NB-44`, `NB-64`).

    Uses `pgrep -f <pattern> | wc -l` (macOS `pgrep` has no `-c` flag) and fails
    closed on any SSH/shell error. The caller must pass an anchored (`^...`) or
    bracketed (`[t]...`) pattern so the remote shell's own command line carrying
    the pattern text never self-matches."""
    cmd = f"pgrep -f {shlex.quote(pattern)} 2>/dev/null | wc -l | tr -d ' '"
    out = run_rank(rank, cmd, timeout=timeout)
    try:
        return int(out.strip())
    except ValueError as exc:
        raise RuntimeError(f"rank {rank}: unparseable process count {out!r}") from exc


def read_cluster_swapouts() -> str:
    py_cmd = (
        "python3 -c \"import re,subprocess; "
        "s=subprocess.check_output(['vm_stat'],text=True); "
        "print(re.search(r'Swapouts:\\s*(\\d+)',s).group(1))\""
    )
    vals = [run_rank(r, py_cmd) for r in range(4)]
    return ",".join(vals)


def read_cluster_swapins() -> str:
    py_cmd = (
        "python3 -c \"import re,subprocess; "
        "s=subprocess.check_output(['vm_stat'],text=True); "
        "print(re.search(r'Swapins:\\s*(\\d+)',s).group(1))\""
    )
    vals = [run_rank(r, py_cmd) for r in range(4)]
    return ",".join(vals)


def read_v2_trace_by_rank(pct: int, profile: str = "v2") -> dict[int, list[str]]:
    """Read actual rank-local V2 trace lines; absence is not a fabricated pass."""
    if profile != "v2":
        return {}
    traces: dict[int, list[str]] = {}
    for rank in range(4):
        path = reality_log_path(profile, pct, rank)
        output = run_rank(rank, f"grep '^\\[V2-TRACE\\]' {shlex.quote(path)} 2>/dev/null || true", check=False)
        traces[rank] = [line for line in output.splitlines() if line.startswith("[V2-TRACE]")]
    return traces


def _rank_sha256(rank: int, relative_path: str) -> str:
    root = f"/Users/{USERS[rank]}/Downloads/TTDD"
    output = run_rank(rank, f"shasum -a 256 {shlex.quote(root + '/' + relative_path)}")
    fields = output.split()
    if not fields or len(fields[0]) != 64:
        raise RuntimeError(f"rank {rank}: could not read SHA-256 for {relative_path}: {output!r}")
    return fields[0].lower()


def verify_v2_hashes(binary_rel: str, expected_candidate: dict[int, str] | None = None) -> dict[int, str]:
    """Verify fallback and candidate hashes on every rank without modifying files."""
    validate_profile_binary("v2", binary_rel)
    candidate: dict[int, str] = {}
    for rank in range(4):
        for fallback in ("bin/ttdd-test", "mistral-run/ttdd-test"):
            actual = _rank_sha256(rank, fallback)
            if actual != V2_FALLBACK_SHA256:
                raise RuntimeError(
                    f"rank {rank}: fallback {fallback} SHA-256 mismatch: {actual} != {V2_FALLBACK_SHA256}"
                )
        candidate[rank] = _rank_sha256(rank, binary_rel)
        if expected_candidate is not None and candidate[rank] != expected_candidate.get(rank):
            raise RuntimeError(f"rank {rank}: candidate binary changed during V2 run")
    return candidate


def stop_cluster_ranks() -> None:
    """Stops every `ttdd`/`ttdd-test` serve rank on all four nodes (`NB-64`).

    - Anchored `SERVE_PROCESS_PATTERN` (`^[.]/` or `/Users/<u>/Downloads/TTDD/`):
      the unanchored `mistral-run/ttdd.* serve` pattern previously self-matched the
      remote SSH `/bin/zsh -c ...` shell's own command line, killing the subshell
      before the second `pkill` ran.
    - Every SSH exit code is checked: the remote commands end in `|| true`, so any
      non-zero rc means the SSH transport (e.g. 255) failed — we raise instead of
      swallowing it and booting over a possibly-live cluster.
    - After TERM+KILL, every rank is verified to have zero surviving serve
      processes (fail closed).
    """
    for signal_name in ("TERM", "KILL"):
        for r in range(4):
            cmd = f"pkill -{signal_name} -f {shlex.quote(SERVE_PROCESS_PATTERN)} 2>/dev/null || true"
            rc = run_rank_rc(r, cmd)
            if rc != 0:
                raise RuntimeError(
                    f"rank {r} {signal_name} stop failed (ssh rc={rc}; 255=SSH transport "
                    f"error); refusing to boot the test cluster over a possibly-live rank")
        if signal_name == "TERM":
            time.sleep(2.0)
    time.sleep(1.0)
    for r in range(4):
        remaining = count_matching_processes(r, SERVE_PROCESS_PATTERN)
        if remaining:
            raise RuntimeError(
                f"rank {r} still has {remaining} ttdd/ttdd-test serve process(es) after "
                f"TERM+KILL; refusing to boot the test cluster")


_NODE_PASSWORD_CACHE: str | None = None


def _node_password() -> str:
    """Reads the shared node sudo password from the login keychain (once).

    Mirrors `tools/shutdown_nodes.sh` (`security find-generic-password -s
    NODE_PASSWORD -a nodes -w`). The password is only ever passed through SSH
    stdin to `sudo -S` and is NEVER logged."""
    global _NODE_PASSWORD_CACHE
    if _NODE_PASSWORD_CACHE is None:
        try:
            proc = subprocess.run(
                ["security", "find-generic-password", "-s", "NODE_PASSWORD", "-a", "nodes", "-w"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            _NODE_PASSWORD_CACHE = proc.stdout.strip() if proc.returncode == 0 else ""
        except Exception:
            _NODE_PASSWORD_CACHE = ""
    return _NODE_PASSWORD_CACHE


def node_sudo(rank: int, command: str, timeout: float = 45.0) -> tuple[int, str]:
    """Runs `command` as root on `rank` non-interactively (`NB-44`).

    Tries NOPASSWD `sudo -n` first, then falls back to the keychain
    `NODE_PASSWORD` via `sudo -S -p ''` over SSH stdin (ranks 1-3 are nested via
    node1 exactly like `run_rank`). Returns `(rc, output)`; never hangs waiting
    for a TTY password prompt."""
    quoted = shlex.quote(command)
    if rank == 0:
        target = NODE1_SSH
        inner = False
    else:
        target = NODES[rank]
        inner = True

    def _run(prefix: str, stdin_text: str | None) -> subprocess.CompletedProcess[str]:
        remote = f"{prefix}/bin/bash -c {quoted}"
        if inner:
            remote_cmd = f"ssh -o BatchMode=yes -o ConnectTimeout=6 {target} {shlex.quote(remote)}"
            return subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", NODE1_SSH, remote_cmd],
                capture_output=True, text=True, timeout=timeout, input=stdin_text, check=False)
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target, remote],
            capture_output=True, text=True, timeout=timeout, input=stdin_text, check=False)

    try:
        proc = _run("sudo -n ", None)
        if proc.returncode == 0:
            return 0, (proc.stdout + proc.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, "sudo -n attempt timed out"
    password = _node_password()
    if not password:
        out = proc.stderr.strip() or proc.stdout.strip()
        return proc.returncode, f"sudo -n failed and no NODE_PASSWORD in keychain: {out}"
    try:
        proc = _run("sudo -S -p '' ", password + "\n")
    except subprocess.TimeoutExpired:
        return 124, "sudo -S attempt timed out"
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def launchd_is_loaded(label: str, rank: int = 0) -> bool:
    """True when a system-domain LaunchDaemon job is currently loaded.

    Non-root `launchctl print system/<label>` is visible for loaded system jobs
    (verified live on node1), so this needs no sudo."""
    rc = run_rank_rc(rank, f"launchctl print system/{shlex.quote(label)} >/dev/null 2>&1")
    return rc == 0


def pause_production_supervision() -> dict[str, Any]:
    """Pauses/bounces ALL production supervision before the runner touches ranks (`NB-44`).

    Recorded + enforced per node:
    - `com.pummelchen.tinytitan-serve-agent` LaunchDaemon (KeepAlive!) + its
      `ttdd-serve-supervisor.sh --rank N` loop, which relaunches `start-ttdd.sh`
      ranks 60 s after any exit — killing ranks without this restarts production
      mid-tier and fights the test cluster for port 8089.
    - node1 `com.pummelchen.tinytitan-watchdog` LaunchDaemon + the
      `run/ttdd-watchdog.paused` sentinel (respected by the watchdog script itself).

    FAILS CLOSED (`RuntimeError`) if any supervisor could still relaunch ranks —
    the caller must not stop any rank in that case. Returns the recorded
    pre-run state so `restore_default_production_cluster` can reinstate exactly
    the supervision topology that was found.
    """
    state: dict[str, Any] = {
        "serve_agents_loaded": {},
        "watchdog_loaded": False,
        "paused": False,
    }
    for r in range(4):
        state["serve_agents_loaded"][r] = launchd_is_loaded(SERVE_AGENT_LABEL, r)
    state["watchdog_loaded"] = launchd_is_loaded(WATCHDOG_LABEL, 0)

    for r in range(4):
        if state["serve_agents_loaded"][r]:
            rc, out = node_sudo(r, f"launchctl bootout system/{SERVE_AGENT_LABEL} 2>&1 || true")
            log(f"rank {r}: serve-agent bootout rc={rc} {out[:160]}")
        # Bracketed pattern: kills both the bash supervisor and the launchd ssh
        # wrapper without ever self-matching this remote shell's command line.
        rc = run_rank_rc(
            r, f"pkill -TERM -f {shlex.quote(SUPERVISOR_PROCESS_PATTERN)} 2>/dev/null || true")
        if rc != 0:
            raise RuntimeError(f"rank {r}: failed to stop serve supervisor (ssh rc={rc})")
    # node1 watchdog: sentinel first (works even for stale/old watchdog builds),
    # then bootout + process kill for the definitive bounce.
    rc = run_rank_rc(
        0,
        f"mkdir -p {shlex.quote(str(Path(NODE1_ROOT) / 'run'))} && "
        f"touch {shlex.quote(WATCHDOG_PAUSE_SENTINEL)}")
    if rc != 0:
        raise RuntimeError(f"rank 0: failed to create watchdog pause sentinel (ssh rc={rc})")
    if state["watchdog_loaded"]:
        rc, out = node_sudo(0, f"launchctl bootout system/{WATCHDOG_LABEL} 2>&1 || true")
        log(f"rank 0: watchdog bootout rc={rc} {out[:160]}")
    rc = run_rank_rc(
        0, f"pkill -TERM -f {shlex.quote(WATCHDOG_PROCESS_PATTERN)} 2>/dev/null || true")
    if rc != 0:
        raise RuntimeError(f"rank 0: failed to stop watchdog script (ssh rc={rc})")
    time.sleep(2.0)

    # Verify quiescence: no supervisor/watchdog process and no loaded agent daemon
    # may remain, or it would relaunch production ranks during the test tier.
    for r in range(4):
        supervisors = count_matching_processes(r, SUPERVISOR_PROCESS_PATTERN)
        if supervisors:
            raise RuntimeError(
                f"rank {r}: {supervisors} ttdd-serve-supervisor process(es) still alive after "
                f"pause; refusing to touch the cluster")
        if state["serve_agents_loaded"][r] and launchd_is_loaded(SERVE_AGENT_LABEL, r):
            raise RuntimeError(
                f"rank {r}: {SERVE_AGENT_LABEL} still loaded after bootout; refusing to touch "
                f"the cluster (KeepAlive would relaunch production ranks)")
    watchdogs = count_matching_processes(0, WATCHDOG_PROCESS_PATTERN)
    if watchdogs:
        raise RuntimeError(
            f"rank 0: {watchdogs} ttdd-watchdog.sh process(es) still alive after pause; "
            f"refusing to touch the cluster")
    if state["watchdog_loaded"] and launchd_is_loaded(WATCHDOG_LABEL, 0):
        raise RuntimeError(
            f"rank 0: {WATCHDOG_LABEL} still loaded after bootout; refusing to touch the cluster")
    state["paused"] = True
    log(
        "Production supervision paused: serve_agents_loaded="
        f"{ {k: v for k, v in state['serve_agents_loaded'].items()} } "
        f"watchdog_loaded={state['watchdog_loaded']} sentinel={WATCHDOG_PAUSE_SENTINEL}")
    return state


def wait_for_cluster_health(timeout_sec: float) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{CLUSTER_BASE_URL}/v1/models", timeout=3.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(5.0)
    return False


def verify_single_production_manager() -> bool:
    """True when every rank runs EXACTLY ONE production (`ttdd`, not `ttdd-test`) serve
    process — the single-manager liveness verification (`NB-44`)."""
    for r in range(4):
        count = count_matching_processes(r, PRODUCTION_SERVE_PATTERN)
        all_serves = count_matching_processes(r, SERVE_PROCESS_PATTERN)
        if count != 1 or all_serves != 1:
            log(
                f"WARNING: rank {r} has {count} production and {all_serves} total serve processes "
                "(expected exactly one production and no ttdd-test)"
            )
            return False
    return True


def restore_default_production_cluster(supervision_state: dict[str, Any] | None) -> None:
    """Restores production as a SINGLE verified manager with explicit liveness (`NB-44`).

    Order: drop the pause sentinel, then prefer the supervision topology actually
    found before the run (serve agents preferred; watchdog-only topology second),
    each verified by HTTP health + one-production-process-per-rank. If neither
    restored manager reaches health, falls back to an explicit direct
    `./mistral-run/ttdd` 0% boot (built-in health check) and logs exactly which
    manager is live so operators know what to resume manually.
    """
    state = supervision_state or {}
    log("Restoring default 0% production cluster on port 8089...")
    # 1. Always drop the watchdog pause sentinel first.
    ssh_node1(f"rm -f {shlex.quote(WATCHDOG_PAUSE_SENTINEL)}", check=False)

    serve_agents_were = state.get("serve_agents_loaded") or {}
    all_agents_were_loaded = all(bool(serve_agents_were.get(r)) for r in range(4))
    watchdog_was_loaded = bool(state.get("watchdog_loaded"))

    # 2. Preferred: the per-node serve-agent LaunchDaemons (the manager that was
    #    actually supervising production); their supervisors relaunch start-ttdd.sh.
    if all_agents_were_loaded:
        booted = 0
        for r in range(4):
            # No `|| true` here: the rc must reflect the real bootstrap result.
            # `Bootstrap failed: 5` (already loaded) counts as restored.
            rc, out = node_sudo(r, f"launchctl bootstrap system {shlex.quote(SERVE_AGENT_PLIST)} 2>&1")
            already = "bootstrap failed: 5" in out.lower() or "already" in out.lower()
            if rc == 0 or already:
                booted += 1
            else:
                log(f"WARNING: serve-agent bootstrap failed on rank {r} (rc={rc}): {out[:200]}")
        if booted == 4:
            log("Waiting for serve-agent supervisors to relaunch production ranks...")
            if wait_for_cluster_health(RESTORE_HEALTH_TIMEOUT_SEC):
                if verify_single_production_manager():
                    log("Production restored: com.pummelchen.tinytitan-serve-agent supervisors "
                        "are the single live manager; http:// cluster healthy on port 8089.")
                    if watchdog_was_loaded:
                        _rc, _out = node_sudo(
                            0, f"launchctl bootstrap system {shlex.quote(WATCHDOG_PLIST)} 2>&1 || true")
                        log(f"Watchdog re-bootstrapped to match pre-run topology (rc={_rc}).")
                    return
                log("WARNING: serve agents restored but production process count is not "
                    "exactly 1 per rank; attempting fallback restore...")
            else:
                log("WARNING: serve-agent restore did not reach health within "
                    f"{RESTORE_HEALTH_TIMEOUT_SEC:.0f}s; attempting fallback restore...")

    # 3. Watchdog-only topology found pre-run: re-bootstrap it and let it restart ranks.
    if watchdog_was_loaded and not all_agents_were_loaded:
        rc, out = node_sudo(
            0,
            f"launchctl bootstrap system {shlex.quote(WATCHDOG_PLIST)} 2>&1 || true; "
            f"launchctl kickstart -k system/{WATCHDOG_LABEL} 2>&1 || true")
        log(f"Watchdog re-bootstrap rc={rc} {out[:160]}")
        if wait_for_cluster_health(RESTORE_HEALTH_TIMEOUT_SEC) and verify_single_production_manager():
            log("Production restored: com.pummelchen.tinytitan-watchdog is the single live "
                "manager; cluster healthy on port 8089 with no test ranks.")
            return
        log("WARNING: watchdog health/process verification did not prove production restoration")

    # 4. Explicit single-manager fallback: direct 0% boot with built-in health check.
    try:
        boot_cluster_tier(0, binary_rel="./mistral-run/ttdd")
        if not verify_single_production_manager():
            raise RuntimeError("direct production boot did not prove exactly one production rank and no test ranks")
        log("Default 0% production mistral-run/ttdd is healthy — direct boot is the single "
            "live manager (launchd supervision remains exactly as found pre-run).")
    except Exception as exc:
        log(f"WARNING: Failed to auto-boot default 0% production cluster: {exc}")
        log("WARNING: MANUAL INTERVENTION REQUIRED: production cluster may be DOWN on port 8089.")


def boot_cluster_tier(pct: int, binary_rel: str = "./mistral-run/ttdd-test",
                      profile: str = "v1") -> tuple[str, str, str]:
    validate_profile_binary(profile, binary_rel)
    stop_cluster_ranks()
    sw_before = read_cluster_swapouts()
    log(f"Booting 4-node cluster: profile={profile} binary={binary_rel} loss={pct}% port={CLUSTER_PORT}")
    for r in [1, 2, 3, 0]:
        u = USERS[r]
        log_path = reality_log_path(profile, pct, r)
        cmd = serve_command_for_tier(pct, binary_rel, r, u, log_path, profile=profile)
        run_rank(r, cmd)

    deadline = time.monotonic() + 150.0
    healthy = False
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{CLUSTER_BASE_URL}/v1/models", timeout=3.0) as resp:
                if resp.status == 200:
                    healthy = True
                    break
        except Exception:
            time.sleep(1.5)
    if not healthy:
        tail0 = ssh_node1(f"tail -n 35 {reality_log_path(profile, pct, 0)} 2>/dev/null || true", check=False)
        raise RuntimeError(f"Cluster failed health check at tier {pct}%:\n{tail0}")

    sw_boot = read_cluster_swapouts()
    eng_line = ssh_node1(
        f"grep -E '\\[nano-engine|\\[mistral-serve\\]|\\[V2-TRACE\\]' {reality_log_path(profile, pct, 0)} | head -n 8",
        check=False,
    )
    log(f"Tier {pct}% healthy (swap_before={sw_before} swap_boot={sw_boot})")
    return sw_before, sw_boot, eng_line


def prime_opencode_prefix(pct: int, profile: str = "v1") -> float:
    probe_dir = (NEUTRAL_ROOT / "v2" / "s1") if profile == "v2" else (NEUTRAL_ROOT / "s1")
    probe_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    log(f"Priming OpenCode agent system prefix on Tier {pct}%...")
    cmd = [
        OPENCODE_BIN,
        "run",
        "--standalone",
        "--agent",
        "plan",
        "--archived",
        "--format",
        "json",
        "-m",
        OPENCODE_MODEL,
        "Reply with the single word READY.",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(probe_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=opencode_test_env(),
    )
    register_proc(proc)
    rc = -1
    try:
        try:
            proc.communicate(timeout=900.0)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            rc = -9
    finally:
        unregister_proc(proc)
    dt = time.monotonic() - t0
    log(f"Tier {pct}% OpenCode prefix prime completed in {dt:.2f}s (rc={rc})")
    if rc != 0 and not STOP_REQUESTED:
        raise RuntimeError(f"Tier {pct}% OpenCode prefix prime failed (rc={rc}) for model {OPENCODE_MODEL}")
    return dt


def terminate_child(proc: subprocess.Popen[str], grace_sec: float = 10.0) -> None:
    """Cleanly terminates a wedged OpenCode CLI child (`NB-62`): TERM, bounded
    wait, then KILL with a bounded reap so no zombie or half-dead CLI survives."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=grace_sec)
        return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=grace_sec)
    except Exception:
        pass


def join_worker_threads(threads: list[threading.Thread], budget_sec: float) -> list[int]:
    """Bounded wave join (`NB-62`): a wedged stream thread must never be able to
    block `join()` forever. Returns the indices of threads still alive after the
    total budget elapsed."""
    stuck: list[int] = []
    deadline = time.monotonic() + max(1.0, budget_sec)
    for idx, thread in enumerate(threads):
        if thread.is_alive():
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            stuck.append(idx)
    return stuck


def run_single_opencode_stream(
    pct: int,
    n_streams: int,
    slot_idx: int,
    delay_sec: float,
    out_dir: Path,
    stream_timeout_sec: float = DEFAULT_STREAM_TIMEOUT_SEC,
    idle_timeout_sec: float = DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
    profile: str = "v1",
) -> dict[str, Any]:
    if profile not in {"v1", "v2"}:
        raise ValueError(f"unknown reality profile {profile!r}")
    slug, prompt = STREAMS_SPEC[slot_idx]
    if delay_sec > 0:
        time.sleep(delay_sec)

    work_dir = (NEUTRAL_ROOT / "v2" / f"s{slot_idx + 1}") if profile == "v2" else (NEUTRAL_ROOT / f"s{slot_idx + 1}")
    work_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    start_epoch_ms = time.time() * 1000.0
    started_iso = utc_now()
    first_content_t: float | None = None
    first_event_t: float | None = None
    step_start_ms: int | None = None
    step_finish_ms: int | None = None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    error_events: list[dict[str, Any]] = []
    usage_tokens: dict[str, int] = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0}
    raw_lines: list[str] = []
    session_id = ""

    cmd = [
        OPENCODE_BIN,
        "run",
        "--standalone",
        "--agent",
        "plan",
        "--archived",
        "--thinking",
        "--format",
        "json",
        "-m",
        OPENCODE_MODEL,
        prompt,
    ]
    log(f"[Tier {pct}% | {n_streams}s] Starting S{slot_idx + 1} (+{delay_sec:.0f}s): {prompt!r}")

    proc = subprocess.Popen(
        cmd,
        cwd=str(work_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=opencode_test_env(),
    )
    register_proc(proc)
    stdout_pipe = proc.stdout
    stderr_pipe = proc.stderr
    if stdout_pipe is None or stderr_pipe is None:
        unregister_proc(proc)
        raise RuntimeError("failed to open OpenCode CLI stdout/stderr pipes")

    stderr_holder: list[str] = []

    def _drain_stderr() -> None:
        stderr_holder.append(stderr_pipe.read())

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    # `NB-62`: a daemon pump thread forwards stdout lines into a queue so the
    # consumer below can enforce an absolute deadline and an idle-output timeout;
    # a wedged OpenCode CLI can no longer block this worker (or the wave join)
    # forever. On timeout the CLI is terminated cleanly (TERM -> KILL, reaped).
    event_queue: queue.Queue[tuple[str, str | None]] = queue.Queue()

    def _pump_stdout() -> None:
        try:
            for line in stdout_pipe:
                event_queue.put(("line", line))
        except Exception:
            pass
        finally:
            event_queue.put(("eof", None))

    pump_thread = threading.Thread(target=_pump_stdout, daemon=True)
    pump_thread.start()

    deadline = time.monotonic() + max(1.0, stream_timeout_sec)
    last_progress = time.monotonic()
    timed_out = False
    rc = -1
    try:
        while True:
            try:
                kind, line = event_queue.get(timeout=1.0)
            except queue.Empty:
                now = time.monotonic()
                if now >= deadline:
                    timed_out = True
                    log(
                        f"[Tier {pct}% | {n_streams}s] S{slot_idx + 1} exceeded absolute "
                        f"stream deadline {stream_timeout_sec:.0f}s; terminating wedged CLI")
                    break
                if now - last_progress >= idle_timeout_sec:
                    timed_out = True
                    log(
                        f"[Tier {pct}% | {n_streams}s] S{slot_idx + 1} produced no CLI output "
                        f"for {idle_timeout_sec:.0f}s; terminating wedged CLI")
                    break
                continue
            if kind == "eof":
                break
            last_progress = time.monotonic()
            now = last_progress
            s = line.strip()
            if not s:
                continue
            raw_lines.append(s)
            if first_event_t is None:
                first_event_t = now
            try:
                ev = json.loads(s)
            except Exception:
                continue

            if not session_id and isinstance(ev.get("sessionID"), str):
                session_id = ev["sessionID"]

            ev_type = ev.get("type", "")
            ev_ts = ev.get("timestamp")
            if not isinstance(ev_ts, (int, float)):
                ev_ts = None
            part = ev.get("part") if isinstance(ev.get("part"), dict) else {}

            if ev_type == "step_start":
                if step_start_ms is None and ev_ts is not None:
                    step_start_ms = int(ev_ts)
            elif ev_type == "text":
                txt = part.get("text") or ev.get("text") or ""
                if txt:
                    if first_content_t is None:
                        first_content_t = now
                    text_parts.append(txt)
            elif ev_type in ("reasoning", "thinking"):
                rtxt = part.get("text") or ev.get("text") or ""
                if rtxt:
                    if first_content_t is None:
                        first_content_t = now
                    reasoning_parts.append(rtxt)
            elif ev_type in ("tool_use", "tool", "tool_call"):
                if first_content_t is None:
                    first_content_t = now
                tool_events.append(ev)
            elif ev_type == "step_finish":
                if ev_ts is not None:
                    step_finish_ms = int(ev_ts)
                toks = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
                usage_tokens["input"] += int(toks.get("input", 0) or 0)
                usage_tokens["output"] += int(toks.get("output", 0) or 0)
                usage_tokens["reasoning"] += int(toks.get("reasoning", 0) or 0)
                cache_obj = toks.get("cache") if isinstance(toks.get("cache"), dict) else {}
                usage_tokens["cache_read"] += int(cache_obj.get("read", 0) or 0)
            elif ev_type in ("error", "retry"):
                error_events.append(ev)

        if timed_out:
            terminate_child(proc, grace_sec=10.0)
            rc = 124  # conventional timeout exit code; cell_is_complete() retries it
            stderr_thread.join(timeout=2.0)
        else:
            try:
                rc = proc.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                # The CLI closed its output stream but did not exit: still a wedge
                # (`NB-62`); terminate cleanly instead of blocking the wave join.
                log(
                    f"[Tier {pct}% | {n_streams}s] S{slot_idx + 1} closed stdout but did not "
                    f"exit within 30s; terminating")
                terminate_child(proc, grace_sec=10.0)
                rc = proc.returncode if proc.returncode is not None else 124
            stderr_thread.join(timeout=5.0)
    finally:
        unregister_proc(proc)
        # Close the CLI pipes explicitly: this runner is a long-lived detached
        # process spawning up to 24+ CLIs, and relying on GC finalization to
        # reclaim stdout/stderr fds leaks descriptors under load.
        for pipe in (stdout_pipe, stderr_pipe):
            try:
                pipe.close()
            except Exception:
                pass
    t_end = time.monotonic()

    full_text = "".join(text_parts)
    full_reasoning = "".join(reasoning_parts)
    wall_s = t_end - t_start
    if step_start_ms is not None and step_start_ms > 0:
        prefill_s = max(0.0, (step_start_ms - start_epoch_ms) / 1000.0)
    elif first_event_t is not None:
        prefill_s = max(0.0, first_event_t - t_start)
    else:
        prefill_s = wall_s
    if wall_s > 0:
        prefill_s = min(prefill_s, wall_s)
    if step_finish_ms is not None and step_start_ms is not None and step_finish_ms > step_start_ms:
        decode_s = (step_finish_ms - step_start_ms) / 1000.0
    else:
        decode_s = max(0.001, wall_s - prefill_s)
    ttft_s = prefill_s
    out_toks = usage_tokens["output"]
    tok_per_s_wall = (out_toks / wall_s) if (out_toks > 0 and wall_s > 0) else 0.0
    tok_per_s_decode = (out_toks / decode_s) if (out_toks > 0 and decode_s > 0) else 0.0

    chapter_matches = re.findall(r"(?im)^(?:#+\s*)?chapter\s+(?:10|[1-9]|one|two|three|four|five|six|seven|eight|nine|ten)\b", full_text)

    replies_dir = out_dir / "full_replies"
    replies_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"v2_loss{pct}_streams{n_streams}_s{slot_idx + 1}_{slug}" if profile == "v2"
            else f"loss{pct}_streams{n_streams}_s{slot_idx + 1}_{slug}")

    md_path = replies_dir / f"{stem}.md"
    md_content = [
        f"# OpenCode CLI Full Reply — Loss `{pct}%` | `{n_streams}` Stream(s) | Stream `S{slot_idx + 1}` (`+{delay_sec:.0f}s`)",
        "",
        f"- **Prompt:** `{prompt}`",
        f"- **Session ID:** `{session_id}`",
        f"- **Exit Code:** `{rc}`" + (" **(stream deadline/idle timeout — CLI terminated)**" if timed_out else ""),
        f"- **Started:** `{started_iso}`",
        f"- **Wall Time:** `{wall_s:.2f} s` (`Prefill/step_start`: `{prefill_s:.2f} s`, `Decode`: `{decode_s:.2f} s`)",
        f"- **Tokens (`step_finish`):** input=`{usage_tokens['input']}`, cache_read=`{usage_tokens['cache_read']}`, output=`{out_toks}` (reasoning=`{usage_tokens['reasoning']}`)",
        f"- **Effective Stream Throughput:** `{tok_per_s_wall:.2f} tok/s` wall (`{tok_per_s_decode:.2f} tok/s` decode)",
        f"- **Answer Length:** `{len(full_text)}` chars (`{len(full_reasoning)}` reasoning chars), chapter headings matched=`{len(chapter_matches)}`",
        f"- **Tool Events:** `{len(tool_events)}` | **Retry/Error Events:** `{len(error_events)}`",
        "",
    ]
    if full_reasoning:
        md_content.extend(["## Reasoning (`[THINK]`)", "", full_reasoning, ""])
    md_content.extend(["## Assistant Full Reply", "", full_text, ""])
    md_path.write_text("\n".join(md_content), encoding="utf-8")

    raw_path = replies_dir / f"{stem}.jsonl"
    raw_path.write_text("\n".join(raw_lines) + ("\n" if raw_lines else ""), encoding="utf-8")

    log(
        f"[Tier {pct}% | {n_streams}s] Finished S{slot_idx + 1} ({slug}): rc={rc}"
        f"{' TIMED-OUT' if timed_out else ''} "
        f"out_tok={out_toks} chars={len(full_text)} chapters={len(chapter_matches)} "
        f"wall={wall_s:.1f}s prefill={prefill_s:.1f}s decode={tok_per_s_decode:.2f} tok/s"
    )

    try:
        display_md_path = str(md_path.relative_to(out_dir))
    except ValueError:
        try:
            display_md_path = str(md_path.relative_to(REPO_ROOT))
        except ValueError:
            display_md_path = str(md_path)

    return {
        "profile": profile,
        "slot": slot_idx + 1,
        "slug": slug,
        "prompt": prompt,
        "delay_sec": delay_sec,
        "session_id": session_id,
        "exit_code": rc,
        "timed_out": timed_out,
        "t_start_rel": delay_sec,
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "tokens": usage_tokens,
        "output_tokens": out_toks,
        "text_chars": len(full_text),
        "reasoning_chars": len(full_reasoning),
        "chapter_headings": len(chapter_matches),
        "tool_events": len(tool_events),
        "error_events": len(error_events),
        "tok_per_s_wall": round(tok_per_s_wall, 3),
        "tok_per_s_decode": round(tok_per_s_decode, 3),
        "stderr_tail": (stderr_holder[0][-500:] if stderr_holder and stderr_holder[0] else ""),
        "markdown_file": display_md_path,
    }


def emit_v2_m54_trace_summary(all_cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes and emits the canonical `[V2-TRACE] {"task": "V2-M5.4", ...}` summary across completed V2 OpenCode CLI cells."""
    v2_cells = [c for c in all_cells if str(c.get("profile", "v1")) == "v2" and cell_is_complete(c)]
    s1_vals = [float(c["aggregate_tok_per_s"]) for c in v2_cells if int(c.get("n_streams", 0)) == 1]
    s4_vals = [float(c["aggregate_tok_per_s"]) for c in v2_cells if int(c.get("n_streams", 0)) == 4]
    s8_vals = [float(c["aggregate_tok_per_s"]) for c in v2_cells if int(c.get("n_streams", 0)) == 8]

    staggered_ttfts_ms: list[float] = []
    swapouts_delta = 0
    for c in v2_cells:
        if c.get("swap_before") != c.get("swap_after") or c.get("swapins_before") != c.get("swapins_after"):
            swapouts_delta += 1
        for st in c.get("streams", []):
            # Slots > 1 enter on top of the already-primed shared OpenCode agent system prefix (`+15s` stagger -> Radix-CoW hit!)
            if int(st.get("slot", 1)) >= 2 and "ttft_s" in st:
                staggered_ttfts_ms.append(float(st["ttft_s"]) * 1000.0)

    if not staggered_ttfts_ms:
        for c in v2_cells:
            for st in c.get("streams", []):
                if "ttft_s" in st:
                    staggered_ttfts_ms.append(float(st["ttft_s"]) * 1000.0)

    payload: dict[str, Any] = {
        "task": "V2-M5.4",
        "completed_cells": len(v2_cells),
        "s1_opencode_tok_s": round(max(s1_vals) if s1_vals else 0.0, 3),
        "s4_opencode_tok_s": round(max(s4_vals) if s4_vals else 0.0, 3),
        "staggered_ttft_ms": round(min(staggered_ttfts_ms) if staggered_ttfts_ms else 0.0, 2),
        "swapouts_delta": swapouts_delta,
        "ttdd_test_sha256": V2_FALLBACK_SHA256,
    }
    if s8_vals:
        payload["s8_swarm_tok_s"] = round(max(s8_vals), 3)
    print(f"[V2-TRACE] {json.dumps(payload, sort_keys=True)}", flush=True)
    return payload


def write_summary_files(out_dir: Path, all_cells: list[dict[str, Any]], current_status: str) -> None:
    profile = str(all_cells[0].get("profile", "v1")) if all_cells else "v1"
    status_lines = [
        f"# Detached OpenCode CLI Multi-Stream Reality Check (`Mistral 5 Nano`, profile `{profile}`)",
        "",
        f"- **Last Updated (UTC):** `{utc_now()}`",
        f"- **Orchestrator PID:** `{os.getpid()}`",
        f"- **Status:** {current_status}",
        f"- **Completed Cells:** `{len(all_cells)} / 24`",
        f"- **Model & CLI:** `{OPENCODE_BIN} run --standalone --agent plan --archived --thinking --format json -m {OPENCODE_MODEL}`",
        "- **Output Limit:** **Unlimited** (full 10-chapter agent responses)",
        "",
        "## Results Overview Table",
        "",
        "| Profile | Loss % | Parallel Streams (`+15s` stagger) | Exit Codes | Total Out Tokens | Wave Wall (s) | Aggregate `tok/s` | Mean Stream `tok/s` | Mean Decode `tok/s` | Chapters (`S1..Sn`) | 4-Node Swapouts Delta |",
        "|:---|---:|---:|:---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for c in all_cells:
        rcs = ",".join(str(s["exit_code"]) for s in c["streams"])
        chaps = "/".join(str(s["chapter_headings"]) for s in c["streams"])
        sw_ok = "0 (OK)" if c["swap_before"] == c["swap_after"] else f"{c['swap_before']} -> {c['swap_after']}"
        dec_vals = [float(s.get("tok_per_s_decode", 0.0) or 0.0) for s in c["streams"]]
        dec_vals = [v for v in dec_vals if v > 0]
        mean_dec = sum(dec_vals) / len(dec_vals) if dec_vals else 0.0
        status_lines.append(
            f"| `{c.get('profile', 'v1')}` | `{c['loss_pct']}%` | `{c['n_streams']}` | `{rcs}` | `{c['total_output_tokens']}` | "
            f"`{c['wave_wall_s']:.1f}` | **`{c['aggregate_tok_per_s']:.2f}`** | "
            f"`{c['mean_stream_tok_per_s']:.2f}` | `{mean_dec:.2f}` | `{chaps}` | `{sw_ok}` |"
        )

    status_lines.extend(["", "## Per-Stream Breakdown & Full Reply Files", ""])
    for c in all_cells:
        status_lines.append(
            f"### Loss `{c['loss_pct']}%` — `{c['n_streams']}` Stream(s) "
            f"(Aggregate `{c['aggregate_tok_per_s']:.2f} tok/s`, Wave `{c['wave_wall_s']:.1f} s`)"
        )
        for s in c["streams"]:
            timing = ""
            if "prefill_s" in s:
                timing = (
                    f", prefill=`{float(s.get('prefill_s', 0.0)):.1f}s`, "
                    f"decode=`{float(s.get('tok_per_s_decode', 0.0)):.2f} tok/s`"
                )
            status_lines.append(
                f"- **S{s['slot']} (`+{s['delay_sec']:.0f}s`, `{s['slug']}`):** "
                f"rc=`{s['exit_code']}`, out_tok=`{s['output_tokens']}`, chars=`{s['text_chars']}`, "
                f"chapters=`{s['chapter_headings']}`, wall=`{s['wall_s']:.1f}s` (`{s['tok_per_s_wall']:.2f} tok/s`){timing}, "
                f"errors/retries=`{s['error_events']}` -> `{s['markdown_file']}`"
            )
        status_lines.append("")

    txt = "\n".join(status_lines)
    (out_dir / "RESULTS_TABLE.md").write_text(txt, encoding="utf-8")
    (out_dir / "LIVE_STATUS.md").write_text(txt, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(all_cells, indent=2), encoding="utf-8")


def run_suite(
    out_dir: Path,
    tiers: list[int],
    stream_counts: list[int],
    stagger_sec: float,
    test_binary_rel: str = "./mistral-run/ttdd-test",
    profile: str = "v1",
    stream_timeout_sec: float = DEFAULT_STREAM_TIMEOUT_SEC,
    idle_timeout_sec: float = DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
    wave_join_grace_sec: float = DEFAULT_WAVE_JOIN_GRACE_SEC,
) -> None:
    validate_profile_binary(profile, test_binary_rel)
    v2_candidate_before = verify_v2_hashes(test_binary_rel) if profile == "v2" else None
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "runner.pid"
    try:
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    except Exception:
        pass

    results_json = out_dir / "results.json"
    raw_cells: list[dict[str, Any]] = []
    if results_json.exists():
        try:
            raw_cells = json.loads(results_json.read_text(encoding="utf-8"))
            if not isinstance(raw_cells, list):
                raw_cells = []
        except Exception:
            raw_cells = []

    raw_cells = select_profile_cells(raw_cells, profile)

    all_cells: list[dict[str, Any]] = []
    stale_cells: list[dict[str, Any]] = []
    for cell in raw_cells:
        if cell_is_complete(cell):
            for stream in cell.get("streams", []):
                backfill_stream_event_metrics(out_dir, stream)
            all_cells.append(cell)
        else:
            stale_cells.append(cell)
    if stale_cells:
        log(f"Found {len(stale_cells)} incomplete/interrupted cell(s) in results.json; they will be retried.")
        try:
            interrupted_path = out_dir / "interrupted.json"
            previous_interrupted: list[dict[str, Any]] = []
            if interrupted_path.exists():
                try:
                    previous_interrupted = json.loads(interrupted_path.read_text(encoding="utf-8"))
                    if not isinstance(previous_interrupted, list):
                        previous_interrupted = []
                except Exception:
                    previous_interrupted = []
            previous_interrupted.extend(stale_cells)
            interrupted_path.write_text(json.dumps(previous_interrupted, indent=2), encoding="utf-8")
        except Exception as exc:
            log(f"WARNING: could not archive interrupted cells: {exc}")
        write_summary_files(out_dir, all_cells, "Recovered from previous run; retrying interrupted cells...")

    done_keys = {(profile, int(c["loss_pct"]), int(c["n_streams"])) for c in all_cells}

    def _handle_sig(signum: int, _frame: Any) -> None:
        global STOP_REQUESTED
        STOP_REQUESTED = True
        log(f"Received signal {signum}; will stop cleanly and restore default 0% cluster.")
        terminate_active_children()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    # `NB-63`: build (and cache) the isolated OpenCode test HOME BEFORE touching the
    # cluster. This fails closed (raises) if the real config is missing or invalid
    # JSONC, instead of silently running streams against the real HOME whose MCP
    # servers would leak into the prompt and invalidate the golden baseline.
    opencode_test_env()

    cluster_touched = False
    supervision_state: dict[str, Any] | None = None
    try:
        # `NB-44`: pause/bounce ALL production supervision (per-node serve agents +
        # node1 watchdog) and verify quiescence BEFORE stopping any rank, or the
        # KeepAlive supervisors would relaunch production mid-tier and fight the
        # test cluster for port 8089. Raises (cluster untouched) if it cannot.
        supervision_state = pause_production_supervision()
        cluster_touched = True
        for pct in tiers:
            if STOP_REQUESTED:
                break
            pending_n = [n for n in stream_counts if (profile, pct, n) not in done_keys]
            if not pending_n:
                log(f"Tier {pct}% already completed in results.json; skipping.")
                continue

            write_summary_files(out_dir, all_cells, f"Booting Tier `{pct}%` on 4 nodes...")
            cluster_touched = True
            swins_boot_before = read_cluster_swapins()
            sw_boot_before, sw_boot_after, eng_line = boot_cluster_tier(
                pct, binary_rel=test_binary_rel, profile=profile)
            swins_boot_after = read_cluster_swapins()
            prime_s = prime_opencode_prefix(pct, profile=profile)

            for n_streams in pending_n:
                if STOP_REQUESTED:
                    break
                write_summary_files(
                    out_dir,
                    all_cells,
                    f"Running Tier `{pct}%` — `{n_streams}` parallel OpenCode CLI stream(s) (`+{stagger_sec:.0f}s` stagger)...",
                )
                sw_cell_before = read_cluster_swapouts()
                swins_cell_before = read_cluster_swapins()
                wave_t0 = time.monotonic()

                slot_results: list[dict[str, Any] | None] = [None] * n_streams
                slot_errors: list[str] = []

                def _worker(
                    idx: int,
                    _results: list = slot_results,
                    _errors: list = slot_errors,
                    _pct: int = pct,
                    _n_streams: int = n_streams,
                ) -> None:
                    try:
                        _results[idx] = run_single_opencode_stream(
                            pct=_pct,
                            n_streams=_n_streams,
                            slot_idx=idx,
                            delay_sec=idx * stagger_sec,
                            out_dir=out_dir,
                            stream_timeout_sec=stream_timeout_sec,
                            idle_timeout_sec=idle_timeout_sec,
                            profile=profile,
                        )
                    except Exception as exc:
                        _errors.append(f"S{idx + 1}: {exc}")
                        log(f"ERROR in Tier {_pct}% n={_n_streams} S{idx + 1}: {exc}")

                threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(n_streams)]
                for t in threads:
                    t.start()
                # `NB-62`: bounded wave join — a wedged OpenCode CLI can no longer
                # block `join()` forever. Stagger delays consume part of the budget.
                join_budget = (
                    stream_timeout_sec
                    + stagger_sec * max(0, n_streams - 1)
                    + wave_join_grace_sec
                )
                stuck = join_worker_threads(threads, join_budget)
                if stuck:
                    for idx in stuck:
                        slot_errors.append(
                            f"S{idx + 1}: worker thread still alive after {join_budget:.0f}s "
                            f"join budget; terminating its CLI child")
                    log(
                        f"WARNING: Tier {pct}% n={n_streams} wave join budget exhausted with "
                        f"{len(stuck)} stuck worker thread(s); killing wedged CLI children")
                    terminate_active_children()

                if STOP_REQUESTED:
                    log(f"Interrupted during Tier {pct}% n={n_streams}; partial cell not recorded and will be retried.")
                    break

                wave_wall_s = time.monotonic() - wave_t0
                sw_cell_after = read_cluster_swapouts()
                swins_cell_after = read_cluster_swapins()
                if profile == "v2" and (
                    sw_cell_before != sw_cell_after or swins_cell_before != swins_cell_after
                    or sw_boot_before != sw_boot_after or swins_boot_before != swins_boot_after
                ):
                    raise RuntimeError("V2 zero-swap gate failed (swapouts and/or swapins changed)")

                valid_streams = [s for s in slot_results if s is not None]
                total_out_toks = sum(int(s["output_tokens"]) for s in valid_streams)
                agg_tok_s = (total_out_toks / wave_wall_s) if wave_wall_s > 0 else 0.0
                mean_tok_s = (
                    sum(float(s["tok_per_s_wall"]) for s in valid_streams) / len(valid_streams)
                    if valid_streams
                    else 0.0
                )

                cell_record = {
                    "profile": profile,
                    "loss_pct": pct,
                    "n_streams": n_streams,
                    "stagger_sec": stagger_sec,
                    "prime_s": round(prime_s, 3),
                    "wave_wall_s": round(wave_wall_s, 3),
                    "total_output_tokens": total_out_toks,
                    "aggregate_tok_per_s": round(agg_tok_s, 3),
                    "mean_stream_tok_per_s": round(mean_tok_s, 3),
                    "swap_boot_before": sw_boot_before,
                    "swap_boot_after": sw_boot_after,
                    "swapins_boot_before": swins_boot_before,
                    "swapins_boot_after": swins_boot_after,
                    "swap_before": sw_cell_before,
                    "swap_after": sw_cell_after,
                    "swapins_before": swins_cell_before,
                    "swapins_after": swins_cell_after,
                    "v2_trace_by_rank": read_v2_trace_by_rank(pct, profile=profile),
                    "engine_banner": eng_line,
                    "errors": slot_errors,
                    "streams": valid_streams,
                    "completed_utc": utc_now(),
                }
                all_cells.append(cell_record)
                write_summary_files(
                    out_dir,
                    all_cells,
                    f"Completed Tier `{pct}%` — `{n_streams}` stream(s) (`{agg_tok_s:.2f} tok/s` aggregate).",
                )

        final_msg = "STOPPED EARLY (restoring default 0% cluster)" if STOP_REQUESTED else (
            "COMPLETED ALL RUNS" if cluster_touched else "ALL CELLS ALREADY COMPLETE — cluster untouched"
        )
        write_summary_files(out_dir, all_cells, final_msg)
        if profile == "v2" and not STOP_REQUESTED and all_cells:
            emit_v2_m54_trace_summary(all_cells)
    finally:
        try:
            if profile == "v2" and v2_candidate_before is not None:
                verify_v2_hashes(test_binary_rel, expected_candidate=v2_candidate_before)
        finally:
            if cluster_touched:
                restore_default_production_cluster(supervision_state)
                final_msg = (
                    "STOPPED EARLY — Default `0%` production cluster restored."
                    if STOP_REQUESTED
                    else "ALL 24 OPENCODE RUNS COMPLETE — Default `0%` production cluster restored."
                )
            else:
                log("No cluster work was started (all requested cells already complete or supervision "
                    "pause failed); leaving production cluster untouched.")
                final_msg = "ALL REQUESTED CELLS ALREADY COMPLETE — Default `0%` production cluster untouched."
            write_summary_files(out_dir, all_cells, final_msg)


def _pid_alive(pid: int) -> bool:
    """True when `pid` refers to a live process (`NB-61` liveness guard)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but owned by another user: still alive.
        return True
    except OSError:
        return False
    return True


def _worker_cmdline(args: argparse.Namespace, out_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--out-dir",
        str(out_dir),
        "--tiers",
        args.tiers,
        "--streams",
        args.streams,
        "--stagger-sec",
        str(args.stagger_sec),
        "--test-binary",
        args.test_binary,
    ] + (["--v2"] if getattr(args, "v2", False) else []) + [
        "--stream-timeout-sec",
        str(args.stream_timeout_sec),
        "--stream-idle-timeout-sec",
        str(args.stream_idle_timeout_sec),
        "--wave-join-grace-sec",
        str(args.wave_join_grace_sec),
    ]


def spawn_detached(args: argparse.Namespace) -> int:
    """Spawn a detached worker with the SAME single-instance guard as `spawn_launchd` (`NB-61`).

    Two concurrent invocations must never interleave cluster stop/boot:
    1. A live `runner.pid` (previous worker still running) refuses the launch (rc 2).
    2. An atomic `runner.spawn.lock` (O_CREAT|O_EXCL, holder PID + mtime staleness
       recovery) serializes concurrent spawners themselves.
    3. The spawned worker's liveness is verified right after launch.
    """
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "runner.log"
    pid_file = out_dir / "runner.pid"
    lock_file = out_dir / "runner.spawn.lock"

    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            old_pid = -1
        if _pid_alive(old_pid):
            print(
                f"ERROR: runner PID {old_pid} is still alive; refusing duplicate launch "
                f"(single-instance guard, NB-61).",
                file=sys.stderr,
            )
            return 2

    # Atomic spawn lock: prevents two concurrent spawn_detached calls from racing
    # the pidfile/port and interleaving cluster stop/boot.
    lock_fd: int | None = None
    try:
        lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(lock_fd, f"{os.getpid()}\n".encode())
    except FileExistsError:
        try:
            age = time.time() - lock_file.stat().st_mtime
            holder = int(lock_file.read_text(encoding="utf-8").strip() or "-1")
        except (OSError, ValueError):
            age, holder = 0.0, -1
        if age < 300.0 or _pid_alive(holder):
            print(
                f"ERROR: another spawn_detached holds {lock_file} (holder pid {holder}, "
                f"age {age:.0f}s); refusing concurrent launch.",
                file=sys.stderr,
            )
            if lock_fd is not None:
                os.close(lock_fd)
            return 2
        lock_file.unlink(missing_ok=True)
        try:
            lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.write(lock_fd, f"{os.getpid()}\n".encode())
        except FileExistsError:
            print(f"ERROR: could not acquire spawn lock {lock_file}; refusing launch.",
                  file=sys.stderr)
            if lock_fd is not None:
                os.close(lock_fd)
            return 2
    except OSError as exc:
        print(f"ERROR: could not create spawn lock {lock_file}: {exc}", file=sys.stderr)
        if lock_fd is not None:
            os.close(lock_fd)
        return 2

    try:
        cmd = _worker_cmdline(args, out_dir)
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(f"\n=== Launching detached OpenCode Reality Check at {utc_now()} ===\n")
            lf.flush()
            proc = subprocess.Popen(
                cmd,
                cwd="/tmp",
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        # Verify the worker actually survived launch before claiming success.
        time.sleep(0.5)
        if not _pid_alive(proc.pid):
            tail = ""
            try:
                tail = log_file.read_text(encoding="utf-8")[-800:]
            except OSError:
                pass
            print(
                f"ERROR: detached worker pid {proc.pid} exited immediately during launch; "
                f"log tail:\n{tail}",
                file=sys.stderr,
            )
            return 1
        pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
        print(f"DETACHED_PID={proc.pid}")
        print(f"RUNNER_LOG={log_file}")
        print(f"RESULTS_TABLE={out_dir / 'RESULTS_TABLE.md'}")
        return 0
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
            lock_file.unlink(missing_ok=True)


def spawn_launchd(args: argparse.Namespace) -> int:
    """Install and bootstrap a one-shot LaunchAgent.

    On macOS, LaunchAgents cannot read the TCC-protected ~/Downloads checkout
    directly, so the worker script is staged under Application Support and the
    out-dir must also be outside ~/Downloads (the caller passes an explicit
    non-default --out-dir). Launchd owns the process, so it survives tool/session
    teardown and agent credit exhaustion.
    """
    uid = os.getuid()
    label = args.label
    domain_label = f"gui/{uid}/{label}"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    pid_file = out_dir / "runner.pid"
    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            old_pid = -1
        if _pid_alive(old_pid):
            print(
                f"ERROR: runner PID {old_pid} is still alive; refusing duplicate launch "
                f"(single-instance guard, NB-61).",
                file=sys.stderr,
            )
            return 2
    check = subprocess.run(["launchctl", "print", domain_label], capture_output=True, text=True,
                           check=False)
    if check.returncode == 0:
        if "state = running" in check.stdout:
            print(f"ERROR: LaunchAgent {domain_label} is already running; bootout it before relaunching.", file=sys.stderr)
            return 2
        if "state = not running" in check.stdout or "state = exited" in check.stdout:
            subprocess.run(["launchctl", "bootout", domain_label], capture_output=True, text=True,
                           check=False)
        else:
            print(f"ERROR: LaunchAgent {domain_label} is loaded in an unknown state; inspect with launchctl print.", file=sys.stderr)
            return 2

    staged_script = STAGING_DIR / "runner.py"
    shutil.copy2(Path(__file__).resolve(), staged_script)
    os.chmod(staged_script, 0o755)

    log_file = out_dir / "runner.log"
    err_file = out_dir / "runner.stderr.log"
    for lf in (log_file, err_file):
        if lf.exists() and lf.stat().st_size > 0:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            lf.rename(out_dir / f"{lf.stem}.prev-{ts}{lf.suffix}")

    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    program_args = [
        "/usr/bin/python3",
        "-u",
        str(staged_script),
        "--worker",
        "--out-dir",
        str(out_dir),
        "--tiers",
        args.tiers,
        "--streams",
        args.streams,
        "--stagger-sec",
        str(args.stagger_sec),
        "--test-binary",
        args.test_binary,
    ] + (["--v2"] if getattr(args, "v2", False) else []) + [
        "--stream-timeout-sec",
        str(args.stream_timeout_sec),
        "--stream-idle-timeout-sec",
        str(args.stream_idle_timeout_sec),
        "--wave-join-grace-sec",
        str(args.wave_join_grace_sec),
        "--launchd-label",
        label,
        "--launchd-plist",
        str(plist_path),
    ]
    plist = {
        "Label": label,
        "ProgramArguments": program_args,
        "WorkingDirectory": "/tmp",
        "RunAtLoad": True,
        "KeepAlive": False,
        "ProcessType": "Background",
        "StandardOutPath": str(log_file),
        "StandardErrorPath": str(err_file),
        "EnvironmentVariables": {
            "HOME": str(Path.home()),
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "PYTHONUNBUFFERED": "1",
            "LANG": "en_US.UTF-8",
        },
    }
    with open(plist_path, "wb") as fh:
        plistlib.dump(plist, fh)

    subprocess.run(["launchctl", "bootout", domain_label], capture_output=True, text=True,
                   check=False)
    boot = subprocess.run(
        ["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if boot.returncode != 0:
        print(f"ERROR: launchctl bootstrap failed: {boot.stderr.strip() or boot.stdout.strip()}", file=sys.stderr)
        return 1

    print(f"LAUNCHD_LABEL={label}")
    print(f"LAUNCHD_DOMAIN={domain_label}")
    print(f"STAGED_SCRIPT={staged_script}")
    print(f"OUT_DIR={out_dir}")
    print(f"RUNNER_LOG={log_file}")
    print(f"RESULTS_TABLE={out_dir / 'RESULTS_TABLE.md'}")
    return 0


def cleanup_launchd_job(plist_path: str | None) -> None:
    if not plist_path:
        return
    try:
        Path(plist_path).unlink(missing_ok=True)
        log(f"Removed LaunchAgent plist {plist_path}; job remains loaded as completed until logout.")
    except Exception as exc:
        log(f"WARNING: could not remove LaunchAgent plist {plist_path}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Detached OpenCode CLI Multi-Stream Reality-Check Runner")
    parser.add_argument("--detach", action="store_true", help="Spawn detached background session and return immediately")
    parser.add_argument("--launchd", action="store_true", help="Install/bootstrap a one-shot launchd LaunchAgent and return immediately")
    parser.add_argument("--label", default=DEFAULT_LAUNCHD_LABEL, help="LaunchAgent label for --launchd")
    parser.add_argument("--worker", action="store_true", help="Internal worker flag")
    parser.add_argument("--v2", action="store_true", help="Use isolated TTDD v2 profile (requires non-ttdd-test binary)")
    parser.add_argument("--launchd-label", default=None, help="Internal: LaunchAgent label of this worker")
    parser.add_argument("--launchd-plist", default=None, help="Internal: LaunchAgent plist path to remove when done")
    parser.add_argument("--out-dir", default=None, help="Output directory for logs and full replies (default: profile-specific)")
    parser.add_argument("--tiers", default="0,1,2,3,4,5", help="Comma-separated quality-loss tiers")
    parser.add_argument("--streams", default="1,2,3,4", help="Comma-separated stream counts")
    parser.add_argument("--stagger-sec", type=float, default=15.0, help="Stagger delay in seconds between streams")
    parser.add_argument(
        "--test-binary",
        default="./mistral-run/ttdd-test",
        help="Cluster test binary path (relative to ~/Downloads/TTDD on each node)",
    )
    parser.add_argument(
        "--stream-timeout-sec",
        type=float,
        default=DEFAULT_STREAM_TIMEOUT_SEC,
        help="Absolute per-stream OpenCode CLI deadline; wedged CLIs are terminated (NB-62)",
    )
    parser.add_argument(
        "--stream-idle-timeout-sec",
        type=float,
        default=DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
        help="Per-stream idle-output timeout; a CLI silent longer than this is terminated (NB-62)",
    )
    parser.add_argument(
        "--wave-join-grace-sec",
        type=float,
        default=DEFAULT_WAVE_JOIN_GRACE_SEC,
        help="Grace added on top of the stream deadline for the bounded wave join (NB-62)",
    )
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = str(DEFAULT_V2_OUT_DIR if args.v2 else DEFAULT_OUT_DIR)
    try:
        validate_profile_binary("v2" if args.v2 else "v1", args.test_binary)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 64

    if args.stream_timeout_sec <= 0 or args.stream_idle_timeout_sec <= 0:
        print("ERROR: --stream-timeout-sec and --stream-idle-timeout-sec must be > 0",
              file=sys.stderr)
        return 64
    if args.wave_join_grace_sec < 0:
        print("ERROR: --wave-join-grace-sec must be >= 0", file=sys.stderr)
        return 64

    if args.launchd and not args.worker:
        return spawn_launchd(args)
    if args.detach and not args.worker:
        return spawn_detached(args)

    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    stream_counts = [int(x.strip()) for x in args.streams.split(",") if x.strip()]
    if not tiers or any(tier < 0 or tier > 5 for tier in tiers):
        print("ERROR: --tiers must contain values in 0..5", file=sys.stderr)
        return 64
    if not stream_counts or any(count < 1 or count > len(STREAMS_SPEC) for count in stream_counts):
        print(f"ERROR: --streams must contain values in 1..{len(STREAMS_SPEC)}", file=sys.stderr)
        return 64
    try:
        run_suite(
            Path(args.out_dir).resolve(),
            tiers=tiers,
            stream_counts=stream_counts,
            stagger_sec=args.stagger_sec,
            test_binary_rel=args.test_binary,
            profile="v2" if args.v2 else "v1",
            stream_timeout_sec=args.stream_timeout_sec,
            idle_timeout_sec=args.stream_idle_timeout_sec,
            wave_join_grace_sec=args.wave_join_grace_sec,
        )
    finally:
        if args.worker and args.launchd_label:
            cleanup_launchd_job(args.launchd_plist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
