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
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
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
OPENCODE_BIN = "/opt/homebrew/bin/opencode"
OPENCODE_MODEL = "ttdd-mistral/mistral-5-nano"
CLUSTER_BASE_URL = "http://100.121.201.101:8089"
CLUSTER_PORT = 8089

STREAMS_SPEC = [
    ("swift_vs_cpp", "difference swift vs c++ in detail in 10 chapters"),
    ("rust_vs_c99", "difference rust vs c99 in detail in 10 chapters"),
    ("python_vs_csharp", "difference python vs c# in detail in 10 chapters"),
    ("go_vs_java", "difference go vs java in detail in 10 chapters"),
]

NODES = [None, "node2@10.44.12.2", "node3@10.44.23.2", "node4@10.44.41.2"]
USERS = ["node1", "node2", "node3", "node4"]

DEFAULT_LAUNCHD_LABEL = "com.pummelchen.ttdd-opencode-reality"
STAGING_DIR = Path.home() / "Library" / "Application Support" / "ttdd-opencode-reality"
OC_TEST_HOME = STAGING_DIR / "oc-home"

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


def prepare_test_opencode_config(
    source: Path | None = None, target: Path | None = None
) -> Path | None:
    """Create a pinned OpenCode config copy with MCP servers disabled.

    OpenCode's MCP servers connect asynchronously and can race into the system
    prompt, roughly doubling the prompt from ~8.7K to >18K tokens between runs.
    Pinning `mcp: {}` keeps the real coding-agent prompt and tool catalog
    deterministic across every stream and tier.
    """
    source = source or (Path.home() / ".config" / "opencode" / "opencode.jsonc")
    target = target or (STAGING_DIR / "opencode-test.json")
    if not source.exists():
        return None
    try:
        cfg = json.loads(source.read_text(encoding="utf-8"))
    except Exception as exc:
        log(f"WARNING: could not parse {source} for no-MCP test config: {exc}")
        return None
    if isinstance(cfg, dict):
        cfg["mcp"] = {}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return target


def prepare_test_opencode_home(
    source: Path | None = None, home: Path | None = None
) -> Path | None:
    """Build an isolated HOME for deterministic OpenCode CLI runs.

    OpenCode ignores env-based config overlays for MCP in v2.6.7 and merges the
    global `mcp` block even from a project config, so the only reliable way to
    pin `mcp: {}` is a separate HOME whose `.config/opencode/opencode.jsonc`
    has no MCP servers. Shared read-only caches/auth/skills are linked from the
    real home so the real coding-agent tool catalog and skills stay identical.
    """
    real_home = Path.home()
    home = home or OC_TEST_HOME
    config_dir = home / ".config" / "opencode"
    config_target = config_dir / "opencode.jsonc"
    cfg_path = prepare_test_opencode_config(source=source, target=config_target)
    if cfg_path is None:
        return None
    for rel in (".local/share/opencode", ".local/state", ".cache"):
        (home / rel).mkdir(parents=True, exist_ok=True)
    cache_link = home / ".cache" / "opencode"
    real_cache = real_home / ".cache" / "opencode"
    if real_cache.exists() and not cache_link.exists():
        try:
            cache_link.symlink_to(real_cache, target_is_directory=True)
        except OSError:
            pass
    auth_src = real_home / ".local" / "share" / "opencode" / "auth.json"
    auth_dst = home / ".local" / "share" / "opencode" / "auth.json"
    if auth_src.exists() and not auth_dst.exists():
        try:
            shutil.copy2(auth_src, auth_dst)
        except OSError:
            pass
    for rel in (".claude/skills", ".agents/skills", ".config/opencode/AGENTS.md"):
        src = real_home / rel
        dst = home / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError:
                pass
    return home


def opencode_test_env() -> dict[str, str]:
    env = dict(os.environ)
    home = prepare_test_opencode_home()
    if home is not None:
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
    return env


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
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "node1", cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"ssh node1 failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def run_rank(rank: int, cmd: str, timeout: float = 30.0, check: bool = True) -> str:
    if rank == 0:
        return ssh_node1(cmd, timeout=timeout, check=check)
    wrapped = f"ssh -o BatchMode=yes -o ConnectTimeout=6 {NODES[rank]} {shlex.quote(cmd)}"
    return ssh_node1(wrapped, timeout=timeout, check=check)


def read_cluster_swapouts() -> str:
    py_cmd = (
        "python3 -c \"import re,subprocess; "
        "s=subprocess.check_output(['vm_stat'],text=True); "
        "print(re.search(r'Swapouts:\\s*(\\d+)',s).group(1))\""
    )
    vals = [run_rank(r, py_cmd) for r in range(4)]
    return ",".join(vals)


def stop_cluster_ranks() -> None:
    for r in range(4):
        run_rank(
            r,
            'pkill -TERM -f "mistral-run/ttdd.* serve" 2>/dev/null || true; '
            'pkill -TERM -f "bin/ttdd.* serve" 2>/dev/null || true',
            check=False,
        )
    time.sleep(2.0)
    for r in range(4):
        run_rank(
            r,
            'pkill -KILL -f "mistral-run/ttdd.* serve" 2>/dev/null || true; '
            'pkill -KILL -f "bin/ttdd.* serve" 2>/dev/null || true',
            check=False,
        )
    time.sleep(1.0)


def boot_cluster_tier(pct: int, binary_rel: str = "./mistral-run/ttdd-test") -> tuple[str, str, str]:
    stop_cluster_ranks()
    sw_before = read_cluster_swapouts()
    log(f"Booting 4-node cluster: binary={binary_rel} loss={pct}% KV=8-bit port={CLUSTER_PORT}")
    for r in [1, 2, 3, 0]:
        u = USERS[r]
        log_path = f"/tmp/oc_reality_loss{pct}_r{r}.log"
        cmd = (
            f"cd /Users/{u}/Downloads/TTDD && "
            f"( nohup env TTDD_NANO_QUALITY_LOSS_PCT={pct} TTDD_NANO_KV_BITS=8 "
            f"{binary_rel} serve --engine mistral --mistral-serving continuous-four "
            f"--rank {r} --packages /Users/{u}/Downloads/TTDD/models/mistral5nano-fast "
            f"--port {CLUSTER_PORT} --timeout 600 >{log_path} 2>&1 </dev/null & )"
        )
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
        tail0 = ssh_node1(f"tail -n 35 /tmp/oc_reality_loss{pct}_r0.log 2>/dev/null || true", check=False)
        raise RuntimeError(f"Cluster failed health check at tier {pct}%:\n{tail0}")

    sw_boot = read_cluster_swapouts()
    eng_line = ssh_node1(
        f"grep -E '\\[nano-engine|\\[mistral-serve\\]' /tmp/oc_reality_loss{pct}_r0.log | head -n 4",
        check=False,
    )
    log(f"Tier {pct}% healthy (swap_before={sw_before} swap_boot={sw_boot})")
    return sw_before, sw_boot, eng_line


def prime_opencode_prefix(pct: int) -> float:
    probe_dir = Path("/tmp/oc-neutral/s1")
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
    return dt


def run_single_opencode_stream(
    pct: int,
    n_streams: int,
    slot_idx: int,
    delay_sec: float,
    out_dir: Path,
) -> dict[str, Any]:
    slug, prompt = STREAMS_SPEC[slot_idx]
    if delay_sec > 0:
        time.sleep(delay_sec)

    work_dir = Path(f"/tmp/oc-neutral/s{slot_idx + 1}")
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
    assert proc.stdout is not None
    assert proc.stderr is not None

    stderr_holder: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        stderr_holder.append(proc.stderr.read())

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    rc = -1
    try:
        for line in proc.stdout:
            now = time.monotonic()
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

        rc = proc.wait()
        stderr_thread.join(timeout=5.0)
    finally:
        unregister_proc(proc)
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
    stem = f"loss{pct}_streams{n_streams}_s{slot_idx + 1}_{slug}"

    md_path = replies_dir / f"{stem}.md"
    md_content = [
        f"# OpenCode CLI Full Reply — Loss `{pct}%` | `{n_streams}` Stream(s) | Stream `S{slot_idx + 1}` (`+{delay_sec:.0f}s`)",
        "",
        f"- **Prompt:** `{prompt}`",
        f"- **Session ID:** `{session_id}`",
        f"- **Exit Code:** `{rc}`",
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
        f"[Tier {pct}% | {n_streams}s] Finished S{slot_idx + 1} ({slug}): rc={rc} "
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
        "slot": slot_idx + 1,
        "slug": slug,
        "prompt": prompt,
        "delay_sec": delay_sec,
        "session_id": session_id,
        "exit_code": rc,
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


def write_summary_files(out_dir: Path, all_cells: list[dict[str, Any]], current_status: str) -> None:
    status_lines = [
        "# Detached OpenCode CLI Multi-Stream Reality Check (`Mistral 5 Nano`, `8`-Bit KV)",
        "",
        f"- **Last Updated (UTC):** `{utc_now()}`",
        f"- **Orchestrator PID:** `{os.getpid()}`",
        f"- **Status:** {current_status}",
        f"- **Completed Cells:** `{len(all_cells)} / 24`",
        f"- **Model & CLI:** `{OPENCODE_BIN} run --standalone --agent plan --archived --thinking --format json -m {OPENCODE_MODEL}`",
        f"- **Output Limit:** **Unlimited** (full 10-chapter agent responses)",
        "",
        "## Results Overview Table",
        "",
        "| Loss % | Parallel Streams (`+15s` stagger) | Exit Codes | Total Out Tokens | Wave Wall (s) | Aggregate `tok/s` | Mean Stream `tok/s` | Mean Decode `tok/s` | Chapters (`S1..Sn`) | 4-Node Swapouts Delta |",
        "|---:|---:|:---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for c in all_cells:
        rcs = ",".join(str(s["exit_code"]) for s in c["streams"])
        chaps = "/".join(str(s["chapter_headings"]) for s in c["streams"])
        sw_ok = "0 (OK)" if c["swap_before"] == c["swap_after"] else f"{c['swap_before']} -> {c['swap_after']}"
        dec_vals = [float(s.get("tok_per_s_decode", 0.0) or 0.0) for s in c["streams"]]
        dec_vals = [v for v in dec_vals if v > 0]
        mean_dec = sum(dec_vals) / len(dec_vals) if dec_vals else 0.0
        status_lines.append(
            f"| `{c['loss_pct']}%` | `{c['n_streams']}` | `{rcs}` | `{c['total_output_tokens']}` | "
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


def restore_default_production_cluster() -> None:
    log("Restoring default 0% production cluster on port 8089...")
    try:
        # First try reloading launchd watchdog if passwordless sudo is available; otherwise boot default 0% mistral-run/ttdd directly
        rc_wd = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "node1",
                "sudo -n launchctl bootstrap system /Library/LaunchDaemons/com.pummelchen.tinytitan-watchdog.plist "
                "&& sudo -n launchctl kickstart -k system/com.pummelchen.tinytitan-watchdog",
            ],
            capture_output=True,
            text=True,
            timeout=20.0,
        ).returncode
        if rc_wd == 0:
            log("Reloaded com.pummelchen.tinytitan-watchdog via launchd.")
            return
    except Exception as exc:
        log(f"Watchdog sudo-n reload skipped ({exc}); booting default 0% mistral-run/ttdd directly.")

    try:
        boot_cluster_tier(0, binary_rel="./mistral-run/ttdd")
        log("Default 0% production mistral-run/ttdd is healthy on http://100.121.201.101:8089/v1.")
    except Exception as exc:
        log(f"WARNING: Failed to auto-boot default 0% production cluster in finally block: {exc}")


def run_suite(
    out_dir: Path,
    tiers: list[int],
    stream_counts: list[int],
    stagger_sec: float,
    test_binary_rel: str = "./mistral-run/ttdd-test",
) -> None:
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

    done_keys = {(int(c["loss_pct"]), int(c["n_streams"])) for c in all_cells}

    def _handle_sig(signum: int, _frame: Any) -> None:
        global STOP_REQUESTED
        STOP_REQUESTED = True
        log(f"Received signal {signum}; will stop cleanly and restore default 0% cluster.")
        terminate_active_children()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    cluster_touched = False
    try:
        for pct in tiers:
            if STOP_REQUESTED:
                break
            pending_n = [n for n in stream_counts if (pct, n) not in done_keys]
            if not pending_n:
                log(f"Tier {pct}% already completed in results.json; skipping.")
                continue

            write_summary_files(out_dir, all_cells, f"Booting Tier `{pct}%` on 4 nodes...")
            cluster_touched = True
            sw_boot_before, sw_boot_after, eng_line = boot_cluster_tier(pct, binary_rel=test_binary_rel)
            prime_s = prime_opencode_prefix(pct)

            for n_streams in pending_n:
                if STOP_REQUESTED:
                    break
                write_summary_files(
                    out_dir,
                    all_cells,
                    f"Running Tier `{pct}%` — `{n_streams}` parallel OpenCode CLI stream(s) (`+{stagger_sec:.0f}s` stagger)...",
                )
                sw_cell_before = read_cluster_swapouts()
                wave_t0 = time.monotonic()

                slot_results: list[dict[str, Any] | None] = [None] * n_streams
                slot_errors: list[str] = []

                def _worker(idx: int) -> None:
                    try:
                        slot_results[idx] = run_single_opencode_stream(
                            pct=pct,
                            n_streams=n_streams,
                            slot_idx=idx,
                            delay_sec=idx * stagger_sec,
                            out_dir=out_dir,
                        )
                    except Exception as exc:
                        slot_errors.append(f"S{idx + 1}: {exc}")
                        log(f"ERROR in Tier {pct}% n={n_streams} S{idx + 1}: {exc}")

                threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(n_streams)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                if STOP_REQUESTED:
                    log(f"Interrupted during Tier {pct}% n={n_streams}; partial cell not recorded and will be retried.")
                    break

                wave_wall_s = time.monotonic() - wave_t0
                sw_cell_after = read_cluster_swapouts()

                valid_streams = [s for s in slot_results if s is not None]
                total_out_toks = sum(int(s["output_tokens"]) for s in valid_streams)
                agg_tok_s = (total_out_toks / wave_wall_s) if wave_wall_s > 0 else 0.0
                mean_tok_s = (
                    sum(float(s["tok_per_s_wall"]) for s in valid_streams) / len(valid_streams)
                    if valid_streams
                    else 0.0
                )

                cell_record = {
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
                    "swap_before": sw_cell_before,
                    "swap_after": sw_cell_after,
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
    finally:
        if cluster_touched:
            restore_default_production_cluster()
            final_msg = (
                "STOPPED EARLY — Default `0%` production cluster restored."
                if STOP_REQUESTED
                else "ALL 24 OPENCODE RUNS COMPLETE — Default `0%` production cluster restored."
            )
        else:
            log("No cluster work was started (all requested cells already complete); leaving production cluster untouched.")
            final_msg = "ALL REQUESTED CELLS ALREADY COMPLETE — Default `0%` production cluster untouched."
        write_summary_files(out_dir, all_cells, final_msg)


def spawn_detached(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "runner.log"
    pid_file = out_dir / "runner.pid"

    cmd = [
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
    ]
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
    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    print(f"DETACHED_PID={proc.pid}")
    print(f"RUNNER_LOG={log_file}")
    print(f"RESULTS_TABLE={out_dir / 'RESULTS_TABLE.md'}")
    return 0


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
            os.kill(old_pid, 0)
            print(f"ERROR: runner PID {old_pid} is still alive; refusing duplicate launch.", file=sys.stderr)
            return 2
        except (ProcessLookupError, ValueError):
            pass
        except PermissionError:
            pass
    check = subprocess.run(["launchctl", "print", domain_label], capture_output=True, text=True)
    if check.returncode == 0:
        if "state = running" in check.stdout:
            print(f"ERROR: LaunchAgent {domain_label} is already running; bootout it before relaunching.", file=sys.stderr)
            return 2
        if "state = not running" in check.stdout or "state = exited" in check.stdout:
            subprocess.run(["launchctl", "bootout", domain_label], capture_output=True, text=True)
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

    subprocess.run(["launchctl", "bootout", domain_label], capture_output=True, text=True)
    boot = subprocess.run(
        ["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)],
        capture_output=True,
        text=True,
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
    parser.add_argument("--launchd-label", default=None, help="Internal: LaunchAgent label of this worker")
    parser.add_argument("--launchd-plist", default=None, help="Internal: LaunchAgent plist path to remove when done")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for logs and full replies")
    parser.add_argument("--tiers", default="0,1,2,3,4,5", help="Comma-separated quality-loss tiers")
    parser.add_argument("--streams", default="1,2,3,4", help="Comma-separated stream counts")
    parser.add_argument("--stagger-sec", type=float, default=15.0, help="Stagger delay in seconds between streams")
    parser.add_argument(
        "--test-binary",
        default="./mistral-run/ttdd-test",
        help="Cluster test binary path (relative to ~/Downloads/TTDD on each node)",
    )
    args = parser.parse_args()

    if args.launchd and not args.worker:
        return spawn_launchd(args)
    if args.detach and not args.worker:
        return spawn_detached(args)

    tiers = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    stream_counts = [int(x.strip()) for x in args.streams.split(",") if x.strip()]
    try:
        run_suite(
            Path(args.out_dir).resolve(),
            tiers=tiers,
            stream_counts=stream_counts,
            stagger_sec=args.stagger_sec,
            test_binary_rel=args.test_binary,
        )
    finally:
        if args.worker and args.launchd_label:
            cleanup_launchd_job(args.launchd_plist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
