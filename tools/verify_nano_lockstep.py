#!/usr/bin/env python3
"""Node-only verification for Nano LLM cache/KV/lockstep changes.

Modes:
  fault-injection  asymmetric node-local SQLite `blobs/` AND `nano-kv-rank*` (`nano-kv-*.bin`)
                   missing/corrupt/truncated disk-KV + quota divergence in continuous-four and
                   single-stream; exact greedy replay + full restore-tuple & baseline prefill-chunk
                   agreement across all four ranks (`NB-07`, `NB-08`, `NB-25`).
  image-lockstep   isolated-cache image prompt on slot 0 with MTP enabled (continuous-four),
                   lockstep prefill sequences on all four ranks, 4-rank zero-swap validation, and
                   parity with single-stream (`NB-25`).
  mtp-continuity   solo slot-0 MTP -> concurrent D>=2 batch -> solo resumed; asserts
                   mtpVerifySteps keeps advancing, 4-rank zero-swap, and desync counter is zero.
  all              run all three suites.

The tool only launches the candidate `mistral-run/ttdd-opt` on port 8090, never touches
`mistral-run/ttdd` or `ttdd-test`, and stops the candidate cluster on exit.
Run from the MacBook; commands execute over SSH on the four nodes only.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_optional_cluster_env() -> dict[str, str]:
    """Load optional gitignored cluster.env key=value overrides (`NB-86`)."""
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

PRIMARY_SSH_HOST = _CFG.get("TTDD_NODE1_SSH", "node1")
HEALTH_HOST = _CFG.get("TTDD_VERIFY_HOST", _CFG.get("TTDD_WATCHDOG_HOST", "100.121.201.101"))
USERS = [
    _CFG.get("TTDD_NODE1_USER", "node1"),
    _CFG.get("TTDD_NODE2_USER", "node2"),
    _CFG.get("TTDD_NODE3_USER", "node3"),
    _CFG.get("TTDD_NODE4_USER", "node4"),
]
NODES: list[str | None] = [
    None,
    _CFG.get("TTDD_NODE2_SSH", "node2@10.44.12.2"),
    _CFG.get("TTDD_NODE3_SSH", "node3@10.44.23.2"),
    _CFG.get("TTDD_NODE4_SSH", "node4@10.44.41.2"),
]
CANDIDATE_BIN = _CFG.get("TTDD_VERIFY_CANDIDATE_BIN", "./mistral-run/ttdd-opt")
DEFAULT_PORT = int(_CFG.get("TTDD_VERIFY_PORT", "8090"))
DEFAULT_CACHE_DIR_NAME = "ttdd-cache-verify"
# `NanoDistributedBackend` always resolves the disk-KV directory to
# `~/Downloads/TTDD/run/nano-kv-rank<rank>` (the `serve` path passes no `kvDirectory`
# override and `NanoSparseKVStore` names files `nano-kv-r<N>-b<B>.bin`,
# `nano-kv-s<S>-r<N>-b<B>.bin`, `nano-kv-mtp-r<N>-b<B>.bin` there), so fault
# injection, inspection, and inter-run cache cleaning MUST target exactly that
# directory name (`NB-07`, `NB-25`).
DEFAULT_KV_DIR_PREFIX = "nano-kv-rank"


def run_rank(rank: int, cmd: str, timeout: float = 60.0, check: bool = True,
             input_text: str | None = None) -> str:
    if rank == 0:
        shell_cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", PRIMARY_SSH_HOST, cmd]
    else:
        wrapped = f"ssh -T -o BatchMode=yes -o ConnectTimeout=6 {NODES[rank]} {shlex.quote(cmd)}"
        shell_cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", PRIMARY_SSH_HOST, wrapped]
    proc = subprocess.run(
        shell_cmd, capture_output=True, text=True, timeout=timeout, input=input_text,
        check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"rank {rank} command failed ({proc.returncode}): {cmd}\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def user_home(rank: int) -> str:
    return f"/Users/{USERS[rank]}/Downloads/TTDD"


def count_matching_processes_strict(rank: int, anchored_pattern: str) -> int:
    """Fail-closed remote process count (`NB-25`, `NB-64`):
    - Distinguishes SSH transport failure (exit 255 -> raises RuntimeError!) from pgrep exit 1 (0 matches).
    - Uses anchored `^[.]` / `^/` character-class patterns so the remote shell's own `bash -c` never self-matches!
    """
    py = (
        "import subprocess,sys\n"
        f"pat={anchored_pattern!r}\n"
        "p=subprocess.run(['pgrep','-f',pat],capture_output=True,text=True)\n"
        "if p.returncode not in (0,1):\n"
        "    sys.exit(2)\n"
        "pids=[x for x in p.stdout.splitlines() if x.strip()]\n"
        "print(len(pids))\n"
    )
    out = run_rank(rank, f"python3 -c {shlex.quote(py)}", check=True)
    try:
        val = int(out.strip())
    except ValueError as exc:
        raise RuntimeError(f"rank {rank} invalid process-count output {out!r}") from exc
    if val < 0:
        raise RuntimeError(f"rank {rank} negative process count {val}")
    return val


def preflight() -> None:
    print("== preflight ==", flush=True)
    prod_pattern = r"^(/Users/[^/]+/Downloads/TTDD/|[.]/)(bin|mistral-run)/ttdd(-test)? serve"
    cand_pattern = r"^([.]/|/Users/[^/]+/Downloads/TTDD/)mistral-run/ttdd-opt serve"
    for rank in range(4):
        user = USERS[rank]
        host = run_rank(rank, "hostname")
        route = run_rank(rank, "route -n get default | awk '/interface:/{print $2}'")
        console = run_rank(rank, "stat -f %Su /dev/console")
        bpf = run_rank(rank, "[ -r /dev/bpf0 ] && [ -w /dev/bpf0 ] && echo ok || echo deny")
        prod = count_matching_processes_strict(rank, prod_pattern)
        candidate = count_matching_processes_strict(rank, cand_pattern)
        print(
            f"   rank{rank} {user}@{host} console={console} route={route} "
            f"bpf={bpf} prod_serve={prod} candidate={candidate}",
            flush=True)
        if route != "en1":
            raise RuntimeError(f"rank {rank} default route is not en1 (got {route!r})")
        if bpf != "ok":
            raise RuntimeError(f"rank {rank} lacks BPF access")
        if prod != 0:
            raise RuntimeError(
                f"rank {rank} has {prod} existing production serve process(es); refusing to interfere")
        if candidate != 0:
            run_rank(rank, "pkill -TERM -f '^[.]/mistral-run/ttdd-opt serve' || true", check=True)
    time.sleep(1.0)


def stop_candidate_cluster() -> None:
    for rank in range(4):
        run_rank(
            rank,
            "pkill -TERM -f '^([.]/|/Users/[^/]+/Downloads/TTDD/)mistral-run/ttdd-opt serve' 2>/dev/null || true",
            check=False)
    time.sleep(2.0)
    for rank in range(4):
        run_rank(
            rank,
            "pkill -KILL -f '^([.]/|/Users/[^/]+/Downloads/TTDD/)mistral-run/ttdd-opt serve' 2>/dev/null || true",
            check=False)
    time.sleep(1.0)


def swapouts(rank: int) -> int:
    """Fail-closed `vm_stat` `Swapouts` reader (`NB-25`).

    NEVER returns a `-1` sentinel that could compare equal across two broken snapshots
    (`-1 == -1`)! Raises `RuntimeError` immediately if SSH or `vm_stat` parsing fails.
    """
    out = run_rank(
        rank,
        "python3 -c \"import re,subprocess; s=subprocess.check_output(['vm_stat'],text=True); "
        "m=re.search(r'Swapouts:\\s*(\\d+)',s); assert m is not None, 'missing Swapouts'; print(m.group(1))\"",
        check=True)
    try:
        value = int(out.strip())
    except ValueError as exc:
        raise RuntimeError(f"rank {rank}: unparseable vm_stat Swapouts {out!r}") from exc
    if value < 0:
        raise RuntimeError(f"rank {rank}: invalid negative Swapouts {value}")
    return value


def assert_zero_swap_delta(before: list[int], after: list[int], label: str) -> None:
    """Fail-closed 4-rank zero-swap assertion (`NB-25`)."""
    if len(before) != 4 or len(after) != 4:
        raise AssertionError(f"{label}: expected 4-rank swap arrays, got {before} -> {after}")
    for rank in range(4):
        if before[rank] < 0 or after[rank] < 0:
            raise AssertionError(f"{label}: invalid negative swap reading on rank {rank}: {before} -> {after}")
        if after[rank] != before[rank]:
            raise AssertionError(
                f"{label}: non-zero swapout delta on rank {rank}: {before[rank]} -> {after[rank]} "
                f"(all ranks: {before} -> {after})")


def assert_logs_zero_swapout(logs: dict[int, str], label: str) -> dict[int, int]:
    """Scans ALL FOUR RANKS' logs for `swapOut=` lines and fails if any rank logged non-zero swap (`NB-25`)."""
    max_per_rank: dict[int, int] = {}
    for rank in range(4):
        text = logs.get(rank, "")
        if "vmStatsUnavailable" in text or "MachVMStats unavailable" in text:
            raise AssertionError(f"{label}: rank {rank} reported unavailable VM telemetry")
        swap_values = [int(x) for x in re.findall(r"swapOut=(\d+)", text)]
        if any(v != 0 for v in swap_values):
            raise AssertionError(f"{label}: non-zero swapOut in rank {rank} log: {swap_values}")
        max_per_rank[rank] = max(swap_values) if swap_values else 0
    return max_per_rank


def cache_dir(rank: int, cache_name: str = DEFAULT_CACHE_DIR_NAME) -> str:
    return f"{user_home(rank)}/run/{cache_name}"


def kv_dir(rank: int, custom_prefix: str | None = None) -> str:
    """Returns the rank's `NanoSparseKVStore` directory (`nano-kv-rank<N>` in production)."""
    prefix = custom_prefix if custom_prefix is not None else "nano-kv-rank"
    return f"{user_home(rank)}/run/{prefix}{rank}"


def clean_cache(clean_kv: bool = True) -> None:
    for rank in range(4):
        d = cache_dir(rank, DEFAULT_CACHE_DIR_NAME)
        cmds = [f"rm -rf {shlex.quote(d)} && mkdir -p {shlex.quote(d)}"]
        if clean_kv:
            kd = kv_dir(rank)
            cmds.append(f"rm -rf {shlex.quote(kd)} && mkdir -p {shlex.quote(kd)}")
        run_rank(rank, " && ".join(cmds), check=True)


def inspect_rank_kv_files(rank: int, directory: str | None = None,
                          full_hash_max_bytes: int = 0) -> list[dict]:
    """Independently inspects `nano-kv-*.bin` backing files on `rank` (`NB-07`, `NB-09`).

    Every file reports `name`, `bytes`, and a head+tail `edge_sha256`. When
    `full_hash_max_bytes > 0`, files at or below that size additionally carry a
    `full_sha256` complete-file SHA-256 as an independent content proof (`NB-09`);
    larger files keep edge hashing only to bound SSH/IO cost.
    """
    target_dir = directory or kv_dir(rank)
    cap = int(full_hash_max_bytes)
    py = (
        "import hashlib,json,pathlib\n"
        f"root=pathlib.Path({target_dir!r})\n"
        f"full_cap={cap}\n"
        "items=[]\n"
        "if root.is_dir():\n"
        "    for p in sorted(root.glob('nano-kv-*.bin')):\n"
        "        st=p.stat()\n"
        "        h=hashlib.sha256()\n"
        "        full=None\n"
        "        if st.st_size>0:\n"
        "            with p.open('rb') as f:\n"
        "                h.update(f.read(min(st.st_size, 65536)))\n"
        "                if st.st_size>65536:\n"
        "                    f.seek(max(0, st.st_size-65536))\n"
        "                    h.update(f.read(65536))\n"
        "            if full_cap>0 and st.st_size<=full_cap:\n"
        "                full=hashlib.sha256()\n"
        "                with p.open('rb') as f:\n"
        "                    while True:\n"
        "                        blk=f.read(1048576)\n"
        "                        if not blk:\n"
        "                            break\n"
        "                        full.update(blk)\n"
        "        item={'name':p.name,'bytes':st.st_size,'edge_sha256':h.hexdigest()}\n"
        "        if full is not None:\n"
        "            item['full_sha256']=full.hexdigest()\n"
        "        items.append(item)\n"
        "print(json.dumps(items))\n"
    )
    raw = run_rank(rank, f"python3 -c {shlex.quote(py)}", check=True)
    parsed = json.loads(raw) if raw else []
    return parsed if isinstance(parsed, list) else []


def inject_live_kv_row_faults(hot_rows: int = 512, row_bytes: int = 544) -> dict[int, dict]:
    """Injects real disk-KV faults directly into live `nano-kv-*.bin` files while the cluster is running (`NB-07`)!

    - Rank 1: unlinks (`missing`) spilled `nano-kv-*` files on disk
    - Rank 2: flips bytes (`corrupt`) across spilled cold rows `[0 ..< 16]`
    - Rank 3: truncates (`truncated`) `nano-kv-*` files to `17` bytes (partial/short row read)
    """
    report: dict[int, dict] = {}
    py_unlink = (
        "import json,pathlib\n"
        f"root=pathlib.Path({kv_dir(1)!r})\n"
        "touched=[]\n"
        "for p in sorted(root.glob('nano-kv-*.bin')):\n"
        "    if p.stat().st_size>0:\n"
        "        touched.append({'name':p.name,'bytes_before':p.stat().st_size})\n"
        "        p.unlink()\n"
        "print(json.dumps({'fault':'unlink_missing','files':touched}))\n"
    )
    report[1] = json.loads(run_rank(1, f"python3 -c {shlex.quote(py_unlink)}", check=True))

    py_corrupt = (
        "import json,pathlib\n"
        f"root=pathlib.Path({kv_dir(2)!r})\n"
        f"row_bytes={int(row_bytes)}\n"
        "touched=[]\n"
        "for p in sorted(root.glob('nano-kv-*.bin')):\n"
        "    sz=p.stat().st_size\n"
        "    if sz>=row_bytes:\n"
        "        with p.open('r+b') as f:\n"
        "            buf=bytearray(f.read(min(sz, row_bytes*4)))\n"
        "            for i in range(len(buf)):\n"
        "                buf[i]^=0xA5\n"
        "            f.seek(0)\n"
        "            f.write(buf)\n"
        "            f.flush()\n"
        "        touched.append({'name':p.name,'bytes':sz,'corrupted_prefix':len(buf)})\n"
        "print(json.dumps({'fault':'corrupt_cold_rows','files':touched}))\n"
    )
    report[2] = json.loads(run_rank(2, f"python3 -c {shlex.quote(py_corrupt)}", check=True))

    py_truncate = (
        "import json,os,pathlib\n"
        f"root=pathlib.Path({kv_dir(3)!r})\n"
        "touched=[]\n"
        "for p in sorted(root.glob('nano-kv-*.bin')):\n"
        "    sz=p.stat().st_size\n"
        "    if sz>17:\n"
        "        os.truncate(p, 17)\n"
        "        touched.append({'name':p.name,'bytes_before':sz,'bytes_after':17})\n"
        "print(json.dumps({'fault':'truncate_short_read','files':touched}))\n"
    )
    report[3] = json.loads(run_rank(3, f"python3 -c {shlex.quote(py_truncate)}", check=True))
    # `NB-07`: fail closed when a rank has no spilled `nano-kv-*.bin` bytes at all —
    # a vacuous "injected 0 faults" report must never pass as fault coverage.
    for fault_rank in (1, 2, 3):
        touched = report[fault_rank].get("files") or []
        if not touched:
            raise RuntimeError(
                f"kv fault injection rank {fault_rank} touched 0 nano-kv-*.bin files in "
                f"{kv_dir(fault_rank)} (no spilled disk-KV present; refusing to report a "
                f"vacuous fault-injection pass)")
    return report


def boot_cluster(tag: str, serving: str, port: int, env: dict[str, str],
                 per_rank_env: dict[int, dict[str, str]] | None = None) -> dict:
    stop_candidate_cluster()
    sw_before = [swapouts(r) for r in range(4)]
    print(f"== boot tag={tag} serving={serving} port={port} ==", flush=True)
    api_key = env.get("TTDD_API_KEY") or _CFG.get("TTDD_API_KEY", "")
    for rank in [1, 2, 3, 0]:
        env_map = dict(env)
        env_map.setdefault("TTDD_CACHE_DIR", cache_dir(rank, DEFAULT_CACHE_DIR_NAME))
        env_map.setdefault(
            "TTDD_CACHE_METRICS_PATH",
            f"{user_home(rank)}/run/ttdd-cache-verify.metrics.json")
        env_map.setdefault("MISTRAL_SERVE_TRACE_LOCKSTEP", "1")
        env_map.setdefault("MISTRAL_SERVE_TRACE_TIMING", "1")
        env_map.setdefault("MISTRAL_SERVE_DIAGNOSTIC_GREEDY", "1")
        env_map.setdefault("TTDD_RESPONSE_CACHE", "0")
        if api_key:
            env_map.setdefault("TTDD_API_KEY", api_key)
        # Keep the verification prompts short enough for repeated candidate boots; the
        # cache/lockstep code paths only require a handful of pinned/block milestones.
        env_map.setdefault("TTDD_SYSTEM_PROMPT_OVERRIDE",
                           "You are a concise deterministic test assistant.")
        if per_rank_env and rank in per_rank_env:
            env_map.update(per_rank_env[rank])
        log_path = log_path_for(tag, rank)
        env_assign = " ".join(
            f"{k}={shlex.quote(v)}" for k, v in sorted(env_map.items()))
        auth_arg = "" if api_key else " --allow-unauthenticated"
        cmd = (
            f"cd {shlex.quote(user_home(rank))} && "
            f"( nohup env {env_assign} {CANDIDATE_BIN} serve --engine mistral "
            f"--mistral-serving {serving} --rank {rank} "
            f"--packages {shlex.quote(user_home(rank) + '/models/mistral5nano-fast')} "
            f"--port {port} --timeout 600{auth_arg} >{shlex.quote(log_path)} 2>&1 </dev/null & )")
        run_rank(rank, cmd)
    deadline = time.monotonic() + 180.0
    healthy = False
    auth_hdr = f"-H {shlex.quote('Authorization: Bearer ' + api_key)} " if api_key else ""
    while time.monotonic() < deadline:
        code = run_rank(
            0,
            f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 3 {auth_hdr}"
            f"http://{HEALTH_HOST}:{port}/v1/models || true",
            check=False, timeout=10)
        if code == "200":
            healthy = True
            break
        time.sleep(1.5)
    if not healthy:
        tail = run_rank(0, f"tail -n 40 {shlex.quote(log_path_for(tag, 0))}", check=False)
        raise RuntimeError(f"cluster did not become healthy for tag {tag}:\n{tail}")
    sw_boot = [swapouts(r) for r in range(4)]
    assert_zero_swap_delta(sw_before, sw_boot, f"boot {tag}")
    return {"tag": tag, "sw_before": sw_before, "sw_boot": sw_boot, "api_key": api_key}


def log_path_for(tag: str, rank: int) -> str:
    return f"/tmp/ttdd_nano_verify_{tag}_r{rank}.log"


def post_json(port: int, path: str, payload: dict, timeout: float = 300.0,
              api_key: str = "") -> tuple[int, dict | str]:
    body = json.dumps(payload)
    resolved_key = api_key or _CFG.get("TTDD_API_KEY", "")
    auth_hdr = f"-H {shlex.quote('Authorization: Bearer ' + resolved_key)} " if resolved_key else ""
    cmd = (
        f"curl -s --max-time {int(timeout)} -w '\\n%{{http_code}}' "
        f"-X POST http://{HEALTH_HOST}:{port}{path} "
        f"{auth_hdr}-H 'Content-Type: application/json' --data-binary @-")
    proc = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", PRIMARY_SSH_HOST, cmd],
        capture_output=True, text=True, timeout=timeout + 20, input=body, check=False)
    if proc.returncode != 0:
        return 0, proc.stderr.strip()
    text = proc.stdout
    if "\n" not in text:
        return 0, text
    raw, status = text.rsplit("\n", 1)
    try:
        status_code = int(status.strip())
    except ValueError:
        status_code = 0
    try:
        return status_code, json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return status_code, raw


def response_content_sha(response: dict) -> str:
    try:
        choice = response["choices"][0]
        message = choice.get("message") or {}
        content = choice.get("text") or message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        return hashlib.sha256((reasoning + "\x1f" + content).encode()).hexdigest()
    except Exception:
        return ""


def fetch_logs(tag: str) -> dict[int, str]:
    logs = {}
    for rank in range(4):
        logs[rank] = run_rank(
            rank, f"cat {shlex.quote(log_path_for(tag, rank))} 2>/dev/null",
            check=True)
    return logs


def parse_lockstep_prefill(log: str) -> list[tuple[int, int]]:
    """Parses `(cursor, n)` prefill chunks, failing closed on the `cursor=-1`
    error sentinel the lockstep worker emits when `sessionSlot(...)` throws
    (`(try? ...processedTokens) ?? -1`, `NB-25`): a sentinel must never be
    silently dropped or compared as if it were a real chunk position."""
    out = []
    pattern = re.compile(
        r"MISTRAL_LOCKSTEP[^\n]*rank=(\d+)[^\n]*action=prefill[^\n]*"
        r"cursor=(-?\d+) n=(\d+)")
    for match in pattern.finditer(log):
        cursor = int(match.group(2))
        if cursor < 0:
            raise AssertionError(
                f"lockstep prefill line carries error-sentinel cursor=-1 "
                f"(refusing to compare/ignore it, NB-25): {match.group(0)!r}")
        out.append((cursor, int(match.group(3))))
    return out


def parse_restores(log: str) -> list[dict]:
    out = []
    pattern = re.compile(
        r"MISTRAL_LOCKSTEP[^\n]*rank=(\d+)[^\n]*action=restore[^\n]*"
        r"proposed=(-?\d+) all=(\d+) restored=(\d+)")
    for match in pattern.finditer(log):
        out.append({
            "rank": int(match.group(1)),
            "proposed": int(match.group(2)),
            "all": int(match.group(3)),
            "restored": int(match.group(4)),
        })
    return out


def assert_lockstep_sequences(logs: dict[int, str], label: str) -> list[tuple[int, int]]:
    seqs = {rank: parse_lockstep_prefill(logs[rank]) for rank in range(4)}
    for rank in range(4):
        if not seqs[rank]:
            raise AssertionError(f"{label}: no lockstep prefill lines for rank {rank}")
    reference = seqs[0]
    for rank in range(1, 4):
        if seqs[rank] != reference:
            raise AssertionError(
                f"{label}: rank{rank} prefill sequence differs from rank0: "
                f"{seqs[rank][:8]} vs {reference[:8]}")
    return reference


def assert_restores_agree(logs: dict[int, str], label: str,
                          expected_count: int | None = None) -> list[list[dict]]:
    """Strict 4-rank restore agreement check (`NB-08`, `NB-25`):

    Requires:
    1. Every rank has the EXACT same number of restore events (`len(per_rank[r]) == event_count`),
       and matches `expected_count` when specified.
    2. At every event index, the full agreement tuple `(proposed, all, restored)` is IDENTICAL
       across all four ranks (not just `restored`), and fail-closed consistency holds:
       - `restored` must never be negative: the `-1` error sentinel must NEVER compare
         equal across ranks (`-1 == -1` fails closed, `NB-25`).
       - `all` must be exactly `0` or `1`.
       - `proposed == -1` is the legitimate `role=single` no-candidate sentinel
         (`agreedRestoreTokenCount ?? -1`); it MUST be paired with `all=0` and
         `restored=0` and is reported as a no-restore sentinel event, never as a
         real restore agreement.
       - if `all == 0`, then `restored == 0`; if `all == 1` and `proposed > 0`,
         then `restored == proposed`.
    """
    per_rank: dict[int, list[dict]] = {}
    for rank in range(4):
        entries = [e for e in parse_restores(logs[rank]) if e["rank"] == rank]
        if not entries:
            raise AssertionError(f"{label}: no restore lockstep line for rank {rank}")
        per_rank[rank] = entries
    counts = {rank: len(entries) for rank, entries in per_rank.items()}
    if len(set(counts.values())) != 1:
        raise AssertionError(
            f"{label}: restore event counts diverge across ranks: {counts}")
    event_count = counts[0]
    if expected_count is not None and event_count != expected_count:
        raise AssertionError(
            f"{label}: expected {expected_count} restore events per rank, got {event_count}")

    agreed_events: list[list[dict]] = []
    for index in range(event_count):
        tuples = [
            (
                per_rank[rank][index]["proposed"],
                per_rank[rank][index]["all"],
                per_rank[rank][index]["restored"],
            )
            for rank in range(4)
        ]
        if len(set(tuples)) != 1:
            raise AssertionError(
                f"{label}: restore event #{index} tuple (proposed, all, restored) diverges across ranks: {tuples}")
        proposed, all_flag, restored = tuples[0]
        if restored < 0:
            # `restored` is a real restored-token count (>= 0) on every role; a
            # negative value is an error sentinel and `-1 == -1` must NEVER pass
            # as agreement (`NB-25`).
            raise AssertionError(
                f"{label}: restore event #{index} carries error-sentinel restored={restored} "
                f"(sentinels must never compare equal, NB-25): {tuples}")
        if all_flag not in (0, 1):
            raise AssertionError(
                f"{label}: restore event #{index} has invalid all={all_flag} (expected 0 or 1): {tuples}")
        if proposed < 0:
            # Legitimate `role=single` no-candidate sentinel (`agreedRestoreTokenCount ?? -1`):
            # it must be paired with all=0/restored=0 and never counted as a real
            # restore agreement.
            if all_flag != 0 or restored != 0:
                raise AssertionError(
                    f"{label}: restore event #{index} sentinel proposed={proposed} paired with "
                    f"all={all_flag}/restored={restored} (expected all=0 restored=0)")
        elif all_flag == 0 and restored != 0:
            raise AssertionError(
                f"{label}: restore event #{index} violated fail-closed agreement (all=0 but restored={restored})")
        elif proposed > 0 and all_flag == 1 and restored != proposed:
            raise AssertionError(
                f"{label}: restore event #{index} inconsistent (proposed={proposed}, all=1, restored={restored})")
        agreed_events.append([per_rank[r][index] for r in range(4)])
    return agreed_events


def make_test_png(width: int = 64, height: int = 64) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(((x * 4) & 255, (y * 4) & 255, 128))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def long_chat_payload(seed: str, max_tokens: int = 6, repeat_blocks: int = 24) -> dict:
    system = (
        "You are a precise coding assistant. " + seed + ". "
        + "Keep answers short and deterministic.")
    filler = " ".join(
        ["alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"] * repeat_blocks)
    return {
        "model": "mistral-5-nano",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Summarize this passage: " + filler + " " + seed},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }


def run_kv_disk_fault_subtest(port: int, serving: str) -> dict:
    """Dedicated `nano-kv-rank*` (`NanoSparseKVStore`) fault-injection sub-suite (`NB-07`).

    1. Boots with minimum `TTDD_NANO_KV_HOT_ROWS=512` & `TTDD_NANO_SLOT_KV_HOT=512` (`2,048` global hot
       window) and sends a `> 2,500`-token prompt so owned KV rows spill into `nano-kv-*.bin` on all 4 ranks.
    2. Verifies non-empty `nano-kv-*.bin` files exist on all 4 ranks.
    3. Corrupts/truncates/unlinks `nano-kv-*.bin` on ranks 1..3 while live, verifies a cold-row-reading
       continuation fails closed (or recovers cleanly if uncached) WITHOUT rank divergence/hang, and then
       verifies a clean fresh/recovered replay produces the exact baseline greedy SHA-256!
    """
    spill_payload = long_chat_payload("kv-disk-spill-fault-probe", max_tokens=6, repeat_blocks=220)
    env = {
        "TTDD_NANO_QUALITY_LOSS_PCT": "0",
        "TTDD_NANO_KV_HOT_ROWS": "512",
        "TTDD_NANO_SLOT_KV_HOT": "512",
        "TTDD_NANO_KV_COLD_CACHE_ROWS": "0",
        "TTDD_PREFIX_CACHE": "0",
    }
    tag = f"kv_disk_fault_{serving}"
    clean_cache(clean_kv=True)
    boot_info = boot_cluster(tag, serving, port, env)
    try:
        code, base_resp = post_json(port, "/v1/chat/completions", spill_payload, timeout=360)
        if code != 200 or not isinstance(base_resp, dict):
            raise AssertionError(f"kv disk baseline ({serving}) failed HTTP {code}: {base_resp}")
        base_sha = response_content_sha(base_resp)
        # `NB-08`: capture the baseline lockstep sequence BEFORE fault injection so
        # it contains exactly the baseline request's chunks (the post-fault request
        # would otherwise append its own chunks to the same tag's log).
        base_logs = fetch_logs(tag)
        base_seq = assert_lockstep_sequences(base_logs, f"kv disk baseline {serving}")
        assert_logs_zero_swapout(base_logs, f"kv disk baseline {serving}")
        kv_files_before = {r: inspect_rank_kv_files(r) for r in range(4)}
        for r in range(4):
            non_empty = [f for f in kv_files_before[r] if f["bytes"] > 0]
            if not non_empty:
                raise AssertionError(
                    f"kv disk fault ({serving}): rank {r} produced no spilled nano-kv-*.bin bytes: {kv_files_before[r]}")

        injected = inject_live_kv_row_faults(hot_rows=512, row_bytes=544)
        # Fresh request resets per-request `NanoSparseKVStore` (`ftruncate(0)` + fresh cold spill) when
        # `TTDD_PREFIX_CACHE=0`, except unlinked open fds which continue on unlinked inode or fail closed if
        # reopened; reboot/reset recovery must match `base_sha` bit-identically with 0 swapouts.
        # A non-200 here is an acceptable fail-closed outcome; a 200 with a different
        # content hash would be silent corruption.
        code_after, resp_after = post_json(port, "/v1/chat/completions", spill_payload, timeout=360)
        after_status = code_after
        if code_after == 200 and isinstance(resp_after, dict):
            after_sha = response_content_sha(resp_after)
            if after_sha != base_sha:
                raise AssertionError(
                    f"kv disk fault ({serving}) returned silent corrupted output! {after_sha} != {base_sha}")
        elif code_after == 200:
            raise AssertionError(
                f"kv disk fault ({serving}) returned non-JSON 200 payload after injection: {resp_after!r}")
        sw_after = [swapouts(r) for r in range(4)]
        assert_zero_swap_delta(boot_info["sw_boot"], sw_after, f"kv_disk_fault_{serving}")
    finally:
        stop_candidate_cluster()

    # Reboot cleanly and verify fresh recovery matches `base_sha` identically across all 4 ranks.
    # `NB-08`: the recovery run's prefill chunk sequence must also match the baseline
    # sequence chunk-for-chunk (same env, same prompt, `TTDD_PREFIX_CACHE=0` cold path).
    tag_rec = f"kv_disk_recover_{serving}"
    boot_rec = boot_cluster(tag_rec, serving, port, env)
    try:
        code_rec, resp_rec = post_json(port, "/v1/chat/completions", spill_payload, timeout=360)
        if code_rec != 200 or not isinstance(resp_rec, dict):
            raise AssertionError(f"kv disk recovery ({serving}) failed HTTP {code_rec}: {resp_rec}")
        rec_sha = response_content_sha(resp_rec)
        if rec_sha != base_sha:
            raise AssertionError(
                f"kv disk recovery ({serving}) output hash mismatch: {rec_sha} != {base_sha}")
        sw_rec = [swapouts(r) for r in range(4)]
        assert_zero_swap_delta(boot_rec["sw_boot"], sw_rec, f"kv_disk_recover_{serving}")
    finally:
        stop_candidate_cluster()
    rec_logs = fetch_logs(tag_rec)
    rec_seq = assert_lockstep_sequences(rec_logs, f"kv disk recovery {serving}")
    if rec_seq != base_seq:
        raise AssertionError(
            f"kv disk recovery ({serving}) prefill chunk sequence differs from baseline: "
            f"{rec_seq[:8]} vs {base_seq[:8]}")
    assert_logs_zero_swapout(rec_logs, f"kv disk recovery {serving}")
    return {
        "baseline_sha": base_sha,
        "injected_faults": injected,
        "post_fault_http_status": after_status,
        "baseline_prefill_chunks": len(base_seq),
        "recovery_prefill_chunks": len(rec_seq),
        "recovered_sha": rec_sha,
    }


def run_fault_suite(port: int) -> dict:
    results: dict = {"baseline": {}, "kv_disk": {}}
    payload = long_chat_payload("fault injection prefix one", max_tokens=6)
    for serving in ["continuous-four", "single-stream"]:
        tag_base = f"fault_{serving}_base"
        clean_cache(clean_kv=True)
        boot_base = boot_cluster(tag_base, serving, port, {
            "TTDD_NANO_QUALITY_LOSS_PCT": "0",
            "TTDD_NANO_PREFIX_MILESTONES": "128,256",
        })
        try:
            code, resp = post_json(port, "/v1/chat/completions", payload, timeout=240)
            if code != 200 or not isinstance(resp, dict):
                raise AssertionError(f"fault baseline {serving} failed HTTP {code}: {resp}")
            base_sha = response_content_sha(resp)
            sw_base_after = [swapouts(r) for r in range(4)]
            assert_zero_swap_delta(boot_base["sw_boot"], sw_base_after, f"fault {serving} baseline")
        finally:
            stop_candidate_cluster()
        logs_base = fetch_logs(tag_base)
        base_seq = assert_lockstep_sequences(logs_base, f"fault {serving} baseline")
        assert_logs_zero_swapout(logs_base, f"fault {serving} baseline")
        results["baseline"][serving] = {
            "sha": base_sha,
            "prefill_chunks": len(base_seq),
            "prefill_sequence": base_seq,
        }

        # Asymmetric SQLite prefix-snapshot faults: rank1 missing blobs (phantom rows),
        # rank2 corrupted blob, rank3 wiped cache + tiny quota on reboot, rank0 intact.
        run_rank(1, f"find {shlex.quote(cache_dir(1, DEFAULT_CACHE_DIR_NAME) + '/blobs')} "
                    "-name '*.bin' -delete 2>/dev/null || true")
        run_rank(2, f"python3 - <<'PY'\n"
                    f"import pathlib\n"
                    f"root=pathlib.Path('{cache_dir(2, DEFAULT_CACHE_DIR_NAME)}/blobs')\n"
                    f"for p in sorted(root.glob('*.bin'))[:2]:\n"
                    f"    d=bytearray(p.read_bytes())\n"
                    f"    if len(d)>4096: d[4096]^=0xFF\n"
                    f"    else: d[0]^=0xFF\n"
                    f"    p.write_bytes(d)\n"
                    f"PY")
        run_rank(3, f"rm -rf {shlex.quote(cache_dir(3, DEFAULT_CACHE_DIR_NAME))} && "
                    f"mkdir -p {shlex.quote(cache_dir(3, DEFAULT_CACHE_DIR_NAME))}")

        tag_fault = f"fault_{serving}_corrupt"
        boot_fault = boot_cluster(
            tag_fault, serving, port, {
                "TTDD_NANO_QUALITY_LOSS_PCT": "0",
                "TTDD_NANO_PREFIX_MILESTONES": "128,256",
            },
            per_rank_env={3: {"TTDD_CACHE_QUOTA_BYTES": "1024"}})
        try:
            # Replay the same prompt twice so attempt 0 exercises asymmetric fail-closed 0-restore
            # (matching baseline prefill chunk sequence!) and attempt 1 exercises post-fallback caches.
            for attempt in range(2):
                code, resp = post_json(port, "/v1/chat/completions", payload, timeout=240)
                if code != 200 or not isinstance(resp, dict):
                    raise AssertionError(
                        f"fault {serving} attempt {attempt} failed HTTP {code}: {resp}")
                sha = response_content_sha(resp)
                if sha != base_sha:
                    raise AssertionError(
                        f"fault {serving} attempt {attempt}: content hash mismatch "
                        f"{sha} != {base_sha}")
            sw_after = [swapouts(r) for r in range(4)]
            assert_zero_swap_delta(boot_fault["sw_boot"], sw_after, f"fault {serving} corrupted")
        finally:
            stop_candidate_cluster()
        logs = fetch_logs(tag_fault)
        seq = assert_lockstep_sequences(logs, f"fault {serving} corrupted")
        assert_logs_zero_swapout(logs, f"fault {serving} corrupted")
        restores = assert_restores_agree(logs, f"fault {serving} corrupted", expected_count=2)
        # `NB-08`: Attempt 0 had rank3 wiped/1024B quota so fail-closed agreement MUST yield restored=0,
        # and its initial prefill chunk sequence `seq[:len(base_seq)]` MUST match `base_seq`!
        first_restored = restores[0][0]["restored"]
        if first_restored != 0:
            raise AssertionError(
                f"fault {serving}: expected attempt-0 fail-closed restored=0 under wiped rank3, got {restores[0]}")
        if seq[:len(base_seq)] != base_seq:
            raise AssertionError(
                f"fault {serving}: attempt-0 fail-closed prefill sequence {seq[:len(base_seq)]} "
                f"differs from baseline {base_seq}")
        results[serving] = {
            "prefill_chunks": len(seq),
            "attempt0_matches_baseline_seq": True,
            "restores": restores,
            "swapouts": sw_after,
        }
        # `NB-07`: Also exercise direct `nano-kv-*.bin` missing/corrupt/truncated disk-KV faults!
        results["kv_disk"][serving] = run_kv_disk_fault_subtest(port, serving)
    results["ok"] = True
    return results


def run_image_suite(port: int) -> dict:
    png = make_test_png()
    payload = {
        "model": "mistral-5-nano",
        "messages": [
            {"role": "system", "content": "You describe images concisely."},
            {"role": "user", "content": [
                {"type": "text", "text": "Describe the main color in one short sentence."},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/png;base64,{png}"}},
            ]},
        ],
        "max_tokens": 8,
        "temperature": 0,
        "stream": False,
    }
    env = {
        "TTDD_NANO_QUALITY_LOSS_PCT": "1",
        "TTDD_NANO_MTP": "1",
        "TTDD_NANO_PREFIX_MILESTONES": "128,256",
    }
    results = {}
    cases = [
        ("continuous-four", "continuous-four", {}),
        ("continuous-four-n1", "continuous-four",
         {"TTDD_NANO_TEST_PREFILL_CHUNK_TOKENS": "1"}),
        ("single-stream", "single-stream", {}),
    ]
    for label, serving, extra_env in cases:
        # `NB-25`: Isolate every image sub-case by wiping all 4 ranks' cache + KV dirs before boot!
        clean_cache(clean_kv=True)
        tag = f"image_{label}"
        run_env = dict(env)
        run_env.update(extra_env)
        boot_info = boot_cluster(tag, serving, port, run_env)
        try:
            code, resp = post_json(port, "/v1/chat/completions", payload, timeout=240)
            if code != 200 or not isinstance(resp, dict):
                raise AssertionError(f"image {label} failed HTTP {code}: {resp}")
            sha = response_content_sha(resp)
            sw_after = [swapouts(r) for r in range(4)]
            assert_zero_swap_delta(boot_info["sw_boot"], sw_after, f"image {label}")
        finally:
            stop_candidate_cluster()
        logs = fetch_logs(tag)
        seq = assert_lockstep_sequences(logs, f"image {label}")
        media_lines = [
            line for line in logs[0].splitlines()
            if "MISTRAL_LOCKSTEP" in line and "action=prefill" in line and "media=1" in line
        ]
        if not media_lines:
            raise AssertionError(f"image {label}: no media=1 lockstep prefill line on rank0")
        if label == "continuous-four-n1":
            if any(n != 1 for _, n in seq):
                raise AssertionError(
                    f"image forced N==1 failed: chunk sizes were {[n for _, n in seq][:12]}")
            if len(media_lines) != len(seq):
                raise AssertionError(
                    f"image forced N==1 media line count {len(media_lines)} != chunks {len(seq)}")
        # `NB-25`: Check `swapOut=0` across ALL FOUR RANKS, not just rank 0!
        per_rank_swap_max = assert_logs_zero_swapout(logs, f"image {label}")
        results[label] = {
            "sha": sha,
            "prefill_chunks": len(seq),
            "media_chunks": len(media_lines),
            "swap_out_max_per_rank": per_rank_swap_max,
        }
    reference = results["continuous-four"]["sha"]
    for label in ("continuous-four-n1", "single-stream"):
        if results[label]["sha"] != reference:
            raise AssertionError(
                f"image lockstep parity mismatch: {label} vs continuous-four greedy output differs")
    results["ok"] = True
    return results


def run_mtp_suite(port: int) -> dict:
    clean_cache(clean_kv=True)
    tag = "mtp_continuity"
    payload_a = {
        "model": "mistral-5-nano",
        "messages": [{"role": "user",
                      "content": "Write a detailed numbered list about compilers."}],
        "max_tokens": 180,
        "temperature": 0,
        "stream": False,
    }
    payload_b = {
        "model": "mistral-5-nano",
        "messages": [{"role": "user",
                      "content": "Name three sorting algorithms briefly."}],
        "max_tokens": 18,
        "temperature": 0,
        "stream": False,
    }
    boot_info = boot_cluster(tag, "continuous-four", port, {
        "TTDD_NANO_QUALITY_LOSS_PCT": "1",
        "TTDD_NANO_MTP": "1",
        "TTDD_NANO_MTP_K": "2",
    })
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(post_json, port, "/v1/chat/completions", payload_a, 300.0)
            time.sleep(3.0)
            fut_b = pool.submit(post_json, port, "/v1/chat/completions", payload_b, 300.0)
            code_b, resp_b = fut_b.result()
            code_a, resp_a = fut_a.result()
        if code_b != 200 or not isinstance(resp_b, dict):
            raise AssertionError(f"MTP short request failed HTTP {code_b}: {resp_b}")
        if code_a != 200 or not isinstance(resp_a, dict):
            raise AssertionError(f"MTP long request failed HTTP {code_a}: {resp_a}")
        sw_after = [swapouts(r) for r in range(4)]
        assert_zero_swap_delta(boot_info["sw_boot"], sw_after, "mtp_continuity")
    finally:
        stop_candidate_cluster()
    logs = fetch_logs(tag)
    assert_logs_zero_swapout(logs, "mtp_continuity")
    traces = []
    pattern = re.compile(
        r"MISTRAL_MTP_TRACE rank=0 slot=(\d+) mtpSteps=(\d+) mtpAcc=(\d+) "
        r"mtpProp=(\d+) desync=(\d+) activeVocab=(\d+) generated=(\d+)")
    for match in pattern.finditer(logs[0]):
        traces.append({
            "slot": int(match.group(1)),
            "steps": int(match.group(2)),
            "accepted": int(match.group(3)),
            "proposed": int(match.group(4)),
            "desync": int(match.group(5)),
            "activeVocab": int(match.group(6)),
            "generated": int(match.group(7)),
        })
    slot0 = [t for t in traces if t["slot"] == 0]
    slot1 = [t for t in traces if t["slot"] == 1]
    if not slot0 or not slot1:
        raise AssertionError(f"MTP continuity: missing slot traces: {traces}")
    if slot0[-1]["steps"] <= slot1[-1]["steps"]:
        raise AssertionError(
            f"MTP continuity: slot0 steps did not continue after concurrent batch: {traces}")
    if any(t["desync"] != 0 for t in traces):
        raise AssertionError(f"MTP continuity: non-zero desync fallback: {traces}")
    if slot0[-1]["proposed"] <= 0:
        raise AssertionError(f"MTP continuity: no draft proposals: {traces}")
    return {"ok": True, "traces": traces, "log0": logs[0][-2000:]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fault-injection", "image-lockstep", "mtp-continuity", "all"])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    results: dict = {"mode": args.mode, "port": args.port}
    try:
        preflight()
        if args.mode in ("fault-injection", "all"):
            results["fault"] = run_fault_suite(args.port)
        if args.mode in ("image-lockstep", "all"):
            results["image"] = run_image_suite(args.port)
        if args.mode in ("mtp-continuity", "all"):
            results["mtp"] = run_mtp_suite(args.port)
        results["ok"] = True
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2), flush=True)
        return 0
    except Exception as exc:
        results["ok"] = False
        results["error"] = str(exc)
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"VERIFY FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        stop_candidate_cluster()


if __name__ == "__main__":
    sys.exit(main())
