#!/usr/bin/env python3
"""Fixed 4-node benchmark gate: deployment, execution, telemetry and cleanup.

IMMUTABLE benchmark harness (outside candidate genome reach).
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

NODES = ["node1", "node2", "node3", "node4"]
REMOTE_REPO_ROOT = "~/Downloads/TTDD"
REMOTE_PACKAGE_ROOT = "~/Downloads/TTDD/V3"
TEST_BUNDLE_REL = ".build/out/Products/Release/TTDDv3Tests.xctest"
TEST_BIN_REL = TEST_BUNDLE_REL + "/Contents/MacOS/TTDDv3Tests"
XCTEST = "/Applications/Xcode.app/Contents/Developer/usr/bin/xctest"
FIXED_GATE_TEST = "TTDDv3Tests.ShinkaGateTests/testShinkaGateProbe"

BASE_ENV = {
    "TTDD_V2_SKIP_SHA256": "1",
    "TTDD_V3_ALL_MXFP4": "1",
    "TTDD_V3_BLOCK_WAIT": "1",
    "TTDD_V3_SLOT_FLAG_SYNC": "1",
    "TTDD_V3_RING_FLAG_SYNC": "1",
    "TTDD_V3_CPU_WIDE": "1",
    "TTDD_V3_CPU_SHORTCUT": "1",
    "TTDD_V3_SPLIT_MOE": "1",
    "TTDD_V3_CPU_SHORTCUT_FAST": "1",
    "TTDD_V3_T2_EXCLUSIVE": "1",
    "TTDD_V3_PREFETCH_QOS": "utility",
    "TTDD_SHINKA_GATE": "1",
    "TTDD_V3_PROBE_WARMUP": "8",
    "TTDD_V3_PROBE_S1_STEPS": "32",
    "TTDD_V3_PROBE_S4_STEPS": "16",
    "TTDD_V3_PROBE_DISTINCT_WARMUP": "8",
    "TTDD_V3_PROBE_DISTINCT_STEPS": "8",
    "TTDD_SHINKA_TREE_WARMUP": "2",
    "TTDD_SHINKA_TREE_STEPS": "4",
    "TTDD_SHINKA_QUALITY_TOKENS": "128",
    "TTDD_V2_K0_PROFILE": "1",
}

# Physical constants from shinka_handover.md
M2_NODE_BANDWIDTH_GBS = 100.0
# 6.00 GB/node (6 GiB, same display units as max_peak_ram_gb) non-swap ceiling
# when the Tier-3 KV disk page cache is active.
PEAK_RAM_LIMIT_KB = 6 * 1024 * 1024
TRUNK_ALIGNED_BYTES = 1_297_499_392
HOBBIT_SLICE_BYTES = 835_584  # all-MXFP4 exact mode


def ssh(node: str, cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", node, cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _parallel(fn, items, max_workers=4):
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(fn, items))


def parse_vm_stat(text: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key, pat in [
        ("pages_free", r"Pages free:\s+(\d+)"),
        ("swapouts", r"Swapouts:\s+(\d+)"),
        ("swapins", r"Swapins:\s+(\d+)"),
        ("pageouts", r"Pageouts:\s+(\d+)"),
        ("compressor_pages", r"Pages occupied by compressor:\s+(\d+)"),
    ]:
        m = re.search(pat, text)
        if m:
            out[key] = int(m.group(1))
    return out


def node_vm_state(node: str) -> Dict[str, Any]:
    p = ssh(node, "vm_stat; sysctl -n vm.swapusage; date +%s")
    state: Dict[str, Any] = {"raw": p.stdout, "stderr": p.stderr, "returncode": p.returncode}
    state.update(parse_vm_stat(p.stdout))
    m = re.search(r"total = ([\d.]+)M\s+used = ([\d.]+)M\s+free = ([\d.]+)M", p.stdout)
    if m:
        state["swap_total_mb"] = float(m.group(1))
        state["swap_used_mb"] = float(m.group(2))
        state["swap_free_mb"] = float(m.group(3))
    return state


def collect_vm_states() -> Dict[str, Dict[str, Any]]:
    states = _parallel(node_vm_state, NODES)
    return dict(zip(NODES, states))


KILL_TERM_CMDS = [
    'pkill -TERM -f "TTDDv3Tests\\.xctest" 2>/dev/null || true',
    'pkill -TERM -f "timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest" 2>/dev/null || true',
    'pkill -TERM -f "swift-build" 2>/dev/null || true',
]
KILL_KILL_CMDS = [
    'pkill -KILL -f "TTDDv3Tests\\.xctest" 2>/dev/null || true',
    'pkill -KILL -f "timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest" 2>/dev/null || true',
    'pkill -KILL -f "swift-build" 2>/dev/null || true',
    'pgrep -fl "xctest|ttdd serve|ttdd-test serve|swift-build" || true',
]


def kill_sweep() -> None:
    """Unconditional 4-node worker/socket kill sweep (from shinka_handover.md)."""
    term = "; ".join(KILL_TERM_CMDS)
    kill = "; ".join(KILL_KILL_CMDS)

    def run_term(node):
        try:
            return ssh(node, term, timeout=30).stdout
        except Exception as e:
            return f"kill term error {node}: {e}"

    _parallel(run_term, NODES)
    time.sleep(2)

    def run_kill(node):
        try:
            return ssh(node, kill, timeout=30).stdout
        except Exception as e:
            return f"kill error {node}: {e}"

    _parallel(run_kill, NODES)


def deploy_test_bundle() -> Dict[str, str]:
    """Copy TTDDv3Tests.xctest from node1 to nodes 2..4 without MacBook disk copy."""
    results: Dict[str, str] = {}
    src = f"{REMOTE_PACKAGE_ROOT}/{TEST_BUNDLE_REL}"
    dst_dir = f"{REMOTE_PACKAGE_ROOT}/.build/out/Products/Release"

    def one(node: str) -> str:
        if node == "node1":
            return "source"
        # Ensure destination parent exists and extract tar stream from node1.
        script = (
            f"mkdir -p {dst_dir} && "
            f"ssh -o BatchMode=yes node1 'cd {REMOTE_PACKAGE_ROOT} && tar cf - {TEST_BUNDLE_REL}' | "
            f"tar xf - -C {REMOTE_PACKAGE_ROOT}"
        )
        p = ssh(node, script, timeout=180)
        if p.returncode != 0:
            raise RuntimeError(f"deploy to {node} failed: {p.stderr[-2000:]}")
        return "ok"

    for node, res in zip(NODES, _parallel(one, NODES)):
        results[node] = res
    return results


def _remote_run_script(rank: int, tag: str, timeout_s: int, env_extra: Dict[str, str], test_case: str) -> str:
    env = dict(BASE_ENV)
    env.update(env_extra)
    env["TTDD_V2_RANK"] = str(rank)
    env_pairs = " ".join(f"{k}={json.dumps(str(v))}" for k, v in env.items())
    log = f"/tmp/shinka_{tag}_rank{rank}.log"
    rss = f"/tmp/shinka_{tag}_rss{rank}.log"
    status = f"/tmp/shinka_{tag}_status{rank}"
    vm_before = f"/tmp/shinka_{tag}_vm_before{rank}.txt"
    vm_after = f"/tmp/shinka_{tag}_vm_after{rank}.txt"
    kvok = f"/tmp/shinka_{tag}_kvok{rank}.txt"
    kvfile = f"$HOME/Downloads/TTDD/run/v3-kv-rank{rank}/v3-kv-pages.bin"
    return f"""
cd {REMOTE_PACKAGE_ROOT}
rm -f {log} {rss} {status} {vm_before} {vm_after} {kvok}
if [ "${{TTDD_V3_KV_DISK:-1}}" != "0" ] && [ -f "{kvfile}" ]; then echo 1 > {kvok}; else echo 0 > {kvok}; fi
vm_stat > {vm_before} 2>&1 || true
rm -f {rss}
( while :; do
    v=$(ps -axo rss=,command= | grep 'TTDDv3Tests.xctest' | grep -v grep | awk '{{if ($1>m) m=$1}} END{{print m+0}}')
    echo "$v" >> {rss}
    sleep 0.05
  done ) &
SP=$!
env {env_pairs} timeout {timeout_s} {XCTEST} -XCTest {test_case} {TEST_BUNDLE_REL} > {log} 2>&1
RC=$?
kill $SP 2>/dev/null || true
wait $SP 2>/dev/null || true
vm_stat > {vm_after} 2>&1 || true
echo $RC > {status}
exit 0
"""


def parse_trace_lines(text: str) -> List[Dict[str, Any]]:
    traces: List[Dict[str, Any]] = []
    for line in text.splitlines():
        if "[V2-TRACE]" not in line:
            continue
        payload = line.split("[V2-TRACE]", 1)[1].strip()
        try:
            def reject_constant(x):
                raise ValueError(f"non-finite JSON constant: {x}")
            obj = json.loads(payload, parse_constant=reject_constant)
            if isinstance(obj, dict):
                traces.append(obj)
        except Exception:
            continue
    return traces


def _fetch_results(rank: int, tag: str) -> Dict[str, Any]:
    node = NODES[rank]
    files = {
        "log": f"/tmp/shinka_{tag}_rank{rank}.log",
        "rss": f"/tmp/shinka_{tag}_rss{rank}.log",
        "status": f"/tmp/shinka_{tag}_status{rank}",
        "vm_before": f"/tmp/shinka_{tag}_vm_before{rank}.txt",
        "vm_after": f"/tmp/shinka_{tag}_vm_after{rank}.txt",
        "kvok": f"/tmp/shinka_{tag}_kvok{rank}.txt",
    }
    cmd = "; ".join(
        f"echo '<<<{k}>>>'; cat {p} 2>/dev/null || true" for k, p in files.items()
    )
    p = ssh(node, cmd, timeout=60)
    out = {"node": node, "traces": [], "exit_code": None, "rss_samples": [], "vm_before": {}, "vm_after": {}}
    sections: Dict[str, str] = {}
    cur = None
    for line in p.stdout.splitlines():
        m = re.match(r"<<<(\w+)>>>", line)
        if m:
            cur = m.group(1)
            sections[cur] = ""
        elif cur is not None:
            sections[cur] += line + "\n"
    log_text = sections.get("log", "")
    out["log_tail"] = "\n".join(log_text.splitlines()[-60:])
    out["full_log"] = log_text
    out["traces"] = parse_trace_lines(log_text)
    try:
        out["exit_code"] = int(sections.get("status", "").strip())
    except Exception:
        out["exit_code"] = None
    rss_vals = []
    for line in sections.get("rss", "").splitlines():
        try:
            v = int(float(line.strip()))
            if v > 0:
                rss_vals.append(v)
        except Exception:
            pass
    out["rss_samples"] = rss_vals
    out["peak_rss_kb"] = max(rss_vals) if rss_vals else 0
    out["kv_disk_ok"] = sections.get("kvok", "").strip() == "1"
    out["vm_before"] = parse_vm_stat(sections.get("vm_before", ""))
    out["vm_after"] = parse_vm_stat(sections.get("vm_after", ""))
    out["swapouts_delta_vmstat"] = (
        out["vm_after"].get("swapouts", 0) - out["vm_before"].get("swapouts", 0)
        if out["vm_before"].get("swapouts") is not None and out["vm_after"].get("swapouts") is not None
        else None
    )
    return out


def _clean_env() -> Dict[str, str]:
    return dict(os.environ)


def _ensure_production_inactive() -> None:
    """Fail closed if a production ttdd serve process is active on any node."""
    def one(node: str) -> Optional[str]:
        p = ssh(node, "pgrep -fl '^\\./(mistral-run|bin)/ttdd serve' || true", timeout=20)
        out = (p.stdout or "").strip()
        return f"{node}: {out}" if out else None
    active = [x for x in _parallel(one, NODES) if x]
    if active:
        raise RuntimeError(
            "production ttdd serve is active; pause production explicitly before running V3 optimizer gate: "
            + "; ".join(active)
        )


def run_fixed_gate(tag: str, timeout_s: int, env_extra: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Run fixed 4-rank gate with hard wall timeout and unconditional cleanup."""
    env_extra = env_extra or {}
    _ensure_production_inactive()
    vm_before = collect_vm_states()
    start = time.time()
    deadline = start + timeout_s
    results: List[Dict[str, Any]] = []
    timed_out = False
    try:
        def launch(rank: int):
            script = _remote_run_script(rank, tag, int(timeout_s), env_extra, FIXED_GATE_TEST)
            try:
                p = subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", NODES[rank], script],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s + 25,
                )
                return {"rank": rank, "ssh_rc": p.returncode, "ssh_stderr": p.stderr[-2000:]}
            except subprocess.TimeoutExpired:
                return {"rank": rank, "ssh_rc": -999, "ssh_stderr": "local wall timeout"}

        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(launch, r) for r in range(4)]
            for f in futures:
                try:
                    results.append(f.result(timeout=max(1, deadline - time.time() + 20)))
                except Exception as e:
                    results.append({"rank": -1, "ssh_rc": -998, "ssh_stderr": str(e)})
        elapsed_wall = time.time() - start
        if any(r.get("ssh_rc") == -999 or (r.get("ssh_rc") not in (0,)) for r in results):
            if time.time() > deadline:
                timed_out = True
    except Exception:
        timed_out = True
        raise
    finally:
        # Always reap any worker/socket left behind on all four nodes.
        kill_sweep()

    rank_results = _parallel(lambda r: _fetch_results(r, tag), list(range(4)))
    vm_after = collect_vm_states()
    # Gap of host swap counters across whole gate window (including cleanup)
    swap_deltas = {}
    for node in NODES:
        b = vm_before.get(node, {}).get("swapouts")
        a = vm_after.get(node, {}).get("swapouts")
        swap_deltas[node] = (a - b) if (a is not None and b is not None) else None
    return {
        "wall_seconds": elapsed_wall,
        "timed_out": timed_out,
        "rank_results": rank_results,
        "swapouts_delta_window": swap_deltas,
        "vm_before": vm_before,
        "vm_after": vm_after,
        "ssh_results": results,
    }


def parse_gate_metrics(gate_result: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate per-rank traces into objective raw telemetry."""
    per_rank: Dict[int, Dict[str, Any]] = {}
    errors: List[str] = []
    for rank, rr in enumerate(gate_result["rank_results"]):
        info: Dict[str, Any] = {
            "node": rr["node"],
            "exit_code": rr["exit_code"],
            "peak_rss_kb": rr["peak_rss_kb"],
            "kv_disk_ok": rr.get("kv_disk_ok", False),
            "swapouts_delta_vmstat": rr["swapouts_delta_vmstat"],
            "traces": rr["traces"],
            "log_tail": rr["log_tail"],
        }
        if rr["exit_code"] != 0:
            errors.append(f"rank {rank} exit_code={rr['exit_code']}")
        if "TB4 raw-L2 AllReduce failed" in rr.get("full_log", ""):
            errors.append(f"rank {rank} raw-L2 failure")
        if "Fatal error" in rr.get("full_log", "") or "Assertion" in rr.get("full_log", "") and rr["exit_code"] != 0:
            errors.append(f"rank {rank} test failure")
        for tr in rr["traces"]:
            task = tr.get("task")
            if task == "V3-SHINKA-PREFILL":
                info["prefill_ms"] = tr.get("prefill_ms")
                info["prefill_tok_s"] = tr.get("prefill_tok_s")
                info["prompt_tokens"] = tr.get("prompt_tokens")
            elif task == "V3-PROBE":
                for k in ["s1_tok_s", "s1_step_ms", "s4_tok_s", "s4_step_ms"]:
                    info[k] = tr.get(k)
            elif task == "V3-PROBE-SEQ":
                info[f"seq_s{tr.get('sessions')}"] = tr.get("seq")
            elif task == "V3-SHINKA-LATENCY":
                info[f"step_us_s{tr.get('sessions')}"] = tr.get("step_us")
            elif task == "V3-PROBE-S4-DISTINCT":
                info["distinct"] = {
                    "s4_tok_s": tr.get("s4_tok_s"),
                    "s4_step_ms": tr.get("s4_step_ms"),
                    "seqs": tr.get("seqs_head"),
                    "prompt_token_counts": tr.get("prompt_token_counts"),
                }
            elif task == "V3-T2.1":
                info["quality"] = {
                    "holdout_tokens": tr.get("holdout_tokens"),
                    "ppl_delta_pct": tr.get("ppl_delta_pct"),
                    "greedy_agreement_pct": tr.get("greedy_agreement_pct"),
                    "passed": tr.get("passed"),
                    "swapouts_delta": tr.get("swapouts_delta"),
                }
            elif task == "V3-SHINKA-TREE-MTP":
                info[f"tree_mtp_s{tr.get('sessions')}"] = {
                    "tok_s": tr.get("tok_s"),
                    "step_ms": tr.get("step_ms"),
                    "emitted": tr.get("emitted"),
                    "accept_per_step": tr.get("accept_per_step"),
                }
            elif tr.get("debug") == "exec_profile":
                info.setdefault("profiles", []).append(tr)
            elif tr.get("debug") == "k0_profile":
                info.setdefault("k0_profiles", []).append(tr)
        per_rank[rank] = info

    def finite(v):
        return isinstance(v, (int, float)) and math.isfinite(float(v))

    def safe_median(vals):
        vals = [float(v) for v in vals if finite(v)]
        return statistics.median(vals) if vals else float("nan")

    # Determinism: all four ranks must emit identical sequences.
    for key in ["seq_s1", "seq_s4"]:
        seqs = [per_rank[r].get(key) for r in range(4)]
        if any(s is None for s in seqs):
            errors.append(f"missing {key} on one or more ranks")
        elif len({json.dumps(s) for s in seqs}) != 1:
            errors.append(f"{key} diverged across ranks")
    dist = [per_rank[r].get("distinct") for r in range(4)]
    if any(d is None for d in dist):
        errors.append("missing S4-distinct trace on one or more ranks")
    else:
        sigs = {json.dumps(d.get("seqs")) for d in dist}
        if len(sigs) != 1:
            errors.append("S4-distinct seqs diverged across ranks")

    s1_vals = [per_rank[r].get("s1_tok_s") for r in range(4)]
    s4_vals = [per_rank[r].get("s4_tok_s") for r in range(4)]
    prefill_vals = [per_rank[r].get("prefill_tok_s") for r in range(4)]
    for name, vals in [("s1_tok_s", s1_vals), ("s4_tok_s", s4_vals), ("prefill_tok_s", prefill_vals)]:
        if not all(finite(v) for v in vals):
            errors.append(f"missing/non-finite {name}")
    s1 = safe_median(s1_vals)
    s4 = safe_median(s4_vals)
    prefill = safe_median(prefill_vals)
    s1_step_ms = safe_median([per_rank[r].get("s1_step_ms") for r in range(4)])
    s4_step_ms = safe_median([per_rank[r].get("s4_step_ms") for r in range(4)])

    def _percentile(vals, p):
        if not vals:
            return float("nan")
        s = sorted(vals)
        idx = (len(s) - 1) * p
        lo = int(math.floor(idx)); hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] * (hi - idx) + s[hi] * (idx - lo)

    def latency_p(vals_sessions: int, p: float):
        all_us = []
        for r in range(4):
            su = per_rank[r].get(f"step_us_s{vals_sessions}") or []
            if isinstance(su, list) and su:
                all_us.extend(float(x) for x in su if isinstance(x, (int, float)))
        if not all_us:
            return float("nan")
        return _percentile(all_us, p) / 1000.0

    s1_p50_ms = latency_p(1, 0.50)
    s1_p95_ms = latency_p(1, 0.95)
    s4_p50_ms = latency_p(4, 0.50)
    s4_p95_ms = latency_p(4, 0.95)

    # S4-distinct aggregate telemetry
    s4_distinct_tok_s = safe_median([
        (per_rank[r].get("distinct") or {}).get("s4_tok_s") for r in range(4)
    ])
    s4_distinct_step_ms = safe_median([
        (per_rank[r].get("distinct") or {}).get("s4_step_ms") for r in range(4)
    ])
    if not finite(s4_distinct_tok_s):
        errors.append("missing/non-finite S4-distinct tok/s")

    # Tree-MTP single-session and four-session telemetry
    tree1_tok_s = safe_median([
        (per_rank[r].get("tree_mtp_s1") or {}).get("tok_s") for r in range(4)
    ])
    tree4_tok_s = safe_median([
        (per_rank[r].get("tree_mtp_s4") or {}).get("tok_s") for r in range(4)
    ])
    tree1_step_ms = safe_median([
        (per_rank[r].get("tree_mtp_s1") or {}).get("step_ms") for r in range(4)
    ])
    tree4_step_ms = safe_median([
        (per_rank[r].get("tree_mtp_s4") or {}).get("step_ms") for r in range(4)
    ])
    if not finite(tree1_tok_s):
        errors.append("missing/non-finite Tree-MTP single-session tok/s")
    if not finite(tree4_tok_s):
        errors.append("missing/non-finite Tree-MTP four-session tok/s")

    # Cache hit/miss budgets from per-step k0_profile traces (V3-T1.1 / V3-T1.2)
    def cache_stats_rank(rank: int, sessions: int):
        traces = [p for p in per_rank[rank].get("k0_profiles", []) if p.get("sessions") == sessions]
        if len(traces) < 2:
            return None
        # Cumulative cache hit/miss counters: derive per-step deltas between consecutive steps.
        # nvme_bytes in k0_profile is already a per-step delta.
        step_rows = []
        for a, b in zip(traces[:-1], traces[1:]):
            keys = ["t1_pinned_hits", "t1_dynamic_hits", "t2_hits", "nvme_misses"]
            if not all(isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)) for k in keys):
                continue
            d_pinned = max(0.0, float(b["t1_pinned_hits"]) - float(a["t1_pinned_hits"]))
            d_dynamic = max(0.0, float(b["t1_dynamic_hits"]) - float(a["t1_dynamic_hits"]))
            d_t2 = max(0.0, float(b["t2_hits"]) - float(a["t2_hits"]))
            d_miss = max(0.0, float(b["nvme_misses"]) - float(a["nvme_misses"]))
            nbytes = float(b.get("nvme_bytes") or 0.0)
            step_rows.append((d_pinned + d_dynamic + d_t2, d_miss, nbytes))
        if not step_rows:
            return None
        hits = statistics.mean(r[0] for r in step_rows)
        misses = statistics.mean(r[1] for r in step_rows)
        nvme_bytes = statistics.mean(r[2] for r in step_rows)
        total = hits + misses
        hit_rate = 100.0 * hits / total if total > 0 else float("nan")
        return {
            "hit_rate_pct": hit_rate,
            "misses_per_token": misses / max(1, sessions),
            "nvme_mb_per_token": nvme_bytes / max(1, sessions) / 1e6,
            "hits_per_step": hits,
            "misses_per_step": misses,
        }

    def cache_metric(sessions: int, key: str):
        vals = []
        for r in range(4):
            st = cache_stats_rank(r, sessions)
            if st and finite(st.get(key)):
                vals.append(st[key])
        return statistics.median(vals) if vals else None

    s1_hit_rate = cache_metric(1, "hit_rate_pct")
    s1_misses_per_token = cache_metric(1, "misses_per_token")
    s1_nvme_mb_per_token = cache_metric(1, "nvme_mb_per_token")
    s4_hit_rate = cache_metric(4, "hit_rate_pct")
    s4_misses_per_token = cache_metric(4, "misses_per_token")
    s4_nvme_mb_per_token = cache_metric(4, "nvme_mb_per_token")
    if s4_hit_rate is None:
        errors.append("missing cache hit/miss telemetry")

    # Prefetch precision and resolve latency from cumulative exec_profile counters.
    def prefetch_precision_rank(rank: int):
        profs = per_rank[rank].get("profiles", [])
        if len(profs) < 2:
            return None
        a, b = profs[0], profs[-1]
        keys = ["cache_prefetch_t2_hits", "cache_prefetch_inserts"]
        if not all(isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)) for k in keys):
            return None
        hits = max(0.0, float(b["cache_prefetch_t2_hits"]) - float(a["cache_prefetch_t2_hits"]))
        inserts = max(0.0, float(b["cache_prefetch_inserts"]) - float(a["cache_prefetch_inserts"]))
        if inserts <= 0:
            return 0.0
        return 100.0 * min(1.0, hits / inserts)

    def resolve_latency(sessions: int, field: str):
        vals = []
        for r in range(4):
            profs = [p for p in per_rank[r].get("profiles", []) if p.get("waveA_m") == sessions]
            diffs = []
            for a, b in zip(profs[:-1], profs[1:]):
                if isinstance(a.get(field), (int, float)) and isinstance(b.get(field), (int, float)):
                    d = float(b[field]) - float(a[field])
                    if d >= 0:
                        diffs.append(d)
            if diffs:
                vals.append(statistics.median(diffs) / 1000.0 / max(1, sessions))
        return statistics.median(vals) if vals else None

    prefetch_precision_vals = [prefetch_precision_rank(r) for r in range(4)]
    prefetch_precision_vals = [v for v in prefetch_precision_vals if v is not None]
    s4_prefetch_precision = statistics.median(prefetch_precision_vals) if prefetch_precision_vals else None
    s4_resolve_total_ms = resolve_latency(4, "resolve_total_us")
    s4_resolve_dma_ms = resolve_latency(4, "resolve_dma_us")
    s4_resolve_lookup_ms = resolve_latency(4, "resolve_lookup_us")

    # Quality gate aggregation
    q_ok = True
    q_details = {}
    for r in range(4):
        q = per_rank[r].get("quality")
        if not q:
            q_ok = False
            q_details[r] = None
            errors.append(f"rank {r} missing quality trace")
            continue
        q_details[r] = q
        if not q.get("passed"):
            q_ok = False
            errors.append(f"rank {r} quality gate failed")
        if not (finite(q.get("ppl_delta_pct")) and finite(q.get("greedy_agreement_pct"))):
            q_ok = False
            errors.append(f"rank {r} non-finite quality metrics")
        if q.get("swapouts_delta") not in (None, 0):
            q_ok = False
            errors.append(f"rank {r} quality swapouts_delta={q.get('swapouts_delta')}")

    # Peak RAM and swap gates
    peak_ram_kb = {rank: per_rank[rank]["peak_rss_kb"] for rank in range(4)}
    max_peak_ram_kb = max(peak_ram_kb.values()) if peak_ram_kb else 0
    swap_deltas_vmstat = {rank: per_rank[rank]["swapouts_delta_vmstat"] for rank in range(4)}
    swap_deltas_window = {
        i: gate_result["swapouts_delta_window"].get(NODES[i]) for i in range(4)
    }
    kv_disk_flags = {rank: bool(per_rank[rank].get("kv_disk_ok")) for rank in range(4)}
    kv_disk_ok = all(kv_disk_flags.values())
    if not kv_disk_ok:
        errors.append(f"Tier-3 KV disk cache page file unavailable/missing: {kv_disk_flags}")
    # 6.00 GB/node ceiling applies only while the Tier-3 KV disk cache is working.
    ram_ok = max_peak_ram_kb <= PEAK_RAM_LIMIT_KB and kv_disk_ok
    swap_ok = all((d is None or d <= 0) for d in swap_deltas_vmstat.values()) and all(
        (d is None or d <= 0) for d in swap_deltas_window.values()
    )
    if not ram_ok:
        errors.append(f"peak RSS {max_peak_ram_kb} KB exceeds {PEAK_RAM_LIMIT_KB} KB (6.00 GB/node, requires KV disk cache)")
    if not swap_ok:
        errors.append(f"swapout delta positive: vmstat={swap_deltas_vmstat} window={swap_deltas_window}")

    # Profile breakdown (median last line per rank for S1 M=1 and S4 M=4)
    def profile_metric(rank: int, wave_m: int, field: str):
        profs = [p for p in per_rank[rank].get("profiles", []) if p.get("waveA_m") == wave_m]
        vals = [float(p[field]) for p in profs if isinstance(p.get(field), (int, float))]
        return statistics.median(vals) if vals else None

    def median_rank_metric(wave_m: int, field: str):
        vals = [profile_metric(r, wave_m, field) for r in range(4)]
        vals = [v for v in vals if v is not None]
        return statistics.median(vals) if vals else None

    s4_ring_collective = median_rank_metric(4, "ring_collective_us")
    s4_ring_poll_own = median_rank_metric(4, "ring_poll_own_us")
    s4_ring_poll_wait = median_rank_metric(4, "ring_poll_wait_us")
    s1_ring_collective = median_rank_metric(1, "ring_collective_us")
    s1_ring_poll_own = median_rank_metric(1, "ring_poll_own_us")
    s1_ring_poll_wait = median_rank_metric(1, "ring_poll_wait_us")

    def pct_wait(step_ms, a, b, c):
        if not finite(step_ms) or a is None:
            return None
        wait_us = (a or 0) + (b or 0) + (c or 0)
        return 100.0 * wait_us / (step_ms * 1000.0)

    s1_sync_wait_pct = pct_wait(s1_step_ms, s1_ring_collective, s1_ring_poll_own, s1_ring_poll_wait)
    s4_sync_wait_pct = pct_wait(s4_step_ms, s4_ring_collective, s4_ring_poll_own, s4_ring_poll_wait)

    # Bandwidth utilization from cache access counters + trunk bytes / decode time vs M2 100 GB/s.
    def bandwidth_util(rank: int, step_ms: float):
        profs = per_rank[rank].get("profiles", [])
        if len(profs) < 2 or not finite(step_ms):
            return None
        a, b = profs[0], profs[-1]
        counters = ["cache_t1_dynamic_hits", "cache_t2_hits", "cache_nvme_misses"]
        if not all(isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)) for k in counters):
            return None
        # Estimate per-step expert cache slice transfers + one trunk read per step.
        n_steps = max(1, len(profs) - 1)
        expert_events = sum(max(0.0, float(b[k]) - float(a[k])) for k in counters) / n_steps
        bytes_per_step = TRUNK_ALIGNED_BYTES + expert_events * HOBBIT_SLICE_BYTES
        gb_s = bytes_per_step / (step_ms / 1000.0) / 1e9
        return 100.0 * gb_s / M2_NODE_BANDWIDTH_GBS

    bw_s1_vals = [bandwidth_util(r, s1_step_ms) for r in range(4)]
    bw_s4_vals = [bandwidth_util(r, s4_step_ms) for r in range(4)]
    bw_s1 = statistics.median([v for v in bw_s1_vals if v is not None]) if any(v is not None for v in bw_s1_vals) else None
    bw_s4 = statistics.median([v for v in bw_s4_vals if v is not None]) if any(v is not None for v in bw_s4_vals) else None

    compute_pct_s4 = (100.0 - s4_sync_wait_pct) if s4_sync_wait_pct is not None else None
    compute_pct_s1 = (100.0 - s1_sync_wait_pct) if s1_sync_wait_pct is not None else None

    # Golden sequence values (for evaluator comparison)
    golden_outputs = {
        "seq_s1": per_rank[0].get("seq_s1"),
        "seq_s4": per_rank[0].get("seq_s4"),
        "distinct_seqs": per_rank[0].get("distinct", {}).get("seqs") if per_rank[0].get("distinct") else None,
    }
    return {
        "errors": errors,
        "s1_tok_s": s1,
        "s4_tok_s": s4,
        "prefill_tok_s": prefill,
        "s1_step_ms": s1_step_ms,
        "s4_step_ms": s4_step_ms,
        "s1_p50_ms": s1_p50_ms,
        "s1_p95_ms": s1_p95_ms,
        "s4_p50_ms": s4_p50_ms,
        "s4_p95_ms": s4_p95_ms,
        "s4_distinct_tok_s": s4_distinct_tok_s,
        "s4_distinct_step_ms": s4_distinct_step_ms,
        "tree_mtp_single_tok_s": tree1_tok_s,
        "tree_mtp_single_step_ms": tree1_step_ms,
        "tree_mtp_four_tok_s": tree4_tok_s,
        "tree_mtp_four_step_ms": tree4_step_ms,
        "cache_s1_hit_rate_pct": s1_hit_rate,
        "cache_s1_misses_per_token": s1_misses_per_token,
        "cache_s1_nvme_mb_per_token": s1_nvme_mb_per_token,
        "cache_s4_hit_rate_pct": s4_hit_rate,
        "cache_s4_misses_per_token": s4_misses_per_token,
        "cache_s4_nvme_mb_per_token": s4_nvme_mb_per_token,
        "cache_s4_prefetch_precision_pct": s4_prefetch_precision,
        "cache_s4_resolve_total_ms_per_token": s4_resolve_total_ms,
        "cache_s4_resolve_dma_ms_per_token": s4_resolve_dma_ms,
        "cache_s4_resolve_lookup_ms_per_token": s4_resolve_lookup_ms,
        "prefill_ms": safe_median([per_rank[r].get("prefill_ms") for r in range(4)]),
        "quality_passed": q_ok,
        "quality": q_details,
        "peak_ram_kb": peak_ram_kb,
        "max_peak_ram_kb": max_peak_ram_kb,
        "swapouts_delta_vmstat": swap_deltas_vmstat,
        "swapouts_delta_window": swap_deltas_window,
        "ram_ok": ram_ok,
        "kv_disk_ok": kv_disk_ok,
        "kv_disk_flags": kv_disk_flags,
        "peak_ram_limit_kb": PEAK_RAM_LIMIT_KB,
        "swap_ok": swap_ok,
        "profiles": {
            "s1_sync_wait_pct": s1_sync_wait_pct,
            "s4_sync_wait_pct": s4_sync_wait_pct,
            "s1_compute_pct": compute_pct_s1,
            "s4_compute_pct": compute_pct_s4,
            "s4_ring_collective_us": s4_ring_collective,
            "s4_ring_poll_own_us": s4_ring_poll_own,
            "s4_ring_poll_wait_us": s4_ring_poll_wait,
            "s1_ring_collective_us": s1_ring_collective,
            "s1_ring_poll_own_us": s1_ring_poll_own,
        },
        "bandwidth_util_pct_s1": bw_s1,
        "bandwidth_util_pct_s4": bw_s4,
        "bandwidth_util_pct": bw_s4,
        "golden_outputs": golden_outputs,
        "per_rank": {
            str(r): {k: v for k, v in per_rank[r].items() if k not in ("profiles", "k0_profiles", "traces", "log_tail")}
            for r in range(4)
        },
        "wall_seconds": gate_result["wall_seconds"],
        "timed_out": gate_result["timed_out"],
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()
    env_extra = {}
    for kv in args.env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env_extra[k] = v
    deploy_test_bundle()
    res = run_fixed_gate(args.tag, args.timeout, env_extra)
    parsed = parse_gate_metrics(res)
    print(json.dumps(parsed, indent=2, allow_nan=True))
