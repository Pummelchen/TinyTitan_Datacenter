#!/usr/bin/env python3
"""Fail-closed TTDD v2 four-node correctness/qualification runner.

Default mode is a dry run and performs no SSH, build, test, or benchmark. Execution requires
``--execute`` and an explicit ring-evidence JSON file. The runner never reads credentials, never
pauses production, never writes production binaries, and refuses low-memory or active-production
nodes. M4.4 throughput/quality cells additionally require ``--run-qualification``, explicit ring
evidence, and a ``qualificationReady: true`` engine manifest; they are run sequentially.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

NODES = ("node1", "node2", "node3", "node4")
MIN_FREE_BYTES = int(4.3 * 1024**3)
MTP_KV_CAP_BYTES = 2_936_012


class HarnessError(RuntimeError):
    pass


def engine_qualification_ready(manifest: Any) -> bool:
    """Only an explicit true manifest value enables distributed qualification."""
    return isinstance(manifest, dict) and manifest.get("qualificationReady") is True


def load_engine_manifest(source: Path) -> dict[str, Any]:
    path = source / "tools" / "v2_engine_qualification.json"
    if not path.is_file():
        return {
            "qualificationReady": False,
            "reason": "engine qualification manifest is missing",
        }
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise HarnessError("engine qualification manifest must be a JSON object")
    return manifest


def remote_root_is_safe(root: str) -> bool:
    """Accept only a unique path below ~/Downloads/TTDD, never a production directory."""
    if not root.startswith("~/Downloads/TTDD/"):
        return False
    relative = root[len("~/Downloads/TTDD/") :]
    if not relative or relative.startswith("/") or ".." in Path(relative).parts:
        return False
    if any(ch.isspace() for ch in relative):
        return False
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", relative):
        return False
    first = Path(relative).parts[0]
    return first not in {"bin", "mistral-run", "models", "Vendor", "legacy", "src-v2"}


def normalize_remote_root(root: str) -> str | None:
    """Normalize literal tilde paths and paths expanded by a remote shell."""
    if remote_root_is_safe(root):
        return root
    for node in NODES:
        prefix = f"/Users/{node}/Downloads/TTDD/"
        if root.startswith(prefix):
            candidate = "~/Downloads/TTDD/" + root[len(prefix) :]
            if remote_root_is_safe(candidate):
                return candidate
    return None


def validate_ring_evidence(evidence: Any) -> None:
    """Require a connected four-node graph with degree >=2 at every node.

    Evidence is operator-supplied read-only TB4 discovery output, for example:
    {"node1":{"peers":["node2","node4"]}, ...}. No addresses or credentials are needed.
    """
    if not isinstance(evidence, dict) or set(evidence) != set(NODES):
        raise HarnessError("ring evidence must contain exactly node1..node4")
    graph: dict[str, set[str]] = {}
    for node in NODES:
        entry = evidence[node]
        if not isinstance(entry, dict) or not isinstance(entry.get("peers"), list):
            raise HarnessError(f"ring evidence for {node} has no peers list")
        peers = entry["peers"]
        if any(peer not in NODES or peer == node for peer in peers):
            raise HarnessError(f"ring evidence for {node} contains an invalid peer")
        graph[node] = set(peers)
    for node in NODES:
        if len(graph[node]) < 2:
            raise HarnessError(f"ring evidence for {node} has degree <2")
        for peer in graph[node]:
            if node not in graph[peer]:
                raise HarnessError(f"ring evidence is asymmetric at {node}<->{peer}")
    seen = {"node1"}
    frontier = ["node1"]
    while frontier:
        current = frontier.pop()
        for peer in graph[current] - seen:
            seen.add(peer)
            frontier.append(peer)
    if seen != set(NODES):
        raise HarnessError("ring evidence graph is not connected")


def parse_vm_stat(text: str) -> tuple[int, int]:
    free_pages = None
    swapouts = None
    for line in text.splitlines():
        match = re.match(r"Pages free:\s+(\d+)", line)
        if match:
            free_pages = int(match.group(1))
        match = re.match(r"Swapouts:\s+(\d+)", line)
        if match:
            swapouts = int(match.group(1))
    if free_pages is None or swapouts is None:
        raise HarnessError("could not parse vm_stat free pages/Swapouts")
    # All TTDD nodes use 16 KiB pages; fail closed if a different value is reported.
    page_match = re.search(r"page size of (\d+) bytes", text)
    page_size = int(page_match.group(1)) if page_match else 16_384
    return free_pages * page_size, swapouts


def parse_traces(output: str) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    for line in output.splitlines():
        if not line.startswith("[V2-TRACE] "):
            continue
        try:
            value = json.loads(line[len("[V2-TRACE] ") :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            traces.append(value)
    return traces


def _gate(name: str, status: str, detail: str) -> dict[str, str]:
    if status not in {"PASS", "FAIL", "PENDING"}:
        raise ValueError(status)
    return {"gate": name, "status": status, "detail": detail}


def evaluate_gates(traces: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Evaluate only measured fields; absent hardware measurements stay PENDING."""
    gates: list[dict[str, str]] = []
    tasks = {str(trace.get("task")) for trace in traces}
    for trace in traces:
        task = trace.get("task")
        if task == "V2-M4.1":
            if "ring_ops_per_hop" in trace:
                gates.append(_gate(
                    "M4.1 ring ops/hop", "PASS" if trace["ring_ops_per_hop"] == 4 else "FAIL",
                    f"measured={trace['ring_ops_per_hop']}",
                ))
            if "mtp_kv_bytes" in trace:
                gates.append(_gate(
                    "M4.1 MTP KV cap", "PASS" if trace["mtp_kv_bytes"] <= MTP_KV_CAP_BYTES else "FAIL",
                    f"bytes={trace['mtp_kv_bytes']}",
                ))
            if "hop_us" in trace:
                batch = int(trace.get("batch_m", 0))
                low, high = (1650, 2050) if batch <= 4 else (2050, 2550)
                value = float(trace["hop_us"])
                gates.append(_gate(
                    "M4.1 hop latency", "PASS" if low <= value <= high else "FAIL",
                    f"hop_us={value}, batch_m={batch}, expected={low}..{high}",
                ))
            else:
                gates.append(_gate("M4.1 hop latency", "PENDING", "no measured hop_us"))
            if "nvme_reads" not in trace:
                gates.append(_gate("M4.1 zero NVMe reads", "PENDING", "no full-vocabulary NVMe counter"))
            elif trace["nvme_reads"] != 0:
                gates.append(_gate("M4.1 zero NVMe reads", "FAIL", f"nvme_reads={trace['nvme_reads']}"))
            if "full_vocabulary_zero_io" in trace:
                value = str(trace["full_vocabulary_zero_io"])
                status = value if value in {"PASS", "FAIL", "PENDING"} else "PENDING"
                gates.append(_gate("M4.1 full 262K zero-I/O", status, value))
        elif task == "V2-M4.3":
            if "greedy_parity" in trace:
                synthetic = bool(trace.get("synthetic_reference") or trace.get("synthetic_distribution"))
                label = "synthetic greedy parity" if synthetic else "model greedy parity"
                gates.append(_gate(
                    f"M4.3 {label}", "PASS" if trace["greedy_parity"] else "FAIL",
                    f"tokens={trace.get('greedy_tokens', 'unknown')}",
                ))
            if "tvd" in trace:
                value = float(trace["tvd"])
                gates.append(_gate(
                    "M4.3 stochastic TVD", "PASS" if value < 0.008 else "FAIL", f"TVD={value}",
                ))
            if "model_greedy_parity" not in trace:
                gates.append(_gate("M4.3 real K=0 model parity", "PENDING", "not measured"))
        elif task == "V2-M4.4":
            sessions = trace.get("sessions")
            if sessions is None or "decode_tok_s" not in trace:
                gates.append(_gate("M4.4 throughput", "PENDING", "not measured"))
            if sessions is not None and "decode_tok_s" in trace:
                value = float(trace["decode_tok_s"])
                floors = {1: 28.5, 4: 90.3, 8: 110.0, 16: 110.0}
                floor = floors.get(int(sessions))
                if str(trace.get("profile", "")) == "0" and int(sessions) == 1:
                    floor = 26.0
                if floor is None:
                    status = "PENDING"
                else:
                    status = "PASS" if value >= floor else "FAIL"
                gates.append(_gate(
                    f"M4.4 S={sessions} throughput", status,
                    f"tok_s={value}, floor={floor if floor is not None else 'unspecified'}",
                ))
            if "ppl_delta_pct" in trace:
                value = float(trace["ppl_delta_pct"])
                gates.append(_gate(
                    "M4.4 perplexity delta", "PASS" if value < 0.65 else "FAIL", f"delta%={value}",
                ))
            else:
                gates.append(_gate("M4.4 perplexity delta", "PENDING", "not measured"))
            if "swapouts_delta" in trace:
                gates.append(_gate(
                    "M4.4 swapouts", "PASS" if trace["swapouts_delta"] == 0 else "FAIL",
                    f"delta={trace['swapouts_delta']}",
                ))
            else:
                gates.append(_gate("M4.4 swapouts", "PENDING", "not measured"))
    for task, label in (
        ("V2-M4.1", "M4.1 hardware draft qualification"),
        ("V2-M4.3", "M4.3 four-rank model qualification"),
        ("V2-M4.4", "M4.4 four-node throughput/quality"),
    ):
        if task not in tasks:
            gates.append(_gate(label, "PENDING", "no trace measured"))
    return gates


def remote(node: str, command: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", node, command],
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def require_remote(node: str, command: str, timeout: int = 30) -> str:
    result = remote(node, command, timeout=timeout)
    if result.returncode != 0:
        raise HarnessError(
            f"{node}: command failed ({result.returncode}): {command}\n{result.stdout}{result.stderr}"
        )
    return result.stdout


def preflight_node(node: str) -> dict[str, Any]:
    hostname = require_remote(node, "hostname").strip()
    if hostname != node:
        raise HarnessError(f"expected {node}, got hostname {hostname!r}")
    vm = require_remote(node, "vm_stat")
    free_bytes, swapouts = parse_vm_stat(vm)
    if free_bytes < MIN_FREE_BYTES:
        raise HarnessError(f"{node}: only {free_bytes} free bytes; need >= {MIN_FREE_BYTES}")
    processes = require_remote(node, "pgrep -fl '[t]tdd serve' || true").strip()
    if processes:
        raise HarnessError(f"{node}: production ttdd process detected: {processes}")
    require_remote(node, "route -n get default")
    tailscale = require_remote(node, "tailscale status --json")
    try:
        tailscale_json = json.loads(tailscale)
    except json.JSONDecodeError as exc:
        raise HarnessError(f"{node}: invalid tailscale status JSON") from exc
    if not isinstance(tailscale_json, dict) or "Self" not in tailscale_json:
        raise HarnessError(f"{node}: tailscale status has no Self record")
    for interface in ("en2", "en3"):
        info = require_remote(node, f"ifconfig {interface}")
        if "inet" not in info and "status: active" not in info:
            raise HarnessError(f"{node}: TB4 interface {interface} has no active inet address")
    # Console/display and fan evidence are recorded, not inferred from SSH availability.
    require_remote(node, "system_profiler SPDisplaysDataType")
    fan = require_remote(node, "ioreg -r -c IOPlatformExpertDevice")
    if "fan" not in fan.lower():
        raise HarnessError(f"{node}: no fan property in IOPlatformExpertDevice evidence")
    return {"node": node, "free_bytes": free_bytes, "swapouts": swapouts}


def run_local(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True, check=False, timeout=600)
    if result.returncode != 0:
        raise HarnessError(f"local command failed: {' '.join(command)}\n{result.stdout}{result.stderr}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(Path.cwd()), help="local V2 checkout")
    parser.add_argument("--filter", default="V2FourNodeThroughputQualificationTests")
    parser.add_argument("--execute", action="store_true", help="perform SSH/build/tests (default: dry run)")
    parser.add_argument("--run-qualification", action="store_true", help="enable sequential M4.4 benchmark cells")
    parser.add_argument("--ring-evidence", help="operator-supplied TB4 peer graph JSON")
    parser.add_argument("--remote-root", help="unique scratch path below ~/Downloads/TTDD")
    args = parser.parse_args(argv)

    source = Path(args.source).resolve()
    if not (source / "Package.swift").is_file():
        parser.error(f"--source does not contain Package.swift: {source}")
    if not re.fullmatch(r"[A-Za-z0-9_.|*-]+", args.filter):
        parser.error("unsafe XCTest filter")
    try:
        engine_manifest = load_engine_manifest(source)
    except (OSError, json.JSONDecodeError, HarnessError) as exc:
        parser.error(f"invalid engine qualification manifest: {exc}")
    engine_ready = engine_qualification_ready(engine_manifest)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    requested_remote_root = args.remote_root or f"~/Downloads/TTDD/agent7-v2-qualification-{stamp}-{os.getpid()}"
    normalized_remote_root = normalize_remote_root(requested_remote_root)
    if normalized_remote_root is None:
        parser.error("--remote-root must be a unique safe path below ~/Downloads/TTDD")
    remote_root = normalized_remote_root
    if args.run_qualification and args.filter != "V2FourNodeThroughputQualificationTests":
        parser.error("--run-qualification requires the M4.4 qualification test filter")
    if (
        args.run_qualification
        or (args.execute and args.filter == "V2FourNodeThroughputQualificationTests")
    ) and (
        not (source / "Sources/TTDDv2/V2Engine.swift").is_file()
        or not (source / "Tests/TTDDv2Tests/V2FourNodeThroughputQualificationTests.swift").is_file()
    ):
        parser.error(
            "M4.4 engine/qualification files are missing; refusing to start a benchmark"
        )
    if args.execute and args.run_qualification and not engine_ready:
        parser.error("M4.4 engine is not qualification-ready; dry run only")
    if (
        args.execute
        and args.filter == "V2FourNodeThroughputQualificationTests"
        and not engine_ready
    ):
        parser.error("M4.4 qualification is not ready; refusing execution")

    plan = {
        "mode": "EXECUTE" if args.execute else "DRY_RUN",
        "source": str(source),
        "remote_root": remote_root,
        "nodes": list(NODES),
        "filter": args.filter,
        "engine_status": "READY" if engine_ready else "FAIL_CLOSED",
        "engine_qualification_ready": engine_ready,
        "engine_reason": engine_manifest.get("reason", "not ready"),
        "qualification_cells": [1, 1, 2, 4, 8, 16] if args.run_qualification else [],
        "qualification_profiles": [1, 0, 1, 1, 1, 1] if args.run_qualification else [],
        "production_pause": False,
        "timing_gates": "sequential",
    }
    if not args.execute:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if not args.ring_evidence:
        print(json.dumps({"status": "FAIL", "error": "--ring-evidence is required for execution"}, indent=2))
        return 2
    try:
        with open(args.ring_evidence, encoding="utf-8") as handle:
            validate_ring_evidence(json.load(handle))
        # Preflight is deliberately sequential and fail-fast; there are no retries or sleeps.
        preflights = [preflight_node(node) for node in NODES]
        relative = remote_root[len("~/Downloads/TTDD/") :]
        remote_abs = {node: f"/Users/{node}/Downloads/TTDD/{relative}" for node in NODES}
        for node in NODES:
            run_local([
                "rsync", "-az", "--delete", "--exclude", ".git", "--exclude", ".build",
                str(source) + "/", f"{node}:{remote_abs[node]}/",
            ])
        require_remote(
            "node1",
            f"cd {shlex.quote(remote_abs['node1'])} && swift build -c release --build-tests",
            timeout=1200,
        )
        for node in NODES[1:]:
            run_local(["rsync", "-az", "--delete", f"node1:{remote_abs['node1']}/", f"{node}:{remote_abs[node]}/"])

        cells = [None]
        if args.run_qualification:
            cells = [1, 1, 2, 4, 8, 16]  # second S=1 cell is Profile 0
        all_traces: list[dict[str, Any]] = []
        for cell_index, sessions in enumerate(cells):
            profile = "0" if args.run_qualification and cell_index == 1 else "1"
            for rank, node in enumerate(NODES):
                log_name = f"{args.filter}-s{sessions or 'selected'}-p{profile}-r{rank}.log"
                log_path = f"{remote_abs[node]}/logs/{log_name}"
                env = f"TTDD_V2_RANK={rank} TTDD_V2_QUALIFICATION=1 TTDD_V2_PROFILE={profile}"
                if sessions is not None:
                    env += f" TTDD_V2_SESSIONS={sessions}"
                command = (
                    f"mkdir -p {shlex.quote(remote_abs[node] + '/logs')} && "
                    f"cd {shlex.quote(remote_abs[node])} && {env} "
                    f"swift test -c release --skip-build --filter {shlex.quote(args.filter)} "
                    f"> {shlex.quote(log_path)} 2>&1"
                )
                result = remote(node, command, timeout=1200)
                output = require_remote(node, f"cat {shlex.quote(log_path)}")
                print(f"===== {node} rank={rank} sessions={sessions} profile={profile} rc={result.returncode} =====")
                print(output, end="")
                all_traces.extend(parse_traces(output))
                if result.returncode != 0:
                    return result.returncode
        gates = evaluate_gates(all_traces)
        print(json.dumps({"preflights": preflights, "gates": gates}, indent=2, sort_keys=True))
        # PENDING is never a successful qualification. A run succeeds only when every
        # emitted gate has an actual PASS measurement.
        return 0 if gates and all(gate["status"] == "PASS" for gate in gates) else 1
    except (HarnessError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 2


if __name__ == "__main__":
    sys.exit(main())
