#!/usr/bin/env python3
"""DHT-09 — nightly orchestrator skeleton (DRY-RUN ONLY for now).

Coordinates the approved idle-window pipeline: pre-flight checks -> harvest ->
train -> eval -> morning report. Per wiki §9/§10 and IT audit §22-E:
  - runs ONLY inside the owner-approved idle window (default 01:00–07:00 local)
  - sentinel file: if present, aborts immediately (owner home / using TTDD)
  - pre-flight abort conditions: production active, nodes unreachable, disk low
  - dead-man's switch: if no morning report by 09:00, alert (hook stub)
  - morning report appends to the wiki §15 progress log

STATUS: SKELETON. --dry-run prints the plan and executes nothing. All cluster
touchpoints (ssh, harvest launch) are stubs marked TODO-NODES — they must not be
implemented or run until the owner frees the nodes.

Usage:
  python3 pipeline/orchestrate/orchestrator.py --dry-run
  python3 pipeline/orchestrate/orchestrator.py --dry-run --now 03:30
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, time as dtime
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[2]
SENTINEL = Path.home() / ".ttdd-in-use"          # owner-created when TTDD is needed
WINDOW_START = dtime(1, 0)                        # 01:00
WINDOW_END = dtime(7, 0)                         # 07:00
REPORT_DEADLINE = dtime(9, 0)                     # dead-man's switch
MIN_FREE_GB = 20                                  # pre-flight disk floor


def log(msg: str) -> None:
    print(f"[orchestrator {datetime.now().strftime('%H:%M:%S')}] {msg}")


def in_window(now: dtime) -> bool:
    return WINDOW_START <= now < WINDOW_END


def preflight(now: dtime) -> tuple[list[str], list[str]]:
    """Return (hard_abort_reasons, pending_notes). Empty hard list = OK to proceed.
    Pending notes are informational in --dry-run but hard aborts in a real run
    (safety interlock: the orchestrator may not run while probes are unimplemented).
    """
    hard: list[str] = []
    pending: list[str] = []
    if not in_window(now):
        hard.append(f"outside approved window {WINDOW_START.strftime('%H:%M')}–{WINDOW_END.strftime('%H:%M')} (now {now.strftime('%H:%M')})")
    if SENTINEL.exists():
        hard.append(f"sentinel present: {SENTINEL} (owner is using TTDD)")
    free_gb = shutil.disk_usage(LAB_ROOT).free / 2**30
    if free_gb < MIN_FREE_GB:
        hard.append(f"low disk: {free_gb:.1f} GiB free < {MIN_FREE_GB} GiB floor")
    # TODO-NODES: production-activity probe (curl the node1 /v1/models endpoint;
    # address lives in run/cluster.env on the nodes, not in this repo)
    # and node reachability (ssh node1..4) go here — DO NOT implement until nodes freed.
    pending.append("TODO-NODES: production-activity + node-reachability probes not yet implemented (nodes busy)")
    return hard, pending


def plan_steps() -> list[dict]:
    """The nightly pipeline plan. Each step maps to a DHT task."""
    return [
        {"step": 1, "task": "DHT-25", "action": "secrets/PII scan of new shards",
         "cmd": ["python3", "tools/scan_secrets.py", "data/shards", "--fail-on-findings"]},
        {"step": 2, "task": "DHT-14", "action": "exclusion-list check of new shards",
         "cmd": ["python3", "eval/exclusion_list.py", "check", "--list", "eval/exclusion_list.json", "--shards", "data/shards/*.jsonl"]},
        {"step": 3, "task": "DHT-05/06", "action": "TODO-NODES: light 1-tap harvest on cluster (stub — nodes busy)",
         "cmd": None},
        {"step": 4, "task": "DHT-10..12", "action": "corpus prep: dedup + shard + tokenize (Tekken pending — tokenizer on nodes)",
         "cmd": ["python3", "pipeline/harvest/extract_corpus.py", "--input", "data/raw", "--out", "data/shards"]},
        {"step": 5, "task": "DHT-07", "action": "train head (checkpoint/resume every 10 min)",
         "cmd": ["./.venv/bin/python", "pipeline/train/train_head.py", "--data", "data/shards/*.jsonl", "--out", "reports/nightly"]},
        {"step": 6, "task": "DHT-04", "action": "offline proxy eval vs captured argmax",
         "cmd": ["python3", "eval/proxy_compare.py", "--draft", "reports/nightly/draft.jsonl", "--target", "data/shards/*.jsonl"]},
        {"step": 7, "task": "DHT-26", "action": "validate re-packed artifact (if repack ran)",
         "cmd": ["python3", "tools/validate_artifact.py", "reports/nightly/head.safetensors"]},
        {"step": 8, "task": "§22-D", "action": "nightly backup of data, reports, eval sets & node1 capture artifacts",
         "cmd": ["./tools/backup.sh", "--pull-node1"]},
        {"step": 9, "task": "§22-E", "action": "morning report -> append wiki §15 progress log",
         "cmd": None},
    ]


def morning_report(results: list[dict]) -> str:
    lines = ["| Date | Nights run | Tokens | Train loss | Val loss | Proxy agree. | p | E[A] | Spend | Notes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines.append(f"| {datetime.now().date()} | 1 | see metrics.json | see metrics.json | — | see proxy report | pending DHT-04 | pending | $0 | auto-generated by orchestrator |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="print plan, execute nothing (REQUIRED until nodes freed)")
    ap.add_argument("--now", help="override current time HH:MM (for window testing)")
    args = ap.parse_args()

    now = datetime.strptime(args.now, "%H:%M").time() if args.now else datetime.now().time()
    log(f"dry_run={args.dry_run} now={now.strftime('%H:%M')} window={WINDOW_START.strftime('%H:%M')}–{WINDOW_END.strftime('%H:%M')}")

    hard, pending = preflight(now)
    if hard or (pending and not args.dry_run):
        log("PRE-FLIGHT ABORT:")
        for r in hard + ([] if args.dry_run else pending):
            log(f"  - {r}")
        return 1
    for n in pending:
        log(f"pending (dry-run note, hard abort in real run): {n}")

    log("pre-flight OK")
    for s in plan_steps():
        cmd = " ".join(s["cmd"]) if s["cmd"] else "(stub — no command yet)"
        log(f"step {s['step']} [{s['task']}] {s['action']}\n    $ {cmd}")
        if not args.dry_run and s["cmd"]:
            log("    EXECUTING (not dry-run)!")
            rc = subprocess.run(s["cmd"], cwd=LAB_ROOT).returncode
            log(f"    exit={rc}")
            if rc != 0:
                log("ABORT: step failed")
                return rc
    if args.dry_run:
        log("dry-run complete — nothing executed")
        log("dead-man's switch: if no §15 entry by 09:00, owner alert hook fires (stub: TODO gmail integration)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
