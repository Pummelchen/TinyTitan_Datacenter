#!/usr/bin/env python3
"""Validate AUDIT/ledger.json and deterministically render AUDIT/ledger.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REQUIRED_FIELDS = (
    "id",
    "severity",
    "tier",
    "project",
    "file:line",
    "title",
    "category",
    "status",
    "host",
    "discovered-by",
    "evidence-before",
    "fix-summary",
    "evidence-after",
    "commit",
    "blocked-reason",
)

VALID_SEVERITIES = {"S0", "S1", "S2", "S3"}
VALID_TIERS = {"A", "B", "C"}
VALID_STATUSES = {
    "OPEN",
    "START",
    "PROGRESS",
    "TEST",
    "AUDIT",
    "SWEPT",
    "DONE",
    "BLOCKED",
}
TERMINAL_STATUSES = {"DONE", "BLOCKED"}


class LedgerValidationError(ValueError):
    """Raised when AUDIT/ledger.json violates §8 invariants."""


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")


def validate_ledger(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise LedgerValidationError("top-level JSON value must be an object")
    tasks = payload.get("tasks")
    if not isinstance(tasks, list):
        raise LedgerValidationError("'tasks' must be a list")

    seen_ids: set[str] = set()
    for idx, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise LedgerValidationError(f"task[{idx}] must be an object")
        missing = [field for field in REQUIRED_FIELDS if field not in task]
        if missing:
            raise LedgerValidationError(f"task[{idx}] missing required fields: {missing}")
        task_id = str(task["id"])
        if not task_id.isdigit() or len(task_id) != 4:
            raise LedgerValidationError(f"task[{idx}] id {task_id!r} must be a 4-digit string")
        if task_id in seen_ids:
            raise LedgerValidationError(f"duplicate task id {task_id}")
        seen_ids.add(task_id)

        severity = task["severity"]
        if severity not in VALID_SEVERITIES:
            raise LedgerValidationError(f"task {task_id} invalid severity {severity!r}")

        tier = task["tier"]
        if tier not in VALID_TIERS:
            raise LedgerValidationError(f"task {task_id} invalid tier {tier!r}")

        status = task["status"]
        if status not in VALID_STATUSES:
            raise LedgerValidationError(f"task {task_id} invalid status {status!r}")

        if status == "BLOCKED":
            reason = str(task["blocked-reason"]).strip()
            if not reason or "owner:" not in reason.lower() or "options:" not in reason.lower():
                raise LedgerValidationError(
                    f"task {task_id} is BLOCKED without required 'owner:' and 'options:' in blocked-reason"
                )

    history = payload.get("milestone_non_terminal_counts", [])
    if not isinstance(history, list):
        raise LedgerValidationError("'milestone_non_terminal_counts' must be a list")
    for prev, curr in zip(history, history[1:], strict=False):
        if not isinstance(prev, int) or not isinstance(curr, int):
            raise LedgerValidationError("milestone_non_terminal_counts entries must be ints")
        if curr >= prev and prev > 0:
            raise LedgerValidationError(
                f"closure invariant violated in milestone_non_terminal_counts: {curr} >= {prev}"
            )
    return tasks


def counts(tasks: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    total = len(tasks)
    done = sum(1 for t in tasks if t["status"] == "DONE")
    blocked = sum(1 for t in tasks if t["status"] == "BLOCKED")
    open_count = sum(1 for t in tasks if t["status"] not in TERMINAL_STATUSES)
    return total, done, open_count, blocked


def render_markdown(payload: dict[str, Any], tasks: list[dict[str, Any]]) -> str:
    total, done, open_count, blocked = counts(tasks)
    by_sev: dict[str, dict[str, int]] = {
        sev: {"total": 0, "done": 0, "open": 0, "blocked": 0} for sev in ("S0", "S1", "S2", "S3")
    }
    for task in tasks:
        bucket = by_sev[task["severity"]]
        bucket["total"] += 1
        st = task["status"]
        if st == "DONE":
            bucket["done"] += 1
        elif st == "BLOCKED":
            bucket["blocked"] += 1
        else:
            bucket["open"] += 1

    lines: list[str] = [
        "# TTDD Pre-Production Audit Ledger",
        "",
        "Single source of truth generated deterministically from `AUDIT/ledger.json` via `tools/render_audit_ledger.py`.",
        "",
        f"- **Branch:** `{payload.get('branch', 'audit/2026-12-13')}`",
        f"- **Baseline Commit:** `{payload.get('baseline_commit', '1313b0807a9062e0857612dc56d6a5f7bb62fa5a')}`",
        f"- **Primary Host:** `{payload.get('primary_host', 'node1')}`",
        f"- **Independent Verification Host:** `{payload.get('verification_host', 'node2')}`",
        f"- **Totals:** `total:{total} | done:{done} | open:{open_count} | blocked:{blocked}`",
        "",
        "## Severity Summary",
        "",
        "| Severity | Total | Done | Open | Blocked |",
        "|---|---:|---:|---:|---:|",
    ]
    for sev in ("S0", "S1", "S2", "S3"):
        b = by_sev[sev]
        lines.append(f"| {sev} | {b['total']} | {b['done']} | {b['open']} | {b['blocked']} |")

    rollback_log = payload.get("destructive_command_log", [])
    if rollback_log:
        lines.extend(
            [
                "",
                "## Command & Rollback Log (§0)",
                "",
                "| Timestamp / Phase | Exact Command | Exact Rollback |",
                "|---|---|---|",
            ]
        )
        for entry in rollback_log:
            lines.append(
                f"| {_escape_md(str(entry.get('phase', '')))} "
                f"| `{_escape_md(str(entry.get('command', '')))}` "
                f"| `{_escape_md(str(entry.get('rollback', '')))}` |"
            )

    lines.extend(
        [
            "",
            "## Tasks",
            "",
            "| " + " | ".join(REQUIRED_FIELDS) + " |",
            "|" + "|".join(["---"] * len(REQUIRED_FIELDS)) + "|",
        ]
    )
    for task in tasks:
        row = " | ".join(_escape_md(str(task[field])) for field in REQUIRED_FIELDS)
        lines.append(f"| {row} |")
    lines.append("")
    return "\n".join(lines)


def format_report_line(
    tasks: list[dict[str, Any]],
    focus_id: str | None = None,
    new_count: int = 0,
) -> str:
    total, done, open_count, blocked = counts(tasks)
    if not tasks:
        return "[#0000 0/0 | done:0 open:0 blocked:0 new:0] BASELINE — Phase A initialized"
    selected: dict[str, Any] | None = None
    if focus_id is not None:
        for idx, task in enumerate(tasks, start=1):
            if task["id"] == focus_id:
                selected = {"index": idx, "task": task}
                break
        if selected is None:
            raise LedgerValidationError(f"focus id {focus_id!r} not found in ledger")
    else:
        selected = {"index": len(tasks), "task": tasks[-1]}
    t = selected["task"]
    n = selected["index"]
    return (
        f"[#{t['id']} {n}/{total} | done:{done} open:{open_count} blocked:{blocked} new:{new_count}] "
        f"{t['status']} — {t['title']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("AUDIT/ledger.json"),
        help="Path to AUDIT/ledger.json",
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=Path("AUDIT/ledger.md"),
        help="Path to generated AUDIT/ledger.md",
    )
    parser.add_argument(
        "--focus-id",
        default=None,
        help="Optional 4-digit task ID for §13 status line output",
    )
    parser.add_argument(
        "--new",
        type=int,
        default=0,
        help="Number of newly discovered tasks since last report",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify AUDIT/ledger.md matches AUDIT/ledger.json without writing",
    )
    args = parser.parse_args(argv)

    payload = json.loads(args.json.read_text(encoding="utf-8"))
    tasks = validate_ledger(payload)
    rendered = render_markdown(payload, tasks)

    if args.check:
        existing = args.md.read_text(encoding="utf-8") if args.md.exists() else ""
        if existing != rendered:
            sys.stderr.write("AUDIT/ledger.md is out of sync with AUDIT/ledger.json\n")
            return 1
    else:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(rendered, encoding="utf-8")

    sys.stdout.write(format_report_line(tasks, focus_id=args.focus_id, new_count=args.new) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
