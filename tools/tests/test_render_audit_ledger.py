#!/usr/bin/env python3
"""Unit tests for tools/render_audit_ledger.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


SCRIPT = Path(__file__).resolve().parents[1] / "render_audit_ledger.py"
spec = importlib.util.spec_from_file_location("render_audit_ledger", SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError("failed to load render_audit_ledger.py")
ledger_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger_mod)


def _sample_task(
    task_id: str = "0001",
    severity: str = "S0",
    status: str = "OPEN",
    blocked_reason: str = "",
) -> dict[str, str]:
    return {
        "id": task_id,
        "severity": severity,
        "tier": "A",
        "project": "TTDD",
        "file:line": "Sources/TB4NetC/TB4NetMessageChannel.c:2400",
        "title": "Fix header_length + payload_length overflow",
        "category": "L4-security/memory-safety",
        "status": status,
        "host": "node1",
        "discovered-by": "manual-L3/L4",
        "evidence-before": "unchecked size_t addition before malloc",
        "fix-summary": "",
        "evidence-after": "",
        "commit": "",
        "blocked-reason": blocked_reason,
    }


class RenderAuditLedgerTests(unittest.TestCase):
    def test_valid_ledger_renders_and_checks_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            json_path = tmp_dir / "ledger.json"
            md_path = tmp_dir / "ledger.md"
            payload = {
                "branch": "audit/2026-12-13",
                "baseline_commit": "1313b0807a9062e0857612dc56d6a5f7bb62fa5a",
                "primary_host": "node1",
                "verification_host": "node2",
                "milestone_non_terminal_counts": [2, 1, 0],
                "tasks": [
                    _sample_task("0001", "S0", "DONE"),
                    _sample_task(
                        "0002",
                        "S1",
                        "BLOCKED",
                        "Owner: Andre Borchert; Reason: frozen legacy archive; Tried: verified root has 0 CVEs; Options: (1) archive waiver (2) bump legacy lockfile",
                    ),
                ],
            }
            json_path.write_text(ledger_mod.json.dumps(payload), encoding="utf-8")
            if ledger_mod.main(["--json", str(json_path), "--md", str(md_path)]) != 0:
                self.fail("render_audit_ledger write returned non-zero")
            if ledger_mod.main(["--json", str(json_path), "--md", str(md_path), "--check"]) != 0:
                self.fail("render_audit_ledger --check returned non-zero")

    def test_blocked_without_owner_or_options_is_rejected(self) -> None:
        payload = {"tasks": [_sample_task("0001", "S1", "BLOCKED", "missing metadata")]}
        with check.raises(ledger_mod.LedgerValidationError):
            ledger_mod.validate_ledger(payload)

    def test_non_decreasing_milestone_open_counts_are_rejected(self) -> None:
        payload = {
            "milestone_non_terminal_counts": [3, 3],
            "tasks": [_sample_task("0001", "S0", "OPEN")],
        }
        with check.raises(ledger_mod.LedgerValidationError):
            ledger_mod.validate_ledger(payload)


if __name__ == "__main__":
    unittest.main()
