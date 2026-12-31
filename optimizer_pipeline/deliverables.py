#!/usr/bin/env python3
"""Continuously refreshed deliverables under optimized_output/."""
from __future__ import annotations

import difflib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import state

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
OUT_DIR = REPO_ROOT / "optimized_output"
DROP_IN_DIR = OUT_DIR / "drop_in_files"
PATCH_DIR = OUT_DIR / "patches"
LEADERBOARD = OUT_DIR / "LEADERBOARD.md"
PATCH_PATH = PATCH_DIR / "apply_all_winners.patch"


def _throughput(metrics: Optional[Dict[str, Any]], default_ms: Optional[float] = None) -> str:
    if metrics:
        gbps = [float(w.get("gbps") or 0.0) for w in (metrics.get("workloads") or []) if isinstance(w, dict) and w.get("gbps") is not None]
        gbps = [g for g in gbps if g > 0]
        if gbps:
            return f"{sum(gbps) / len(gbps):.2f} GB/s"
        ms = float(metrics.get("mean_ms") or 0.0)
        if ms > 0:
            return f"{1000.0 / ms:.1f} calls/s"
    if default_ms and default_ms > 0:
        return f"{1000.0 / float(default_ms):.1f} calls/s"
    return "n/a"


def _best_artifact(target_id: str) -> Dict[str, Any]:
    task_dir = PIPELINE_DIR / "tasks" / target_id
    p = task_dir / "best.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def refresh_deliverables() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DROP_IN_DIR.mkdir(parents=True, exist_ok=True)
    PATCH_DIR.mkdir(parents=True, exist_ok=True)

    targets = state.get_targets()
    rows: List[str] = []
    winners_by_source: Dict[str, Dict[str, Any]] = {}

    for t in targets:
        tid = t["target_id"]
        meta_path = PIPELINE_DIR / "tasks" / tid / "meta.json"
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            meta = {}
        baseline_metrics = {}
        try:
            baseline_metrics = json.loads(t.get("baseline_json") or "{}")
        except Exception:
            baseline_metrics = meta.get("baseline_metrics") or {}
        base_ms = float(t.get("baseline_ms") or meta.get("baseline_ms") or 0.0)
        best = _best_artifact(tid)
        best_metrics = best.get("metrics") or {}
        if not best_metrics and t.get("best_metrics_json"):
            try:
                best_metrics = json.loads(t["best_metrics_json"])
            except Exception:
                best_metrics = {}
        best_ms = float(t.get("best_ms") or (best_metrics.get("mean_ms") if best_metrics else 0.0) or 0.0)
        best_sp = float(t.get("best_speedup") or (best.get("speedup") if best else 0.0) or 0.0)
        status = str(t.get("status") or "QUEUED")
        engine = str(t.get("best_engine") or (best.get("engine") if best else "") or "-")
        cycle = t.get("best_cycle") if t.get("best_cycle") is not None else best.get("cycle")
        winner_label = f"{engine} / cycle {cycle}" if engine and engine != "-" and cycle is not None else (engine or "-")
        max_err = t.get("max_abs_err")
        if max_err is None and best:
            max_err = best.get("max_abs_err")
        err_txt = f"{float(max_err):.3g}" if isinstance(max_err, (int, float)) else "n/a"
        src = str(t.get("source_path") or meta.get("source_rel") or "")
        fn = str(t.get("function_name") or meta.get("function_name") or "")
        base_tp = _throughput(baseline_metrics, base_ms)
        best_tp = _throughput(best_metrics, best_ms) if best_ms > 0 else "n/a"
        speed_txt = f"{best_sp:.3f}x" if best_sp > 0 else "-"
        rows.append(
            f"| `{src}` / `{fn}` | {tid} | {base_ms:.6f} ms | {base_tp} | "
            f"{(f'{best_ms:.6f} ms' if best_ms > 0 else '-')} | {best_tp} | {speed_txt} | {err_txt} | {winner_label} | {status} |"
        )

        best_source_path = best.get("source_path") or t.get("best_source_path")
        if best and best_source_path and Path(best_source_path).exists() and bool(best.get("correct")):
            src_rel = str(t.get("source_path") or meta.get("source_rel"))
            sp = float(best.get("speedup") or 0.0)
            if sp >= 1.03:
                prev = winners_by_source.get(src_rel)
                if prev is None or sp > float(prev.get("speedup") or 0.0):
                    winners_by_source[src_rel] = {
                        "speedup": sp,
                        "source": Path(best_source_path).read_text(encoding="utf-8", errors="replace"),
                        "target_id": tid,
                    }

    # Drop-in files (clean, no EVOLVE markers) mirroring repository paths.
    if DROP_IN_DIR.exists():
        shutil.rmtree(DROP_IN_DIR)
    DROP_IN_DIR.mkdir(parents=True, exist_ok=True)
    for rel, w in sorted(winners_by_source.items()):
        dest = DROP_IN_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(w["source"], encoding="utf-8")

    # Patch containing only verified winners >= 3% faster with 100% accuracy.
    patch_chunks: List[str] = []
    for rel, w in sorted(winners_by_source.items()):
        orig_path = REPO_ROOT / rel
        if not orig_path.exists():
            continue
        orig = orig_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        new = w["source"].splitlines(keepends=True)
        if orig == new:
            continue
        diff = list(difflib.unified_diff(orig, new, fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm="\n"))
        if diff:
            patch_chunks.append(f"diff --git a/{rel} b/{rel}\n")
            patch_chunks.extend(diff)
            if not patch_chunks[-1].endswith("\n"):
                patch_chunks[-1] += "\n"
    PATCH_PATH.write_text("".join(patch_chunks), encoding="utf-8")

    now = time.strftime("%Y-%m-%d %H:%M:%S %z")
    lines = [
        "# Optimizer Pipeline Leaderboard",
        "",
        f"_Updated: {now}_",
        "",
        "| Target file / function | Target ID | Baseline latency | Baseline throughput | Best latency | Best throughput | Speedup | Max abs error | Winning engine / cycle | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    lines.extend(rows if rows else ["| _No targets registered yet_ | - | - | - | - | - | - | - | - | - |"])
    lines.extend(
        [
            "",
            "## Deliverables",
            "",
            "- Drop-in files (clean, no EVOLVE markers): `optimized_output/drop_in_files/`",
            "- Verified winner patch (>= 3% speedup, 100% accuracy): `optimized_output/patches/apply_all_winners.patch`",
            "",
        ]
    )
    LEADERBOARD.write_text("\n".join(lines), encoding="utf-8")
