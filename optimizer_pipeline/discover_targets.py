#!/usr/bin/env python3
"""Zero-touch target discovery + isolated harness generator for TTDD V3.

Scans Swift / Metal-embedded / C99+NEON sources for isolated, compute-intensive
bottlenecks, ranks them, generates isolated harnesses under
optimizer_pipeline/tasks/<target_id>/ (golden snapshot, bench_runner, Shinka task
files), and registers targets in optimizer_pipeline/state.db.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import harness
import state

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
EXCLUDE_DIRS = {
    ".git", ".build", ".swiftpm", ".runtime", ".venv-shinka", "optimizer_pipeline",
    "optimized_output", "shinka_task", "legacy", "Vendor", "benchmark-results", "benchmark",
    "bin", "models", "node", "plugins", "docker_cache", "archive", "V1", "V2",
}

# Supported isolated target templates. Discovery still scans all source files and ranks
# candidates; targets whose code is not a self-contained harnessable unit are recorded as skipped.
TARGET_RULES: List[Dict[str, Any]] = [
    {
        "target_id": "metal_v2_copy_probe",
        "source_rel": "V3/Sources/MetalBackendV2/V3ShaderLibrary.swift",
        "function_name": "v2_copy_bandwidth_probe",
        "kind": "metal_copy",
        "language": "swift",
        "driver_file": "metal_copy_main.swift",
        "match_re": r"kernel\s+void\s+v2_copy_bandwidth_probe\s*\(",
        "impact_score": 0.95,
        "notes": "Embedded Metal 3.1 shader in Swift source; GPU copy-bandwidth probe timed via MTLCommandBuffer GPU timestamps.",
        "smoke_default": True,
    },
    {
        "target_id": "c99_v2_gate_project",
        "source_rel": "V3/Sources/TTDDMemoryBandwidth/V3GateLookaheadNEON.c",
        "function_name": "ttdd_v2_project_q8_gate_sdot",
        "kind": "c99_neon",
        "language": "swift",
        "driver_file": "v2_gate_project.c",
        "include_rel": "V3/Sources/TTDDMemoryBandwidth/include/TTDDMemoryBandwidth.h",
        "match_re": r"void\s+ttdd_v2_project_q8_gate_sdot\s*\(",
        "impact_score": 1.0,
        "notes": "ARM NEON SDOT [spine_rows,3072]x[512,3072]^T lookahead gate projector; per-(row) Q8 quantization included in call.",
    },
    {
        "target_id": "c99_v2_gate_quantize",
        "source_rel": "V3/Sources/TTDDMemoryBandwidth/V3GateLookaheadNEON.c",
        "function_name": "ttdd_v2_quantize_bf16_to_q8_rows",
        "kind": "c99_neon",
        "language": "swift",
        "driver_file": "v2_gate_quantize.c",
        "include_rel": "V3/Sources/TTDDMemoryBandwidth/include/TTDDMemoryBandwidth.h",
        "match_re": r"void\s+ttdd_v2_quantize_bf16_to_q8_rows\s*\(",
        "impact_score": 0.7,
        "notes": "NEON BF16->per-row Q8 quantization used by V2-M3.2 gate lookahead.",
    },
    {
        "target_id": "swift_sampling",
        "source_rel": "V3/Sources/Mistral5Nano/Mistral5NanoSampling.swift",
        "function_name": "Mistral5NanoSampler.sample/greedy/logprobs/applyMask",
        "kind": "swift_sampling",
        "language": "swift",
        "driver_file": "swift_sampling_main.swift",
        "match_re": r"enum\s+Mistral5NanoSampler",
        "impact_score": 0.8,
        "notes": "Hot-path Swift sampling/logprob/mask routines; standalone compile with Mistral5NanoMetalError stub.",
    },
]


def iter_repo_files() -> List[Path]:
    out = []
    for base in [REPO_ROOT / "V3" / "Sources"]:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix not in {".swift", ".c", ".h", ".metal"}:
                continue
            if any(part in EXCLUDE_DIRS for part in p.relative_to(REPO_ROOT).parts):
                continue
            out.append(p)
    return sorted(out)


def scan_candidates() -> Dict[str, Any]:
    files = iter_repo_files()
    metal_files, c_neon_files, swift_hot_files = [], [], []
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if p.suffix == ".metal" or (p.suffix == ".swift" and "kernel void" in text and "metal" in text.lower()):
            if "kernel void" in text:
                metal_files.append(rel)
        if p.suffix in (".c", ".h") and ("arm_neon.h" in text or "vdotq_" in text or "vld1q_" in text):
            c_neon_files.append(rel)
        if p.suffix == ".swift" and re.search(r"for\s+.*\s+in\s+|vDSP|simd_|MTLCompute|withUnsafeBufferPointer", text):
            swift_hot_files.append(rel)
    return {
        "files_scanned": len(files),
        "metal": metal_files,
        "c99_neon": c_neon_files,
        "swift_hot": swift_hot_files,
    }


def discover(force: bool = False) -> List[Dict[str, Any]]:
    scan = scan_candidates()
    registered: List[Dict[str, Any]] = []
    matched_sources = set()
    for rule in TARGET_RULES:
        src = REPO_ROOT / rule["source_rel"]
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8", errors="replace")
        if not re.search(rule["match_re"], text, re.M):
            continue
        meta = dict(rule)
        meta["source_path"] = rule["source_rel"]
        meta["baseline_ms"] = 0.0
        task_dir = harness.TASKS_DIR / rule["target_id"]
        meta_path = task_dir / "meta.json"
        if meta_path.exists() and not force:
            try:
                existing = json.loads(meta_path.read_text())
                if existing.get("harness_ok"):
                    meta = existing
                else:
                    meta = harness.setup_target_harness(meta)
            except Exception:
                meta = harness.setup_target_harness(meta)
        else:
            meta = harness.setup_target_harness(meta)
        if not meta.get("harness_ok"):
            state.event("target_harness_failed", {"target_id": meta["target_id"], "error": meta.get("harness_error", "")[-1000:]}, meta["target_id"])
            continue
        matched_sources.add(rule["source_rel"])
        rec = {
            "target_id": meta["target_id"],
            "source_path": meta["source_rel"],
            "function_name": meta.get("function_name"),
            "kind": meta["kind"],
            "language": meta["language"],
            "impact_score": float(meta.get("impact_score") or 0.0),
            "status": "QUEUED",
            "baseline_ms": float(meta.get("baseline_ms") or 0.0),
            "harness_dir": str(task_dir),
            "notes": meta.get("notes", ""),
        }
        state.upsert_target(rec)
        # Preserve measured baseline/harness fields for later.
        st_target = state.get_target(meta["target_id"]) or {}
        if not st_target.get("baseline_ms"):
            state.update_target(
                meta["target_id"],
                baseline_ms=float(meta.get("baseline_ms") or 0.0),
                baseline_json=json.dumps(meta.get("baseline_metrics") or {}),
            )
        registered.append(meta)
        state.event("target_registered", {"target_id": meta["target_id"], "baseline_ms": meta.get("baseline_ms"), "kind": meta["kind"]}, meta["target_id"])

    # Record unsupported but discovered candidates for auditability.
    supported_files = set(matched_sources)
    skipped = sorted({f for group in ("metal", "c99_neon", "swift_hot") for f in scan[group] if f not in supported_files})
    state.event("discovery_scan", {"scan": scan, "registered": [m["target_id"] for m in registered], "skipped_candidates": skipped[:80]})
    print(f"Discovered {len(registered)} harnessable targets from {scan['files_scanned']} source files:")
    for meta in sorted(registered, key=lambda m: -float(m.get("impact_score") or 0)):
        print(f"  {meta['target_id']}  kind={meta['kind']}  impact={meta.get('impact_score')}  baseline_ms={meta.get('baseline_ms'):.6f}  src={meta['source_rel']}")
    print(f"  Other scanned candidates skipped (non-isolated/unsupported harness): {len(skipped)}")
    return registered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild harnesses and golden snapshots")
    args = ap.parse_args()
    registered = discover(force=args.force)
    return 0 if registered else 1


if __name__ == "__main__":
    raise SystemExit(main())
