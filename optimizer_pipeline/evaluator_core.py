#!/usr/bin/env python3
"""Candidate compilation, golden accuracy checking, benchmark execution and Shinka result writing."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import harness
import thermal_guard

PIPELINE_DIR = Path(__file__).resolve().parent
TASKS_DIR = PIPELINE_DIR / "tasks"

APPLE_SILICON_HINTS = (
    "Apple Silicon constraints: Metal threadgroup memory <= 32 KB; use simdgroup reductions / simdgroup_matrix MMA; "
    "coalesce unified-memory reads and avoid bank conflicts; mind ARMv8/v9 NEON register pressure; "
    "compiler diagnostics: -mcpu=native, -Rpass-missed=loop-vectorize, llvm-mca."
)


def _run(cmd: List[str], *, cwd: Optional[Path] = None, timeout: int = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(cmd, 124, exc.stdout or "", (exc.stderr or "") + f"\nTIMEOUT after {timeout}s")


def _last_json_line(text: str) -> Optional[Dict[str, Any]]:
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def _mean_ms(obj: Dict[str, Any]) -> float:
    vals = [float(w.get("median_ms") or 0.0) for w in (obj.get("workloads") or [])]
    return sum(vals) / len(vals) if vals else 0.0


def _compile_candidate(task_dir: Path, meta: Dict[str, Any], candidate_source: str, work: Path) -> Tuple[Optional[Path], str, str]:
    """Returns (binary, compile_log, extra_diag)."""
    kind = meta["kind"]
    src_name = Path(meta["source_rel"]).name
    if kind.startswith("c99"):
        include_dir = work / "include"
        include_dir.mkdir(exist_ok=True)
        shutil.copy2(harness.REPO_ROOT / meta["include_rel"], include_dir / Path(meta["include_rel"]).name)
        cand = work / src_name
        cand.write_text(candidate_source)
        driver = work / "driver.c"
        shutil.copy2(harness.DRIVERS_DIR / meta["driver_file"], driver)
        out = work / "bench_runner"
        cmd = ["clang", "-O3", "-mcpu=native", "-std=c99", "-I", str(include_dir), str(cand), str(driver), "-o", str(out), "-lm"]
        p = _run(cmd, timeout=120)
        diag = ""
        if p.returncode == 0:
            # Optional vectorization missed diagnostics (if supported by this clang).
            pd = _run(["clang", "-O3", "-mcpu=native", "-std=c99", "-I", str(include_dir), "-Rpass-missed=loop-vectorize",
                       "-c", str(cand), "-o", str(work / "diag.o")], timeout=60)
            diag = ((pd.stderr or "") + (pd.stdout or ""))[:1500]
        return (out if p.returncode == 0 else None), ((p.stderr or "") + (p.stdout or ""))[-4000:], diag
    if kind == "swift_sampling":
        driver = work / "main.swift"
        cand = work / "Mistral5NanoSampling.swift"
        shutil.copy2(harness.DRIVERS_DIR / meta["driver_file"], driver)
        cand.write_text(candidate_source)
        out = work / "bench_runner"
        cmd = ["swiftc", "-O", "-whole-module-optimization", str(driver), str(cand), "-o", str(out)]
        p = _run(cmd, timeout=180)
        return (out if p.returncode == 0 else None), ((p.stderr or "") + (p.stdout or ""))[-4000:], ""
    if kind == "metal_copy":
        driver = work / "main.swift"
        cand = work / "V3ShaderLibrary.swift"
        shutil.copy2(harness.DRIVERS_DIR / meta["driver_file"], driver)
        cand.write_text(candidate_source)
        out = work / "bench_runner"
        cmd = ["swiftc", "-O", "-whole-module-optimization", str(driver), str(cand),
               "-framework", "Metal", "-framework", "Foundation", "-o", str(out)]
        p = _run(cmd, timeout=240)
        return (out if p.returncode == 0 else None), ((p.stderr or "") + (p.stdout or ""))[-4000:], ""
    return None, f"unsupported target kind: {kind}", ""


def evaluate_source(target_id: str, candidate_source: str) -> Dict[str, Any]:
    task_dir = TASKS_DIR / target_id
    meta = json.loads((task_dir / "meta.json").read_text())
    baseline_ms = float(meta.get("baseline_ms") or 0.0)
    if not candidate_source.strip():
        return {"correct": False, "error": "empty candidate source", "speedup": 0.0, "candidate_mean_ms": None, "baseline_mean_ms": baseline_ms}
    try:
        thermal_guard.wait_for_thermal_ok(log=lambda m: print(m, flush=True))
    except Exception as exc:
        return {"correct": False, "error": str(exc), "speedup": 0.0, "candidate_mean_ms": None, "baseline_mean_ms": baseline_ms}

    with tempfile.TemporaryDirectory(prefix=f"eval_{target_id}_") as td:
        work = Path(td)
        try:
            out, compile_log, diag = _compile_candidate(task_dir, meta, candidate_source, work)
        except Exception as exc:
            return {"correct": False, "error": f"compile exception: {exc}", "speedup": 0.0, "candidate_mean_ms": None, "baseline_mean_ms": baseline_ms}
        if out is None:
            return {
                "correct": False,
                "error": "compile failed:\n" + compile_log[-2500:],
                "speedup": 0.0,
                "candidate_mean_ms": None,
                "baseline_mean_ms": baseline_ms,
                "text_feedback": "COMPILE FAILED. Fix errors before optimizing.\n" + compile_log[-2500:] + "\n" + APPLE_SILICON_HINTS,
            }
        p = _run([str(out), "--golden", meta["golden_path"]], timeout=90)
        parsed = _last_json_line(p.stdout or "")
        if not parsed:
            return {
                "correct": False,
                "error": "benchmark produced no JSON:\n" + ((p.stderr or "") + (p.stdout or ""))[-2000:],
                "speedup": 0.0,
                "candidate_mean_ms": None,
                "baseline_mean_ms": baseline_ms,
            }
        candidate_ms = _mean_ms(parsed)
        correct = bool(parsed.get("correct")) and p.returncode == 0
        speedup = (baseline_ms / candidate_ms) if (correct and candidate_ms > 0 and baseline_ms > 0) else (0.0 if not correct else 1.0)
        error = "" if correct else str(parsed.get("error") or f"benchmark failed rc={p.returncode}")
        feedback_lines = [
            f"Target {target_id} ({meta['kind']})",
            f"correct={correct}; baseline_mean_ms={baseline_ms:.6f}; candidate_mean_ms={candidate_ms:.6f}; speedup={speedup:.4f}x",
            f"max_abs_err={parsed.get('max_abs_err', 0)}; max_rel_err={parsed.get('max_rel_err', 0)}",
        ]
        for w in parsed.get("workloads") or []:
            feedback_lines.append("workload " + json.dumps(w, separators=(",", ":")))
        if diag:
            feedback_lines.append("vectorization diagnostics:\n" + diag[:1200])
        feedback_lines.append(APPLE_SILICON_HINTS)
        if error:
            feedback_lines.append("ERROR: " + error[:2000])
        return {
            "correct": correct,
            "error": error,
            "speedup": speedup,
            "candidate_mean_ms": candidate_ms,
            "baseline_mean_ms": baseline_ms,
            "max_abs_err": parsed.get("max_abs_err", 0.0),
            "max_rel_err": parsed.get("max_rel_err", 0.0),
            "workloads": parsed.get("workloads") or [],
            "text_feedback": "\n".join(feedback_lines),
            "diagnostics": diag,
        }


def evaluate_shinka(target_id: str, program_path: Path, results_dir: Path) -> int:
    """Shinka evaluate.py contract: write metrics.json then correct.json."""
    task_dir = TASKS_DIR / target_id
    meta = json.loads((task_dir / "meta.json").read_text())
    try:
        source = harness.extract_candidate_source(program_path)
    except Exception as exc:
        metrics = {"combined_score": 0.0, "public": {}, "private": {}, "extra_data": {}, "text_feedback": f"genome parse error: {exc}"}
        _write_results(results_dir, metrics, False, f"genome parse error: {exc}")
        return 0
    res = evaluate_source(target_id, source)
    correct = bool(res.get("correct"))
    score = float(res.get("speedup") or 0.0) if correct else 0.0
    metrics = {
        "combined_score": max(0.0, score),
        "public": {
            "correct": correct,
            "speedup": res.get("speedup"),
            "candidate_mean_ms": res.get("candidate_mean_ms"),
            "baseline_mean_ms": res.get("baseline_mean_ms"),
            "max_abs_err": res.get("max_abs_err"),
            "max_rel_err": res.get("max_rel_err"),
            "target_id": target_id,
        },
        "private": {},
        "extra_data": {"workloads": res.get("workloads") or []},
        "text_feedback": res.get("text_feedback") or f"correct={correct} error={res.get('error')}",
    }
    _write_results(results_dir, metrics, correct, str(res.get("error") or ""))
    return 0


def _write_results(results_dir: Path, metrics: Dict[str, Any], correct: bool, error: str) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (results_dir / "correct.json").write_text(json.dumps({"correct": bool(correct), "error": error}, indent=2))
