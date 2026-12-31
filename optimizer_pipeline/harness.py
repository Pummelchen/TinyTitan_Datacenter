#!/usr/bin/env python3
"""Isolated micro-harness generator and evaluator for discovered targets."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
TASKS_DIR = PIPELINE_DIR / "tasks"
DRIVERS_DIR = PIPELINE_DIR / "drivers"

MARKER_START = re.compile(r"^\s*//\s*EVOLVE-BLOCK-START\s*$")
MARKER_END = re.compile(r"^\s*//\s*EVOLVE-BLOCK-END\s*$")


def extract_candidate_source(program_path: Path) -> str:
    """Extract source from a Shinka genome container, or use the file verbatim."""
    return extract_candidate_source_text(Path(program_path).read_text(encoding="utf-8", errors="replace"))


def extract_candidate_source_text(text: str) -> str:
    """Extract source from a Shinka genome container string, or use it verbatim."""
    lines = str(text or "").splitlines(keepends=True)
    start = end = None
    for i, line in enumerate(lines):
        if MARKER_START.match(line) and start is None:
            start = i
        elif MARKER_END.match(line):
            end = i
            break
    if start is not None and end is not None and end > start:
        return "".join(lines[start + 1:end])
    return text


def make_genome(source_text: str) -> str:
    body = source_text
    if not body.endswith("\n"):
        body += "\n"
    return "// EVOLVE-BLOCK-START\n" + body + "// EVOLVE-BLOCK-END\n"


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


def _compile_baseline(task_dir: Path, meta: Dict[str, Any], source_path: Path) -> Tuple[Optional[Path], str]:
    kind = meta["kind"]
    build = task_dir / "build_baseline"
    build.mkdir(parents=True, exist_ok=True)
    if kind.startswith("c99"):
        include_dir = task_dir / "include"
        include_dir.mkdir(exist_ok=True)
        shutil.copy2(REPO_ROOT / meta["include_rel"], include_dir / Path(meta["include_rel"]).name)
        driver = build / "driver.c"
        cand = build / Path(meta["source_rel"]).name
        shutil.copy2(DRIVERS_DIR / meta["driver_file"], driver)
        shutil.copy2(source_path, cand)
        out = task_dir / "bench_runner"
        cmd = [
            "clang", "-O3", "-mcpu=native", "-std=c99", "-I", str(include_dir),
            str(cand), str(driver), "-o", str(out), "-lm",
        ]
        p = _run(cmd, timeout=120)
        return (out if p.returncode == 0 else None), (p.stderr or "") + (p.stdout or "")
    if kind == "swift_sampling":
        driver = build / "main.swift"
        cand = build / "Mistral5NanoSampling.swift"
        shutil.copy2(DRIVERS_DIR / meta["driver_file"], driver)
        shutil.copy2(source_path, cand)
        out = task_dir / "bench_runner"
        cmd = ["swiftc", "-O", "-whole-module-optimization", str(driver), str(cand), "-o", str(out)]
        p = _run(cmd, timeout=180)
        return (out if p.returncode == 0 else None), (p.stderr or "") + (p.stdout or "")
    if kind == "metal_copy":
        driver = build / "main.swift"
        cand = build / "V3ShaderLibrary.swift"
        shutil.copy2(DRIVERS_DIR / meta["driver_file"], driver)
        shutil.copy2(source_path, cand)
        out = task_dir / "bench_runner"
        cmd = [
            "swiftc", "-O", "-whole-module-optimization", str(driver), str(cand),
            "-framework", "Metal", "-framework", "Foundation", "-o", str(out),
        ]
        p = _run(cmd, timeout=240)
        return (out if p.returncode == 0 else None), (p.stderr or "") + (p.stdout or "")
    return None, f"unsupported kind {kind}"


def setup_target_harness(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Create task dir, baseline golden snapshot, bench_runner and Shinka files."""
    target_id = meta["target_id"]
    task_dir = TASKS_DIR / target_id
    task_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta["harness_dir"] = str(task_dir)
    baseline_src = REPO_ROOT / meta["source_rel"]
    baseline_copy = task_dir / ("baseline_source" + Path(meta["source_rel"]).suffix)
    shutil.copy2(baseline_src, baseline_copy)
    meta["baseline_source"] = str(baseline_copy)
    driver_path = DRIVERS_DIR / meta["driver_file"]
    (task_dir / ("bench_driver" + driver_path.suffix)).write_text(driver_path.read_text())
    (task_dir / "initial.swift").write_text(make_genome(baseline_src.read_text(encoding="utf-8", errors="replace")))

    # Shinka evaluate.py wrapper.
    eval_wrapper = f'''#!/usr/bin/env python3
import fcntl, sys
from pathlib import Path
sys.path.insert(0, {str(PIPELINE_DIR)!r})
import evaluator_core
if __name__ == "__main__":
    ap_args = sys.argv[1:]
    program = Path(ap_args[ap_args.index("--program_path") + 1]).resolve()
    results = Path(ap_args[ap_args.index("--results_dir") + 1]).resolve()
    results.mkdir(parents=True, exist_ok=True)
    lock = results / ".eval.lock"
    with lock.open("w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            rc = evaluator_core.evaluate_shinka({target_id!r}, program, results)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    sys.exit(rc)
'''
    (task_dir / "evaluate.py").write_text(eval_wrapper)
    os.chmod(task_dir / "evaluate.py", 0o755)

    out, log = _compile_baseline(task_dir, meta, baseline_src)
    if out is None:
        meta["harness_ok"] = False
        meta["harness_error"] = log[-2000:]
        (task_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    golden_name = "golden.json" if meta["kind"] in ("swift_sampling", "metal_copy") else "golden.bin"
    golden = task_dir / golden_name
    p = _run([str(out), "--capture", str(golden)], timeout=90)
    if p.returncode != 0:
        meta["harness_ok"] = False
        meta["harness_error"] = ((p.stderr or "") + (p.stdout or ""))[-2000:]
        (task_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta
    # Baseline benchmark run with golden comparison.
    p2 = _run([str(out), "--golden", str(golden)], timeout=90)
    parsed = _last_json_line(p2.stdout or "")
    if not parsed or p2.returncode != 0:
        meta["harness_ok"] = False
        meta["harness_error"] = ((p2.stderr or "") + (p2.stdout or ""))[-2000:]
        (task_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    def mean_ms(obj: Dict[str, Any]) -> float:
        vals = [float(w.get("median_ms") or 0.0) for w in (obj.get("workloads") or [])]
        return sum(vals) / len(vals) if vals else 0.0

    meta["golden_path"] = str(golden)
    meta["harness_ok"] = True
    meta["harness_error"] = ""
    meta["baseline_metrics"] = {
        "mean_ms": mean_ms(parsed),
        "workloads": parsed.get("workloads") or [],
        "max_abs_err": parsed.get("max_abs_err", 0.0),
        "max_rel_err": parsed.get("max_rel_err", 0.0),
    }
    meta["baseline_ms"] = meta["baseline_metrics"]["mean_ms"]
    (task_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
