#!/usr/bin/env python3
"""V3 decode focus optimizer: K-Search <-> ShinkaEvolve on the real V3 engine.

This is the active optimizer pipeline. It uses the existing, tested remote
V3 build + 4-node gate (`shinka_task/evaluate.py` -> `collect_gate.py`) for
measurement, but targets the hard end-to-end decode objectives:
  S1 >= 25.0 tok/s and S4-distinct >= 90.0 tok/s aggregate,
  with exact all-MXFP4 quality and zero-swap hard gates.

K-Search edits one autonomously-selected focus region per cycle (source catalog
+ live metrics + profile), spliced into the current best whole-V3 genome.
ShinkaEvolve evolves the full mutable V3 genome from the current best, with
the same unified remote evaluator. Both frameworks share the same LLM config/
context-safe proxy and the same target-attainment score.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
STATE_DIR = PIPELINE_DIR / "v3_state"
V3_DIR = REPO_ROOT / "V3"
SHINKA_TASK_DIR = REPO_ROOT / "shinka_task"
VENV_SHINKA_PY = REPO_ROOT / ".venv-shinka" / "bin" / "python"
SHINKA_RUN = REPO_ROOT / ".venv-shinka" / "bin" / "shinka_run"
OUT_DIR = REPO_ROOT / "optimized_output"
STATE_SHINKA_TASK = STATE_DIR / "shinka_task"
CURRENT_GENOME = STATE_DIR / "current_best.swift"
BASELINE_GENOME = STATE_DIR / "baseline.swift"
STATE_JSON = STATE_DIR / "run_state.json"
EVAL_CACHE_JSON = STATE_DIR / "eval_cache.json"
LOG_PATH = PIPELINE_DIR / "logs" / "v3_decode.log"

TARGET_S1 = 25.0
TARGET_S4_DISTINCT = 90.0
TARGET_WEIGHT_S1 = 0.40
TARGET_WEIGHT_S4 = 0.60
STAGNATION_LIMIT = 5
IMPROVEMENT_PCT = 1.0
PROTOCOL_TAG = "v3-decode-focus-v1"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
if str(SHINKA_TASK_DIR) not in sys.path:
    sys.path.insert(0, str(SHINKA_TASK_DIR))
if str(PIPELINE_DIR / "vendor" / "K-Search") not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR / "vendor" / "K-Search"))

import genome_codec as gc  # noqa: E402
import llm_config  # noqa: E402


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LOG_PATH.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _save_json(path: Path, obj: Any) -> None:
    _atomic_write(path, json.dumps(obj, indent=2, allow_nan=False))


def genome_text_from_files(files: Dict[str, str]) -> str:
    chunks = ["// EVOLVE-BLOCK-START\n"]
    for rel in sorted(files):
        chunks.append(f"=== FILE: {rel} ===\n")
        for line in files[rel].splitlines(keepends=True):
            if gc.MARKER_START_RE.match(line) or gc.MARKER_END_RE.match(line):
                chunks.append("// [escaped-marker] " + line)
            else:
                chunks.append(line)
        if chunks and not chunks[-1].endswith("\n"):
            chunks.append("\n")
    chunks.append("// EVOLVE-BLOCK-END\n")
    return "".join(chunks)


def parse_genome_path_or_text(path: Path) -> Dict[str, str]:
    files, errors = gc.parse_genome(path)
    if errors:
        raise RuntimeError(f"genome parse error: {errors}")
    return files


def _ensure_state_shinka_task() -> None:
    """Keep all mutable Shinka task state under optimizer_pipeline/v3_state.

    Never rewrite tracked files under shinka_task/ during an optimization run.
    """
    STATE_SHINKA_TASK.mkdir(parents=True, exist_ok=True)
    for name in ("evaluate.py", "genome_codec.py", "provider_config.py", "context_proxy.py", "proxy_control.py"):
        src = SHINKA_TASK_DIR / name
        if src.exists():
            shutil.copy2(src, STATE_SHINKA_TASK / name)
    for name in (".env",):
        src = SHINKA_TASK_DIR / name
        if src.exists():
            dst = STATE_SHINKA_TASK / name
            shutil.copy2(src, dst)
            try:
                os.chmod(dst, 0o600)
            except Exception:
                pass
    (STATE_SHINKA_TASK / "benchmark_gate").mkdir(exist_ok=True)
    for p in (SHINKA_TASK_DIR / "benchmark_gate").iterdir():
        if p.is_file() and p.suffix in (".py", ".swift", ".json"):
            shutil.copy2(p, STATE_SHINKA_TASK / "benchmark_gate" / p.name)
    if not (STATE_SHINKA_TASK / "initial.swift").exists() and (SHINKA_TASK_DIR / "initial.swift").exists():
        shutil.copy2(SHINKA_TASK_DIR / "initial.swift", STATE_SHINKA_TASK / "initial.swift")
    (STATE_SHINKA_TASK / "logs").mkdir(exist_ok=True)


def ensure_state() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_state_shinka_task()
    if not CURRENT_GENOME.exists():
        src = SHINKA_TASK_DIR / "initial.swift"
        if src.exists():
            files = parse_genome_path_or_text(src)
        else:
            files = {rel: (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace") for rel in gc.collect_source_files(REPO_ROOT)}
        _atomic_write(CURRENT_GENOME, genome_text_from_files(files))
    if not BASELINE_GENOME.exists():
        shutil.copy2(CURRENT_GENOME, BASELINE_GENOME)


def read_current_files() -> Dict[str, str]:
    ensure_state()
    return parse_genome_path_or_text(CURRENT_GENOME)


def read_baseline_files() -> Dict[str, str]:
    ensure_state()
    return parse_genome_path_or_text(BASELINE_GENOME)


def write_current_files(files: Dict[str, str]) -> None:
    _atomic_write(CURRENT_GENOME, genome_text_from_files(files))


def target_score(metrics: Dict[str, Any]) -> float:
    s1 = float(metrics.get("s1_tok_s") or 0.0)
    s4d = float(metrics.get("s4_distinct_tok_s") or 0.0)
    return TARGET_WEIGHT_S1 * (s1 / TARGET_S1) + TARGET_WEIGHT_S4 * (s4d / TARGET_S4_DISTINCT)


def is_target_success(metrics: Dict[str, Any]) -> bool:
    s1 = metrics.get("s1_tok_s")
    s4 = metrics.get("s4_distinct_tok_s")
    return bool(
        isinstance(s1, (int, float)) and s1 >= TARGET_S1
        and isinstance(s4, (int, float)) and s4 >= TARGET_S4_DISTINCT
        and bool(metrics.get("target_success", metrics.get("quality_passed", False)))
    )


def _eval_protocol_hash() -> str:
    h = hashlib.sha256(PROTOCOL_TAG.encode())
    for rel in ["shinka_task/evaluate.py", "shinka_task/benchmark_gate/collect_gate.py",
                "shinka_task/benchmark_gate/ShinkaGateTests.swift"]:
        p = REPO_ROOT / rel
        try:
            h.update(p.read_bytes())
        except Exception:
            pass
    try:
        h.update((SHINKA_TASK_DIR / "initial.swift").read_bytes())
    except Exception:
        pass
    return h.hexdigest()


def normalize_eval_result(metrics: Dict[str, Any], correct: bool, error: str = "") -> Dict[str, Any]:
    return {
        "correct": bool(correct and not error),
        "error": str(error or ""),
        "score": float(metrics.get("combined_score") or target_score(metrics)),
        "s1_tok_s": metrics.get("s1_tok_s"),
        "s4_distinct_tok_s": metrics.get("s4_distinct_tok_s"),
        "s1_step_ms": metrics.get("s1_step_ms"),
        "s4_distinct_step_ms": metrics.get("s4_distinct_step_ms"),
        "target_success": bool(metrics.get("target_success", False)),
        "quality_passed": bool(metrics.get("quality_passed", False)),
        "swap_ok": bool(metrics.get("swap_ok", True)),
        "max_peak_ram_gb": metrics.get("max_peak_ram_gb"),
        "text_feedback": str(metrics.get("text_feedback") or ""),
        "metrics": metrics,
    }


def evaluate_files(files: Dict[str, str], tag: str, *, timeout_sec: int = 1800) -> Dict[str, Any]:
    """Evaluate a full mutable V3 genome using the existing 4-node fixed gate."""
    ensure_state()
    gtext = genome_text_from_files(files)
    key = hashlib.sha256((_eval_protocol_hash() + gtext).encode()).hexdigest()
    cache = _load_json(EVAL_CACHE_JSON, {})
    if key in cache:
        cached = cache[key]
        log(f"[EVAL] cache hit {tag} key={key[:12]} correct={cached.get('correct')} score={float(cached.get('score') or 0):.4f} "
            f"S1={cached.get('s1_tok_s')} S4d={cached.get('s4_distinct_tok_s')}")
        return cached

    run_dir = STATE_DIR / "eval" / f"{int(time.time())}_{tag}_{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    genome_path = run_dir / "candidate.swift"
    _atomic_write(genome_path, gtext)
    results_dir = run_dir / "results"
    cmd = [str(VENV_SHINKA_PY), str(STATE_SHINKA_TASK / "evaluate.py"),
           "--program_path", str(genome_path), "--results_dir", str(results_dir)]
    log(f"[EVAL] start {tag} genome={len(gtext)}B dir={run_dir}")
    t0 = time.time()
    env = os.environ.copy()
    env["SHINKA_LLM_SHIM_URL"] = "http://127.0.0.1:8901/v1"
    try:
        p = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        res = normalize_eval_result({}, False, f"evaluation timeout after {timeout_sec}s")
        cache[key] = res
        _save_json(EVAL_CACHE_JSON, cache)
        return res
    metrics = {}
    correct = False
    error = ""
    try:
        metrics = json.loads((results_dir / "metrics.json").read_text())
    except Exception as exc:
        error = f"missing metrics.json: {exc}; rc={p.returncode}; stderr={p.stderr[-1000:]}"
    try:
        correct_obj = json.loads((results_dir / "correct.json").read_text())
        correct = bool(correct_obj.get("correct"))
        error = str(correct_obj.get("error") or error)
    except Exception as exc:
        error = error or f"missing correct.json: {exc}"
    if p.returncode != 0 and not error:
        error = f"evaluate.py rc={p.returncode}: {p.stderr[-1000:]}"
    res = normalize_eval_result(metrics, correct, error)
    (run_dir / "eval_result.json").write_text(json.dumps(res, indent=2))
    cache[key] = res
    _save_json(EVAL_CACHE_JSON, cache)
    log(f"[EVAL] done {tag} elapsed={time.time()-t0:.1f}s correct={res['correct']} score={res['score']:.4f} "
        f"S1={res.get('s1_tok_s')} S4d={res.get('s4_distinct_tok_s')} success={res.get('target_success')}")
    return res


def _strip_comments_and_strings_for_braces(line: str) -> str:
    out = []
    in_str = False
    esc = False
    i = 0
    while i < len(line):
        ch = line[i]
        nxt = line[i + 1] if i + 1 < len(line) else ""
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "/" and nxt == "/":
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _find_brace_end(lines: List[str], start_idx: int) -> int:
    depth = 0
    seen = False
    for i in range(start_idx, len(lines)):
        clean = _strip_comments_and_strings_for_braces(lines[i])
        for ch in clean:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth <= 0:
                    return i + 1
    return -1


DECL_RE_SWIFT = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*(?:(?:public|private|internal|fileprivate|open|static|final|override|mutating|nonmutating|class|convenience|required|weak|unowned)\s+)*(?:func|init|struct|class|enum|extension)\b"
)


def build_source_catalog(files: Dict[str, str]) -> List[Dict[str, Any]]:
    catalog: List[Dict[str, Any]] = []
    for rel in sorted(files):
        text = files[rel]
        lines = text.splitlines()
        suffix = Path(rel).suffix.lower()
        if suffix == ".swift":
            for i, line in enumerate(lines):
                if not DECL_RE_SWIFT.match(line):
                    continue
                end = _find_brace_end(lines, i)
                if end <= i:
                    continue
                nlines = end - i
                if nlines < 4 or nlines > 360:
                    continue
                m = re.search(r"(?:func|init|struct|class|enum|extension)\s+([A-Za-z_][A-Za-z0-9_.]*)", line)
                symbol = m.group(1) if m else line.strip()[:60]
                catalog.append({"file": rel, "symbol": symbol, "start": i + 1, "end": end, "lines": nlines})
        elif suffix in (".c", ".h"):
            for i, line in enumerate(lines):
                if not re.match(r"^[A-Za-z_][A-Za-z0-9_ \*]*\([^;]*\)\s*\{", line):
                    continue
                end = _find_brace_end(lines, i)
                if end <= i:
                    continue
                nlines = end - i
                if nlines < 4 or nlines > 360:
                    continue
                m = re.match(r"^[A-Za-z_][A-Za-z0-9_ \*]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", line)
                symbol = m.group(1) if m else line.strip()[:60]
                catalog.append({"file": rel, "symbol": symbol, "start": i + 1, "end": end, "lines": nlines})
    return catalog


def _compact_catalog_for_prompt(catalog: List[Dict[str, Any]], max_per_file: int = 7) -> List[Dict[str, Any]]:
    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for e in catalog:
        by_file.setdefault(e["file"], []).append(e)
    out: List[Dict[str, Any]] = []
    for rel in sorted(by_file):
        entries = sorted(by_file[rel], key=lambda e: (-e["lines"], e["start"]))[:max_per_file]
        out.extend(sorted(entries, key=lambda e: e["start"]))
    return out


def focus_context_excerpt(files: Dict[str, str], focus: Dict[str, Any], *, pad: int = 35) -> str:
    lines = files[focus["file"]].splitlines()
    lo = max(0, int(focus["start"]) - 1 - pad)
    hi = min(len(lines), int(focus["end"]) + pad)
    return "\n".join(f"{i+1:5d}: {lines[i]}" for i in range(lo, hi))


def select_focus(llm: str, files: Dict[str, str], metrics: Dict[str, Any], cycle: int, previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    catalog = build_source_catalog(files)
    if not catalog:
        raise RuntimeError("no focus regions discovered in V3 source catalog")
    compact = _compact_catalog_for_prompt(catalog)
    catalog_text = "\n".join(
        f"{e['file']} :: {e['symbol']} :: lines {e['start']}-{e['end']} ({e['lines']} lines)"
        for e in compact
    )
    profile = {
        k: metrics.get(k) for k in (
            "s1_tok_s", "s4_distinct_tok_s", "s1_step_ms", "s4_step_ms",
            "sync_wait_pct_s4", "compute_pct_s4", "sync_wait_pct_s1", "compute_pct_s1",
            "bandwidth_util_pct", "cache_s4_hit_rate_pct", "cache_s4_misses_per_token",
            "cache_s4_nvme_mb_per_token", "cache_s4_prefetch_precision_pct",
            "cache_s4_resolve_total_ms_per_token", "cache_s4_resolve_dma_ms_per_token",
            "cache_s4_resolve_lookup_ms_per_token", "max_peak_ram_gb",
        ) if metrics.get(k) is not None
    }
    pb = metrics.get("profile_breakdown")
    if isinstance(pb, dict):
        for k, v in pb.items():
            if v is not None:
                profile[f"profile_{k}"] = v
    prompt = (
        "You are the bottleneck discovery director for the TTDD V3 4-node Apple M2 decode engine.\n"
        "HARD TARGETS: S1 single-session >= 25.0 tok/s AND S4-distinct 4-session aggregate >= 90.0 tok/s, "
        "with exact all-MXFP4 quality PASS (ppl delta <=0.65%, greedy >=98%), zero swapout delta, peak RSS <=6GB/node.\n"
        f"Current live metrics/profile (cycle {cycle}):\n{json.dumps(profile, indent=2)}\n\n"
        "Pick ONE editable V3 function/declaration focus region for the next K-Search -> ShinkaEvolve cycle. "
        "Choose the highest-impact target for decode tok/s based on the metrics/profile; do NOT pick a pre-listed human favorite. "
        "You may select any region in the catalog below. Prefer regions whose code can reduce sync/event barriers, overlap CPU/GPU work, "
        "hide cache/NVMe/DMA latency, fuse/offload dispatches, or improve ring scheduling and cache residency. "
        "Never select tests, prompts, model files, Package.swift, or quantization formats.\n\n"
        f"Previous focus (avoid repeating without a new diagnosis): {json.dumps(previous) if previous else 'none'}\n\n"
        "Candidate catalog (file :: symbol :: 1-based start-end line range):\n" + catalog_text + "\n\n"
        "Return ONLY JSON: {\"file\":\"...\",\"symbol\":\"...\",\"reason\":\"short diagnosis\"}."
    )
    chosen = None
    try:
        r = llm_config.chat_completion(llm, messages=[{"role": "user", "content": prompt}], max_tokens=384, temperature=0.0)
        txt = (r.choices[0].message.content or "").strip()
        m = re.search(r"\{[\s\S]*\}", txt)
        if m:
            obj = json.loads(m.group(0))
            for e in catalog:
                if e["file"] == str(obj.get("file", "")).strip() and e["symbol"] == str(obj.get("symbol", "")).strip():
                    chosen = dict(e)
                    chosen["reason"] = str(obj.get("reason") or "")[:500]
                    break
    except Exception as exc:
        log(f"[DISCOVERY] LLM focus selection failed: {type(exc).__name__}: {exc}")
    if chosen is None:
        # Deterministic fallback when the LLM is unavailable/malformed: rotate through useful catalog regions.
        candidates = [e for e in compact if e["file"].startswith("V3/Sources/TTDDv3/")] or compact
        chosen = dict(candidates[(max(1, cycle) - 1) % len(candidates)])
        chosen["reason"] = "deterministic fallback selection (LLM focus response unavailable)"
    chosen["catalog_size"] = len(catalog)
    _atomic_write(STATE_DIR / f"focus_cycle_{cycle:04d}.json", json.dumps(chosen, indent=2))
    log(f"[DISCOVERY] focus={chosen['file']}::{chosen['symbol']} lines {chosen['start']}-{chosen['end']} reason={chosen.get('reason')}")
    return chosen


def splice_focus_region(files: Dict[str, str], focus: Dict[str, Any], region_text: str) -> Dict[str, str]:
    rel = focus["file"]
    if rel not in files:
        raise ValueError(f"focus file missing: {rel}")
    lines = files[rel].splitlines(keepends=True)
    start = int(focus["start"]) - 1
    end = int(focus["end"])
    if start < 0 or end > len(lines) or start >= end:
        raise ValueError(f"invalid focus range {start + 1}-{end} for {rel}")
    repl = region_text
    if not repl.endswith("\n"):
        repl += "\n"
    new_lines = lines[:start] + [repl] + lines[end:]
    out = dict(files)
    out[rel] = "".join(new_lines)
    return out


def format_metrics_feedback(metrics: Dict[str, Any]) -> str:
    s1 = float(metrics.get("s1_tok_s") or 0.0)
    s4d = float(metrics.get("s4_distinct_tok_s") or 0.0)
    lines = [
        f"HARD TARGETS: S1 {s1:.3f}/{TARGET_S1:.1f} tok/s (gap {max(0.0, TARGET_S1-s1):.3f}); "
        f"S4-distinct {s4d:.3f}/{TARGET_S4_DISTINCT:.1f} tok/s (gap {max(0.0, TARGET_S4_DISTINCT-s4d):.3f}); "
        f"score={target_score(metrics):.4f}; target_success={is_target_success(metrics)}",
        f"quality_passed={metrics.get('quality_passed')} swap_ok={metrics.get('swap_ok')} "
        f"max_peak_ram_gb={metrics.get('max_peak_ram_gb')}",
    ]
    for k in ("sync_wait_pct_s4", "compute_pct_s4", "bandwidth_util_pct",
              "cache_s4_hit_rate_pct", "cache_s4_misses_per_token", "cache_s4_nvme_mb_per_token",
              "cache_s4_prefetch_precision_pct", "cache_s4_resolve_dma_ms_per_token"):
        if metrics.get(k) is not None:
            lines.append(f"{k}={metrics.get(k)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# K-Search V3 focus task
# ---------------------------------------------------------------------------

def _seed_v3_world_model(generator: Any, task_name: str, target_id: str, focus: Dict[str, Any]) -> None:
    actions = [
        ("n_sync_overlap", "Synchronization / pipeline overlap",
         "Reduce event/ring barriers and overlap CPU and GPU stages",
         "Restructure the focus region to overlap independent CPU/NEON work with GPU/ring waits, remove redundant event/barrier synchronization, and batch/publish collectives earlier without changing numerical semantics."),
        ("n_cache_dma_hide", "Cache / DMA latency hiding",
         "Hide exact expert cache misses and DMA behind compute",
         "Move or widen prefetch/direct-DMA/reservation and cache lookup scheduling so cold expert loads overlap with GPU attention/MoE compute; reduce synchronous resolve stalls and redundant copies while preserving zero-swap and exactness."),
        ("n_fusion_dispatch", "Dispatch fusion / CPU offload",
         "Fuse or offload tiny per-block kernels to cut dispatch and launch overhead",
         "Fuse adjacent small kernels or move tiny fixed-shape operations to CPU NEON / more efficient SIMD paths while preserving exact all-MXFP4 results and KV/ring ordering."),
        ("n_ring_schedule", "Ring scheduling",
         "Improve raw-L2 ring collective scheduling and reduce exposed sync wait",
         "Reschedule/spread ring collectives, reduce exposed wait/publish overhead, and overlap independent waves/attention work with ring transfers while preserving rank lockstep."),
    ]
    root_solution = {"solution_id": None, "parent_solution_id": None, "eval": {}}
    nodes = [{
        "node_id": "root", "parent_id": None, "decision": None, "choice": None,
        "overall_rating_0_to_10": 5.0, "confidence_0_to_1": 0.5,
        "notes": f"V3 decode target {target_id}; focus {focus['file']}::{focus['symbol']}",
        "impacts": {}, "action": {}, "solution_ref": root_solution, "last_updated_round": 0,
    }]
    for i, (nid, decision, choice, title) in enumerate(actions, 1):
        nodes.append({
            "node_id": nid, "parent_id": "root", "decision": decision, "choice": choice,
            "overall_rating_0_to_10": 8.5 if i == 1 else 7.5,
            "confidence_0_to_1": 0.7,
            "notes": "SELF_CHECK: structural optimization axis for V3 decode; preserve exactness/quality/zero-swap.",
            "impacts": {
                "memory_bandwidth": {"rating_0_to_10": 7, "risk": "medium", "notes": "Unified memory/ring traffic."},
                "register_pressure": {"rating_0_to_10": 5, "risk": "medium", "notes": "Keep live state bounded."},
                "compute_intensity_and_hw_fit": {"rating_0_to_10": 8, "risk": "low", "notes": "Apple M2 SIMD/Metal/ring fit."},
            },
            "action": {"title": title, "description": title, "difficulty_1_to_5": 2,
                       "score_0_to_1": max(0.5, 0.9 - 0.1 * i),
                       "expected_vs_baseline_factor": 1.15, "rationale": "Measured decode bottleneck class."},
            "solution_ref": {"solution_id": None, "parent_solution_id": None, "eval": {}},
            "last_updated_round": 0,
        })
    wm_obj = {
        "kernel_summary": f"V3 decode focus {focus['file']}::{focus['symbol']}: reduce exposed sync/cache/DMA/dispatch overhead.",
        "open_questions": ["Which stage dominates after the latest profile?", "What overlap or fusion preserves exactness?"],
        "decision_tree": {"root_id": "root", "active_leaf_id": "root", "nodes": nodes},
        "computed_signals": {"round_index": 0, "trace": {}},
    }
    try:
        from k_search.kernel_generators.world_model import dump_world_model_obj, load_world_model_obj
        normalized = load_world_model_obj(json.dumps(wm_obj)) or wm_obj
        generator._wm.set(task_name, dump_world_model_obj(normalized) or json.dumps(wm_obj, indent=2))
    except Exception:
        generator._wm.set(task_name, json.dumps(wm_obj, indent=2))


def run_ksearch_focus_batch(
    llm: str,
    files: Dict[str, str],
    focus: Dict[str, Any],
    current_metrics: Dict[str, Any],
    *,
    cycle: int,
    max_opt_rounds: int = 2,
    stagnation_k: int = 5,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    log_cb = log_cb or log
    from k_search.tasks.task_base import BuildSpec, EvalResult, Solution, SourceFile, SupportedLanguages
    from k_search.kernel_generators.kernel_generator_world_model import WorldModelKernelGeneratorWithBaseline

    focus_file = focus["file"]
    focus_lines = files[focus_file].splitlines(keepends=True)
    seed_region = "".join(focus_lines[int(focus["start"]) - 1:int(focus["end"])])
    context = focus_context_excerpt(files, focus)
    target_id = f"v3_decode_{focus['symbol']}"

    class FocusTask:
        def __init__(self) -> None:
            self.name = target_id
            self._solutions: Dict[str, Solution] = {}
            self._last_trace = format_metrics_feedback(current_metrics)
            self._best: Optional[Dict[str, Any]] = None
            self._best_files: Optional[Dict[str, str]] = None
            self.rounds: List[Dict[str, Any]] = []

        def _solution_region(self, sol: Solution) -> str:
            src = sol.get_entry_source()
            return str(src.content or "") if src else ""

        def get_definition_text(self, language: str | None = None) -> str:
            return (
                f"TTDD V3 DECODE OPTIMIZATION TARGET: {focus_file} :: {focus['symbol']} "
                f"(lines {focus['start']}-{focus['end']}).\n"
                f"Target: S1 >= {TARGET_S1:.1f} tok/s AND S4-distinct >= {TARGET_S4_DISTINCT:.1f} tok/s aggregate; "
                "exact all-MXFP4 quality gate (ppl delta <=0.65%, greedy >=98%), zero swapout, <=6GB/node RSS. "
                "Never change quantization format/model/tests/prompts/Package flags.\n"
                f"Current metrics: {format_metrics_feedback(current_metrics)}\n\n"
                "Focus region to EDIT (replace the whole declaration/function body lines shown):\n"
                f"{seed_region}\n\n"
                "Surrounding read-only context (line-numbered):\n"
                f"{context}\n\n"
                "Return ONLY the complete replacement for the focus region, valid Swift/C matching the surrounding "
                "declaration and preserving all public symbols/behavior. Do NOT return the whole file, only the edited region.\n"
            )

        def get_code_format_text(self, *, language: str, target_gpu: str) -> str:
            return (
                "Code format rules:\n"
                f"- Return ONLY the replacement code for {focus_file}::{focus['symbol']} "
                f"(lines {focus['start']}-{focus['end']}).\n"
                "- No markdown fences, no prose, no diff, no file path header, no omissions.\n"
                "- Keep the same declaration signature and imports/helpers already in scope.\n"
            )

        def get_generation_prompt(self, *, language: str, target_gpu: str) -> str:
            return self.get_definition_text(language=language) + "\n\n" + self.get_code_format_text(language=language, target_gpu=target_gpu)

        def get_baseline_targets_text(self) -> str:
            return format_metrics_feedback(current_metrics)

        def get_solution(self, solution_name: str) -> Optional[Solution]:
            return self._solutions.get(solution_name)

        def register_solution(self, name: str, region: str) -> Solution:
            sol = Solution(name=name, definition=self.name, author="baseline",
                           spec=BuildSpec(language=SupportedLanguages.TRITON, target_hardware=["Apple Silicon"],
                                          entry_point="main.py::run"),
                           sources=[SourceFile(path="main.py", content=region)],
                           description=f"V3 focus seed for {focus_file}::{focus['symbol']}")
            self._solutions[name] = sol
            return sol

        def make_solution_from_generated_code(self, *, cleaned_code: Any, raw_code: Any, round_num: int,
                                              model_name: str, target_gpu: str, language: str) -> Solution:
            code = cleaned_code if isinstance(cleaned_code, str) and cleaned_code.strip() else raw_code
            if isinstance(code, dict):
                code = next(iter(code.values()), "")
            text = str(code or "")
            sol = Solution(name=f"{target_id}_ksearch_r{round_num}_{int(time.time())}",
                           definition=self.name, author=str(model_name),
                           spec=BuildSpec(language=SupportedLanguages.TRITON, target_hardware=["Apple Silicon"],
                                          entry_point="main.py::run"),
                           sources=[SourceFile(path="main.py", content=text)],
                           description=f"K-Search focus candidate cycle {cycle} round {round_num}")
            self._solutions[sol.name] = sol
            return sol

        def code_for_world_model_from_raw(self, *, raw: Any, language: str) -> str:
            return str(raw or "")

        def seed_eval_for_base_solution(self, *, base_solution: Solution, config: Any = None) -> EvalResult:
            return EvalResult(status="passed", latency_ms=current_metrics.get("s1_step_ms"),
                              reference_latency_ms=current_metrics.get("s1_step_ms"),
                              mean_vs_baseline_factor=1.0, speedup_factor=1.0,
                              log_excerpt=format_metrics_feedback(current_metrics),
                              metrics={"score": target_score(current_metrics), "correct": True})

        def run_benchmark(self, *, solution: Solution, config: Any = None, dump_traces: bool = False,
                          round_num: int | None = None) -> EvalResult:
            rn = int(round_num or 0)
            region = self._solution_region(solution)
            if rn == 0:
                return self.seed_eval_for_base_solution(base_solution=solution)
            try:
                cand_files = splice_focus_region(files, focus, region)
            except Exception as exc:
                return EvalResult(status="failed", log_excerpt=f"focus splice failed: {exc}", metrics={"score": 0.0})
            res = evaluate_files(cand_files, f"ksearch_c{cycle:03d}_r{rn}")
            metrics = res.get("metrics") or {}
            self._last_trace = res.get("text_feedback") or res.get("error") or ""
            self.rounds.append({"round": rn, "correct": res.get("correct"), "score": res.get("score"),
                                "s1": res.get("s1_tok_s"), "s4d": res.get("s4_distinct_tok_s"),
                                "error": res.get("error")})
            if res.get("correct") and (self._best is None or res.get("score", 0) > self._best.get("score", 0)):
                self._best = res
                self._best_files = cand_files
            ok = bool(res.get("correct"))
            return EvalResult(
                status="passed" if ok else "failed",
                latency_ms=(res.get("s1_step_ms") if isinstance(res.get("s1_step_ms"), (int, float)) else None),
                reference_latency_ms=(current_metrics.get("s1_step_ms") if isinstance(current_metrics.get("s1_step_ms"), (int, float)) else None),
                mean_vs_baseline_factor=(float(res.get("score") or 0) if ok else None),
                speedup_factor=(float(res.get("score") or 0) if ok else None),
                log_excerpt=(res.get("text_feedback") or res.get("error") or "")[:4000],
                metrics={
                    "score": float(res.get("score") or 0) if ok else 0.0,
                    "correct": ok,
                    "s1_tok_s": res.get("s1_tok_s"),
                    "s4_distinct_tok_s": res.get("s4_distinct_tok_s"),
                    "target_success": res.get("target_success"),
                },
            )

        def get_last_round_trace_logs_for_prompt(self) -> str:
            return self._last_trace

        def get_last_round_passed_count(self) -> int:
            return 1 if self._best is not None else 0

        def get_last_round_total_workloads(self) -> int:
            return 1

        def get_config_for_logging(self) -> Dict[str, Any]:
            return {"target": target_id, "focus": focus}

        def run_final_evaluation(self, *, solutions: list[Solution], config: Any = None, dump_traces: bool = False,
                                 workload_limit: int | None = None) -> dict[str, Any]:
            return {"solutions": []}

    task = FocusTask()
    seed_name = f"{target_id}_seed_r0"
    task.register_solution(seed_name, seed_region)
    backend = llm_config.get_backend(llm, force_reload=True)
    artifacts_dir = str(STATE_DIR / "ksearch_artifacts")
    generator = WorldModelKernelGeneratorWithBaseline(
        model_name=str(backend.get("model") or "local-model"),
        language="triton",
        target_gpu="Apple Silicon M4/M2 4-node cluster",
        api_key=str(backend.get("api_key") or "local"),
        base_url=str(backend.get("base_url") or ""),
        artifacts_dir=artifacts_dir,
        wm_max_difficulty=4,
    )
    generator.client = llm_config.DynamicOpenAIClient(llm, default_max_tokens=6144)
    wm_path = Path(artifacts_dir) / task.name / "world_model" / "world_model.json"
    continue_wm = "auto" if wm_path.exists() else None
    if not continue_wm:
        _seed_v3_world_model(generator, task.name, target_id, focus)
    log_cb(f"[K-Search] focus={focus_file}::{focus['symbol']} rounds={max_opt_rounds} stagnation_k={stagnation_k} resume_wm={bool(continue_wm)}")
    error = ""
    try:
        generator.generate(task=task, max_opt_rounds=int(max_opt_rounds),
                           wm_stagnation_window=int(stagnation_k),
                           continue_from_solution=seed_name, continue_from_world_model=continue_wm)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        log_cb(f"[K-Search] generator error: {error}")
    if task._best is not None and task._best_files is not None:
        log_cb(f"[K-Search] best verified score={task._best.get('score'):.4f} S1={task._best.get('s1_tok_s')} "
               f"S4d={task._best.get('s4_distinct_tok_s')} success={task._best.get('target_success')}")
        return {"ok": True, "error": error, "files": task._best_files, "result": task._best, "rounds": task.rounds}
    return {"ok": False, "error": error or "no verified K-Search focus candidate", "files": files,
            "result": None, "rounds": task.rounds}


# ---------------------------------------------------------------------------
# ShinkaEvolve V3 whole-genome batch
# ---------------------------------------------------------------------------

def _write_v3_shinka_config(llm: str, islands: int, exploration: bool = False) -> Path:
    import yaml
    backend = llm_config.get_backend(llm, force_reload=True)
    model_id = str(backend.get("model") or "local-model")
    proxy_url = "http://127.0.0.1:8901/v1"
    model_spec = f"local/{model_id}@{proxy_url}"
    embed_spec = f"local/bge-small-en-v1.5@{proxy_url}"
    task_sys_msg = (
        "You are evolving the TTDD V3 distributed inference engine on 4x Apple M2 nodes. "
        "HARD TARGETS: S1 single-session >=25.0 tok/s and S4-distinct 4-session aggregate >=90.0 tok/s; "
        "exact all-MXFP4 quality (ppl delta <=0.65%, greedy >=98%), zero swapouts, peak RSS <=6GB/node. "
        "No quantization downgrade/quality loss. Mutable paths: V3/Sources/TTDDv3/, V3/Sources/MetalBackendV2/, "
        "V3/Sources/TB4NetC/, V3/Sources/TTDDMemoryBandwidth/. Preserve the multi-file EVOLVE-BLOCK genome format. "
        "Score = 0.40*(s1/25)+0.60*(s4_distinct/90); success requires BOTH targets + quality gates. "
        "Use structural changes: barrier/event reduction, CPU/GPU overlap, cache/DMA hiding, dispatch fusion, ring scheduling."
    )
    cfg = {
        "max_evaluation_jobs": 1, "max_proposal_jobs": 2, "max_db_workers": 2,
        "db_config": {
            "num_islands": max(1, int(islands)), "archive_size": 40, "elite_selection_ratio": 0.3,
            "num_archive_inspirations": 1, "num_top_k_inspirations": 1, "migration_interval": 12,
            "migration_rate": 0.1, "island_elitism": True, "enforce_island_separation": True,
            "parent_selection_strategy": "weighted", "parent_selection_lambda": 10.0,
        },
        "evo_config": {
            "task_sys_msg": task_sys_msg,
            "patch_types": ["diff", "full", "cross"],
            "patch_type_probs": [0.30, 0.50, 0.20] if exploration else [0.45, 0.35, 0.20],
            "max_patch_resamples": 1, "max_patch_attempts": 1, "max_novelty_attempts": 1,
            "job_type": "local", "language": "swift",
            "llm_models": [model_spec], "llm_dynamic_selection": "ucb1",
            "llm_dynamic_selection_kwargs": {"exploration_coef": 1.0, "cost_aware_coef": 1.0},
            "llm_kwargs": {"temperatures": ([0.95] if exploration else [0.0, 0.5, 1.0]),
                           "reasoning_efforts": ["disabled"], "max_tokens": 6144},
            # Optional meta/novelty calls are kept off for local speed; islands drive exploration.
            "meta_rec_interval": None, "meta_llm_models": [], "meta_llm_kwargs": {"temperatures": [0.0], "max_tokens": 2048},
            "meta_max_recommendations": 5, "sample_single_meta_rec": False,
            "novelty_llm_models": [], "novelty_llm_kwargs": {"temperatures": [0.0], "max_tokens": 2048},
            "embedding_model": embed_spec, "code_embed_sim_threshold": 1.01,
            "use_text_feedback": True, "max_api_costs": 20.0,
        },
        "job_config": {
            "time": "08:00:00", "eval_verbose": True,
            "python_executable": str(VENV_SHINKA_PY),
        },
    }
    cfg_path = STATE_SHINKA_TASK / f"optimizer_v3_cycle.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return cfg_path


def _extract_best_shinka_program(results_dir: Path) -> Optional[Dict[str, Any]]:
    db = results_dir / "programs.sqlite"
    if not db.exists():
        return None
    con = sqlite3.connect(str(db), timeout=10)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT id, code, generation, combined_score, correct, public_metrics, private_metrics, text_feedback FROM programs").fetchall()
    con.close()
    best = None
    for row in rows:
        d = dict(row)
        if not bool(d.get("correct")):
            continue
        try:
            score = float(d.get("combined_score") or 0.0)
        except Exception:
            continue
        if score <= 0:
            continue
        if best is None or score > float(best.get("combined_score") or 0.0):
            best = d
    return best


def run_v3_shinka_batch(
    llm: str, files: Dict[str, str], current_metrics: Dict[str, Any], *,
    cycle: int, generations: int, islands: int, timeout_sec: int, smoke: bool = False,
    exploration: bool = False,
) -> Dict[str, Any]:
    import shinka_runner
    shinka_runner.ensure_pipeline_proxy(llm, log=log)
    _atomic_write(CURRENT_GENOME, genome_text_from_files(files))
    # Seed state-local Shinka task baseline genome with current best (tracked shinka_task/ stays untouched).
    _atomic_write(STATE_SHINKA_TASK / "initial.swift", genome_text_from_files(files))
    # Reflect current metrics as baseline feedback for evaluate.py (non-fatal if absent).
    try:
        baseline = {
            "baseline_score": target_score(current_metrics),
            "baseline_cycle_sec": float(current_metrics.get("cycle_sec") or 180.0),
            "baseline_decode_tok_s": current_metrics.get("s1_tok_s"),
            "baseline_prefill_tok_s": current_metrics.get("prefill_tok_s"),
            "baseline_s4_distinct_tok_s": current_metrics.get("s4_distinct_tok_s"),
            "baseline_tree_mtp_single_tok_s": current_metrics.get("tree_mtp_single_tok_s"),
            "baseline_tree_mtp_four_tok_s": current_metrics.get("tree_mtp_four_tok_s"),
            "baseline_cache_s4_hit_rate_pct": current_metrics.get("cache_s4_hit_rate_pct"),
            "baseline_cache_s4_misses_per_token": current_metrics.get("cache_s4_misses_per_token"),
            "baseline_cache_s4_prefetch_precision_pct": current_metrics.get("cache_s4_prefetch_precision_pct"),
        }
        _save_json(STATE_SHINKA_TASK / "baseline_metrics.json", baseline)
    except Exception:
        pass
    cfg_path = _write_v3_shinka_config(llm, islands, exploration=exploration)
    results_dir = STATE_DIR / "shinka_runs" / f"cycle_{cycle:04d}"
    if results_dir.exists():
        shutil.rmtree(results_dir, ignore_errors=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = LOG_PATH.parent / f"shinka_v3_cycle{cycle:04d}_{int(time.time())}.log"
    cmd = [
        str(SHINKA_RUN), "--task-dir", str(STATE_SHINKA_TASK),
        "--results_dir", str(results_dir),
        "--num_generations", str(max(1, int(generations))),
        "--config-fname", cfg_path.name,
        "--max-evaluation-jobs", "1", "--max-proposal-jobs", "2", "--max-db-workers", "2",
    ]
    env = llm_config.env_for_llm(llm)
    env.setdefault("SHINKA_LLM_TIMEOUT", "604800")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_TIME", "604800")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_TRIES", "3")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_VALUE", "5")
    env.setdefault("SHINKA_LLM_MAX_RETRIES", "1")
    env["OPTIMIZER_LLM"] = llm
    log(f"[Shinka] V3 batch cycle={cycle} generations={generations} islands={islands} results={results_dir}")
    t0 = time.time()
    rc = shinka_runner._run_with_timeout(cmd, env=env, cwd=REPO_ROOT, log_path=log_path, timeout=int(timeout_sec))
    elapsed = time.time() - t0
    log(f"[Shinka] rc={rc} elapsed={elapsed:.1f}s log={log_path}")
    cfg_path.unlink(missing_ok=True)
    best = _extract_best_shinka_program(results_dir)
    if not best:
        return {"ok": False, "error": f"no correct Shinka program (rc={rc})", "files": files, "result": None, "rc": rc}
    tmp = STATE_DIR / f"shinka_best_cycle{cycle:04d}.swift"
    _atomic_write(tmp, str(best.get("code") or ""))
    try:
        cand_files = parse_genome_path_or_text(tmp)
    except Exception as exc:
        return {"ok": False, "error": f"Shinka best genome parse failed: {exc}", "files": files, "result": None, "rc": rc}
    pub = {}
    for col in ("public_metrics", "private_metrics"):
        try:
            obj = json.loads(best.get(col) or "{}")
            if isinstance(obj, dict):
                pub.update(obj)
        except Exception:
            pass
    metrics = {
        "combined_score": float(best.get("combined_score") or 0.0),
        "s1_tok_s": pub.get("s1_tok_s"),
        "s4_distinct_tok_s": pub.get("s4_distinct_tok_s"),
        "s1_step_ms": pub.get("s1_step_ms"),
        "s4_distinct_step_ms": pub.get("s4_distinct_step_ms"),
        "quality_passed": bool(pub.get("quality_passed", 0)),
        "target_success": bool(pub.get("target_success", 0)),
        "swap_ok": True,
        "max_peak_ram_gb": pub.get("max_peak_ram_gb"),
        "text_feedback": str(best.get("text_feedback") or ""),
        "profile_breakdown": {},
        "public": pub,
    }
    res = normalize_eval_result(metrics, True, "")
    if not res["score"]:
        res["score"] = target_score(metrics)
    log(f"[Shinka] verified best gen={best.get('generation')} score={res['score']:.4f} "
        f"S1={res.get('s1_tok_s')} S4d={res.get('s4_distinct_tok_s')} success={res.get('target_success')}")
    return {"ok": True, "error": "", "files": cand_files, "result": res, "rc": rc, "generation": best.get("generation")}


# ---------------------------------------------------------------------------
# Deliverables / state / relay
# ---------------------------------------------------------------------------

def write_deliverables(state: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline = state.get("baseline_metrics") or {}
    best = state.get("best_metrics") or {}
    status = state.get("status", "IN_PROGRESS")
    b_s1 = float(baseline.get("s1_tok_s") or 0.0)
    b_s4 = float(baseline.get("s4_distinct_tok_s") or 0.0)
    c_s1 = float(best.get("s1_tok_s") or 0.0)
    c_s4 = float(best.get("s4_distinct_tok_s") or 0.0)
    score = target_score(best)
    base_score = target_score(baseline)
    speedup = (score / base_score) if base_score > 0 else 0.0
    lines = [
        "# TTDD V3 Decode Optimizer Leaderboard",
        "",
        f"_Updated: {time.strftime('%Y-%m-%d %H:%M:%S %z')}_",
        "",
        "| Target | Baseline | Best | Hard target | Gap | Score | Speedup vs baseline | Max abs err / quality | Winning engine / cycle | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        f"| V3 S1 single-session | {b_s1:.3f} tok/s | {c_s1:.3f} tok/s | >=25.0 tok/s | {max(0.0, 25.0-c_s1):.3f} | {score:.4f} | {speedup:.3f}x | ppl={best.get('quality_passed')} | {state.get('best_engine', 'baseline')} / cycle {state.get('best_cycle', 0)} | {status} |",
        f"| V3 S4-distinct 4-session aggregate | {b_s4:.3f} tok/s | {c_s4:.3f} tok/s | >=90.0 tok/s | {max(0.0, 90.0-c_s4):.3f} | {score:.4f} | {speedup:.3f}x | quality={best.get('quality_passed')} | {state.get('best_engine', 'baseline')} / cycle {state.get('best_cycle', 0)} | {status} |",
        "",
        "Deliverables: `optimized_output/drop_in_files/` and `optimized_output/patches/apply_all_winners.patch`.",
        "",
    ]
    _atomic_write(OUT_DIR / "LEADERBOARD.md", "\n".join(lines))

    baseline_files = read_baseline_files()
    best_files = read_current_files()
    drop_root = OUT_DIR / "drop_in_files"
    if drop_root.exists():
        shutil.rmtree(drop_root)
    drop_root.mkdir(parents=True, exist_ok=True)
    patch_chunks: List[str] = []
    verified_winner = bool(best.get("correct") and best.get("quality_passed") and speedup >= 1.03)
    for rel in sorted(set(baseline_files) | set(best_files)):
        a = baseline_files.get(rel, "")
        b = best_files.get(rel, "")
        if a == b:
            continue
        if verified_winner:
            dest = drop_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(b, encoding="utf-8")
            diff = list(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
                                             fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm="\n"))
            if diff:
                patch_chunks.append(f"diff --git a/{rel} b/{rel}\n")
                patch_chunks.extend(diff)
    (OUT_DIR / "patches").mkdir(parents=True, exist_ok=True)
    _atomic_write(OUT_DIR / "patches" / "apply_all_winners.patch", "".join(patch_chunks))


def load_run_state() -> Dict[str, Any]:
    ensure_state()
    return _load_json(STATE_JSON, {
        "target_id": "v3_decode",
        "status": "IN_PROGRESS",
        "cycle": 0,
        "stagnation": 0,
        "best_score": 0.0,
        "best_engine": "baseline",
        "best_cycle": 0,
        "best_metrics": {},
        "baseline_metrics": {},
        "previous_focus": None,
        "history": [],
    })


def save_run_state(st: Dict[str, Any]) -> None:
    _save_json(STATE_JSON, st)


def _promote(st: Dict[str, Any], files: Dict[str, str], res: Dict[str, Any], engine: str, cycle: int) -> bool:
    if not res.get("correct") or not files:
        return False
    new_score = float(res.get("score") or 0.0)
    old_score = float(st.get("best_score") or 0.0)
    if new_score <= old_score + 1e-9:
        return False
    write_current_files(files)
    st["best_score"] = new_score
    st["best_engine"] = engine
    st["best_cycle"] = cycle
    st["best_metrics"] = res.get("metrics") or {}
    st["best_metrics"].setdefault("s1_tok_s", res.get("s1_tok_s"))
    st["best_metrics"].setdefault("s4_distinct_tok_s", res.get("s4_distinct_tok_s"))
    st["best_metrics"]["quality_passed"] = res.get("quality_passed")
    st["best_metrics"]["target_success"] = res.get("target_success")
    st["status"] = "SUCCESS" if is_target_success(res["metrics"] | {"target_success": res.get("target_success"), "quality_passed": res.get("quality_passed")}) else "IN_PROGRESS"
    _atomic_write(STATE_SHINKA_TASK / "initial.swift", genome_text_from_files(files))
    log(f"[PROMOTE] engine={engine} cycle={cycle} score={old_score:.4f}->{new_score:.4f} "
        f"S1={res.get('s1_tok_s')} S4d={res.get('s4_distinct_tok_s')} target_success={res.get('target_success')}")
    return True


def _write_leaderboard_safe(st: Dict[str, Any]) -> None:
    try:
        write_deliverables(st)
    except Exception as exc:
        log(f"[DELIVERABLES] warning: {exc}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="V3 decode K-Search <-> ShinkaEvolve relay daemon")
    ap.add_argument("--llm", choices=["colab", "local"], required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--target", default=None)
    ap.add_argument("--ksearch-rounds", type=int, default=2)
    ap.add_argument("--ksearch-stagnation", type=int, default=5)
    ap.add_argument("--shinka-generations", type=int, default=8)
    ap.add_argument("--shinka-islands", type=int, default=3)
    ap.add_argument("--shinka-timeout", type=int, default=28800)
    args = ap.parse_args(argv)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ensure_state()
    st = load_run_state()
    log(f"[V3-DAEMON] start llm={args.llm} resume={args.resume} max_cycles={args.max_cycles} smoke={args.smoke_test}")

    ok, msg = llm_config.probe_backend(args.llm, timeout=8)
    if not ok:
        log(f"[V3-DAEMON] LLM health failed for {args.llm}: {msg}")
        return 3
    log(f"[V3-DAEMON] LLM health OK: {msg}")
    try:
        import shinka_runner
        shinka_runner.ensure_pipeline_proxy(args.llm, log=log)
    except Exception as exc:
        log(f"[V3-DAEMON] warning: context-safe pipeline proxy not ready yet: {exc}")

    # Ensure baseline metrics exist (first run calibrates the canonical V3 baseline through the fixed gate).
    if not st.get("baseline_metrics"):
        log("[V3-DAEMON] evaluating canonical baseline via V3 fixed gate")
        base = evaluate_files(read_baseline_files(), "baseline")
        if not base.get("correct"):
            log(f"[V3-DAEMON] baseline evaluation failed: {base.get('error')}")
            return 4
        st["baseline_metrics"] = base.get("metrics") or {}
        st["best_metrics"] = dict(st["baseline_metrics"])
        st["best_score"] = target_score(st["baseline_metrics"])
        st["status"] = "SUCCESS" if is_target_success(st["baseline_metrics"]) else "IN_PROGRESS"
        save_run_state(st)
        _write_leaderboard_safe(st)
    if st.get("status") == "SUCCESS" and not args.smoke_test:
        log("[V3-DAEMON] target already satisfied in state")
        _write_leaderboard_safe(st)
        return 0

    effective_max = args.max_cycles if args.max_cycles is not None else (1 if args.smoke_test else None)
    cycles_run = 0
    smoke = bool(args.smoke_test)
    k_rounds = 1 if smoke else max(1, args.ksearch_rounds)
    s_gens = 2 if smoke else max(1, args.shinka_generations)
    s_islands = 2 if smoke else max(2, min(4, args.shinka_islands))
    s_timeout = 1800 if smoke else max(60, args.shinka_timeout)

    while True:
        if effective_max is not None and cycles_run >= effective_max:
            break
        if st.get("status") == "SUCCESS":
            break
        cycle = int(st.get("cycle") or 0) + 1
        st["cycle"] = cycle
        best_before = float(st.get("best_score") or 0.0)
        files = read_current_files()
        current_metrics = st.get("best_metrics") or {}
        log(f"[V3-DAEMON] cycle {cycle} best_score={best_before:.4f} S1={current_metrics.get('s1_tok_s')} "
            f"S4d={current_metrics.get('s4_distinct_tok_s')} status={st.get('status')}")

        try:
            focus = select_focus(args.llm, files, current_metrics, cycle, st.get("previous_focus"))
            st["previous_focus"] = focus
            save_run_state(st)
            # Leg A: K-Search focus-region batch
            k_res = run_ksearch_focus_batch(
                args.llm, files, focus, current_metrics, cycle=cycle,
                max_opt_rounds=k_rounds, stagnation_k=max(1, args.ksearch_stagnation), log_cb=log,
            )
            if k_res.get("ok"):
                _promote(st, k_res["files"], k_res["result"], "K-Search", cycle)
                save_run_state(st)
                _write_leaderboard_safe(st)
                files = read_current_files()
                current_metrics = st.get("best_metrics") or current_metrics
            else:
                log(f"[K-Search] no improvement this cycle: {k_res.get('error')}")
            # Leg B: ShinkaEvolve full-genome batch seeded from current best
            exploration = int(st.get("stagnation") or 0) >= 2
            s_res = run_v3_shinka_batch(
                args.llm, files, current_metrics, cycle=cycle,
                generations=s_gens, islands=s_islands, timeout_sec=s_timeout,
                smoke=smoke, exploration=exploration,
            )
            if s_res.get("ok"):
                _promote(st, s_res["files"], s_res["result"], "Shinka", cycle)
            else:
                log(f"[Shinka] no verified improvement: {s_res.get('error')}")
        except Exception:
            log(f"[V3-DAEMON] cycle {cycle} exception:\n{traceback.format_exc()}")
            save_run_state(st)
            return 1

        best_after = float(st.get("best_score") or 0.0)
        improvement = ((best_after / best_before) - 1.0) * 100.0 if best_before > 0 else 0.0
        stag = int(st.get("stagnation") or 0)
        if improvement >= IMPROVEMENT_PCT:
            stag = 0
        else:
            stag += 1
        st["stagnation"] = stag
        if st.get("status") != "SUCCESS":
            st["status"] = "IN_PROGRESS"
        st.setdefault("history", []).append({
            "cycle": cycle, "focus": focus, "best_before": best_before,
            "best_after": best_after, "improvement_pct": improvement,
            "stagnation": stag, "best_engine": st.get("best_engine"),
            "s1_tok_s": (st.get("best_metrics") or {}).get("s1_tok_s"),
            "s4_distinct_tok_s": (st.get("best_metrics") or {}).get("s4_distinct_tok_s"),
        })
        save_run_state(st)
        _write_leaderboard_safe(st)
        cycles_run += 1
        log(f"[V3-DAEMON] cycle {cycle} end best={best_after:.4f} improvement={improvement:.2f}% "
            f"stagnation={stag}/{STAGNATION_LIMIT} status={st.get('status')}")
        if stag >= STAGNATION_LIMIT:
            log("[V3-DAEMON] stagnation K=5 -> STALLED_RESET (re-profile + fresh autonomous discovery; not converged)")
            st["stagnation"] = 0
            st["status"] = "STALLED_RESET" if st.get("status") != "SUCCESS" else "SUCCESS"
            st["previous_focus"] = None
            save_run_state(st)
            _write_leaderboard_safe(st)
        if smoke:
            break

    _write_leaderboard_safe(st)
    log(f"[V3-DAEMON] exit cycles_run={cycles_run} status={st.get('status')}")
    return 0 if (st.get("status") == "SUCCESS" or effective_max is not None or smoke) else 1
