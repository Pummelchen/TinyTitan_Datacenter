#!/usr/bin/env python3
"""ShinkaEvolve evaluator for the 4-node M2 TTDD V3 engine.

Contract:
    evaluate.py --program_path <genome.swift> --results_dir <dir>
Writes metrics.json (first) then correct.json.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

def _find_task_dir() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [here] + list(here.parents) + [Path.cwd() / "shinka_task"]
    for cand in candidates:
        if (cand / "genome_codec.py").exists() and (cand / "benchmark_gate" / "collect_gate.py").exists():
            return cand.resolve()
    raise RuntimeError(f"cannot locate shinka_task harness directory from {__file__}")

TASK_DIR = _find_task_dir()
REPO_ROOT = TASK_DIR.parent
sys.path.insert(0, str(TASK_DIR))
sys.path.insert(0, str(TASK_DIR / "benchmark_gate"))

import genome_codec as gc  # noqa: E402
import collect_gate as cg  # noqa: E402
import provider_config as pc  # noqa: E402

REMOTE_REPO_ROOT = "~/Downloads/TTDD"
REMOTE_PACKAGE_ROOT = "~/Downloads/TTDD/V3"
BUILD_CMD = (
    "cd ~/Downloads/TTDD/V3 && swift build -c release --build-tests "
    "-Xswiftc -O -Xswiftc -enable-testing -Xswiftc -target-cpu -Xswiftc apple-m2 "
    "-Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2"
)
LOCAL_LLM_BASE_URL = "http://127.0.0.1:8888/v1"
LOCAL_LLM_MODEL_ID = "dendriteholdings/Ingot-VIII-35B"
LOCAL_LLM_API_KEY_ENV = "LOCAL_LLM_API_KEY"
TARGET_S1_TOK_S = 25.0
TARGET_S4_DISTINCT_TOK_S = 90.0
TARGET_WEIGHT_S1 = 0.40
TARGET_WEIGHT_S4 = 0.60
PEAK_RAM_LIMIT_KB = cg.PEAK_RAM_LIMIT_KB
GOLDEN_PATH = TASK_DIR / "benchmark_gate" / "golden_baseline.json"
BASELINE_METRICS_PATH = TASK_DIR / "baseline_metrics.json"
REPAIR_LOG_PATH = TASK_DIR / "logs" / "repair_spend.jsonl"
LIVE_STAGE_LOG = TASK_DIR / "logs" / "live_stage.log"


def stage_log(tag: str, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{tag}] {msg}"
    try:
        LIVE_STAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with LIVE_STAGE_LOG.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def load_dotenv() -> None:
    env_path = TASK_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def safe_write_results(results_dir: Path, metrics: Dict[str, Any], correct: bool, error: str) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    # Validate schema before writing.
    score = metrics.get("combined_score", 0.0)
    if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
        metrics["combined_score"] = 0.0
    metrics.setdefault("public", {})
    metrics.setdefault("private", {})
    metrics.setdefault("extra_data", {})
    metrics.setdefault("text_feedback", "")
    if not isinstance(metrics["public"], dict):
        metrics["public"] = {}
    if not isinstance(metrics["private"], dict):
        metrics["private"] = {}
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (results_dir / "correct.json").write_text(json.dumps({"correct": bool(correct), "error": error}, indent=2))


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def sync_candidate_to_remote(changed: List[str], added: List[str], deleted: List[str]) -> None:
    workspace = TASK_DIR / "build_cache" / "workspace"
    upload_paths = sorted(set(changed + added))
    if upload_paths:
        list_path = TASK_DIR / "build_cache" / "upload_files.txt"
        list_path.write_text("\n".join(upload_paths) + "\n")
        tar_cmd = ["tar", "-cf", "-", "-C", str(workspace), "-T", str(list_path)]
        ssh_cmd = ["ssh", "-o", "BatchMode=yes", "node1", f"tar xf - -C {REMOTE_REPO_ROOT}"]
        p1 = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p2 = subprocess.Popen(ssh_cmd, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p1.stdout:
            p1.stdout.close()
        out2, err2 = p2.communicate(timeout=120)
        err1 = p1.stderr.read() if p1.stderr else b""
        p1.wait(timeout=30)
        if p1.returncode != 0 or p2.returncode != 0:
            raise RuntimeError(f"remote source sync failed: tar={p1.returncode} ssh={p2.returncode} {err1[-500:]!r} {err2[-500:]!r}")
    if deleted:
        args = " ".join(shlex.quote(p) for p in sorted(set(deleted)))
        cmd = f"cd {REMOTE_REPO_ROOT} && rm -f -- {args}"
        p = cg.ssh("node1", cmd, timeout=60)
        if p.returncode != 0:
            raise RuntimeError(f"remote delete sync failed: {p.stderr[-500:]}")


def compile_release() -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "node1", BUILD_CMD],
        capture_output=True,
        text=True,
        timeout=900,
    )


def _referenced_files(stderr: str, files: Dict[str, str]) -> List[str]:
    found = []
    for rel in files:
        if rel in stderr or Path(rel).name in stderr:
            found.append(rel)
    if not found:
        # Pick files whose basename appears in error paths.
        for m in re.finditer(r"(?:\.\./)*([A-Za-z0-9_./+-]+\.(?:swift|c|h|metal))", stderr):
            cand = m.group(1)
            for rel in files:
                if rel.endswith(cand) or Path(rel).name == Path(cand).name:
                    if rel not in found:
                        found.append(rel)
    return found[:6]


def repair_candidate_with_api(program_path: Path, stderr: str, attempt: int) -> bool:
    load_dotenv()
    # Route repair through the Shinka context-safe proxy so it uses the active
    # provider (unsloth or nano) and obeys the 90% session budget.
    prof = pc.resolve_profile()
    key = pc.get_api_key(prof)
    base_url = (os.environ.get("SHINKA_LLM_SHIM_URL") or pc.PROXY_URL).rstrip("/")
    model_id = prof["model_id"]
    try:
        files, errors = gc.parse_genome(program_path)
        if errors:
            return False
        refs = _referenced_files(stderr, files)
        if not refs:
            # Include the smallest few files as fallback context without exceeding context budget.
            refs = sorted(files, key=lambda r: len(files[r]))[:3]
        max_refs = max(1, int(os.environ.get("SHINKA_REPAIR_MAX_FILES", "4")))
        max_file_chars = max(4000, int(os.environ.get("SHINKA_REPAIR_FILE_CHARS", "50000")))
        refs = refs[:max_refs]
        snippets = []
        for rel in refs:
            text = files[rel]
            if len(text) > max_file_chars:
                text = text[:max_file_chars] + "\n// [truncated by repair budget]\n"
            snippets.append(f"=== FILE: {rel} ===\n{text}\n=== END FILE: {rel} ===")
        prompt = (
            "The Swift/C/Metal package failed to compile. Fix the compiler errors with minimal, exact edits. "
            "Return ONLY full corrected contents for the files you change, using this exact format per file:\n"
            "=== FILE: <relative/path> ===\n<full corrected file content>\n=== END FILE: <relative/path> ===\n"
            "Paths must be under V3/Sources/TTDDv3/, V3/Sources/MetalBackendV2/, V3/Sources/TB4NetC/ or V3/Sources/TTDDMemoryBandwidth/.\n\n"
            f"Compile stderr tail:\n{stderr[-12000:]}\n\nRelevant current files:\n" + "\n\n".join(snippets)
        )
        import requests

        body = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "You are a compiler error repair assistant. Output only the requested file blocks."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 8192,
            "temperature": 0,
        }
        t0 = time.time()
        stage_log(
            "REPAIR",
            f"attempt={attempt} provider={prof['name']} endpoint={base_url} model={model_id} "
            f"files={refs} prompt_chars={len(prompt)}",
        )
        r = requests.post(
            base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
            timeout=prof.get("request_timeout"),
        )
        r.raise_for_status()
        data = r.json()
        content = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage", {})
        # Local hosted LLM: zero external API cost.
        cost = 0.0
        REPAIR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REPAIR_LOG_PATH.open("a") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "attempt": attempt,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "est_cost_usd": cost,
                "elapsed_sec": time.time() - t0,
            }) + "\n")
        # Parse returned file blocks.
        pattern = re.compile(
            r"=== FILE:\s*(.+?)\s*===\s*\n(.*?)\n?=== END FILE:\s*\1\s*===",
            re.DOTALL,
        )
        updates = {m.group(1).strip(): m.group(2) for m in pattern.finditer(content)}
        if not updates:
            # Fallback looser parser
            matches = list(re.finditer(r"=== FILE:\s*(.+?)\s*===", content))
            for i, m in enumerate(matches):
                rel = m.group(1).strip()
                start = m.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
                chunk = content[start:end]
                chunk = re.sub(r"\n?=== END FILE:.*?===\s*$", "", chunk, flags=re.DOTALL)
                updates[rel] = chunk.lstrip("\n")
        applied = False
        for rel, text in updates.items():
            rel = rel.strip()
            if not gc._is_allowed_path(rel):
                continue
            if not text.endswith("\n"):
                text += "\n"
            if files.get(rel) != text:
                files[rel] = text
                applied = True
        if not applied:
            stage_log("REPAIR", f"attempt={attempt} applied=0")
            return False
        # Repack candidate genome to program_path preserving deterministic order.
        chunks = ["// EVOLVE-BLOCK-START\n"]
        for rel in sorted(files):
            chunks.append(f"=== FILE: {rel} ===\n")
            body_text = files[rel]
            body_text = re.sub(r"(?m)^\s*//\s*EVOLVE-BLOCK-(START|END)\s*$", "// [escaped-marker] EVOLVE-BLOCK", body_text)
            chunks.append(body_text if body_text.endswith("\n") else body_text + "\n")
        chunks.append("// EVOLVE-BLOCK-END\n")
        program_path.write_text("".join(chunks), encoding="utf-8")
        stage_log("REPAIR", f"attempt={attempt} applied_files={sorted(updates)}")
        return True
    except Exception as e:
        stage_log("REPAIR", f"attempt={attempt} error={e}")
        return False


def build_with_repair(program_path: Path) -> Tuple[bool, str, int]:
    """Returns (ok, stderr, repair_attempts_used)."""
    last_stderr = ""
    repairs_used = 0
    for attempt in range(3):  # initial + 2 repairs
        stage_log("COMPILE", f"attempt={attempt} sync_sha256_delta -> node1 swift build -c release --build-tests")
        changed, added, deleted = gc.unpack_to_workspace(program_path, TASK_DIR)
        sync_candidate_to_remote(changed, added, deleted)
        if os.environ.get("SHINKA_CALIBRATE_BUILD") == "1" and attempt == 0:
            # Touch one mutable engine file to include a representative incremental compile in baseline timing.
            cg.ssh("node1", f"touch {REMOTE_PACKAGE_ROOT}/Sources/TTDDv3/V3ThreadTopology.swift", timeout=30)
        try:
            p = compile_release()
        except subprocess.TimeoutExpired:
            stage_log("COMPILE", "timeout 900s")
            return False, "compile timeout (900s)", repairs_used
        if p.returncode == 0:
            stage_log("COMPILE", f"success attempt={attempt}")
            # Remove warnings clutter from tail; success.
            return True, "", repairs_used
        last_stderr = (p.stderr or "") + "\n" + (p.stdout or "")
        stage_log("COMPILE", f"failure attempt={attempt} rc={p.returncode} stderr_tail={last_stderr[-500:].replace(chr(10),' ')}")
        if attempt < 2:
            repairs_used += 1
            repaired = repair_candidate_with_api(program_path, last_stderr, attempt + 1)
            if not repaired:
                break
    return False, last_stderr[-12000:], repairs_used


def load_golden() -> Dict[str, Any]:
    if GOLDEN_PATH.exists():
        return json.loads(GOLDEN_PATH.read_text())
    return {}


def load_baseline() -> Dict[str, Any]:
    if BASELINE_METRICS_PATH.exists():
        try:
            return json.loads(BASELINE_METRICS_PATH.read_text())
        except Exception:
            return {}
    return {}


def _ratio(num, den, default=1.0, cap=None):
    try:
        num = float(num); den = float(den)
    except Exception:
        return default
    if not (math.isfinite(num) and math.isfinite(den)):
        return default
    if den <= 0.0:
        return default
    r = num / den
    if cap is not None:
        r = max(0.0, min(cap, r))
    return r


def compute_cache_ratio(metrics: Dict[str, Any], baseline: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    # Cache hit/miss budget sub-metrics from V3-T1.1 / V3-T1.2 telemetry.
    components = {}
    if baseline.get("baseline_cache_s4_hit_rate_pct") is not None:
        hr = _ratio(metrics.get("cache_s4_hit_rate_pct"), baseline.get("baseline_cache_s4_hit_rate_pct"), 1.0, cap=2.0)
        mr = _ratio(
            (float(baseline.get("baseline_cache_s4_misses_per_token") or 0.0) + 0.1),
            (float(metrics.get("cache_s4_misses_per_token") or 0.0) + 0.1),
            1.0, cap=3.0,
        )
        nr = _ratio(
            (float(baseline.get("baseline_cache_s4_nvme_mb_per_token") or 0.0) + 0.1),
            (float(metrics.get("cache_s4_nvme_mb_per_token") or 0.0) + 0.1),
            1.0, cap=3.0,
        )
        base_pref = baseline.get("baseline_cache_s4_prefetch_precision_pct")
        pr = _ratio(metrics.get("cache_s4_prefetch_precision_pct"), base_pref, 1.0, cap=2.0) if base_pref else 1.0
        components = {
            "hit_rate_ratio": hr,
            "misses_ratio": mr,
            "nvme_bytes_ratio": nr,
            "prefetch_precision_ratio": pr,
        }
        ratio = 0.40 * hr + 0.25 * mr + 0.25 * nr + 0.10 * pr
        ratio = max(0.0, min(3.0, ratio))
    else:
        ratio = 1.0
    return ratio, components


def compute_score(metrics: Dict[str, Any], baseline: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """Target-attainment score for the locked V3 decode targets.

    Score is relative to the hard targets (S1 25 tok/s, S4-distinct 90 tok/s);
    success is a conjunction of both targets plus the quality/zero-swap gates.
    Historical baseline ratios are retained in feedback/history only.
    """
    s1 = float(metrics.get("s1_tok_s") or 0.0)
    s4d = float(metrics.get("s4_distinct_tok_s") or 0.0)
    s1_target = s1 / TARGET_S1_TOK_S
    s4_target = s4d / TARGET_S4_DISTINCT_TOK_S
    score = TARGET_WEIGHT_S1 * s1_target + TARGET_WEIGHT_S4 * s4_target
    q = metrics.get("quality") or {}
    quality_ok = bool(metrics.get("quality_passed", False))
    swap_ok = bool(metrics.get("swap_ok", True))
    target_success = bool(s1 >= TARGET_S1_TOK_S and s4d >= TARGET_S4_DISTINCT_TOK_S and quality_ok and swap_ok)
    base_decode = float(baseline.get("baseline_decode_tok_s") or baseline.get("s1_tok_s") or 0.0)
    base_s4d = float(baseline.get("baseline_s4_distinct_tok_s") or baseline.get("s4_distinct_tok_s") or 0.0)
    return score, {
        "score_formula": "0.40*(s1/25.0)+0.60*(s4_distinct/90.0); hard gate required",
        "target_s1_tok_s": TARGET_S1_TOK_S,
        "target_s4_distinct_tok_s": TARGET_S4_DISTINCT_TOK_S,
        "s1_tok_s": s1,
        "s4_distinct_tok_s": s4d,
        "s1_target_ratio": s1_target,
        "s4_distinct_target_ratio": s4_target,
        "s1_target_gap_tok_s": max(0.0, TARGET_S1_TOK_S - s1),
        "s4_distinct_target_gap_tok_s": max(0.0, TARGET_S4_DISTINCT_TOK_S - s4d),
        "target_success": target_success,
        "quality_passed": quality_ok,
        "swap_ok": swap_ok,
        "baseline_decode_tok_s": base_decode or None,
        "baseline_s4_distinct_tok_s": base_s4d or None,
        "weights": {"s1_target_progress": TARGET_WEIGHT_S1, "s4_distinct_target_progress": TARGET_WEIGHT_S4},
    }


def format_text_feedback(
    metrics: Dict[str, Any],
    baseline: Dict[str, Any],
    score_info: Dict[str, Any],
    status: str,
) -> str:
    lines = [f"Objective telemetry (physics only; status={status}):"]
    if status == "correct":
        s1v = float(metrics.get("s1_tok_s") or 0.0)
        s4dv = float(metrics.get("s4_distinct_tok_s") or 0.0)
        lines.append(f"combined_score: {metrics.get('combined_score'):.6f} (target-attainment; success requires BOTH targets + quality/zero-swap)")
        lines.append(
            f"HARD TARGETS: S1={s1v:.3f}/{TARGET_S1_TOK_S:.1f} tok/s (gap {max(0.0, TARGET_S1_TOK_S-s1v):.3f}); "
            f"S4-distinct={s4dv:.3f}/{TARGET_S4_DISTINCT_TOK_S:.1f} tok/s (gap {max(0.0, TARGET_S4_DISTINCT_TOK_S-s4dv):.3f}); "
            f"target_success={bool(s1v >= TARGET_S1_TOK_S and s4dv >= TARGET_S4_DISTINCT_TOK_S and metrics.get('quality_passed'))}"
        )
        lines.append(f"Prefill tok/s: {metrics.get('prefill_tok_s'):.3f} (baseline {baseline.get('baseline_prefill_tok_s', 'n/a')})")
        lines.append(f"Decode tok/s S1: {metrics.get('s1_tok_s'):.3f} (baseline {baseline.get('baseline_decode_tok_s', 'n/a')})")
        lines.append(f"Decode tok/s S4 aggregate: {metrics.get('s4_tok_s'):.3f}")
        lines.append(f"S4-distinct tok/s: {metrics.get('s4_distinct_tok_s'):.3f} (baseline {baseline.get('baseline_s4_distinct_tok_s', 'n/a')})")
        lines.append(
            f"Tree-MTP tok/s: single={metrics.get('tree_mtp_single_tok_s'):.3f} "
            f"four-session={metrics.get('tree_mtp_four_tok_s'):.3f} "
            f"(baseline {baseline.get('baseline_tree_mtp_single_tok_s', 'n/a')} / {baseline.get('baseline_tree_mtp_four_tok_s', 'n/a')})"
        )
        lines.append(
            f"Cache S4: hit_rate={metrics.get('cache_s4_hit_rate_pct')}% "
            f"misses/token={metrics.get('cache_s4_misses_per_token')} "
            f"nvme_MB/token={metrics.get('cache_s4_nvme_mb_per_token')} "
            f"prefetch_precision={metrics.get('cache_s4_prefetch_precision_pct')}% "
            f"resolve_total_ms/token={metrics.get('cache_s4_resolve_total_ms_per_token')}"
        )
        lines.append(f"S1 step ms: {metrics.get('s1_step_ms'):.3f} | S4 step ms: {metrics.get('s4_step_ms'):.3f}")
        lines.append(
            f"Latency p50/p95 ms: S1={metrics.get('s1_p50_ms')}/{metrics.get('s1_p95_ms')} | "
            f"S4={metrics.get('s4_p50_ms')}/{metrics.get('s4_p95_ms')}"
        )
        bw = metrics.get("bandwidth_util_pct")
        lines.append(f"M2 memory bandwidth utilization: {bw:.2f}% of 100 GB/s/node" if isinstance(bw, (int, float)) else "M2 memory bandwidth utilization: unavailable")
        lines.append(
            f"Compute vs inter-node sync wait (S4): compute={metrics.get('compute_pct_s4')}% wait={metrics.get('sync_wait_pct_s4')}%"
        )
        lines.append(
            f"Peak unified RSS KB per node: {metrics.get('peak_ram_kb')}; max={metrics.get('max_peak_ram_kb')} KB "
            f"(limit {PEAK_RAM_LIMIT_KB} KB = 6.00 GB/node, KV disk cache ok={metrics.get('kv_disk_ok')})"
        )
        lines.append(f"Swapout deltas node1..4: {metrics.get('swapouts_delta_vmstat')}; window={metrics.get('swapouts_delta_window')}")
        lines.append(f"Golden greedy outputs matched: {metrics.get('golden_matched')}; quality gate passed: {metrics.get('quality_passed')}")
        prof = metrics.get("profile_breakdown") or {}
        if isinstance(prof, dict) and prof:
            lines.append(
                "Profile: "
                + " ".join(f"{k}={v}" for k, v in sorted(prof.items()) if v is not None)
            )
        lines.append(
            "Optimization directive: increase verified decode tok/s toward BOTH S1>=25 and S4-distinct>=90; "
            "do not trade away exact all-MXFP4 quality, 2,048-token holdout thresholds, zero swap, or 6 GB/node RSS. "
            "Use structural changes (sync/event reduction, CPU/GPU overlap, cache/DMA hiding, dispatch fusion, ring scheduling)."
        )
    else:
        err = metrics.get("error_detail") or metrics.get("error") or "evaluation rejected"
        lines.append(f"Rejected: {err[:4000]}")
    return "\n".join(lines)


def main(program_path: Path, results_dir: Path) -> int:
    load_dotenv()
    metrics: Dict[str, Any] = {
        "combined_score": 0.0,
        "public": {},
        "private": {},
        "extra_data": {},
        "text_feedback": "",
    }
    correct = False
    error = ""
    lock_path = TASK_DIR / "build_cache" / "eval.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        t_start = time.time()
        baseline = load_baseline()
        golden = load_golden()

        # 1. Validate genome and structural novelty check.
        baseline_files = gc.load_baseline_files(TASK_DIR)
        files, parse_errors = gc.parse_genome(program_path)
        if parse_errors:
            error = "invalid genome: " + "; ".join(parse_errors)
            metrics["error"] = error
            metrics["text_feedback"] = format_text_feedback(metrics, baseline, {}, "invalid")
            safe_write_results(results_dir, _json_clean(metrics), False, error)
            return 0
        trivial, reason = gc.is_trivial_constant_tweak(files, baseline_files)
        if trivial:
            error = f"structural novelty gate rejected candidate: {reason}"
            metrics["error"] = error
            stage_log("SCORE", f"status=rejected reason={error}")
            metrics["text_feedback"] = format_text_feedback(metrics, baseline, {}, "rejected")
            safe_write_results(results_dir, _json_clean(metrics), False, error)
            return 0
        # Fast structural sanity gate: reject truncated/mangled full rewrites before touching build cache.
        base_bytes = sum(len(v.encode("utf-8")) for v in baseline_files.values())
        cand_bytes = sum(len(v.encode("utf-8")) for v in files.values())
        deleted_files = [p for p in baseline_files if p not in files]
        if cand_bytes < max(256_000, int(0.5 * base_bytes)):
            error = f"structural sanity gate rejected candidate: genome size collapse ({cand_bytes} B < 50% of {base_bytes} B baseline)"
            metrics["error"] = error
            stage_log("SCORE", f"status=rejected reason={error}")
            metrics["text_feedback"] = format_text_feedback(metrics, baseline, {}, "rejected")
            safe_write_results(results_dir, _json_clean(metrics), False, error)
            return 0
        if len(deleted_files) > max(3, int(0.2 * len(baseline_files))):
            error = f"structural sanity gate rejected candidate: excessive file deletion ({len(deleted_files)} of {len(baseline_files)} files)"
            metrics["error"] = error
            stage_log("SCORE", f"status=rejected reason={error}")
            metrics["text_feedback"] = format_text_feedback(metrics, baseline, {}, "rejected")
            safe_write_results(results_dir, _json_clean(metrics), False, error)
            return 0

        # 2. Compile (with up to 2 DeepSeek compiler-repair attempts).
        build_ok, build_stderr, repair_used = build_with_repair(program_path)
        metrics["repair_attempts"] = repair_used
        if not build_ok:
            err_tail = build_stderr[-4000:]
            error = "compile failed after repair attempts: " + err_tail
            metrics["error"] = error
            metrics["compile_stderr_tail"] = err_tail
            metrics["text_feedback"] = format_text_feedback(metrics, baseline, {}, "compile_failed")
            # Ensure cleanup doesn't hurt; no workers launched.
            cg.kill_sweep()
            safe_write_results(results_dir, _json_clean(metrics), False, error)
            return 0

        # 3. Deploy fixed test bundle to nodes 2..4.
        try:
            stage_log("DEPLOY 4x M2", "rsync/tar test bundle node1 -> node2,node3,node4")
            cg.deploy_test_bundle()
            stage_log("DEPLOY 4x M2", "deployed")
        except Exception as e:
            stage_log("DEPLOY 4x M2", f"failed {e}")
            error = f"test bundle deploy failed: {e}"
            metrics["error"] = error
            metrics["text_feedback"] = format_text_feedback(metrics, baseline, {}, "deploy_failed")
            safe_write_results(results_dir, _json_clean(metrics), False, error)
            return 0

        # 4. Hard wall timeout = 3x baseline eval duration.
        baseline_cycle = float(baseline.get("baseline_cycle_sec") or 180.0)
        timeout_s = max(60, int(3.0 * baseline_cycle))
        tag = f"eval_{int(time.time())}_{os.getpid()}"
        gate_result = None
        parsed = None
        stage_log("BENCHMARK", f"start tag={tag} hard_timeout={timeout_s}s baseline_cycle={baseline_cycle:.1f}s")
        gate_deadline = time.time() + timeout_s
        try:
            gate_result = cg.run_fixed_gate(tag, timeout_s)
            parsed = cg.parse_gate_metrics(gate_result)
            # Known intermittent raw-L2 startup failure on this hardware: one clean retry within the same wall budget.
            if any("raw-L2" in str(e) for e in (parsed.get("errors") or [])) and time.time() < gate_deadline - 30:
                stage_log("BENCHMARK", "raw-L2 failure detected; cleanup + single retry within hard timeout budget")
                cg.kill_sweep()
                time.sleep(2)
                retry_budget = max(30, int(gate_deadline - time.time()))
                tag_retry = tag + "_retry"
                gate_result = cg.run_fixed_gate(tag_retry, retry_budget)
                parsed = cg.parse_gate_metrics(gate_result)
            stage_log("BENCHMARK", f"done wall={gate_result.get('wall_seconds',0):.1f}s errors={len(parsed.get('errors') or [])}")
        except Exception as e:
            parsed = {"errors": [f"gate exception: {e}"]}
            stage_log("BENCHMARK", f"exception {e}")
        finally:
            # Unconditional 4-node cleanup after ANY exit/timeout/crash.
            cg.kill_sweep()
            stage_log("BENCHMARK", "4-node cleanup sweep complete")

        errors = list(parsed.get("errors", []))
        if gate_result and gate_result.get("timed_out"):
            errors.append(f"hard wall timeout exceeded ({timeout_s}s)")
        if parsed.get("timed_out"):
            errors.append(f"hard wall timeout exceeded ({timeout_s}s)")

        # 5. Golden outputs / logits drift gates.
        golden_matched = True
        golden_expected = golden.get("outputs", {})
        got_outputs = parsed.get("golden_outputs") or {}
        if golden_expected:
            for key in ["seq_s1", "seq_s4", "distinct_seqs"]:
                if key in golden_expected and golden_expected[key] != got_outputs.get(key):
                    golden_matched = False
        else:
            # First baseline calibration run: record golden if correct.
            golden_matched = True
        if not parsed.get("quality_passed", False):
            errors.append("quality/logit gate failed")
        q = parsed.get("quality") or {}
        for rank, qr in q.items():
            if not qr:
                continue
            if qr.get("ppl_delta_pct") is not None and abs(float(qr["ppl_delta_pct"])) > 0.65:
                errors.append(f"rank {rank} ppl_delta_pct {qr['ppl_delta_pct']} exceeds 0.65%")
            if qr.get("greedy_agreement_pct") is not None and float(qr["greedy_agreement_pct"]) < 98.0:
                errors.append(f"rank {rank} greedy agreement {qr['greedy_agreement_pct']} < 98%")
        if not parsed.get("ram_ok", False):
            errors.append(f"peak RAM gate failed: {parsed.get('max_peak_ram_kb')} KB > {PEAK_RAM_LIMIT_KB} KB")
        if not parsed.get("swap_ok", False):
            errors.append(f"swapout gate failed: {parsed.get('swapouts_delta_vmstat')} / {parsed.get('swapouts_delta_window')}")
        if parsed.get("max_peak_ram_kb", 0) <= 0:
            errors.append("memory sampler failed (peak RSS = 0)")

        peak_ram_kb = parsed.get("peak_ram_kb") or {}
        public: Dict[str, Any] = {
            "s1_tok_s": parsed.get("s1_tok_s"),
            "s4_tok_s": parsed.get("s4_tok_s"),
            "s4_distinct_tok_s": parsed.get("s4_distinct_tok_s"),
            "s4_distinct_step_ms": parsed.get("s4_distinct_step_ms"),
            "tree_mtp_single_tok_s": parsed.get("tree_mtp_single_tok_s"),
            "tree_mtp_single_step_ms": parsed.get("tree_mtp_single_step_ms"),
            "tree_mtp_four_tok_s": parsed.get("tree_mtp_four_tok_s"),
            "tree_mtp_four_step_ms": parsed.get("tree_mtp_four_step_ms"),
            "cache_s1_hit_rate_pct": parsed.get("cache_s1_hit_rate_pct"),
            "cache_s1_misses_per_token": parsed.get("cache_s1_misses_per_token"),
            "cache_s1_nvme_mb_per_token": parsed.get("cache_s1_nvme_mb_per_token"),
            "cache_s4_hit_rate_pct": parsed.get("cache_s4_hit_rate_pct"),
            "cache_s4_misses_per_token": parsed.get("cache_s4_misses_per_token"),
            "cache_s4_nvme_mb_per_token": parsed.get("cache_s4_nvme_mb_per_token"),
            "cache_s4_prefetch_precision_pct": parsed.get("cache_s4_prefetch_precision_pct"),
            "cache_s4_resolve_total_ms_per_token": parsed.get("cache_s4_resolve_total_ms_per_token"),
            "cache_s4_resolve_dma_ms_per_token": parsed.get("cache_s4_resolve_dma_ms_per_token"),
            "cache_s4_resolve_lookup_ms_per_token": parsed.get("cache_s4_resolve_lookup_ms_per_token"),
            "prefill_tok_s": parsed.get("prefill_tok_s"),
            "prefill_ms": parsed.get("prefill_ms"),
            "s1_step_ms": parsed.get("s1_step_ms"),
            "s4_step_ms": parsed.get("s4_step_ms"),
            "s1_p50_ms": parsed.get("s1_p50_ms"),
            "s1_p95_ms": parsed.get("s1_p95_ms"),
            "s4_p50_ms": parsed.get("s4_p50_ms"),
            "s4_p95_ms": parsed.get("s4_p95_ms"),
            "bandwidth_util_pct": parsed.get("bandwidth_util_pct"),
            "bandwidth_util_pct_s1": parsed.get("bandwidth_util_pct_s1"),
            "bandwidth_util_pct_s4": parsed.get("bandwidth_util_pct_s4"),
            "sync_wait_pct_s4": (parsed.get("profiles") or {}).get("s4_sync_wait_pct"),
            "compute_pct_s4": (parsed.get("profiles") or {}).get("s4_compute_pct"),
            "sync_wait_pct_s1": (parsed.get("profiles") or {}).get("s1_sync_wait_pct"),
            "compute_pct_s1": (parsed.get("profiles") or {}).get("s1_compute_pct"),
            "peak_ram_kb": peak_ram_kb,
            "max_peak_ram_kb": parsed.get("max_peak_ram_kb"),
            "max_peak_ram_gb": (parsed.get("max_peak_ram_kb") or 0) / 1024.0 / 1024.0,
            "peak_ram_limit_kb": PEAK_RAM_LIMIT_KB,
            "peak_ram_limit_gb": PEAK_RAM_LIMIT_KB / 1024.0 / 1024.0,
            "kv_disk_ok": parsed.get("kv_disk_ok"),
            "kv_disk_flags": parsed.get("kv_disk_flags"),
            "swapouts_delta_vmstat": parsed.get("swapouts_delta_vmstat"),
            "swapouts_delta_window": parsed.get("swapouts_delta_window"),
            "quality_passed": 1 if parsed.get("quality_passed", False) else 0,
            "target_success": 1 if (
                isinstance(public_s1 := parsed.get("s1_tok_s"), (int, float)) and public_s1 >= TARGET_S1_TOK_S
                and isinstance(public_s4 := parsed.get("s4_distinct_tok_s"), (int, float)) and public_s4 >= TARGET_S4_DISTINCT_TOK_S
                and parsed.get("quality_passed", False)
            ) else 0,
            "s1_target_gap_tok_s": max(0.0, TARGET_S1_TOK_S - float(parsed.get("s1_tok_s") or 0.0)),
            "s4_distinct_target_gap_tok_s": max(0.0, TARGET_S4_DISTINCT_TOK_S - float(parsed.get("s4_distinct_tok_s") or 0.0)),
        }
        metrics.update(public)
        metrics["bandwidth_util_pct"] = parsed.get("bandwidth_util_pct")
        metrics["golden_matched"] = golden_matched
        metrics["quality_passed"] = parsed.get("quality_passed", False)
        metrics["quality"] = q
        metrics["profile_breakdown"] = parsed.get("profiles")
        metrics["plateau"] = {}
        score, score_info = compute_score(metrics, baseline)
        if errors:
            score = 0.0
        metrics["combined_score"] = score
        metrics["target_success"] = bool(score_info.get("target_success") and not errors)
        metrics["target_gaps"] = {
            "s1_tok_s": score_info.get("s1_target_gap_tok_s"),
            "s4_distinct_tok_s": score_info.get("s4_distinct_target_gap_tok_s"),
        }
        metrics["public"] = {k: v for k, v in public.items() if isinstance(v, (int, float)) and v is not None}
        metrics["private"] = dict(public)
        metrics["extra_data"] = {
            "score_components": score_info,
            "quality": q,
            "profile_breakdown": parsed.get("profiles"),
            "golden_outputs": got_outputs,
            "repair_attempts": repair_used,
            "golden_matches_baseline_sequences": golden_matched,
            "wall_seconds": gate_result.get("wall_seconds") if gate_result else None,
            "timeout_limit_sec": timeout_s,
        }
        metrics["baseline_ratios"] = score_info
        metrics["cycle_sec"] = time.time() - t_start

        if errors:
            error = "; ".join(errors)
            metrics["error"] = error
            metrics["error_detail"] = error
            stage_log("SCORE", f"status=rejected score=0.0 reason={error[:800]}")
            metrics["text_feedback"] = format_text_feedback(metrics, baseline, score_info, "rejected")
            safe_write_results(results_dir, _json_clean(metrics), False, error)
            return 0

        # Correct candidate: write metrics then correct.
        correct = True
        error = ""
        stage_log(
            "SCORE",
            f"status=correct combined_score={score:.4f} s1_tok_s={metrics.get('s1_tok_s')} "
            f"prefill_tok_s={metrics.get('prefill_tok_s')} s4_tok_s={metrics.get('s4_tok_s')} "
            f"bw_util={metrics.get('bandwidth_util_pct')} max_peak_ram_gb={metrics.get('max_peak_ram_gb')}",
        )
        metrics["text_feedback"] = format_text_feedback(metrics, baseline, score_info, "correct")
        safe_write_results(results_dir, _json_clean(metrics), True, "")
        return 0
    except Exception as e:
        error = f"evaluator exception: {e}"
        try:
            cg.kill_sweep()
        except Exception:
            pass
        metrics["error"] = error
        metrics["text_feedback"] = format_text_feedback(metrics, load_baseline(), {}, "exception")
        safe_write_results(results_dir, _json_clean(metrics), False, error)
        return 0
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--total_gens", type=int, default=None, help="Informational total generation budget from shinka_overnight.yaml")
    args = ap.parse_args()
    sys.exit(main(Path(args.program_path).resolve(), Path(args.results_dir).resolve()))
