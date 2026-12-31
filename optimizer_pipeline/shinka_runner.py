#!/usr/bin/env python3
"""ShinkaEvolve batch runner for isolated optimizer_pipeline targets.

Runs the repository's existing `.venv-shinka/bin/shinka_run` against a generated
task folder, routing LLM traffic through the pipeline's context-safe proxy on
127.0.0.1:8901 (90% session budget + handover/rotation), never directly to :8888.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
TASKS_DIR = PIPELINE_DIR / "tasks"
LOGS_DIR = PIPELINE_DIR / "logs"
SHINKA_RUN = REPO_ROOT / ".venv-shinka" / "bin" / "shinka_run"
PROXY_PORT = 8901
PROXY_URL = f"http://127.0.0.1:{PROXY_PORT}/v1"
EMBED_MODEL_SPEC = f"local/bge-small-en-v1.5@{PROXY_URL}"

import evaluator_core  # noqa: E402
import harness  # noqa: E402
import llm_config  # noqa: E402

TASK_SYS_MSG = (
    "You are evolving one isolated performance-critical source file from an Apple Silicon LLM inference codebase. "
    "The genome is a complete source file enclosed in EVOLVE-BLOCK-START/EVOLVE-BLOCK-END comments. "
    "Keep the same language and all public symbols/signatures. Optimize for the lowest verified mean latency measured "
    "by the benchmark harness while preserving exact golden numerical behavior (100% correctness, no NaN/Inf). "
    "Apple Silicon rules: Metal threadgroup memory <= 32 KB; use simdgroup reductions / simdgroup_matrix MMA; "
    "coalesce unified-memory reads and avoid bank conflicts; watch ARMv8/v9 NEON register pressure; use compiler "
    "vectorization diagnostics (-Rpass-missed=loop-vectorize) when available. Do not add dependencies that are not "
    "available locally and do not change interfaces expected by the benchmark driver."
)


def _pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _health(timeout: float = 1.5) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/health", timeout=timeout) as r:
            if r.status == 200:
                data = json.loads(r.read().decode("utf-8", "replace"))
                return data if isinstance(data, dict) else None
    except Exception:
        return None
    return None


def _proxy_pid_path(llm: str) -> Path:
    return LOGS_DIR / f"optimizer_shinka_proxy_{llm}.pid"


def _stop_proxy(llm: str) -> None:
    pid_path = _proxy_pid_path(llm)
    try:
        pid = int(pid_path.read_text().strip())
    except Exception:
        pid = None
    for other in ("local", "colab"):
        p2 = _proxy_pid_path(other)
        if p2.exists() and other != llm:
            try:
                opid = int(p2.read_text().strip())
                if opid > 1 and _pid_alive(opid):
                    os.kill(opid, signal.SIGTERM)
                p2.unlink(missing_ok=True)
            except Exception:
                pass
    if pid and _pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.time() + 5
        while time.time() < deadline and _pid_alive(pid):
            time.sleep(0.2)
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    try:
        pid_path.unlink(missing_ok=True)
    except Exception:
        pass
    time.sleep(0.2)


def ensure_pipeline_proxy(llm: str, *, log: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Ensure the pipeline's dedicated context-safe proxy is running for `llm`."""
    log = log or (lambda m: print(m, flush=True))
    llm = llm.strip().lower()
    backend = llm_config.get_backend(llm, force_reload=True)
    expected_provider = "unsloth" if llm == "local" else "nano"
    h = _health()
    if h and h.get("status") == "ok" and h.get("provider") == expected_provider and h.get("base_url") == backend["base_url"] and h.get("model_id") == backend["model"]:
        return h
    if h is not None or _proxy_pid_path(llm).exists() or _proxy_pid_path("colab" if llm == "local" else "local").exists():
        _stop_proxy(llm)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stdout_path = LOGS_DIR / f"optimizer_shinka_proxy_{llm}.stdout.log"
    out = stdout_path.open("ab")
    env = os.environ.copy()
    env["OPTIMIZER_LLM"] = llm
    proc = subprocess.Popen(
        [str(PIPELINE_DIR / ".venv" / "bin" / "python"), str(PIPELINE_DIR / "shinka_proxy.py"),
         "--llm", llm, "--port", str(PROXY_PORT)],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    out.close()
    _proxy_pid_path(llm).write_text(str(proc.pid))
    deadline = time.time() + 25
    last = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"optimizer shinka proxy exited early rc={proc.returncode}; see {stdout_path}")
        h = _health()
        last = h
        if h and h.get("status") == "ok" and h.get("provider") == expected_provider and h.get("base_url") == backend["base_url"]:
            log(f"[Shinka] pipeline context-safe proxy ready at {PROXY_URL} provider={expected_provider} base_url={backend['base_url']}")
            return h
        time.sleep(0.4)
    raise RuntimeError(f"optimizer shinka proxy did not become ready on port {PROXY_PORT}: {last}")


def write_shinka_config(task_dir: Path, target_id: str, llm: str, *, islands: int, cycle: int, smoke: bool = False) -> Path:
    backend = llm_config.get_backend(llm, force_reload=True)
    model_id = str(backend.get("model") or "local-model")
    model_spec = f"local/{model_id}@{PROXY_URL}"
    cfg = {
        "max_evaluation_jobs": 1,
        "max_proposal_jobs": 2,
        "max_db_workers": 2,
        "db_config": {
            "num_islands": int(max(1, islands)),
            "archive_size": 40,
            "elite_selection_ratio": 0.3,
            "num_archive_inspirations": 1,
            "num_top_k_inspirations": 1,
            "migration_interval": 12,
            "migration_rate": 0.1,
            "island_elitism": True,
            "enforce_island_separation": True,
            "parent_selection_strategy": "weighted",
            "parent_selection_lambda": 10.0,
        },
        "evo_config": {
            "task_sys_msg": TASK_SYS_MSG,
            "patch_types": ["diff", "full", "cross"],
            "patch_type_probs": [0.35, 0.45, 0.20],
            "max_patch_resamples": 1,
            "max_patch_attempts": 1,
            "max_novelty_attempts": 1,
            "job_type": "local",
            "language": "swift",
            "llm_models": [model_spec],
            "llm_dynamic_selection": "ucb1",
            "llm_dynamic_selection_kwargs": {"exploration_coef": 1.0, "cost_aware_coef": 1.0},
            "llm_kwargs": {"temperatures": [0.0, 0.5, 1.0], "reasoning_efforts": ["disabled"], "max_tokens": 6144},
            # Smoke tests skip optional meta/novelty LLM calls to verify the relay quickly.
            "meta_rec_interval": None if smoke else 32,
            "meta_llm_models": [] if smoke else [model_spec],
            "meta_llm_kwargs": {"temperatures": [0.0], "max_tokens": 2048},
            "meta_max_recommendations": 5,
            "sample_single_meta_rec": not smoke,
            "novelty_llm_models": [] if smoke else [model_spec],
            "novelty_llm_kwargs": {"temperatures": [0.0], "max_tokens": 2048},
            "embedding_model": EMBED_MODEL_SPEC,
            "code_embed_sim_threshold": 1.01,
            "use_text_feedback": True,
            "max_api_costs": 20.0,
        },
        "job_config": {
            "time": "08:00:00",
            "eval_verbose": True,
            "python_executable": str(REPO_ROOT / ".venv-shinka" / "bin" / "python"),
        },
    }
    path = task_dir / f"shinka_config_{target_id}_cycle{int(cycle):04d}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return path


def _run_with_timeout(cmd: List[str], *, env: Dict[str, str], cwd: Path, log_path: Path, timeout: int) -> int:
    out = log_path.open("ab")
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    out.close()
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        return 124


def extract_best_from_programs_db(results_dir: Path) -> Optional[Dict[str, Any]]:
    db = results_dir / "programs.sqlite"
    if not db.exists():
        return None
    try:
        con = sqlite3.connect(str(db), timeout=10)
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT id, code, generation, combined_score, correct, public_metrics, private_metrics, text_feedback FROM programs").fetchall()
        con.close()
    except Exception:
        return None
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


def run_shinka_batch(
    target_id: str,
    llm: str,
    *,
    seed_source: str,
    generations: int = 2,
    islands: int = 2,
    cycle: int = 0,
    timeout_sec: int = 28800,
    smoke: bool = False,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Seed Shinka with `seed_source` and run a multi-island generation batch."""
    log = log or (lambda m: print(m, flush=True))
    task_dir = TASKS_DIR / target_id
    meta = json.loads((task_dir / "meta.json").read_text())
    ensure_pipeline_proxy(llm, log=log)

    # Handoff artifact: wrap target body in EVOLVE markers and seed this task folder.
    initial_path = task_dir / "initial.swift"
    initial_path.write_text(harness.make_genome(seed_source), encoding="utf-8")
    config_path = write_shinka_config(task_dir, target_id, llm, islands=islands, cycle=cycle, smoke=smoke)
    results_dir = task_dir / "shinka_runs" / f"cycle_{int(cycle):04d}"
    if results_dir.exists():
        shutil.rmtree(results_dir, ignore_errors=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"shinka_{target_id}_cycle{int(cycle):04d}_{int(time.time())}.log"

    cmd = [
        str(SHINKA_RUN),
        "--task-dir", str(task_dir),
        "--results_dir", str(results_dir),
        "--num_generations", str(max(1, int(generations))),
        "--config-fname", config_path.name,
        "--max-evaluation-jobs", "1",
        "--max-proposal-jobs", "2",
        "--max-db-workers", "2",
    ]
    env = llm_config.env_for_llm(llm)
    env.setdefault("SHINKA_LLM_TIMEOUT", "604800")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_TIME", "604800")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_TRIES", "3")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_VALUE", "5")
    env.setdefault("SHINKA_LLM_MAX_RETRIES", "1")
    env["OPTIMIZER_LLM"] = llm
    log(
        f"[Shinka] target={target_id} llm={llm} generations={generations} islands={islands} "
        f"results_dir={results_dir} cmd={' '.join(cmd)}"
    )
    t0 = time.time()
    rc = _run_with_timeout(cmd, env=env, cwd=REPO_ROOT, log_path=log_path, timeout=int(timeout_sec))
    elapsed = time.time() - t0
    log(f"[Shinka] shinka_run rc={rc} elapsed={elapsed:.1f}s log={log_path}")

    best = extract_best_from_programs_db(results_dir)
    if not best:
        return {
            "ok": False,
            "error": f"no correct Shinka program found (rc={rc}); see {log_path}",
            "source": seed_source,
            "best": None,
            "rc": rc,
            "results_dir": str(results_dir),
        }
    genome_text = str(best.get("code") or "")
    source = harness.extract_candidate_source_text(genome_text)
    res = evaluator_core.evaluate_source(target_id, source)
    if not res.get("correct"):
        return {
            "ok": False,
            "error": f"Shinka best failed unified bench_runner verification: {res.get('error')}",
            "source": seed_source,
            "best": res,
            "rc": rc,
            "results_dir": str(results_dir),
        }
    log(
        f"[Shinka] verified best generation={best.get('generation')} "
        f"shinka_score={best.get('combined_score')} bench_speedup={float(res.get('speedup') or 0):.4f}x "
        f"latency_ms={res.get('candidate_mean_ms')}"
    )
    return {
        "ok": True,
        "error": "",
        "source": source,
        "best": {
            "round": int(best.get("generation") or 0),
            "correct": True,
            "speedup": float(res.get("speedup") or 0.0),
            "candidate_mean_ms": res.get("candidate_mean_ms"),
            "baseline_mean_ms": res.get("baseline_mean_ms"),
            "max_abs_err": res.get("max_abs_err"),
            "max_rel_err": res.get("max_rel_err"),
            "workloads": res.get("workloads") or [],
            "text_feedback": res.get("text_feedback") or "",
            "shinka_combined_score": best.get("combined_score"),
        },
        "rc": rc,
        "results_dir": str(results_dir),
    }
