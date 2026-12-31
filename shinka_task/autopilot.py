#!/usr/bin/env python3
"""Detached self-tuning ShinkaEvolve supervisor for TTDD 4-node M2 cluster."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parent
VENV_PY = REPO_ROOT / ".venv-shinka" / "bin" / "python"
SHINKA_RUN = REPO_ROOT / ".venv-shinka" / "bin" / "shinka_run"
RESULTS_DIR = TASK_DIR / "results" / "exp_01"
BASELINE_EVAL_DIR = TASK_DIR / "results" / "baseline_eval"
BASELINE_PATH = TASK_DIR / "baseline_metrics.json"
GOLDEN_PATH = TASK_DIR / "benchmark_gate" / "golden_baseline.json"
REPORT_PATH = REPO_ROOT / "EVOLUTION_REPORT.md"
CONFIG_PATH = TASK_DIR / "shinka_overnight.yaml"
LOG_DIR = TASK_DIR / "logs"
EVENTS_PATH = RESULTS_DIR / "monitor_events.jsonl"
STATUS_PATH = RESULTS_DIR / "live_status.json"
WEBUI_PID_PATH = TASK_DIR / "webui.pid"
WEBUI_LOG_PATH = LOG_DIR / "shinka_visualize.log"
LOCAL_LLM_BASE_URL = "http://127.0.0.1:8888/v1"
SHIM_LLM_BASE_URL = "http://127.0.0.1:8899/v1"
SHIM_CONTEXT_MAX_TOKENS = "256000"
CONTEXT_PROXY_PID_PATH = TASK_DIR / "context_proxy.pid"
LOCAL_LLM_MODEL_ID = "dendriteholdings/Ingot-VIII-35B"
EMBED_PORT = 8765
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_MODEL_ID = f"local/bge-small-en-v1.5@{LOCAL_LLM_BASE_URL}"
LOCAL_MODEL_SPEC = f"local/{LOCAL_LLM_MODEL_ID}@{SHIM_LLM_BASE_URL}"
FLASH_MODEL = LOCAL_MODEL_SPEC
LLM_REASONING = FLASH_MODEL
LLM_FAST = FLASH_MODEL
MAX_API_USD = 20.0
MAX_WALL_SEC = int(os.environ.get("SHINKA_MAX_WALL_SEC", str(7 * 24 * 3600)))  # multi-day default
BATCH_SIZE = 25

sys.path.insert(0, str(TASK_DIR))
sys.path.insert(0, str(TASK_DIR / "benchmark_gate"))
import genome_codec as gc  # noqa: E402
import collect_gate as cg  # noqa: E402
import provider_config as pc  # noqa: E402
import proxy_control  # noqa: E402

TASK_SYS_MSG = """You are evolving the TTDD V3 distributed inference engine on a 4-node Apple M2 cluster.

The candidate file is a multi-file genome container. Each file begins with a literal line `=== FILE: <relative/path> ===` and the whole container is enclosed by `// EVOLVE-BLOCK-START` and `// EVOLVE-BLOCK-END`. Allowed mutable paths are under V3/Sources/TTDDv3/, V3/Sources/MetalBackendV2/, V3/Sources/TB4NetC/, V3/Sources/TTDDMemoryBandwidth/ with .swift/.c/.h/.metal extensions. Preserve the container format and keep all files compile-consistent. Do not edit tests, prompts, model files, manifests, Package.swift flags, or quantization formats.

HARD TARGETS (both must be reached):
- S1 single-session decode >= 25.0 tok/s (<= 40.0 ms/step) on canonical prompt "difference swift vs c++ in detail in 10 chapters"
- S4 four-session distinct-prompt continuous batching >= 90.0 tok/s aggregate (<= 44.4 ms/step) on the locked V3/BENCHMARK_PROMPTS.md prompts
- Exact all-MXFP4 / TP4 quality gate PASS (ppl_delta_pct <= 0.65%, greedy_agreement_pct >= 98.0%), zero NaN/Inf, zero swapout delta on all four nodes, peak RSS <= 6.00 GB/node with Tier-3 KV disk cache active.
No quantization downgrade of Nano and no quality-losing format change.

Physical platform facts (roofline charter, no architectural direction prescribed):
- 4x Apple M2 nodes, 8 GiB unified memory each; raw-L2 Thunderbolt ring (EtherType 0x88B5; no TCP/UDP for tensor traffic), nominal unified memory bandwidth ~100 GB/s per node.
- Fixed workload: deterministic greedy inference; evaluator reports S1, S4 fork, S4-distinct, Tree-MTP, cache hit/miss/NVMe/prefetch/resolve telemetry, sync-wait/compute %, bandwidth utilization %, peak RSS per node.

Objective to maximize: combined_score = 0.40*(s1_tok_s/25.0) + 0.60*(s4_distinct_tok_s/90.0); score is NOT a speedup-vs-baseline ratio. Success requires BOTH hard targets plus quality/zero-swap gates. Improve decode tok/s through structural changes: reduce sync/event barriers, overlap CPU/GPU work, hide cache/NVMe/DMA latency, fuse/offload tiny kernels, improve ring scheduling and cache residency while preserving exactness. No optimization idea or technique is prescribed; any valid restructuring within the mutable engine tree that compiles and passes gates is allowed."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def append_event(kind: str, payload: Dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    event = {"ts": time.time(), "kind": kind, **payload}
    with EVENTS_PATH.open("a") as f:
        f.write(json.dumps(event) + "\n")


def load_env() -> Dict[str, str]:
    env = os.environ.copy()
    env_file = TASK_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
                os.environ.setdefault(k.strip(), v.strip())
    return env


def ensure_context_proxy(env: Dict[str, str]) -> None:
    """Start/verify the context-safe policy proxy and log the active provider rules."""
    try:
        h = proxy_control.ensure_proxy(env)
    except Exception as e:
        raise RuntimeError(f"context proxy failed to start on 127.0.0.1:8899: {e}")
    log(
        "context proxy live "
        f"policy={h.get('policy_version')} provider={h.get('provider')} model={h.get('model_id')} "
        f"upstream={h.get('base_url')} context_window={h.get('context_window')} "
        f"session_budget={h.get('session_budget_tokens')} prompt_budget={h.get('prompt_budget_tokens')}"
    )


def ensure_embed_server() -> None:
    """Verify the local Unsloth Studio endpoint (used for embeddings; also provider Option 2)."""
    key = os.environ.get("LOCAL_LLM_API_KEY") or os.environ.get("LOCAL_OPENAI_API_KEY", "")
    try:
        req = urllib.request.Request(
            LOCAL_LLM_BASE_URL.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = r.read().decode("utf-8", "replace")
            if r.status == 200 and LOCAL_LLM_MODEL_ID in body:
                log(f"local embedding/Unsloth endpoint ready: {LOCAL_LLM_BASE_URL} model={LOCAL_LLM_MODEL_ID}")
                return
    except Exception as e:
        raise RuntimeError(
            f"local Unsloth API unavailable at {LOCAL_LLM_BASE_URL}: {e}. "
            "Start Unsloth Studio (needed for embeddings and for --provider unsloth)."
        )
    raise RuntimeError(f"local LLM model {LOCAL_LLM_MODEL_ID} not listed at {LOCAL_LLM_BASE_URL}")


def ensure_provider_ready() -> Dict[str, Any]:
    """Verify the active Shinka provider (unsloth or nano) is reachable before launching."""
    prof = pc.resolve_profile()
    base = (prof.get("base_url") or "").rstrip("/")
    if not base:
        raise RuntimeError(
            f"active provider {prof['name']!r} has no base_url. "
            "Use ./shinka_switch unsloth or start/recover G4 Nano and try ./shinka_switch nano."
        )
    key = pc.get_api_key(prof)
    try:
        req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=8) as r:
            body = r.read().decode("utf-8", "replace")
            if r.status == 200 and prof["model_id"] in body:
                log(
                    f"LLM provider ready: {prof['name']} endpoint={base} model={prof['model_id']} "
                    f"context_window={prof['context_window']} session_budget={prof['session_budget']} "
                    f"({int(prof['session_utilization'] * 100)}% of context)"
                )
                return prof
    except Exception as e:
        raise RuntimeError(
            f"active provider {prof['name']} endpoint unavailable at {base}: {e}. "
            "Use ./shinka_switch unsloth|nano to select an available provider."
        )
    raise RuntimeError(
        f"active provider model {prof['model_id']} not listed at {base}; "
        "check the provider endpoint or run ./shinka_switch status"
    )


def run_baseline_measurement(env: Dict[str, str]) -> Dict[str, Any]:
    if BASELINE_EVAL_DIR.exists():
        shutil.rmtree(BASELINE_EVAL_DIR)
    BASELINE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    eval_env = env.copy()
    eval_env["SHINKA_CALIBRATE_BUILD"] = "1"
    cmd = [
        str(VENV_PY), str(TASK_DIR / "evaluate.py"),
        "--program_path", str(TASK_DIR / "initial.swift"),
        "--results_dir", str(BASELINE_EVAL_DIR),
    ]
    t0 = time.time()
    calib_sec = None
    p = subprocess.run(cmd, env=eval_env, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError(f"baseline evaluator failed rc={p.returncode}: {p.stderr[-2000:]}")
    correct = json.loads((BASELINE_EVAL_DIR / "correct.json").read_text())
    metrics = json.loads((BASELINE_EVAL_DIR / "metrics.json").read_text())
    if not correct.get("correct"):
        raise RuntimeError(f"baseline evaluation not correct: {correct}")
    wall = time.time() - t0
    baseline_cycle = float(metrics.get("cycle_sec") or wall)
    public = metrics.get("public") or {}
    baseline = {
        "baseline_score": float(metrics.get("combined_score") or 1.0),
        "baseline_cycle_sec": baseline_cycle,
        "baseline_decode_tok_s": float(metrics.get("s1_tok_s")),
        "baseline_prefill_tok_s": float(metrics.get("prefill_tok_s")),
        "s1_tok_s": float(metrics.get("s1_tok_s")),
        "s4_tok_s": float(metrics.get("s4_tok_s")),
        "s4_distinct_tok_s": float(metrics.get("s4_distinct_tok_s")),
        "baseline_s4_distinct_tok_s": float(metrics.get("s4_distinct_tok_s")),
        "baseline_tree_mtp_single_tok_s": float(metrics.get("tree_mtp_single_tok_s")),
        "baseline_tree_mtp_four_tok_s": float(metrics.get("tree_mtp_four_tok_s")),
        "tree_mtp_single_tok_s": float(metrics.get("tree_mtp_single_tok_s")),
        "tree_mtp_four_tok_s": float(metrics.get("tree_mtp_four_tok_s")),
        "baseline_cache_s4_hit_rate_pct": metrics.get("cache_s4_hit_rate_pct"),
        "baseline_cache_s4_misses_per_token": metrics.get("cache_s4_misses_per_token"),
        "baseline_cache_s4_nvme_mb_per_token": metrics.get("cache_s4_nvme_mb_per_token"),
        "baseline_cache_s4_prefetch_precision_pct": metrics.get("cache_s4_prefetch_precision_pct"),
        "cache_s4_hit_rate_pct": metrics.get("cache_s4_hit_rate_pct"),
        "cache_s4_misses_per_token": metrics.get("cache_s4_misses_per_token"),
        "cache_s4_nvme_mb_per_token": metrics.get("cache_s4_nvme_mb_per_token"),
        "cache_s4_prefetch_precision_pct": metrics.get("cache_s4_prefetch_precision_pct"),
        "cache_s4_resolve_total_ms_per_token": metrics.get("cache_s4_resolve_total_ms_per_token"),
        "prefill_tok_s": float(metrics.get("prefill_tok_s")),
        "prefill_ms": float(metrics.get("prefill_ms")),
        "s1_step_ms": float(metrics.get("s1_step_ms")),
        "s4_step_ms": float(metrics.get("s4_step_ms")),
        "sync_wait_pct": float(public.get("sync_wait_pct_s4") or 0.0),
        "compute_pct": float(public.get("compute_pct_s4") or 0.0),
        "bw_util_pct": float(metrics.get("bandwidth_util_pct") or 0.0),
        "peak_ram_gb": float(public.get("max_peak_ram_gb") or 0.0),
        "peak_ram_kb": public.get("peak_ram_kb") or {},
        "quality_passed": bool(metrics.get("quality_passed")),
        "golden_matched": bool(metrics.get("golden_matched")),
        "measured_wall_sec": wall,
        "timestamp": time.time(),
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2))
    # Refresh the golden fixed-suite reference from this baseline calibration run.
    try:
        golden = {
            "note": "Golden fixed-suite greedy outputs and logit-gate reference regenerated from baseline calibration.",
            "outputs": metrics.get("extra_data", {}).get("golden_outputs"),
            "quality_reference": metrics.get("quality"),
            "baseline_measured": {
                k: baseline.get(k) for k in (
                    "s1_tok_s", "s4_tok_s", "s4_distinct_tok_s", "prefill_tok_s",
                    "tree_mtp_single_tok_s", "tree_mtp_four_tok_s",
                    "cache_s4_hit_rate_pct", "cache_s4_misses_per_token",
                    "cache_s4_nvme_mb_per_token", "cache_s4_prefetch_precision_pct",
                    "cache_s4_resolve_total_ms_per_token", "max_peak_ram_kb",
                )
            },
        }
        GOLDEN_PATH.write_text(json.dumps(golden, indent=2))
    except Exception as e:
        log(f"warning: could not refresh golden reference: {e}")
    log(
        f"baseline measured: score={baseline['baseline_score']:.4f} "
        f"S1={baseline['s1_tok_s']:.2f} tok/s prefill={baseline['prefill_tok_s']:.2f} tok/s "
        f"cycle={baseline['baseline_cycle_sec']:.1f}s sync_wait={baseline['sync_wait_pct']:.1f}% "
        f"bw_util={baseline['bw_util_pct']:.1f}% peak_ram={baseline['peak_ram_gb']:.2f}GB"
    )
    return baseline


def load_baseline() -> Dict[str, Any]:
    if BASELINE_PATH.exists():
        return json.loads(BASELINE_PATH.read_text())
    return run_baseline_measurement(load_env())


def compute_tuning(baseline: Dict[str, Any]) -> Dict[str, Any]:
    cycle = max(1.0, float(baseline.get("baseline_cycle_sec") or 60.0))
    total_gens = max(60, int(36000 / cycle))
    if total_gens < 120:
        num_islands = 2
    elif total_gens <= 260:
        num_islands = 3
    else:
        num_islands = 4
    migration_interval = max(6, round(total_gens / (num_islands * 4)))
    meta_rec_interval = max(8, round(total_gens / 12))
    sync_wait = float(baseline.get("sync_wait_pct") or 0.0)
    peak_ram = float(baseline.get("peak_ram_gb") or 0.0)
    if sync_wait > 45.0:
        probs = [0.45, 0.35, 0.20]
    elif peak_ram > 5.2:
        probs = [0.55, 0.25, 0.20]
    else:
        probs = [0.60, 0.25, 0.15]
    return {
        "total_gens": total_gens,
        "num_islands": num_islands,
        "migration_interval": migration_interval,
        "meta_rec_interval": meta_rec_interval,
        "patch_type_probs": probs,
        "default_temperatures": [0.0, 0.5, 1.0],
    }


def write_config(tuning: Dict[str, Any], exploration: bool = False) -> None:
    probs = [0.30, 0.50, 0.20] if exploration else tuning["patch_type_probs"]
    temps = [0.95] if exploration else tuning["default_temperatures"]
    import yaml
    prof = pc.resolve_profile()
    model_spec = pc.active_model_spec(prof)
    cfg = {
        "max_evaluation_jobs": 1,
        "max_proposal_jobs": 3,
        "max_db_workers": 2,
        "db_config": {
            "num_islands": tuning["num_islands"],
            "archive_size": 40,
            "elite_selection_ratio": 0.3,
            "num_archive_inspirations": 1,
            "num_top_k_inspirations": 1,
            "migration_interval": tuning["migration_interval"],
            "migration_rate": 0.1,
            "island_elitism": True,
            "enforce_island_separation": True,
            "parent_selection_strategy": "weighted",
            "parent_selection_lambda": 10.0,
        },
        "evo_config": {
            "task_sys_msg": TASK_SYS_MSG,
            "patch_types": ["diff", "full", "cross"],
            "patch_type_probs": probs,
            "max_patch_resamples": 1,
            "max_patch_attempts": 1,
            "max_novelty_attempts": 1,
            "job_type": "local",
            "language": "swift",
            "llm_models": [model_spec],
            "llm_dynamic_selection": "ucb1",
            "llm_dynamic_selection_kwargs": {"exploration_coef": 1.0, "cost_aware_coef": 1.0},
            "llm_kwargs": {
                "temperatures": temps,
                "reasoning_efforts": ["disabled"],
                "max_tokens": 4096,
            },
            "meta_rec_interval": tuning["meta_rec_interval"],
            "meta_llm_models": [model_spec],
            "meta_llm_kwargs": {"temperatures": [0.0], "max_tokens": 4096},
            "meta_max_recommendations": 5,
            "sample_single_meta_rec": True,
            "novelty_llm_models": [model_spec],
            "novelty_llm_kwargs": {"temperatures": [0.0], "max_tokens": 4096},
            "embedding_model": pc.EMBED_MODEL_SPEC,
            "code_embed_sim_threshold": 1.01,
            "use_text_feedback": True,
            "max_api_costs": MAX_API_USD,
        },
        "job_config": {
            "time": "00:30:00",
            "eval_verbose": True,
            "python_executable": str(VENV_PY),
            "extra_cmd_args": {"total_gens": int(tuning["total_gens"])},
        },
    }
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


def _spend_from_log(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        try:
            obj = json.loads(line)
            total += float(obj.get("est_cost_usd", obj.get("cost", 0.0)) or 0.0)
        except Exception:
            continue
    return total


def total_api_spend() -> float:
    total = 0.0
    db = RESULTS_DIR / "programs.sqlite"
    if db.exists():
        try:
            conn = sqlite3.connect(str(db))
            for (meta,) in conn.execute("SELECT metadata FROM programs"):
                try:
                    m = json.loads(meta or "{}")
                    for k in ("api_costs", "embed_cost", "novelty_cost", "meta_cost"):
                        total += float(m.get(k, 0.0) or 0.0)
                except Exception:
                    pass
            conn.close()
        except Exception:
            pass
    total += _spend_from_log(LOG_DIR / "repair_spend.jsonl")
    total += _spend_from_log(LOG_DIR / "autopilot_spend.jsonl")
    return total


def load_programs() -> List[Dict[str, Any]]:
    db = RESULTS_DIR / "programs.sqlite"
    if not db.exists():
        return []
    try:
        conn = sqlite3.connect(str(db), timeout=10)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM programs").fetchall()
        conn.close()
    except Exception:
        return []
    out = []
    for row in rows:
        d = dict(row)
        try:
            d["metadata_obj"] = json.loads(d.get("metadata") or "{}")
        except Exception:
            d["metadata_obj"] = {}
        try:
            d["metrics_obj"] = json.loads(d.get("metrics") or "{}")
        except Exception:
            d["metrics_obj"] = {}
        for col in ("public_metrics", "private_metrics"):
            try:
                extra = json.loads(d.get(col) or "{}")
                if isinstance(extra, dict):
                    for k, v in extra.items():
                        d["metrics_obj"].setdefault(k, v)
            except Exception:
                pass
        d["correct_bool"] = bool(d.get("correct"))
        out.append(d)
    return out


def baseline_code_hash() -> str:
    p = TASK_DIR / "initial.swift"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def promote_candidate(row: Dict[str, Any], baseline: Dict[str, Any], spend: float) -> Dict[str, Any]:
    code = row.get("code") or ""
    gen = int(row.get("generation") or 0)
    score = float(row.get("combined_score") or 0.0)
    score_tag = f"{score:.4f}".replace(".", "p")
    branch = f"evolve/record-gen{gen}-{score_tag}"
    worktree = TASK_DIR / "build_cache" / "worktrees" / f"record-gen{gen}-{score_tag}"
    worktree.parent.mkdir(parents=True, exist_ok=True)
    # Create worktree from shinka-baseline branch without touching active working tree.
    if worktree.exists():
        shutil.rmtree(worktree, ignore_errors=True)
    # Remove old branch if exists? keep unique; if branch exists append timestamp.
    exists = subprocess.run(["git", "-C", str(REPO_ROOT), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"]).returncode == 0
    if exists:
        branch = f"{branch}-{int(time.time())}"
    subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "prune"], capture_output=True, text=True)
    p = subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "add", "-b", branch, str(worktree), "shinka-baseline"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {p.stderr[-1000:]}")
    tmp_genome = TASK_DIR / "build_cache" / f"promote_{branch.replace('/', '_')}.swift"
    tmp_genome.write_text(code, encoding="utf-8")
    files, errors = gc.parse_genome(tmp_genome)
    if errors:
        raise RuntimeError(f"candidate genome parse failed during promote: {errors}")
    # Remove mutable root files absent from candidate, then write candidate files.
    for root in gc.MUTABLE_ROOTS:
        base = worktree / root
        if base.exists():
            shutil.rmtree(base)
            base.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        dst = worktree / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(worktree), "add", "-A"], capture_output=True, text=True)
    commit_msg = f"evolve: gen {gen} combined_score {score:.4f}\n\nMaterialized by ShinkaEvolve autopilot from programs.sqlite."
    cp = subprocess.run(["git", "-C", str(worktree), "commit", "-m", commit_msg], capture_output=True, text=True)
    if cp.returncode != 0 and "nothing to commit" not in (cp.stdout + cp.stderr):
        log(f"promote commit warning: {cp.stderr[-500:]}")
    tmp_genome.unlink(missing_ok=True)
    return {"branch": branch, "worktree": str(worktree), "gen": gen, "score": score}


def summarize_diff_with_api(row: Dict[str, Any], baseline: Dict[str, Any], env: Dict[str, str]) -> str:
    try:
        import requests
        code = row.get("code") or ""
        new_files, errors = gc.parse_genome_from_text(code) if hasattr(gc, "parse_genome_from_text") else (None, None)
        if new_files is None:
            # write temp to parse
            tmp = TASK_DIR / "build_cache" / "promote_tmp_summary.swift"
            tmp.write_text(code, encoding="utf-8")
            new_files, errors = gc.parse_genome(tmp)
            tmp.unlink(missing_ok=True)
        base_files = gc.load_baseline_files(TASK_DIR)
        stats = gc.structural_diff_stats(new_files, base_files)
        import difflib
        diff_chunks = []
        for rel in sorted(set(new_files) | set(base_files)):
            if new_files.get(rel) == base_files.get(rel):
                continue
            diff = list(difflib.unified_diff(
                base_files.get(rel, "").splitlines(), new_files.get(rel, "").splitlines(),
                fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm="", n=2
            ))
            diff_chunks.append("\n".join(diff[:60]))
            if sum(len(c) for c in diff_chunks) > 12000:
                break
        prompt = (
            "Summarize the structural engine change in 3-4 plain-English engineering bullets. "
            "Be factual and concise, no optimization advice.\n"
            f"Changed files: {stats['changed_files']}; added: {stats['added_files']}; deleted: {stats['deleted_files']}; "
            f"structural changed lines: {stats['structural_changed_lines']}.\n\nDiff excerpt:\n" + "\n\n".join(diff_chunks)[:12000]
        )
        prof = pc.resolve_profile()
        r = requests.post(
            pc.PROXY_URL.rstrip("/") + "/chat/completions",
            headers={
                "Authorization": f"Bearer {pc.get_api_key(prof)}",
                "Content-Type": "application/json",
            },
            json={
                "model": prof["model_id"],
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 800,
                "temperature": 0,
            },
            timeout=prof.get("request_timeout"),
        )
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage", {})
        cost = 0.0
        with (LOG_DIR / "autopilot_spend.jsonl").open("a") as f:
            f.write(json.dumps({"ts": time.time(), "kind": "champion_summary_local", "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0), "est_cost_usd": cost}) + "\n")
        text = (data["choices"][0]["message"].get("content") or "").strip()
        return text or "- Structural changes detected; summary unavailable."
    except Exception as e:
        return f"- Automatic structural summary unavailable ({e})."


def write_report(
    baseline: Dict[str, Any],
    champion: Optional[Dict[str, Any]],
    spend: float,
    rejected: int,
    branch: str,
    summary: str,
    tuning: Dict[str, Any],
    stop_reason: Optional[str] = None,
) -> None:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    cur = champion or {}
    cur_metrics = cur.get("metrics") or {}
    base_score = float(baseline.get("baseline_score") or 1.0)
    cur_score = float(cur.get("combined_score") or base_score)
    speedup_pct = (cur_score / base_score - 1.0) * 100.0 if base_score else 0.0
    decode = cur_metrics.get("s1_tok_s", baseline.get("s1_tok_s"))
    prefill = cur_metrics.get("prefill_tok_s", baseline.get("prefill_tok_s"))
    peak_ram = cur_metrics.get("max_peak_ram_gb", baseline.get("peak_ram_gb"))
    bw = cur_metrics.get("bandwidth_util_pct", baseline.get("bw_util_pct"))
    sync_wait = cur_metrics.get("sync_wait_pct_s4", baseline.get("sync_wait_pct"))
    lines = [
        "# TTDD ShinkaEvolve Evolution Report",
        "",
        f"Generated: {now}",
        f"Baseline cycle: {baseline.get('baseline_cycle_sec', 0):.1f}s | Total generations target: {tuning.get('total_gens')} | Islands: {tuning.get('num_islands')}",
        f"Hard envelope: 10h wall / ${MAX_API_USD:.2f} API spend",
        "",
        "## Executive Dashboard",
        "",
        "| Metric | Baseline | Current Champion |",
        "|---|---:|---:|",
        f"| Target score (0.4*S1/25+0.6*S4d/90) | {base_score:.4f} | {cur_score:.4f} |",
        f"| HARD TARGETS | S1>=25 / S4d>=90 | S1={cur_metrics.get('s1_tok_s', baseline.get('s1_tok_s'))} / S4d={cur_metrics.get('s4_distinct_tok_s', baseline.get('s4_distinct_tok_s'))} |",
        f"| Target success | 0 | {cur_metrics.get('target_success', 0)} |",
        f"| Speedup % | 0.00% | {speedup_pct:.2f}% |",
        f"| Decode tok/s (S1) | {baseline.get('s1_tok_s', 0):.3f} | {decode if decode is not None else 'n/a'} |",
        f"| Decode tok/s (S4 aggregate) | {baseline.get('s4_tok_s', 0):.3f} | {cur_metrics.get('s4_tok_s', 'n/a')} |",
        f"| Decode tok/s (S4-distinct) | {baseline.get('s4_distinct_tok_s', 0):.3f} | {cur_metrics.get('s4_distinct_tok_s', 'n/a')} |",
        f"| Tree-MTP single tok/s | {baseline.get('tree_mtp_single_tok_s', 0):.3f} | {cur_metrics.get('tree_mtp_single_tok_s', 'n/a')} |",
        f"| Tree-MTP four-session tok/s | {baseline.get('tree_mtp_four_tok_s', 0):.3f} | {cur_metrics.get('tree_mtp_four_tok_s', 'n/a')} |",
        f"| Prefill tok/s | {baseline.get('prefill_tok_s', 0):.3f} | {prefill if prefill is not None else 'n/a'} |",
        f"| Cache S4 hit rate % | {baseline.get('cache_s4_hit_rate_pct', 'n/a')} | {cur_metrics.get('cache_s4_hit_rate_pct', 'n/a')} |",
        f"| Cache S4 misses/token | {baseline.get('cache_s4_misses_per_token', 'n/a')} | {cur_metrics.get('cache_s4_misses_per_token', 'n/a')} |",
        f"| Cache S4 NVMe MB/token | {baseline.get('cache_s4_nvme_mb_per_token', 'n/a')} | {cur_metrics.get('cache_s4_nvme_mb_per_token', 'n/a')} |",
        f"| Cache S4 prefetch precision % | {baseline.get('cache_s4_prefetch_precision_pct', 'n/a')} | {cur_metrics.get('cache_s4_prefetch_precision_pct', 'n/a')} |",
        f"| Peak Node RAM GB | {baseline.get('peak_ram_gb', 0):.3f} | {peak_ram if peak_ram is not None else 'n/a'} |",
        f"| Bandwidth Roofline % (100 GB/s/node) | {baseline.get('bw_util_pct', 0):.2f}% | {bw if bw is not None else 'n/a'} |",
        f"| Sync Wait % (S4) | {baseline.get('sync_wait_pct', 0):.2f}% | {sync_wait if sync_wait is not None else 'n/a'} |",
        f"| API Spend $ | 0.00 | {spend:.4f} |",
        f"| Ready Git Branch | shinka-baseline | {branch or 'none yet'} |",
        f"| Rejected Dead-Ends Counter | 0 | {rejected} |",
        "",
        "## Architectural Breakthrough Summary",
        "",
        summary or "- No promoted candidate yet; baseline is current champion.",
        "",
    ]
    if stop_reason:
        lines.extend([
            "## Final Convergence Summary",
            "",
            f"Run stopped at {now}. Reason: {stop_reason}.",
            f"Final best combined_score={cur_score:.4f} (speedup {speedup_pct:.2f}%), peak RSS={peak_ram} GB/node, "
            f"bandwidth roofline={bw}% of 100 GB/s/node, sync wait={sync_wait}%, rejected dead-ends={rejected}.",
            "The physical bottleneck recorded by the evaluator telemetry is inter-node sync wait and memory-bandwidth utilization under the 6.00 GB/node zero-swap ceiling with the Tier-3 KV disk cache active.",
            "",
        ])
    REPORT_PATH.write_text("\n".join(lines))
    log(f"report updated champion_score={cur_score:.4f} speedup={speedup_pct:.2f}% spend=${spend:.4f}")


def notify(title: str, body: str) -> None:
    try:
        safe_title = title.replace('"', "'")
        safe_body = body.replace('"', "'")
        subprocess.run(["osascript", "-e", f'display notification "{safe_body}" with title "{safe_title}"'], capture_output=True, timeout=10)
    except Exception:
        pass


def next_batch_target(current_target: int, total_gens: int) -> int:
    programs = load_programs()
    max_gen = max([int(p.get("generation") or 0) for p in programs] or [0])
    completed = max_gen + 1 if programs else 0
    base = max(current_target, completed)
    # Shinka counts generation 0 (initial evaluation) as one of num_generations;
    # a 25-generation continuation batch therefore advances the target by 25.
    return min(total_gens, max(1, base) + BATCH_SIZE)


def launch_batch(batch_idx: int, target_gens: int, env: Dict[str, str]) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"run_batch_{batch_idx:03d}.log"
    cmd = [
        str(SHINKA_RUN),
        "--task-dir", str(TASK_DIR),
        "--results_dir", str(RESULTS_DIR),
        "--num_generations", str(target_gens),
        "--config-fname", CONFIG_PATH.name,
        "--max-evaluation-jobs", "1",
        "--max-proposal-jobs", "3",
        "--max-db-workers", "2",
    ]
    log(f"launching shinka_run batch={batch_idx} target_gens={target_gens}: {' '.join(cmd)}")
    out = log_path.open("ab")
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    return proc


def update_status(**kwargs: Any) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    status = {}
    if STATUS_PATH.exists():
        try:
            status = json.loads(STATUS_PATH.read_text())
        except Exception:
            status = {}
    status.update(kwargs)
    status["updated_ts"] = time.time()
    STATUS_PATH.write_text(json.dumps(status, indent=2))


def _port_in_use(port: int) -> bool:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


def ensure_webui(env: Dict[str, str]) -> Optional[str]:
    db = RESULTS_DIR / "programs.sqlite"
    if not db.exists():
        return None
    # If existing pid alive, reuse.
    if WEBUI_PID_PATH.exists():
        try:
            pid = int(WEBUI_PID_PATH.read_text().strip())
            os.kill(pid, 0)
            port = 8888
            if STATUS_PATH.exists():
                try:
                    port = int(json.loads(STATUS_PATH.read_text()).get("webui_port") or 8888)
                except Exception:
                    pass
            return f"http://127.0.0.1:{port}"
        except Exception:
            pass
    port = 8888 if not _port_in_use(8888) else 8889
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = WEBUI_LOG_PATH.open("ab")
    cmd = [
        str(REPO_ROOT / ".venv-shinka" / "bin" / "shinka_visualize"),
        "--db", str(db),
        "--port", str(port),
        "--open",
    ]
    log(f"launching Shinka WebUI: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    WEBUI_PID_PATH.write_text(str(proc.pid))
    time.sleep(1.0)
    url = f"http://127.0.0.1:{port}"
    append_event("webui", {"url": url, "pid": proc.pid, "db": str(db)})
    update_status(webui_url=url, webui_port=port, webui_pid=proc.pid)
    return url


def monitor_and_drive(
    proc: subprocess.Popen,
    env: Dict[str, str],
    baseline: Dict[str, Any],
    tuning: Dict[str, Any],
    state: Dict[str, Any],
    deadline: float,
    batch_idx: int,
    target_gens: int,
) -> Tuple[str, bool]:
    """Drive one batch, promote records, enforce envelopes/stagnation. Returns (outcome, exploration_mode)."""
    baseline_score = float(baseline.get("baseline_score") or 1.0)
    base_hash = baseline_code_hash()
    last_scan = 0.0
    exploration = bool(state.get("exploration_mode", False))
    outcome = "completed"
    while True:
        rc = proc.poll()
        now = time.time()
        if now - last_scan >= 5.0 or rc is not None:
            last_scan = now
            webui_url = ensure_webui(env)
            programs = load_programs()
            correct = [p for p in programs if p.get("correct_bool")]
            valid = [p for p in correct if hashlib.sha256((p.get("code") or "").encode()).hexdigest() != base_hash]
            rejected = len([p for p in programs if not p.get("correct_bool")])
            spend = total_api_spend()
            max_gen = max([int(p.get("generation") or 0) for p in programs] or [0])
            # Hard-target success check on the current champion.
            cm_check = state.get("champion_metrics") or {}
            if not cm_check:
                cm_check = baseline
            c_s1 = cm_check.get("s1_tok_s")
            c_s4 = cm_check.get("s4_distinct_tok_s")
            c_q = cm_check.get("quality_passed", cm_check.get("quality_passed"))
            if (
                isinstance(c_s1, (int, float)) and c_s1 >= 25.0
                and isinstance(c_s4, (int, float)) and c_s4 >= 90.0
                and bool(cm_check.get("target_success", 0))
            ):
                outcome = "target_reached"
                log(f"TARGET REACHED: S1={c_s1:.3f} tok/s >= 25.0 and S4-distinct={c_s4:.3f} tok/s >= 90.0")
                notify("TTDD target reached", f"S1={c_s1:.2f} tok/s, S4-distinct={c_s4:.2f} tok/s")
                break
            # Best verified non-baseline candidate
            if valid:
                best = max(valid, key=lambda p: float(p.get("combined_score") or -1e9))
                best_score = float(best.get("combined_score") or 0.0)
                prev_best = float(state.get("best_score", baseline_score))
                if best_score > prev_best + 1e-9:
                    prev = prev_best
                    try:
                        promotion = promote_candidate(best, baseline, spend)
                        summary = summarize_diff_with_api(best, baseline, env)
                        state["best_score"] = best_score
                        state["branch"] = promotion["branch"]
                        state["summary"] = summary
                        state["promotion"] = promotion
                        state["champion_row_id"] = best.get("id")
                        # Store champion metrics for reporting.
                        metrics_obj = best.get("metrics_obj") or {}
                        state["champion_metrics"] = metrics_obj
                        state["rejected"] = rejected
                        state["spend"] = total_api_spend()
                        state["best_gen"] = int(best.get("generation") or 0)
                        write_report(
                            baseline,
                            {"combined_score": best_score, "metrics": metrics_obj},
                            state["spend"], rejected, state["branch"], summary, tuning
                        )
                        append_event("champion", {
                            "generation": state["best_gen"],
                            "combined_score": best_score,
                            "branch": state["branch"],
                            "speedup_pct": (best_score / baseline_score - 1.0) * 100.0,
                            "s1_tok_s": metrics_obj.get("s1_tok_s"),
                            "prefill_tok_s": metrics_obj.get("prefill_tok_s"),
                            "s4_tok_s": metrics_obj.get("s4_tok_s"),
                            "peak_ram_gb": metrics_obj.get("max_peak_ram_gb"),
                            "bandwidth_util_pct": metrics_obj.get("bandwidth_util_pct"),
                            "sync_wait_pct": metrics_obj.get("sync_wait_pct_s4"),
                            "spend_usd": state["spend"],
                            "rejected": rejected,
                            "summary": summary,
                        })
                        if prev > 0 and (best_score / prev - 1.0) >= 0.03:
                            notify(
                                "TTDD Shinka record",
                                f"gen {state['best_gen']} score={best_score:.4f} (+{((best_score/prev-1)*100):.1f}%) branch={state['branch']}",
                            )
                        log(f"new champion gen={state['best_gen']} score={best_score:.4f} branch={state['branch']}")
                    except Exception as e:
                        log(f"promotion failed: {e}")
            # Stagnation tracking
            current_best = float(state.get("best_score", baseline_score))
            ref = float(state.get("last_improvement_score", baseline_score))
            if current_best >= ref * 1.01:
                state["last_improvement_score"] = current_best
                state["last_improvement_gen"] = max_gen
                exploration = False
                state["exploration_mode"] = False
            stagnation_gens = max_gen - int(state.get("last_improvement_gen", 0))
            if stagnation_gens >= 40 and not exploration:
                exploration = True
                state["exploration_mode"] = True
                log(f"stagnation shake-up triggered at gen {max_gen} (>=40 gens without 1% gain); next batch exploration mix")
                append_event("shakeup", {"generation": max_gen, "score": current_best})
            if stagnation_gens >= 80 and not exploration:
                exploration = True
                state["exploration_mode"] = True
                log(f"deep stagnation at gen {max_gen} (>=80 gens without >=1% gain); switching to exploration, not stopping")
                append_event("deep_shakeup", {"generation": max_gen, "score": current_best})
            # Roofline saturation stop (champion metrics)
            cm = state.get("champion_metrics") or {}
            bw = cm.get("bandwidth_util_pct")
            if bool(cm.get("target_success", 0)) and isinstance(bw, (int, float)) and bw >= 80.0:
                outcome = "roofline_saturation"
                log(f"stopping: target reached with bandwidth roofline utilization {bw:.2f}% >= 80%")
                break
            # Envelope checks
            if now >= deadline:
                outcome = "time_limit"
                log("stopping: 10-hour wall envelope reached")
                break
            if spend >= MAX_API_USD:
                outcome = "api_budget"
                log(f"stopping: API spend ${spend:.2f} >= ${MAX_API_USD:.2f}")
                break
            update_status(
                batch=batch_idx,
                target_gens=target_gens,
                max_gen=max_gen,
                programs=len(programs),
                correct=len(correct),
                rejected=rejected,
                best_score=current_best,
                spend_usd=spend,
                exploration_mode=exploration,
                stagnation_gens=stagnation_gens,
                champion_branch=state.get("branch"),
                webui_url=webui_url,
                alive=rc is None,
            )
        if rc is not None:
            break
        time.sleep(1.0)
    # Handle process after loop.
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    else:
        if outcome == "completed" and proc.returncode != 0:
            outcome = "unexpected_exit"
    cg.kill_sweep()
    state["exploration_mode"] = exploration
    return outcome, exploration


def best_score_or_base(state: Dict[str, Any], baseline: Dict[str, Any]) -> float:
    return float(state.get("best_score", baseline.get("baseline_score") or 1.0))


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = load_env()
    local_key = env.get("LOCAL_LLM_API_KEY") or env.get("LOCAL_OPENAI_API_KEY", "")
    env["LOCAL_LLM_API_KEY"] = local_key
    env["LOCAL_OPENAI_API_KEY"] = local_key
    os.environ["LOCAL_LLM_API_KEY"] = local_key
    os.environ["LOCAL_OPENAI_API_KEY"] = local_key
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_TRIES", "3")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_VALUE", "5")
    env.setdefault("SHINKA_LLM_MAX_RETRIES", "1")
    env.setdefault("SHINKA_LLM_TIMEOUT", "604800")
    env.setdefault("SHINKA_LLM_BACKOFF_MAX_TIME", "604800")
    ensure_embed_server()
    ensure_context_proxy(env)
    ensure_provider_ready()

    baseline = load_baseline()
    tuning = compute_tuning(baseline)
    log(f"tuning: {json.dumps(tuning)}")
    write_config(tuning, exploration=False)
    write_report(baseline, None, 0.0, 0, "none yet", "", tuning)
    append_event("baseline", {
        "baseline_score": baseline["baseline_score"],
        "baseline_cycle_sec": baseline["baseline_cycle_sec"],
        "s1_tok_s": baseline["s1_tok_s"],
        "prefill_tok_s": baseline["prefill_tok_s"],
        "s4_tok_s": baseline["s4_tok_s"],
        "s4_distinct_tok_s": baseline.get("s4_distinct_tok_s"),
        "tree_mtp_single_tok_s": baseline.get("tree_mtp_single_tok_s"),
        "tree_mtp_four_tok_s": baseline.get("tree_mtp_four_tok_s"),
        "cache_s4_hit_rate_pct": baseline.get("cache_s4_hit_rate_pct"),
        "cache_s4_misses_per_token": baseline.get("cache_s4_misses_per_token"),
        "sync_wait_pct": baseline["sync_wait_pct"],
        "bw_util_pct": baseline["bw_util_pct"],
        "peak_ram_gb": baseline["peak_ram_gb"],
        "total_gens": tuning["total_gens"],
        "num_islands": tuning["num_islands"],
        "patch_type_probs": tuning["patch_type_probs"],
    })

    start_wall = time.time()
    deadline = start_wall + MAX_WALL_SEC
    state: Dict[str, Any] = {
        "best_score": baseline["baseline_score"],
        "last_improvement_score": baseline["baseline_score"],
        "last_improvement_gen": 0,
        "best_gen": 0,
        "branch": None,
        "summary": "",
        "rejected": 0,
        "spend": 0.0,
        "exploration_mode": False,
        "champion_metrics": {},
    }
    current_target = 0
    batch_idx = 0
    unexpected_count = 0
    final_reason = "generation_target"

    while True:
        if time.time() >= deadline:
            final_reason = "time_limit"
            break
        if total_api_spend() >= MAX_API_USD:
            final_reason = "api_budget"
            break
        if current_target >= tuning["total_gens"]:
            final_reason = "generation_target"
            break
        batch_idx += 1
        target = next_batch_target(current_target, tuning["total_gens"])
        write_config(tuning, exploration=bool(state.get("exploration_mode", False)))
        proc = launch_batch(batch_idx, target, env)
        outcome, exploration = monitor_and_drive(
            proc, env, baseline, tuning, state, deadline, batch_idx, target
        )
        state["exploration_mode"] = exploration
        spend = total_api_spend()
        programs = load_programs()
        rejected = len([p for p in programs if not p.get("correct_bool")])
        state["spend"] = spend
        state["rejected"] = rejected
        if outcome == "unexpected_exit":
            unexpected_count += 1
            log(f"shinka_run exited unexpectedly rc={proc.returncode} (count={unexpected_count})")
            cg.kill_sweep()
            if unexpected_count <= 1:
                log("restarting once after full 4-node cleanup")
                continue
            final_reason = "runner_unexpected_exit_after_restart"
            break
        current_target = max(current_target, target)
        if outcome == "completed":
            append_event("batch_complete", {
                "batch": batch_idx,
                "target_gens": target,
                "programs": len(programs),
                "rejected": rejected,
                "best_score": state.get("best_score"),
                "spend_usd": spend,
                "exploration_mode": exploration,
            })
            write_report(
                baseline,
                {"combined_score": state.get("best_score", baseline["baseline_score"]), "metrics": state.get("champion_metrics") or {}},
                spend, rejected, state.get("branch") or "none yet", state.get("summary") or "", tuning
            )
            # Adjust next target if DB is near total_gens.
            if time.time() >= deadline:
                final_reason = "time_limit"
                break
            if spend >= MAX_API_USD:
                final_reason = "api_budget"
                break
        else:
            final_reason = outcome
            break

    spend = total_api_spend()
    programs = load_programs()
    rejected = len([p for p in programs if not p.get("correct_bool")])
    reason_text = {
        "time_limit": "10-hour wall-clock envelope reached",
        "api_budget": f"${MAX_API_USD:.2f} cumulative DeepSeek API spend reached",
        "generation_target": "configured total generations reached",
        "stagnation_stop": "80 consecutive generations without >=1.0% combined_score improvement",
        "roofline_saturation": "verified memory-bandwidth roofline utilization >=80%",
        "runner_unexpected_exit_after_restart": "shinka_run exited unexpectedly twice",
    }.get(final_reason, final_reason)
    write_report(
        baseline,
        {"combined_score": state.get("best_score", baseline["baseline_score"]), "metrics": state.get("champion_metrics") or {}},
        spend, rejected, state.get("branch") or "none yet", state.get("summary") or "", tuning, stop_reason=reason_text
    )
    append_event("stop", {
        "reason": final_reason,
        "reason_text": reason_text,
        "best_score": state.get("best_score"),
        "branch": state.get("branch"),
        "spend_usd": spend,
        "rejected": rejected,
        "generations_max": max([int(p.get("generation") or 0) for p in programs] or [0]),
    })
    update_status(alive=False, stop_reason=final_reason)
    cg.kill_sweep()
    log(f"autopilot finished: {final_reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
