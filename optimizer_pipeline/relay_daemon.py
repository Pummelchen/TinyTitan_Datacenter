#!/usr/bin/env python3
"""Crash-resilient alternating K-Search <-> ShinkaEvolve relay daemon."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import deliverables  # noqa: E402
import discover_targets  # noqa: E402
import evaluator_core  # noqa: E402
import harness  # noqa: E402
import ksearch_adapter  # noqa: E402
import llm_config  # noqa: E402
import shinka_runner  # noqa: E402
import state  # noqa: E402
import thermal_guard  # noqa: E402

CYCLES_DIR = PIPELINE_DIR / "cycles"
STAGNATION_LIMIT = 5
IMPROVEMENT_THRESHOLD_PCT = 1.0
LOG_PATH = PIPELINE_DIR / "logs" / "relay_daemon.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LOG_PATH.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def load_meta(target_id: str) -> Dict[str, Any]:
    return json.loads((harness.TASKS_DIR / target_id / "meta.json").read_text())


def best_json_path(target_id: str) -> Path:
    return harness.TASKS_DIR / target_id / "best.json"


def read_best(target_id: str) -> Dict[str, Any]:
    p = best_json_path(target_id)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def ensure_baseline_best(target_id: str) -> Dict[str, Any]:
    meta = load_meta(target_id)
    task_dir = harness.TASKS_DIR / target_id
    best = read_best(target_id)
    if best and Path(best.get("source_path") or "").exists() and bool(best.get("correct")) and best.get("engine") != "baseline":
        return best
    ext = Path(meta["source_rel"]).suffix
    src_path = task_dir / f"best_source{ext}"
    baseline_text = Path(meta.get("baseline_source") or (REPO_ROOT / meta["source_rel"])).read_text(encoding="utf-8", errors="replace")
    src_path.write_text(baseline_text, encoding="utf-8")
    best = {
        "source_path": str(src_path),
        "speedup": 1.0,
        "engine": "baseline",
        "cycle": 0,
        "correct": True,
        "metrics": {
            "mean_ms": float(meta.get("baseline_ms") or 0.0),
            "workloads": (meta.get("baseline_metrics") or {}).get("workloads") or [],
            "max_abs_err": (meta.get("baseline_metrics") or {}).get("max_abs_err", 0.0),
            "max_rel_err": (meta.get("baseline_metrics") or {}).get("max_rel_err", 0.0),
        },
        "max_abs_err": (meta.get("baseline_metrics") or {}).get("max_abs_err", 0.0),
        "max_rel_err": (meta.get("baseline_metrics") or {}).get("max_rel_err", 0.0),
    }
    best_json_path(target_id).write_text(json.dumps(best, indent=2))
    state.update_target(
        target_id,
        baseline_ms=float(meta.get("baseline_ms") or 0.0),
        baseline_json=json.dumps(meta.get("baseline_metrics") or {}),
        best_ms=float(meta.get("baseline_ms") or 0.0),
        best_speedup=1.0,
        best_engine="baseline",
        best_cycle=0,
        best_source_path=str(src_path),
        best_metrics_json=json.dumps(best["metrics"]),
        best_correct=1,
        status="QUEUED",
    )
    return best


def promote_candidate(target_id: str, cycle: int, engine: str, res: Dict[str, Any], source: str, round_num: int) -> bool:
    """Persist a verified candidate if it beats the current best speedup."""
    if not bool(res.get("correct")):
        return False
    speedup = float(res.get("speedup") or 0.0)
    current = read_best(target_id)
    current_sp = float(current.get("speedup") or 1.0)
    if speedup <= current_sp + 1e-9:
        return False
    try:
        current_src = Path(current.get("source_path") or "").read_text(encoding="utf-8", errors="replace")
        if current_src.strip() == str(source or "").strip():
            return False
    except Exception:
        pass
    meta = load_meta(target_id)
    task_dir = harness.TASKS_DIR / target_id
    ext = Path(meta["source_rel"]).suffix
    src_path = task_dir / f"best_source{ext}"
    tmp = src_path.with_suffix(src_path.suffix + ".tmp")
    tmp.write_text(source, encoding="utf-8")
    tmp.replace(src_path)
    metrics = {
        "mean_ms": res.get("candidate_mean_ms"),
        "workloads": res.get("workloads") or [],
        "max_abs_err": res.get("max_abs_err", 0.0),
        "max_rel_err": res.get("max_rel_err", 0.0),
    }
    best = {
        "source_path": str(src_path),
        "speedup": speedup,
        "engine": engine,
        "cycle": int(cycle),
        "round": int(round_num),
        "correct": True,
        "metrics": metrics,
        "max_abs_err": res.get("max_abs_err", 0.0),
        "max_rel_err": res.get("max_rel_err", 0.0),
    }
    best_json_path(target_id).write_text(json.dumps(best, indent=2))
    state.update_target(
        target_id,
        best_ms=res.get("candidate_mean_ms"),
        best_speedup=speedup,
        best_engine=engine,
        best_cycle=int(cycle),
        max_abs_err=res.get("max_abs_err", 0.0),
        best_source_path=str(src_path),
        best_metrics_json=json.dumps(metrics),
        best_correct=1,
        status="IN_PROGRESS",
    )
    state.event(
        "promoted_best",
        {"speedup": speedup, "engine": engine, "cycle": cycle, "round": round_num,
         "latency_ms": res.get("candidate_mean_ms")},
        target_id,
    )
    log(
        f"[PROMOTE] {target_id} engine={engine} cycle={cycle} round={round_num} "
        f"speedup={speedup:.4f}x latency_ms={res.get('candidate_mean_ms')}"
    )
    deliverables.refresh_deliverables()
    return True


def record_candidate(target_id: str, cycle: int, engine: str, res: Dict[str, Any], source: str, round_num: int) -> None:
    meta = load_meta(target_id)
    ext = Path(meta["source_rel"]).suffix or ".txt"
    cand_dir = CYCLES_DIR / target_id / f"cycle_{int(cycle):04d}"
    cand_dir.mkdir(parents=True, exist_ok=True)
    safe_engine = engine.lower().replace(" ", "_").replace("-", "_")
    cand_path = cand_dir / f"{safe_engine}_r{int(round_num):03d}{ext}"
    cand_path.write_text(source, encoding="utf-8")
    correct = bool(res.get("correct"))
    state.record_cycle(
        target_id,
        cycle,
        engine,
        str(llm_active or ""),
        str(cand_path),
        correct,
        res.get("candidate_mean_ms") if isinstance(res.get("candidate_mean_ms"), (int, float)) else None,
        float(res.get("speedup") or 0.0) if correct else 0.0,
        float(res.get("speedup") or 0.0) if correct else 0.0,
        str(res.get("error") or ""),
        {
            "round": round_num,
            "max_abs_err": res.get("max_abs_err"),
            "max_rel_err": res.get("max_rel_err"),
            "workloads": res.get("workloads") or [],
            "baseline_mean_ms": res.get("baseline_mean_ms"),
        },
    )
    if round_num > 0:
        promote_candidate(target_id, cycle, engine, res, source, round_num)


llm_active: Optional[str] = None


def next_cycle_number(target_id: str) -> int:
    with state.connect() as con:
        row = con.execute("SELECT MAX(cycle) FROM cycles WHERE target_id=?", (target_id,)).fetchone()
        max_c = int(row[0]) if row and row[0] is not None else 0
    return max_c + 1


def get_stagnation(target_id: str) -> int:
    v = state.get_relay_state(f"stagnation:{target_id}", "0")
    try:
        return int(v or 0)
    except Exception:
        return 0


def set_stagnation(target_id: str, value: int) -> None:
    state.set_relay_state(f"stagnation:{target_id}", str(int(value)))


def run_one_cycle(
    target_id: str,
    llm: str,
    cycle: int,
    *,
    smoke: bool,
    ksearch_rounds: int,
    ksearch_stagnation: int,
    shinka_generations: int,
    shinka_islands: int,
    shinka_timeout: int,
) -> Dict[str, Any]:
    meta = load_meta(target_id)
    kind = str(meta.get("kind") or "")
    best_before = float(read_best(target_id).get("speedup") or 1.0)

    try:
        thermal_guard.wait_for_thermal_ok(log=log)
    except Exception as exc:
        log(f"[THERMAL] evaluation paused/aborted: {exc}")

    state.update_target(target_id, status="IN_PROGRESS")
    state.event("cycle_start", {"cycle": cycle, "kind": kind, "llm": llm, "smoke": smoke}, target_id)
    log(f"[CYCLE] start target={target_id} cycle={cycle} kind={kind} llm={llm} smoke={smoke}")

    k_result: Optional[Dict[str, Any]] = None
    if kind.startswith("metal"):
        # Leg A: bounded K-Search world-model batch.
        def _on_k_eval(res: Dict[str, Any], source: str, round_num: int) -> None:
            record_candidate(target_id, cycle, "K-Search", res, source, round_num)

        k_result = ksearch_adapter.run_ksearch_batch(
            target_id,
            llm,
            max_opt_rounds=int(ksearch_rounds),
            stagnation_k=int(ksearch_stagnation),
            seed_source=Path(read_best(target_id)["source_path"]).read_text(encoding="utf-8", errors="replace"),
            on_eval=_on_k_eval,
            max_output_tokens=8192,
            log=log,
        )
        handoff_source = k_result.get("source") if k_result and k_result.get("ok") else Path(read_best(target_id)["source_path"]).read_text(encoding="utf-8", errors="replace")
        log(
            f"[HANDOFF A->B] target={target_id} cycle={cycle} "
            f"wrapping source ({len(handoff_source)} chars) in EVOLVE markers and seeding Shinka task folder"
        )
        # Persist handoff snapshot for auditability.
        hand_dir = CYCLES_DIR / target_id / f"cycle_{int(cycle):04d}"
        hand_dir.mkdir(parents=True, exist_ok=True)
        (hand_dir / "handoff_ksearch_to_shinka.swift").write_text(harness.make_genome(handoff_source), encoding="utf-8")

    # Leg B (metal) or direct multi-island Shinka batch (C99/NEON/Swift host targets).
    seed_source = Path(read_best(target_id)["source_path"]).read_text(encoding="utf-8", errors="replace")
    s_result = shinka_runner.run_shinka_batch(
        target_id,
        llm,
        seed_source=seed_source,
        generations=int(shinka_generations),
        islands=int(shinka_islands),
        cycle=cycle,
        timeout_sec=int(shinka_timeout),
        smoke=smoke,
        log=log,
    )
    if s_result.get("ok") and s_result.get("best"):
        best = dict(s_result["best"])
        # Initial program (generation 0) is the seeded handoff; only promoted generations count as Shinka candidates.
        s_round = int(best.get("round") or 0)
        record_candidate(target_id, cycle, "Shinka", best, s_result["source"], s_round if s_round > 0 else 0)
        log(f"[HANDOFF B->A] target={target_id} cycle={cycle} verified Shinka best evaluated on bench_runner")
    else:
        log(f"[Shinka] no verified improvement this batch: {s_result.get('error')}")

    best_after = float(read_best(target_id).get("speedup") or 1.0)
    improvement_pct = ((best_after / best_before) - 1.0) * 100.0 if best_before > 0 else 0.0
    stagnation = get_stagnation(target_id)
    if improvement_pct >= IMPROVEMENT_THRESHOLD_PCT:
        stagnation = 0
    else:
        stagnation += 1
    set_stagnation(target_id, stagnation)
    status = "IN_PROGRESS"
    if stagnation >= STAGNATION_LIMIT:
        status = "CONVERGED"
    state.update_target(target_id, status=status)
    state.event(
        "cycle_end",
        {"cycle": cycle, "best_before": best_before, "best_after": best_after,
         "improvement_pct": improvement_pct, "stagnation": stagnation, "status": status},
        target_id,
    )
    deliverables.refresh_deliverables()
    log(
        f"[CYCLE] end target={target_id} cycle={cycle} best_before={best_before:.4f}x "
        f"best_after={best_after:.4f}x improvement={improvement_pct:.2f}% "
        f"stagnation={stagnation}/{STAGNATION_LIMIT} status={status}"
    )
    return {
        "target_id": target_id,
        "cycle": cycle,
        "best_before": best_before,
        "best_after": best_after,
        "improvement_pct": improvement_pct,
        "stagnation": stagnation,
        "status": status,
        "ksearch": k_result,
        "shinka": s_result,
    }


def main() -> int:
    global llm_active
    ap = argparse.ArgumentParser(description="Alternating K-Search <-> ShinkaEvolve relay daemon")
    ap.add_argument("--llm", choices=["colab", "local"], required=True)
    ap.add_argument("--resume", action="store_true", help="Resume from SQLite/state checkpoints (idempotent)")
    ap.add_argument("--max-cycles", type=int, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--target", default=None, help="Optional target_id override (used by smoke tests)")
    ap.add_argument("--ksearch-rounds", type=int, default=5)
    ap.add_argument("--ksearch-stagnation", type=int, default=5)
    ap.add_argument("--shinka-generations", type=int, default=8)
    ap.add_argument("--shinka-islands", type=int, default=3)
    ap.add_argument("--shinka-timeout", type=int, default=28800)
    args = ap.parse_args()

    llm_active = args.llm
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CYCLES_DIR.mkdir(parents=True, exist_ok=True)
    log(
        f"[DAEMON] start llm={args.llm} resume={args.resume} max_cycles={args.max_cycles} "
        f"smoke={args.smoke_test} target={args.target} pid={Path('/proc/self').exists() and 'n/a' or ''}"
    )
    ok, msg = llm_config.probe_backend(args.llm, timeout=8)
    if not ok:
        log(f"[DAEMON] backend health probe failed for {args.llm}: {msg}")
        return 3
    log(f"[DAEMON] backend health OK: {msg}")

    # Zero-touch discovery/refresh of harnesses and state DB.
    registered = discover_targets.discover(force=False)
    if not registered:
        log("[DAEMON] no harnessable targets discovered")
        return 2
    for meta in registered:
        ensure_baseline_best(meta["target_id"])
    deliverables.refresh_deliverables()

    targets = state.get_targets()
    if args.target:
        targets = [t for t in targets if t["target_id"] == args.target]
        if not targets:
            log(f"[DAEMON] requested target not found: {args.target}")
            return 2
    elif args.smoke_test:
        pref = next((t for t in targets if t["target_id"] == "metal_v2_copy_probe"), targets[0])
        targets = [pref]

    effective_max_cycles = args.max_cycles
    if args.smoke_test and effective_max_cycles is None:
        effective_max_cycles = 1
    cycles_run = 0
    current_llm = args.llm
    smoke = bool(args.smoke_test)
    k_rounds = 1 if smoke else max(1, int(args.ksearch_rounds))
    s_gens = 2 if smoke else max(1, int(args.shinka_generations))
    s_islands = 2 if smoke else int(min(4, max(2, args.shinka_islands)))
    s_timeout = 1800 if smoke else max(60, int(args.shinka_timeout))

    for t in targets:
        tid = t["target_id"]
        st = state.get_target(tid) or t
        if str(st.get("status") or "") == "CONVERGED" and not smoke:
            continue
        while True:
            st = state.get_target(tid) or {}
            if str(st.get("status") or "") == "CONVERGED" and not smoke:
                break
            if effective_max_cycles is not None and cycles_run >= int(effective_max_cycles):
                break
            # Between cycles, switch back to Colab if requested originally and it recovered.
            if (
                current_llm == "local"
                and os.environ.get("OPTIMIZER_REQUESTED_LLM") == "colab"
                and os.environ.get("OPTIMIZER_NO_FALLBACK", "0") in ("0", "", "false", "False")
            ):
                ok_c, msg_c = llm_config.probe_backend("colab", timeout=4)
                if ok_c:
                    current_llm = "colab"
                    llm_active = current_llm
                    log(f"[SWITCHBACK] Colab recovered between cycles: {msg_c}; active backend -> colab")
            cycle = next_cycle_number(tid)
            try:
                run_one_cycle(
                    tid,
                    current_llm,
                    cycle,
                    smoke=smoke,
                    ksearch_rounds=k_rounds,
                    ksearch_stagnation=int(args.ksearch_stagnation),
                    shinka_generations=s_gens,
                    shinka_islands=s_islands,
                    shinka_timeout=s_timeout,
                )
            except Exception:
                log(f"[DAEMON] unhandled cycle error for {tid}: {traceback.format_exc()}")
                return 1
            cycles_run += 1
            if smoke and cycles_run >= 1:
                break
        if effective_max_cycles is not None and cycles_run >= int(effective_max_cycles):
            break

    deliverables.refresh_deliverables()
    all_converged = all(str(t.get("status") or "") == "CONVERGED" for t in state.get_targets())
    log(
        f"[DAEMON] exit clean cycles_run={cycles_run} max_cycles={effective_max_cycles} "
        f"smoke={smoke} all_converged={all_converged}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        log(f"[DAEMON] fatal unhandled error: {traceback.format_exc()}")
        raise SystemExit(1)
