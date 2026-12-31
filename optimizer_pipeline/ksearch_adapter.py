#!/usr/bin/env python3
"""K-Search adapter wired to the shared hot-reloadable dual-LLM config.

Uses K-Search's actual `WorldModelKernelGeneratorWithBaseline` and task protocol
(`k_search.tasks.task_base`), replacing its OpenAI client with a hot-reloading
client backed by `optimizer_pipeline/llm_config.py`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
VENDOR_KS = PIPELINE_DIR / "vendor" / "K-Search"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
if str(VENDOR_KS) not in sys.path:
    sys.path.insert(0, str(VENDOR_KS))

import evaluator_core  # noqa: E402
import harness  # noqa: E402
import llm_config  # noqa: E402

from k_search.tasks.task_base import (  # noqa: E402
    BuildSpec,
    EvalResult,
    Solution,
    SourceFile,
    SupportedLanguages,
)
from k_search.kernel_generators.kernel_generator_world_model import (  # noqa: E402
    WorldModelKernelGeneratorWithBaseline,
)


class PipelineKSearchTask:
    """K-Search Task protocol over an isolated optimizer_pipeline target harness."""

    def __init__(
        self,
        target_id: str,
        llm: str,
        *,
        on_eval: Optional[Callable[[Dict[str, Any], str, int], None]] = None,
    ) -> None:
        self.target_id = target_id
        self.llm = llm
        self.task_dir = harness.TASKS_DIR / target_id
        self.meta = json.loads((self.task_dir / "meta.json").read_text())
        self._name = f"{target_id}_ksearch"
        self._solutions: Dict[str, Solution] = {}
        self._on_eval = on_eval
        self._last_trace = ""
        self._last_passed = 0
        self._last_total = 1
        self._best_result: Optional[Dict[str, Any]] = None
        self._best_source: str = ""
        self.rounds: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    def _source_language(self) -> str:
        ext = Path(self.meta["source_rel"]).suffix.lower()
        if ext == ".c":
            return "C99 + ARM NEON"
        if ext == ".metal":
            return "Metal Shading Language"
        return "Swift (with embedded Metal shaders)" if self.meta.get("kind") == "metal_copy" else "Swift"

    def get_definition_text(self, language: str | None = None) -> str:
        src_path = REPO_ROOT / self.meta["source_rel"]
        baseline_source = Path(self.meta.get("baseline_source") or src_path).read_text(encoding="utf-8", errors="replace")
        cur_best = self._best_source or baseline_source
        base_ms = float(self.meta.get("baseline_ms") or 0.0)
        wl = json.dumps((self.meta.get("baseline_metrics") or {}).get("workloads") or [], separators=(",", ":"))
        return (
            f"Optimization target: {self.target_id}\n"
            f"Repository file: {self.meta['source_rel']}\n"
            f"Hot function: {self.meta.get('function_name')}\n"
            f"Implementation language: {self._source_language()}\n"
            f"Harness kind: {self.meta['kind']}\n"
            f"Baseline mean latency: {base_ms:.6f} ms\n"
            f"Baseline workloads: {wl}\n\n"
            f"IMPORTANT: Ignore generic Triton/Python wording in boilerplate. You are optimizing "
            f"{self._source_language()} source code for Apple Silicon. Return the complete updated source file, "
            f"not a fragment and not Python/Triton/MLX code, unless the target source itself is that language.\n\n"
            f"Apple Silicon constraints: Metal threadgroup memory <= 32 KB; use simdgroup reductions / "
            f"simdgroup_matrix MMA; coalesce unified-memory reads and avoid bank conflicts; mind ARMv8/v9 NEON "
            f"register pressure; compile with -mcpu=native / -Rpass-missed=loop-vectorize; use llvm-mca when available. "
            f"Preserve all exported symbols/signatures and exact numerical behavior within golden tolerances.\n\n"
            f"Objective: minimize mean latency across all harness workloads while passing 100% golden accuracy checks "
            f"(no NaN/Inf). Higher speedup vs baseline is better.\n\n"
            f"Reference Implementation:\n{cur_best}\n"
        )

    def get_code_format_text(self, *, language: str, target_gpu: str) -> str:
        ext = Path(self.meta["source_rel"]).suffix.lower()
        fence = "swift" if ext == ".swift" else ("c" if ext == ".c" else "metal")
        return (
            "Code format rules:\n"
            f"- Return ONLY the complete updated {self._source_language()} source file for {self.meta['source_rel']}.\n"
            "- No markdown fences, no prose, no diff, no omissions like '... unchanged'.\n"
            "- Preserve all existing public symbols, function signatures, types, and headers/imports.\n"
            f"- If a markdown fence is unavoidable, use ```{fence}, but plain full source is preferred.\n"
        )

    def get_baseline_targets_text(self) -> str:
        base = self.meta.get("baseline_metrics") or {}
        lines = [f"- baseline_mean_ms: {float(self.meta.get('baseline_ms') or 0.0):.6f}"]
        for w in base.get("workloads") or []:
            lines.append("- workload " + json.dumps(w, separators=(",", ":")))
        return "\n".join(lines)

    def get_generation_prompt(self, *, language: str, target_gpu: str) -> str:
        return self.get_definition_text(language=language) + "\n\n" + self.get_code_format_text(language=language, target_gpu=target_gpu)

    def get_solution(self, solution_name: str) -> Optional[Solution]:
        return self._solutions.get(solution_name)

    def register_solution(self, name: str, source: str) -> Solution:
        sol = Solution(
            name=name,
            definition=self._name,
            author="baseline",
            spec=BuildSpec(
                language=SupportedLanguages.TRITON,
                target_hardware=["Apple Silicon"],
                entry_point="main.py::run",
            ),
            sources=[SourceFile(path="main.py", content=source)],
            description=f"seed source for {self.target_id}",
        )
        self._solutions[name] = sol
        return sol

    def make_solution_from_generated_code(
        self,
        *,
        cleaned_code: Any,
        raw_code: Any,
        round_num: int,
        model_name: str,
        target_gpu: str,
        language: str,
    ) -> Solution:
        code = cleaned_code if isinstance(cleaned_code, str) and cleaned_code.strip() else raw_code
        if isinstance(code, dict):
            code = next(iter(code.values()), "")
        text = str(code or "")
        sol = Solution(
            name=f"{self.target_id}_{self.llm}_ksearch_r{int(round_num)}_{int(time.time())}",
            definition=self._name,
            author=str(model_name),
            spec=BuildSpec(
                language=SupportedLanguages.TRITON,
                target_hardware=["Apple Silicon"],
                entry_point="main.py::run",
            ),
            sources=[SourceFile(path="main.py", content=text)],
            description=f"K-Search round {round_num} candidate for {self.target_id}",
        )
        self._solutions[sol.name] = sol
        return sol

    def code_for_world_model_from_raw(self, *, raw: Any, language: str) -> str:
        text = raw if isinstance(raw, str) else str(raw or "")
        # Keep full source for the world model (it is typically small for our targets).
        return text

    def _solution_source(self, solution: Solution) -> str:
        entry = solution.get_entry_source()
        if entry is not None:
            return str(entry.content or "")
        if solution.sources:
            return str(solution.sources[0].content or "")
        return ""

    def run_benchmark(
        self,
        *,
        solution: Solution,
        config: Any = None,
        dump_traces: bool = False,
        round_num: int | None = None,
    ) -> EvalResult:
        source = self._solution_source(solution)
        res = evaluator_core.evaluate_source(self.target_id, source)
        correct = bool(res.get("correct"))
        speedup = float(res.get("speedup") or 0.0) if correct else 0.0
        rn = int(round_num or 0)
        self._last_passed = 1 if correct else 0
        self._last_total = 1
        self._last_trace = str(res.get("text_feedback") or res.get("error") or "")[:4000]
        task_round = {
            "round": rn,
            "correct": correct,
            "speedup": speedup,
            "candidate_mean_ms": res.get("candidate_mean_ms"),
            "baseline_mean_ms": res.get("baseline_mean_ms"),
            "max_abs_err": res.get("max_abs_err"),
            "max_rel_err": res.get("max_rel_err"),
            "error": str(res.get("error") or ""),
            "latency_ms": res.get("candidate_mean_ms"),
            "workloads": res.get("workloads") or [],
        }
        self.rounds.append(task_round)
        if correct and rn > 0 and (self._best_result is None or speedup > float(self._best_result.get("speedup") or 0.0)):
            self._best_result = task_round
            self._best_source = source
        if self._on_eval is not None and rn > 0:
            try:
                self._on_eval(res, source, rn)
            except Exception as exc:
                print(f"[ksearch-adapter] on_eval callback failed: {exc}", flush=True)
        status = "passed" if correct else "failed"
        latency = res.get("candidate_mean_ms") if correct else None
        ev = EvalResult(
            status=status,
            latency_ms=(float(latency) if isinstance(latency, (int, float)) else None),
            reference_latency_ms=(float(res.get("baseline_mean_ms")) if isinstance(res.get("baseline_mean_ms"), (int, float)) else None),
            mean_vs_baseline_factor=(speedup if correct else None),
            speedup_factor=(speedup if correct else None),
            log_excerpt=str(res.get("text_feedback") or res.get("error") or "")[:4000],
            metrics={
                "score": float(speedup if correct else 0.0),
                "correct": bool(correct),
                "max_abs_err": res.get("max_abs_err"),
                "max_rel_err": res.get("max_rel_err"),
                "candidate_mean_ms": res.get("candidate_mean_ms"),
                "baseline_mean_ms": res.get("baseline_mean_ms"),
            },
        )
        return ev

    def seed_eval_for_base_solution(self, *, base_solution: Solution, config: Any = None) -> EvalResult:
        return self.run_benchmark(solution=base_solution, round_num=0)

    def get_last_round_trace_logs_for_prompt(self) -> str:
        return self._last_trace

    def get_last_round_passed_count(self) -> int:
        return self._last_passed

    def get_last_round_total_workloads(self) -> int:
        return self._last_total

    def get_config_for_logging(self) -> Dict[str, Any]:
        return {"target_id": self.target_id, "kind": self.meta.get("kind"), "source": self.meta.get("source_rel")}

    def run_final_evaluation(self, *, solutions: list[Solution], config: Any = None, dump_traces: bool = False,
                             workload_limit: int | None = None) -> dict[str, Any]:
        out = []
        for sol in solutions:
            ev = self.run_benchmark(solution=sol, dump_traces=dump_traces)
            out.append({"name": sol.name, "eval": ev.to_dict(include_log_excerpt=True)})
        return {"solutions": out}


def _seed_structural_world_model(generator: Any, task_name: str, target_id: str, meta: Dict[str, Any]) -> None:
    """Seed a compact valid K-Search world model with structural Apple Silicon actions.

    K-Search's world model requires an LLM JSON bootstrap that is very expensive on
    slow local prefill; seeding the root frontier deterministically keeps K-Search's
    actual action-selection/codegen/refine loop while guaranteeing executable actions.
    The model still refines this world model via K-Search's refine prompt.
    """
    actions = [
        {
            "node_id": "n_mem_coalesce",
            "decision": "Memory hierarchy",
            "choice": "Coalesce unified-memory transactions and stage tiles",
            "action": {
                "title": "Coalesce global memory reads/writes and stage tiles in threadgroup/register memory",
                "description": (
                    "Restructure the hot loop so contiguous threads issue coalesced 16-byte vector loads/stores; "
                    "stage reused tiles in <=32 KB threadgroup memory (Metal) or NEON registers, eliminate redundant "
                    "round-trips to unified memory, and keep boundary handling branch-light."
                ),
                "difficulty_1_to_5": 2,
                "score_0_to_1": 0.92,
                "expected_vs_baseline_factor": 1.25,
                "rationale": "The harness is memory/bandwidth-bound; coalescing and staging directly reduce traffic.",
            },
            "overall_rating_0_to_10": 9.0,
            "confidence_0_to_1": 0.75,
            "notes": "SELF_CHECK: memory-traffic restructuring is a separate axis from compute tiling and launch geometry.",
            "impacts": {
                "memory_bandwidth": {"rating_0_to_10": 9, "risk": "low", "notes": "Coalesced vector accesses and tile staging."},
                "register_pressure": {"rating_0_to_10": 4, "risk": "medium", "notes": "Keep live registers bounded."},
                "compute_intensity_and_hw_fit": {"rating_0_to_10": 6, "risk": "low", "notes": "Fits unified-memory Apple GPU/NEON architecture."},
            },
        },
        {
            "node_id": "n_tiling_unroll",
            "decision": "Execution tiling",
            "choice": "Increase per-thread work and unroll/vectorize inner loop",
            "action": {
                "title": "Tile work per thread and unroll/vectorize the inner loop",
                "description": (
                    "Assign multiple contiguous elements per SIMD lane/thread (ILP), unroll interior iterations by 2-4x, "
                    "specialize non-power-of-two tails, and hoist loop-invariant address/stride calculations."
                ),
                "difficulty_1_to_5": 2,
                "score_0_to_1": 0.84,
                "expected_vs_baseline_factor": 1.18,
                "rationale": "Cuts loop/control and address overhead while increasing memory-level parallelism.",
            },
            "overall_rating_0_to_10": 8.2,
            "confidence_0_to_1": 0.7,
            "notes": "SELF_CHECK: tiling/unrolling is orthogonal to threadgroup memory staging and sync layout.",
            "impacts": {
                "memory_bandwidth": {"rating_0_to_10": 7, "risk": "low", "notes": "More in-flight vector requests."},
                "register_pressure": {"rating_0_to_10": 6, "risk": "medium", "notes": "Unrolling increases live state."},
                "compute_intensity_and_hw_fit": {"rating_0_to_10": 7, "risk": "low", "notes": "Uses NEON/SIMD vector width and ILP."},
            },
        },
        {
            "node_id": "n_simdgroup_sync",
            "decision": "Compute and synchronization layout",
            "choice": "Use simdgroup reductions/matrix ops and minimize barriers",
            "action": {
                "title": "Use simdgroup reductions/simdgroup_matrix MMA and reduce barriers or bank conflicts",
                "description": (
                    "Replace serial reductions with simdgroup/simd_shuffle reductions, use simdgroup_matrix MMA where "
                    "applicable, remove redundant threadgroup_barrier calls, pad shared-memory strides to avoid bank "
                    "conflicts, and choose a threadgroup size that keeps occupancy high."
                ),
                "difficulty_1_to_5": 3,
                "score_0_to_1": 0.78,
                "expected_vs_baseline_factor": 1.15,
                "rationale": "Reduces synchronization and compute latency once memory traffic is efficient.",
            },
            "overall_rating_0_to_10": 7.8,
            "confidence_0_to_1": 0.65,
            "notes": "SELF_CHECK: compute/sync layout is independent from per-thread tiling and coalescing changes.",
            "impacts": {
                "memory_bandwidth": {"rating_0_to_10": 5, "risk": "low", "notes": "Shared-memory bank-conflict avoidance."},
                "register_pressure": {"rating_0_to_10": 5, "risk": "medium", "notes": "MMA accumulator footprint."},
                "compute_intensity_and_hw_fit": {"rating_0_to_10": 9, "risk": "low", "notes": "simdgroup ops match Apple Silicon SIMD width."},
            },
        },
    ]
    root_solution = {"solution_id": None, "parent_solution_id": None, "eval": {}}
    nodes = [
        {
            "node_id": "root",
            "parent_id": None,
            "decision": None,
            "choice": None,
            "overall_rating_0_to_10": 5.0,
            "confidence_0_to_1": 0.5,
            "notes": f"Optimization target {target_id} ({meta.get('kind')}); {meta.get('function_name')}",
            "impacts": {},
            "action": {},
            "solution_ref": root_solution,
            "last_updated_round": 0,
        }
    ]
    for a in actions:
        nodes.append(
            {
                "node_id": a["node_id"],
                "parent_id": "root",
                "decision": a["decision"],
                "choice": a["choice"],
                "overall_rating_0_to_10": a["overall_rating_0_to_10"],
                "confidence_0_to_1": a["confidence_0_to_1"],
                "notes": a["notes"],
                "impacts": a["impacts"],
                "action": a["action"],
                "solution_ref": {"solution_id": None, "parent_solution_id": None, "eval": {}},
                "last_updated_round": 0,
            }
        )
    wm_obj = {
        "kernel_summary": (
            f"{target_id}: optimize {meta.get('function_name')} in {meta.get('source_rel')} for Apple Silicon. "
            "Focus on coalesced unified-memory traffic, low-sync SIMD/simdgroup execution, and vectorized neural compute."
        ),
        "open_questions": [
            "Which workload regime dominates mean latency?",
            "What is the limiting factor: bandwidth, sync, or instruction overhead?",
            "Which loop/vector width best fits NEON/Metal register budgets?",
        ],
        "decision_tree": {"root_id": "root", "active_leaf_id": "root", "nodes": nodes},
        "computed_signals": {"round_index": 0, "trace": {}},
    }
    try:
        from k_search.kernel_generators.world_model import dump_world_model_obj, load_world_model_obj

        normalized = load_world_model_obj(json.dumps(wm_obj)) or wm_obj
        text = dump_world_model_obj(normalized) or json.dumps(wm_obj, indent=2)
        generator._wm.set(task_name, text)
    except Exception:
        generator._wm.set(task_name, json.dumps(wm_obj, indent=2))


def run_ksearch_batch(
    target_id: str,
    llm: str,
    *,
    max_opt_rounds: int = 5,
    stagnation_k: int = 5,
    seed_source: Optional[str] = None,
    on_eval: Optional[Callable[[Dict[str, Any], str, int], None]] = None,
    max_output_tokens: int = 4096,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run one bounded K-Search world-model batch and return the best source/eval."""
    log = log or (lambda m: print(m, flush=True))
    backend = llm_config.get_backend(llm, force_reload=True)
    task = PipelineKSearchTask(target_id, llm, on_eval=on_eval)
    if seed_source is None:
        seed_source = Path(task.meta.get("baseline_source") or (REPO_ROOT / task.meta["source_rel"])).read_text(
            encoding="utf-8", errors="replace"
        )
    seed_name = f"{target_id}_seed_r0"
    task.register_solution(seed_name, seed_source)

    artifacts_dir = str(harness.TASKS_DIR / target_id / "ksearch_artifacts")
    generator = WorldModelKernelGeneratorWithBaseline(
        model_name=str(backend.get("model") or "local-model"),
        language="triton",  # K-Search's generic code prompt; task code_format overrides language rules
        target_gpu="Apple Silicon (M-series / Colab G4)",
        api_key=str(backend.get("api_key") or "local"),
        base_url=str(backend.get("base_url") or ""),
        artifacts_dir=artifacts_dir,
        wm_max_difficulty=4,
    )
    # Hot-reloadable OpenAI-compatible client reading llm_backends.yaml on every request.
    generator.client = llm_config.DynamicOpenAIClient(llm, default_max_tokens=int(max_output_tokens))
    # Ensure the world model has executable structural actions even if bootstrap JSON is unavailable.
    wm_path = Path(artifacts_dir) / task.name / "world_model" / "world_model.json"
    continue_wm = "auto" if wm_path.exists() else None
    if not continue_wm:
        _seed_structural_world_model(generator, task.name, target_id, task.meta)
    log(
        f"[K-Search] target={target_id} llm={llm} model={backend.get('model')} "
        f"max_opt_rounds={max_opt_rounds} stagnation_k={stagnation_k} resume_wm={bool(continue_wm)}"
    )
    error = ""
    try:
        generator.generate(
            task=task,
            max_opt_rounds=int(max_opt_rounds),
            wm_stagnation_window=int(stagnation_k),
            continue_from_solution=seed_name,
            continue_from_world_model=continue_wm,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        log(f"[K-Search] generator error: {error}")

    if task._best_result is not None and task._best_source:
        log(
            f"[K-Search] best verified speedup={float(task._best_result.get('speedup') or 0):.4f}x "
            f"latency_ms={task._best_result.get('candidate_mean_ms')}"
        )
        return {
            "ok": True,
            "error": error,
            "source": task._best_source,
            "best": task._best_result,
            "rounds": task.rounds,
        }
    # No passing candidate in this batch: return baseline seed as safe handoff artifact.
    log(f"[K-Search] no improved passing candidate (error={error or 'none'}); handing off seed source")
    return {
        "ok": False,
        "error": error or "no verified K-Search candidate",
        "source": seed_source,
        "best": None,
        "rounds": task.rounds,
    }
