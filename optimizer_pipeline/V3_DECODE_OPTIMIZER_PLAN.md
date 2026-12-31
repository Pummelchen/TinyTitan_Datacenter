# Revised Plan — Autonomous TTDD V3 Decode Optimizer (K-Search ↔ ShinkaEvolve)

**Status:** replaces the old micro-kernel optimizer targets. The old pipeline
(`optimizer_pipeline/discover_targets.py` with `c99_v2_gate_*`, `metal_v2_copy_probe`,
`swift_sampling`) is **deprecated for this goal** and must not be used for V3 decode work.

This plan was checked against the actual repository and all four nodes on 2026-12-31.
It corrects the earlier plan's risk items 1, 2 and 5, and adds the missing measurement,
quality-gate, and LLM-focus infrastructure needed to actually reach the targets.

---

## 1. Non-negotiable objective (brutally explicit)

**Optimize TTDD V3 end-to-end decode throughput on the 4-node M2 cluster until both targets pass:**

| Target | Probe | Required |
|---|---|---:|
| **S1** single session | canonical prompt `difference swift vs c++ in detail in 10 chapters` | **≥ 25.0 tok/s** (≤ 40 ms/step) |
| **S4 distinct** 4-session continuous batching | four locked prompts from `V3/BENCHMARK_PROMPTS.md`, independent prefills, one `stepDecodeK0(activeSessions: 0..<4)` batch | **≥ 90.0 tok/s aggregate** (≤ 44.4 ms/step) |
| **Quality** | existing V3 quality gate | **PPL delta ≤ 0.65%**, **greedy agreement ≥ 98.0%** (baseline exact all-MXFP4 is 0.0% / 100.0%), no NaN/Inf |
| **Memory** | all nodes | **zero swapout delta**, within existing 6.00 GB/node RSS gate |

Rules that are hard constraints, not suggestions:

- **No quantization downgrade of Nano and no quality-losing format change.** The
  lossless exact all-MXFP4 path is the reference. Known HOBBIT Variant-D/G/E
  quality failures (see `V3/RESULTS.md` §10–15) are not acceptable shortcuts.
- **Optimize TTDD V3 only.** Do not optimize V1, V2, standalone micro-kernels, or unrelated tools.
  Mutation scope is the V3 decode path:
  - `V3/Sources/TTDDv3/**` (primary)
  - V3-linked decode-critical dependency files only when discovery selects them:
    `V3/Sources/MetalBackendV2/**`, `V3/Sources/TB4NetC/**`, `V3/Sources/TTDDMemoryBandwidth/**`
  - Read-only/forbidden: `V3/Tests/**` probes and gates, `V3/BENCHMARK_PROMPTS.md`,
    `V3/Package.swift` build flags, model weights/manifests, `V2/Sources/TTDDv2/**`, `V1/**`,
    `tools/**` production scripts, `mistral-run/ttdd`, `bin/*`.
- **The LLM/Shinka/K-Search must discover the bottleneck file/function autonomously**
  from the live profile + auto-generated source catalog. No human-pre-selected file list.
- **Do not mark the target converged because progress stalled.** The run succeeds only
  when both S1 and S4-distinct thresholds and the quality/zero-swap gates pass.
- **Never print secrets, API keys, gateway keys, Node passwords, or credentials.**

---

## 2. Verified audit of the earlier plan

### Risk 1 — Evaluation / distribution design was wrong

What the earlier plan assumed:

> Build on node1, then push the built test binary/artifacts to nodes 2–4 with `ttdd-tb4-copy`.

What is actually in the repository:

- `tools/run_v2_4node_test.sh` does **not** distribute anything. `run_on_rank()` SSHes
  to each node and runs `cd ~/Downloads/TTDD/${SOURCE_DIR}; ${REMOTE_CMD}` on that
  node's own source copy. Each node's `~/.build` is independent.
- The four source trees are **not identical**:
  - node1 vs node2/node3/node4: **20 Swift files differ**, and node1 has
    `V3PrefixDiskCache.swift` + `V3PrefixDiskCacheTests.swift` which nodes 2–4 lack.
  - local `TinyTitan_Datacenter` vs node1: 3 files differ
    (`V3RadixCoWStatePool.swift`, `V3S3FIFOExpertCache.swift`, `V3TreeRejectionSamplerTests.swift`).
  - node1 also has an injected untracked `V3/Tests/TTDDv3Tests/ShinkaGateTests.swift`
    that local and nodes 2–4 do not have.
- Running the current probe against the current trees would therefore measure
  different code on different ranks, and a candidate edited only on node1 would not
  be executed by nodes 2–4.
- `ttdd-tb4-copy` **does exist** on all four nodes (`~/Downloads/TTDD/bin/ttdd-tb4-copy`)
  and is a real node1→nodes 2–4 TB4 bulk directory/file copier. The existing
  `tools/run_v2_all24_hardware_gates.py` shows the proven pattern:
  1. `rsync` source (excluding `.build/models/logs`) to node1 workspace.
  2. Build on **node1 only** with release test flags.
  3. Stage the self-contained `V3/` package (or minimal `V3/Package.swift`, `V3/Sources`, `V3/Tests`, `V3/tools` plus `.build/out/Products/Release/TTDDv3Tests.xctest` and `*.bundle`).
  4. `ttdd-tb4-copy "$STAGE_DIR" "~/Downloads/TTDD/V3"`.
  5. On peers: symlink `.build/release -> out/Products/Release` and codesign if needed.
  6. Run `swift test -c release --skip-build --filter ...` on all four ranks in lockstep.
- `tools/run_v2_qualification.py` also implements safe scratch roots below
  `~/Downloads/TTDD/` and rsync/build/copy logic, but uses all-node rsync rather than TB4;
  the `run_v2_all24_hardware_gates.py` staging recipe is the faster reference.

**Required change:** establish one canonical baseline snapshot and one persistent
sandbox per node; build only on node1; stage only the changed build product via
`ttdd-tb4-copy`; verify manifest hashes on all four nodes; test the baseline on all
four ranks before trusting any optimization result.

### Risk 2 — Production pause/restore is real, but the existing script has a trap

Verified current state:

- `pgrep '^\./(mistral-run|bin)/ttdd serve'` is empty on all four nodes.
- `http://100.121.201.101:8089/health` is currently unreachable.
- A production watchdog process is running on node1 (`/Users/node1/Downloads/TTDD/ttdd-watchdog.sh`).

Important trap: `tools/run_v2_4node_test.sh --pause-prod` installs `restore_prod` on EXIT
that **always starts production `ttdd serve` and re-enables the watchdog**, regardless of
whether production was running before the evaluation. Blindly using it while production
is intentionally down would surprise-start production after the first probe. It also
requires the sudo / `NODE_PASSWORD` path for launchd changes.

**Required change:**

1. Before any probe, snapshot production state on all four nodes (serve PIDs, launchd
   watchdog/serve-agent states, health status).
2. Pause production/watchdog for the **probe window only**, after compilation has already
   succeeded; restore the **exact prior state** on every exit path (normal, exception,
   SIGINT/SIGTERM, SSH failure). Never start production if it was not running beforehand.
3. Add an explicit `--allow-prod-pause` (or equivalent) sign-off flag for real runs and an
   emergency `restore_production.py` / marker file checked at optimizer startup and by the
   outer watchdog, so a crashed daemon cannot leave the cluster paused.
4. Verify `/health` and restore result, log pause duration, and fail closed if restore fails.
5. Build on node1 without pausing production when possible (compile phase), but warn/log
   that builds may contend with live production; if strict benchmarks must be isolated,
   run the build+probe inside a bounded pause window. The baseline/candidate protocol must
   be identical for all measurements.

### Risk 5 — Single-file/full-file evolution will not work for V3

The earlier plan said "per-cycle single-file focus" and to wrap the file in
`EVOLVE-BLOCK` markers. That is still insufficient:

- `V3DistributedModelRunner.swift` is **9,222 lines / ~488 KB** (whole V3 target is
  26,199 Swift lines). It cannot fit in local Unsloth's 131,072-token context (90% budget
  = 117,964 tokens), and K-Search/Shinka cannot reliably emit a complete replacement file
  under the generation budget. The old single-file genome/evaluator would fail or truncate.
- `V3/RESULTS.md` shows the remaining gaps are architectural: event-serialized stage
  pipelines, 100 ring collectives, slot resolve/NVMe exposure, CPU/GPU overlap, dispatch
  fusion, cache residency. These may touch multiple functions and occasionally companion
  files (`MetalBackendV2`, `TB4NetC`, etc.).
- The earlier "correctness gate: deterministic-stable tokens" is too weak for the user's
  no-quality-loss requirement. A fast but semantically degraded engine would pass it.

**Required change — focus-region evolution + real quality gates:**

- Replace full-file genomes with a **focus-region genome**: discovery selects an
  autonomous file + declaration/method/block (validated against the auto-generated source
  catalog), the pipeline extracts the exact baseline region with line/hash anchors, and
  K-Search/Shinka edit **only that focus region** (small enough for context/output).
  The evaluator splices the candidate region back into the current-best V3 workspace at
  that exact anchored location and builds the full V3 engine. This is whole-V3 evaluation
  with function-level search.
- The prompt includes the focus region plus automatically retrieved surrounding/interface
  context. It may never depend on a human-picked hotspot.
- Require compile success before any remote probe; candidate marker/region validation;
  fail closed if anchors/hashes do not match.
- Use the real quality gates (see §4), not merely "deterministic stable" tokens.
- Optionally support a validated **two-region companion patch** later if the discovery
  loop proves that a single-region change cannot express a required cross-file interface;
  do not start with multi-file genome containers.

### Additional corrections found during audit

- **Canonical baseline is ambiguous right now.** node1's tree is newest for some V3 cache
  files, local git HEAD has a slightly different `RadixCoWStatePool`/`S3FIFO`, and nodes
  2–4 are older. Snapshot node1's V3 tree into the pipeline baseline, record hashes, and
  sync that single baseline to all four sandbox copies. Do not mix trees.
- **Old baseline numbers are not trustworthy for the new gate.** `V3/RESULTS.md` records
  useful historical measurements (e.g., S1 ~14.4 tok/s, S4 fork ~44 tok/s, S4 distinct
  ~21–22 tok/s, exact quality gate PASS 0%/100%), but because the four node trees differ,
  re-measure baseline with the canonical synced tree and the fixed protocol.
- **The targets are hard and above the current compute floor for distinct S4.** Existing
  measurements put the zero-sync GPU/CPU floor around ~44 ms S1 / ~52–55 ms S4 while the
  targets require ≤40 ms S1 / ≤44.4 ms S4. The optimizer must search structural changes
  (event reduction/overlap, CPU/GPU overlap, dispatch fusion, ring/cache/NVMe hiding),
  not just tune one kernel. Do not stop early.
- **Current `run_v2_4node_test.sh` must be invoked from node1 for TB4 SSH targets**, not
  directly from the MacBook for `10.44.x.x` addresses. Build/stage orchestration on the
  MacBook can SSH to node1 and invoke the node1-side script.
- **Existing profile hooks are available and should be used:** `V2-TRACE` lines from
  `V3PerformanceProbeTests` provide `V3-PROBE` (`s1_tok_s`, `s4_tok_s`, step times) and
  `V3-PROBE-S4-DISTINCT`; env-gated `TTDD_V2_K0_PROFILE=1`, `TTDD_V3_SLOT_PROFILE=1`,
  `TTDD_V3_GPU_PROFILE=1`, `TTDD_V3_COMPUTE_BREAKDOWN=1` emit `k0_profile`,
  `exec_profile`, `comb_profile`, `cb_gpu_profile`, `k0_gpu_profile`, `split_profile`
  with stage timings/SLOT/NVMe fields. These env gates read process-start static flags,
  so profiling must be a separate invocation from the scored run.

---

## 3. Revision of Risk 1: correct remote evaluation architecture

Implement `optimizer_pipeline/decode_evaluator.py` as the single source of truth for
V3 decode evaluation.

### 3.1 Canonical baseline and persistent sandbox

1. **Once, before optimization:**
   - Snapshot the canonical V3 baseline from the self-contained local `V3/` package
     (reconciled with node1's newest V3 edits) into `optimizer_pipeline/v3_baseline/`
     (include `V3/Package.swift`, `V3/Sources/`, `V3/Tests/`, `V3/tools/`; exclude `.build`,
     logs, and any injected `ShinkaGateTests.swift`).
   - Write `baseline_manifest.json` with SHA-256 for every file and a combined baseline ID.
   - Maintain a **current-best snapshot** (`optimizer_pipeline/v3_state/current_best/`)
     that starts equal to baseline and is updated only after verified promotions.
2. **Node sandbox:** stable remote path on every node:
   `~/Downloads/TTDD/V3/` (safe path below `~/Downloads/TTDD`; never
   touch production `mistral-run/ttdd`, `bin/`, or model/run data; node1 source is at `~/Downloads/TTDD/V3/`).
3. **Initial sync/build:** rsync canonical source to node1 sandbox; build on node1 with
   the existing release test flags; stage minimal source + xctest bundle via
   `ttdd-tb4-copy` to nodes 2–4; verify manifest hashes; run one baseline probe.
4. **Per candidate:**
   - Build the candidate's changed file in the persistent node1 sandbox (warm incremental
     build cache; no clean rebuild).
   - If compile fails: return compile diagnostics immediately; no peer copy, no pause,
     no probe.
   - If compile succeeds: stage minimal changed source (if needed for test package) and
     `TTDDv3Tests.xctest` + resources via `ttdd-tb4-copy` to peers; verify hashes; run
     fixed probe with `--skip-build`.
   - After evaluation: restore sandbox to `current_best` (unless candidate is promoted;
     then update `current_best` atomically and keep it).

Use `tools/run_v2_all24_hardware_gates.py`'s staging/build flags as the verified reference
(`swift build -c release --build-tests -Xswiftc -O -Xswiftc -enable-testing -Xswiftc -target-cpu -Xswiftc apple-m2 -Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2`,
then copy `TTDDv3Tests.xctest` and bundles). Validate the staging recipe once with a
baseline probe on all four ranks before enabling multi-day runs.

### 3.2 Fixed, pipeline-controlled measurement gate

Create a pipeline-owned `V3OptimizerGateTests.swift` injected into the sandbox test target
from `optimizer_pipeline/gates/` (overwrite on every evaluation; excluded from candidate
mutation). It is based on the verified `V3PerformanceProbeTests` + `ShinkaGateTests`
patterns, but standardized:

- Canonical S1 prompt and S4-distinct prompts exactly from `V3/BENCHMARK_PROMPTS.md`
  (do not change prompts or tokenization).
- Run S1 and S4-distinct in one process with fixed warmup/steps (proposal: warmup 8,
  S1 steps 32, S4-distinct steps 16; repeat 2–3 trials and record median/mean; keep the
  protocol versioned and identical for baseline/candidates).
- Emit compact `[V2-TRACE]` JSON:
  - `task: "V3-OPT-E2E"`: `s1_tok_s`, `s1_step_ms`, `s4_distinct_tok_s`,
    `s4_distinct_step_ms`, trial values, sequence hashes per session, prompt token counts,
    `swapouts_delta`, `engine_error`.
  - `task: "V3-OPT-QUALITY"` (when requested): `holdout_tokens`, `ppl_delta_pct`,
    `greedy_agreement_pct`, `passed`, `swapouts_delta`.
  - In profile mode only: parse existing `V2-TRACE` stage/debug lines
    (`k0_profile`, `exec_profile`, `comb_profile`, `cb_gpu_profile`, `k0_gpu_profile`,
    `split_profile`, `V3-PROBE`, `V3-PROBE-S4-DISTINCT`).
- Fixed environment for scored runs (match `V3/RESULTS.md` locked exact benchmark):
  `TTDD_V3_ALL_MXFP4=1`, `TTDD_V3_BLOCK_WAIT=1`, `TTDD_V3_SLOT_FLAG_SYNC=1`,
  `TTDD_V3_RING_FLAG_SYNC=1`, `TTDD_V3_CPU_WIDE=1`, `TTDD_V3_CPU_SHORTCUT=1`,
  `TTDD_V3_SPLIT_MOE=1`; verify these are the actual defaults at implementation time and
  pin them in the protocol manifest. Do not enable profile env flags during scored runs.
- Evaluator verifies all 4 ranks ran, all emitted the same deterministic sequences,
  no errors/NaNs, and zero swapout delta.

### 3.3 Parsing, caching, and result contract

`decode_evaluator.py` returns a structured result (and writes SQLite/cache JSON):

```json
{
  "correct": true,
  "success": false,
  "compile_ok": true,
  "s1_tok_s": 0.0,
  "s4_distinct_tok_s": 0.0,
  "s1_step_ms": 0.0,
  "s4_distinct_step_ms": 0.0,
  "swapouts_delta": 0,
  "quality": {"ppl_delta_pct": 0.0, "greedy_agreement_pct": 100.0, "passed": true},
  "score": 0.0,
  "target_gap": {"s1_tok_s": 25.0, "s4_tok_s": 90.0},
  "profile_summary": {},
  "compile_log": "",
  "error": "",
  "text_feedback": "..."
}
```

- **Evaluation cache:** key = SHA-256(candidate focus-region bytes + base snapshot ID +
  protocol version + gate test hash). Return cached result without remote build/probe.
  This matters because Shinka/K-Search resample/cross-over repeated programs.
- **Fast reject:** syntax/region/anchor validation locally; compile-only on node1 before
  any peer copy or production pause.
- **Resource containment:** strict timeouts on SSH/rsync/tar/build/stage/probe; kill and
  restore on timeout; never leave nodes paused; capped logs.
- **Production guard:** capture/restore exact prior production state; explicit
  `--allow-prod-pause` sign-off; pause only for the probe phase; emergency restore marker.

---

## 4. Quality and fitness semantics (replaces old speedup-only score)

### Hard gates

1. **Compile gate:** candidate compiles with package warnings-as-errors and produces the
   `TTDDv3Tests` test bundle. If compile fails → score 0 / reject, return compiler errors.
2. **Probe gate:** all four ranks complete both S1 and S4-distinct probe measurements with
   finite values, no errors, matching token sequences across ranks, and
   `swapouts_delta == 0` on all nodes.
3. **Quality gate (must not be skipped for promoted candidates):**
   - Per improving candidate: run the cheap 128-token holdout diagnostic using
     `V3QualityGateTests` / `evaluateHoldoutQualityGate` (`TTDD_V3_QUALITY_DIAG_COUNT=128`);
     require reasonable pass margins (exact baseline reports 0.0% / 100.0%).
   - For every promotion/threshold/final candidate: run the full 2,048-token holdout gate
     (`ppl_delta_pct <= 0.65`, `greedy_agreement_pct >= 98.0`, `swapouts_delta == 0`).
   - If MTP/Tree-MTP code is touched: also run the existing 512-token real-model Tree-MTP
     greedy parity gate; require PASS on all ranks.
   - Never accept a candidate that only "runs deterministically" while degrading quality.
4. **No forbidden changes:** model files, prompts, tests/probes, quantization format,
   `V3/Package.swift` flags, production binaries must remain byte-identical; snapshot diff
   checks fail closed. Exact all-MXFP4 / lossless execution remains mandatory.

### Fitness score for Shinka/K-Search

```
raw_progress = 0.40 * (s1_tok_s / 25.0) + 0.60 * (s4_distinct_tok_s / 90.0)
combined_score = raw_progress if all hard gates pass else 0.0
success = s1_tok_s >= 25.0 and s4_distinct_tok_s >= 90.0 and quality_passed and zero_swap
```

- Weighting S4-distinct higher reflects its much larger gap; both are still required
  because `success` is a conjunction, not an average.
- Also record raw S1/S4 tok/s, baseline deltas, error percentages and target gaps in
  state and in every LLM prompt.
- A candidate that improves one metric while regressing the score is not promoted; the
  best verified snapshot is retained.

### Convergence / stopping

- `SUCCESS` only when `success == true` (both thresholds + quality + zero-swap).
- Stagnation K=5 is **not** `CONVERGED`. It triggers a strategy reset:
  re-profile current best, rebuild source catalog, ask the discovery LLM for a new
  diagnosis/focus, broaden actions from K-Search world model, and continue. Mark
  `STALLED_RESET` in state with a cycle counter and keep going.
- `--max-cycles`/`--smoke-test` exits cleanly only as an explicit smoke/limit mode and
  must report whether success was reached; it must not falsely mark the target done.
- Outer watchdog only stops when the daemon exits 0 for `SUCCESS` (or explicit smoke/limit).

---

## 5. Autonomous bottleneck discovery infrastructure (core novelty)

Make this automatic, repeatable, and useful to both LLMs.

### 5.1 Auto-generated whole-V3 source catalog

At every new best snapshot (and before each cycle if sources changed), scan the allowed
mutable roots and create `source_catalog.json`:

- file path, line count, SHA-256, mutable-root tag;
- Swift declarations/symbols with line ranges and sizes: `func`, `var`, `struct`,
  `class`, `enum`, `extension`, top-level blocks, C/Metal functions/kernels;
- cross-file references/imports where easy; size filters so focus regions stay within
  LLM context/output budgets;
- **no hardcoded list of target files or hotspot functions**.

Discovery LLM receives the catalog summary + profile + current best diff and must output
a structured JSON diagnosis including `file`, `symbol`, `line_range`, `stage`, `evidence`,
`change`, `risks`, `expected_effect`. The pipeline validates the file/symbol against the
catalog and extracts the focus region with anchor/hash verification.

### 5.2 Profile harvesting

Run a separate profiled evaluation (cached by base snapshot):

- Enable existing env gates (`TTDD_V2_K0_PROFILE=1`, `TTDD_V3_SLOT_PROFILE=1`,
  `TTDD_V3_GPU_PROFILE=1`, `TTDD_V3_COMPUTE_BREAKDOWN=1`) and parse every
  `[V2-TRACE]` JSON line from all four ranks.
- Aggregate per-step medians, min/max, per-rank skew, cumulative `nvme_bytes`, cache
  hits/misses, and key phase fields:
  - `k0_profile`: `prep_us`, `exec_us`, `collect_us`, `step_us`, NVMe/cache counters;
  - `exec_profile`: `pump_us`, `ring_collective_us`, `ring_poll_wait_us`,
    `slot_resolve_us`/worker waits, `tail_wait_us`, `waveA_m`, `dual`;
  - `comb_profile`, `cb_gpu_profile`, `k0_gpu_profile`, `split_profile` when available.
- Produce a concise deterministic `profile_summary.json` and a human/LLM text block
  ranking phases by measured contribution and % of step, with no hand-authored bottleneck
  claims. Re-profile after promotions and on stagnation resets; do not re-profile every
  failed candidate unless needed.
- LLM prompt includes the profile summary, S1/S4 gaps, current best diff, hardware
  constraints, and quality gate state. This is the feedback signal that lets the LLM
  learn where the problems are.

### 5.3 Focus-region extraction and candidate format

- Given the LLM-selected file/symbol or line range, extract a contiguous focus region
  (a method/function/declaration or small group) plus automatic context:
  - focus region itself (editable);
  - nearby type declarations, properties, helper signatures, call sites, and relevant
    other-file interface excerpts (read-only context in prompt).
- Write focus metadata: `base_file_hash`, `start_line`, `end_line`, `anchor_signature`,
  `language`, `focus_region`, `context_manifest`.
- Genome for Shinka is the focus region wrapped in `// EVOLVE-BLOCK-START/END`; evaluator
  splices it back into `current_best` at the anchored range, builds the whole V3 engine,
  and runs the fixed gate. Invalid anchors/regions → fail closed with actionable feedback.
- This supports whole-V3 behavioral changes while keeping output within local model
  generation limits; discovery can choose a different file/function on every cycle.

### 5.4 LLM/Shinka/K-Search prompt changes

- Rewrite `optimizer_pipeline/ksearch_adapter.py` task definition/code format/world-model
  seed actions for V3 decode:
  - V3 decode engine, exact lossless MXFP4, S1/S4 targets, quality gates;
  - structural action families: event/sync reduction and overlap, CPU NEON/GPU overlap,
    slot resolve/prefetch/NVMe hiding, cache residency/eviction, fusion/dispatch reduction,
    ring collective scheduling, workload-aware attention/MoE scheduling, preserving
    interfaces;
  - explicitly forbid model quantization changes, test/prompt edits, and full-file output;
  - seed K-Search world model with executable structural actions (pre-seeded WM frontier)
    so slow local LLM does not burn calls on bootstrap JSON; still let K-Search refine it.
- Rewrite Shinka `task_sys_msg` for V3 end-to-end objective, focus-region replacement,
  exact quality gates, Apple M2 cluster facts, common Swift compile constraints, and
  target gaps. Feed compiler diagnostics + profile deltas + previous best diff into
  `text_feedback`; the evaluator returns this on every candidate.
- Keep two LLM choices (`--llm colab` / `--llm local`) and the hot-reload/context-safe
  proxy (`:8901`, 90% budget, no forced local timeout); no secret logging.
- Prefer the faster live LLM when available (Colab G4 Nano) for multi-day reasoning;
  local works immediately but is slow; never auto-allocate Colab GPU.

---

## 6. Relay loop (replaces micro-kernel relay)

For the V3 decode target:

1. **Baseline/canonical sync** (once) → measure baseline S1, S4-distinct, quality,
   profile; save baseline snapshot and leaderboard.
2. **Each cycle:**
   - Refresh/load `profile_summary` and `source_catalog` for current best.
   - **Discover:** LLM ranks bottlenecks and selects focus file/region; pipeline
     validates and extracts focus region with context. No human file target.
   - **Leg A (K-Search):** bounded world-model batch (e.g. 1–2 generation rounds per
     cycle for cost; stagnation K=5) on the focus region; every generated candidate is
     spliced, compiled, evaluated by the unified remote gate, cached, recorded in
     `state.db`; keep highest verified score.
   - **Handoff A→B:** wrap K-Search's best verified focus region in EVOLVE markers and
     seed Shinka task folder (batch base snapshot fixed for the Shinka batch).
   - **Leg B (Shinka):** multi-island batch (2–4 islands, small generation batch) on the
     same focus region with compile/profile/quality feedback; extract best correct
     program from `programs.sqlite`, verify with unified evaluator.
   - **Promote B→A:** if it beats global best score and passes fast quality gate, update
     current-best snapshot and state; full quality gate for promotion/threshold/final;
     feed the new best into the next cycle's profile/discovery.
   - **Stagnation:** if 5 consecutive cycles produce <1% score improvement, mark
     `STALLED_RESET`, re-profile, ask discovery for a fresh diagnosis/focus (do not mark
     converged, do not advance away).
3. **Cost/speed controls:**
   - Evaluation cache keyed by candidate+base+protocol; compile-only reject before peer
     stage/probe; build node1 warm incremental; TB4 stage minimal xctest bundle; probe
     only after successful compile; profile amortized; don't run full quality gate on
     every failed/lower candidate; single focus region; seeded K-Search WM; keep context
     under local 90% budget.
4. **Safety:** never mutate tracked repo source; all work in `optimizer_pipeline/` and
   sandbox; all remote changes confined to `~/Downloads/TTDD/V3/`; exact
   production-state restore; timeout every subprocess; lock single instance.

---

## 7. Deliverables / leaderboard updates

Continuously update:

- `optimized_output/LEADERBOARD.md`: per target (S1 / S4-distinct) baseline tok/s,
  best tok/s, target gap, speedup vs baseline, quality PPL/greedy deltas, winning
  engine/cycle, status (`IN_PROGRESS`, `STALLED_RESET`, `SUCCESS`), scope files.
- `optimized_output/drop_in_files/`: clean current-best V3 files mirroring repo paths,
  no EVOLVE markers, only verified changes; never alter source tree directly.
- `optimized_output/patches/apply_all_winners.patch`: clean cumulative git-style diff
  from canonical baseline to current-best verified snapshot; only include changes that
  passed quality/zero-swap and improved verified objective. Remember target is not
  complete until both S1≥25 and S4≥90.
- `optimizer_pipeline/state.db` + `cycles/<n>/`: cycle results, compile logs, profile
  summaries, quality evidence, remote logs, promotion history, cache.

---

## 8. Implementation order

1. **Canonical baseline snapshot + node sandbox sync** (node1 newest V3 tree; remove
   injected `ShinkaGateTests`; sync all 4 nodes; build node1; stage via TB4; verify hashes;
   baseline probe all 4 ranks).
2. **`decode_evaluator.py`** (stable sandbox, compile/stage/probe split, production guard,
   TB4 stage recipe, timeouts, evaluation cache, trace parsing, result contract).
3. **Fixed gate test** (`optimizer_pipeline/gates/V3OptimizerGateTests.swift`) with S1/S4
   protocol, quality diagnostic/full gate hooks, profile trace harvesting; verify baseline.
4. **Focus-region genome + source catalog + discovery prompt** (replace old target rules,
   `harness.py`/`evaluator_core.py`/`ksearch_adapter.py`/`shinka_runner.py`/`relay_daemon.py`
   paths for V3 decode; keep old modules untouched/unused for safety).
5. **Watchdog/CLI updates** (`--allow-prod-pause`, `--smoke-test`, `--max-cycles`,
   emergency restore marker, updated logs/leaderboard; keep dual LLM/hot reload/power/lock).
6. **Validation:** baseline reproducibility (repeat probe; median/noise); compile-fail
   candidate path; one promoted candidate through K-Search→Shinka handoff; full quality
   gate; production restore test from paused and non-running states; ensure no secrets,
   no tracked mutations, no leftover processes.

Do not start a long optimization run until the baseline canonical sync + fixed probe +
quality gate are verified on all four ranks.
