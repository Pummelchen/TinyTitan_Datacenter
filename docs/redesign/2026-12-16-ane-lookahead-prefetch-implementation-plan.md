# ANE lookahead prefetch — implementation plan for an AI coder agent (2026-12-16)

Companion to [the research proposal](2026-12-16-ane-lookahead-prefetch-research.md).
Read that first. This document is the work order: it lists every task in order,
with exact files, interfaces, tests, measurements and stop conditions.

**Status:** planned. Nothing here is implemented. Do not report a task as done
until its acceptance gate has passed on the nodes, with evidence committed.

---

## 0. Ground rules (read before coding)

1. **Follow `AGENTS.md`.** Source edits happen on the MacBook. Builds run on
   `node1` (`tools/build_m2_release.py` for release binaries). Tests, inference
   and benchmarks run only on `node1`–`node4`, never on the MacBook. Every
   node path stays under `~/Downloads/TTDD`. Before any distributed run, check
   the console, the full ring, fan, Tailscale, Wi-Fi/default route, memory and
   existing processes. Never run a degraded three-node workload.
2. **Output invariance is the core contract.** Predictions may only change
   *which experts are read early and where they are staged*. They must never
   change routing, weights, accumulation order or the expert slab contents
   used for compute. Every candidate must reproduce:
   - the frozen promoted 12-token sequence `[3709, 27, 91, 316, 52933, 91, 29, 837, 198, 262, 364, 803]`;
   - the pure-Q8 5/5 sequence `[3709, 5513, 4961, 328, 248044]` (Q8 package set);
   - the canonical 512-token greedy output SHA of the paired control arm.
3. **Resources:** zero new swap; per-node peak ≤ 5,222.4 MiB. Current peaks
   are 4,396–5,088 MiB, so total new resident memory must stay within about
   **≤100 MiB/node** unless L1/L2 budgets are reduced in the same change, with
   paired evidence.
4. **Everything is opt-in until qualified.** Every new behaviour sits behind
   an env flag whose default is off. A flag must have:
   (a) an activation counter printed in the existing `[TP4-...]`/fast-audit
   lines; (b) a unit test proving that the flag reaches the new code path;
   (c) a build receipt for the tested binary. A flag that never activates is a
   failed experiment, not a negative result.
5. **Fail closed to "no prediction".** Any predictor error (missing
   artifact, ANE placement not `.neuralEngine`, shape mismatch, prediction
   throws) disables prediction for that request and increments a counter. It
   must never throw into the inference path and never fall back to CPU
   compute for the model.
6. **Paired, interleaved A/B only.** Use `tools/serve_ab.sh` with alternating
   A/B/A/B arms, at least 3 pairs. Report paired deltas with spread.
   Measure cold (first request after start, `TTDD_PREWARM_EXPERTS=0`) and warm
   (second request) separately.
7. **Do not touch** `README.md`, `Vendor/TB4Net/`, or `legacy/pre-redesign/`.
   Keep Swift 6 strict concurrency, warnings-as-errors and the SwiftLint
   config clean.
8. **Commit discipline:** one focused commit per task (`feat(prefetch): ...`,
   `test(prefetch): ...`, `docs(prefetch): ...`). Record results in a new
   `docs/redesign/2026-12-XX-lookahead-prefetch-results.md` and in the wiki
   Project-Tracker/News once a phase concludes.

Key code locations (verify line numbers before editing; they drift):

| Concern | Location |
|---|---|
| Prefill layer flow | `Sources/Runtime/DistributedBatchExecutor.swift` `executeLayerBatchImpl` (serial path ~L737–778) and `runMoEGroup` (~L143–276) |
| Synchronous expert load | `DistributedBackend.loadExpertSlices` (`Sources/Runtime/DistributedBackend.swift` ~L5565). It already consumes the prefetch pool (`trySwapIfCompleted`, `tryClaimScheduledForSwap`, `waitAndCopyIfReady`) and the L2 victim cache (`l2.contains` / `tryTakeAndCopy`) |
| Prefetch enqueue | `DistributedBackend.prefetchExpertKeys` (~L5529); decode spec path `launchAsyncLayerPrefetchStatic` (~L1869) |
| Prefetch staging pool | `Sources/Runtime/PredictivePrefetcher.swift` `PrefetchStagingPool` (24 zero-copy slots / 12 per class: too small for prefill) |
| L2 victim cache | `Sources/Runtime/GlobalExpertCache.swift` `POSIXExpertVictimCache` (`contains`, `insert(key:source:byteCount:)`, `tryTakeAndCopy`); 760 slots by default (`TTDD_L2_MMAP_SLOTS`) |
| Batch router GEMM | `DistributedBackend.hcWriteReadRouterBatch` (~L2673); `encodeDenseGEMM`; `ensureDecodeMLPHandles(layer:)` → `routerWeight`, `routerIsBF16` |
| Prefill scratch | `ensurePrefillBatchScratchBuffers()` → `pb.hcOut` (B×2560 FP32, layer-L MLP input) |
| ANE B=64 router exporter | `tools/export_ane_fused_b64.py --mode router` (input `hc_out` `[1,2560,1,B]`) |
| ANE async engine pattern | `Sources/Runtime/ANESpeculativeRouterEngine.swift` (own serial queue, busy flag, `MLPredictionOptions.outputBackings`) |
| Profiler | `Sources/Core/CausalProfiler.swift` (ops `nvme*`, `cpu*`); analyser `tools/analyze_causal_profile.py` |
| A/B runner | `tools/serve_ab.sh <label> [max-tokens] [ENV=VALUE ...]` |

---

## Phase 0 — Measure the ceiling (no ANE code)

Goal: decide **GO/NO-GO** with data. Expected effort is about 1–2 days.

### T0.1 Prefill per-layer timing split
- **Files:** `DistributedBatchExecutor.swift`, `DistributedBackend.swift`.
- Extend the existing `TTDD_PREFILL_MOE_PROFILE=1` print (`[PREFILL-HC-MOE ...]`)
  into `[PREFILL-LAYER layer=%d batch=%d attn=%.2f ar1=%.2f hcRouter=%.2f
  reserve=%.2f load=%.2f routed=%.2f shared=%.2f ar2=%.2f hcWrite=%.2f
  uniq=%d hits=%d l2hits=%d pfHits=%d misses=%d missBytes=%d]`.
  Timestamps use `DispatchTime.now().uptimeNanoseconds` around each step in
  `executeLayerBatchImpl` and `runMoEGroup`. Get `load` from inside
  `loadExpertSlices`: add an internal counter struct
  `PrefillLoadStats { l2Hits, poolHits, diskReads, diskBytes }` that the backend
  resets per call and the executor reads.
- Print only when the flag is set; zero overhead otherwise.
- **Test:** a unit test with the existing loopback/stub backend asserting that
  the stats fields are populated and that disk read counts equal the misses
  minus L2/pool hits for a scripted plan.
- **Run:** on the cluster, cold and warm canonical prompt
  (`tools/serve_ab.sh p0-split 16 TTDD_PREFILL_MOE_PROFILE=1 TTDD_PREWARM_EXPERTS=0`).
  Commit the logs under `benchmark/results/<date>/lookahead-p0/`.
- **Output:** a table of the per-layer means: `load` vs (`attn+hcRouter+routed+ar+hcWrite`).

### T0.2 Route recorder
- **Env:** `TTDD_PREFILL_ROUTE_RECORD=<path under ~/Downloads/TTDD>`.
- In `executeLayerBatchImpl`, after routes are computed (serial path), append
  a JSONL record `{request, batchIndex, layer, startPosition, tokens:[[expertIDs...]...]}`
  per layer per batch. Write it once at request end, not in the hot loop
  (buffer in memory). Path containment uses the existing
  `PathContainment`/ttdd-root helpers. Rank 0 only (routing is identical on all
  ranks; assert in a test that the recorder is rank-gated).
- **Test:** a recorder round-trip unit test (write, read, equal).

### T0.3 Oracle prefetch (upper bound)
- **Env:** `TTDD_PREFILL_ORACLE=<recorded jsonl>` (all ranks need the file:
  copy it to each node under `~/Downloads/TTDD/...`).
- At the start of layer L's MoE (right after `reserve`, before the synchronous
  load), enqueue the *recorded true union* of layer L+1 for the same batch index
  through the new **lookahead stager** (T1.1). T0.3 therefore depends on T1.1. Build
  T1.1 first if needed: it is shared by every predictor.
- **Measure:** cold paired A/B, control vs oracle, 3 pairs, canonical prompt,
  16 decode tokens (prefill focus), plus one long-prompt arm (the 6,571-token
  OpenCode prompt, or a synthetic ≥2K-token prompt of the same shape).
- **GO criterion for Phase 1 (prefill):** oracle paired mean ≥ **15% lower
  prefill** with identical output. Otherwise stop P1 and record the negative
  result.

### T0.4 Offline predictor recall
- **New tool:** `tools/analyze_lookahead_recall.py` (Ruff-clean, unit test in
  `tools/tests/test_analyze_lookahead_recall.py`).
- Inputs: T0.2 route records plus per-layer predictor logits dumped by
  `TTDD_PREFILL_PRED_DUMP=<path>` (T1.2 GPU predictor running in "dump only"
  mode, issuing no reads).
- Report per layer and overall, for predictor top-k ∈ {10, 12, 14, 16} per token:
  union recall, precision, predicted-but-unused bytes, and recall weighted
  by routing weight.
- **GO criterion for a predictor:** overall union recall ≥ **85%** at an
  extra-byte cost ≤ **30%** of the true miss bytes.

### T0.5 Decode oracle (P2 ceiling)
- **Env:** `TTDD_DECODE_ROUTE_RECORD` / `TTDD_DECODE_ORACLE_L2=<path>`.
- Record true per-layer routes for the 512-token canonical decode. In the
  oracle run, when layer L's MoE starts, push layer **L+2**'s true experts into the
  **low-priority** lane (T2.2 semantics: L2 staging first, bounded NVMe).
- **GO criterion for Phase 2:** paired decode improvement ≥ **3 ms/token**
  (about 3%) with identical output SHA.

**Phase 0 deliverable:** `docs/redesign/<date>-lookahead-prefetch-p0.md` with
the split table, oracle deltas, recall tables and the explicit GO/NO-GO per
phase. Commit it, then stop and report to the owner before Phase 1.

---

## Phase 1 — Prefill lookahead prefetch (P1)

### T1.1 Lookahead stager (shared infrastructure)
- **New file:** `Sources/Runtime/LookaheadStager.swift`.
- **Purpose:** read predicted expert slices from NVMe/LZMESH **directly into
  the L2 `mmap` victim cache**, so that `loadExpertSlices` finds them through the existing
  `l2.contains`/`tryTakeAndCopy` path (about 0.04 ms memcpy instead of a 0.6–1.2 ms
  pread). The 24-slot zero-copy pool is far too small for about 150 misses per layer and
  must not be used.
- **API (sketch):**
  ```swift
  public final class LookaheadStager: @unchecked Sendable  // justify in a comment; internal lock guards all state
  public struct LookaheadRequest: Sendable { let key: ExpertKey; let priority: UInt8 } // 0 = prefill L+1, 1 = L+2, 2 = decode L+2/L+3
  init(l2: POSIXExpertVictimCache, readerFor: @Sendable (ExpertKey) -> StagedReadPlan?, workers: Int = 2, maxQueued: Int = 512)
  func submit(_ requests: [LookaheadRequest], generation: UInt64)   // drops keys already in L1/L2/in-flight
  func cancel(generation: UInt64)                                     // request end / reset
  func cancelLayersBelow(_ layer: UInt8)                              // stale-layer pruning
  var stats: LookaheadStats { get }  // submitted, deduped, read, bytes, cancelled, consumed, evictedUnused
  ```
- **Mechanics:**
  - Add `POSIXExpertVictimCache.reserveForDirectWrite(key:byteCount:) -> UnsafeMutableRawPointer?`
    and `commitDirectWrite(key:)` / `abortDirectWrite(key:)` so workers read
    straight into the L2 slot. A reserved-but-uncommitted slot must be invisible
    to `contains`, and must not be evicted while being written (pinned flag).
  - Readers use `NVMeSliceReader.readBatch`, with LZMESH decode when the active
    store is LZMESH (reuse the request construction from `prefetchExpertKeys`).
  - **Priority and fairness:** demand reads from `loadExpertSlices` must
    not queue behind lookahead reads. Use a dedicated stager worker pool
    (`workers` = 2 by default, `TTDD_LOOKAHEAD_WORKERS`), and make workers check a
    shared `demandActive` atomic. While demand reads for the *current* layer are in
    flight, workers only start a new read if the request priority is 0 and
    `inFlight < TTDD_LOOKAHEAD_MAX_INFLIGHT` (default 4).
  - **L2 eviction safety:** lookahead inserts must not evict entries that
    the current layer's reservation is about to consume. Give L2 a "do not
    evict keys of layer ≥ currentLayer that were inserted by lookahead in the
    current generation" rule, or a separate L2 quota for lookahead
    (`TTDD_LOOKAHEAD_L2_SLOTS`, default 256 of the 760). Choose and document.
  - Consumption accounting: when `tryTakeAndCopy` succeeds for a key inserted
    by the stager, increment `consumed`. Count `evictedUnused` when it leaves
    L2 unconsumed.
- **Tests (`Tests/RuntimeTests/LookaheadStagerTests.swift`):**
  dedup against L1/L2/in-flight; a reserved slot is invisible until committed;
  abort on read error leaves L2 consistent; cancel by generation stops queued
  work; demand priority (scripted reader with delays: a demand request issued after 20
  lookahead submits completes before the queued lookahead tail); stats are exact.
  Run them under TSan on node1 (`swift test --sanitize=thread --filter LookaheadStager`).

### T1.2 GPU lookahead predictor (baseline predictor, "R0-GPU")
- **Env:** `TTDD_PREFILL_LOOKAHEAD=gpu` (default `off`),
  `TTDD_PREFILL_LOOKAHEAD_TOPK` (default 12), `TTDD_PREFILL_LOOKAHEAD_DEPTH`
  (1 or 2; default 1).
- **Where:** in `executeLayerBatchImpl` serial path, immediately after
  `hcWriteReadRouterBatch(layer: L)` returns (so `pb.hcOut` holds layer L's
  MLP input), and **before** `runMoEGroup` starts its synchronous load:
  1. Encode one CB: `encodeDenseGEMM(isBF16: h(L+1).routerIsBF16, weights:
     h(L+1).routerWeight, x: pb.hcOut, y: lookaheadLogitsBuf, rows: 512,
     cols: 2560, tokenCount: B)` into a new scratch buffer
     `lookaheadLogitsBuf` (B×512 FP32, ≤128 KiB). Commit it without waiting.
  2. Add a completion handler that runs on a utility queue: per token top-k
     (`UnshardedMath.topExpertIDsFromPointer`), union, subtract L1-resident
     and L2-resident keys, then `stager.submit(priority: 0)`.
  3. For depth 2, also run router(L+2) on the same `pb.hcOut` and submit with
     priority 1.
- `ensureDecodeMLPHandles(layer:)` already exposes the router weight. Prewarm
  it for L+1 (it is resident after `prewarmDenseWeightsForServing`).
- Skip the last layer. Skip when `batchSize == 1`, so decode never takes
  this path.
- The demand path is unchanged: `runMoEGroup` → `loadExpertSlices` already
  prefers L2 hits.
- **Tests:** (a) activation counter increments when the flag is on and stays
  zero when off; (b) predictor output equals the exact router logits when fed
  the true L+1 input (sanity of the weight/layout wiring); (c) the stager receives the
  expected union for a scripted logits buffer.
- **Gate T1.2:** paired cold+warm A/B vs control, identical outputs
  (frozen gates + 512-token SHA), zero new swap, peak ≤ cap. Compare against
  the T0.3 oracle: report "fraction of oracle gain captured".

### T1.3 ANE predictor (R0-ANE) — only if T1.2 shows GPU queue cost matters
- **Decision rule:** implement only if T0.1/T1.2 profiling shows that the GPU
  predictor CB delays the critical path by ≥0.5 ms/layer (GPU busy) **or** a richer
  predictor (R1, HC+router) is needed for recall and would cost ≥0.5 ms/layer on
  the GPU. Otherwise record "GPU predictor sufficient; ANE not needed" and
  skip to Phase 2.
- **Exporter:** extend `tools/export_ane_fused_b64.py --mode router`:
  - add `--weights int8` (coremltools linear per-channel quantization) and
    `--terms 1`, batch sizes {1, 8, 16, 32, 64};
  - stamp metadata `ttdd.role=lookahead-router`, layer, rank, package digest;
  - add a packaging script `tools/package_ane_lookahead.py` that writes
    `models/ane-lookahead-<digest>/rank<N>/layer_<L>.mlmodelc` plus
    `rank<N>.json` (sizes, hashes). Memory target ≤ 70 MiB/rank for 48 layers.
- **Runtime:** `Sources/Runtime/ANELookaheadRouterEngine.swift`:
  - load per-layer compiled models with `.cpuAndNeuralEngine`; verify every
    op via `MLComputePlan` (pattern from `ANEPrefillBatchRouterEngine`);
    preallocate `MLMultiArray` inputs and `outputBackings`;
  - `func predictAsync(layer: Int, hcOut: UnsafePointer<Float>, batch: Int,
    completion: @Sendable (UnsafePointer<Float>, Int) -> Void) -> Bool`
    (returns false if busy or unavailable, in which case the caller falls back to the
    GPU predictor or skips);
  - transpose/convert FP32 → FP16 with vImage (pattern in
    `ANESpeculativeRouterEngine`).
- **Env:** `TTDD_PREFILL_LOOKAHEAD=ane`, `TTDD_ANE_LOOKAHEAD_DIR=<path>`.
- **Tests:** MLComputePlan placement test (skips cleanly when artifacts are absent,
  and must not skip on nodes where they are installed); top-k agreement with
  the GPU predictor ≥ 98% of union members on recorded inputs; fail-closed
  test (missing layer model → counter `aneUnavailable` increments and
  prefill output is identical).
- **Gate T1.3:** paired A/B **GPU-predictor vs ANE-predictor** (not just vs control).
  Adopt ANE only if it wins in all pairs with identical outputs.

### T1.4 Qualification and default flip (prefill)
- Five interleaved pairs, cold and warm, canonical prompt, plus one long-prompt
  pair. Frozen gates exact on all four ranks. Zero new swap, peak ≤ cap.
- If the paired prefill improvement is ≥10% with no decode regression
  (decode tok/s within the control spread): flip the default for
  the winning predictor in `ttdd serve`, update `AGENTS.md`'s state paragraph
  only if the owner approves, and record the evidence.

---

## Phase 2 — Decode deeper lookahead (P2), only if T0.5 says GO

### T2.1 Decode L+2 predictor plumbing
- Keep the existing GPU L+1 spec router **unchanged**.
- New predictor input: the decode `state.wideResidual` after layer L's
  attention HC-write (the same input the GPU L+1 probe uses with alpha 0).
- **GPU variant first** (`TTDD_DECODE_LOOKAHEAD=gpu`): the existing opt-in
  `specRouterL2TopK` path (`encodeSpeculativeRouterProbe(targetLayer: L+2,
  routerOutOffset: 8*512*4)`) already computes L+2 logits. Route its harvest
  into the **stager with priority 2** (L2 staging) instead of the 24-slot pool,
  and measure. This isolates the scheduling gain from the engine question.
- **ANE variant** (`TTDD_DECODE_LOOKAHEAD=ane`): B=1 per-layer models
  (`--batch-size 1`, HC(L+2)+router(L+2) if recall requires it, router-only
  otherwise), run through `ANELookaheadRouterEngine.predictAsync` launched right
  after the layer-L router stage. The GPU queue is unchanged.
- Bounds: at most `TTDD_DECODE_LOOKAHEAD_MAX` (default 4) new NVMe reads per layer;
  L2-only staging for candidates ranked below the top-10.

### T2.2 Decode gates
- Same invariance and resource gates. Paired 512-token canonical runs,
  ≥3 pairs. Adopt only with ≥3 ms/token paired improvement in every pair. Report
  stager `consumed/read` efficiency and the change in unhidden miss time
  (fast-audit `moeMiss` and `cachePf` fields).

---

## Phase 3 — Documentation and closure

- `docs/redesign/<date>-lookahead-prefetch-results.md`: per-phase tables
  (control vs candidate, paired deltas, spread, SHA, swap, peak), stager
  statistics, recall, and a clear verdict for the ANE question: "ANE adopted",
  or "GPU predictor adopted; ANE not needed", or "no gain".
- Update `docs/redesign/README.md`, the wiki `Project-Tracker` (open-tasks rows
  1 and 3), and `News`.
- Release build on node1 via `tools/build_m2_release.py`, distribute with
  matching hashes, and verify `ttdd info` on all nodes. Do not start services
  unless asked.

---

## Stop conditions (record as negative results; do not iterate blindly)

- T0.3 oracle < 15% prefill gain → stop P1.
- T0.4 best predictor recall < 85% at ≤30% extra bytes → stop P1, or try R1
  once, then stop.
- T0.5 oracle < 3 ms/token → stop P2.
- Any output divergence → revert that candidate immediately and find the root cause
  before retrying (prediction must be output-invariant by construction; a
  divergence means a slab/slot lifetime bug, typically L2 eviction of a
  reserved key or a reused slot).
- Memory: any new swap or peak > 5,222.4 MiB → reduce `TTDD_LOOKAHEAD_L2_SLOTS`
  or the artifact size; do not raise the cap.

## Effort estimate

| Phase | Tasks | Estimate |
|---|---|---|
| 0 | T0.1–T0.5 (+T1.1 for the oracle) | 2–3 days incl. cluster runs |
| 1 | T1.2, T1.4 (+T1.3 conditional) | 2–4 days |
| 2 | T2.1–T2.2 (conditional) | 2–3 days |
| 3 | docs + release | 0.5 day |
