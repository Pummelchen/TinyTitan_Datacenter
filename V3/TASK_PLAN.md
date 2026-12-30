# TTDD V3 — Detailed Task Plan with Timing Targets

Status: planning document, 2026-12-30. Performance targets below are logged as open; feature-complete baseline coding is the active priority per user direction. Targets must be proven by the listed hardware gates before performance sign-off. See `DESIGN.md` and `MEASUREMENTS.md` for the measured basis, and `RESULTS.md` for implemented V3 gates/measurements (V3-T0.1 packer PASS on all four nodes; K0 performance targets remain open).


## Open performance targets — logged 2026-12-30 (baseline engine work paused on these)

These are the unmet timing gates tracked separately from feature completeness. The current priority is finishing all planned V3 features/caches; performance optimization resumes afterward. Current measured baseline: **S1 65.86 ms / 15.18 tok/s**, **S4 fork 88.57 ms / 45.16 tok/s**, **S4-distinct 176.69 ms / 22.64 tok/s**, **Tree-MTP single-session probe 5.84 tok/s**, with full 2,048-token quality gate PASS (`0% ppl`, `100% greedy`, `0 swap`).

| Gate / task | Target | Current measured | Status |
|---|---:|---:|---|
| V3-T1.3 single-session K0 mandatory | ≤45 ms / ≥22.0 tok/s | 65.86 ms / 15.18 tok/s (best 65.53 ms / 15.26) | **UNMET** |
| V3-T1.3 single-session K0 stretch | ≤40 ms / ≥25.0 tok/s | 65.86 ms / 15.18 tok/s | **UNMET** |
| V3-T3.1 S4 shared/fork mandatory | ≤67 ms / ≥60.0 tok/s | 88.57 ms / 45.16 tok/s | **UNMET** |
| V3-T3.1 S4 shared/fork stretch | ≤57 ms / ≥70.0 tok/s | 88.57 ms / 45.16 tok/s | **UNMET** |
| V3-T3.1 S4 divergent mandatory | ≤89 ms / ≥45.0 tok/s | 176.69 ms / 22.64 tok/s | **UNMET** |
| V3-T3.1 S4 divergent stretch | ≤73 ms / ≥55.0 tok/s | 176.69 ms / 22.64 tok/s | **UNMET** |
| V3-T3.2 S4 MTP/Tree mandatory/stretch | ≥80 / ≥90 tok/s | not achieved; single Tree probe 5.84 tok/s | **UNMET** |
| V3-T1.2 async miss/prefetch | exposed I/O ≤8 ms; warm bytes ≤15 MB/tok; precision ≥70% | S4-distinct ~54–71 ms DMA + ~3–6 ms lookup; S1 ~20–23 ms DMA, ~25 MB/tok; prefetch precision below target | **UNMET** |
| V3-T1.4 component budgets (S1) | GPU ≤28 ms; ring ≤10 ms; slot resolve ≤8 ms; overhead ≤4 ms | mock-static GPU/CPU floor ~34 ms; 100 ring barriers ~17–19 ms collective + GPU wait; slot resolve ~13–25 ms | **UNMET** |
| V3-T3.0/T1.4 component budgets (S4) | GPU ≤40 ms; ring ≤12 ms; exposed I/O ≤10–25 ms; overhead ≤4 ms | mock-static S4 floor ~58.5 ms; CPU ring/collective ~18–34 ms; cold DMA ~54–71 ms | **UNMET** |
| V3-T4.0 prefill/TTFT | cold canonical ≤1.93 s (stretch ≤1.5 s); warm prefix ≤280 ms (stretch ≤250 ms) | not yet freshly four-node qualified for V3 engine | **OPEN / NOT QUALIFIED** |
| V3-T1.1 cache hit/miss gates | hit ≥92%; misses ≤30 slices/token; slot resolve ≤8 ms | exact T1+T2 capacity 3,329/14,336 slices; S4-distinct ~110–150 misses/step | **UNMET** |
| V3-T4.2 soak | 1,800 s 16-session zero-swap soak, p99 poll jitter ≤35 µs | not executed | **OPEN / NOT QUALIFIED** |

## 0. Program-level targets

| Mode | Mandatory target | Stretch target | Baseline / condition |
|---|---:|---:|---|
| Single-session K0 decode (0% lossless, warm short context) | **≥ 22.0 tok/s** (`≤ 45.0 ms/token`) | **≥ 25.0 tok/s** (`≤ 40.0 ms/token`) | V1 measured 12.14 tok/s cold / ~14–17 warm; V2 currently 3–4 tok/s |
| Four-session K0 aggregate, shared-route/forked prompt | **≥ 60.0 tok/s** (`≤ 67.0 ms/step`, 4 tokens/step) | **≥ 70.0 tok/s** (`≤ 57.0 ms/step`) | Must be measured with true M=4 batched trunk/MoE kernels |
| Four-session K0 aggregate, four divergent prompts | **≥ 45.0 tok/s** (`≤ 89.0 ms/step`) | **≥ 55.0 tok/s** (`≤ 73.0 ms/step`) | Expert union exceeds single-prompt working set |
| Four-session MTP/Tree mode aggregate | **≥ 80.0 tok/s** | **≥ 90.0 tok/s** | Only after K0 ≥70 tok/s + quality pass; not promised for divergent prompts |
| Single-session quality (2,048-token holdout) | `ppl Δ ≤ 0.65%`, `greedy ≥ 98.0%` | V1/V2 parity baseline | Hard gate for format/cache policy |
| Exact frozen decode parity | 100% token-exact | — | `[3709, 5513, 4961, 328, 248044]` or equivalent V3 reference trace |
| Zero swap | `swapouts_delta == 0` on all nodes | — | V3 hardware gates |

### Component timing budgets (derived from fresh 4-node measurements)

Fresh measured references: Q8 trunk M=4 14.69–14.80 ms / M=6 16.15–16.19 ms / M=20 35.47–35.51 ms; MoE 28-layer M=6 19.72–21.70 ms / M=20 43.92–44.75 ms; integrated Macro-CB M=6 52.20–52.59 ms / M=20 106.27–106.51 ms; ring M=1 107.72–107.75 µs / M=6 142.96–142.97 µs / M=20 261.39–261.46 µs; NVMe 1.54–1.58 GiB/s isolated, 1.53–1.59 concurrent, p50 0.64 ms; GPU copy pressure 85.4–85.9 GiB/s.

| V3 single-session budget | Target |
|---|---:|
| GPU: trunk Q8 + 28-layer MoE + attention | ≤ 28 ms |
| Raw-L2 ring 72–74 barriers (M=1) | ≤ 10 ms (stretch ≤ 8 ms) |
| Wired/slot expert resolution (`slot_resolve`, all layers) | ≤ 8 ms |
| Exposed NVMe miss traffic at ≥92% hit | ≤ 8 ms (warm bytes ≤ 15 MB/token) |
| Encode/prep/readout/overhead | ≤ 4 ms |
| **Total step budget** | **≤ 45 ms (mandatory), ≤ 40 ms (stretch)** |

| V3 four-session budget (M=4) | Target |
|---|---:|
| GPU: M=4 trunk + MoE + attention | ≤ 40 ms |
| Raw-L2 ring 72–74 barriers (M=4) | ≤ 12 ms |
| Exposed expert I/O (shared-route / divergent) | ≤ 10 ms / ≤ 25 ms |
| Overhead | ≤ 4 ms |
| **Shared-route step** | **≤ 67 ms (mandatory), ≤ 57 ms (stretch)** |
| **Divergent-route step** | **≤ 89 ms (mandatory), ≤ 73 ms (stretch)** |

## 1. Task plan

Each task lists dependencies, reusable code, deliverable, and **hard timing/quality gate**. A failed gate stops the phase until root cause is fixed.

### Phase 0 — Hardware baseline, deduplicated packing, adaptive-cache proof

#### V3-T0.0 — Four-node hardware and artifact preflight
- **Depends:** none.
- **Reuse:** `V3/V2/Tests/TTDDv2Tests/V2TestSupport.swift`, `V3/tools/run_v2_4node_test.sh`, `V3/V2/Sources/TTDDv2/V2MemoryArena.swift`.
- **Work:** verify SSH aliases, IOGPU watermarks (`4480/4224`), 8/8 TB4 links, free RAM ≥4.3 GiB, protected `ttdd-test` SHA-256 `a1a0dc36…`, production paused/down, no competing tests.
- **Gate:** all four nodes preflight PASS; zero active workloads; `swapouts_delta == 0` baseline snapshot.

#### V3-T0.1 — V3 deduplicated slice packer
- **Depends:** T0.0.
- **Reuse:** `V3/V2/Sources/TTDDv2Packer/V2ArtifactWriter.swift`, `V3/V2/Sources/TTDDv2Packer/Hobbit2D32Codec.swift`, `V3/V1/Sources/Package/Ownership.swift`, `V3/V1/Sources/Mistral5Nano/Mistral5NanoMXFP4.swift`.
- **Work:** emit one canonical slice per `(layer,expert,rank)` into `experts_v3.bin` + compact directory; eliminate duplicated hot/tail HOBBIT records; support MXFP4-hot + HOBBIT-tail and all-HOBBIT modes; keep MTP 512 slices/node; retain exact rank-sliced TP4 layout.
- **Gate:** MXFP4-hot mode per-node bytes `== 8,395,948,032` (7.819 GiB); all-HOBBIT `== 7,985,954,816` (7.438 GiB); every slice byte-compare matches V1/V2 rank source; four-node slice hashes differ as expected; pack time ≤150 s/node.

#### V3-T0.2 — Adaptive cache replay and capacity model
- **Depends:** T0.1.
- **Reuse:** `V3/V1/Sources/Mistral5Nano/Mistral5NanoExpertCache.swift`, `V3/V1/Sources/Mistral5Nano/NanoExpertResidency.swift`, `V3/V2/Sources/TTDDv2/V2S3FIFOExpertCache.swift`, recorded `v1_router_trace.json`.
- **Work:** replay adaptive LRU/Clock-LFU + prompt shielding with V3 capacity (`~3,793` wired + `1,200` T2 HOBBIT slots; dual-pool option for MXFP4 hot) and no static top-96 pinning.
- **Gate:** S1 replay hit ≥92%, cold misses ≤30 slices/token over first 512 tokens; no static pin lock; V1 baseline ~23.5 misses/token reproduced or better.

#### V3-T0.3 — Fresh 4-node component baseline harness
- **Depends:** T0.0.
- **Reuse:** `V2-M0.3` NVMe test, `V2-M2.1` linear benchmark, `V2-M2.2` MoE timing, `V2-M2.4` Macro-CB timing, `V2-M3.1` ring gate.
- **Work:** record per-node baseline JSON; make repeatable V3 regression script.
- **Gate:** ring M=1 ≤110 µs, M=6 ≤150 µs, M=20 ≤270 µs, 0 protocol errors; NVMe isolated ≥1.48 GiB/s, concurrent ≥1.18 GiB/s, p50 ≤0.66 ms; trunk M=4 ≤15.5 ms, M=6 ≤17 ms; MoE M=6 ≤22 ms; Macro M=6 ≤55 ms; all nodes within ±5%.

### Phase 1 — V3 single-session adaptive engine

#### V3-T1.0 — V3 arena and format policy
- **Depends:** T0.1, T0.2.
- **Reuse:** `V3/V2/Sources/TTDDv2/V2MemoryArena.swift`, `V3/V2/Sources/TTDDv2/V2Formats.swift`, `V3/V1/Sources/Package/Ownership.swift`.
- **Work:** fixed V3 arena layout: trunk Q8 1,244 MiB, expert arena wired budget with dedup slice directory, MTP 272 MiB, state/KV 359 MiB, scratch 100 MiB, POSIX T2 637.5 MiB; optional `shifted4160` +128 MiB; select MXFP4-hot vs all-HOBBIT after quality gate.
- **Gate:** wired IOGPU ≤4,036 MiB (or ≤4,164 MiB shifted), physical footprint ≤5,040 MiB, zero swap, zero post-seal allocations.

#### V3-T1.1 — Adaptive expert cache integration
- **Depends:** T1.0.
- **Reuse:** V1 `Mistral5NanoExpertCache` / `NanoExpertResidency` policy adapted to V3 slice directory and V2 `V2NVMeReader`; V2 `V2S3FIFOExpertCache` only as reference.
- **Work:** full wired arena adaptive cache (no static trace pinning), POSIX T2 victim cache, prompt-expert shielding, dual-size slot supports MXFP4/HOBBIT, remove V2 epoch-pin stalls.
- **Gate:** live warm canonical-prompt hit rate ≥92%; slot misses ≤30 slices/token; `slot_resolve_us` total ≤8 ms/token; no `ioLock` stall >1 ms in trace; `swapouts_delta == 0`.

#### V3-T1.2 — Async miss/prefetch path (no synchronous per-layer stall)
- **Depends:** T1.1.
- **Reuse:** V1 `PredictivePrefetcher`/`NVMeSliceReader`/`LookaheadStager` patterns; V2 `V2LookaheadStreamer` as negative reference; V2 `V2PolledRingEngine` scheduling.
- **Work:** lookahead for next MoE layer on dedicated worker; batched LBA-sorted reads; no blocking current-layer DMA for cached hits; bound prefetch bytes to useful misses.
- **Gate:** warm NVMe bytes ≤15 MB/token; exposed I/O ≤8 ms/token; prefetch precision ≥70% (useful prefetched slices / prefetched slices); no ring stall >5 ms/step.

#### V3-T1.3 — V3 single-session K0 engine (V1 scheduler + V2 kernels/ring)
- **Depends:** T1.1, T1.2.
- **Reuse:** V1 `NanoDistributedBackend`/`Mistral5NanoBlockExecutor` scheduling and TP4 partial-latent path; V2 `Q8G32LinearShaders`, `BimodalLatentMoEShaders`, `TreeGDPAndSparseMQAShaders`, `TB4NetC`, NEON `TTDDCPUQ8.c`; V1 `Mistral5Nano` tokenizer/sampling.
- **Work:** M=1 block loop with 72–74 ring barriers, Q8 trunk, HOBBIT/MXFP4 rank-sliced experts, adaptive cache; remove V2 `pump_us` / per-layer lockstep stalls.
- **Gate:** warm single-session **≤45 ms/token (≥22.0 tok/s)**, stretch **≤40 ms/token (≥25.0 tok/s)**; cold post-prefill step ≤55 ms (≥18 tok/s); decode output token-exact vs reference after warmup; zero swap; step p99 ≤55 ms.

#### V3-T1.4 — Step timing instrumentation and root-cause gates
- **Depends:** T1.3.
- **Work:** emit per-step `gpu_us`, `ring_collective_us`, `ring_poll_wait_us`, `slot_resolve_us`, `slot_hit_rate`, `nvme_bytes`, `step_us`, `p99_step_us` on all 4 ranks.
- **Gate:** budget accounting closes: GPU ≤28 ms, ring collective ≤10 ms, slot resolve ≤8 ms, exposed I/O ≤8 ms, overhead ≤4 ms; no unexplained >5 ms component.

### Phase 2 — Exact parity and quality

#### V3-T2.0 — Frozen-token exact parity
- **Depends:** T1.3.
- **Reuse:** V1/V2 reference prompt/token harness (`Mistral5Nano`, `TTDDv2` test support).
- **Gate:** 100% exact greedy sequence match on all four ranks; no NVMe reads on warm hits; `ring_ops_per_hop`/barriers exact; zero protocol errors.

#### V3-T2.1 — 2,048-token holdout quality gate
- **Depends:** T2.0.
- **Reuse:** V2 `V2AdaptiveWaveK0Tests` quality harness, V1 `NanoQualityLossProfile`/holdout tokenizer.
- **Work:** compare V3 candidate against lossless reference on 2,048 holdout tokens; test MXFP4-hot/HOBBIT-tail and all-HOBBIT; if quality fails, switch format mix and recalc cache capacities/throughput targets before continuing.
- **Gate:** `perplexity_delta_percent ≤ 0.65%`, `greedy_agreement_percent ≥ 98.0%`, swap delta 0; otherwise STOP and adjust format policy.

#### V3-T2.2 — MTP draft integration (optional stretch path)
- **Depends:** T2.1.
- **Reuse:** V1 `NanoMTPDraftEngine`/`Mistral5NanoMTP`, V2 `V2TekkenDraftHead`/NEON top-8/lm_head assist.
- **Work:** integrate MTP draft hop with deterministic verification and rollback; target speedup without parity loss.
- **Gate:** draft hop `≤2.2 ms` p50 and `≤3.0 ms` p99 on four nodes, zero NVMe reads per hop, exact parity on 512-token greedy test; single-session MTP decode ≥25 tok/s stretch (mandatory only if K0 ≥22 and parity/quality pass).

### Phase 3 — True 4-session batching

#### V3-T3.0 — M=4 batched trunk/MoE kernels
- **Depends:** T1.3.
- **Reuse:** V2 M4 GEMV/MMA linear paths (fresh M4 trunk 14.69–14.80 ms), V2 Bimodal MoE kernels, V1 `Mistral5NanoBatch4*` executor patterns.
- **Gate:** M=4 trunk linear ≤15.5 ms; 28-layer MoE M=4 ≤20 ms; M=4 attention ≤4 ms; full M=4 GPU step ≤40 ms; bit-parity vs 4×M=1 batched reference where required.

#### V3-T3.1 — 4-session continuous batching scheduler
- **Depends:** T3.0, T2.0.
- **Reuse:** V1 `NanoMultiSessionEngine` / `NanoSessionSlot[0..3]`, V1 KV fork/nano-shared-KV state; V2 `V2MacroBlockExecutor` ring barrier patterns.
- **Work:** 4 active slots in one M=4 wave, KV fork/append, prompt-expert shielding, deterministic lockstep; no cross-session parity drift.
- **Gate:** shared/forked prompt 4-session aggregate **≥60.0 tok/s** (`≤67 ms/step`) mandatory, stretch **≥70.0 tok/s** (`≤57 ms/step`); divergent prompts ≥45.0 tok/s (`≤89 ms/step`); p99 step ≤120 ms; `swapouts_delta == 0`; exact parity for all 4 session outputs.

#### V3-T3.2 — MTP/Tree 4-session throughput (stretch)
- **Depends:** T3.1, T2.2.
- **Reuse:** V1 MTP v2 / Tree-MTP engine.
- **Gate:** 4-session MTP/Tree aggregate ≥80 tok/s mandatory only after K0≥70 and quality pass; stretch ≥90 tok/s with step ≤55 ms and accepted tokens/step measured; otherwise report K0 result only, no extrapolated claims.

### Phase 4 — Prefill, serving, API, and qualification

#### V3-T4.0 — Sequential/cached prefill
- **Depends:** T1.3.
- **Reuse:** V1 `Mistral5NanoBatch32/Batch64` prefill and prefix cache; V2 `V2SequentialPrefill` reference.
- **Gate:** cold canonical prompt TTFT ≤1.93 s (V1 baseline) target ≤1.5 s stretch; warm prefix TTFT ≤280 ms target ≤250 ms; zero swap; exact prefill token parity.

#### V3-T4.1 — OpenAI/Anthropic/Responses serving and continuous API
- **Depends:** T3.1, T4.0.
- **Reuse:** V1 `CLI`/`OpenAIURLService`/`ProtocolAdapters`, `Mistral5NanoServeControl`; V2 API tests as reference.
- **Gate:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages` parity; 16 concurrent streams complete with 0 timeouts and 0 ring desyncs; disconnect survivor parity; XGrammar/tool-call/vision smoke pass; monitor build/version advanced.

#### V3-T4.2 — 30-minute zero-swap soak and regression
- **Depends:** T4.1.
- **Reuse:** V2 `V2ZeroSwapTortureTests` plus V1 lockstep/soak scripts.
- **Gate:** 1,800 s soak, 16-session traffic, `swapouts_delta == 0`, physical footprint ≤5,040 MiB, p99 poll jitter ≤35 µs, 0 protocol errors, 100% frozen parity; all V3 timing gates re-run fresh on all 4 nodes.

## 2. Milestones and stop/go rules

| Milestone | Required evidence | Stop/go |
|---|---|---|
| M0 (end Phase 0) | Packer bytes/hash report, cache replay ≥92% hit, 4-node component baseline | **NO-GO** if hit <90% or dedup parity fails |
| M1 (end Phase 1) | Warm S1 ≥22 tok/s, step ≤45 ms, exact parity, zero swap | **NO-GO** if full-step GPU+ring >50 ms without identified fix |
| M2 (end Phase 2) | 2,048-token ppl ≤0.65%, greedy ≥98%, 512-token exact parity | **NO-GO** for format/HOBBIT policy if quality fails |
| M3 (end Phase 3) | S4 shared-route ≥60 tok/s, divergent ≥45 tok/s, zero swap, parity | Drop 90+ promise if M4 step >75 ms; report measured ceiling honestly |
| M4 (end Phase 4) | Prefill/API/16-stream gate + 30-min soak + all timing re-evidence | Only then mark V3 qualified and publish |

## 3. Reusable code map (starting points)

- V1 adaptive cache/residency/scheduling: `V3/V1/Sources/Mistral5Nano/Mistral5NanoExpertCache.swift`, `NanoExpertResidency.swift`, `NanoDistributedBackend.swift`, `Mistral5NanoBlockExecutor.swift`, `NanoMultiSessionEngine.swift`, `Mistral5NanoBatch4*`, `Mistral5NanoMTP.swift`.
- V1 TP4 slice geometry: `V3/V1/Sources/Package/Ownership.swift`, `Mistral5NanoGeometry.swift`, `Mistral5NanoPackage.swift`.
- V2 kernels: `V3/V2/Sources/MetalBackendV2/Q8G32LinearShaders.swift`, `BimodalLatentMoEShaders.swift`, `TreeGDPAndSparseMQAShaders.swift`.
- V2 ring/NEON: `V3/V2/Sources/TB4NetC/TB4NetMessageChannel.c`, `TTDDCPUQ8.c`, `V3/V2/Sources/TTDDv2/V2PolledRingEngine.swift`.
- V2 reference tests: `V3/V2/Tests/TTDDv2Tests/`; V1 tests: `V3/V1/Tests/Mistral5NanoTests/`.

## 4. Evidence and command conventions

- Run all builds on `node1`; never compile concurrently with four-node timing measurements.
- Build flags: Swift release `-O -enable-testing -target-cpu apple-m2`, C/C++ `-O2 -mcpu=apple-m2` (`TB4NetC` must stay `-O2`).
- Stage with `~/Downloads/TTDD/bin/ttdd-tb4-copy`, `codesign -f -s -` on peers.
- Save fresh logs under `~/Downloads/TTDD/logs/` on node1 with task IDs and timestamps.
- Never modify `README.md`, `Vendor/TB4Net/`, or `bin/ttdd-test` / `mistral-run/ttdd-test`.
- Every speed claim must cite: command, log path, per-rank `step_us`/`tok/s`, `swapouts_delta`, parity/quality trace, and any failed gate.
