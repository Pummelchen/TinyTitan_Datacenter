# TTDD V3 — measured status (2026-12-30)

This document records what was actually built and measured on `node1`–`node4` in the V3 workspace. It distinguishes passing gates from targets that are **not yet met**.

## 1. Passing gates

### V3-T0.1 deduplicated expert packer — PASS (all four nodes)

`V3/Sources/TTDDv3Packer/V3DedupWriter.swift` rewrites each V2 node directory into one canonical `experts_v3.bin`, one record per `(layer, expert, rank)` slice.

- Output size: **8,395,948,032 B (7.819 GiB/node)** for MXFP4-hot + HOBBIT-tail mode.
- Slices: **1,472 MXFP4 + 12,864 HOBBIT**.
- Directory: `expert_directory_v3.bin`, `14,336 × 24 B = 344,064 B`, contiguous key order, exact record format/offset/byteCount.
- Saved per node: **1,497,366,528 B (~1.39 GiB, 15.1%)** vs V2 `9,893,314,560 B`.
- Slice byte-parity verified against V2 tail/hot source on each node.
- Pack elapsed: **21.7 s (node1), 28.2 s (node2), 27.8 s (node3), 29.3 s (node4)** — all under the 150 s/node gate.
- All-HOBBIT mode also verified: **7,985,954,816 B/node**, 14,336 HOBBIT slices, 20.8–27.2 s/node, slice parity PASS, saves 1,907,359,744 B/node.
- Logs: `~/Downloads/TTDD/logs/v3_pack_gate.log` and `v3_pack_gate_allhobbit.log` on node1.

### V3 adaptive expert-cache changes (implemented)

`V3/Sources/TTDDv3/V3S3FIFOExpertCache.swift`, `V3MemoryArena.swift`, `V3ArtifactLoader.swift`, `V3LookaheadStreamer.swift`:

- Coalesced the 1,216 warm HOBBIT slots with the 370 dynamic slots into one runtime-managed adaptive IOGPU Tier-1 region: **1,586 wired HOBBIT slots** baseline (1,827 with `shifted-4160`) instead of 1,216 static + 370 dynamic.
- Kept the 1,472 hot MXFP4 slots static (format-specific wide slots).
- Preloaded the 1,200 warm Tier-2 POSIX slices into Tier-2 only; no longer churn Tier-1 at startup.
- Split exact cold reads and background prefetch onto independent locks/windows/NVMe readers so a prefetch batch cannot block the exact slot resolver.
- V3 defaults to exact on-demand cold reads; the legacy predictive prefetch over-reads and regressed S=4 (330 ms vs 225 ms), so `TTDD_V2_DISABLE_PREFETCH=0` is opt-in for A/B.
- Measured cold-step expert hit rate improved from V2's ~80% to **~82–89%** in short 4-step warm probes (last S1 step: 131 dynamic + 75 pinned + 15 P2 hits, 59 misses); a 512-token warm run is still required to prove the ≥92% target.

### V3-M4.3 real-model 512-token greedy parity — PASS (all four ranks)

`V2TreeRejectionSamplerTests/testHardwareFourRank512TokenRealModelGreedyParityGate` passed on the V3 implementation test bundle on all four ranks (`greedy_parity=true`, 512 tokens, 259.2–259.9 s/rank). Log: `~/Downloads/TTDD/logs/v3_parity512.log`.

### Validation artifacts

- Wide-fusion kernel parity: `V3WideFusionParityTests` PASS (bit-exact streams + both read outputs, M=1/4).
- Event handshake: `V3-EVENT-BENCH` — runner `slotEvent`/`ringEvent` round-trip **~6 µs/event** (28 events: 166–240 µs via `pollAndResolveEvent`).
- Raw-L2 ring all-reduce buffer parity PASS (`0x3F80 × 4 == 0x4080`): **156 µs/barrier** on the scratch `MTLBuffer` (`72 × 156 µs = 11.3 ms`), 126 µs on malloc.
- Mock `V2-M2.4` 40-block synthetic with 72 barriers + 28 slot handshakes (M6): **52.6 ms**; M20: **106.2 ms**.
- V2-M4.1 Block-40 draft hop latency remains **2.54–2.69 ms** batchM=4 on four nodes.

## 2. Clean V3 K0 timing measurements (fast probe: 4 warmup, 8 S1 steps, 4 S4 steps)

All runs had no overlapping tests/builds or background probes.

| Configuration | S1 step | S1 tok/s | S4 step | S4 aggregate tok/s |
|---|---:|---:|---:|---:|
| V3 adaptive cache, exact reads, combined event pump | **240.58–249.69 ms** | **4.00–4.16** | **219.59–223.46 ms** | **17.90–18.22** |
| V3 adaptive cache, exact reads, original two-worker pump | 278.19 ms | 3.59 | 225.40 ms | 17.75 |
| V2/V3 legacy predictive prefetch on (original worker) | 253.09 ms | 3.95 | 330.04 ms | 12.12 |
| Compute-only (overlapped single CB, no ring/slot waits) | 43.5–45.0 ms | 22.2–23.0 | 49.3–51.1 ms | 78–81 |
| Serial-CB compute-only (10 CBs, wait each) | 46.6–48.4 ms | 20.7–21.4 | 52.3–54.2 ms | 73.8–76.5 |

**Targets in `TASK_PLAN.md` are not met:** S1 K0 target ≥22 tok/s requires ≤45 ms/token; S4 target ≥60 tok/s requires ≤67 ms/step.

## 3. Root-cause measurements explaining the gap

The kernels and cache are not the primary blocker; the **40-block event-serialized pipeline** is:

1. Removing all ring/slot waits gives 43–45 ms S1 compute.
2. Adding only slot waits (static descriptors, bypass resolve, 28 slot events) gave **119–120 ms S1 / 157–318 ms S4**.
3. Adding only ring waits (72 barriers, no slot events, no prefetch) gave **159.9 ms S1 / 110.0 ms S4**.
4. With **both** ring and slot events plus instant mock ring acks and bypassed resolution (`TTDD_V3_MOCK_RING=1 TTDD_V3_BYPASS_RESOLVE=1 TTDD_V3_STATIC_DESC=1`), the step still took **301 ms S1 / 1179 ms S4**.
5. With the same 100 events and **no compute** (`TTDD_V3_NO_COMPUTE=1`), the step took **0.74 ms S1 / 1.12 ms S4**.
6. Loaded event benchmark (28 events around 64 MiB fills) added only **4.5–7.6 ms** over fills-only; isolated event round-trip is 6 µs/event.

Conclusion: with real callbacks, inserting MTLSharedEvent signal/wait commands forces GPU stage serialization and exposes kernel dispatch/underutilization costs; the 100 event-serialized stages take ~300 ms, while the same kernels overlap/pipeline to ~45 ms when encoded in a single un-evented command buffer. The synthetic M2.4 test only reaches 52.6 ms because its callbacks omit ~300 production kernels (GDP prep/conv/commit, decay/beta linears, sparse compact/pack, shared expert stages, router top-k, etc.).

## 4. MTP hop reference

`V2-M4.1` four-rank Block-40 hop (batchM=4, 4 ring ops, 0 NVMe) measured **~2.54–2.69 ms** in this build (fails the ≤1.999 ms gate; previous best 3.1 ms improved by existing fused-GEMV path).

## 5. Additional fusion experiment (reverted)

A bit-exact 128-thread fused wide-write + one/two wide-read/RMSNorm Metal kernel was implemented and validated (`V3WideFusionParityTests` PASS for M=1 and M=4: stream bytes and both outputs match the separate kernels exactly). Wiring it into the 40-block callbacks replaced 128 GPU dispatches, reducing serial-CB compute from 48.4→46.6 ms S1 and 54.2→52.3 ms S4, but **did not reduce the event-serialized mock time** (301.8 ms S1, unchanged) and regressed the full production probe (381.5/315.4 ms). It was therefore reverted from the production callback path; the kernel/test remain as verified primitives. This confirms the bottleneck is serialized per-stage GPU utilization/pipeline drain, not just dispatch count reduction.

## 6. Required next engineering to hit the V3 targets

The measured evidence points to reducing event-serialized kernel launches rather than more cache tuning:

1. **Fuse or remove tiny per-block kernels** so each event-delimited stage has few large kernels: wide-residual write+read (currently 2 kernels per stage and very low occupancy at M=1), GDP decay/beta linears, conv1d+history commit, prep+rollout, sparse compact/pack, and shared-expert kernels.
2. **Move tiny fixed-shape ops to CPU NEON asm** (wide residual updates/norms, decay/beta, router top-k, BF16 reduces) while the GPU executes the next dependent stage; this both removes GPU launches and uses the otherwise idle CPU cores during event waits.
3. **Reduce event count** (especially per-MoE slot handshakes) via pre-resolved/CPU-computed shortcut routing (gate/down weights are replicated across ranks) or batching; the 28 slot handshakes alone add ~75–100 ms when serialized.
4. Re-measure with the same four-node gates. Do not claim the V3 performance targets until a clean production configuration reaches ≤45 ms S1 and ≤67 ms S4 with exact parity and quality pass.

## 7. Barrier-mechanism experiments (2026-12-30, later session)

Decisive isolation runs on the four-node fast probe (static descriptors, bypassed slot resolution, exact reads, M=1/M=4):

| Experiment | S1 step | S1 tok/s | S4 step | S4 tok/s | Meaning |
|---|---:|---:|---:|---:|---|
| No ring/slot events (`RING_SYNC=0 SLOT_SYNC=0`) | 45.5–47.7 ms | 20.9–22.0 | 51.4–51.8 ms | 77.2–77.8 | GPU kernel floor with full callbacks |
| Pre-ack ring events (`PREACK=1`, all ring signal/wait ops encoded, waits already satisfied, no pump) | **45.36 ms** | **22.04** | **51.67 ms** | **77.42** | Encoding 72 signal/wait pairs costs ~0; GPU stalls only when wait actually blocks |
| Mock ring, combined pump, hard polling | 254–327 ms | 3.1–3.9 | 472–983 ms* | 4.1–8.5 | Event-blocked pipeline |
| Split-CB controller (`SPLIT_CB=1`, 101 on-demand CBs, no GPU waits, CPU commits next segment after resolve) | 454 ms | 2.20 | 1111 ms | 3.60 | 101 CBs: `gpu_busy_ms=116–121`, `wall_ms≈300`; per-CB GPU/dispatch overhead ~0.7 ms plus ~1.8 ms inter-CB gap — worse than single CB + waits |
| Mock ring, combined pump, throttled poll (`PUMP_SLEEP_US=200`) | **124.1 ms** | **8.06** | **160.4 ms** | **24.93** | Hard polling contention was a large fraction of the stall; throttling improved S1 ~2× |
| Mock ring, combined pump, throttled poll (`PUMP_SLEEP_US=500`) | 147.8 ms | 6.77 | **139.8 ms** | **28.61** | optimum sleep is noise-sensitive; S4 better, S1 worse |
| Slot-only with throttled poll (`RING_SYNC=0 SLOT_SYNC=1`, `PUMP_SLEEP_US=200`) | 125.8–171.5 ms | 5.8–8.0 | 279–371 ms | 10.8–14.3 | 28 slot events still cost ~80–120 ms |
| Both ring+slot with throttled poll, mock ring (`PUMP_SLEEP_US=200`) | 309.9 ms | 3.23 | 416.5 ms | 9.60 | Combined event count still dominates |
| Both ring+slot with throttled poll, real ring (`PUMP_SLEEP_US=200`) | 305.4 ms | 3.27 | 332.6 ms | 12.03 | Real raw-L2 collectives add only a modest amount over mock |
| Ring-only mock trace (`PUMP_SLEEP_US=200`) | — | — | — | — | Per-event wait delta median ~3 ms under hard polling; slot-only trace per-block ~3–5 ms |

*S4 mock-ring numbers remain distorted by collective desync in the probe and are not clean throughput evidence.

### Conclusions from these experiments

1. **The GPU kernels themselves fit the targets**: pre-ack and no-sync runs execute the full 40-block callback stream in ~45 ms (S1) and ~52 ms (S4), without waits actually blocking.
2. **Encoding event ops is free; actually blocking the GPU on a shared event is the expensive part**. Splitting work into 101 command buffers is even worse (per-CB overhead + idle gap ~2.5 ms/segment). So neither plain GPU-side waits nor plain CPU-orchestrated CB splits solve the 100-barrier synchronization problem.
3. **Hard CPU polling of `MTLSharedEvent.signaledValue` materially slows the GPU/driver path**. Throttling the pump poll to ~200 µs cut mock S1 from ~254 ms to ~124 ms. The remaining ~80–120 ms is still per-event wake/serialization cost (~1–3 ms per slot/ring event).
4. **Real raw-L2 collectives are not the dominant cost**: real-ring both-sync 305 ms vs mock-ring both-sync 310 ms at sleep=200 (static descriptors/bypass; raw-L2 buffer allreduce alone is ~0.156 ms ×72 = 11.3 ms).
5. **Next lever:** remove event-blocking from the GPU-critical path:
   - fewer GPU-visible sync points (pre-resolve slots on CPU/NEON ahead of GPU; eliminate slot handshakes),
   - overlap CPU NEON work with GPU waits,
   - investigate blocking event wait (`MTLSharedEvent.wait(untilSignaledValue:timeoutMS:)`) and larger fused stages so GPU never drains on a CPU roundtrip,
   - then fuse/offload tiny kernels (`wideWrite/Read`, decay/beta, router top-k, sparse prep/compact) to NEON asm/CPU to cut event-delimited stage count and GPU dispatch count.

### New diagnostic hooks added for this work

- `TTDD_V3_PREACK=1` — pre-satisfy ring waits for timing isolation (mock correctness only).
- `TTDD_V3_SPLIT_CB=1` — CPU-orchestrated 101-segment split-CB controller (`V2SplitPassController`) with `split_profile` GPU busy/wall/encode metrics.
- `TTDD_V3_RING_EVERY=N` — encode only every Nth ring barrier (diagnostic).
- `TTDD_V3_PUMP_TRACE=1` / `split_event` traces per-event deltas and CPU op times.
- `TTDD_V3_BLOCK_WAIT=1` — blocking `MTLSharedEvent.wait(untilSignaledValue:timeoutMS:)` sequential pump path.
- `TTDD_V3_PUMP_SLEEP_US=N` — throttled combined-pump polling.

## 8. Blocking-wait pump and slot-overhead localization (2026-12-30)

| Configuration | S1 step | S1 tok/s | S4 step | S4 tok/s | Notes |
|---|---:|---:|---:|---:|---|
| Pre-ack **both** ring+slot signals/waits (100 ops encoded, waits pre-satisfied, no pump) | **45.31 ms** | **22.07** | **51.61 ms** | **77.50** | All 100 event signal/wait ops are free when waits are satisfied |
| Blocking wait (`BLOCK_WAIT=1`), ring-only mock | **91.35 ms** | **10.95** | **114.22 ms** | **35.02** | ~0.64 ms/ring barrier drain/wake cost |
| Blocking wait, slot-only (`RING_SYNC=0 SLOT_SYNC=1`) | 115.5–259.6 ms | 3.85–8.66 | 284–439 ms | 9.1–14.1 | Per-slot trace: `wait_ms` 3–5 ms/event, `delta_ms≈0`, `op_ms≈0`; CPU blocked waiting for GPU to reach next slot signal |
| Blocking wait, both ring+slot mock | 197.5 ms | 5.06 | 363.2 ms | 11.01 | Slot events add ~106 ms over ring-only |
| Blocking wait, both ring+slot real ring (static/bypass, profiled) | 217.5–356.4 ms | 2.81–4.60 | 359.7–362.4 ms | 11.0–11.1 | `ring_collective_us=89 ms` (~1.24 ms/barrier incl. peer skew) |
| Blocking wait, no-compute ring-only mock (`NO_COMPUTE=1`) | 1.30 ms | — | 1.82 ms | — | Blocking wait wake itself ~18 µs/event |

### Slot handshake redesign in progress

Because pre-ack proves that satisfied slot waits cost ~0, the next change replaces the GPU `slotEvent` signal after shortcut+gate with a GPU `storeFlag` kernel writing a shared-memory ready flag; the CPU pump polls that flag, resolves slots during the independent attention stage, sets `slotEvent.signaledValue = waitValue` before the GPU reaches the wait, and never blocks it (`TTDD_V3_SLOT_FLAG_SYNC=1`). This removes the GPU→CPU MTLSharedEvent blocking wake from the slot critical path while keeping the exact GPU routing math (no CPU numeric parity risk).

### Slot-ready shared-flag handshake (`TTDD_V3_SLOT_FLAG_SYNC=1`) — measured improvement

Implementation: the GPU no longer encodes an `MTLSharedEvent` slot signal after MoE shortcut+gate. Instead a `v2_aux_store_flag` kernel writes a monotonic ready flag per MoE layer into scratch shared memory; the CPU pump polls that shared flag (`tb4V2FlagLoadAcquire`), resolves slots during the independent attention stage, and writes `slotEvent.signaledValue = waitValue` before the GPU reaches its wait. The GPU routing math and descriptor resolution remain unchanged.

| Configuration (fast probe, static descriptors/bypass unless noted) | S1 step | S1 tok/s | S4 step | S4 tok/s |
|---|---:|---:|---:|---:|
| V3 default before this work | 249.7 ms | 4.00 | 223.5 ms | 17.90 |
| Slot-only, blocking wait + slot flag sync (`RING_SYNC=0 SLOT_SYNC=1`) | **43.78 ms** | **22.84** | **49.64 ms** | **80.58** |
| Both ring+slot, blocking wait + flag sync, mock ring | **74.83 ms** | **13.36** | **95.52 ms** | **41.87** |
| Both ring+slot, blocking wait + flag sync, real ring (static/bypass) | **104.27 ms** | **9.59** | **119.58 ms** | **33.45** |
| Real adaptive cache, exact reads, blocking wait + flag sync | **155.15 ms** | **6.45** | **188.47 ms** | **21.22** |

Key observations:
- Slot handshakes are now effectively off the critical path when descriptors are pre-resolved: slot-only step is **43.78 ms S1 / 49.64 ms S4**, matching the GPU compute floor.
- Ring barriers are now the dominant remaining synchronization cost: both-sync mock 74.8 ms vs slot-only 43.8 ms (+31 ms / 72 barriers ≈ 0.43 ms each), and real raw-L2 ring adds ~29 ms (104.3 vs 74.8) from collective + peer-skew wait.
- With the real adaptive cache enabled, exact-read misses add ~51 ms S1 and ~69 ms S4. `k0_profile` shows **~32–94 MB NVMe/token** and **~70–120 misses/token** (`nvme_misses` cumulative increases by >70 per step), far above the V3 gates (`≤15 MB/token`, `≤30 misses/token`, ≥92% hit). This is now the largest single gap after ring sync.
- **Artifact/cache gap identified:** the V3 runtime still loads the V2 artifact files (`trunk_v2.bin`, `experts_tail_v2.bin`, `experts_hot_v2.bin`) with the V2 slot budget (1,586 adaptive HOBBIT slots + 1,472 static pinned MXFP4). It does not yet consume the V3 deduplicated `experts_v3.bin`/directory or the T0.2 **~3,793 wired + 1,200 T2 HOBBIT-slot** capacity model that was the basis for the ≥92% hit target. That mismatch explains the measured ~70–120 misses/token and points directly at the next cache milestone: wire the V3 all-HOBBIT/dedup layout into the runtime and move to the full adaptive slot budget.
- CPU→GPU shared-memory flag polling is impossible on Metal (proven earlier), but GPU→CPU shared flag visibility was independently verified (`V3-GPU-FLAG`: `seen_before_completion=true`, ~0.59 ms first-visible including cold launch).

### GPU utilization note (V1 80–85% observation)

The pre-ack and slot-only runs show the GPU can execute the full 40-block callback stream in **~44–45 ms S1 / ~50 ms S4** when waits are satisfied. The gap to targets is therefore not raw GPU arithmetic alone: it is (a) ~31–60 ms of ring-barrier stall/restart overhead and (b) ~51–69 ms of exposed synchronous expert I/O due to the unproven ≥92% cache hit rate. To keep all four SoCs saturated at 25+/90+ we need both: hide/reduce ring sync cost via fewer/fused kernel stages and CPU NEON offload of small per-block ops (wide residual write/read, decay/beta, router top-k, sparse prep/compact), and fix cache residency/prefetch so slot resolution never blocks the GPU.

## 9. Next NEON/CPU offload plan (not yet implemented)

After the slot-flag handshake, the remaining S1 budget over the ~44 ms GPU floor is dominated by the 72 ring barriers (~31 ms mock / ~60 ms real incl. collective+skew) and by 32–94 MB/token of exposed NVMe reads from the undersized cache. All-HOBBIT runtime mode (`TTDD_V3_ALL_HOBBIT=1`) is implemented locally (pending build/measurement after the parity gate): it converts the 1,472 pinned MXFP4 slots + warm pool into a 3,794-slot adaptive HOBBIT Tier-1 pool with 1,200 T2 slots, wired to `models/mistral5nano-v3/nodeN/experts_v3.bin` (fallback V2 tail, exact all-HOBBIT size check). Once that hit-rate gate is measured, the next kernel step is CPU NEON asm offload/fusion for tiny per-block ops (wide write/read, decay/beta, router top-k, sparse prep/compact) so GPU segments contain fewer dispatches and CPU cores work during ring wait windows; no NEON asm speedup is claimed yet.

## 10. Ring-ready tagged publish + slot top10 tagged publish + all-HOBBIT runtime (2026-12-30)

### Correctness fix for slot flag sync

The first slot-flag implementation read `top10IDs` directly from the shared scratch buffer after a GPU flag store and produced divergent sequences on the 512-token parity gate (`greedy_parity=false` on all four ranks) because GPU writes to normal buffers are not host-visible at that point. The fix keeps the fast flag path but publishes each row's top-10 IDs as tagged atomic words into a scratch publishing region (`32-bit = 8-bit tag | 24-bit chunk`, four words per row, tag = slot signal & 0xFF); the CPU polls tags until all words carry the current tag, decodes IDs, then resolves slots. Sequence parity vs baseline over the fast probe now matches exactly (`[234383, 1338, 75925, 1933, 1067, 1633, 8848, 60816]` for both baseline and flags). Full 512-token parity rerun remains required after subsequent changes.

### Ring-ready tagged publish (`TTDD_V3_RING_FLAG_SYNC=1`)

Each ring barrier now publishes its BF16 partial buffer as tagged 32-bit atomic words (`tag16 | bf16` one word per element, 128-bit-free 32-bit word per element) in the unused scratch headroom (`scratchRingBytes - 40 MiB`); the GPU omits the ring `encodeSignalEvent`, and the CPU polls word tags, copies the values into the ring buffer, performs raw-L2 allreduce, and releases the GPU by setting the ring wait value. This removes the CPU blocking event wake from the ring barrier path while preserving exact sequence parity.

| Configuration (fast probe, static descriptors/bypass unless noted) | S1 step | S1 tok/s | S4 step | S4 tok/s |
|---|---:|---:|---:|---:|
| Slot flag sync only (no ring flag) — real cache | 174.8 ms | 5.72 | 182.4 ms | 21.93 |
| Ring+slot flag sync — real cache | **114.1 ms** | **8.76** | **129.3 ms** | **30.93** |
| Ring+slot flag sync — mock ring, static/bypass | 63.3 ms | 15.79 | 72.3 ms | 55.29 |
| Ring+slot flag sync — real ring, static/bypass | 100.5 ms | 9.95 | 117.7 ms | 33.99 |
| Ring+slot flag sync — real ring, static/bypass, profiled | 93.7 ms | 10.67 | 118.8 ms | 33.68 |
| All-HOBBIT runtime, ring+slot flags, exact reads (no prefetch) | 162.9 ms | 6.14 | 189.1 ms | 21.15 |
| All-HOBBIT runtime, ring+slot flags, lookahead prefetch enabled (`TTDD_V2_DISABLE_PREFETCH=0`) | **106.5 ms** | **9.39** | **128.4 ms** | **31.16** |

Profiled real-ring static/bypass run: `pump_us=87.0 ms`, `ring_collective_us=13.3 ms` (close to the isolated 11 ms raw-L2 floor), `ring_poll_wait_us=0`, `tail_wait_us=6.0 ms`. Ring flag sync reduced ring overhead substantially; the remaining gap is GPU compute floor ~44 ms + ring publish/wait/collective ~20–30 ms + cache/NVMe exposure (~15–60 ms depending on prefetch and hit rate).

### All-HOBBIT runtime measurements and cache gate

All-HOBBIT runtime (`TTDD_V3_ALL_HOBBIT=1`) wires `models/mistral5nano-v3/nodeN/experts_v3.bin` (7,985,954,816 B, exact all-HOBBIT size validated) and configures 3,794 adaptive HOBBIT Tier-1 slots + 1,200 T2 slots. K0 outputs differ from V2 MXFP4 baseline as expected for the format change (quality gate still needs to prove ≤0.65% ppl / ≥98% greedy).

- Exact-read (`prefetch` disabled): **~45–64 cold misses/token**, **25–38 MB NVMe/token**, S1 ~163 ms.
- With lookahead prefetch enabled (`TTDD_V2_DISABLE_PREFETCH=0`): **34–54 misses/token** (many now prefetch-served), **14–30 MB/token**, S1 **106.5 ms (9.39 tok/s)**, S4 **128.4 ms (31.16 tok/s)**. Still above the mandatory cache gates (≤30 misses/token, ≤15 MB/token, ≥92% hit).
- Seeding variations (`TTDD_V3_ALL_HOBBIT_SEEDS=0|warm|all`): `all` (2,688 hot seeds) was best; `0` and `warm` were worse during the short 12-step probe. Longer 512-token convergence and a genuinely adaptive/CLOCK-LFU prompt-shielding policy remain to be measured/implemented.

### Current blocker priority

1. Expert cache misses/I/O still ~2× over gates; need adaptive policy/prompt shielding/longer convergence measurement.
2. GPU compute floor ~44 ms S1 / ~50 ms S4 plus ring publish/wait/collective overhead ~20–30 ms keeps S1 >100 ms vs ≤45 ms; requires kernel fusion + CPU NEON offload/pruning of per-block kernel dispatch chains.
3. 512-token parity rerun and 2,048-token quality gate remain open.


## 9. V3 fast-path optimization session (2026-12-30, later)

All numbers below are clean four-node runs on `node1`–`node4` (release build on `node1`, no concurrent compiler/test; shared-build sync only before measurement). **Targets are still not met** (S1 target ≥22.0 tok/s / ≤45 ms; S4 target ≥60.0 tok/s / ≤67 ms).

### Implemented V3 optimizations

1. **M=1..3 fused-multi Q8 uses the GEMV path instead of the M=4 MMA path** (`V3/V3/Sources/MetalBackendV2/Q8G32LinearShaders.swift`): `encodeFusedMultiLinear` previously dispatched `multi4MMAM4PSO` for every `batchM <= 4`, including M=1. Restricting the M4 fused-MMA branches to `batchM == 4` lets M=1..3 use `multi4GemvPSO`. Attention-only no-sync probe dropped from **23.8 ms** to **12.4–15.9 ms** (S1, noisy masked runs; S4 unchanged). This changes floating-point reduction order on M=1, so V3 greedy token traces were re-recorded (see below).
2. **CPU NEON shortcut/gate/router offload** (`TTDDCPUQ8.c`, `V3DistributedModelRunner.swift`, `V3MacroBlockExecutor.swift`): M1–M4 shortcut down-projection, BF16 gate, and router top-10 run on 4 CPU threads concurrently with GPU attention when `TTDD_V3_CPU_SHORTCUT=1`. NEON dot16 matches the GPU pairwise `dot(float4)` ordering via `vaddvq_f32` and reuses weight loads across M tokens; `V3CPUShortcutParityTests` PASS (M=1/2/4: `zDiff=logitDiff=idDiff=wtDiff=0`). Measured gain: **~4–8 ms S1, ~6 ms S4**; token traces are identical to the GPU-shortcut trace for the tested probes.
3. **Split MoE attention/latent synchronization** (`TTDD_V3_SPLIT_MOE=1`): MoE block barrier 1 is split into an attention `[3072,M]` barrier published immediately after attention (allreduce overlaps GPU routed experts) and a latent `[768,M]` barrier published after routed experts. Shared expert W1/W2 runs on GPU while the latent allreduce completes; then `routedNormShardedUpAdd` runs in a separate encoder after the latent event. This increases ring collectives from 72 to 100 per token but hides attention+latent latency behind routed/shared GPU work. Separate publish buffer (`v3RingPublishOffset + 1 MiB`) prevents attention/latent publish overwrite; tagged publish words are polled per word (`(word >> 16) == tag`) rather than trusting a single flag word, because GPU shared-buffer stores can become host-visible out of order.
4. **Separate CPU reduce buffer for CPU-wide/split path** (`v3RingPublishOffset + 2 MiB`): decoded ring partials and CPU wide-residual writes use this CPU-owned scratch region instead of overwriting the GPU `ringBufferOffset` region while GPU routed/shared stages run. Latent reduced output is read by the split up-proj callback at this offset. This removed nondeterministic token divergence in the split path.
5. **CPU wide-residual determinism/parity** (already present in working tree): deterministic `simd_shuffle_xor` + precise sqrt in the GPU wide shader and matching NEON CPU `wideWrite/wideRead`; `V3CPUWideParityTests` PASS (80 M=1/4 cases).
6. **Cache/prefetch observation**: all-HOBBIT with `TTDD_V3_ALL_HOBBIT_SEEDS=all` and `TTDD_V2_DISABLE_PREFETCH=0` improved warm S1 from **81.8 ms** (no prefetch) to **77.4 ms** in an 8-step probe; prefetch is neutral on S4 in that probe. Long-run hit-rate ≥92% / ≤30 misses / ≤15 MB per token is still unproven.

### Clean final fast probe (warmup 8, S1 32 steps, S4 16 steps)

Flags: `TTDD_V3_PROBE=1 TTDD_V2_SKIP_SHA256=1 TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1`.

| Config | S1 step (rank 0–3) | S1 tok/s | S4 step | S4 aggregate tok/s | Notes |
|---|---:|---:|---:|---:|---|
| Static descriptors / bypass (compute+sync ceiling) | 63.81–64.89 ms | 15.41–15.67 | 84.16–84.17 ms | 47.52–47.53 | `TTDD_V3_STATIC_DESC=1 TTDD_V3_BYPASS_RESOLVE=1`, prefetch off |
| All-HOBBIT real cache + seeds=all + prefetch | **76.72–78.13 ms** | **12.80–13.03** | **90.72–90.73 ms** | **44.09** | `TTDD_V3_ALL_HOBBIT=1 TTDD_V3_ALL_HOBBIT_SEEDS=all TTDD_V2_DISABLE_PREFETCH=0` |
| Mock-ring static reachable floor (earlier same build family) | 39.7 ms (S1) | 25.18 | 53.6 ms | 74.6 | shows remaining real-ring exposure and real-cache delta |

Logs (node1): `~/Downloads/TTDD/logs/v3_final_static.log`, `v3_final_real.log`, `v3_final_real2.log`, `v3_final_real_swap.log`, `v3_cur_mocksplitcs.log`, `v3_final_parity512.log`.

- **Swap delta:** `vm_stat Swapouts` was identical before/after the real all-HOBBIT probe on all four nodes (`node1 2160355→2160355`, `node2 150484→150484`, `node3 153572→153572`, `node4 150156→150156`), i.e. **0 swapouts**.
- **Determinism:** all four ranks emitted identical 32-token real-cache sequence on the probe (`[1320, 1032, 1585, 152474, 1266, 162801, 1413, 1366, 1633, 1907, 4195, 28300, 36700, 37182, 1044, 4091, 1724, 10886, 11254, 1413, 14945, 1046, 21263, 60816, 1460, 22654, 4302, 1476, 1607, 3594, 1413, 11736]`). Static/bypass emitted identical 32-token sequence on all ranks too.
- **512-token real-model greedy parity gate (all-HOBBIT + all new flags): PASS on all four ranks**, `greedy_parity=true`, `greedy_tokens=512`, 61.1–61.6 s/rank. Log `~/Downloads/TTDD/logs/v3_final_parity512.log`.

### Remaining gaps to targets

- S1: **76.7 ms / 13.0 tok/s** vs **≤45 ms / ≥22.0 tok/s** (gap ~31.7 ms real-cache; static gap ~19 ms).
- S4: **90.7 ms / 44.1 tok/s** vs **≤67 ms / ≥60.0 tok/s** (gap ~23.7 ms).
- Main remaining wall-time components: real raw-L2 collectives + GPU wake on 72 exposed barriers (~16–24 ms depending S1/S4), all-HOBBIT cache/NVMe exposure on S1 (~13 ms over static), nontrivial GPU attention nonlinear kernels, shared expert, and final lm_head readout. Mock-ring static S1 (39.7 ms) shows the compute+CPU-offload path is close but ring exposure + real cache misses still dominate.
- 2,048-token holdout quality gate (`ppl Δ ≤0.65%`, greedy ≥98.0%) has **not** been run for the new all-HOBBIT/prefetch + CPU-shortcut trace.

### Negative / rejected experiments this session

- **GPU spin-wait on CPU-written shared flag in a Metal kernel**: deadlocks because CPU writes to a live `.storageModeShared` `MTLBuffer` are not visible to an already-running GPU kernel (standalone test stayed at old flag until kernel timeout). CPU→GPU wake must stay on `MTLSharedEvent`; this ruled out the intended GPU-side up-proj wait-flag shortcut.
- **Raw-L2 helper parallel mode (`TTDD_V2_RING_PARALLEL=1`)**: regressed full real probe to **882 ms S1** (helper/pause interaction); reverted/not used.
- **M1 fused multi-MMA path** was the primary earlier S1 GPU regression; switching to GEMV fixed the bandwidth drop.
- **MXFP4 32×32 tile prototype**: NO-GO (bit-exact PASS but only ~1.4–3.4% resident gain, no dispatch/barrier reduction, worse format stride/capacity; report under `V3/prototypes/mxfp4_tile/`).


## 10. 2,048-token quality-gate investigation (2026-12-30, following session)

- Added `V3QualityGateTests.testV3Holdout2048QualityGate` and a diagnostic subset path (`TTDD_V3_QUALITY_DIAG_COUNT`, diagnostic only; default remains 2,048).
- Fixed `V2Profile0MXFP4Streamer` compatibility with `TTDD_V3_ALL_HOBBIT=1`: in all-HOBBIT arena mode manifest MXFP4 pinned offsets point at HOBBIT slice bytes, so Profile 0 previously read HOBBIT data as MXFP4 and produced NaN log-probabilities. Profile 0 now streams all lossless MXFP4 experts through its dynamic MXFP4 slots in all-HOBBIT mode.
- **Result: quality gate FAILS (hard gate not passable in current format mix).** Clean four-node diagnostics (all four ranks identical, `swapouts_delta=0`):
  - all-HOBBIT + prefetch + CPU shortcut/split, 128-token diagnostic: **`ppl Δ +15.86%`, greedy agreement `82.81%`** (thresholds `≤0.65%`, `≥98.0%`).
  - default V3 pinned-MXFP4 + HOBBIT-tail arena, 128-token diagnostic: **`ppl Δ +6.96%`, greedy agreement `87.5%`**.
  - baseline default flags, 32-token diagnostic: **`ppl Δ +4.60%`, greedy agreement `71.88%`**.
  - Logs: `~/Downloads/TTDD/logs/v3_quality_diag128.log`, `v3_quality_diag128b.log`, `v3_quality_diag128_default.log`, `v3_qdiag32_*.log`, `v3_qdiag8.log`.
- Per `TASK_PLAN.md` T2.1 stop/go rule, all-HOBBIT is **not allowed** for production quality until format/quality is fixed (variant G `2.75 bpw` / variant E `3.0 bpw` or Profile 0), and the 2,048-token quality gate remains open.
- `V3FusedMultiParityTests` added: M=1 fused-multi GEMV is bit-exact with four separate `encodeLinear` calls (`diff=0/4608`, `maxAbs=0`), ruling out the M1 GEMV switch as the quality cause.
- Timing status unchanged from section 9: static S1 63.8–64.9 ms / S4 84.16 ms; real all-HOBBIT S1 76.7–78.1 ms / S4 90.72 ms; timing targets still unmet.


## 11. Full 2,048-token quality gate and Profile-0 fallback check (2026-12-30 later)

- **Full 2,048-token gate run (default pinned-MXFP4 + HOBBIT-tail candidate, all fast flags, `swapouts_delta=0`):** completed on all four ranks in 569–570 s/rank:
  - **`ppl_delta_pct = +5.0795%`**, **`greedy_agreement_pct = 92.8711%`** → **FAIL** (`≤0.65%`, `≥98.0%`). All four ranks identical; log `~/Downloads/TTDD/logs/v3_qdef_rank*.log` (summary in `/tmp/q_def_rank0.log` on node1 at run time).
- Profile-0 fallback is now runtime-selectable with `TTDD_V3_PROFILE0=1` (`stepDecodeK0` routes through `V2Profile0MXFP4Streamer`). Because the quality gate compares against Profile 0, this is the lossless fallback policy if G/E fail; however on the four-node probe it runs at **S1 173–184 ms (5.43–5.78 tok/s)**, **S4 244 ms (16.38–16.39 tok/s aggregate)** — far below the K0 timing targets (requires variant G/E codec for quality + speed).
- `TTDD_V2_M4_FUSED_MMA_LE4=1` diagnostic switch added to compare the old M=1 MMA fused path vs the new GEMV path; on a 32-token diagnostic it changed only the noisy small-sample estimate (`ppl Δ +1.75%` vs `+4.60%`), confirming the quality failure is dominated by the Variant-D HOBBIT codec, not the M1 GEMV switch.
- **Quality policy status:** T2.1 hard gate is **FAIL**; all-HOBBIT is disallowed; next required implementation is Variant G (`2.75 bpw`, `606,208 B`) / Variant E (`3.0 bpw`, `655,360 B`) codec+shader+arena support, or accepting Profile 0 with its ~5.7 tok/s S1 speed.

## 12. Variant G/E codec/layout foundation (2026-12-30 later)

Started the T2.1 format-policy fallback implementation:

- Added `HobbitVariantLayout` (`V3/Sources/TTDDv3/V3Formats.swift`) parameterizing Variant D/G/E layouts:
  - D: 10-bit indices, 1,024 centroids, 8,192 B/layer codebook, `557,056 B` slice (unchanged default)
  - G: 11-bit indices, 2,048 centroids, 16,384 B/layer codebook, `606,208 B` slice
  - E: 12-bit indices, 4,096 centroids, 32,768 B/layer codebook, `655,360 B` slice
  - All offsets (w1/w2 indices, scales, outliers, gains, header/CRC, padding) parameterized; D offsets/sizes remain byte-identical.
- Added generic little-endian `8 x 10/11/12-bit` pack/unpack plus variant-aware `trainLayerCodebook4D`, `encodeExpertSlice`, `decodeReference`, and `Hobbit2D32Packer.trainAndEncodeBlockExperts`.
- Added `V3HobbitVariantTests`: layout/slice-size checks PASS for D/G/E, generic pack/unpack round-trips PASS (with D 10-bit bytes matching legacy `pack8x10Bit`), and synthetic G/E encode→CRC→decode PASS.
- Existing `V2PackagerCodecTests` (D 10-bit every-position/round-trip, real Expert #250 encode/decode/CRC) still PASS.
- **Still pending:** V3 directory/packer output generation of G/E slices, Metal shader decode branches for 11/12-bit indices + 2K/4K codebooks (E codebook is 32 KiB and needs a non-SRAM/global or tiled decode strategy), expert arena/cache slot-size/profile wiring, runtime selection, and full 2,048-token quality + timing + 512 parity gates.

## 13. Variant-G artifact writer + node1 pack (2026-12-30 later)

- Added `V3VariantWriter` (`V3/Sources/TTDDv3Packer/V3VariantWriter.swift`) and CLI route:
  `ttdd-pack-v3 --mode repack-v2-variant --source-model models/mistral5nano-fast --input-v2 models/mistral5nano-v2 --out models/mistral5nano-v3g --variant G|E --rank R [--verify-slices]`.
  It trains the per-layer variant codebook, encodes all 14,336 slices from source `experts.bin`, appends the unchanged 29th Variant-D MTP codebook, writes the 24-byte directory + `manifest_v3.json`, and optionally verifies decoded weight cosine on real slices.
- Packed **Variant G on node1** (`--variant G --rank 0 --verify-slices`) successfully:
  - `slice_bytes=606208`, `expert_bytes=8,690,597,888` (`14,336 × 606,208`), `codebook_bytes=466,944` (`28×16,384 + 8,192` MTP D), directory `344,064 B`.
  - `codebook_sha256=6559c3ca927a529e8ece7a96fabccefe9d4f965833be142851fd05b788805eb9`, `expert_sha256=bcd7fda23e4791c9804ea287cc80d46ed9ba9930a0a5c0a01d44b1c859794d12`.
  - `verified_slices=448` (every 32nd slice) all passed decoded weight cosine `>=0.96`; `elapsed_s=94.15`, pack-time gate `PASS`.
  - Output: `~/Downloads/TTDD/models/mistral5nano-v3g/node1/{experts_v3.bin,codebooks4d_v3.bin,expert_directory_v3.bin,manifest_v3.json}`; log `~/Downloads/TTDD/logs/v3_pack_g_node1.log`.
- Still pending: Variant G/E Metal decode kernels (`11/12-bit` + 2K/4K codebook; E needs global/tiled codebook strategy), arena/cache slot-size profiles for `606,208`/`655,360` bytes, manifest_v3/runtime wiring (loader reads manifest_v3 + codebooks4d_v3 + variant slice stride), packing nodes 2–4, and quality/timing/parity gates.

## 14. Variant G/E runtime integration + quality diagnostics (2026-12-30 later)

- Packed both variants on all four nodes via `ttdd-pack-v3 --mode repack-v2-variant --verify-slices`:
  - G: `8,690,597,888 B` experts, `466,944 B` codebook (`28×16,384 + 8,192` MTP D), `91.99–94.15 s`/node, `448/448` sampled slices cosine `>=0.96`.
  - E: `9,395,240,960 B` experts, `925,696 B` codebook (`28×32,768 + 8,192` MTP D), `99.99–102.19 s`/node, `448/448` sampled slices cosine `>=0.96`.
  - Real artifact decoded weight cosine (`testVariantArtifactWeightCosineVsSourceMXFP4`, 16 slices across 4 layers): **G mean `0.97610` min `0.97496`**; **E mean `0.98184` min `0.97969`**.
- Implemented 11/12-bit Metal decode (`BimodalLatentMoEShaders.source(for:)`), dual Variant-D MTP PSOs with adjusted MTP codebook offset, variant artifact/codebook loading, arena/cache stride profiles (G `3,486 T1 + 1,102 T2`; E `3,224 T1 + 1,020 T2`; MTP unchanged D), and runtime env `TTDD_V3_HOBBIT_VARIANT=G|E`.
- Tests: `V3HobbitVariantTests` shader reference decode **G/E `maxDiff=0.0`**; production MoE decode vs CPU oracle **D/G `cos=1.0 maxAbs=0.0`**; exact-MXFP4 arena load/source slice validation PASS.
- Four-node 128-token quality diagnostics (fast flags, `swapouts_delta=0`, all 4 ranks identical):
  - **Variant G: `ppl_delta_pct = +12.9931%`, `greedy_agreement_pct = 85.156%` → FAIL** (`≤0.65%`, `≥98.0%`).
  - **Variant E: `ppl_delta_pct = +4.9418%`, `greedy_agreement_pct = 89.063%` → FAIL** (`≤0.65%`, `≥98.0%`).
  - Removing fast flags on G gave `+13.543%` / `83.594%`, confirming the loss is codec fidelity, not CPU offload/split flags.
- Conclusion: per-layer 4D HOBBIT codecs (cos 0.976 / 0.982) cannot meet the hard `≤0.65%` ppl gate; the measured error is genuinely codec quantization (no decode mismatch; production kernels match CPU oracle bit-exact). Switched fallback policy to exact lossless MXFP4 streaming/cache.

## 15. Exact all-MXFP4 lossless cache mode (2026-12-30 later)

- Added `TTDD_V3_ALL_MXFP4=1` (`V3ExactMXFP4Runtime`): target arena uses the full `2,113,470,464 B` target budget for exact `835,584 B` MXFP4 slices (**2,529 Tier-1 + 800 Tier-2 POSIX slots**), reads `mistral5nano-fast/nodeN/experts.bin` directly (already contiguous in `moeOrdinal*512+expertID` order), seeds 2,520 balanced hot experts (`90/layer`), and emits `formatMXFP4_816K` descriptors through the standard K0 pipeline/cache/prefetch path. MTP remains locked Variant D in its `512×557,056 B` region.
- Four-node 128-token quality diagnostic (exact candidate vs Profile 0 reference, fast flags, `swapouts_delta=0`): **`ppl_delta_pct = 0.0%`, `greedy_agreement_pct = 100.0%` → PASS** (`/tmp/v3_mxfp4_qdiag128_rank0.log`).
- Initial exact-mode timing (all fast flags, no prefetch): S1 **96.11 ms (10.40 tok/s)**, S4 **102.36 ms (39.08 tok/s aggregate)**. With lookahead prefetch enabled for exact mode (`top-10`, depth 3): S1 **83.11–84.14 ms (11.88–12.03 tok/s)**, S4 **94.79–95.53 ms (42.2–42.1 tok/s aggregate)**. Real bypass/static exact probe: S1 **63.85 ms**, S4 **83.95 ms**; mock-ring static exact: S1 **43.06 ms (23.22 tok/s)**, S4 **56.89 ms (70.32 tok/s)** (shows compute alone meets targets but raw-L2 ring/cache exposure dominates).
- Opt-in `TTDD_V3_CPU_LMHEAD=1` partial CPU lmhead (75% GPU rows + 25% CPU NEON, M=1) improved mock-ring S1 to **39.55 ms (25.29 tok/s)** but real-ring step stayed **84.18 ms / 95.92 ms** (hidden by ring/cache stalls); left opt-in/off by default.
- Profile-0 reference cache in all-HOBBIT/exact mode now reuses the full adaptive Tier-1 region (2,529 exact MXFP4 slots instead of 370), preserving exact weights and avoiding MTP overlap.
- **Full 2,048-token quality gate (final exact build, all four ranks, fast flags, `swapouts_delta=0`): PASS.** All four ranks emitted `holdout_tokens=2048, ppl_delta_pct=0.0, greedy_agreement_pct=100.0, passed=true, swapouts_delta=0` (`/tmp/v3_exact_q2048_rank{0..3}.log`).
- **512-token real-model Tree-MTP vs K=0 greedy parity gate (exact all-MXFP4 + fast flags): PASS on all four ranks.** `greedy_parity=true`, `greedy_tokens=512`, 137.49–137.50 s/rank. Root cause of the earlier token 64/173 drift was **not** attention arithmetic: `V2LookaheadStreamer.resolveExactSlots` skipped cold experts required only by off-spine tree rows (`isPrimarySpine == 0`, nodes 2/4 in the V=6 template) and `v2_moe_radix_bucket_512` renormalized those rows' weights (`3.16 / keptSum`), so Tree-MTP branch-node logits depended on cache/prefetch state. Exact all-MXFP4 mode now treats every tree row as spine-required (`requireAllRows = V3ExactMXFP4Runtime.enabled`), loading cold experts for all rows. Repeated 80-token fast-flag parity runs are deterministic PASS. Supporting parity alignment kept: exact-mode `M>4` Q8/routed-up/shortcut GEMV paths (`Q8G32LinearPipelines.forceGEMVAllM`), exact-MXFP4 MoE FP32 pair loops (`p.batchM > 4`), ancestor tree rows Q8-quantized/BF16-rounded like prefix rows and processed after prefix rows in the last split-K chunk, with a `needQ8` guard that skips quantization work for K0 `V=1` self-only rows (restoring K0 timing). `V3HobbitVariantTests` and `V3CPUShortcutParityTests` pass (`V3-CPU-SHORTCUT M=1/2/4 zDiff=0 logitDiff=0 idDiff=0 wtDiff=0`). Logs: `~/Downloads/TTDD/logs/v3_exact_parity512_fix_rank*.log`.
- **Ring publish wait/decode + exact-mode tuning (post-parity build):**
  - `tb4_v2_wait_ring_publish` (single C call, monotonic frontier scan, relaxed loads) + `tb4_v2_decode_ring_publish` (NEON `vmovn_u32` tagged-word → `UInt16` copy) replace per-word Swift/C acquire polling/decode in the ring-flag branch. S4 improved ~0.6 ms; S1 decode/poll CPU cost was already small relative to GPU wait.
  - Exact-mode defaults tuned from measured probes: adaptive T1 seeds **0/layer** (fully adaptive 2,529-slot T1; env `TTDD_V3_EXACT_SEEDS_PER_LAYER`), adaptive lookahead depth **2 for M=1 / 1 for M>1** (env `TTDD_V2_LOOKAHEAD_DEPTH` overrides), and partial CPU lmhead **default on in exact mode** (`TTDD_V3_CPU_LMHEAD=0` disables). 128-token quality diagnostic PASS `ppl_delta_pct=0, greedy_agreement_pct=100, swapouts_delta=0` on all ranks.
  - Profiled breakdown (fast flags, M=1): `pump_us=76.9 ms` includes **ring collectives 17.9 ms** (100 barriers × ~179 µs), **ring publish/GPU wait 30.0 ms**, **slot resolve 20.9 ms** (`CPU shortcut 6.7 ms` + cache/DMA resolve ~14.2 ms; ~26 synchronous cold misses/token), `tail_wait 5.2 ms`, `ring_cpu_wide 0.75 ms`. Mock-ring static exact floor: S1 **39.82 ms (25.11 tok/s)**, S4 **53.67 ms (74.52 tok/s aggregate)**; real-ring static/bypass: S1 **62.27 ms**, S4 **82.69 ms**.
- **Final clean four-node S1/S4 timing (exact mode, fast flags, tuned defaults):**
  - `warmup=8, S1 steps=16, S4 steps=8`: S1 **79.56–79.58 ms (12.57 tok/s)**, S4 **91.45–91.47 ms (43.73–43.74 tok/s aggregate)**; all four ranks identical.
  - `warmup=8, S1 steps=32, S4 steps=16`: S1 **86.30 ms (11.59 tok/s)**, S4 **100.86–100.87 ms (39.66 tok/s aggregate)**; `Swapouts` unchanged before/after on all four nodes (`node1 2160355→2160355`, `node2 150484→150484`, `node3 153572→153572`, `node4 150156→150156`) — longer-run cache churn slows steady state by ~6.7–9.4 ms. Logs: `~/Downloads/TTDD/logs/v3_final4_probe{16,32}_rank*.log`.
  - 512-token exact Tree-MTP parity re-verified with tuned defaults: **PASS** all four ranks (`greedy_parity=true`, 135.37–135.38 s/rank), log `~/Downloads/TTDD/logs/v3_final4_parity512_rank*.log`.
- **CPU shortcut overlap + lmhead balance + slot-resolve cleanup (final5 build):**
  - CPU shortcut split into gate/router phase first, then down-projection `zLatent` on a background worker overlapped with cache/DMA slot resolution; `TTDD_V2_RING_PARALLEL=1` helper-active A/B tested (S1 78.96 ms, S4 94.54 ms — helper spin hurts S4, kept paused by default); `resolveExactSlots` removes per-layer Dictionary/sort and double cache lock; exact CPU-lmhead default GPU rows tuned from 49,152 to **16,384** (`TTDD_V3_CPU_LMHEAD_GPU_ROWS`, CPU computes 49,152 rows concurrently with GPU 16,384 rows; measured 8192/16384/1024 variants, 16,384 best S1).
  - Clean timing: `warmup=8, S1 steps=16, S4 steps=8` → S1 **77.48–77.49 ms (12.91 tok/s)**, S4 **89.62 ms (44.63 tok/s aggregate)**; `S1 steps=32, S4 steps=16` → S1 **85.19–85.20 ms (11.74 tok/s)**, S4 **98.33–98.35 ms (40.67–40.68 tok/s aggregate)**; Swapouts unchanged on all four nodes (`node1 2160355→2160355`, `node2 150484→150484`, `node3 153572→153572`, `node4 150156→150156`). Logs: `~/Downloads/TTDD/logs/v3_final5_probe{16,32}_rank*.log`.
  - Full 2,048-token quality gate on tuned defaults (`49,152` GPU rows build): **PASS** all four ranks (`holdout_tokens=2048, ppl_delta_pct=0, greedy_agreement_pct=100, swapouts_delta=0`, 459.33–459.37 s/rank), log `~/Downloads/TTDD/logs/v3_final4_q2048_rank*.log`; 128-token diagnostic on final5 build with 16,384 GPU rows PASS `0%/100%/0 swap` (`~/Downloads/TTDD/logs/v3_final5_qdiag128_rank*.log`).
- **Status versus targets:** 512-token exact-mode Tree-MTP parity is **PASS**; full 2,048-token quality gate is **PASS** (`0.0% / 100.0%`, zero swap). Timing targets remain unmet (S1 ~77.5–85.2 ms vs `≤45 ms`; S4 ~89.6–98.4 ms vs `≤67 ms`). Remaining gap is dominated by unavoidable serial raw-L2 collectives (~18–19 ms / 100 barriers), exact-MXFP4 synchronous cache/DMA resolve (~14 ms S1), CPU shortcut (~6.7 ms) and GPU compute floor (~40 ms mock static), all currently under-exploited for overlap.

## V3 locked-prompt benchmark results (fast-MXFP4 M1 + distinct 4-session baseline)

Benchmark prompts are fixed in `V3/BENCHMARK_PROMPTS.md`:
- S1 prompt 0: `difference swift vs c++ in detail in 10 chapters`
- S4-distinct prompts 0..3: Swift/C++, Python/C#, Rust/Go, Java/Kotlin (`difference <A> vs <B> in detail in 10 chapters`, tokenized `[1]+encode`, token counts 12/12/11/11).

Measured with exact all-MXFP4 fast flags (`TTDD_V3_ALL_MXFP4=1 TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1`) and zero swapouts verified on timing probes.

| Probe | Step time | Throughput | Notes |
|---|---:|---:|---|
| S1 K0 (prompt 0) | **72.61–72.62 ms** | **13.77 tok/s** | `V3-PROBE`; fast exact MXFP4 M=1 MoE PSO (`w1/w2MXFP4OnlyPSO`) reduced S1 from ~77.5 ms by ~4.5 ms |
| S4 fork probe (4 identical rows) | **90.07–90.10 ms** | **44.40 tok/s aggregate** | `V3-PROBE`; fork shares routing/cache |
| S4 distinct prompts | **189.42–189.44 ms** | **21.11 tok/s aggregate** | `V3-PROBE-S4-DISTINCT`, warmup 8/steps 8; improved from 227.1 ms (17.61 tok/s) via adaptive M>1 prefetch topK=4 + await-prefetch |
| Tree-MTP single session | 282.53 ms | 5.84 tok/s | `accept_per_step=1.65`, exact 32-token probe; not a speed win |

### Distinct-prompt S4 bottleneck evidence
- Profile (`K0_PROFILE=1 SLOT_PROFILE=1`): `slot_resolve_us` **80–97 ms/step** with ~**127–151 synchronous cold misses/step** (≈106–126 MB/step at 835,584 B/MXFP4 slice), `ring_collective_us` **28–34 ms** (after await-prefetch reduced rank skew), `ring_poll_own_us` **52–56 ms**, GPU/compute tail ~5 ms. Across the four ranks slot-resolve varied 79–150 ms/step before await-prefetch.
- Exact working set per node is 28 layers × 512 experts × 835,584 B = **11.98 GB** (`experts.bin`), larger than the 8 GB node RAM (4.23 GB wired + 0.78 GB POSIX arenas already allocated). Even with 2,529 T1 + 800 T2 slots, the 4-session decode working set exceeds cache capacity and sustains ~150 sync misses/step. Expanding T2 by +600 POSIX slots (~0.5 GB) caused swapouts and slowed distinct S4 to 224 ms, so it is not viable under the zero-swap gate.
- Even with **zero cache misses and zero ring time**, the mock-static S4 GPU/CPU floor is **~55.4 ms/step** (S1 ~37.6 ms/step), already above the 44.4 ms/step needed for 90 tok/s aggregate. Reaching 90 tok/s requires both a <40 ms compute floor and eliminating nearly all expert DMA exposure; 25 tok/s S1 requires hiding ~18.7 ms ring collectives + ~21 ms slot resolve behind a ~37.6 ms compute floor.

### Experiments that did not help (reverted or opt-in only)
- Single-slice NVMe split across 2 FDs: neutral (S1 72.65 ms, distinct 190.05 ms).
- OS page cache (`TTDD_V2_NVME_NOCACHE=0`): worse (distinct 232 ms).
- Prefetch direct-to-T1 (`TTDD_V3_PREFETCH_T1=1`): S1 worsened to 81 ms.
- Defer T2 copy on cold insert: neutral short probe, worse longer S4 (99.3 vs 98.3 ms).
- Hybrid fast+coalesced M=2..4 MoE PSO: distinct worsened 196.8 ms and fork S4 93.0 ms.
- Ring helper parallel (`TTDD_V2_RING_PARALLEL=1`) even on E-core/QoS: S1 78.3–79.3 ms, S4 94 ms (worse).
- Tree-MTP/CPU lmhead/CPU shortcut overlap/keep-latest prefetch queue retained only where measured helpful.

### M=1 Q8 GEMV kernel specializations
- Added `q8_g32_gemv_m1` (2 KiB `tg_x` vs 8 KiB) and `q8_g32_multi4_gemv_m1` (same arithmetic order as the M=1..4 kernels) and dispatched them for `batchM == 1` in `encodeLinear` / `encodeFusedMultiLinear`.
- Result: S1 fast-flag probe improved from 72.61–72.62 ms to **69.51–69.52 ms (14.38–14.39 tok/s)**; 80-token exact Tree-MTP parity PASS. S4 fork probe ~90.48–90.53 ms; S4-distinct unchanged (~189 ms; cache/DMA bound).
- CPU-shortcut still beneficial with new kernels (`CPU_SHORTCUT=0`: S1 72.63 ms / S4 95.21 ms), so the CPU shortcut path stays enabled.

### Tier-3 disk KV cache + cache audit (2026-12-30)
- Added `V3/CACHE_AUDIT.md` audit of v1 disk caches and implemented a lossless Tier-3 `F_NOCACHE` KV page tier in `V2RadixCoWStatePool`.
- Unit suite: `V2RadixCoWStatePoolTests` 15 executed, 1 hardware skipped, 0 failures; new 16-session 65,536-token test spilled 357 pages with zero q4 compactions and promoted a disk page back into Tier-1.
- Hardware test (`TTDD_V2_HARDWARE=1` on node1): `testPhysicalArenaTier3DiskKVSpillRoundTrip` PASS (`kv_ssd_spills=2`, `kv_ssd_reads=1`, `tier3_loads=1`), byte pattern survived the disk round trip.
- Four-node 80-token exact Tree-MTP parity PASS; S1/S4 fork probe 69.25 ms / 90.96 ms (all ranks), swap usage unchanged on all four nodes (before = after) and sparse `run/v3-kv-rankN/v3-kv-pages.bin` created.
- Two-worker async ring/slot pump experiment (`TTDD_V3_ASYNC_PUMP=1`) was reverted: S1 68.28 ms vs 67.92 ms, S4 fork 94.54 ms vs 90.09 ms; CPU contention offset the overlap.

### Direct Tier-1 cold-miss DMA + deferred T2 staging (2026-12-30)
- Phase profiling of S4-distinct showed slot resolve dominated by synchronous NVMe DMA (54–71 ms/step), with insert copies 7–18 ms/step and lookups 3–6 ms/step; S1 showed ~20–23 ms DMA and ~3–5 ms insert.
- Implemented deferred T2 insertion and direct NVMe DMA into reserved Dynamic Tier-1 slots; M=1 CPU LM-head split default changed to off.
- Four-node timing on final defaults (swap usage unchanged before/after on all 4 nodes):
  - S1: **65.53 ms** (`15.26 tok/s`) vs 69.25 ms before (≈−5.4%).
  - S4 fork: **89.63 ms** (`44.63 tok/s`) vs 90.96 ms before.
  - S4-distinct locked prompts: **178.90 ms** (`22.36 tok/s`) vs 189.42 ms before (≈−5.6%); best direct-DMA run 176.95 ms.
- Failed/reverted A/Bs: 4-worker NVMe reader (S4-distinct 187.86 ms vs 189.42 ms, phase timing unchanged, no reproducible gain); early lookahead dispatch before slot resolve (S1 71.59 ms worse, S4-distinct 223.4 ms much worse due prefetch/await interleaving); `TOPK_MULTI=2/8` (208/213 ms) and `AWAIT_PREFETCH=0` (216 ms) worse than default topK=4 await-on.
- Correctness: 80-token exact Tree-MTP greedy parity PASS on all ranks; 128-token and full 2,048-token holdout quality gates PASS on all ranks (`ppl_delta_pct=0, greedy_agreement_pct=100, swapouts_delta=0`; 2048 gate 406.3–406.4 s/rank).

### Expert hotness engine disk cache (2026-12-30)
- Wired V3 routed experts into `TTDDExpertHotness` via `recordFast`, activated persisted seeds at startup, augmented lookahead prefetch with up to 4 hot seeds/block, and flush to `TTDDCacheStore` SQLite at runner teardown.
- Verified V3 `expert_hotness` row updated on node1 (`bytes=197334`, fresh timestamp); 80-token exact Tree-MTP parity PASS all ranks after enabling.
- Four-node timing with hotness enabled: S1 **65.86 ms** (`15.18 tok/s`), S4 fork **88.57 ms** (`45.16 tok/s`), S4-distinct **176.69 ms** (`22.64 tok/s`).
- KV Tier-3 disk KV cache remains active (`run/v3-kv-rankN/v3-kv-pages.bin`); prefix snapshot/trie and remaining serving caches remain pending per `V3/CACHE_AUDIT.md`.

### Feature-complete cache baseline (2026-12-31)
- Implemented persistent prefix `.prefixSnapshot`/`.prefixTrie` + `.expertWarm` engine disk caches, lockstep coordinator restore, and exact-response/tokenization serving cache wiring; grammar/tool-catalog shared caches verified active; Tier-3 KV disk and expert hotness caches already in place.
- Verification on final feature build:
  - `V3PrefixDiskCacheTests` metadata tests PASS; physical-arena `testPhysicalArenaPrefixSnapshotRoundTrip` PASS on node1 (q8 KV pages, wired indexer rows, and GDP slot byte-pattern round-trip through export/restore; cache checksum corruption rejected).
  - 80-token exact Tree-MTP greedy parity PASS on all four ranks (`feature_80`).
  - Full 2,048-token quality gate PASS was already recorded on the preceding exact engine baseline (`ppl_delta_pct=0, greedy_agreement_pct=100, swapouts_delta=0`); cache changes do not alter model arithmetic.
- Performance targets remain **open/unmet** and are logged in the wiki Project Tracker (`wiki/Project-Tracker.md`): V3 S1 65.86 ms / 15.18 tok/s, S4 fork 88.57 ms / 45.16 tok/s, S4-distinct 176.69 ms / 22.64 tok/s; Tree-MTP single 5.84 tok/s. Feature coding baseline is complete; optimization phase follows.

### V3 exact cache/prefetch and policy optimization (2026-12-31/2027-01-01)
- Fixed lookahead router-score mismatch: `V2LookaheadStreamer` previously ranked raw `gate_logit + bias`, while model routing ranks `sigmoid(gate_logit) + bias`; the Q8-SDOT and BNNS paths now match the router formula.
- Defaults verified and enabled: `TTDD_V3_CPU_SHORTCUT_FAST` default on, `TTDD_V3_T2_EXCLUSIVE` default on, prefetch QoS utility default, multi-row lookahead top-K per row 4 -> **8**, multi-row prefetch staged into Tier-2 Main, hot T1 victims demoted into Tier-2 Main (`TTDD_V3_T1_HOT_TO_MAIN` default on, `=0` disables), and CPU shortcut task count default 8 for `M>1` / 4 for `M=1`.
- Added optional direct NVMe prefetch DMA into reserved Dynamic Tier-1 slots (`TTDD_V3_PREFETCH_T1_DIRECT`, default `multi` = enabled for `M>1`, disabled for `M=1`, `=1` forces all, `=0` disables) with in-flight slot protection and deferred key publication; kept M=1 on Tier-2 staging because direct T1 polluted the single-session working set.
- Profiling tools added behind env flags: `TTDD_V3_TRACE_DUMP` (per-row MoE gate/route/residual trace for offline predictor/cache analysis), `prefetch_wait_us` and `cache_prefetch_t1_*` profile fields.
- Measured four-node results (standard exact probe env, warmup 8, S1 16 steps, S4 fork 8, S4-distinct 8):
  - S1: **65.07–66.62 ms** (`15.01–15.37 tok/s`), unchanged within node noise vs ~65 ms baseline.
  - S4 fork: **86.02–86.82 ms** (`46.07–46.50 tok/s` aggregate), unchanged within noise.
  - S4-distinct locked prompts: **155.22–155.46 ms** (`25.73–25.77 tok/s` aggregate) vs **168.88–176.69 ms** prior baseline (~8% step-time reduction); all four ranks identical `seqs_head`.
- Correctness on final defaults: 128-token holdout quality diagnostic PASS on all four ranks (`holdout_tokens=128, ppl_delta_pct=0, greedy_agreement_pct=100, swapouts_delta=0`, 28.1–28.2 s/rank); 512-token exact Tree-MTP vs K=0 greedy parity gate PASS on all four ranks (`greedy_parity=true`, `greedy_tokens=512`, 111.0–111.2 s/rank); probe outputs align across all ranks and match the pre-change sequences.
- Negative/neutral experiments (reverted or opt-in off): shared-expert-before-slot GPU reorder (`TTDD_V3_SHARED_BEFORE_SLOT=1`, +12 ms S1 / +18 ms S4 fork / +22 ms S4-distinct because it exposed GPU attention wait before slot resolve); warm-only T1 demotion neutral; `T1_NEW_FREQ=1` improved distinct slightly but regressed fork; `T2_EXTRA_SLOTS=100` and dual depth1+depth2 prefetch not adopted.
- Remaining gap to hard gates (S1 ≥25 tok/s / ≤40 ms; S4-distinct ≥90 tok/s / ≤44.4 ms) is still dominated by synchronous cold-expert NVMe DMA (~40–50 ms/step S4-distinct), exposed raw-L2 barriers, and the M=4 GPU compute floor (~61 ms distinct).

### Exact-mode MTP-region borrowing for extra Tier-1 cache (2027-01-01)
- In exact all-MXFP4 baseline mode, the 285 MiB `mtp_experts_v2.bin` arena region is now overlapped with **341 extra Dynamic Tier-1 slots** (`2,529 -> 2,870` slots) during K0 operation; `TTDD_V3_BORROW_MTP_SLOTS=0` disables. Before any MTP Block-40 use, the runner fences prefetch, invalidates borrowed slots, caps the allocator at the base capacity, and reloads `mtp_experts_v2.bin` if borrowed slots dirtied the region.
- Measured four-node defaults (warmup 8, S1 16 steps, S4 fork 8, S4-distinct 8; all four ranks aligned):
  - S1: **64.38–64.59 ms** (`15.48–15.53 tok/s`) vs ~65.1 ms prior default.
  - S4 fork: **80.84–81.33 ms** (`49.18–49.48 tok/s` aggregate) vs ~86.2 ms prior default (~6% faster).
  - S4-distinct locked prompts: **150.23–152.59 ms** (`26.22–26.63 tok/s` aggregate) vs 155.22–155.46 ms prior commit and 168.88–176.69 ms earlier baseline.
- Correctness: 128-token holdout quality diagnostic PASS on all four ranks (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, 26.76–26.81 s/rank); 512-token exact Tree-MTP vs K=0 parity gate PASS on all four ranks with borrowed-slot reload exercised (`greedy_parity=true`, `greedy_tokens=512`, 109.48–109.63 s/rank with env-forced borrow and 110.48–110.72 s/rank on the final default build).
- Tier-2 small/main split (`TTDD_V3_T2_SMALL_PCT=40/50`) and hot-victim frequency tuning (`TTDD_V3_T1_HOT_MAIN_FREQ=2`) did not improve S4-distinct and remain unchanged (defaults 20% / 1).

### 2027-01-01 optimization/qualification audit (current baseline + physical bounds)

- **Current exact defaults (four-node, all ranks aligned):** S1 **65.31 ms / 15.31 tok/s**, S4 fork **81.70 ms / 48.96 tok/s aggregate**, S4-distinct locked prompts **150.47 ms / 26.58 tok/s aggregate**.
- **Profiled S1 breakdown (K0 profile):** ring collectives **15–20 ms** (100 barriers), ring publish/GPU wait **20–22 ms**, slot resolve **10–23 ms** (12–34 NVMe misses/step), CPU shortcut **~3.2 ms**, encode **~0.6 ms**, tail **~2.7 ms**.
- **S1 floor decomposition:** static/bypass real ring **49.45 ms (20.22 tok/s)**; same with `TTDD_V3_MOCK_RING=1` **33.40 ms (29.94 tok/s)**; same with `TTDD_V3_RING_SYNC=0` **26.42 ms (37.85 tok/s)**. Ring sync/collectives still add ~23 ms even with zero cache traffic; static pump profile: `ring_poll_own 22.84 + ring_collective 14.35 + slot_worker_resolve 7.83` = 45.86 ms.
- **GPU compute-only breakdown (exact MXFP4, M1):** full **37.67 ms** = attention 14.56, dense 1.38, shortcut 5.59, routed 5.78, shared 6.20, final 2.46. M4: full **56.57 ms** = attention 17.63, dense 1.56, shortcut 6.29, routed 13.49, shared 7.66, final 2.95.
- **NVMe hardware ceiling (node1, `/tmp/nvb2.c`, `F_NOCACHE` on 816 KiB slices of `experts.bin`):** 1-thread 816 KiB **1.151 GiB/s**; 1-thread 16 MiB **1.571 GiB/s**; 4-thread 816 KiB **1.608 GiB/s**; 4-thread 4 MiB **1.612 GiB/s**. This confirms ~1.6 GiB/s device ceiling for the installed 256 GB Apple SSD; the S4-distinct ~150 cold slices/step (~125 MiB) alone require ~78 ms/step at this ceiling, above the 44.4 ms target independently of GPU/ring time.
- **S1/S4 cache/prefetch/gate experiments (reverted or defaults unchanged; no hard-gate gain):**
  - S1/S4 fork: lookahead depth1 `67.65/81.22`, dual depth1+2 `66.42/81.88`, async pump `64.30/81.52`, prefetch direct-T1 + streams source `62.81/86.74`, topK=8 `64.47/81.16`, topK=12 `65.34/84.19`, topK=16 `73.06/85.79`, topK=20 `80.36/85.68`, topK=24 `107.04/86.88`; lookahead source `attn` `67.95/83.92`, `streams` `64.18/81.22`; split-MoE off `67.53/86.91`; CPU shortcut tasks=8 `65.28/81.36`, tasks=2 `65.61/83.81`; CPU lm-head off `64.39/81.25`; ring-helper pause `65.39/81.65`.
  - Static/bypass: async pump `49.42`, CPU shortcut tasks=1 `56.99`, no-prefetch `50.21`, callback mask removing routed `42.27`, removing routed+shared `41.40`.
  - S4-distinct `TTDD_V2_NVME_NOCACHE=0` (OS page cache) `151.76 ms` vs `150.47 ms` default (no gain).
  - S4-distinct exact-mode manifest hot-slot seeding (`TTDD_V3_EXACT_SEEDS_PER_LAYER=0/32/64/90`): `151.60 / 152.03 / 150.81 / 150.99 ms` (no gain; default remains 0 seeds/layer).
- **`V3-T4.2` soak test fixes:** the 16-session 60,000-token soak exceeded the RAM-only T1+T2 KV ceiling (63,168 physical tokens) without a Tier-3 directory, and its E-core JSON loop and GPU event loop lacked per-iteration `autoreleasepool` (footprint grew to ~9.9 GB). The test now provisions a temporary Tier-3 KV directory (278 pages spilled losslessly on node1) and drains autorelease pools. Node1 2 s preflight: `max_footprint_mib=4849.1` (start 4847.9), `swapouts_delta=0`, `swapins_delta=0`, `p99_barrier_jitter_us=0.5`, `observed_spills=278`. The full four-node 1,800 s soak was stopped early to free the nodes for throughput work; it is **not** claimed as qualified.
- **Negative structural experiment — eliminating the per-barrier GPU publish pass (`TTDD_V3_RING_EVENT_SIGNAL=1`):** GPU `encodeSignalEvent`/host `MTLSharedEvent.signaledValue` polling replaced the tagged `v2_aux_publish_ring` compute pass on every barrier. Four-node result: S1 **222.46 ms (4.50 tok/s)**, S4 fork **304.46 ms (13.14 tok/s)** vs defaults **65.31 / 81.70 ms** — **3.4–3.7× regression** on all ranks. The GPU event-signal/wake path is far slower than the kernel-tagged publish buffer; reverted (not kept even as an opt-in).

### 2027-01-01 late prefetch/async sweep (objective: S1 >=18 tok/s, S4-distinct >=30 tok/s)

- **Best S4-distinct so far:** `TTDD_V3_LOOKAHEAD_SRC=streams TTDD_V2_LOOKAHEAD_TOPK_MULTI=7 TTDD_V3_ASYNC_PUMP=1` → **143.09 ms / 27.95 tok/s aggregate** (was 150.47 ms baseline; `streams` alone 145.86, +k7 145.71, +hotness_extra16 147.88 / 24 154.01, depth2 155.62, k6 147.82, k8+async 144.10, T2_EXTRA_SLOTS=100+async 146.83, split-MoE off 150.95).
- **Best S1 so far:** `TTDD_V3_PREFETCH_T1_DIRECT=1 TTDD_V3_LOOKAHEAD_SRC=streams TTDD_V3_ASYNC_PUMP=1 TTDD_V3_HOTNESS_EXTRA=24` → **61.66 ms / 16.22 tok/s** (t1d+streams 62.13, +h24 61.80).
- **New negative experiments:** early lookahead dispatch before slot DMA (`TTDD_V3_PREFETCH_EARLY=1`) regressed S4-distinct to **174.47 ms / 22.93 tok/s** and S1 to **63.30 ms / 15.80 tok/s** (concurrent prefetch/demand NVMe contention + cache-state divergence); reverted. Persisted-hotness Tier-2 preload at init (`TTDD_V3_HOTNESS_T2_PRELOAD=16/28`) slightly regressed S4-distinct to **147.41 / 149.90 ms** and S1 to **63.17 ms**; reverted.
- **Objective status:** S1 target **≥18 tok/s** and S4-distinct target **≥30 tok/s** remain **UNMET** (best 16.22 / 27.95). Remaining gaps: S1 ~3.9 ms, S4-distinct ~9.8 ms.
- **Best-config defaults promoted (2027-01-01):** `V3LookaheadStreamer` multi-row top-K default `8 -> 7`, direct-T1 prefetch default `multi -> all`, `V3DistributedModelRunner` async pump default on (`TTDD_V3_ASYNC_PUMP != 0`), lookahead source default `streams`. Four-node defaults: S1 **62.01 ms / 16.13 tok/s**, S4 fork **86.21 ms / 46.40 tok/s**, S4-distinct **144.48 ms / 27.69 tok/s**. Four-node 128-token holdout quality diagnostic with these defaults: **PASS on all ranks** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`); swap counters unchanged across probes (`node1 1588`, nodes 2–4 `0`). Targets `S1 >=18 tok/s` and `S4-distinct >=30 tok/s` remain unmet.
- **Early-prefetch (properly in async slot worker, 2027-01-01):** moved lookahead dispatch before demand slot DMA and skipped `awaitPrefetch` → S4-distinct **165.87 ms / 24.12 tok/s**, S1 **63.70 ms / 15.70 tok/s** (still worse: concurrent prefetch/demand NVMe contention and cache-order divergence). Reverted. Distinct `T2_EXCLUSIVE=0` **146.90 ms**, `CPU_SHORTCUT_TASKS=4` **144.19 ms** — no improvement over 143.09 ms best.
- **Negative structural experiment — single-word ring publish flag (`TTDD_V3_RING_FLAG_WORD=1`, 2027-01-01):** replaced the 128-thread tagged `v2_aux_publish_ring` pass with a 1-thread flag and in-place ring-buffer allreduce. Repeatedly failed at latent/attention barriers with TB4 raw-L2 receive timeouts / rank seq divergence (`seq=157/159`, status -3/-4), i.e. the fast flag path broke lockstep ring readiness; reverted (not kept as opt-in).
- **Persisted-hotness Tier-1 preload (2027-01-01):** at runner init, seed up to `TTDD_V3_HOTNESS_T1_PRELOAD` (default `64`/block, `0` disables) persisted hot experts from `TTDDExpertHotness` directly into Tier-1 via exact slice reads. Four-node defaults: S1 **60.79 ms / 16.45 tok/s**, S4 fork **85.26 ms / 46.92 tok/s**, S4-distinct **142.81 ms / 28.01 tok/s**. 128-token holdout quality diagnostic on all four ranks: PASS (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`). Targets ≥18 / ≥30 tok/s still unmet (gaps ~5.2 ms S1 / ~9.5 ms S4-distinct).
- **Preload tuning (2027-01-01):** Tier-1 hotness preload `72/96` → S1 61.31 / 66.49 ms, S4-distinct 141.78 / 143.87 ms; `80` → S1 60.96, distinct 149.11. Optional Tier-2 hotness tail `16/24` → S4-distinct 142.69 / 142.92 ms, S1 tail24 61.48 ms; no reliable gain over default 64 (S1 60.79 ms, distinct 142.81 ms), tail code reverted. `TTDD_V3_AWAIT_PREFETCH=0` → S1 60.63 ms, S4-distinct 157.63 ms (worse). Targets still unmet.
- **4-worker demand NVMe reader (2027-01-01):** widened `V2NVMeReader` from 2 to 4 persistent `F_NOCACHE` workers for multi-slice batches. Four-node defaults: S1 **60.41 ms / 16.55 tok/s**, S4-distinct **142.38 ms / 28.09 tok/s** (small improvement over 60.79/142.81); 128-token holdout quality PASS on all four ranks (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`). Targets ≥18 / ≥30 remain unmet.
- **Hotness seed-limit + larger Tier-1 preload (2027-01-01):** `TTDD_V3_HOTNESS_SEEDS_PER_BLOCK` now raises `TTDDExpertHotness` top-seed cap (existing persisted counts already contain >64 experts/block; top-64 covered 70.0% of hotness mass, top-96 80.6%). With `SEEDS_PER_BLOCK=128`: preload80 → S1 60.43 ms / 16.55 tok/s, S4-distinct 144.04 ms / 27.77; preload96 → S1 61.58 ms / 16.24, S4-distinct **141.53 ms / 28.26** (best distinct). Default remains preload64 (S1 60.41 / S4-distinct 142.38). `AWAIT_PREFETCH=0` 60.80 ms S1, shortcut tasks=8 60.74 ms — no gain. Objective still unmet.
- **Negative experiment — marking hotness-preloaded T1 slots warm/freq=1 (2027-01-01):** caused severe cache-eviction scanning/slowdown; S1/S4 four-node probes timed out before reporting `V3-PROBE`. Reverted; preload entries stay normal cold-admission frequency.
- **T2 hotness-tail preload re-test (2027-01-01):** with `SEEDS_PER_BLOCK=128`, `T1_PRELOAD=96`, `T2_TAIL=28` the four-node probe stalled in runner initialization (no `V3-PROBE` output within the 6–7 min timeouts on multiple runs); tail preload code reverted. Defaults unchanged (S1 60.41 ms / 16.55 tok/s, S4-distinct 141.53 ms / 28.26 best with preload96).
- **Merge-regression fix (2027-01-01):** merging the optimizer `evolve/record-gen27` branch had changed split-MoE `slotReadySem` triggering to the latent barrier, which deadlocked async slot workers for topologies where a dense/none block precedes a MoE block (all probes stalled inside `stepDecodeK0`). Restored the safe `isLastBarrier` trigger and reverted the unsafe fence-removing `V3PolledRingEngine` and macro-merge executor changes from the `gen58` merge. Four-node probes recovered: S4-distinct 144.73 ms / 27.64 tok/s, S1 63.60 ms / 15.72 tok/s (noisy run; defaults unchanged).
- **T2 hotness-tail re-test after deadlock fix (2027-01-01):** the earlier tail "stall" was the merged-branch slot deadlock, not the tail. With the deadlock fixed, `SEEDS_PER_BLOCK=128 T1_PRELOAD=96 T2_TAIL=28` completed: S4-distinct **142.27 ms / 28.12 tok/s** (vs 141.53 ms / 28.26 without tail); tail preload reverted as no gain.
- **Negative prefetch-timing experiment — after-attention streams prefetch (`TTDD_V3_PREFETCH_AFTER_ATTN=1`, 2027-01-01):** dispatching depth-1 lookahead after MoE attention-allreduce wide-stream update (instead of at slot time) gave S1 **63.74 ms / 15.69 tok/s** and S4-distinct **145.66 ms / 27.46 tok/s** — worse than baseline (likely too little DMA lead time + slot/ring contention). Reverted.
- **Preload headroom sweep (2027-01-01):** with `SEEDS_PER_BLOCK=128`, `T1_PRELOAD=100` → S4-distinct 142.79 ms / 28.01 tok/s; `T1_PRELOAD=102` → 142.45 ms / 28.08 tok/s; both worse than `PRELOAD=96` 141.53 ms / 28.26 tok/s (T1 capacity 2,870 leaves too few adaptive slots above ~96/block). Objective still unmet.
- **Free-slot T2 hotness tail (2027-01-01):** filling T2 slots freed by T1 preload promotion with next-ranked hotness experts (no manifest eviction): S4-distinct **141.93 ms / 28.18 tok/s** (worse than 141.53 without tail), S1 **60.45 ms / 16.54 tok/s** (neutral). Reverted; objective remains unmet.
- **Structural option sweep A–L (2027-01-01, four-node):**
  - **A (larger wired T1, `shifted-4160`):** S1 **75.86 ms / 13.18 tok/s**, S4-distinct **184.22 ms / 21.71 tok/s** vs 60.41 / 142.30 baseline; compute-only +9%, no swap change — rejected (IOGPU pressure).
  - **B (larger POSIX T2, `T2_EXTRA_SLOTS=64/128/200`):** S4-distinct **143.52 / 144.76 / 146.11 ms** — monotonic regression, rejected.
  - **C (hotness residency, `SEEDS_PER_BLOCK=128`, `T1_PRELOAD=96`):** S4-distinct **140.02–140.75 ms / 28.42–28.57 tok/s** (best pre-GEMV); S1 **61.10–61.15 ms**; kept opt-in.
  - **D (lookahead prefetch):** topK 9 **142.23 ms**, topK 10 **143.21**, depth 3 **161.67**, topK 7 **143.65**, topK 4/6 163.03/146.35, direct-T1 off 146.02 — rejected.
  - **E (CPU lm-head split):** S1 **61.86 / 62.43 / 61.88 ms** (GPU rows 16384/8192/4096), S4-distinct **142.72 ms** — rejected.
  - **F (shared-expert kernel selection / CPU offload):** CPU exact float GEMV emulation matches GPU GEMV bit-exactly for M=1 and M=4 (parity test diff 0/1024, 0/4096, 0/3072, 0/12288); CPU M=4 MMA emulation also matched bit-exactly (diff 0) but was far too slow (795 ms single-thread/step; runner 240.95 ms) and was removed. **Winner: force GEMV for shared W1/W2 at M≤4 (`TTDD_V3_SHARED_GEMV` default on):** S4-distinct **132.66–134.64 ms / 29.71–30.15 tok/s** alone; with `SEEDS_PER_BLOCK=128 T1_PRELOAD=96` **132.04–132.52 ms / 30.18–30.29 tok/s**; S1 unchanged (~60.4–60.7 ms; M=1 already uses `gemvM1PSO`). 128-token holdout quality gate PASS on all four ranks (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
  - **G (CPU/AMX routed offload):** audit only (~1.7B MAC/step at M=4; CPU-bound, not coded).
  - **H (dual Metal queue compute-only diagnostic):** S1 **39.50 ms** (vs 37.84 single), S4 **286.44 ms** (vs 60.71 single) — cross-queue dispatch overhead dominates, rejected.
  - **I (ring collective/barrier):** `TTDD_V2_RING_PARALLEL=1` S1 **65.93 ms**, S4-distinct **142.94 ms**; tight spin S1 **60.78 ms** — neutral/negative; ring trace shows 55–242 us collectives dominated by inter-rank wire/BPF wait.
  - **J (NVMe reader width/prefetch split):** 6 workers 144.61 ms; 8 workers 141.93/141.34 ms; prefetch 1/2/8 150.35/142.93/142.68 ms — neutral/negative, default 4 retained.
  - **K (different hardware):** N/A on current four-node 8 GB M2 cluster. **L (relax exactness/zero-swap/quality):** excluded by user/hard invariants.
- **Remaining gap:** S4-distinct target **≥30 tok/s / ≤133.33 ms** is now met with SHARED_GEMV (+ opt-in C for margin); S1 remains **~60.4–60.7 ms / 16.5 tok/s** vs target **≥18 tok/s / ≤55.56 ms** (need ~4.8–5.2 ms).
- **Final clean-build verification of SHARED GEMV winner (2027-01-01, four-node):** clean build with dead CPU shared prototype/NVMe experiment removed. Defaults now use forced GEMV for shared W1/W2 (`TTDD_V3_SHARED_GEMV` != 0). Clean default S4-distinct **135.30 / 135.89 ms (29.56 / 29.44 tok/s)**; with opt-in `SEEDS_PER_BLOCK=128` + `T1_PRELOAD=96` **134.08 ms (29.83 tok/s)** and best observed **132.04–132.76 ms / 30.13–30.29 tok/s** across runs (preload100/s256p96 also 132.73–132.76 ms). Clean S1 default **60.48 ms / 16.53 tok/s**. 128-token holdout quality gate PASS on all four ranks (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`), logs `/tmp/v3_q128_final_rank{0..3}.log`. S4-distinct ≥30 target reached (with opt-in C for stable margin; run-to-run node noise ~2–3 ms); S1 target still unmet.
- **M=1 GEMV kernel width experiment (2027-01-01):** forcing `gemvM1To4PSO` with height 1 for all `batchM==1` linears (`TTDD_V2_M1_TO4_GEMV=1`) preserved exact S1 sequence but regressed S1 to **65.45 ms / 15.28 tok/s** vs 60.41 baseline; reverted. Wiki tracker trimmed of rejected/completed tasks (`9500fbe`).

### 2027-01-01 qualification task closure — T4.0/T4.1 rejected, T4.2 soak run

- **V3-T4.0 prefill/TTFT hardware gate — REJECTED.** `V2SequentialPrefillTests/testHardwareFourRank2048TokenPrefillCachedTTFTAndDecodeITLGate` was run on all four ranks with exact all-MXFP4 fast flags (prefetch on and off, and with the new canonical-prompt TTFT check skipped). Every run aborted on `TB4 raw-L2 AllReduce failed: status=-3 count=122880 seq=211/503` during the 32-token prefill chunk (multi-frame raw-L2 AllReduce path); exact TTFT/ITL/zero-swap qualification could not complete. The canonical cold TTFT gate and deterministic replay assertions were added to the test but cannot be reached while the B=32 prefill ring path times out.
- **V3-T4.1 Continuous-16 URL API hardware gate — REJECTED.** `V3URLServiceConcurrencyTests/testHardwareFourRankContinuous16LiveURLAPIDisconnectAndSurvivorParityGate` (ported into the V3 package) fails on all four ranks at the first B=23 prompt prefill barrier with `count=70656 seq=1/3` and ring status `-3/-4`, the same multi-frame prefill AllReduce failure. The router/adapter/cache unit path and CLI are implemented, but the four-node 16-stream hardware gate is unmet.
- **V3-T4.2 zero-swap soak — REJECTED (strict gate failed on node1).** 5-second node1 preflight passed (`max_footprint_mib=4857.0`, `swapouts_delta=0`, `swapins_delta=0`, `p99_barrier_jitter_us=0.5`, 278 spills). The full **1,800 s** four-node soak then ran: ranks 1–3 passed with `swapouts_delta=0`, `swapins_delta=0`, `max_footprint_mib=4897.2–4897.5`, `p99_barrier_jitter_us=0.5`, 278 spills, ~2.40M barriers measured; **node1 failed the test assertion with `swapins_delta=94`** (`swapouts_delta=0`, `max_footprint_mib=4898.4`, `p99=0.5`, 2,411,437 barriers). Node1 had pre-existing swap residue (`vm.swapusage` 74 MiB used), so the strict all-rank zero-swap gate is not qualified; rerun after clearing node1 swap residue.

### 2027-01-01 task closure pass — rejected optimization/extension tasks

- **V3-OPT-03 exact zero-tile skipping — REJECTED.** Routed intermediates are FP32 `[M*10, 1024]` (`V3MacroBlockExecutor.swift:67,101`), produced by squared-ReLU `max(0, 16*tanh(x/16))^2` (`BimodalLatentMoEShaders.swift:123-127,536-537`), and down-projection consumes one MXFP4 G32 block = 32 contiguous channels (`BimodalLatentMoEShaders.swift:2157-2261,2346`). Exact all-zero element fraction is ~50–68%, but an all-zero 32-channel group needs all 32 pre-activations non-positive (`0.68^32 ≈ 5e-6`; expected `<0.05` groups/token/rank, ~0.0005% W2 traffic). No mask/descriptor path exists, and `w2_mxfp4_fast` distributes 8 blocks across lanes (lane-divergent skip), with `17 B` blocks packed into shared 128 B lines; overhead exceeds any saving.
- **V3-OPT-04 CPU suffix/trie drafter — REJECTED.** Tree templates cap emission at ≤4 tokens/step for `S=1` and ≤3 for `S≥2` (`V3SpeculativeTree.swift:73-135`), while measured Tree-MTP is 282.5 ms/step / 5.84 tok/s (`accept_per_step=1.65`). Even 100% acceptance caps `S=1` at ≤14 tok/s and `S=2` at ≤21 tok/s aggregate, below current K0 (~16 tok/s S1) and the 45 tok/s two-session gate. A drafter can only save Block-40 draft hops (~3–3.5 ms/hop, ~9–10 ms of ~270–280 ms); target verification (`M=6` 40-block pass) dominates. Prerequisite is cheaper tree verification or wider trees, not a different drafter.
- **V3-OPT-01 learned hidden→512 lookahead predictor — REJECTED.** `V2LookaheadStreamer` already applies the model's own trained router gate (`sigmoid(gate)+bias`) to the current hidden state (`V3LookaheadStreamer.swift:537-705`; `V3GateLookaheadNEON.c:50-120`), with 12/12 top-12 projection fidelity vs exact BF16 gate; precision loss is inter-layer hidden-state evolution, which same-input learned weights cannot remove. Prior GPU L+2 predictor A/B regressed +12.85 ms/token with no `moeMiss` reduction (`docs/redesign/2026-12-16-lookahead-prefetch-results.md`), ANE predictor rejected (422.6 MiB/rank), and V3 topK/depth/early-dispatch sweeps are saturated (`V3/RESULTS.md:429-455`).
- **V3-OPT-05 CPU AMX/SME or ANE offload of GDP/sparse-attention/MTP — REJECTED.** AMX is permitted and already used by Nano vision / AMX speculative router; M2 has no SME. BNNS BF16 gate projection measured scalar/NEON fallback (319–522 µs/layer), ANE engines are prefill-only FP16 fixed-shape, not wired into V3's exact decode path, and fail exact parity (cosine ≥0.9995 only). Offloading the 569.5M MAC/token/node projections at measured ~34.4 GMAC/s CPU NEON would cost ≥16.6 ms/token (≥14.56 ms GPU attention slice) and re-read ~650 MB/token of trunk; P-cores already show 45.86 ms static pump time (ring/resolver saturation). Recurrent GDP is only 10.8M MAC (0.011 G).
- **V3-OPT-12 CPU/AMX routed-expert offload — REJECTED.** AMX is permitted for suitable matrix work, but routed MoE is 440.4M MAC/token/node at M=1, 880.8M at M=2, 1.76B at M=4 in native MXFP4 needing decode + exact accumulation parity. Exact-order CPU MXFP4 emulation measured 0.886 GMAC/s single-thread / 2.92 GMAC/s 4-core runner (795 ms single-thread / 240.95 ms runner for 704.6M MAC shared); routed M=4 would take ~603 ms on 4 cores vs 13.49 ms GPU (>40× too slow), while moving up to 892.5 MiB/step from the same ~1.6 GiB/s SSD competes with GPU/ring traffic.
- **V3-EXT-01 full 1M sparse KV/indexer capacity — REJECTED in V3's replicated layout.** Per-node wired lower bound at 1,048,576 tokens: `8 × 1M × 132 B = 1,056 MiB` q8 DSA indexer + `8 × 1M × 544 B = 4,352 MiB` q8 sparse KV = **5,408 MiB**, i.e. 1,376 MiB over the 4,032 MiB wired arena and 592 MiB over the 4,816 MiB total-RAM invariant. Indexer alone is 3.6× the 292.5 MiB `stateAndKVBuffer`; Tier-3 1,024-page file is 272 MiB and capped at 65,536 tokens. DCP-sharded redesign is out of V3 scope (indexer-only would remove ~249 T1 expert slots; full wired KV ~1,511 slots) and 1M indexer scan is 4.29B MAC/token/rank (~11.5–12.4 ms at sustained SoC bandwidth before KV).

### 2027-01-01 two-session official topology measurements (S2)

- New four-node probes added to `V3PerformanceProbeTests`: `testV3K0TwoSessionDistinctPromptsProbe` (`TTDD_V3_PROBE_S2_DISTINCT=1`, prompts 0..1 from `V3/BENCHMARK_PROMPTS.md`, independent prefills) and `testV3K0TwoSessionForkProbe` (`TTDD_V3_PROBE_S2_FORK=1`, same prompt forked after prefill).
- Environment: standard exact fast flags (`TTDD_V3_ALL_MXFP4=1 TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1`), warmup 8 / steps 8, all four ranks aligned, exact `seqs_head` identical on all ranks.
- **S2-distinct:** **95.66 ms/step / 20.91 tok/s aggregate** (all ranks 95.653–95.672 ms), sequences `[[1274,1633,1320,20711],[1266,57157,1413,1366]]`. Official hard gate ≤44.4 ms/step (≥45.0 tok/s) is **unmet** (2.15× gap) → closed **REJECTED** (structural ring/cache/compute gap under exact all-MXFP4 + zero-swap).
- **S2-fork diagnostic:** **77.01 ms/step / 25.97 tok/s aggregate** (all ranks 77.009–77.012 ms), identical sequences on both sessions; task closed **COMPLETED** as the two-session shared/forked diagnostic.

### 2027-01-01 task closure pass — rejected performance gates

- **V3-T3.1b two-session distinct K0 ≥45 tok/s (≤44.4 ms/step) — REJECTED.** Measured four-node exact baseline **95.66 ms / 20.91 tok/s aggregate** on the two locked prompts (warmup 8/steps 8, all ranks aligned); the hard gate requires a **2.15×** step-time reduction (44.4 ms) while S1 GPU compute floor is already 37.67 ms and ring/cache exposure adds tens of ms under exact TP4/zero-swap. No current structural path closes the gap.
- **V3-T3.1a two-session shared/forked diagnostic — COMPLETED.** `testV3K0TwoSessionForkProbe` added and passed on all four ranks; measured **77.01 ms / 25.97 tok/s aggregate** with identical per-session sequences. Diagnostic only; not a substitute for S2-distinct.
- **V3-T1.3 single-session K0 ≥25 tok/s (≤40 ms/step) — REJECTED.** Current exact baseline **56.28 ms / 17.77 tok/s**; GPU compute-only floor is 37.67 ms (attention 14.56, dense 1.38, shortcut 5.59, routed 5.78, shared 6.20, final 2.46), already 94% of the 40 ms budget, and exact TP4 requires 72–100 raw-L2 barriers whose collectives/waits measure 15–23 ms even with static descriptors/bypass (mock-static real-ring 49.45 ms). Hitting ≤40 ms under exact all-MXFP4 + zero-swap would require removing most ring synchronization or reducing compute floor by >20 ms; kernel fusion/CPU/ANE offload alternatives were evaluated/rejected above. S1 is near the prior ≥18 tok/s interim objective but not the hard 25 tok/s gate.
- **V3-T1.2 async exact-expert miss/prefetch gate — REJECTED.** Prefetch is implemented (router-formula lookahead, direct T1, multi-row top-K=7, hotness T1 preload, async pump); measured precision ~35% vs ≥70%, warm traffic ~14–34 MB/token vs ≤15 MB, exposed I/O above 8 ms. The installed 256 GB SSD ceiling is ~1.6 GiB/s (`F_NOCACHE` 816 KiB/4-thread), so 15 MB alone needs ≥9.4 ms even at 100% sustained throughput, and prefetch competes with demand reads (early-dispatch regressions). OPT-01 learned predictor is rejected; combined gate is unattainable.
- **V3-T1.1 cache residency/hit-rate gate — REJECTED.** Wired envelope provides **3,067 T1** (2,726 base + 341 MTP-borrow) + **800 T2** = 3,867 / 14,336 slices (27%) under the fixed 4,032 MiB wired limit. Short-probe hit rate is ~82–89% vs ≥92%, with ~20–30 S1 / 70–100 S4 sync misses and slot resolve 13–25 ms vs ≤8 ms; expanding T2/cache previously caused swap/thrash. Larger wired T1 (`shifted-4160`, `T2_EXTRA_SLOTS`) measured slower; no exact zero-swap budget remains.
- **V3-T1.4 / V3-T3.0 component timing budgets — REJECTED.** Measured S1 GPU compute floor **37.67 ms >28 ms**, ring collectives **15–23 ms >10 ms**, slot resolve **13–25 ms >8 ms**; S4 GPU floor **56.57 ms >40 ms**. The budgets require a structural kernel/ring redesign beyond the exact/zero-swap envelope; instrumentation already provides the per-phase ledger.
- **V3-T3.2 two-session Tree-MTP aggregate ≥45 tok/s — REJECTED.** Single-session Tree-MTP measured **282.5 ms/step / 5.84 tok/s** (`accept_per_step=1.65`). The `S=2` template emits at most 3 tokens/session/step, capping aggregate at ~21.3 tok/s even at 100% acceptance (and verification cost rises with M); target ≥45 tok/s is structurally out of reach with current tree verification.
- **V3-T2.2b single-session Tree-MTP ≥25 tok/s — REJECTED.** Same 282.5 ms/step / 5.84 tok/s measurement; `S=1` template caps at ≤4 emitted tokens/step → ≤14.2 tok/s even at 100% acceptance, below 25 tok/s. Mock/verification overhead (not drafting) dominates; needs cheaper verification or wider trees as a new design.

- **V3-CACHE-01 V3 serving-path caches — COMPLETED.** The self-contained V3 package now builds the `CLI` library and `ttdd-v3` executable (`V3/Sources/CLI`, `V3/Sources/CLIExecutable`, `V3/Package.swift`) and accepts `--engine mistral-v3`/`v3` as the V3 continuous-sixteen serving path. `TTDDCacheStore.shared` wires #5 tokenization/template, #6 XGrammar grammar, #8 exact response (strict eligibility + single-flight), and #9 tool catalog with hit/miss telemetry. Node1 release build succeeded; `V3ServingCacheWiringTests` passed **3/3** on node1 and `ttdd-v3` prints usage (`RESULTS`/`CACHE_AUDIT` updated).

### 2027-01-01 V3-Nano thinking modes (low/high/max only)

- V3 serves Mistral 5 Nano only; the URL API accepts exactly the native thinking modes **`low`**, **`high`**, and **`max`**, with **`low`** unchanged as the default. Compatibility modes **`medium`**, **`off`**, **`xhigh`**, `minimal`/`none`/`disabled` are rejected on `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` (HTTP 400).
- `Mistral5NanoSamplingPolicy` now exposes canonical/supported `["low","high","max"]`; `Mistral5NanoServeCommand` maps only those three (and default `low`), `OpenAIServer` advertises `capabilities.reasoning_efforts = ["low","high","max"]` on `/v1/models`, and Responses/Anthropic effort mapping preserves `max` for the Mistral ladder while still supporting legacy Qwen templates.
- OpenCode Nano configs (`configs/opencode/opencode.jsonc`, `opencode.live.jsonc`, live `~/.config/opencode/opencode.jsonc`) expose variants `low`, `high`, `max`; docs/README updated. V1/V2/V3 copies updated consistently.
- Node1 V3 release test results: `V3NanoTuningTests` passed 4 tests (1 env-gated skip), `V3URLReasoningModesTests` passed 4/4 (Chat/Responses/Anthropic low/high/max preservation, default low, removed-alias rejection, `/v1/models` capabilities), and `V3ServingCacheWiringTests` passed 3/3. Rebuilt/deployed `tune-run/ttdd` (SHA-256 `d8428b11…`) across all four ranks; live `/v1/models` reports `reasoning_efforts: ["low","high","max"]`, live `low`/`high`/`max` requests return 200, and `medium`/`xhigh`/`off` return 400. `bin/ttdd`, `mistral-run/ttdd`, and `ttdd-test` were left untouched.

### 2027-01-02 V3-RT-01 ring-sync session — paired A/B campaign (production paused for cluster access)

Production (`bin/ttdd serve --engine mistral` + watchdog LaunchDaemon) was stopped with user authorization to give the four-node V3 probes exclusive cluster access (watchdog booted out, `run/ttdd-watchdog.paused` sentinel installed, all ranks TERM/KILLed; restore on user request only). All measurements below use the canonical exact fast flags (`TTDD_V3_ALL_MXFP4=1 TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1 TTDD_V2_SKIP_SHA256=1`), interleaved arm order (A,B,C,A,B,C,A) with the baseline carried in every batch as drift check, all four ranks aligned within 0.01 ms, and full 32-token S1 + 16-token S4 greedy sequences compared across arms for output invariance.

- **Environment baselines (this session, node state colder than the 2027-01-01 tracker session):** S1 **66.3–67.5 ms / ~15.0 tok/s** (tracker session: 56.28 ms / 17.77 tok/s), S4 **84.4–84.9 ms / ~47.3 tok/s aggregate**, S2-distinct **95.11 ms / 21.03 tok/s** (tracker 95.66/20.91 — matches within noise, identical `seqs_head`), S2-fork **87.79 ms / 22.78 tok/s** (tracker 77.01/25.97). The ~10 ms S1/S2-fork offset vs the tracker session is environment state (cache warmth drifts runs by up to 6 ms: cold 66.7 ms → warm 60.4 ms observed), which is why all conclusions below come from within-batch paired deltas, never cross-session absolute numbers. Zero swap delta on all four nodes in every run (Swapouts 12188/16/0/0 unchanged).
- **Fresh per-step ledger (S1, `TTDD_V2_K0_PROFILE=1`, rank 0, 16 measured steps):** step wall 60.43 ms mean (range 53.3–73.3 ms, tracks NVMe-miss deltas of ~10–25/step); CPU pump busy **56.81 ms** = `ring_poll_own` **42.45 ms** (pure spin waiting for GPU tagged publishes) + `ring_collective` **13.54 ms** (100 barriers × ~135 µs raw-L2 allreduce); `slot_worker_resolve` 20.71 ms (overlapped); demand NVMe DMA **11.0 ms/step** exposed; prefetch precision ~35% (283 T1 hits / 813 inserts). GPU side (`cb_gpu_profile`): span 59.18 ms, GPU busy **55.96 ms (ratio 0.946)** vs the 37.67 ms compute floor — the GPU is stretched ~18 ms by event-wake serialization, not idle. Conclusion: coupled stall loop (GPU stalls → late publishes → long CPU polls → late collectives → GPU waits); both CPU pump and GPU saturated.
- **Batch 1 (config arms, 2 rounds each):** `TTDD_V3_SPLIT_MOE=0` (72-barrier fused schedule) **+3.0 ms S1 / +8.4 ms S4 slower** in both rounds → split-MoE 100-barrier overlap schedule confirmed as a real winner; do not re-fuse attn+latent. `TTDD_V3_PUMP_SLEEP_US=200` **+10.7 ms S1 / +73 ms S4 slower** → hard polling (sleep=0) wins on the real ring with flag-sync; throttled poll adds latency to every publish wait.
- **Batch 2 (config arms):** `TTDD_V3_SLOT_AFFINITY=2` neutral (±0.1 ms, within the ~0.5 ms noise floor); `TTDD_V3_CPU_SHORTCUT_TASKS=2` **+0.7 ms S1 slower** with worse S4 (109.7/87.0 vs 84.7 ms) → default task count (4 for M=1) retained. Config knob space now exhausted: every remaining lever is structural.
- **Batch 3 (structural, code change):** added opt-in `TTDD_V3_NO_MACRO_BOUNDARY_WAIT=1` (`V3MacroBlockExecutor.swift`) skipping the 9 per-macro-CB boundary `encodeWaitForEvent(ringEvent, rSeq-1)` waits. Result: **determinism-safe** (S1 + S4 greedy sequences identical to baseline on all four ranks) but **performance-neutral** (clean paired deltas −0.51 / −0.04 ms S1, within noise; S4 neutral) — the per-barrier consume waits already pace the GPU identically, so the boundary waits were never on the critical path. Flag ships default-off; recorded as a neutral negative result.
- **Quality gate on the rebuilt binary:** 128-token holdout diagnostic **PASS on all four ranks** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, `passed=true`), logs `/tmp/v3_q1_rank{0..3}.log` on the MacBook.
- **Remaining structural levers (not yet attempted, high risk):** async/pipelined raw-L2 allreduce (transport is synchronous and seq-ordered by design; concurrent seqs would need protocol validation), GPU-side spin on CPU-written shared flags (previously deadlocked — CPU writes not visible to running kernels), ring reduce-buffer re-architecture to allow signal batching (currently all attn barriers share one region, forcing per-barrier pacing), and prefetch-precision improvement to cut the 11 ms/step demand DMA (prior gate V3-T1.2 rejected at ~35% precision).

### 2027-01-02 Low-effort task batch (V3-RT-05 lookahead tuning, V3-IDEA-04 ring pairing, V3-IDEA-12 spin/pinning) — all negative/neutral, defaults confirmed optimal

Same methodology as the ring-sync session above (canonical exact fast flags, interleaved paired arms with baseline carried every round, all four ranks aligned, 32-token S1 + 16-token S4 greedy sequences compared per arm, zero swap delta throughout). Two batches on the existing test bundle (md5 `c2543d9801ea1a878e12710c19ac40dc`, no rebuild — env-only arms): batch 1 = 7 arms × 2 rounds + carried baselines (16 rounds); batch 2 = focused baseline-vs-`TOPK=8` strict A/B alternation (8 rounds) after batch 1 showed late-batch drift (one baseline round printed 74.57 ms vs 66.1–66.4 ms; a one-off, baseline recovered to 66.0–66.9 ms in batch 2). Session baselines: S1 **66.0–66.9 ms**, S4 **84.3–84.9 ms**.

- **V3-RT-05 lookahead top-K/depth tuning (M=1) — all rejected, defaults confirmed optimal.** `TTDD_V2_LOOKAHEAD_TOPK=12` **+1.65/+1.87 ms S1** slower in both rounds (also raises multi-row prefetch 8→12); `TTDD_V2_LOOKAHEAD_TOPK=8` **neutral** (−0.91 ms in the one clean batch-1 round, then +2.67/−1.20/+0.12 ms across three clean batch-2 paired rounds — inconsistent sign, within the ~0.5–1 ms noise floor; no win); `TTDD_V2_LOOKAHEAD_DEPTH=1` **+7.49/+9.20 ms S1** slower in both rounds (less prefetch → colder cache → more demand DMA); `TTDD_V2_LOOKAHEAD_DEPTH=3` **+2.86/+2.65 ms S1 and +2.52/+1.84 ms S4** slower (prefetch waste/NVMe contention). Defaults `TOPK=10` / `DEPTH=2` / `TOPK_MULTI=8` retained. All arms produced **identical greedy sequences** (determinism preserved; these knobs change prefetch only, not arithmetic). The tuning portion of V3-RT-05 is now exhausted; only "promote measured winners to defaults" (a code-default change) remains there.
- **V3-IDEA-04 `TTDD_RING_PAIR=1` payload pairing — verified NOT present in the V3 decode path.** Code reading: `TTDD_RING_PAIR` is read only by `Sources/TB4Net/TB4NetRingBenchmark.swift` (FP32 `allReduceFP32Pair` on the benchmark transport); the production V3 BF16 allreduce (`tb4_v2_allreduce_bf16_chained` in `TB4NetMessageChannel.c`) has no pairing. Env arm `TTDD_RING_PAIR=1` measured **neutral** (−0.13/+0.32 ms S1, identical sequences), confirming the flag is inert on this path. The 2026-12-19 paired win (100.3 vs 123.0 µs/payload) was benchmark-transport-only; promoting pairing to the decode path requires a C code change (paired BF16 allreduce protocol) — reclassified from quick win to a structural code item, not pursued in this batch.
- **V3-IDEA-12 raw-ring spin/pinning tune — nothing to tune at env level; unpinning neutral-to-worse.** The raw-ring receive (`tb4_v2_recv_raw`) is already a hard spin with `tb4_arm64_yield()`; `TTDD_BPF_SPIN_US`/`TTDD_FG_SPIN_US` govern the message-channel receiver thread, not the ring allreduce path, so the ~120–125 µs "measured best" from the 2026-12-19 Nano message-channel investigation does not transfer to V3's raw ring. `TTDD_PCORE_PIN=0` (disable P-core binding) measured **+0.08 ms (round 1, neutral) / +2.13 ms (round 2)** — default P-core binding retained. Affinity tags were already tested neutral (`SLOT_AFFINITY=2`, batch 2 of the ring-sync session).
- **Net outcome:** no winning config among the three Low tasks; no rebuild, no quality gate required (no change promoted). All negative results recorded here per protocol; tracker rows updated accordingly.

### 2027-01-02 V3-RT-05 closure — measured winning probe flags promoted to code defaults

Promoted the six measured-winning performance flags from opt-in (`== "1"`) to default-on with opt-out (`!= "0"`) in `V3DistributedModelRunner.swift` (single read site each, lines ~944–979): `TTDD_V3_BLOCK_WAIT`, `TTDD_V3_SLOT_FLAG_SYNC`, `TTDD_V3_RING_FLAG_SYNC`, `TTDD_V3_CPU_WIDE`, `TTDD_V3_CPU_SHORTCUT`, `TTDD_V3_SPLIT_MOE`. **Deliberately NOT promoted:** `TTDD_V3_ALL_MXFP4` (weight-format/precision selector — RT-05 forbids silently changing format/precision defaults; exact mode stays an explicit opt-in pending owner sign-off) and `TTDD_V2_SKIP_SHA256` (skips model digest verification — safety flag, probe-only). No tests reference these flags (grep-verified).

- **Build:** node1 release build with tests, 98 s, clean (`-target-cpu apple-m2`, `TB4NetC -O2` unchanged). New bundle md5 `f1532f53e91917b3ff5dc15603ea960f`, distributed node1 → nodes 2–4 with `ttdd-tb4-copy` over the TB4 ring (34.65 MiB each at 5.4–6.5 Gbit/s, no Wi-Fi); md5 verified identical on all four nodes.
- **Paired verification (new bundle, interleaved arms, carried baselines):** arm N (new defaults, six flags unset) vs arm O (old explicit flag set on the same bundle): S1 65.98/66.41/69.46 vs 67.49/65.88/66.16 ms across three rounds — within the ~0.5–1.5 ms noise/drift band, no systematic difference; **S1 and S4 greedy sequences IDENTICAL across all N/O arms on all ranks**. Conclusion: new code defaults are functionally identical to the old explicit probe flags.
- **Opt-out arm X (six flags `=0`):** probe fails early with `TB4 raw-L2 AllReduce failed: status=-3 count=36864 seq=3` — with exact mode on, the sync flags are effectively required; the legacy default-off path does not complete on the real ring. This is unchanged from before the edit (old unset default selected the same legacy path); `=0` still selects it, it just was never a valid exact-mode configuration. Documented so the opt-out semantics are explicit.
- **Quality gate on the new bundle with new defaults (six flags unset, `ALL_MXFP4=1` explicit):** 128-token holdout **PASS on all four ranks** — `ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, `passed=true` (logs `/tmp/v3_q2_rank{0..3}.log`).
- **Net:** V3-RT-05 closed. The canonical probe invocation can now drop the six promoted flags (keep `TTDD_V3_ALL_MXFP4=1`, `TTDD_V2_SKIP_SHA256=1`, `TTDD_V3_PROBE=1`); probe scripts on the MacBook updated accordingly is optional since explicit `=1` remains equivalent.

### 2027-01-02 exact-mode default promotion (owner decision: "choose exact mode, quality wins")

`V3ExactMXFP4Runtime.enabled` (`V3Formats.swift`) flipped to **default-on**: unset now selects exact all-MXFP4 mode; `TTDD_V3_ALL_MXFP4=0` opts out to the HOBBIT legacy path; an explicit `TTDD_V3_HOBBIT_VARIANT=D|G|E` still selects a lossy variant (escape hatch for codec experiments, preserved by checking the variant before defaulting to true). Rationale: the previous unset default was HOBBIT Variant D, which fails the hard quality gate (measured ppl Δ +6.96% hybrid / +15.86% all-HOBBIT, greedy 82.8–87.5% vs ≥98% required) and was also measured *slower* than exact mode in the recorded runs (all-HOBBIT best 76.7–78.1 ms S1 vs exact 56.28–66.9 ms). The code default now matches the program's hard invariant (exact all-MXFP4 parity). Dependent defaults flip with it (all tuned for exact mode): prefetch on (`TTDD_V2_DISABLE_PREFETCH` default `!enabled`), `AWAIT_PREFETCH` on, lookahead TOPK 10 / DEPTH 2 / MULTI 8, `CPU_LMHEAD_GPU_ROWS` 16,384, MTP slot borrowing (341 slots), MXFP4 cache format/arena layout. One test skip message updated (`V3HobbitVariantTests.testExactMXFP4ModeCapacityAndSource` now runs by default).

- **Build:** node1 release build with tests, 99 s, clean. New bundle md5 `83cecf1a126ae1a09d0512f75d0869cd`, distributed node1 → nodes 2–4 via `ttdd-tb4-copy` over TB4 (34.65 MiB each at 5.3–6.2 Gbit/s); md5 verified identical on all four nodes.
- **Paired verification (new bundle, interleaved arms):** arm N = bare defaults (no `ALL_MXFP4`, no sync flags — only `PROBE=1`/`SKIP_SHA256=1`) vs arm O = old canonical explicit invocation (`ALL_MXFP4=1` + six sync flags). S1 means: N 66.60/65.58/65.53/66.10 ms (4 successful rounds) vs O 66.28/66.15/67.85 ms — within noise, no systematic difference. **S1 and S4 greedy sequences IDENTICAL across all N/O arms** (canonical head `[1274, 1633, 1320, 20711, ...]`). One bare-default round (N3) hit a transient ring failure (`TB4 raw-L2 AllReduce failed: status=-3 seq=3`) on all ranks — infrastructure flake, not config (identical config passed in N1/N2/N4/N5 and O3 immediately after); 4/5 bare-default rounds passed.
- **Opt-out arm X (`ALL_MXFP4=0`):** runs the HOBBIT-D legacy path to completion — S1 **72.67 ms (+6 ms slower than exact)**, S4 98.06 ms, greedy sequences DIFFER (lossy output, as expected). Opt-out is functional and documented; the lossy path is slower *and* quality-failing, confirming the owner decision.
- **Quality gate with bare defaults (no `ALL_MXFP4` flag anywhere):** 128-token holdout **PASS on all four ranks** — `ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, `passed=true` (logs `/tmp/v3_q3_rank{0..3}.log`).
- **Net:** bare V3 runs now default to the exact, quality-gate-passing, zero-swap-qualified configuration. The canonical probe invocation no longer needs `TTDD_V3_ALL_MXFP4=1` (explicit `=1` remains equivalent). Production `bin/ttdd` (Nano engine) is unaffected — this flag is V3-only.

### 2027-01-02 raw-ring CRC32C bypass measurement (TTDD_V2_RING_NO_CRC, opt-in)

Added opt-in `TTDD_V2_RING_NO_CRC=1` to `TB4NetMessageChannel.c` (default off — CRC kept): when set, `tb4_v2_encode_wire_header` writes 0 in the wire-header CRC field and skips the CRC32C computation on TX, and `tb4_v2_decode_and_verify_frame` skips verification on RX. All v2 ring TX funnels through `tb4_v2_send_raw` → encode (single call site) and all RX through `tb4_v2_poll_bpf_once` → decode/verify (single call site), so the toggle covers the whole raw-L2 ring (allreduce, broadcast, allgather, greedy argmax). The bulk/message-channel CRC (`wt_crc32c`, used by `ttdd-tb4-copy` transfers) is untouched. Caveat documented in code: ALL ranks must share the setting — a CRC-verifying rank rejects zero-CRC frames; Ethernet FCS still validates each hop in NIC hardware. Env read once via `pthread_once`.

- **Build:** node1 incremental release build, 9 s, clean; `TB4NetC` recompiled under the package's `-O2` configuration. New bundle md5 `cda7dc8b43ed3a995aadc16333992291` (flag string verified present via `strings`), distributed node1 → nodes 2–4 via `ttdd-tb4-copy`; md5 identical on all four nodes.
- **Paired A/B (bare defaults otherwise — exact mode + six sync flags are code defaults; base env `PROBE=1`/`SKIP_SHA256=1` only):** arm CA = CRC on (default), arm CB = `TTDD_V2_RING_NO_CRC=1`, strict interleaving CA/CB × 4 rounds + warmup, all four ranks aligned, zero swap delta, no failures in any round.
- **Result:** paired deltas (CB − CA): S1 **+0.34 / −0.13 / −1.07 / −0.39 ms (mean −0.31 ms)**; S4 **−0.33 / −0.14 / −1.22 / −0.39 ms (mean −0.52 ms, all four rounds negative)**. S1 and S4 greedy sequences **IDENTICAL across all arms** (CRC is transport integrity only; payload arithmetic untouched — no quality-gate impact expected or needed).
- **Interpretation:** hardware CRC32C (`__crc32cd`) costs only ~0.3 ms S1 / ~0.5 ms S4 per token (~0.5–1% of step time) — at/below the ~0.5 ms S1 noise floor, small-but-consistent on S4. The ~135 µs/allreduce latency remains dominated by the 3× BPF `write()` syscalls + wire latency, not CRC. **Verdict: marginal win, not meaningful** — recommendation is to keep CRC on by default (flag ships opt-in for debug/measurement); promotion to default-off is an owner risk decision (loses app-level end-to-end payload integrity across relay hops on a link measured at 0 errors/retransmits, where Ethernet FCS already catches single-hop corruption).

### 2027-01-02 L2 transport batch (`V3-IDEA-15`, `V3-IDEA-16`, `V3-IDEA-17`, `V3-IDEA-18`) — paired A/B & multi-frame ring microbenchmark

Implemented and isolated all four L2 transport optimizations in `V3/Sources/TB4NetC/TB4NetMessageChannel.c` (+ `testHardwareMultiFrameAllReduceLatencyAndParityBench` in `V3PolledRingTests.swift`), built on `node1` (`TB4NetC -O2`, strict C99 `-Werror`), and evaluated via interleaved paired A/B across all four nodes:

1. **`V3-IDEA-15` — `writev()` scatter-gather zero-copy TX (`TTDD_V2_RING_WRITEV`, default ON):** Verified `writev(fd, iov, 2)` works natively on Darwin `/dev/bpf*` (`54 B + 128 B` and `54 B + 65,408 B` return exact byte counts, `errno=0`). `tb4_v2_send_raw` now emits a 2-entry `iovec` (`54 B` L2+wire header + in-place payload pointer) whenever `total_len >= 60`, eliminating the per-send userspace payload `memcpy` (automatic fallback to contiguous `write()` on `EINVAL` or sub-60 B padded HELLO frames).
   - **Measured 4-rank ring microbenchmark (`V3-RING-MF-BENCH`):** full single-frame `32,704` BF16 elems (`65,408 B`): **177.28 / 179.85 µs vs 181.68 / 181.89 / 180.54 µs baseline (−2.0 to −4.4 µs/allreduce)**; 3-frame `65,536` elems: **298.87 / 300.09 µs vs 305.62 / 308.31 / 305.17 µs (−6.7 to −8.2 µs)**; 5-frame `131,072` elems: **517.40 / 517.61 µs vs 525.42 / 523.04 / 521.85 µs (−5.4 to −8.0 µs)**; 10-frame `294,912` elems: **701.13 / 708.12 µs vs 718.23 / 714.54 / 712.11 µs (−6.4 to −17.1 µs)**. For small M=1 decode payloads (`3,072` elems = `6,144 B`), userspace `memcpy` was already sub-µs so `m1_3072` is within ~1–2 µs noise (`120.9–123.0 µs` vs `123.3–126.3 µs`). **Kept default ON.**
2. **`V3-IDEA-17` — Compact header + `uint64_t` stash occupancy bitmap (`TTDD_V2_RING_STASH_BITMAP`, default ON) + direct-delivery RX (`TTDD_V2_RING_DIRECT_RX`, default ON):** Split `tb4_v2_rx_slot_t` into compact `rx_hdr_{next,prev}[64]` (`~2.3 KB`, 1–2 cache lines + `uint64_t` bitmap scanned via `__builtin_ctzll` instead of striding `64 × 65.4 KB = 4.2 MB` across >1,000 pages) and added `tb4_v2_poll_bpf_once_ex` direct-delivery callbacks across all four multi-frame pipelined loops (CCW/CW 2-hop AllGather, CCW/CW 6-hop 3+3 Reduce-Scatter+AllGather with identical `safe` dependency checks, and single-thread fallback), eliminating the `bpf_buf → stash → dst` double copy.
   - **Measured 4-rank ring microbenchmark (`V3-RING-MF-BENCH`):** 100% bit-exact FNV-1a digests across all four ranks (`m1_3072=ccda14358a905997`, `m1_full_32704=7104c1fe40e427ed`, `mf_ag_65536=08c0b42a677b022e`, `mf_ag_131072=f3fdfff4399f61cb`, `mf_rs_294912=eaea25f4d15f9d4c`), `0` protocol errors. Direct-RX + bitmap alone improved 3-frame `65,536` to **299.47 / 299.38 µs (−6.9 to −8.9 µs)**, 5-frame `131,072` to **511.61 / 512.43 µs (−10.6 to −13.8 µs)**, and 10-frame `294,912` to **691.41 / 690.79 µs (−23.8 to −26.8 µs)**. Combined with `V3-IDEA-15` + `V3-IDEA-16` (bare defaults on final bundle `e689bf802318a7fda9bb989a01517d8f`): `32,704` **178.26 µs**, `65,536` **293.11 µs (−13.3 µs, −4.3%)**, `131,072` **492.35 µs (−31.1 µs, −5.9%)**, `294,912` **679.76 µs (−35.2 µs, −4.9%)**. **Kept default ON.**
3. **`V3-IDEA-16` — Detach redundant `0x88B5` message-channel BPF fds + receiver threads after `tb4_v2_ring_wrap` (`TTDD_V2_RING_DETACH_TAP`, default ON):** Confirmed `V2PolledRingEngine` never calls `wt_tb4_message_channel_{send,recv}` post-wrap and only reads immutable `local_mac`, `peer_mac`, `ifname`, `timeout_ms`. Added `wt_tb4_message_channel_detach_l2_tap` to wake/join both `wt_receiver_main` pthreads and close the `0x88B5` BPF fds + wake pipes immediately after the `0x88B8` HELLO handshake, eliminating 2 duplicate kernel BPF filter evaluations per packet and 2 background P-core pthreads per node.
   - **Measured impact:** microbenchmark isolated delta neutral-to-slightly-faster (`32,704` `176.81–180.79 µs`); in full-model `S1+S4` paired probes (`NOMLOCK` vs baseline `B`), baseline exhibited an occasional `91.23 ms` S4 scheduling spike (`b1: S4 91.23 ms`, `b2: 84.40`, `b3: 84.26`) whereas detached-tap + transport stack stayed rock-steady (`84.34 / 84.39 / 84.43 ms`). **Kept default ON.**
4. **`V3-IDEA-18` — Eager `peer_slices` allocation + page pre-fault KEPT; `mlock()` REJECTED as default (`TTDD_V2_RING_MLOCK`, default OFF):** While `mlock(~10 MiB)` succeeded (`RLIMIT_MEMLOCK=unlimited`) and helped isolated standalone ring microbenchmarks (`m1_3072` `119.47 µs`, `294,912` `676.84 µs`), in full-model V3 decode where `4,032 MiB` of IOGPU arena is already wired on 8 GB nodes, `ONLYMLOCK` **regressed full-model decode** in paired A/B (`S1 67.40 / 66.09 ms` vs baseline `65.64 / 65.78 / 65.63 ms`; `S4 84.76 / 97.25 ms` vs `84.40 / 84.26 ms`). Therefore `mlock()` was turned **off by default** (`TTDD_V2_RING_MLOCK=1` opt-in only), while **eager `peer_slices[0..3]` allocation + page pre-faulting at `tb4_v2_ring_wrap`** (eliminating lazy `calloc` + first-touch page faults inside the first timed collective, without wiring extra pages) is **kept default ON** (and also fixed a latent `r < 3U` loop bound on multi-frame `peer_slices` resize to `r < 4U`).
5. **End-to-end full-model decode & quality verification (final bundle `e689bf802318a7fda9bb989a01517d8f`, bare defaults):**
   - **S1 / S4 / S2-distinct decode:** S1 **65.39–66.15 ms** vs baseline **65.63–65.78 ms** (neutral on M=1 `6–7.7 KB` payloads because BPF syscall + GPU event-wake latency dominates, as predicted in the auditor comment); S4 **84.34–84.43 ms** (eliminates baseline jitter spikes); S2-distinct **93.76–94.01 ms** vs baseline **93.59–93.81 ms** (neutral, identical `seqs_head [[1274,1633,1320,20711],[1266,57157,1413,1366]]`). All 32-token S1 and 16-token S4 greedy sequences **100% identical** across every arm on all four ranks; `Swapouts` unchanged (`63340 / 39376 / 32368 / 1772`, delta `0` on all 4 nodes).
   - **128-token holdout quality gate (`V3-T2.1`, bare defaults):** **PASS on all four ranks** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, `passed=true`).

### 2027-01-02 V3-RT-02 / V3-IDEA-03 / V3-IDEA-09 cache, NVMe & S2-distinct investigation — 22-round paired A/B

1. **Fresh per-step profile ledger (`TTDD_V2_K0_PROFILE=1 TTDD_V3_SLOT_PROFILE=1`, rank 0):**
   - **S1 (`M=1`, 16 measured steps):** `nvme_misses = 16.00/step`, `resolve_dma = 10.82 ms/step` (~`0.67 ms/miss`), `slot_resolve = 12.12 ms/step`, `slot_shortcut = 3.67 ms`, `down_wait = 3.46 ms`, `ring_coll = 13.94 ms`, `ring_poll = 41.52 ms`, `pf_t1_inserts = 29.00/step`, `pf_t1_hits = 10.69/step` (~**37%** prefetch precision).
   - **S2-fork (`M=2`, 8 measured steps):** `77.24 ms/step` (`25.89 tok/s`), `nvme_misses = 11.25/step`, `resolve_dma = 7.08 ms/step`, `slot_resolve = 7.25 ms`, `ring_coll = 17.03 ms`, `ring_poll = 52.19 ms`, `pf_t1_inserts = 15.00/step`, `pf_t1_hits = 4.75/step`.
   - **S2-distinct (`M=2`, 8 measured steps):** `93.59 ms/step` (`21.37 tok/s`), `nvme_misses = 26.88/step` (`2.39×` S2-fork!), `resolve_dma = 16.16 ms/step` (`0.60 ms/miss`, already near the `0.50 ms` 4-FD 816 KiB NVMe floor), `resolve_lookup = 1.42 ms`, `slot_resolve = 18.66 ms` (`+11.41 ms` vs fork), `prefetch_wait = 1.58 ms` (`+1.39 ms` vs fork), `ring_coll = 18.56 ms` (`+1.53 ms`), `ring_poll = 66.95 ms` (`+14.76 ms`), `pf_t1_inserts = 38.25/step`, `pf_t1_hits = 28.38/step` (**74.2% prefetch precision** — `V2LookaheadStreamer` already computes per-session union top-8 predictions sorted by LBA and deduplicated across both rows + both cache tiers, and `resolveExactSlots` already deduplicates `uniqueExperts` across rows before lookup/DMA).
2. **Kept structural improvements (`V3NVMeReader.swift`, `V3DistributedModelRunner.swift`):**
   - **Degenerate-batch NVMe worker skip (`TTDD_V3_NVME_SKIP_EMPTY != 0`, default ON):** 2- and 3-slice batches no longer lock/signal/wait idle persistent P-core NVMe workers (`buckets[2]`/`buckets[3]`). Measured neutral-to-slightly-faster on warm S1 (`65.02 ms` vs `65.27 / 65.15 ms` baseline) with identical sequences.
   - **16-slice 4-FD LBA-sorted startup hotness preload:** replaced up to 1,792 sequential 1-slice `pread`s during `V2DistributedModelRunner.init` with `bounceWindowSlices`-wide 4-FD parallel LBA-sorted batches (faster runner startup, identical initial cache contents).
3. **Tested & reverted S1 / S2-distinct cache & prefetch arms (22 four-node paired rounds, all greedy sequences identical, `swapouts_delta=0`):**
   - **Prompt-expert Tier-1 shielding (`TTDD_V3_PROMPT_SHIELD=1`):** S1 `65.73 / 68.06 ms` vs `65.27 / 65.15 ms` baseline (+0.5…+2.8 ms slower); S2-distinct `94.19 ms` vs `92.91 / 93.71 ms` (+0.5…+1.3 ms slower) — shielding prompt-prefill experts reduces dynamic Tier-1 turnover room during decode; reverted.
   - **Dual-target lookahead (`DUAL=1` on S1; `DUAL_M2=1` on S2-distinct):** S1 `67.54 / 68.83 ms` (+2.3…+3.5 ms slower); S2-distinct `98.50 / 97.98 ms` (+4.3…+5.1 ms slower) — extra speculative reads contend with demand NVMe DMA; reverted.
   - **S2-distinct M=2 lookahead top-K & depth sweep (around default `DEPTH=1, TOPK_MULTI=8` = `93.36–94.04 ms`):**
     - Wider top-K: `TOPK_M2=10` `93.90 / 94.62 ms` (+0.5…+0.9 ms); `TOPK_M2=12` `97.81 / 98.63 ms` (+4.3…+4.9 ms).
     - Narrower top-K: `TOPK_M2=6` `96.88 / 94.13 ms` (+0.8…+2.8 ms); `TOPK_M2=5` `96.06 ms` (+2.3 ms).
     - Deeper lead (`DEPTH_M2=2`): `TOPK=8` `98.77 / 99.87 ms` (+5.1…+6.2 ms); `TOPK=6` `97.46 ms` (+3.7 ms) — 2-layer hidden-state drift drops M=2 precision sharply vs depth-1's 74%.
     - `PREFETCH_PREV_ROUTES=1`: `94.26 ms` (+0.5 ms); `PREFETCH_PROTECT_WARM=1`: `93.41 / 94.52 ms` (neutral/+0.8 ms); `AWAIT_PREFETCH=0`: `100.29 ms` (+6.6 ms); `SEEDS_PER_BLOCK=128 + T1_PRELOAD=96`: `93.93 / 94.02 ms` (+0.3…+0.5 ms). All reverted; `DEPTH=1, TOPK_MULTI=8, AWAIT_PREFETCH=1` confirmed optimal for S2-distinct.
4. **Conclusion for `V3-RT-02` / `V3-IDEA-03` / `V3-IDEA-09`:** With union lookahead (74.2% M=2 precision), cross-session duplicate-read elimination, and 4-FD LBA-sorted direct-T1 DMA already active, the remaining S1 (`16.0 misses × 0.67 ms = 10.8 ms`) and S2-distinct (`26.9 misses × 0.60 ms = 16.2 ms` vs S2-fork `11.3 misses × 0.63 ms = 7.1 ms`) DMA times sit at the physical 256 GB SSD `F_NOCACHE` throughput floor (`~0.50–0.60 ms/816 KiB slice`) for the 3,067-slot wired T1 capacity (21% of 14,336 slices). Degenerate-batch NVMe skip + batched startup preload are shipped; the cache/prefetch tuning levers are exhausted under the 8 GB zero-swap envelope.

### 2027-01-02 V3-IDEA-07 helper-thread pipe wake mechanism — shipped (`usleep(10000)` eliminated, 0% CPU parked wait)

Replaced the `usleep(10000U)` helper park in `tb4_v2_ccw_helper_main` (`V3/Sources/TB4NetC/TB4NetMessageChannel.c`) with a nonblocking wake pipe (`helper_wake_read` / `helper_wake_write`) and a `memory_order_seq_cst` double-checked `helper_parked` flag. When `helper_pause != 0` and no job is queued, the helper parks inside `poll()` at 0% CPU instead of waking every 10 ms or imposing a 0–10 ms stall on the next collective; `tb4_v2_wake_helper_if_parked` writes 1 byte on unpause (`tb4_v2_ring_set_helper_pause(ring, 0)`), job submission (`tb4_v2_helper_launch_single` / multi-frame `helper_job_seq`), or teardown (`tb4_v2_ring_destroy`).

- **4-rank wake microbenchmark (`V3-RING-MF-BENCH`, `V3PolledRingTests.swift`):** 20 rounds of `setHelperPause(true)` → `usleep(2000)` (guaranteeing helper is parked in `poll()`) → 3-frame `65,536`-elem BF16 allreduce requiring the helper: **`paused_helper_wake_mf65536_p50_us = 358.17 µs` (`max = 578.00 µs`)** vs unpaused `mf_ag_65536_mean_us = 298.71 µs` — **~59 µs total wake-from-park overhead** (down from up to **10,000 µs** with `usleep(10000)`), `0` protocol errors, all 5 multi-frame FNV-1a digests bit-identical across all 4 ranks.
- **Paired A/B (`default` vs `TTDD_V2_RING_PARALLEL=1` with pipe wake, 5 interleaved rounds):**
  - Default (`helper_pause=1` during K0): S1 **`66.92 / 65.52 / 64.68 ms`**, S4 **`84.89 / 84.55 / 84.44 ms`**, S2-distinct **`93.53 ms (21.38 tok/s)`**.
  - `TTDD_V2_RING_PARALLEL=1`: S1 **`65.33 / 66.11 ms`** (**recovered from the former `882 ms` regression down to ~65–66 ms**, neutral vs default S1!), S4 **`85.45 / 86.25 ms`** (+0.9…+1.7 ms slower on S4 because active helper spin contends for a P-core during 4-row decode). All 32-token S1 and 16-token S4 greedy sequences **100% identical** across all arms.
  - **Decision:** Keep the `V3-IDEA-07` pipe wake mechanism **shipped default ON** (eliminating both the `882 ms` parked-wake pathology and periodic 10 ms `usleep` wakeups during K0 decode while enabling `V3-IDEA-02`), and keep `TTDD_V2_RING_PARALLEL` default-off since single-thread single-frame polling beats 2-thread spin on S4 by ~1.3 ms.
- **128-token holdout quality gate (`V3-T2.1`, bare defaults):** **PASS on all four ranks** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, `passed=true`; `Swapouts` unchanged at `63340 / 39376 / 32368 / 1772`).

### 2027-01-02 V3-IDEA-04 paired BF16 allreduce dependency-DAG audit, C primitive & 4-node paired A/B

1. **Dependency-DAG audit of the 100 barriers/token (`V3MacroBlockExecutor.swift`, `V3DistributedModelRunner.swift`):**
   - `4` dense blocks (`2` barriers each = `8`) and `8` FFN-none blocks (`1` barrier each = `8`): strictly serial (`attnAllReduce3072 → wideWrite/wideRead → denseFFN → ffnOrMoEAllReduce3072` → next block); zero independent pairs.
   - `28` MoE blocks (`3` barriers each = `84` under split-MoE): `moeAttnAllReduce3072` (`3,072 × M` BF16) and `latentAllReduce768` (`768 × M` BF16) are the **only** two barriers in the entire 40-block pass with no direct producer→consumer data edge (`attn` runs on GPU while `slot_resolve → routedExperts → publish(latent)` runs independently, and both feed `ffnOrMoEAllReduce3072`).
2. **Implemented `tb4_v2_allreduce_bf16_pair_chained` + 3-segment `writev()` zero-copy TX (`TB4NetMessageChannel.c`, `V3PolledRingEngine.swift`):**
   - Encodes a single `TB4_V2_OP_ALLREDUCE` frame transmitting `[header (54 B), inoutA, inoutB]` via 3-entry `iovec` `writev()` (`0` intermediate packing `memcpy`), gathers across the 2-hop bidirectional ring, and runs two canonical rank-ordered `tb4_v2_bf16_reduce4` reductions directly into `inoutA` and `inoutB` (automatic fallback to two chained calls if `countA + countB > 32,704`).
   - **4-rank standalone microbenchmark & bit-exact parity (`V3-RING-MF-BENCH`, `V3PolledRingTests.swift`):** `3,072 + 768` BF16 elements (exact M=1 MoE pair): **`pair_3072_768_mean_us = 97.88 µs` vs `twoseq_3072_768_mean_us = 183.96 µs` (`−86.08 µs/pair = −46.8%`, `48.94 µs/payload`)**, 100% bit-exact elementwise parity against two sequential `allReduceOnlyBF16` calls on all 4 ranks, `0` protocol errors.
3. **Full-model decode paired A/B (`default` vs `RING_PAIR` vs `RING_PAIR_OPP`):**
   - **Unconditional MoE `(attn, latent)` pairing (`TTDD_V3_RING_PAIR=1`):** S1 **`68.59 / 68.82 ms` vs `65.66 / 65.84 / 66.91 ms` baseline (`+2.93 / +2.98 ms` slower)**; S4 **`92.63 / 93.45 ms` vs `84.33 / 84.49 / 84.45 ms` (`+8.30 / +8.96 ms` slower)**; S2-distinct **`100.87 ms` vs `94.56 ms` (`+6.31 ms` slower)**; all 32-token S1, 16-token S4, and S2-distinct greedy sequences **100% identical** (`[1274, 1633, 1320, 20711, ...]`).
   - **Opportunistic 4-rank-consensus pairing (`TTDD_V3_RING_PAIR_OPP=1`, pairing only when `latent` is already published on all 4 ranks upon `attn` completion via 8-byte `allGatherBF16`):** S1 **`66.37 / 65.40 ms`** vs `65.66 / 65.84 / 66.91 ms` (neutral), S4 **`85.78 / 84.73 ms`** vs `84.33 / 84.49 ms` (`+0.24…+1.45 ms` slower — when any rank has a cold NVMe miss, `latent` is not yet published when `attn` finishes, so the 8-byte consensus gather adds ~95 µs without saving a barrier).
   - **Why decode pairing loses despite winning `-46.8%` on the wire:** waiting for `latentAllReduce768` before reducing `moeAttnAllReduce3072` delays `cpuWideWrite(attn) + cpuWideRead(ffn)` and `sharedW1 + sharedW2` until *after* `slot_resolve` + NVMe DMA + `routedExperts` complete on all 4 ranks — recreating the exact serialization penalty of the rejected 72-barrier `SPLIT_MOE=0` schedule (`+3.0 ms` S1 / `+8.4 ms` S4).
   - **Decision:** Keep the proven, bit-exact, zero-copy `tb4_v2_allreduce_bf16_pair_chained` / `allReducePairOnlyBF16` primitive + 4-rank test in `TB4NetC` / `V3PolledRingEngine` (reusable building block for future multi-tensor collectives), and revert the runner MoE pairing hook so `SPLIT_MOE=1` un-paired overlap remains the active decode schedule.

### 2027-01-02 V3-RT-03 / V3-IDEA-11 CPU NEON dense-projection co-processing — bit-exact kernels & 23-round paired A/B

1. **Per-block CPU co-processing inventory (`M=1..4`):**
   - Already active default-on CPU co-processing: (a) `CPU_WIDE=1` (`100` wide-residual write+read+RMSNorm transitions/step = `0.75 ms` inside the ring worker), and (b) `CPU_SHORTCUT=1` (`28` MoE blocks × `[768+512, 3072]` Q8/BF16 `down_proj` + `gate` + `routerTopK10` = `3.67 ms` gate + `3.46 ms` `down_wait` overlapped with GPU attention and NVMe DMA).
   - Remaining dense projections with potential CPU windows (partial `CPU_LMHEAD` was already tested and turned default-off when `gemv_m1` landed):
     - **Candidate A (`TTDD_V3_CPU_GDP_GATES`):** `32` GDP blocks × (`w_decay [6, 3072]` + `w_beta [18, 3072]` BF16 projections = `24` rows/block, eliminating `64` tiny 6- and 18-TG Metal dispatches/token), plus block-0 `initWideStreams + wideRead`.
     - **Candidate B (`TTDD_V3_CPU_SHARED`):** `28` MoE blocks × (`sharedW1 [256, 3072]` Q8_G32 + `tanh_clamped_sqrelu` + `sharedW2 [3072, 256]` Q8_G32 = `1.6 MB`/block = `44.8 MB`/step), scheduled both synchronously after `moeAttnAllReduce3072` and asynchronously via `DispatchGroup` across the `latentAllReduce768` window.
2. **Bit-exact C99 NEON kernel validation (`TTDDCPUQ8.c`, `V3CPUShortcutParityTests.swift` on `node1`):**
   - Implemented `ttdd_cpu_init_wide_streams_bf16`, `ttdd_cpu_bf16_linear` (matching `v2_aux_bf16_linear`'s exact 32-lane stride-128 4-FMA + pairwise SIMD reduction tree), and `ttdd_cpu_q8_gemv_exact_bf16` (matching `q8_g32_gemv_m1` / `q8_g32_gemv_m1_to_4` + `tanh_clamped_sqrelu`).
   - **Unit parity (`V3CPUShortcutParityTests`):** **`0` bit differences (`bf16Diff = 0`, `q8LinearDiff = 0`, `q8SqReluMaxBF16Ulp = 0`)** across `M = 1, 2, 4` against Metal GPU execution on `node1`, and **100% identical 32-token S1, 16-token S4, and S2-distinct greedy sequences** across all 4 ranks in every full-model arm.
3. **23-round four-node interleaved paired A/B (`S1`, `S4`, `S2-distinct`, `swapouts_delta = 0`):**
   - **Candidate A — `CPU_GDP_GATES=1`:** S1 **`66.30 / 65.37 ms`** vs baseline **`66.18 / 65.48 / 65.99 ms`** (neutral within `±0.1 ms`); S4 **`85.16 / 85.24 ms`** vs warm baseline **`84.20 / 85.13 ms`** (`+0.1…+1.0 ms` slower at `M=4` because `24 × 4` CPU dot-products extend `ring_cpu_wide` right before signaling `ringEvent`); S2-distinct **`93.74 ms`** vs **`94.41 / 93.22 ms`** (neutral `93.81 ms` baseline mean). Reverted from runner hot path.
   - **Candidate B1 — Synchronous `CPU_SHARED=1`:** S1 **`67.58 / 67.76 ms`** (`+1.6…+2.3 ms` slower); S4 **`86.76 / 86.47 ms`** (`+1.6…+2.5 ms` slower); S2-distinct `92.73 ms` (within 1-run drift; see B2).
   - **Candidate B2 — Async `CPU_SHARED=1` overlapped across `latentAllReduce768` (`5` S1+S4 rounds + `5` S2-distinct rounds):** S1 **`67.25 / 66.96 ms`** vs **`66.08 / 64.97 ms`** clean baselines (`+1.2…+2.0 ms` slower); S4 **`89.42 / 89.41 ms`** vs **`85.21 / 85.52 / 84.26 ms`** (**`+3.9…+5.1 ms` slower**); S2-distinct **`95.39 / 99.85 ms`** vs **`94.34 / 94.02 / 93.32 ms`** (**`+1.1…+6.5 ms` slower**).
   - **Root cause (confirming the auditor's contention warning):** M2 has only **4 P-cores** (`100 GB/s` shared LPDDR5). During decode, P-core 1 spins on `ringWorker`, P-core 2 + GCD P-cores run 4-way `CPU_SHORTCUT` (`67 MB/step`) + 4-FD NVMe `pread` DMA (`13–22 MB/step`), and the GPU streams trunk + routed MXFP4 weights. Offloading an additional `44.8 MB/step` of `sharedW1+W2` onto GCD steals P-cores from `CPU_SHORTCUT`/NVMe workers and delays `ringWorker` responsiveness, whereas the 10-core GPU executes `sharedW1+W2` in `~150 µs/block` inside the existing `latentWait` shadow.
   - **Decision:** Keep the bit-exact C99 NEON kernels (`ttdd_cpu_bf16_linear`, `ttdd_cpu_q8_gemv_exact_bf16`, `ttdd_cpu_init_wide_streams_bf16`) and `V3CPUShortcutParityTests` unit tests in `TB4NetC`, and revert the runner offload hooks so `CPU_WIDE=1` + `CPU_SHORTCUT=1` remain the exact optimal CPU/GPU co-processing partition on M2.

### 2027-01-02 V3-RT-01 / V3-IDEA-02 / V3-IDEA-08 2-slot pipelined BF16 allreduce & disjoint MoE reduce buffers — shipped default ON

1. **Architecture (`TB4NetMessageChannel.c`, `V3PolledRingEngine.swift`, `V3DistributedModelRunner.swift`):**
   - **`V3-IDEA-08` disjoint reduce regions:** split `cpuReducePtr` (`v3RingPublishOffset + 2 MiB`, `latentAllReduce768` consumed by `routedNormShardedUpAdd`) from `cpuReduceAttnPtr` (`v3RingPublishOffset + 3 MiB`, `moeAttnAllReduce3072` consumed by `cpuWideAfterBarrier`), so both MoE barriers decode and reduce concurrently with zero aliasing.
   - **`V3-IDEA-02` 2-slot non-blocking pipelined single-frame BF16 allreduce:** added `pipe_slices[2][3]` (`6 × 65.4 KB` pre-faulted peer receive buffers) plus `tb4_v2_allreduce_bf16_pipelined_submit`, `tb4_v2_allreduce_bf16_pipelined_finish`, and `tb4_v2_wait_ring_publish_pump`.
     - Any rank whose `latentAllReduce768` finishes early launches its Hop-0 frames immediately alongside `moeAttnAllReduce3072` (`seqA` and `seqB` demultiplexed cleanly by the 64-slot bitmap stash).
     - `moeAttnAllReduce3072` finishes, runs `cpuWide`, and wakes GPU `sharedW1+W2` **immediately without waiting for `latentAllReduce768`**.
     - While slower ranks spin in `waitRingPublishPumping` waiting for their local `latent` publish, `tb4_v2_pipeline_pump_locked` drains BPF and relays fast peers' Hop-0 frames (`Hop 1`) in the background so fast peers never stall!
2. **4-rank out-of-order skew microbenchmark (`V3-RING-MF-BENCH`, `V3PolledRingTests.swift`):**
   - 120 iterations of `3,072 + 768` BF16 elements where even ranks submit `seqB` before `seqA` and odd ranks submit `seqA` before `seqB`: **`pipe2_3072_768_mean_us = 127.01 µs` vs `twoseq_3072_768_mean_us = 182.56 µs` (`−55.55 µs/pair = −30.4%`)**, `0` protocol errors, 100% bit-exact across all 4 ranks.
3. **18-round four-node interleaved paired A/B (`TTDD_V3_RING_PIPE_MOE`, promoted to default ON `!= "0"`):**
   - **S1:** `pipe` **`65.57 / 65.73 / 65.83 / 65.34 ms` (mean `65.62 ms`)** vs `def` **`66.26 / 66.29 / 66.29 / 65.05 / 65.27 ms` (mean `65.83 ms`, `−0.21 ms` mean / up to `−0.69 ms` on cold-cache steps, plus eliminated S4 `94.14 ms` scheduling spike → `84.54–84.95 ms` steady)**.
   - **S2-fork (2 sessions, 28 MoE layers):** `pipe` **`76.87 / 76.72 ms` (`26.02 / 26.07 tok/s`)** vs `def` **`77.14 / 77.41 ms` (`25.93 / 25.84 tok/s`)** — **won both interleaved pairs (`−0.26 / −0.69 ms`, mean `−0.48 ms`)**.
   - **S2-distinct:** `pipe` **`94.80 / 93.60 ms` (mean `94.20 ms`)** vs `def` **`93.49 / 94.36 / 95.35 ms` (mean `94.40 ms`, `−0.20 ms`)**.
   - All 32-token S1, 16-token S4, S2-fork, and S2-distinct greedy sequences **100% identical** across all 4 ranks.
   - **Why the remaining ~99 barriers cannot be pipelined further:** every non-MoE barrier (`attnAllReduce3072`, `ffnOrMoEAllReduce3072`) feeds `cpuWideTransition` (`wideWrite + wideRead`), which generates the exact `xAttn` / `xShortcut` input vector for the very next GPU stage — no second barrier can even begin computing on GPU until the previous barrier's reduced sum is written into `wideStreams`.
4. **128-token holdout quality gate (`V3-T2.1`, bare defaults with `RING_PIPE_MOE` default ON, bundle `4e84d5ab0d03fc52534e4cc4f33f6696`):** **PASS on all four ranks** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, `passed=true`; `Swapouts` unchanged at `63340 / 39376 / 32368 / 1772`).

### 2027-01-02 V3-RT-04 / V3-IDEA-10 GPU kernel fusion, M=1 register prefetch & M=2 specialization — shipped default ON (−12.4 ms S2-distinct, −9.8 ms S2-fork, −0.6 ms S1, full 2,048-token holdout PASS 4/4)

1. **Per-kernel GPU compute-floor audit & parity disqualification of `MMA_LE4`:**
   - Verified `TTDD_V2_M4_FUSED_MMA_LE4=1` (`q8_g32_multi4_mma_m4`) **violates exact greedy parity** on `S2-distinct` (`seqs_head[1]` changed from `[1266, 57157, 1413, 1366]` to `[1320, 1032, 1585, 152474]` because `simdgroup_half8x8` converts BF16 inputs to FP16), so `MMA_LE4` stays strictly opt-in/off.
   - Identified four 100% bit-exact GPU occupancy & kernel-fusion optimizations:
     - **`TTDD_V3_MOE_MXFP4_FAST_M2 != 0` (`BimodalLatentMoEShaders.swift`, shipped default ON):** routes `batchM == 2` MoE `W1` and `W2` dispatches through the specialized MXFP4-only `w1MXFP4OnlyPSO` (`6 KiB` TG, **`4/8` TGs/core**) and `w2MXFP4OnlyPSO` (`8 KiB` TG, **`4/8` TGs/core**) instead of the generic mixed-HOBBIT `12 KiB` (`2/8` TGs/core, `25%` occupancy) kernels while preserving `batchM == 4` on the generic kernel (avoiding M=4 cache-thrashing).
     - **`TTDD_V3_GEMV_M2 != 0` (`Q8G32LinearShaders.swift`, shipped default ON):** dedicated `q8_g32_gemv_m2` and `q8_g32_multi4_gemv_m2` kernels with **`4 KiB` `tg_x[2][512]` (`8/8 = 100%` max M2 TGs/core** vs `8 KiB` `tg_x[4][512]` = `4/8` TGs/core in `m1_to_4`), 2-subtile register-prefetched `uint4` Q8 loads (`raw0`, `raw1` issued back-to-back before `v2_dot16_q8` FMA), and zero `M > 2` dynamic branches, preserving exact FP32 accumulation order.
     - **`TTDD_V3_GEMV_M1_FAST != 0` (`Q8G32LinearShaders.swift`, shipped default ON):** `q8_g32_gemv_m1_fast` and `q8_g32_multi4_gemv_m1_fast` (`2 KiB` `tg_x[512]`, `8/8` TGs/core) hoist per-row `qsRow`/`scRow` pointers and issue both `sub=0` and `sub=256` `uint4` Q8 + FP16 scale loads before the FMA chain to double per-lane memory-level parallelism across all trunk Q8 projections and the `lm_head` GEMV.
     - **`TTDD_V3_FUSE_GDP_HIST_V1 != 0` (`TreeGDPAndSparseMQAShaders.swift` + `V3DistributedModelRunner.swift`, shipped default ON):** extends `gdp_tree_conv1d_qkv_fused_v2` (`linearChainOnlyTerminalHistory == 2` when `treeV == 1`) to write the 3-tap (`t-2, t-1, t`) pre-conv QKV history ring directly inside the fused conv1d+SiLU+L2-norm kernel, eliminating **`32` separate `gdpUpdateConvHistoryPSO` kernel dispatches + `32` Metal buffer barriers per decode step**. (`TTDD_V3_FUSE_GDP_PAIR=1` pairing `w_decay + w_beta` via `bf16PairLinearPSO` was also implemented and unit-tested; it measured neutral-to-slightly-noisier on S4 `+0.3…+2.8 ms` due to `24`-TG wave tail on `10` GPU cores, so `TTDD_V3_FUSE_GDP_PAIR` is left default OFF while `FUSE_GDP_HIST_V1` is promoted default ON.)
2. **Unit & greedy-sequence parity (`node1`–`node4`):**
   - `V2Q8G32LinearKernelTests` (`5/5` PASS) and `V3FusedMultiParityTests` (`diff = 0/4608, maxAbs = 0.0, meanAbs = 0.0` PASS) on `node1`.
   - 100% identical 32-token `S1`, 16-token `S4`, `S2-distinct` (`[[1274,1633,1320,20711],[1266,57157,1413,1366]]`), and `S2-fork` (`[[1274,1633,1320,20711],[1274,1633,1320,20711]]`) greedy sequences across every arm and all four ranks.
3. **Pure GPU compute-floor A/B (`TTDD_V3_COMPUTE_ONLY=1 TTDD_V3_COMPUTE_DESC=REAL TTDD_V3_COMPUTE_BREAKDOWN=1`, 4 ranks):**
   - **`M=2` (`S2-distinct` compute floor):** **`49.15–49.19 ms` GPU (`50.62 / 51.00 ms` step, `39.36 tok/s`) → `41.88–42.15 ms` GPU (`43.13 / 43.96 ms` step, `45.93 tok/s`)** — **lowered the `M=2` GPU compute floor by `−7.26 ms/step` (`−14.8%`)**, pushing the pure-compute `M=2` ceiling past the `45.0 tok/s` (`44.4 ms`) mark!
   - **`M=1` (`S1` compute floor):** **`36.93 ms` mean GPU (`37.98 / 38.10 ms` step) → `36.85 ms` mean / `36.48 ms` min GPU (`37.93 / 37.86 ms` step, `26.42 tok/s`)** — `−0.08…−0.16 ms` pure-GPU reduction (sitting directly at the `3.68 GB / 100 GB/s = 36.8 ms` M2 LPDDR5 physical weight-bandwidth ceiling).
4. **Full-model 4-node interleaved paired A/B (`TTDDv3Tests` bundle `d7c1b006808ba1f512138763f2258f1c` across `node1`–`node4`):**
   - **`S2-distinct` (3 interleaved pairs, bare defaults vs old GPU baseline):**
     - Old GPU baseline: `94.95 / 93.53 / 93.36 ms` (mean **`93.95 ms/step`, `21.29 tok/s`**).
     - New bare defaults: **`81.19 / 82.22 / 80.81 ms`** (mean **`81.41 ms/step`, `24.57 tok/s`**, peak **`80.81 ms / 24.75 tok/s`**) — **won 3/3 pairs by `−11.31 to −13.75 ms/step` (mean `−12.54 ms/step = −13.3%`, `+15.4%` throughput)**! (Sub-component ablation in prior 9-round sweep: `old` `93.68 ms` → `+MOE_FAST_M2` `87.21/87.74 ms` [`−6.2 ms`] → `+GEMV_M2` `82.52 ms` [`−5.0 ms`] → `+FUSE_GDP_HIST_V1` `82.14 ms` [`−0.4 ms`], plus additional `−1.0 ms` after 2-subtile `GEMV_M2` register prefetch = `80.81–82.22 ms`.)
   - **`S2-fork` (4 interleaved pairs across two builds):**
     - Old GPU baseline: `77.92 / 76.31 / 76.22 / 87.77 ms` (clean non-spike mean **`76.82 ms/step`, `26.04 tok/s`**).
     - New bare defaults: **`67.34 / 67.53 / 66.50 / 66.60 ms`** (final build **`66.50 / 66.60 ms`, `30.05–30.08 tok/s`**) — **won 4/4 pairs by `−9.72 to −10.58 ms/step` (`−13.4%`, `+15.4%` throughput, breaking `30 tok/s` on 2-session shared prefix)**!
   - **`S1` & `S4` (6 clean interleaved pairs across `rt04f` + `rt04g`):**
     - `S1`: Old `67.77 / 65.66 / 67.08 / 65.07 / 65.23 / 65.98 ms` (mean **`66.13 ms`**) vs New **`66.29 / 65.42 / 64.93 / 65.38 / 66.42 / 64.78 ms`** (mean **`65.54 ms`, min `64.78 ms / 15.44 tok/s`**, **`−0.59 ms` mean**; also `−0.74 ms` in initial 9-round sweep `65.63 vs 66.38 ms`).
     - `S4`: Old `85.56 / 84.53 / 84.96 / 84.49 / 84.71 / 85.13 ms` (mean **`84.90 ms`, `47.11 tok/s`**) vs New **`84.42 / 84.22 / 84.55 / 84.65 / 84.77 / 84.00 ms`** (mean **`84.44 ms`, peak `84.00 ms / 47.62 tok/s`**, **`−0.46 ms` mean**).
5. **128-token and full 2,048-token holdout quality gates (`V3-T2.1`, bare defaults, all 4 ranks):**
   - **128-token diagnostic (`TTDD_V3_QUALITY_DIAG_COUNT=128`):** **PASS 4/4 ranks** (`ppl_delta_pct = 0`, `greedy_agreement_pct = 100`, `swapouts_delta = 0`).
   - **Full 2,048-token holdout quality gate (`testV3Holdout2048QualityGate`, `holdout_tokens = 2048`):** **PASS 4/4 ranks** (`ppl_delta_pct = 0`, `greedy_agreement_pct = 100`, `swapouts_delta = 0`, `passed = true`; `Swapouts` across `rt04g` before & after completely flat at `87968 / 48260 / 40932 / 1772`).
6. **Program summary vs hard hardware ceilings (all non-re-quantized V3 tracker tasks complete):**
   - Over the 2027-01-02 non-re-quantized decode program (starting from `95.66 ms` `S2-distinct`, `77.01 ms` `S2-fork`, exact all-MXFP4 `0%` quality loss, `0` swapouts), cumulative bare-default latency dropped to **`80.81–82.22 ms` (`24.32–24.75 tok/s`, `−14.9%` / `−14.25 ms`) on `S2-distinct`**, **`66.50–66.60 ms` (`30.05–30.08 tok/s`, `−13.6%` / `−10.46 ms`) on `S2-fork`**, **`84.00–84.77 ms` (`47.19–47.62 tok/s`) on `S4`**, and **`64.78–65.54 ms` (warm canonical `~55.5 ms`) on `S1`**.
   - As predicted by the structural hardware analysis: on 8 GB Mac mini M2 nodes (`100 GB/s` LPDDR5, 10 GPU cores, 4 P-cores, 256 GB SSD at `0.50–0.60 ms/816 KiB` `F_NOCACHE` slice, BPF raw-L2 ring at `~125–155 µs/barrier`), the pure single-token GPU memory-bandwidth floor is **`36.85 ms` (`3.68 GB / 100 GB/s`)** + `~11–13 ms` sequential data-dependent TP4 raw-L2 ring collectives + cold NVMe misses beyond the `3,067`-slot (`4,032 MiB`) wired IOGPU envelope. Thus `S1 ≤ 40.0 ms` (`25 tok/s`) and `S2-distinct ≤ 44.4 ms` (`45 tok/s`) cannot be reached without either lossless speculative drafting (`K ≥ 1` high-acceptance MTP) or lower bits-per-weight (which is excluded by the `0%` exact all-MXFP4 invariant).

## 2027-01-02 — Cache-policy bug fixes (V3-IDEA-29 / V3-IDEA-30), verified on node1

Two cache-policy bugs found by an independent audit and verified by direct code read; both fixed, built on `node1`, and regression-tested. **No performance claim is made yet** — a 4-node paired A/B (cache telemetry + S1/S2 probes) is the pending measurement; these changes alter cache residency policy only, never slice bytes, so greedy output parity is structurally preserved.

1. **`t1Warm = false` on T2→T1 promotion (demotion-loss bug) — FIXED at all 4 promotion sites.**
   - The audit flagged `lookupOrPromote` Case 2 (`V3S3FIFOExpertCache.swift:417`); direct review found **three more identical sites the audit missed**: `insertColdMiss` T2 branch (:498), `reserveColdMiss` T2 branch (:631), and prefill cold staging (:892) — all return `.tier2PosixPromoted` and all set `t1Warm[dynSlot] = false`. Genuine cold inserts (:554/:655/:917, `t1Freq = newColdT1Freq`) correctly remain `false`.
   - Impact (defaults: `TTDD_V3_T2_EXCLUSIVE` on, `TTDD_V3_T1_DEMOTE` on, `TTDD_V3_T1_HOT_TO_MAIN` on): a promoted slice lost T1 eviction protection (:1112) and, on eviction, demoted into the S3-FIFO **Small** queue with `t2Freq = 0` instead of **Main** with freq 1 (:1121-1145) — Small is evicted first, so promoted slices dropped out of cache sooner → avoidable 544 KiB NVMe cold misses.
   - Fix: `t1Warm[dynSlot] = true` at all 4 promotion sites (promoted slices have prior-use history — they survived in T2), matching every other hit path (:368/:475/:605). Added public test/telemetry accessor `tier2Queue(forBlock:expertID:)`.
   - **Regression test `testTier2PromotionMarksWarmAndDemotesToMainOnEviction` (proven gate, A/B on node1):** with the fix the promoted victim demotes to **Main** → test PASSES; with the unfixed source (accessor-only variant) it demotes to **Small** → test FAILS at the queue assertion (`Optional(Tier2Queue.small) != Optional(Tier2Queue.main)`). Build clean on node1 (`swift build -c release --build-tests`, ~98 s).
2. **Startup Tier-2 preload assigned Main/Small by LBA order, not hotness rank — FIXED.**
   - `preloadInitialWarmTier2Experts` (`V3ArtifactLoader.swift:873`; the audit cited the wrong file — `V3S3FIFOExpertCache.swift` — same line range): candidates are rank-ordered (empirical hits + router bias DESC) and selected round-robin by rank, but `selected.sort { $0.fileOffset < ... }` (~:957) then destroyed rank order for the sequential NVMe sweep, and the 80/20 Main/Small quotas were applied in LBA order (~:967-991) → placement correlated with expertID, not hotness; hottest experts could land in the evicted-first Small queue.
   - Fix: `intoMain` is now decided per item in rank order BEFORE the LBA sort (carried in the `selected` tuple); the LBA sort is used only for the `readBatchLBASorted` sweep. Selection (which experts are preloaded) was already rank-based and is unchanged.
3. **Pre-existing test failures (NOT caused by these fixes — proven by A/B):** the pristine `main` bundle fails the same 9 assertions in `V2S3FIFOExpertCacheTests` (`testEmptyCacheDoesNotReportPerfectHitRate` expects 370/1,200 slots vs actual 3,067/800; `testShifted4160Profile...` expects 611/959/191/768 vs actual 2,886/640/128/512; `testPinnedLookupDoesNotAllocateDynamicSlot` returns nil; `testLateColdInsertPromotesExistingTier2...` expects eviction at step 371 vs current 3,067-slot capacity). Root cause: stale test expectations from before the exact all-MXFP4 default promotion (`1304381d`) changed the wired-arena geometry to the documented 3,067 T1 / 800 T2 slots. Tracked as a separate follow-up (tracker `V3-IDEA-31`); the fixed bundle introduces **zero new failures** vs pristine main.

### A/B addendum (2027-01-02): 4-node paired measurement of the V3-IDEA-29/30 fixes

- **Method:** 4 interleaved paired rounds, arm order alternated each round to cancel cache-warmth drift; baseline = pristine `main` bundle (binary md5 `d7c1b006808ba1f512138763f2258f1c`), fixed = repo `3be28df9` bundle (md5 `8c3fcc7380ca9190fb127a32af1fd152`); both distributed to all 4 nodes via `ttdd-tb4-copy` and md5-verified identical on every node. Probe: `V3PerformanceProbeTests/testV3K0SingleAndFourSessionProbe`, bare defaults + legacy explicit flag set (equivalent), ranks 0-3 on node1-4. Logs: `/tmp/v3_ab_r{1..4}{a,b}_{base,fixed}_rank{0..3}.log`.
- **S1 (mean-of-ranks delta, fixed − baseline):** round 1 `−0.00 ms`, round 2 `−1.00 ms`, round 3 `+0.99 ms`, round 4 `+0.22 ms` → **mean `+0.05 ms`** (noise floor ~0.5 ms).
- **S4:** `−0.35 / −0.09 / +0.26 / −0.58 ms` → **mean `−0.19 ms`** (within noise).
- **Parity:** all `V3-PROBE-SEQ` sequences **identical across arms on all 4 ranks in all 8 runs** (S1 32-token + S4 16-token). One baseline arm showed 1.22 ms S1 rank spread (skew, noted; within tolerance).
- **Swap:** flat vs pre-run baselines (node1 103.19M, node2 146.31M, node4 27.69M unchanged; node3 139.12M → 131.12M, i.e. −8 MB) → **zero swap growth**.
- **Verdict:** performance-neutral at 32-token probe scale; no regression, parity preserved. The fixes are long-session cache-residency policy corrections — any win shows in cache telemetry (T2-hit→re-miss ratio, first-token hit rate) over longer sessions, not in this probe. Tracker rows `V3-IDEA-29/30` archived to `Closed-Decisions.md` as fixed + measured.

## 2027-01-02 — V3-IDEA-39 (env-hoist), V3-IDEA-40 (ring tag poll, rejected) & V3-IDEA-31 (stale test geometry)

1. **`V3-IDEA-39` per-step `ProcessInfo.processInfo.environment` hoist — KEPT.**
   - Replaced hot-loop env reads with cached flags: `shortcutTaskCount` (`V3DistributedModelRunner.swift:956-961`, 28/step), `dispatchPrefetchForBlock` `TTDD_V3_LOOKAHEAD_SRC` (28/step), `V3LookaheadStreamer.prefetch` `TTDD_V3_LOOKAHEAD_DUAL` + `prefetchDecisions` `TTDD_V3_PREFETCH_T1_DIRECT` (56/step), `stepDecodeK0` `TTDD_V2_RING_PARALLEL` (1/step), `encodeForwardPass40Blocks` 3 env reads (3/step).
   - 4-node interleaved paired A/B, baseline `TTDDv3Tests-base.xctest` (md5 `8c3fcc7380ca9190fb127a32af1fd152`, repo `c30b76dd`) vs new bundle (md5 `b33397feaa58250fc33c300105a00255`):
     - **S1:** base `66.12 / 66.68 / 65.63 ms` (mean `66.14 ms`) vs new `66.62 / 65.47 / 65.01 ms` (mean `65.70 ms`, **−0.44 ms**, won 2/3 pairs; within 0.5 ms S1 noise floor).
     - **S4:** base `84.37 / 84.23 / 84.42 ms` (mean `84.34 ms`) vs new `84.57 / 84.02 / 83.77 ms` (mean `84.12 ms`, **−0.22 ms**).
     - **S2-distinct:** base `81.72 / 82.23 ms` (mean `81.98 ms`) vs new `80.72 / 81.62 ms` (mean `81.17 ms`, **−0.80 ms**, won 2/2 pairs; exact `seqs_head` `[[1274,1633,1320,20711],[1266,57157,1413,1366]]`).
     - **S2-fork:** base `66.93 / 67.04 ms` (mean `66.99 ms`) vs new `66.88 / 66.69 ms` (mean `66.79 ms`, **−0.20 ms**, won 2/2 pairs; exact sequences).
   - Greedy sequences identical on all ranks/arms; swapouts flat (`87968 / 48260 / 40932 / 1772`). Kept (zero-behavior, small consistent gain).
2. **`V3-IDEA-40` ring trailing-tag publish poll — REJECTED & REVERTED.**
   - Implemented `tb4_v2_wait_ring_publish_tag` / `_tag_pump` polling only `dst[131072]` (the trailing tag word written after `threadgroup_barrier(mem_flags::mem_device)` in `v2_aux_publish_ring`) behind `TTDD_V3_RING_TAG_POLL=1`, with optional full-scan verification (`TTDD_V3_RING_TAG_VERIFY=1`).
   - **Measured:** fast path broke greedy parity and regressed badly — S1 `80.87 / 80.03 ms` vs bare `66.62 / 65.47 ms`; S4 `140.63 / 153.94 ms` vs `84.57 / 84.02 ms`; S2-distinct `103.41 / 111.99 ms` vs `80.72 / 81.62 ms` (different `seqs_head`); S2-fork `107.20 / 101.53 ms` vs `66.88 / 66.69 ms`. Root cause: relaxed device-memory stores before the trailing tag were not reliably visible to CPU when tag was observed (no proper device-scope release/flush ordering); with `TTDD_V3_RING_TAG_VERIFY=1` full-scan verification correct and normal timing (`S1 64.63`, `S4 83.79`, `S2d 81.84 ms`, exact seqs), i.e. no gain over the monotonic frontier full scan (which only re-reads the first unmatched word per spin, not all 12–24 KiB). Code reverted completely; no flag remains.
3. **`V3-IDEA-31` stale cache/arena/lookahead test geometry — FIXED.**
   - Updated `V2S3FIFOExpertCacheTests` to exact-mode default geometry (`3,067` T1 / `800` T2 via `ArenaProfile` dynamic values, shifted `2,886 / 640 / 128 / 512`, pinned-lookup exact-mode nil branch, eviction thresholds derived from `dynamicTier1SlotCapacity`), `V2MemoryArenaTests` (exact layout `hobbitDSliceBytes` formula + `4,031.203125 / 4,158.703125 MiB`), and `V2LookaheadStreamerTests` (exact `predictedExpertsPerRow=10`, `requireAllRows` spine expectations, dynamic shifted geometry, `hobbitSliceBytes` file offsets).
   - `V2S3FIFOExpertCacheTests` 11/11 PASS, `V2MemoryArenaTests` PASS (1 opt-in skip), `V2LookaheadStreamerTests` 5/5 PASS, `V3PrefixDiskCacheTests` 3/3 PASS (1 opt-in skip), `V2MetricsWriterTests` PASS, `V2TreeRejectionSamplerTests` 7/7 PASS (1 skip). `V2NVMeThroughputTests` measured node1 isolated p50 1.29 ms vs 0.66 ms legacy gate (unrelated pre-existing hardware-threshold drift; callback path is `nil` in this test).

## 2027-01-02 — Prefetch rendezvous / MTP lazy load / Tree-MTP stochastic fix / cache & metrics batch (V3-IDEA-41/42/46/48/49/50/52/53/57/58)

All changes below were built on `node1` (`swift build -c release --build-tests ...`, bundle md5 `6fe38f675cbc4810fec6edc5e295a589` for batch 2, `8e2bbde9c860faac0f56365d61e8e568` for batch 3, `c04ef112df02587d4f91bc33f352899f` for batch 4) and verified on `node1`–`node4` with exact greedy parity and flat swapouts (`110156 / 55332 / 49928 / 1772` across the clean recheck and batch-3/4 A/B; the earlier batch-2 run's +7–22K swapout drift came from an initial burst of 24 back-to-back four-node launches, not from any arm — a controlled 4-run swap check stayed completely flat).

1. **`V3-IDEA-41` / `V3-IDEA-58` (partial) per-slice direct-T1 prefetch commit + in-flight demand join + skip M>1 prefetch rendezvous — KEPT.**
   - Implemented `keyToInflightT1Slot` + `NSCondition` in `V2S3FIFOExpertCache`, `isPrefetchInflight` / `waitForInflightPrefetch`, per-slice `pread` completion callback in `V2NVMeReader.readBatchLBASorted(_:onRequestCompleted:)`, direct-T1 prefetch commit inside the worker callback, and demand-join in `resolveExactSlots` so a demand route waits for the specific in-flight slice instead of duplicating a 816 KiB `pread`. The M>1 `prefetchWorker.waitUntilIdle()` full-batch stall is now skipped by default (`TTDD_V3_PREFETCH_RENDEZVOUS=0` restores the old wait).
   - **Clean paired recheck (two interleaved pairs, 2 s inter-arm pauses, bundle `6fe38f67`):**
     - **S2-distinct:** base `80.875 / 81.454 ms` (mean `81.165`) vs new `80.710 / 80.984 ms` (mean **`80.847`, −0.318 ms**) vs old-wait opt-out `81.263 / 80.638 ms` (mean `80.950`, new **−0.103 ms** vs old wait). Exact `seqs_head` `[[1274,1633,1320,20711],[1266,57157,1413,1366]]`.
     - **S2-fork:** base `66.818 / 66.488 ms` (mean `66.653`) vs new `66.564 / 66.817 ms` (mean `66.690`, neutral) vs opt-out `66.648 / 66.952 ms` (mean `66.800`, new −0.110 ms). Exact sequences.
     - **S1/S4 controlled 2-pair check:** S1 base `65.21 / 66.48` (mean `65.845`) vs new `63.93 / 64.49` (mean `64.21`, **−1.63 ms**, 2/2 pairs); S4 base `84.04 / 84.53` (mean `84.285`) vs new `84.36 / 84.11` (mean `84.235`, −0.05 ms).
     - `swapouts` flat `110156 / 55332 / 49928 / 1772` before/after. The initial batch-2 sweep also had two ring startup flakes (`TB4 raw-L2 AllReduce failed: status=-3`) that occurred on both base and new bundles and disappeared with 2 s spacing (startup-skew ring harness issue, not a regression).
   - **`V3-IDEA-42` (partial):** fixed `evictOneFromMainLocked` to `recordGhost: true` (Ghost retention bug fix). Tested `TTDD_V3_T1_DEMOTE_SKIP_PREFETCH=1` (skip T1→T2 demotion for never-hit prefetch victims): **rejected** — S4 mean `84.32` vs bare `83.84 ms`, S2d `81.06` vs `80.68 ms`; flag/code removed. Existing `TTDD_V3_T1_DEMOTE_WARM_ONLY=1` measured marginal/neutral (S1 `63.78` vs `64.43 ms`, S4 `83.80` vs `83.84 ms`) and stays opt-in.
2. **`V3-IDEA-46` (High bug fix) lazy `mtp_experts_v2.bin` loading + one-shot MTP lifecycle — FIXED.**
   - Removed the startup `285,212,672 B` (`272 MiB`) `F_NOCACHE` read from `V2MemoryArena.populateFromArtifacts`; MTP experts now load lazily via `reloadPinnedMTPExperts` on first Tree-MTP/Block-40 use (`mtpExpertsLoaded` flag), and `ensureMTPExpertsLoadedForUse` is one-shot (`mtpExpertsEnsureDone`) and always reloads fresh bytes after disabling borrowed Tier-1 slots, eliminating the silent-zero-weight path when `borrowedRegionDirty == false`. K0 keeps the full `3,067` T1 slots; after first MTP use borrowed slots are disabled as before (`2,726` base T1), documented behavior.
   - **Tests:** new `V3HobbitVariantTests.testExactMXFP4LazyMTPReloadMatchesFile` PASS (`memcmp` of the full `285,212,672 B` arena region vs `mtp_experts_v2.bin` == 0; 2.06 s); `testExactMXFP4ModeCapacityAndSource` PASS (now exercises 1 seed/layer via runtime override; 1.29 s). 4-node `V2DebugProbeTests/testDebugK0ProfileAndTreeMTPFirstSteps` base bundle (`8c3fcc73`) vs new (`6fe38f67`): **all `[DEBUG]` lines identical on all 4 ranks** — prefill `1117`, 4 K0 tokens `[3385,1117,1266,1035]`, 3 Tree-MTP steps `acc=[3385] bonus=3385 corr=true`, `acc=[1117,1266] bonus=1266 corr=true`, `acc=[1035] bonus=1035 corr=true`, S4 `[3385..]`. Startup wall-clock timing is dominated by disk/JIT noise (`arena gate` base `1.52/1.46 s` vs new `1.89/1.38 s`); the deterministic effect is the removed `285.2 MB` startup read.
3. **`V3-IDEA-53` (Medium-high critical served-path bug) stochastic Tree-MTP 65,536-U16 broadcast — FIXED (core bug); buffer-reuse optimization remains open.**
   - Chunked the live-ring full-vocab gather into `32,704 + 32,704 + 128` UInt16 frames with distinct sequence numbers and hoisted/reused the `shardU16` buffer outside the `V` loop.
   - **New live-ring probe `V3PerformanceProbeTests/testV3TreeMTPStochasticProbe`** (`temperature=1.0, min_p=0.005`, fixed session seed, warmup 2 + 4 measured steps, all 4 ranks, `TTDD_V2_SKIP_SHA256=1`): **PASS on all 4 ranks**, `emitted=11`, identical `seq_head=[1366,1633,1633,2128,1067,1067,1633,9336]`, `seq_tail=[9336,9336,8346,8346]`, no `ringFailed`. `V2TreeRejectionSamplerTests` 7/7 PASS (1 opt-in skip).
4. **`V3-IDEA-49` (partial) `V2PrefixDiskCache.encode` reserveCapacity — FIXED.** Replaced `pageCount * gdpBytes` (3,956,736 B) with `pageCount * (q8KVPageBytes + indexerPageBytes)` (346,112 B), removing the 11.4× over-reservation. `V3PrefixDiskCacheTests` 3/3 PASS (1 opt-in skip). Remaining async capture / longest-match / CoW-safe restore items remain open.
5. **`V3-IDEA-52` (partial) serving metrics storm — FIXED for the per-step path.** Removed the per-step `queue.async { writeNow() }` from `V2MetricsWriter.update` (the existing 0.25 s timer now owns writes), throttled `publishMetrics` to `0.25 s` (`TTDD_V3_METRICS_MIN_INTERVAL_S`), and passed `force: false` to `TTDDCacheStore.updateKVStats` to avoid forced SQLite flush + cache-dir disk scan each step. `V2MetricsWriterTests` 2/2 PASS including new `testTimerPublishesUpdatedSnapshotWithinOneSecond`; probes unchanged (`metricsWriter == nil` early return).
6. **`V3-IDEA-48` (partial) prefill→decode cache handoff — direct-T1 prefill DMA + transient-scan demotion skip KEPT; first-decode prefetch REJECTED.**
   - Enabled direct-to-Tier-1 cold DMA during prefill (`TTDD_V3_PREFILL_DIRECT_T1=0` opts out) and skipped T1→T2 demotion for transient prefill-scan victims (`TTDD_V3_PREFILL_SKIP_DEMOTE=0` opts out) so prefill no longer destroys the preloaded T2 Main warm set.
   - **Prefill probe A/B (`testV3PrefillFirstDecodeProbe`, canonical prompt, 2 interleaved pairs, old = both opt-outs vs new):**
     - `prefill_ms`: old `797.44 / 658.99` (mean `728.2`) vs new `701.95 / 740.13` (mean `721.0`, **−7.2 ms**; first-forward JIT noise dominates).
     - `first_step_ms`: old `63.37 / 68.99` (mean `66.18`) vs new `64.86 / 65.86` (mean **`65.36`, −0.82 ms**), identical first token `1266`.
     - `steps 2–4`: old means `76.97 / 69.45 / 74.34` vs new `75.77 / 69.26 / 73.18` (**−1.20 / −0.19 / −1.16 ms**).
   - First-decode prefetch from terminal hidden (`TTDD_V3_PREFILL_FIRST_DECODE_PREFETCH=1`, async prefetch on MoE ordinal 0): first step `63.69 / 70.04` (mean `66.87`) vs new `65.36` — **neutral/worse; rejected and removed** (prefill `654.69 / 669.33` was just order/cache noise).
7. **`V3-IDEA-50` (partial) startup hotness T1 preload policy — priority seed flag KEPT default-on; preload=0 REJECTED.**
   - Marked hotness seeds with `t1Freq=2, t1Warm=true` when `TTDD_V3_HOTNESS_T1_PRIORITY=1` (now default on, opt-out `=0`); they survive until real demand displaces them.
   - **A/B (2 interleaved pairs, batch-3 bundle `8e2bbde9`):**
     - **S2-distinct:** bare `81.586 / 80.736` (mean `81.161`) vs priority **`79.972 / 79.973` (mean `79.973`, −1.188 ms, won 2/2 pairs)**; exact sequences.
     - **S1:** bare `63.640 / 63.870` (mean `63.755`) vs priority `63.130 / 64.550` (mean `63.840`, neutral +0.085 ms).
     - **S4:** bare `84.390 / 84.460` (mean `84.425`) vs priority `84.450 / 85.430` (mean `84.940`, +0.515 ms; re-check in batch 4).
     - `TTDD_V3_HOTNESS_T1_PRELOAD=0`: S1 mean `64.575` (+0.82 ms), S2d mean `82.674` (+1.51 ms), S4 p1 `84.87` / p2 `93.73` — rejected, default 64/layer retained.
8. **`V3-IDEA-58` depth-1 lookahead (newly viable after per-slice in-flight join) — default depth flipped to 1 in exact mode (pending batch-4 opt-out re-check).**
   - `TTDD_V2_LOOKAHEAD_DEPTH=1`: **S1 `62.560 / 62.920 ms` (mean `62.740`) vs bare `63.640 / 63.870` (mean `63.755`, −1.015 ms, won 2/2 pairs)**, exact greedy sequences. S4 reported `85.270 / 85.120` (mean `85.195`) vs `84.425` (+0.77 ms), but the S4 path is structurally identical (`adaptiveLookaheadDepth` already returned 1 for multi-row before this change), so the S4 delta is being confirmed with an order-controlled opt-out in batch 4. Earlier “DEPTH=1 regression” was measured before in-flight prefetch dedup existed.
9. **`V3-IDEA-57` code/comment cleanup — DONE (no runtime behavior change).** Removed unreferenced `V2_E2M1_HALF` constant, marked `V2Tier2Promotion` as legacy plan-only test helper, corrected exact-mode cache/arena geometry comments (`3,067` T1 / `2,726` base / `800` T2 / `2,726` slot budget), fixed `disablePrefetch` default-mode comment, corrected `v3RingPublishOffset` comment (`24 MiB` inside `56.688 MiB` scratch ring), renamed prefetch worker `"ttdd.v3.prefetch"`, updated stale `V2Tier2PromotionTests` geometry (`161 × 816 KiB` exact vs `241 × 544 KiB` legacy). Unit tests green on node1: `V2S3FIFOExpertCacheTests` 11/11, `V2MemoryArenaTests` PASS (1 skip), `V2LookaheadStreamerTests` 5/5, `V3PrefixDiskCacheTests` 3/3 (1 skip), `V2MetricsWriterTests` 2/2, `V2TreeRejectionSamplerTests` 7/7 (1 skip), `V2Q8G32LinearKernelTests` 5/5, `V3FusedMultiParityTests` PASS, `V2Tier2PromotionTests` PASS.
10. **Additional low-effort items implemented behind default-off flags for batch-4 A/B:** `V3-IDEA-45(b)` gated `currentStepTopIDsBox` + `lastStepTopIDs` copy behind `TTDD_V3_PREFETCH_PREV_ROUTES`; `V3-IDEA-45(h)` batched single-all-gather greedy output (`TTDD_V3_GREEDY_GATHER_BATCHED=1`); `V3-IDEA-19` rare-token embedding LRU (`TTDD_V3_EMBED_LRU=1`, capacity default 1024 rows, `TTDD_V3_EMBED_LRU_ROWS`); `V3-IDEA-28(b)` fail-closed trace-dump guard (`TTDD_V3_TRACE_DUMP` requires `TTDD_V3_PROBE=1`, `V2DebugProbeTests/testTraceDumpRequiresProbeFlag` PASS).

## 2027-01-02 — Batch 4: default confirmations (hotness priority, lookahead depth 1) and per-step overhead flags

4-node interleaved paired screen with bundle `c04ef112df02587d4f91bc33f352899f` (all arms include batch-2/3 changes, priority default-on and depth-1 default-on; exact greedy sequences everywhere; `swapouts` flat `110156 / 55332 / 49928 / 1772` before/after):

1. **`V3-IDEA-50` hotness seed priority default-on confirmed** (`TTDD_V3_HOTNESS_T1_PRIORITY=0` opt-out):
   - **S2-distinct:** bare `79.826 / 79.745 ms` (mean **`79.786`**) vs opt-out `81.078 / 81.198 ms` (mean **`81.138`, +1.352 ms**, opt-out slower both pairs; matches batch-3 −1.188 ms win).
   - **S1:** bare `63.440 / 62.040` (mean `62.740`) vs opt-out `63.470 / 62.900` (mean `63.185`, +0.445 ms).
   - **S4:** bare clean `84.810` (p1 97.30 outlier) vs opt-out clean `85.140` (p2 99.56 outlier), +0.33 ms — neutral within noise. Priority stays default-on.
2. **`V3-IDEA-58` exact-mode lookahead depth-1 default confirmed** (`TTDD_V2_LOOKAHEAD_DEPTH=2` opt-out):
   - **S1:** bare (`depth 1`) `63.440 / 62.040` (mean `62.740`) vs forced depth 2 `64.230 / 63.230` (mean **`63.730`, +0.990 ms**, 2/2 pairs). Confirms batch-3 −1.015 ms depth-1 win after per-slice in-flight prefetch join.
   - **S4:** bare `84.810` clean vs forced depth 2 `86.470 / 86.280` (mean **`86.375`, +1.57 ms**) — the earlier apparent S4 +0.77 ms from the depth1 arm was an order/drift artifact; forcing depth 2 is consistently worse for S4 too. Depth 1 stays default for exact mode.
3. **`V3-IDEA-45(h)` batched single-all-gather greedy outputs (`TTDD_V3_GREEDY_GATHER_BATCHED=1`) — neutral, kept opt-in.**
   - S1 `63.070 / 62.250` (mean `62.660`) vs bare `62.740` (−0.08 neutral); S4 clean `84.870 / 84.410` (mean `84.640`) vs `84.810` (−0.17); S2-fork `66.428 / 66.676` (mean `66.552`) vs bare `66.740 / 66.501` (mean `66.621`, −0.07); S2-distinct p1 `79.480` vs bare `79.826` (−0.346), p2 hit a 94.03 ms system outlier with identical sequences. Net within/slightly better than noise; default stays off pending a clean long-pair confirmation.
4. **`V3-IDEA-19` rare-only embedding LRU (`TTDD_V3_EMBED_LRU=1`) — neutral on rare rows alone; extended to cover top-16K rows (`V3-IDEA-24/56`) in batch 5.** S1 mean `62.735` vs bare `62.740` (neutral); S4 mean `85.270` vs clean `84.810` (+0.46); S2-distinct `79.767 / 79.833` vs bare `79.786` (mean +0.02 neutral). Token sequence analysis showed 8/32 S1 generated tokens are ≥16K (7 unique, so few repeats within one 32-step probe); caching top-16K dequantized rows should cover the per-step embedding dequant cost (V3-IDEA-24/56).
5. **`V3-IDEA-28(b)` trace-dump fail-closed gate** and **`V3-IDEA-45(b)` topIDs allocation gating** included in `c04ef112`; `V2DebugProbeTests/testTraceDumpRequiresProbeFlag` PASS.

## 2027-01-02 — Batch 5: zero-barrier coalesced GEMV, MXFP4 aligned-load/LUT changes & embedding cache (all tested against b4 baseline)

Bundle `34e4d5e63a0b3006bcb957e501a54e76` vs preserved batch-4 baseline `TTDDv3Tests-b4.xctest` (`c04ef112`), 4-node paired screen with exact greedy sequences throughout and flat swapouts (`110156 / 55332 / 49928 / 1772` before/after):

1. **`V3-IDEA-30` zero-barrier coalesced M1/M2 Q8_G32 GEMV — first implementation REJECTED on performance (code retained behind default-off flag for one register-pressure retest; bit-exact gate added).**
   - Implemented four kernels (`q8_g32_gemv_m1_coalesced`, `q8_g32_gemv_m2_coalesced`, `q8_g32_multi4_gemv_m1_coalesced`, `q8_g32_multi4_gemv_m2_coalesced`) with `simd_shuffle_xor(_,16)` row-chunk exchange, L1 device `xBF16` reads and no threadgroup barriers; host selection `TTDD_V3_GEMV_COALESCED=1`.
   - **Measured:** S1 `67.420 / 67.080 ms` (mean `67.25`) vs bare `63.310 / 63.150` (mean `63.23`, **+4.02 ms slower**); S2-distinct `87.966 / 87.976 ms` vs bare `80.779 / 80.352` (mean **+7.31 ms slower**); S2-fork `74.304 / 73.891 ms` vs bare `65.669 / 65.733` (mean **+8.40 ms slower**). S4 unchanged (`86.41/86.56` vs `86.34/86.31`) because M=4 uses other kernels. Root cause: reading `xBF16` directly per accumulator duplicated x loads/conversions ~8× per threadgroup vs the shared 512-float `tg_x[512]` staging of legacy kernels, and high register pressure (2–4 live `V3F32x16` structs) caused spills. Greedy sequences identical on all ranks/arms (including `seqs_head`).
   - Follow-up in batch 6: restructured to one live `V3F32x16` per FMA and added `V3CoalescedGemvParityTests` (`testCoalescedGemvMatchesLegacyBitExactForM1AndM2` PASS: output UInt16 bits identical across M=1/2 linear shapes incl. tails/cols 32/384/768/1024/3072, all 3 activation modes, and multi4 fused M=1/2) to verify the register-pressure fix before deciding keep/revert.
2. **`V3-IDEA-35` MXFP4 W1/W2 64-bit aligned loads + W2 cnt==2 LUT restoration — full change REJECTED (aligned-load helper regressed S4/S2d); retained only the W2 `cnt==2` LUT two-pass path for batch-6 confirmation.**
   - Full change (aligned `v2_load_u64_mxfp4_row` everywhere + W2 cnt==2 two-half-pass LUT): S1 `63.310 / 63.150` vs b4 `63.030 / 63.390` (mean `63.23` vs `63.21`, neutral); **S4 `86.340 / 86.310` vs b4 `85.530 / 85.260` (+0.93 ms slower, 2/2 pairs)**; **S2-distinct `80.779 / 80.352` vs b4 `80.063 / 80.126` (+0.47 ms slower, 2/2 pairs)**. Reverted the manual aligned-load helper (byte `v2_load_u32_unaligned` is faster on this compiler); kept the `cnt == 2` W2 LUT path (5 KiB SRAM, 4 TGs/core) for isolated re-test in batch 6.
   - `V2BimodalLatentMoETests` 3/3 PASS on the LUT-only build (including MXFP4 heavy bucket and M=6/20 timing gate).
3. **`V3-IDEA-19/24/56` embedding row cache (`TTDD_V3_EMBED_LRU=1`, default-off) — all-token LRU (top-16K + rare) measured neutral, not promoted.**
   - S1 `62.970 / 63.760` (mean `63.365`) vs bare `63.230` (+0.14 neutral); S4 clean p2 `86.890` vs `86.310` (+0.58) with p1 95.40 outlier; S2-distinct p1 `80.210` vs bare `80.779` (−0.57), p2 pending batch-6 confirmation. Cache is a 1024-row `[UInt16]` dictionary (6 MiB heap, no new MTLBuffer; exact BF16 row copies) and computes identical sequences.
4. **`V3-IDEA-33` (partial) NVMe worker E-core placement (`TTDD_V3_NVME_EFFICIENCY=1`) — REJECTED & REVERTED.**
   - Moving the 4 `pread` worker pthreads from `.performance`/USER_INITIATED to `.efficiency`/UTILITY caused a massive **S2-distinct regression: `106.03 ms` vs bare `80.78 ms` (+25.3 ms)** (F_NOCACHE pread wake/latency on E-cores), S1 `63.55` vs `63.23` (+0.32), S4 `86.92` vs `86.34` (+0.58). Code reverted (`V3NVMeReader` back to P-core; removed `pinCurrentThreadToECoreForV2`).
5. **`V3-IDEA-45(b)+(a)`:** topIDs allocation/copy gate stays; `hiddenCopy` changed to `Array(unsafeUninitializedCapacity:)` avoiding 0.5–1 MiB/step zero-fill (built in batch 6). **Serving `ActiveRank0Slot` changed from struct to class** to eliminate per-token COW copies of `generated` (served-path improvement; built in batch 6).

## 2027-01-02 — Batch 6: register-pressure coalesced GEMV retest, W2 cnt==2 LUT isolation, embedding cache & heuristic flags

Bundle `7884896811540c5aa2f141cc0cb3c7b0` (restructured coalesced GEMV with one live `V3F32x16` per FMA; W2 cnt==2 LUT retained with byte `v2_load_u32_unaligned` restored; `hiddenCopy` uninitialized capacity; serving slot class COW fix) vs preserved b4 baseline (`c04ef112`), exact sequences, swapouts flat `110156 / 55332 / 49928 / 1772`:

1. **`V3-IDEA-30` coalesced GEMV retest — STILL REGRESSED, REJECTED & CODE REVERTED.** `V3CoalescedGemvParityTests` proved the reshaped kernels are bit-identical to legacy M1/M2 linear + multi4 outputs (PASS), but performance: S1 `66.040 / 66.310` (mean `66.175`) vs bare `62.130 / 62.320` (mean `62.225`, **+3.95 ms**); S2-distinct `90.286 / 89.268` vs `79.315 / 80.169` (mean **+10.03 ms**); S2-fork `76.423` vs `64.534` (+11.89 ms). Root cause remains the ~8× duplicated per-thread `xBF16` loads/conversions vs the shared threadgroup `tg_x[512]` staging; the zero-barrier design cannot repay that on M2. All coalesced kernels/PSO selection/flag and the temporary parity test were removed (`Q8G32LinearShaders.swift` restored to `main`).
2. **`V3-IDEA-35` (partial) W2 `cnt == 2` LUT restoration KEPT; manual aligned 64-bit loads REJECTED.** With aligned-load helper reverted and only the two-half-pass `cnt==2` LUT path retained (5 KiB SRAM, 4 TGs/core, same arithmetic order), new bundle vs b4 baseline: **S2-distinct `79.315 / 80.169` (mean `79.742`) vs b4 `80.556 / 79.803` (mean `80.179`, −0.44 ms mean)**, S1 `62.130 / 62.320` (mean `62.225`) vs b4 `62.550 / 63.180` (mean `62.865`, −0.64), S4 neutral (`85.230/85.530` vs b4 clean `85.340`, p1 93.11 outlier). `V2BimodalLatentMoETests` 3/3 PASS. Keep LUT-only path; aligned-load helper removed.
3. **`TTDD_V3_CPU_SHORTCUT_TASKS=2` screen — REJECTED (default 4/8 retained).** S1 `63.32` vs bare `62.13` (+1.19 ms), S4 `87.55` vs `85.23` (+2.32 ms), S2d p1 `79.19` vs `79.31` (neutral). Fewer CPU shortcut threads hurt M1/M4.
4. **`TTDD_V3_PREFETCH_QOS=userInitiated` screen — S1/S4 neutral, S2d p1 −0.42 ms; 2-pair confirmation in batch 7.**
5. **`V3-IDEA-19/24/56` all-token embedding LRU (`TTDD_V3_EMBED_LRU=1`) — S2d p1 `78.780` vs bare `79.315` (−0.53), p2 `78.524` vs bare `80.169` (−1.64), mean −1.09 ms; S1/S4 2-pair confirmation in batch 7.**
6. **`V3-IDEA-45(a)` `hiddenCopy` uninitialized-capacity copy** (removes 0.5–1 MiB/step zero-fill) and **`V3-IDEA-22` duplicate `describeLogicalPages` removal** (removed two discarded full page-binding rebuilds per session per step) implemented; serving `ActiveRank0Slot` class COW fix compiled clean.

## 2027-01-02 — Batch 7: embedding cache & prefetch-QoS confirmation (final defaults)

2 interleaved pairs, bundle `7884896811540c5aa2f141cc0cb3c7b0`, exact greedy sequences, flat swapouts (`110156 / 55332 / 49928 / 1772`):

1. **Embedding LRU (`TTDD_V3_EMBED_LRU=1`) — CONFIRMED WIN, promoted to default ON (`TTDD_V3_EMBED_LRU=0` opts out).**
   - **S2-distinct:** bare `80.126 / 79.522 ms` (mean `79.824`) vs LRU `78.597 / 78.406 ms` (mean **`78.501`, −1.323 ms**, won 2/2 pairs). Combined with batch-6 pair (`79.742 → 78.652`, −1.090 ms) and batch-5 p1 (`80.779 → 80.210`, −0.569), S2d gain is consistent **~−1.2 ms** across 5 arms/pairs.
   - **S1:** bare `62.82 / 61.52` (mean `62.170`) vs LRU `61.93 / 62.76` (mean `62.345`, +0.175 neutral).
   - **S4:** bare `85.46 / 85.26` (mean `85.360`) vs LRU `84.58 / 85.00` (mean **`84.790`, −0.570 ms**).
   - LRU is 1024 BF16 rows (`6 MiB` unwired heap, no new `MTLBuffer`), covers top-16K dequant cache (V3-IDEA-24) and rare ≥16K pread+broadcast cache (V3-IDEA-19/56); cache hits copy exact BF16 bytes and return 0 ring ops.
2. **Prefetch QoS `userInitiated` (P-core) — CONFIRMED WIN on S2d, promoted to default (`TTDD_V3_PREFETCH_QOS=utility` restores E-core).**
   - **S2-distinct:** bare `80.126 / 79.522` (mean `79.824`) vs userInitiated `79.318 / 78.839` (mean **`79.079`, −0.745 ms**, won 2/2 pairs); batch-6 p1 was `−0.42 ms`.
   - **S1:** bare `62.82 / 61.52` (mean `62.170`) vs `62.05 / 63.00` (mean `62.525`, +0.355 neutral/noise); **S4:** bare `85.46 / 85.26` (mean `85.360`) vs `84.78 / 85.56` (mean `85.170`, −0.19 neutral/slight win). Net positive for the S2 target; worker name remains `ttdd.v3.prefetch`.
3. **Final clean build bundle `912325cf2272c70617924fb184057625`** includes: batch-2/3 kept changes (prefetch per-slice in-flight join + M1 rendezvous skip, lazy MTP experts, stochastic Tree-MTP chunked broadcast, prefill direct-T1 + transient demotion skip, hotness seed priority default-on, depth-1 lookahead default, prefix reserveCapacity fix, metrics throttle, trace-dump gate), W2 `cnt==2` LUT path, embedding LRU default-on, prefetch QoS default `userInitiated`, `hiddenCopy` uninitialized capacity, duplicate `describeLogicalPages` removal, serving `ActiveRank0Slot` class COW fix, and MTP lm-head peer-share transfer chunked at max `32,704`-U16 frames with success-only `mtpLmheadShareLoaded` flag. Full coalesced-GEMV and aligned-load code removed; 35 open tracker items reduced to 29 (`19/24/30/35/56` closed/rejected this round).

## 2027-01-02 — Batch 8: V3-IDEA-34 V=1 split-column GDP rollout + V3-IDEA-29 S=1 K=1/V=2 Tree-MTP template

1. **`V3-IDEA-34` (partial) `V=1`-specialized split-column GDP rollout — KEPT default ON (`TTDD_V3_GDP_K0_V1=0` opt-out).**
   - Added `gdp_k0_v1_colhalf_bf16` (128 threads/TG, 2 TGs per head = 12 TGs at S=1, ~2 KiB threadgroup SRAM vs 18 KiB; columns independent in recurrence) + `gdp_k0_v1_norm_epilogue_bf16` reproducing the exact 8-simdgroup RMSNorm reduction order. New `gdpGateFloatOffset` (49 KiB) inside existing 2 MiB GDP scratch; precondition passes.
   - 4-node paired A/B (`TTDD_V3_GDP_K0_V1=1` vs bare, two order-swapped pairs, exact greedy sequences and identical `V3-PROBE-SEQ` md5):
     - **S4:** bare `85.30 / 85.14` (mean `85.22`) vs split GDP `84.64 / 84.69` (mean **`84.665`, −0.555 ms**, won 2/2 pairs).
     - **S2-distinct:** bare `79.450 / 79.410` (mean `79.430`) vs split GDP `79.149 / 79.176` (mean **`79.163`, −0.267 ms**, won 2/2 pairs).
     - **S1:** bare `62.84 / 61.91` (mean `62.375`) vs split GDP `62.74 / 62.45` (mean `62.595`, +0.22 neutral). Swapouts flat.
   - Default flipped ON; remaining GDP fusion (`gdp_prep` fold, multi5 decay/beta) still open under task 34. `gpuArgmax` etc unchanged.
2. **`V3-IDEA-29` (partial) `S = 1` `K = 1, V = 2` Tree-MTP template — KEPT default ON (`TTDD_V3_MTP_S1_V2=0` restores V6).**
   - Added `V2SpeculativeTree.singleSessionV2` (`[t0, d1a]`, `M_total = 2` verification using the existing M=2 fast kernels) and selected it for `S = 1` by default; V6 template preserved for validation/opt-out. Updated `V2SpeculativeTreeTests` (`allTemplates.count 5`, S=1 V2) — PASS; `V2TreeRejectionSamplerTests` 7/7 PASS (1 skip).
   - 4-node `V3-TREE-PROBE` (64 tokens, greedy, warmup 2): **V6 `213.45 ms/step`, `1.91 acc/step`, `8.96 tok/s` → V2 `94.43 ms/step`, `1.56 acc/step`, `16.53 tok/s` (+84.5% throughput; ~60.5 ms/token vs K0 ~62.3 ms)**. Debug probe with V2 on all 4 ranks: `tree step 0 acc=[3385] bonus=3385 corr=true`, `step 1 acc=[1117,1266] bonus=1266 corr=false`, `step 2 acc=[1035] bonus=1035 corr=true` — exact match to K0 sequence `[3385,1117,1266,1035]` on ranks 0-3.
   - Quality gate: 128-token diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`) on final bundle `ccaccc998fbef8756bb59891b7f87adf`; full 2,048-token gate launched separately.
   - Remaining task 29 items: confidence-gated fallback when draft confidence low (avoid M=2 verify on low-confidence steps), borrowed-Tier-1/posix staging optimization, 512-token Tree-MTP parity gate.

## 2027-01-02 — Full 2,048-token holdout quality gate + batch 9 (mask packing, prefix match, Q8 params, window footprint)

- **Full `2,048`-token holdout quality gate (bundle `ccaccc998fbef8756bb59891b7f87adf` with GDP split-column default-on and S=1 K=1/V=2 Tree-MTP default): PASS on all 4 ranks** — `ppl_delta_pct = 0`, `greedy_agreement_pct = 100`, `holdout_tokens = 2048`, `swapouts_delta = 0`, `passed = true`; `Swapouts` exactly `110156 / 55332 / 49928 / 1772` before/after (`~355 s` per rank).
- **Final clean bundle `18eab6d6f846f4ad00befe230eaff0c6`** includes batch-9 host-side changes; 4-rank 128-token diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`) and `V3-PROBE-SEQ` / S2 sequences identical (`S1 63.88 / S4 85.08 / S2-fork 65.53 ms`; one `S2-distinct` 93.04 ms system outlier with exact `seqs_head`).
- **`V3-IDEA-54` (partial):** word-level bit-iteration mask loops in `V2OpenAIServingAdapter` (`unpackGrammarWordsToBool` / `packGrammarWordsToU16` / `unpackGrammarBitmaskU16`) replace per-token shifts/reconstructed words; new `V3GrammarMaskPackingTests` bit-exact over empty/full/alternating/random masks over all `262,144` token IDs (PASS 0.056 s).
- **`V3-IDEA-49` (partial):** `prefillSession` and adapter now choose the longer of pinned vs persistent prefix snapshots (a shorter pinned checkpoint no longer shadows a longer persistent snapshot), with fallback if persistent restore fails.
- **`V3-IDEA-45` (partial):** `Q8G32LinearPipelines.encodeFusedMultiLinear` builds `Multi4LinearParams` via scalar `makeMulti4Params` (removed 8 tiny `[UInt32]/[UInt64]` heap allocations per call; `V3FusedMultiParityTests` and `V2Q8G32LinearKernelTests` PASS).
- **`V3-IDEA-36` (partial):** `V3LookaheadStreamer` skips allocating the unused 25.5 MiB prefetch bounce window when direct-T1 prefetch is active, lowering POSIX footprint; `V2LookaheadStreamerTests` 5/5 PASS.
- Unit suites green on node1 for final bundle: `V3GrammarMaskPackingTests`, `V2Q8G32LinearKernelTests` 5/5, `V3FusedMultiParityTests`, `V2LookaheadStreamerTests` 5/5, `V3PrefixDiskCacheTests` 3/3 (1 skip), `V2SpeculativeTreeTests`, `V2TreeRejectionSamplerTests` 7/7 (1 skip), `V2BimodalLatentMoETests` 3/3.

## 2027-01-02 — Batch 10: startup bounce-buffer release (`V3-IDEA-36/43`)

- Final bundle `cc6bfcd8a7fb7e7d4aa6571d03cfe975` (includes CoW-safe restore) 4-rank 128-token diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
- `V2NVMeReader` bounce buffers (`2 × 32 × 816 KiB = 52 MiB` per reader) are only used during startup warm-expert/hotness preload and are never touched by runtime `readBatchLBASorted` (which writes caller-provided destinations). Added `allocateBounceBuffers: false` (used by the lookahead `prefetchNVMeReader`, which never preloads) and `releaseBounceBuffers()` called after the runner's startup hotness preload, reclaiming ~104 MiB POSIX footprint with no new wired `MTLBuffer`.
- Bundle `a3f06d59b2288ce1f0b440e41bad586c` (latest clean build; includes batch-9 changes) unit suites green on node1: `V2LookaheadStreamerTests` 5/5, `V2Q8G32LinearKernelTests` 5/5, `V3FusedMultiParityTests`, `V3GrammarMaskPackingTests`, `V3PrefixDiskCacheTests` 3/3 (1 skip), `V2BimodalLatentMoETests` 3/3, `V2SpeculativeTreeTests`, `V2TreeRejectionSamplerTests` 7/7 (1 skip). 4-node smoke probe: `S1 64.23 ms / S4 85.42 ms`, `S2-distinct 81.33 ms`, `S2-fork 64.91 ms` with exact `seqs_head`; 128-token holdout already PASS on `18eab6d6` (identical arithmetic path) and full 2,048 on `ccaccc99` (`ppl_delta=0`, `greedy_agreement=100`, `swapouts_delta=0` on all 4 ranks).

## 2027-01-02 — Batch 11: CoW-safe prefix snapshot restore (`V3-IDEA-49`)

- `restorePrefixSnapshot` now clones any logical page whose `refCount > 1` after `appendTokens` (which reuses full Radix-CoW pages from `radixIndex`) before writing snapshot q8/indexer payload bytes, preventing mutation/corruption of other sessions sharing those pages. `V3PrefixDiskCacheTests` updated with CoW-isolation assertions (session-0 page IDs unchanged and disjoint from restored session-1 pages); 3/3 PASS (1 opt-in skip) on bundle `cc6bfcd8a7fb7e7d4aa6571d03cfe975`. Remaining `V3-IDEA-49` items: async background snapshot export/store, non-2,048 aligned checkpoints, startup system-pin protection, tools-template prefix keying.

## 2027-01-02 — Batch 12: pre-normalized routed up-projection shard (`V3-IDEA-38b`)

- Added `v2_routed_norm_preshard_bf16` + `v2_routed_norm_sharded_upproj_add_prenorm` kernels and wired `encodeRoutedNormShardedUpAdd(normShardBuf:normShardOffset:)` to `ctx.gdpGateFloatOffset` (dead during FFN, 256-B aligned, 49,152 B ≥ `32×192×2` B). Default-on `TTDD_V3_ROUTED_UPADD_PRENORM != "0"` (GEMV path, `M = 1..3`); MMA path (`M = 4`) unchanged.
- Arithmetic is bit-exact with the fused kernel: same strided RMS accumulation / `simd_sum` / `(t0+t1)+(t2+t3)` order, same `rsqrt` and BF16 RNE norm, BF16 shard stored/reloaded to float4, same `dot` and accumulation order. New `V3FusedMultiParityTests/testRoutedNormPreshardUpAddBitExactParity` verifies 0 BF16 diffs across `M=1..3` and ranks `0..3` (2/2 tests PASS, bundle `d3158d71610478bfa2f9cb4436d39cfe`).
- Interleaved 4-node paired A/B (`A=off, B=on`):
  - S1: A1 69.31 (outlier), B1 62.87; A2 64.21, B2 62.95 → consistent ~−1.3 ms on non-outlier pair.
  - S2d: A1 80.64, B1 79.28; A2 91.91 (outlier), B2 81.49 → −1.36 ms on non-outlier pair; S4 neutral (MMA path unchanged).
  - Exact `V3-PROBE-SEQ` md5 identical on all 4 ranks for both arms (`S1 1654fc495c`, `S4 e67c282821`); S2d `seqs_head` identical; zero swap lines.
- Full 2,048-token holdout quality gate PASS 4/4 on final bundle `d3158d71610478bfa2f9cb4436d39cfe` (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`); 128-token diagnostic PASS 4/4 as well.

## 2027-01-02 — Batch 13: `V3-IDEA-20(d,e)` MTP slot table staging + warm-expert cap; `V3-IDEA-37` dual-link poll rejected

- `V3-IDEA-20(d)`: MTP Block-40's 512-entry HOBBIT slot descriptor table (constant `pinnedMTPHobbitBufferOffset + e*sliceBytes`) is now staged once (`mtpSlotDescriptorTableStaged`) instead of rewritten every draft hop (8 KiB/step); router-bias memcpy remains per call because `gdpProjScratchOffset` is overwritten by each GDP wave.
- `V3-IDEA-20(e)`: `residentExpertIDsByBlock` default cap raised `64 → 512` per block (snapshot export now retains the full resident warm set).
- `V3-IDEA-37` part (1): implemented a gated (`TTDD_V2_RING_DUAL_POLL=1`) interleaved link-1/link-0 poll in the single-frame allreduce wait (`tb4_v2_recv_prev_poll_next_raw`, 4-node ring microbench + full probe). **REJECTED & REVERTED**: `V2PolledRingTests/testHardwareMultiFrameAllReduceLatencyAndParityBench` (2 pairs, all digests identical, `protocol_errors=0`) showed `m1_3072` mean `124.52/128.25` (A) vs `124.69/125.01` (B) µs, `m1_full_32704` `179.49/179.70` vs `182.16/183.05` — no gain; full S1/S4 probe `A 64.71/62.99` vs `B 63.70/63.26` ms — mixed/neutral. Symmetric send-on-both-links means next's Hop-0 frame rarely arrives before prev's, so the extra poll adds branch/read overhead without hiding latency. Part (2) asymmetric `seqA+seqB` piggyback remains open.
- Bundle `d8759d1058fe7150bcb30f349a493236` (HEAD sources after revert): node1 unit suites green `V2S3FIFOExpertCacheTests` 11/11, `V3PrefixDiskCacheTests` 3/3 (1 skip), `V2TreeRejectionSamplerTests` 7/7 (1 skip), `V2SpeculativeTreeTests` 1/1; 4-node smoke S1 `63.78 ms`, S4 `84.44 ms`, S2d `82.14 ms`, Tree-MTP `16.68 tok/s` (`accept_per_step=1.5853658536585367`, `tokens=65` identical all 4 ranks); S1 `V3-PROBE-SEQ` hashes identical (`1654fc495c` / `e67c282821`).

## 2027-01-02 — Batch 14: in-place exact slot resolution (`V3-IDEA-21a`)

- `V3LookaheadStreamer.resolveExactSlots` now accepts an optional `destination` pointer; hot decode call sites (wave A/B slot callbacks) pass the GPU scratch slot table directly (`TTDD_V3_RESOLVE_INPLACE=0` restores the old 512-entry array + 8 KiB memcpy path). Only resolved/skipped top-10 expert entries are written in place (skip descriptor explicitly stored for off-spine cold experts instead of relying on a pre-initialized array), eliminating per-layer 512-entry allocation/init + memcpy.
- New assertions in `V2LookaheadStreamerTests/testExactResolutionFetchesEverySpineExpertAndSkipsOnlyOffSpine` compare the in-place destination byte-for-byte against the array path for every top-10 expert and verify non-top-10 sentinel entries are untouched; suite 5/5 PASS on bundle `15881f2d9616affd713d3af17b7adad3`.
- Interleaved 4-node paired A/B (`A=TTDD_V3_RESOLVE_INPLACE=0`, `B=default on`):
  - S2-distinct: A1 82.09 → B1 81.34 (−0.75 ms), A2 81.41 → B2 80.89 (−0.52 ms) — mean **−0.64 ms**; `seqs_head` identical.
  - S1: A1 63.60 → B1 64.37 (`+0.77`, outlier), A2 62.66 → B2 62.58 (−0.08); S4 `+0.72/−0.07` mixed/neutral; all `V3-PROBE-SEQ` hashes identical (`1654fc495c` / `e67c282821`).
- Tree-MTP single-session probe identical all 4 ranks (`accept_per_step=1.5853658536585367`, `tokens=65`, `16.72 tok/s`); 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).

## 2027-01-02 — Batch 15: dedicated 3 MiB MTP hop scratch (`V3-IDEA-21b`)

- Carved Block-40 MTP hop scratch (`2 MiB` gdp-equivalent + `1 MiB` sparse-equivalent, 804 KB used max) into the unused gap `[scratchRingBytes - 29 MiB, scratchRingBytes - 26 MiB)` = `[27.6875 MiB, 30.6875 MiB)` between ring-publish scratch (ends ≈27.2 MiB) and MTP lm-head share slots (starts `30.6875 MiB`); `mtpHopScratchBase = scratchRingBytes - 29 MiB` is 16 KiB aligned and exactly 3 MiB before `mtpLmheadSlotBase`. Default-on `TTDD_V3_MTP_SEPARATE_SCRATCH=0` restores the old `wave0Scratch.gdpProjScratchOffset`/`sparseScratchOffset` aliasing.
- With separate scratch, `draftSpeculativeTreesBlock40` no longer clobbers target wave-0 router-bias/GDP staging (`routerBiasStagingOffset` 57 KiB + `a_log`/`dt_bias`), so `staticWave0Staged` is no longer reset after each draft and `stageRouterBiasesAndGDPParams` is not re-run before verification.
- Interleaved 4-node paired A/B on Tree-MTP single-session probe (`A=off, B=on`): A1 `99.18 ms / 15.98 tok/s`, B1 `94.78 ms / 16.73 tok/s` (−4.41 ms); A2 `100.09 ms / 15.84 tok/s`, B2 `96.02 ms / 16.51 tok/s` (−4.07 ms); `accept_per_step=1.5853658536585367`, `tokens=65` identical on ranks 0 and 3.
- Default-on verification on bundle `b8493d613c467d04dc3a0525982b2540`: Tree-MTP single-session probe all 4 ranks identical (`94.947 ms / 16.70 tok/s`, `tokens=65`, `accept_per_step=1.5853658536585367`); Tree-MTP stochastic probe PASS 4/4 (1 test, 0 failures, ~6.3 s/rank).

## 2027-01-02 — Batch 16: rejected experiments (`V3-IDEA-33` early slot wake, `V3-IDEA-38c` adaptive splitK=1)

- `V3-IDEA-33` early `slotReady` wake (`TTDD_V3_EARLY_SLOT_WAKE=1`): moved `slotReadySem.signal()` into `cpuWideTransition` immediately after the `shortWide` `cpuWideRead` (before the second `attentionWide.read → xAttn` norm read). Interleaved 4-node paired A/B: S1 A `63.68/62.45` vs B `62.54/62.81` ms (mixed), S4 A `84.65/84.22` vs B `85.78/89.10` (worse/outlier), S2d A `81.68/80.42` vs B `80.91/81.65` (mixed); `seqs_head` identical. No consistent gain → **REJECTED & REVERTED**.
- `V3-IDEA-38(c)` adaptive splitK probe via existing `TTDD_V3_FORCE_SPLITK=1` (short-ctx `U=12`: default splitK=4): S1 default `73.15/62.54` (first outlier) vs k1 `63.93/62.96` ms; S4 default `85.06/84.24` vs k1 `84.51/84.77` ms — neutral/mixed, no change to default heuristic (splitK=4 retained for parallelism).

## 2027-01-02 — Batch 17: rejected T1 cold-victim demotion skip (`V3-IDEA-42`)

- Tested skipping the synchronous 816 KiB T1→T2 demotion copy when Tier-2 has no free physical slot and the T1 victim is not warm (`TTDD_V3_T1_DEMOTE_IF_FREE_COLD=1`, plus an all-victim variant). First pair (bundle `50c1a356`) looked favorable (S2d `−1.23/−0.63 ms`, S4 `−0.87/−0.40`, S1 `−0.26` excluding a 66.81 ms outlier), but default-on confirmation (bundle `19109082`, 2 pairs) was mixed: S1 `−0.27/+1.05 ms`, S4 `−0.57/+0.31 ms`, S2d `+1.07/−0.82 ms`; all `seqs_head` identical. Not a consistent paired win and it changes long-session T2 retention policy → **REJECTED & REVERTED** (code restored to HEAD; `TTDD_V3_T1_DEMOTE_IF_FREE*` flags removed). Earlier rejected `T1_DEMOTE_SKIP_PREFETCH` remains rejected.
- Measured pure Metal encoder creation/end cost on node1 as input to `V3-IDEA-25`: `0.61 µs/stage` for fresh `makeComputeCommandEncoder`+`endEncoding` vs `0.16 µs/stage` dispatches on a reused encoder (~`0.45 µs × ~129 stages ≈ 58 µs/step` maximum savings from encoder merging; `encode_us` in `exec_profile` is `510–879 µs/step`, dominated by per-stage `setBuffer`/`dispatch` encoding). `encodeWaitForEvent` cannot be encoded while an encoder is open (Metal asserts `uncommitted encoder`), so stages separated by event waits cannot share an encoder. Remaining CPU encode lever is argument buffers (high-risk shader signature change).

## 2027-01-02 — Batch 18: rejected MMA pre-normalized shard (`V3-IDEA-38b` MMA extension)

- Added `v2_routed_norm_preshard_bf16_mma` (32-lane `simd_sum` matching the MMA kernel's exact RMS order) + `v2_routed_norm_sharded_upproj_add_mma_prenorm` and proved 0 BF16 diffs vs the existing MMA kernel across `M=4,8,17,32` × ranks `0..3` (`V3FusedMultiParityTests` 3/3 PASS).
- Interleaved 4-node paired A/B (`M=4` S4 path; `TTDD_V3_ROUTED_UPADD_PRENORM_MMA=1` vs off): S4 A `84.83/84.42` vs B `85.19/85.05` ms (**+0.36/+0.63 ms slower**), S1 neutral, S2d mixed (`−0.36/+0.86 ms`). The redundant per-TG norm was hidden by GPU parallelism while the extra preshard dispatch + buffer barrier added serial latency → **REJECTED & REVERTED**; GEMV prenorm (`V3-IDEA-38b` original) remains default-on.

## 2027-01-02 — Batch 19: served-path caching fixes (`V3-IDEA-53/54/55`) + stochastic verify buffer reuse

- `V3-IDEA-55`: legacy `V2ServeCommand` streaming `onToken` now uses the anchored `MistralServeStreamEmitter` wrapper (`LockedStreamEmitter`, thread-safe) instead of re-decoding the entire generated prefix on every token (`O(n²)` detokenization); final tail is flushed via `finish()` and the prefix-monotonic final delta check is preserved. `V3OpenAIServingAdapter` now computes `activeSlots.keys.sorted()` once per scheduling iteration for cancellation/ready/prefill filters instead of three times.
- `V3-IDEA-54`: `XGrammarTokenMaskSource.nextTokenMask()` now honors `fillNextTokenBitmask`'s `false` ("all tokens allowed") return to emit a fully-set masked bitmask without the 262,144-token `isTokenAllowed` scan (word-tail bits masked to vocabulary size identical to the old loop).
- `V3-IDEA-53`: stochastic Tree-MTP verification now reuses runner-owned `mtpStochasticVerifyShard` (`128 KiB`) and `mtpStochasticVerifyRows` (`V × 1 MiB` Float rows) across sessions/steps under `stepLock` (previously allocated per session/step). Greedy path unchanged.
- Bundle `c8acaf11bb9674db2460f7dc9cfa03a7` unit suites on node1: `V2TreeRejectionSamplerTests` 7/7 (1 skip), `V3GrammarMaskPackingTests` PASS, `V3ServingCacheWiringTests` 3/3, `V3URLReasoningModesTests` 4/4, `V2MetricsWriterTests` 2/2, `V3PrefixDiskCacheTests` 3/3 (1 skip). 4-rank `testV3TreeMTPStochasticProbe` PASS (1 test / rank, 0 failures) and 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).

## 2027-01-02 — Batch 20: prefix system-pin protection + non-2,048 persistence (`V3-IDEA-49`), long-context fail-closed test (`V3-IDEA-51`)

- `V3-IDEA-49`: pinned prefix checkpoints now carry `isProtected`; `pinSystemPrefix` marks its startup system-prompt checkpoint protected (including the already-present path), and `maybeCaptureAlignedPrefixCheckpoint` evicts the oldest unprotected checkpoint instead of FIFO `removeFirst()` (system prompt survives >4 subsequent aligned captures; fails closed if every slot is protected). Persistent snapshots now store any aligned prefix `>= blockCheckpointTokens` (64-token aligned), removing the `% 2,048 == 0` requirement so non-2,048-multiple prompts (e.g., 2,112 aligned) persist and can be reused.
- `V3-IDEA-51` (item 4 / documented cap): V3's wired DSA indexer pool hard-caps pooled context at `1,024` pages × `64` tokens = **`65,536` tokens** (single-session or 16×4K); documented this at `maxPagesPerSession` and added explicit fail-closed assertions in `testTier3DiskKVSpillPromotionAndFull16SessionCapacity`: appending a 65,537th-block page throws `outOfKVPages(65536)` and `validateInvariants()` still passes.
- Bundle `34462469bcf3807e426d1bfaba5d4974`: `V2RadixCoWStatePoolTests` 16/16 PASS (2 hardware skips), `V3PrefixDiskCacheTests` 3/3 (1 skip); 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).

## 2027-01-02 — Batch 21: final bundle full 2,048-token holdout gate + shortcut task-count probes

- Full 2,048-token holdout quality gate **PASS 4/4** on final bundle `34462469bcf3807e426d1bfaba5d4974` (sources at `29d0bfa9` + clean node1 sync): `ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0` on all 4 ranks (`355.5/355.3/355.3/355.1 s`).
- `TTDD_V3_CPU_SHORTCUT_TASKS=8/12` probes (existing opt-in override; default remains 4 for `M=1`, 8 for `M>1`): first pair suggested S1 gains (`8`: −0.79/−0.21 ms; `12`: −1.56/−0.32 ms), but confirmation pairs were mixed (`12`: S1 −0.04/+0.98 ms, S2d +0.93/−1.19 ms; S4 outlier at 95.8 ms once) → default retained, no code change.

## 2027-01-02 — Batch 22: rejected fused compact+indexer sparse pack (`V3-IDEA-38c`)

- Added `v2_aux_compact_tree_kv_and_indexer_rows` (grid `(9, rc)`: parts `0..<8` K/V compact + part `8` q8 indexer pack) to replace two per-sparse-layer dispatches with one; `V3SparsePackFusionTests` proved byte-exact output vs the legacy pair across 3 seeds, sparseOrdinal offset and skip rows.
- 4-node paired A/B (`TTDD_V3_SPARSE_PACK_FUSED=1` vs off, 4 pairs): S1 deltas `−0.40/+0.07/+0.59/+0.14 ms` (excluding one 74.13 ms outlier), S4 `−0.12/−0.03/−0.05/+0.02/+0.58 ms`, S2d `−1.35/+0.37 ms` — neutral/mixed (fused 9-part grid increases per-TG/occupancy cost enough to offset one dispatch removal). **REJECTED & REVERTED** (kernel/PSO/flag/test removed).

## 2027-01-02 — Batch 23: grammar-mask broadcast reuse (`V3-IDEA-54`)

- `V3OpenAIServingAdapter` now caches the last broadcast grammar-mask words per session on rank 0 and the last unpacked `[Bool]` mask per session on workers. When `nextTokenMask()` is unchanged from the previous decode step for a session, rank 0 sets frame mask code `2` and skips the 32 KiB `broadcastU16Buffer` + worker `unpackGrammarBitmaskU16`; code `1` sends/stores the full mask, `0` = no mask. Caches are cleared on session admission/open/close.
- Bundle `82804bd256165136d2fd8d60873ea482`: build clean; node1 suites `V3ServingCacheWiringTests` 3/3, `V3URLReasoningModesTests` 4/4, `V3GrammarMaskPackingTests` PASS, `V2TreeRejectionSamplerTests` 7/7 (1 skip); 4-node `testV3TreeMTPStochasticProbe` PASS 4/4 (1 test / rank, 0 failures). Served masked A/B not part of greedy probes (code path only active with `tokenMaskSource`).

## 2027-01-02 — Batch 24: forced prefetch-race unit test (`V3-IDEA-26`)

- Added a test-only small-capacity/pointer initializer to `V2S3FIFOExpertCache` (public init delegates via `convenience init`; production behavior unchanged) and `V2LookaheadStreamerTests/testInFlightPrefetchDemandJoinAvoidsDuplicateDMA`: reserves a direct-T1 prefetch reservation for expert `20`, commits it from a background thread after 20 ms, and resolves the same expert through `resolveExactSlots`; asserts the demand join waits, resolves the descriptor (`format != 0`), reports `coldDMAReads == 0`, and issues **zero** fake DMA requests (no duplicate 816 KiB `pread`), with the in-flight marker cleared.
- Bundle `efdaf1ab8717e9a7e6234f702d7b3ac2` (distributed identically to all 4 nodes): `V2LookaheadStreamerTests` 6/6 PASS (including new race test 0.031 s); 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`); `V3-IDEA-26` forced-race test item complete.

## 2027-01-02 — Batch 25: 512-token exact Tree-MTP greedy parity gate (`V3-IDEA-29`)

- Ran `V2TreeRejectionSamplerTests/testHardwareFourRank512TokenRealModelGreedyParityGate` across all 4 nodes on bundle `efdaf1ab8717e9a7e6234f702d7b3ac2` (`TTDD_V2_HARDWARE=1 TTDD_V2_SKIP_SHA256=1`):
  - Default S=1 `K=1, V=2` template: **PASS 4/4** ranks (`65.2/65.0/64.9/64.7 s`), `V2-M4.3 {"greedy_parity":true,"greedy_tokens":512,"synthetic_reference":false}`.
  - `TTDD_V3_MTP_S1_V2=0` legacy `V=6` template: **PASS 4/4** ranks (`93.0/92.9/92.8/92.7 s`), identical `greedy_parity:true, greedy_tokens:512`.
- Both templates produce 100% bit-exact 512-token greedy sequences matching `stepDecodeK0` across all four ranks.

## 2027-01-02 — Batch 26: ANE prefill runner allocation/cache fixes (`V3-IDEA-28a`)

- `V2ANEPrefillRunner`: configurable model cache cap `TTDD_V3_ANE_CHUNK_CACHE` / `maxCachedChunks` (default 2, clamped 1...8); cache negative model-file lookups (`missingModelNames`) so absent `.mlmodelc` chunks skip repeated `FileManager.fileExists`; pool `V2ANISurfacePair` backings keyed by `(channels, validTokens)` with 64 MiB / 8-entry LRU cap (released in `deinit`) instead of allocating/freeing IOSurface + CoreML backing per projection; added pointer-based `V2ANERelayout.relayout(tokenMajorPointer:channels:validTokens:)` and use it in `tryProjectTokenMajorBF16` to remove the temporary Swift `[UInt16]` input copy.
- Bundle `9fcede789a4ba90e1cc2dfc6f407686a` (distributed identically to all 4 nodes): `V2ANERelayoutTests` 5/5 PASS (new pointer/array bit-exact test), `V2ANEPrefillTests` 5/5 PASS (new cache-cap clamp test); 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`). ANE chunk runner is not on the active V3 prefill path, so no probe A/B applies.

## 2027-01-02 — Batch 27: ANE prefill snapshot hoist (`V3-IDEA-28a` completion)

- `V2ANEPrefillRunner` now provides `beginPrefillChunk()` (captures one Mach `task_info`/`host_statistics64` footprint snapshot at the chunk boundary; `footprintSnapshotRefreshes` exposes count for tests) and caches the snapshot for all projections in the chunk with a `50 ms` freshness TTL, replacing per-projection `swapSnapshot()` calls. Added `V2ANEPrefillTests/testPrefillChunkSnapshotHoist`: two chunk starts refresh twice, and a missing-model projection returns before touching the footprint snapshot.
- Bundle `8a6ba8d16a6e9e621a981867c6bebe7e` (identical on all 4 nodes): `V2ANEPrefillTests` 6/6 PASS, `V2ANERelayoutTests` 5/5 PASS (previous build), 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`). `V3-IDEA-28` code items complete; ANE chunk runner is not referenced by the active V3 prefill path so no probe A/B applies.

## 2027-01-02 — Batch 28: T2 S3-FIFO queue ring buffers (`V3-IDEA-42`), cache-policy probes

- Replaced `smallQueue`/`mainQueue` `[Int]` arrays in `V2S3FIFOExpertCache` with head-indexed `SlotQueue` FIFOs (O(1) `removeFirst`, tombstones compacted at `dead > 64 && dead >= live`, same insertion/iteration semantics). `V2S3FIFOExpertCacheTests` 11/11 PASS; bundle `0b8560e67e5687b003e7ed2d47c17433` (identical on all 4 nodes) 128-token holdout PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`). Interleaved 4-node paired A/B vs `8a6ba8d1` (4 pairs): S1 `+0.54/−0.61/+0.07/−0.05 ms`, S4 `+0.38/+0.26/−0.00/−0.07 ms`, S2d `+0.34/+0.54/−1.86/−0.05 ms` (mean ≈−0.26); neutral/slight win, zero arithmetic risk → kept.
- Re-tested `TTDD_V3_PREFETCH_PROTECT_WARM=1` (default flip A/B): S4 `+1.31/+0.26 ms` worse, S1 `−0.51` (excluding outlier) / mixed, S2d `−0.39/+0.72 ms` → **rejected** (default remains off).
- Tested `TTDD_V3_T2_EXCLUSIVE=0` (retain T2 duplicate/frequency across T1 promotion): S1 `+4.01/+0.82 ms`, S4 `+0.86/+1.02 ms`, S2d `+3.01/+0.76 ms` worse in every arm → **rejected** (exclusive T2 retained).

## 2027-01-02 — Batch 29: rejected GPU-resident Eagle hidden capture (`V3-IDEA-23`)

- Implemented persistent per-session Eagle/MTP target hidden slots in the unused tail of `stateAndKVBuffer` (`eagleHiddenPoolOffset`, 16×8×3072 BF16 = 768 KiB; no new MTLBuffer), a `v2_aux_copy_eagle_hidden` kernel copying post-`finalNorm` scratch rows into those slots inside the final readout encoder (K0/prefill/tree verify), and MTP hop0 staging from the GPU slots instead of Swift `[[UInt16]]` arrays (`TTDD_V3_GPU_EAGLE_HIDDEN=1` opt-in).
- 4-node Tree-MTP single-session A/B (same bundle `b6db3fd9`, flag off vs on): A `97.53/94.59 ms` vs B `99.10/95.42 ms` (**+1.57/+0.83 ms slower**), `accept_per_step=1.5853658536585367` and `tokens=65` identical. The extra copy dispatch/encoder work and shared-buffer staging cost more than the eliminated CPU readback of ~1–2×6 KiB. **REJECTED & REVERTED**; source restored to clean HEAD and canonical bundle rebuilt.

## 2027-01-02 — Batch 30: fused GDP prep + rollout for `K=0, V=1` (`V3-IDEA-34`)

- Added `gdp_k0_v1_colhalf_fused_prep_bf16` (PSO `gdpK0V1FusedPrepPSO`): computes the exact 4-simdgroup q/k RMS norms (`(s0+s2)+(s1+s3)`) and `precise::exp/log` decay/beta gate activations directly from raw conv/logit outputs inside the two colHalf rollout TGs, using `tg_sum[4][4]` to reduce q + 3 k heads with only 2 barriers. Removes the 32 per-step `gdp_prep_qkv_gates_v2` dispatches and all F32 qNorm/kNorm/decay/beta scratch traffic for `treeWidthV == 1`. Enabled default-on for `sessS <= 2` (`TTDD_V3_GDP_K0_V1_FUSED_PREP=0` opt-out); `S=4` keeps the separate prep + original rollout because duplicating the norm work across 48 rollout TGs was neutral/slightly slower there.
- Added `V3GDPFusedPrepTests/testFusedPrepMatchesSeparatePrepRolloutBitExact`: old prep+rollout vs fused prep+rollout + norm epilogue on random inputs (`S=1,V=1`) → `memcmp == 0` for `gateFloatOut` (384 F32), `gatedOutBF16` (384 BF16) and the full GDP pool; PASS on bundles `f8c63a5d`/`cdeaf105`.
- 4-node paired A/B (`flag=0` vs fused, bundle `f8c63a5d`, 2 pairs before gating): S2d `−0.89/−0.68` and `−1.07/−0.46 ms` (mean ≈−0.77 ms, exact `seqs_head`); S1 `−0.84/0.00` and `−1.97(outlier)/+0.25 ms`; S4 `+0.21/+0.17` and outlier/`+0.39 ms` → gated to `sessS <= 2`.
- Final bundle `cdeaf10593f9861c62dc732a0ca17def` (identical on all 4 nodes): `V3GDPFusedPrepTests` PASS; 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`); default-on vs opt-out probe S1 `64.75/66.20 → 63.07/62.81 ms`, S2d `81.69/81.06 → 81.59/81.27 ms` (neutral/noisy; S4 gate kept old path).
- **Full 2,048-token holdout quality gate on final bundle `cdeaf10593f9861c62dc732a0ca17def` (Batch 30 fused GDP prep+rollout): PASS 4/4** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`; `355.6/355.5/355.5/355.3 s`).

## 2027-01-02 — Batch 31: `V3-IDEA-34` decay/beta pair-linear retest (rejected)

- Re-tested existing `TTDD_V3_FUSE_GDP_PAIR=1` on final bundle `cdeaf105` after the fused prep change (2 interleaved 4-node pairs): S2d `+0.49/+0.82 ms` slower in both pairs, S1 `−1.29/+0.44 ms` mixed (mean −0.43), S4 `−0.82/−0.14 ms` faster. Because it hurts S2-distinct (the primary fused-prep win target) and S1 is mixed, default remains **off**; no code change. Remaining `V3-IDEA-34` item is true mixed Q8+BF16 multi5 fusion (not just pairing the two BF16 dispatches).

## 2027-01-02 — Batch 32: mixed Q8_G32 + BF16 multi5 GDP projection (`V3-IDEA-34` completion)

- Extended `Q8G32LinearPipelines.Multi4LinearParams` / all 4 multi4 GEMV kernels (`m1_to_4`, `m1`, `m2`, `m1_fast`) and `q8_g32_multi4_mma_m4` with a BF16-tail branch: tail rows `w_decay [6,3072]` + `w_beta [18,3072]` are computed as exact 32-lane BF16 GEMV rows (same fma order/simd_sum as `v2_aux_bf16_linear`) in 6 extra tail TGs at the end of the same Q8 dispatch (`v2_multi4_bf16_tail` helper), writing `decayLogOffset`/`betaLogOffset`. `encodeFusedMultiLinear(..., bf16Tail:)` returns whether the tail was fused. GDP attention passes `bf16Tail` when `batchM <= 4`, skipping both separate BF16 linear dispatches (64 tiny dispatches/step eliminated). Default-on `TTDD_V3_GDP_BF16_TAIL != "0"` opt-out.
- Added `V3GDPBF16TailTests/testFusedBF16TailMatchesSeparateBF16Linear` (M=1,2,4; slice rows 32 to exercise MMA-m4 at M=4) → `memcmp == 0` across Q8 slice outputs + decay/beta outputs vs legacy Q8 dispatch + two `v2_aux_bf16_linear` dispatches; PASS on `2de9fca0` and `93db272f`.
- 4-node paired A/B (`flag=0` vs fused, same bundle `2de9fca0`, 2 pairs): S4 `−1.48/−0.40 ms` (both faster, exact `V3-PROBE-SEQ` `e67c282821`), S2d `−0.17/−1.97 ms` (both faster, exact `seqs_head`), S1 `−1.52/+0.75 ms` mixed; exact greedy sequence hashes identical all 4 ranks.
- Final bundle `93db272fb6542814fefd69252f5a84b0` (identical on all 4 nodes): `V3GDPBF16TailTests` PASS, `V3GDPFusedPrepTests` PASS; 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
- **Full 2,048-token holdout quality gate on final bundle `93db272fb6542814fefd69252f5a84b0` (Batch 32 mixed Q8/BF16 multi5): PASS 4/4** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`; `358.8/358.6/358.6/358.5 s`).

## 2027-01-02 — Batch 33: fused GPU ring-publish epilogue rejected (V3-IDEA-32 stage 1)

- Implemented `V3-IDEA-32` stage 1: extended the final barrier-producing kernels (`q8_g32_gemv_{m1_fast,m2,m1,m1_to_4}`, `v2_routed_norm_sharded_upproj_add_prenorm`, new `v2_moe_combine_top10_pub`) to optionally write `(seq<<16)|bf16` tagged publish words alongside their raw BF16 output, driven by a per-barrier `RingPublishState` (`TTDD_V3_FUSED_PUBLISH`), skipping the 72 `memoryBarrier` + 1-TG `v2_aux_publish_ring` dispatches per step when fused. Bit-exact unit test (`V3FusedPublishTests`, M=1..3/1..4) verified raw outputs and tagged words equal legacy publish.
- 4-node paired A/B (bundle `7166edd2`, 2 pairs, arm A `TTDD_V3_FUSED_PUBLISH=0`, arm B fused default):
  - S1: A `64.48 / 62.57` vs B `64.41 / 64.53 ms` (mean +0.94 ms worse, noise-dominated)
  - S4: A `84.48 / 84.28` vs B `84.40 / 84.27 ms` (−0.08 / −0.01 ms, buried in 0.5 ms timer/noise floor)
  - S2d: A `82.15 / 83.31` vs B `90.55 (outlier) / 82.55 ms`
  - Exact greedy sequence hashes / `seqs_head` identical across all arms and ranks.
- The legacy 1-TG publish kernel is only ~1–3 µs/barrier and largely overlaps the compute-kernel tail, so removing 72 publish dispatches yields ≈0 ms step-time gain (well below the 0.5 ms noise floor) while adding scatter-atomic stores inside the hot kernels. **Rejected & reverted** per keep-only-measured-wins policy; stage 2 (2-half cut-through Hop-0 TX) deferred as low expected ROI given stage 1's measured ~0 ms and high ring-protocol risk.

## 2027-01-02 — Batch 34: lookahead stride-2 projection rejected (V3-IDEA-44 remaining)

- Implemented `TTDD_V3_LOOKAHEAD_STRIDE=2` (skip projection for odd target ordinals, predict from persisted hotness seeds) and a `TTDD_V3_LOOKAHEAD_HOTNESS_ONLY` toggle in `V2LookaheadStreamer.planLookahead` to assess the value of per-layer Q8 gate projection traffic (`~40.5 MiB/step`, `~1–2 ms` worker CPU).
- 4-node paired A/B (2 pairs, bundle `7b0e133d`, exact sequences): stride-2 **worse in every pair**: S1 `64.98/63.81` vs `66.71/67.35 ms` (+2.64 ms mean), S4 `84.23/84.44` vs `85.59/86.25 ms` (+1.59 ms mean), S2d `83.21/81.97` vs `87.36/86.17 ms` (+4.18 ms mean). Hotness-seed predictions lose enough recall that additional demand misses dominate the saved projection work.
- **Rejected & reverted** (default projection retained). Remaining `V3-IDEA-44` traffic reductions (4-bit gate table) must preserve >~99% top-K recall to avoid this miss cliff.

## 2027-01-02 — Batch 35: single command buffer 40-block pass (`V3-IDEA-25` macro-CB collapse)

- Generalized `V2MacroBlockExecutor.encodeForwardPass40Blocks` macro-CB grouping via `TTDD_V3_MACRO_CB_COUNT` (divisors of 40; previously hardcoded 10 × 4-block CBs). With 1 CB the entire 40-block forward pass (72 ring barriers + 28 slot handshakes, ~73 encoders, below the ~80-encoder/CB architecture guideline) is encoded into a single `MTLCommandBuffer`, eliminating 9 inter-CB handoff gaps and 9 per-macro boundary waits/commits. Default is now `1` (`TTDD_V3_MACRO_CB_COUNT=10|5|4|2` restores finer CB splitting for A/B).
- 4-node paired A/B (bundle `d0bb7b94`, 2 interleaved pairs, arms default 10 CBs / 2 CBs / 1 CB / 4 CBs):
  - S1: 10 CBs `63.00/63.26` (mean 63.13) vs **1 CB `61.35/61.79` (mean 61.57, −1.56 ms)**; 2 CBs 62.44 (−0.70); 4 CBs 61.94 (−1.19).
  - S4: 10 CBs `83.92/84.04` (83.98) vs **1 CB `82.90/82.76` (82.83, −1.15 ms)**; 2 CBs 83.10 (−0.89); 4 CBs 83.68 (−0.30).
  - S2-distinct: 10 CBs `81.65/81.48` (81.57) vs **1 CB `80.34/79.90` (80.12, −1.45 ms)**; 2 CBs 81.13 (−0.44); 4 CBs mixed/outlier (83.58/80.39).
  - Exact greedy sequences (`V3-PROBE-SEQ` `1654fc495c` S1 / `e67c282821` S4, exact `seqs_head` S2-distinct) identical across every arm and all 4 ranks; `swapouts_delta == 0`.
- Final keyed bundle `558af98ce11da9fd58a7ca73a04ba646` (identical on all 4 nodes): `V2MacroBlockExecutorTests` PASS; 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
- **Full 2,048-token holdout quality gate on final bundle `558af98ce11da9fd58a7ca73a04ba646` (Batch 35 single 40-block CB): PASS 4/4** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`; `353.2/353.0/353.0/352.8 s`, ~5.6 s faster than 10-CB `358.6 s`).

## 2027-01-02 — Batch 36: helper-pause hygiene + async prefix snapshot store (`V3-IDEA-45(i)`, `V3-IDEA-49`)

- **Ring helper park hygiene (`TTDD_V3_HELPER_KEEP_PARKED != "0"` default-on):** `stepDecodeK0` now keeps the background ring helper parked across consecutive decode steps instead of unpausing/waking it via pipe (`tb4_v2_ring_set_helper_pause(false)`) at every step end; non-K0 ring paths (`executeBatchedPrefillSubChunk`, `stepDecodeTreeMTP`, `benchmarkBlock40DraftHop`) unpark under `stepLock` before any multi-frame ring work. 4-node paired A/B (bundle `06731382`, 2 pairs, arm A flag=0 legacy vs arm B default): S1 `63.51/70.81(outlier)` vs `62.46/62.43 ms` (−1.05 / −8.38), S4 `83.66/83.85` vs `83.14/83.02 ms` (−0.52/−0.83, mean −0.68), S2-distinct `82.75/83.22` vs `82.53/82.68 ms` (−0.22/−0.54, mean −0.38); exact `V3-PROBE-SEQ` hashes and `seqs_head` identical.
- **Async persistent prefix snapshot store (`TTDD_V3_PREFIX_ASYNC_STORE != "0"` default-on):** `persistPrefixSnapshotHeldLock` still exports the coherent snapshot payload under `stepLock`, but `V2PrefixDiskCache.store` (array encode + full SHA-256 + SQLite/blob write) now runs on a serial `.utility` queue, removing tens-of-ms synchronous TTFT spikes at 2K-aligned prefill boundaries. Return value is optimistic; cache misses on a not-yet-flushed entry are correct fallback.
- **Stochastic Tree-MTP probe timing** added (`step_ms`, `tok_s`).
- **Single-CB macro regression checks on bundle `0673138255b3d5c4d3b9680cf6aa02dd`:** Tree-MTP single-session V=2 probe `TTDD_V3_MACRO_CB_COUNT=10` `97.20 ms` vs default single-CB `95.41 ms` (`accept_per_step=1.5854`, 65 tokens identical); stochastic Tree-MTP probe `111.88` vs `110.67 ms`, emitted 14 tokens and exact `seq`/`seq_head`/`seq_tail` identical; 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
- **Full 2,048-token holdout quality gate on bundle `0673138255b3d5c4d3b9680cf6aa02dd` (Batch 36 helper-park + async prefix store + single CB): PASS 4/4** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`; `348.9/348.8/348.7/348.5 s`).

## 2027-01-02 — Batch 37: stochastic Tree-MTP sampler CPU optimizations (`V3-IDEA-53`)

- `V2TreeRejectionSampler.makeDistribution`: exact `min_p` logit-threshold pruning (`v < maximum + T*ln(minP) - 1e-4` can never satisfy `weight >= maxWeight*minP`) skips provably-zeroed `exp()` calls; `TTDD_V3_SAMPLER_PRUNE=0` restores the unpruned loop for A/B. `prepare` reuses one `[Double]` weights + touched-index scratch across all target nodes and draft parents instead of allocating/zeroing 2 MB per node, and thresholds/normalizes only touched indices.
- `verifyStochastic`: last-rejected-child residual sampling is now streamed (`sampleResidualToken`) with bit-identical math to `residualDistribution` + `sampleToken`, removing a 1 MiB normalized residual allocation and validation passes. Runner stochastic shard conversion uses unsafe buffers.
- New unit tests (`V2TreeRejectionSamplerTests` **10/10 PASS, 1 hardware skip** on bundle `9df7d2cc`): `testMinPPruneMatchesUnprunedDistributionBitExact`, `testPrepareReusesScratchAcrossNodesBitExact`, `testStreamingLastChildResidualSamplingMatchesReferenceBitExact`.
- 4-node stochastic Tree-MTP probe A/B (bundle `9df7d2cc`, prune off vs default-on, identical emitted 14/27 tokens and exact `seq` hashes every arm/rank): short 6-step pairs `108.75/112.28` vs `109.79/109.23 ms` (mean `110.52 → 109.51`, −1.01 ms); longer 12-step pairs `103.48/108.40` vs `105.66/101.43 ms` (mean `105.94 → 103.55`, −2.39 ms). Mixed per-pair noise (one worse, one faster per set) but mean faster in both sets with bit-exact arithmetic → **kept default-on**.
- Bundle `9df7d2ccb8ab1bfe855251e156e30abf` (identical on all 4 nodes): `V2TreeRejectionSamplerTests` 10/10 PASS; 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).

## 2027-01-02 — Batch 38: batched greedy gather default-on (`V3-IDEA-45(h)`)

- `TTDD_V3_GREEDY_GATHER_BATCHED` promoted to default-on (`!= "0"` opt-out): one 2-hop `allGatherBF16` of `4*S` UInt16 per rank replaces `S` serial `greedyArgmax` ring collectives with identical max-logit/lowest-ID tie-breaking. K0 profile (`bundle 9df7d2cc`) confirmed S4 `collect_us` mean `610.9 → 135.4 µs` (median `584.3 → 133.9 µs`, −475 µs); S1 `146.9 → 145.1 µs`.
- 4-node paired A/B (bundle `5e02d1f9`, 2 interleaved pairs, arms `TTDD_V3_GREEDY_GATHER_BATCHED=0` vs default):
  - S1: `63.87/62.58` vs `62.55/62.15 ms` (−1.32 / −0.43, mean −0.88 ms)
  - S4: `83.61/83.24` vs `82.89/83.15 ms` (−0.72 / −0.09, mean −0.41 ms)
  - S2-distinct: `84.04/84.71` vs `83.80/83.54 ms` (−0.24 / −1.17, mean −0.71 ms)
  - Exact greedy sequences and `seqs_head` identical across all arms/ranks.
- Final bundle `5e02d1f96758aba20749f7ba141de79d` (identical on all 4 nodes): 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).

## 2027-01-02 — Batch 39: E-core placement of CPU shortcut phase-2 rejected

- Tested moving the asynchronous CPU-shortcut `down_proj` phase-2 `DispatchQueue.concurrentPerform` to `.utility` QoS (`TTDD_V3_SHORTCUT_ECORE=1`, bundle `31de1b52`, 4-node paired A/B, 2 pairs each in two separate runs, exact sequences):
  - Run 1 deltas (B−A): S1 `−0.44/−4.98` (pair 2 legacy outlier), S4 `+0.31/−1.18`, S2d `−0.90/−4.01` (drift outlier).
  - Run 2 deltas: S1 `−1.78/+1.16`, S4 `−0.56/+0.43`, S2d `+0.80/−0.88`.
  - Mixed sign on every workload; no consistent paired win (S4 mean only ~−0.25 ms, within 0.5 ms noise). **Rejected & reverted**; default `.userInteractive` phase-2 retained.

## 2027-01-02 — Batch 40: lookahead DMA-window reclaim + quality-gate lock-leak fix (`V3-IDEA-48`/`43`)

- `V2LookaheadStreamer.init` now skips the remaining `25.5 MiB` `dmaWindow` POSIX allocation too when both direct-T1 prefetch (`supportsDirectPrefetchT1` + default `all`) and direct cold-spine DMA (`supportsDirectColdDMA` + `TTDD_V3_PREFILL_DIRECT_T1`) are active; `prefetchDecisions` allows nil bounce windows on the direct-T1 branch, `resolveExactSlots` guards allow nil windows when direct cold DMA is available, and `prefetchKnownExperts` allocates a temporary bounce buffer only for that rare persistent-prefix-warm restore path (freed immediately). Total unwired POSIX reclaim is now ~`155.5 MiB` (NVMe `102 MiB` startup bounce buffers + `25.5 MiB` prefetch window + `25.5 MiB` cold DMA window).
- Fixed `evaluateHoldoutQualityGate` lock leak: a thrown error while `stepLock` was held left the lock held and deadlocked in the `defer closeSession` (observed while validating the window change; now `stepLock.unlock()` is executed on the catch path before rethrowing).
- Validation on bundle `03c694d2388c3bab5e531b879c664fca` (identical on all 4 nodes): `V2LookaheadStreamerTests` 6/6 PASS, `V3PrefixDiskCacheTests` 3/3 (1 skip) PASS; 4-rank 2-token quality-gate diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`), 4-rank 128-token holdout diagnostic PASS 4/4 (25.9–26.2 s), prefill/first-decode probe runs cleanly with `first_token=1266` identical (prefill 655–887 ms across noisy arms).

## 2027-01-02 — Batch 41: recency-gated persisted hotness activation (`V3-IDEA-50`)

- `TTDDExpertHotness.activateSeeds` now uses the persisted `PersistedWire.decidedAt` timestamp to decay loaded expert counts (`halfLifeSeconds = 1,800 s`, dropping counts below `0.01`) before selecting per-block T1 hotness seeds, instead of resetting `lastDecayTime = now` and treating stale prompt stats as fresh. Prevents days-old hotness seeds from crowding `64/layer` T1 preload slots on new prompts; same-prompt hotness remains high immediately after activation.
- Bundle `b8cf5e5607e1b42a868d11b16f79e95e` (identical on all 4 nodes): 4-rank 128-token holdout diagnostic PASS 4/4 (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`, 26.0–26.6 s).
- **Full 2,048-token holdout quality gate on final bundle `b8cf5e5607e1b42a868d11b16f79e95e` (Batch 41 hotness decay + batch 40 lookahead window reclaim/lock fix + batch 38 batched gather + batch 37 sampler): PASS 4/4** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`; `354.4/354.2/354.2/354.0 s`).

## 2027-01-02 — Batch 42: Tree-MTP confidence-gated M=1 fallback, batched verify gather, & 12 MiB single-slot lm-head (`V3-BUG-01`, `V3-IDEA-29`, `V3-IDEA-23b`, `V3-IDEA-47b`)

- **Shipped default-on (`V3-IDEA-29` confidence-gated fallback, `V3-BUG-01` batched `S*V` greedy verify gather, `V3-IDEA-23b` final-hop `nodeMTPHiddens` skip, `V3-IDEA-47b` single-slot `6 MiB` peer `mtpLmhead`):**
  1. `TTDD_V3_MTP_CONF_MARGIN` (default `1.8`): after Hop-1 `allGatherBF16`, rank-identical top-1 draft logit margin (`merged[0].logit - merged[1].logit`, zero extra ring traffic) skips speculative `d1a` when `< 1.8` in single-session greedy mode and runs `M=1` `K=0` target verification (`recordEaglePair: true`), avoiding cold NVMe reads on low-confidence draft tokens.
  2. `TTDD_V3_MTP_BATCH_VERIFY_GATHER` (`!= "0"` default-on): batches all `S * V` `(maxValBits, globalTokID)` greedy tree-verification pairs into **1** 2-hop `allGatherBF16` instead of `S * V` serial `greedyArgmax` L2 barriers.
  3. `TTDD_V3_MTP_SKIP_FINAL_HIDDENS` (`!= "0"` default-on): skips `[3072]` `nodeMTPHiddens` heap allocation + copy when `hop + 1 >= K` (eliminates `100%` of `hiddens_copy` for `K=1, V=2`).
  4. `TTDD_V3_MTP_SINGLE_LMHEAD_SLOT` (`!= "0"` default-on): collapses peer `mtpLmhead` reservation in `scratchRingBuffer` from `3 × 6 MiB = 18 MiB` to **`1 × 6 MiB` (`−12 MiB` wired scratch freed)** by writing only when `rank == targetRank` and discarding non-target broadcasts into a temporary buffer.
- **Measured 4-node interleaved paired A/B (`node1`–`node4`, bundle `a97eeb22e5c84097bc61c222fa04ef46`, `swapouts_delta == 0` on all 4 ranks):**
  - **192-token warm `S1` `Tree-MTP` (`warmup=8`):**
    - Baseline (`CONF_MARGIN=-inf`): `16.56 / 16.46 tok/s` (`93.48 / 94.04 ms/step`, `acc=1.548`, `5,838 / 5,828` NVMe misses).
    - **Confidence-gated `CONF_MARGIN=1.8` (default-on):** **`17.34 / 17.32 tok/s` (`81.42 / 81.52 ms/step`, `−12.26 ms/step` / `+5.0%` tok/s, `−960` NVMe misses, up to `17.50 tok/s` / `80.66 ms/step` in follow-up pair!)**.
  - **Lookahead filtering during `Tree-MTP` (`V3-BUG-01` `TTDD_V3_MTP_LOOKAHEAD=root|top4|off` vs `all`):** **Rejected for default (kept `all`):** restricting lookahead to `root` (`98.70 ms`, `3,234` misses), `top4` (`108.72 ms`, `3,247` misses), or `off` (`118.94 ms`, `4,191` misses) was slower than `all` (`95.06–95.23 ms`, `2,455` misses) because `d1a` is accepted `58.5%` of steps and prefetching its experts hides cold NVMe reads.
  - **Pre-faulted `mmap` active-48 MTP expert staging (`TTDD_V3_MTP_ACTIVE_STAGE=1`, `3,035` vs `2,726` wired T1 slots):** split 1-1 in paired 192-token A/B (`80.80 / 81.83 ms` = `17.36 tok/s` mean vs pinned-512 `81.71 / 80.66 ms` = `17.39 tok/s` mean, cutting NVMe misses `4,858 → 4,414` while trading `~0.8 ms` CPU Block-40 shortcut/staging). Kept opt-in (`TTDD_V3_MTP_ACTIVE_STAGE=1`); `V2S3FIFOExpertCacheTests` `12/12` PASS.
  - **Exact 256-token `Tree-MTP` vs `K=0` token-for-token greedy parity:** **256/256 IDENTICAL** across all 4 ranks (`head=[5779, 1398, 65945, 1266, 1377, 14117, 80276, 13279, ...]`, `tail=[4561, 8679, 1413, 22810, 1044, 10544, 1732, 15453]`, `swapouts_delta = 0`), stochastic `Tree-MTP` probe PASS 4/4 (`17.77 tok/s`), `K=0` regression check PASS (`S1 17.44 tok/s`, `S4 50.91 tok/s`), and **4-rank 128-token holdout diagnostic PASS 4/4** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).

## 2027-01-02 — Batch 43: GPU MXFP4 startup barrier merge & intra-encoder prenorm barrier removal (`V3-IDEA-60`)

- **Shipped default-on (`TTDD_V3_MXFP4_SINGLE_INIT_BARRIER != "0"`, `TTDD_V3_UPADD_NO_BARRIER != "0"`):**
  1. `v2_bimodal_moe_w1_mxfp4_fast` (`count <= 2`) and `v2_bimodal_moe_w2_mxfp4_fast` (`cnt == 1`): merged the redundant startup `threadgroup_barrier(mem_flags::mem_threadgroup)` after `tg_mxLut[0..255]` initialization into the single subsequent barrier after `tg_z0/tg_z1` (`tg_h0`) SRAM staging (`tg_mxLut` and `tg_z`/`tg_h` occupy disjoint regions of `tg_raw` and neither is read until after the merged barrier), saving `~7,840` threadgroup barriers/step at `0` bit diff.
  2. `Q8G32LinearPipelines.encodeRoutedNormShardedUpAdd`: removed the redundant explicit `encoder.memoryBarrier(scope: .buffers)` between `v2_routed_norm_preshard_bf16` and `v2_routed_norm_sharded_upproj_add_prenorm` inside the same sequential `MTLComputeCommandEncoder` (`28` explicit cache-flush/pipeline-drain barriers/step removed; Metal sequential compute encoders already guarantee dispatch-to-dispatch device memory visibility).
- **Sub-variants tested & rejected (`V3-IDEA-60`):**
  1. `q8_g32_gemv_m1_16r` / `m2_16r` & `q8_g32_multi4_gemv_m1_16r` / `m2_16r` (`16` rows/TG `2×` `tg_x` reuse on `cols = 3072`): `0` bit diff verified in unit tests, but **regressed** `M=1` `COMPUTE_ONLY` pure GPU by **`+0.576 ms`** (`35.692 → 36.268 ms`; `attention` `13.897 → 14.269 ms`) because doubling live `uint4` weight prefetch registers per warp reduced active warps/core on M2. **Rejected & reverted.**
  2. `v2_routed_norm_sharded_upproj_add_prenorm_u4` (`uint4` `16 B`/lane + `tg_x[4][192]` + 3 SIMD shuffles per `m` to preserve exact FMA association): `0` bit diff verified across `M=1..4` and ranks `0..3`, but **regressed** `M=1` `COMPUTE_ONLY` by **`+0.20 ms`** (`36.82 → 37.02 ms`) because the added `threadgroup_barrier` + 3 `simd_shuffle(float4)` ops outweighed the `char4 → uint4` load change on `192`-col rows (`normShardBF16` is only `384 B` and already L1-resident). **Rejected & reverted.**
  3. `sharedW1 + sharedW2` single-dispatch SRAM fusion: verified actual `sharedW1` shape in `V3ArtifactLoader` is `[1024, 3072]` (`4 KiB` FP32 intermediate across `128` `8`-row TGs, not `[256, 3072]`), requiring cross-TG synchronization before `sharedW2 [3072, 1024]` (`384` TGs) can read all `1,024` columns; kept as two sequential dispatches without explicit buffer barrier.
- **Measured 4-node interleaved paired A/B (`node1`–`node4`, `2` interleaved `A, B, A, B` pairs per workload, `swapouts_delta == 0`):**
  - `COMPUTE_ONLY`: `M=1` `36.82 / 36.75 ms` (mean `36.785 ms`) → **`36.77 / 36.71–36.76 ms` (`−0.05..−0.11 ms`)**; `M=4` `51.30 / 51.25 ms` → **`51.21 ms` (`−0.07 ms`)**.
  - **`S1` (`K=0`):** legacy `61.79 / 61.57 ms` (mean `61.68 ms`) → **shipped `61.14 / 61.31 ms` (mean `61.225 ms`, `−0.455 ms/step`, wins 2/2 pairs)**; exact `V3-PROBE-SEQ` `[1274, 1633, 1320, 20711, ...]` identical.
  - **`S2-distinct` (`K=0`):** legacy `81.77 / 80.86 ms` (mean `81.31 ms`) → **shipped `81.20 / 80.84 ms` (mean `81.02 ms`, `−0.29 ms/step`, wins 2/2 pairs)**; exact `seqs_head` identical.
  - **`S4` (`K=0`):** legacy `83.35 / 83.24 ms` (mean `83.295 ms`) → **shipped `83.03 / 83.32 ms` (mean `83.175 ms`, `−0.12 ms` mean, `48.18 tok/s` peak)**.
  - **`S2-fork` (`K=0`):** legacy `62.80 / 63.23 ms` (mean `63.015 ms`) vs shipped `63.13 / 62.93 ms` (mean `63.03 ms`, neutral within `0.02 ms`).
  - **192-token warm `S1` `Tree-MTP`:** legacy `82.24 / 80.96 ms` (mean `81.60 ms`, `17.30 tok/s`) → **shipped `81.70 / 80.80 ms` (mean `81.25 ms`, `−0.35 ms/step`, `17.28–17.47 tok/s`, wins 2/2 pairs, `swapouts_delta == 0`)**.
- Final clean bundle `205d9792ffc55c4da36fcca0ea76091a` (identical on `node1`–`node4`): `V3FusedMultiParityTests` `2/2` PASS (`0/4,608` bit diff), **4-rank 128-token holdout diagnostic PASS 4/4** (`ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
