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

`V3/Sources/TTDDv3/V2S3FIFOExpertCache.swift`, `V2MemoryArena.swift`, `V2ArtifactLoader.swift`, `V2LookaheadStreamer.swift`:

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
