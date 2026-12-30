# V3 component measurements (fresh 4-node, 2026-12-30)

All measurements were run with release binaries on `node1`–`node4`, sequential per-node workloads, no concurrent compilers or tests. Logs on node1: `~/Downloads/TTDD/logs/v3_timings_*.log` and `v3_ring_timing.log`.

## Q8_G32 trunk linear workload (`V2-M2.1`)

| Node | M=4 GEMV | GB/s | M=6 MMA | GB/s | M=20 MMA | GB/s |
|---|---:|---:|---:|---:|---:|---:|
| node1 | 14.69 ms | 70.35 | 16.18 ms | 63.87 | 35.47 ms | 29.14 |
| node2 | 14.80 ms | 69.85 | 16.15 ms | 64.01 | 35.48 ms | 29.13 |
| node3 | 14.75 ms | 70.06 | 16.17 ms | 63.93 | 35.51 ms | 29.11 |
| node4 | 14.71 ms | 70.27 | 16.19 ms | 63.86 | 35.50 ms | 29.11 |

## 28-layer HOBBIT/Bimodal MoE (`V2-M2.2`, resident arena)

| Node | M=6 | M=20 | radix M=6 / M=20 |
|---|---:|---:|---:|
| node1 | 19.72 ms | 44.75 ms | 15.02 / 9.20 µs |
| node2 | 21.57 ms | 43.92 ms | 15.12 / 9.28 µs |
| node3 | 21.69 ms | 44.48 ms | 15.27 / 9.20 µs |
| node4 | 21.70 ms | 43.98 ms | 15.50 / 9.25 µs |

## Integrated 40-block Macro-CB (`V2-M2.4`, 10 CBs / 72 ring barriers / 28 slot handshakes)

| Node | M=6 | M=20 |
|---|---:|---:|
| node1 | 52.22 ms | 106.27 ms |
| node2 | 52.59 ms | 106.51 ms |
| node3 | 52.25 ms | 106.39 ms |
| node4 | 52.20 ms | 106.34 ms |

## NVMe F_NOCACHE two-reader 544 KiB throughput (`V2-M0.3`, 4,096 slices)

| Node | Isolated | p50 | Concurrent | p50 | GPU copy pressure |
|---|---:|---:|---:|---:|---:|
| node1 | 1.571 GiB/s | 0.643 ms | 1.578 GiB/s | 0.639 ms | 85.49 GiB/s |
| node2 | 1.575 GiB/s | 0.641 ms | 1.585 GiB/s | 0.637 ms | 85.40 GiB/s |
| node3 | 1.540 GiB/s | 0.643 ms | 1.532 GiB/s | 0.639 ms | 85.43 GiB/s |
| node4 | 1.568 GiB/s | 0.643 ms | 1.576 GiB/s | 0.641 ms | 85.86 GiB/s |

## Raw-L2 polled ring (`V2-M3.1`, 10,004 collectives, 0 errors)

| Rank | M=1 allreduce | M=6 allreduce | M=20 allreduce | event sync |
|---|---:|---:|---:|---:|
| 0 | 107.75 µs | 142.97 µs | 261.42 µs | 222.42 µs |
| 1 | 107.72 µs | 142.97 µs | 261.39 µs | 228.38 µs |
| 2 | 107.72 µs | 142.97 µs | 261.45 µs | 162.00 µs |
| 3 | 107.74 µs | 142.96 µs | 261.46 µs | 163.04 µs |

## Packing arithmetic (measured/verified model files)

- `experts_tail_v2.bin` per node: `7,985,954,816 B` = 14,336 HOBBIT slices × `557,056 B`.
- `experts_hot_v2.bin` per node: `1,907,359,744 B` = 1,472 MXFP4 × `835,584 B` + 1,216 HOBBIT × `557,056 B`.
- Duplicated total per node: `9,893,314,560 B` = `9.214 GiB`.
- Deduplicated V3 set: `1,472 × 835,584 + 12,864 × 557,056 = 8,395,948,032 B` = `7.819 GiB/node` (saves `1.39 GiB/node`).
- All-HOBBIT V3 alternative: `14,336 × 557,056 = 7,985,954,816 B` = `7.438 GiB/node`.
- MTP expert slices: `512 × 557,056 = 285,212,672 B` = `272 MiB/node`.

## V1 measured production baseline (reference)

From `docs/redesign/2026-12-25-nano-cold-decode-quality-ladder-kv-compression.md` and `2026-12-20-mistral5nano-theoretical-decode-ceiling.md`:

- 0% lossless cold single-session decode: **12.14 tok/s** (`80.24 ms/token`: ~39.66 ms GPU + ~40.6 ms ring/exposed NVMe); warm ~14–17 tok/s.
- V1 cold generation at L1=2,208 slices: ~6,016 cold SSD slices over 256 tokens (~23.5/token), ~92% effective expert hit rate.
- V1 1%–5% quality ladder: 13.80–17.76 tok/s cold; multi-stream aggregate 15.08→23.78 tok/s across 1–4 staggered streams.

## V2 failure profile (reference)

Canonical K0 probe (`TTDD_V2_K0_PROFILE=1`, `MTP_PROFILE=1`):

- S1 step ~258–364 ms, canonical `pump_us` 265–337 ms.
- `ring_poll_wait_us` 173–220 ms; `ring_collective_us` 69–117 ms; `slot_resolve_us` 26–46 ms.
- NVMe traffic 49–145 MB/step, 47–87 expert misses/step, hit rate ~80% with static top-96 pinning.
- `M4_FUSED_MMA=0` worsened K0 to 481–800 ms/step.

## V3 implementation benches (2026-12-30)

| Bench | Measurement | Notes |
|---|---:|---|
| Dedup packer `V3-T0.1` | 8,395,948,032 B/node; 21.7–29.3 s | PASS all four nodes; 1,497,366,528 B saved/node; slice parity PASS |
| Runner event round-trip (`V3-EVENT-BENCH`) | ~6 µs/event via `pollAndResolveEvent` | 28 events: 166–240 µs on slots/ring events |
| Raw-L2 ring all-reduce buffer (`V3-RING-BUF-BENCH`) | 156 µs/barrier scratch MTLBuffer; 126 µs malloc | 72 barriers = 11.3 ms; BF16 parity PASS |
| Loaded event bench (`fills_events` − `fills_only`) | +4.5–7.6 ms over 28 events | 0.16–0.27 ms/event under 64 MiB fill load |
| 40-block synthetic Macro-CB (`V2-M2.4`) | M6 52.6 ms; M20 106.2 ms | 72 ring barriers + 28 slot handshakes |
| Serial 10-CB compute-only (no ring/slot waits) | S1 46.6–48.4 ms; S4 52.3–54.2 ms | real callbacks/static descriptors; fusion improved ~1.7 ms but production regressed, reverted |
| Compute-only overlapped single CB | S1 43.5–45 ms; S4 49.3–51.1 ms | reference only, not production serialized |
| Evented mock-ring/bypass with real callbacks | S1 301.8 ms; S4 pump 1179–1437 ms* | `TTDD_V3_MOCK_RING=1 TTDD_V3_BYPASS_RESOLVE=1 TTDD_V3_STATIC_DESC=1`; *S4 V3-PROBE includes collective desync artifact; see RESULTS.md |
| Evented no-compute (`TTDD_V3_NO_COMPUTE=1`) | S1 0.74 ms; S4 1.12 ms | proves event plumbing is cheap without GPU callbacks |
| V3 production fast probe (default) | S1 249.7 ms (4.00 tok/s), S4 223.5 ms (17.90 agg tok/s) | exact cache reads, combined event pump; targets open |
| V3-M4.1 Block-40 hop | 2.54–2.69 ms batchM=4 | 4 ring ops, 0 NVMe; gate ≤1.999 ms still open |

## Barrier mechanism experiments (2026-12-30 later session)

| Experiment | Measurement | Notes |
|---|---:|---|
| Pre-ack ring waits (72 signals/waits encoded, waits pre-satisfied, no pump) | S1 45.36 ms (22.04 tok/s), S4 51.67 ms (77.42 tok/s) | Event encoding itself costs ~0 |
| Split-CB (101 on-demand CBs, no GPU wait) | wall 298–306 ms, gpu_busy 116–121 ms, encode_commit ~1.5 ms | Per-CB overhead ~0.7 ms + ~1.8 ms gap; worse |
| Hard-poll mock ring combined pump | S1 254–327 ms, pump 271–284 ms | — |
| Throttled poll `PUMP_SLEEP_US=200` mock ring | S1 124.1 ms (8.06 tok/s), S4 160.4 ms (24.93 tok/s) | Hard polling contention cuts ~2× |
| Throttled poll `PUMP_SLEEP_US=500` mock ring | S1 147.8 ms, S4 139.8 ms (28.61 tok/s) | Noise-sensitive optimum |
| Slot-only `PUMP_SLEEP_US=200` | S1 125.8–171.5 ms | 28 slot events dominate |
| Both ring+slot mock `PUMP_SLEEP_US=200` | S1 309.9 ms, S4 416.5 ms | — |
| Both ring+slot real ring `PUMP_SLEEP_US=200` | S1 305.4 ms, S4 332.6 ms | Raw-L2 collectives small vs stalls |
| usleep actual duration (node1) | 200 µs requested → ~304 µs actual | Timer granularity noted |

## Slot-flag handshake + blocking wait (2026-12-30)

| Experiment | S1 | S4 |
|---|---:|---:|
| Slot-only flag sync, block wait (`RING_SYNC=0 SLOT_SYNC=1 SLOT_FLAG_SYNC=1`) | 43.78 ms (22.84 tok/s) | 49.64 ms (80.58 tok/s) |
| Both ring+slot flag sync, block wait, mock ring | 74.83 ms (13.36 tok/s) | 95.52 ms (41.87 tok/s) |
| Both ring+slot flag sync, block wait, real ring (static/bypass) | 104.27 ms (9.59 tok/s) | 119.58 ms (33.45 tok/s) |
| Real adaptive cache exact reads, block wait + flag sync | 155.15 ms (6.45 tok/s) | 188.47 ms (21.22 tok/s) |
| GPU→CPU shared flag visibility test (`V3-GPU-FLAG`) | seen_before_completion=true, 588 µs including cold launch | — |
| Real-cache per-step NVMe bytes / misses (rank 0 log) | 32–94 MB/token; cumulative misses +70–120/step | exceeds ≤15 MB & ≤30 gates |

## Tagged publish / all-HOBBIT measurements (2026-12-30 later)

| Experiment | S1 | S4 | Notes |
|---|---:|---:|---|
| Ring+slot flag sync real cache | 114.1 ms (8.76 tok/s) | 129.3 ms (30.93 tok/s) | Sequence exact vs baseline |
| Ring+slot flag sync static/bypass mock | 63.3 ms (15.79) | 72.3 ms (55.29) | — |
| Ring+slot flag sync static/bypass real | 100.5 ms (9.95) | 117.7 ms (33.99) | — |
| Profiled static real | 93.7 ms (10.67) | 118.8 ms (33.68) | ring_collective 13.3 ms, pump 87 ms |
| All-HOBBIT no prefetch | 162.9 ms (6.14) | 189.1 ms (21.15) | 45–64 misses, 25–38 MB/token |
| All-HOBBIT prefetch | 106.5 ms (9.39) | 128.4 ms (31.16) | 34–54 misses, 14–30 MB/token |


## V3 fast-path optimization measurements (2026-12-30 later session)

| Experiment | S1 | S4 | Notes |
|---|---:|---:|---|
| M1 fused-multi attention-only (before GEMV fix, masked/extrapolated) | ~23.8 ms | — | `multi4MMAM4PSO` used for `batchM<=4`, poor M1 bandwidth |
| M1 fused-multi attention-only (after M=4-only MMA condition) | 12.4–15.9 ms | 15.3–19.0 ms | noisy masked runs; clear ~10 ms attention drop |
| CPU shortcut M1 | -4.2 ms (real-cache 8-step) | — | exact 8-token sequence; CPU 213 µs/block M1, 453 µs M4 |
| CPU shortcut M4 | — | -5.8 ms (static 4-step) | pump overlaps 4-thread shortcut with attention |
| Split MoE sync + CPU wide separate reduce (`SPLIT_MOE=1`) | -2.5 to -5 ms | -2 to -6 ms | 100 collectives vs 72; hides attention + latent allreduce |
| Current static/bypass probe (`CPU_SHORTCUT=1 SPLIT_MOE=1`, 32/16 steps) | 63.8–64.9 ms (15.4–15.7 tok/s) | 84.16 ms (47.5 tok/s) | sequence 32 tokens exact all ranks |
| Current all-HOBBIT real cache + seeds=all + prefetch (32/16 steps) | 76.7–78.1 ms (12.8–13.0 tok/s) | 90.7 ms (44.1 tok/s) | 0 swapouts, 32-token sequence exact all ranks |
| Mock-ring static fast path (floor) | 39.7 ms (25.2 tok/s) | 53.6 ms (74.6 tok/s) | raw ring + cache still open |
| Raw-L2 `TTDD_V2_RING_PARALLEL=1` | 882 ms | 885 ms | rejected helper regression |
| 512-token Tree-MTP vs K0 parity (all-HOBBIT + flags) | 61.1–61.6 s/rank PASS | — | `greedy_parity=true` all 4 ranks |
| CPU parity tests | `V3CPUShortcutParityTests` PASS (M1/2/4 all diff 0); `V3CPUWideParityTests` PASS | — | node1 release build |
| GPU spin on CPU-written shared flag microtest | deadlock (flag stayed 0) | — | CPU→GPU live buffer writes not visible to running kernel |


## Quality-gate diagnostics (2026-12-30 later)

| Config / diagnostic | Samples | ppl delta | greedy agreement | Result |
|---|---:|---:|---:|---|
| all-HOBBIT + prefetch + CPU shortcut/split | 128 | +15.86% | 81.25–82.81% | FAIL (≤0.65% / ≥98%) |
| default pinned-MXFP4 + HOBBIT tail, fast flags | 128 | +6.96% | 87.5% | FAIL |
| baseline default flags | 32 | +4.60% | 71.88% | FAIL |
| all-HOBBIT baseline before Profile0 fix | 64-step attempted | non-finite log-prob | — | FAIL (Profile0 offset bug, fixed) |
| Fused-multi M=1 vs separate linear parity | 4,608 rows | maxAbs 0 | 100% | PASS |


## Full quality gate + Profile-0 fallback (2026-12-30 later)

| Config | Samples | ppl delta | greedy agreement | Timing | Result |
|---|---:|---:|---:|---|---|
| default pinned-MXFP4 + HOBBIT tail, fast flags | 2048 | +5.0795% | 92.8711% | 569–570 s/rank | FAIL (hard gate) |
| all-HOBBIT + prefetch + shortcut/split | 128 diag | +15.86% | 81.25–82.81% | — | FAIL (hard gate) |
| Profile-0 runtime fallback (`TTDD_V3_PROFILE0=1`) | 3 S1 / 1 S4 probe | lossless (reference) | lossless | S1 173–184 ms (5.43–5.78 tok/s); S4 244 ms (16.39 tok/s agg) | quality-safe but timing far below target |
