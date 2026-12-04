# Decode cost model and 20 tok/s feasibility — 2026-12-04

**Verdict: 20 tok/s is not achieved, but the ring is not the reason.** The intended Thunderbolt transport is TB4Net's raw L2 dual-channel ring: a 2-hop destination receives data over both TB4 NICs simultaneously, so 2-hop throughput/latency equals 1-hop, and the core reports up to ~77 tok/s of ring capability. The raw L2 path measures 180–257 µs round trips here, and the repository's native 2-hop measurement was 171.8 µs p50 loaded. TTDD's **current production adapter is UDP** (`AF_INET/SOCK_DGRAM` over 10.44.x) and costs 862 µs per collective; that is an adapter defect and also violates the stated no-TCP/UDP ring requirement. The dominant measured costs are command-buffer/GPU work (98.2 ms GPU + 67.5 ms host), demand-only expert NVMe (84.1 ms), and the remaining 88.1 ms.

This document replaces informal per-token attribution with decode-only measurements. It does not change the frozen reference, tolerances, placements, or the deployed production binary.

## Method

- Binary: diagnostic build of `main` commit `3d872d1d` with `TTDD_GPU_PROFILE=1` and decode-boundary telemetry reset (`7f580038…`). Production remains `b6c8f12b…` (receipt `404faa53`).
- Configuration: four ranks, 256-token prompt, 64 generated tokens, 16 warmup steps, 47 measured steps, 2,240-slot cache, K=0, TB4Net transport.
- `TTDD_GPU_PROFILE=1` records, per operation, the number of command buffers, host commit-to-completion wall time, and Metal `gpuStartTime`/`gpuEndTime`.
- The timing ledger is reset after prefill. Before this change it included the 256 single-token prefill passes, which made the ledger unusable for per-token attribution.
- Ring: `ttdd bench-ring --rounds 120 --payload-bytes 10240` on all four ranks, zero errors and zero retransmissions.

## Measured decode cost (per token)

| Component | Cost | Notes |
| --- | ---: | --- |
| Total decode | **420.7 ms** | 2.427 slowest-rank tok/s, 64 tokens |
| Command-buffer wall | 165.8 ms | 156.5 command buffers/token |
| — of which GPU time | 98.2 ms | Metal `gpuStartTime`–`gpuEndTime` |
| — of which host/launch | 67.5 ms | encode, readbacks, and wait wakeups |
| Expert NVMe (`experts.load`) | 84.1 ms | demand-only; 2,240 slots |
| Ring (96 × 10 KiB all-reduce) | 82.7 ms | measured p50 0.862 ms/collective |
| Other (PLE, embedding, LM head, cache, routing, CPU HC) | 88.1 ms | residual |

GPU time by phase (ms/token): `qsa.score_select_attn_out` 30.2, `gdn.fused` 28.6, `hc.write_read_router` 19.2, `moe.routed_overlapped` 11.3, `qsa.hc_qkv_kv8` 7.1. The pure GEMV math in the microbenchmark is only ~18–20 ms/token at 67–90 GiB/s, so the gap is per-dispatch latency and non-GEMV kernels, not weight bandwidth.

An empty command buffer costs 146 µs commit-to-completion; six 2,560×2,560 GEMVs in one buffer cost 590 µs versus 1,716 µs as six separate buffers. Reducing dispatch boundaries is therefore a real lever, but the two ring dependencies per layer bound how far that can go.

### QSA phase attribution (2026-12-04, diagnostic split)

`TTDD_GPU_PROFILE_SPLIT=1` (off by default) splits `qsa.score_select_attn_out` into four command buffers. On the parity-safe kernel, GPU time per token was:

| Sub-phase | GPU ms/token |
| --- | ---: |
| `qsa.sub.sparse_attn` | **23.0** |
| `qsa.sub.pooled_score` | 7.2 |
| `qsa.sub.out_proj` | 3.1 |
| `qsa.sub.select` | 0.1 |

The aggregate 30.2 ms is therefore dominated by the sparse-attention decode kernel (one threadgroup per local head, two threadgroup barriers per visible key), not by the indexer score. Raw attribution JSONs are on the nodes as `benchmark-results/qsa-split2-rank*.json`; the nodes were powered down before they could be copied into `benchmark/results/`.

Two attempted kernel optimizations were rejected:

1. **Parallel indexer score (one 128-thread threadgroup per pooled block, exact reduction order).** Passed the 5/5 gate but produced no gain: the aggregate QSA GPU time stayed ~29 ms and the run measured 2.97 tok/s versus 3.190. Reverted.
2. **Two-pass sparse attention (parallel per-key dots + exact online-softmax recurrence).** Reached 5.0–5.7 tok/s and passed the 12-token gate, but the 64-token ledger diverged at token 2 (`[5513, 12, 4394, …]` instead of `[5513, 6, 220, …]`) because FP32 reassociation in the attention path changes the trajectory. Reverted as a parity failure.

Rule reinforced: the 5-token gate is not sufficient for a kernel change; the 64-token ledger's exact token array is required. Any sparse-attention rewrite must be bit-exact to the existing per-key online recurrence, including compiled arithmetic, not merely mathematically equivalent.

### In-situ per-phase wall attribution (2026-12-04, `stepDurationsSeconds`)

Decode-only per-step timings (sum equals the full decode time exactly), 64 tokens, seconds by rank and ms/token:

| Phase | Rank range (s/64) | ms/token |
| --- | ---: | ---: |
| `cacheLoad` (expert NVMe) | 5.38–5.63 | **84–88** |
| `qsa` (host + GPU) | 2.92–2.97 | 46 |
| `moeAllReduce` (L2 ring) | 2.51–2.81 | 39–44 |
| `gdn` | 2.69–2.73 | 42 |
| `attentionAllReduce` (L2 ring) | 2.34–2.41 | 37 |
| `routerTop10` (HC write/read + router + top-k) | 2.10–2.13 | 33 |
| `routedQ4Partial` (MoE GPU) | 1.98–2.03 | 31 |
| `mlpHCWrite` | 0.11 | 1.7 |

The two ring phases total **76–81 ms/token in situ**, versus the 0.44 ms/collective × 96 = 42 ms measured by the back-to-back ring benchmark. The difference matches the benchmark's **p95 (~0.78 ms)**, i.e. loaded tail/peer-skew latency, not local wakeups. `cacheResolve` is negligible; expert I/O and the in-situ ring tail are the two largest terms.

A bounded busy-spin before the condition wait was tried to attack wake latency and **rejected**: it contends with the receiver thread for the channel mutex, and the ring p50 regressed from 432–451 µs to **843–917 µs** (p95 1.9–2.2 ms). The spin was reverted; the protocol is unchanged. A second attempt using lock-free atomic READY/DONE flags also regressed (**840–915 µs** p50, p95 up to 3.6 ms): the extra spinning threads compete with the receiver/scheduler. Both are recorded as rejected.

The command-buffer completion mechanism was measured on node1: `waitUntilCompleted` **147.2 µs** versus `MTLSharedEvent` wait **128.4 µs** for an empty buffer. The 19 µs saving is ~3 ms/token across 156 waits — real but far too small to change the per-token budget, and not adopted.

After these experiments, the per-layer arithmetic is: 96 collectives at the transport floor (~0.44 ms) = 42 ms, host waits at their floor (~0.14 ms × 156) = 22 ms, expert I/O 73 ms, GPU 98 ms. Even with the ring and host at their floors, serial I/O plus GPU already exceeds 100 ms/token (10 tok/s) before overlap. Reaching 10 requires **overlapping expert I/O with compute/ring** and cutting the ring tail toward ~20 ms; the remaining levers are architectural, not micro-tuning.

### Remaining ceiling and the 20 tok/s decision

After the L2 transport work, the measured decode is 3.190 tok/s (production release `fc9d218c`; 2.969 on a fresh post-reboot revalidation) with exact output and zero swap. The remaining floor is expert streaming, not the ring or the CPU:

- 20 tok/s = 50 ms/token.
- Raw L2 ring floor: 96 × 0.18 ms ≈ 17 ms/token.
- Measured expert NVMe: 84 ms/token; at the measured 1.62 GiB/s per node the floor is ~78 ms for the current ~136 MB/token of expert bytes.
- Even with a **zero-cost host path and a zero-cost GPU**, the ~78–84 ms expert-I/O floor caps decode at **~11.9–12.8 tok/s**.
- To fit expert I/O inside 50 ms at 1.62 GiB/s, a token may read at most ~81 MB, i.e. the hit rate must rise from roughly 60% to ~76%, or experts must be RAM-resident (not possible in 8 GB).
- MTP can amortize expert bytes across a verification batch, but on the pipelined L2 release K=1 still measures **1.395 tok/s** (20/42 accepted, 64 exact tokens, zero swap), slower than K=0.

Consequently, ≥20 tok/s requires a model/hardware/architecture decision (more RAM/bandwidth, a smaller working set, or a different execution scheme), not another kernel micro-optimization. The ring correction remains: the ring itself is capable of ~55–77 tok/s and is not the blocker.

## Ring capability vs the current adapter

The Thunderbolt ring is not the hardware limit. Measured on these nodes:

| Path | Measurement |
| --- | --- |
| TB4Net L2 dual-channel ring (required design) | 2-hop is **equal to 1-hop** because both TB4 NICs carry the destination's data simultaneously; core capability up to ~77 tok/s |
| Raw L2 Thunderbolt (EtherType `0x88B5`, hardcoded MACs, BPF) | **180 µs min / 257 µs avg** 64-byte round trip, 39.84 Gb/s one-hop |
| Native Swift 2-hop ring (V2 audit, TCP_NODELAY) | **171.8 µs p50 loaded**, 18.09–18.63 ms full-token comm (~55 tok/s) |
| TTDD L2 channel (implemented 2026-12-04) | **766 µs p50 per collective** → 73.5 ms/token |
| Removed UDP adapter (historical) | 862 µs p50 per collective → 82.7 ms/token |
| Raw UDP echo on the same links | 360–420 µs p50 |

The 82.7 ms/token figure is the **current UDP adapter**, not a ring ceiling. TTDD's requirement is **no TCP/UDP on the ring**, and the current `Sources/TB4NetC/TB4NetMessageChannel.c` violates it by opening `AF_INET/SOCK_DGRAM` sockets. The vendored TB4Net snapshot exposes only the standalone L2 benchmark and an IP/TCP router; it does not contain the dual-channel L2 transport library, so wiring the required path needs the current TB4Net core source. Replacing the adapter removes ~65 ms/token at the current collective count.

## 20 tok/s arithmetic

20 tok/s requires **50 ms/token**. With the required dual-channel L2 ring (2-hop = 1-hop; 171.8–257 µs per collective measured on the raw path), the ring costs ~16.5–24.7 ms/token and is not the binding constraint. The measured non-ring costs are:

- GPU 98.2 ms (pure GEMV math is only ~18–20 ms at 67–90 GiB/s; the rest is dispatch and non-GEMV kernels);
- command-buffer host/launch 67.5 ms over 156.5 waits;
- demand-only expert NVMe 84.1 ms, with a ~78 ms/token floor at the measured 1.62 GiB/s per-node read rate;
- other 88.1 ms (PLE, embedding, LM head, cache, routing, CPU HC).

Even with a free ring, those measured costs sum to ~338 ms/token. Reaching 50 ms requires roughly 4× less GPU/host work **and** eliminating or amortizing expert streaming; the expert-I/O floor alone (~78 ms) exceeds the budget. The 2,240-slot cache is already the measured optimum (3,200 loses), and predictive prefetch cannot hide the misses (below). Batching multiple tokens per verification step would amortize both weight reads and expert I/O, but the measured MTP acceptance (K=3: 23/118) is far too low to reach 20 tok/s.

So: **20 tok/s is not achieved; the ring is capable; the gaps are GPU/host dispatch overhead, expert I/O, and MTP acceptance.** It is not proven impossible by the ring, but it is not reachable by kernel micro-tuning alone. The immediate transport requirement is to replace the UDP adapter with the TB4Net L2 dual-channel path.

## Predictive prefetch A/B — rejected

`TTDD_PREFETCH_MAX=6` (previous-token routing prediction) was measured against 0 in an interleaved same-binary A/B:

| Pair | A (depth 0) | B (depth 6) | B−A |
| --- | ---: | ---: | ---: |
| 1 | 2.427330 | 2.278743 | −0.148587 |
| 2 | 2.452982 | 2.386348 | −0.066634 |

Both deltas are negative; mean −0.1076 tok/s. `experts.load` is unchanged (5.38 s vs 5.42 s). The mechanism is measurable: with depth 6 the run produced **17,484 predictions and 0 scheduled prefetch reads**, because the predicted experts are the previous token's routes, which are already cache-resident. The misses are the unpredicted experts. Demand-only remains the qualified profile.

## What is still worth doing

These reduce real cost but cannot close the gap to 20 tok/s alone:

1. QSA indexer scoring is dispatched as one threadgroup with **one thread per pooled block**; it costs 30.2 ms/token at 256 context and will grow with context. Parallelizing it changes FP32 reduction order, so it requires a selection-parity gate against the frozen QSA tolerance.
2. Command-buffer merging and fewer waits: 156.5 waits/token at ~0.43 ms of non-GPU cost each.
3. Larger expert-read overlap is blocked by dependency order: routing is known only after the attention all-reduce, so the per-layer expert reads cannot be issued earlier; cache capacity is already optimal.
4. Transport control latency (START/READY, FIN/DONE) is in TTDD's own message channel, not the immutable vendor core, but the earlier early-data prototype failed induced-loss recovery tests. Any change needs fault-injection qualification and paired release measurement.

## Owner decision required

The 20 tok/s gate is a hardware/architecture constraint, not an optimization backlog item. Reaching it requires at least one of:

- a different transport/partitioning that removes most of the 99 per-token collectives, or a transport with substantially lower control latency;
- nodes with more compute and memory bandwidth, or a model that keeps experts resident;
- a revised decode-speed target for 4× M2 8 GB.

Until one is chosen, the project should report the measured baseline (2.427 tok/s in this diagnostic configuration) and the ring/GPU/NVMe floors rather than treating 20 tok/s as a completable milestone.

## Evidence

- `benchmark/results/2026-12-04/decode-cost-model-summary.json`
- Baseline: `benchmark/results/2026-12-04/ab-prefetch-r1-a-rank*.json`
- Prefetch B: `benchmark/results/2026-12-04/ab-prefetch-r2-b-rank*.json`, `ab-prefetch-r4-b-rank*.json`
- Decode telemetry: `benchmark/results/2026-12-04/decode-telemetry-baseline-rank*.json`, `decode-telemetry-prefetch6-diag-rank*.json`
- Ring: `benchmark/results/2026-12-04/ring-10k-rank*.json`
