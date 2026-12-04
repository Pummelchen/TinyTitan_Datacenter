# Decode cost model and 20 tok/s feasibility — 2026-12-04

**Verdict: sustained 20 decode tok/s is not achievable on the current four-node M2 configuration.** The measured Thunderbolt message-channel ring alone consumes 82.7 ms of the 50 ms/token budget at 20 tok/s, before any compute, expert I/O, or host work. The GPU (98.2 ms/token) and expert NVMe reads (84.1 ms/token) are each about twice the entire budget on their own.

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

## 20 tok/s arithmetic

20 tok/s requires **50 ms/token**. The bottleneck floor is:

```text
96 layer collectives × 0.862 ms = 82.7 ms/token  → 12.09 tok/s ceiling from the ring alone
```

Even with a zero-cost ring at the design's original 16.8 ms assumption, the measured 98.2 ms of GPU work alone permits only 8.1 tok/s. The three measured serial components already sum to **332.6 ms/token** (2.99 tok/s ceiling before "other"), and the observed total is 420.7 ms.

To reach 20 tok/s the configuration would need, simultaneously:

- ring latency ≈ 0.15 ms/collective (5.5× better) or fewer than ~20 collectives/token;
- GPU work ≤ ~25 ms/token (4× better, including non-GEMV kernels);
- expert I/O hidden or ≤ ~10 ms/token (8× better; the 2,240-slot cache is already the measured optimum and 3,200 slots loses);
- host/command-buffer and remaining costs ≤ ~5 ms/token.

No measured component is within 3× of its required value. With 99 mandatory collectives per token, the current transport makes the target unreachable regardless of kernel optimization.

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
