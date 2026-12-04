# TTDD vs TT: why four M2s lose to one M3, and the path to 10 tok/s

TT (single Mac) reports **5.5 tok/s** for Qwen3.8-Flash-Next 125B-A6B 4-bit on a base M3 MacBook Pro 24 GB (`--ram-budget 14G`); 8-bit is 2.1 tok/s. TTDD measures **3.433 tok/s** on four M2 minis with 4× the SoC bandwidth, 4× the GPU/CPU/ANE cores, ~2× the aggregate SSD, and a network benchmarked far above the need. The cluster is losing to one Mac because its **distribution and host overhead consumes the hardware advantage**, not because the nodes are too slow.

## Per-token comparison

| Term | TT (M3 24 GB, 4-bit) | TTDD (4×M2, measured) | Comment |
| --- | ---: | ---: | --- |
| Decode | 5.5 tok/s = 182 ms | 3.433 tok/s = 291 ms | TTDD is 1.6× slower |
| GPU busy | ~113 ms/token (TT docs) | 98 ms GPU + 67 ms host waits | TTDD does a 4-way shard yet spends nearly a full-model GPU budget |
| Ring | 0 | 76–81 ms (96 collectives at ~0.8 ms) | Unique to TTDD; the largest removable overhead |
| Expert NVMe | overlapped inside GPU budget | 73–77 ms/token, serial per layer | TT overlaps; TTDD's split attempt gave no gain (3.402 vs 3.433) |
| Replicated dense stages | computed once | HC mixers, routers, PLE projections, indexers computed on **all four** nodes | 0.749 GiB/node replicated ×4; TT once |
| RAM budget | 14 GB (`--ram-budget 14G`) | ~4.5 GB usable | TT holds a larger expert working set |
| SSD | ~3 GB/s single | 1.53–1.58 GiB/s per node | Aggregate is higher, but per-layer reads are serial and unoverlapped |
| Quantization | 4-bit (routed experts 4-bit, rest as shipped) | Q4 routed experts, 8-bit dense by source conversion | Comparable 4-bit family; not the main gap |

## What the arithmetic says

- TT's whole-model token is 182 ms on one M3.
- TTDD's token is 291 ms. Subtract the in-situ ring (≈78 ms) and the extra host-wait overhead relative to TT (≈35–40 ms) and TTDD's compute+I/O is ≈173–178 ms — essentially one Mac's budget, not a quarter of it.
- The 4-way sharding is therefore being consumed by (a) 96 per-layer collectives, (b) 156 command-buffer waits/token, (c) replicated HC/router/PLE work, and (d) serial expert loads. The distributed design adds overhead faster than it removes work.
- This also explains why 20 tok/s is far away: the cluster must first get its per-token cost below one Mac's 182 ms before the 4× hardware can show up. At 10 tok/s (100 ms/token) the overhead budget is only ~50 ms for ring+host+I/O after ~50 ms of compute.

## Expert-I/O floor measured (2026-12-04)

Exact decode-only telemetry at 2,880 slots:

| Quantity | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
| --- | ---: | ---: | ---: | ---: |
| Cache hits | 22,034 | 22,034 | 22,034 | 22,034 |
| Cache misses | 8,206 | 8,206 | 8,206 | 8,206 |
| Miss bytes | 5.697 GB | 5.718 GB | 5.731 GB | 5.710 GB |
| `experts.load` | 4.780 s | 4.788 s | 4.865 s | 4.943 s |

- Hit rate **72.9%** (22,034/30,240), ~128 misses and ~89 MB per node per token, ~74 ms I/O at ~1.19 GB/s loaded.
- Per-rank I/O skew is only **0.6%** (4.708–4.778 s across runs); the straggler is not cache/SSD imbalance.
- Per-rank in-situ ring times are also equal: `attentionAllReduce` 2.316–2.400 s and `moeAllReduce` 2.514–2.658 s per 64 tokens (48 collectives each). The ~0.78–0.87 ms per collective is therefore transport/scheduling-inherent under load, not one slow rank; the back-to-back p50 is 0.44 ms. No load-balancing change can recover it; it needs a leaner transport/wakeup path or fewer collectives.
- Fitting 50 ms of I/O at 1.19 GB/s requires ≤59.5 MB/token, i.e. ~85 misses, or **≈82% hit rate**. The 2,880-slot cache is at 4.58 GB of the 5.12 GB cap; reaching 82% would need substantially more RAM.
- A lossless lower-byte store was tested on the real Q4 expert payload: zstd-19 **1.080×**, zstd-3 1.078×, lz4 **1.003×**. An 8% byte reduction saves ~6 ms/token before decompression cost — insufficient and CPU-negative.
- Any stronger reduction (Q2/Q3 experts, fewer top-k, smaller model) changes the arithmetic and cannot pass the exact 64-token parity gate; it requires an owner quality/working-set decision.

A parity-neutral QSA command-buffer merge was implemented and measured: the index FP16/raw-key copy and block pooling moved onto the GPU, the pre-attention buffer committed asynchronously, and the host wait removed. It produced the exact 64-token output but measured **3.259 vs 3.433 tok/s** — the extra GPU copy/finalize dispatches cost more than the one removed wait. Reverted.

**Conclusion:** with 8 GB nodes and the exact Q4 store, the serial expert-I/O term alone cannot fit a 10 tok/s token (50 ms) — it needs ~82% cache hits or >18% fewer bytes, neither reachable within the RAM cap. The 20 tok/s target is further out. The remaining routes are a model/quantization/working-set decision or nodes with more RAM.

## Ordered path to 10 tok/s (then 20–25)

| Step | Target | Estimated saving | Why it is tractable |
| --- | --- | ---: | --- |
| 1. Ring tail/scheduling | 76–81 → 30–35 ms | ~45 ms | 10 KiB floor is ~0.35–0.44 ms/collective; in-situ matches p95, so the tail is scheduling/peer skew, not bandwidth. Needs a leaner collective/wakeup path, not more protocol. |
| 2. Host waits / command buffers | 67 → 20–25 ms | ~40 ms | 156 waits at ~0.43 ms. Merge wherever a host readback is not required, and reduce per-CB encoding; TT proves a single-node pipeline can run near this. |
| 3. Expert I/O overlap | 73–77 → 40–50 ms | ~25–35 ms | TT overlaps streaming with compute. TTDD's contiguous split did not help because the GPU range is too small; needs async read issuing ahead of the MoE dispatch, not a same-layer split at the end. |
| 4. Replicated stages | 0.749 GiB/node ×4 → once | ~10–20 ms | HC/router/PLE are recomputed on every node. Shard or single-rank+broadcast over the fast ring; trade communication for 4× redundant compute/reads. |
| 5. GPU kernels | 98 → 70–80 ms | ~20 ms | QSA sparse attention 23 ms is the hotspot; a bit-exact barrier-pipelined kernel is still open. |

Sum of steps 1–3 alone is ≈110–125 ms saved: 291 → ~170 ms ≈ 5.9 tok/s, matching TT. Steps 4–5 plus further overlap are required to approach 100 ms (10 tok/s); 20–25 tok/s needs all five plus a larger RAM/working-set or a smaller model.

## Decisions recorded

- **MTP is deprioritized/dropped.** TT's evidence on Mac streaming shows no benefit, and TTDD's L2 K=1 measures 1.395 tok/s (20/42) versus 3.433 K=0. No MTP acceleration is claimed or pursued.
- The ring is capable; the current in-situ tail, host waits, and unoverlapped expert I/O are implementation gaps. The next work is the five steps above, each validated by the exact 64-token ledger, zero swap, and the 5,120 MiB cap.
