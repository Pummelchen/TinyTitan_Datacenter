# Mistral 5 Nano target-compute redesign

## Goal and authorization

The new target-compute goal explicitly authorizes a different target
architecture and batch execution model, including deeper cross-token MoE expert
batching/compression and avoiding repeated expert reads. Verification work is
out of scope. The prior batch8/speculative evidence remains in
[the batch8 track](2026-12-19-mistral5nano-batch8-gemv.md).

## Batch8 K=7 expert-read profile

Recent physical four-rank K=7 run (64 generated tokens, canonical prompt,
`--batch8-speculate 1`):

- target forward: 36.77 s
- rollback replay: 31.55 s
- decode wall: 70.80 s
- expert-record reads: **77,000**
- aggregate expert-read time: **272.1 s** (across concurrent threads)
- read volume: **64.3 GB per rank** at 835,584 B/record

The aggregate read time exceeds wall time because reads overlap; nevertheless
the reads dominate. A single-token 64-token baseline performs 17,920 expert
reads (14.97 GB) in ~6.99 s. Target K=7 performs **4.3x** the reads and only
~**1.22 GB/s** target-mode read throughput during target calls versus
~**2.14 GB/s** for the single-token baseline.

The extra volume comes from rejected target positions and rollback replay
(verification is out of scope here), but even an all-accepted target call has a
throughput shortfall: eight independent token prefetches contend on the shared
expert cache and its capacity-1/record path.

## Next architecture experiment

Replace eight independent per-token expert prefetches in a batch8 MoE block
with one cross-token union prefetch:

- compute the union of expert IDs selected by the eight positions;
- read each unique expert record once, with dedicated concurrency;
- serve per-position routed-expert inputs from the union buffers (two tokens
  sharing an expert reuse the same record); and
- measure both expert-read throughput and full target per-token cost.

The union removes only ~7% of records at batch8, so the main expected win is
I/O scheduling/cache-contention removal. Compression or a larger target batch
is required if the union alone cannot reach parity with the single-token
2.14 GB/s path.

## Cross-token union prefetch and streaming readiness

Implemented a toggled union path in the batch8 block
(`MISTRAL5NANO_EXPERT_UNION=1`): unique expert records are read once, then
shared by every position that routed to them. The initial version waited for
the whole union before any token's routed computation; this was replaced with
per-token streaming readiness (`Mistral5NanoUnionExpertPrefetch`).

Physical K=7 results (64 tokens, canonical prompt):

| Path | Expert reads | Target | Rollback | Decode | Tok/s |
|---|---:|---:|---:|---:|---:|
| Per-token prefetch + trace | 77,000 | 36.77 s | 31.55 s | 70.80 s | 0.904 |
| Union, full barrier, 8 workers | 50,421 | 94.65 s | 72.49 s | 171.35 s | 0.374 |
| Union, full barrier, 32 workers | 50,421 | 66.83 s | 52.61 s | 122.65 s | 0.522 |
| Union, streaming, 32 workers | 50,421 | 31.85 s | 24.46 s | 58.63 s | 1.092 |
| Union, streaming, 64 workers | 50,421 | 32.30 s | 24.97 s | 59.70 s | 1.072 |

The streaming union is exact (`maxdiff=0` for batch8 block/model tests), but
the target time is still ~31.9 s and ~1.09 tok/s overall—no material
improvement over the pre-union K=7 result. Union removes duplicate reads but
does not raise target expert-read throughput enough; target per-position cost
remains ~0.166 s, above the 0.109 s single-token baseline.

Native expert records are not usefully zlib-compressible:

- `experts.bin`: zlib level 1 ratio 0.961, level 6 ratio 0.958
- `trunk.bin`: ~0.78-0.79 (not the per-token routed-expert path)

So a generic entropy codec alone will not close the target gap.

## Next target-compute lever

The remaining target-side options are:

- larger cross-token target batches (16/32/64) to increase union overlap and
  amortize expert reads; batch8 overlap is only ~7%; or
- a target execution model that raises I/O throughput toward the single-token
  path (~2.14 GB/s) and/or removes MTP-model memory pressure from the target.

## Direct target reads and memory pressure

A direct-read target mode (`MISTRAL5NANO_TARGET_DIRECT_READ=1`) bypassed the
capacity-1 LRU cache for target expert records. K=7 with streaming union and
32 workers:

- target forward: 32.45 s
- rollback: 25.12 s
- decode: 60.04 s
- throughput: **1.066 tok/s**

No gain. The cache record path is not the limiting factor.

Swap usage during a default K=7 run rose from 562.38 MB to 763.12 MB (total
swap 2048 MB). This is consistent with some memory pressure from loading the
batch8 target and MTP model together, but it is not yet isolated as the cause
of the ~1.3 GB/s target I/O throughput.

## Target-only context benchmark (no MTP)

Added a target-only benchmark (`MISTRAL5NANO_BATCH8_TARGET_BENCH=1`) that loads
only the batch8 target, prefills the canonical prompt, and times 24 batch8
target calls (192 positions) with no MTP model loaded.

- 24 calls: **29.86 s**
- per call: **1.244 s**
- per position: **0.156 s**

The K=7 target with MTP loaded was ~0.166-0.168 s/position, so MTP memory
pressure accounts for only ~6-7% of the target cost. The target itself is still
above the 0.109 s baseline.

Target expert bytes per position at batch8 union are ~216 MB (74 unique records
per block x 28 blocks x 835,584 B / 8 positions), which at 0.156 s/position is
~**1.38 GB/s**. The single-token baseline reaches ~2.14 GB/s. The target is
therefore still I/O-throughput-bound; MTP memory is not the primary cause.

## Remaining architecture lever

Raising target batch size (16/32/64) increases union overlap: batch8 overlaps
only ~7%, batch16 ~14%, batch32 ~24%, batch64 ~42%. Batch64 would reduce
expert bytes per position enough to approach the baseline even at the current
target throughput, but it requires a new cross-token target block/model that
keeps the decoder state updates sequential while sharing MoE expert reads over
the larger batch. This is larger than the batch8 union work already completed
and is the next architecture step.

## Target-only reader/overlap knobs

Target-only (no MTP) 24-call benchmark, canonical prompt prefill:

| Configuration | s/call | s/position |
|---|---:|---:|
| Default per-token prefetch | 1.244 | 0.156 |
| Sorted expert reads + 8 workers | **1.203** | **0.150** |
| Union prefetch, 8 workers | 1.423 | 0.178 |
| F_NOCACHE + read-ahead off | 1.505 | 0.188 |
| Serial per-token expert fetch | 1.719 | 0.215 |

Concurrency is beneficial; serial fetch is much slower. The best target-only
reader configuration is still 0.150 s/position, above the 0.109 s baseline.

The target therefore cannot be fixed by cache bypass, read-ahead flags, or
prefetch serialization. The remaining architecture lever is a larger
cross-token target batch to increase union overlap (batch64 ~42%) or a
different target execution model that amortizes expert reads per position.

## Single-token target expert-cache/reader tests

Normal 64-token single-stream decode, canonical prompt, current build:

| Configuration | Tok/s | Decode | Cache hits/misses |
|---|---:|---:|---:|
| Default (cache 1, workers 4) | **8.994** | 7.116 s | 106 / 24,814 |
| Sorted reads + 8 workers | 8.537 | 7.496 s | 142 / 24,778 |
| Expert cache 4 slots | 8.065 | 7.936 s | 970 / 23,950 |
| Expert cache 16 slots | 6.941 | 9.221 s | 9,557 / 15,363 |

The 9.16 baseline remains the historical reference; the default in this session
measured 8.994 tok/s. Deeper target expert caching increases hits but reduces
throughput, and sorted/prefetch-worker tuning also hurts the single path. The
target cache/reader path is not the route to reducing target cost.

## Status

Target-only batch8 remains the best isolated target measurement at
~0.150 s/position; the single-token default is ~0.111 s/position in this
session. Cache/reader tuning cannot close the gap. The remaining architecture
lever is the larger cross-token target batch (batch64 ~42% union overlap) or a
different target execution model that amortizes expert reads per position.

## Prefetch-worker check and blocking condition

Single-stream decode with 8 prefetch workers alone: 8.372 tok/s (7.644 s
decode), worse than the 8.994 tok/s default. The default cache/reader
configuration remains best.

Target-only batch8 is 0.150 s/position (best reader settings) or 0.156 s/position
(default); the single target is ~0.111 s/position in this session. The only
remaining way found to lower target-only cost materially is a much larger
cross-token target batch (batch64, ~42% expert-union overlap). At batch64 the
target call would need 64 candidate positions; the current depth-3 MTP head
cannot propose 64 useful candidates (K=7 acceptance is already only 41/168),
and verification work is explicitly out of scope for this goal. Therefore the
target-only and end-to-end throughput criteria cannot both be satisfied with
the current target/MTP architecture.

## Batch64 target implementation and result

Implemented `Mistral5NanoBatch64Model`: a block-major driver over the existing
batch8 block kernels. All eight 8-token chunks pass through a block before the
next block; decoder attention/GDP state still advances sequentially across the
chunks. The caller supplies an expert cache large enough for the 64-position
union (512 slots/block in the benchmark) and a reset closure that clears the
cache at each block boundary.

Physical validation on all four ranks:

- batch64 block-major output matches eight sequential batch8 forwards for 64
  tokens: **maxDiff=0, hiddenDiff=0** on every rank
- target-only benchmark (no MTP, 64 positions after canonical prompt prefill):
  - rank0 6.2801 s (0.0981 s/position)
  - rank1 6.3099 s (0.0986 s/position)
  - rank2 6.3127 s (0.0986 s/position)
  - rank3 6.2911 s (0.0983 s/position)
  - all below the **0.109 s/position** historical single-token baseline

This is a target-only result by explicit user scope: there is no 64-position
draft source, and end-to-end single-stream throughput/verification is out of
scope. The target architecture reaches the target-only floor by sharing expert
reads across all 64 positions.

## Realistic 64-token validation

Generated a real 64-token continuation from the canonical single-stream prompt
and used it as the batch64 target input instead of cyclic prompt tokens.

Physical four-rank batch64 exactness against eight sequential batch8 forwards
on that realistic stream: **maxDiff=0, hiddenDiff=0** on every rank.

Target-only batch64 results on the realistic stream:

| Reader config | Rank0 | Rank1 | Rank2 | Rank3 |
|---|---:|---:|---:|---:|
| Default | 0.1097 | 0.1098 | 0.1089 | 0.1097 s/pos |
| Sorted + 8 workers | **0.1066** | **0.1078** | **0.1066** | **0.1072 s/pos** |

Sorted reads + 8 workers are below the 0.109 s floor on all four ranks with
~2-3% margin.

Cache/memory instrumentation at the sorted+8 setting (rank0):
expert-cache hits 16,141, misses 9,059; maximum resident bytes 3,169,730,560.

The earlier 0.0981-0.0986 s/position result used cyclic prompt tokens and was
optimistic due to repeated-token expert reuse. The realistic stream is the
correct target-only reference.

Next step for the batched-serving goal: extend the block-major driver from one
64-position sequence to multiple independent sequences with per-sequence
decoder state, then validate exactness and batched throughput.

## Batched serving with independent sequence state

The batch8 block executor now holds an array of attention states, one per
independent sequence, while FFN/MoE kernels are shared. Sparse and GDP
attention projection-weight caches are shared per block across all sequence
states (the per-state duplication was the dominant serving cost).

Serving geometry: 8 independent sequences x 8 token positions = 64 total
positions, using the same realistic token stream split into eight sequences.

Physical four-rank serving exactness against independent batch8 references:
**maxDiff=0, hiddenDiff=0 on every rank**.

Steady-state result (warm-up pass then timed second call, shared weight caches):

| Rank | Warm | Steady | s/position | Positions/s |
|---:|---:|---:|---:|---:|
| 0 | 7.891 s | **6.382 s** | 0.0997 | 10.03 |
| 1 | 7.481 s | **6.808 s** | 0.1064 | 9.40 |
| 2 | 7.482 s | **6.811 s** | 0.1064 | 9.40 |
| 3 | 7.489 s | **6.797 s** | 0.1062 | 9.42 |

The historical single-stream baseline is 9.16 tok/s (0.109 s/position). The
batched-serving target is below that per-position floor on all ranks and
slightly above it in aggregate position throughput.

Cache/memory during steady state: ~10,700 hits / ~7,200 misses per rank;
max resident memory 2.51-2.76 GB.

Before weight-cache sharing, 2x32 serving was 23-25 s and 8x8 exceeded 80 s on
a second call; sharing projection weights reduced 2x32 to 6.4-7.7 s and 8x8 to
6.4-6.8 s. This is a target-only serving result; no end-to-end MTP/verification
path is claimed.
