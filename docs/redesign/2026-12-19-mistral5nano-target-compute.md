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
