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
