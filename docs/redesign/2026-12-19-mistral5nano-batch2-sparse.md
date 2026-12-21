# Mistral 5 Nano — shared-sequence batch-2 sparse MQA

Date: 2026-12-19

## Implementation

`Mistral5NanoSparseMQADCP.forwardBatchAllVisible` and
`Mistral5NanoSparseAttention.encodeProjectBatch2` add a two-position all-visible
sparse-MQA path:

- q/k/v projections are batched across both inputs (one weight read each)
- Key packing, KV append, and per-position partial attention remain sequential
  so position 0 is finalized before position 1 is appended (causal KV order)
- Owned DCP rows/indexer keys and replicated all-visible KV are updated as in
  the single path

## Measurement

Real sparse block 3 weights, 3072-element inputs, persistent instances with
weight caches and reset state; three warm iterations:

| Run | Two single stages/finalizations | Batch2 sparse MQA | Speedup | Max diff |
|---|---:|---:|---:|---:|
| block 3 | 1.0620 ms | 0.9427 ms | **1.13×** | **0.0** |

Started objects were bit-exact for both attended outputs and LSE vectors.
The earlier one-off timing was slower because each iteration recreated the
objects and re-copied batch2 weight buffers; the persistent path avoids that.

## Remaining Track A work

The per-component kernels now exist for GDP, sparse MQA, dense FFN, local MoE,
and two-input GEMV. Still required:

- Routed-expert batch kernel or union dispatch (current local MoE dispatches
  routed experts per position)
- Integrated shared-sequence batch forward using paired allreduce
- Target/MTP verification with rejection and rollback
- End-to-end single-stream decode measurement
