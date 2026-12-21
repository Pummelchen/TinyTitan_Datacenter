# Mistral 5 Nano — integrated batch-2 block executor

Date: 2026-12-19

## Implementation

- `Mistral5NanoDecoderBlock.forwardBatch` accepts flat multi-token wide-residual
  streams; the wide-residual kernels already supported multiple tokens.
- `Mistral5NanoBatch2BlockExecutor` composes the batch2 kernels:
  - GDP: `decodeBatch2` (projection/wo batched, recurrence sequential)
  - Sparse MQA: `forwardBatchAllVisible` (q/k/v batched, causal KV order)
  - Dense FFN: `Mistral5NanoClampedFFNBatch2`
  - MoE: `Mistral5NanoMoEFFNBatch2` plus finish per position
  - No-FFN blocks: attention update only
- `Mistral5NanoCollectives.allReducePair` was added; the ring implementation
  uses the exact transport `allReduceFP32Pair` when payloads fit inline and
  falls back to two ordered allreduces otherwise.

## Validation

For every one of the 40 blocks (all block types), two sequential single-token
`Mistral5NanoBlockExecutor` forwards were compared with one two-token
`Mistral5NanoBatch2BlockExecutor` forward using identical initial wide-residual
streams, stub collectives, and real block weights:

- **All 40 blocks: exact equality** (`outA + outB == batchOut`)
- Covered GDP, sparse MQA, dense FFN, MoE, and no-FFN blocks
- MoE expert record provider used the real routed expert block; batch routing
  and per-token expert dispatch matched the single path

The stub collectives mean this validates the block arithmetic and kernel
composition, not the ring pair transport. A physical pair-allreduce test and a
model-level batch forward (embedding, 40-block sequence, final readout, LM head,
and MTP verification) remain.

## Next

- Exercise `Mistral5NanoRingCollectives.allReducePair` on the physical ring.
- Add a two-token model-level forward and compare its final hidden/logits with
  two single-token forwards.
- Use the two-token target path to verify MTP drafts with rejection/rollback.
