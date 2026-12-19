# Mistral 5 Nano — batch-4 BF16 GEMV

Date: 2026-12-19

## Implementation

`Mistral5NanoBatch4GEMV` is a four-input BF16 GEMV kernel for the batch4+
target path:

- One weight-row read per four input vectors
- Four output vectors
- Same 4-row-per-threadgroup, 16-row tile and 256-column unrolled layout as
  the batch2 kernel
- Scalar fallback for unaligned shapes

## Validation

Real `mistral5nano-fast` LM-head weights, rows 65,536, columns 3,072, on node1:

- Four single `Mistral5NanoBF16LinearKernel.gemv` calls: **17.75 ms**
- One batch4 GEMV: **4.72 ms**
- Speedup: **3.76×**
- Max diff against four separate GEMVs: **0.0**

This is a component result, not yet an end-to-end model result. The batch4
kernel is the first primitive for the approved batch4+ target rewrite; next
steps are batch-4 GDP, sparse MQA, dense FFN, MoE, block/model forward,
state/rollback, and K=3 verification.
