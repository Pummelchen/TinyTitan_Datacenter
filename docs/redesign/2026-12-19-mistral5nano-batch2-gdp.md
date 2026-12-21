# Mistral 5 Nano — shared-sequence batch-2 GDP attention

Date: 2026-12-19

## Implementation

`Mistral5NanoGDPAttention.decodeBatch2` computes two sequence positions in one
GDP decode:

- Batching of the fused q/k/v/gate/decay/beta projection for both tokens
  (one projection-weight read)
- Convolution, Householder/recurrent state update, and gated norm still run
  strictly token-0 then token-1 to preserve recurrence order
- Batch-2 output GEMV for both tokens (one wo-weight read)

A bug was caught during validation: `Mistral5NanoGDPKernel.encodeGatedNorm`
returned a shared `norm.output` buffer, so token 1's norm overwrote token 0's
before the batched output GEMV read it (maxdiff 1.06e-4). Adding a caller-owned
output buffer fixed it.

## Measurement

Real GDP block 0 weights; two deterministic 3072-element inputs; state reset per
iteration, three warm iterations:

| Run | Two single GDP decodes | Batch2 GDP | Speedup | Max diff |
|---|---:|---:|---:|---:|
| block 0 | 1.5830 ms | 0.8140 ms | **1.94×** | **0.0** |

The batch2 output is bit-exact. This is the largest Track A kernel speedup so
far and covers the GDP mixer used by 32 of 40 blocks.

Still required: batch-2 sparse MQA, routed-expert union/batching, and the
integrated shared-sequence forward with target/MTP verification and paired
allreduce.
