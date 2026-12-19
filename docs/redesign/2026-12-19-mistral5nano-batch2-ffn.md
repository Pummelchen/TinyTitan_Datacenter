# Mistral 5 Nano — shared-sequence batch-2 dense FFN

Date: 2026-12-19

## Implementation

`Mistral5NanoClampedFFNBatch2` implements a two-position dense clamped FFN:

- w1 batch2 GEMV with two inputs and one weight read
- clamped squared-ReLU activation for both intermediate vectors
- w2 batch2 GEMV with the two activated vectors and one weight read

It uses the existing bit-exact `Mistral5NanoBatch2GEMV` and the same clamped
activation kernel as the single-token FFN.

## Measurement

Real dense-block FFN weights (intermediate rows 3072, hidden 3072); five warm
iterations after warmup:

| Run | Two single FFNs | Batch2 FFN | Speedup | Max diff |
|---|---:|---:|---:|---:|
| block 0 | 1.2918 ms | 0.7476 ms | **1.73×** | **0.0** |

The output is bit-exact. This is a kernel-level Track A result; it has not yet
been wired into a shared-sequence batch forward, and the GDP/sparse-MQA/MoE
batch kernels plus the verification path remain.

The batch2 dense FFN is a concrete first step for batched target verification:
it reuses weight reads across two sequence positions without changing output.
