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

## Batch-4 dense FFN

`Mistral5NanoClampedFFNBatch4` uses batch4 GEMV for both w1 and w2 and runs
the four activation calls in one command.

Real dense FFN block 0, intermediate 3,072, four positions:

- Four single FFN calls: **2.198 ms**
- One batch4 FFN: **0.643 ms**
- Speedup: **3.42×**
- Max diff: **0.0**

## Batch-4 MoE local

`Mistral5NanoMoEFFNBatch4` batches gate/down projections and the shared clamped
FFN; routed experts remain per-position with per-token routing.

Real MoE block 3:

- Four single `Mistral5NanoMoEFFN.local` calls: **7.077 ms**
- One batch4 MoE local: **5.100 ms**
- Speedup: **1.39×**
- Max diff: **0.0**
- All four routes equal the single-token routes

The MoE gain is smaller because routed expert work does not batch and dominates
the stage. Next: batch-4 GDP attention and sparse MQA, then block/model forward,
target state/rollback, and K=3 verification.

## Batch-4 GDP attention

`decodeBatch4` uses batch4 GEMV for the fused input projection and output
projection; convolution and recurrent state updates remain sequential in token
order.

Real GDP block 0:

- Four sequential single-token GDP decodes: **2.678 ms**
- One batch4 decode: **1.170 ms**
- Speedup: **2.29×**
- Max diff: **0.0**

## Batch-4 sparse MQA

`Mistral5NanoSparseMQADCP.forwardBatchAllVisible4` adds four-input q/k/v
projection, then finalizes attention, appends KV, and finalizes each position
in causal order. It requires sequential all-visible positions (<2048).

Real sparse block 3, four positions from position 0:

- Four sequential single sparse steps: **1.786 ms**
- One batch4 sparse step: **1.387 ms**
- Speedup: **1.29×**
- Max attended/LSE diff: **0.0**

With the batch4 sparse stage, all individual batch4 primitives are present:
GEMV, dense FFN, MoE local, GDP, and sparse MQA. The batch4 block executor and
model forward are next.

## Batch-4 block executor and all-block validation

`Mistral5NanoBatch4BlockExecutor` composes the batch4 GDP/sparse-MQA,
dense-FFN, and MoE stages. Each reduction uses two exact paired allreduces,
then the four outputs are packed back into wide-residual streams.

Validation used real weights for **all 40 blocks**, four sequential
single-token `Mistral5NanoBlockExecutor` forwards versus one four-token
`Mistral5NanoBatch4BlockExecutor` forward with identical initial wide-residual
streams and stub collectives:

- **All 40 blocks: exact equality**
- Covered GDP+densely-FFN, GDP+MoE, GDP+no-FFN, and sparse-MQA+MoE blocks

The stub collectives mean this validates block arithmetic and kernel
composition, not the physical pair allreduce path. The batch4 model forward,
target state/rollback, and physical K=3 verification remain.

## Batch-4 model forward

`Mistral5NanoBatch4Model.forwardFourTokens` performs four-token embedding
allreduces (two paired allreduces), runs all 40 batch4 block executors, then
reads four hidden states and computes four local LM-head logits.

Validation with real weights and stub collectives, tokens
`[34, 1073, 2731, 14852]` at positions 0-3, compared with four sequential
single-token `Mistral5NanoModel.forwardLocalLogits` calls:

- **max diff 0.0** over 65,536 logits for each of the four positions

This is a model-level exactness result with stub collectives; physical
four-rank validation, prefix/state/rollback, and K=3 verification remain.

## Physical four-rank batch4 model validation

`--batch4-check 1` ran the real batch4 model on all four ranks with the real
Thunderbolt ring and paired allreduces. Tokens `[34, 1073, 2731, 14852]` at
positions 0-3:

- **maxDiffs = [0, 0, 0, 0] on every rank** (65,536 logits per position)
- Batch4 seconds: 0.550 s on all ranks
- Four sequential single-token seconds: rank0 0.783 s; ranks1-3 0.892-0.908 s
- Cold-run speedup: **1.42-1.65×**

This validates batch4 model correctness and the physical paired-allreduce
path. The timing is a cold-run comparison, not a steady-state decode number.
Still to do: batch4 prefix/state snapshot and rollback, K=3 verification,
steady-state decode measurement, and MTP integration.

## Batch-4 prefix and rollback

`Mistral5NanoBatch4BlockExecutor` and `Mistral5NanoBatch4Model` now provide:

- `forwardSingle` / `forwardSingleTokenWithHidden` using the same attention
  state buffers as the batch4 path
- GDP and sparse-MQA snapshots plus processed-token count
- `snapshotState` / `restoreState`

Full-weight, stub-collective validation:

- Batch4 four-token logits `maxDiff = 0.0`
- Four sequential prefix steps `prefixDiff = 0.0`
- Replay after snapshot restore `rollbackDiff = 0.0`

Still required: batch4 K=3 verification, physical prefix/rollback validation,
and steady-state single-stream measurement.

## Batch-4 K=3 verification and MoE overlap

Added `--batch4-speculate 1` using one batch4 target forward for bonus + three
drafts, target/MTP snapshots, prefix updates, and single-token replay for
rejected suffix rollback.

First run was token-exact but slow: 1.322 tok/s, target forward 35.17 s,
rollback 11.61 s. The batch4 MoE path was still synchronous (no prefetch or
background expert overlap), unlike the retained batch2 path.

Added to batch4 MoE/block:

- four-token routing/gate/down preparation before attention
- four expert prefetches started before attention
- a background worker computing all four tokens' routed experts
- shared FFN + finish after attention

All batch4 exactness tests pass. Retested clean 64-token K=3:

- target forward: 35.17 s -> **14.62 s**
- rollback replay: 11.61 s -> **5.57 s**
- MTP proposal/prefix: 1.31 s -> **1.30 s**
- throughput: 1.322 -> **2.986 tok/s**
- token-exact canonical 64 tokens on all four ranks

Still below the 9.16 tok/s single-token baseline and slightly below batch2
K=3 (3.17 tok/s). K=3 accepted 38 draft tokens and rejected 43; rejected
drafts waste target positions and rollback. The batch4 target is faster than
the first batch4 K=3 run but not yet faster per token than the single path.

## Batch-4 K=3 blocker analysis

After MoE overlap, 64-token batch4 K=3 is token-exact and runs at 2.986 tok/s:

- accepted drafts: 38; rejected drafts: 43
- steps: 27; target positions processed: 27 × 4 = 108 for 64 emitted tokens
- target forward: 14.62 s (≈0.541 s per four-position call)
- rollback replay: 5.57 s
- MTP proposal/prefix: 1.30 s
- single-token baseline: 9.16 tok/s, ≈0.436 s for four tokens

Thus the batch4 target is still ~24% slower per token than the single-token
path (0.135 vs 0.109 s/token), and K=3 also wastes 1.69 target positions per
emitted token. Even eliminating all rollback/MTP cost would leave target work
slower than the single baseline. The batch4 target would need to be
substantially faster than four single forwards per call, and/or acceptance
would need to avoid the rejected-draft waste, before single-stream throughput
can improve.
