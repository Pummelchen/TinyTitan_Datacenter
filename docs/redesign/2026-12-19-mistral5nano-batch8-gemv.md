# Mistral 5 Nano — batch8+ track and verification-waste work

Date: 2026-12-19

Approved directions:

1. Batch8+ target kernels extending the batch4 path
2. Deeper MoE expert batching/overlap to lower per-token target cost
3. Verification/acceptance that avoids rejected-draft waste

## Batch8 GEMV

`Mistral5NanoBatch8GEMV` reads each weight row once across eight inputs.

Real LM-head weights, rows 65,536, columns 3,072:

- Eight single GEMVs: 35.70 ms
- One batch8 GEMV: **10.03 ms**
- Speedup: **3.56×**
- Max diff: **0.0**

Per-token cost was ~1.25 ms for batch8 versus ~1.16 ms for batch4.

After restructuring the vector path to load the eight input vectors once per
k-block and accumulate four rows:

- One batch8 GEMV: **5.81 ms**
- Eight single GEMVs: **35.76 ms**
- Speedup: **6.15×**
- Per token: **~0.73 ms** vs ~1.16 ms for batch4
- Max diff: **0.0**

No batch8 FFN/MoE/GDP/sparse/block/model path exists yet.

## Batch8 dense FFN

`Mistral5NanoClampedFFNBatch8` uses the batch8 GEMV for both w1 and w2 and
runs eight activation calls in one command.

Real dense block 0, intermediate 3,072, eight positions:

- Eight single FFN calls: 4.390 ms
- One batch8 FFN: **0.853 ms**
- Speedup: **5.15×**
- Per token: ~0.107 ms vs ~0.161 ms for batch4
- Max diff: **0.0**

## Batch8 MoE local

`Mistral5NanoMoEFFNBatch8` batches gate/down and the shared FFN across eight
positions; routed experts remain per-position.

Real MoE block 3:

- Eight single MoE locals: 14.338 ms
- One batch8 MoE local: **9.909 ms**
- Speedup: **1.45×**
- Max diff: **0.0**
- All eight routes equal the single-token routes

Per token MoE is ~1.24 ms versus ~1.28 ms for batch4. Routed expert work still
dominates and is not batched across tokens.

## Batch8 GDP attention

`Mistral5NanoGDPAttention.decodeBatch8` batches the fused input projection
and output projection across eight positions; convolution and recurrent state
updates remain sequential in token order.

Real GDP block 0:

- Eight sequential single-token decodes: 4.917 ms
- One batch8 decode: **1.459 ms**
- Speedup: **3.37×**
- Max diff: **0.0**

## Batch8 sparse MQA

`Mistral5NanoSparseMQADCP.forwardBatchAllVisible8` adds eight-input q/k/v
projection then sequential causal attention/KV updates.

Real sparse block 3, positions 0-7:

- Eight sequential single sparse steps: 3.930 ms
- One batch8 sparse step: **3.048 ms**
- Speedup: **1.29×**
- Max attended/LSE diff: **0.0**

All individual batch8 primitives are now present: GEMV, dense FFN, MoE local,
GDP, and sparse MQA. The batch8 block executor and model forward are next.

## Batch8 block executor and all-block validation

`Mistral5NanoBatch8BlockExecutor` composes the batch8 GDP/sparse-MQA, dense
FFN, and MoE stages. Reductions use four exact paired allreduces.

Validation with real weights for **all 40 blocks**, eight sequential
single-token block forwards versus one eight-token batch8 block forward:

- **All 40 blocks: exact equality**
- Covered GDP+dense, GDP+MoE, GDP+no-FFN, and sparse-MQA+MoE

The batch8 model forward and prefix/state support are next.

## Batch8 model forward, prefix, and rollback

`Mistral5NanoBatch8Model.forwardEightTokens`:

- eight embeddings via four paired allreduces
- all 40 batch8 block executors
- eight final readouts and local LM-head logits
- `forwardSingleTokenWithHidden`, snapshot/restore for prefix and rollback

Full-weight, stub-collective validation with tokens
`[34, 1073, 2731, 14852, 1376, 3236, 1058, 1418]`:

- eight-token logits max diff: **0.0**
- eight sequential prefix steps max diff: **0.0**
- snapshot replay/rollback diff: **0.0**

Physical four-rank batch8 validation and batch8 K=3 verification remain.

## Physical four-rank batch8 model validation

`--batch8-check 1` ran the real batch8 model on all four ranks with the real
ring and paired allreduces. Tokens
`[34, 1073, 2731, 14852, 1376, 3236, 1058, 1418]` at positions 0-7:

- **maxDiffs = [0,0,0,0,0,0,0,0] on every rank** (65,536 logits each)
- Batch8 forward: 0.765 s on all ranks
- Eight sequential single-token forwards: rank0 1.301 s; ranks1-3 1.418-1.460 s
- Cold-run speedup: **1.70-1.91×**
- Cold per-token batch8: ~0.096 s vs 0.163-0.183 s single; baseline steady-state
  reference is 0.109 s/token

This is a cold-run comparison. Batch8 target correctness and ring transport are
validated; steady-state/batch8 verification and MTP acceptance remain.

## Batch8 K=7 verification

Added `--batch8-speculate 1`: one batch8 target call verifies bonus + seven
MTP drafts, with accepted-prefix replay rollback.

64-token clean result on all four ranks, token-exact:

- accepted drafts: **41**; rejected: **127**
- target forward: **30.94 s**
- rollback replay: **26.10 s**
- MTP proposal: **2.31 s**
- MTP prefix: **0.75 s**
- throughput: **1.076 tok/s**

K=7 acceptance is far too low (24% of drafts) and the rejected-draft waste
dominates. Batch8 target timing alone is not enough; larger K with this MTP
head is worse than K=3. Adaptive/tree verification must reduce wasted target
positions without lowering acceptance.

## Adaptive K0/K7 and batch8 prefetch tuning

`--batch8-adaptive <margin>` computes the first MTP draft's top-1 minus top-2
logit margin. If the margin is below threshold, it runs the target bonus-only
(K=0) instead of a batch8 K=7 call; otherwise it uses K=7.

64-token results on all four ranks:

| Threshold | High K=7 steps | Low K=0 steps | High accepted/rejected | Tok/s |
|---:|---:|---:|---:|---:|
| 1.0 | 18 | 6 | 41 / 85 | 1.331 |
| 4.0 | 10 | 24 | 30 / 40 | 1.979 |
| 8.0 | 5 | 40 | 19 / 16 | 2.754 |

Higher thresholds improve high-confidence acceptance but leave most steps as
K=0; even with few high steps the result stays far below the 9.16 tok/s
baseline. The first-draft margin is not a sufficient predictor of all-seven
acceptance, and the proposal/confidence overhead is paid on every token.

Batch8 prefetch tuning: eight prefetches at 4 workers each (32 threads) was
slower than limiting each prefetch to 1-2 workers. A batch8 physical check
measured:

- default 4 workers: 0.765 s
- 1 worker: 0.702 s
- 2 workers: **0.698 s**

The batch8 block now uses workerLimitOverride 2 while the single path keeps
its environment-configured limit.

## Context sensitivity and early-argmax failure

The batch8 prefetch workerLimitOverride of 2 measured 0.698 s in the cold
positions-0-7 check (vs 0.765 s at 4 workers), but at the longer K=7 context
the reduced concurrency made the target much slower (K=7 run ~65.7 s target
time vs ~30.9 s before). The override was reverted; default worker
configuration is retained.

A sequential early-exit globalArgmax implementation (stop at the first draft
mismatch) timed out at K=7. Because acceptance can differ by a position across
ranks, the number of per-position `globalArgmax` collectives varied across
ranks and deadlocked the ring. Reverted. Any early-exit verification must use
a single batched argmax collective or keep collective counts rank-identical.

The adaptive K0/K7 results remain: first-draft logit margin is not a sufficient
predictor of all-seven acceptance, and K=7 against the 9.16 tok/s baseline
still loses.

## Batch LM head and argmax overhead

A batched batch4/batch8 LM-head GEMV was implemented and exact, but physical
batch8 timing did not improve (0.768-0.811 s vs 0.740 s before); reverted.

Eight per-position `globalArgmax` calls take only ~0.002-0.043 s, so argument
gathering is not the context-time bottleneck. The batch target's remaining
overhead is elsewhere (context-sensitive target compute / batch kernels), and
the LM-head and argmax paths are not the cause.

## Context sparse test and worker count

Batch8 sparse at prefill=64:

- eight single sparse steps: 4.716 ms
- batch8 sparse: 4.351 ms
- only ~1.08× at context 64 (vs 1.29× at positions 0-7)

So the batching speedup shrinks at context because the per-token causal
attention work remains sequential.

K=7 with `MISTRAL5NANO_PREFETCH_WORKERS=8`: target 30.2 s, rollback 26.0 s,
1.09 tok/s vs 1.076 tok/s at 4 workers. No material gain.

## Expert cache depth

With `--expert-cache-slots 16` (default 1), K=7 measured:

- target forward: 30.76 s
- rollback: 28.71 s
- throughput: 1.032 tok/s
- accepted/rejected unchanged (41/127)

Deeper target expert caching did not improve K=7, so expert-cache capacity is
not the limiting factor at this batch size.
