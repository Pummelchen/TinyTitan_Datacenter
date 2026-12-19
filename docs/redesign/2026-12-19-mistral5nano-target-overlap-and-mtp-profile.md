# Mistral 5 Nano — batch2 target overlap and MTP overhead profile

Date: 2026-12-19

## Clean 64-token measurements

All four nodes with TTDD fully stopped, canonical prompt:

| Path | Decode tok/s | Decode seconds | Notes |
|---|---:|---:|---|
| Single-token baseline | 9.16 | 6.986 s | 64 tokens |
| K=1 MTP speculate | 3.34 | 19.156 s | 28 accepted / 9 rejected |
| K=3 MTP speculate | 3.17 | 20.164 s | 38 accepted / 43 rejected draft tokens |

The earlier 16-token K=1/K=3 numbers (3.70 tok/s) were misleading: 16 tokens
all accepted and contained significant cold-start time. At 64 tokens the
rejections and steady-state target cost become visible.

## Why the batch2 target was slow

The original batch2 MoE path routed and read both tokens' experts inside the
FFN phase. The single-token executor instead routes during attention and
overlaps expert fetching and expert matmuls with the mixer.

Added to the batch2 block executor:

- Both-token routing/preparation during attention
- Two expert prefetches started before attention
- A background worker computing both tokens' routed experts during attention

Warm same-process benchmark, 26 tokens, full model:

| Version | Batch2 pair with hidden | Batch2 tok/s | Single hidden tok/s |
|---|---:|---:|---:|
| Before overlap | 5.316 s | 4.90 | 8.17 |
| After overlap | 3.590 s | 7.24 | 8.40 |

The batch2 target improved ~1.48×, but is still ~14% slower per token than the
single-token path in steady state. It is not faster than two single forwards,
so K=1/K=3 still cannot pay for MTP or rollback.

## Instrumented K=1 profile after overlap

64 tokens, 37 speculative steps (28 accepted, 9 rejected), 4.588 tok/s:

| Phase | Seconds |
|---|---:|
| Target batch2 pairs | 10.518 |
| Rollback replay | 2.477 |
| MTP proposal | 0.600 |
| MTP prefix update | 0.299 |
| Target snapshot | 0.046 |
| Total decode | 13.949 |

Target pair cost is ~0.284 s/pair, versus ~0.218 s for two single tokens.
Lowering MTP overhead alone cannot close that gap; the target batch must be
faster than two singles first.

## Reverted experiments

- Async down projection on a separate queue: slower (3.68 s vs 3.59 s batch
  with hidden), reverted.
- Union/deduplicated expert prefetch: slower (3.82 s vs 3.59 s), reverted.
- Running both tokens' routed-expert matmuls in parallel workers: test process
  crashed with signal 11 (the GPU path is not safe for that concurrent use),
  reverted.
- Decode trace instrumentation: added overhead to the measured target, removed.

The best retained implementation is the prefetch + background-expert overlap,
with batch2 exactness tests passing (model logits and rollback diff 0.0).

## Next

A single-stream gain requires either materially faster than single-token
batched target compute (batch4+ or deeper MoE overlap) or eliminating the target
pair cost disadvantage; MTP proposal/prefix alone is too small a component.

## MTP block prefetch overlap

The MTP block was synchronous: SparseMQA attention ran fully before the
shortcut MoE FFN. Since the MoE routing uses the pre-attention residual, the
block now starts:

- the down projection and routing before attention
- expert prefetch and background expert matmuls
- attention in parallel with that work

MTP exactness tests pass. K=1 64-token profile before/after:

| Phase | Before | After |
|---|---:|---:|
| MTP proposal | 0.600 s | 0.494 s |
| MTP prefix update | 0.299 s | 0.213 s |
| Decode total | 13.949 s | 13.772 s |
| Decode tok/s | 4.588 | 4.647 |

The MTP per-token cost is approaching its structural floor: one MTP layer plus
one shared LM head per accepted token. The remaining K=1 cost is still target
pairs (10.524 s for 37 pairs) and rollback replay (2.490 s). The single-stream
result remains below the 9.16 tok/s single-token baseline.

## Speculative CLI memory cleanup

The speculative CLI was constructing both the single-token model and the batch2
target model, while only the batch2 target was used. The single model is now
skipped in `--mtp-speculate 1` and `--mtp-speculate 3`.

64-token K=1 result, all four ranks token-exact:

- 4.617 tok/s, 13.862 s
- target pair 10.594 s, rollback 2.533 s, MTP proposal 0.473 s,
  prefix update 0.210 s
- Previous 4.647 tok/s / 13.772 s; difference is within run-to-run noise

Skipping the unused model removes memory/executor pressure but does not fix the
target-pair or rollback bottleneck.
