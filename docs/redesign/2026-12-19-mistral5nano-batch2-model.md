# Mistral 5 Nano — model-level batch-2 forward

Date: 2026-12-19

## Implementation

`Mistral5NanoBatch2Model.forwardTwoTokens(tokenA:tokenB:)`:

- Pair allreduce of the two token embeddings
- Initializes two-token wide-residual streams
- Runs all 40 `Mistral5NanoBatch2BlockExecutor` blocks using batch2 GDP,
  sparse MQA, dense FFN, local MoE, and the paired allreduce
- Final readout for both positions and local LM-head logits for each position

## Validation

Full real weights and geometry, tokens 34 and 1073 at positions 0 and 1 with
stub collectives. Compared with two sequential single-token
`Mistral5NanoModel.forward` calls:

- `diffA = 0.0`, `diffB = 0.0` on 65,536 logits each
- All 40 blocks are covered (GDP, sparse MQA, dense, MoE, no-FFN)

`Mistral5NanoRingCollectives.allReducePair` was also exercised over a
four-rank in-process ring; both payloads returned the expected sums. The stub
collectives in the model test mean the model-level run does not exercise the
physical pair transport; the ring pair method itself was tested separately.

## Remaining

- Physical four-rank model-level batch2 run with pair allreduce
- Batch2 prefix state initialization and MTP verification/rejection/rollback
- End-to-end single-stream decode throughput measurement

## Physical four-rank validation

`--batch2-check 1` constructed both the single-token model and the batch2 model
on all four nodes with the real Thunderbolt ring and paired allreduce. It ran
tokens 34 and 1073 at positions 0 and 1 and compared local 65,536-element LM
logits:

| Rank | maxDiffA | maxDiffB |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 0 | 0 |

The physical model-level batch2 path therefore matches two sequential
single-token forwards exactly, including the ring pair allreduce and all 40
blocks.

Still to do: initialize batch2 prefix state for verification, run the MTP
draft/verify loop with rejection and rollback, and measure single-stream speed.

## Batch2 prefix-state path

`Mistral5NanoBatch2Model.forwardSingleToken` builds the model's prefix state
one token at a time using the same attention caches as the two-token path;
`Mistral5NanoBatch2BlockExecutor.forwardSingle` uses the single GDP/sparse-MQA,
dense-FFN, and MoE stages while retaining the batch2 kernel state buffers.

Validation with full weights and stub collectives, tokens 34 then 1073 at
positions 0 and 1:

- Two-token batch vs two single forwards: `diffA = 0.0`, `diffB = 0.0`
- Sequential prefix path vs single-token model: `prefixDiffA = 0.0`,
  `prefixDiffB = 0.0`

During this test a real wide-residual bug was found: `wide.read` returned the
reusable scratch buffer's full capacity rather than `tokens * width * 2`, so a
one-token read after a two-token read included stale bytes and produced 6,144
values instead of 3,072. The reader now returns the exact token byte count.

This gives the target batch2 path prefix state; the MTP draft/verify loop with
rejection and rollback is the next integration step.

## Physical batch2 model timing

`--batch2-check 1` also reports the two-token batch forward against two
sequential single-token forwards (full model, real ring, pair allreduce,
positions 0 and 1):

| Rank | Two single forwards | Batch2 forward | Speedup |
|---:|---:|---:|---:|
| 0 | 0.4885 s | 0.4231 s | 1.155× |
| 1 | 0.4866 s | 0.4231 s | 1.150× |
| 2 | 0.4795 s | 0.4231 s | 1.133× |
| 3 | 0.4977 s | 0.4230 s | 1.177× |

This is the first integrated batch2 speedup on the physical model path. The
logits are exactly equal (max diff 0 on all ranks). It is not yet a
single-stream speculative throughput number: MTP drafting, verification,
rejection/rollback, and prefix maintenance still need to be wired together.

## Target state snapshot/rollback

`Mistral5NanoBatch2Model.snapshotState` / `restoreState` checkpoint the
processed-token count and every block's state:

- GDP: q/k/v convolution and recurrent buffers
- Sparse MQA: replicated all-visible KV, position, and local key count
- Batch2 block model: per-block snapshot aggregation

Validation with full weights and stub collectives:

- Build prefix with tokens 34 and 1073
- Snapshot
- Process token 2731 (provisional)
- Restore snapshot
- Process token 2731 again
- `rollbackDiff = 0.0` over 65,536 logits

This is the target rollback primitive needed for speculative rejection. The
MTP draft/verify loop remains to be wired to it.
