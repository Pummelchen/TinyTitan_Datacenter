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
