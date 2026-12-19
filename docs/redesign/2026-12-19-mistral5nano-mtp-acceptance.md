# Mistral 5 Nano — MTP acceptance measurement

Date: 2026-12-19

## Method

Canonical 64-token generation with the target model, then the real MTP head
(`--mtp-eval 3`) at nine target positions: 25, 29, 33, 41, 49, 57, 65, 73, 81.
The target final hidden state and the next-token embedding feed the MTP head;
three draft tokens are produced sequentially and compared to the target stream.
MTP prefix KV was built for each sampled position (prefix time is not included
in the draft time below).

## Result

All four ranks produced identical target streams and identical MTP drafts.

- Total: **22 / 27** draft tokens matched (81.5%)
- Positions 25 through 57: **all 18/18** matched
- Position 65: first matched, then diverged (`1633` matched; next target
  `36700`, draft `1320`)
- Position 73: first two matched, third differed (`1046` vs `1044`)
- Position 81: first matched, then diverged
- Draft phase cost (three MTP draft steps, including token embeddings, LM head,
  and argmax): **45–56 ms** per sampled position (~15–19 ms per draft token)

For comparison, prompt lookup covered only 15/64 positions at n=2 (80% match)
and did not produce multi-token drafts reliably. The trained MTP head is
materially better.

## What this establishes and what remains

Established: the packaged MTP weights, Eagle input projection, megatron norms,
pre-attention shortcut, SparseMQA/indexer, and shortcut MoE can be run as a real
draft head; token acceptance was measured on all four ranks with exact target
matching through early positions.

Remaining for single-stream gain:

1. Maintain the MTP prefix KV incrementally instead of rebuilding it per
   position.
2. Add target verification of draft tokens in one forward batch
   (shared-sequence batch-2 attention/MoE/FFN kernels) and target/MTP KV
   rollback on rejection.
3. Measure end-to-end single-stream tok/s; acceptance alone does not imply a
   speedup until verification is batched.

## Full-sequence incremental acceptance

The earlier nine-position sample was biased high (22/27). With the MTP KV
prefix maintained incrementally and rolled back after each provisional draft
(all-visible snapshot/restore), all 61 evaluable target positions were measured:

- **114 / 183 draft tokens matched (62.3%)**
- Accepted-prefix distribution: **27 positions accepted 3**, 7 accepted 2,
  12 accepted 1, 15 accepted 0
- Mean accepted prefix: **1.754 tokens** per position
- First mismatch at **position 38**
- Mean draft-phase time: **32.5 ms** per position for the three-token proposal
  (including the real MTP forward for that position), versus target decode
  ~104 ms/token

The incremental prefix uses `Mistral5NanoMTPBlock.snapshotAllVisibleState` /
`restoreAllVisibleState`: it snapshots the replicated MTP KV and position
counters for short context (<2048) and rolls back provisional draft positions.
The DCP-local shadow cache/indexer is not part of that snapshot and is not used
in the all-visible regime.

This is a real draft head with materially higher acceptance than prompt lookup,
but it still needs batched target verification and target/MTP rollback on
rejection before it can produce a single-stream speedup.
