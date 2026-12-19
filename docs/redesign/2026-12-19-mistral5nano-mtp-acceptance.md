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
