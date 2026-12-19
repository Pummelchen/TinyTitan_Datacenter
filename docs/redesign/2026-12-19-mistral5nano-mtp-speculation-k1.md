# Mistral 5 Nano — K=1 MTP speculative loop

Date: 2026-12-19

## Implementation

`--mtp-speculate 1` runs the first complete MTP verification loop:

- Prefill the target batch2 model token-by-token, capturing target hidden states
  and building the MTP prefix
- MTP proposes one draft token
- Target batch2 verifies the pair (current bonus token + draft) with the exact
  pair allreduce
- On acceptance: emit bonus and draft, update the MTP prefix with the target
  hidden state, and advance target state by two positions
- On rejection: restore the target snapshot, process the bonus token singly to
  get the correct target state, and continue
- MTP state is kept at the actual proposal position; no provisional draft state
  is committed for K=1

## Physical result

Canonical prompt, 16 generated tokens, all four ranks:

- Generated token IDs: **exact canonical sequence**
  `[34, 1073, 2731, 14852, 1376, 3236, 1058, 1418, 186955, 80276, 13279, 1274, 1633, 1320, 20711, 1320]`
- Accepted drafts: **8**, rejected: **0**
- Decode: **3.703 tok/s** (4.321 s for 16 tokens)

This is a complete, token-exact verification/rollback loop, but it is slower
than the ~9.5 tok/s single-token path. The physical two-token batch forward is
only ~1.15× faster than two singles, while K=1 adds MTP proposal and prefix
update work per step; batching two target tokens does not amortize it.

## Implication

K=1 cannot produce a single-stream gain. The next attempt must verify more than
two target positions per step (K=2/K=3) or reduce MTP/target overhead; the batch
kernel work is still useful but not sufficient by itself.
