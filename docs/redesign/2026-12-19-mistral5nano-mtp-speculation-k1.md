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

## K=3 attempt and direct baseline

The verification loop was extended to K=3 in `--mtp-speculate 3`:

- Three MTP drafts are proposed; target verification uses two batch2 calls
  (bonus+draft1, then draft2+draft3) with snapshots/rollback.
- Canonical 16-token run, all four ranks:
  - output exact
    `[34, 1073, 2731, 14852, 1376, 3236, 1058, 1418, 186955, 80276, 13279, 1274, 1633, 1320, 20711, 1320]`
  - accepted draft tokens: 12, rejected: 0
  - **3.708 tok/s** (4.315 s)

Direct baseline on the same build/prompt: ordinary single-token decode is
**9.91 tok/s** (1.615 s for 16 tokens). K=1 was 3.703 tok/s.

Why K=3 did not improve over K=1: for all-accepted steps, K=1 uses one
two-token batch2 call per two tokens, while K=3 uses two batch2 calls per four
tokens — the same target-pair count per token. The batch2 target is only
~1.155× faster than two single forwards, while MTP proposal/prefix updates
add overhead; neither K=1 nor K=3 pays for itself. A single-stream gain would
require faster batched target work (larger than batch2 or lower per-token
cost) or lower MTP/proposal overhead.

Both authorized tracks are now implemented and measured: batch2 shared-sequence
target, MTP head, and a token-exact verify/rollback loop. The measured
single-stream outcome of the current implementation is negative (3.7 vs 9.9
tok/s), not a speedup.
