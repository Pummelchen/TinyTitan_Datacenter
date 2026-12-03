# Ring trace snapshot (2026-12-03 12:19 UTC, ~2 min into traced run)

Binary: ttdd-trace (SHA e9a0f7d0..., rev e1c36c10), TTDD_RING_TRACE=1,
K=0 256-token prompt, --timeout 900.

Observations at snapshot:
- All ranks logged identical chunking: "chunk 0..<128 mode=batch",
  "chunk 128..<256 mode=batch" -> no batch/single PATH divergence at the
  chunk decision level (contradicts the ledger-ledgerrun1 stack reading;
  single-path stacks there may have been the DECODE phase after prefill).
- Collectives flowing: rank0 2558, rank1 2575, rank2 2747, rank3 2778
  gather events; type=4 (PLE allGather, layer 1, bytes 1280) present in
  matching interleaving for the first >=300 events (diff clean).
- Different "last layer" per rank is expected pipeline lag if progress is
  real; whether rank2/3 skew is PROGRESS or DESCENT must be decided from
  the final logs (run continues past this snapshot; 900 s bound).

Implication: the earlier "deadlock" verdict for K=0 may actually be a
PERFORMANCE wall — batched 128-token-chunk prefill possibly cannot finish
256 tokens + decode inside 30 min at pre-fix rates. The traced run's
completion status settles this.
