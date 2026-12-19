# Mistral 5 Nano — all-visible sparse-attention fast path

Date: 2026-12-19

## Change

For the ≤2048 all-visible sparse path, added:

- `sparse_scores_all` and `sparse_output_all` kernels that read contiguous
  KV rows without an index array
- `Mistral5NanoKVCacheStorage.snapshotAllRows()`; memory storage returns its
  Data values without copying, file storage keeps the default readRows path
- `partialAttentionAll` used by `finalizeAllVisible` when
  `MISTRAL5NANO_ALLVISIBLE_FAST=1`

The default remains the original indexed path.

## Clean A/B

TTDD serve processes were verified zero on all four ranks. Canonical 64-token
physical A/B/A/B:

| Fast path | Decode |
|---|---:|
| off | 9.8991 tok/s |
| on | 9.9466 tok/s |
| off | 9.8684 tok/s |
| on | 9.8264 tok/s |

Average off: 9.8838; average on: 9.8865 — **neutral**. Token hash was identical
in every run.

An earlier repeat was contaminated by a leftover TTDD rank-3 serve process: it
produced 5.4–8.0 tok/s and was discarded. A clean stop/verify step was added to
the benchmark workflow.

## Conclusion

The all-visible fast path is correct but not measurably faster on the
64-token canonical prompt. It stays opt-in (`MISTRAL5NANO_ALLVISIBLE_FAST=1`);
no default change.
