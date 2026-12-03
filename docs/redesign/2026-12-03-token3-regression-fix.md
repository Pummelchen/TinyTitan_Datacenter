# Third-token decode regression: localization and fix — 2026-12-03

This records the complete resolution of the physical reference divergence that the
[2026-12-02 current status](2026-12-02-current-status.md) carried as an open diagnostic.
The distributed K=0 decode emitted `[3709, 5513, 4876, ...]` instead of the frozen
TT reference `[3709, 5513, 4961, 328, 248044]` on every build since the December 2
fusion sequence. The regression is now fixed and re-pinned physically.

## Timeline correction to the prior bisection

The previous session bisected `0d99dd7b..c27ce796` and reported `84bf6264` as the
first bad commit. That bisection was sound for the **second-token** failure mode but
could not speak to the third token: its pinned intermediate candidates
(`b79cd035`, `3e73ea5b`, `d0ad19ce`, `84bf6264`) all sit **before** `d0180ff9` and
therefore fail at token 2 for the already-known pre-decay-fix reason.

Evidence files (`benchmark/results/2026-12-03/`):

| Artifact | Binary | Result |
| --- | --- | --- |
| `control-0d99dd7b-v2-*` | preserved `0d99dd7b` build | exact `[3709, 5513, 4961, 328, 248044]` |
| `bisect-c6cb0276-*` | preserved build | exact reference prefix, full 5/5 |
| `bisect-84bf6264-*`, `bisect-d0ad19ce-*` | rebuilt | `[3709, 1, 248045, 1, 11069]` — token-2 break |
| `bisect-3e73ea5b-*`, `bisect-b79cd035-*` | rebuilt | `[3709, 1, 248046]` — token-2 break |
| `repro-d0180ff9-*` | fresh MacBook rebuild | `[3709, 5513, 4876, ...]` — token 2 restored by the decay fix, **token 3 broken** |
| `repro-7fd3e395-*` | fresh MacBook rebuild | `[3709, 5513, 4876, ...]` — **the commit carrying the "2.789 QUALIFIED" banner does not reproduce 5/5** |
| `control-c27ce796-*`, `instrumented-k0-684a-*` | deployed binaries | `[3709, 5513, 4876, ...]` |

Consequences:

1. The third-token break is first observable at `d0180ff9` because every earlier
   candidate fails at token 2 and masks it. The introducing commit within
   `c6cb0276..d0180ff9` was isolated by flag ablation instead of token bisection
   (below).
2. The published "Reference correctness: four-node execution matches 5/5 tokens
   through EOS" row at `7fd3e395` conflated two different binaries: the 5/5 sequence
   was produced by the **old pinned binaries** (`0d99dd7b`/`c6cb0276` builds), while
   the 2.789 tok/s `QUALIFIED: True` ledger came from the post-fusion build, whose
   `QUALIFIED` flag only enforces window completeness and memory/swap limits —
   never token identity. A fresh rebuild of `7fd3e395` reproduces the divergence,
   so the 5/5 claim did not apply to that runtime.

## Root cause

`c797802e fix(metal): preserve FP16 boundaries across fused HC and GDN operations`
added a `roundToFP16` parameter to `encodeHCGroupedRMSNorm`/conv/norm kernels and
passed `true` at seven production call sites. One of them is live in distributed
decode: the MLP-phase grouped norm inside `DistributedBackend.hcWriteReadRouter`
(`Sources/Runtime/DistributedBackend.swift`). FP16-rounding that normed wide vector
before the low-rank down GEMV shifts the router/MoE inputs enough to flip the third
greedy token deterministically on all four ranks. The other six sites (standalone
`hcRead`, prefill batch variant, and the four attention-side flags) are not on the
live single-token decode arithmetic path for this reference and were left unchanged.

Ablation evidence (all four ranks, identical frozen prompt `[100]`, K=0):

| Experiment | Flags disabled | Result |
| --- | --- | --- |
| `exp-noround-*` | all seven | exact 5/5 |
| `exp-hconly-*` | three `DistributedBackend` sites | exact 5/5 |
| `exp-only482-*` | only `hcWriteReadRouter` | exact 5/5 |

The minimal fix is therefore `roundToFP16: false` at the `hcWriteReadRouter`
grouped norm — commit `eba753fa fix(runtime): drop FP16 norm rounding in fused
decode router`.

Note the remaining open question: the **unsharded** CPU reference operator does
round the grouped norm before the down projection and still matched TT. The Metal
grouped-norm kernel is evidently not bit-identical to that Swift oracle, so adding
the rounding inside the fused kernel moved it away from the TT-matching values.
Any future attempt to re-round this boundary must first prove bit-equality against
the standalone oracle and then reproduce the physical gate; it is not sufficient
to mirror the unsharded convention.

## Verification on the fixed tree

- Fresh MacBook receipt build of `eba753fa` (native M2 flags): SHA-256
  `24f7a50827d8877b5c807064a4dd4b092bbbde3be213fa082e78aba6de3863a9`; deployed to
  `~/Downloads/TTDD/bin/ttdd` on `node1`–`node4` with `ttdd-eba753fa.build-receipt.json`.
- K=0 gate (`rel-k0-*`): `[3709, 5513, 4961, 328, 248044]` exact on all four ranks,
  zero swap, repeated deterministically (`fixed-*`, `det-*`).
- K=1 MTP gate (`rel-k1-*`): target sequence preserved exactly with lossless
  rollback (proposed 4, accepted 0 in this short run). Prior acceptance figures were
  measured against the broken decode and no longer count; useful acceptance remains
  an open M5-3 question pending the TT-convention capture.
- Policy-compliant RuntimeTests selection from the fixed tree on node4:
  **262 executed, 18 skipped, 0 failures** (`test-bundles/hcfix-verify`), identical
  class selection to the recorded 445-pass integrated suite (the four CPU-reference
  compute classes excluded per policy).

## Binary provenance repaired

`bin/ttdd` on the nodes had been overwritten several times without regenerating
`ttdd.build-receipt.json` (receipt claimed commit `1fae3777` while the file on disk
was an unreceipted 13.5 MB build). The deployed `bin/ttdd` is now the receipted
`eba753fa` build; the previous binary is retained on the nodes as
`ttdd-qualification-*`/`ttdd-684a3401` copies.

## Transport fault status

The instrumented K=0 retry (`instrumented-k0-684a-*`) completed with the ring
healthy: the earlier `ioFailed(49)` secondary abort **did not reproduce**. The
initiating fault therefore has no reproduced trigger; this diagnostic stays open
at reduced priority until a fresh failure occurs with the captured-errno path.

## What this does not change

- No tolerance was widened anywhere; the frozen reference and fail-closed gates are
  unchanged.
- Throughput ledgers (2.789 tok/s etc.) were measured on pre-fix binaries; the
  release qualification run must re-measure them on current `main`.
- The final product gate (sustained 32K ≥20 tok/s, ≤5,120 MiB/node, zero swap)
  remains open, as do HC-down ANE parity and useful MTP acceptance.
