# Mistral 5 Nano — 8-lane subgroup W1 expert-kernel test

Date: 2026-12-19

## Change

The split W1 expert kernel (`mxfp4_topk_w1_activation_split`) uses one warp
per row and only 24 of 32 lanes (the MXFP4 W1 row has 24 blocks). A new
`mxfp4_topk_w1_activation_split8` assigns 8 lanes per row and processes 16 rows
per 128-thread threadgroup; each lane accumulates three blocks and the sum is
reduced with threadgroup shared memory. All 32 lanes are active.

This is gated by `TTDD_EXPERT_W1_SUBGROUP=1`; default remains the original
kernel.

## Microbenchmark

`testActualExpertKernelTimingWhenAvailable` alternating baseline/subgroup
(distinct records per call), seconds per 10-expert call:

| Pair | Baseline | Subgroup |
|---|---:|---:|
| 1 | 0.74697 ms | 0.66710 ms |
| 2 | 0.70989 ms | 0.55003 ms |
| 3 | 0.90098 ms | 0.73004 ms |

The subgroup kernel is consistently 12–23% faster in the microbenchmark.
Output comparison: maximum absolute difference **1.6065e-08** on a synthetic
10-expert case.

## Physical A/B

Canonical 64-token prompt, TTDD paused:

| Run | Decode |
|---|---:|
| baseline | 9.9691 tok/s |
| subgroup | **10.2024 tok/s** |
| baseline | 9.9907 tok/s |

The subgroup run was ~2.2% faster and produced the **same 64-token stream**
(identical token hash, first tokens `34, 1073, 2731, 14852`).

## Quality caveat: 256-token divergence

A 256-token A/B check:

| Run | Decode | Result |
|---|---:|---|
| baseline | 9.6753 tok/s | baseline stream |
| subgroup | 9.7239 tok/s | **first differing token at index 86**: `1046` vs `2643` |

The summation order changed by the 8-lane block grouping
(`(lane blocks) then subgroup sum` vs baseline lane-per-block + `simd_sum`),
which is a rounding-order change. It matches through 64 tokens and diverges
at token 86 on the longer run. Therefore it is **not default**; it is retained
as an opt-in candidate for a speed/rounding tradeoff decision.

## Conclusion

The 8-lane subgroup kernel is a real fixed-compute speedup (12–23% kernel,
~2% end-to-end at 64 tokens), but it is not strictly token-exact. Do not adopt
as default without accepting the documented rounding/stream divergence.

## Bit-exact variants (round 3)

`simd_sum` was probed with a controlled 32-lane shader: its result matched a
pairwise-balanced reduction (adjacent pairs, then pairs of pair sums), not
sequential or offset-butterfly order.

Two exactness attempts followed:

- `mxfp4_topk_w1_activation_split8exact`: 8-lane compute, stores 24 block
  partials into shared memory, then one lane per row reproduces the 32-value
  pairwise tree. Output difference vs baseline: **0.0** (bit-exact). Speed:
  **0.988 ms** vs baseline 0.675–0.780 ms; slower due the shared-memory/serial
  reduction. Not adopted.
- `mxfp4_topk_w1_activation_split6exact`: 6-lane groups of four blocks, using
  the mathematically equivalent six-group association
  `((g0+g1)+(g2+g3))+(g4+g5)`. Output difference: **1.3e-8**, still not exact
  under the compiler's arithmetic; not adopted.

The fast 8-lane subgroup kernel remains the only speed-positive variant and is
still opt-in because it changes the 256-token stream at index 86.

### Follow-up: precise::fma

`precise::add` is unavailable in MSL, but `precise::fma(1.0, a, b)` compiles and
was used to force the 6-lane group/final association. The result then matched
baseline exactly (`exact6=0.0`). Speed stayed baseline-like/slower:

| Run | Baseline distinct | exact6 distinct |
|---|---:|---:|
| 1 | 0.74196 ms | 0.82302 ms |
| 2 | 0.76604 ms | 0.75102 ms |

The bit-exact 6-lane kernel is therefore rejected: no verified speedup. The
fast 8-lane kernel remains the only speed-positive variant and stays opt-in
because of its rounding change.

### Follow-up: simd_shuffle reduction

The exact 6-lane kernel's shared-memory barrier was replaced with `simd_shuffle`
to combine the six group values inside the warp. Output remained bit-exact
(`exact6=0.0`), but timing was baseline-like:

| Pair | Baseline distinct | exact6 distinct |
|---|---:|---:|
| 1 | 0.73206 ms | 0.75006 ms |
| 2 | 0.75805 ms | 0.71704 ms |
| 3 | 0.73898 ms | 0.75102 ms |

No verified speedup; rejected. The fast 8-lane kernel remains the only
speed-positive variant and stays opt-in due to its rounding change.
