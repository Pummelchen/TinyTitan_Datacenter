# TTDD v2 — `V2-M0.0` Cold-Tail Codec Bake-Off (2026-12-28)

**Status:** measured on `node1`, decision locked into [TTDD v2 HyperPipe-MoE `Rev 8`](2026-12-27-ttdd-v2-hyperpipe-moe-architecture.md#v2-m0-0).
**Tool:** [tools/v2_codec_bakeoff/main.swift](../../tools/v2_codec_bakeoff/main.swift) (standalone, read-only, `F_NOCACHE`, `nice 15` + utility QoS next to the live production rank; swap unchanged at `207.56 MiB` before and after).
**Raw data:** [data/2026-12-28-v2-codec-bakeoff.json](data/2026-12-28-v2-codec-bakeoff.json) (`55.6 s` run).

## Why

The `Rev 7` slice layout replaced the Expert #250 proof's global top-`3,072` outliers with a fixed `1`/`2` outliers per row so the GPU can decode without branches. The proof's 12 KiB of outliers could not have stored arbitrary positions anyway: one position in `w1` needs `20` bits plus a `16`-bit correction, so the original numbers had to be re-measured before any V2 code depends on them.

## Method

- Input: rank-0 (`node1`) MXFP4 records from `experts.bin`, four MoE blocks spread over the depth: `3`, `14`, `25`, `37` (`layers.5/25/45/66`).
- **Level 1 (per expert):** Expert #250 of block `3` plus `16` seeded random experts per block (`65` experts). Metrics: weight cosine (`w1`+`w2`), norm ratio, and expert output cosine `w2 · relu²(w1 · z)` on the tokens routed to that expert (at least `64` tokens).
- **Level 2 (routed latent, rank-0 partial):** `1,024` tokens per block, `Σ_k w_k · expert_k(z)` over the real top-10 routing; the `96` most-hit experts kept exact (`hot96-exact`, the V2 configuration) or every expert coded (`all-coded`, worst case).
- **Activation proxy:** `x_sc = RMSNorm(tok_embedding, shortcut_moe_pre_norm)` for token ids `300 + 61·i`, `z = routed_expert_down_proj · x_sc`, real router + biases. These are not real deep-layer hidden states; the hot-96 set is also derived from this proxy (block `3` shows `63.8%` cold routing mass, far above the `≤ 28%` that `V2-M0.1` must prove with real traces).
- All variants keep the source `E8M0` block scales and FP16 per-row gains.

| Variant | Codebook | Bits/weight | Outliers | Slice bytes |
| --- | --- | ---: | --- | ---: |
| **A** | per expert, 32 × 2D | 2.5 | 1 per `w1` row + 2 per `w2` row (2,560) | `557,056` |
| **B** | per expert, 32 × 2D | 2.5 | global top-2,268 (row table + records) | `557,056` |
| **C** | per expert, 32 × 2D | 2.5 | none | `557,056` |
| **D** | **per layer, 1,024 × 4D (10-bit index)** | 2.5 | 2,560 fixed-stride | `557,056` |
| **G** | per layer, 2,048 × 4D (11-bit) | 2.75 | 2,560 fixed-stride | `606,208` |
| **E** | per layer, 4,096 × 4D (12-bit) | 3.0 | 2,560 fixed-stride | `655,360` |

## Results

### Level 1 — mean over experts (min in brackets)

| Variant | Weight cosine | Expert output cosine |
| --- | --- | --- |
| A | 0.9606 (0.9560) | 0.932 (0.914) |
| B | 0.9607 (0.9560) | 0.933 (0.914) |
| C | 0.9592 (0.9545) | 0.929 (0.911) |
| **D** | **0.9687 (0.9667)** | **0.947 (0.934)** |
| G | 0.9773 (0.9745) | 0.961 (0.950) |
| E | 0.9823 (0.9809) | 0.970 (0.963) |

Norm ratio is `1.0000` for every variant (row gains restore it).

### Level 2 — routed-latent cosine, hot-96 exact (mean / 1st percentile)

| Variant | Block 3 | Block 14 | Block 25 | Block 37 |
| --- | --- | --- | --- | --- |
| A | 0.965 / 0.937 | 0.994 / 0.986 | 0.988 / 0.960 | 0.991 / 0.968 |
| B | 0.967 / 0.941 | 0.994 / 0.986 | 0.988 / 0.960 | 0.991 / 0.969 |
| C | 0.963 / 0.935 | 0.994 / 0.986 | 0.987 / 0.959 | 0.990 / 0.967 |
| **D** | **0.973 / 0.948** | **0.995 / 0.989** | **0.990 / 0.966** | **0.993 / 0.976** |
| G | 0.980 / 0.962 | 0.996 / 0.992 | 0.993 / 0.977 | 0.995 / 0.982 |
| E | 0.986 / 0.973 | 0.997 / 0.993 | 0.994 / 0.981 | 0.996 / 0.986 |

## Decision

1. **Lock variant D** (per-layer 1,024-centroid 4D codebook, 10-bit indices, fixed-stride outliers). At the same `544 KiB` it beats every per-expert 2D variant on every block and is the only 2.5-bit variant that passes `WeightCos ≥ 0.965` (min `0.9667`). Its codebooks cost `29 × 8 KiB = 232 KiB` once in `trunkBuffer`.
2. **Outlier placement does not matter:** B vs A is `+0.0001` weight cosine and C vs A only `−0.0014`. Keep the branch-free fixed-stride layout.
3. **The old `Full MoE Block Cos ≥ 0.9990` gate was never a measurement.** No 2.5-bit variant reaches it at the routed-latent level, and even 3.0 bits/weight reaches only `0.986–0.997`. The gate is replaced by measured gates (`V2-M0.2`) and a new **end-to-end quality gate at `V2-M3.3`** (perplexity delta and greedy agreement vs Profile 0).
4. **The `~99.4%` / `< 0.65%` quality figures are now a target, not a proven fact,** until `V2-M3.3` measures them with real activations. Fallback order if the gate fails: G (2.75 bits/weight, `+8.8%` bytes per cold expert), then E (3.0, `+17.6%`), then Profile 0 (lossless MXFP4; keeps `25+` single-session, loses the `90+` four-session projection).
