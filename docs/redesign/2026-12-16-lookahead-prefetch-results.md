# ANE lookahead prefetch — Phase 2/3 results and recommendation (2026-12-16)

Final result of the lookahead-prefetch work. Phase 0 is in the
[Phase 0 report](2026-12-16-lookahead-prefetch-p0.md). This report covers the
real decode predictor, the ANE feasibility check, and the final recommendation.

## Verdict

**Do not implement lookahead prefetch for either path.**

- **P1 prefill:** NO-GO. The true-oracle ceiling was only −5.5% mean versus the
  15% gate.
- **P2 decode oracle:** GO at −4.30 ms/token, but that was a true-route ceiling.
- **T2.1 GPU L+2 predictor:** NO-GO. The real GPU predictor **regressed by
  12.85 ms/token** (control 93.99, candidate 106.83; three interleaved pairs).
- **T2.1 ANE variant:** not built. A full B=1 HC(L+2)+router ANE stack for the
  target layers costs **422.6 MiB of BF16 weights per rank**, above the
  ∼100 MiB/node new-memory limit. A router-only stack is 115.0 MiB BF16
  (≈57.5 MiB at int8), but needs an `hc_out` input and a new exporter/engine;
  no B=1 lookahead artifacts exist. It would not remove the measured GPU
  HC(L+2) cost without that new engine.

No production feature was added. The opt-in experimental flag
`TTDD_DECODE_LOOKAHEAD=gpu` remains default-off in the source tree.

## Phase 2 — real GPU L+2 predictor

Implemented path:

- `TTDD_DECODE_LOOKAHEAD=gpu` enables the existing `specRouterL2TopK` L+2
  probe, defaulting to top-10 with `TTDD_DECODE_LOOKAHEAD_MAX=4` new reads per
  probe.
- L+2 logits are harvested from `scratchSpecRouterOut` and submitted to the L2
  stager at priority 2; the old 24-slot pool L+2 path is bypassed while the new
  flag is active. The existing GPU L+1 path is unchanged.
- Activation counters are printed on `[TP4-FAST]` as
  `dl=<probes>/<harvests>/<submitted>`. Control runs printed `dl=0/0/0`.

Three interleaved 512-token canonical chat runs, default warm state:

| Pair | Control ms/token | Candidate ms/token | Delta |
| --- | ---: | ---: | ---: |
| 1 | 94.36 | 106.38 | +12.02 |
| 2 | 93.86 | 107.15 | +13.29 |
| 3 | 93.74 | 106.97 | +13.23 |
| **Mean** | **93.99** | **106.83** | **+12.85** |

All six runs produced the identical 512-token output digest
`64ce904632a003bf6046b72e943798a9`.

| Counter | Control mean | Candidate mean |
| --- | ---: | ---: |
| `dl` probes | 0 | 14,670 |
| `dl` harvests | 0 | 14,670 |
| `dl` submitted keys | 0 | 22,165 |
| L2 hits | 16,085 | 29,589 |
| L2 inserts | 42,154 | 64,275 |
| `specH` ms/token | 0.00 | 9.52 |
| `moeMiss` ms/token | 23.79 | 23.48 |

The additional GPU L+2 probe cost **9.52 ms/token**, while the full true-route
oracle gain was only 4.30 ms/token. Even if the predictor had reproduced the
oracle's cache effect exactly, this scheduling variant could not clear the
+3 ms/token adoption gate. In practice the stager did not reduce `moeMiss`
(23.79 → 23.48 ms/token), so the observed regression was larger.

The existing L+2 path runs only on all-hit layers; a miss-path predictor was
not added after the GPU cost alone ruled the variant out. The adoption gate is
therefore failed before any further tuning.

## ANE variant feasibility

The decode ANE variant was not implemented because the full per-layer artifact
does not fit the resource contract. From the promoted BF16 rank package, the
per-layer predictor weights are:

- `mlp.gate.weight` (router): 2,621,440 B
- `mlp_hyper_connection.hc_norm`: 32,768 B
- `input_mix_weight_down.weight`: 3,481,600 B
- `input_mix_weight_up.weight`: 3,481,600 B

That is 9.1875 MiB per target layer. Layers 2–47 (46 models) require
**443,154,432 B = 422.6 MiB per rank**. The only router-only model (the 70 MiB
design in T1.3) is 2,621,440 B per layer, or **115.0 MiB BF16** for 46 layers;
int8 quantization would be about 57.5 MiB, but `coremltools` is not present in
the current build environment and no exporter/engine for B=1 router-only
lookahead exists. The router-only model also needs an `hc_out` input; producing
L+2 `hc_out` on the GPU would retain most of the HC cost that caused the GPU
regression.

The existing `ane-spec-router` models are not installed and the repository has
no exporter for that fused HC(L+2)+router architecture. Building that stack
would require new artifacts, a new engine, an int8 quantization path, and a
fresh recall evaluation. Under the current 100 MiB/node limit it cannot load
the full 46-layer model set.

That future experiment would be **router-only ANE fed from the existing GPU
L+1 probe's `hc_out`, with an offline recall check first**. It is not
recommended as the next step without that recall evidence; the full-HC variant
is memory-infeasible.

## Phase 3 closure

- Phase 0 report: [2026-12-16-lookahead-prefetch-p0.md](2026-12-16-lookahead-prefetch-p0.md)
- This result updates the P2 decision from "oracle GO" to "no predictor
  implementation".
- Runtime code, tests, and evidence are committed on `audit/2026-12-14`.
- No release build was made: neither predictor passed an adoption gate, and the
  production `ttdd` binary remains `a3a6d4cc937c78a0b36992b504a409cf796a2cf1b2f9cc157a97374d2ed4dcdd`
  on all four nodes.
- `docs/redesign/README.md`, the wiki Project-Tracker, and wiki News were
  updated.

## Recommendation

Do not implement lookahead prefetch in production. Keep the Phase 0 route /
profile / oracle instrumentation and the opt-in `TTDD_DECODE_LOOKAHEAD=gpu`
code only as reproducible negative-result infrastructure, or remove them in a
later cleanup. The next ANE work should target a different bottleneck unless the
owner explicitly funds a router-only decode experiment with a recall gate
before runtime work.
