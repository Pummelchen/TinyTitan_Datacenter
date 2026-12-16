# Routed-expert MoE hot-expert ANE feasibility — 2026-12-16

Owner-requested one-layer feasibility test for a routed-expert artifact/offload
strategy, with no full runtime integration. The 2026-12-15 routed-expert
gate/up Metal exemption was revoked on 2026-12-16; this test evaluates whether a
hot-expert ANE residency strategy could replace it.

## Method

- Layer 0, canonical 64-token ChatML prompt
  (`difference swift vs c++ in detail in 10 chapters`), one prefill capture.
- `TTDD_ROUTE_TRACE_LAYER=0` added an opt-in diagnostic trace in
  `DistributedBatchExecutor.runMoEGroup`; it records each prefill token's ten
  routed expert IDs and weights.
- `tools/routed_hot_experts_from_trace.py` ranks experts by assignment count and
  reports unweighted and routing-weight coverage.
- The top-8 expert set was exported with `tools/export_ane_routed_expert.py` for
  gate and up on all four ranks, batch 8, using the existing Q4
  high+residual FP16 formulation. The MacBook host has no
  `payloads/routed_experts.bin`, so the exporter ran against minimal package
  roots containing the real manifest and sparse payloads with only the selected
  aligned expert records copied from each node.
- `benchmark/ane_routed_hot_bench.swift` measured compiled ANE model load and
  batch-8 prediction time on node1. `benchmark/ane_routed_expert.swift`
  qualified selected models for ANE placement, numerical parity and
  determinism against the node package.
- `Tests/MetalBackendTests/RoutedHotExpertBenchmarkTests.swift` measured the
  production GPU Q4 path for the same one-expert, batch-8 shape using synthetic
  Q4 weights and the existing prefill kernels. The gate/up-only timing includes
  SwiGLU; the full-expert timing includes gate/up, SwiGLU and down.

## Routing result

Layer 0, 64 tokens, 640 token-expert assignments, 271 unique experts:

| Top K experts | Unweighted coverage | Routing-weight coverage |
| ---: | ---: | ---: |
| 1 | 1.72% | 2.39% |
| 2 | 3.44% | 4.25% |
| 4 | 6.56% | 7.87% |
| 8 | 11.88% | 12.68% |
| 16 | 19.69% | 22.10% |
| 32 | 32.66% | 33.46% |
| 64 | 50.31% | 51.25% |

The top-8 set is `[109, 272, 302, 198, 426, 349, 167, 19]`. The set is
prompt-dependent; this is the canonical-prompt layer-0 result.

## Artifact and latency result

The top-8 set required 64 compiled gate/up models (16 per rank) and **101.25
MiB** for one layer all ranks (24.0–26.6 MiB per rank). Source routed records
for the selected experts were 5.29–5.85 MiB per rank.

ASE predictions are B=8, separate gate and up models:

| Measurement | Median |
| --- | ---: |
| ANE gate+up, 128-channel experts | 0.370–0.375 ms |
| ANE gate+up, 192-channel experts | 0.398–0.405 ms |
| ANE gate+up, mean across top 8 | **0.382 ms** |
| GPU gate/up+SwiGLU, 128 channels | 0.272 ms |
| GPU gate/up+SwiGLU, 192 channels | 0.265 ms |
| GPU full routed expert (gate/up/SwiGLU/down), 128 channels | 0.371 ms |
| GPU full routed expert, 192 channels | 0.334 ms |

The ANE gate/up pair is slower than the GPU gate/up kernel even before the
nonlinearity/down path it still needs on the GPU; for 192-channel experts it is
slower than the complete GPU routed expert. Load time for the 16 rank-0 models
was 1.108 s total, median 45 ms/model (first model 360 ms).

Qualification of expert 109 (128 channels) and expert 272 (192 channels)
passed for gate and up: `ios16.linear` on the Neural Engine, 0 mismatches,
repeated and padded-partial determinism. The models are valid ANE graphs; the
problem is coverage, latency and scale.

The top-8 routing counts require 13 batch-8 groups across the eight experts,
giving about **4.94 ms** of ANE gate/up work for layer 0 per rank. A rough
GPU-side gate/up equivalent for the 76 hot assignments is about 2.55 ms before
accounting for the lost GPU batching and the remaining GPU down path; that
estimate is not an end-to-end measurement.

## Scale projection

For all 48 layers at top-8 per layer, one node needs 768 gate/up models and
1.13–1.25 GiB of ANE artifacts, with roughly 35–53 s of model-load time if
loaded at startup. At top-64, the coverage reaches only ~50%, while one node
needs 6,144 models and 9.0–9.96 GiB of artifacts before other model/runtime
memory. Top-16 covers 19.7% and would still need ~2.3–2.5 GiB per node.

## Verdict

The one-layer hot-expert ANE residency strategy is **not viable**:

1. top-8 covers only 11.9% of routed assignments, so even a perfect offload
   would leave ~88% of routed expert work on the GPU;
2. the ANE gate/up pair is slower than the GPU gate/up path at the relevant
   batch size and still needs GPU SwiGLU/down work;
3. reaching useful coverage requires an artifact set that is too large for the
   nodes, with heavy model-load cost.

No full routed-expert integration is recommended. The production Metal Q4
routed gate/up path is currently unqualified under the revoked exemption; a new
owner decision or a different ANE strategy is required. A fused gate/up model
or a different artifact-loading/coverage design could be tested separately, but
it would not remove the 12%-at-top-8 routing coverage limitation.

## Evidence

- [Routing summary](../benchmark/results/2026-12-16/routed-hot-r1/hot-experts.json)
- [Route trace](../benchmark/results/2026-12-16/routed-hot-r1/route-trace-layer0.txt)
- [ANE timings](../benchmark/results/2026-12-16/routed-hot-r1/ane-rank0.jsonl)
- [GPU timings](../benchmark/results/2026-12-16/routed-hot-r1/gpu-benchmark.jsonl)
- [Computed summary](../benchmark/results/2026-12-16/routed-hot-r1/summary.json)
- [Expert 109 gate qualification](../benchmark/results/2026-12-16/routed-hot-r1/qualify-e109-gate.json)
- [Expert 109 up qualification](../benchmark/results/2026-12-16/routed-hot-r1/qualify-e109-up.json)
- [Expert 272 gate qualification](../benchmark/results/2026-12-16/routed-hot-r1/qualify-e272-gate.json)
- [Expert 272 up qualification](../benchmark/results/2026-12-16/routed-hot-r1/qualify-e272-up.json)
