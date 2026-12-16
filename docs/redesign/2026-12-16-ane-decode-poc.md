# ANE decode proof-of-concept — 2026-12-16

Preliminary round of the decode ANE proof-of-concept. The question is whether
ANE work can overlap the GPU routed-MoE decode phase enough to reduce
milliseconds per token. This round profiles the current decode path, exports
batch-1 shared-expert artifacts, and tests fused shared-expert artifacts. No
runtime decode integration is claimed.

## Current decode profile

`TTDD_GPU_PROFILE=1 TTDD_GPU_PROFILE_SPLIT=1` on rank 0, 127 decode tokens,
canonical prompt (profiling disables the fused router/shared path and adds
overhead; use the proportions, not the absolute tok/s):

- wall: **128.95 ms/token** (7.76 tok/s under profiling); production baseline
  is 10.37–10.73 tok/s.
- GPU total: **58.76 ms/token**; host overhead: **45.57 ms/token**.
- GPU stage costs per token include `gdn.fused` **14.68 ms**,
  `hc.write_read_router` **8.55 ms**, `moe.routed_and_shared` **7.13 ms**,
  `qsa` stages about **10 ms**, and `final.mlp_mixer_lm_head` **1.97 ms**.
- The remaining wall time is dominated by host/ring/expert-I/O steps
  (`cacheLoad` 28.35 ms, `moeAllReduce` 13.56 ms, `attentionAllReduce` 7.29 ms
  per token in the step ledger).

## Candidate measurements

### Shared expert

Batch-1 artifacts for layer 0 rank 0 were exported and measured through the
production shared-stage path (`ANEDecodeSharedBenchTests`):

| Path | per layer | ×48 layers |
| --- | ---: | ---: |
| GPU shared (gate/up/scalar/down/scale) | **0.2022 ms** | 9.71 ms |
| Unfused ANE gate/up/scalar + GPU down | **0.6806 ms** | 32.67 ms |
| Fused gate/up/scalar, single linear | **0.0410 ms** | 1.97 ms |
| Fused gate/up/scalar, three linear ops | **0.2152 ms** | 10.33 ms |

The unfused B1 models do not run faster than the existing B8 shared models:
per-model latency is dispatch-bound at about 0.19 ms. Three models per layer
make the unfused ANE stage slower than the whole GPU shared stage.

The fast single-linear fusion is the only result with real performance
headroom, but it **fails the FP16 parity tolerance** against the already
qualified separate ANE models: 10 of 385 outputs exceed the bound, with a
worst value 1.91× the tolerance (gate max abs diff 0.00366, up 0.00305).
The parity-exact three-linear graph has zero mismatches but costs 0.215 ms/layer
and therefore is not faster than the GPU shared stage. A fused gate+up-only
model has the same parity failure.

If the single-linear parity problem were solved, the shared stage could
theoretically save about **1.4 ms/token** sequentially, or up to **3.4 ms/token**
of GPU gate/up work if fully hidden behind routed MoE. Those are upside bounds,
not measured end-to-end results.

### Dense QSA/GDN projections

The existing B8/B16 layer-0 GDN and layer-3 QSA artifacts were measured at the
prefill batch size. Per layer, the GDN input projections alone total
**1.07 ms** and the QSA projections total **1.57 ms**; the GPU decode profile
shows the entire GDN stage at about **0.41 ms/layer** and QSA stages at about
**0.84 ms/layer**. Unfused ANE dense projections are therefore not competitive,
and the dispatch floor makes a per-projection decode path worse. Fused dense
projections remain untested; QSA/GDN composed ANE outputs also failed the
frozen correctness tolerances in earlier prefill work.

### LM head

Not tested in this round. The GPU LM-head stage is 1.97 ms/token (about 2% of
the profiled wall), so it cannot solve the main decode limit by itself.

## Reading of the result

1. Batch-1 ANE dispatch is the dominant per-model cost; simply switching the
   shared or dense projections to ANE is slower.
2. A fast one-GEMM shared fusion is possible, but its FP16 output rounding
   violates the current parity bound; a correctness-preserving fusion is slower
   than the GPU stage.
3. The decode bottleneck is also host/ring/expert-I/O heavy; ANE can at most
   remove part of the GPU compute share.
4. The next useful test is whether a different fused layout/precision can keep
   the one-GEMM speed while meeting parity, or whether the LM head—one large
   GEMM with a single dispatch—is the better ANE target.

## Evidence

- [Decode profile](../../benchmark/results/2026-12-16/ane-decode-poc-r1/decode-profile.txt)
- [Shared GPU vs ANE stage](../../benchmark/results/2026-12-16/ane-decode-poc-r1/shared-stage-bench.txt)
- [Separate B1 shared models](../../benchmark/results/2026-12-16/ane-decode-poc-r1/shared-separate-b1.jsonl)
- [Separate B8 shared models, all layers](../../benchmark/results/2026-12-16/ane-decode-poc-r1/shared-separate-b8-all-layers.jsonl)
- [Fused single-linear timing](../../benchmark/results/2026-12-16/ane-decode-poc-r1/fused-shared-b1.jsonl)
- [Fused graph timing](../../benchmark/results/2026-12-16/ane-decode-poc-r1/fused-shared-graph-b1.jsonl)
- [Fused validation](../../benchmark/results/2026-12-16/ane-decode-poc-r1/fused-shared-single-validation.txt)
- [QSA/GDN model timings](../../benchmark/results/2026-12-16/ane-decode-poc-r1/ane-prefill-15-artifacts.jsonl)
- [Summary JSON](../../benchmark/results/2026-12-16/ane-decode-poc-r1/summary.json)
