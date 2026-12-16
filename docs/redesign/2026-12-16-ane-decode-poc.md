# ANE decode proof-of-concept — 2026-12-16

The decode ANE proof-of-concept. The question is whether ANE work can overlap
the GPU routed-MoE decode phase enough to reduce milliseconds per token. The
POC profiles the current decode path, exports batch-1 shared-expert artifacts,
tests fused shared-expert artifacts, and measures one- and split-command-buffer
overlap schedules. No production decode integration is claimed.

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
headroom. Its intermediate gate/up outputs differ from the separately qualified
ANE models on 10 of 385 values (worst 1.91× the FP16 tolerance), but the
**final shared MLP output** produced through the GPU SwiGLU/down/scale path
matches the GPU baseline with max abs diff **0.000004**. The three-linear graph
has exact intermediate parity but costs 0.215 ms/layer and is not faster than
the GPU shared stage.

### Overlap scheduling

One layer, rank 0, real package weights and real routed-expert slices, ten
routes, batch 1:

| Schedule | per layer |
| --- | ---: |
| GPU routed + shared in one command buffer (baseline) | **0.3360 ms** |
| GPU routed only | 0.2815 ms |
| Fused ANE gate/up/scalar only | 0.0632 ms |
| GPU shared SwiGLU/down only | 0.1250 ms |
| Naive split command-buffer overlap | 0.4313 ms |
| One command buffer with host-event wait for ANE | **0.3480 ms** |

The one-command-buffer schedule keeps parity (max abs diff 0.000004) but is
**0.012 ms/layer slower** than the GPU baseline, about +0.58 ms/token if scaled
to all 48 layers. The naive split schedule is much worse. The overlap hypothesis
is therefore not a win: the GPU's combined routed+shared path already hides
the shared stage well, while the ANE prediction and host-event handoff cost
about as much as the GPU shared work they would replace.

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
2. A fast one-GEMM shared fusion exists and its final shared output passes GPU
   parity, but overlapping it with routed MoE still loses to the GPU’s single
   combined command buffer.
3. The decode bottleneck is also host/ring/expert-I/O heavy; ANE can at most
   remove part of the GPU compute share.
4. The overlap hypothesis is closed for shared-expert gate/up. Dense QSA/GDN
   projections are sequential and unfused are slower; the LM head is a
   remaining untested candidate, but its GPU stage is only 1.97 ms/token and it
   has no same-token overlap opportunity. No decode integration is recommended
   from this proof-of-concept.

## Evidence

- [Decode profile](../../benchmark/results/2026-12-16/ane-decode-poc-r1/decode-profile.txt)
- [Shared GPU vs ANE stage](../../benchmark/results/2026-12-16/ane-decode-poc-r1/shared-stage-bench.txt)
- [Separate B1 shared models](../../benchmark/results/2026-12-16/ane-decode-poc-r1/shared-separate-b1.jsonl)
- [Separate B8 shared models, all layers](../../benchmark/results/2026-12-16/ane-decode-poc-r1/shared-separate-b8-all-layers.jsonl)
- [Fused single-linear timing](../../benchmark/results/2026-12-16/ane-decode-poc-r1/fused-shared-b1.jsonl)
- [Fused graph timing](../../benchmark/results/2026-12-16/ane-decode-poc-r1/fused-shared-graph-b1.jsonl)
- [Fused validation](../../benchmark/results/2026-12-16/ane-decode-poc-r1/fused-shared-single-validation.txt)
- [Overlap schedule](../../benchmark/results/2026-12-16/ane-decode-poc-r1/overlap-schedule.txt)
- [QSA/GDN model timings](../../benchmark/results/2026-12-16/ane-decode-poc-r1/ane-prefill-15-artifacts.jsonl)
- [Summary JSON](../../benchmark/results/2026-12-16/ane-decode-poc-r1/summary.json)
