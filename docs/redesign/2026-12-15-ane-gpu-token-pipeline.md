# ANE/GPU token pipelining (prototype)

## Implemented

`DistributedBatchExecutor` can now split a prefill batch into token groups and
run the ANE fused HC stage for group N+1 while a background GPU worker runs the
MoE for group N. The opt-in configuration is:

```text
TTDD_ANE_PREFILL_BATCH=1
TTDD_ANE_PREFILL_EXACT=0
TTDD_ANE_PREFILL_ENGINE=fused
TTDD_ANE_PREFILL_B64_DIR=/Users/Shared/ttdd-ane-prefill-b64-fused-t1
TTDD_ANE_TOKEN_PIPELINE=1
TTDD_ANE_TOKEN_GROUP=32        # optional, default 32
```

The pipeline requires the fused engine; split-engine mode falls back to the
existing serial path. It is disabled by default and the output hashes match the
GPU baseline (`773e45a84abbedeadcc5757eb6ee4e7a`) for the canonical 64-token
ChatML prompt. The exporter and fused engine now support batch-sized models;
`TTDD_ANE_PREFILL_BATCH_SIZE=32` loads B=32 fused models and the pipeline uses
two groups of 32. B=32 models were generated for all four ranks.

## How it works

1. Run attention/HC read and the attention all-reduce for the full batch as
   before.
2. `DistributedBackend.beginFusedPrefillHC` runs the GPU HC-down projection
   once for all tokens and leaves the down/normalized buffers available.
3. For each token group, `fusedPrefillHCGroup` runs the ANE fused HC-up,
   read-mix and router projection on the main thread and produces the group's
   per-token MLP inputs and router logits.
4. A `GroupMOETask` runs shared + routed MoE for that group on a background
   GPU worker. The main thread immediately computes the ANE HC for the next
   group, so the two devices work on different token groups concurrently. The
   main thread waits for the previous worker before launching the next GPU
   group; the hidden states/collectives remain in batch order.
5. After all groups, the main thread joins the final worker, runs the single
   MoE all-reduce and the HC write for the full batch.

The ANE group method uses host arrays for its outputs and reads only the
GPU-produced down/normalized buffers; the GPU worker uses the separate
shared/routed expert buffers. `GroupMOETask` uses a semaphore and a result box
to propagate worker errors.

## Concurrency evidence

With `TTDD_ANE_TOKEN_PIPELINE_PROFILE=1`, layer 1 of a two-request run logged
intervals relative to layer start (ms):

```text
layer=1 down=4.53 hc=[4.53,8.09][8.15,9.96]
          jobs=[8.15,84.48][84.51,111.75]
```

Group 1's ANE HC interval `[8.15, 9.96]` is inside group 0's GPU MoE interval
`[8.15, 84.48]`: the overlap is real, not just token grouping. Layer 0 and
layers 2–3 showed the same pattern.

## Measured result and present limitation

First paired run (fused t1, no prewarm, group 32):

| Arm | Cold ms | Warm ms |
| --- | ---: | ---: |
| GPU baseline | 5389.72 | 4082.80 |
| Token pipeline | 5952.60 | 4512.51 |

The pipeline is **slower** by about 10% in this configuration. There are two
reasons:

- The fused HC model is fixed at batch 64. Splitting a 64-token batch into two
  groups runs the B=64 ANE model twice; the second call is hidden, but the
  first call is the same exposed ANE work as the serial fused path, and the
  total ANE work doubles.
- Splitting the MoE into two groups loses GPU batch efficiency and repeats
  expert-cache plans. The profile shows group MoE times of roughly 103 ms per
  layer (logs `[8.15,84.48]` + `[84.51,111.75]` for layer 1) versus the
  single-batch baseline.

With B=32 models and two 32-token groups, the exposed first ANE call is half
of the B=64 case. A second pair measured:

| Pair | GPU warm ms | B32 pipeline warm ms | Δ warm ms |
| --- | ---: | ---: | ---: |
| 1 | 4213.48 | 4455.63 | +242.15 |
| 2 | 4188.02 | 4448.22 | +260.20 |
| **Mean** | **4200.75** | **4451.93** | **+251.18** |

This is ~6% slower warm (improved from ~10% with B64 models). The pipeline is a
true concurrency mechanism, but it is not yet a speed win. The remaining gap
is dominated by splitting the GPU MoE: group 0 pays expert loads that are not
overlapped with group 1's compute, and the B32 ANE savings only partly offset
it. The next steps are reducing the MoE-split cost (cross-group prefetch,
larger/more efficient GPU batches), or overlapping ANE with a GPU stage that
does not require splitting MoE (such as cross-sub-batch attention work). All
of that is required before the original max-prefill objective can benefit.

## Files

- `Sources/Runtime/DistributedBackend.swift`: `beginFusedPrefillHC`,
  `fusedPrefillHCGroup`, `canUseFusedTokenPipeline`.
- `Sources/Runtime/DistributedBatchExecutor.swift`: `GroupMOETask`,
  `runMoEGroup`, token-pipeline branch and profiling.
- `tools/export_ane_fused_b64.py`: `--batch-size` support.
- `Sources/Runtime/ANEPrefillBatchRouterEngine.swift`: env-selected batch size.
- Commits: `3991f9bf` (pipeline), `ce0851cd` (profile), `7524bab8` (B32 support), `e4fb9208` (compile/shape fixes), `95dfee6f` (stamp fix).
