# Mistral 5 Nano — ANE core experiment

## Scope

The four M2 nodes expose a 16-core ANE. Existing TTDD evidence showed that
batch-1 ANE projections are dispatch-bound and that Qwen's ANE prefill models
were slower than the GPU path. This experiment tested the largest Mistral
decode linear projection, the per-rank LM head, and a representative trunk
projection (`layers.0.attention.wk`) using real node1 weights.

Artifacts were generated on the MacBook with coremltools 9.0 (MIL
`ios16.linear`, FP16 weights, ML Program), compiled with `coremlcompiler`, and
run on node1 with `MLModelConfiguration.computeUnits = .cpuAndNeuralEngine`.
Every executable operation was checked with `MLComputePlan`; a CPU-preferred
operation is reported as a failed ANE placement rather than hidden.

## Results

| Projection | Batch | Placement | Median latency | Per token |
| --- | ---: | --- | ---: | ---: |
| LM head 65536×3072 | 1 | CPU-preferred (`MLCPUComputeDevice`) | — | — |
| LM head 65536×3072 | 8 | ANE, 1× `ios16.linear` | 6.800 ms | 0.850 ms |
| LM head 65536×3072 | 16 | ANE, 1× `ios16.linear` | 6.740 ms | 0.421 ms |
| `layers.0.attention.wk` 2304×3072 | 1 | CPU-preferred | — | — |
| `layers.0.attention.wk` 2304×3072 | 16 | ANE, 1× `ios16.linear` | 0.490 ms | 0.0306 ms |

GPU comparison (Metal BF16 GEMV, batch 1):

- `wk` 2304×3072: **0.296 ms**
- LM head 65536×3072: previously measured **~4.8 ms**

The ANE LM-head test input was a deterministic 3072-element vector. Batch-8
and batch-16 runs both returned local argmax index **43806**; the FP32 CPU
reference returned the same index with value 1.3223095 versus ANE 1.3222656
(absolute error ~4.4e-5). The LM-head checksum matched the FP32 reference
within the expected FP16 rounding.

## Interpretation

- A batch-1 ANE path cannot be used for the current single-stream decode:
  Core ML assigns both the LM-head and `wk` `ios16.linear` operations to CPU.
- Padded batch-8/batch-16 LM-head execution is slower than the ~4.8 ms GPU
  batch-1 LM head (6.8 ms), so it is not a valid single-token decode offload.
- ANE throughput is large at batch 16: ~10× lower per-token linear latency for
  `wk` and ~11× for the LM head relative to the GPU shape baseline. The ANE's
  biggest Mistral impact is therefore a **batched prefill or multi-token /
  speculative verification** path, not current batch-1 decode.
- A real ANE prefill integration would need batched attention/MoE/collective
  execution plus compiled Core ML artifacts for every projection. The current
  runtime remains Metal for decode and does not claim an ANE prefill path.

The benchmark source is `benchmark/ane_mistral_lmhead.swift`; the temporary
Core ML artifacts were generated on the MacBook and are not installed into
the production package. TTDD serving was restored after the experiment.
