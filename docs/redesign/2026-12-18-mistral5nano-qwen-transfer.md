# Mistral 5 Nano — Qwen 3.8 optimization transfer

## Scope

This pass reviewed the Qwen 3.8 runtime and Metal paths for techniques that
transfer to the Mistral 5 Nano four-rank runtime without changing model
precision, quantization, top-k selection, or the KV contract. The relevant
Qwen code is the expert storage/I/O, Metal compute, and distributed runtime
implementation; the detailed source ranking came from three read-only audits
of `GlobalExpertCache`, `NVMeSliceReader`, `PredictivePrefetcher`,
`LookaheadStager`, `PrefillExpertBatch`, `MetalBackend/Operations`,
`MetalBackend/Shaders`, `MetalBackend/MetalContext`, and
`DistributedBackend*`.

The guiding constraint was measured Mistral behavior: fixed in-memory experts
put local compute at roughly 0.18 s/token, while file-backed expert records
dominated the remaining decode cost. Qwen techniques that depend on Qwen's
larger resident cache budget, Q8 grid layout, or ANE stack were not assumed
to transfer.

## Adopted changes

| Qwen pattern | Mistral adaptation | Commit |
| --- | --- | --- |
| One queue/context per runtime | Mistral's stateless kernels and all 40 block executors now use the model's single `MetalContext` and command queue. This removed the hundreds of independent Metal queues that had caused wired-memory pressure and was the largest absolute speedup. | `e212cf34`, `7d24b537` |
| Parallel NVMe slice workers | Per-block top-10 expert prefetch now reads records concurrently after early routing, with the cache lock released around provider I/O. | `d724c0fb` |
| Persistent reader state (`NVMeSliceReader`, `ExpertQ3Store`) | Expert reads keep one file descriptor per expert file and recycle page-aligned read buffers; per-record open/close, allocation, and memset are gone. | `fdce293e` |
| Early routing and overlap | MoE gate routing is computed before the block's attention phase, the expert prefetch runs in the background while attention executes, the prefetched records are passed directly to the FFN, and the prefetched wait overlaps the down/shared GPU command. | `b4ee6412`, `d6d4d729`, `9d985c86` |
| Q4 fused down+reduce | The split MXFP4 top-k W2 path now writes the weighted 768-row output directly, eliminating the ten-slot intermediate and the separate reduce dispatch. Table-reference parity tests still pass. | `58a72305` |
| Qwen Q4 row/SIMD vectorization | Mistral's split MXFP4 W1/W2 kernels use a warp per output row, with lanes covering the 24/32 MXFP4 blocks. This improved coalescing without changing the E2M1/E8M0 arithmetic. | `e3147020` |
| Qwen bounded worker pool | Expert prefetch reads are capped at four concurrent workers by default (override with `MISTRAL5NANO_PREFETCH_WORKERS`). A local full-model sweep measured 0.248 s/token at four workers, 0.251 s/token at ten, and 0.339 s/token at one. | `861ab9bf` |
| Preallocated scratch buffers | The routed-expert kernel reuses fixed-size input, weight, intermediate, table-output, and output MTL buffers across calls. | `9bb441fa` |
| Qwen GPU-stage collapse | The wide-file residual `writeAndRead` operation now encodes the write and read dispatches into one command and one wait. | `d8323a45` |

The decode CLI default for `--expert-cache-slots` is now 1. Mistral's measured
per-block hit rate was 77 hits out of 280 second-token requests at capacity 16
(and the same at 32), but the 357 MiB cache footprint made decode slower than
capacity 1 because of memory pressure. The current run therefore keeps one
record per block and relies on the parallel prefetch for the current top-10.

## Measured and rejected transfers

- **Predictive/lookahead prefetch:** Qwen's own 2026-12-16 lookahead report
  found the real GPU L+2 predictor slower by 12.85 ms/token and the prefill
  oracle below its adoption gate. Mistral already prefetches the actual current
  route during attention. No speculative previous-token predictor was added.
- **Large L1/L2 expert cache:** Qwen's cache hierarchy assumes a different
  resident budget. Mistral capacity 16/32/64/128 consistently slowed the
  64-token physical run (best measured 16-slot ~3.02 tok/s versus
  cache-1 ~3.45 tok/s at that point). Mistral does not use Qwen's
  anonymous-mmap L2.
- **BF16 GEMV shape dispatch:** Qwen's specialized small-M/2-row variants were
  evaluated against Mistral's K=3072 shapes. The actual shape sweep measured
  ~0.18–0.23 ms per call for M=4 through M=1024 and ~0.44 ms at M=3072; the
  expected dispatch headroom did not justify changing the shared kernel.
- **Shared-event spin wait:** `MetalContext.commitAndSpinWait` failed command
  status on Mistral's BF16 GEMV path; the A/B commit was reverted
  (`bc3d58ed` / `e08d9c57`) rather than keeping an unverified sync change.
- **Qwen prefill batch/dedup:** A layer-major Phase A implementation was built
  and tested (`cf1ba0a2`, reverted by `84306b08`). It produced exact token IDs
  across all four ranks, but physical prefill was 7.14 s versus 6.85 s for the
  sequential prefetch path. Deduplicating expert records without batched BF16
  GEMM and without overlapping record prefetch with attention regressed the
  26-token prompt, so the sequential path remains the default. A retry needs
  batched trunk GEMM plus overlapped deduplicated expert loading.
- **Memory KV tier:** at 64 tokens, physical decode with memory KV was
  3.992 tok/s versus 3.995 tok/s with the file KV store, and prefill was
  statistically identical. No memory tier was added for short contexts.
- **Qwen mega-CB / ticket-buffer sync:** Qwen's own measurements rejected
  multi-layer mega command buffers and ticket-buffer sync on this M2 memory
  envelope. Mistral did not port either.

## Final measured results

Hardware: four 8 GB M2 nodes, four-rank DCP ring, file-backed sparse KV,
`--expert-cache-slots 1`, FP32-forced ring reductions. Prompt:
`difference swift vs c++ in detail in 10 chapters` (26 tokens), `--max-tokens 64`.

| State | Local steady state | Physical decode | Physical prefill |
| --- | ---: | ---: | ---: |
| Before shared Metal context | ~1.7–1.9 s/token | ~0.55 tok/s | ~32.7 s / 16 tokens |
| Shared context only | ~0.41 s/token | ~4.54 tok/s (4 tokens) | ~5.5 s / 16 tokens |
| Parallel + persistent expert I/O and stage fusion | ~0.25 s/token | 3.98 tok/s | 6.85 s / 26 tokens |
| CPU top-k router (commit `7d1ad41f`) | **0.192 s/token** (fixed experts 0.127) | **5.76 tok/s** | **4.79 s / 26 tokens** |
| Persistent GPU scratch pools (commit `6e0e21c0`) | 0.189 s/token (fixed experts 0.121) | 6.32 tok/s | 4.57 s / 26 tokens |
| CPU wide residual + record wrapper cache | 0.171 s/token (fixed experts 0.088) | 7.65 tok/s | 3.98 s / 26 tokens |
| Generalized FP16 wire (Mistral-only opt-in) | 0.171 s/token | **8.38 tok/s** | **3.68 s / 26 tokens** |
| MoE down/shared/expert overlap | **0.172 s/token** (fixed 0.078) | **8.84 tok/s** | **3.60 s / 26 tokens** |
| Shared-event command waits | **0.171 s/token** (fixed 0.076) | **8.88 tok/s** | **3.43 s / 26 tokens** |
| Background routed experts during attention | **0.168 s/token** (fixed 0.076) | **9.41 tok/s** | **3.46 s / 26 tokens** |
| Replicated ≤2048 sparse KV | 0.168 s/token (fixed 0.077) | **9.57 tok/s** | **3.53 s / 26 tokens** |
| Fused GDP projection + early MoE down | 0.168 s/token (fixed 0.070) | **9.85 tok/s** | **3.44 s / 26 tokens** |

The final 64-token run returned identical token IDs on all four ranks; all
ranks reported 64 generated tokens. Rank resident peaks were 2.24–2.45 GiB.
The current staged binary on all four nodes is
`bc0ccfa5c047a71736490f2c97752566dd15861c90ed43ffe3af5fd0e4b31de2`
(`~/Downloads/TTDD/mistral-run/ttdd`). The production
`~/Downloads/TTDD/bin/ttdd` serving binary remains untouched.

## Verification

- `Mistral5NanoTests`: 69 run, 13 environment-gated skips, 0 failures.
- `PackageTests`: 36 run, 0 failures (including the 12 Mistral package tests).
- Physical short smoke on all four ranks: `Hello`, 4 generated tokens, all
  ranks identical (decode ~5.41 tok/s, prefill ~4.27 s in that run).
- Full canonical 64-token physical run: all ranks identical generated IDs.
- Expert table/split parity, fused top-k parity, wide write/read parity, MoE
  assembly, DCP memory/file KV integration, and ring collective tests pass.

## Operational TB4 notes

Node access during this pass used node1 as the control point and direct TB4
SSH addresses (`node2@10.44.12.2`, `node3@10.44.23.2`,
`node4@10.44.41.2`) for peer commands and SCP deployment. Node3 became
unresponsive over Wi-Fi/Tailscale for a period but remained reachable over the
Thunderbolt path after recovery; all later runs used TB4 addresses.

`ttdd-tb4-copy` transferred bytes correctly (SHA-256 matched), but the target
files were consistently killed with SIGKILL (137) on execution. Removing the
destination and copying with SCP over the same TB4 SSH path, or replacing the
file inode, produced an executable that ran normally. Future executable
deployments should use TB4 SSH SCP with inode replacement until the bulk-copy
receiver's executable-file provenance issue is investigated.

## Final service state

The production TTDD supervisor and `ttdd serve` processes were restored on all
four ranks after these benchmarks. Rank 0 returned `/ready` with
`{"model":"qwen3.8-flash-next","status":"ready"}`; ranks 1–3 logged
`TTDD worker rank N ready and awaiting cluster requests`. Any further physical
Mistral ring run must stop TTDD serving again first.
