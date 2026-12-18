# Mistral 5 Nano TTDD runtime design (2026-12-18)

Status: **design plus first implementation slice**. The converter, split
packages, and strict split-package reader now exist. This document describes
how the remaining runtime should execute them; it does not claim that Mistral
serving or any of its kernels are implemented.

## Fixed constraints

- Four M2 nodes with 8 GiB unified memory each, a raw-L2 Thunderbolt ring, and
  the productive Qwen 3.8 TTDD deployment. No TTDD rank may be stopped for this
  work.
- Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active,
  1M context, 512 routed experts per MoE block, top-10 + 1 shared expert.
- The four-way fast package is already available. Per node it is 16.192 GB:
  **12.407 GB routed + MTP experts** and **3.785 GB trunk**. Routed experts stay
  native MXFP4; no second quantization is allowed.
- Important geometry: the 72 sublayers collapse to **40 decoder blocks**: 32 GDP
  linear-attention, 8 sparse MQA, 28 MoE, 4 dense FFN, 8 without FFN. A runtime
  must not create 72 layers.
- Sparse MQA details: 16 query heads × 256, one KV head, top-k **2048**, and
  four indexer heads × 128. All eight sparse layers have their own `full`
  indexer in `dsa.sharing`; there are no shared indexers in this checkpoint.
- GDP details: 24 QK heads × 128, 24 V heads × 64, conv width 4, three
  Householder updates, recurrent state. Its state is bounded, not context-sized.
- MoE: latent width 768, expert hidden width 4096, squared-ReLU clamp at 16,
  routed scale 3.16, normalized-sigmoid routing with load-balancing bias and a
  shared expert. Converter layout keeps all 512 experts on every node with
  1024 of 4096 intermediate channels per rank; each record is 816 KiB.
- Quality constraint: no quality reduction beyond the checkpoint's own
  MXFP4/BF16 precision and ordinary floating-point rounding. In particular:
  no new Q4/Q8 conversion, no KV quantization, no approximate top-k, no
  activation quantization, and no pruning.

## Decision summary

1. **Default precision is the `fast` profile**: BF16 trunk, native MXFP4 routed
   experts and MTP experts, BF16 K/V and BF16 indexer keys. The official FP8
   KV/indexer and MXFP8 trunk remain reference/comparison modes, not the
   quality-default path.
2. **Keep the four-way channel-sliced expert layout.** Every rank computes a
   partial result for every routed expert and the latency contribution is
   reduced over the ring. This avoids expert all-to-all routing at batch size 1.
3. **Sparse MQA uses exact four-way decode-context parallelism (DCP).** Each
   rank owns one quarter of the token positions for K/V and indexer keys. Every
   rank computes the exact global top-2048, attends the selected rows it owns,
   and contributes its partial attention. FP32 LSE combination produces the
   exact softmax result. This is the same high-level contract as the reference
   `MistralSparseMQABackend` DCP path.
4. **BF16 K/V is stored on SSD, not in the 8 GiB of RAM.** Indexer keys stay in
   RAM because every decode step scans them. Only the selected top-k K/V rows
   are read from SSD. A small RAM row/page cache holds the hot rows.
5. **Text trunk weights stay resident; experts are paged.** Keep the text
   attention, routers, controls, dense FFN, shared experts, and LM head in RAM.
   Embeddings, vision, and MTP weights are mapped from SSD unless active. The
   expert L1/L2 cache receives the remaining RAM budget.
6. **Decode prefetches selected expert records and selected KV rows.** The
   runtime maximizes the 816 KiB expert cache, overlaps SSD reads with the
   current block, and keeps the LM head resident. MTP is an optional exact
   speculative path, not a prerequisite.
7. **Prefill is chunked and expert-grouped.** Large token chunks amortize the
   expert-weight sweep. A 512-token chunk can activate nearly all 512 routed
   experts, so the per-node expert sweep is about 11.98 GB regardless of how
   those tokens are grouped. Chunk size is therefore the main prefill knob.
8. **A 1M prompt prefill is an exact but long-running capacity path, not an
   interactive target.** The DSA indexer remains exact and therefore has an
   O(T²) score/top-k cost. 1M **decode** from an existing cache is the real
   memory/performance target.

## Precision policy

| Component | Default quality mode | Optional reference mode | Reason |
|---|---|---|---|
| Attention/GDP/dense trunk | BF16 weights, FP32 accumulation | Official MXFP8 trunk | Fast avoids MXFP8 decode; BF16 is the higher-precision source form |
| Routed/MTP experts | Native MXFP4 + E8M0 | Same | This is the checkpoint format; never re-quantize |
| Sparse K/V | BF16 | Official FP8 KV | BF16 is lossless relative to the source; SSD capacity is adequate |
| Indexer keys | BF16 | Official FP8 indexer | BF16 keeps selection faithful; 0.5 GiB/node at 1M is affordable |
| Softmax/top-k | FP32 score and LSE | Same | Exact top-2048 and stable cross-rank combination |
| Residual streams | FP32 combine, BF16 storage where the model uses it | Same | Preserve wide-residual semantics |
| Embedding/output logits | BF16 embedding; FP32 final logits per `unemb_logits_in_fp32` | Same | Model requirement |
| MTP | Off by default | Exact speculative on/off A/B | Current TTDD evidence for MTP is negative; benchmark Mistral separately |

The optional FP8 modes are useful for matching the official reference and for
later memory experiments, but they are not silently used in the quality path.

## The 1M-context memory design

### Memory arithmetic

For the eight sparse layers with one KV head:

```
KV per token, all eight layers, replicated:
  8 layers * (256 K + 256 V) * 2 bytes = 8 KiB/token
1M replicated KV: 8 GiB
With exact four-way token-sharded DCP:
  8 KiB / 4 = 2 KiB/token/rank
1M DCP KV per node: 2 GiB
```

The indexer key row is one 128-element vector per token per sparse layer:

```
BF16 indexer keys, all eight layers: 8 * 128 * 2 = 2 KiB/token
DCP-sharded per node at 1M: 512 MiB
The 4 indexer query heads all use this one key row.
```

The selected attention rows are only:

```
8 layers * (2048 top-k / 4 ranks) * 1024-byte BF16 K/V row
  = 4 MiB/token/rank when all top-k rows miss cache
```

### Storage and resident state

Each rank's KV file is laid out as 8 layer files with one 1024-byte BF16
`[K | V]` row per owned position. DCP ownership is token-interleaved
(`position % 4 == rank`) so selected rows are balanced across ranks. A per-layer
indexer-key array in RAM uses the same ownership. The row offset is derived
from the request's global position and rank, so no full 1M KV allocation is
needed in memory.

At 1M context with the quality-default precision:

| Per-node item | RAM / SSD | Approx. size |
|---|---|---:|
| Text trunk resident (attention, routers, controls, dense FFN, shared experts, LM head) | RAM | ~2.24 GiB |
| Embedding table | mmap/page cache | ~0.38 GiB if resident |
| BF16 indexer keys (DCP shard, 1M) | RAM | 0.50 GiB |
| Selected K/V hot-row cache | RAM | 0.125 GiB |
| Expert L1/L2 cache | RAM | 1.50 GiB |
| Decode workspace | RAM | 0.25 GiB |
| **Resident total, excluding embedding pages** | **RAM** | **~4.62 GiB** |
| Full BF16 K/V, DCP shard | SSD | 2.00 GiB |
| Model package | SSD | 16.19 GB |

The resident total is deliberately below the existing Qwen physical-footprint
allowance (5,222.4 MiB). The exact trunk split is from the fast manifest:
attention 1.066 GiB, control 0.329 GiB, dense FFN 0.141 GiB, LM head 0.375 GiB,
and shared experts 0.328 GiB. Vision (~0.824 GiB) and MTP (~0.49 GiB including
expert weights) are not part of the text-resident set.

For comparison, the DCP-sharded CPU/view sizes would be:

- official FP8 KV on SSD: ~1.0 GiB/node at 1M;
- official FP8 indexer in RAM: ~0.25 GiB/node at 1M.

Those are reference modes. The quality path uses BF16 because it still fits the
node and avoids an unexplained approximation relative to the source weights.

### KV lifecycle

- **Prefill:** each rank computes and writes only its owned K/V rows. Indexer
  keys are appended to the RAM array. One layer's 1M BF16 KV shard is only
  256 MiB, so a layer can be streamed through SSD without holding all eight
  layers in RAM.
- **Decode:** the global top-k is merged first; each rank filters to rows it
  owns, reads them from the SSD row store (or the hot-row cache), runs its
  partial attention, and participates in the FP32 LSE combine.
- **Hot rows:** recent tokens and recently selected rows stay in RAM. The
  normal short/medium-context case therefore keeps all K/V in RAM and pays no
  SSD gather latency; only long contexts exercise the cold row store.
- **Prefix cache:** prefix pages are also four-way sharded. A cached prefix
  reuses its own rank-local rows and indexer keys; branch requests must not
  copy the full 1M K/V into every rank.
- **Capacity:** one 1M sequence costs 2 GiB of SSD per node. Multiple concurrent
  1M sequences must be limited or evicted; the indexer RAM cost scales with
  each active context.

## Decode path: maximize tokens/s

### Block execution

For each of the 40 blocks, execute the mixer and its FFN in the model's order:

1. **Wide residual read/RMSNorm**: three residual streams are mixed with the
   model's read/write/retention parameters. Fuse the read with RMSNorm.
2. **GDP block (32 total)**: convolutions, decay/beta, three Householder
   updates, recurrent state update, output gate, O projection, and the ring
   reduction. GDP state is small and sharded by heads; it does not use DCP.
3. **Sparse MQA block (8 total)**: local query heads, DCP query gather, indexer
   scan on the local indexer-key shard, global top-2048 merge, selected local
   K/V gather, sparse attention, LSE combine, local O projection, and ring
   reduction.
4. **MoE block (28 total)**): replicate the router, compute normalized-sigmoid
   top-10 + shared choice deterministically, prefetch the selected 816 KiB
   records from the expert cache/SSD, run native MXFP4 gate/up and down
   projections, apply clamped squared-ReLU, and reduce the partial latent
   updates over the ring.
5. **Dense FFN (4) or no-FFN (8)**: dense FFN uses four-way intermediate
   splitting; no-FFN blocks continue directly to the next mixer.

### Exact DCP sparse attention

Each rank holds four of the 16 query heads. The single KV head is replicated in
the weight package, but its cache rows are sharded by token. For a layer:

1. Every rank computes its local Q heads and participates in the ring
   all-gather so every rank has all 16 query heads for the row shard it owns.
2. The indexer uses four query heads × 128 dimensions against the local
   128-element indexer key rows. Each rank computes local top-2048 candidates
   and the ring merges them into the global top-2048. This is exact: a global
   top-2048 item must be in its owner's local top-2048.
3. Each rank filters the global top-k to positions it owns, reads those K/V
   rows, runs sparse attention for all query heads, and produces an FP32 LSE.
4. The ranks combine partial outputs and LSEs. Each rank then keeps its own
   four-head slice for the local O projection.

This is the exact DCP result, not a quality tradeoff. At short context the
filtered local row set fits in the hot-row cache; at 1M the average selected row
count per rank is 512 rows per layer. The top-k merge is tiny (2048 candidates
per rank), while the indexer scan is local and parallel.

### Expert cache and prefetch

- Keep the existing L1/L2 concept, but use the group-32, 816 KiB Mistral expert
  record. Do not reinterpret it as the Qwen group-64 layout.
- Allocate roughly **1.5 GiB** to expert cache at 1M context; at shorter context
  the cache can grow as indexer and KV hot state shrink.
- A decode step selects at most 10 routed experts per MoE block. After the
  router result is known, issue all selected record reads together. The shared
  expert is already resident and can run while routed records arrive.
- Prefetch the next token's expert set speculatively from the previous route,
  but discard on a miss. Correctness depends only on the actual route.

The active I/O budget is:

```
routed records per token per node:
  28 MoE blocks * 10 experts * 835,584 bytes = 223.1 MiB
```

The text trunk is touched through RAM (about 2.4 GiB/token/node), not through
the SSD path. Indexer scanning at 1M costs about 0.5 GiB/token/node of RAM
reads. Selected K/V adds at most 4 MiB/token/node when cold.

### Ring and overlap

- Keep the channel-sliced expert layout and reduce partial expert latents once
  per MoE block.
- Fuse wide-residual read/write with RMSNorm and, where possible, with the
  adjacent additive update so the residual streams do not make extra passes.
- Overlap expert SSD fetches with shared-expert/dense work and the ring
  reduction of the preceding block where dependencies allow.
- Do not add pipeline stages that replicate the full model on multiple nodes or
  add unmeasured collectives. DCP adds only the query gather, top-k merge, and
  LSE combine; all are small relative to the MoE traffic.

### Engineering targets

These are gates to measure, not current results:

- 512-token single-stream decode: at least the current Qwen 11.31–11.37 tok/s;
  target 15–20 tok/s with a warm expert cache.
- 1M-context decode: no swap, resident footprint near the 5.2 GiB class; target
  5–10 tok/s from a prebuilt cache. Indexer scanning and cold expert reads are
  the expected limits.
- No additional quantization mode is used to reach these targets.

## Prefill path: maximize tokens/s

1. **Chunked prefill.** Use GPU-friendly chunks (start at 512 and tune toward
   4K tokens) so expert weights are reused over many tokens. A bigger chunk
   amortizes the unavoidable all-expert sweep.
2. **Expert grouping.** For each MoE block, route all chunk tokens, group token
   assignments by expert, and run one weight-stationary native-MXFP4 GEMM per
   active expert. The four channel-sliced ranks each process their local 1024
   channels, then reduce the latent updates.
3. **Dense trunk and dense FFN.** Use BF16 matrix kernels with FP32 accumulation.
   Keep the LM head and text trunk resident.
4. **Sparse attention.** Use the same exact DCP top-k/attention/LSE contract as
   decode. Prefill may run the attention kernel on the BF16 shard and write the
   K/V rows to the SSD store as it goes; the indexer cache grows in RAM.
5. **One layer at a time.** A 1M context needs only one layer's 1M BF16 KV shard
   in a transient workspace (about 256 MiB per rank), not all eight layers.
6. **Prefix reuse.** Reuse DCP-sharded prefix K/V and indexer keys for repeated
   prompts; this is the main way to make long-prompt prefill useful.
7. **Do not depend on ANE for the first delivery.** Evaluate ANE offload for
   dense BF16 trunk/FFN prefill after the Metal path is measured. Any ANE path
   must preserve the same precision contract and be gated separately.

### The 1M prefill reality

The DSA indexer is exact and causal: for every query it must score all prior
indexer keys before choosing top-2048. At 1M tokens that is about
`0.5 * 10^12` query/key pairs per sparse layer, across eight indexer layers,
with four 128-dimensional indexer query heads. The arithmetic alone is on the
order of `2e15` multiply-adds, before the top-k selection and attention work.
On four M2 GPUs this is a long-running job, not an interactive prefill target.

The implementation should still make it correct and memory-bounded: chunked,
exact top-k, SSD KV writes, RAM indexer keys, no approximation. “Max prefill”
should be interpreted as maximizing interactive prefill for normal contexts;
full 1M prompt ingestion is a separate background mode. If an interactive 1M
prefill is required, it needs substantially more compute than the four M2
nodes provide.

## Quality and validation

### Exactness invariants

- Use **native MXFP4** routed and MTP experts with no re-quantization.
- Use **BF16** for trunk, KV, and indexer keys in the quality path.
- Compute indexer scores and top-k in FP32; use exact top-2048, never a
  sampled or block-approximate indexer.
- Combine DCP attention with FP32 log-sum-exp. Empty local shards contribute
  zero weight.
- Preserve the router's normalized-sigmoid/bias semantics and deterministic
  top-k ordering.
- Preserve GDP's decay, Householder count, convolution, and output gate;
  preserve the three wide-residual streams and their retention/forget rules.
- Preserve squared-ReLU's clamp scale, the latent RMSNorm, and shortcut path.
- Use FP32 final logits and the model's `unemb_logits_in_fp32` behavior.
- Keep vision and MTP out of the text precision path unless explicitly enabled.

### Reference gates

1. Verify package reader/manifest invariants against the fast split bundle.
2. Compare per-layer and final logits against the official Mistral reference
   (preferably with the official FP8 modes disabled when checking the BF16
   path), on short and long prompts.
3. Require exact top-k sets and deterministic tokens under fixed sampling.
4. Run the frozen golden-prompt suite and the existing media/corpus gates.
5. Measure no-swap and resident-footprint requirements at 32K and 1M.
6. Benchmark decode/prefill at 128, 512, 4K, 32K, and 1M and report the
   official FP8 reference separately.

## Implementation sequence

1. **Package/geometry layer:** add a Mistral-5-Nano reader for
   `ttdd.mistral5nano.split`, the 40-block geometry, expert-record layout, and
   strict manifest validation. No serving changes.
2. **Kernels and single-block correctness:** BF16 GEMV/GEMM, native-MXFP4
   expert kernels, router, squared-ReLU, wide residual, GDP recurrent/chunked
   scan, sparse-MQA/indexer kernels.
3. **MoE and cache:** channel-sliced expert execution, 816 KiB L1/L2 cache,
   prefetch, LM head/embedding split.
4. **DCP and long-context memory:** token-interleaved KV/indexer ownership,
   exact top-k merge, FP32 LSE combine, SSD row store, hot-row cache, prefix
   cache.
5. **Performance:** decode overlap/cache tuning, prefill chunk/expert grouping,
   ring latency and kernel profiling.
6. **Optional exact extensions:** MTP speculative decoding, vision, official
   FP8 reference modes, and ANE experiments. Each is separately gated.

No step requires stopping the productive Qwen TTDD ranks until a separate
deployment decision is made.

## Open decisions

- Confirm that the exact 1M prompt prefill is acceptable as a long-running
  background operation rather than an interactive requirement.
- Confirm BF16 KV/indexer as the production quality mode; keep official FP8 as
  an explicit reference mode.
- Decide whether MTP is in scope for the first decode target after measuring its
  acceptance rate on M2.
- Decide whether the 30-layer vision tower is in the first Mistral release or
  remains a separate media milestone.
- Measure the real M2 SSD random-read bandwidth for the KV row store and expert
  cache before fixing the final L1/L2 split.

## Implementation progress

- 2026-12-18: `Sources/Package/Mistral5NanoPackage.swift` adds the strict
  `Mistral5NanoPackageReader`. It validates the four-node cluster manifest,
  40-block/28-MoE geometry, four-way 816 KiB expert records, per-node manifest
  identity, contained file paths, declared file sizes, tensor byte lengths,
  MXFP8 block-32 packing, non-overlapping ranges, and expert-block ranges. It
  exposes bounded range reads for tensor shards and routed/MTP expert records
  without loading the full package.
- Four tests in `Mistral5NanoPackageReaderTests` passed on node1 from commit
  `67cc0a87`: valid synthetic fast package tensor/expert reads, invalid expert
  record geometry, declared file-size mismatch, and out-of-file tensor range.
  The tests run on a side build; the productive Qwen TTDD ranks were not
  restarted or reconfigured.
- 2026-12-18: `Sources/Package/Mistral5NanoGeometry.swift` adds the typed
  40-block execution geometry (mixer/FFN/sublayer map, GDP/sparse/MoE/dense/no-
  FFN indices, routed expert-block lookup, MTP blocks). The geometry currently
  comes from the validated cluster manifest; `params.json` cross-validation is
  still pending.
- 2026-12-18: `Sources/Package/Mistral5NanoMXFP4.swift` adds a CPU reference
  decoder for the 816 KiB native-MXFP4 expert record: E2M1 LUT, low-nibble-
  first order, E8M0 block scales, 1024×768 `w1`, and 768×1024 `w2`.
  `Mistral5NanoMXFP4Tests` covers nibble order, scale exponent, and record
  length. All eight Mistral package tests passed on node1 at commit
  `9b824949`.
- 2026-12-18: added a standalone `Mistral5Nano` library target with
  `Mistral5NanoExpertKernel`. The Metal shader performs the native-MXFP4 `w1`
  projection, the exact `relu(16*tanh(x/16))^2` clamped squared-ReLU, and the
  native-MXFP4 `w2` projection against the CPU reference. Its node1 test passed
  at commit `aaf9fcba`; the two projections currently use separate command
  buffers and this is a correctness baseline, not the final decode/prefill
  schedule. Together with the eight package tests, 10 Mistral tests passed on
  node1.
- 2026-12-18: `Mistral5NanoExpertKernel.forwardTopK` adds a fixed top-10
  execution path for ten MXFP4 records in slot order, weighted latent
  reduction, and a CPU-reference parity test. This validates the multi-expert
  aggregation contract; it is not yet the router, shared-expert, latent-
  projection, cache-slab, or final fused latency path. Eleven Mistral tests
  passed on node1 at commit `2de664e2`.
- 2026-12-18: `Sources/Package/Mistral5NanoModelParams.swift` validates the real
  source `params.json` (dimensions, 72-sublayer pattern, MoE/GDP/DSA/vision/MTP
  settings, wide-residual retention, quantization policy). It cross-checks the
  hybrid pattern and every DSA sharing entry against the split cluster
  architecture. `Mistral5NanoPackageReader.readMetadataFile` reads the contained
  `metadata/params.json`, and `Mistral5NanoModelParams(reader:)` combines both
  checks. The actual source config fixture is now a PackageTests resource.
  Fourteen Mistral tests passed on node1 at commit `c3d7cfa4`.
- 2026-12-18: `Mistral5NanoRouter.swift` adds exact normalized-sigmoid routing
  with score-space load-balancing bias, deterministic top-10 lower-index
  tie-breaking, routed scale 3.16, and a Metal kernel matching the CPU
  reference. The router still consumes router logits; the BF16/f32 gate GEMV is
  a later step. Seventeen Mistral tests passed on node1 at commit `2d46f00f`.
- 2026-12-18: `Mistral5NanoGateKernel` now runs the BF16 gate projection
  (`512×3072`) through the existing optimized `MetalBackend` BF16 GEMV and feeds
  its F32 logits into the exact router. A CPU reference gate/router comparison
  passes on node1. The router is now wired to a real gate projection, but the
  down/up projections, shared expert, wide residual, and router-ID record
  gathering remain. Eighteen Mistral tests passed on node1 at commit
  `148751e9`.
- 2026-12-18: `Mistral5NanoBF16LinearKernel` now provides a reusable BF16/F32
  GEMV for the down (`768×3072`) and up (`3072×768`) projections, and the gate
  path was refactored to use it. `Mistral5NanoRMSNormKernel` adds generic F32
  RMSNorm with BF16 weights for the 768-element routed latent projection.
  CPU-reference tests cover both projection shapes and RMSNorm. Twenty Mistral
  tests passed on node1 at commit `a6bef8de`.
- 2026-12-18: `Mistral5NanoRoutedMoE` assembles the routed latent block:
  BF16 gate → exact router → record provider → four-rank channel-sliced MXFP4
  experts → latent partial, followed by latent RMSNorm and the BF16 up
  projection after the inter-rank latent sum. A synthetic four-rank test
  simulates the all-reduce and matches the CPU reference for each rank, the
  down projection, the summed latent, and the final hidden output. Twenty-one
  Mistral tests passed on node1 at commit `f80fb2a1`.
- 2026-12-18: `Mistral5NanoClampedFFN.swift` adds the clamped squared-ReLU
  activation and a reusable BF16 clamped FFN. Tests cover the shared-expert
  local shape (1024 intermediate channels, four-rank partial sum) and the dense
  FFN local shape (3072 intermediate channels). Shared-expert and dense-FFN
  outputs are per-rank hidden partials until the four-rank sum. Twenty-four
  Mistral tests passed on node1 at commit `81f047e4`.
- 2026-12-18: `Mistral5NanoWideResidualKernel` implements the three-stream BF16
  wide residual: sigmoid read mixing with the BF16 rounding point, read+RMSNorm,
  write/retention update, and write-then-read. Tests cover exact BF16 write
  parity, read+RMSNorm parity to one BF16 ULP (the GPU uses fused multiply-add
  and `rsqrt`), and write-and-read composition. Twenty-five Mistral tests passed
  on node1 at commit `1dc2682a`.
- 2026-12-18: `Mistral5NanoTensorCatalog` derives every required trunk tensor
  name from the 40-block geometry, including the source layer mapping: mixers
  use the first sublayer, dense FFNs use the second, and MoE FFNs use the first
  (shared with the mixer). It also lists the embedding, output, final norm, and
  final wide-readout names. The catalog was validated against the real
  `node1` manifest fixture for all blocks. That real manifest exposed that
  replicated tensor entries carry a null `source_range`; the package reader now
  accepts that optional field, fixing a real-package decode failure that the
  synthetic fixture had missed. Twenty-six Mistral tests passed on node1 at
  commit `379fea7d`.
- 2026-12-18: `Mistral5NanoGDPKernel` adds the GDP decode preparation path:
  Q normalization with the source scale, K normalization with Householder
  update-major layout, V update-major layout, decay/beta gate computation,
  and the SiLU-gated grouped RMSNorm (64-wide groups, BF16-rounded output).
  Tests compare the preparation outputs and gated norm to CPU references.
  Twenty-eight Mistral tests passed on node1 at commit `d3e3c349`.
- 2026-12-18: `Mistral5NanoGDPAttention` now runs a complete one-rank GDP decode:
  BF16 q/k/v/gate/decay/beta projections, causal convolution state, Householder
  preparation, three delta-rule updates, SiLU-gated norm, and the local `o_proj`
  hidden partial. State buffers persist across calls. An audit correction
  replaced the Qwen-style normalized-variance L2 formula with the source FLA
  formula `x / sqrt(sum(x²)+1e-6)` (with `q` additionally scaled by
  `1/sqrt(128)`). A full synthetic decode matches the CPU reference. Twenty-nine
  Mistral tests passed on node1 at commit `fb8c466d`.
- 2026-12-18: `Mistral5NanoDecoderBlock` adds the single-token block
  orchestration: pre-attention mixer read, pre-attention MoE shortcut read,
  attention write, post-attention FFN read, FFN update write, and the no-FFN
  path. Attention and FFN are injected as callbacks that must return complete
  (already all-reduced) updates; the block performs no collective
  communication. Tests compare all callback inputs and the final streams
  against direct wide-residual kernel calls for both MoE-style and no-FFN
  blocks. Thirty-one Mistral tests passed on node1 at commit `1cdd46ea`.
- 2026-12-18: `Mistral5NanoMoEFFN` composes the routed latent MoE and shared
  clamped FFN. Its `local` stage returns the routing, channel-sliced routed
  latent partial, and shared hidden partial; callers reduce those across ranks
  and call `finish` to apply latent RMSNorm/up-projection and add the shared
  hidden update. The test verifies both reduction callbacks are invoked once
  and that the final update follows the supplied reductions. Thirty-two
  Mistral tests passed on node1 at commit `84535aed`.
- 2026-12-18: `Mistral5NanoLayerNormKernel` adds generic BF16-weight LayerNorm
  with the BF16 rounding point. `Mistral5NanoIndexer` adds the DSA indexer
  query path: LayerNormed hidden → `wq_b`, hidden → `wk`, hidden →
  `weights_proj`, k LayerNorm, scaled head weights, BF16 key-cache scoring, and
  exact top-k selection. The existing QSA selection kernel is reused with
  `blockRatio=1` for individual token selection. Thirty-four Mistral tests
  passed on node1 at commit `208ca731`.
- 2026-12-18: `Mistral5NanoSparseAttention` adds the local sparse-MQA path:
  BF16 q/k/v projections, BF16 KV cache, exact softmax over a supplied selected
  row list (up to 2048), weighted V accumulation, and the local `o_proj` hidden
  partial. Tests compare a four-token sequence with selected-row attention to a
  CPU reference. Thirty-five Mistral tests passed on node1 at commit
  `21602ed4`.
- 2026-12-18: `Mistral5NanoSparseMQA` now composes the local sparse-MQA path:
  indexer preparation, indexer key-cache append, exact top-k selection over the
  current cache, KV append, sparse attention, and local output projection. Top-k
  is clamped to the current visible token count. The test verifies composition
  against a reference indexer + sparse-attention sequence. Thirty-six Mistral
  tests passed on node1 at commit `2ada8c85`.
- 2026-12-18: added the model boundary pieces: vocab-sharded local embedding
  lookup with zero vectors outside the local slice, three-stream initial
  residual construction, local LM-head logits, and the final wide-residual
  readout plus replicated RMSNorm. Embedding still needs the four-rank
  all-reduce and LM-head logits need the vocabulary gather in the runtime.
  Thirty-nine Mistral tests passed on node1 at commit `0f9d070c`.
- 2026-12-18: `Mistral5NanoDCP` adds token interleave ownership/local-index
  mapping (`position % 4`, `position / 4`), per-rank indexer candidates with
  global positions, exact global top-k merge, and LSE combine for sharded
  sparse attention. The test splits a 4096-key indexer cache across four ranks
  and verifies that merged local candidates exactly reproduce the full top-2048
  selection. Forty-two Mistral tests passed on node1 at commit `4589d235`.
- 2026-12-18: sparse attention now exposes `project`, `appendKeyValue`,
  `partialAttention` (normalized local rows plus per-head LSE), and
  `applyOutputProjection` separately. A test splits the cache into two shards,
  combines their partial attention/LSE, and matches the full attention +
  `o_proj` result. Forty-three Mistral tests passed on node1 at commit
  `ceca3968`.
- 2026-12-18: `Mistral5NanoSparseMQADCP` adds rank-local DCP staging. Every rank
  processes each global position; only the owner appends the indexer key and
  K/V row. `stage` returns local indexer candidates and the attention query;
  the caller merges candidates, then `finalize` filters the global top-k to
  local rows and returns partial attention/LSE. A four-rank, four-token test
  with top-k 2 reconstructs the full-sequence sparse-MQA output after LSE
  combination and local output projection. Forty-four Mistral tests passed on
  node1 at commit `71f7cb37`.
- 2026-12-18: `Mistral5NanoBlockLoader` maps the catalog names into typed
  attention/FFN/wide-residual weight structs for one decoder block, including
  GDP attention, sparse MQA + indexer, dense FFN, shared + routed MoE, and the
  shortcut readout. It accepts either a package reader or a tensor-name
  provider. The test checks both GDP+dense and sparse+MoE name mappings with
  distinct tensor markers. Forty-five Mistral tests passed on node1 at commit
  `3974728d`.
- 2026-12-18: added an environment-gated real-package loader test. The built
  test bundle was copied to node4 (which now has the complete package) and ran
  with `MISTRAL5NANO_PACKAGE_ROOT=/Users/node4/Downloads/TTDD/models/mistral5nano-fast`,
  rank 3, and all 40 blocks enabled. It loaded every block from the real
  3.5 GB trunk in 8.6 seconds and verified the GDP/dense and sparse/MoE tensor
  lengths. Node1's normal suite reports 45 passed and one environment-gated
  skip.
- 2026-12-18: `Mistral5NanoTokenizer` implements the Tekken byte-level BPE
  tokenizer: merge-rank loading from `tekken.json`, the source regex
  pre-tokenizer, special tokens at IDs 0..<1000, vocabulary IDs offset by 1000,
  BOS/EOS, and decode. Seven reference samples were tokenized against the
  installed `mistral_common` reference implementation and matched bit-for-bit,
  including multilingual, numeric, whitespace, newline, and code text.
  Round-trip decoding also passes. This is raw tokenization; the Mistral chat
  template wrapper remains.
- 2026-12-18: added the V15 Mistral chat wrapper: BOS, optional
  `[SYSTEM_PROMPT]` blocks, first-user `[MODEL_SETTINGS]{"reasoning_effort":
  "..."}[/MODEL_SETTINGS]`, `[INST]`/`[/INST]` user blocks, and assistant EOS.
  The reference `mistral_common` V15 tokenizer produced identical IDs for a
  system+history conversation and for a single-user prompt. Tools, think
  blocks, and non-default JSON-schema settings are not yet exposed.
- 2026-12-18: corrected a DCP sparse-attention correctness issue. Query heads
  are rank-sharded (four per rank), so combining each rank's own four-head
  partials across KV shards was invalid. The sparse attention now supports
  arbitrary head counts; DCP gathers all 16 query heads, each rank computes
  partial attention for all 16 heads against its local KV shard, LSE combines
  the full head set, and each rank projects only its four-head output slice
  through its local `o_proj`. The DCP integration test now uses distinct
  per-rank query/output weights and matches a full 16-head reference.
- 2026-12-18: added `Mistral5NanoCollectives` and `Mistral5NanoRingCollectives`.
  The contribution contract covers hidden/latent all-reduce, query-head gather,
  fixed-width indexer candidate gather + global top-k, sparse partial gather,
  and vocabulary-logit gather. The ring adapter uses the existing
  `BidirectionalRingTransport` all-reduce/all-gather primitives. Wire codecs for
  candidates and sparse partials are unit-tested; the live ring path has not
  been exercised because TTDD currently owns it. The Mistral target now
  depends on `Core` and `Transport`.
- 2026-12-18: added `Mistral5NanoBlockExecutor`, which owns one block's
  persistent per-rank state (GDP conv/recurrent buffers or sparse KV/indexer
  caches) plus dense/MoE FFN and wide-residual execution. It routes GDP and
  dense updates through hidden all-reduce, sparse DCP through query/candidate/
  partial collectives and LSE combine, and MoE through latent + shared-hidden
  all-reduce. Integration tests execute a GDP+dense block and a sparse+MoE
  block on node1 using an in-process identity collective. These are execution
  wiring tests, not full-model quality evidence.
- 2026-12-18: added `Mistral5NanoModelLoader` top-level loading (embedding,
  LM head, final norm, final read logit) and `Mistral5NanoModel` token forward:
  local embedding + all-reduce, block loop, final wide readout, local LM-head
  logits + gather. A reduced two-block GDP/dense + sparse/MoE test validates
  forward, prefill, position advance, and reset determinism. On node4, the
  real top-level tensors loaded with the expected 65,536-row embedding/output
  slices, and all 40 real blocks plus top-level tensors loaded in 10.8 seconds.
- 2026-12-18: added sparse KV cache storage abstraction with in-memory and
  file-backed implementations. File rows are 1,024 bytes (256 BF16 keys +
  256 BF16 values); attention reads only selected local rows for each step.
  Block executors and the model runner accept a per-node cache directory, and
  the file store enforces the 1M-context per-rank row limit (262,144 rows).
  Indexer key caches remain in RAM per the design. File-backed and memory
  attention outputs match in tests, and the sparse+MoE block executor runs
  against a file-backed cache.
- 2026-12-18: added `Mistral5NanoExpertRecordCache`, a per-block LRU cache for
  routed-expert records, plus a `Mistral5NanoModelLoader.makeExpertCache`
  convenience wired to `readExpertRecord`. This avoids re-reading the same
  ~835 KB MXFP4 record on every token while keeping cache memory bounded per
  block. Eviction, hit/miss, per-block isolation, and clear behavior are tested.
- 2026-12-18: added deterministic greedy sampling (`NaN` treated as negative
  infinity, lower token id wins ties) and `Mistral5NanoModel.generate`, which
  prefills the prompt, samples greedily, forwards newly generated tokens, and
  stops on an optional EOS id or token budget. Temperature/top-k sampling is
  not implemented.
- 2026-12-18: added `ttdd run-mistral`. It loads the node package, Tekken
  tokenizer, all 40 real blocks and top-level weights, connects
  `BidirectionalRingTransport` with a dedicated Mistral digest, uses the ring
  collectives, file-backed KV directory, and expert LRU cache, prefills the
  V15 user chat prompt, greedily decodes, and reports prefill/decode timings
  plus generated text as JSON. The command builds but has not been run because
  TTDD currently owns the ring. A missing-argument smoke check verifies command
  registration.
- 2026-12-18: added a real-weight block probe that loads actual rank packages
  and executes block 0 (GDP + dense) and block 3 (sparse MQA + MoE) with the
  in-process collective stub. It passes on node1 rank 0, node2 rank 1, and
  node4 rank 3 (including real top-10 expert records). Node3 rank 2 is pending
  its package upload. This is real block execution, not a full-model or
  quality result.
- 2026-12-18: the file-backed sparse KV reader now batches consecutive selected
  rows into one seek/read range. DCP top-k localization returns sorted local
  indices, so this removes per-row seeks on the normal path while preserving
  arbitrary-order reads and exact row ordering.
- 2026-12-18: removed a duplicate indexer score pass. `localCandidates` now
  computes the full local score vector once and selects top-k from that vector,
  instead of `selectTopK` recomputing scores and re-copying the full indexer key
  cache. This halves the indexer score pass per sparse layer per token.
- 2026-12-18: indexer keys now live in a persistent growable MTLBuffer
  (`Mistral5NanoIndexerKeyStorage`) instead of a Data cache copied into a new
  Metal buffer on every score pass. Appends copy only the new 256-byte row;
  capacity doubles up to the 1M-context per-rank row limit. The score/sample
  path is validated against the Data path, and local top-k candidates match.
- 2026-12-18: an environment-gated test now executes all 40 real decoder blocks
  in sequence on node1 rank 0, loading each block's actual weights and real
  routed-expert records. All 40 blocks completed with finite wide-residual
  streams in 6.3 seconds. This is one-token block-depth execution with the
  collective stub, not a full distributed forward or quality result.
- 2026-12-18: extended the real-weight depth probe through the actual
  embedding, all 40 blocks, final wide readout, and LM head. Node1 rank 0
  produced 65,536 finite local logits in 11.9 seconds. The collective stub
  means this is still not a distributed or quality result.
- 2026-12-18: added an in-process four-rank frame-channel ring test for
  `Mistral5NanoRingCollectives`. It exercises real
  `BidirectionalRingTransport` handshake/all-reduce/all-gather paths for
  hidden sums, query gather, indexer top-k merge, sparse partial gather, and
  logit gather. This validates the ring adapter without touching the physical
  TTDD ring.
- 2026-12-18: the real 40-block + readout + LM-head probe also passes on
  node2 rank 1 (11.7 s) and node4 rank 3 (11.6 s), in addition to node1 rank 0
  (11.9 s). Node3 rank 2 remains pending. Each produces 65,536 finite local
  logits.
- 2026-12-18: fused the final wide-residual readout, BF16 widening, and local
  LM-head projection into one command buffer, removing one wait per generated
  token. Model, top-level, and wide-residual parity tests pass; the node1 real
  depth probe runs in 3.99 s.
- 2026-12-18: extended the four-rank in-process ring model test to compare
  distributed `prefillGreedy` against the greedy token from the gathered
  full-logit path; both agree.
- 2026-12-18: made the prefill embedding batch configurable and set the CLI to
  256 tokens (3 MiB local payload, within the 4 MiB ring capacity). Model
  default remains 64 for tests. The four-rank ring test validates a 256-token
  batched reduction.
- 2026-12-18: fused final sparse-stage work: the owner indexer key is packed
  on GPU into the persistent BF16 cache, and indexer score/top-k selection
  runs in the same command behind it. Empty local key caches skip selection.
  Query/key/weight preparation now stays on device with GPU weight scaling.
  This removes one wait per sparse layer and the CPU key/weight round trips;
  memory/file-backed DCP, indexer, model, and node1 real-depth probes pass.
- 2026-12-18: re-ran the real 40-block + readout + LM-head probe on all four
  ranks after the final sparse-stage fusion: node1 4.26 s, node2 5.03 s,
  node3 4.66 s, node4 6.21 s; all pass.
- 2026-12-18: batched the mixer and shortcut wide-residual reads of MoE blocks
  into one command buffer, removing one wait per MoE block. Wide-residual and
  model parity tests pass.
- 2026-12-18: re-ran the real full-depth probe on all four ranks after
  wide-read batching: node1 5.22 s, node2 5.03 s, node3 4.50 s, node4
  4.20 s; all pass.
- 2026-12-18: added context-length guards for prefill and token advance, plus
  tests for the 1,048,576-position DCP mapping, indexer-key slot growth, and
  GPU BF16 key packing. Test count is now 61 run / 6 skips / 0 failures.
- 2026-12-18: `ttdd run-mistral` now reports current resident bytes and
  maximum resident bytes in its JSON report for later 1M-context memory
  measurements.
- 2026-12-18: made the model context limit configurable for tests and added a
  test proving both prefill and incremental advance reject overflow.
  Test count is now 62 run / 6 skips / 0 failures.
- 2026-12-18: added generated token IDs to the run report and documented the
  physical four-rank run command and cross-rank token-ID check.
- 2026-12-18: verified SHA-256 hashes of trunk, experts, MTP, and manifest
  files for all four installed node packages against the source split; all
  match.
- 2026-12-18: staged the latest `run-mistral` CLI separately at
  `~/Downloads/TTDD/mistral-run/ttdd` on all four nodes, verified the same
  SHA-256 on every node, and confirmed the subcommand is present without
  touching the production serving binary.
- 2026-12-18: extended the real-weight probe to compare the fused final
  readout/LM-head path with the separate readout path; all four ranks match
  bit-for-bit, with probe times 4.31/4.33/4.20/4.05 s.
- 2026-12-18: indexer scores now stay in a Metal buffer through top-k
  selection. Only the selected candidate scores are copied back to CPU instead
  of transferring the full per-rank score vector twice per sparse layer.
- 2026-12-18: added a four-rank, two-block end-to-end model test over the
  in-process frame-channel ring. Four `Mistral5NanoModel` instances run
  concurrently through real ring all-reduce/all-gather calls for embedding,
  GDP attention/FFN, sparse DCP attention + MoE, final readout, and LM-head
  logits. The test passes in 0.6 seconds and returns 16 finite gathered logits
  per rank. Weights are synthetic zeros; this validates orchestration, not
  model quality.
- 2026-12-18: added deterministic temperature and top-k sampling with a seeded
  SplitMix64 generator, plus `--temperature`, `--top-k`, and `--seed` options
  on `ttdd run-mistral`. Greedy remains the default. Sampling determinism,
  top-k filtering, temperature-zero fallback, and invalid-budget errors are
  tested.
- 2026-12-18: package tensor/expert reads now use page-aligned allocations,
  and `Mistral5NanoBF16LinearKernel` caches no-copy MTLBuffers for page-aligned
  page-multiple weights instead of copying weights into a fresh Metal buffer on
  every GEMV. Small or non-page-multiple tensors keep the copy fallback.
  Node1 rank-0 real-weight probes dropped from 11.9 s to 4.5 s for the full
  40-block + readout + logits path, and from 6.3 s to 2.8 s for the 40-block
  depth probe. PackageTests (36) and the real block probes pass.
- 2026-12-18: MoE top-10 record tables are now built page-aligned and wrapped
  with no-copy MTLBuffers by the expert kernel, removing the per-token 8 MB
  GPU copy per MoE layer. The node1 real 40-block + readout + logits probe is
  now 4.25 s (from 4.5 s); the 40-block depth probe is 2.80 s.
- 2026-12-18: added a real-weight multi-token block-state probe. GDP+dense and
  sparse+MoE blocks execute four sequential positions each with persistent
  conv/recurrent and KV/indexer state; outputs remain finite. It passes on
  node1 rank 0 in 0.31 s.
- 2026-12-18: extended the GDP attention test to a stateful three-token CPU
  reference, including the 3-tap causal conv state and the per-head recurrent
  delta state. GPU outputs match within the established tolerance for every
  token. This adds multi-token quality evidence for GDP, not just finiteness.
- 2026-12-18: extended the four-rank DCP integration test to create file-backed
  sparse KV caches for every rank. Four interleaved tokens with top-k 2 still
  match the full-sequence 16-head reference attention and per-rank output
  projection. This validates the SSD-backed selected-row path inside the
  distributed attention math.
- 2026-12-18: prompt prefill now advances all prompt tokens through the blocks
  but performs final readout, LM-head projection, and vocabulary-logit gather
  only for the last prompt token. `ttdd run-mistral` uses this path. A test
  verifies prefill logits equal the last token from sequential forwards.
- 2026-12-18: added an exact short-context shortcut. While `position + 1 <= topK`,
  every visible key must be selected, so the indexer score/top-k pass and ring
  candidate merge are skipped; the owner still computes and caches the key for
  later tokens. DCP integration now exercises the short path for the first two
  tokens and the full indexer path afterward, for both memory and file-backed
  KV.
- 2026-12-18: added `Mistral5NanoBF16LinearKernel.gemvBatch` and used it to
  combine related projections into one command buffer: six GDP projections,
  three sparse-attention projections, and the indexer key + weight projections.
  Batched results match individual GEMVs; existing GDP and sparse CPU parity
  tests pass.
- 2026-12-18: fused indexer preparation. The hidden LayerNorm, query
  projection, key projection, and weight projection now share one command
  buffer; the existing BF16 rounding before key normalization is preserved.
  Indexer CPU parity, LayerNorm, and memory/file-backed DCP integration tests
  pass.
- 2026-12-18: all four node packages are now complete. The real 40-block +
  readout + LM-head probe passes on node3 rank 2 as well (6.3 s), completing
  four-rank coverage; all four ranks have produced 65,536 finite local logits.
- 2026-12-18: added a GPU BF16 rounding kernel so indexer query/key/weight
  rounding can stay on device. Full indexer preparation, including key
  normalization, now runs in one command buffer; the short-context key path
  also runs key projection, BF16 rounding, and key normalization in one
  command. GPU rounding matches `BF16.fromFloat`; indexer and DCP tests pass.
- 2026-12-18: re-ran the real 40-block + final readout + LM-head probe on all
  four ranks with the fully fused runtime and complete packages: node1 rank 0
  5.11 s, node2 rank 1 7.82 s, node3 rank 2 8.63 s, node4 rank 3 6.27 s; all
  pass with 65,536 finite local logits.
- 2026-12-18: greedy decode no longer all-gathers the 262,144-logit vector.
  Each rank computes its local argmax and exchanges an 8-byte record; the ring
  combines values with lower-token-id tie-breaking. Added `globalArgmax`,
  `prefillGreedy`, and `forwardGreedy`; the CLI defaults to this path when
  temperature is zero, and `generate` uses it. Greedy output still matches the
  full-logit path; payload per rank drops from 1 MiB to 8 bytes.
- 2026-12-18: routed experts no longer concatenate ten 835,584-byte records
  into an 8 MB CPU table per MoE layer. The top-k Metal kernels now take ten
  directly bound page-aligned record buffers; split and table kernels match,
  and routed-MoE/FFN tests pass.
- 2026-12-18: fused GDP preparation and all three recurrent delta updates into
  one command buffer. Prepared queries, keys, values, decay, and beta stay on
  device; this removes one wait and the prepared-output CPU round trip per GDP
  layer. Single-token and stateful three-token CPU parity tests pass.
- 2026-12-18: prompt prefill now batches up to 32 token embeddings into one
  all-reduce instead of one 3,072-float all-reduce per token, then processes
  the tokens sequentially through the blocks. A 33-token prefill matches
  sequential forwards, and the four-rank ring test validates the batched
  payload. The CLI ring capacity was raised from 512 KiB to 4 MiB so full
  logits (1 MiB/rank) remain available for non-greedy sampling.
- 2026-12-18: increased the embedding prefill batch to 64 tokens (786 KiB
  local payload). A 65-token prefill matches sequential forwards and the
  four-rank ring test validates a 64-token batched reduction.
- 2026-12-18: re-ran the latest real 40-block + readout + LM-head probe on all
  four ranks after the GDP fusion, split expert records, and batched embedding
  changes: node1 5.26 s, node2 7.97 s, node3 5.49 s, node4 4.84 s; all pass.
- 2026-12-18: fused sparse attention Q/K/V projection with indexer
  preparation into one command buffer. The DCP stage now waits once for
  projection, indexer query/key/weight preparation, and owner key
  normalization instead of separate projection and indexer waits. Memory and
  file-backed DCP integration, model, and node1 real-depth probes pass.
- 2026-12-18: validated the non-greedy sampling path over the in-process ring
  with the new 4 MiB transport capacity: all-gathering 65,536 logits per rank
  (1 MiB local payload) returns the correct four-rank order and values.
- 2026-12-18: collapsed the full GDP attention decode into one command buffer:
  six projections, three causal convolutions, preparation, three delta
  updates, gated norm, and `o_proj`. This removes three waits and all
  intermediate CPU round trips per GDP layer. GDP CPU parity tests and the
  node1 real-depth probe pass (4.27 s).
- 2026-12-18: the Mistral CLI now forces the ring's FP32 reduction path.
  Mistral hidden (3,072), combined MoE (3,840), and 64-token embedding
  (196,608) payloads already avoid the transport's 2,560-multiple FP16 wire
  path; forcing FP32 makes that quality guarantee independent of future
  payload-size changes.
- 2026-12-18: fused MoE gate/down projection with the shared clamped FFN into
  one command buffer because both stages are independent of routing. This
  removes one wait per MoE layer; gate, routed-MoE, shared FFN, and MoE FFN
  parity tests pass, and the node1 real-depth probe runs in 4.02 s.
- 2026-12-18: re-ran the real 40-block + readout + LM-head probe on all four
  ranks with the fully fused GDP, sparse, and MoE runtime: node1 5.01 s,
  node2 4.45 s, node3 4.02 s, node4 4.04 s; all pass with 65,536 finite local
  logits.
- 2026-12-18: fused dense and shared clamped-FFN execution: W1 GEMV, clamped
  activation, and W2 GEMV now share one command buffer and one wait. This
  removes two waits per dense/shared FFN layer. Activation and CPU parity tests
  pass.
- 2026-12-18: fused GDP gated norm and `o_proj` GEMV into one command buffer,
  removing one more wait per GDP layer. Single-token and stateful three-token
  CPU parity tests still pass.
- 2026-12-18: fused MoE latent RMSNorm and up projection into one command
  buffer, removing another wait per MoE layer. Routed-MoE assembly and MoE FFN
  tests pass.
- 2026-12-18: MoE packed its 768-float routed latent and 3,072-float shared
  hidden partials into one all-reduce per layer (`forwardCombined`), halving
  MoE reduction collectives from two to one. The combined result matches the
  separate reduction/scaling test, and the four-rank in-process ring model
  test passes.
- 2026-12-18: sparse-attention indexer candidates and all-rank queries now
  travel in one combined all-gather per sparse layer (`gatherSparseStage`).
  The ring adapter packs fixed-width candidates plus BF16/FP32 query bytes,
  unpacks rank records, merges global top-k, and returns all queries. The
  in-process four-rank ring test validates the combined gather; fakes retain a
  default implementation through the protocol extension.
- 2026-12-18: fused GDP's three causal-conv decodes into one command buffer and
  its three recurrent delta updates into one command buffer. This removes four
  Metal waits per GDP layer. Single-token and stateful three-token CPU parity
  tests still pass.
- 2026-12-18: fused indexer scoring and QSA top-k selection into one command
  buffer for the DCP local-candidate path, removing one Metal wait per sparse
  layer. Memory/file-backed DCP integration and growable key-buffer parity
  tests pass.
- 2026-12-18: fused expert execution phases into one command buffer: W1/W2
  for single experts and top-k W1/W2/reduce for routed experts. This removes
  two Metal waits per MoE layer. Expert CPU parity tests pass; the 40-block
  real depth probe improved from 2.80 s to 2.50 s.
- 2026-12-18: MoE gate and down projections now share one batched GEMV command
  buffer because both consume the shortcut input. Routing and latent outputs
  match the separate projection paths; gate, router, routed-MoE, and MoE FFN
  tests pass.
- 2026-12-18: replaced the per-block/per-kernel Metal queues with one shared
  model `MetalContext` and command queue. The all-resident 40-block local token
  time fell from ~1.94 s to ~0.40 s and wired-memory pressure dropped.
- 2026-12-18: ported Qwen 3.8's parallel expert I/O pattern. MoE routing now
  starts before attention, prefetched top-10 records are read with four-worker
  concurrency, persistent file descriptors and reusable page-aligned buffers
  replace per-record open/alloc/memset, and the FFN consumes the prefetched
  records directly. The canonical 64-token physical run reached 3.98 tok/s
  decode and 6.85 s prefill on all four ranks.
- 2026-12-18: added the Qwen-derived fused MXFP4 top-k W2/weighted-reduce path,
  warp-per-row expert loads, persistent expert scratch buffers, and a fused
  wide-residual write/read command. All Mistral and package parity tests pass.
- 2026-12-18: measured and rejected larger expert caches, Qwen's predictive
  lookahead predictor, BF16 GEMV dispatch variants, the shared-event spin wait,
  and a short-context memory-KV tier for the current Mistral memory envelope.
  Details are recorded in `2026-12-18-mistral5nano-qwen-transfer.md`.
- 2026-12-18: added and ran a full-model 1M-context capacity probe: all eight
  sparse layers reserve and touch 262,144 BF16 indexer-key rows (512 MiB
  total) and expand their per-rank KV files to 2 GiB logical; system swap
  stayed unchanged (101.50 MiB). Added a full-model I/O-invariance probe; the
  cached/prefetched path and direct-read provider matched bit-for-bit across
  all 65,536 local logits.
- 2026-12-18: added and ran a synthetic live decode at model position
  1,048,575 with the real 40-block model, full 262,144-row per-layer indexer
  and KV storage, and file-backed KV. Decode completed in 0.477-0.553 s
  (token 41,313), peak RSS 2.65 GB, Metal allocation 3.50 GB, and swap
  unchanged at 96.81 MiB. This validates the boundary state path, not a
  literal 1M-token prompt prefill or quality/reference parity.
- 2026-12-18: added `--audit-seed-position` to `ttdd run-mistral` and ran the
  seeded 1,048,575-position decode across the four-node ring. All ranks
  returned token 6907 (`" change"`) in 0.558-0.568 s; peak resident memory was
  2.80-3.34 GB per rank.
- 2026-12-18: built and evaluated a layer-major batched prefill Phase A
  (batched GDP/FFN collectives and deduplicated MoE reads). Output token IDs
  matched exactly on all four ranks, but prefill regressed from 6.85 s to
  7.14 s because the record prefetch was no longer overlapped with attention
  and trunk GEMVs were still per-token. Reverted; sequential prefill remains
  the default.
- 2026-12-18: replaced the single-thread Metal top-k router with the CPU
  reference router. Gate routing fell from 2.63 ms to 0.236 ms per MoE block;
  canonical physical decode rose from 3.98 to 5.76 tok/s and prefill fell from
  6.85 to 4.79 s. A GPU-score/CPU-top-k hybrid is slightly slower (5.61 tok/s)
  and produces the same changed token at index 21, so it was reverted. Exact
  preservation of the old stream requires a parallel GPU router with GPU
  weight normalization.
- 2026-12-18: pooled persistent GPU scratch for the wide residual, BF16 linear,
  GDP prepare/delta and attention, shared/dense FFN, routed down/up, and
  RMSNorm paths. The no-FFN GDP probe fell from 1.53 ms to 1.24 ms per block;
  canonical physical decode rose from 5.76 to 6.32 tok/s and prefill fell from
  4.79 to 4.57 s. Fixed-expert local steady state is ~0.121 s/token while the
  file-backed path remains ~0.189 s/token due to exposed expert fetch.
- 2026-12-18: moved the tiny wide-residual read/write from GPU commands to a
  bit-exact CPU SIMD path (matching BF16 rounding, update rounding, and lane
  reduction), and cached expert record MTLBuffer wrappers. The no-FFN GDP probe
  fell from 1.24 to 0.84 ms per block; canonical physical decode rose from 6.32
  to 7.65 tok/s and prefill fell from 4.57 to 3.98 s. The generated token
  stream is unchanged from the CPU-router baseline. Local fixed-expert compute
  is now ~0.088 s/token (about 11.4 tok/s ceiling); file-backed steady state is
  ~0.171 s/token because expert fetch is still exposed. Larger caches and mmap
  records were re-tested and remain slower.
- 2026-12-18: generalized the transport FP16-wire fast path to Mistral's
  3,072/3,840-element reductions and enabled it by default only for the
  Mistral CLI (`TTDD_RING_FP16_ANY`; Qwen behavior is unchanged). The
  previously FP32 two-hop path becomes one inline FP16 frame. Canonical
  physical decode rose from 7.65 to 8.38 tok/s and prefill from 3.98 to 3.68 s;
  the 64-token generated-token stream is unchanged. Local 64-token cache probes
  showed 50%/78% hit rates at 16/64 slots, but paired physical runs still
  favored cache 1; F_NOCACHE was slower.
- 2026-12-18: overlapped MoE work across two Metal queues. The down projection
  starts on the second queue while attention runs; after attention, the shared
  FFN on the main queue overlaps the routed-expert kernel on the second queue.
  Arithmetic and combined all-reduce order are unchanged. Fixed-expert local
  steady state fell from ~0.088 to 0.0778 s/token; canonical physical decode
  rose from 8.38 to 8.84 tok/s and prefill from 3.68 to 3.60 s. The 64-token
  token stream is unchanged.
- 2026-12-18: adopted Qwen-style shared-event command completion on the hot
  BF16 GEMV, GDP attention, sparse stage, expert, dense-FFN, RMSNorm/up and
  LM-head waits (status checked only on fallback). Fixed-expert local steady
  state reached 0.0762 s/token; canonical physical decode reached 8.88 tok/s
  and prefill 3.43 s with an unchanged token stream. Added expert cache
  hit/miss counts to the CLI report; physical cache-16 measured 9,522 hits /
  15,398 misses but did not beat cache 1 consistently. Rejected slower options:
  8-row and 2-row expert threadgroups, CPU vDSP gate GEMV, pinned prefetch
  workers, delayed down during ring, and F_NOCACHE.
- 2026-12-18: moved routed down and the routed-expert kernel into a background
  task on the second Metal queue while attention runs; the shared FFN starts
  after attention and overlaps any remaining expert work. Fixed-expert local
  time was 0.0759 s/token; local 64-token cache-16 extra time improved to
  ~5.49 s. Physical decode rose to 9.41 tok/s with 3.46 s prefill and unchanged
  tokens. Cache-16 with this overlap was slower (8.68 tok/s); cache 1 remains.
- 2026-12-18: added a replicated KV fast path for the sparse all-visible
  (≤2048) regime. Because sparse `wk`/`wv` are replicated, every rank stores
  each KV row locally and computes only its own four query heads over all
  local keys, removing sparse query and partial all-gathers. Physical decode
  reached 9.57 tok/s, but one token at index 21 changed (`14536` → `11609`)
  due to direct softmax vs DCP LSE-combine rounding. Contexts above 2048 keep
  the DCP gather path and the local no-collective timing regressed slightly.
- 2026-12-18: fused the GDP query/key/value/gate/decay/beta projections into
  one BF16 GEMV and passed byte offsets into the downstream kernels, avoiding
  a blit split. Started the MoE down projection before routing because it
  depends only on the shortcut. Fixed compute reached 0.0703 s/token and
  paired physical decode reached 9.84–9.85 tok/s with unchanged tokens.
  Interleaved cache-16 runs were slower (9.21/8.91 tok/s); cache 1 stays.
- 2026-12-18: round-10 attempts to move the gate/routing off the main queue
  (background GPU gate, third Metal queue, CPU gate), fuse sparse q/k/v, and
  add a sequential KV-read fast path did not improve real 64-token decode;
  all were reverted. The restored 9.85 tok/s binary re-confirmed 9.90 tok/s
  in a final physical run with unchanged tokens.
- 2026-12-18: round-11 cache work (persistent Metal record buffers matching a
  large app cache, and whole-file mmap expert reads) both regressed; cache-64
  with persistent buffers fell to 7.37 tok/s. The verified 9.85 tok/s binary
  was restored.
- 2026-12-18: round-12 mmap page-touch and fixed copy-pool experiments also
  regressed (0.392 s/token local and 6.03 s local 64-token extra time);
  reverted. The 9.85 tok/s path remains.
- 2026-12-18: round-13 keyed fixed-size buffer pool regressed to 0.527 s/token
  local; reverted. The verified 9.85 tok/s source was restored.
- 2026-12-18: round-14 configurable record-buffer capacity also failed to beat
  the cache-16 baseline (5.70 s / 6.26 s local 64-token extra time); reverted.
- 2026-12-18: round-15 global preallocated Metal slot caches (512/2048/3200
  slots) and a coalesced shared-memory expert shader did not beat the 5.56 s
  cache-16 local baseline; reverted.
- 2026-12-18: scope-2 split MoE allreduce trial improved fixed compute
  (0.0672 s/token) but regressed real file-backed 64-token timing to 8.25 s;
  reverted.
- 2026-12-18: round-18 cache microbenchmark measured 280 hits at 17 us and
  280 no-copy Data objects at 0.124 ms; cache/Data overhead is negligible.
  The remaining gap is unique expert-record I/O/GPU traffic (~3,188 unique
  records, ~2.6 GB in the 64-token window).
