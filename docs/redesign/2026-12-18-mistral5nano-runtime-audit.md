# Mistral 5 Nano runtime audit

Date: 2026-12-18

Scope: the 4-rank Apple-silicon runtime for
`mistralai/NemoChonk-Nano-95B-A7B-Preview`, implemented under
`Sources/Mistral5Nano`, `Sources/Package/Mistral5Nano*.swift`, and
`ttdd run-mistral`.

This audit records the implementation evidence collected while the current
TTDD Qwen serving process continues to own the Thunderbolt ring. It does not
claim physical-ring throughput, 1M-token execution, or full-model reference
parity; those remain gated on a ring window.

## 1. Model geometry

- 95.2B total / 6.7B active parameters
- 1,048,576-token context
- hidden 3,072; 16 query heads; 1 KV head; head dim 256
- 40 decoder blocks: 32 GDP + 8 sparse MQA
- 28 MoE, 4 dense, 8 no-FFN blocks
- MoE: 512 routed experts, top-10 routed + shared, latent width 768
- Sparse MQA: 16 query heads sharded 4/rank; replicated K/V projection;
  DSA indexer with top-2048 selection
- DCP: token-interleaved `position % 4 == rank`; local row index
  `position / 4`

## 2. Quality contract

| Area | Runtime choice | Reference/source contract |
|---|---|---|
| Trunk | BF16 weights, FP32 accumulation | official BF16 trunk |
| Routed experts | native MXFP4 records, channel-sliced | official MXFP4 activation |
| KV cache | BF16 key/value, no KV quantization | source precision |
| Indexer keys | BF16, no approximate quantized index |
| Top-k | exact top-2048, no approximate sampling | source DSA top-k |
| Sparse attention | partial attention + FP32 LSE combine | exact cross-rank combine |
| Embedding/output | BF16 embedding, FP32 final logits | `unemb_logits_in_fp32` |
| Ring reductions | FP32 forced by the Mistral CLI | no FP16 ring reduction |

Quality checks implemented:

- Tekken tokenization matches `mistral_common` examples, including
  `"Hello world" -> [21424, 7451]`.
- BF16 GPU rounding matches `BF16.fromFloat`.
- GDP single-token and stateful three-token paths match CPU references.
- Sparse partial attention/LSE matches full attention.
- DCP sharded sparse attention matches the full-sequence 16-head reference
  with both memory-backed and file-backed KV caches.
- Routed MoE, shared FFN, dense FFN, gate/router, indexer, and LM-head paths
  have CPU-reference tests.
- Full-depth real-package probes pass on all four ranks and produce 65,536
  finite local logits per rank.

No reduction in layer precision or KV/indexer precision is introduced beyond
the source model's own BF16/MXFP4 representation and the explicit rounding
points matched by the tests.

## 3. Decode-path work

Current per-layer structure after optimization:

- GDP attention: projections, three causal convolutions, preparation, three
  Householder updates, gated norm, and output projection share one command
  buffer.
- Sparse attention: Q/K/V projection, indexer preparation, owner-key BF16
  packing, and indexer score/top-k share one command buffer. The partial
  attention kernel has its own command buffer because ring LSE combination
  lies between it and output projection.
- MoE: gate/down projection and shared FFN share one command buffer; routed
  experts bind ten page-aligned records directly and fuse W1/W2/reduce; the
  routed latent and shared hidden use one combined all-reduce; norm/up is
  fused.
- Dense/shared FFN: W1, activation, and W2 share one command buffer.
- Final readout: wide read, BF16 widening, and LM-head projection share one
  command buffer.
- Greedy decoding computes local argmax and exchanges 8 bytes/rank instead of
  all-gathering 262,144 logits.

Non-greedy sampling retains the full-logit path. The ring transport capacity
is set to 4 MiB in the CLI, and an in-process ring test validates a 1 MiB
local logit gather.

## 4. Prefill-path work

- prompt embeddings are reduced in batches: CLI default 256 tokens, model
  test default 64 tokens
- the final readout/LM-head/argmax runs only for the final prompt token
- while fewer than top-k keys are visible, every visible key is selected and
  the indexer score/top-k pass is skipped
- token blocks still execute sequentially to preserve causal GDP/sparse state

The 65-token model test and the 256-token in-process ring payload test validate
the batched embedding path.

## 5. 1M-context RAM budget

Per rank at maximum 1,048,576 context:

| Item | Budget |
|---|---:|
| Per-rank trunk package (upper bound for loaded trunk/top-level weights) | 3,785,097,222 bytes (~3.53 GiB) |
| Indexer keys (262,144 rows x 256 bytes) | 67,108,864 bytes (64 MiB) |
| Expert records (28 MoE blocks x 16 slots x 835,584 bytes) | 374,341,632 bytes (~357 MiB) |
| Per-rank KV rows | 262,144 rows on disk, file-backed |
| Per-rank KV file | 268,435,456 bytes (256 MiB) |
| Prompt embedding batch (256 tokens) | 3,145,728 bytes (3 MiB) |

The KV cache is file-backed, so the 256 MiB per-rank KV rows are not required
to remain resident. The current model resident estimate is approximately
3.9 GiB plus runtime/command/activation overhead, before the TTDD process.
This estimate has not been validated with a 1,048,576-token execution.

`Mistral5NanoFileKVCacheStorage` and `Mistral5NanoIndexerKeyStorage` enforce
their per-rank maximum row counts.

`ttdd run-mistral` now includes `residentBytes` and `maxResidentBytes` in its
JSON report so the physical 1M-context run can supply measured RAM evidence.
It also reports `generatedTokenIDs` for exact cross-rank comparison.

## 6. Verification evidence

Current automated checks:

- `Mistral5NanoTests`: 75 run, 18 environment-gated skips, 0 failures
- `PackageTests`: 36 run, 0 failures (including the 12 Mistral package tests)
- combined Mistral/package coverage: all non-gated tests pass

Latest real 40-block + readout + LM-head probes:

- node1 rank 0: 4.31 s
- node2 rank 1: 4.33 s
- node3 rank 2: 4.20 s
- node4 rank 3: 4.05 s

These are one-token probe timings including package weight loading, not
decode/prefill throughput measurements. These probes were run after the final
sparse-stage fusion and wide-read batching. They load block weights one block
at a time, so they validate execution of all 40 blocks but not fully
resident all-block model memory.

Latest CPU-router physical run (commit `7d1ad41f`, `--expert-cache-slots 1`):

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **4.79 s**, decode **5.76 tok/s** on every rank
- all four ranks returned identical generated token IDs; peak resident
  memory 2.13–3.33 GiB per rank
- local full model: **0.192 s/token** file-backed and **0.127 s/token** with
  fixed in-memory experts
- the CPU top-k router replaced the single-thread Metal top-k: gate routing
  fell from 2.63 ms to 0.236 ms per MoE block
- one token at index 21 differs from the GPU-router baseline
  (`11609` -> `14536`); the other 63 tokens and all cross-rank parity match.
  A GPU-score/CPU-top-k hybrid also produced `14536` and was slower
  (5.61 tok/s), so it was reverted. Exact preservation of the old stream
  while keeping the speedup requires a parallel GPU router with GPU weight
  normalization.

Latest scratch-pooling physical run (commit `6e0e21c0`, `--expert-cache-slots 1`):

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **4.57 s**, decode **6.32 tok/s** on every rank
- all four ranks returned identical generated token IDs; peak resident
  memory 2.48–2.92 GiB per rank
- local full model: **0.189 s/token** file-backed and **0.121 s/token** with
  fixed in-memory experts
- persistent wide-residual, BF16 linear, GDP prepare/delta, GDP attention,
  shared/dense FFN, routed down/up, and RMSNorm scratch buffers removed
  per-layer buffer allocation; the no-FFN GDP probe improved from 1.53 ms to
  1.24 ms per block
- expert prefetch worker sweep at the faster compute point still favored four
  workers; expert caches of 2–64 slots remained slower than one slot, so the
  cache policy is unchanged

Latest CPU-wide-residual physical run (`MISTRAL5NANO_WIDE_CPU` default,
`--expert-cache-slots 1`):

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **3.98 s**, decode **7.65 tok/s** on every rank
- all four ranks returned identical generated token IDs; the token stream is
  unchanged from the CPU-router baseline (index 21 remains `14536`); peak
  resident memory 2.15–2.53 GiB per rank
- local full model: **0.171 s/token** file-backed and **0.088 s/token** with
  fixed in-memory experts
- the tiny wide-residual read/write moved from GPU commands to a CPU SIMD
  implementation with matching BF16 rounding and lane-sum order: read
  0.281 -> 0.027 ms, write 0.165 -> 0.018 ms, and the no-FFN GDP probe
  1.24 -> 0.84 ms per block
- read and write are bit-exact against the GPU reference on the diagnostic
  probe; CPU writes apply the same BF16 rounding to the update as the GPU path
- a per-layer MTLBuffer wrapper cache for record page-pool pointers reduced
  the expert kernel from ~0.87 to ~0.66 ms per block locally, but the physical
  run remained I/O-bound; mmap expert records were retested and regressed to
  0.307–0.326 s/token locally, so they stay reverted

Latest generalized-FP16-wire physical run (`TTDD_RING_FP16_ANY` default for
the Mistral CLI, opt-out with `TTDD_RING_FP16_ANY=0`):

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **3.68 s**, decode **8.38 tok/s** on every rank
- all four ranks returned identical generated token IDs; the 64-token stream
  matches the FP32-wire run; peak resident 2.23–2.70 GiB per rank
- the transport FP16 fast path now accepts Mistral's 3,072/3,840-element
  reductions (in addition to Qwen's 2,560-element vectors); they fit one
  inline frame, while the previous FP32 path missed the inline limit
- Qwen TTDD behavior is unchanged unless the new environment switch is set
- 64-token local cache probe: cache 1 = 83 hits, cache 16 = 9,062 hits,
  cache 64 = 13,900 hits; cache 16 was 0.1024 s/token and cache 64 page-cache
  0.1208 s/token over the probe. `F_NOCACHE` cache-64 was 0.1103 s/token.
  Paired physical A/B still favored cache 1, so the default remains one slot.
- FP16 wire is a precision change to the reduction path (FP16 transport
  operands, FP32 local accumulation); the canonical 64-token stream is
  unchanged, but this has not been validated on longer generations or an
  official reference.

Latest MoE-overlap physical run (asynchronous down + shared/expert overlap):

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **3.60 s**, decode **8.84 tok/s** on every rank
- all four ranks returned identical generated token IDs; the 64-token stream
  matches the prior runs; peak resident 2.49–3.03 GiB per rank
- local fixed-expert steady state fell from ~0.088 to **0.0778 s/token**;
  file-backed second-token local timing was ~0.176 s/token (cache 1) and
  0.172 s/token (cache 16)
- the routed down projection runs on the second Metal queue concurrently with
  attention; after attention, the shared FFN (main queue) and routed experts
  (second queue) overlap; all arithmetic and all-reduce order are unchanged

Latest shared-event-wait physical run (cache fields added to the report):

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **3.43 s**, decode **8.88 tok/s** on every rank
- all four ranks returned identical generated token IDs; peak resident
  2.31–2.65 GiB per rank
- local fixed-expert steady state reached **0.0762 s/token**
- hot BF16 GEMV, GDP attention, sparse stage, expert, dense-FFN, RMSNorm/up
  and LM-head commands now use shared-event completion; status is checked
  only on fallback
- physical cache report (64-token run): cache 1 = 114 hits / 24,806 misses;
  cache 16 = 9,522 hits / 15,398 misses. Cache 16 helps local 64-token
  sequences strongly but physical gain was within run-to-run noise; cache 1
  remains the default.
- additional rejected experiments: 8-row and 2-row expert threadgroups, CPU
  vDSP gate GEMV, pinned prefetch workers, delayed down during ring, and
  `F_NOCACHE`. Each was slower or inconclusive on paired physical runs.

Latest background-expert physical run:

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **3.46 s**, decode **9.41 tok/s** on every rank
- all four ranks returned identical generated token IDs; peak resident
  2.28–2.90 GiB per rank
- the routed down projection and routed-expert kernel run in a background task
  on the second Metal queue while attention runs on the main queue; the
  shared FFN starts after attention and overlaps any remaining expert work
- local fixed-expert steady state was **0.0759 s/token**; local 64-token
  cache-16 extra time improved to ~5.49 s from ~5.9–6.0 s
- physical cache-16 with background experts was slower (8.68 tok/s), so cache
  1 remains the default

Latest replicated short-context sparse-KV run:

- canonical 26-token prompt, 64 generated tokens, file KV:
  prefill **3.53 s**, decode **9.57 tok/s** on every rank
- all four ranks returned identical generated token IDs; peak resident
  2.28–2.80 GiB per rank
- for the ≤2048 all-visible regime, every rank appends the replicated
  `wk`/`wv` row locally and computes only its own four query heads over all
  local keys, removing both sparse query and partial all-gathers (16 fewer
  collectives per token). Contexts above 2048 still use the DCP path.
- replicated KV costs 16 MiB for eight sparse layers and 2048 rows; local
  no-collective timing regressed slightly (fixed 0.0768 vs 0.0759 s/token),
  but fewer ring collectives raised physical decode by ~1.7%
- one generated token at index 21 changed back (`14536` → `11609`) because
  direct full-key softmax and DCP LSE-combine round slightly differently;
  external quality/reference parity is still unmeasured

Latest fused-GDP and down-before-gate run:

- canonical 26-token prompt, 64 generated tokens, file KV, cache 1:
  prefill **3.44–3.48 s**, decode **9.84–9.85 tok/s** on paired runs
- all four ranks returned identical generated token IDs; peak resident
  2.24–2.43 GiB/rank; the 64-token stream is unchanged from the replicated
  sparse-KV run (index 21 remains `11609`)
- GDP query/key/value/gate/decay/beta weights are concatenated once and the
  six projections run as one fused BF16 GEMV. Subsequent GDP kernels read the
  fused output with byte offsets, avoiding a blit split. The isolated six-way
  GEMV was 0.479 ms fused vs 0.655 ms batched; fixed compute fell to
  **0.0703 s/token**
- the MoE down projection now starts before the routing gate because it only
  needs the shortcut; this reduced fixed compute and raised physical decode
- interleaved cache-1/cache-16 pairs measured cache-1 9.84/9.85 tok/s and
  cache-16 9.21/8.91 tok/s; cache-16 remains slower and cache-1 stays default
- `Mistral5NanoTests`: 76 run, 19 environment-gated skips, 0 failures;
  `PackageTests`: 36 run, 0 failures

Round-10 rejected experiments (the verified 9.85 tok/s binary was restored):

- background GPU gate routing with down on the same queue: fixed compute
  improved to 0.0636 s/token, but the 64-token local cache-1 run slowed to
  ~6.06 s and cache-16 to ~7.13 s because prefetch/expert scheduling shifted;
  rejected
- third Metal queue for background gate/down: fixed compute improved
  (~0.0636 s/token), but local 64-token runs remained slower (~6.06 s cache-1);
  rejected
- CPU routing gate with preconverted FP32 weights in background: local
  two-token steady state regressed to 0.216 s/token; rejected
- fused sparse q/k/v projection: no fixed or 64-token improvement; reverted
- sequential all-rows fast path in the replicated memory KV store: fixed
  ~0.0693 s/token, but physical runs were 9.79/9.69 tok/s versus the 9.84/9.85
  baseline; reverted
- the restored bc0ccfa binary confirmed 9.90 tok/s, 3.43 s prefill and the
  unchanged token stream in a final physical run

Round-11 rejected experiments (the 9.85 tok/s binary was again restored):

- large app caches paired with persistent Metal record-buffer caches: cache-16
  with a 16-entry buffer cache reached 7.24 s local 64-token extra time, and
  physical cache-64 fell to **7.37 tok/s** (peak 2.71–3.88 GiB/rank) despite
  16.3k hits/8.6k misses; reverted
- whole-file mmap expert reads to avoid the pread copy: local two-token
  steady state regressed to 0.200 s/token; reverted
- the expert-file page pool remains pread-based; direct mmap does not help
  because Metal reads file-backed mapped pages more slowly than resident
  anonymous buffers

Round-12 rejected experiments (the 9.85 tok/s binary remains in place):

- whole-file mmap with a CPU page-touch during prefetch: local two-token
  steady state regressed to 0.392 s/token (file-backed Metal reads are slower
  even after touching); reverted
- persistent Metal record-buffer caches with the buffer limit correctly read
  dynamically: cache-64 with 64 buffers reached 6.55 s local 64-token extra
  time, versus ~5.6 s baseline; reverted
- fixed 10-buffer copy pool per expert kernel: local 64-token extra time
  6.03 s versus ~5.68 s baseline; reverted
- conclusion: the remaining decode cost is dominated by the expert-record
  page-cache copy and the ring collective chain; incremental cache/mmap
  changes have not improved it. A larger global preallocated-slot cache or a
  ring redesign would be needed for another step change.

Round-13 rejected experiment:

- keyed fixed-size expert record buffer pool (cache-64 with 64 preallocated
  buffers, copy on miss): local two-token steady state 0.527 s/token and 8.63 s
  for the 64-token extra time; much slower than the ~0.17 s/~5.6 s baseline;
  reverted. The verified 9.85 tok/s source was restored unchanged.

Round-14 rejected experiment:

- configurable no-copy record-buffer capacity matched to the app cache:
  cache-16 + 16 buffers gave 5.70 s local 64-token extra time; cache-64 + 64
  buffers gave 6.26 s, still slower than the ~5.56 s cache-16 baseline. The
  buffer-cache capacity is not the limiting factor; reverted.

Round-15 rejected experiments:

- global LRU cache of preallocated Metal record buffers with O(1) LRU:
  capacity 512 -> 5.60 s local 64-token extra time (8949 hits/8971 misses);
  capacity 2048 -> 6.13 s (14357/3563); capacity 3200 -> 5.68 s
  (14732/3188). None beat the ~5.56 s cache-16 baseline, despite much higher
  hit rates; reverted
- coalesced W1/W2 expert shader loads through shared memory: fixed compute
  stayed 0.0703 s/token and cache-16 64-token extra time stayed 5.56 s;
  reverted
- the data points to fetch/scheduling overhead per distinct record, not the
  GPU load pattern alone; the verified 9.85 tok/s path remains

Scope-1 private-GPU expert-hierarchy experiments (authorized 2026-12-18):

- staging shared records and blitting every call into private MTLBuffers:
  local two-token steady state 0.295 s/token (from ~0.17 s); rejected
- caching private record tiles keyed by record so only misses copy/blit:
  local two-token steady state 0.198 s/token and 8.52 s for the 64-token
  extra time, versus ~5.56 s cache-16 baseline; rejected
- direct MTLIO into private buffers and a ring transport/scheduling redesign
  remain the two untried architectural paths. Current ring cost is ~10 ms per
  token across ~73 allreduces (~0.14 ms each).

2026-12-19 correction: the ring was measured directly on the 26-prompt +
64-decode path. Ordinary collectives took 6,472 calls / 1.2599 s of wall time,
about **14 ms/token** (pure network ~10 ms plus ~4 ms peer wait/skew). The
composite physical-minus-local comparison of ~1.7 ms/token is not a ring
measurement because page-cache warming and cache-slot counts differ. Fresh
fixed compute is ~72.5 ms/token and residual expert I/O + scheduling is
~17.5 ms/token. See
[Mistral 5 Nano decode-12 research](2026-12-19-mistral5nano-decode-12-research.md).

Scope-1 direct-MTLIO probe (2026-12-18, rank 0, block 3, 10 distinct experts):

- shared-memory expert kernel: **0.641 ms**
- GPU-private expert kernel: **0.585 ms** (~8.8% faster)
- MTLIO load of the 10 records into private buffers: **0.746 ms**
- outputs identical (`equal=true`); the private kernel path is exact
- the per-call private speedup is too small to repay the 0.746 ms MTLIO load;
  a private cache would need to avoid the load on most blocks and still has
  to beat the current shared cache path. The buffer-based kernel overload and
  record-location API remain as diagnostics; production is unchanged.

Scope-2 split-reduction trial (2026-12-18):

- split the MoE combined FFN allreduce into routed-latent and shared-hidden
  reductions, overlapping the routed reduction with the shared FFN GPU command
  and the shared reduction with the routed norm/up GPU command
- fixed-expert local compute improved to 0.0672 s/token, but the real
  file-backed 64-token path regressed badly to 8.25 s extra time; reverted
- the arithmetic was unchanged, but the extra reduction and deferred norm/up
  wait did not overlap as intended once expert fetch was present

Round-18 cache microbenchmark:

- 280 host cache-hit lookups: **17 µs total**
- 280 no-copy Data objects (835,584 B each): **0.124 ms total**
- cache lookup and Data construction are not the ~21 ms/token gap
- the gap therefore is unique expert-record I/O/GPU traffic: the 64-token
  window touched 3,188 unique records (~2.6 GB) and a large cache still has to
  read each unique record at least once
- this makes a private cache only useful if it retains and feeds records for
  reuse; it cannot eliminate first-touch reads of the unique working set

Scope-1 slot-cache A/B (2026-12-18):

- an initial prefill-warmed global slot-cache run showed 10.30 tok/s, but the
  result did not reproduce on repeat (9.57-9.60 tok/s)
- interleaved A/B on the same nodes: baseline **9.83 / 9.94 tok/s** versus
  slot-512 **9.45 / 9.55 tok/s**; the slot cache is a regression and was
  rejected
- both arms produced identical 64-token IDs; prefill was similar
- baseline source/binary restored; current binary SHA-256
  `fe039f3efd1c19b194dd85afccdfba7484195896f4168f7eab7b96c994560c5a`

Round-20 scope-closing measurements:

- expert kernel same vs distinct records (same block, 10 records):
  same **0.597 ms**, distinct **0.450 ms**; the kernel is not slower for
  distinct records
- slot-128 A/B: baseline **10.07 / 10.05 tok/s**, slot-128 **10.05 / 10.09
  tok/s**; neutral after pairing, so the direct-slot cache is not accepted
- baseline restored; current binary SHA-256
  `fe039f3efd1c19b194dd85afccdfba7484195896f4168f7eab7b96c994560c5a`

CPU/GPU heterogeneous LM-head trial (2026-12-18):

- CPU-only parallel LM-head GEMV (FP32 preconverted weights, 8 workers):
  **12.6 ms** for the full 65,536-row local head
- GPU LM head is ~4.8 ms; a 75% GPU / 25% CPU split was implemented to
  overlap the two
- full-model local steady state regressed to **0.211 s/token** from ~0.173 s;
  reverted
- on Apple unified memory the CPU and GPU share memory bandwidth, so adding
  CPU threads does not raise the memory-bound GEMV throughput and creates
  contention

Historical four-rank ring evidence after the Qwen transfer work:

- canonical 26-token prompt, 64 generated tokens, file KV, `--expert-cache-slots 1`:
  prefill 6.85 s, decode 3.98 tok/s on every rank
- all four ranks returned identical generated token IDs and 64 generated tokens
- peak resident memory was 2.24–2.45 GiB per rank
- short `Hello`/4-token smoke: decode ~5.41 tok/s, prefill ~4.27 s
- local no-collective steady state with the real package: ~0.25 s/token

The Qwen 3.8 transfer audit and the measured accept/reject decisions are in
`docs/redesign/2026-12-18-mistral5nano-qwen-transfer.md`.

### 1M-context capacity and full-model I/O invariance

Environment-gated node1 probes on the full 40-block real-weight model:

- `MISTRAL_1M_CAPACITY`: loaded the full model, reserved and touched all eight
  BF16 indexer-key stores at 262,144 rows each (536,870,912 bytes total), and
  expanded the eight per-rank file KV stores to 262,144 rows each
  (2,147,483,648 bytes logical). Metal allocation rose from 18,546,688 to
  555,417,600 bytes; process resident memory measured 1,877,803,008 bytes
  before and 2,059,960,320 bytes after the indexer allocation. System swap
  usage was 101.50 MiB before and after (no increase). This validates the
  capacity/configuration path, not a literal 1,048,576-token prompt prefill or
  decode.
- `MISTRAL_IO_INVARIANCE`: the full model with the file-cache/prefetch path
  and the same real weights with a direct-read provider both produced
  bit-identical 65,536 local logits (`equal=true`, cache `hits=0`, `misses=280`).
  This confirms the performance I/O path does not alter model arithmetic.
- `MISTRAL_1M_DECODE` (synthetic state): with the real full model, the model
  position set to 1,048,575, all eight sparse layers seeded to their 262,144
  token-owned indexer-key/KV boundary with synthetic zero state, a live greedy
  decode completed in 0.477-0.553 s and returned token 41,313. Peak process RSS
  was 2,652,962,816 bytes; Metal allocation was 3,500,605,440 bytes; system
  swap was 96.81 MiB before and after (no increase). This exercises the
  live 1M-position indexer/key/KV read path and memory footprint; it is not a
  quality/reference run and not a literal 1M-token prompt prefill.
- Four-rank ring 1M-position audit (`--audit-seed-position 1048575`): all four
  nodes ran the real 40-block model with file KV and seeded boundary state.
  Every rank returned the same greedy token **6907** (`" change"`), in
  0.558-0.568 s. Peak resident memory was 2.80-3.34 GB per rank. Post-run
  system swap on the four nodes was 78.94 / 138.81 / 125.69 / 129.56 MiB
  (the baseline immediately before the ring run was not captured).
- Expert prefetch worker sweep (full local model, cache 1): 4 workers
  0.248 s/token, 10 workers 0.251 s/token, 1 worker 0.339 s/token. The
  default is now 4, with `MISTRAL5NANO_PREFETCH_WORKERS` as an override.

The external official Mistral reference-logit comparison and an actual
1,048,576-token prompt execution remain open.

Other validated properties:

- four-rank in-process ring all-reduce, all-gather, sparse partial gather,
  indexer argmax, and batched embedding reductions
- full 65,536-logit-per-rank all-gather at the 4 MiB transport capacity
- distributed greedy argmax matches full-logit greedy in the ring model test
- DCP sparse attention with both memory and file KV stores
- 1M-context DCP row mapping at position 1,048,575 and GPU BF16 indexer-key
  packing
- model prefill/advance context-limit guards
- all four node packages match the source split by SHA-256 for trunk,
  experts, MTP, and manifest files
- the fused final readout + LM-head path matches the separate readout and
  local-logit path bit-for-bit on all four ranks with real weights

## 7. Open gates

The following require the Thunderbolt ring to be free of TTDD serving:

1. Actual 1,048,576-token prompt prefill; the synthetic live decode at
   position 1,048,575, capacity floorplan, RAM/KV storage, and position mapping
   are now measured above.
2. Full-model quality/reference parity beyond component, tokenizer, DCP, and
   real-weight local probes (the cache/direct I/O invariance probe passes; the
   external official Mistral reference comparison remains open).
3. Qwen-style batched prefill / expert dedup beyond the measured Phase A
   experiment (which was exact but slower at 7.14 s vs 6.85 s and was reverted);
   a retry needs batched trunk GEMM and prefetch-overlapped deduplicated loads.

Full 40-block, 4-rank physical-ring execution and real prefill/decode
throughput are now measured on all four ranks; the remaining gates are the 1M
context run and the full-model quality/reference comparison.

### Suggested physical run command

Only run after the owning TTDD serving process has been stopped and the
Thunderbolt ring is free. Use the same command on each node with its rank:

```text
~/Downloads/TTDD/mistral-run/ttdd run-mistral \
  --rank N \
  --package-root ~/Downloads/TTDD/models/mistral5nano-fast \
  --prompt "difference swift vs c++ in detail in 10 chapters" \
  --max-tokens 64 \
  --kv-cache-dir ~/Downloads/TTDD/kv-mistral/rankN \
  --expert-cache-slots 1 \
  --timeout 120
```

Record prefill/decode seconds, generated token IDs, and resident/max-resident
bytes from each rank. All four ranks must report identical generated token IDs.

The `run-mistral` binary is staged separately at
`~/Downloads/TTDD/mistral-run/ttdd` on all four nodes (SHA-256
`bc0ccfa5c047a71736490f2c97752566dd15861c90ed43ffe3af5fd0e4b31de2`).
For an audit-only high-position decode, add
`--audit-seed-position 1048575`; this seeds the full 262,144-row per-rank
indexer/KV boundary and returns one greedy token.
The production `~/Downloads/TTDD/bin/ttdd` serving binary is left untouched.
