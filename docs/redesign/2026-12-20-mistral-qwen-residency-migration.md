# Mistral 5 Nano: reuse Qwen's residency path (2026-12-20)

## Why this document

Mistral serving was built as a parallel runtime with its own heap expert
cache, memory KV, per-request model construction and explicit weight loading.
That was the wrong starting point. The Mistral compute kernels (GDP,
sparse-MQA DCP, native MXFP4 MoE) differ from Qwen and cannot be copied. The
weight residency, expert paging, KV backing, object lifetime and serving path
are not model-specific and should follow the proven Qwen implementation.

The owner requirement is now explicit: Mistral must use a Qwen-style
residency design and keep swap at zero. No further cache-size tuning is a
substitute for that.

## Evidence

- Both runtimes are four-way TP/channel-sliced already. Mistral's converter
  keeps all 512 experts on every node but only 1/4 of each expert's channels;
  one record is 816 KiB (`835,584 B`), exactly 51 x 16 KiB.
- Mistral per-node package: 12.4 GB routed/MTP experts + 3.8 GB trunk.
  Qwen's active package is 42 GB per node yet runs at zero swap.
- After a clean reboot (all four nodes at 0 MB swap), Mistral with
  `MISTRAL5NANO_MMAP_WEIGHTS=1` still reached ~2.9 GB swap at 1,792 prompt
  tokens. Weight mapping alone is not enough.
- Qwen's serving stack uses a bounded expert slab/L1 + L2 victim cache and
  direct NVMe reads into MTLBuffers, with per-layer shared weights and a
  persistent model. Mistral currently uses heap `Data` records (`pread`),
  a memory-backed sparse KV, and constructs a batch model per request.

## Reusable Qwen components

| Qwen component | Reuse in Mistral | Mistral-specific adjustment |
|---|---|---|
| `SynchronizedGlobalExpertCache` | L1 expert LRU/clock metadata | Expert record is 816 KiB; all experts are channel-sliced |
| `POSIXExpertVictimCache` | L2 victim/staging cache | Cache budget from 8 GB node policy |
| `expertSlab` MTLBuffer | Resident expert slot storage | Mistral w1/w2 record layout |
| `NVMeSliceReader` | Direct file-to-MTLBuffer loads | Mistral `experts.bin` record offsets |
| Qwen package/weight paging | File-backed/mapped trunk and per-layer shared weights | Mistral tensor names |
| Persistent model lifecycle | One serving model per rank | Mistral batch/single executor choice |
| File-backed KV design | Sparse KV on SSD, indexer keys in RAM | Mistral DCP sparse rows (256+256 BF16) |
| Qwen L1/L2 budget policy | Startup cache allocation from available RAM | Mistral geometry |
| Qwen serving path | Persistent model + OpenAI router/scheduler | Mistral existing router hooks |

The Mistral kernels remain Mistral kernels. Qwen's GDN/QSA kernels are not
applicable to GDP/sparse-MQA.

## Required architecture changes

1. **Share the cache/paging layer.** Extract Qwen's expert cache and slab code
   into a shared target (or otherwise make Mistral depend on it) instead of
   maintaining `Mistral5NanoExpertRecordCache`.
2. **Persistent model lifecycle.** Construct the batch/single models once per
   rank, not per request. Release only request state, not executors/weights.
3. **Qwen-style expert residency.** L1 MTLBuffer slab + L2 victim cache;
   direct reads into slab slots; no heap `Data` expert cache.
4. **File-backed KV/indexer policy.** Follow the Mistral runtime design:
   BF16 sparse K/V rows on SSD with a small hot-row cache; indexer keys in
   RAM. State transfer must use file snapshots, not memory-only restore.
5. **File-backed/mapped trunk and shared weights.** Do not load the full
   3.8 GB trunk plus duplicate GPU copies on every rank.
6. **Zero-swap gate before performance.** Use the exact owner fixture
   (`mistral-owner-prompt-11497.json`, 11,497 tokens; SHA-256
   `5c362c4f...`) and require 0 MB swap on all four nodes.
7. **Then resume throughput work**: batch prefill, batch/single decoder
   selection, L2 prefetch, and only then kernel/device optimization.

## Immediate next step

Refactor Mistral's expert path to use Qwen's expert slab/L1-L2 cache and
direct NVMe-to-MTLBuffer reads; keep the existing compute kernels and verify
byte-exact records. Do not rerun long prefill benchmark until the model
lifecycle is persistent and the residency path is Qwen's.

## Clean-state experiments (2026-12-20)

After rebooting all four nodes (swap returned to 0), exact 11,497-token fixture:

- `MISTRAL5NANO_MMAP_WEIGHTS=1` alone: ~2.9 GB swap at 1,792 tokens.
- Add `MISTRAL5NANO_F_NOCACHE=1`: prefill ~12.1 tok/s, but swap still
  **3.67 GB at 2,304 tokens**, with ~3.0 GB wired and ~0.9 GB file-backed.
- Reboot alone clears swap but does not fix the residency design.

Qwen comparison (node1): dense.bin 1.8 GB, embed_tokens 182 MB, PLE ngram
24 GB, routed_experts 16 GB; Qwen runs at zero swap through its slab/L1-L2
and paged-weight residency. Mistral node1: trunk 3.5 GB, routed experts 11 GB,
MTP 0.4 GB.

The no-cache reader prevents unbounded expert-file page cache, but the
remaining resident/wired load is the Mistral trunk/GPU path and per-request
batch model, outside Qwen's bounded cache/lifecycle. Therefore the Qwen
slab/L1-L2 and persistent-model port is required before zero swap is claimed.
