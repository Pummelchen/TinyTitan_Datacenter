# Mistral 5 Nano 4×1M-Context Cluster-Shared KV Plan (2026-12-26)

Status: **plan** (no performance claim; implementation follows audit).

## 1. Requirements

- Support the Nano maximum context, **1,048,576 tokens per session**, for up to **4 concurrent
  sessions** (`continuous-four`, `D ∈ 1..4`) on `node1`–`node4` (`4 × Mac mini M2, 8 GB unified
  memory/node`, raw-L2 TB4 ring).
- Keep the performance penalty minimal (no indexer/attention regression on today's short-context
  paths; no default-on behavior change).
- Maximize free RAM: keep only context-scaling state that must be read every token in RAM, and
  return it promptly when a slot closes.
- Use TB4Net where it actually helps; do not add row-level KV traffic that is slower than local
  ownership.
- Never overwrite production `mistral-run/ttdd` or the emergency fallback `ttdd-test` during this
  work; the release candidate is `mistral-run/ttdd-opt` on `node1`–`node4`.

## 2. Exact Nano geometry and 1M bytes (from source, not estimate)

Source: `Sources/Package/Mistral5NanoGeometry.swift`, `cluster.json`, `NanoQualityLossProfile.swift`,
`NanoSparseKVStore.swift`.

| Quantity | Value |
|---|---:|
| Maximum context length (`contextLength`) | **1,048,576 tokens** (1 Mi tokens) |
| Sparse KV blocks | **8** (blocks 3, 7, 12, 17, 22, 27, 32, 36; `mixer = sparse`) |
| DCP ranks / nodes | **4** (`position % 4 == rank`; each node owns 1/4 of rows) |
| Sparse head dim / KV heads | 256 / 1 (`[K 256 | V 256]` per block per token) |
| KV row bytes (`q8Group64`, default) | **544 B** (`272 B` K + `272 B` V) |
| KV row bytes (`q4Group64`, opt-in) | **288 B** (`144 B` K + `144 B` V) |
| KV row bytes (BF16, lossless) | **1,024 B** (`512 B` K + `512 B` V) |
| DSA indexer key | 128 BF16 values = **256 B/row** |
| Hot ring default (4 slots) | 4 × 8 × 4,096 owned rows/rank × 544 B = **68 MiB/node** |

### Per-node (1/4) and cluster KV bytes at 1M tokens per session

| Precision | 1 session / node | 1 session / cluster | 4 sessions / node | 4 sessions / cluster |
|---|---:|---:|---:|---:|
| **8-bit (`544 B/row`)** | 1.06 GiB | **4.25 GiB** (4.56 GB) | **4.25 GiB** | **17.0 GiB** (18.25 GB) |
| 4-bit (`288 B/row`) | 0.56 GiB | 2.25 GiB (2.42 GB) | 2.25 GiB | 9.0 GiB (9.66 GB) |
| BF16 (`1,024 B/row`) | 2.00 GiB | 8.00 GiB (8.59 GB) | 8.00 GiB | 32.0 GiB (34.36 GB) |
| **Indexer keys (BF16)** | 512 MiB | 2.00 GiB | **2.00 GiB** | **8.00 GiB** |
| **Indexer keys (q8, 128 B + 4 B scale)** | 264 MiB | 1.03 GiB | **1.03 GiB** | **4.12 GiB** |

The KV rows are the only context-linear state that can be moved to local NVMe without losing
model quality. The DSA indexer keys are **dense-scanned on GPU every decode token** (all local rows
per sparse block: 512 MiB/session/token at BF16), so they must stay in RAM and cannot be offloaded
to SSD, a peer, or a VPS.

## 3. Capacity reality on 8 GB nodes (why full-RAM KV sharing is rejected)

Measured on the four nodes during the 24-cell golden baseline (2026-12-26):

- `hw.memsize = 8,589,934,592 B` (8 GiB) on every node.
- Running `continuous-four` at the 2–5% quality tiers: wired pages `~356k × 16 KiB = 5.44 GiB`,
  compressor `~696 MiB`, anonymous `~774 MiB`, free `~100 MiB`; 4-stream cells already show
  `+0.9k..+26k` swapout pages per node (≈15–425 MiB) at short contexts.
- `IOGPU` allocation with `L1 ≈ 3,296` expert slots: `~4,038 MiB`
  (`trunk 1,250 MiB + L1 ~2.6 GiB + scratch`); `L2 = 416` victim slots `~332 MiB`.

Consequences for 4×1M:

1. **Full-RAM KV at 8-bit** adds `+4.25 GiB/node` → impossible (even with zero experts/L2, exceeds
   the 8 GB node after trunk + kernel + compressor).
2. **Full-RAM KV at 4-bit** adds `+2.25 GiB/node`; combined with the `+2.00 GiB/node` BF16 indexer
   (`4.25 GiB` extra) it exceeds every reclaimable cache (L1 + L2 + MTP ≈ 3 GiB) and still needs
   zero-swap margin. Even with q8 indexer (`+1.03 GiB`) the total `+3.28 GiB/node` does not fit
   beside trunk, workspace, kernel, and a usable L1 expert cache.
3. **SSD-backed KV (current design) + BF16 indexer**: adding the 2.00 GiB indexer at 4×1M requires
   freeing ~2.0–2.5 GiB of L1/L2/MTP (L1 would drop to roughly 800–1,200 slots), a large decode
   regression.
4. **SSD-backed KV + q8 indexer**: adding 1.03 GiB/node requires freeing only ~1.0–1.5 GiB of
   L1/L2/MTP; with `L1 ≈ 2,000` slots and `L2 = 0`, zero-swap is plausible and will be tuned
   empirically. This is the recommended operating point.

**Key architectural fact (already implemented):** DCP already shares KV across the four nodes at
the optimal granularity — each node owns exactly 1/4 of every session's rows, and each rank computes
the exact online-softmax partial attention for the rows it owns. `TB4Net` carries only the tiny
per-sparse-layer records needed to merge the four shards (`stage` ≤ `20.5 KiB` per slot and
`partial` `16.4 KiB` per slot), not KV rows. Moving rows to a different node would **not** reduce
total RAM or SSD bytes (total per-node average is unchanged), and would add per-token gather
traffic (about 4.7–8.9 MiB/step at 4×1M) plus lockstep straggler latency. It is therefore rejected
by the plan audit.

## 4. Design: `TTDD_NANO_SHARED_KV` (opt-in cluster-shared 4×1M profile)

The new opt-in mode makes the distributed KV layout explicitly budgeted and makes indexer keys
compact enough for four 1M sessions without removing the expert cache:

1. **DCP-shared KV on local NVMe (4 nodes)** — unchanged ownership (`position % 4 == rank`), each
   node holds 1/4 of every session's KV in `NanoSparseKVStore` `F_NOCACHE` per-layer files, with the
   existing write-back hot ring (`68 MiB/node`) and native GPU 8-bit/4-bit gather. 4×1M needs only
   4.25 GiB/node (8-bit) or 2.25 GiB/node (4-bit) of local SSD out of 113.6–138.9 GiB free per node.
2. **8-bit DSA indexer-key compression (`Mistral5NanoIndexerKeyStorage` q8 mode)**:
   - Per-row symmetric INT8 (`128 B`) plus one FP32 scale (`4 B`) = **132 B/row** vs 256 B/row
     BF16 (`-48.4%`); at 4×1M this cuts indexer RAM from 2.00 GiB/node to **1.03 GiB/node** and
     halves the dense indexer scan bandwidth.
   - Native GPU kernels: `nano_indexer_q8_pack_f32_row` / `_bf16_indexed`, q8 score kernels
     (`nano_indexer_scores_q8`, `nano_indexer_scores_batch_q8`) with the same 4-head weighted dot
     product against the FP32 query; signed INT8 × scale; deterministic `rint` quantization.
   - Storage API supports exact q8 snapshot capture/restore (packed into the existing
     `[UInt16]` snapshot array shape so prefix-cache persistence stays wire-compatible), replay
     rewind, clone, trim, and demand growth; cache identity includes indexer precision so BF16/q8
     snapshots can never mix.
   - Default remains BF16. `TTDD_NANO_SHARED_KV=1` selects q8 unless `TTDD_NANO_INDEXER_BITS=16`
     overrides it; `TTDD_NANO_INDEXER_BITS=8` selects q8 independently.
3. **Shared-KV memory governor (`TTDD_NANO_SHARED_KV=1`)**:
   - Defaults (all overridable): `TTDD_NANO_INDEXER_BITS=8`, `L1 = min(computed, 2,048)` slots,
     `L2 = 0`, MTP off unless `TTDD_NANO_MTP=1` explicitly set. This reserves ~1.0–1.5 GiB for the
     1M indexer high-water mark and zero-swap margin instead of the 2–5% tier's 3,296-slot default.
   - `TTDD_NANO_INDEXER_PREALLOC=1` (verification hook) pre-grows every sparse indexer store to
     `ceil(contextLimit/4)` rows so memory/swap can be qualified at 4×1M without a 5.9-hour prefill.
   - Startup telemetry line `NANO_SHARED_KV rank=... mode=dcp-local context=... sessions=4
     kv_bytes_per_node=... kv_bytes_cluster=... indexer_bits=... indexer_bytes_max=...
     l1_slots=... l2_slots=... mtp=... shared_kv=1`.
4. **Free-RAM maximization**:
   - Indexer stores already trim back to 1,024 rows on slot release (`resetAndTrim`); q8 extends
     this to both keys and scales.
   - KV hot rings remain bounded at the existing 4,096 rows/rank/store and release file descriptors
     on slot reset; no new permanent buffers are allocated for KV.
   - No cross-node KV replication or duplicate RAM copies.

## 5. Implementation checklist

- [x] `Mistral5NanoIndexerKeyStorage` q8 precision, packing, CPU append, snapshot/restore, trim,
      preallocate.
- [x] `NanoMetalPipelines` q8 pack/score PSOs and helpers; update every GPU/CPU write and score
      site in `NanoDistributedBackend`, `NanoMultiSessionEngine`, `NanoMTPDraftEngine`,
      `Mistral5NanoSparseMQADCP`, `Mistral5NanoIndexer`.
- [x] `NanoPrefixCachePersistence`/`TTDDCacheKey` profile tag include indexer precision; snapshot
      shape validation preserved.
- [x] `NanoDistributedBackend` shared-KV profile, memory telemetry, preallocate hook.
- [x] Unit tests: q8 quantize/dequantize/score equivalence vs BF16 oracle; snapshot/restore exact
      round-trip; clone/trim; existing sparse/indexer tests in both precisions.
- [x] Node release gate: build on `node1`, deploy `mistral-run/ttdd-opt` (SHA-256
      `a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8`), unit tests passed,
      `tools/verify_nano_lockstep.py all` passed, and `TTDD_NANO_SHARED_KV=1
      TTDD_NANO_INDEXER_PREALLOC=1` qualified zero-swap with all 4 ranks
      `before == boot == after` at `L1=2,048`, `L2=0`, MTP off, tier 2, 8-bit KV
      (`verify_nano_shared_kv.py`: 4352.00MiB KV/node, 1056.00MiB indexer/node).

## 6. Non-goals

- No VPS or dedicated-Mac tier in this change.
- No remote KV row fetch/replication over TB4 (rejected in audit: no memory capacity gain, higher
  per-step latency and lockstep straggler risk).
- No change to default production profile (`TTDD_NANO_SHARED_KV` unset keeps current behavior).
- No promotion/overwrite of `mistral-run/ttdd` or `ttdd-test`.
