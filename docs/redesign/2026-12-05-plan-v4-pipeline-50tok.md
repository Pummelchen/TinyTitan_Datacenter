# Plan V4: 4-Stage Exact-Q4 Pipeline Parallelism — 51.73 Decode tok/s over TB4Net Raw L2 (2026-12-05)

## Summary

To break past the 4-way tensor-parallel (TP) 3.433 tok/s ceiling on 4× Apple M2 Mac minis without any reduction in LLM quality, TTDD now implements a **full 48-layer, 4-stage lossless exact-Q4 + Q8/BF16 pipeline-parallel (PP) decode engine** (`ttdd run-pipeline-q4`) running strictly over **TB4Net raw L2** (`EtherType 0x88B5`, BPF, zero TCP/UDP/Wi-Fi fallback).

- **Peak verified sustained throughput:** **51.73 decode tok/s** (`1,056` completed tokens across `48` warmup-excluded decode steps, `88` concurrent streams / micro-batch `B = 22`, `500` expert cache slots/node; confirmation run `48.31 tok/s`; `B = 20` / `80` streams / `560` slots = `49.62 tok/s`; `B = 16` / `64` streams / `680` slots = `46.49 tok/s`).
- **Speedup vs 4-way TP production baseline (`e0782185`, `3.433 tok/s`):** **15.07×**.
- **Exact quality parity:** **100% exact 5/5 frozen reference tokens through EOS** on all 4 ranks for prompt token `[100]`: `[3709, 5513, 4961, 328, 248044]`, using exact Q4 routed experts (`36 B / 64 weights`, 640 channels) and exact Q8_INLINE / BF16 dense weights.
- **Memory & swap:** Peak physical footprint **5,010–5,107 MiB/node** (`5,253–5,355 MB` ≤ `5,120 MiB` cap) on all 4 nodes with **0 B new swap** added during all qualifying runs (see swap note below).
- **Deployed pipeline binary:** `~/Downloads/TTDD/bin/ttdd-pp` on `node1`–`node4`, SHA-256 `0a8a8fc1d2150f6c147d8a86c86a4a8f83bc2dee851604e5f8734d1aa643f28a` (original production 4-way TP binary `~/Downloads/TTDD/bin/ttdd` = `e0782185…` remains untouched).

## Architecture

### Stage Partitioning & Asset Assembly

The 48-layer Qwen 3.8 Flash Next model is partitioned into 4 contiguous 12-layer stages (`~/Downloads/TTDD/models/qwen38-v4-pp-q3/stage{0..3}/`):

| Node / Rank | Layers | Dense Package (`stage_dense.bin`) | Exact-Q4 Expert Store (`stage_experts_q4.bin`) | Reused TP Shards (`qwen38-flash-next-hybrid/node{1..4}`) |
| --- | --- | --- | --- | --- |
| `node1` (Rank 0) | L0–11 + `embed_tokens` + L1 PLE | 1.6 GiB | 16,224 MiB (6,144 whole 640-ch experts) | 1/4 `ple_ngram.bin` (4 heads) + 1/4 `lm_head` (62,080 rows, 161 MiB) |
| `node2` (Rank 1) | L12–23 | 1.2 GiB | 16,224 MiB (6,144 whole 640-ch experts) | 1/4 `ple_ngram.bin` + 1/4 `lm_head` (161 MiB) |
| `node3` (Rank 2) | L24–35 | 1.2 GiB | 16,224 MiB (6,144 whole 640-ch experts) | 1/4 `ple_ngram.bin` + 1/4 `lm_head` (161 MiB) |
| `node4` (Rank 3) | L36–47 + `hyper_connection_mixer` | 1.2 GiB | 16,224 MiB (6,144 whole 640-ch experts) | 1/4 `ple_ngram.bin` + 1/4 `lm_head` (161 MiB) |

`stage_experts_q4.bin` was assembled directly across the 40 Gbps TB4Net L2 ring in `199.4 s` via `ttdd assemble-pipeline-q4` (`Sources/CLI/PipelineStageAssembler.swift`), using `SlicedExpertLayout().routedSlice(layer:expert:rank:)` to reconstruct exact 640-channel Q4 expert payloads from the 4 existing TP shards.

### Key Optimizations (All Output-Invariant)

1. **4-Stage Pipeline Parallelism over TB4Net Raw L2:** Eliminates 92 of 96 ring collectives per token. Each pipeline step executes all 12 local layers in parallel across all 4 nodes, followed by 1 open-chain 1-hop residual shift (`pipelineShiftOpenChain`: `0→1`, `1→2`, `2→3`), 1 unidirectional 2-hop broadcast (`broadcastFast`: 3 messages instead of 12), 1 tiny `(logit, token)` `allGather`, and 1 PLE head `allGather`. Total TB4Net L2 wire time is **0.18 s out of 11.4 s (1.5% of wall time)**.
2. **Micro-Batched Exact-Q8 & Exact-Q4 Metal Kernels:**
   - Register-unrolled 8-token Q8 GEMM (`gemm_q8_g64_inline_b8`) reads each dense Q8 weight matrix once per 8 tokens.
   - Deduplicated 8-token tiled exact-Q4 MoE (`prefill_q4_gate_up_swiglu`, `prefill_q4_down_by_expert`, `prefill_q4_down_reduce`, extended to full `channelCount == 640`) with reusable `PrefillExpertBatchBuffers` (zero per-layer `MTLBuffer` allocations).
   - Concurrent single-encoder Metal batch helpers (`.concurrent` dispatchType) for HC, GDN, QSA, and Shared Expert.
   - Async GPU Shared Expert || `MTLIOCommandQueue` expert miss loading, plus non-blocking CB 3 commit across consecutive layers (eliminating 264 GPU pipeline stalls per 24-step run).
   - Single-write 128-thread/head `gdn_delta_decode` (eliminates redundant first-pass DRAM write while preserving bit-exact FP32 FMA order and full occupancy).
3. **4-Way Sharded `lm_head`:** Reuses each node's existing 1/4 `lm_head.weight` shard (`62,080` rows = `161 MiB`/node) in parallel with GPU `argmax_rows_pair` + `allGather`, cutting `lm_head` time `3.3×` (`1.43 s → 0.42 s`), freeing `483 MiB` on `node4`, and balancing all 4 nodes to `~5,000–5,107 MiB`.
4. **Aging-LFU-LRU Expert Cache & BPF Buffer:** `WTB4_L2_READ_BUFFER` increased from `256 KiB` to `512 KiB` (`debug.bpf_maxbufsize = 524288`); aging-LFU-LRU expert slab retains hot experts across micro-batches.
5. **Exact Parity Preserved:** Retains `d0180ff9` baseline Swift FP32 GDN decay/beta and `eba753fa` FP16 activation boundaries, matching `[3709, 5513, 4961, 328, 248044]` identically on all 4 ranks at every batch size.

## Verified Progression on `node1`–`node4`

All runs below execute full 48-layer Qwen 3.8 Flash Next with exact Q4 routed experts + exact Q8/BF16 dense weights over TB4Net raw L2 and produce exact 5/5 parity `[3709, 5513, 4961, 328, 248044]` on all 4 ranks.

| Configuration | Streams (`B`) | Slots | Decode Steps | Aggregate tok/s | Per-Stream tok/s | Peak RSS (max node) | Exact 5/5 Parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4-way TP baseline (`e0782185`) | 1 (`B=1`) | 2,880 | 47 | **3.433** | 3.433 | 4,584 MiB | Pass |
| Plan V4 PP parity gate | 1 (`B=1`) | 512 | 5 | parity | parity | 3,810 MiB | Pass |
| Plan V4 PP (`B=1`) | 4 (`B=1`) | 512 | 24 | **7.691** | 1.923 | — | Pass |
| Plan V4 PP (`B=4`, aging LFU-LRU) | 16 (`B=4`) | 640 | 24 | **19.748** | 1.234 | — | Pass |
| Plan V4 PP (`B=8`, unrolled B8 GEMM) | 32 (`B=8`) | 640 | 24 | **26.018** | 0.813 | 4,832 MiB | Pass |
| Plan V4 PP (`B=16`, concurrent encoders) | 64 (`B=16`) | 640 | 24 | **38.815** | 0.606 | 4,829 MiB | Pass |
| Plan V4 PP (`B=16`, sharded `lm_head`, 48 steps) | 64 (`B=16`) | 680 | 48 | **46.489** | 0.726 | 4,878 MiB | Pass |
| Plan V4 PP (`B=20`, sharded `lm_head`, 48 steps) | 80 (`B=20`) | 560 | 48 | **49.625** | 0.620 | 5,030 MiB | Pass |
| Plan V4 PP (`B=22`, sharded `lm_head`, 24 steps) | 88 (`B=22`) | 480 | 24 | **48.943** | 0.556 | 4,893 MiB | Pass |
| **Plan V4 PP (`B=22`, single-write GDN + async CB3 + `broadcastFast`, 48 steps)** | **88 (`B=22`)** | **500** | **48** | **51.732** (confirm: **48.315**) | **0.588** | **5,107 MiB** | **Pass** |

## Scope & Caveats

- **Aggregate throughput vs single-stream latency:** Plan V4 achieves `46.5–51.7 tok/s` **aggregate** decode throughput across `64–88` concurrent streams (`0.59–0.73 tok/s/stream`); single-stream latency remains bounded by serial 48-layer execution.
- **Short context (`max-seq 32`) & prompt sharing:** The verified runs above use prompt `[100]` (`max-seq 32`) for exact 5/5 parity verification. Long-context 32K serving and OpenAI service integration for Plan V4 remain follow-up work.
- **Host swap note:** During an earlier rejected `B=24 / slots=440` probe (`5,434 MB > 5,120 MiB`), `node1` and `node4` incurred leftover macOS host swap (`64 MiB` on `node1`, `99.6 MiB` on `node4`, `0.25 MiB` on `node2`, `0 MiB` on `node3`). All qualifying `B=16`, `B=20`, and `B=22` runs stayed strictly under `5,120 MiB/node` and added **0 B** of new swap.
- **Abandoned experiments (measured & reverted):** `float acc[16]` B16 GEMM (register spill, `21.47` vs `25.44 tok/s`); pointer-hoisted B8 GEMM (reduced occupancy, `lmHead` `1.42 s → 1.82 s`); GPU GDN decay fusion (broke token 2 parity); 16 KiB SRAM-tiled `gdn_delta_decode` (occupancy drop, `38.68 tok/s`); `float4` 32-thread `gdn_delta_decode` (4× fewer threads/head, `45.78 tok/s`); concurrent `lm_head || pipelineShiftOpenChain` (BPF/GPU contention, `46.65 tok/s`).
