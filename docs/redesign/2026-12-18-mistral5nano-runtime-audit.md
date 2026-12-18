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

- `Mistral5NanoTests`: 62 run, 6 environment-gated skips, 0 failures
- `Package` Mistral tests: 12 passed
- combined Mistral/package selection: 68 passed, 6 skipped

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

1. Full 40-block, 4-rank physical-ring execution with real weights.
2. Real prefill/decode throughput measurements.
3. Actual 1,048,576-token context run and resident-memory measurement.
4. Full-model quality/reference parity beyond component, tokenizer, DCP, and
   real-weight local probes.

Until those gates run, the runtime is audited at component, ring-collective,
real-weight local, and distribution levels, not end-to-end physical serving.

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
  --expert-cache-slots 16 \
  --timeout 120
```

Record prefill/decode seconds, generated token IDs, and resident/max-resident
bytes from each rank. All four ranks must report identical generated token IDs.

The `run-mistral` binary is staged separately at
`~/Downloads/TTDD/mistral-run/ttdd` on all four nodes (SHA-256
`a5afa761717b715cbaf183e166241c4f14f5691a58947ade132323fb794bf9ea`).
The production `~/Downloads/TTDD/bin/ttdd` serving binary is left untouched.
