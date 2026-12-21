# Mistral 5 Nano four-way converter and splitter (2026-12-18)

Status: **standalone offline converter implemented and run on the official
checkpoint**. No TTDD runtime loader or model kernels exist yet; the running
TTDD service and all four nodes were left untouched.

## What was built

`tools/convert_mistral5nano.py` reads the official consolidated checkpoint
(`~/Downloads/Mistral5Nano`) and writes a self-describing four-node split
bundle. It never starts, restarts or drives a TTDD server.

Two profiles share one splitter:

- **`fast`** — source BF16/F32 trunk values plus native MXFP4 routed experts.
  The 112 trunk qscales are intentionally omitted because this profile does not
  convert the trunk to MXFP8. Its runtime cache is expected to use BF16 for
  KV/indexer.
- **`parity`** — the official Mistral vLLM scheme: convert the 112 qscaled trunk
  matrices from BF16+F32 scale to MXFP8 E4M3 + E8M0, keep routed experts MXFP4,
  and use FP8 for KV/indexer caches.

The model geometry is parsed from `params.json`, not assumed from the 72 raw
sublayer slots: the 72-character `hybrid_layer_pattern` collapses to **40
decoder blocks** (32 GDP, 8 sparse MQA; 28 MoE, 4 dense FFN, 8 without FFN).

## Four-way placement

- Every MoE block keeps **all 512 routed experts** on every node, but each node
  stores only **1024 of 4096 intermediate channels** of each expert. This avoids
  expert-ownership all-to-all traffic and matches TTDD's proven four-way
  expert-parallel schedule.
- One routed-expert slice is exactly **816 KiB** (`835,584 B`):
  - w1: 1024 rows x 24 blocks x (16 weight bytes + 1 E8M0 scale byte);
  - w2: 768 rows x 32 blocks x (16 weight bytes + 1 E8M0 scale byte).
  - 816 KiB is exactly 51 x 16 KiB and needs no rotation because 4096 is
    divisible by four on the block-32 boundary.
- MTP experts use the same 816 KiB record (one MTP layer, 512 experts).
- Shared experts and dense FFN split their intermediate dimension.
- Sparse-MQA query/output heads split four ways; its single KV head and the
  four-head DSA indexer are replicated so every node selects the same top-k.
- GDP QK/V heads split four ways. Embeddings and the LM head split vocabulary
  four ways. Routers, latent projections, norms and wide-residual plumbing are
  replicated.
- Vision heads and vision FFN intermediate are split when vision is included.

The output bundle contains:

```text
cluster.json
metadata/{params.json,tekken.json,README.md,LICENSE.md}
node{1..4}/manifest.json
node{1..4}/experts.bin
node{1..4}/mtp_experts.bin
node{1..4}/trunk.bin
```

`experts.bin` records are block-32 interleaved (16 weight bytes + one E8M0
scale). `trunk.bin` records are 16 KiB aligned. The split does not include
TTDD's eventual runtime manifest or expert-cache metadata yet; that is the next
integration step.

## Measured split sizes

The official source is 63.284 GB (four shards). Both conversions were run on
2026-12-18 after the source SHA-256 hashes had been verified independently. The
`--verify-source` flag is available for a conversion run that wants the hashes
checked again.

| Profile | Per-node trunk | Per-node routed + MTP experts | Per-node total | Four-node output |
| --- | ---: | ---: | ---: | ---: |
| `fast` | 3.785 GB | 12.407 GB | 16.192 GB | 64.767 GB |
| `parity` | 3.435 GB | 12.407 GB | 15.842 GB | 63.366 GB |

The `fast` bundle is slightly larger than the source because small replicated
matrices and 16 KiB alignment are included and the qscales are omitted. The
`parity` bundle is the intended direct comparison to the checkpoint + official
vLLM quantization path.

## Conversion benchmark

Measured by `conversion.json` in each output bundle on the MacBook Pro M3:

| Profile | Wall time | Source bytes read | Output payload | Read throughput | Write throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fast` | 217.75 s | 63.121 GB | 64.767 GB | 289.9 MB/s | 297.4 MB/s |
| `parity` | 226.79 s | 63.284 GB | 63.366 GB | 279.0 MB/s | 279.4 MB/s |

The converter is I/O-bound on this machine. The parity pass additionally
performs the 112 trunk MXFP8 conversions in Python.

## MXFP4 decode microbenchmark

`tools/bench_mxfp4_decode.swift` is a standalone Metal scalar-GEMV benchmark,
not a TTDD kernel. It uses the ten-expert local slice geometry:

- w1: `N=10240`, `K=768`
- w2: `N=7680`, `K=1024`

It compares native MXFP4 (`16 weight bytes per 32` plus E8M0 scale, E2M1 LUT
decode) with an equivalent pre-dequantized BF16 weight matrix. On the MacBook
Pro M3 (10-core GPU), four repeated runs:

| | Best observed | Range |
| --- | ---: | ---: |
| BF16 GEMV, combined w1+w2 | 0.425 ms | 0.425–0.536 ms |
| MXFP4 GEMV, combined w1+w2 | 0.218 ms | 0.218–0.239 ms |
| MXFP4 speedup over BF16 | **~1.98x median** | **1.77–2.31x** |

The BF16 and MXFP4 outputs were identical in every run (`maxerr=0`). The
microbenchmark is evidence for keeping native MXFP4 in the hot expert path;
it is not a TTDD serving result, not an M2-node measurement, and not a
replacement for optimized TTDD kernels. The production decision still needs the
same A/B on M2 nodes with the actual TTDD kernel schedule.

## Usage

```sh
tools/convert_mistral5nano.py --plan
tools/convert_mistral5nano.py --profile fast \
  --output ~/Downloads/Mistral5Nano-split-fast
tools/convert_mistral5nano.py --profile parity \
  --output ~/Downloads/Mistral5Nano-split-parity
```

Useful flags: `--verify-source`, `--skip-vision`, `--skip-mtp`, `--no-progress`.

Unit tests:

```sh
python3 -m unittest tools.tests.test_convert_mistral5nano -v
```

The output bundles from this run are:

- `~/Downloads/Mistral5Nano-split-fast`
- `~/Downloads/Mistral5Nano-split-parity`

## What remains

1. A TTDD-side loader for `ttdd.mistral5nano.split` and its node manifests.
2. Metal kernels for MXFP4 experts, MXFP8/BF16 trunk, GDP, sparse MQA/indexer,
   latent MoE, wide residual, and squared-ReLU clamp.
3. Model-specific tokenizer/chat template, reasoning parser, tool parser, and
   API metadata.
4. The actual M2-node benchmark and golden reference run. The 1M context path
   still needs a separate KV/indexer memory design: with the single KV head
   replicated, about 8 KiB/token gives ~8 GiB at 1M before weights.
