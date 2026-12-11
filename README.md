<img width="1254" height="1254" alt="TinyTitanDatacenter" src="TinyTitanDatacenter.png" />



# TinyTitan Datacenter

[![Stars](https://img.shields.io/github/stars/Pummelchen/TinyTitan_Datacenter?style=flat-square&logo=github&label=Stars&color=e3b341)](https://github.com/Pummelchen/TinyTitan_Datacenter/stargazers)
[![Views (14d)](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Pummelchen/TinyTitan_Datacenter/main/.github/traffic.json)](https://github.com/Pummelchen/TinyTitan_Datacenter)
[![Last Commit](https://img.shields.io/github/last-commit/Pummelchen/TinyTitan_Datacenter?style=flat-square&logo=git&label=Last%20Commit&color=2ea44f)](https://github.com/Pummelchen/TinyTitan_Datacenter/commits/main)
[![Contact](https://img.shields.io/badge/Contact-0xa0b1%40gmail.com-blue?style=flat-square&logo=gmail&logoColor=white)](mailto:0xa0b1@gmail.com)


## Project Target

Run **Qwen 3.8 Flash Next (125B-A6B)** on a cluster of 4x Mac Minis (M2/M4/M5).

A cluster of 4x M5 Pro Minis beats an M5 Ultra by:

- 2x CPU Cores
- 2x ANE Cores (Prefill)
- 4x SSD Bandwith (Expert Streaming)

.. while having same RAM bandwidth of 1228 GB/s in total and 960 GBit/s full mesh RDMA bandwidth.

**TinyTitan Datacenter** is the distributed sister project to **[TinyTitan](https://github.com/Pummelchen/TinyTitan)** (the single-Mac engine).

## Project Status

- Clean-sheet **Plan V3** architecture, hardware benchmarks, and coding blueprint are published in [docs/redesign/](docs/redesign/README.md) and tracked in the [Wiki Project Tracker](https://github.com/Pummelchen/TinyTitan_Datacenter/wiki/Project-Tracker).
- Source-independent Swift 6.4 package/ownership foundations (`TTDDCore`, `TTDDPackage`) are implemented; the distributed transport, Metal kernels, packer, and runtime are next.

## Model modules and quantization

The default install is quantized per module, not uniformly. Group-64 records carry a
BF16 scale and bias per 64 weights, so the effective width is 0.5 bpw above the code
width (`4.53` with 16 KiB alignment); norms, convs and the n-gram table are stored
unquantized, and five dense groups are promoted to raw bf16.

| Module | Tensors | Quant | bpw | Params | Size |
|---|---|---|---:|---:|---:|
| **Routed experts (MoE)** | `switch_mlp.gate/up/down` ×512 ×48 L | Q4 g64 | 4.53 | 120.8 B | **65,280 MiB** |
| **PLE n-gram table** | 320,001,536 × 160 | FP16 | 16 | 51.2 B | **97,657 MiB** |
| GDN attention (36 L) | qkv 10240×2560, z 6144×2560, out 2560×6144 | Q8 g64 | 8.5 | 2.08 B | 2,104 MiB |
| Embeddings | `embed_tokens` + `lm_head` 248,320×2560 | Q8 g64 | 8.5 | 1.27 B | 1,288 MiB |
| Hyper-connections (down/up) | 320×10240 / 10240×320 per phase | Q8 g64 | 8.5 | 0.63 B | 642 MiB |
| QSA attention (12 L) | q 12288×2560, k/v 512×2560, o 2560×6144 | Q8 g64 | 8.5 | 0.60 B | 606 MiB |
| Shared expert (up/down) | 640×2560 / 2560×640 | Q8 g64 | 8.5 | 0.157 B | 159 MiB |
| **Router** | `mlp.gate` 512×2560 | **BF16** | 16 | 0.063 B | **120.0 MiB** |
| **PLE key_proj** | 10240×2560 | **BF16** | 16 | 0.026 B | **50.0 MiB** |
| **QSA index q/k** | 512×2560 + 128×2560 ×12 L | **BF16** | 16 | 0.020 B | **37.5 MiB** |
| **GDN in_proj a/b** | 48×2560 ×2 ×36 L | **BF16** | 16 | 0.0088 B | **16.9 MiB** |
| **HC inject** | 4×10240 ×2 phases ×48 L | **BF16** | 16 | 0.0039 B | **7.5 MiB** |
| **Shared gate** | 1×2560 ×48 L | **BF16** | 16 | 0.0001 B | **0.23 MiB** |
| Norms & convs | HC/q/k/indexer/GDN/PLE norms, `conv1d` | BF16 | 16 | 0.0011 B | 2.1 MiB |
| **Total (logical)** | | | | 176.9 B | **167,969 MiB (164.0 GiB)** |

The five promoted groups measure **220.25 MiB per node** from the package manifest
against **117.88 MiB** at Q8 — the **+102.38 MiB** behind the 5,222.4 MiB footprint
allowance. Measured sizes exceed the logical ones slightly because every record is
padded to the 16 KiB boundary (the shared gate is the clearest case: 0.23 MiB logical,
0.75 MiB on disk). Experts and the n-gram table are 1/4 per node (16,320 + 24,414 MiB),
QSA/GDN projections are head-sliced, GDN a/b are row-sliced (4.5 MiB/node), while the
router, shared gate, HC inject, PLE key and QSA indexer are replicated in full on every
node. Promoting those five groups cost 15 % decode in paired measurement
(107.45 vs 91.26 ms/token), which is documented in the wiki tracker.

## License

MIT — see [LICENSE](LICENSE). Copyright © 2026 André Borchert.

## Contact

Questions, bug reports and suggestions are always welcome. You can contact André Borchert by email at [0xa0b1@gmail.com](mailto:0xa0b1@gmail.com).
