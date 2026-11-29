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

**TinyTitan Datacenter** is the distributed sister project to **[TinyTitan](https://github.com/Pummelchen/TinyTitan)** (the single-Mac engine). It uses lossless 4-way group-64 sliced experts, parallel `F_NOCACHE` NVMe streaming, fused Metal Q4/Q8 kernels, and uniform `10 KiB` bidirectional 2-hop Thunderbolt ring collectives.

## Project Status

- Clean-sheet **Plan V3** architecture, hardware benchmarks, and coding blueprint are published in [docs/redesign/](docs/redesign/README.md) and tracked in the [Wiki Project Tracker](https://github.com/Pummelchen/TinyTitan_Datacenter/wiki/Project-Tracker).
- Source-independent Swift 6.4 package/ownership foundations (`TTDDCore`, `TTDDPackage`) are implemented; the distributed transport, Metal kernels, packer, and runtime are next.

## License

MIT — see [LICENSE](LICENSE). Copyright © 2026 André Borchert.

## Contact

Questions, bug reports and suggestions are always welcome. You can contact André Borchert by email at [0xa0b1@gmail.com](mailto:0xa0b1@gmail.com).
