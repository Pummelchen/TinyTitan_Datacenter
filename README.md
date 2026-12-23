<p align="center">
  <img width="314" height="314" alt="TinyTitanDatacenter" src="TinyTitanDatacenter.png" />
</p>


<img width="3018" height="1734" alt="image" src="https://github.com/user-attachments/assets/70a1ed69-6b60-4138-a769-0ef7a6bda7a1" />



# TinyTitan Datacenter

[![Stars](https://img.shields.io/github/stars/Pummelchen/TinyTitan_Datacenter?style=flat-square&logo=github&label=Stars&color=e3b341)](https://github.com/Pummelchen/TinyTitan_Datacenter/stargazers)
[![Views (14d)](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Pummelchen/TinyTitan_Datacenter/main/.github/traffic.json)](https://github.com/Pummelchen/TinyTitan_Datacenter)
[![Last Commit](https://img.shields.io/github/last-commit/Pummelchen/TinyTitan_Datacenter?style=flat-square&logo=git&label=Last%20Commit&color=2ea44f)](https://github.com/Pummelchen/TinyTitan_Datacenter/commits/main)
[![Contact](https://img.shields.io/badge/Contact-0xa0b1%40gmail.com-blue?style=flat-square&logo=gmail&logoColor=white)](mailto:0xa0b1@gmail.com)


## Project Target

Run medium sized LLM's (100B-300B) on a cluster of 4x Mac Minis (M2/M4/M5).

A cluster of 4x M5 Pro Minis beats an M5 Ultra by:

- 2x CPU Cores
- 2x ANE Cores
- 4x SSD Bandwith

.. while having same RAM bandwidth of 1228 GB/s in total and 960 GBit/s full mesh RDMA bandwidth.

**TinyTitan Datacenter** is the distributed sister project to **[TinyTitan](https://github.com/Pummelchen/TinyTitan)** (the single-Mac engine).

## Project Status

Mistral 5 Nano: 15 tok/s Decode over 4x Mac Mini M2 8GB

## License

MIT — see [LICENSE](LICENSE). Copyright © 2026 André Borchert.

## Contact

Questions, bug reports and suggestions are always welcome. You can contact André Borchert by email at [0xa0b1@gmail.com](mailto:0xa0b1@gmail.com).
