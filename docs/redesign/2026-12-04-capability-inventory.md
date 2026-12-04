# Four-node capability inventory and 20–25 tok/s fitness (2026-12-04)

Per-token budget: **20 tok/s = 50 ms**, **25 tok/s = 40 ms**. Decode is single-stream, so each component's budget is per token; cluster figures show aggregate headroom, not additive speed. Measured values come from `2026-11-29-current-node-performance.md` and the 2026-12-04 decode ledgers; spec values are marked.

## Per-component capability

| Component | Per node (measured unless marked) | Cluster (×4) | Budget at 20–25 tok/s | Current use / gap | 20–25 tok/s fitness |
| --- | --- | --- | --- | --- | --- |
| SoC memory bandwidth | 100 GB/s spec; 75.5 GiB/s RAM copy; 86.3 GiB/s Metal copy | 400 GB/s aggregate, not shared | 5.0 GB/node at 50 ms; 4.0 GB at 40 ms | ~2 GB/node of dense+expert traffic per token; kernels reach only ~20 GB/s effective in decode | **Sufficient in hardware**, but kernels use ~20% of it |
| GPU | 10 cores, ~3.6 TFLOPS FP32 spec; 86 GiB/s copy; Qwen ops 42–78 µs, LM-head shard 1.75 ms | 40 cores | 50/40 ms total | GPU 98 ms + host 67 ms; pure GEMV math is only ~18–20 ms | **Short ~2–3×**; the gap is dispatch/non-GEMV work, not FLOPs |
| CPU | 8 cores (4P+4E); 1.36 TFLOP/s SGEMM; 16.6 GFLOP/s vDSP dot | 32 cores | Host only; no CPU compute allowed | Host waits 67 ms; CPU math is not the limit | **Sufficient for orchestration**; waits are the issue |
| ANE | 16 cores; 6.7 TOPS measured FP16 synthetic (15.8 TOPS spec) | 26.8 TOPS measured | 335 GFLOP/node at 50 ms | Decode use is forbidden by policy; prefill-only | **Capable, but not usable for decode** |
| TB4 ring | 2 ports/node; full-duplex 21.7–29.6 Gb/s per link; L2 RTT 166 µs min / 249 µs avg; channel 0.44 ms p50, 0.78 ms p95 | 8 links, dual-path 2-hop | 0.52 ms/collective at 20 tok/s; 0.42 ms at 25 | In-situ 0.79–0.84 ms/collective (76–81 ms/token); p95 is the pace | **Blocker**: ~1.6× over budget at p95 |
| SSD | 1.53–1.58 GiB/s (2/4 readers); 1.22 GiB/s loaded; 544/816 KiB p50 0.63/0.95 ms | ~6.2 GiB/s isolated, ~4.9 GiB/s loaded | 76.5 MiB/node at 20 tok/s; 61 MiB at 25 | 73–84 ms/token expert I/O (~136 MiB/node) | **Blocker**: ~1.8× over budget |
| RAM | 8 GB physical; ~5.2 GiB available; TTDD cap 5,120 MiB; current 4,584 MiB at 2,880 slots | 32 GB; ~20.8 GiB available | Expert cache ~2.4 GB/node at 2,880 slots | All-resident experts need ~20 GB/node; capacity adds only ~0.1 tok/s per 160 slots | **Blocker for full residency**; cache is capacity-limited |
| SSD capacity | 41.48 GiB/node payload (1/4 of all experts + shards) | 165.9 GiB | Fits | Not a speed limiter | **Sufficient** |
| Unified memory | CPU/GPU/ANE share the same 8 GB; zero-copy Metal buffers | — | — | Used throughout decode | **Sufficient** |
| Media engine | Video encode/decode | — | — | Unused | **Irrelevant** |
| Thermal / power | Manual fans ~4,000 rpm; SoC ~32 °C in tests | — | — | No throttling observed | **Sufficient** |
| Control network | 1 GbE + Wi-Fi + Tailscale | — | Not a data path | Administration only | **Sufficient** |
| MTP draft/verify | 31-tensor BF16 + Q4 store | — | — | K=1 1.395 tok/s (20/42) vs K=0 3.433 | **Not an accelerator yet** |

Other capability notes: hardware CRC32C and NEON are used; Metal Fast Resource Loading (`MTLIOCommandQueue`) is the NVMe→GPU path; a 4-command-buffer I/O split was tried and rejected (3.211 vs 3.433 tok/s, `io-batch4-negative-rank*.json`); 32K KV8 state is 102 MiB/node; the PLE table is 95 GiB source, sharded 4 heads/node.

## Bottom line against 20–25 tok/s

At 20 tok/s (50 ms/token), the measured components already exceed a single token budget individually:

| Term | Measured | Budget | Status |
| --- | ---: | ---: | --- |
| Expert NVMe | 73–84 ms | ≤50 ms | over ~1.6–1.8× |
| In-situ ring (96 collectives) | 76–81 ms | ≤50 ms | over ~1.6× |
| GPU | 98 ms | ≤50 ms | over ~2× |
| Host command-buffer waits | 67 ms | ≤50 ms | over ~1.3× |
| Memory-bandwidth/FLOP demand | ~20 GB/s, ~0.24 TFLOP/s | 100 GB/s, 3.6 TFLOPS | hardware headroom |

No single component is within the 50 ms budget except raw compute capacity. The ring, expert I/O, GPU dispatch, and host waits are all simultaneously over budget, and the 8 GB RAM cannot hold the experts. Reaching 20–25 tok/s therefore requires reducing **all** of: expert bytes/hit rate (~1.8×), ring tail (~1.6×), GPU/host work (~2–3×), or moving to nodes with enough RAM to keep experts resident. Capacity/knob tuning alone cannot close a 5.8× total gap.
