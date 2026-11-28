# TTDD four-node baseline — 2026-11-28

## Scope and method

Measurements were taken on the four online Mac mini M2 nodes over their direct Thunderbolt links. Each node has 8 GB RAM, macOS 27.2.1, and about 168–172 GiB free disk. Swift 6.4 is available. No model weights were copied and no inference engine was run.

The Thunderbolt domain UUIDs establish this physical ring:

```text
node1 -- node2 -- node3 -- node4 -- node1
```

Each direct link reports 40 Gb/s, uses MTU 9000, and has a dedicated `/30` IPv4 network:

| Link | node endpoint | peer endpoint |
| --- | --- | --- |
| 1–2 | node1 `10.44.12.1`, en3 | node2 `10.44.12.2`, en2 |
| 2–3 | node2 `10.44.23.1`, en3 | node3 `10.44.23.2`, en2 |
| 3–4 | node3 `10.44.34.1`, en3 | node4 `10.44.34.2`, en2 |
| 4–1 | node4 `10.44.41.2`, en3 | node1 `10.44.41.1`, en2 |

Tailscale is the control and administration path, not the data-plane benchmark path:

| Node | Tailscale address |
| --- | --- |
| node1 | `100.66.125.48` |
| node2 | `100.97.158.87` |
| node3 | `100.114.69.128` |
| node4 | `100.80.144.76` |

## Thunderbolt throughput

`iperf3` 3.22.1, one TCP stream, 10-second measurement after a 2-second omission interval. The four links were measured sequentially in the listed direction; these are isolated-link results, not a simultaneous or bidirectional ring test.

| Link | Throughput | Retransmits |
| --- | ---: | ---: |
| 1→2 | 35.237 Gb/s | 0 |
| 2→3 | 35.224 Gb/s | 0 |
| 3→4 | 35.367 Gb/s | 0 |
| 4→1 | 35.196 Gb/s | 0 |

This is approximately 4.4 GB/s in each tested direction. It does not imply 100 GB/s, reverse-direction throughput, or fully loaded bidirectional capacity. Raw results: `benchmark/results/link*-p1.json`.

## Thunderbolt request/reply cost

Persistent TCP connections, `TCP_NODELAY`, 20 warm-up exchanges and 200 measured exchanges per size. The server returns the same payload. These are isolated-link measurements; the harness version used for this baseline does not record synchronized concurrency metadata. Values below are median round-trip times in microseconds.

| Link | 64 B | 5 KiB | 10 KiB | 20 KiB | 100 KiB | 1 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1↔2 | 348.3 | 234.4 | 228.6 | 247.0 | 311.6 | 823.2 |
| 2↔3 | 382.6 | 240.1 | 251.6 | 249.1 | 314.5 | 606.7 |
| 3↔4 | 340.1 | 241.3 | 250.4 | 244.6 | 310.8 | 787.9 |
| 4↔1 | 365.8 | 240.8 | 256.8 | 246.8 | 308.7 | 773.8 |

These are Python socket results, not a promise for a Swift transport. The production design requires a Swift/Metal transport benchmark with persistent connections, preallocated frames, and a ring collective before these numbers can become an engine budget. Raw results: `benchmark/results/socket-link*.json`.

## Cold SSD reads

`ssd_bench.py` creates an 8 GiB nonzero file, enables `F_NOCACHE`, and reads randomly selected 2,768,896-byte records. This is the 16 KiB-aligned stride of one Qwen 3.8 routed expert. One random sample is partitioned without replacement so the one- and four-thread arms have provably disjoint offsets; each result records its offset SHA-256. Each arm reads 384 records. Files are deleted after measurement.

| Node | 1 reader | 4 readers | 4-reader completion interval/expert | 4-reader median request latency |
| --- | ---: | ---: | ---: | ---: |
| node1 | 1.079 GiB/s | 1.061 GiB/s | 2430.5 µs | 11,960.8 µs |
| node2 | 1.003 GiB/s | 1.061 GiB/s | 2429.4 µs | 11,902.4 µs |
| node3 | 0.977 GiB/s | 1.022 GiB/s | 2522.7 µs | 11,738.3 µs |
| node4 | 1.751 GiB/s | 1.607 GiB/s | 1604.8 µs | 7,703.1 µs |

Completion interval is elapsed time divided by record count; it is not request latency. Four readers did not improve aggregate throughput on nodes 1–3 and reduced it on node 4, while greatly increasing individual request latency.

These are synthetic cold-read results, not achieved model throughput. Actual hit rate, access order, APFS state, and concurrent Metal/network load can change them. Earlier repeated-read attempts produced implausible high values and were discarded; those results are not part of this report. Raw accepted results: `benchmark/results/ssd-node*.json`.

The all-miss routed corpus is `48 × 10 × 2,768,896 B = 1.23779 GiB/token`. The sum of the four isolated-node four-reader rates is 4.7515 GiB/s; this arithmetic aggregate was not measured as a simultaneous cluster run. Even with perfect balance and zero other work, that sum implies at least **61.6% cache hits** to fit SSD service within 100 ms. With balanced bytes, the slowest node (node3, 1.022 GiB/s) requires about **67.0% hits**. Actual routing skew and simultaneous load can raise these thresholds. This is a necessary SSD-only condition, not a full-engine performance prediction.

## Metal memory and submission

`metal_bandwidth.swift` copies 128 MiB between shared Metal buffers using a `float4` kernel. The reported rate counts bytes read plus bytes written and uses the median of 20 GPU-timestamped iterations after 10 warm-ups. Empty submission latency is the median wall time of 200 commit/wait cycles.

| Node | Copy bandwidth | Empty submit/wait |
| --- | ---: | ---: |
| node1 | 85.54 GiB/s | 21.0 µs |
| node2 | 86.16 GiB/s | 21.9 µs |
| node3 | 85.64 GiB/s | 21.0 µs |
| node4 | 83.93 GiB/s | 21.9 µs |

This establishes a memory-bandwidth envelope, not Qwen kernel performance. Real 4-bit/8-bit GEMV, GDN, QSA, PLE, and collective-overlap microbenchmarks remain required. Raw results: `benchmark/results/metal-node*.json`.

## Model-conversion observation

The active TT conversion is using the official Qwen checkpoint with routed experts at 4 bits, other quantized tensors at 8 bits, and the n-gram table at FP16. At the time of inspection it was still running and had not produced a completed, verified SSDAI install. The partial n-gram artifact must not be treated as a completed table. TT currently has no shipped Qwen 3.8 serving route; the conversion and the old geometry/kernel code are inputs to TTDD, not a working TT baseline to distribute blindly.

## Conclusions supported by this baseline

- The ring has enough payload bandwidth to justify testing synchronous expert and tensor sharding.
- Small-message latency still matters tens of times per token; collectives must be fused and persistent.
- SSD cold reads are the narrower raw resource, so aggregate hot-expert cache and locality are central.
- The M2 GPUs have substantial memory bandwidth, but real mixed-precision operator cost is still unknown.
- No measurement here demonstrates 10 decode tok/s. That target requires a real-layer prototype and a complete per-token ledger.
