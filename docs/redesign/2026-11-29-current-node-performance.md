# TTDD current four-node performance — 2026-11-29

## Scope and provenance

Fresh measurements on the four GUI-less Mac mini M2 8 GB nodes, macOS 27.2.1, Swift 6.4.2. No LLM workload ran. Every node-side source, binary, model fixture, log, and SSD test file stayed under `~/Downloads/TTDD`.

Benchmark source revisions: `5513203b` (CPU/RAM and initial ANE harness), `a2c438bd` (FP16 ANE), and `ed4655e3` (CoreML operation-device proof). No benchmark ran with uncommitted source changes. Raw accepted outputs and the derived statistics are under `benchmark/results/2026-11-29/`.

CPU/RAM, Metal copy, Metal GEMV, and final ANE tests have three rounds per node. SSD arms use 200 disjoint cold records per size/reader count, with `F_NOCACHE` during both file writing and reading. Ring idle/loaded arms alternate over three rounds. Full-duplex iperf uses three simultaneous four-link rounds. These are hardware microbenchmarks, not model throughput.

## CPU, RAM, GPU, and ANE summary

Median of three rounds; detailed min/max are in `summary.json`.

| Node | CPU SGEMM 1024³ | CPU vDSP dot | RAM copy, read+write | Metal copy, read+write | ANE FP16 matrix chain |
| --- | ---: | ---: | ---: | ---: | ---: |
| node1 | 1.366 TFLOP/s | 16.64 GFLOP/s | 75.59 GiB/s | 86.26 GiB/s | 6.709 TOPS |
| node2 | 1.364 TFLOP/s | 16.61 GFLOP/s | 75.59 GiB/s | 86.40 GiB/s | 6.715 TOPS |
| node3 | 1.366 TFLOP/s | 16.63 GFLOP/s | 75.58 GiB/s | 86.43 GiB/s | 6.675 TOPS |
| node4 | 1.364 TFLOP/s | 16.64 GFLOP/s | 75.50 GiB/s | 86.43 GiB/s | 6.710 TOPS |

The ANE workload is four `1024 × 1024 × 1024` FP16 matrix multiplications plus sigmoid per prediction. Final 500-prediction rounds are tightly grouped: median latency is **1.275–1.291 ms/node**. Every matrix, sigmoid, and cast operation reports **`MLNeuralEngineComputeDevice`** through CoreML's operation plan on every node.

`mactop` reported zero ANE activity/power even during qualified execution. Those channels are therefore not valid evidence of ANE use in this configuration; CoreML device assignment is the qualification signal. An earlier FP32 model lacked qualifying device evidence and produced roughly 7 ms latency; it was rejected, not included in the accepted result.

## Qwen-shaped Metal operators

Median microseconds per operation over three rounds:

| Node | HC mix down Q8 | GDN QKV shard Q8 | LM-head shard Q8 | Fused-10 gate/up Q4 |
| --- | ---: | ---: | ---: | ---: |
| node1 | 41.9 | 77.3 | 1752.6 | 58.0 |
| node2 | 42.6 | 77.4 | 1750.1 | 57.7 |
| node3 | 41.7 | 77.8 | 1750.0 | 57.9 |
| node4 | 41.7 | 77.8 | 1751.3 | 57.9 |

The four nodes are closely matched. Empty Metal submit/wait median is about **18.0 µs** on all four. These operator timings do not include model I/O, network, attention state, or complete-layer scheduling.

## Cold SSD performance

Rates are GiB/s. Each cell shows 1-reader / 2-reader / 4-reader throughput. Two readers are the preferred general operating point: four readers add little or no throughput and roughly double individual request latency.

| Node | 544 KiB slice | 816 KiB slice |
| --- | ---: | ---: |
| node1 | 0.865 / 1.577 / 1.531 | 0.780 / 1.558 / 1.547 |
| node2 | 0.869 / 1.526 / 1.567 | 0.954 / 1.561 / 1.559 |
| node3 | 0.894 / 1.531 / 1.581 | 0.972 / 1.567 / 1.559 |
| node4 | 0.840 / 1.574 / 1.529 | 0.958 / 1.547 / 1.560 |

Two-reader request p50 is approximately **0.63 ms** for 544 KiB and **0.95 ms** for 816 KiB. Four-reader p50 rises to approximately **1.27 ms** and **1.92 ms**. The accepted rates are slightly below the earlier 1.62 GiB/s slice baseline and should replace it for current planning.

## Thunderbolt ring latency and loaded contention

The V3 Swift benchmark uses direct physical Thunderbolt links and the full-token schedule: 96 × 10 KiB all-reduces plus embedding, PLE, and argmax. The benchmark prints latency on rank 0; other ranks provide the concurrent workload and counters.

| Mode | Round | Full-token p50 | Full-token p99 |
| --- | ---: | ---: | ---: |
| Idle | 1 | 16.932 ms | 17.642 ms |
| Idle | 2 | 16.945 ms | 17.443 ms |
| Idle | 3 | 17.077 ms | 17.514 ms |
| Concurrent cold SSD + Metal | 1 | 16.241 ms | 16.738 ms |
| Concurrent cold SSD + Metal | 2 | 16.194 ms | 16.530 ms |
| Concurrent cold SSD + Metal | 3 | 15.976 ms | 16.682 ms |

Under the loaded rounds, each node's concurrent cold SSD rate is approximately **1.22 GiB/s**, and concurrent Metal copy is approximately **74 GiB/s**. The lower loaded ring latency is an observed timing result, not a claim that load makes the fabric faster. Current planning should use the conservative observed ranges rather than a single best run.

## Simultaneous bidirectional TB4 throughput

Three `iperf3 --bidir` rounds ran on all four physical links simultaneously. Values are per-direction send rates; receive rates were effectively identical. Round-to-round spread is material, so no tighter performance claim is justified.

| Physical link | Median | Range across rounds |
| --- | ---: | ---: |
| node4 ↔ node1 | 22.88 Gb/s | 20.29–24.09 Gb/s |
| node1 ↔ node2 | 24.34 Gb/s | 22.77–29.85 Gb/s |
| node2 ↔ node3 | 21.75 Gb/s | 21.34–23.16 Gb/s |
| node3 ↔ node4 | 29.56 Gb/s | 22.96–29.94 Gb/s |

Earlier isolated one-way results were approximately 35.2 Gb/s. They describe a different workload and are not interchangeable with these simultaneous full-duplex values.

## Post-run memory, thermal, and process state

| Node | Available RAM | Swap used | SoC temperature | Fan actual |
| --- | ---: | ---: | ---: | ---: |
| node1 | 5.219 GiB | 0 B | 32.61 °C | 4010 rpm |
| node2 | 5.205 GiB | 0 B | 32.42 °C | 3994 rpm |
| node3 | 5.220 GiB | 0 B | 32.24 °C | 4025 rpm |
| node4 | 5.215 GiB | 0 B | 31.73 °C | 3978 rpm |

No benchmark server or workload remained running. Temporary SSD fixtures were removed. Sources, compiled benchmarks, the CoreML fixture, and logs remain contained under each node's `~/Downloads/TTDD`.

## Planning implications

- The nodes remain unusually symmetric in CPU, GPU, and ANE compute.
- Use two SSD readers by default; four-reader latency is worse without a throughput benefit.
- Current loaded full-token ring budget is about **16.0–16.7 ms**, not a guaranteed fixed 16.8 ms.
- Full-duplex throughput varies significantly by round; design around latency and backpressure, not nominal 40 Gb/s.
- The qualified ANE can execute FP16 matrix work at about 6.7 TOPS in this synthetic model, but TTDD must still prove a real Qwen operator is ANE-suitable and faster after conversion, transfer, memory, and quality costs.
- These measurements update hardware inputs only. They do not change V3 approval or demonstrate cluster decode tok/s.
