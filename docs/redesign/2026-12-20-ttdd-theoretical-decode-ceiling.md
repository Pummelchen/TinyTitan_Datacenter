# TTDD theoretical decode throughput ceiling — 2026-12-20

Status: research note / roofline calculation. It is not a benchmark, a
qualification, or a claim that the runtime can currently reach the bound.

## Scope

Model: the deployed Qwen3.8 Flash Next **125B-A6B** package (48 layers, 512
routed experts per layer, top-10, `D=2560`, `H_ffn=640`, `HC=4`) in the
promoted-BF16 hybrid install (`models/qwen38-flash-next-hybrid`). This is a
single-stream TP4 decode calculation at short context, with no batching,
MTP/speculative decoding, or ANE decode. Weights are read once per token; the
KV/state and activation traffic is omitted.

## Result

| Scenario | Theoretical rate |
| --- | ---: |
| **Single-stream, memory + ring serialized (best case)** | **~25.7 tok/s** |
| Same, measured sustained SoC bandwidth / average raw-link RTT | ~21–24 tok/s |
| Resource-only roofline, ring fully hidden (SoC bound) | ~45.6 tok/s |
| Current measured single-stream decode | ~10.7–11.4 tok/s |

The ~47 tok/s figure from the earlier ring analysis is the **SoC-only**
roofline (it used about 2.12 GB/node and 100 GB/s). It is still the right
order for the memory-only bound, but it is not the single-stream TTDD bound:
the 96 all-reduces are serial with the memory-bound GPU stages.

## 1. Active weight traffic per node

Summing the active placements in the current package manifest (all four rank
manifests produce the same total), including the +102.4 MiB BF16 promotions:

| Component | GB/node/token |
| --- | ---: |
| Dense, replicated, LM-head, gates, and auxiliary dense weights | 1.8015 |
| Shared-expert local slices | 0.0627 |
| Routed experts: 48 × 10 × ~680 KiB average slice | 0.3318 |
| **Total** | **2.1960** |

Cluster aggregate: **8.78 GB/token**. This is the same ~2 GB/node envelope
recorded in the capability inventory.

## 2. Limits

### GPU compute

The unique active path is about 6B parameters, but the small replicated dense
matrices are exercised on every node, giving about 2.24B parameter-equivalents
per node. At two FLOPs per parameter:

```
2.24B × 2 = 4.49 GFLOP/node/token
4.49 GFLOP / 3.6 TFLOPS = 1.25 ms/token  ->  ~800 tok/s
```

The cluster executes about 18 GFLOP/token against 4 × 3.6 = 14.4 TFLOPS. GPU
FLOPs are not the limit; GEMV is memory-bandwidth and dispatch bound.

### SoC memory bandwidth

M2 mini 8 GB: **100 GB/s per node** (400 GB/s aggregate), but the aggregate is
not shared. The per-node floor is:

```
2.196 GB / 100 GB/s = 21.96 ms/token  ->  45.6 tok/s
```

Measured sustained values are lower: ~75.5 GiB/s RAM copy and ~86.3 GiB/s
Metal copy, about **81–93 GB/s**:

```
2.196 / 92.7 GB/s = 23.7 ms  ->  ~42 tok/s
2.196 / 81.1 GB/s = 27.1 ms  ->  ~37 tok/s
```

### TB4Net raw-L2 ring

TTDD has **96 all-reduces/token** (attention AR + MoE AR for each of 48
layers), each 10 KiB FP32. The measured all-reduce is **177 µs p50 / 561 µs
p95**; the raw link RTT is 180 µs min / 257 µs avg.

```
96 × 0.177 ms = 16.99 ms/token  ->  58.9 tok/s
96 × 0.257 ms = 24.67 ms/token  ->  40.5 tok/s
```

Payload bandwidth is not binding: 96 × 10 KiB ≈ 0.98 MB/token, under ~0.4 ms
even at 40 Gb/s. The ring cost is latency, not throughput.

### 8 GB capacity / NVMe

Each node has 8 GB, not 32 GB pooled. TTDD's physical-footprint allowance is
5,222.4 MiB; after resident dense weights, state, and scratch, the deployed
L1+L2 expert cache is about **3.0 GiB** against a **15.84 GiB** routed-expert
store per node.

Current measured demand misses are **55.4 MB/token/node** after L1+L2 caching.
At ~1.62 GiB/s that is ~31.8 ms/token; at the loaded ~1.22 GiB/s it is
~42.3 ms. A fully hidden miss stream fits under the ~39 ms memory+ring window;
an exposed one adds directly (about 14 tok/s if wholly exposed). If every
expert missed, the 332 MB/token stream would take ~190 ms (about 5 tok/s).

## 3. Single-stream critical path

In each layer:

```
memory-bound GPU stage -> all-reduce -> memory-bound GPU stage -> all-reduce
```

The next dependent GPU stage cannot start until the all-reduce returns, and a
single stream has no other token's work to fill the ring wait. Prefetching
expert slices can overlap I/O, but cannot start the dependent GEMV. The floors
are therefore additive:

```
21.96 ms (memory) + 16.99 ms (ring) = 38.95 ms/token  ->  25.7 tok/s
```

Using measured sustained bandwidth:

```
23.7 + 17.0 = 40.7 ms  ->  24.6 tok/s
27.1 + 17.0 = 44.1 ms  ->  22.7 tok/s
```

Using the raw average 257 µs RTT:

```
22.0 + 24.7 = 46.6 ms  ->  21.5 tok/s
```

So the realistic theoretical single-stream range is **~22–26 tok/s**. If the
ring could be fully overlapped/pipelined, the memory-only roofline would be
~45.6 tok/s; with the observed miss stream and 8 GB capacity, the fully
overlapped resource roofline is around **31 tok/s** (NVMe-limited, assuming
~1.62 GiB/s), before any implementation overhead.

## 4. Comparison with current measurements

The current promoted-BF16 profile is **58.55 ms/token** of non-overlapping
single-GPU execution, **~17 ms/token** of 96 raw-L2 barriers, and **~14–16
ms/token** of unhidden NVMe demand-miss wait: **90–93 ms/token** or
**10.7–11.1 tok/s** (up to 11.31–11.37 tok/s at the 128-token budget). The
gap to the ~25.7 tok/s roofline is mostly GPU dispatch/non-GEMV overhead and
exposed I/O, not TFLOPs or ring bandwidth.

## 5. Consequences

- The 20 tok/s single-stream target is below the short-context ~25.7 tok/s
  roofline; it is not ruled out by the four M2 8 GB hardware. Reaching it
  requires removing most of the GPU dispatch overhead and hiding the demand
  misses.
- Exceeding ~26 tok/s needs either fewer serial collectives per token, a
  schedule that fills ring waits with independent token work (multi-stream /
  batching / speculative execution), or nodes with more memory bandwidth.
  More GPU TFLOPs alone will not raise the ceiling.
- The old ~47 tok/s number remains a valid SoC-only estimate; it is not
  achievable for single-stream TTDD because the ring waits are serial.
- At 32K context, QSA/state traffic grows and adds to the short-context weight
  traffic, so the ceiling falls further.

## Sources

- Geometry: [model-source-receipt.md](model-source-receipt.md#L5)
- Current package data: [node1 manifest](../../models/qwen38-flash-next-hybrid/node1/manifest.json)
- Promoted BF16: [2026-12-12-promoted-bf16-weights.md](2026-12-12-promoted-bf16-weights.md)
- Hardware/capability envelope: [2026-12-04-capability-inventory.md](2026-12-04-capability-inventory.md)
- Ring latency: [2026-12-09-host-kernel-ring-findings.md](2026-12-09-host-kernel-ring-findings.md)
- Raw-L2 link: [2026-12-04-l2-transport.md](2026-12-04-l2-transport.md)
- Current promoted-BF16 profile: [2026-12-13-promoted-bf16-speed-optimizations.md](2026-12-13-promoted-bf16-speed-optimizations.md)
