# Mistral 5 Nano theoretical decode throughput ceiling — 2026-12-20

Status: research note / roofline calculation. It is not a benchmark, a
qualification, or a claim that the runtime can currently reach the bound.

## Scope

Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active)
in the four-way fast package: 40 decoder blocks (32 GDP linear-attention, 8
sparse MQA; 28 MoE, 4 dense FFN, 8 without FFN), top-10 routed experts plus a
shared expert per MoE block, native MXFP4 routed experts, and a BF16 trunk.

This is a **single-stream TP4 decode** calculation at **short context**
(positions ≤ 2048, where the replicated all-visible sparse-KV path skips the
16 sparse query/partial gathers), with no batching and no MTP. The active
expert working set is assumed to be available at SoC bandwidth, as in the
current warm-page-cache short-context runs.

## Result

| Scenario | Theoretical rate |
| --- | ---: |
| **Single-stream, memory + ring serialized (best case)** | **~26.4 tok/s** |
| Same, payload-specific ring and measured sustained SoC bandwidth | ~22–25 tok/s |
| Resource-only roofline, ring hidden (SoC bound) | ~35.6 tok/s |
| Cold all-miss expert stream (SSD bound) | ~7.4 tok/s |
| Current measured short-context decode | ~9.6–10.1 tok/s |

## 1. Active weight traffic per node

The runtime design records about **2.4 GiB/token/node** of text-trunk RAM
traffic. The active routed-expert traffic is:

```
28 MoE blocks × 10 experts × 835,584 bytes = 233,963,520 bytes = 223.1 MiB
```

| Component | GiB/node/token | GB/node/token |
| --- | ---: | ---: |
| Text trunk (attention, controls, dense FFN, shared experts, LM head, router) | 2.400 | 2.577 |
| Routed-expert slices | 0.218 | 0.234 |
| **Total** | **2.618** | **2.811** |

This is about **28% more active bytes per node** than the Qwen 3.8 path
(2.196 GB/node), because Mistral's trunk is BF16 and its 28 MoE blocks each
touch ten native-MXFP4 expert records per token.

The active path is about 6.7B unique parameters; per node that is roughly
1.73B parameter-equivalents (1.288B trunk + 0.440B expert). At two FLOPs per
parameter:

```
1.73B × 2 = 3.46 GFLOP/node/token
3.46 GFLOP / 3.6 TFLOPS = 0.96 ms/token  ->  >1000 tok/s compute-only
```

GPU FLOPs are not the limit.

## 2. Limits

### SoC memory bandwidth

M2 mini 8 GB: 100 GB/s per node (400 GB/s aggregate, not shared). The
per-node floor is:

```
2.811 GB / 100 GB/s = 28.11 ms/token  ->  35.6 tok/s
```

Measured sustained values are lower: ~75.5 GiB/s RAM copy and ~86.3 GiB/s
Metal copy, about 81–93 GB/s:

```
2.811 / 92.7 GB/s = 30.3 ms/token  ->  ~33 tok/s
2.811 / 81.1 GB/s = 34.7 ms/token  ->  ~29 tok/s
```

### TB4Net raw-L2 ring

At short context the model has **72 ordinary all-reduces/token** (40 attention
+ 32 FFN), plus one embedding reduction and one 8-byte greedy argmax exchange:
**74 ring exchanges**. The fixed two-hop floor is **~132 µs**; with the FP16
wire, the measured 12 KB attention all-reduce is ~144 µs and the 15 KB FFN
all-reduce is ~147 µs.

```
74 × 0.132 ms = 9.77 ms/token  ->  ~102 tok/s
payload-specific (~10.7 ms)    ->  ~93 tok/s
```

The measured ordinary-allreduce wall time in the decode trace is ~14.0 ms/token
(~0.195 ms/call including peer wait and scheduling skew), before the embedding
and argmax exchanges. Above 2048 positions the DCP path adds 16 sparse gathers;
at 1M context the indexer scan adds ~0.5 GiB/token/node of RAM reads.

Ring payload bandwidth is not binding: roughly 1 MB/token crosses the ring,
which is ~0.2 ms at 40 Gb/s. The cost is latency.

### 8 GB capacity / NVMe

Per node the fast package is 16.192 GB: 12.407 GB routed + MTP experts and
3.785 GB trunk. The resident text trunk is ~2.24 GiB; the design budget leaves
about 1.5 GiB for the expert cache at 1M context.

The active expert stream is 223.1 MiB/token/node. If every selected record
missed and had to come from the SSD:

```
223.1 MiB / 1.62 GiB/s ≈ 134.5 ms/token  ->  ~7.4 tok/s
```

The measured range across the node's read rates is about 5.6–8.2 tok/s
(~1.22–1.78 GiB/s). The current ~9.6–10.1 tok/s short-context measurements are
therefore necessarily using substantial expert reuse / warm page cache; they
are not cold all-miss results. The ~26 tok/s roofline assumes the active
working set is served at SoC bandwidth and misses are prefetched or cached. If
the working set does not fit and misses are exposed, the storage term can
dominate and the ceiling collapses toward the cold bound.

## 3. Single-stream critical path

In each block:

```
attention/mixer -> all-reduce -> FFN -> all-reduce -> next block
```

The next block depends on the FFN all-reduce result, so a single stream cannot
fill the ring waits with another token's compute. The memory and ring floors
are additive:

```
28.11 ms (memory) + 9.77 ms (ring) = 37.88 ms/token  ->  26.4 tok/s
```

With the payload-specific FP16 ring (~10.7 ms):

```
28.11 + 10.7 = 38.8 ms/token  ->  25.7 tok/s
```

With measured sustained SoC bandwidth:

```
30.3 + 9.8 = 40.1 ms/token  ->  24.9 tok/s
34.7 + 9.8 = 44.5 ms/token  ->  22.5 tok/s
```

With the measured in-situ ring exposure (~14 ms):

```
28.11 + 14.0 = 42.1 ms/token  ->  23.7 tok/s
```

So the realistic theoretical single-stream range is **~22–26 tok/s**. If the
ring could be completely hidden, the memory-only roofline would be ~35.6 tok/s;
that requires independent work (batching/pipelining) that single-stream decode
does not have.

## 4. Comparison with current measurements

The 2026-12-19 short-context physical runs measured roughly **9.6–10.1 tok/s**
(9.85 tok/s baseline; individual paired runs ranged higher). A measured
breakdown at the 9.61 tok/s point was:

| Component | ms/token |
| --- | ---: |
| Fixed 40-block compute | 68.0 |
| Final readout + LM head | 4.5 |
| Ordinary ring collectives (excl. sparse gathers) | 14.0 |
| Residual expert I/O + scheduling | 17.5 |
| **Total** | **~104.0** |

The gap to the ~26 tok/s roofline is mostly fixed GPU dispatch/non-GEMV work
(72.5 ms measured compute vs the 28.1 ms memory floor) and exposed expert
I/O—not GPU FLOPs or ring bandwidth.

The current plan targets **9–11 tok/s at 11k context**; the 11k context adds the
16 sparse gathers and indexer scanning, so the short-context roofline is not an
11k-context claim.

## 5. Qwen 3.8 comparison

| Path | Active GB/node/token | Serial ring exchanges | Memory floor | Ring floor | Serial floor | Best ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.8 125B-A6B | 2.196 | 96 | 21.96 ms | 16.99 ms | 38.95 ms | 25.7 tok/s |
| Mistral 5 Nano | 2.811 | 74 | 28.11 ms | 9.77 ms | 37.88 ms | 26.4 tok/s |

Mistral does not raise the hardware roof; it shifts the balance from ring
latency toward SoC bandwidth. It has ~28% more active bytes per node but ~23%
fewer serial ring exchanges and a lower per-exchange floor. The result is
within a few percent of the Qwen single-stream roofline. The same levers apply:
fewer collectives, a schedule that fills ring waits with independent work, or
more memory bandwidth. More GPU TFLOPs alone will not raise the ceiling.

## Sources

- Runtime geometry and package sizes: [2026-12-18-mistral5nano-runtime-design.md](2026-12-18-mistral5nano-runtime-design.md)
- Expert record geometry: [2026-12-18-mistral5nano-converter.md](2026-12-18-mistral5nano-converter.md)
- Ring latency and collective count: [2026-12-19-mistral5nano-ring-latency-investigation.md](2026-12-19-mistral5nano-ring-latency-investigation.md)
- Current decode breakdown: [2026-12-19-mistral5nano-decode-12-research.md](2026-12-19-mistral5nano-decode-12-research.md)
- Architectural ceilings and replicated short-context KV: [2026-12-19-mistral5nano-architectural-tests.md](2026-12-19-mistral5nano-architectural-tests.md), [2026-12-18-mistral5nano-runtime-audit.md](2026-12-18-mistral5nano-runtime-audit.md)
- Hardware envelope: [2026-12-04-capability-inventory.md](2026-12-04-capability-inventory.md)
- Qwen comparison: [2026-12-20-ttdd-theoretical-decode-ceiling.md](2026-12-20-ttdd-theoretical-decode-ceiling.md)
