# Mistral 5 Nano — implementation outcomes and ring-latency investigation

Date: 2026-12-19

## Implementation outcomes

### MTLIO integration — implemented, measured, reverted

The full async MTLIO path was integrated (private-buffer store, MTLIO loads,
shared-event signal, expert-kernel event wait) and measured with the canonical
64-token prompt:

| Case | Prefill | Decode |
|---|---:|---:|
| MTLIO off | 3.420 s | **9.932 tok/s** |
| MTLIO on | 3.956 s | **7.944 tok/s** |

Trace comparison (off → on):

- `expert.kernel`: 0.852 → **2.778 ms/block** (includes the event wait)
- `expert.background`: 2.186 → 2.801 ms/block
- `block.total`: 2.438 → 3.053 ms/block
- `block.allreduce_ffn`: 0.196 → 0.285 ms/block

The first integrated build also exposed a real bug (a zero record-length
placeholder); after fixing it the path was stable and bit-exact but slower.
The MTLIO DMA competes with GPU/ring work and its waits are exposed; the host
pread path is faster in the full pipeline. The integration was reverted.
The standalone overlap microbenchmark remains useful evidence: MTLIO load
0.818 ms and an independent 0.597 ms GEMV ran in 0.909 ms concurrent versus
1.263 ms sequential, with exact expert output. **Beneficial only if it can be
hidden behind independent work; not true end-to-end here.**

### Persistent cache repeat mode — implemented, measured, not a physical win

A `--repeat-requests N` mode was added to `run-mistral`; it resets model/KV
between requests but retains the expert cache. Local isolated 16-token tests
showed a strong second-request gain:

- cache 64: 2.591 s first → 1.787 s second
- cache 96: 2.479 s first → 1.378 s second
- cache cleared before second request: 2.586 s → 2.608 s (no gain)

Physical four-rank repeat (32 tokens, two requests):

| Cache slots/block | Request 1 | Request 2 |
|---:|---:|---:|
| 1 | 9.930 tok/s | 9.523 tok/s |
| 96 | 6.250 tok/s | 6.931 tok/s |

The physical cache-96 run pays a large first-request cost (memory/cache
pressure) and never approaches the uncached baseline even on request two.
The repeat mode stays opt-in/diagnostic; it is not a default performance path.
The retained-cache gain only exists in the isolated local setup or a warm
long-lived server with a cache-sized working set, and no Mistral server exists
to host it.

### P-core pinning — kept

The Mistral runner and `bench-ring` caller now pin to a P-core with
`AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 1)`. Ring
microbenchmark p50 improved from ~133→130 µs at 256 B and ~152→125 µs at
12 KB; phase timing shows the send path got notably cheaper.

Physical A/B was neutral:

| Pinning | Decode |
|---|---:|
| on | 9.920 tok/s |
| off | 9.880 tok/s |
| on | 9.839 tok/s |

Kept because it matches the Qwen runtime policy and is not a regression; no
12 tok/s claim is made.

## Ring latency investigation

### Raw transport latency (bench-ring, 1000 rounds)

| Payload | Wire | Allreduce p50 | p95 | Allgather p50 |
|---:|---|---:|---:|---:|
| 256 B | FP32/native | **132.08 µs** | 196.42 µs | 133.12 µs |
| 12,288 B | FP32 | 307.62 µs | 384.21 µs | 299.17 µs |
| 12,288 B | FP16 | **144.42 µs** | 216.62 µs | 296.92 µs |
| 15,360 B | FP32 | 317.71 µs | 394.46 µs | 307.50 µs |
| 15,360 B | FP16 | **146.75 µs** | 223.71 µs | 306.21 µs |

Conclusions:

- The fixed allreduce floor is **~132 µs** for a tiny payload.
- With FP16 wire, the 12 KB attention payload adds only **~12 µs** and the
  15 KB FFN payload adds **~15 µs**.
- FP32 payloads are **~2.2× slower** (307–318 µs). The FP16 wire is essential
  and is already enabled for Mistral (`TTDD_RING_FP16_ANY=1`).
- At two-byte payloads, latency—not bandwidth—is the cost.

### Phase breakdown (inline two-hop path, after pinning)

| Phase | 256 B mean / p50 | 12 KB mean / p50 |
|---|---:|---:|
| Initial two sends | 31 / 24 µs | 21 / 15 µs |
| Receive prev hop-0 | 36 / 30 µs | 42 / 37 µs |
| Relay send | 19 / 13 µs | 16 / 11 µs |
| Receive next hop-0 | 20 / 5 µs | 15 / 1 µs |
| Receive prev hop-1 | 30 / 22 µs | 26 / 19 µs |
| **Total** | **138 / 128 µs** | **123 / 120 µs** |

Before pinning, the same phases were roughly 48 µs initial send + 27 µs
prev-hop-0 + 30 µs relay + 17 µs next-hop-0 + 27 µs prev-hop-1 (p50 total
144 µs). Pinning mainly reduced the send phases.

### What is not the cause

- **Not bandwidth:** 12 KB FP16 adds only ~12 µs over the 256 B floor; the
  throughput figures (84–102 MB/s at these tiny sizes) are misleading because
  latency dominates.
- **Not CRC:** L2 packets use hardware CRC32C on ARM (`__crc32cd`), and the
  phase profile does not show a CRC-scale cost.
- **Not sync vs async send:** `TTDD_SYNC_RING=0` was slower at both sizes
  (169.7 vs 133.5 µs at 256 B; 178.3 vs 151.6 µs at 12 KB). Dispatch-queue
  overhead exceeds the send overlap.
- **Not simply the spin window:** `TTDD_FG_SPIN_US`/`TTDD_BPF_SPIN_US` can shift
  p50 by a few microseconds (best 123.8 µs at fg=500/bpf=2500 vs 127.2 µs
  default), but this is too small to close a ~10 ms/token gap and was not
  made a default.
- **Not receiver wakeup alone:** both initial sends and relay sends consume
  ~25–30 µs each; three BPF `write` syscalls per rank per allreduce are a
  large part of the fixed cost.

### Why the decode path costs ~14 ms/token

- Each rank executes **40 attention + 32 FFN = 72 ordinary allreduces** per
  token, plus the embedding collective and sparse gathers.
- At ~130 µs per call, ordinary allreduces alone are **~9.4 ms/token**.
- The decode trace measured **13.57 ms/token** for ordinary allreduces because
  per-rank skew and queueing add ~4 ms of peer wait on top of the network
  floor.
- The two-hop ring requires three sends and three receives per rank per
  allreduce: initial send both directions, relay one direction, and three
  receive waits. On top of that, BPF inline transmit is a userspace `write`
  syscall per frame (~15–25 µs each).
- Further latency reduction requires either fewer collectives, fewer frames
  per collective, or overlapping exposed ring time with independent work. The
  current transport cannot save 20 ms by tuning a buffer or a spin flag.

### Overlap opportunities

- Attention allreduce already overlaps the expert background/file prefetch.
- FFN allreduce has no independent GPU work: the next block depends on its
  result, the MoE finish depends on it, and prefill/decode is single-stream.
- The only larger overlap opportunities are architectural: speculative/batch
  execution, a different parallel layout, or a reduced-collective model.

## Final state

- **Kept:** FP16 ring wire, decode trace/ring diagnostics, P-core pinning,
  repeat-request mode (opt-in), ring benchmark instrumentation.
- **Reverted:** MTLIO expert integration (correct but 7.94 vs 9.93 tok/s).
- **Not default:** cache-heavy repeat (physical regression), spin overrides.
- **Ring conclusion:** ~132 µs fixed two-hop latency per collective; ~25–30 µs
  per send syscall and three sends/three receives per rank. This is a protocol/
  topology floor, not a payload-bandwidth problem. The large remaining cost is
  the number of collectives; 72 per token cannot be removed by micro-tuning the
  current ring.

## New protocol experiments (2026-12-19 follow-up)

Two additional protocols were implemented and benchmarked against the current
pinned bidirectional 2-hop inline allreduce:

| Variant | 256 B p50 | 12 KB p50 | Result |
|---|---:|---:|---|
| Current bidirectional two-hop | 121.42 µs | 125.71 µs | baseline |
| Unidirectional 3-step rotating allreduce | 164.58 µs | ~171.6 µs at 8 KB | slower |
| Overlapped parallel initial sends | 144.54 µs | 138.42 µs | slower |

The rotating allreduce removes the simultaneous dual send and relay, but
serializes three send/receive steps; it is ~35% slower at small payloads.
The parallel-send variant overlaps the two initial sends with the first
receive, but DispatchQueue handoff/orderly completion outweighs the overlap;
it is ~14–16% slower. Both are rejected and remain env-gated experiments.

Conclusion: the current inline two-hop path remains the fastest measured
protocol on this ring; the fixed frame/syscall latency is not removed by these
scheduling alternatives.

## Paired batched two-payload protocol (positive transport result)

A paired mode (`TTDD_RING_PAIR=1`) interleaves two independent inline
allreduces through one two-hop round. Unlike concatenating both payloads into
one message (which crosses the 8,832-byte inline limit and uses bulk/FEC), each
payload remains inline; the pair shares the same send/receive round structure.

| Payload per token | Single allreduce p50 | Pair for two payloads p50 | Two single calls | Per-payload pair |
|---:|---:|---:|---:|---:|
| 12,288 B (attention) | 123.04 µs | **200.58 µs** | 246.08 µs | 100.29 µs |
| 15,360 B (FFN) | 130.54 µs | **204.54 µs** | 261.08 µs | 102.27 µs |

Per batched pair this is **~18–22% faster** than two sequential allreduces, while
each payload stays on the inline path. Both outputs verified bit-exact.

This is a viable ring component for a **batch-2 / speculative architecture**:
at 72 collectives/token, the pair path could reduce ordinary ring exposure from
~9.4 ms/token to ~7.3 ms/token (before skew), with potentially larger gains
from batched GPU kernels. It is not integrated into the single-stream model
because the current model is token-at-a-time; a batched forward path is the
required next architecture.
