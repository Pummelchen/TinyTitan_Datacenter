# Mistral 5 Nano — results for the eight untested decode-12 ideas

Date: 2026-12-19

Goal: test the eight ideas ranked in
[Mistral 5 Nano decode-12 research](2026-12-19-mistral5nano-decode-12-research.md).
All runs used the canonical prompt
`"difference swift vs c++ in detail in 10 chapters"` unless marked local.
TTDD serving was paused for physical runs; all four nodes stopped cleanly.

## Summary table

| # | Idea | Result | Verdict |
|---:|---|---|---|
| 1 | Decode-only per-block joint I/O+ring trace | Implemented; measured per-block components | **Done**; trace instrumentation kept env-gated |
| 2 | Ring reduction/overlap | Embedding broadcast regressed; FP16 wire already active; BF16/FP8 not useful | **Rejected** |
| 3 | Persistent cross-request expert cache | Second 16-token local request **1.787 s vs 2.591 s** with cache64; cache96 **1.378 s vs 2.479 s** | **Strong multi-request win**; no Mistral server to integrate yet |
| 4 | Async MTLIO private slots with GPU event | Event handoff exact; MTLIO load 0.818 ms overlaps independent 0.597 ms GEMV: 1.263 ms sequential → **0.909 ms concurrent** | **Promising micro-overlap**; full pipeline not integrated |
| 5 | Sorted/coalesced/preadv expert reads | Sorted A/B/A: 9.716/9.814/9.410 tok/s; `preadv` cannot address multiple offsets | **Inconclusive/negative**; sorted gate remains off |
| 6 | Stream expert compute as records arrive | Warm first-5 readiness 0.260 ms vs all-10 0.327 ms (0.067 ms gap); cold 3.144 vs 5.175 ms | **Small warm potential**; no split kernel yet |
| 7 | Private LM-head/GDP weights | LM head 4.431 vs 4.441 ms; GDP 0.437 vs 0.443 ms steady | **Rejected** |
| 8 | Larger expert buffers/slots | Retained cache96 beats cache64 on second request; earlier single-request larger caches neutral/regressive | **Useful only with persistence/async** |

## Detailed evidence

### 1. Decode-only block trace

The trace runs only for positions at or after the decode boundary and reports
count, average, maximum, and total for each label. Representative physical run
(9.889 tok/s, 102.7 ms/token, 63 decode forwards):

| Label | Count | Avg ms/call | Per-token equivalent |
|---|---:|---:|---:|
| `block.total` | 2,520 | 2.438 | 97.52 ms |
| `block.route` | 1,764 | 0.207 | 5.79 ms |
| `block.mixer` | 2,520 | 0.903 | 36.10 ms |
| `block.allreduce_attn` | 2,520 | 0.183 | 7.30 ms |
| `block.allreduce_ffn` | 2,016 | 0.196 | 6.27 ms |
| `block.ffn` | 2,016 | 1.369 | 43.80 ms |
| `block.fetch_wait` | 1,764 | 1.336 | 37.41 ms |
| `expert.background` | 1,764 | 2.186 | 61.21 ms |
| `expert.kernel` | 1,764 | 0.852 | 23.86 ms |
| `expert.down_wait` | 1,764 | 0.086 | 2.42 ms |

Interpretation:

- Exposed ordinary ring in decode is **13.57 ms/token** (7.30 + 6.27), matching
  the whole-process ~14 ms measurement.
- The 28 MoE fetch waits total **37.41 ms/token** on the background path, but
  only the exposed portion is visible because the expert background overlaps
  attention and ring work.
- Block total is 97.52 ms/token; adding the LM head (~4.46 ms) and embedding
  collective (~0.2 ms) accounts for the physical 102.7 ms/token.
- The trace confirms the ring/IO overlap is already active and that the
  remaining gap is a split between exposed ring wait and exposed expert I/O/skew.

### 2. Ring reduction/overlap

**Embedding broadcast**: token embeddings are nonzero on exactly one rank, so
`broadcastFast` from that rank replaced the embedding allreduce. Physical result:

- baseline traced run: **9.889 tok/s**; attention allreduce 0.1826 ms, FFN
  allreduce 0.1961 ms
- broadcast run: **9.360 tok/s**; attention allreduce 0.2724 ms, FFN allreduce
  0.2369 ms
- embedding collective itself measured 0.226 ms
- output tokens began identically (`34, 1073, 2731, ...`), but the run regressed
- reverted

**Other sub-ideas**: FP16 wire is already enabled (`TTDD_RING_FP16_ANY=1`).
BF16 wire has the same two-byte payload and lower mantissa precision than FP16,
so it offers no bandwidth benefit. FP8/int8 wire is quality-gated and was not
implemented. Ring work already overlaps expert prefetch in the baseline trace.
No ring change was accepted.

### 3. Persistent cross-request expert cache

Local retained-cache test, 16 tokens, model reset between passes, one cache
instance:

| Cache slots/block | First pass | Second pass | Speedup | First hits/misses | Total hits/misses |
|---:|---:|---:|---:|---:|---:|
| 64 | 2.5905 s | 1.7871 s | **31%** | 2,556 / 1,924 | 5,993 / 2,967 |
| 96 | 2.4786 s | 1.3784 s | **44%** | 2,596 / 1,884 | 6,604 / 2,356 |
| 64, cache cleared before pass 2 | 2.5860 s | 2.6083 s | 0% | 2,555 / 1,925 | 5,111 / 3,849 |

The cache-clear control proves the speedup is the application cache, not OS
page-cache warming. This is a **multi-request** win; the current one-shot
Mistral CLI creates a fresh cache per process. Integrating this needs a
long-lived Mistral server or a persistent cache object across requests.

### 4. Async MTLIO private slots with GPU event handoff

Measured with one MoE block, 10 expert records, MTLIO queue, private 816 KiB
record buffers, and a `MTLSharedEvent`:

| Operation | Time |
|---|---:|
| MTLIO load 10 records | 0.818 ms |
| Independent 3072×3072 BF16 GEMV | 0.597 ms |
| GEMV then load (sequential) | 1.263 ms |
| MTLIO load concurrent with GEMV | **0.909 ms** |
| Expert kernel on private records | 0.731 ms |
| Load + expert kernel sequential | 1.456 ms |
| Load + expert kernel with event wait | 1.463 ms |

The last two are expected to be equal: the expert depends on the data. The
useful result is the independent-work overlap: 1.263 ms → 0.909 ms, saving
0.354 ms per block (~9.9 ms/token over 28 blocks if fully integrated with
attention). Output matched the shared-record path exactly (`maxdiff=0`).
The full production pipeline is not integrated; this is a working event-handoff
prototype and a measured upper-bound opportunity.

### 5. Sorted/coalesced/preadv reads

Sorted expert reads were gated behind `MISTRAL5NANO_SORTED_EXPERT_READS=1`.
Physical A/B/A:

| Run | Tokens | Decode tok/s |
|---|---:|---:|
| sorted off | 64 | 9.7156 |
| sorted on | 64 | 9.8142 |
| sorted off | 64 | 9.4097 |

Sorted output tokens matched the baseline first tokens. The spread is larger
than the apparent gain; the result is inconclusive-to-neutral. `preadv`
takes one file offset and cannot express the ten random record offsets, so it
is not applicable without changing the data layout. Coalescing would require
adjacent records, which top-10 routing does not guarantee. Sorted ordering stays
gated off; no default change.

### 6. Stream expert compute as records arrive

Readiness measurement for ten experts on one MoE block, reading with parallel
host pread:

| Cache state | First 5 ready (median) | All 10 ready (median) | Gap |
|---|---:|---:|---:|
| Cold first pass | 3.144 ms | 5.175 ms | **2.031 ms** |
| Warm repeat | 0.260 ms | 0.327 ms | **0.067 ms** |

On a warm active server the readiness gap is only ~0.07 ms/block, so the
streaming upside is small; on cold reads it is large but the live model already
shows a 1.34 ms fetch wait per MoE block. The existing top-k shader hardcodes
ten slots in its reduction, so a true split-stream kernel was not implemented.
No production change.

### 7. Private LM-head/GDP weights

A/B/A/B fixed-weight GEMV benchmark with the actual GDP fused projection
(4,632 rows):

| Case | Time |
|---|---:|
| GDP shared, first | 0.706 ms |
| GDP private | 0.4445 ms |
| GDP shared, second | 0.4372 ms |
| GDP private, second | 0.4428 ms |
| LM head shared | 4.4305 ms |
| LM head private | 4.4413 ms |

The first shared run was warm-up; steady shared and private are equal. The
earlier apparent 3072×3072 private win did not reproduce with the real weight
and A/B/A ordering. No gain; no private copies adopted.

### 8. Larger expert buffers/slots

The retained-cache experiment above shows capacity96 vs64 improves the second
request (1.378 s vs1.787 s) by reducing repeat misses. In contrast, prior
single-request paired A/Bs found larger slot caches neutral/regressive
(slot-512 baseline 9.83/9.94 vs 9.45/9.55; slot-128 baseline10.07/10.05 vs
10.05/10.09). Async MTLIO with private slots works at the micro level, but a
larger async buffer pipeline is not integrated. The useful conclusion is:
**more buffers only pay off when they retain data across requests or hide
asynchronous loads**, not as a single-request cache-size increase.

## Implementation state

Committed diagnostics/tests (all source changes except the rejected broadcast
are on `audit/2026-12-14`):

- `MISTRAL5NANO_TRACE_DECODE=1`: env-gated decode-only block trace
- `MISTRAL5NANO_PROFILE_RING=1`: env-gated ring collective timing (stderr)
- `MISTRAL5NANO_SORTED_EXPERT_READS=1`: sorted read gate (default off)
- private-buffer expert kernel overload for MTLIO event handoff
- read/MTLIO/readiness/private-weight/cross-request tests
- embedding broadcast reverted

No single-request decode gain was accepted. The retained-cache result is the
largest quality-neutral opportunity, but it requires a persistent Mistral
serving process; the async MTLIO result is the largest architectural overlap
opportunity, but needs integration with attention and the expert path.

## Next decisions

1. Build or expose a persistent Mistral OpenAI/CLI server so the retained-cache
   gain applies across requests.
2. Integrate async MTLIO + private slots into the background expert path and
   measure end-to-end decode (not just the microbenchmark).
3. Only then revisit larger slot counts and stream-ready expert execution.
