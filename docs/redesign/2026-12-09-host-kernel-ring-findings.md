# Host, kernel, ring, and MTP findings — 2026-12-09

Follow-up to the five compression tests. No production performance default changed;
this records the measurements and the adopted decisions.

## Media corpus replacement

`ab835d56` replaces the old subject-named `media_test/` fixtures with the new
hash-named 25 JPEG + 25 PDF + 25 MP4 set; the old files and README are removed.
Tool state under `media_test/photos/.codewhale/` is excluded locally.

## Ring check

`tb4-check` validates all four ranks. `bench-ring` at 10,240 B, 20 measured
rounds + 3 warmup (rank 0 representative):

| Operation | p50 | p95 | p99 | Errors | Retransmits | FEC |
|---|---:|---:|---:|---:|---:|---:|
| all-reduce | 177 µs | 561 µs | 2,164 µs | 0 | 0 | 0 |
| all-gather | 527 µs | 1,042 µs | 2,240 µs | 0 | 0 | 0 |

Other ranks: all-reduce p50 178–230 µs, all-gather p50 522–576 µs; every link
reports **0 errors / 0 retransmissions / 0 FEC**. The ring is healthy, but the
p95/p99 tail (up to 1.84/2.40 ms) is a real per-token latency contributor across
96 collectives.

## GDN / QSA kernel variants

Same prompt (512 tokens, 3,700 budget, four ranks):

| Variant | Decode tok/s | Verdict |
|---|---:|---|
| baseline | ~9.7 | — |
| `TTDD_GDN_VEC4=1` | 9.678 | no win; rejected |
| `TTDD_QSA_BATCH=8` | 9.756 | within noise; rejected |

These confirm the earlier campaign rejections. The focused GDN/QSA kernel tests
were run separately on node1 (results appended below).

## Router / MoE host-wait fusion

`TTDD_ROUTER_SHARED_FUSED` is on by default (router + shared expert in one
command buffer). Disabling it to test the non-fused path:

| Run | Decode tok/s |
|---|---:|
| fused | 9.728 |
| not fused, pair 1 | 9.943 |
| not fused, pair 2 | 9.644 |

Mixed in both directions; no reproducible win. Fusion stays on. The structural
limit is not CB count but the two ring boundaries per layer (attention AR and
MoE AR), which force the attention/router/MoE host waits regardless of how the
GPU command buffers are arranged.

## MTP decision

Per owner direction: **MTP is dropped**. No TT or TTDD Mac run has demonstrated
an acceleration; every measured K=1/K=2/K=3 configuration was slower than K=0
and added draft/verify overhead. The code and historical measurements remain,
but MTP is no longer an open performance target.

## Conclusion

- Ring: healthy transport, tail-limited.
- GDN/QSA: existing fast variants do not move the needle.
- Router/MoE fusion: already optimal; CB merging alone cannot remove the ring
  boundaries.
- The path to 14 tok/s remains GPU/host/ring structure (fewer round trips per
  token), not compression or MTP.

## GDN/QSA kernel tests

On node1 (`swift test --filter "GDN|QSA"`, main `build-src`): **23 tests
executed, 0 failures** (the kernel-selection suites took 21.2 s, the remainder
0.1 s). The existing GDN/QSA kernels are correct; the opt-in variants do not
improve decode.
