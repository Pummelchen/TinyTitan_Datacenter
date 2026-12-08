# TTDD 12 tok/s decode campaign — 2026-12-08

## Scope and target

The workload is the 13-token prompt `difference swift vs c++ in detail in 10 chapters'`,
128 generated tokens, four M2 nodes, the exact hybrid package, C99 TB4Net raw L2,
LZMESH disabled, and a 3,392-slot cache budget (4,070 dual-stride slots). The target
is at least 12 tok/s, equivalent to at most 83.33 ms/token. Every candidate must
preserve the response SHA-256
`5656152aa06a22eb259937da4cb8d628d2cc50f08e3747aba5bb213f5956ea42` and improve
both order-alternating pairs before adoption.

The starting result was 94.51 ms/token (10.58 tok/s), 2.280 s client TTFT, and no
new swap. Fast-path attribution measured approximately 18.4 ms GDN, 6.6 ms QSA,
13.0 ms router, 8.5 ms hit-path MoE, 22–24 ms miss-path MoE, and 20–21 ms combined
ring collectives per token. A production stack sample confirmed direct NVMe waits
on miss layers and GPU completion waits on GDN. The separate `TTDD_GPU_PROFILE=1`
path changes execution and is not treated as an unmodified fast-path wall profile.

## Rejected or inconclusive candidates

| Candidate | Paired result and decision |
| --- | --- |
| Fused HC up/mix | Slower in both pairs; rejected. |
| Metal command-buffer status spin | Slower in both pairs; rejected. |
| MoE down SRAM | Slower in pair 1 and only 0.04 ms/token faster in pair 2; rejected. |
| GDN Vec4 | Pair 1 lost 2.11 ms/token and pair 2 gained 2.80; GDN itself slowed in both; rejected. |
| User-interactive prefetch QoS | Mixed directions and unchanged counters; rejected. |
| Q8 register-only kernel at K=10,240 | Slower by 6.57 and 3.40 ms/token; rejected. |
| Prefetch depth 6 instead of 4 | Slower by 0.53 and 1.13 ms/token; miss layers stayed near 21/token; rejected. |
| Q8 SRAM four-row kernel | Pair 1 lost 5.54 ms/token and pair 2 gained 0.93; rejected. |
| Eight demand-NVMe workers | Initial two wins reversed under candidate-first order; NVMe timing stayed unchanged; reverted. |
| Independent speculative-router queue | Inconclusive and not adopted: the batch had an SSH failure. Its isolated 98.52 ms/token candidate is not valid rejection evidence. |
| BPF spin 5,000 µs | Pair 1 gained 1.22 ms/token but pair 2 lost 3.10; rejected. |
| Piggybacked inline ACKs at 2,500 µs spin | Pair 1 lost 0.75 ms/token and pair 2 gained 1.08; rejected. |
| Fast-path temporal prefetch, one candidate/layer | Lost 7.15 and 4.83 ms/token; hit-path MoE rose from about 7.7–7.9 to 13.1 ms/token. Production and test changes were reverted after a red/green fixture regression proved activation. |

The demand-worker experiment completed a red/green unit-test cycle, but its source
and test changes were removed after the reverse-order falsification. No rejected
kernel or prefetch setting became a default.

## Adopted BPF receiver spin

Current stall recovery previously changed the default BPF spin window to zero.
A clean two-pair A/B compared that zero-spin default with
`TTDD_BPF_SPIN_US=2500`, using the same binary on all ranks.

| Pair | Control | 2,500 µs spin | Candidate tok/s |
| --- | ---: | ---: | ---: |
| 1 | 96.08 ms/token | 88.92 ms/token | 11.25 |
| 2 | 96.09 ms/token | 87.88 ms/token | 11.38 |

Attention ring time fell from 9.76 to 6.78 ms/token in pair 1 and from 8.96 to
5.91 ms/token in pair 2. MoE ring time fell from 12.91 to 9.72 and from 12.80 to
9.34 ms/token respectively. Both outputs matched the frozen hash. Client TTFT fell
from 2.2113 to 2.1886 seconds in pair 1 and from 2.2042 to 2.1792 seconds in pair 2;
TTFT remains secondary. After making 2,500 µs the default, two no-override controls
measured 88.42 ms/token (11.31 tok/s) and 87.94 ms/token (11.37 tok/s), confirming the
default rather than relying only on the environment-overridden candidate.

The 2,500 µs window is therefore adopted as the default, retaining
`TTDD_BPF_SPIN_US=0` as an explicit opt-out. Its regression was changed from
expecting zero to requiring 2,500 µs and was red before the C change and green
after it. TB4NetTests passed 55 executed with 2 skipped and no failures;
TransportTests passed 22/22 in both FP16 and FP32 wire modes on node1.

The paired candidates leave 4.55–5.59 ms/token to the 83.33 ms/token target;
the two default-only confirmations leave 4.61 and 5.09 ms/token. Further tuning
and final resource/transport verification remain open until a real four-node run
reaches at least 12 tok/s.
