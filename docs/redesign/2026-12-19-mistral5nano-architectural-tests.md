# Mistral 5 Nano — architectural decode-12 tests

Date: 2026-12-19

## Scope

Tested the four architectural claims:

1. fewer collectives (40 attention + 32 FFN per token)
2. fewer frames per collective
3. overlapping exposed FFN ring time
4. different parallel layout / speculative or batched execution

All physical runs used the canonical 64-token prompt unless noted. TTDD was
paused. Timing-only no-op runs intentionally break model correctness; they are
upper-bound measurements, not quality results.

## 1. Fewer collectives

### Measured decode budget

- Fixed compute: ~72.5 ms/token
- Ordinary attention + FFN allreduces: **13.57 ms/token** (7.30 attention + 6.27 FFN)
- Residual expert I/O + scheduling: ~17.5 ms/token

If every ordinary allreduce vanished with no other change, the token time would
be approximately `104 − 13.6 = 90.4 ms`, or **~11.1 tok/s**. Fewer collectives
alone therefore cannot reach 12 tok/s.

### Destructive no-op ceiling (32 tokens)

An env-gated no-op mode (`TTDD_MISTRAL_SKIP_ATTN_RING=1`,
`TTDD_MISTRAL_SKIP_FFN_RING=1`, `TTDD_MISTRAL_SKIP_ALL_GATHER=1`) was added.
It returns local partials instead of reducing; model output is invalid and the
token stream changes, so cache/routing behavior also changes.

| Mode | Decode tok/s | Generated tokens |
|---|---:|---:|
| baseline | 9.949 | 32 |
| attention ring off | 11.768 | 32 |
| FFN ring off | 11.118 | 32 |
| all ring off (allreduce + logits gather) | 9.854 | 32 |

The all-off run is not a clean “ring removed” measurement: once the hidden
state is wrong, routing changes and expert I/O increases enough to offset the
ring savings. The attention/FFN-off numbers are upper-bound-like and both stay
below 12. The useful conclusion is unchanged: even unrealistic collectives
removal does not by itself clear 12 because fixed compute and expert I/O remain.

## 2. Fewer frames per collective

### Protocol floor

The inline two-hop ring path performs per allreduce:

- two initial sends (both directions)
- one relay send
- three receive waits (prev hop-0, next hop-0, prev hop-1)

For a four-node ring, two hops are mandatory to reach the opposite node, and
the opposite value requires a relay. The current three-send/three-receive
schedule is at the message-count floor for this topology.

Tested alternatives:

- `TTDD_SYNC_RING=0`: 169.7 vs 133.5 µs at 256 B; 178.3 vs 151.6 µs at 12 KB
  (dispatch/async send overhead is worse than synchronous inline send)
- allgather p50: 133.1 µs at 256 B; 299.2 µs at 12 KB (FP32), also not better
- spin windows: best p50 123.8 µs vs 127.2 µs default at 12 KB — a few µs only

### Batched two-token payloads

If two tokens' allreduces were concatenated into one call, the inline threshold
(8,832 bytes) is crossed and the transport falls back to bulk/FEC:

| Collective | Single-token p50 | Two-token combined p50 | Two single calls |
|---|---:|---:|---:|
| Attention (FP16 wire) | 127.46 µs | **335.38 µs** | 254.92 µs |
| FFN (FP16 wire) | 131.25 µs | **325.54 µs** | 262.50 µs |

Batching payloads into one call is 24–31% slower. A batched/speculative path
would need a different framing or multi-stream transport to benefit; simply
concatenating allreduces does not help.

## 3. Overlap exposed FFN ring time

The FFN allreduce is on the critical path:

- routed experts and shared FFN complete before it
- MoE finish (norm/up and add) depends on its result
- the next block's residual read/shortcut depends on finish

The only candidate independent work was `normAndUp` after splitting the
combined reduction into routed-latent and shared-hidden reductions. With the
measured components:

- finish / norm-up cost: ~0.208 ms per MoE block
- an extra allreduce call: ~0.196 ms per block

The maximum possible overlap is therefore only `0.208 − 0.196 ≈ 0.012 ms` per
block (~0.34 ms/token), before rounding/quality effects. The prior split
implementation measured fixed-compute improvement but regressed the real
64-token path to 8.25 s; it was reverted. A fresh split is not promising.

The attention ring already overlaps expert background work; the FFN ring has
no similarly independent GPU work in single-stream decode.

## 4. Different parallel layout / speculative / batched execution

- **Replicated attention to eliminate its 40 allreduces** would require full
  attention weights and roughly 4× attention compute per rank; even the
  destructive no-op ceiling with attention ring removed reached only 11.77
  tok/s.
- **Expert/parallel layout changes** still require an allreduce for MoE output
  summation unless every rank computes the full MoE, which is far more compute.
- **Batched allreduce** is measured slower (§2). A batched model would need
  batched attention/MoE kernels and a non-inline transport path; that is a
  separate architecture, not a tuning change.
- **MTP** remains project-dropped; all measured K=1/K=2/K=3 configurations were
  slower than K=0.

## Conclusions

- No collective-count-only or layout-only change tested reaches 12 tok/s.
- The ring is at a ~130 µs fixed protocol floor; FP16 wire is already the best
  existing payload path, and concatenating payloads degrades it.
- The exposed FFN ring cannot be meaningfully hidden behind existing
  single-stream GPU work.
- Reaching 12 requires a **combined** reduction of expert I/O + ring/critical
  path, plus a reduction in fixed compute or a true batched/speculative model
  architecture. The current evidence does not support a small incremental
  change to 12.

## Artifacts

- `TTDD_MISTRAL_SKIP_ATTN_RING=1`, `TTDD_MISTRAL_SKIP_FFN_RING=1`,
  `TTDD_MISTRAL_SKIP_ALL_GATHER=1`: destructive timing diagnostics, default off
- ring phase timing: `TTDD_RING_PHASE_TIMING=1` (benchmark)
- P-core pinning: Mistral runner and `bench-ring` caller
