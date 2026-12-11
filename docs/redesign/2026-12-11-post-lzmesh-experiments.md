# Post-LZMESH experiments — recovered evidence and clean re-tests (2026-12-11)

The 2026-12-09/10 commits shipped without documentation, and the A/B runs that
justified (or refuted) them were left only as node-side logs. This page records
those runs, adds a clean re-test of the one inconclusive candidate, and states
what is kept.

**Method.** All figures are slowest-rank `wall` from the `TP4-FAST` fast-audit
line, `TTDD_FAST_AUDIT=1`, four ranks, `--cache-capacity 3392` (`4,070`
dual-stride slots/node), shared-event sync, and the 12-token canonical prompt
through raw `/v1/completions` with 128 generated tokens. Every arm of the
2026-12-11 sequence produced the identical generated text
(`content_sha256=d4fdc41adade170d6b49f5754f24c257`, 575 chars) and ended with
`0.00M` swap on all four nodes.

## 1. Recovered 2026-12-10 runs (previously undocumented)

### 1.1 Ticket-buffer sync on the cache-flush-fixed path — rejected

Build `39c298d5`, gates `gate-fa7fe46c-ticketsync{0,1}` and
`gate-39c298d5-ticketsync1` exact on all ranks.

| Workload | Pair | Shared event | Ticket buffer | Δ (ticket − event) |
| --- | --- | ---: | ---: | ---: |
| 128 tok | 1 | 89.06 ms/tok | 94.78 | **+5.72** |
| 128 tok | 2 | 88.30 | 95.46 | **+7.16** |
| 512 tok | 1 | 100.20 | 102.44 | **+2.24** |
| 512 tok | 2 | 99.27 | 103.70 | **+4.43** |

Prefill was slower in all four ticket runs as well. The ticket path raises
`gdn` (≈20.1–20.4 vs ≈18.0–18.8), `router` (≈14.5–14.6 vs ≈12.7) and `moeHit`
(≈9.2–9.8 vs ≈7.1–7.5).

**Verdict: rejected.** The `99b971ec` default-on adoption (paired +0.128/+0.041
tok/s) does not reproduce on the reworked and cache-flush-fixed path. Ticket
buffer stays opt-in (`TTDD_TICKET_SYNC=1`); this closes decision **D1**.

Default-config baselines on the same build: 128 tok **88.21 ms/tok (11.34
tok/s)**, 512 tok 97.57 ms/tok (10.25 tok/s).

### 1.2 Causal profiler overhead — below noise

Build `631ab835`, 512-token workload.

| Pair | Uninstrumented | `TTDD_CAUSAL_PROFILE=1` | Δ |
| --- | ---: | ---: | ---: |
| 1 | 94.74 ms/tok | 98.16 | +3.42 |
| 2 | 99.10 | 95.71 | −3.39 |

The control arms differ by 4.36 ms, which exceeds both deltas. Instrumentation
cost is ~9.6–10.5 ns per event over ~2.05 M events, about 0.04 ms/token.

**Verdict: keep as an opt-in diagnostic.** It is not a speed feature and must
not be enabled in qualification runs.

### 1.3 Miss-wave dispatch — rejected

Build `e79eb123` (deployed `b2edbe08…`).

| Series | Pair | Control | `TTDD_MISS_WAVE=1` | Δ |
| --- | --- | ---: | ---: | ---: |
| p4 | 1 | 94.43 ms/tok | 95.53 | +1.10 |
| p4 | 2 | 95.50 | 94.19 | −1.31 |
| p4c (confirmation) | 1 | 88.74 | 90.30 | **+1.56** |

The `p4c` confirmation ran in a healthy state (`gdn≈18.3`) and still lost. Pair 2
of the confirmation never ran — the session ended there.

**Verdict: rejected.** This closes decision **D2** for the wave switch.

## 2. Clean re-test of early miss-layer prefetch — rejected

The `p4` series ran degraded: every `p4` control shows `gdn≈21.5` against
`≈18.0–18.3` elsewhere, and prefill was 200–400 ms slower. Its early-prefetch
"win" therefore could not be trusted. Re-run on 2026-12-11 with build `a7b6bcc8`
(`3825eb50…`) in a healthy state:

| Pair | Order | Control | `TTDD_MISS_EARLY_PF=1` | Δ |
| --- | --- | ---: | ---: | ---: |
| 1 | control first | 89.84 ms/tok | 89.93 | **+0.09** |
| 2 | candidate first | 94.12 ms/tok | 89.72 | −4.40 |

The switch engaged in both candidate runs (`missSched=epf:2757` / `epf:2753`),
output was identical, and swap stayed at zero. The control arms differ by
4.28 ms — far more than the pair-1 delta — and the pair-2 control is the slow
run (`gdn 18.90`, `attnAR 6.89`, `moeAR 11.31` against `18.22/5.94/9.69` and
`18.30/6.07/9.23`).

**Verdict: rejected — no reproducible improvement.** The earlier "both pairs
positive" reading was an artifact of the degraded series. `TTDD_MISS_EARLY_PF`
stays opt-in and off by default.

## 3. Prefill LZMESH as the default — confirmed

`TTDD_EXPERT_LZMESH=0` opts out; the default resolves the sidecars at
`~/Downloads/TTDD/lzmesh/rank<N>` and `~/Downloads/TTDD/lzmesh-raw/rank<N>`.

- Frozen gate with the default: **`[3709, 5513, 4961, 328, 248044]` exact on all
  four ranks**, with both stores active (`[lzmesh rank=0] … store active (24576
  slices …)`).
- Paired on/off at the campaign workload:

| Pair | Order | LZMESH on (default) | LZMESH off | Δ prefill | Δ wall |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | on first | 2,028.48 ms / 89.96 ms/tok | 2,095.99 ms / 90.83 | **−67.5 ms** | **−0.87** |
| 2 | off first | 1,996.03 ms / 89.88 ms/tok | 2,066.85 ms / 93.64 | **−70.8 ms** | **−3.76** |

On wins both pairs on prefill and on decode wall, with identical output and zero
swap. The effect is small here because a 12-token prompt is dominated by fixed
prefill cost; the documented −9.5 % to −9.7 % TTFT was measured on the 512-token
chapter prompt.

## 4. Current baseline on the deployed binary

Default configuration on `3825eb50…`: **89.84–89.96 ms/tok (11.12–11.13 tok/s)**
across the four healthy default arms. The qualified 11.31–11.37 tok/s figure
comes from earlier binaries; the difference is inside the campaign's run-to-run
band, but the current binary has not been separately qualified at 32K.

## 5. What is kept

| Item | State |
| --- | --- |
| Prefill-only LZMESH | **default-on**, opt-out with `TTDD_EXPERT_LZMESH=0` |
| Shared-event GPU sync | **default**; ticket buffer stays opt-in (measured slower) |
| AGX multi-core cache-flush fix (`39c298d5`) | kept — correctness, red/green regression |
| Causal profiler (`TTDD_CAUSAL_PROFILE=1`) | kept as an opt-in diagnostic |
| `TTDD_MISS_WAVE` / `TTDD_MISS_EARLY_PF` | code kept, **off by default**, both rejected |

## 6. Still open

- `tools/replay_cache_policies.py` has never been run. The 4-rank `.routes.bin`
  traces it needs now exist (`benchmark-results/causal-512-p1` and `-p2` on the
  nodes), so decision **D3** is unblocked.
- The deployed binary has not been re-qualified at 32K, and the 12 tok/s target
  remains open.
- Control-arm variance of ~4 ms/token means single arms are not evidence; keep
  using interleaved pairs.
