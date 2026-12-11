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

Re-run on the final binary `fa5d4627…` (Phase 5 build, gate exact on all ranks):

| Pair | Order | Control | `TTDD_MISS_WAVE=1` | Δ |
| --- | --- | ---: | ---: | ---: |
| 1 | control first | 89.95 ms/tok | 95.16 | **+5.21** |
| 2 | candidate first | 90.46 | 89.92 | −0.54 |

Still mixed, and the candidate arms themselves swing by 5.2 ms — the switch adds
variance rather than speed.

## 2. Clean re-test of early miss-layer prefetch — rejected

The `p4` series ran degraded: every `p4` control shows `gdn≈21.5` against
`≈18.0–18.3` elsewhere, and prefill was 200–400 ms slower. **The cause was node1
running an auto-login GUI session** (`console=node1`, Finder and Dock active)
while node2–node4 were GUI-less; that shifted the cluster baseline from ~88.2 to
94.4–96.5 ms/tok and added swap pressure on node1. The previous session removed
`autoLoginUser` and rebooted node1 into login-window mode before launching the
clean batch, which is why the 2026-12-11 re-tests below ran on a healthy cluster.
Its early-prefetch "win" therefore could not be trusted. Re-run on 2026-12-11 with build `a7b6bcc8`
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

Class B (512-token sustained, chat path, output `bfb0e2c2…`) on the final binary:

| Pair | Order | Control | `TTDD_MISS_EARLY_PF=1` | Δ |
| --- | --- | ---: | ---: | ---: |
| 1 | control first | 97.17 ms/tok | 97.06 | −0.11 |
| 2 | candidate first | 96.39 | 96.21 | −0.18 |

Both pairs are marginally better but by 0.1–0.2 % against a 0.78 ms control
spread, so the rejection holds at the sustained workload too.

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

## 6. Offline analyses on the captured 4-rank trace

Both tools had never been run. The `causal-512-p1` capture (511 tokens, 2,050,134
events/rank, 0 dropped) was copied from all four ranks and analysed on 2026-12-11.

### 6.1 Cache-policy replay — decision D3 closed, no change

`tools/replay_cache_policies.py` replays one canonical `.routes.bin` (routing is
replicated, so a single rank's file is the canonical trace) against all four rank
caches. Measured window 383 tokens after a 128-token warmup:

| Policy | misses/tok | critical-path MiB/tok | partial-residency slots |
| --- | ---: | ---: | ---: |
| 1 current independent dual LRU + LFU shield | 87.85 | 66.03 | 435 |
| 2 independent dual pure LRU | 87.90 | 66.06 | 423 |
| 3 rotation 4-pool synchronized | 87.90 | **65.73** | **0** |
| 5 cluster-wide cost-aware dual | 87.85 | 66.03 | 438 |
| 6 layer-partitioned 4-pool | 90.25 | 67.36 | 0 |

Every policy is within 0.15 % on misses/token except the layer-partitioned one,
which is 2.7 % worse. The rotation-class policies remove partial residency
entirely and trim the critical path by 0.45 % — far below the ~4 ms/token
run-to-run band. **Verdict: keep the current production policy.**

### 6.2 Causal critical path — where the 98.16 ms/token goes

Rank 0, per token, clock closure error −0.6 µs:

| Component | ms/token |
| --- | ---: |
| GPU busy | 48.78 |
| Unhidden NVMe wait | 16.01 |
| CPU submit and scheduling gap | 15.14 |
| Collective arrival skew | 10.62 |
| Post-ready transport and reduction | 7.15 |
| CPU explicit work | 0.47 |

GPU breakdown: attention GDN/QSA 21.92, MoE hit 10.43, router and shared 9.79,
speculative router 3.03, LM head 1.98, MoE missing reduce 1.26, PLE 0.43.

Two results explain earlier verdicts:

- **Phase 4's recoverable ceiling is 2.54 ms/token**, which is why the miss-wave
  and early-prefetch switches could not show a win.
- **Partial residency is only 0.35 %** (848 of 245,280 slots; the hit mask only
  takes the patterns `0000`, `0101`, `1010`, `1111`), so synchronising residency
  cannot buy meaningful critical-path time.

New lead: of 44,682 scheduled speculative reads, **15,642 (35 %) were evicted
unused**, against 21,088 consumed with zero wait and 7,931 claimed in flight.

## 7. Phase 5 — non-finite all-reduce forwarding

The two long-red executor tests shared one defect. `reduceBufferInPlace` and
`reduce` never mapped the transport's `allReduceFP32.nonFinite` failure to
`nonFiniteOutput`, so a rank-divergent overflow surfaced as a generic
`stageFailed` instead of the coordinated failure the trace contract requires.
Both paths now map it exactly like the fast-path call sites.

The second failure was environmental: the ring defaults to an **FP16 wire**, so
the loopback test's `1e20` partials overflow to Inf before reduction. The
transport now takes an explicit `forceFP32Wire` option (production behaviour
unchanged) and the two loopback tests use it.

`DistributedLayerExecutorTests` is **15/15 green on node1** after the fix.

## 8. Still open

- The deployed binary has not been re-qualified at 32K, and the 12 tok/s target
  remains open.
- Control-arm variance of ~4 ms/token means single arms are not evidence; keep
  using interleaved pairs.
- The "QSA short-context `[Q | K | V | ik | iq]` layout" idea from the previous
  session's audit has no specification in the repository, so it was not
  implemented.
