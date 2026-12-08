# TB4Net stall and recovery qualification — 2026-12-08

## Scope

`main` `7b828404` fixes the C99 production transport after the read-only audit.
Swift remains diagnostic-only. No Vendor, model-tolerance, TCP/UDP-fallback, or
production executable changes were made.

Tested artifacts:

| Artifact | SHA-256 |
| --- | --- |
| `ttdd` | `d712948813ccd7d215b9f0d285f4758ac05e928179f9384d49bdc20d92c32b5c` |
| `tb4net-layer-probe` | `cae2ba15dafbdac5b43fc1bc295a7a08ada61d1fefde498695d4844f88151917` |
| `tb4net-saturation` | `285e3316a7498e2e2444f1a4d49d4ca1883fc4df98e445168108a396c193ae66` |

## Changes

- This stall-recovery revision initially set default BPF spinning to zero instead
  of 2,500 µs. A subsequent paired production A/B reinstated 2,500 µs as the
  default after it reduced both ring phases on every pair; explicit spinning still
  services inline retry timers and `TTDD_BPF_SPIN_US=0` disables it.
- Split two-hop relays schedule each half behind its own first-hop serial send
  queue. The slower opposite first hop no longer blocks the earlier relay.
- NACK replay write failures become terminal status with the original errno
  transferred to the caller thread.
- Windowed transfers issue indexed FIN immediately after DATA and skip the
  impossible full-message DONE spin. Small transfers retain the 300 µs DONE spin
  and issue FIN immediately only if DONE is still absent.
- Every eager FIN rechecks terminal status and DONE under the channel mutex. A
  deterministic delayed-DONE/FIN test proves that a redundant failing write is
  suppressed after successful completion.
- C and Swift saturation receivers report readiness only after channel/BPF open;
  the runner no longer relies on a one-second sleep.

The proposed stale-sender START restart was deliberately rejected: every valid
FIN refreshes `inbound.last_activity_us`, so an active sender prevents the
partial-inbound expiry described in the audit. Existing abandoned-transfer expiry
and original deadlines remain unchanged.

## Unit and focused regression evidence

On node4:

- TB4NetTests: **55 executed, 2 skipped, 0 failures**.
- TB4NetSwiftTests: **23/23**.
- TransportTests: **22/22 in default FP16 and 22/22 with `TTDD_RING_FP32=1`**.

New tests at this revision covered zero default spin, independent delayed relay,
exact 33-packet window FIN delay below 500 µs, small dropped-DONE recovery below 1 ms,
replay-only `EADDRINUSE`, and the deterministic DONE-before-eager-FIN boundary.
The relay test failed before implementation because relay transmission followed
the delayed opposite first hop; it passes with independent scheduling.

Independent review found no remaining Critical issue. Its eager-FIN/DONE race was
fixed and retested before publication. The only deferred review item is additional
mock-only inverse-delay and nested failure coverage; physical gates below exercise
both directions and all four ranks.

## Exact physical matrix

Every entry completed on all four ranks with exact output, zero protocol errors,
zero retransmits, and zero FEC recovery:

| Payload / gate | Rounds / runs | Recovery |
| --- | ---: | --- |
| 8 B | 200 | 0 |
| 64 B | 200 | 0 |
| 1,280 B | 120 | 0 |
| 8,800 B | 80 | 0 |
| 8,804 B | 80 | 0 |
| 10,240 B pre/post | 200 each | 0 |
| 65,536 B | 80 | 0 |
| 1 MiB | 40 | 0 |
| 4 MiB | 16 | 0 |
| 10,240 B repeated case | 100 | 0 |
| Synchronized duplex starts | 100 | 0 |
| Controlled fresh production starts | 70 | 0; 0 SSH retries |

C streaming delivered 1 GiB over all eight directed links, forward and reverse,
with matching sender/receiver SHA-256, zero retransmits, zero FEC, and zero
malformed/wrong-transfer packets. The digest remained
`49bc20df15e412a64472421e13fe86ff1c5165e18b2afccf160d4dc19fe68a14`.

Immediate FIN scheduling reduced large-message p50 to approximately **6.2–6.6 ms
at 1 MiB** and **23.8–26.7 ms at 4 MiB**, versus roughly 15 ms and 62 ms before
that change, without retransmissions.

## Clean old/new latency comparison

The old executable was `04077be9…`; the new executable was `d7129488…`. Every
arm produced exact output with zero recovery. Arms alternated order over six
pairs. Values are new−old mean rank p50 deltas.

| Wire mode | Pair | Reduce delta | Gather delta |
| --- | ---: | ---: | ---: |
| Default FP16 | 1 | −9.854 µs | −50.406 µs |
| Default FP16 | 2 | −14.657 µs | −41.281 µs |
| Default FP16 | 3 | −15.063 µs | −63.875 µs |
| Default FP16 | 4 | −15.865 µs | −52.208 µs |
| Default FP16 | 5 | −17.751 µs | −32.094 µs |
| Default FP16 | 6 | −6.042 µs | −38.875 µs |
| **Default FP16 mean** |  | **−13.205 µs** | **−46.457 µs** |
| FP32 | 1 | −49.000 µs | −46.719 µs |
| FP32 | 2 | −41.073 µs | −29.042 µs |
| FP32 | 3 | −48.052 µs | −36.115 µs |
| FP32 | 4 | −55.208 µs | −48.729 µs |
| FP32 | 5 | −51.917 µs | −52.562 µs |
| FP32 | 6 | −42.375 µs | −47.312 µs |
| **FP32 mean** |  | **−47.937 µs** | **−43.413 µs** |

Default all-reduce uses FP16 inline frames; FP32 mode explicitly exercises the
two-packet bulk path. No P-core pinning change was adopted. Piggybacked inline
ACKs were not adopted because their earlier experiment introduced startup retries.

## Production K=0 ledgers

Two old/new production pairs used the existing 64-token warm-prompt ledger and
2,880 cache slots. Every rank completed its measurement window with identical
`[5513, 12, 4394, 103510, 170648, 12667]` output prefixes, zero swap, and
4,316–4,322 MiB physical footprint.

| Pair / order | Old tok/s | New tok/s | New−old |
| --- | ---: | ---: | ---: |
| 1: old, new | 10.124 | 10.236 | +0.112 |
| 2: new, old | 10.876 | 10.179 | −0.697 |

The paired mean is −0.2925 tok/s and the direction reverses. **No production
throughput improvement is claimed.** The synthetic latency win does not prove a
model-level win; a larger fresh batch would be needed before making that claim.

Raw logs are under `benchmark-results/verify-tb4net-reliability-*`,
`benchmark-results/tb4net-saturation-c-stream-20261208-010428`, and
`benchmark-results/ledger-reviewed-{old,new}-p{1,2}-rank*` on the nodes.
