# TB4Net four-node qualification — 2026-12-01

## Configuration and identity

- Four Mac mini M2 nodes, native arm64 release candidate built with Swift `-O -target-cpu apple-m2` and C/C++ `-O2 -mcpu=apple-m2`.
- Sweep candidate SHA-256: `b255f1bfbeb5c5491ec4b8a38f60130e79ee7e10c194c606871a103f11128f7e` on every node. The subsequent reporting-only candidate is `6d4bb5a0363e53d774efaffa3c0ddbb8179c8c4b348d58dbf5b443b60fe185e2`; its final idle sweep follows the Runtime test job.
- TTDD `bench-ring`, production `/30` Thunderbolt topology, MTU 9000, 3 warmup + 20 measured rounds per collective per payload size.
- SSH over Wi-Fi is control-plane only. Each node passed `tb4-check`; `en1` remained the default route. No model workload ran.

## Correctness

Every all-reduce result was compared to the canonical fixed-order FP32 result bit-for-bit. Every all-gather result was compared byte-for-byte in rank order. All four ranks passed at 8 B, 1,280 B, 10 KiB, and 1 MiB. Across every run and link: **0 reported errors, 0 retransmissions, 0 FEC recoveries**. These are clean-link results, not an induced-loss measurement.

Node1's deployed test bundle passed 20 TB4Net behavioral tests. After throughput coverage was added, node2 passed all 21 current behavioral tests, including induced data/parity loss, selective retransmission, FEC recovery, duplicates/reordering, malformed/truncated packets, wrong identity, abandoned-transfer recovery, bounded close under input, exact throughput arithmetic, and the real four-rank loopback benchmark. Source-inventory checks are build-time checks and were not part of the source-free node bundle execution.

## Measured latency

Values are microseconds across the four nodes. Range columns show the lowest/highest node p50 and the highest node p99.

| Payload | All-reduce p50 range | All-reduce max p99 | All-gather p50 range | All-gather max p99 |
| ---: | ---: | ---: | ---: | ---: |
| 8 B | 1,428–1,471 | 1,920 | 1,385–1,449 | 2,174 |
| 1,280 B | 1,441–1,549 | 2,598 | 1,453–1,577 | 2,171 |
| 10 KiB | 1,765–1,908 | 2,940 | 1,715–1,790 | 2,604 |
| 1 MiB | 6,745–7,200 | 8,780 | 6,635–6,880 | 8,439 |

The first corrected 10 KiB run and the subsequent sweep are separate measurements; only the sweep's uniform candidate/configuration is tabulated above. Raw per-rank JSON remains in each node's `Downloads/TTDD/benchmark-results/`; MacBook copies are gitignored under `benchmark-results/`.

## Final attested idle runs

The final runs used official binary `a3f1b21c549e7fc8881579d50dc67f4ba18834334281bcef8051ddc614220db9`, built from transport/benchmark commit `1fae3777`; the deployed script matched that commit. The enclosing checkout later gained unrelated numerical/observation edits, but the transport/benchmark scope was unchanged and the attested binary was identical. All ranks again passed exact output checks with zero errors/retransmissions/FEC recovery.

| Payload | Operation | p50 range (µs) | Max p99 (µs) | Payload/time MB/s range |
| --- | --- | ---: | ---: | ---: |
| 10 KiB | all-reduce | 1,705.625–1,904.917 | 2,570.416 | 5.461–5.699 |
| 10 KiB | all-gather | 1,577.750–1,702.083 | 2,548.917 | 5.742–5.941 |
| 1 MiB | all-reduce | 6,486.375–6,844.375 | 8,365.291 | 151.844–155.136 |
| 1 MiB | all-gather | 6,411.875–6,551.250 | 8,115.458 | 155.486–158.407 |

Throughput is payload bytes divided by measured time, not aggregate wire traffic. Raw final logs and SHA-256 identities are retained under gitignored `benchmark-results/final-10240*` and `final-1048576*`. Before and after, the complete ring replied, the default route remained `en1`, fans were healthy, and no TTDD/test process remained.

## Interpretation and remaining gates

TB4Net is functional on the physical ring, but the measurements show substantial fixed per-message latency and do not establish saturation of TB4 bandwidth. The current adapter uses a correctness-first message path; adapter-level scheduling and multi-lane utilization are future measured optimization work without changing the vendored core.

Node-side bundles passed Core 13, Metal 25 (2 skipped), Package 22, Packer 68 (2 skipped), and Transport 15. Runtime's initial node run passed all 150 noncapture cases; after the test-only explicit `TTDD_TEST_ROOT` portability correction, all 23 capture cases passed in a fresh contained node1 run. Current TB4Net behavioral coverage is 21/21 on node2. These are separately recorded bundle runs, not a single current full-suite invocation. Real distributed model parity, 32K memory, and decode tok/s remain unmeasured; no 10+ tok/s claim is made.
