# Direct node-to-node transfer benchmarks — 2026-12-01

## Method

Each successful test transferred 1,073,741,824 bytes of noncompressible data from one node directly to another using rsync or SFTP. Tests ran serially, one directed pair at a time. The driver is `benchmark/direct_transfer_bench.py`; raw results are in `benchmark/results/2026-12-01/transfers/`. Values below are single runs, not statistically qualified performance ceilings.

## Direct-link results

| Direction | rsync MiB/s | rsync Gbit/s | SFTP MiB/s | SFTP Gbit/s |
| --- | ---: | ---: | ---: | ---: |
| node1 → node4 | 162.31 | 1.362 | 174.91 | 1.467 |
| node4 → node1 | 136.23 | 1.143 | 155.16 | 1.302 |
| node1 → node2 | 164.64 | 1.381 | 167.95 | 1.409 |
| node2 → node1 | 34.45 | 0.289 | 169.91 | 1.425 |
| node4 → node3 | 142.16 | 1.193 | 166.18 | 1.394 |
| node2 → node3 | Not measured | — | Not measured | — |
| node3 → node2 | Not measured | — | Not measured | — |
| node3 → node4 | Not measured | — | Not measured | — |

The low node2→node1 rsync result is a finding, not a typo; SFTP on the same direction was much faster. It requires a repeated interleaved A/B run before attribution. All direct-link tests above used the explicit point-to-point MTU-9000 addresses, not Tailscale or a hostname-selected interface.

## Failed ring-address probes

The initial rsync/SFTP tests using the aggregate ring addresses failed during SSH banner exchange. This is not a successful bandwidth result. Subsequent direct-link SSH tests succeeded, and live `tb4-check` validation passed on all four ranks.

## Hostname-selected comparison

The early hostname tests produced 32–37 MiB/s, but hostname/mDNS interface selection was not deterministic enough for production. One inspected connection selected an IPv6 link-local USB Ethernet interface. TTDD therefore must not use hostname selection for model traffic.

## Interpretation and remaining work

The theoretical TB4 interface maximum is 40 Gbit/s. These single-stream encrypted SSH transfers are far below that, but they do not establish the physical limit. SSH encryption, single-thread processing, buffering, storage reads/writes, and implementation overhead remain possible bottlenecks. Complete the remaining directions and repeat anomalous pairs with interleaved baselines before optimizing. Do not run benchmarks concurrently with the full Swift correctness suite.
