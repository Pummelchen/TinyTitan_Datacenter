# TB4Net fixed-source saturation verification — 2026-12-07

## Scope

Current `main` was built and deployed to all four nodes without overwriting the production executable. The tested `ttdd` binary is `bin/ttdd-tb4fix-92fba6f7`, SHA-256 `04077be9596bae6c3b56d846c4f78fae833a1171f91d08ff0c1f5d35f2d2ef56`.

The tests exercise the committed inline ordering/queue fix, ARP-expiry route validation, Swift receive queue, and standalone C/Swift streaming probes. No production inference was run.

## Results

| Implementation / phase | Directed link results | Integrity | Recovery events |
| --- | --- | --- | --- |
| C, 1 MiB inline small messages | 8/8 pass | Exact matching SHA-256 on every sender/receiver pair | 2,416 retransmits, concentrated at forward link 0 (1,968) plus 64 on most other links; 0 malformed/wrong-transfer |
| Swift, 1 MiB inline small messages | 8/8 pass | Exact matching SHA-256 on every pair | 0 retries |
| C, 1 GiB per link, forward + reverse | 8/8 pass | Exact matching SHA-256 for all 1 GiB streams | 0 retransmits, 0 FEC, 0 malformed, 0 wrong-transfer |
| Swift, 1 GiB per link, forward + reverse | 8/8 pass | Exact matching SHA-256 for all 1 GiB streams | 150 recovered retries total; 0 failures |

The 1 GiB source SHA-256 is `49bc20df15e412a64472421e13fe86ff1c5165e18b2afccf160d4dc19fe68a14`. Each directed link transferred exactly `1,073,741,824` bytes. C used 16,384 chunks per stream; Swift used 134,218 stop-and-wait chunks per stream.

Evidence directories:

- `benchmark-results/tb4net-saturation-c-small-20261207-212549`
- `benchmark-results/tb4net-saturation-swift-small-20261207-212638`
- `benchmark-results/tb4net-saturation-c-stream-20261207-212735`
- `benchmark-results/tb4net-saturation-swift-stream-20261207-212825`

## Separate ring-benchmark result

The binary documented above passes `tb4-check` on all four ranks, including node3 after ARP expiry. At that earlier revision, a 100-round `bench-ring` timed out on all four ranks. The successful sender/receiver saturation paths did not prove that benchmark path correct.

The subsequent reliability change adds explicit inline DONE barriers and a synchronized duplex probe. Its 100-round four-rank benchmark completes exactly with zero errors and zero retransmissions. See [`2026-12-07-tb4net-verification.md`](2026-12-07-tb4net-verification.md) for the current ring gate and artifact identity.

## Readiness-based current rerun

The Swift receiver now reports `status=ready` only after BPF open, and the
saturation runner waits for all four receiver markers instead of sleeping for one
second. A preceding attempt failed transfer 1 on forward link 3 and exposed that
launch race; the complete rerun then passed all eight directed 1 GiB streams with
matching SHA-256 and 132 recovered sender retries. The current C rerun also passed
all eight streams with zero retransmits, FEC, malformed packets, or wrong
transfers. Current artifact identities and the complete ring matrix are in
[`2026-12-07-tb4net-verification.md`](2026-12-07-tb4net-verification.md).

## Verdict

The C and Swift **data-transfer paths are functional, correct, and able to sustain the full 1 GiB bidirectional ring test**. The historical C small-message run used 2,416 retransmits and Swift's historical 1 GiB run recovered through 150 retries without corrupting output. Those recovery counts remain properties of the earlier artifacts, not a claim that every implementation and workload is recovery-free. The current bounded-window C ring result and startup gate are recorded separately in the main verification report.
