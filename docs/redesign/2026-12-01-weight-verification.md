# Four-node weight transfer and corruption verification — 2026-12-01

## Result

All four nodes hold their complete base package and BF16 MTP overlay. Direct source/destination SHA-256 comparison passed for every file on every node. This proves byte integrity, not model correctness or execution readiness.

| Node | Base files matched | Base bytes | Overlay files matched | Overlay bytes |
| --- | ---: | ---: | ---: | ---: |
| node1 | 8/8 | 44,784,885,560 | 4/4 | 5,214,447,349 |
| node2 | 8/8 | 44,785,008,859 | 4/4 | 5,214,447,349 |
| node3 | 8/8 after targeted repair | 44,785,047,711 | 4/4 | 5,214,447,349 |
| node4 | 8/8 | 44,785,164,655 | 4/4 | 5,214,447,349 |

The MacBook's strict `PackageLoader` verification also passed for the complete four-rank base cluster and all four overlays before node deployment. The overlays bind to the common base identity and contain no base payload entries. All 31 original BF16 MTP tensors passed exact range equality checks. `phaseB2Ready` remains false.

## Detected and repaired corruption

Node3's first full routed-expert comparison failed even though its prefix had matched. Sixteen-MiB chunk comparison isolated exactly one mismatch at chunk index 689. That range was recopied from the verified MacBook source, its chunk hash matched, and the subsequent complete eight-file comparison passed. No corruption was found in the other base packages or node1's overlay after their full comparisons. Node2/node4 and node3 overlays subsequently passed full comparison after their completed transfers.

## Transfer and access evidence

- The deployed M2 arm64 `ttdd` used for verification has SHA-256 `df078ea5fd157a0d3461d5731da210682940aceddcec4f3254aea937ce9c76d1`.
- `rsync` and `sftp` are present on every node.
- All 12 directed hostname-based SSH pairs authenticated using only each node's existing private key and distributed public keys. No private key was read or copied.
- Host public keys are stored under each node's `~/Downloads/TTDD/config/known_hosts`; no global SSH configuration was changed.
- Wi-Fi remained the management path and `en1` remained the default route. Direct-link addressing was validated separately by `tb4-check` on all four ranks.
- No Tailscale path or credentials are included in this report.

## Remaining gates

These hashes do not prove model output correctness, functional execution, ANE placement, memory ceilings, or throughput. Full TTDD regression verification for the newly added TB4 discovery code is running separately. The milestone sequence continues only after that suite and review pass.
