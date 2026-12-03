# Four-node qualification, 2026-12-02

> **Current status:** M0–M4 are complete under their Phase A gates. The current fixed-main K=0 ledger (`a65d519f`, 256-token prompt) measures **2.392 warmup-excluded decode tok/s** at **4,070 MiB/node** with zero swap and a complete 47-step window; unsharded reference and distributed execution match **5/5 tokens through EOS**. Live four-rank checkpoint/resume also passes. The sustained 32K ≥20 tok/s release gate remains open in M5. The 2.789 tok/s / 3,391 MiB result and regression runs below are historical evidence, not current failures. Read [current status](2026-12-02-current-status.md).

## Startup and short greedy decode

A candidate built from `f6299a60` with the four-manifest startup exchange passed package loading and completed a physical 48-layer run over TB4Net. The executable on all four M2 nodes had SHA-256 `cc3bbf3cfe35bf59840776306dc36ac741df5fdd574cc0a43882de5fb369ff9a`. Each node had its own base package and started at the login window. All four ring addresses responded from each node. Fans were in manual mode with a 4,000 rpm target, and Wi-Fi and Tailscale were available.

Each rank ran `ttdd run --rank R --prompt-tokens 100 --max-tokens 12 --cache-capacity 1536 --timeout 120` with its corresponding zero-based rank. All ranks emitted **3709, 1, 248046**. The second token differs from the frozen TT smoke reference **5513**. EOS ended the run after two timed decode steps.

| Rank | Prefill (s) | Decode (s) | Decode (tokens/s) | Sampled peak physical footprint (bytes) | End-of-run system swap used (bytes) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.788 | 1.169 | 1.711 | 3,544,648,656 | 163,381,248 |
| 1 | 3.775 | 1.169 | 1.711 | 3,547,450,296 | 158,400,512 |
| 2 | 3.512 | 1.169 | 1.711 | 3,550,055,376 | 132,644,864 |
| 3 | 3.775 | 1.169 | 1.711 | 3,548,433,336 | 155,844,608 |

The candidate sampled physical footprint at step boundaries. Swap was already in use before launch. The reference mismatch, short context, early EOS and nonzero swap leave the correctness, memory and sustained-throughput qualification gates open. The acceptance ceiling is 4,294,967,296 bytes per node.

## Four-manifest validation

Startup exchanges each locally verified manifest in bounded TB4Net frames, checks the sending rank, and validates all four manifests together before creating the distributed backend. A validation error after connection enters coordinated abort. Each declared replica must match its owner, and an extra copy on a rank the owner did not declare fails validation. The package test bundle passed all 22 tests on node1, including the undeclared-copy regression.

## Precision boundaries in fused kernels

The node2 runtime suite found a mismatch against the independent HC input oracle. The fused graph fed the FP32 grouped norm directly into the next projection. TTDD now rounds at the original FP16 boundaries for HC normalization and residual injection, and for fused GDN convolution input, convolution output and gate input. The standalone FP32 normalization and convolution entry points retain their previous defaults. On node4, the exact HC oracle, the fused-layer loopback and all four distributed attention tests passed (six tests total). Physical token parity remains a separate gate.
