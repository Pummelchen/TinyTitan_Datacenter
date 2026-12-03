# Traced run outcome (12:20 UTC) — no deadlock; first post-fix steady-state numbers

All four ranks COMPLETED (trace-rank*.json on every node, run time ~2 min):
- decode 1.886 tok/s (12 tokens, warmup 0, 256-token context) — identical across ranks
- prefill 77.5 s for 256 tokens (~3.3 tok/s), decode 5.8 s
- peak footprint ~4,040 MiB/node; swap only node3's pre-existing 85.7 MB
- generated sequence identical on all ranks [5513, 6, 220, 220, ...] (different prompt than the frozen gate, determinism holds)

Conclusion: batched long-prefill WORKS on the fixed binary. The earlier
"deadlocks" (mtpwarm-1796297576, ledger-ledgerrun1) both followed hard-killed
rings — consistent with the reconnect-resets-seq hazard (DistributedCoordinated
Transport.current() after abort): stale ring state, not a collective-protocol
defect. Prevention: never pkill mid-collective; let watchdogs complete, and
verify ring health (gate script pre-flight) before batched runs.

TODO next turns: proper 64-token ledger rerun (now expected to finish in
~3-4 min), MTP acceptance rerun with kill-hygiene, 32K parity, then the
tok/s optimization program (prefill 77.5 s and 1.886 tok/s both far from the
20 tok/s target — decode per-token cost is the primary gap).
