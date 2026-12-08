# TB4Net stall and recovery design

## Intent

Reduce C99 raw-L2 latency and eliminate avoidable timeout/error tails without changing exact TTDD model results. Swift remains diagnostic-only.

## Decisions

- Make the receiver's default BPF spin interval zero. Retain `TTDD_BPF_SPIN_US` as an opt-in diagnostic and service inline retry timers during any explicitly enabled spin.
- Replace the split two-hop barrier with independent per-direction relay scheduling. Each half is queued behind that direction's first-hop bulk send, preserving channel serialization and buffer lifetime, but does not wait for the opposite direction.
- Retain inbound expiry without adding a START restart state machine. Every FIN refreshes `inbound.last_activity_us`, so an active sender continually refreshes partial inbound state; expiry applies to abandoned transfers. A process paused beyond its overall deadline cannot be made reliable by extending that deadline.
- Propagate replay-write failures through the channel's terminal status so the caller receives the original I/O error promptly.
- For large messages, emit the indexed FIN immediately after each window. For small messages, emit FIN after the existing 300 µs DONE spin only when DONE is still absent. Clean small transfers keep their existing normal path.
- Keep P-core pinning and reject delayed/piggybacked ACK adoption. No TCP/UDP fallback, Vendor edits, model tolerance changes, or Swift production work.

## Alternatives

- Leaving spin enabled was rejected by repeated paired latency measurements.
- A full transport rewrite or new protocol is unnecessary; the existing FIFO, CRC, SHA-256, DONE, and bounded-window contracts remain.
- Sending all split traffic directly without the serial send queues was rejected because an inline transfer must not overtake an active bulk transfer on the same channel.
- Merely extending deadlines is not a fix; all recovery retains the original overall deadline and close cancellation.

## Verification

Use red/green loopback and delayed-mock regressions, followed by the exact four-node payload/startup/streaming matrix. Compare old/new 10 KiB latency with interleaved pairs and run a paired production K=0 ledger if the transport candidate is adopted. Zero swap and no process/BPF leaks remain mandatory.
