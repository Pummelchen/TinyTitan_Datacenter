# TB4Net Stall and Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove measured C99 raw-L2 stalls and make partial-transfer and replay failures recover or fail promptly without changing exact TTDD outputs.

**Architecture:** Retain the existing C99 channel and raw-L2 protocol. Disable default receiver spinning, pipeline split relay directions independently behind their existing serial send queues, restart stale bulk transfers with START/current-window replay, propagate replay errors, and issue FIN at the first evidence that DONE is absent.

**Tech Stack:** Swift 6.4, C99/Darwin BPF, XCTest, existing four M2 nodes.

**Spec:** `docs/superpowers/specs/2026-12-08-tb4net-stall-recovery-design.md`

## Global Constraints

- Build on MacBook; execute tests and benchmarks only on node1–node4 under `~/Downloads/TTDD`.
- Production is C99 raw L2 only; Swift is diagnostic-only. No TCP/UDP fallback or Vendor edits.
- Preserve exact payloads and model output, zero swap, original deadlines, and close cancellation.
- Do not add a steady-state inline flush or change the clean small-message wire format.
- Commit completed work directly to `main`, then update the wiki tracker and News.

## Review Focus

- A relay half must not overtake the active first-hop bulk transfer on the same channel; `testSplitRelayDoesNotWaitForSlowerFirstHopDirection` pins ordering and overlap.
- Abandoned inbound state must expire while active senders refresh it with FIN; existing `testAbandonedInboundTransferExpiresAndLaterValidSendSucceeds` pins the cleanup behavior, and no speculative restart is added.
- Replay errors originate on the receiver thread; `testReplayWriteFailureReturnsOriginalError` requires the original errno on the caller thread.
- Clean small transfers must not pay an extra FIN; existing latency tests and the physical paired matrix cover this.
- Explicit nonzero BPF spin must still service retries; `testDefaultReceiverSpinIsDisabled` pins the default and the physical spin-enabled duplex run covers opt-in behavior.

---

### Task 1: Disable default spin and service opt-in spin timers

**Files:**
- Modify `Sources/TB4NetC/TB4NetMessageChannel.c`
- Modify `Sources/TB4NetC/include/TB4NetMessageChannel.h`
- Test `Tests/TB4NetTests/TB4NetMessageChannelTests.swift`

**Interfaces:**
- Produces: `uint64_t wt_tb4_message_channel_bpf_spin_us(const wt_tb4_message_channel_t *)`.

- [ ] Write `testDefaultReceiverSpinIsDisabled`, opening a channel and asserting the configured interval is zero before the implementation changes.
- [ ] Build the test bundle on MacBook, deploy to node4, and verify the test fails against the 2,500 µs default.
- [ ] Add the getter, change the default to zero, and call `wt_service_receiver_timers(channel, 0)` during the existing 16-iteration clock check inside an explicitly enabled spin loop.
- [ ] Rebuild/deploy and verify the focused test plus the complete TB4Net suite pass on node4.

### Task 2: Pipeline split relay directions independently

**Files:**
- Modify `Sources/Transport/RingTransport.swift`
- Test `Tests/TransportTests/TwoHopRelayTests.swift`

**Interfaces:**
- Consumes: existing `sockNext`, `sockPrev`, `qSendNext`, `qSendPrev`, `qRecvNext`, `bPrev`, `bNext`, `bOpp`.
- Produces: no public API change.

- [ ] Add a delayed hop-zero receive to `RelayPeer`, with hop-zero completion and hop-one send timestamps. Write `testSplitRelayDoesNotWaitForSlowerFirstHopDirection`, requiring the previous-derived next relay to be queued before the delayed next first hop completes.
- [ ] Build/deploy TransportTests on node4 and verify the new test fails because `grp.wait()` currently precedes both relays.
- [ ] Implement a split-specific bidirectional exchange: after each first-hop receive, enqueue that direction's half behind the corresponding serial send queue; receive second-hop frames independently into the correct `bOpp` half. Keep the existing full-output verification.
- [ ] Verify the new test and all TransportTests in FP16 and FP32 modes pass on node4.

### Task 3: Preserve active inbound state and propagate replay errors

**Files:**
- Modify `Sources/TB4NetC/TB4NetMessageChannel.c`
- Modify `Sources/TB4NetC/include/TB4NetMessageChannel.h`
- Modify `Sources/TB4Net/TB4NetFrameChannel.swift`
- Test `Tests/TB4NetTests/TB4NetMessageChannelTests.swift`

**Interfaces:**
- Produces test fault `sendErrorReplay = 16` and terminal replay error propagation; no public transport API changes.

- [ ] Add `testReplayWriteFailureReturnsOriginalError`: force selective replay and replay-only `EADDRINUSE`, requiring `.ioFailed(EADDRINUSE)` within one second. Retain the existing abandoned-inbound expiry test; FIN activity makes the proposed active-sender expiry race unreachable.
- [ ] Verify the replay test fails before implementation (unsupported fault).
- [ ] Implement replay-only failure injection, convert replay-write failures to terminal status, and preserve errno for the caller.
- [ ] Verify the focused tests and complete TB4Net suite pass on node4.

### Task 4: Remove avoidable FIN delays and expose their timing

**Files:**
- Modify `Sources/TB4NetC/TB4NetMessageChannel.c`
- Modify `Sources/TB4NetC/include/TB4NetMessageChannel.h`
- Modify `Sources/TB4Net/TB4NetFrameChannel.swift`
- Test `Tests/TB4NetTests/TB4NetMessageChannelTests.swift`

**Interfaces:**
- Adds `last_fin_delay_us` to C stats and `lastFinDelayMicroseconds` to Swift stats.

- [ ] Add a 33-packet lossless test requiring `lastFinDelayMicroseconds < 500`, and a small dropped-DONE test requiring the first recovery FIN to be under 1,000 µs.
- [ ] Verify the tests fail before implementation.
- [ ] Record last DATA transmit time and FIN delay. For windowed sends, emit indexed FIN immediately and skip the impossible full-message DONE spin. For small sends, retain the 300 µs DONE spin, then emit FIN immediately if DONE remains absent instead of taking another 1 ms wait.
- [ ] Verify the focused tests and complete TB4Net suite pass on node4.

### Task 5: Physical qualification and publication

**Files:**
- Modify `docs/redesign/2026-12-08-tb4net-stall-recovery.md`
- Update `wiki/Project-Tracker.md` and `wiki/News.md` after the main push.

- [ ] Rebuild debug/release with warnings as errors and run TB4Net, Swift, and both Transport wire-mode suites on node4.
- [ ] Run exact 8 B, 64 B, 1,280 B, 8,800 B, 8,804 B, 10,240 B, 65,536 B, 1 MiB, 4 MiB, 100-round, 100 synchronized duplex, 70 controlled fresh starts, and C 1 GiB forward/reverse all-link gates. Require zero errors and no unexpected recovery regression.
- [ ] Run clean interleaved old/new latency pairs for default FP16 and FP32-wire 10,240 B. Report every paired delta and preserve P-core pinning.
- [ ] Run a paired production K=0 ledger if models and the release gate are available; do not claim model throughput from synthetic collectives alone.
- [ ] Audit the final diff, request one fresh reviewer, document actual evidence, commit/push `main`, and synchronize the wiki tracker and News.
