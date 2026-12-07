# TB4Net Swift Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and qualify an independent Swift raw-L2 TB4Net implementation that locates and fixes the current ring failure.

**Architecture:** A new `TB4NetSwift` module owns frame encoding, Darwin BPF I/O, reliable transfers, and ring collectives. A separate `ttdd-swift-l2` executable supplies node-side probes. Existing C transport and unrelated dirty work remain unchanged until all gates pass.

**Tech Stack:** Swift tools 6.4, Swift 6 language mode, Darwin BPF, CryptoKit, XCTest.

**Spec:** `docs/superpowers/specs/2026-12-07-tb4net-swift-design.md`

## Global Constraints

- No TCP, UDP, Wi-Fi, LAN, or USB production fallback.
- Build on the MacBook; execute tests/probes only on nodes under `~/Downloads/TTDD`.
- Warnings are errors; no existing C transport calls; no changes to `Vendor/TB4Net` or legacy code.
- Preserve the four hardcoded production `/30` links and fail closed on malformed frames and timeouts.
- Never hard-kill a distributed rank; use coordinated timeout/abort.

## Review Focus

- Short or padded Ethernet frames must be trimmed to declared lengths before CRC validation; Task 2 tests this.
- BPF reads may batch multiple frames; Task 2 must iterate every aligned BPF record without skipping or overrunning it.
- Duplicate, stale, malformed, and wrong-sequence frames must not complete a transfer; Tasks 2–3 test rejection.
- Every blocking operation needs a monotonic deadline and close interruption; Tasks 2–4 exercise timeout paths.
- Physical tests require all intended peers and may not report success from a one-sided send; Tasks 2–4 require verified receive/response.

---

### Task 1: Swift frame codec and package skeleton

**Files:**
- Modify: `Package.swift`
- Create: `Sources/TB4NetSwift/FrameCodec.swift`
- Create: `Tests/TB4NetSwiftTests/FrameCodecTests.swift`

**Interfaces:**
- Produces: `SwiftL2Frame`, `SwiftL2FrameCodec`, and `CRC32C` for all later tasks.

- [ ] Write XCTest cases for known CRC32C vectors, header round-trip, wrong magic/version/length/CRC rejection, short-frame padding, and nonfinite rejection where applicable.
- [ ] Build the test bundle on the MacBook and run the focused tests on a node; confirm failure because the module/API is absent.
- [ ] Add the `TB4NetSwift` library and `TB4NetSwiftTests` target, then implement the minimal codec.
- [ ] Rebuild and rerun on the node; require all focused tests to pass with warnings as errors.
- [ ] Commit only this task's files.

### Task 2: Darwin BPF channel and two-node ping/pong

**Files:**
- Create: `Sources/TB4NetSwift/BPFChannel.swift`
- Create: `Sources/SwiftL2Probe/main.swift`
- Modify: `Package.swift`
- Test: `Tests/TB4NetSwiftTests/BPFChannelTests.swift`

**Interfaces:**
- Consumes: Task 1 codec.
- Produces: `BPFChannel.open`, `send`, `receive`, `close`, and the probe's `server|client --link node1-node2` contract.

- [ ] Write failing tests for BPF record alignment, multi-record reads, destination/source filtering, truncated records, and receive deadline expiry.
- [ ] Confirm the focused tests fail on a node before implementing the channel.
- [ ] Implement BPF open/bind, EtherType `0x88B5` filtering, header-complete raw writes, aligned batch reads, and monotonic timeouts in Swift.
- [ ] Run focused node tests, then run the two-node ping/pong for 100 verified responses and a small jumbo transfer.
- [ ] If ping/pong fails, preserve the exact first failing syscall/stage and do not claim the C transport is replaced.
- [ ] Commit only after the two-node gate passes.

### Task 3: Reliable multi-frame protocol

**Files:**
- Create: `Sources/TB4NetSwift/ReliableChannel.swift`
- Test: `Tests/TB4NetSwiftTests/ReliableChannelTests.swift`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces: bounded `send(Data)` / `receive()` with transfer IDs and integrity evidence.

- [ ] Add failing tests for packet order, duplicates, wrong transfer IDs, corrupted payload, dropped DATA, dropped DONE, persistent loss, and timeout.
- [ ] Implement sequence validation, SHA-256 integrity, START/DATA/FIN/DONE/NACK, bounded retry, and duplicate suppression.
- [ ] Run node unit tests and two-node transfers at 64 B, 8,832 B, and 10,240 B.
- [ ] Commit after all focused tests and physical transfers pass.

### Task 4: Four-rank ring collectives

**Files:**
- Create: `Sources/TB4NetSwift/Ring.swift`
- Test: `Tests/TB4NetSwiftTests/RingTests.swift`

**Interfaces:**
- Consumes: Task 3 reliable channel.
- Produces: four-rank handshake, all-gather, and deterministic all-reduce.

- [ ] Add failing tests for rank mapping, canonical reduction order, unexpected sender/sequence, and coordinated timeout.
- [ ] Implement the four-rank ring and diagnostic commands without using the C channel.
- [ ] Run focused node tests, four-rank handshake, 1,000 all-gather/all-reduce rounds, and a sustained stability run with zero errors or unrecovered retransmissions.
- [ ] Commit after the complete four-rank gate passes.

### Task 5: Production integration and qualification

**Files:**
- Modify only the minimal production wiring selected after Task 4.
- Update the probe report and current-status documentation.

**Interfaces:**
- Consumes: the qualified Swift ring API.

- [ ] Add a regression test for the actual root cause identified by Tasks 2–4.
- [ ] Replace only the failing production component while preserving the public transport contract.
- [ ] Run the policy-compliant node test suite, frozen exact-token gate, and sustained ring qualification.
- [ ] Audit the diff, request independent review, update the wiki tracker/News, commit, and push `main`.
