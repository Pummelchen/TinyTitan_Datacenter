# TB4Net TTDD Network Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Import TB4Net and provide a fail-closed, bidirectional TTDD ring backend with lossless one/two-hop transport.

**Architecture:** Vendor TB4Net sources without generated binaries, build the usable native shim with explicit WebTransport dependencies, and adapt its packet transport to TTDD's existing frame protocol without modifying the TB4Net core. Replace the legacy TB4/TCP implementation after the new backend passes correctness gates; TB4Net is the sole production transport.

**Tech Stack:** Swift 6.4, SwiftPM, C99, Metal-independent POSIX networking, CommonCrypto, arm64 Apple M2, XCTest.

**Spec:** `docs/redesign/2026-12-01-tb4net-import-design.md`

## Global Constraints

- Work on `main`; no worktrees or feature branches.
- Never modify TTDD's human-owned `README.md`.
- Keep node artifacts under `~/Downloads/TTDD`; no node source trees.
- Native arm64/M2 production flags: Swift `-O -target-cpu apple-m2`; C/C++ `-O2 -mcpu=apple-m2`.
- No credentials, private runtime logs, model weights, or generated binaries in git.
- Do not silently select Wi-Fi/LAN/USB or change the `en1` default route.
- Existing fail-closed TB4 discovery and per-frame sender/cluster/sequence validation remain mandatory.
- No distributed model workload starts without the four-node readiness gate.
- No performance claim without release measurements; TB4Net file-transfer numbers are not TTDD collective results.
- Do not modify the vendored TB4Net core. New adapter code belongs in the TTDD native targets.
- Each agent owns a disjoint file set and may use at most one background task.

## Review Focus

- Partial writes, packet truncation, retransmission, reordering, and duplicate delivery must not corrupt frame streams; Task 3 tests these.
- A wrong sender, cluster digest, sequence, or layer must fail before payload acceptance; Task 3 and Task 4 test these.
- Disconnect/timeout/abort must terminate all pending operations without hanging; Task 3 tests these.
- Concurrent next/previous traffic must not cross-contaminate frames or buffers; Task 3 tests bidirectional interleaving.
- Node identity/interface ambiguity and non-TB4 routes must fail closed; Task 4 tests these.
- Package import must not accidentally compile benchmark executables or include generated binaries; Task 1 tests inventory/build rules.

---

### Task 1: Auditable TB4Net source import and native build

**Files:**
- Create: `Vendor/TB4Net/**`, `Vendor/TB4Net/PROVENANCE.json`, `Sources/TB4NetC/**`, `Sources/TB4Net/**`, `Tests/TB4NetTests/TB4NetImportTests.swift`
- Modify: `Package.swift`, `THIRD_PARTY_NOTICES.md`

**Interfaces:**
- Consumes: the source layout, TTDD root licensing, and source reference in the design.
- Produces: native `TB4Net` and `TB4NetC` targets; deterministic imported-source inventory; no generated build products.

- [ ] **Step 1: Write failing inventory/build tests**
  Verify required topology, router, UDP shim, C source, source reference, and provenance files exist; reject `*.o` and executable artifacts; assert SwiftPM exposes both targets.

- [ ] **Step 2: Run the tests and inventory check**
  Run: `swift test --no-parallel --filter TB4NetImportTests`
  Expected: RED because the imported targets/files are absent.

- [ ] **Step 3: Import the source snapshot**
  Copy all TB4Net source/config/documentation files, excluding `build/` products. Record the enclosing WebTransport git revision, source hashes, TTDD root licensing, and required header/source mappings. Add native C/Swift target definitions with M2 production flags available through the M2 release builder, without imposing CPU flags on portable debug tests.

- [ ] **Step 4: Verify import**
  Run the focused tests and `swift build --target TB4Net`; require zero warnings/errors and exact inventory coverage.

- [ ] **Step 5: Commit**
  Commit only the source import, native targets, provenance/license, and focused tests.

### Task 2: Transport protocol abstraction before legacy TCP removal

**Files:**
- Modify: `Sources/Transport/DirectSocket.swift`, `Sources/Transport/RingTransport.swift`, `Sources/Transport/Topology.swift`
- Test: `Tests/TransportTests/TB4NetChannelTests.swift`

**Interfaces:**
- Consumes: existing `DirectSocket.sendFrame/recvFrame` and `RingTopology` production discovery.
- Produces: an internal frame-channel protocol with the exact existing send/receive signatures; `BidirectionalRingTransport` depends on it without changing wire behavior.

- [ ] **Step 1: Add a failing channel-conformance test**
  Require `DirectSocket` and a future TB4Net channel to satisfy the same send/receive/close contract, including partial frames and timeouts.

- [ ] **Step 2: Run the focused test**
  Run: `swift test --no-parallel --filter TB4NetChannelTests`
  Expected: RED because the protocol/channel is absent.

- [ ] **Step 3: Introduce the minimal protocol**
  Move no model logic. Adapt existing transport code only enough to consume the protocol; preserve all current TCP tests and validation.

- [ ] **Step 4: Verify no drift**
  Run the complete `TransportTests` bundle serially; require all existing tests green.

- [ ] **Step 5: Commit**
  Commit only the abstraction and transport tests.

### Task 3: TB4Net bidirectional message channel

**Files:**
- Create: `Sources/TB4NetC/TB4NetMessageChannel.h`, `Sources/TB4NetC/TB4NetMessageChannel.c`, `Sources/TB4Net/TB4NetFrameChannel.swift`
- Modify: `Sources/TB4NetC/**` only where adapter calls need exported symbols
- Test: `Tests/TB4NetTests/TB4NetMessageChannelTests.swift`

**Interfaces:**
- Consumes: Task 1 native target and Task 2 frame-channel contract; TB4Net UDP FEC/ARQ implementation.
- Produces: a channel supporting `sendFrame`, `recvFrame`, and `close` with bounded buffers and explicit transfer identity.

- [ ] **Step 1: Write failing bidirectional channel tests**
  Cover buffer/file-independent message reception, partial writes, out-of-order/duplicate/lost packets, selective retransmission, wrong transfer IDs, malformed packets, timeouts, abort, and simultaneous opposite-direction sends. Assert exact payload bytes and counters.

- [ ] **Step 2: Run the tests**
  Run: `swift test --no-parallel --filter TB4NetMessageChannelTests`
  Expected: RED because no message channel exists.

- [ ] **Step 3: Implement the adapter**
  Reuse TB4Net's CRC32C, FEC, selective NACK/ARQ, and SHA-256 code. Add an explicit receive-message queue and bounded lifecycle; do not route model frames through output files. Bind only discovered TB4 direct-link addresses and preserve MTU/packet bounds.

- [ ] **Step 4: Verify the channel**
  Run focused tests under normal and induced-loss test configurations; require exact payload equality, no duplicate delivery, and no hung close.

- [ ] **Step 5: Commit**
  Commit only the channel, adapter, and tests.

### Task 4: TB4Net integration and legacy TCP removal

**Files:**
- Modify: `Sources/Transport/RingTransport.swift`, `Sources/Transport/ThunderboltDiscovery.swift`, `Sources/CLI/main.swift`, `Sources/Runtime/DistributedRunnerTransport.swift` only if required by call sites
- Test: `Tests/TransportTests/TB4NetIntegrationTests.swift`

**Interfaces:**
- Consumes: Tasks 1–3 and existing `BidirectionalRingTransport` collectives.
- Produces: a TB4Net implementation of all current ring operations and removal of the legacy TCP implementation.

- [ ] **Step 1: Write failing integration tests**
  Cover TB4 topology binding, cluster digest/sender/layer/hop/sequence validation, all-reduce/all-gather/argmax/abort/checkpoint behavior, inbound recovery and bounded close under input, and rejection of ambiguous or non-TB4 routes.

- [ ] **Step 2: Run integration tests**
  Run: `swift test --no-parallel --filter TB4NetIntegrationTests`
  Expected: RED because selection is not wired.

- [ ] **Step 3: Integrate without silent fallback and remove legacy TCP**
  Construct TB4Net channels only after production TB4 validation. A TB4Net setup/transfer failure aborts the run; it never silently switches transport or network interface. Delete the old TCP production implementation after all replacement tests pass.

- [ ] **Step 4: Verify the package**
  Run all `TransportTests`, then `swift test --no-parallel` with warnings as errors.

- [ ] **Step 5: Commit and synchronize documentation**
  Commit the integration, update `AGENTS.md` only if its documented architecture changes, and update the wiki tracker.

### Task 5: Four-node qualification and measured adoption

**Files:**
- Create: `benchmark/tb4net_ring_bench.sh`, `docs/redesign/2026-12-01-tb4net-cluster-report.md` after measurements
- Modify: runtime configuration documentation as needed; never root `README.md`

**Interfaces:**
- Consumes: Task 4 binaries and verified node packages.
- Produces: transport correctness evidence and TB4Net performance ledgers, with historical TCP measurements retained only as a baseline.

- [ ] **Step 1: Build and deploy native M2 binaries**
  Use the existing M2 release builder, verify arm64/target flags, and place only binaries/config/benchmark scripts under `~/Downloads/TTDD`.

- [ ] **Step 2: Run readiness and correctness gates**
  SSH to all four nodes, verify full ring/fans/Tailscale/default route/processes, and run direct-link plus two-hop lossless tests. Require exact payload hashes, clean abort/recovery, and no default-route change.

- [ ] **Step 3: Measure representative collectives**
  Run repeated release benchmarks for frame sizes used by the model, recording p50/p95/p99, throughput, retransmits, FEC recovery, and errors. Compare with existing TCP baselines without restoring TCP as a runtime backend.

- [ ] **Step 4: Choose the production default from evidence**
  Require perfect correctness, then optimize the TTDD adapter without changing the TB4Net core. Do not claim theoretical peak as achieved.

- [ ] **Step 5: Publish the report and tracker**
  Commit the benchmark script/report, push `main`, and synchronize the wiki tracker with the exact adoption state.
