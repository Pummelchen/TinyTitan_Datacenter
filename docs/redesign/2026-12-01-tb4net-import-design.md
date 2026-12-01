# TB4Net import and TTDD transport integration — 2026-12-01

## Intent

Import the complete TB4Net snapshot and make its lossless Thunderbolt transport TTDD's sole production ring backend. Replace the legacy TCP implementation only after the TB4Net adapter passes its correctness gates; do not modify the vendored TB4Net core.

## Source and constraints

- Source snapshot: `/Users/andreborchert/Downloads/Webtransport/TB4Net`.
- Supporting headers/sources exist in the enclosing WebTransport checkout, including `C99/include/webtransport/status.h` and `C99/include/webtransport/tb4_bulk.h`.
- Retain the WebTransport source URL and revision. At the owner's direction, the imported code is covered by TTDD's root `LICENSE` and carries no separate TB4Net license file.
- TB4Net includes permanent ring topology, persistent TCP, UDP XOR FEC + selective NACK/ARQ, CRC32C/SHA-256, and Layer-2 benchmark code.
- Do not commit generated binaries, credentials, or local runtime state.
- Native production code remains arm64/M2; C/C++ production baseline is `-O2 -mcpu=apple-m2`.
- Node runtime artifacts remain under `~/Downloads/TTDD`.

## Approaches considered

1. **Vendor the complete snapshot and add an adapter (recommended).** Preserve all source files for auditability, compile the self-contained supported subset through SwiftPM, and expose a framed bidirectional TTDD channel. This keeps upstream evidence separate from integration logic.
2. **Copy isolated C functions into the existing transport.** Rejected: it obscures provenance and still does not provide a message-stream API.
3. **Add an external package dependency.** Rejected for this snapshot: TB4Net has no standalone SwiftPM manifest and some C99 files need enclosing WebTransport headers. A local source import is explicit and reproducible.

## Design

1. Vendor the complete TB4Net folder under a dedicated vendor directory, with source revision/hash and license provenance. Do not include its generated `build/` outputs.
2. Add a native target for the supported Swift shim/C implementation, using the enclosing WebTransport include dependencies explicitly rather than pretending TB4Net is self-contained.
3. Introduce a transport interface that preserves TTDD's existing 32-byte frame identity with mandatory sender-rank, cluster digest, sequence, layer, and hop validation, plus abort and checkpoint barriers.
4. Add a bidirectional message adapter around the UDP/FEC/ARQ implementation. The current buffer/file-only shim is not sufficient for model traffic; a real receive-message API and lifecycle must be added rather than writing each token to a file.
5. Existing fail-closed TB4 discovery remains authoritative. Production must never silently select Wi-Fi/LAN/USB.
6. Delete the legacy TCP implementation after the TB4Net replacement passes its tests. There is no alternate backend or mid-session fallback. A failed UDP initialization or transfer fails the workload; it does not degrade into an unadvertised route.

## Verification gates

- Model-free import/build/tests with warnings as errors.
- Unit tests for frame integrity, sequence identity, retransmission, malformed input, timeout, abort, and concurrent bidirectional traffic.
- Loopback and four-node direct-link packet tests, including induced loss where supported.
- Exact payload/hash equality and no data loss.
- Release benchmarks over the production TB4 ring, with payload sizes representative of model collectives; retain historical TCP measurements only as a baseline.
- No distributed model run until all four nodes pass readiness and transport gates.
- Do not change TB4Net's core protocol, packet, FEC, ARQ, topology, or pacing implementation while adding the adapter; no performance claim is inferred from TB4Net's existing file-transfer numbers.

## Remaining builder work

The exact adapter API, dependency target layout, and packet/channel mapping will be detailed in the implementation plan after this design is approved. Existing TTDD TCP code and active FP16 parity work remain unchanged by this document.
