# TB4Net integration evidence — 2026-12-01

## Scope

TB4Net is TTDD's only production model transport. The legacy `DirectSocket` TCP implementation and its standalone TCP ring benchmark are removed. Archived pre-redesign code is unchanged and is not part of the engine.

## Imported source

- Source reference: `https://github.com/Pummelchen/WebTransport`, revision `b85ac48165b07978aee1e362dd3f27f766e8cedf`.
- `Vendor/TB4Net/PROVENANCE.json` records 17 retained source files and their SHA-256 hashes; generated `build/` outputs and a separate TB4Net license file are excluded. TTDD's root `LICENSE` applies.
- The vendored C shim and header remain byte-identical to the imported copies. TTDD-specific channel and ring code lives outside the vendor snapshot.

## Implemented adapter

- Explicitly bound, bidirectional UDP message channels with bounded messages and receive queues.
- CRC32C packet validation, XOR FEC, selective NACK/retransmission, and SHA-256 end-to-end verification.
- Peer address/port and transfer-ID validation, duplicate suppression, reordering, malformed/truncated-packet rejection, and induced-loss test hooks.
- Sender rank, cluster digest, message type, sequence, layer, hop, and exact payload length are mandatory receive expectations. Payload bytes are copied only after all checks pass.
- Pending receive/handshake operations terminate on close or timeout. Abandoned incomplete inbound transfers expire using monotonic idle deadlines; close is observed after every received datagram. Transfer ID zero is invalid.
- Production ring creation validates both physical Thunderbolt links, expected topology, MTU, and direct routes before opening channels. No alternate interface or transport fallback exists.

## Local evidence

- 18 TB4Net tests pass: source inventory, simultaneous bidirectional frames, sender/layer/hop validation, exact payload integrity, FEC recovery, selective retransmission, duplicate/reordered delivery, wrong-transfer rejection, malformed/truncated input, queue bounds, timeout/close, abandoned-transfer recovery, flood-close behavior, and zero-ID rejection.
- Transport and distributed loopback suites pass all-reduce, broadcast, all-gather, argmax, checkpoint, and mismatched-digest cases over real TB4Net loopback channels.
- Native C passes `clang -std=c99 -Wall -Wextra -Werror -fsyntax-only` with no diagnostics.
- The final complete serial suite passed **334 tests, 4 skipped, 0 failures, 0 warnings** across all seven XCTest bundles in 2,680 seconds. This includes the current parity diagnostics, but does not establish real-model parity.

## Live four-node readiness

All four nodes were checked over Wi-Fi SSH without changing configuration. Each is at the GUI-less login window, has manual 4000 rpm fan control, an online standalone Tailscale daemon, and its default route on `en1`. Every node answered both expected direct Thunderbolt peer addresses. CPU idle was 97.76–98.23%; no `ttdd` process was running.

## Remaining gates

- Complete and publish the final full serial suite result.
- Build native M2 release artifacts from a clean reviewed `main` and deploy only runtime artifacts under `~/Downloads/TTDD`.
- Run direct and two-hop lossless correctness tests on all four nodes, then release performance measurements with representative collective payload sizes and recovery/error ledgers.
- No distributed inference, numerical correctness, decode throughput, or achieved-bandwidth claim follows from these local tests and readiness checks.
