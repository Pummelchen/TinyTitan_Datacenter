# TB4Net Swift Rebuild Design

## Intent

Rebuild TB4Net's raw-L2 transport in Swift and verify each layer independently so the current post-reboot failure can be attributed and, if software-caused, fixed. The existing C implementation and unrelated uncommitted work remain untouched until the Swift path is proven.

## Constraints

- Swift 6 language mode and Swift tools 6.4; warnings as errors.
- Production traffic is raw L2 over the existing four-node Thunderbolt ring. No TCP, UDP, Wi-Fi, LAN, or USB fallback.
- Build on the MacBook; execute tests and probes only on nodes under `~/Downloads/TTDD`.
- Preserve exact frame integrity, bounded timeouts, deterministic output, and the existing production topology.
- Do not change `Vendor/TB4Net`, legacy code, or the human-owned root README.

## Approach

Create a standalone `TB4NetSwift` module and `ttdd-swift-l2` diagnostic executable. Use Darwin's BPF API directly from Swift; do not link or call `TB4NetMessageChannel.c`.

Verification proceeds through increasingly broad gates:

1. Pure Swift frame codec and CRC32C tests.
2. BPF open/interface-bind/filter and raw Ethernet ping/pong on node1–node2.
3. Multi-frame transfers with SHA-256 integrity, sequence validation, timeout, NACK/retry, and deterministic recovery.
4. Four-rank handshake, all-gather, and fixed-order all-reduce.
5. Production integration only after sustained four-rank correctness and stability pass.

If the independent Swift raw-L2 ping/pong fails, the result isolates the current fault below the existing C transport. A production replacement is not adopted without passing every gate.

## Components

- `TB4NetSwift/FrameCodec.swift`: fixed-layout headers, validation, CRC32C, and payload verification.
- `TB4NetSwift/BPFChannel.swift`: bounded Darwin BPF lifecycle and frame I/O.
- `TB4NetSwift/ReliableChannel.swift`: multi-frame transfer, integrity, timeout, and recovery.
- `TB4NetSwift/Ring.swift`: four-rank handshake and collectives.
- `SwiftL2Probe/main.swift`: role-based diagnostic CLI and JSON/text evidence.

## Non-goals

No performance claim, model-quality change, security-policy change, or production cutover before qualification. No AF_NDRV requirement and no privileged TTDD process.
