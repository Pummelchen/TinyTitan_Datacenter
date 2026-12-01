# Fail-closed Thunderbolt 4 discovery — 2026-12-01

## Purpose

Production TTDD transport must not accidentally use Wi-Fi, USB Ethernet, Tailscale, hostname-selected interfaces, or an indirect route for model collectives. The new discovery layer validates the live direct-link configuration before production transport creation.

## Implemented safeguards

- Enumerates macOS interfaces using SystemConfiguration and `getifaddrs`.
- Accepts only interfaces whose system display name identifies Thunderbolt.
- Requires an active/running IPv4 point-to-point `/30` link and MTU 9000.
- Computes the only valid peer host from the link-local subnet and requires it to match the expected ring neighbor.
- Checks the peer route through `/sbin/route` and rejects a wrong interface, wrong destination, or indirect gateway.
- Rejects missing, duplicate, ambiguous, down, malformed, or non-Thunderbolt candidates.
- Production `TB4NetRingConnector.connect` and the `BidirectionalRingTransport.connect` compatibility API invoke validation automatically when endpoints are non-loopback and reject topology changes during validation. Both construct TB4Net channels; legacy TCP has been removed.
- Every received frame additionally validates the expected sender rank, layer, and hop, not only the cluster digest, message type, sequence, and payload length.
- `ttdd tb4-check --rank <0...3>` exposes the live readiness check without starting a model workload.

## Evidence

- Nine Thunderbolt discovery tests cover valid links at either host position, wrong interface type, MTU, network width, down state, invalid address, route mismatch, indirect gateway, missing/ambiguous selection, and expected-peer mismatch.
- Fourteen total transport tests passed, including loopback collectives, cluster-digest rejection, checkpoint barriers, and wrong-rank frame rejection.
- The invalid-rank CLI test passes without invoking discovery.
- Live `tb4-check` passed on all four ranks before the automatic-validation integration. Each node selected its expected direct bind and next-peer addresses.
- No route, interface, MTU, SIP, or Tailscale settings were changed.

## Verification boundary

The final complete serial suite passed at `06:18:13` local time: **268 tests, 4 skipped, 0 failures, 0 warnings** across all six XCTest bundles. No model execution, numerical correctness, or throughput claim follows from interface validation. Direct-link transfer measurements remain workload-specific and must not be represented as 40 Gbit/s achieved throughput.
