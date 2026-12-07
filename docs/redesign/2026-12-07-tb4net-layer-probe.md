# TB4Net raw-L2 regression and layered probe — 2026-12-07

For the subsequent physical recovery and controlled failure reproduction, see [late-peer qualification](#late-peer-qualification). For the current bounded-window and synchronized-startup resolution, including the final payload matrix, see [`2026-12-07-tb4net-verification.md`](2026-12-07-tb4net-verification.md); earlier outage and blocker statements below are historical chronology.

## Earlier post-reboot symptom

After all four nodes rebooted together at approximately 08:06–08:07, the current `ac778443…` build and the retained `e0782185…` / first-L2 builds could not complete `bench-ring`. They timed out during the initial ring handshake before the first traced collective. The current macOS 27.2.1 installation dates from 2026-11-28 and predates the successful December qualifications; the new common event is the reboot, not a same-day OS update.

The four direct Thunderbolt links were active at MTU 9000. `tb4-check` passed, BPF access was available, no inference processes were running, and direct IPv4 ping on every link passed with 0% loss and approximately 0.65–0.73 ms mean RTT. Node3 later reproduced the already-known discovery-only `routeFailed` after ARP expiry; the uncommitted route-validation work addresses that separate false positive.

## Probe

`tools/tb4net_layer_probe.c` calls the public `TB4NetMessageChannel` C API directly on the production `/30` endpoints. It separates:

1. Next/previous channel creation and inline capability.
2. Inline send/receive in each direction.
3. A 10,240-byte multi-frame START/DATA/DONE transfer in each direction.
4. Duplex inline transfer, matching the ring handshake shape.

Every stage verifies the 32-byte header and payload byte-for-byte, reports cumulative statistics with explicit channel labels, and stops at the first failure. `--stage <name>` selects one of `inline-next`, `inline-previous`, `multiframe-next`, `multiframe-previous`, `duplex-inline`, `inline-burst`, or `late-inline-peer` (the last two require `--single-link`). `--single-link` restricts the probe to node1 sending to node2 for isolation. For the four-rank duplex stage, `--start-stdin` opens both BPF channels, reports `stage=ready`, and waits for the byte `S` on the existing standard-input stream before sending. This provides an explicit launch barrier without a sleep or a second SSH connection. Duplex sends also wait for inline DONE acknowledgements before entering receive, so a completed write is not mistaken for peer readiness.

Build on the MacBook without executing the binary locally:

```bash
clang -O2 -Wall -Wextra -Werror \
  -I Sources/TB4NetC/include \
  tools/tb4net_layer_probe.c Sources/TB4NetC/TB4NetMessageChannel.c \
  -o .build/tb4net-layer-probe
```

Run only on nodes, concurrently, after the normal four-node preflight:

```bash
.runtime/tb4net-layer-probe --rank 0 --timeout 3000
.runtime/tb4net-layer-probe --rank 1 --timeout 3000
.runtime/tb4net-layer-probe --rank 2 --timeout 3000
.runtime/tb4net-layer-probe --rank 3 --timeout 3000
```

The executable in these commands is deployed under `~/Downloads/TTDD/.runtime/tb4net-layer-probe` on each node.

## Layered evidence

- The vendor's independent raw-L2 ping/pong and jumbo-frame probe initially passed node1→node2: 189 µs minimum / 302 µs mean RTT and 112/112 data frames received. This proves that raw Ethernet and BPF could work after the reboot without TTDD.
- All four TTDD C probe ranks opened both channels successfully, then timed out on `inline-next` with zero received messages, retransmissions, malformed packets, or wrong-transfer packets.
- Independently selecting `multiframe-next` timed out waiting for DONE on every rank. The failure is therefore shared by inline and multi-frame paths, not introduced only by inline support.
- Single-channel, dual-channel, blocking/nonblocking, receiver-ready delay, ARP refresh, thread-pinning, BPF-buffer-size, and filter A/B diagnostics did not establish a software-only fix. Temporary instrumentation was removed after the experiments; none is part of this probe.
- The untouched vendor probe subsequently also stopped completing on the same link while IPv4 ping continued to pass. The raw-L2 failure is therefore time-varying host/link state, not a deterministic newest-TTDD-binary regression. The exact kernel/driver mechanism remains unproven.

## Operational findings

BPF permissions remain non-persistent. During diagnostics, newly created `/dev/bpf4` and `/dev/bpf5` were root-only while `bpf0`–`bpf3` were world-accessible. The C open loop stops on the first non-`EBUSY` error, so an inaccessible device can produce `EACCES` instead of continuing to later devices. Separately, background diagnostic clients that ignore `SIGINT` can retain BPF devices; they must be terminated with a controlled `SIGTERM`. Neither condition explains the initial four-rank failure, which occurred before those diagnostic processes existed.

## Verdict and next gate

The raw-L2 ring is **not currently qualified or operational**. Physical/IP connectivity is healthy, and the first TTDD failure is raw frame transfer before the Swift ring handshake. A privileged `en2`/`en3` reinitialization or coordinated reboot, followed immediately by the vendor probe, this C probe, and `bench-ring`, is the next discriminating experiment. Noninteractive sudo was unavailable, so no privileged reset or reboot was attempted. Do not start production inference until all three levels pass and the result remains repeatable.

## Recovery experiments after root authorization

Root authorization was subsequently provided and used only on the Thunderbolt test nodes. None of these actions restored the vendor raw-L2 probe:

- Down/up and explicit `/30`/MTU restoration on node1 `en3` and node2 `en2`.
- A controlled reboot of node1 and node2 with no inference or diagnostic workloads running.
- Continuous concurrent IPv4 ping during the raw-L2 transfer.
- Running the untouched vendor probe as root.
- Root AF_NDRV injection with BPF reception, followed by a complete AF_NDRV send/receive probe with explicit `0x88B5` demux registration. Both failed under root; AF_NDRV is not available to the non-root production process.

A further control showed that BPF `tcpdump` on node2 captured **zero frames for successful ordinary ICMP ping**. Thus the current problem is not specific to TTDD, its CRC, EtherType, inline format, or BPF write wrapper. The interface reports Skywalk userspace networking and channel I/O, consistent with the normal packet tap being bypassed.

`debug.bpf_wantpktap=1`, `net.link.generic.system.rxpoll=0`, and fastlane disable were each tested independently without restoring ICMP visibility; all were restored. `skywalkctl enable 0` failed while setting NVRAM, and a direct `nvram boot-args=if_attach_nx=0x0` independently returned `not permitted`. A `configd` kickstart was rejected as not permitted while SIP is engaged. No security setting was changed and no SIP bypass was attempted.

**Current blocker:** a safe, supported raw-L2 recovery mechanism has not been found within the project's constraints. The exact trigger that moved the Thunderbolt interfaces into this state remains unproven. The next owner-level options are Apple/macOS-specific recovery without disabling SIP, or an explicitly approved architecture/policy change; an unapproved UDP/TCP fallback is forbidden. No production fix is claimed.

## Independent Swift reproduction

A fresh Swift `TB4NetSwift` module now implements the frame codec, CRC32C, Darwin BPF setup, raw frame writes, batch record parsing, address filtering, and bounded receive timeouts. Thirteen focused XCTest cases pass on node4. A new `ttdd-swift-l2` server/client requires 100 verified ping/pong responses plus a verified jumbo payload; it does not count one-sided sends as success.

On the physical node1–node2 link, the Swift client writes a complete 150-byte raw frame and then times out. The server receives no frame and times out. This reproduces the C failure without calling `TB4NetMessageChannel.c`, so a C-specific transport implementation bug is ruled out. A second Swift variant encapsulates the probe in a valid IPv4 header with protocol 253 (no TCP/UDP); its complete 170-byte frame also writes successfully but is not received. Custom-EtherType and invalid-IP-header explanations are therefore excluded too. The Swift diagnostic is not adopted as a production replacement and has not passed the physical gate.

## Inline burst sequence corruption — root cause and software fix

A separate supplied failure report exposed a reproducible application-level defect that explains the exact `unexpectedSequenceID` failures. `broadcastFast` can issue a sustained run of inline messages. The sender permits 16 in-flight inline transfers, while `TB4NetFrameChannel` created receivers with only 8 queued-message slots. When that queue filled, `wt_handle_inline` dropped later transfers without advancing `last_completed_id`. As soon as one queued message was consumed, a much later transfer could then be accepted ahead of the missing ID, producing FIFO failures such as expected 888 versus actual 898/900 and expected 948 versus actual 953.

The software fix now:

- Requires every nonduplicate inline transfer to equal `last_completed_id + 1`, skipping zero on wraparound. Out-of-order frames are rejected without advancing receive state, allowing the sender's existing retransmission to recover the missing frame in order.
- Raises the default receive queue from 8 to 32, matching `WT_INLINE_POOL_SLOTS` and exceeding the 16-slot sender window.
- Adds focused red/green tests for initial IDs, gaps, old IDs, wraparound, and the 32-message default. Existing queue backpressure, duplicate/out-of-order DATA, wrong-transfer, and simultaneous bidirectional tests remain green.
- Extends `tb4net_layer_probe` with an independently selectable 32-frame `inline-burst`, per-direction transfer IDs, and configurable 8/32 queue capacity for future physical qualification.
- Ports the same behavior to Swift in `TB4NetSwift/InlineReceiveQueue.swift`: duplicate history, exact next-ID acceptance with wraparound, queue-full rejection without state advancement, FIFO delivery, and a 32-message default. Five focused queue regressions were red before implementation; all 18 Swift tests now pass on node4. The production C99 implementation remains the other fixed target; there is no separate C++ TB4Net source tree.

The physical burst currently cannot receive its first frame because of the separate total raw-L2 outage described above. Therefore this commit verifies the sequence-ordering defect and its unit regressions, but does **not** claim that the total raw-frame outage or production ring is fixed.

## Late-peer qualification

At baseline `92fba6f7`, an inline send returned after its first BPF write. Only a subsequent send, statistics read, or close on that channel serviced its retransmit window. During ring startup a rank can send to both neighbours and then wait for a receive. If a neighbour opens BPF after the first write, both endpoints can wait until timeout. The earlier FIFO fix addresses ordering after reception. This defect can strand the first transfer with an empty receive queue.

The receiver thread now services outstanding inline sends at the existing 2 ms retry interval until acknowledgement or the channel deadline. Publishing an earlier deadline wakes a sleeping receiver. An idle channel can still sleep indefinitely. Statistics collection preserves unacknowledged sends when its shorter observation window expires.

### Physical evidence

- All four nodes passed preflight. The eight directed IPv4 checks succeeded, every Thunderbolt port reported MTU 9000, and interface and ARP MACs matched the configured ring. The untouched vendor probe completed 100 ping/pongs and delivered all 112 jumbo data frames on node1 → node2.
- Build the C layer probe as above. Run rank 0 with `--single-link --stage late-inline-peer --rank 0 --timeout 4000`. After its `request-written` line, start rank 1 with the same arguments and `--rank 1`. Require both exits to succeed. The original C code timed out on rank 0. Cleanup allowed rank 1 to succeed after that deadline. The patched probe (`63e252f9…`) passed three consecutive runs.
- The patched four-rank layer probe verified inline and 10,240-byte multi-frame payloads in both directions and duplex inline traffic, including a one-second delayed node2 startup. Node1 recorded 391 inline retries on its next link in the delayed run.
- On node1 → node2 the C burst probe delivered all 32 ascending transfer IDs with an eight-message receiver queue and a 200 ms receiver drain delay. Both processes exited successfully.
- Two four-rank `bench-ring` runs used the release CLI candidate (`747d86d4224d796b50409d7119da0a54fc607096dcad69d59120750c2c5bdc04`), 3 warmups and 120 measured rounds at 10,240 bytes. Delaying node2 and then node3 by one second yielded eight successful rank reports. Post-handshake link counters reported zero errors and zero retransmissions. The retained serving binary also passed a short ring benchmark in this session.
- The same CLI candidate reproduced the frozen K=0 output `[3709, 5513, 4961, 328, 248044]` through EOS on each rank, with prompt token `[100]` and `--max-tokens 12`. The tested executable is staged under `~/Downloads/TTDD/.runtime/ttdd-retry-747d86d4`.
- The independent Swift BPF channel now retains all matching frames from a read. Its previous driver discarded later records when returning the first one. A node4 regression feeds two matching frames separated by a foreign one and checks FIFO delivery and subsequent timeout. All 19 Swift transport tests passed. Starting the rebuilt Swift client after the server's BPF-ready message verified 100 ping/pongs and the 8,960-byte payload on node1 → node2 for both EtherType `0x88B5` and the IPv4 protocol-253 diagnostic. The latter now includes the 20-byte IPv4 header in its total-length field.
- On node4, the original and patched C adapter passed the same 24 of 32 message-channel, recovery and benchmark XCTest cases. The eight shared failures cover close/error mapping, duplicate local bind, caller-buffer mutation on header rejection, and two loopback flood/benchmark tests. These remain open.

The earlier failures of the independent vendor probe and ICMP capture have no established cause. The controls above establish raw-frame delivery during this session. They do not establish which host state changed between sessions.

## Swift late-peer qualification

The standalone Swift ping and saturation probes share `TB4NetSwift.InlineRetry.exchange`. Each probe has one outstanding request per exchange. After the first write, a dispatch timer resends the same encoded frame every 2 ms while the caller waits for the matching acknowledgement. The retry worker drains before the exchange returns. A late or duplicate acknowledgement cannot complete the next request. Ping uses a 5 s deadline. Saturation retains its 5.2 s budget per chunk and can acknowledge a repeated final chunk without hashing it twice.

The physical gate starts node1's client first. Wait for `SWIFT-L2 request-written` on stderr, delay 350 ms, then start node2's server. For the original binary, enable `TTDD_SWIFT_L2_TRACE=1` and wait for its first `sent bytes=150` line instead. Require both process exits and the receiver's jumbo verification.

| Gate | Result |
| --- | --- |
| Original Swift ping, sender first | Both endpoints timed out. |
| Patched Swift ping, sender first | Two EtherType 0x88B5 and two IPv4 protocol-253 runs passed. Each verified 100 matched responses and the 8,960-byte payload. IPv4 mode filters unrelated traffic from the same peer. |
| Patched Swift ping, receiver absent | Client returned a timeout 5.01 s after its first-write marker. |
| Patched Swift saturation, sender first | All eight directed links delivered 1,048,576 bytes in 132 chunks of at most 8,000 bytes. Both endpoints matched the source SHA-256 `2a17cbfb36e33ae520db649b544fe2f56da3dc5e8c7ece4da8dee5df68de92c7`. Each receiver was launched after its sender's first-write marker. |
| Swift transport XCTest on node4 | 23/23 passed, including background retry, background write failure, deadline expiry, stale acknowledgement rejection and cessation of writes after return. |

Test binary SHA-256 values were `32ebcc7ef9935391cc957fd3837bc0bb9bf9a48fc08abe1db626b78935889f33` for ping and `9f97a416e440d1c690d1b51340877f83f227b6f3557ebafe6c7ccf33e2d537da` for saturation. These measurements cover the independent Swift test transport. Swift four-rank collectives remain a separate qualification gate.
