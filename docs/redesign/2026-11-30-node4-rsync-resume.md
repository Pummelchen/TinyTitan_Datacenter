# Node4 rsync diagnosis and resume — 2026-11-30

## Status

The interrupted node4 package transfer is running again. Exactly one rsync receiver is writing `routed_experts.bin`; no duplicate/conflicting node4 writer was found. The package is not yet complete and no model workload was started.

## Initial evidence

- Source package: 8 files, 44,855,317,419 bytes.
- Node4 package before resume: 8 files, 40,164,811,119 bytes.
- All files except `payloads/routed_experts.bin` had matching source/destination sizes.
- `routed_experts.bin`: source 17,112,760,320 bytes; node4 12,492,406,784 bytes; remaining 4,620,353,536 bytes.
- No node4 rsync process remained on either the source Mac or node4. The original parallel source shell still had active node1 and node2 rsync processes; these were left untouched.
- Node4 disk: 139 GiB available.
- Default route remained gateway 10.43.0.1 on en1. en1 was active at 10.43.0.130/23 with MTU 1500 and zero input/output errors.
- Three internet pings to 1.1.1.1 succeeded with 0% loss (17.1–29.4 ms). Gateway ICMP probes timed out, so gateway ping is not a useful health signal here.
- Both `node4@node4.local` and `node4@100.116.130.45` answered short SSH commands.

## Diagnosis

Short SSH connections and ICMP were healthy, but sustained SSH streams stalled: a 256 MiB Tailscale test did not finish after more than three minutes, and a 64 MiB Wi-Fi test also stalled. Only these two diagnostic streams were stopped. This reproduces the transport-stall failure class behind the rsync timeout/broken-pipe symptom, but does not establish whether the underlying cause is Wi-Fi, Tailscale, SSH, or competing traffic. No interface, route, or service changes were made.

## Resume action

The existing destination file was retained and resumed over the direct Wi-Fi SSH name using macOS openrsync's supported options:

```sh
rsync -a --append --partial --progress --stats \
  --timeout=180 --contimeout=15 \
  -e 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4' \
  models/qwen38-flash-next-hybrid/node4/payloads/routed_experts.bin \
  node4@node4.local:/Users/node4/Downloads/TTDD/models/qwen38-flash-next-hybrid/node4/payloads/routed_experts.bin
```

A detached local retry loop allows up to 40 attempts with a 10-second delay. It logs destination sizes before and after each attempt; failed attempts retain progress and the next `--append` attempt resumes from the new size. Local loop PID at launch: 95300. All transfer content and logs remain under TTDD paths.

## Observed resume behavior

- Attempt 1 began at 2026-11-30T13:34:30Z with destination size 12,492,406,784 bytes.
- The destination size subsequently increased to 12,516,196,352 bytes and continued advancing in the progress log. This confirms append/resume rather than restart from zero.
- At the final process check there was exactly one node4 rsync receiver and one source rsync for this file.
- Node1 and node2 source rsync processes were still running and were not stopped or modified.
- The default route was rechecked and remained on en1.

## Remaining work

The retry loop is intentionally still running. Completion still requires rsync exit 0 followed by a source/destination byte-size check and preferably a full SHA-256 comparison of `routed_experts.bin` (and a package-level verification if requested). Progress and any retry errors are recorded in `docs/redesign/node4-rsync-resume-20261130.log`.
