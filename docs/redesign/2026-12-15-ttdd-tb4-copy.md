# TTDD TB4 file copy (`ttdd-tb4-copy`)

## Purpose

`ttdd-tb4-copy` is a standalone Swift executable in TTDD. It copies a local
regular file or directory from **node1** to **nodes 2, 3 and 4** using the
TB4Net vendor bulk file transport. File bytes never travel over Wi-Fi, and no
node-to-node copy uses `scp`, `rsync` or SFTP.

## Data path

- Node1's TB4 links are `10.44.12.1` (towards node2) and `10.44.41.1`
  (towards node4).
- The payload is sent with TB4Net's 4-lane connected-UDP bulk transport
  (`WebTransportTB4BulkShim.c`, FEC, selective NACK, per-transfer SHA-256):
  - node2: peer `10.44.12.2`, source bind `10.44.12.1` (one hop);
  - node3: peer `10.44.23.2`, source bind `10.44.12.1` (two hops via node2's
    TB4 IP forwarding);
  - node4: peer `10.44.41.2`, source bind `10.44.41.1` (one hop).
- The file transfer runs directly from node1 to each receiver. The payload ack,
  FEC and final SHA-256 are checked by both ends.
- Each receiver is a one-shot `ttdd-tb4-copy --receive` process on the target
  node. It is launched by node1 through SSH over the same direct TB4 address.
  SSH carries only the receiver command and exit status; the file bytes and the
  transfer protocol are TB4Net bulk UDP.
- No persistent agent is required (unlike `ttdd-monitor`). The receiver exits
  after its single transfer; the sender waits for its SSH exit status.

All target addresses are hard-coded from the four-node TB4 ring topology.
The tool refuses to run unless both node1 TB4 addresses (`10.44.12.1` and
`10.44.41.1`) are local.

## Copy semantics

- **Regular file**: sent raw, written to a temporary file on each receiver,
  chmod'ed to the source permission bits (masked to `0777`), then atomically
  renamed over the destination. Parent directories are created.
- **Directory**: archived on node1 with `tar -cf ... -C <source> .`
  (`COPYFILE_DISABLE=1`), transferred as a single file, extracted on each node
  into the destination directory with `tar -xf`. Existing files are overwritten
  or merged; files not in the source are not deleted.
- **Destination**: must be an absolute path or start with `~/`. A `~/` path is
  expanded independently on each receiver against that node's own home
  directory. A relative destination is rejected.
- Sending is sequential across nodes 2, 3 and 4. The built-in timeout defaults to
  300 seconds per receiver; `--timeout-seconds` overrides it.
- By default one invocation sends to all three nodes. `--target node4` (or
  `--target node2,node3`) restricts that invocation to the named target(s);
  targets are still processed in ring order.
- The receiver uses a temporary file/directory-parent path for atomicity of
  regular files. A failed transfer leaves no final regular file.

## Usage

Build on node1 and install the executable as
`~/Downloads/TTDD/bin/ttdd-tb4-copy` on all four nodes:

```sh
swift build --configuration release --product ttdd-tb4-copy
```

Copy a file or directory:

```sh
~/Downloads/TTDD/bin/ttdd-tb4-copy \
  ~/Downloads/TTDD/models/ane-prefill-b64-split \
  ~/Downloads/TTDD/models/ane-prefill-b64-split
```

The command must run on node1. It orchestrates the three receivers itself.
`--version` and `--help` are supported.

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--port N` | `45100` | TB4 bulk UDP port |
| `--timeout-seconds N` | `300` | per-node transfer timeout |
| `--chunk-bytes N` | `8832` | vendor TB4 bulk chunk size |
| `--fec-k N` | `16` | FEC stripe width |
| `--lanes N` | `4` | TB4 bulk lanes (1–8) |
| `--remote-binary PATH` | `/Users/{user}/Downloads/TTDD/bin/ttdd-tb4-copy` | receiver executable on each node |
| `--target NAMES` | all targets | comma-separated subset of `node2`, `node3`, `node4` |
| `--version` | — | print `TTDD TB4 Copy v1` |
| `--help`, `-h` | — | print usage |

SSH prerequisites: node1 must already have key-based login and known-host
entries for `node2@10.44.12.2`, `node3@10.44.23.2` and
`node4@10.44.41.2` (see `~/.ssh/known_hosts` and the existing direct-link SSH
setup). The tool uses `BatchMode=yes` and `StrictHostKeyChecking=yes`.

## Verification on node1 (2026-12-15)

All tests ran while the TTDD serving API was up (`200`). The TB4 bulk port is
separate from the model transport; the test did not use the serving ring.

- Small file copy to all three nodes: all four SHA-256 hashes matched.
- Directory copy (nested `a.txt`/`sub/b.txt`) to all three nodes: both file
  hashes matched on nodes 2, 3 and 4.
- 64 MiB noncompressible file copy, all three destinations (node3 via node2's
  TB4 route), final v1 binary:
  - node2: 4.88 Gbit/s, 7,599 packets, SHA-256 verified;
  - node3: 6.51 Gbit/s, 7,599 packets, SHA-256 verified;
  - node4: 5.68 Gbit/s, 7,599 packets, SHA-256 verified.
  All four nodes had SHA-256
  `2eaedeef19814b13a780bacad6f2f4426ace87f90ecc7352cdfb2acb62326ae0`.
- The final v1 executable SHA-256 is
  `9fc7c668991110bd453b2c1896131454ace25d06567e4631557f36c4bcd1e02b`.

## Boundaries and known limits

- Fixed to the four-node ring and node1 as sender. It does not infer a general
  topology.
- Node3's path relies on node2 forwarding IP traffic on its TB4 links. If node2
  is down, node3 is not reachable by this tool even if the ring has an alternate
  path.
- Receivers are launched via SSH on the direct TB4 addresses. If node1's SSH
  known-host entries or keys are missing, the command fails before any bulk
  transfer.
- The payload itself is not encrypted by the vendor bulk transport; it is
  integrity-checked (SHA-256) on the dedicated TB4 links. The SSH control
  channel is encrypted.
- One source file/directory is copied per invocation. Directory copy is a
  merge, not a mirror; it does not remove files absent from the source.
- This is a host-to-host distribution tool, not a substitute for the
  `ttdd serve` model transport.
