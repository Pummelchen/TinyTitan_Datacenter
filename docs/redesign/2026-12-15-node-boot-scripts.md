# Node boot and TB4Net bootstrap scripts

## Scope

On 2026-12-15 the readable node-side boot and TB4Net startup files were copied
from the four M2 nodes into `node/` so the deployment is versioned with TTDD.
The source nodes are the live four-node cluster. This record covers the copied
files and their verified syntax; it does not claim that the full root-owned node
provisioning set is reproduced.

Two classes of host files are included:

- **TB4Net network startup**: the per-node `tinytitan-ring.sh` plus its
  LaunchDaemon, the ring watchdog plist, and the post-login ring helper
  (`tinytitan-ring-login.sh` and its LaunchAgent).
- **Pre-login housekeeping**: the LaunchDaemons for `audio-quiesce.sh` and
  `fan-keepalive.sh`.

The TTDD workload launcher remains [`start-ttdd.sh`](../../start-ttdd.sh) at the
repository root. The node scripts here configure the TB4 link and boot-time
housekeeping; they do not start the model service.

## Inventory and deployment mapping

The complete target paths, modes, and SHA-256 values are in
[`node/README.md`](../../node/README.md). The layout preserves deployment paths:

```
node/common/usr/local/bin/tinytitan-ring-login.sh
node/common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring.plist
node/common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring-watchdog.plist
node/common/Library/LaunchDaemons/com.pummelchen.audio-quiesce.plist
node/common/Library/LaunchDaemons/com.pummelchen.fan-keepalive.plist
node/common/Library/LaunchAgents/com.pummelchen.tinytitan-ring-login.plist
node/nodeN/usr/local/bin/tinytitan-ring.sh   (four non-interchangeable files)
```

The shared files were byte-identical on all four nodes. The per-node ring
scripts share their body but differ in the node label, `en2`/`en3` addresses,
loopback alias, and routes; they must not be swapped between nodes.

## Behavior

`tinytitan-ring.sh` runs as a root LaunchDaemon at boot with `RunAtLoad`. It
waits for `en2` and `en3`, then applies:

- MTU 9000 and the direct TB4 peer addresses;
- the `10.44.0.N` loopback alias;
- `net.inet.ip.forwarding=1`, `net.inet.ip.check_interface=0`, TCP TSO on, and
  endpoint path-MTU discovery off;
- host and /30 routes for the other ring members. Node1/node3 use the
  node2-forwarded path for the far links; node2/node4 use their direct links.

The LaunchAgent `com.pummelchen.tinytitan-ring-login` runs only in an Aqua
session and calls the existing passwordless sudo ring bootstrap/kickstart. This
is a post-login recovery path; the boot LaunchDaemon is the normal start path.
The ring watchdog plist schedules a 60-second check; the audio/fan plists
schedule their housekeeping at load and every 60 seconds.

## Validation

Run from the repository root:

```sh
for f in node/common/usr/local/bin/*.sh node/node*/usr/local/bin/*.sh; do
  bash -n "$f" || exit 1
done
plutil -lint node/common/Library/LaunchDaemons/*.plist \
  node/common/Library/LaunchAgents/*.plist
```

The imported scripts were checked with `bash -n` and all plists with
`plutil -lint`; the SHA-256 values in `node/README.md` match the live files on
the nodes.

## Not included (root-only)

The implementation scripts below are installed as mode `0700 root:wheel`; the
node account could not read their contents, so they are not in the repository:

- `/usr/local/bin/audio-quiesce.sh`
- `/usr/local/bin/fan-keepalive.sh`
- `/usr/local/bin/tinytitan-ring-watchdog.sh`
- `/usr/local/sbin/guiboot-root` (and the GUI-only `/usr/local/bin/guiboot`
  wrapper was not in scope)
- `/var/log/node1-loginwindow-test.log` records a prior login-window test whose
  timer-based restore helper is no longer installed; the current installed
  `guiboot` path only sets autologin and schedules a GUI reboot.

Consequently the copied audio/fan/watchdog plists are service definitions, not
self-contained deployments. A follow-up needs root access to copy and
document the missing implementations and the actual pre-login mode-switch
procedure. No unverified reconstruction of those root-only scripts is included.
