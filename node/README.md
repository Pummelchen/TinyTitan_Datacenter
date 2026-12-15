# Node boot and TB4Net network bootstrap files

This directory mirrors the **readable** node-side bootstrap files installed on
the four M2 nodes as of **2026-12-15**. They are kept here so the TB4 ring
startup and the pre-login service definitions are versioned with TTDD rather
than existing only in the node root filesystem.

These are host provisioning files, not TTDD model/serving code. The TTDD
serving launcher is the separate top-level [`start-ttdd.sh`](../start-ttdd.sh).

## Layout and deployment targets

`common/` is identical on all four nodes. `nodeN/` contains the per-node
`tinytitan-ring.sh`; **the four ring scripts are not interchangeable** because
they configure that node's TB4 addresses and routes.

| Repository file | Target on each node | Mode | Source SHA-256 |
| --- | --- | --- | --- |
| `node1/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `6dcd03bceea7803c386cbc2994b6620312cf620818fe0f6c3ea029a059ae2140` |
| `node2/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `6cb17ef96672c158d6c99c7656e692205c7843801a1990eb98ffcc51208910bb` |
| `node3/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `1ef7332628197780f3afc485fcb8997655b170c0144d6d3de7f8996000d7e1b8` |
| `node4/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `c89ccc4edd461835c1e533381504c92a0542c83d2633712b344f8ddd97f87d66` |
| `common/usr/local/bin/tinytitan-ring-login.sh` | `/usr/local/bin/tinytitan-ring-login.sh` | `0755` | `81c131a0b5c1c31490cd32e6f702a42b8bd5eb9ebc78f9b365c7a50d9a2a0b39` |
| `common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring.plist` | `/Library/LaunchDaemons/` | `0644` | `7516a8ad850fa0b4039a4a21fd7af1e3680e7cd2ec4be8d8c07f103878c1a4aa` |
| `common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring-watchdog.plist` | `/Library/LaunchDaemons/` | `0644` | `99f84c8662f9f66f974995e087cefc2cce58243c14ebfb4241f1777f011dc027` |
| `common/Library/LaunchDaemons/com.pummelchen.audio-quiesce.plist` | `/Library/LaunchDaemons/` | `0644` | `04a0863a8c69ce6dca2601a4cae9ca18f9e1c31ac811b38af7d550e7935ea029` |
| `common/Library/LaunchDaemons/com.pummelchen.fan-keepalive.plist` | `/Library/LaunchDaemons/` | `0644` | `f83de27b0df6cd9f08ec2277b49a1df6ad9ba295c7c3ec14f4c4337ddf51554e` |
| `common/Library/LaunchAgents/com.pummelchen.tinytitan-ring-login.plist` | `/Library/LaunchAgents/` | `0644` | `c0d29d518421ab8619a29e2f988d51c5d76ac7bed19fe2fa7a4ec13df20d0bb1` |

## What runs when

- **TB4Net ring start:** `tinytitan-ring.sh` runs at boot from
  `com.pummelchen.tinytitan-ring.plist` (`RunAtLoad`). It waits for `en2`/`en3`,
  assigns the direct TB4 link addresses and the `10.44.0.N` loopback alias,
  enables IP forwarding, sets the TB4 routing table, and enables TSO/MTU
  settings. It logs to `/var/log/tinytitan-ring.log`.
- **TB4Net watchdog:** `com.pummelchen.tinytitan-ring-watchdog.plist` schedules
  `/usr/local/bin/tinytitan-ring-watchdog.sh` every 60 seconds. The watchdog
  implementation script is **not included** (see below).
- **After a GUI login:** `com.pummelchen.tinytitan-ring-login.plist` is an Aqua
  LaunchAgent. `tinytitan-ring-login.sh` bootstraps/kickstarts the ring
  LaunchDaemon with the existing passwordless sudo rule. It is a post-login
  recovery path, not a boot requirement.
- **Pre-login housekeeping:** `audio-quiesce.sh` and `fan-keepalive.sh` are
  scheduled by their LaunchDaemons at run load and every 60 seconds. Their
  readable plists are included; their root-only implementation scripts are not.
  The audiomxd quiesce daemon keeps audio stopped while the console is
  `root`/`_mbsetupuser`; the fan daemon keeps the manual fan target applied
  before any GUI session.

## Install / restore

From a checkout of this repository, on each node as an admin user with root
access:

1. Install the common files under `/usr/local/bin`, `/Library/LaunchDaemons`,
   and `/Library/LaunchAgents`.
2. Install **that node's** `nodeN/usr/local/bin/tinytitan-ring.sh`.
3. Keep owner `root:wheel` and the modes above; LaunchDaemons must be readable
   by launchd.
4. Reboot into the desired login-window/GUI mode. Root is required for the mode
   change.

Do not copy one node's ring script over another's.

## Verification

The included shell files pass `bash -n`; the plists pass `plutil -lint`:

```sh
for f in node/common/usr/local/bin/*.sh node/node*/usr/local/bin/*.sh; do
  bash -n "$f" || exit 1
done
plutil -lint node/common/Library/LaunchDaemons/*.plist \
  node/common/Library/LaunchAgents/*.plist
```

The SHA-256 values above were checked against the live node files with
`shasum -a 256`; the per-node ring scripts differ only by that node's
addresses/routes and log labels. The shared files were byte-identical on all
four nodes.

## Known gaps: root-only installed files

These files exist on the nodes at the listed paths with mode `0700 root:wheel`
and could not be read into this repository from the node account:

- `/usr/local/bin/audio-quiesce.sh`
- `/usr/local/bin/fan-keepalive.sh`
- `/usr/local/bin/tinytitan-ring-watchdog.sh`
- `/usr/local/sbin/guiboot-root` (GUI restore helper; `/usr/local/bin/guiboot`
  is its readable wrapper)
- The pre-login mode toggle script itself. The installed `guiboot` path only
  configures **autologin** (`/etc/kcpassword` plus `autoLoginUser`) and schedules
  a GUI reboot; it has no pre-login mode. `/var/log/node1-loginwindow-test.log`
  records an older login-window test whose restore timer is no longer installed.

Because `tinytitan-ring-watchdog.sh`, `audio-quiesce.sh`, and `fan-keepalive.sh`
are absent here, the corresponding plists are only service definitions and are
not self-contained. They must not be deployed without their root-owned scripts.
The readable set is still sufficient to reconstruct/verify the TB4 interface and
route setup.

The existing source has topology-specific addresses embedded; do not publish
these files to an untrusted public mirror without sanitizing them.

## Related

- [Node boot/TB4Net script design record](../docs/redesign/2026-12-15-node-boot-scripts.md)
- TB4Net bulk copy tool: [`ttdd-tb4-copy`](../docs/redesign/2026-12-15-ttdd-tb4-copy.md)
