# Node boot and TB4Net bootstrap scripts

## Scope

On 2026-12-15 the node-side boot and TB4Net startup files were copied from the
four M2 nodes into `node/` so the deployment is versioned with TTDD. The source
nodes are the live four-node cluster. The initially readable set was later
extended, after root access was available, with three root-owned scripts. The
credential-bearing GUI-restore helper remains excluded (see below).

Two classes of host files are included:

- **TB4Net network startup**: the per-node `tinytitan-ring.sh` and
  `tinytitan-ring-watchdog.sh` plus their LaunchDaemons, and the post-login ring helper
  (`tinytitan-ring-login.sh` and its LaunchAgent).
- **Pre-login housekeeping**: the LaunchDaemons and scripts for
  `audio-quiesce.sh` and `fan-keepalive.sh`.
- **Raw-L2 BPF access**: `tinytitan-bpf-access.sh` and its LaunchDaemon, which
  keep `/dev/bpf*` at mode `0666` after reboots.
- **Monitor telemetry agents**: per-node LaunchDaemons on nodes 2–4 that start
  `ttdd-monitor --agent --rank N` automatically. The job uses a loopback SSH
  command because macOS TCC denies a launchd-spawned process access to the
  node user's `~/Downloads/TTDD` (the agent must read `run/ttdd-rank*.metrics.json`).

The TTDD workload launcher remains [`start-ttdd.sh`](../../start-ttdd.sh) at the
repository root. The node scripts here configure the TB4 link and boot-time
housekeeping; they do not start the model service. **Update 2026-12-16:** the
pre-login
[`com.pummelchen.tinytitan-serve-agent`](../../node/README.md) LaunchDaemons now
start the four TTDD ranks; see the [autostart report](2026-12-16-ttdd-serve-autostart.md).

## Inventory and deployment mapping

The complete target paths, modes, and SHA-256 values are in
[`node/README.md`](../../node/README.md). The layout preserves deployment paths:

```
node/common/usr/local/bin/tinytitan-ring-login.sh
node/common/usr/local/bin/audio-quiesce.sh
node/common/usr/local/bin/fan-keepalive.sh
node/common/usr/local/bin/tinytitan-bpf-access.sh
node/common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring.plist
node/common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring-watchdog.plist
node/common/Library/LaunchDaemons/com.pummelchen.audio-quiesce.plist
node/common/Library/LaunchDaemons/com.pummelchen.fan-keepalive.plist
node/common/Library/LaunchDaemons/com.pummelchen.tinytitan-bpf-access.plist
node/common/Library/LaunchAgents/com.pummelchen.tinytitan-ring-login.plist
node/nodeN/usr/local/bin/tinytitan-ring.sh   (four non-interchangeable files)
node/nodeN/usr/local/bin/tinytitan-ring-watchdog.sh (four non-interchangeable files)
node/nodeN/Library/LaunchDaemons/com.pummelchen.tinytitan-monitor-agent.plist
  (nodes 2-4; node-specific rank and account paths)
```

The shared files were byte-identical on all four nodes. The per-node ring
scripts share their body but differ in the node label, `en2`/`en3` addresses,
loopback alias, and routes. The per-node watchdogs differ in the addresses they
verify. Neither set may be swapped between nodes.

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

## Monitor agent auto-start

The monitor telemetry agents are intentionally independent of `ttdd serve`.
They run as node users and are `RunAtLoad` + `KeepAlive` LaunchDaemons. A direct
launchd invocation as the node user is denied access to `~/Downloads/TTDD` by
macOS TCC (verified by a temporary LaunchDaemon reading `run/` and receiving
`Operation not permitted`), so each plist starts a loopback SSH client using the
node's own key. The remote sshd session has the required access; the client
execs `ttdd-monitor --agent --rank N` with logs under the node's
`Downloads/TTDD/logs`. The remote command first removes any orphaned
`ttdd-monitor` process, which avoids duplicates if an SSH session or prior agent
survives a supervisor restart. This is a launch-only workaround; telemetry
still uses raw TB4 L2.

`start-ttdd.sh` detects the loaded
`com.pummelchen.tinytitan-monitor-agent` LaunchDaemon and skips its older
manual agent start/stop fallback. If the daemon is not installed, the fallback
still launches agents as before.

Node2 was rebooted on 2026-12-15 after the daemon was installed; the LaunchDaemon
started the agent automatically (there were early `openFailed` retries while
BPF/ring permissions were still settling, then the agent stayed running). The
node1 monitor showed all four nodes and `n/a` for inactive prefill/decode rates.

## Boot-mode and ring-start verification

`guiboot` only enables autologin; no installed script was found for entering
the pre-GUI/login-window mode. The transition is the root operation
`sudo sysadminctl -autologin off` followed by a reboot. Node1 was transitioned
this way on 2026-12-15:

- boot completed at 21:33:56; after reboot `console=root`, Finder/Dock absent,
  and `sysadminctl -autologin status` reported `Automatic login is OFF`;
- the boot LaunchDaemon applied the TB4 ring at 21:34:10;
- the first SSH login after boot was at 21:34:18, and its ring helper reported
  `ring already up`.

That ordering verifies the ring comes up from the boot LaunchDaemon without a
GUI login or the SSH-triggered fallback. Nodes 2 and 4 show the same automatic boot
start (ring applied roughly 12 seconds after boot), and the per-node watchdog
rechecks the addresses every 60 seconds.

## BPF device permissions

The raw-L2 transport and `ttdd-monitor` open `/dev/bpf*` from the node account,
but macOS recreates those device nodes with mode `0600` after a reboot. The
existing manual `sudo chmod 666 /dev/bpf*` bring-up step is not persistent.
Node1's 2026-12-15 pre-GUI reboot reproduced the gap: the ring itself came up
(it runs as root), but `ttdd-monitor` failed with `openFailed("en2", 13)`
(`EACCES`) until the devices were chmodded.

`com.pummelchen.tinytitan-bpf-access` now runs
`/usr/local/bin/tinytitan-bpf-access.sh` at load and every 2 seconds, setting
the character devices to `0666`. It was installed on all four nodes; setting
`/dev/bpf3` to `0600` was observed to return to `0666` within one interval.
The initial manual chmod and the monitors' BPF access remain unchanged.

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

## Excluded credential-bearing helper

`/usr/local/sbin/guiboot-root` (mode `0700 root:wheel`) is intentionally not
copied into the repository. It is the GUI-restore helper and its source embeds
the node account password in plaintext to rewrite `/etc/kcpassword`.
`/usr/local/bin/guiboot` is its readable wrapper and depends on that helper.
Keep the helper only on the nodes; it must not be committed or published.
Moving the credential out of the script (root-owned keychain item or
operator-supplied secret) is a separate hardening task.

`/var/log/node1-loginwindow-test.log` records a prior login-window test whose
timer-based restore helper is no longer installed.
