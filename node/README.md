# Node boot and TB4Net network bootstrap files

This directory mirrors the node-side bootstrap files installed on the four M2
nodes as of **2026-12-16**, except for the credential-bearing GUI helper noted
below. They are kept here so the TB4 ring startup and the pre-login service
definitions are versioned with TTDD rather than existing only in the node root
filesystem.

These are host provisioning files, not TTDD model/serving code. The TTDD
serving launcher is the separate top-level [`start-ttdd.sh`](../start-ttdd.sh);
the pre-login supervisor is [`ttdd-serve-supervisor.sh`](../ttdd-serve-supervisor.sh).

## Layout and deployment targets

`common/` is identical on all four nodes. `nodeN/` contains that node's
`tinytitan-ring.sh` and `tinytitan-ring-watchdog.sh`; **the per-node ring and
watchdog scripts are not interchangeable** because they verify/configure that
node's TB4 addresses.

| Repository file | Target on each node | Mode | Source SHA-256 |
| --- | --- | --- | --- |
| `node1/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `6dcd03bceea7803c386cbc2994b6620312cf620818fe0f6c3ea029a059ae2140` |
| `node2/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `6cb17ef96672c158d6c99c7656e692205c7843801a1990eb98ffcc51208910bb` |
| `node3/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `1ef7332628197780f3afc485fcb8997655b170c0144d6d3de7f8996000d7e1b8` |
| `node4/usr/local/bin/tinytitan-ring.sh` | `/usr/local/bin/tinytitan-ring.sh` | `0755` | `c89ccc4edd461835c1e533381504c92a0542c83d2633712b344f8ddd97f87d66` |
| `common/usr/local/bin/tinytitan-ring-login.sh` | `/usr/local/bin/tinytitan-ring-login.sh` | `0755` | `81c131a0b5c1c31490cd32e6f702a42b8bd5eb9ebc78f9b365c7a50d9a2a0b39` |
| `common/usr/local/bin/audio-quiesce.sh` | `/usr/local/bin/audio-quiesce.sh` | `0700` | `50b5d2ece1ffcc20332b49fefa6b5113c269a5a67ab39f89b5e0949392f1de10` |
| `common/usr/local/bin/fan-keepalive.sh` | `/usr/local/bin/fan-keepalive.sh` | `0700` | `d41d50ff04ad4c96f013fd7856fdcbc945955f7293829598c62f1ce1207c715e` |
| `common/usr/local/bin/tinytitan-bpf-access.sh` | `/usr/local/bin/tinytitan-bpf-access.sh` | `0700` | `c66c83ea09ffd5845490026cb5d39154e596ce133a95a3141f15248feac56eec` |
| `node1/usr/local/bin/tinytitan-ring-watchdog.sh` | `/usr/local/bin/tinytitan-ring-watchdog.sh` | `0700` | `9b6e18a6c75a00501eb8bd162bb12fc03c3eea71ca9e29144460eb4636ecc3e7` |
| `node2/usr/local/bin/tinytitan-ring-watchdog.sh` | `/usr/local/bin/tinytitan-ring-watchdog.sh` | `0700` | `562cd206b40ac4d111c542a9c37412140f306b89f8d9f0151222229183ca6c07` |
| `node3/usr/local/bin/tinytitan-ring-watchdog.sh` | `/usr/local/bin/tinytitan-ring-watchdog.sh` | `0700` | `48d71f335f62f656dda0ce9b270313ad9cd92c150fb30dc16a8a48641540b538` |
| `node4/usr/local/bin/tinytitan-ring-watchdog.sh` | `/usr/local/bin/tinytitan-ring-watchdog.sh` | `0700` | `50b0bcd1eca459c0b55cee13ffd606655f8d27cb3d831d0406cce0348dc0fe69` |
| `common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring.plist` | `/Library/LaunchDaemons/` | `0644` | `7516a8ad850fa0b4039a4a21fd7af1e3680e7cd2ec4be8d8c07f103878c1a4aa` |
| `common/Library/LaunchDaemons/com.pummelchen.tinytitan-ring-watchdog.plist` | `/Library/LaunchDaemons/` | `0644` | `99f84c8662f9f66f974995e087cefc2cce58243c14ebfb4241f1777f011dc027` |
| `common/Library/LaunchDaemons/com.pummelchen.audio-quiesce.plist` | `/Library/LaunchDaemons/` | `0644` | `04a0863a8c69ce6dca2601a4cae9ca18f9e1c31ac811b38af7d550e7935ea029` |
| `common/Library/LaunchDaemons/com.pummelchen.fan-keepalive.plist` | `/Library/LaunchDaemons/` | `0644` | `f83de27b0df6cd9f08ec2277b49a1df6ad9ba295c7c3ec14f4c4337ddf51554e` |
| `common/Library/LaunchAgents/com.pummelchen.tinytitan-ring-login.plist` | `/Library/LaunchAgents/` | `0644` | `c0d29d518421ab8619a29e2f988d51c5d76ac7bed19fe2fa7a4ec13df20d0bb1` |
| `node2/Library/LaunchDaemons/com.pummelchen.tinytitan-monitor-agent.plist` | `/Library/LaunchDaemons/` | `0644` | `181e3942e7821ef9a93f8b6f0d6805a4931e746f07b2e834c4342c69dfc0b8f1` |
| `node3/Library/LaunchDaemons/com.pummelchen.tinytitan-monitor-agent.plist` | `/Library/LaunchDaemons/` | `0644` | `13b89d90ba1e86a4ad231e800fcb6cc8d1c23c0d0bf53659a0b1f9ff3cf43c0e` |
| `node4/Library/LaunchDaemons/com.pummelchen.tinytitan-monitor-agent.plist` | `/Library/LaunchDaemons/` | `0644` | `38fd89879e9e31cc0ba262aff02c98e4c541f6db5eb789bb11d0c94e49e94c74` |
| `common/Library/LaunchDaemons/com.pummelchen.tinytitan-bpf-access.plist` | `/Library/LaunchDaemons/` | `0644` | `618649bc6b63e5bc100e5176c4f879ddb3f128386815b3c968001c3f3550ffc0` |
| `start-ttdd.sh` | `~/Downloads/TTDD/start-ttdd.sh` | `0755` | `96f56a2e9febcbe341aae2f258f3b5a7534dc6117007d6997f1d2ea8aae8f114` |
| `ttdd-serve-supervisor.sh` | `~/Downloads/TTDD/ttdd-serve-supervisor.sh` | `0755` | `e26f018191b86f3009670ca5b3c9504f89b202740c861702205aed7ee7705e0c` |
| `node1/Library/LaunchDaemons/com.pummelchen.tinytitan-serve-agent.plist` | `/Library/LaunchDaemons/` | `0644` | `33f9db7e5fd523649363db936dd37e165b44ba983b3185bd9be386eaf353a18a` |
| `node2/Library/LaunchDaemons/com.pummelchen.tinytitan-serve-agent.plist` | `/Library/LaunchDaemons/` | `0644` | `d38021e65eb30256b227b61b4d4f03cf42b77fd67b135363ee950aa02b8d4c5e` |
| `node3/Library/LaunchDaemons/com.pummelchen.tinytitan-serve-agent.plist` | `/Library/LaunchDaemons/` | `0644` | `c3feff1cc176e77cfa35055695e54f6ca97910cfa3a129a984cd90e8aa9ed5d2` |
| `node4/Library/LaunchDaemons/com.pummelchen.tinytitan-serve-agent.plist` | `/Library/LaunchDaemons/` | `0644` | `c7dfe3a25e2e8a907c4168fbc2fb878b047af65fb3f66c294e0d42a7a24fd6c1` |

## What runs when

- **TB4Net ring start:** `tinytitan-ring.sh` runs at boot from
  `com.pummelchen.tinytitan-ring.plist` (`RunAtLoad`). It waits for `en2`/`en3`,
  assigns the direct TB4 link addresses and the `10.44.0.N` loopback alias,
  enables IP forwarding, sets the TB4 routing table, and enables TSO/MTU
  settings. It logs to `/var/log/tinytitan-ring.log`.
- **TB4Net watchdog:** `com.pummelchen.tinytitan-ring-watchdog.plist` schedules
  `/usr/local/bin/tinytitan-ring-watchdog.sh` every 60 seconds. On each node the
  watchdog checks that node's `10.44.0.N`, `en2`, and `en3` addresses are
  present and reruns that node's `tinytitan-ring.sh` if not.
- **After a GUI login:** `com.pummelchen.tinytitan-ring-login.plist` is an Aqua
  LaunchAgent. `tinytitan-ring-login.sh` bootstraps/kickstarts the ring
  LaunchDaemon with the existing passwordless sudo rule. It is a post-login
  recovery path, not a boot requirement.
- **Pre-login housekeeping:** `audio-quiesce.sh` and `fan-keepalive.sh` are
  scheduled by their LaunchDaemons at run load and every 60 seconds. The
  audiomxd quiesce daemon keeps audio stopped while the console is
  `root`/`_mbsetupuser`; the fan daemon keeps the manual fan target applied
  before any GUI session.
- **Raw-L2 BPF access:** macOS recreates `/dev/bpf*` with mode `0600` after a
  reboot, while `ttdd-monitor` and the TTDD raw-L2 transport open them as the
  node user. `com.pummelchen.tinytitan-bpf-access` runs
  `/usr/local/bin/tinytitan-bpf-access.sh` at load and every 2 seconds to set
  the device nodes to `0666`. This was added after the 2026-12-15 node1 reboot
  caused `ttdd-monitor` to fail with `openFailed("en2", 13)`.
- **Monitor telemetry agents:** `com.pummelchen.tinytitan-monitor-agent` is a
  per-node LaunchDaemon on nodes 2–4. It must run the agent from an SSH session
  because macOS TCC denies a launchd-spawned process access to
  `~/Downloads/TTDD` (the agent must read `run/ttdd-rank*.metrics.json`). The
  job is therefore `/usr/bin/ssh` to the node's own loopback address with the
  node account's key, and the remote command kills any orphaned
  `ttdd-monitor` agent before `exec`ing the new one. It is `RunAtLoad` +
  `KeepAlive`; the agent restarts after a crash or SSH disconnect. This is a
  launch-only workaround; telemetry still uses raw TB4 L2 and the monitor still
  makes no SSH connections. `start-ttdd.sh` detects the loaded LaunchDaemon and
  does not start or stop a second agent; if the daemon is not present, its
  existing agent-launch fallback still applies.
- **TTDD serve agents:** `com.pummelchen.tinytitan-serve-agent` runs on all four
  nodes. Like the monitor agent, it starts a loopback SSH client as the node
  account because a direct launchd-spawned process cannot read
  `~/Downloads/TTDD` under macOS TCC. The remote command runs
  `ttdd-serve-supervisor.sh --rank N`, which calls `start-ttdd.sh` with
  `TTDD_RANK=N` and waits for that rank PID. After a rank exit the supervisor
  waits 60 seconds before relaunching it; the LaunchDaemon is `RunAtLoad` +
  `KeepAlive` with a 60-second `ThrottleInterval`. Rank 0 is started with
  `TTDD_BIND_HOST=0.0.0.0` and the insecure-bind opt-in so the MacBook/OpenCode
  can reach `http://10.43.1.103:8080/v1`; ranks 1–3 stay on loopback. All four
  nodes boot pre-GUI with this job.

## Install / restore

From a checkout of this repository, on each node as an admin user with root
access:

1. Install the common files under `/usr/local/bin`, `/Library/LaunchDaemons`,
   and `/Library/LaunchAgents`.
2. Install **that node's** `nodeN/usr/local/bin/tinytitan-ring.sh`.
3. Install **that node's** `nodeN/usr/local/bin/tinytitan-ring-watchdog.sh`.
4. On nodes 2–4, install **that node's**
   `nodeN/Library/LaunchDaemons/com.pummelchen.tinytitan-monitor-agent.plist`.
   The node account needs its `~/.ssh/id_ed25519` public key in its own
   `authorized_keys` and the loopback host key in `~/.ssh/known_hosts`.
5. Copy `start-ttdd.sh` and `ttdd-serve-supervisor.sh` to
   `~/Downloads/TTDD/`, then install **that node's**
   `nodeN/Library/LaunchDaemons/com.pummelchen.tinytitan-serve-agent.plist`.
   The same loopback SSH prerequisites apply. `node/install_serve_agent.sh`
   automates this step for all four nodes and can take the node password in
   `NODE_PASSWORD` or prompt per node. It was run with the current versions on
   2026-12-16; all four jobs were loaded and verified.
6. Keep owner `root:wheel` and the modes above; LaunchDaemons must be readable
   by launchd.
7. Reboot into the desired login-window/GUI mode. Root is required for the mode
   change.

Do not copy one node's ring or watchdog script over another's.

## Pre-GUI mode and automatic ring start

The installed `guiboot` path only enables autologin and schedules a GUI reboot;
there is no installed script for entering the pre-GUI/login-window mode. That
transition is the root operation:

```sh
sudo sysadminctl -autologin off   # verify: sysadminctl -autologin status
sudo shutdown -r now
```

All four nodes were verified in pre-GUI mode (`console=root`, no `autoLoginUser`)
after the final reboot; the serve LaunchDaemons reached their running state
without a GUI login. **Do not use `guiboot --check` as a pre-GUI inspection
command:** on 2026-12-16 it wrote `/etc/kcpassword` and set `autoLoginUser` even
with `check=1`. If that happens, run `sudo sysadminctl -autologin off` before
the next reboot. Inspect with `defaults read
/Library/Preferences/com.apple.loginwindow autoLoginUser` instead.

Node1 was transitioned this way on 2026-12-15. After the reboot its console was
`root` with no Finder/Dock and `Automatic login is OFF`. The boot LaunchDaemon
applied the TB4 ring at 21:34:10; the first SSH login (and therefore
`~/.ssh/rc`) did not occur until 21:34:18, and its log reported `ring already
up`. The boot had completed at 21:33:56. This demonstrates the ring starts
automatically at boot without a GUI login or an SSH-triggered fallback. Nodes 2
and 4 likewise applied the ring a few seconds after their pre-GUI boot, and the
watchdog rechecks it every 60 seconds.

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

## Excluded credential-bearing helper

`/usr/local/sbin/guiboot-root` (mode `0700 root:wheel`) is intentionally not
copied into this repository. It is the GUI-restore helper; its source embeds
the node account password in plaintext in order to rewrite `/etc/kcpassword`.
`/usr/local/bin/guiboot` is its small readable wrapper and depends on that
helper. Keep this file only on the nodes; do not commit or publish it. A future
hardening step should move the autologin credential out of the script (for
example, to a root-only keychain item or an operator-supplied secret).

`/var/log/node1-loginwindow-test.log` records an older login-window test whose
restore timer is no longer installed.

The existing source has topology-specific addresses embedded; do not publish
these files to an untrusted public mirror without sanitizing them.

## Related

- [Node boot/TB4Net script design record](../docs/redesign/2026-12-15-node-boot-scripts.md)
- TB4Net bulk copy tool: [`ttdd-tb4-copy`](../docs/redesign/2026-12-15-ttdd-tb4-copy.md)

## Cluster watchdog (2026-12-20)

- `ttdd-watchdog.sh` (installed at `~/Downloads/TTDD/ttdd-watchdog.sh`) runs on
  node1 as the `com.pummelchen.tinytitan-watchdog` LaunchDaemon. It monitors all
  four rank processes, rank-0 `/v1/models` health, and live prefill/decode
  progress from `ttdd-rank0.metrics.json`; it restarts all four ranks on
  crashes, worker timeouts, health failures, or stalled active generation.
- `node/install_watchdog.sh` installs/copies the script and the node1 plist, and
  loads the daemon through root.
- The plist deliberately launches the script through loopback SSH (`ssh
  node1@127.0.0.1`) because direct launchd execution from the Downloads tree
  is blocked by macOS TCC.
- Mode is auto-detected: `mistral-run/ttdd serve` → Mistral on port 8089,
  `bin/ttdd serve` → Qwen on port 8080. `TTDD_WATCHDOG_SERVICE` overrides it.
