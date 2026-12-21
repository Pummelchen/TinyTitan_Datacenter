# TTDD pre-GUI autostart and supervised ranks (2026-12-16)

## Result

TTDD now starts itself on all four nodes after a reboot in pre-GUI mode. The
root LaunchDaemon `com.pummelchen.tinytitan-serve-agent` runs on every node,
launches the rank through the node's loopback SSH session (the same TCC
workaround used by `ttdd-monitor`), and is `RunAtLoad` + `KeepAlive` with a
60-second `ThrottleInterval`.

A per-rank shell supervisor watches the rank PID. When the rank exits, the
supervisor waits 60 seconds before calling `start-ttdd.sh` again. Rank 0 binds
`0.0.0.0`; ranks 1–3 stay on loopback. The OpenCode provider continues to use
Node1's IPv4 endpoint `http://10.43.1.103:8080/v1`.

The final reboot test ran with all four nodes in pre-GUI mode (`console=root`,
no `autoLoginUser`). All four LaunchDaemons reached `state = running`, the
cluster served `/ready` HTTP 200, and a real chat completion returned `OK`.

## What changed

- `start-ttdd.sh` accepts `TTDD_RANK` and matches both absolute and relative
  `ttdd` serve command paths when replacing an old rank.
- `ttdd-serve-supervisor.sh` calls `start-ttdd.sh`, waits for the rank PID, then
  waits 60 seconds after an exit before retrying. It also removes an older
  supervisor for the same rank if the LaunchDaemon/SSH connection raced.
- Four per-node `com.pummelchen.tinytitan-serve-agent.plist` files start the
  supervisor through `/usr/bin/ssh` as the node account. The job uses the
  node's own `id_ed25519` key and a `127.0.0.1` known-host entry.
- `node/install_serve_agent.sh` copies the launchers, verifies loopback SSH,
  installs the per-node plist as root, and bootstraps the LaunchDaemon. It
  accepts `NODE_PASSWORD` or prompts for the node password.
- All four LaunchDaemons and the user launchers were installed on 2026-12-16.
  The installed plist and script hashes are recorded in `node/README.md`.

## Crash backoff and the startup-barrier limitation

A killed rank is restarted by its supervisor after 60 seconds. Measured on
node4/rank3: the rank was killed at 23:57:04, the supervisor logged the exit at
23:57:09, and the replacement was running at 23:58:11 (67 seconds after the
kill).

However, **a lone worker restart does not recover a live cluster**. After that
restart rank3 stayed at 98% CPU with no model load and no worker-ready line;
`/ready` still returned 200 while a chat request hung. The runtime's startup
`checkpointBarrier(position: 0)` is only reached once at startup. A restarted
worker waits there while rank 0 is already serving requests. Killing all four
ranks let all four supervisors restart them together; the cluster was ready in
about 90 seconds and returned a chat completion again.

This is a TTDD runtime limitation, not a supervisor failure. The supervisors
restart a crashed rank, but single-node crash recovery needs either a runtime
rejoin path or a cluster-wide watchdog that restarts all four ranks together.
The current autostart was verified for an all-node reboot and for a coordinated
all-rank restart.

## Addressing

- Node1 LAN IPv4: `10.43.1.103` (persisted across the reboot tests). The
  OpenCode `ttdd` provider uses `http://10.43.1.103:8080/v1`.
- Node1 Tailscale IPv4: `100.121.201.101`. It was created on 2026-11-29 and
  persisted across all reboot tests; Tailscale documents these addresses as
  stable while the node remains registered ([Tailscale IP assignment
  docs](https://tailscale.com/docs/concepts/ip-and-dns-addresses)). No local
  Tailscale CLI can choose a different address; that requires the admin/API
  path, for which no token was available. No change was made.
- `http://100.121.201.101:8080/health` also returned 200 after the final boot.

## Operation notes

- Install/load on all four nodes:

  ```sh
  NODE_PASSWORD='...' node/install_serve_agent.sh
  ```

  Omit `NODE_PASSWORD` to be prompted by `ssh -t` on each node.
- Do **not** use `guiboot --check` as a mode inspection command. On 2026-12-16
  it wrote `/etc/kcpassword` and enabled `autoLoginUser` on nodes 2–4 even with
  `check=1`; `sudo sysadminctl -autologin off` restored pre-GUI mode. Inspect
  with `defaults read /Library/Preferences/com.apple.loginwindow autoLoginUser`
  and `stat -f %Su /dev/console` instead.
