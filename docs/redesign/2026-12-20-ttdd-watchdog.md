# TTDD cluster watchdog (2026-12-20)

`ttdd-watchdog.sh` runs on node1 and supervises the four-rank serving cluster.

## What it checks

Every 15 seconds:

- all four rank processes are alive;
- the rank-0 HTTP `/v1/models` endpoint returns 200 (health failures are
  retried once by default);
- the local `ttdd-rank0.metrics.json` is fresh while a request is active (45 s
  default stale threshold); and
- an active prefill/decode request is still making token progress (600 s
  default stall threshold so uncached 76k–1M long-context prefill/vision passes
  are not interrupted).

## Recovery

A missing/crashed rank, two consecutive health failures, stale active metrics,
or stalled progress triggers a coordinated restart:

1. TERM every `ttdd serve` rank on all four nodes, then KILL survivors.
2. Start ranks 1–3 first, then rank 0.
3. Wait up to 180 s for all four processes plus `/v1/models`.

The service mode is auto-detected from the live rank-0 command line:
`mistral-run/ttdd serve` selects Mistral (port 8089), `bin/ttdd serve` selects
Qwen (port 8080). The selected mode is stored in
`run/ttdd-watchdog-service`. `TTDD_WATCHDOG_SERVICE` forces a mode.

## Files and installation

- `ttdd-watchdog.sh` — the cluster watchdog.
- `node/install_watchdog.sh` — installs the node1 LaunchDaemon.
- `node/node1/Library/LaunchDaemons/com.pummelchen.tinytitan-watchdog.plist` —
  root LaunchDaemon (runs as the node1 user through loopback SSH because macOS
  TCC blocks launchd from directly executing the script in Downloads).

Installed as `com.pummelchen.tinytitan-watchdog`. Verified:

- active LaunchDaemon: `state = running`, `active count = 1`;
- dry-run with a forced bad port reported
  `DRY-RUN would restart: health endpoint failed 1 times`;
- normal dry-run returned 0;
- the current long prompt remained untouched and progressed
  (`prefill 829/11191` at ~5.6 tok/s) while the watchdog was active.

The restart path is installed but was not fault-injected during an active user
prompt; a live fault test would abort that prompt. Process/health/stall
detection was exercised in dry-run mode.

## Emergency fallback `ttdd-test` (explicit promotion only)

`bin/ttdd-test` and `mistral-run/ttdd-test` on all four nodes are the preserved
known-good emergency fallback. **Never promote, overwrite, or replace them
automatically** during builds, releases, deployments, verification, or agent
workflows; promotion/replacement requires an explicit user instruction. Normal
deployments update only `ttdd` and its receipt.

`start-ttdd-test.sh` in the `node1` TTDD root (`/Users/node1/Downloads/TTDD`)
pauses `com.pummelchen.tinytitan-watchdog`, stops the current ranks on
`node1`–`node4`, starts `mistral-run/ttdd-test` on ranks 0–3 (port 8089), and
probes `/v1/models`. Run `~/Downloads/TTDD/start-ttdd-test.sh --dry-run` to
inspect the plan without changing anything. Production can be restored later
by re-bootstrapping the watchdog after the fallback session is over.
