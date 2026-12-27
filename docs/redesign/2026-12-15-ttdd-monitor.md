# TTDD four-node monitor

## Purpose

`ttdd-monitor` is a standalone terminal executable in this repository. One
instance runs on node1 and displays four labelled node panels.

The monitor has three switchable views:

- **NOW**: a 2×2 grid of rounded, translucent-looking dark cards. Each card
  has a `nodeN • SSH • Swap used/total` or `nodeN • TB4 • Swap used/total`
  header and a green latency status (`● 0.8 ms`), followed by the eight hardware
  gauge rows: RAM, SOC, GPU, ANE, P-CPU, E-CPU, TB4Net and SSD. The cluster
  section above the grid shows `Cluster Prefill` and `Cluster Decode` on separate
  lines indented two columns, with one blank line above Prefill and two blank lines
  below Decode. The v89 renderer uses rank-0 metrics and hardware-style bars with
  a 25 tok/s maximum and numeric rates beside the right end of each bar. Cluster
  label text is indented two additional spaces to align with node1’s header, while
  gauge columns and rate indicators remain unchanged. NOW cards are capped at 12 rows with eight content
  rows, so the duplicate per-card cluster rows are removed and the layout uses
  fewer vertical lines. Group separators remain after ANE, E-CPU and TB4Net
  (omitted in the monochrome theme). P-CPU and E-CPU are adjacent. No TTDD
  state/age row is rendered. Each hardware gauge has 20 cells (filled count is
  ceil(ratio × 20)), no brackets, and a right-aligned integer percentage;
  CPU/GPU/ANE power readouts are not displayed. When the IOReport subscription
  or a delta sample is unavailable, the CPU gauges render `n/a` rather than a
  confident 0% (same rule as the GPU gauge). Below the four cards are two
  full-width rolling-usage lines: one `TOKENS (1 Month)` line for the 365/12-day
  token totals and cache-hit percentage, and one `Cost USD` line priced with
  the served (or latest-recorded) model's rates.
- **HISTORY**: a large vertical-bar chart of the last five minutes for one
  selected 100%-ceiling metric per node, with a current-values summary line and
  the same text readouts. Keys `1`–`8` select RAM, SOC, GPU, ANE, P-CPU,
  E-CPU, TB4Net, or SSD. Percentage readouts are whole integers.
- **CACHE**: starts with a two-column start-page-style 20-cell gauge header
  (`Prefix Hit`, `Expert Hit`, `Prompt Hit`, `Resp Hit` on the left; `SQLite`
  physical WAL+SHM+blob quota, `KV+Idx` cluster RAM, `KV Disk` backing usage,
  and `SSD Cap` cluster storage on the right, using the same `■`/`□` neon-green
  and `■`/`░` truecolor bar format as **NOW**), followed by the nine SQLite
  cache layers grouped into four subsystem sections:
  1. `PREFIX & KV CHECKPOINTS` (`1 Persistent KV snapshot`, `2 Block prefix trie`)
  2. `EXPERT & WEIGHT RESIDENCY` (`3 Expert warm-preload`, `4 Expert hotness seed`, `7 Quantized weights`)
  3. `PROMPT, GRAMMAR & TOOLS` (`5 Tokenization/template`, `6 XGrammar grammar`, `9 Tool catalog`, plus `RAM/SSD/TOK` sub-cache hit rates when recorded)
  4. `EXACT RESPONSE DEDUP` (`8 Exact response`)
  Every per-node cell renders a compact bar + hit-rate `%` + compact `hits/misses`
  count (or `DISABLED`, `STALE`, `--`), and the bottom storage block renders
  per-node bars and figures for `SQLITE QUOTA / ENTRIES`, `KV PROFILE`
  (`8b/16b 4s 1M [DCP]` or `8b/8b 4s 1M [4x1M]`), `KV + INDEXER RAM` (including
  the C3 cold-row cache), `KV DISK / BACKING`, and `NODE SSD FREE`, sharing the
  full `[n] [h] [c] [r] [q] [t]` footer with **NOW**. An idle node whose KV
  heartbeat is gated off stays `LIVE` while its telemetry link is fresh
  (NB-136), and freshness is computed from the producing node's local age plus
  the monotonic link age so remote NTP skew never misreports the state (NB-150).

The visual palette is truecolor: global background `#090F17`, card background
`#101624`, card border `#000000` (black), summary rules `#A9B2CB`, card rules
`#9BADC1`, primary text `#ECEEF2`/`#E5E7F0`, secondary `#959DAC`, muted
`#9FA6AF`, header labels `#7FA2CF`, green `#92E9A3`, GPU cyan `#54E1F0`,
ANE/TB4 teal `#4DC4B9`, CPU lavender `#CEAFF1`, RAM/SSD amber `#F4C771`, and
empty gauge cells `#555B67`. The interactive terminal background is forced to
the same `#090F17` value, including the terminal window default via OSC 11,
and restored on exit.

The monitor starts in the classic two-color black/neon-green theme: both the
terminal and card backgrounds are truecolor black (`#000000`), and every
foreground, rule, gauge fill and status uses one truecolor neon green
(`#39FF14`); card borders stay black so the node boxes have no visible outer
outline. Bold is removed in this mode, so titles, labels and gauge
values do not acquire a second green intensity. Empty gauge cells are outlined
`□` (filled cells remain `■`), matching the older minimal monitor rather than
the dotted `░` cells. No red, amber, or additional green shades remain.
Pressing `t` switches to the truecolor layout theme and back. The footer
advertises the key as `[t] Theme`.

The renderer keeps a previous-frame snapshot in `Terminal`; after the first
frame it emits only lines whose content changed, so the one-second refresh does
not repaint unchanged card borders, rules, labels, or blank rows. Each partial
or full update is wrapped in DEC synchronized-output markers (ignored by
terminals that do not support mode 2026). A theme switch or terminal background
change invalidates the snapshot and forces one full repaint. The black/green
theme also uses truecolor black and one truecolor green instead of ANSI palette
codes; macOS Terminal flashed repeatedly when that theme used ANSI 92/40, while
the truecolor layout theme did not. Together these avoid whole-screen flashes on
the one-second refresh.

The monochrome theme also omits the group-separator underlines. In the color
theme those rules use colon-form `SGR 58`; the semicolon form `58;2;…` was parsed
by Terminal.app as `SGR 2` (faint), which made some filled gauge cells render as
a second, darker green. `Terminal.draw` now emits `SGR 0` plus the frame
background at the start of every line, both in full frames and incremental
updates, so no intensity or underline state can leak from one changed line to
another. With the monochrome theme active, neon frames contain only foreground
`#39FF14`; no `SGR 2`, `SGR 4`, or `SGR 58` remains.

The lower pair of panels shows node3 and node4. The app does not use SSH, HTTP,
or Wi-Fi for telemetry. The top line shows `TTDD / CLUSTER MONITOR v90 · SERVING <model>`, with
the live dot, `N/4 ONLINE` and poll interval at the right. The former
`NODE`/`TRANSPORT`/`HISTORY`/`TB4 MAX`/`SSD MAX` subheader and its rule were
removed in v46. The remaining blank line between the title rule and the cards
was removed in v54, so the four cards start immediately below the title rule
and their two panel rows move up one more line. v55 inserts a blank row between
the four cards and the rolling usage lines, moving those two lines down one
line while the footer remains anchored. The footer shows
`[n] Now  [h] 5m History  [c] Cache  [r] Reset  [q] Quit  [t] Theme` and
`TB4 polling • Wi-Fi disabled`. `--version` prints `TTDD Monitor v90`. The
per-node agent supervisors use a loopback SSH launch (not telemetry); that
workaround is described below.

## Served-model discovery

TTDD writes the active model ID into `ttdd-rankN.metrics.json` from
`TTDDLiveMetrics`. The monitor reads that field from the local live metrics file
without guessing or calling the HTTP API. Its title line renders
`v90 · SERVING Mistral 5 Nano` or `v90 · SERVING Qwen 3.8`; the dot is the
spacer after the build number. One blank row now sits above the node1 card row
so the node block starts one line lower. The single `Cost USD` row is priced
with the served model's rates (falling back to the latest recorded ledger
model, then Qwen 3.8); when another model becomes active, the row is re-priced
automatically. Both models still accumulate in the shared rolling ledger
(`ttdd-usage.jsonl`); per-model totals are derived from the ledger, and if it
is unavailable the summary totals are billed under the served (or
latest-recorded) model, defaulting to Qwen 3.8. Model detection spawns no
subprocesses: it reads the live metrics file, the watchdog service/pidfile
markers, and a rate-limited (5 s) structured `sysctl(KERN_PROCARGS2)` process
scan instead of forking `/usr/bin/pgrep` every tick (NB-141).

Verified with the Mistral server: the metrics file reported
`model: "mistral-5-nano"` and the monitor rendered `SERVING Mistral 5 Nano`
with the `Cost USD` row priced at Mistral 5 Nano rates.

## Rolling token and cost lines

TTDD rank 0 persists each billable request in `ttdd-usage.jsonl` under the
metrics/run directory and rewrites `ttdd-usage-monthly.json` once per second.
The summary covers a rolling `365/12`-day window: on every timer tick, old
requests fall out, the totals are recomputed, and the JSON is atomically
replaced. The same ledger now backs `/v1/usage`, so a restart keeps the retained
window. `--usage-file PATH` overrides the default local summary lookup.

The monitor renders two lines below the four cards:

```text
TOKENS (1 Month)  Total 1.35M   Input 1.25M   Cache Hit 16%   Cached Input 200K   Cached Write 50K   Output 100K
Cost USD          Total $0.14   Input $0.11              Cached Input $0.00              Output $0.03
```

The category labels are column-aligned across both lines; the cost line leaves
the Cache Hit and Cached Write columns blank, and its `Input` column bills
input plus internal cache-write tokens at the normal input rate. The rolling
`365/12`-day window is displayed as
`(1 Month)`. Token counts above 999 use compact `K`, `M`, `B`,
`T`, `P`, or `E` units with trailing zeros removed (`1K`, `1M`, `1.86M`), so
the columns stay aligned as counts grow. Cost values remain two-decimal dollars.

`Cache Hit` is `cache_read_tokens / (input_tokens + cache_read_tokens +
cache_write_tokens)`, rounded to a whole percent. Displayed dollar amounts use two
decimal places ($0.00); per-category cents are allocated by largest remainder
so the displayed components sum to the rounded total. The cost rates are
Qwen3.8 Flash per 1M tokens: input
$0.150, output $0.470, cache read $0.016 (implicit
and explicit reads share the rate), and cache write $0.200 (explicit cache
creation). Mistral 5 Nano per 1M tokens: input $0.105, output $0.300, cache
read $0.0125, and cache write $0.105. Mistral has no separate cache-creation
fee; its cache-write tokens use the normal uncached-input rate. The monitor
derives per-model totals from the `ttdd-usage.jsonl` records, filtered to the
summary's rolling window; the served/recorded model name selects Mistral 5
Nano pricing when it contains `mistral` or `nemochonk`, otherwise Qwen 3.8
pricing. If the per-request ledger is unavailable, the summary totals are
billed under the served (or latest-recorded) model, defaulting to Qwen 3.8. No
historical per-request usage existed before this deployment, so
the rolling window starts with the first persisted request. The monitor reads
the local summary and its sibling ledger, not the HTTP service, preserving the
raw-L2 telemetry path.

## Node latency instead of per-card ONLINE

The aggregate header still reports `N/4 ONLINE`, but each card header displays
latency in milliseconds:

- **node1**: the header tag is `SSH`. The monitor runs on node1 and measures
  the SSH control path back to the MacBook that launched it. `SSH_CONNECTION`
  supplies the client address; three TCP connects to that address on port 22
  are measured and the median is displayed. If the monitor was not launched
  over SSH, or the probes time out, the card shows `-- ms`.
- **nodes 2–4**: the header tag is `TB4`. `TelemetryCollector` sends a poll and
  the agent broadcasts a minimal pong frame before it encodes the telemetry
  sample. The displayed value is the poll-to-pong RTT over the TB4Net raw-L2
  path; it includes agent wakeup and any forwarding hops but not the sample
  JSON. In the current setup the direct neighbors measured ~0.8 ms and the
  two-hop node ~1.3 ms. This is an application-observed raw-L2 ping, separate
  from the C-level `bench-ring` p50 of about 0.17–0.26 ms.

Offline cards continue to show `● OFFLINE`; a card that is online but has no
latency sample shows `-- ms`.

The 2×2 grid is recomputed from the terminal size on every refresh. At the
target width the app leaves a two-column margin and a two-column center gap;
the remaining 130 columns split into two 64-column cards. Panel heights split
the rows left after the header rows, the cluster section (two metric lines plus
three spacing rows), and the five-row footer allowance. NOW cards use a 12-row cap; HISTORY retains the
15-row cap and expands its focused chart. Extra vertical space expands the
focused HISTORY chart; the NOW gauges also stretch to the terminal width with
spacing that fills the panel height.
Margins leave the right frame clear of the per-line clear-to-EOL escape.

## Data path

- Hardware and TTDD status are sampled locally on each node.
- Nodes 2–4 run a headless agent (`ttdd-monitor --agent --rank N`) that
  auto-starts from a per-node LaunchDaemon, independent of `ttdd serve`.
  `start-ttdd.sh` skips its old agent start/stop fallback when that daemon is
  loaded.
- Node1 broadcasts small telemetry pulls on the dedicated TB4 interfaces `en2`
  and `en3`, using raw L2 frames with EtherType `0x88B6`. This is separate from
  the model transport's EtherType `0x88B5` and is handled by its own BPF
  descriptor.
- Agents answer a pull with a sample frame containing their local hardware
  readings and their local TTDD live-metrics JSON. Nodes forward frames around
  the ring with a two-hop TTL; the monitor deduplicates by origin and sequence.
- The pull is periodic; there is no automatic periodic sample push to node1.
- Because macOS TCC blocks a launchd-spawned process from reading the node
  user's `~/Downloads/TTDD`, the agent LaunchDaemon starts a loopback SSH
  session to the node itself and execs the agent there. This is a launch
  workaround only; no SSH or Wi-Fi carries telemetry data.

Node1 reads its own row from local hardware and the local live-metrics file.

## Native metric sources

No external monitor such as macmon is invoked. The sampler is compiled into
`TTDDMonitorNative` and reads macOS APIs directly:

- **P-CPU / E-CPU**: IOReport `CPU Stats` / `CPU Core Performance States`,
  using the `PCPU*` and `ECPU*` channels. The percentage is the average active
  residency ratio of the corresponding cores. Labels follow the channel names;
  P and E are never inferred from an ordering or from another monitor.
- **GPU**: IOKit `IOAccelerator` `PerformanceStatistics` `Device Utilization %`
  for utilization. GPU power is not displayed.
- **ANE**: a 0–100% native performance bar. It prefers IOReport PMP ANE
  performance-floor residency (`ANE0`/`ANE-BW` state channels), falls back to
  the Energy Model ANE power divided by the 8 W full-tilt estimate, and finally
  uses the AMC ANE RD/WR fabric byte counters divided by `--ane-max-gb-s`
  (default 64 GB/s). PMP outputs that are marked available but hold zero
  residency while lower-floor ANE work runs do not suppress those fallbacks.
  ANE power is used only internally for that fallback and is not displayed. The
  ANE metric is also selectable in HISTORY.
- **Memory / swap**: `sysctl` and `host_statistics64`. The RAM gauge divides
  live used memory by the memory size detected from `hw.memsize`; the ceiling is
  not hardcoded. Swap remains text.
- **TB4 links**: `getifaddrs` byte counters for the two resolved Thunderbolt
  interfaces, sampled as rates. Resolution (NB-145) is dynamic and validated:
  `TTDD_TB4_INTERFACES=enX,enY` env override first, then SystemConfiguration
  discovery of physical (non-Bridge) Thunderbolt ports, then a validated
  `en2`/`en3` fallback for hosts where discovery finds a different candidate
  count (Mac mini M2 nodes expose three TB4 ports). When no pair can be
  resolved — or a resolved interface disappears/renumbers — the gauges report
  `n/a` (`network_available` false) instead of a confident 0 rate; discovery
  retries at most every 10 s. The default percentage ceiling is the aggregate
  2 × 40 Gb/s ring capacity; override with `--tb4-gbps`.
- **SSD read/write**: IOKit `IOBlockStorageDriver` `Statistics`. The default
  read-percentage ceiling is 1.5 GB/s (the 256 GB single-NAND M2 Mac mini SSD
  ceiling); override with `--ssd-max-gb-s`.

## TTDD live status

`ttdd serve` writes an atomic JSON snapshot for its own rank to
`~/Downloads/TTDD/run/ttdd-rank<N>.metrics.json` (or `TTDD_METRICS_DIR`) at
4 Hz. The fields cover state (`idle`, `prefill`, `decode`, `stalled`, `error`),
prompt token count, actual newly-prefilled token count (cache-restored tokens
excluded), decode token count, prefill and decode elapsed time and tokens/s,
retry attempt, and last error. The cache-aware prefill count is supplied by the deployed
`9c2e7364` fix. All four ranks write their own file;
worker ranks get the same prefill/decode counts because the progress callbacks
run on every rank.

The monitor refreshes each node row after each pull. TTDD state remains in the
metrics JSON. The renderer shows `Cluster Prefill` and `Cluster Decode` on
separate lines indented two columns above the node grid, with one blank line
above Prefill and two blank lines below Decode. The v89 renderer uses rank-0
metrics and hardware-style bars against a 25 tok/s maximum, with the real tok/s
values beside the right end of each bar and gauge columns aligned to node1’s
measurement gauges. Cluster label text is indented two additional spaces to
align with node1’s header, while gauge columns and rate indicators remain
unchanged. Per-card cluster rows and state or stale-age lines are not drawn.

## Live-data rules (v18)

A metrics snapshot is used only when all of the following hold:

- the metrics file was updated within 3 seconds;
- its writer PID is still alive (checked with `kill(pid, 0)`);
- its state is `prefill` or `decode` (an active request).

A fresh idle file from a live service is not shown: when no request is active
the renderer displays `0` in the cluster metric line, and the last request's
rates do not persist. During prefill Cluster Decode is `0`; during decode both
the current decode rate and the completed prefill rate are shown. Dead processes
and stale files are ignored even if the file is syntactically valid.

Remote telemetry has a receive-age timeout of `max(2.5 s, 3 × poll interval)`.
If an agent stops answering, its hardware values, rates, and reporting count
become unavailable instead of freezing at the last frame. The monitor's local
row reads the local file directly; remote rows receive the agent's local
snapshot, so both paths use the same freshness/state/process checks.

The node-side agent auto-start and TCC workaround are documented in
[Node boot and TB4Net bootstrap scripts](2026-12-15-node-boot-scripts.md) and
`node/README.md`.

## ANE indicator verification (2026-12-15)

A standalone CoreML ANE benchmark was run on node1 with every executable op
reported as `MLNeuralEngineComputeDevice`, while the monitor native sampler was
read independently:

- 1024x1024 two-layer FP16 model, continuous load: PMP floor residency
  0.999-1.000 and AMC ANE fabric 40.6-41.1 GB/s. The v16 monitor rendered the
  ANE gauge as 100% (20/20 cells).
- 128x128 two-layer model, continuous load: PMP reported its channel available
  but held zero floor residency, while the AMC ANE fabric read about
  1.3 GB/s. v16 no longer suppresses the fallback and renders 2%
  (`1.3 / 64` rather than 0%). At the 20-cell, 5%-step bar resolution, 2%
  rounds to zero filled cells; the percentage text shows the exact integer.

The higher-load run also confirmed the other bars are not decorative:
P-CPU 5%, E-CPU 23%, RAM 24%, and remote-node values all filled exactly
`round(percent / 5)` cells. Power readouts remain absent from the display.

## v82 compact layout verification (2026-12-27)

`tools/build_ttdd_monitor.sh` built `ttdd-monitor` v82 on node1 with SHA-256
`c6141642dc8b32303d30d94fc92b83234a436d5e0f3d25ef62bdcca0e1c670f9`.
A `ttdd-monitor --once --no-color` snapshot showed one `Cluster Prefill` /
`Cluster Decode` line above the 2×2 node grid and no per-card cluster rows.
The binary was deployed to `bin/ttdd-monitor` on node1–node4 on 2026-12-27.
Nodes 2–4 restarted their monitor agents through the existing `KeepAlive`
LaunchDaemon; node1 had no monitor process running and was left stopped. Node2
recorded +628 swap-out pages during the deployment work; the other nodes'
counters were unchanged.

## v84 cluster gauge styling verification (2026-12-27)

`tools/build_ttdd_monitor.sh` built `ttdd-monitor` v84 on node1 with SHA-256
`f0992851729ce9914809d4806f28ab087d633b4607152e1746db5efb694683b2`.
The combined cluster line now uses the existing gauge style: spaced 20-cell
bars, metric colors, full labels when space permits, short labels on narrower
terminals, and right-aligned numeric rates. `--once --no-color` and synthetic
decode-state metrics were checked at 20, 40, 60, 80, 100, 134, and 160 columns,
including filled and empty cells and narrow-screen rate preservation.

The binary was deployed to `bin/ttdd-monitor` on node1–node4 on 2026-12-27.
Nodes 2–4 restarted their monitor agents through the existing `KeepAlive`
LaunchDaemon; node1's detached monitor was started in `screen` (`ttdd-monitor`).
The deployed one-shot snapshot showed `4/4 ONLINE` and the spaced cluster bars.
All four nodes reported the expected v84 SHA-256; `ttdd` and `ttdd-test` remained
unchanged. Swap-out counters were unchanged during installation and agent
restarts (node1 `3647913`, node2 `1923636`, node3 `2166653`, node4 `2111249`).

## v85 cluster spacing and alignment verification (2026-12-27)

`tools/build_ttdd_monitor.sh` built `ttdd-monitor` v85 on node1 with SHA-256
`f1c0edc0b64240d25b41b5286cda286f4c11fdcc11de308f367eb08d155a44cf`.
The cluster section now has one blank line above Prefill, Prefill and Decode on
adjacent left-aligned lines, and two blank lines below Decode. `--once --no-color`
and synthetic decode-state metrics were checked at 20, 40, 60, 80, 100, 134, and
160 columns.
The binary was deployed to `bin/ttdd-monitor` on node1–node4 on 2026-12-27.
Nodes 2–4 restarted their monitor agents through the existing `KeepAlive`
LaunchDaemon; node1's detached monitor was restarted in `screen` (`ttdd-monitor`).
The deployed one-shot snapshot showed `4/4 ONLINE` and the requested spacing.
`ttdd` and `ttdd-test` remained unchanged. Final swap-out counters were node1
`3647913`, node2 `1923684`, node3 `2166653`, node4 `2111249`; node2 increased
from `1923636` to `1923684` during subsequent verification, while the immediate
agent-restart checks were unchanged.

## v87 cluster indent and rate placement verification (2026-12-27)

`tools/build_ttdd_monitor.sh` built `ttdd-monitor` v87 on node1 with SHA-256
`b42c726fb0115dae0c03450faadff9539d044159aacf10c912bec272c8747b0b`.
The cluster lines are indented two columns, and each numeric rate is placed
beside the right end of its bar. `--once --no-color` and synthetic decode-state
metrics were checked at 20, 40, 60, 80, 100, 134, and 160 columns, including
narrow-screen fallback.
The binary was deployed to `bin/ttdd-monitor` on node1–node4 on 2026-12-27.
Nodes 2–4 restarted their monitor agents through the existing `KeepAlive`
LaunchDaemon; node1's detached monitor was restarted in `screen` (`ttdd-monitor`).
The deployed one-shot snapshot showed `4/4 ONLINE` and the requested indent and
rate placement. `ttdd` and `ttdd-test` remained unchanged. Swap-out counters
during deployment were node1 `3647913`, node2 `1924060`, node3 `2166653`, and
node4 `2111249`, with no delta during installation or agent restarts.

## v88 vertical gauge alignment verification (2026-12-27)

`tools/build_ttdd_monitor.sh` built `ttdd-monitor` v88 on node1 with SHA-256
`63c867df4c92913161b50b12fa1dd2167ccef869963bc3865087dc02e6c5f64a`.
Cluster gauge columns are computed from the node1 panel geometry so they align
with node1’s measurement gauges at every tested width. `--once --no-color` and
synthetic decode-state metrics were checked at 20, 40, 60, 80, 100, 134, and 160
columns; at the default width, both cluster and node1 gauges start at the same
column.
The binary was deployed to `bin/ttdd-monitor` on node1–node4 on 2026-12-27.
Nodes 2–4 restarted their monitor agents through the existing `KeepAlive`
LaunchDaemon; node1's detached monitor was restarted in `screen` (`ttdd-monitor`).
The deployed one-shot snapshot showed `4/4 ONLINE` and matching gauge columns.
`ttdd` and `ttdd-test` remained unchanged. Swap-out counters during deployment
were node1 `3647913`, node2 `1924060`, node3 `2166653`, and node4 `2111249`, with
no delta during installation or agent restarts.

## v89 cluster label alignment verification (2026-12-27)

`tools/build_ttdd_monitor.sh` built `ttdd-monitor` v89 on node1 with SHA-256
`cb74102ec4072d96a0ac720f764e79dfef71524b85aef359582b57d810330c7b`.
Only the cluster label text was indented two additional spaces to align with
node1’s header. Gauge columns and numeric indicator positions were unchanged
from v88; the default render verified text at column 4, gauges at column 22,
and rates at the same positions. Additional checks at 40, 80, and 134 columns
passed with narrow-screen fallback preserved.
The binary was deployed to `bin/ttdd-monitor` on node1–node4 on 2026-12-27.
Nodes 2–4 restarted their monitor agents through the existing `KeepAlive`
LaunchDaemon; node1's detached monitor was restarted in `screen` (`ttdd-monitor`).
The deployed one-shot snapshot showed `4/4 ONLINE` and the requested label
alignment. `ttdd` and `ttdd-test` remained unchanged. Swap-out counters during
deployment were node1 `3647913`, node2 `1924588`, node3 `2166653`, and node4
`2111249`, with no delta during installation or agent restarts.

## Audit hardening NB-136..NB-150 + reserve shard R1 (2026-12-27)

The interrupted `cac80f4f` audit pass was completed by Reserve Shard R1 on top
of the v89 layout commits (`2473abd6`, `98d5dfa4`), whose cluster-gauge
alignment and label indentation are preserved unchanged:

- **NB-136/NB-150 cache freshness**: `TTDDCacheMetricsReader` selects the
  freshest valid `ttdd-cache.metrics.json` across all search directories by
  decoded `updated_at` (falling back to file mtime), so an older stale file can
  never shadow a newer live one; an explicit `--cache-metrics-file` path is
  authoritative. The CACHE view computes node status from the producing node's
  local `observedAgeSeconds` plus monotonic link age (NTP-skew safe), keeps an
  idle node with the KV heartbeat gated off `LIVE` while its link is fresh,
  and reports `DISABLED`/`STALE`/`--` cleanly.
- **NB-137 tests**: `Tests/TTDDMonitorTests` covers the renderer (bounds,
  v89 cluster indentation, themes, usage lines), cache freshness (stale-file,
  idle-node, skew), telemetry frame encode/decode/oversized/skew/ring-auth,
  history timestamp windowing, escape-sequence parsing, usage-reset
  timeout/no-mkdir, and the native sampler. `tools/build_ttdd_monitor.sh`
  runs `swift test --filter TTDDMonitorTests` (debug configuration — required
  for `@testable import TTDDMonitor`) before building a new version;
  `TTDD_MONITOR_SKIP_TESTS=1` skips it only when explicitly requested.
- **NB-138 async local I/O**: node1 file/KV-directory/usage/SSH-RTT polling
  runs on a background serial queue; the BPF read loops serve pre-sampled
  in-memory telemetry (no file reads or KV scans on the relay thread); the
  `r` usage-reset keypress is dispatched onto that same queue so the render
  thread never races the readers' internal caches.
- **NB-139 scheduling**: deadline-based tick advancement skips missed
  intervals with a 25 ms floor (no CPU burn when a tick overruns the poll
  interval); history uses timestamp-based windowing
  (`MetricHistory`/`NodeHistory(windowSeconds:)`).
- **NB-140..NB-145, NB-149 native sampler**: the IOReport `previous_sample`
  is retained until after all delta channels are consumed, then released;
  absent `Device Utilization %` (and absent IOReport CPU channels) render
  `n/a` instead of a confident 0%; TB4 interfaces resolve dynamically with a
  validated `en2`/`en3` fallback and report `n/a` when missing (see Native
  metric sources); `IOReportCopyAllChannels(0, 0)` plus a proper channel
  dictionary and `CFRelease` with soft failure; `mach_host_self()` ports are
  deallocated; the file compiles warning-free under
  `-std=c99 -pedantic-errors -Werror -Wall -Wextra -Wshadow -Wconversion
  -Wsign-conversion -Wcast-qual -Wwrite-strings -Wformat=2
  -Wstrict-prototypes -Wmissing-prototypes -O2`.
- **NB-146 input**: bare `ESC`, `q`, and Ctrl-C quit; arrow keys, function
  keys, Alt chords, and other CSI/SS3 sequences are parsed and consumed
  without quitting.
- **NB-147 usage reset**: rank-0-unconsumed `.request` files expire after 5 s;
  offline resets clear the ledger in place; read-only actions never create the
  run directory.
- **NB-148 cleanup**: no `subheaderLine` dead code remains; the usage summary
  is read once per tick; this document matches the v89 UI (eight hardware
  gauges, CACHE page, `r` reset, key map).
- **NB-142/NB-150 telemetry robustness**: frames above 8,984 bytes (jumbo
  payload limit) are dropped with a rate-limited stderr diagnostic instead of
  silent truncation; `NodeTelemetry` decodes build-skew payloads with safe
  defaults (`rank`/`hardware` stay required); frames are authorized by the
  ring MAC allowlist, origin rank, and TTL rules, deduplicated by
  kind/origin/sequence, and freshness uses node-local ages so remote NTP skew
  or bogus frames cannot misreport live state.

## Usage

Build:

```sh
tools/build_ttdd_monitor.sh
```

That script first runs `swift test --filter TTDDMonitorTests` (skippable only
via explicit `TTDD_MONITOR_SKIP_TESTS=1`), then increments
`MonitorVersion.current` before compiling and verifies `ttdd-monitor
--version`. A bare `swift build --product ttdd-monitor` is not the
supported path: it would silently ship a stale `vNN`. The current source and
deployed build is `v89`. Each build advances the version by one.

Install on the nodes as `~/Downloads/TTDD/bin/ttdd-monitor`. Install a freshly
named file and rename it into place (`mv`), rather than overwriting the existing
path with `cp` while an old monitor is still running. On macOS an in-place
overwrite of the linker-signed binary during deployment caused `cs_invalid_page`
and `SIGKILL` for later launches (v57, 2026-12-17); replacing the path with a
fresh inode fixed it. The agents on
ranks 1–3 are started by the per-node
`com.pummelchen.tinytitan-monitor-agent` LaunchDaemon described in
`node/README.md`; they are not run on node1 because node1's monitor reads its own
row locally. `start-ttdd.sh` keeps a fallback start path only when that daemon
is absent.

Run the four-panel view on node1:

```sh
~/Downloads/TTDD/bin/ttdd-monitor
```

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--rank N` | `0` | local node rank |
| `--interval-ms N` | `1000` | poll and redraw interval |
| `--history-seconds N` | `300` | history window |
| `--tb4-gbps N` | `80` | aggregate TB4 capacity for the % gauge |
| `--ssd-max-gb-s N` | `1.5` | SSD read ceiling for the % gauge |
| `--ane-max-gb-s N` | `64` | ANE bandwidth fallback ceiling (only when PMP/power signals are absent) |
| `--metrics-file PATH` | latest local `ttdd-rank*.metrics.json` | local TTDD overlay |
| `--usage-file PATH` | latest local `ttdd-usage-monthly.json` | rolling monthly token/cost summary |
| `--cache-metrics-file PATH` | latest local `ttdd-cache.metrics.json` | local cache hit-rate metrics (NB-136: an explicit path is authoritative and never falls back to the search directories) |
| `--config-file PATH` | `run/ttdd-monitor-config.json` | dynamic gauge & cache-page maxima JSON, SHA-256 checked every 60 s (power-of-2 cache defaults: `32 GiB`/node `128 GiB`/cluster SQLite, `512 MiB`/node `2 GiB`/cluster DCP KV+Idx RAM, `2048 MiB`/node `8 GiB`/cluster shared KV+Idx RAM, `8 GiB`/`16 GiB` KV disk; auto-bootstrapped if missing; reference template at `config/ttdd-monitor-config.json`) |
| `--soc-max-gb-s N` | `100` | SoC unified memory bandwidth ceiling for the % gauge |
| `--once` | off | print one colored frame without the alternate screen |
| `--view now\|history\|cache` | `now` | start in NOW, HISTORY, or CACHE view |
| `--history-metric M` | `pcpu` | HISTORY metric: `pcpu`, `ecpu`, `gpu`, `tb4`, `ssd`, `ane`, `ram`, `soc` (alias `socbw`) |
| `--version` | — | print `TTDD Monitor v91` and exit |
| `--no-color` | off | strip all ANSI color/background styling |
| `--agent --rank N` | — | headless TB4 telemetry responder |

Keys: `n` selects NOW; `h` selects HISTORY; `c` selects CACHE; `1`–`8` select
the HISTORY metric (1 RAM, 2 SOC, 3 GPU, 4 ANE, 5 P-CPU, 6 E-CPU, 7 TB4Net,
8 SSD);
`t` toggles the default black/neon-green theme and the truecolor layout theme;
`r` clears the five-minute histories and writes `ttdd-usage-reset.request` beside
the rolling usage summary (NB-147: if rank 0 does not consume the request
within 5 s it is removed so the display never wedges at zero; when rank 0 is
not running, existing ledger files are reset directly in place and no `run/`
directory is ever created by read-only actions). TTDD rank 0 consumes that
request on its one-second
ledger tick, truncates `ttdd-usage.jsonl`, zeros the in-memory and persisted
monthly totals, and rewrites `ttdd-usage-monthly.json`; `/v1/usage` therefore
returns no records and zero totals. While the request file exists, the monitor
renders zero tokens and cost immediately. This is destructive: it removes all
stored token/cost history for the rolling window. `q`, Ctrl-C, or a bare
Escape quits; arrow keys, function keys, Alt chords, and other ANSI
CSI/SS3/OSC escape sequences are parsed and consumed without quitting
(NB-146). The app
uses the
alternate screen and restores the terminal on exit.

## Boundaries

- History is in memory and starts empty when the monitor starts.
- The TB4 telemetry protocol is intentionally separate from the model ring and
  is small (one pull plus up to four sample frames per interval). It does not
  carry model traffic.
- The agents must be running for nodes 2–4. The LaunchDaemons start them
  automatically; the `start-ttdd.sh` fallback handles a node where the daemon is
  not installed. A node with no agent, no reachable ring path, or stale
  telemetry shows unavailable gauge data.
- An upgraded monitor binary requires a restart of the interactive node1
  process; a monitor already running before the binary replacement keeps the
  old process image.
- CPU/GPU/ANE power counters are not shown. ANE power remains an internal input
  to the ANE utilization fallback when PMP residency is unavailable; when a
  counter is withheld, the line shows the available utilization rather than
  inventing one.
