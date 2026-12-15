# TTDD four-node monitor

## Purpose

`ttdd-monitor` is a standalone terminal executable in this repository. One
instance runs on node1 and displays four labelled node panels.

The monitor has two switchable views:

- **NOW**: GPU, ANE, P-CPU and E-CPU gauges, then a blank row, RAM, SSD and
  TB4Net gauges. A blank row separates those from the PREFILL and DECODE text
  rows, and another free row precedes SWAP. P-CPU and E-CPU are adjacent. No
  TTDD state/age row is rendered. PREFILL and DECODE each display only an
  integer token rate with aligned `tok/s` units. Each gauge has 20 cells in 5%
  steps; its integer percentage is right-aligned in a fixed `xxx %` field
  immediately after the bar. CPU/GPU/ANE power readouts are not displayed.
- **HISTORY**: a large vertical-bar chart of the last five minutes for one
  selected 100%-ceiling metric per node, with a current-values summary line and
  the same text readouts. Keys `1`–`7` select P-CPU, E-CPU, GPU, TB4Net, SSD,
  ANE, or RAM. Percentage readouts are whole integers. The interactive
  terminal background is forced to black, including the terminal window default
  via OSC 11, and restored on exit.

The lower pair of panels shows node3 and node4. The app does not use SSH, HTTP,
or Wi-Fi for telemetry. The header shows `TTDD Monitor v16`; `--version` prints
the same value.

The 2×2 grid is recomputed from the terminal size on every refresh. Panel widths
split the available columns after the center gap; panel heights split the rows
left after the header and footer. Extra vertical space expands the focused HISTORY chart; the NOW gauges also
stretch to the terminal width with spacing that fills the panel height. One
rightmost terminal column is reserved so the per-line clear-to-EOL escape does
not erase the right panel frame.

## Data path

- Hardware and TTDD status are sampled locally on each node.
- Nodes 2–4 run a headless agent (`ttdd-monitor --agent --rank N`), launched by
  `start-ttdd.sh` after the TTDD process starts.
- Node1 broadcasts small telemetry pulls on the dedicated TB4 interfaces `en2`
  and `en3`, using raw L2 frames with EtherType `0x88B6`. This is separate from
  the model transport's EtherType `0x88B5` and is handled by its own BPF
  descriptor.
- Agents answer a pull with a sample frame containing their local hardware
  readings and their local TTDD live-metrics JSON. Nodes forward frames around
  the ring with a two-hop TTL; the monitor deduplicates by origin and sequence.
- The pull is periodic; there is no automatic periodic sample push to node1.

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
- **TB4 links**: `getifaddrs` byte counters for `en2` and `en3`, sampled as
  rates. The default percentage ceiling is the aggregate 2 × 40 Gb/s ring
  capacity; override with `--tb4-gbps`.
- **SSD read/write**: IOKit `IOBlockStorageDriver` `Statistics`. The default
  read-percentage ceiling is 1.9 GB/s; override with `--ssd-max-gb-s`.

## TTDD live status

`ttdd serve` writes an atomic JSON snapshot for its own rank to
`~/Downloads/TTDD/run/ttdd-rank<N>.metrics.json` (or `TTDD_METRICS_DIR`) at
4 Hz. The fields cover state (`idle`, `prefill`, `decode`, `stalled`, `error`),
prompt/prefill/decode token counts, prefill and decode elapsed time and
tokens/s, retry attempt, and last error. All four ranks write their own file;
worker ranks get the same prefill/decode counts because the progress callbacks
run on every rank.

The monitor refreshes each node row after each pull. TTDD state remains in the
metrics JSON, but the renderer now shows only integer PREFILL/DECODE token
rates, not a state or stale-age line.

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

## Usage

Build:

```sh
swift build --configuration release --product ttdd-monitor
```

Install on the nodes as `~/Downloads/TTDD/bin/ttdd-monitor`. `start-ttdd.sh`
starts `ttdd-monitor --agent --rank N` on ranks 1–3; it is not run on node1
because node1's monitor reads its own row locally.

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
| `--ssd-max-gb-s N` | `1.9` | SSD read ceiling for the % gauge |
| `--ane-max-gb-s N` | `64` | ANE bandwidth fallback ceiling (only when PMP/power signals are absent) |
| `--metrics-file PATH` | latest local `ttdd-rank*.metrics.json` | local TTDD overlay |
| `--once` | off | print one frame without the alternate screen |
| `--view now\|history` | `now` | start in NOW or HISTORY view |
| `--history-metric M` | `pcpu` | HISTORY metric: `pcpu`, `ecpu`, `gpu`, `tb4`, `ssd`, `ane`, `ram` |
| `--version` | — | print `TTDD Monitor v16` and exit |
| `--no-color` | off | disable ANSI green |
| `--agent --rank N` | — | headless TB4 telemetry responder |

Keys: `n` selects NOW; `h` selects HISTORY; `1`–`7` select the HISTORY metric;
`r` clears the five-minute histories; `q` or Escape quits. The app uses the
alternate screen and restores the terminal on exit.

## Boundaries

- History is in memory and starts empty when the monitor starts.
- The TB4 telemetry protocol is intentionally separate from the model ring and
  is small (one pull plus up to four sample frames per interval). It does not
  carry model traffic.
- The agents must be running for nodes 2–4; `start-ttdd.sh` arranges this.
  A node with no agent or no reachable ring path shows unavailable gauge data.
- CPU/GPU/ANE power counters are not shown. ANE power remains an internal input
  to the ANE utilization fallback when PMP residency is unavailable; when a
  counter is withheld, the line shows the available utilization rather than
  inventing one.
