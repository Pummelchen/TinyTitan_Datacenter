# TTDD four-node monitor

## Purpose

`ttdd-monitor` is a standalone terminal executable in this repository. One
instance runs on node1 and displays four labelled node panels:

```
┌─ node1 local ───────────────────────────────┐ ┌─ node2 TB4 ────────────────────────────────┐
│ TTDD PREFILL age 0.1s                       │ │ TTDD PREFILL age 0.3s                      │
│ P-CPU   25%                                 │ │ P-CPU   25%                                │
│ E-CPU    8%                                 │ │ E-CPU    8%                                │
│ GPU     46% 2.97W                           │ │ GPU     48% 3.08W                          │
│ ANE     0.00W                               │ │ ANE     0.00W                              │
│ PREFILL 128/252 13.9/s                      │ │ PREFILL 128/252 13.9/s                     │
│ DECODE  0 tok 0.0/s                         │ │ DECODE  0 tok 0.0/s                        │
│ TB4     0.07GB/s 0.7%                       │ │ TB4     0.07GB/s 0.7%                      │
│ SSD     0.67GB/s 35.5%                      │ │ SSD     0.67GB/s 35.0%                     │
│ RAM 6.6/8.0G SWAP 0.3/1.0G                  │ │ RAM 6.6/8.0G SWAP 0.2/1.0G                 │
└─────────────────────────────────────────────┘ └─────────────────────────────────────────────┘
```

The monitor has two switchable views:

- **NOW**: GPU gauge first, then the ANE gauge, P-CPU and E-CPU gauges, the
  RAM gauge, SSD gauge, and TB4Net gauge last. Below those are the Prefill,
  Decode, and Swap text rows. Each gauge has 20 cells in 5% steps.
- **HISTORY**: a large vertical-bar chart of the last five minutes for one
  selected 100%-ceiling metric per node, with a current-values summary line and
  the same text readouts. Keys `1`–`5` select P-CPU, E-CPU, GPU, TB4, or SSD.

The lower pair of panels shows node3 and node4. The app does not use SSH, HTTP,
or Wi-Fi for telemetry. The header shows `TTDD Monitor v10`; `--version` prints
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
- **CPU power**: IOReport `Energy Model` `PCPU`/`ECPU` channels. The readout is
  omitted when the energy counter is zero or unavailable; percentage activity
  remains visible.
- **GPU**: IOKit `IOAccelerator` `PerformanceStatistics` `Device Utilization %`
  for utilization and IOReport `Energy Model` `GPU Energy` for power.
- **ANE**: a 0–100% native performance bar. It prefers IOReport PMP ANE
  performance-floor residency (`ANE0`/`ANE-BW` state channels), falls back to
  the Energy Model ANE power divided by the 8 W full-tilt estimate, and finally
  uses the AMC ANE RD/WR fabric byte counters divided by `--ane-max-gb-s`
  (default 64 GB/s). The ANE metric is also selectable in HISTORY.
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

The monitor refreshes its remote row after each pull and shows a stale age when
a row stops updating. TTDD state and token rates are shown live, including
during a long prefill.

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
| `--version` | — | print `TTDD Monitor v10` and exit |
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
  A node with no agent or no reachable ring path shows `TTDD WAITING`.
- CPU/GPU power and ANE power are hardware counters; when macOS withholds a
  counter, the line shows the available utilization or power value rather than
  inventing one.
