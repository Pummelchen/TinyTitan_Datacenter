import Foundation

struct MonitorOptions {
    var agent = false
    var rank = 0
    var intervalMilliseconds = 1_000
    var historySeconds = 300.0
    var metricsFile: String?
    var usageFile: String?
    var cacheMetricsFile: String?
    var once = false
    var noColor = false
    var tb4Gbps = 80.0
    var view: MonitorView = .now
    var historyMetric: HistoryMetric = .pcpu
    var ssdMaxGBs = 1.5
    var aneMaxGBs = 64.0
    var socMaxGBs = 100.0

    var intervalSeconds: Double {
        Double(intervalMilliseconds) / 1_000.0
    }

    var tb4MaxBytesPerSecond: Double {
        tb4Gbps * 1_000_000_000.0 / 8.0
    }

    var ssdMaxBytesPerSecond: Double {
        ssdMaxGBs * 1_000_000_000.0
    }
}

enum MonitorArgumentError: Error, CustomStringConvertible {
    case message(String)

    var description: String {
        switch self {
        case .message(let text):
            return text
        }
    }
}

func usage() -> String {
    """
    TTDD Monitor \(MonitorVersion.current) — one terminal, all four TTDD nodes over Thunderbolt/raw L2.

    Usage:
      ttdd-monitor [options]
      ttdd-monitor --agent --rank N [options]

    Options:
      --rank N                 local node rank (0..3; default 0; required for --agent)
      --interval-ms N          poll interval in milliseconds (default 1000)
      --history-seconds N      history window in seconds (default 300)
      --metrics-file PATH      local TTDD live metrics JSON (default: latest ttdd-rank*.metrics.json)
      --usage-file PATH         local monthly usage summary JSON (default: latest ttdd-usage-monthly.json)
      --cache-metrics-file PATH local cache hit-rate metrics JSON (default: run/ttdd-cache.metrics.json)
      --tb4-gbps N             aggregate TB4 capacity for the % gauge (default 80)
      --ssd-max-gb-s N         SSD read peak for the % gauge (default 1.5)
      --view now|history|cache start in live NOW, 5-minute HISTORY, or CACHE view (default now)
      --history-metric M       HISTORY metric: ram, soc, gpu, ane, pcpu, ecpu, tb4, ssd (default pcpu)
      --ane-max-gb-s N         ANE bandwidth ceiling used only when PMP/power signals are absent (default 64)
      --soc-max-gb-s N         SoC unified memory bandwidth ceiling for the % gauge (default 100)
      --agent                  headless telemetry agent; responds to node1 polls over TB4
      --once                   print one snapshot and exit
      --no-color               disable ANSI color
      --version                print the monitor version
      --help                   show this help

    Keys:
      n                        live NOW view (framed 5%-step current gauges)
      h                        HISTORY view (large 5-minute vertical chart)
      c                        CACHE view (9 cache layers + KV stats, disk KV, free disk per node)
      1-8                      HISTORY metric: 1 RAM, 2 SOC, 3 GPU, 4 ANE, 5 P-CPU, 6 E-CPU, 7 TB4Net, 8 SSD
      r                        clear history and reset rolling usage
      t                        toggle black-neon-green / truecolor theme
      q, Esc                   quit
    """
}

func parseDouble(_ text: String, name: String) throws -> Double {
    guard let value = Double(text), value.isFinite, value > 0 else {
        throw MonitorArgumentError.message("invalid \(name): \(text)")
    }
    return value
}

func parseInteger(_ text: String, name: String) throws -> Int {
    guard let value = Int(text) else {
        throw MonitorArgumentError.message("invalid \(name): \(text)")
    }
    return value
}

func parseArguments(_ arguments: [String]) throws -> MonitorOptions {
    var options = MonitorOptions()
    var index = 0
    while index < arguments.count {
        let argument = arguments[index]
        index += 1
        switch argument {
        case "--agent":
            options.agent = true
        case "--once":
            options.once = true
        case "--no-color":
            options.noColor = true
        case "--version":
            print("TTDD Monitor \(MonitorVersion.current)")
            exit(0)
        case "--help", "-h":
            print(usage())
            exit(0)
        case "--rank":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --rank")
            }
            options.rank = try parseInteger(arguments[index], name: "--rank")
            index += 1
        case "--interval-ms":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --interval-ms")
            }
            options.intervalMilliseconds = try parseInteger(arguments[index], name: "--interval-ms")
            index += 1
        case "--history-seconds":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --history-seconds")
            }
            options.historySeconds = try parseDouble(arguments[index], name: "--history-seconds")
            index += 1
        case "--metrics-file":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --metrics-file")
            }
            options.metricsFile = arguments[index]
            index += 1
        case "--usage-file":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --usage-file")
            }
            options.usageFile = arguments[index]
            index += 1
        case "--cache-metrics-file":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --cache-metrics-file")
            }
            options.cacheMetricsFile = arguments[index]
            index += 1
        case "--tb4-gbps":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --tb4-gbps")
            }
            options.tb4Gbps = try parseDouble(arguments[index], name: "--tb4-gbps")
            index += 1
        case "--ssd-max-gb-s":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --ssd-max-gb-s")
            }
            options.ssdMaxGBs = try parseDouble(arguments[index], name: "--ssd-max-gb-s")
            index += 1
        case "--ane-max-gb-s":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --ane-max-gb-s")
            }
            options.aneMaxGBs = try parseDouble(arguments[index], name: "--ane-max-gb-s")
            index += 1
        case "--soc-max-gb-s":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --soc-max-gb-s")
            }
            options.socMaxGBs = try parseDouble(arguments[index], name: "--soc-max-gb-s")
            index += 1
        case "--view":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --view")
            }
            guard let view = MonitorView(rawValue: arguments[index].uppercased()) else {
                throw MonitorArgumentError.message("view must be now, history, or cache")
            }
            options.view = view
            index += 1
        case "--history-metric":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --history-metric")
            }
            let normalizedMetric = arguments[index].lowercased() == "soc" ? "socbw" : arguments[index].lowercased()
            let mappedMetric: HistoryMetric? = (normalizedMetric == "socbw")
                ? .socBW
                : HistoryMetric(rawValue: normalizedMetric)
            guard let metric = mappedMetric else {
                throw MonitorArgumentError.message(
                    "history metric must be pcpu, ecpu, gpu, tb4, ssd, ane, ram, or socbw")
            }
            options.historyMetric = metric
            index += 1
        default:
            throw MonitorArgumentError.message("unknown option: \(argument)")
        }
    }
    guard (0...3).contains(options.rank) else {
        throw MonitorArgumentError.message("rank must be 0...3")
    }
    guard options.intervalMilliseconds >= 200 else {
        throw MonitorArgumentError.message("interval must be at least 200 ms")
    }
    guard options.historySeconds >= 10 else {
        throw MonitorArgumentError.message("history must be at least 10 seconds")
    }
    return options
}

func updateHistories(
    displays: [NodeDisplay],
    histories: inout [NodeHistory],
    options: MonitorOptions
) {
    for (rank, display) in displays.enumerated() where rank < histories.count {
        if let hardware = display.hardware {
            histories[rank].pcpu.append(hardware.pcpuUsage)
            histories[rank].ecpu.append(hardware.ecpuUsage)
            histories[rank].gpu.append(hardware.gpuAvailable ? hardware.gpuUtilization : 0)
            histories[rank].ane.append(
                hardware.aneUsageRatio(maxBandwidthGBs: options.aneMaxGBs) ?? 0)
            histories[rank].ram.append(
                hardware.memoryAvailable && hardware.ramTotal > 0
                    ? min(1.0, max(0.0, Double(hardware.ramUsed) / Double(hardware.ramTotal)))
                    : 0)
            histories[rank].tb4.append(
                min(1.0, max(0.0, hardware.tb4TotalBytesPerSecond / options.tb4MaxBytesPerSecond)))
            histories[rank].ssd.append(
                min(1.0, max(0.0, hardware.ssdReadBytesPerSecond / options.ssdMaxBytesPerSecond)))
            histories[rank].socBW.append(
                hardware.socBandwidthAvailable == true && options.socMaxGBs > 0
                    ? min(1.0, max(0.0, (hardware.socBandwidthGBs ?? 0) / options.socMaxGBs))
                    : 0)
        } else {
            histories[rank].pcpu.append(0)
            histories[rank].ecpu.append(0)
            histories[rank].gpu.append(0)
            histories[rank].ane.append(0)
            histories[rank].ram.append(0)
            histories[rank].tb4.append(0)
            histories[rank].ssd.append(0)
            histories[rank].socBW.append(0)
        }
        if let metrics = display.metrics {
            histories[rank].prefill.append(metrics.file.prefillTokPerSec)
            histories[rank].decode.append(metrics.file.decodeTokPerSec)
        } else {
            histories[rank].prefill.append(0)
            histories[rank].decode.append(0)
        }
    }
}

func runMonitor(_ options: MonitorOptions) throws {
    let localSampler = HardwareSampler()
    let localReader = TTDDMetricsReader(explicitPath: options.metricsFile)
    let usageReader = TTDDUsageReader(explicitPath: options.usageFile)
    let cacheReader = TTDDCacheMetricsReader(explicitPath: options.cacheMetricsFile)
    let collector = try TelemetryCollector(rank: 0)
    let localLatency = SSHLatencySampler()
    collector.start()
    var sequence: UInt32 = UInt32.random(in: 1...UInt32.max)
    // Start the first pull before the initial collection window so the first
    // rendered frame already has remote-node data where available.
    collector.poll(sequence: sequence)
    sequence = sequence == UInt32.max ? 1 : sequence + 1
    var theme: MonitorTheme = .neonGreen
    let terminal = Terminal()
    terminal.setBackground(
        backgroundColor: theme.terminalBackgroundEscape,
        windowBackground: theme.terminalWindowBackgroundEscape)
    let interactive = terminal.isInteractive && !options.once
    if interactive {
        terminal.enter()
    }
    defer {
        if interactive {
            terminal.leave()
        }
        collector.stop()
    }
    _ = localSampler?.sample()
    if interactive {
        _ = terminal.wait(seconds: options.intervalSeconds)
    } else {
        Thread.sleep(forTimeInterval: options.intervalSeconds)
    }

    let historyCapacity = max(
        2, Int(ceil(options.historySeconds / options.intervalSeconds)))
    let remoteStaleAfter = max(2.5, options.intervalSeconds * 3.0)
    var histories = (0..<4).map { _ in NodeHistory(capacity: historyCapacity) }
    var view = options.view
    var historyMetric = options.historyMetric
    while true {
        let shouldExit: Bool = autoreleasepool {
            let tickStart = Date()
            let localHardware = localSampler?.sample()
            let localMetrics = localReader.current()
            let modelDetection = localReader.currentModel()
            let servedModel = modelDetection.isLive ? modelDetection.model : nil
            let billingModel = modelDetection.model ?? monthlyUsageModelHint(usageReader)
            var monthlyUsage = usageReader.current()
            if usageReader.isResetPending() {
                monthlyUsage = .zero()
            }
            collector.poll(sequence: sequence)
            sequence = sequence == UInt32.max ? 1 : sequence + 1
            Thread.sleep(forTimeInterval: 0.2)
            let now = Date()
            let localLatencyMilliseconds = localLatency.sampleMilliseconds()
            var displays: [NodeDisplay] = [
                NodeDisplay(
                    rank: 0,
                    hardware: localHardware,
                    metrics: localMetrics,
                    linkAge: 0,
                    latencyMilliseconds: localLatencyMilliseconds,
                    isLocal: true,
                    cache: cacheReader.current(),
                    kvDisk: NanoKVDiskScanner.scan(rank: 0)
                )
            ]
            for rank in 1...3 {
                if let latest = collector.latest(rank: rank), latest.age <= remoteStaleAfter {
                    let metrics = latest.telemetry.ttdd.flatMap { file -> TTDDMetricsSnapshot? in
                        let snapshot = TTDDMetricsSnapshot(
                            file: file,
                            ageSeconds: max(0, now.timeIntervalSince1970 - file.updatedAt)
                        )
                        // The agent checked PID liveness on its own node. A PID
                        // from a remote node is not meaningful on node1, so only
                        // validate freshness and active state here.
                        return snapshot.isFreshActive ? snapshot : nil
                    }
                    displays.append(
                        NodeDisplay(
                            rank: rank,
                            hardware: latest.telemetry.hardware,
                            metrics: metrics,
                            linkAge: latest.age,
                            latencyMilliseconds: collector.latencyMilliseconds(rank: rank),
                            isLocal: false,
                            cache: latest.telemetry.cache,
                            kvDisk: latest.telemetry.kvDisk
                        ))
                } else {
                    displays.append(
                        NodeDisplay(
                            rank: rank, hardware: nil, metrics: nil, linkAge: nil,
                            latencyMilliseconds: nil, isLocal: false, cache: nil,
                            kvDisk: nil))
                }
            }
            updateHistories(displays: displays, histories: &histories, options: options)

            let size = terminal.size()
            let lines = MonitorRenderer.render(
                nodes: displays,
                histories: histories,
                monthlyUsage: monthlyUsage,
                servedModel: servedModel,
                billingModel: billingModel,
                columns: size.columns,
                rows: size.rows,
                options: MonitorRenderOptions(
                    tb4MaxBytesPerSecond: options.tb4MaxBytesPerSecond,
                    ssdMaxBytesPerSecond: options.ssdMaxBytesPerSecond,
                    pollIntervalSeconds: options.intervalSeconds,
                    historySeconds: options.historySeconds,
                    color: !options.noColor,
                    view: view,
                    historyMetric: historyMetric,
                    aneMaxGBs: options.aneMaxGBs,
                    socMaxGBs: options.socMaxGBs,
                    theme: theme
                )
            )
            if options.once {
                print(lines.joined(separator: "\n"))
                return true
            }
            terminal.draw(lines: lines)
            let elapsed = Date().timeIntervalSince(tickStart)
            let remaining = max(0, options.intervalSeconds - elapsed)
            if let key = terminal.wait(seconds: remaining) {
                switch key {
                case 113, 3, 27:
                    return true
                case 110, 78:
                    view = .now
                case 104, 72:
                    view = .history
                case 99, 67:
                    view = .cache
                case 49...56:
                    let index = Int(key - 49)
                    let metrics = HistoryMetric.allCases
                    if index < metrics.count {
                        historyMetric = metrics[index]
                        view = .history
                    }
                case 114:
                    for index in histories.indices {
                        histories[index].reset()
                    }
                    usageReader.requestReset()
                case 116, 84:
                    theme = theme == .color ? .neonGreen : .color
                    terminal.setBackground(
                        backgroundColor: theme.terminalBackgroundEscape,
                        windowBackground: theme.terminalWindowBackgroundEscape)
                default:
                    break
                }
            }
            return !interactive
        }
        if shouldExit {
            return
        }
    }
}

func monthlyUsageModelHint(_ reader: TTDDUsageReader) -> String? {
    reader.current()?.latestModel
}

do {
    let options = try parseArguments(Array(CommandLine.arguments.dropFirst()))
    if options.agent {
        let agent = try TelemetryAgent(rank: options.rank)
        agent.run()
    } else {
        try runMonitor(options)
    }
} catch {
    FileHandle.standardError.write(Data("ttdd-monitor: \(error)\n".utf8))
    exit(1)
}
