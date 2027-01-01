import Foundation

struct MonitorOptions {
    var agent = false
    var rank = 0
    var intervalMilliseconds = 1_000
    var historySeconds = 300.0
    var metricsFile: String?
    var usageFile: String?
    var cacheMetricsFile: String?
    var v2MetricsFile: String?
    var configFile: String?
    var once = false
    var noColor = false
    var tb4Gbps = 80.0
    var view: MonitorView = .now
    var historyMetric: HistoryMetric = .pcpu
    var ssdMaxGBs = 1.5
    var aneMaxGBs = 64.0
    var socMaxGBs = 100.0
    var hasExplicitTb4Gbps = false
    var hasExplicitSsdMaxGBs = false
    var hasExplicitAneMaxGBs = false
    var hasExplicitSocMaxGBs = false

    var intervalSeconds: Double {
        Double(intervalMilliseconds) / 1_000.0
    }

    var tb4MaxBytesPerSecond: Double {
        tb4Gbps * 1_000_000_000.0 / 8.0
    }

    var ssdMaxBytesPerSecond: Double {
        ssdMaxGBs * 1_000_000_000.0
    }

    func applying(dynamicConfig: MonitorDynamicConfig) -> MonitorOptions {
        var resolved = self
        if !hasExplicitTb4Gbps {
            resolved.tb4Gbps = dynamicConfig.gauges.tb4GbpsMax
        }
        if !hasExplicitSsdMaxGBs {
            resolved.ssdMaxGBs = dynamicConfig.gauges.ssdMaxGBs
        }
        if !hasExplicitAneMaxGBs {
            resolved.aneMaxGBs = dynamicConfig.gauges.aneMaxGBs
        }
        if !hasExplicitSocMaxGBs {
            resolved.socMaxGBs = dynamicConfig.gauges.socMaxGBs
        }
        return resolved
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
      --v2-metrics-file PATH   local V2 sidecar JSON (default: run/ttdd-rank0.v2.metrics.json)
      --config-file PATH       dynamic gauge/cache maxima JSON, SHA-256 checked every 60 s (default: run/ttdd-monitor-config.json)
      --tb4-gbps N             aggregate TB4 capacity for the % gauge (default 80)
      --ssd-max-gb-s N         SSD read peak for the % gauge (default 1.5)
      --view now|history|cache|v2|v3 start in live NOW, 5-minute HISTORY, CACHE, V2, or V3 view (default now)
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
      v                        V2 HYPERPIPE-16 telemetry view
      x                        V3 EXACT MXFP4 telemetry view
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
        case "--v2-metrics-file":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --v2-metrics-file")
            }
            options.v2MetricsFile = arguments[index]
            index += 1
        case "--config-file":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --config-file")
            }
            options.configFile = arguments[index]
            index += 1
        case "--tb4-gbps":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --tb4-gbps")
            }
            options.tb4Gbps = try parseDouble(arguments[index], name: "--tb4-gbps")
            options.hasExplicitTb4Gbps = true
            index += 1
        case "--ssd-max-gb-s":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --ssd-max-gb-s")
            }
            options.ssdMaxGBs = try parseDouble(arguments[index], name: "--ssd-max-gb-s")
            options.hasExplicitSsdMaxGBs = true
            index += 1
        case "--ane-max-gb-s":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --ane-max-gb-s")
            }
            options.aneMaxGBs = try parseDouble(arguments[index], name: "--ane-max-gb-s")
            options.hasExplicitAneMaxGBs = true
            index += 1
        case "--soc-max-gb-s":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --soc-max-gb-s")
            }
            options.socMaxGBs = try parseDouble(arguments[index], name: "--soc-max-gb-s")
            options.hasExplicitSocMaxGBs = true
            index += 1
        case "--view":
            guard index < arguments.count else {
                throw MonitorArgumentError.message("missing value for --view")
            }
            guard let view = MonitorView(rawValue: arguments[index].uppercased()) else {
                throw MonitorArgumentError.message("view must be now, history, cache, v2, or v3")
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
    options: MonitorOptions,
    timestampSeconds: Double = Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000_000.0
) {
    for (rank, display) in displays.enumerated() where rank < histories.count {
        if let hardware = display.hardware {
            histories[rank].pcpu.append(hardware.pcpuUsage, at: timestampSeconds)
            histories[rank].ecpu.append(hardware.ecpuUsage, at: timestampSeconds)
            histories[rank].gpu.append(
                hardware.gpuAvailable ? hardware.gpuUtilization : 0, at: timestampSeconds)
            histories[rank].ane.append(
                hardware.aneUsageRatio(maxBandwidthGBs: options.aneMaxGBs) ?? 0,
                at: timestampSeconds)
            histories[rank].ram.append(
                hardware.memoryAvailable && hardware.ramTotal > 0
                    ? min(1.0, max(0.0, Double(hardware.ramUsed) / Double(hardware.ramTotal)))
                    : 0,
                at: timestampSeconds)
            histories[rank].tb4.append(
                min(1.0, max(0.0, hardware.tb4TotalBytesPerSecond / options.tb4MaxBytesPerSecond)),
                at: timestampSeconds)
            histories[rank].ssd.append(
                min(1.0, max(0.0, hardware.ssdReadBytesPerSecond / options.ssdMaxBytesPerSecond)),
                at: timestampSeconds)
            histories[rank].socBW.append(
                hardware.socBandwidthAvailable == true && options.socMaxGBs > 0
                    ? min(1.0, max(0.0, (hardware.socBandwidthGBs ?? 0) / options.socMaxGBs))
                    : 0,
                at: timestampSeconds)
        } else {
            histories[rank].pcpu.append(0, at: timestampSeconds)
            histories[rank].ecpu.append(0, at: timestampSeconds)
            histories[rank].gpu.append(0, at: timestampSeconds)
            histories[rank].ane.append(0, at: timestampSeconds)
            histories[rank].ram.append(0, at: timestampSeconds)
            histories[rank].tb4.append(0, at: timestampSeconds)
            histories[rank].ssd.append(0, at: timestampSeconds)
            histories[rank].socBW.append(0, at: timestampSeconds)
        }
        if let metrics = display.metrics {
            histories[rank].prefill.append(metrics.file.prefillTokPerSec, at: timestampSeconds)
            histories[rank].decode.append(metrics.file.decodeTokPerSec, at: timestampSeconds)
        } else {
            histories[rank].prefill.append(0, at: timestampSeconds)
            histories[rank].decode.append(0, at: timestampSeconds)
        }
    }
}

/// Asynchronous background worker for local file/KV-directory/usage/SSH-RTT polling on node1
/// so the interactive UI render loop never stalls on disk scans or TCP probes (`NB-138`, `NB-139`).
private final class LocalMonitorTelemetryWorker: @unchecked Sendable {
    struct Snapshot: Sendable {
        var metrics: TTDDMetricsSnapshot?
        var modelDetection: (model: String?, isLive: Bool) = (nil, false)
        var monthlyUsage: TTDDMonthlyUsage?
        var resetPending = false
        var cache: TTDDCacheMetricsFile?
        var kvDisk: NanoKVDiskSample?
        var v2: TTDDV2MetricsSnapshot?
        var latencyMilliseconds: Double?
        var dynamicConfig: MonitorDynamicConfig = .default
    }

    private let localReader: TTDDMetricsReader
    private let usageReader: TTDDUsageReader
    private let cacheReader: TTDDCacheMetricsReader
    private let v2Reader: TTDDV2MetricsReader
    private let configLoader: MonitorConfigLoader
    private let localLatency: SSHLatencySampler
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "ttdd.monitor.local-io", qos: .utility)
    private var timer: DispatchSourceTimer?
    private var snapshot = Snapshot()

    init(
        localReader: TTDDMetricsReader,
        usageReader: TTDDUsageReader,
        cacheReader: TTDDCacheMetricsReader,
        v2Reader: TTDDV2MetricsReader,
        configLoader: MonitorConfigLoader,
        localLatency: SSHLatencySampler
    ) {
        self.localReader = localReader
        self.usageReader = usageReader
        self.cacheReader = cacheReader
        self.v2Reader = v2Reader
        self.configLoader = configLoader
        self.localLatency = localLatency
    }

    func start(intervalSeconds: Double, blockingInitialRead: Bool) {
        if blockingInitialRead {
            refreshSync(blockingLatency: true)
        } else {
            refreshSync(blockingLatency: false)
        }
        let source = DispatchSource.makeTimerSource(queue: queue)
        let period = max(0.2, intervalSeconds)
        source.schedule(deadline: .now() + period, repeating: period)
        source.setEventHandler { [weak self] in
            self?.refreshSync(blockingLatency: false)
        }
        timer = source
        source.resume()
    }

    func stop() {
        timer?.cancel()
        timer = nil
    }

    func current() -> Snapshot {
        lock.lock()
        let copy = snapshot
        lock.unlock()
        return copy
    }

    /// Runs the destructive usage reset and the follow-up refresh on the worker's
    /// serial queue (`NB-138`, `NB-147`). The render thread must never touch the
    /// file readers concurrently with the timer-driven `refreshSync` (shared,
    /// non-lock-protected reader caches), and the reset must not stall the UI.
    func requestUsageReset() {
        queue.async { [weak self] in
            guard let self else { return }
            let live = localReader.isServeProcessRunning()
            _ = usageReader.requestReset(serveIsLive: live)
            refreshSync(blockingLatency: false)
        }
    }

    private func refreshSync(blockingLatency: Bool) {
        let nowEpoch = Date().timeIntervalSince1970
        let nowDate = Date(timeIntervalSince1970: nowEpoch)
        let metrics = localReader.current(nowEpoch: nowEpoch)
        let detection = localReader.currentModel()
        let serveLive = detection.isLive || localReader.isServeProcessRunning()
        // NB-148: Read `usageReader.current()` ONCE per tick instead of duplicating via `monthlyUsageModelHint`!
        let usage = usageReader.current()
        let pending = usageReader.isResetPending(serveIsLive: serveLive, now: nowDate)
        let cache = cacheReader.current(nowEpoch: nowEpoch)
        let v2 = v2Reader.latestSnapshot(nowEpoch: nowEpoch)
        // Skip redundant KV directory stat scan when `cache.kv` already reports live `diskBytes`,
        // and otherwise respect `NanoKVDiskScanner`'s 5 s rate limit (`NB-138`).
        let kvDisk: NanoKVDiskSample? = (cache?.kv?.diskBytes != nil)
            ? nil
            : NanoKVDiskScanner.scan(rank: 0)
        let rtt = localLatency.sampleMilliseconds(blockingFirstSample: blockingLatency)
        let dynamicConfig = configLoader.refreshIfNeeded(force: blockingLatency).config

        let next = Snapshot(
            metrics: metrics,
            modelDetection: detection,
            monthlyUsage: usage,
            resetPending: pending,
            cache: cache,
            kvDisk: kvDisk,
            v2: v2,
            latencyMilliseconds: rtt,
            dynamicConfig: dynamicConfig
        )
        lock.lock()
        snapshot = next
        lock.unlock()
    }
}

/// Computes the next monotonic tick deadline (`NB-139`), ensuring that when a tick overruns
/// `intervalNanoseconds`, the scheduler advances cleanly to a future cadence boundary with a
/// minimum non-zero pacing floor instead of spinning at `wait(0)` (100% CPU burn).
func advanceMonitorDeadline(
    previousDeadlineNs: UInt64,
    nowNs: UInt64,
    intervalNs: UInt64,
    minimumFloorNs: UInt64 = 25_000_000
) -> (nextDeadlineNs: UInt64, waitSeconds: Double) {
    let step = max(1_000_000, intervalNs)
    var candidate = previousDeadlineNs &+ step
    if candidate <= nowNs {
        let behind = nowNs - candidate
        let skippedSteps = (behind / step) + 1
        candidate &+= skippedSteps &* step
    }
    let minTarget = nowNs &+ minimumFloorNs
    let waitTarget = max(candidate, minTarget)
    let waitSeconds = Double(waitTarget - nowNs) / 1_000_000_000.0
    return (candidate, waitSeconds)
}

func runMonitor(_ options: MonitorOptions) throws {
    let localSampler = HardwareSampler()
    let localReader = TTDDMetricsReader(explicitPath: options.metricsFile)
    let usageReader = TTDDUsageReader(explicitPath: options.usageFile)
    let cacheReader = TTDDCacheMetricsReader(explicitPath: options.cacheMetricsFile)
    let v2Reader = TTDDV2MetricsReader(explicitPath: options.v2MetricsFile, rank: 0)
    let configLoader = MonitorConfigLoader(
        explicitPath: options.configFile,
        bootstrapIfMissing: true
    )
    let collector = try TelemetryCollector(rank: 0)
    let localLatency = SSHLatencySampler()
    let localWorker = LocalMonitorTelemetryWorker(
        localReader: localReader,
        usageReader: usageReader,
        cacheReader: cacheReader,
        v2Reader: v2Reader,
        configLoader: configLoader,
        localLatency: localLatency
    )
    collector.start()
    localWorker.start(intervalSeconds: options.intervalSeconds, blockingInitialRead: options.once)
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
        localWorker.stop()
        if interactive {
            terminal.leave()
        }
        collector.stop()
    }
    _ = localSampler?.sample()
    let initialCollectSeconds = options.once ? min(0.25, options.intervalSeconds) : options.intervalSeconds
    if interactive {
        _ = terminal.wait(seconds: initialCollectSeconds)
    } else {
        Thread.sleep(forTimeInterval: initialCollectSeconds)
    }

    let historyCapacity = max(
        2, Int(ceil(options.historySeconds / options.intervalSeconds)) + 16)
    let remoteStaleAfter = max(2.5, options.intervalSeconds * 3.0)
    var histories = (0..<4).map { _ in
        NodeHistory(capacity: historyCapacity, windowSeconds: options.historySeconds)
    }
    var view = options.view
    var historyMetric = options.historyMetric
    let intervalNs = UInt64(max(0.2, options.intervalSeconds) * 1_000_000_000.0)
    var tickDeadlineNs = DispatchTime.now().uptimeNanoseconds

    while true {
        let shouldExit: Bool = autoreleasepool {
            // Issue the next TB4 poll asynchronously for the *upcoming* interval instead of
            // blocking every tick with a fixed 200 ms `Thread.sleep(0.2)` (`NB-139`).
            collector.poll(sequence: sequence)
            sequence = sequence == UInt32.max ? 1 : sequence + 1

            let localHardware = localSampler?.sample()
            let localSnap = localWorker.current()
            var servedModel = localSnap.modelDetection.isLive ? localSnap.modelDetection.model : nil
            if let engine = localSnap.v2?.file.engine?.lowercased(), engine.contains("v3") {
                servedModel = "mistral-5-nano-v3"
            }
            var monthlyUsage = localSnap.monthlyUsage
            let billingModel = localSnap.modelDetection.model ?? monthlyUsage?.latestModel
            if localSnap.resetPending {
                monthlyUsage = .zero()
            }
            let nowEpoch = Date().timeIntervalSince1970
            let nowMonoSec = Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000_000.0
            var displays: [NodeDisplay] = [
                NodeDisplay(
                    rank: 0,
                    hardware: localHardware,
                    metrics: localSnap.metrics,
                    linkAge: 0,
                    latencyMilliseconds: localSnap.latencyMilliseconds,
                    isLocal: true,
                    cache: localSnap.cache,
                    kvDisk: localSnap.kvDisk,
                    v2: localSnap.v2?.file,
                    v2AgeSeconds: localSnap.v2?.ageSeconds
                )
            ]
            for rank in 1...3 {
                if let latest = collector.latest(rank: rank), latest.age <= remoteStaleAfter {
                    let metrics = latest.telemetry.ttdd.flatMap { file -> TTDDMetricsSnapshot? in
                        // NB-150: Prefer node-local `ttddAgeSeconds` + monotonic `latest.age`
                        // rather than comparing remote `file.updatedAt` against node1's wall clock.
                        let effectiveAge: Double
                        if let remoteAge = latest.telemetry.ttddAgeSeconds {
                            effectiveAge = max(0, remoteAge + latest.age)
                        } else {
                            effectiveAge = max(0, nowEpoch - file.updatedAt)
                        }
                        let snapshot = TTDDMetricsSnapshot(
                            file: file,
                            ageSeconds: effectiveAge
                        )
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
                            kvDisk: latest.telemetry.kvDisk,
                            v2: latest.telemetry.v2,
                            v2AgeSeconds: latest.telemetry.v2AgeSeconds
                                ?? (max(0, nowEpoch - latest.telemetry.capturedAt) + latest.age)
                        ))
                } else {
                    displays.append(
                        NodeDisplay(
                            rank: rank, hardware: nil, metrics: nil, linkAge: nil,
                            latencyMilliseconds: nil, isLocal: false, cache: nil,
                            kvDisk: nil))
                }
            }
            let dynConfig = localSnap.dynamicConfig
            let effectiveOptions = options.applying(dynamicConfig: dynConfig)
            updateHistories(
                displays: displays,
                histories: &histories,
                options: effectiveOptions,
                timestampSeconds: nowMonoSec
            )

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
                    tb4MaxBytesPerSecond: effectiveOptions.tb4MaxBytesPerSecond,
                    ssdMaxBytesPerSecond: effectiveOptions.ssdMaxBytesPerSecond,
                    pollIntervalSeconds: effectiveOptions.intervalSeconds,
                    historySeconds: effectiveOptions.historySeconds,
                    color: !effectiveOptions.noColor,
                    view: view,
                    historyMetric: historyMetric,
                    aneMaxGBs: effectiveOptions.aneMaxGBs,
                    socMaxGBs: effectiveOptions.socMaxGBs,
                    theme: theme,
                    prefillMaxTokPerSec: dynConfig.gauges.prefillTokPerSecMax,
                    decodeMaxTokPerSec: dynConfig.gauges.decodeTokPerSecMax,
                    cacheMaxima: dynConfig.cache,
                    v2Maxima: dynConfig.v2
                )
            )
            if options.once {
                print(lines.joined(separator: "\n"))
                return true
            }
            terminal.draw(lines: lines)
            let schedule = advanceMonitorDeadline(
                previousDeadlineNs: tickDeadlineNs,
                nowNs: DispatchTime.now().uptimeNanoseconds,
                intervalNs: intervalNs
            )
            tickDeadlineNs = schedule.nextDeadlineNs
            if let key = terminal.wait(seconds: schedule.waitSeconds) {
                switch key {
                case 113, 81, 3, 27:
                    return true
                case 110, 78:
                    view = .now
                case 104, 72:
                    view = .history
                case 99, 67:
                    view = .cache
                case 118, 86:
                    view = .v2
                case 120, 88:
                    view = .v3
                case 49...56:
                    let index = Int(key - 49)
                    let metrics = HistoryMetric.allCases
                    if index < metrics.count {
                        historyMetric = metrics[index]
                        view = .history
                    }
                case 114, 82:
                    for index in histories.indices {
                        histories[index].reset()
                    }
                    localWorker.requestUsageReset()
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
