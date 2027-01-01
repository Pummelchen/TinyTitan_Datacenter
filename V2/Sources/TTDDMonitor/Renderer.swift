import Foundation

enum MonitorView: String, Sendable {
    case now = "NOW"
    case history = "HISTORY"
    case cache = "CACHE"
    case v2 = "V2"
    case v3 = "V3"
}

enum MonitorTheme: String, Sendable {
    case color
    case neonGreen

    var terminalBackgroundEscape: String {
        switch self {
        case .color: return "\u{1B}[48;2;9;15;23m"
        case .neonGreen: return "\u{1B}[48;2;0;0;0m"
        }
    }

    var terminalWindowBackgroundEscape: String {
        switch self {
        case .color: return "\u{1B}]11;#090F17\u{1B}\\"
        case .neonGreen: return "\u{1B}]11;#000000\u{1B}\\"
        }
    }
}

enum HistoryMetric: String, CaseIterable, Sendable {
    case ram
    case socBW
    case gpu
    case ane
    case pcpu
    case ecpu
    case tb4
    case ssd

    var title: String {
        switch self {
        case .ram: return "RAM"
        case .socBW: return "SOC"
        case .gpu: return "GPU"
        case .ane: return "ANE"
        case .pcpu: return "P-CPU"
        case .ecpu: return "E-CPU"
        case .tb4: return "TB4"
        case .ssd: return "SSD"
        }
    }
}

struct MonitorRenderOptions {
    let tb4MaxBytesPerSecond: Double
    let ssdMaxBytesPerSecond: Double
    let pollIntervalSeconds: Double
    let historySeconds: Double
    let color: Bool
    let view: MonitorView
    let historyMetric: HistoryMetric
    let aneMaxGBs: Double
    let socMaxGBs: Double
    let theme: MonitorTheme
    var prefillMaxTokPerSec: Double = 25.0
    var decodeMaxTokPerSec: Double = 25.0
    var cacheMaxima: MonitorCacheMaxima = MonitorCacheMaxima()
    var v2Maxima: MonitorV2Maxima = .default
}

struct NodeDisplay {
    let rank: Int
    let hardware: HardwareSample?
    let metrics: TTDDMetricsSnapshot?
    let linkAge: TimeInterval?
    let latencyMilliseconds: Double?
    let isLocal: Bool
    let cache: TTDDCacheMetricsFile?
    let kvDisk: NanoKVDiskSample?
    var v2: TTDDV2MetricsFile? = nil
    var v2AgeSeconds: TimeInterval? = nil
}

struct NodeHistory {
    var pcpu: MetricHistory
    var ecpu: MetricHistory
    var gpu: MetricHistory
    var ane: MetricHistory
    var ram: MetricHistory
    var tb4: MetricHistory
    var ssd: MetricHistory
    var socBW: MetricHistory
    var prefill: MetricHistory
    var decode: MetricHistory

    /// `windowSeconds` drives the timestamp-based 5-minute history cutoff in
    /// `MetricHistory` (`NB-139`); `main.swift` passes the configured history
    /// window so the chart ages samples by time, not only by capacity.
    init(capacity: Int, windowSeconds: Double? = nil) {
        pcpu = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        ecpu = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        gpu = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        ane = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        ram = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        tb4 = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        ssd = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        socBW = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        prefill = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
        decode = MetricHistory(capacity: capacity, windowSeconds: windowSeconds)
    }

    mutating func reset() {
        pcpu.reset()
        ecpu.reset()
        gpu.reset()
        ane.reset()
        ram.reset()
        tb4.reset()
        ssd.reset()
        socBW.reset()
        prefill.reset()
        decode.reset()
    }
}

private struct MonitorRGB {
    let r: Int
    let g: Int
    let b: Int
}

private enum MonitorPalette {
    static let card = MonitorRGB(r: 16, g: 22, b: 36)
    static let cardBorder = MonitorRGB(r: 0, g: 0, b: 0)
    static let rule = MonitorRGB(r: 169, g: 178, b: 203)
    static let cardRule = MonitorRGB(r: 155, g: 173, b: 193)
    static let title = MonitorRGB(r: 236, g: 238, b: 242)
    static let text = MonitorRGB(r: 229, g: 231, b: 240)
    static let secondary = MonitorRGB(r: 149, g: 157, b: 172)
    static let muted = MonitorRGB(r: 159, g: 166, b: 175)
    static let headerLabel = MonitorRGB(r: 127, g: 162, b: 207)
    static let green = MonitorRGB(r: 146, g: 233, b: 163)
    static let cyan = MonitorRGB(r: 84, g: 225, b: 240)
    static let teal = MonitorRGB(r: 77, g: 196, b: 185)
    static let lavender = MonitorRGB(r: 206, g: 175, b: 241)
    static let amber = MonitorRGB(r: 244, g: 199, b: 113)
    static let gaugeEmpty = MonitorRGB(r: 85, g: 91, b: 103)
    static let offline = MonitorRGB(r: 240, g: 140, b: 140)
}

private enum MonitorANSI {
    static let resetForeground = "\u{1B}[39m"
    static let resetBackground = "\u{1B}[49m"
    static let resetBold = "\u{1B}[22m"

    static func foreground(_ color: MonitorRGB) -> String {
        "\u{1B}[38;2;\(color.r);\(color.g);\(color.b)m"
    }

    static func background(_ color: MonitorRGB) -> String {
        "\u{1B}[48;2;\(color.r);\(color.g);\(color.b)m"
    }

    static func paint(_ string: String, _ color: MonitorRGB, bold: Bool = false) -> String {
        var prefix = ""
        if bold { prefix += "\u{1B}[1m" }
        prefix += foreground(color)
        var suffix = resetForeground
        if bold { suffix = resetBold + suffix }
        return prefix + string + suffix
    }
}

private struct GaugeStyle {
    let leadingWidth: Int
    let gaugeWidth: Int
    let labelWidth: Int
    let valueWidth: Int
    let percentWidth: Int
}

private struct HistorySpec {
    let label: String
    let value: String
    let history: [Double]
    let scale: Double
}

enum MonitorRenderer {
    private static let tokenRateBarMaximum = 25.0

    static func render(
        nodes: [NodeDisplay],
        histories: [NodeHistory],
        monthlyUsage: TTDDMonthlyUsage?,
        servedModel: String?,
        billingModel: String? = nil,
        columns: Int,
        rows: Int,
        options: MonitorRenderOptions
    ) -> [String] {
        let margin = columns >= 100 ? 2 : (columns >= 80 ? 1 : 0)
        let width = max(20, columns - margin * 2 - (margin == 0 ? 1 : 0))
        if options.view == .cache {
            return renderCacheView(
                nodes: nodes, servedModel: servedModel, columns: columns, width: width,
                rows: rows, options: options, margin: margin)
        }
        if options.view == .v2 || options.view == .v3 {
            return renderV2View(
                nodes: nodes, columns: columns, width: width, rows: rows,
                options: options, margin: margin)
        }
        let gap = width >= 90 ? 2 : 1
        let headerHeight = 2
        let footerHeight = 5
        let leftWidth = max(4, (width - gap) / 2)
        let rightWidth = max(4, width - gap - leftWidth)
        let panelInner = max(1, leftWidth - 2)
        let nodeGaugeStyle = gaugeStyle(for: panelInner)
        let clusterIndent = 2
        let clusterMargin = String(repeating: " ", count: clusterIndent)
        let preferredClusterLabelWidth = max(
            1,
            margin + nodeGaugeStyle.leadingWidth + nodeGaugeStyle.labelWidth
                + nodeGaugeStyle.valueWidth - clusterIndent
        )
        let clusterLines = clusterMetricLines(
            metrics: nodes.first?.metrics, inner: width, style: nodeGaugeStyle,
            preferredLabelWidth: preferredClusterLabelWidth,
            prefillMaxTokPerSec: options.prefillMaxTokPerSec,
            decodeMaxTokPerSec: options.decodeMaxTokPerSec)
        let clusterSectionHeight = clusterLines.count + 3
        let clusterMetricIndexes = 3..<(3 + clusterLines.count)
        let panelArea = max(0, rows - headerHeight - footerHeight - clusterSectionHeight)
        let maximumCardHeight = options.view == .now ? 12 : 15
        let topHeight = min(maximumCardHeight, max(2, (panelArea + 1) / 2))
        let bottomHeight = min(maximumCardHeight, max(2, panelArea - topHeight))
        let targetRows = max(1, rows)
        let online = nodes.filter { $0.hardware != nil || $0.metrics != nil }.count

        let pollText = String(format: "%.1fs", options.pollIntervalSeconds)
        let servedLabel: String? = servedModel.map { model in
            let normalized = model.lowercased()
            if normalized.contains("mistral-v3") || normalized.contains("nano-v3") || normalized.contains("v3-exact") {
                return "Mistral 5 Nano V3"
            }
            if normalized.contains("mistral-v2") || normalized.contains("nano-v2") {
                return "Mistral 5 Nano V2"
            }
            if normalized.contains("mistral") || normalized.contains("nemochonk") {
                return "Mistral 5 Nano"
            }
            return "Qwen 3.8"
        }
        let titleLeft = MonitorANSI.paint("TTDD / CLUSTER MONITOR", MonitorPalette.title, bold: true)
            + " " + MonitorANSI.paint(MonitorVersion.current, MonitorPalette.muted)
            + " ·"
            + (servedLabel.map {
                " " + MonitorANSI.paint("SERVING \($0)", MonitorPalette.green)
            } ?? "")
        let statusColor = online == 4 ? MonitorPalette.green : MonitorPalette.amber
        let titleRight = MonitorANSI.paint("●", MonitorPalette.green)
            + " " + MonitorANSI.paint("LIVE", MonitorPalette.green, bold: true)
            + "    " + MonitorANSI.paint("\(online)/4 ONLINE", statusColor, bold: true)
            + "    " + MonitorANSI.paint("POLL \(pollText)", MonitorPalette.text)
        let title = fit(leftRight(titleLeft, titleRight, width: width), width: width)
        let rule = MonitorANSI.paint(String(repeating: "─", count: width), MonitorPalette.rule)

        func panel(for index: Int, height: Int, width: Int) -> [String] {
            guard nodes.indices.contains(index), height > 0 else {
                return []
            }
            let history = index < histories.count ? histories[index] : NodeHistory(capacity: 2)
            return renderPanel(
                display: nodes[index], history: history, width: width, height: height, options: options)
        }

        func combinedRow(_ left: [String], _ right: [String], height: Int) -> [String] {
            var result: [String] = []
            for row in 0..<height {
                let leftLine = row < left.count
                    ? fit(left[row], width: leftWidth)
                    : String(repeating: " ", count: leftWidth)
                let rightLine = row < right.count
                    ? fit(right[row], width: rightWidth)
                    : String(repeating: " ", count: rightWidth)
                result.append(leftLine + String(repeating: " ", count: gap) + rightLine)
            }
            return result
        }

        let footerLeft = MonitorANSI.paint("[n]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Now", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[h]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Hist", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[c]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Cache", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[r]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Reset", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[q]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Quit", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[v]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("V2", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[x]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("V3", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[t]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Theme", MonitorPalette.text)
        let footerRight = MonitorANSI.paint("TB4 polling • Wi-Fi disabled", MonitorPalette.secondary)
        let footer = fit(leftRight(footerLeft, footerRight, width: width), width: width)

        var lines: [String] = [title, rule, ""]
        lines.append(contentsOf: clusterLines)
        lines.append(contentsOf: ["", ""])
        lines.append(contentsOf: combinedRow(
            panel(for: 0, height: topHeight, width: leftWidth),
            panel(for: 1, height: topHeight, width: rightWidth),
            height: topHeight
        ))
        lines.append(contentsOf: combinedRow(
            panel(for: 2, height: bottomHeight, width: leftWidth),
            panel(for: 3, height: bottomHeight, width: rightWidth),
            height: bottomHeight
        ))
        lines.append("")
        lines.append(contentsOf: monthlyUsageLines(
            usage: monthlyUsage,
            servedModel: servedModel ?? billingModel ?? monthlyUsage?.latestModel,
            width: width))
        let footerPadding = options.view == .now ? 0 : max(0, targetRows - (lines.count + 2))
        lines.append(contentsOf: Array(repeating: "", count: footerPadding))
        lines.append(rule)
        lines.append(footer)

        if options.view != .now, lines.count < targetRows {
            lines.append(contentsOf: Array(repeating: "", count: targetRows - lines.count))
        }
        lines = Array(lines.prefix(targetRows))
        if options.color && options.theme == .neonGreen {
            lines = lines.map { applyNeonGreenTheme($0) }
        } else if !options.color {
            lines = lines.map { stripANSI($0) }
        }
        let leftMargin = String(repeating: " ", count: margin)
        return lines.enumerated().map { index, line in
            let lineMargin = clusterMetricIndexes.contains(index) ? clusterMargin : leftMargin
            return fit(lineMargin + line, width: columns)
        }
    }

    private struct CacheLayerSpec {
        let id: String
        let kindId: Int
        let label: String
    }

    private struct CacheGroupSpec {
        let title: String
        let shortTitle: String
        let colorKind: Int // 0=cyan, 1=lavender, 2=teal, 3=green
        let layers: [CacheLayerSpec]
    }

    /// The nine persistent SQLite cache layers grouped by functional subsystem so the `CACHE`
    /// view mirrors TTDD's actual execution pipeline (Prefix/KV -> MoE/Weights -> Prompt/Grammar -> Response).
    private static let cacheGroups: [CacheGroupSpec] = [
        CacheGroupSpec(
            title: "PREFIX & KV CHECKPOINTS",
            shortTitle: "Prefix Hit",
            colorKind: 0,
            layers: [
                CacheLayerSpec(id: "prefix_snapshot", kindId: 0, label: "1 Persistent KV snapshot"),
                CacheLayerSpec(id: "prefix_trie", kindId: 1, label: "2 Block prefix trie"),
            ]
        ),
        CacheGroupSpec(
            title: "EXPERT & WEIGHT RESIDENCY",
            shortTitle: "Expert Hit",
            colorKind: 1,
            layers: [
                CacheLayerSpec(id: "expert_warm", kindId: 2, label: "3 Expert warm-preload"),
                CacheLayerSpec(id: "expert_hotness", kindId: 3, label: "4 Expert hotness seed"),
                CacheLayerSpec(id: "quantized_weights", kindId: 6, label: "7 Quantized weights"),
            ]
        ),
        CacheGroupSpec(
            title: "PROMPT, GRAMMAR & TOOLS",
            shortTitle: "Prompt Hit",
            colorKind: 2,
            layers: [
                CacheLayerSpec(id: "tokenization", kindId: 4, label: "5 Tokenization/template"),
                CacheLayerSpec(id: "grammar", kindId: 5, label: "6 XGrammar grammar"),
                CacheLayerSpec(id: "tool_catalog", kindId: 8, label: "9 Tool catalog"),
            ]
        ),
        CacheGroupSpec(
            title: "EXACT RESPONSE DEDUP",
            shortTitle: "Resp Hit",
            colorKind: 3,
            layers: [
                CacheLayerSpec(id: "exact_response", kindId: 7, label: "8 Exact response"),
            ]
        ),
    ]

    private static var cacheIdeas: [(id: String, kindId: Int, label: String)] {
        cacheGroups.flatMap { group in
            group.layers.map { (id: $0.id, kindId: $0.kindId, label: $0.label) }
        }
    }

    private static func compactCount(_ value: UInt64) -> String {
        if value >= 1_000_000 {
            return String(format: "%.1fM", Double(value) / 1_000_000.0)
        }
        if value >= 10_000 {
            return String(format: "%.0fK", Double(value) / 1_000.0)
        }
        if value >= 1_000 {
            return String(format: "%.1fK", Double(value) / 1_000.0)
        }
        return "\(value)"
    }

    private static func barStrip(ratio: Double?, slots: Int, color: MonitorRGB) -> String {
        guard slots > 0 else { return "" }
        let filled: Int
        if let ratio {
            filled = min(slots, max(0, Int(ceil(clampRatio(ratio) * Double(slots)))))
        } else {
            filled = 0
        }
        var out = ""
        for idx in 0..<slots {
            let symbol = idx < filled ? "■" : "░"
            out += MonitorANSI.paint(
                symbol, idx < filled ? color : MonitorPalette.gaugeEmpty)
        }
        return out
    }

    private static func renderV2View(
        nodes: [NodeDisplay], columns: Int, width: Int, rows: Int,
        options: MonitorRenderOptions, margin: Int
    ) -> [String] {
        func number(_ value: Double?, digits: Int = 1, suffix: String = "") -> String {
            guard let value, value.isFinite else { return "n/a" }
            return String(format: "%.\(digits)f", value) + suffix
        }
        func integer(_ value: Int) -> String { String(value) }

        let isV3 = options.view == .v3 || nodes.contains { ($0.v2?.engine ?? "").lowercased().contains("v3") }
        let pageTitle = isV3 ? "TTDD / V3 EXACT MXFP4" : "TTDD / V2 HYPERPIPE-16"
        var lines: [String] = [
            MonitorANSI.paint(pageTitle, MonitorPalette.title, bold: true)
                + " " + MonitorANSI.paint(MonitorVersion.current, MonitorPalette.muted),
            MonitorANSI.paint(String(repeating: "─", count: width), MonitorPalette.rule),
            "",
        ]
        for rank in 0..<4 {
            guard let node = nodes.indices.contains(rank) ? nodes[rank] : nil else { continue }
            let snapshot = node.v2.map {
                TTDDV2MetricsSnapshot(file: $0, ageSeconds: node.v2AgeSeconds ?? 0)
            }
            let valid = snapshot?.isValid(maxima: options.v2Maxima) == true
            let fresh = snapshot?.isFresh == true
            let status = valid ? "LIVE" : (fresh ? "INVALID" : "n/a")
            let engineSuffix: String = {
                guard let engine = node.v2?.engine, !engine.isEmpty else { return "" }
                return "  engine=\(engine)"
            }()
            lines.append(
                MonitorANSI.paint(isV3 ? "[V3-EXACT] node\(rank + 1)" : "[HYPERPIPE-16] node\(rank + 1)", MonitorPalette.headerLabel, bold: true)
                    + " " + MonitorANSI.paint(status, valid ? MonitorPalette.green : MonitorPalette.amber)
                    + MonitorANSI.paint(engineSuffix, MonitorPalette.secondary)
            )
            if valid, let file = node.v2 {
                lines.append(fit(
                    "  \(file.activeSessions)s \(file.waveMode) V=\(file.treeWidthV) "
                        + "accepted=\(number(file.meanAcceptedTokens, digits: 2)) "
                        + "T1=\(number(file.tier1HitPercent, suffix: "%")) "
                        + "T2=\(number(file.tier2HitPercent, suffix: "%"))",
                    width: width
                ))
                lines.append(fit(
                    "  IDX=\(integer(file.indexerTokens)) KV-RAM=\(integer(file.kvRamTokens)) "
                        + "NVMe=\(number(file.nvmeGiBPerSecond, digits: 2, suffix: " GiB/s")) "
                        + "IOGPU=\(number(file.iogpuMiB, digits: 2, suffix: " MiB")) "
                        + "FP=\(number(file.footprintMiB, digits: 1, suffix: " MiB")) "
                        + "swap=\(file.swapoutsDelta)/\(file.swapinsDelta)",
                    width: width
                ))
            } else {
                lines.append(fit("  V2 telemetry unavailable, stale, or invalid; values=n/a", width: width))
            }
            lines.append("")
        }
        lines.append(MonitorANSI.paint(String(repeating: "─", count: width), MonitorPalette.rule))
        lines.append("[n] NOW  [h] HISTORY  [c] CACHE  [v] V2  [x] V3  [t] THEME  [q] Quit")
        if !options.color {
            lines = lines.map { stripANSI($0) }
        }
        let leftMargin = String(repeating: " ", count: margin)
        return lines.prefix(max(1, rows)).map { fit(leftMargin + $0, width: columns) }
    }

    private static func renderCacheView(
        nodes: [NodeDisplay], servedModel: String?, columns: Int, width: Int, rows: Int,
        options: MonitorRenderOptions, margin: Int
    ) -> [String] {
        let online = nodes.filter { $0.cache != nil || $0.hardware != nil || $0.metrics != nil }.count
        enum CacheNodeStatus: String {
            case live = "LIVE"
            case disabled = "DISABLED"
            case stale = "STALE"
            case absent = "--"
        }
        let cacheMax = options.cacheMaxima
        let hitRateScale = max(0.01, min(1.0, cacheMax.hitRateMaxPercent / 100.0))
        let now = Date().timeIntervalSince1970
        func cacheStatus(_ node: NodeDisplay?) -> CacheNodeStatus {
            guard let node, let cache = node.cache else { return .absent }
            if cache.enabled == false || cache.operational == false { return .disabled }
            // NB-150: Prefer node-local `observedAgeSeconds` computed on the producing node
            // (plus monotonic `linkAge` since reception) so remote clock skew never misclassifies LIVE vs STALE.
            let fileAge: Double? = if let localAge = cache.observedAgeSeconds {
                localAge + max(0.0, node.linkAge ?? 0.0)
            } else if let updated = cache.updatedAt {
                max(0.0, now - updated)
            } else {
                nil
            }
            if let fileAge, fileAge <= cacheMax.staleAfterSeconds {
                return .live
            }
            // NB-136: When a node's hardware/link is online and its cache store is operational,
            // an idle node with the optional KV heartbeat gated off does not rewrite `ttdd-cache.metrics.json`
            // on every tick; keep it LIVE while the node telemetry link itself is fresh rather than false-STALE.
            let v3EngineFresh = node.v2.map { file in
                (file.engine ?? "").lowercased().contains("v3")
                    && max(0.0, (node.v2AgeSeconds ?? 0.0) + max(0.0, node.linkAge ?? 0.0)) <= 5.0
            } ?? false
            if cache.enabled == true,
                cache.operational != false,
                cache.kv == nil || v3EngineFresh,
                (node.hardware != nil || node.metrics != nil),
                (node.linkAge ?? 0.0) <= 5.0
            {
                return .live
            }
            return .stale
        }
        let statuses = (0..<4).map { rank in
            cacheStatus(nodes.indices.contains(rank) ? nodes[rank] : nil)
        }
        let allLive = statuses.allSatisfy { $0 == .live }
        let anyDisabled = statuses.contains(.disabled)
        let pollText = String(format: "%.1fs", options.pollIntervalSeconds)
        let servedLabel: String? = servedModel.map { model in
            let normalized = model.lowercased()
            if normalized.contains("mistral-v3") || normalized.contains("nano-v3") || normalized.contains("v3-exact") {
                return "Mistral 5 Nano V3"
            }
            if normalized.contains("mistral-v2") || normalized.contains("nano-v2") {
                return "Mistral 5 Nano V2"
            }
            if normalized.contains("mistral") || normalized.contains("nemochonk") {
                return "Mistral 5 Nano"
            }
            return "Qwen 3.8"
        }
        let titleLeft = MonitorANSI.paint("TTDD / CLUSTER MONITOR", MonitorPalette.title, bold: true)
            + " " + MonitorANSI.paint(MonitorVersion.current, MonitorPalette.muted)
            + " · " + MonitorANSI.paint("CACHE & KV", MonitorPalette.green)
            + (servedLabel.map { " · " + MonitorANSI.paint($0, MonitorPalette.green) } ?? "")
        let statusColor = allLive ? MonitorPalette.green : MonitorPalette.amber
        let liveWord = allLive ? "LIVE" : (anyDisabled ? "DISABLED" : "STALE")
        let titleRight = MonitorANSI.paint("●", statusColor)
            + " " + MonitorANSI.paint(liveWord, statusColor, bold: true)
            + "    " + MonitorANSI.paint("\(online)/4 ONLINE", online == 4 ? MonitorPalette.green : MonitorPalette.amber, bold: true)
            + "    " + MonitorANSI.paint("POLL \(pollText)", MonitorPalette.text)
        let title = fit(leftRight(titleLeft, titleRight, width: width), width: width)
        let rule = MonitorANSI.paint(String(repeating: "─", count: width), MonitorPalette.rule)

        func groupColor(_ kind: Int) -> MonitorRGB {
            switch kind {
            case 0: return MonitorPalette.cyan
            case 1: return MonitorPalette.lavender
            case 2: return MonitorPalette.teal
            default: return MonitorPalette.green
            }
        }

        // Top side-by-side start-page-style 20-cell gauge summary (Cluster Group Hit Rates | Cluster Storage & KV):
        let summaryGap = width >= 90 ? 2 : 1
        let leftColW = max(10, (width - summaryGap) / 2)
        let rightColW = max(10, width - summaryGap - leftColW)
        let leftStyle = gaugeStyle(for: leftColW)
        let rightStyle = gaugeStyle(for: rightColW)

        var clusterGroupGauges: [String] = []
        for group in cacheGroups {
            var hitsSum: UInt64 = 0
            var missesSum: UInt64 = 0
            for rank in 0..<4 where statuses[rank] == .live {
                guard nodes.indices.contains(rank), let cache = nodes[rank].cache else { continue }
                for layer in group.layers {
                    if let st = cache.stat(for: layer.kindId, fallbackID: layer.id) {
                        hitsSum &+= st.hits
                        missesSum &+= st.misses
                    }
                }
            }
            let total = hitsSum &+ missesSum
            let rawRatio: Double? = total > 0 ? Double(hitsSum) / Double(total) : nil
            let ratio: Double? = rawRatio.map { $0 / hitRateScale }
            let detail = total > 0 ? "\(compactCount(hitsSum))/\(compactCount(missesSum))" : "0/0"
            clusterGroupGauges.append(
                gaugeLine(
                    label: group.shortTitle,
                    detail: detail,
                    ratio: ratio,
                    percentOverride: rawRatio,
                    color: groupColor(group.colorKind),
                    inner: leftColW,
                    style: leftStyle
                ))
        }

        var sqlUsedCluster: Int64 = 0
        var liveCacheNodes = 0
        var kvHotCluster: Int64 = 0
        var idxCluster: Int64 = 0
        var kvDiskCluster: Int64 = 0
        var hasKvNodes = false
        var ssdUsedCluster: UInt64 = 0
        var ssdTotalCluster: UInt64 = 0
        var anySharedKV = false
        for rank in 0..<4 {
            let node = nodes.indices.contains(rank) ? nodes[rank] : nil
            if statuses[rank] == .live, let cache = node?.cache {
                liveCacheNodes += 1
                sqlUsedCluster += cache.actualBytes ?? cache.usedBytes ?? 0
                if let kv = cache.kv {
                    hasKvNodes = true
                    kvHotCluster += kv.hotBytes ?? 0
                    idxCluster += kv.indexerBytes ?? 0
                    kvDiskCluster += kv.diskBytes ?? 0
                    if kv.sharedMode == true { anySharedKV = true }
                } else if let fb = node?.kvDisk {
                    hasKvNodes = true
                    kvDiskCluster += fb.diskBytes
                }
            } else if let fb = node?.kvDisk {
                hasKvNodes = true
                kvDiskCluster += fb.diskBytes
            }
            if let hw = node?.hardware, let free = hw.diskFreeBytes, let total = hw.diskTotalBytes, total >= free {
                let used = total &- free
                let configuredTotal = cacheMax.ssdNodeMaxGiB.map {
                    max(used, UInt64($0 * 1_073_741_824.0))
                } ?? total
                ssdUsedCluster &+= used
                ssdTotalCluster &+= configuredTotal
            }
        }
        let sqlClusterCapBytes = cacheMax.resolvedSqliteClusterMaxBytes
        let sqlRatio: Double? = (liveCacheNodes > 0 && sqlClusterCapBytes > 0)
            ? Double(sqlUsedCluster) / sqlClusterCapBytes : nil
        let sqlDetail = (liveCacheNodes > 0 && sqlClusterCapBytes > 0)
            ? String(
                format: "%.1f/%.0fG",
                Double(sqlUsedCluster) / 1_073_741_824.0,
                sqlClusterCapBytes / 1_073_741_824.0)
            : "n/a"
        let kvIdxBytes = kvHotCluster + idxCluster
        let kvRamCapBytes = cacheMax.resolvedClusterKvRamMaxBytes(anySharedMode: anySharedKV)
        let kvRamRatio: Double? = kvIdxBytes > 0
            ? Double(kvIdxBytes) / kvRamCapBytes : (online > 0 ? 0.0 : nil)
        let kvRamDetail = "\(formatKVBytes(kvHotCluster))+\(formatKVBytes(idxCluster))"
        let kvDiskClusterCapBytes = 4.0 * cacheMax.resolvedNodeKvDiskMaxBytes(sharedMode: anySharedKV)
        let kvDiskRatio: Double? = (hasKvNodes && kvDiskClusterCapBytes > 0)
            ? Double(kvDiskCluster) / kvDiskClusterCapBytes : nil
        let kvDiskDetail = (hasKvNodes && kvDiskClusterCapBytes > 0)
            ? String(
                format: "%.1f/%.0fG",
                Double(kvDiskCluster) / 1_073_741_824.0,
                kvDiskClusterCapBytes / 1_073_741_824.0)
            : String(format: "%.2fG", Double(kvDiskCluster) / 1_073_741_824.0)
        let ssdRatio: Double? = ssdTotalCluster > 0 ? Double(ssdUsedCluster) / Double(ssdTotalCluster) : nil
        let ssdFreeGiB = ssdTotalCluster >= ssdUsedCluster
            ? Double(ssdTotalCluster &- ssdUsedCluster) / 1_073_741_824.0 : 0.0
        let ssdDetailText = ssdTotalCluster > 0 ? String(format: "%.0fG free", ssdFreeGiB) : "n/a"

        let clusterStorageGauges: [String] = [
            gaugeLine(
                label: "SQLite", detail: sqlDetail, ratio: sqlRatio,
                color: MonitorPalette.amber, inner: rightColW, style: rightStyle),
            gaugeLine(
                label: "KV+Idx", detail: kvRamDetail, ratio: kvRamRatio,
                color: MonitorPalette.cyan, inner: rightColW, style: rightStyle),
            gaugeLine(
                label: "KV Disk", detail: kvDiskDetail, ratio: kvDiskRatio,
                color: MonitorPalette.teal, inner: rightColW, style: rightStyle),
            gaugeLine(
                label: "SSD Cap", detail: ssdDetailText, ratio: ssdRatio,
                color: MonitorPalette.amber, inner: rightColW, style: rightStyle),
        ]

        var lines: [String] = [title, rule]
        let showTopGauges = rows >= 30 && width >= 72
        if showTopGauges {
            for idx in 0..<4 {
                let l = fit(clusterGroupGauges[idx], width: leftColW)
                let r = fit(clusterStorageGauges[idx], width: rightColW)
                lines.append(fit(l + String(repeating: " ", count: summaryGap) + r, width: width))
            }
            lines.append(MonitorANSI.paint(String(repeating: "─", count: width), MonitorPalette.secondary))
        } else if rows >= 24 {
            lines.append("")
        }

        let labelWidth = max(20, min(28, width / 5 + 2))
        let nodeWidth = max(10, (width - labelWidth) / 4)
        let miniBarSlots = nodeWidth >= 23 ? 6 : (nodeWidth >= 19 ? 4 : 0)
        var header = fit("CACHE GROUP / LAYER", width: labelWidth)
        for rank in 0..<4 {
            let colHeader = miniBarSlots > 0
                ? "node\(rank + 1) bar   %   h/m"
                : "node\(rank + 1) % / h/m"
            header += fit(colHeader, width: nodeWidth)
        }
        lines.append(fit(MonitorANSI.paint(header, MonitorPalette.headerLabel, bold: true), width: width))
        lines.append(MonitorANSI.paint(String(repeating: "─", count: width), MonitorPalette.secondary))

        let showGroupHeaders = rows >= 34
        let drawUnderlines = options.theme != .neonGreen && !showGroupHeaders
        for (gIdx, group) in cacheGroups.enumerated() {
            let gColor = groupColor(group.colorKind)
            if showGroupHeaders {
                let hdr = "▸ " + group.title
                lines.append(fit(MonitorANSI.paint(hdr, gColor, bold: true), width: width))
            }
            for (lIdx, idea) in group.layers.enumerated() {
                let rowLabel = showGroupHeaders ? ("  " + idea.label) : idea.label
                var line = fit(MonitorANSI.paint(rowLabel, MonitorPalette.text), width: labelWidth)
                for rank in 0..<4 {
                    let node = nodes.indices.contains(rank) ? nodes[rank] : nil
                    let status = statuses[rank]
                    if status == .live,
                        let stat = node?.cache?.stat(for: idea.kindId, fallbackID: idea.id)
                    {
                        if let rate = stat.hitRate {
                            let color = rate > 0.05 ? gColor : MonitorPalette.amber
                            let hm = "\(compactCount(stat.hits))/\(compactCount(stat.misses))"
                            if miniBarSlots > 0 {
                                let bar = barStrip(
                                    ratio: rate / hitRateScale, slots: miniBarSlots, color: color)
                                let pct = String(format: "%5.1f%%", rate * 100)
                                let cell = bar + " " + MonitorANSI.paint("\(pct) \(hm)", color)
                                line += fit(cell, width: nodeWidth)
                            } else {
                                let text = String(format: "%5.1f%% %@", rate * 100, hm)
                                line += fit(MonitorANSI.paint(text, color), width: nodeWidth)
                            }
                        } else {
                            let cell: String
                            if miniBarSlots > 0 {
                                let bar = barStrip(ratio: nil, slots: miniBarSlots, color: gColor)
                                cell = bar + " " + MonitorANSI.paint("  --  0/0", MonitorPalette.muted)
                            } else {
                                cell = MonitorANSI.paint("-- 0/0", MonitorPalette.muted)
                            }
                            line += fit(cell, width: nodeWidth)
                        }
                    } else if status == .live {
                        line += fit(MonitorANSI.paint("--", MonitorPalette.muted), width: nodeWidth)
                    } else {
                        line += fit(
                            MonitorANSI.paint(status.rawValue, MonitorPalette.amber), width: nodeWidth)
                    }
                }
                var fitted = fit(line, width: width)
                if drawUnderlines && lIdx == group.layers.count - 1 && gIdx < cacheGroups.count - 1 {
                    fitted = groupSeparator(fitted)
                }
                lines.append(fitted)
            }
        }

        // Sub-cache telemetry breakdown (`ram`/`ssd`/`tok`/`tmpl`/`toolrender`, NB-114) when space permits:
        let anySubCaches = (0..<4).contains { rank in
            statuses[rank] == .live
                && nodes.indices.contains(rank)
                && !(nodes[rank].cache?.subCaches?.isEmpty ?? true)
        }
        if anySubCaches && rows >= lines.count + 11 {
            var subLine = fit(
                MonitorANSI.paint("  ↳ SUBCACHE", MonitorPalette.secondary), width: labelWidth)
            let subOrder: [(key: String, short: String)] = [
                ("chatwire", "c"), ("tokseg", "g"), ("tok", "t"),
                ("toolrender", "tr"), ("ram", "r"), ("ssd", "s"), ("tmpl", "m"),
            ]
            for rank in 0..<4 {
                if statuses[rank] == .live,
                    nodes.indices.contains(rank),
                    let subs = nodes[rank].cache?.subCaches, !subs.isEmpty
                {
                    var parts: [String] = []
                    for (key, short) in subOrder {
                        guard let st = subs[key], let rate = st.hitRate else { continue }
                        parts.append("\(short):\(String(format: "%.0f%%", rate * 100))")
                        if parts.count >= 4 { break }
                    }
                    let summary = parts.isEmpty ? "--" : parts.joined(separator: " ")
                    subLine += fit(MonitorANSI.paint(summary, MonitorPalette.secondary), width: nodeWidth)
                } else {
                    subLine += fit(MonitorANSI.paint("--", MonitorPalette.muted), width: nodeWidth)
                }
            }
            lines.append(fit(subLine, width: width))
        }

        lines.append(MonitorANSI.paint(String(repeating: "─", count: width), MonitorPalette.secondary))

        // Per-node SQLite quota + Distributed KV / DSA Indexer / SSD Storage section (with mini bars!):
        if nodes.contains(where: { $0.cache != nil }) {
            var sqlStoreLine = fit(
                MonitorANSI.paint("SQLITE QUOTA / ENTRIES", MonitorPalette.headerLabel, bold: true),
                width: labelWidth)
            for rank in 0..<4 {
                if nodes.indices.contains(rank), let cache = nodes[rank].cache,
                    statuses[rank] == .live
                {
                    let usedBytes = cache.actualBytes ?? cache.usedBytes ?? 0
                    let nodeSqlCapBytes = cacheMax.resolvedSqliteNodeMaxBytes
                    let usedGiB = Double(usedBytes) / 1_073_741_824.0
                    let quotaGiB = nodeSqlCapBytes / 1_073_741_824.0
                    let entries = cacheIdeas.compactMap {
                        cache.stat(for: $0.kindId, fallbackID: $0.id)
                    }.reduce(0) { $0 + ($1.entries ?? 0) }
                    let ratio: Double? = nodeSqlCapBytes > 0
                        ? Double(usedBytes) / nodeSqlCapBytes : nil
                    let txt = String(format: "%.1f/%.0fG (%de)", usedGiB, quotaGiB, entries)
                    if miniBarSlots > 0 {
                        let bar = barStrip(ratio: ratio, slots: miniBarSlots, color: MonitorPalette.amber)
                        sqlStoreLine += fit(
                            bar + " " + MonitorANSI.paint(txt, MonitorPalette.secondary),
                            width: nodeWidth)
                    } else {
                        sqlStoreLine += fit(
                            MonitorANSI.paint(txt, MonitorPalette.secondary), width: nodeWidth)
                    }
                } else {
                    sqlStoreLine += fit(
                        MonitorANSI.paint("--", MonitorPalette.amber), width: nodeWidth)
                }
            }
            lines.append(fit(sqlStoreLine, width: width))
        }

        var kvProfileLine = fit(
            MonitorANSI.paint("KV PROFILE", MonitorPalette.headerLabel, bold: true), width: labelWidth)
        var kvRamLine = fit(
            MonitorANSI.paint("KV + INDEXER RAM", MonitorPalette.headerLabel, bold: true), width: labelWidth)
        var kvDiskLine = fit(
            MonitorANSI.paint("KV DISK / BACKING", MonitorPalette.headerLabel, bold: true), width: labelWidth)
        var diskFreeLine = fit(
            MonitorANSI.paint("NODE SSD FREE", MonitorPalette.headerLabel, bold: true), width: labelWidth)

        for rank in 0..<4 {
            let node = nodes.indices.contains(rank) ? nodes[rank] : nil
            let kv = node?.cache?.kv
            let liveKV = statuses[rank] == .live
            let kvColor = liveKV ? MonitorPalette.cyan : MonitorPalette.amber

            let profileText: String
            let ramText: String
            let ramRatio: Double?
            let diskText: String
            let diskRatio: Double?
            let diskColor: MonitorRGB

            if let kv {
                let isShared = kv.sharedMode == true
                profileText = Self.kvStatsText(kv)
                let hot = kv.hotBytes ?? 0
                let idx = kv.indexerBytes ?? 0
                ramText = "\(Self.formatKVBytes(kv.hotBytes)) + \(Self.formatKVBytes(kv.indexerBytes))"
                let nodeRamCap = cacheMax.resolvedNodeKvRamMaxBytes(sharedMode: isShared)
                ramRatio = nodeRamCap > 0 ? Double(hot + idx) / nodeRamCap : 0.0
                let nodeDiskCapBytes = cacheMax.resolvedNodeKvDiskMaxBytes(sharedMode: isShared)
                diskText = Self.formatKVDisk(kv, maxBytesOverride: nodeDiskCapBytes)
                diskRatio = nodeDiskCapBytes > 0
                    ? Double(kv.diskBytes ?? 0) / nodeDiskCapBytes : 0.0
                diskColor = liveKV ? MonitorPalette.teal : MonitorPalette.amber
            } else if let fallbackDisk = node?.kvDisk {
                profileText = "--"
                ramText = "--"
                ramRatio = nil
                let gib = Double(fallbackDisk.diskBytes) / 1_073_741_824.0
                diskText = String(format: "%.2fG (%df)", gib, fallbackDisk.diskFiles)
                diskRatio = nil
                diskColor = MonitorPalette.secondary
            } else {
                profileText = "--"
                ramText = "--"
                ramRatio = nil
                diskText = "--"
                diskRatio = nil
                diskColor = MonitorPalette.amber
            }

            let freeText: String
            let freeUsedRatio: Double?
            let freeColor: MonitorRGB
            if let hardware = node?.hardware,
                let free = hardware.diskFreeBytes,
                let hwTotal = hardware.diskTotalBytes,
                hwTotal > 0
            {
                let used = hwTotal >= free ? (hwTotal &- free) : 0
                let effectiveTotal = cacheMax.ssdNodeMaxGiB.map {
                    max(used, UInt64($0 * 1_073_741_824.0))
                } ?? hwTotal
                let effectiveFree = effectiveTotal >= used ? (effectiveTotal &- used) : 0
                let freeGiB = Double(effectiveFree) / 1_073_741_824.0
                let totalGiB = Double(effectiveTotal) / 1_073_741_824.0
                if nodeWidth >= 18 {
                    freeText = String(format: "%.0f/%.0fG free", freeGiB, totalGiB)
                } else {
                    freeText = String(format: "%.1fG", freeGiB)
                }
                let freeShare = effectiveTotal > 0 ? Double(effectiveFree) / Double(effectiveTotal) : 0.0
                freeUsedRatio = 1.0 - freeShare
                freeColor = freeShare < cacheMax.ssdLowFreeWarnRatio
                    ? MonitorPalette.amber : MonitorPalette.green
            } else if let hardware = node?.hardware,
                let free = hardware.diskFreeBytes
            {
                freeText = String(format: "%.1fG free", Double(free) / 1_073_741_824.0)
                freeUsedRatio = nil
                freeColor = MonitorPalette.green
            } else {
                freeText = "--"
                freeUsedRatio = nil
                freeColor = MonitorPalette.amber
            }

            kvProfileLine += fit(
                MonitorANSI.paint(profileText, liveKV ? MonitorPalette.text : MonitorPalette.amber),
                width: nodeWidth)
            if miniBarSlots > 0, ramRatio != nil {
                let bar = barStrip(ratio: ramRatio, slots: miniBarSlots, color: kvColor)
                kvRamLine += fit(bar + " " + MonitorANSI.paint(ramText, kvColor), width: nodeWidth)
            } else {
                kvRamLine += fit(MonitorANSI.paint(ramText, kvColor), width: nodeWidth)
            }
            if miniBarSlots > 0, diskRatio != nil {
                let bar = barStrip(ratio: diskRatio, slots: miniBarSlots, color: diskColor)
                kvDiskLine += fit(bar + " " + MonitorANSI.paint(diskText, diskColor), width: nodeWidth)
            } else {
                kvDiskLine += fit(MonitorANSI.paint(diskText, diskColor), width: nodeWidth)
            }
            if miniBarSlots > 0, freeUsedRatio != nil {
                let bar = barStrip(ratio: freeUsedRatio, slots: miniBarSlots, color: freeColor)
                diskFreeLine += fit(bar + " " + MonitorANSI.paint(freeText, freeColor), width: nodeWidth)
            } else {
                diskFreeLine += fit(MonitorANSI.paint(freeText, freeColor), width: nodeWidth)
            }
        }
        lines.append(fit(kvProfileLine, width: width))
        lines.append(fit(kvRamLine, width: width))
        lines.append(fit(kvDiskLine, width: width))
        lines.append(fit(diskFreeLine, width: width))

        let footerLeft = MonitorANSI.paint("[n]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Now", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[h]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Hist", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[c]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Cache", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[r]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Reset", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[q]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Quit", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[v]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("V2", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[x]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("V3", MonitorPalette.text)
            + "  " + MonitorANSI.paint("[t]", MonitorPalette.headerLabel) + " "
            + MonitorANSI.paint("Theme", MonitorPalette.text)
        let footerRight = MonitorANSI.paint("TB4 polling • Wi-Fi disabled", MonitorPalette.secondary)
        let footer = fit(leftRight(footerLeft, footerRight, width: width), width: width)
        let footerPadding = max(0, rows - (lines.count + 2))
        lines.append(contentsOf: Array(repeating: "", count: footerPadding))
        lines.append(rule)
        lines.append(footer)
        if lines.count < rows {
            lines.append(contentsOf: Array(repeating: "", count: rows - lines.count))
        }
        lines = Array(lines.prefix(rows))
        if options.color && options.theme == .neonGreen {
            lines = lines.map { applyNeonGreenTheme($0) }
        } else if !options.color {
            lines = lines.map { stripANSI($0) }
        }
        let leftMargin = String(repeating: " ", count: margin)
        return lines.map { fit(leftMargin + $0, width: columns) }
    }

    private static func kvStatsText(_ kv: TTDDKVStatsFile) -> String {
        guard let bits = kv.kvBits, let idx = kv.indexerBits,
            let sessions = kv.sessions, let context = kv.contextLimit
        else { return "--" }
        let engineTag = (kv.engine ?? "").lowercased().contains("v3")
        let modeTag = engineTag ? " [V3]" : ((kv.sharedMode == true) ? " [4x1M]" : " [DCP]")
        let hotPart: String
        if let hot = kv.hotWindowTokens, hot > 0 {
            hotPart = "/\(formatTokenWindow(hot))"
        } else {
            hotPart = ""
        }
        return "\(bits)b/\(idx)b \(sessions)s \(formatContextTokens(context))\(hotPart)\(modeTag)"
    }

    private static func formatTokenWindow(_ tokens: Int) -> String {
        if tokens >= 1_048_576 {
            let m = Double(tokens) / 1_048_576.0
            return m.rounded() == m ? "\(Int(m))M" : String(format: "%.1fM", m)
        }
        if tokens >= 1_024 {
            let k = Double(tokens) / 1_024.0
            return String(format: "%.0fK", k)
        }
        return "\(tokens)"
    }

    private static func formatContextTokens(_ tokens: Int) -> String {
        if tokens >= 1_048_576, tokens % 1_048_576 == 0 {
            return "\(tokens / 1_048_576)M"
        }
        if tokens >= 1_024, tokens % 1_024 == 0 {
            return "\(tokens / 1_024)K"
        }
        return "\(tokens)"
    }

    private static func formatKVBytes(_ bytes: Int64?) -> String {
        guard let bytes, bytes >= 0 else { return "--" }
        let mib = Double(bytes) / 1_048_576.0
        if mib >= 1_024 {
            return String(format: "%.2fG", mib / 1_024.0)
        }
        if mib >= 10 {
            return String(format: "%.0fM", mib)
        }
        return String(format: "%.1fM", mib)
    }

    private static func formatKVDisk(_ kv: TTDDKVStatsFile, maxBytesOverride: Double? = nil) -> String {
        let used = Double(kv.diskBytes ?? 0) / 1_073_741_824.0
        if let maxOverride = maxBytesOverride, maxOverride > 0 {
            let maxGiB = maxOverride / 1_073_741_824.0
            let fmt = maxGiB.truncatingRemainder(dividingBy: 1.0) == 0
                ? "%.2f/%.0fG" : "%.2f/%.2fG"
            return String(format: fmt, used, maxGiB)
        }
        if let maxBytes = kv.maxContextBytes, maxBytes > 0 {
            let maxGiB = Double(maxBytes) / 1_073_741_824.0
            return String(format: "%.2f/%.2fG", used, maxGiB)
        }
        return String(format: "%.2fG", used)
    }

    private static func renderPanel(
        display: NodeDisplay,
        history: NodeHistory,
        width: Int,
        height: Int,
        options: MonitorRenderOptions
    ) -> [String] {
        let inner = max(1, width - 2)
        let contentRows = max(0, height - 4)
        let online = display.hardware != nil || display.metrics != nil
        let nodeName = "node\(display.rank + 1)"
        let tag = display.isLocal ? "SSH" : "TB4"
        let swap = "Swap " + swapDetail(display: display)
        let nodeLeft = MonitorANSI.paint(nodeName, MonitorPalette.title, bold: true)
            + " " + MonitorANSI.paint("•", MonitorPalette.title)
            + " " + MonitorANSI.paint(tag, MonitorPalette.title, bold: true)
            + " " + MonitorANSI.paint("•", MonitorPalette.title)
            + " " + MonitorANSI.paint(swap, MonitorPalette.text)
        let nodeRight: String
        if !online {
            nodeRight = MonitorANSI.paint("●", MonitorPalette.offline)
                + " " + MonitorANSI.paint("OFFLINE", MonitorPalette.offline, bold: true)
        } else if let latency = display.latencyMilliseconds, latency.isFinite, latency >= 0 {
            let text = latency < 1
                ? String(format: "%.2f ms", latency)
                : String(format: "%.1f ms", latency)
            nodeRight = MonitorANSI.paint("●", MonitorPalette.green)
                + " " + MonitorANSI.paint(text, MonitorPalette.green, bold: true)
        } else {
            nodeRight = MonitorANSI.paint("●", MonitorPalette.green)
                + " " + MonitorANSI.paint("-- ms", MonitorPalette.secondary, bold: true)
        }
        let header: String
        if inner >= 62 {
            header = " " + leftRight(nodeLeft, nodeRight, width: max(0, inner - 2)) + " "
        } else {
            header = leftRight(nodeLeft, nodeRight, width: inner)
        }
        let separator = MonitorANSI.paint(
            String(repeating: "─", count: inner), MonitorPalette.cardRule
        )

        let content: [String]
        switch options.view {
        case .now:
            content = nowContent(
                display: display, inner: inner, contentRows: contentRows, options: options)
        case .history:
            content = historyContent(
                display: display, history: history, inner: inner, contentRows: contentRows,
                options: options)
        case .cache, .v2, .v3:
            content = []
        }

        var panel: [String] = []
        panel.append(
            MonitorANSI.background(MonitorPalette.card)
                + MonitorANSI.paint(
                    "╭" + String(repeating: "─", count: max(0, width - 2)) + "╮",
                    MonitorPalette.cardBorder
                )
                + MonitorANSI.resetBackground
        )
        panel.append(panelRow(header, inner: inner))
        panel.append(panelRow(separator, inner: inner))
        for row in 0..<contentRows {
            let line = row < content.count ? content[row] : ""
            panel.append(panelRow(line, inner: inner))
        }
        panel.append(
            MonitorANSI.background(MonitorPalette.card)
                + MonitorANSI.paint(
                    "╰" + String(repeating: "─", count: max(0, width - 2)) + "╯",
                    MonitorPalette.cardBorder
                )
                + MonitorANSI.resetBackground
        )
        return panel
    }

    private static func panelRow(_ content: String, inner: Int) -> String {
        MonitorANSI.background(MonitorPalette.card)
            + MonitorANSI.paint("│", MonitorPalette.cardBorder)
            + fit(content, width: inner)
            + MonitorANSI.paint("│", MonitorPalette.cardBorder)
            + MonitorANSI.resetBackground
    }

    private static func monthlyUsageLines(
        usage: TTDDMonthlyUsage?, servedModel: String?, width: Int
    ) -> [String] {
        let tokenPrefix = "TOKENS (1 Month)"
        let costPrefix = "Cost USD"
        guard let usage else {
            return [
                fit(
                    MonitorANSI.paint(
                        "\(tokenPrefix) unavailable", MonitorPalette.secondary),
                    width: width),
                fit(
                    MonitorANSI.paint(
                        "\(costPrefix) unavailable", MonitorPalette.secondary),
                    width: width),
            ]
        }
        let selectedModel = (servedModel ?? usage.latestModel).map {
            TTDDUsageModel.classify($0)
        }
        let usageByModel = usage.modelUsageByModel(
            fallbackModel: selectedModel ?? .qwen38Flash)
        let displayedTokens: (
            totalTokens: Int, totalInputTokens: Int, inputTokens: Int,
            outputTokens: Int, cacheReadTokens: Int, cacheWriteTokens: Int
        )
        let cost: (input: Int, output: Int, cacheRead: Int, cacheWrite: Int, total: Int)
        if let selectedModel, let activeUsage = usageByModel[selectedModel] {
            displayedTokens = (
                totalTokens: activeUsage.totalTokens,
                totalInputTokens: activeUsage.totalInputTokens,
                inputTokens: activeUsage.inputTokens,
                outputTokens: activeUsage.outputTokens,
                cacheReadTokens: activeUsage.cacheReadTokens,
                cacheWriteTokens: activeUsage.cacheWriteTokens
            )
            cost = activeUsage.allocatedCostCents()
        } else {
            displayedTokens = (
                totalTokens: usage.totalTokens,
                totalInputTokens: usage.totalInputTokens,
                inputTokens: usage.inputTokens,
                outputTokens: usage.outputTokens,
                cacheReadTokens: usage.cacheReadTokens,
                cacheWriteTokens: usage.cacheWriteTokens
            )
            let combinedCosts = TTDDUsageModel.allCases.reduce(
                into: [0.0, 0.0, 0.0, 0.0]
            ) { acc, model in
                let m = usageByModel[model] ?? TTDDModelUsage(model: model)
                acc[0] += m.inputCost()
                acc[1] += m.outputCost()
                acc[2] += m.cacheReadCost()
                acc[3] += m.cacheWriteCost()
            }
            cost = TTDDMonthlyUsage.allocateCombinedCostCents(combinedCosts)
        }
        let totalInput = max(0, displayedTokens.totalInputTokens)
        let cacheHitPercent =
            totalInput > 0
            ? Int((Double(displayedTokens.cacheReadTokens) / Double(totalInput) * 100.0).rounded())
            : 0
        // OpenAI-dashboard prompt view with Mistral website billing buckets:
        // Input is all prompt tokens; Cached input is the discounted cache-read
        // subset. Internal cache-write tokens are newly processed input and are
        // billed at the normal Input rate, not as a separate Mistral category.
        let labels = ["Total", "Input", "Cache Hit", "Cached Input", "Cached Write", "Output"]
        let tokenValues = [
            compactInteger(displayedTokens.totalTokens),
            compactInteger(displayedTokens.totalInputTokens),
            "\(cacheHitPercent)%",
            compactInteger(displayedTokens.cacheReadTokens),
            compactInteger(displayedTokens.cacheWriteTokens),
            compactInteger(displayedTokens.outputTokens),
        ]
        let tokenGroups = zip(labels, tokenValues).map { label, value in
            "\(label) \(value)"
        }
        let costCents: [Int?] = [
            cost.total, cost.input + cost.cacheWrite, nil, cost.cacheRead, nil, cost.output,
        ]
        let costValues: [String?] = costCents.map { cents in
            guard let cents else { return nil }
            return String(format: "$%.2f", Double(cents) / 100.0)
        }
        let costGroups = zip(labels, costValues).map { label, value in
            guard let value else { return "" }
            return "\(label) \(value)"
        }
        let rows = [
            (prefix: tokenPrefix, groups: tokenGroups),
            (prefix: costPrefix, groups: costGroups),
        ]
        let prefixWidth = (rows.map { visibleWidth($0.prefix) }.max() ?? 0) + 2
        let widths = labels.indices.map { index in
            rows.map { visibleWidth($0.groups[index]) }.max() ?? 0
        }
        let available = width - prefixWidth - widths.reduce(0, +)
        let gap = max(1, min(4, available / max(1, labels.count - 1)))
        func render(_ prefix: String, _ groups: [String]) -> String {
            var line = prefix
            line += String(
                repeating: " ", count: max(0, prefixWidth - visibleWidth(prefix)))
            for index in groups.indices {
                line += groups[index]
                line += String(
                    repeating: " ",
                    count: max(0, widths[index] - visibleWidth(groups[index])))
                if index < groups.count - 1 {
                    line += String(repeating: " ", count: gap)
                }
            }
            return line
        }
        return rows.map { row in
            fit(
                MonitorANSI.paint(render(row.prefix, row.groups), MonitorPalette.text),
                width: width)
        }
    }

    private static func compactInteger(_ value: Int) -> String {
        let magnitude = max(0, value)
        if magnitude < 1_000 { return groupedInteger(magnitude) }
        let units = ["K", "M", "B", "T", "P", "E"]
        var scaled = Double(magnitude)
        var unitIndex = -1
        while scaled >= 999.995, unitIndex < units.count - 1 {
            scaled /= 1_000.0
            unitIndex += 1
        }
        if unitIndex < 0 { return groupedInteger(magnitude) }
        let number = String(format: "%.2f", scaled)
            .replacingOccurrences(of: #"(\.\d*?)0+$"#, with: "$1", options: .regularExpression)
            .replacingOccurrences(of: #"\.$"#, with: "", options: .regularExpression)
        return number + units[unitIndex]
    }

    private static func groupedInteger(_ value: Int) -> String {
        let digits = String(max(0, value))
        var result = ""
        let characters = Array(digits)
        for (index, character) in characters.enumerated() {
            if index > 0, (characters.count - index) % 3 == 0 {
                result.append(",")
            }
            result.append(character)
        }
        return result
    }

    private static func nowContent(
        display: NodeDisplay,
        inner: Int,
        contentRows: Int,
        options: MonitorRenderOptions
    ) -> [String] {
        let style = gaugeStyle(for: inner)
        let gauges = [
            gaugeLine(
                label: "RAM", detail: ramDetail(display: display),
                ratio: ramGauge(display: display), color: MonitorPalette.amber,
                inner: inner, style: style),
            gaugeLine(
                label: "SOC", detail: socBWDetail(display: display),
                ratio: socBWGauge(display: display, options: options), color: MonitorPalette.cyan,
                inner: inner, style: style),
            gaugeLine(
                label: "GPU", detail: "", ratio: gpuGauge(display: display),
                color: MonitorPalette.cyan, inner: inner, style: style),
            gaugeLine(
                label: "ANE", detail: "", ratio: aneGauge(display: display, options: options),
                color: MonitorPalette.teal, inner: inner, style: style),
            gaugeLine(
                label: "P-CPU", detail: "", ratio: cpuGauge(display: display, keyPath: \.pcpuUsage),
                color: MonitorPalette.lavender, inner: inner, style: style),
            gaugeLine(
                label: "E-CPU", detail: "", ratio: cpuGauge(display: display, keyPath: \.ecpuUsage),
                color: MonitorPalette.lavender, inner: inner, style: style),
            gaugeLine(
                label: "TB4Net", detail: tb4Detail(display: display, options: options),
                ratio: tb4Gauge(display: display, options: options), color: MonitorPalette.teal,
                inner: inner, style: style),
            gaugeLine(
                label: "SSD", detail: ssdDetail(display: display, options: options),
                ratio: ssdGauge(display: display, options: options), color: MonitorPalette.amber,
                inner: inner, style: style),
        ]
        let drawGroupRules = options.theme != .neonGreen
        let gaugeRows = drawGroupRules ? [
            gauges[0], groupSeparator(gauges[1]),
            gauges[2], groupSeparator(gauges[3]),
            gauges[4], groupSeparator(gauges[5]),
            gauges[6], groupSeparator(gauges[7]),
        ] : gauges
        let baseCount = gauges.count
        let extra = max(0, contentRows - baseCount)
        var gaps: [Int] = []
        let gapCount = 3
        for gapIndex in 0..<gapCount {
            let before = extra * gapIndex / gapCount
            let after = extra * (gapIndex + 1) / gapCount
            gaps.append(after - before)
        }
        var result: [String] = []
        result.append(contentsOf: Array(gaugeRows[0...1]))
        result.append(contentsOf: Array(repeating: "", count: gaps[0]))
        result.append(contentsOf: Array(gaugeRows[2...3]))
        result.append(contentsOf: Array(repeating: "", count: gaps[1]))
        result.append(contentsOf: Array(gaugeRows[4...7]))
        result.append(contentsOf: Array(repeating: "", count: gaps[2]))
        if contentRows < 10 {
            result = Array(result.prefix(contentRows))
        }
        if result.count < contentRows {
            result.append(contentsOf: Array(repeating: "", count: contentRows - result.count))
        }
        return Array(result.prefix(contentRows))
    }

    private static func historyContent(
        display: NodeDisplay,
        history: NodeHistory,
        inner: Int,
        contentRows: Int,
        options: MonitorRenderOptions
    ) -> [String] {
        let color = historyColor(options.historyMetric)
        let summary = fit(" " + historySummary(display: display, options: options), width: inner)
        let spec = historySpec(
            metric: options.historyMetric, display: display, history: history, options: options)
        let metricLine = fit(
            " " + MonitorANSI.paint(fit(spec.label, width: 8), color)
                + MonitorANSI.paint(fit(spec.value, width: 17), color),
            width: inner
        )
        let reservedRows = 4
        let chartRows = max(1, contentRows - reservedRows)
        let chartWidth = max(1, inner - 1)
        let charts = Sparkline.renderRows(
            values: spec.history, width: chartWidth, scale: spec.scale, rows: chartRows)
        var content: [String] = [
            MonitorANSI.paint(summary, MonitorPalette.secondary),
            metricLine,
        ]
        for chart in charts {
            content.append(fit(
                " " + MonitorANSI.paint(chart, color), width: inner))
        }
        content.append("")
        content.append(
            MonitorANSI.paint(fit(" " + memoryValue(display: display), width: inner),
                MonitorPalette.secondary))
        if content.count < contentRows {
            content.append(contentsOf: Array(repeating: "", count: contentRows - content.count))
        }
        return Array(content.prefix(contentRows))
    }

    private static func gaugeStyle(for inner: Int) -> GaugeStyle {
        if inner >= 70 {
            let valueWidth = max(3, inner - 1 - 8 - 39 - 4)
            return GaugeStyle(
                leadingWidth: 1, gaugeWidth: 39, labelWidth: 8, valueWidth: valueWidth,
                percentWidth: 4)
        }
        if inner >= 62 {
            let valueWidth = max(3, inner - 1 - 7 - 39 - 4)
            return GaugeStyle(
                leadingWidth: 1, gaugeWidth: 39, labelWidth: 7, valueWidth: valueWidth,
                percentWidth: 4)
        }
        let labelWidth = 7
        let valueWidth = max(3, inner - labelWidth - 20 - 3)
        return GaugeStyle(
            leadingWidth: 0, gaugeWidth: 20, labelWidth: labelWidth, valueWidth: valueWidth,
            percentWidth: 3)
    }

    private static func gaugeString(ratio: Double?, width: Int, color: MonitorRGB) -> String {
        let filled: Int
        if let ratio {
            filled = min(20, max(0, Int(ceil(clampRatio(ratio) * 20.0))))
        } else {
            filled = 0
        }
        var cells = Array(repeating: " ", count: max(1, width))
        for index in 0..<20 {
            let position = Int((Double(index) * Double(max(1, width) - 1) / 19.0).rounded())
            let symbol = index < filled ? "■" : "░"
            cells[position] = MonitorANSI.paint(
                symbol, index < filled ? color : MonitorPalette.gaugeEmpty)
        }
        return cells.joined()
    }

    private static func gaugeLine(
        label: String,
        detail: String,
        ratio: Double?,
        percentOverride: Double? = nil,
        color: MonitorRGB,
        inner: Int,
        style: GaugeStyle
    ) -> String {
        let gauge = gaugeString(ratio: ratio, width: style.gaugeWidth, color: color)
        let labelPart = MonitorANSI.paint(fit(label, width: style.labelWidth), color)
        let detailPart: String
        var detailText = detail
        if detailText.count > style.valueWidth {
            detailText = detailText.replacingOccurrences(of: " ", with: "")
        }
        if detailText.isEmpty {
            detailPart = String(repeating: " ", count: style.valueWidth)
        } else {
            detailPart = MonitorANSI.paint(fit(detailText, width: style.valueWidth), color)
        }
        let pctSource = percentOverride ?? ratio
        let percent = pctSource.map { "\(Int((clampRatio($0) * 100.0).rounded()))%" } ?? "n/a"
        let percentPart = MonitorANSI.paint(padLeading(percent, style.percentWidth), color)
        let prefix = String(repeating: " ", count: style.leadingWidth) + labelPart + detailPart
        let remaining = max(0, inner - visibleWidth(prefix) - style.gaugeWidth - style.percentWidth)
        return fit(prefix + gauge + String(repeating: " ", count: remaining) + percentPart, width: inner)
    }

    private static func clusterMetricLines(
        metrics: TTDDMetricsSnapshot?, inner: Int, style: GaugeStyle,
        preferredLabelWidth: Int,
        prefillMaxTokPerSec: Double = 25.0,
        decodeMaxTokPerSec: Double = 25.0
    ) -> [String] {
        let prefillRate = metrics?.file.prefillTokPerSec ?? 0
        let decodeRate = metrics.flatMap { snapshot in
            snapshot.file.state == "decode" ? snapshot.file.decodeTokPerSec : nil
        } ?? 0

        func line(
            label: String, shortLabel: String, rate: Double, barMax: Double, color: MonitorRGB
        ) -> String {
            let value = String(format: "%.0f", rate)
            let valueWidth = max(3, value.count)
            let rateGap = 1
            let useFullLabel = preferredLabelWidth >= label.count
                && inner - preferredLabelWidth - 1 - valueWidth - rateGap >= 20
            let useShortLabel = !useFullLabel && preferredLabelWidth >= shortLabel.count
            let labelText = useFullLabel ? label : shortLabel
            let labelWidth = (useFullLabel || useShortLabel)
                ? preferredLabelWidth : max(style.labelWidth, shortLabel.count)
            let available = inner - labelWidth - 1 - valueWidth - rateGap
            // Indent only the text; the gauge and numeric indicator stay fixed.
            let labelTextIndent = min(2, max(0, labelWidth - labelText.count))
            let indentedLabel = String(repeating: " ", count: labelTextIndent) + labelText
            let labelPart = MonitorANSI.paint(fit(indentedLabel, width: labelWidth), color)
            let valuePart = MonitorANSI.paint(padLeading(value, valueWidth), color)

            guard available >= 20 else {
                // Keep narrow terminals readable instead of truncating a gauge
                // or dropping the numeric rate.
                let fallbackLabelWidth = min(labelWidth, max(1, inner - valueWidth - 1))
                let fallbackLabel = MonitorANSI.paint(
                    fit(labelText, width: fallbackLabelWidth), color)
                return leftRight(fallbackLabel, valuePart, width: inner)
            }

            let gaugeWidth = min(style.gaugeWidth, available)
            let safeMax = barMax > 0 ? barMax : tokenRateBarMaximum
            let gauge = gaugeString(
                ratio: rate / safeMax, width: gaugeWidth, color: color)
            let prefix = labelPart + " " + gauge
            // Keep the numeric rate beside the right end of the bar.
            let gap = rateGap
            return fit(prefix + String(repeating: " ", count: gap) + valuePart, width: inner)
        }

        return [
            line(
                label: "Cluster Prefill", shortLabel: "Prefill", rate: prefillRate,
                barMax: prefillMaxTokPerSec, color: MonitorPalette.cyan),
            line(
                label: "Cluster Decode", shortLabel: "Decode", rate: decodeRate,
                barMax: decodeMaxTokPerSec, color: MonitorPalette.teal),
        ]
    }

    private static func historySummary(
        display: NodeDisplay,
        options: MonitorRenderOptions
    ) -> String {
        func percent(_ value: Double?) -> String {
            guard let value else {
                return "n/a"
            }
            return String(format: "%.0f%%", value * 100)
        }
        let parts = [
            "RAM " + percent(ramGauge(display: display)),
            "SOC " + percent(socBWGauge(display: display, options: options)),
            "GPU " + percent(gpuGauge(display: display)),
            "ANE " + percent(aneGauge(display: display, options: options)),
            "P-CPU " + percent(cpuGauge(display: display, keyPath: \.pcpuUsage)),
            "E-CPU " + percent(cpuGauge(display: display, keyPath: \.ecpuUsage)),
            "TB4Net " + percent(tb4Gauge(display: display, options: options)),
            "SSD " + percent(ssdGauge(display: display, options: options)),
        ]
        return parts.joined(separator: " ")
    }

    private static func historySpec(
        metric: HistoryMetric,
        display: NodeDisplay,
        history: NodeHistory,
        options: MonitorRenderOptions
    ) -> HistorySpec {
        switch metric {
        case .pcpu:
            return HistorySpec(
                label: "P-CPU",
                value: cpuValue(display: display, keyPath: \.pcpuUsage),
                history: history.pcpu.values,
                scale: 1.0)
        case .ecpu:
            return HistorySpec(
                label: "E-CPU",
                value: cpuValue(display: display, keyPath: \.ecpuUsage),
                history: history.ecpu.values,
                scale: 1.0)
        case .gpu:
            return HistorySpec(
                label: "GPU", value: gpuValue(display: display),
                history: history.gpu.values, scale: 1.0)
        case .tb4:
            return HistorySpec(
                label: "TB4Net", value: tb4Value(display: display, options: options),
                history: history.tb4.values, scale: 1.0)
        case .ssd:
            return HistorySpec(
                label: "SSD", value: ssdValue(display: display, options: options),
                history: history.ssd.values, scale: 1.0)
        case .ane:
            return HistorySpec(
                label: "ANE", value: aneValue(display: display, options: options),
                history: history.ane.values, scale: 1.0)
        case .ram:
            return HistorySpec(
                label: "RAM", value: ramGaugeValue(display: display),
                history: history.ram.values, scale: 1.0)
        case .socBW:
            return HistorySpec(
                label: "SOC", value: socBWValue(display: display, options: options),
                history: history.socBW.values, scale: 1.0)
        }
    }

    private static func historyColor(_ metric: HistoryMetric) -> MonitorRGB {
        switch metric {
        case .pcpu, .ecpu: return MonitorPalette.lavender
        case .gpu, .socBW: return MonitorPalette.cyan
        case .ane, .tb4: return MonitorPalette.teal
        case .ssd, .ram: return MonitorPalette.amber
        }
    }

    private static func clampRatio(_ value: Double) -> Double {
        min(1.0, max(0.0, value))
    }

    private static func cpuGauge(
        display: NodeDisplay,
        keyPath: KeyPath<HardwareSample, Double>
    ) -> Double? {
        // NB-143 consistency: when the IOReport subscription or a delta sample is
        // unavailable the CPU counters are not zero — they are unknown. Render
        // `n/a` instead of a confident 0%.
        guard let hardware = display.hardware, hardware.ioReportAvailable else {
            return nil
        }
        return clampRatio(hardware[keyPath: keyPath])
    }

    private static func gpuGauge(display: NodeDisplay) -> Double? {
        guard let hardware = display.hardware, hardware.gpuAvailable else {
            return nil
        }
        return clampRatio(hardware.gpuUtilization)
    }

    private static func tb4Gauge(
        display: NodeDisplay,
        options: MonitorRenderOptions
    ) -> Double? {
        guard let hardware = display.hardware, hardware.networkAvailable,
            options.tb4MaxBytesPerSecond > 0
        else {
            return nil
        }
        return clampRatio(hardware.tb4TotalBytesPerSecond / options.tb4MaxBytesPerSecond)
    }

    private static func ssdGauge(
        display: NodeDisplay,
        options: MonitorRenderOptions
    ) -> Double? {
        guard let hardware = display.hardware, hardware.diskAvailable,
            options.ssdMaxBytesPerSecond > 0
        else {
            return nil
        }
        return clampRatio(hardware.ssdReadBytesPerSecond / options.ssdMaxBytesPerSecond)
    }

    private static func cpuValue(
        display: NodeDisplay,
        keyPath: KeyPath<HardwareSample, Double>
    ) -> String {
        guard let hardware = display.hardware, hardware.ioReportAvailable else {
            return "n/a"
        }
        return String(format: "%.0f%%", hardware[keyPath: keyPath] * 100)
    }

    private static func gpuValue(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.gpuAvailable else {
            return "n/a"
        }
        return String(format: "%.0f%%", hardware.gpuUtilization * 100)
    }

    private static func aneGauge(
        display: NodeDisplay,
        options: MonitorRenderOptions
    ) -> Double? {
        guard let hardware = display.hardware else {
            return nil
        }
        return hardware.aneUsageRatio(maxBandwidthGBs: options.aneMaxGBs)
    }

    private static func aneValue(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware,
            let ratio = hardware.aneUsageRatio(maxBandwidthGBs: options.aneMaxGBs)
        else {
            return "n/a"
        }
        return String(format: "%.0f%%", ratio * 100)
    }

    private static func tb4Detail(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.networkAvailable else {
            return "n/a"
        }
        let rateGBs = hardware.tb4TotalBytesPerSecond / 1_000_000_000.0
        return rateGBs >= 9.995
            ? String(format: "%.1f GB/s", rateGBs)
            : String(format: "%.2f GB/s", rateGBs)
    }

    private static func tb4Value(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.networkAvailable else {
            return "n/a"
        }
        let ratio = options.tb4MaxBytesPerSecond > 0
            ? hardware.tb4TotalBytesPerSecond / options.tb4MaxBytesPerSecond : 0
        return String(format: "%@ %.0f%%", tb4Detail(display: display, options: options), ratio * 100)
    }

    private static func ssdDetail(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.diskAvailable else {
            return "n/a"
        }
        return String(format: "%.2f GB/s", hardware.ssdReadBytesPerSecond / 1_000_000_000.0)
    }

    private static func ssdValue(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.diskAvailable else {
            return "n/a"
        }
        let ratio = options.ssdMaxBytesPerSecond > 0
            ? hardware.ssdReadBytesPerSecond / options.ssdMaxBytesPerSecond : 0
        return String(format: "%@ %.0f%%", ssdDetail(display: display, options: options), ratio * 100)
    }

    private static func socBWGauge(
        display: NodeDisplay,
        options: MonitorRenderOptions
    ) -> Double? {
        guard let hardware = display.hardware,
            hardware.socBandwidthAvailable == true,
            let bw = hardware.socBandwidthGBs,
            options.socMaxGBs > 0
        else {
            return nil
        }
        return clampRatio(bw / options.socMaxGBs)
    }

    private static func socBWDetail(display: NodeDisplay) -> String {
        guard let hardware = display.hardware,
            hardware.socBandwidthAvailable == true,
            let bw = hardware.socBandwidthGBs
        else {
            return "n/a"
        }
        return bw >= 9.995
            ? String(format: "%.1f GB/s", bw)
            : String(format: "%.2f GB/s", bw)
    }

    private static func socBWValue(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware,
            hardware.socBandwidthAvailable == true,
            let bw = hardware.socBandwidthGBs
        else {
            return "n/a"
        }
        let ratio = options.socMaxGBs > 0 ? bw / options.socMaxGBs : 0
        return String(format: "%@ %.0f%%", socBWDetail(display: display), ratio * 100)
    }

    private static func ramGauge(display: NodeDisplay) -> Double? {
        guard let hardware = display.hardware, hardware.memoryAvailable, hardware.ramTotal > 0 else {
            return nil
        }
        return clampRatio(Double(hardware.ramUsed) / Double(hardware.ramTotal))
    }

    private static func ramDetail(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.memoryAvailable, hardware.ramTotal > 0 else {
            return "n/a"
        }
        return String(
            format: "%.1f/%.1fG",
            Double(hardware.ramUsed) / 1_073_741_824.0,
            Double(hardware.ramTotal) / 1_073_741_824.0)
    }

    private static func ramGaugeValue(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.memoryAvailable, hardware.ramTotal > 0 else {
            return "n/a"
        }
        let ratio = Double(hardware.ramUsed) / Double(hardware.ramTotal)
        return String(
            format: "%.1f/%.1fG %.0f%%",
            Double(hardware.ramUsed) / 1_073_741_824.0,
            Double(hardware.ramTotal) / 1_073_741_824.0,
            ratio * 100)
    }

    private static func swapDetail(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.memoryAvailable else {
            return "n/a"
        }
        return String(
            format: "%.1f/%.1fG",
            Double(hardware.swapUsed) / 1_073_741_824.0,
            Double(hardware.swapTotal) / 1_073_741_824.0)
    }

    private static func memoryValue(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.memoryAvailable else {
            return "RAM n/a"
        }
        let ramUsed = Double(hardware.ramUsed) / 1_073_741_824.0
        let ramTotal = Double(hardware.ramTotal) / 1_073_741_824.0
        let swapUsed = Double(hardware.swapUsed) / 1_073_741_824.0
        let swapTotal = Double(hardware.swapTotal) / 1_073_741_824.0
        return String(
            format: "RAM %.1f/%.1fG SWAP %.1f/%.1fG",
            ramUsed, ramTotal, swapUsed, swapTotal)
    }

    private static func stripANSI(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        var output = String.UnicodeScalarView()
        let escape: Unicode.Scalar = "\u{1B}"
        let leftBracket: Unicode.Scalar = "["
        let m: Unicode.Scalar = "m"
        var i = 0
        while i < scalars.count {
            if scalars[i] == escape {
                i += 1
                if i < scalars.count, scalars[i] == leftBracket {
                    i += 1
                    while i < scalars.count, scalars[i] != m {
                        i += 1
                    }
                    if i < scalars.count {
                        i += 1
                    }
                }
            } else {
                output.append(scalars[i])
                i += 1
            }
        }
        return String(output)
    }

    private static func applyNeonGreenTheme(_ line: String) -> String {
        let scalars = Array(line.unicodeScalars)
        var output = String.UnicodeScalarView()
        let escape: Unicode.Scalar = "\u{1B}"
        let leftBracket: Unicode.Scalar = "["
        let terminator: Unicode.Scalar = "m"
        var index = 0
        while index < scalars.count {
            guard scalars[index] == escape, index + 1 < scalars.count,
                scalars[index + 1] == leftBracket
            else {
                output.append(scalars[index])
                index += 1
                continue
            }
            var end = index + 2
            while end < scalars.count, scalars[end] != terminator {
                end += 1
            }
            guard end < scalars.count else {
                output.append(scalars[index])
                index += 1
                continue
            }
            var parameterView = String.UnicodeScalarView()
            for scalar in scalars[(index + 2)..<end] {
                parameterView.append(scalar)
            }
            let parameters = String(parameterView).split(separator: ";").map(String.init)
            if parameters.count >= 5,
                ["38", "48", "58"].contains(parameters[0]),
                parameters[1] == "2"
            {
                // The classic monitor theme is strictly two truecolor values:
                // black background and one neon green foreground. Truecolor
                // avoids macOS Terminal's repeated ANSI-palette redraw flash.
                let replacement: String
                switch parameters[0] {
                case "48": replacement = "\u{1B}[48;2;0;0;0m"
                case "38":
                    // Keep explicit black foregrounds (the node-card border)
                    // black instead of painting them neon green.
                    let isBlack = parameters[2] == "0" && parameters[3] == "0"
                        && parameters[4] == "0"
                    replacement = isBlack
                        ? "\u{1B}[38;2;0;0;0m"
                        : "\u{1B}[38;2;57;255;20m"
                default: replacement = "\u{1B}[58;2;57;255;20m"
                }
                for scalar in replacement.unicodeScalars {
                    output.append(scalar)
                }
            } else if parameters == ["1"] {
                // The old minimal monitor was not bold; drop bold-on so
                // titles and gauge values do not acquire a second intensity.
            } else {
                for scalar in scalars[index...end] {
                    output.append(scalar)
                }
            }
            index = end + 1
        }
        return String(output).replacingOccurrences(of: "░", with: "□")
    }

    private static func visibleWidth(_ text: String) -> Int {
        stripANSI(text).count
    }

    private static func leftRight(_ left: String, _ right: String, width: Int) -> String {
        guard width > 0 else {
            return ""
        }
        let leftWidth = visibleWidth(left)
        let rightWidth = visibleWidth(right)
        if leftWidth + rightWidth + 1 > width {
            return fit(left, width: width)
        }
        return left + String(repeating: " ", count: width - leftWidth - rightWidth) + right
    }

    private static func groupSeparator(_ line: String) -> String {
        // Use colon-form SGR 58. The semicolon form is parsed by Terminal.app
        // as SGR 2 (faint) on the following cells, which made filled gauge
        // cells appear as a second, darker green.
        "\u{1B}[4m\u{1B}[58:2::169:178:203m" + line + "\u{1B}[59m\u{1B}[24m"
    }

    private static func padLeading(_ text: String, _ width: Int) -> String {
        let visible = visibleWidth(text)
        guard visible < width else {
            return text
        }
        return String(repeating: " ", count: width - visible) + text
    }

    private static func fit(_ text: String, width: Int) -> String {
        guard width > 0 else {
            return ""
        }
        let visible = visibleWidth(text)
        if visible == width {
            return text
        }
        if visible > width {
            return String(stripANSI(text).prefix(width))
        }
        return text + String(repeating: " ", count: width - visible)
    }
}
