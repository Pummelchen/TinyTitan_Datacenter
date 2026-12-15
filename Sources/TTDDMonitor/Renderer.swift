import Foundation

enum MonitorView: String, Sendable {
    case now = "NOW"
    case history = "HISTORY"
}

enum HistoryMetric: String, CaseIterable, Sendable {
    case pcpu
    case ecpu
    case gpu
    case tb4
    case ssd
    case ane
    case ram

    var title: String {
        switch self {
        case .pcpu: return "P-CPU"
        case .ecpu: return "E-CPU"
        case .gpu: return "GPU"
        case .tb4: return "TB4"
        case .ssd: return "SSD"
        case .ane: return "ANE"
        case .ram: return "RAM"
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
}

struct NodeDisplay {
    let rank: Int
    let hardware: HardwareSample?
    let metrics: TTDDMetricsSnapshot?
    let linkAge: TimeInterval?
    let isLocal: Bool
}

struct NodeHistory {
    var pcpu: MetricHistory
    var ecpu: MetricHistory
    var gpu: MetricHistory
    var ane: MetricHistory
    var ram: MetricHistory
    var tb4: MetricHistory
    var ssd: MetricHistory
    var prefill: MetricHistory
    var decode: MetricHistory

    init(capacity: Int) {
        pcpu = MetricHistory(capacity: capacity)
        ecpu = MetricHistory(capacity: capacity)
        gpu = MetricHistory(capacity: capacity)
        ane = MetricHistory(capacity: capacity)
        ram = MetricHistory(capacity: capacity)
        tb4 = MetricHistory(capacity: capacity)
        ssd = MetricHistory(capacity: capacity)
        prefill = MetricHistory(capacity: capacity)
        decode = MetricHistory(capacity: capacity)
    }

    mutating func reset() {
        pcpu.reset()
        ecpu.reset()
        gpu.reset()
        ane.reset()
        ram.reset()
        tb4.reset()
        ssd.reset()
        prefill.reset()
        decode.reset()
    }
}

enum MonitorRenderer {
    static func colorize(_ text: String, enabled: Bool) -> String {
        enabled ? "\u{1B}[92m\(text)\u{1B}[0m" : text
    }

    private struct GaugeStyle {
        let cellWidth: Int
        let labelWidth: Int
        let valueWidth: Int
    }


    static func render(
        nodes: [NodeDisplay],
        histories: [NodeHistory],
        columns: Int,
        rows: Int,
        options: MonitorRenderOptions
    ) -> [String] {
        // Leave the final terminal column unused: the per-line clear-to-EOL
        // escape at the end of a full-width line would erase the right frame.
        let width = max(20, columns - 1)
        let gap = 1
        let chromeRows = 4
        let available = max(0, rows - chromeRows)
        let topHeight = max(2, (available + 1) / 2)
        let bottomHeight = max(2, available - topHeight)
        let modeLabel = options.view == .history
            ? "HISTORY \(options.historyMetric.title)"
            : "NOW"
        var lines: [String] = []
        lines.append(
            fit(
                "TTDD Monitor \(MonitorVersion.current)  [\(modeLabel)]  node1  TB4 pull  poll \(format(options.pollIntervalSeconds, 1))s  history \(format(options.historySeconds / 60.0, 1))m  TB4 max \(format(options.tb4MaxBytesPerSecond * 8 / 1_000_000_000, 0))Gb/s  SSD max \(format(options.ssdMaxBytesPerSecond / 1_000_000_000, 1))GB/s",
                width: width))
        lines.append(String(repeating: "─", count: width))
        let leftWidth = max(4, (width - gap) / 2)
        let rightWidth = max(4, width - gap - leftWidth)

        func panel(for index: Int, height: Int, width: Int) -> [String] {
            guard nodes.indices.contains(index) else {
                return []
            }
            let history = index < histories.count ? histories[index] : NodeHistory(capacity: 2)
            return renderPanel(
                display: nodes[index], history: history, width: width, height: height, options: options)
        }

        func combinedRow(_ left: [String], _ right: [String], height: Int) -> [String] {
            var result: [String] = []
            for rowIndex in 0..<height {
                let leftLine = rowIndex < left.count
                    ? left[rowIndex]
                    : String(repeating: " ", count: leftWidth)
                let rightLine = rowIndex < right.count
                    ? right[rowIndex]
                    : String(repeating: " ", count: rightWidth)
                result.append(
                    fit(leftLine, width: leftWidth) + String(repeating: " ", count: gap)
                        + fit(rightLine, width: rightWidth))
            }
            return result
        }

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

        let reporting = nodes.filter { display in
            display.hardware != nil || display.metrics != nil
        }.count
        lines.append(String(repeating: "─", count: width))
        let controls = options.view == .history
            ? "1 P-CPU  2 E-CPU  3 GPU  4 TB4Net  5 SSD  6 ANE  7 RAM  |  n NOW  h 5m  r reset  q quit"
            : "n NOW  h 5m  r reset  q quit"
        lines.append(
            fit(
                "reporting \(reporting)/4 nodes  |  \(controls)  |  TB4 poll, no WiFi",
                width: width))
        return Array(lines.prefix(max(1, rows)))
    }

    private static func renderPanel(
        display: NodeDisplay,
        history: NodeHistory,
        width: Int,
        height: Int,
        options: MonitorRenderOptions
    ) -> [String] {
        guard height > 0 else {
            return []
        }
        let inner = max(1, width - 2)
        let nodeName = "node\(display.rank + 1)"
        let tag = display.isLocal ? "local" : "TB4"
        let title = " \(nodeName) \(tag) "
        let top = fit(
            "┌─" + title + String(repeating: "─", count: max(0, width - 3 - title.count)) + "┐",
            width: width)
        let bottom = fit(
            "└" + String(repeating: "─", count: max(0, width - 2)) + "┘", width: width)
        let contentRows = max(0, height - 2)
        let gaugeStyle = gaugeStyle(for: inner)
        var content: [String] = []

        let metrics = display.metrics
        let state = metrics?.file.state ?? "waiting"
        let stateLine: String?
        if state.lowercased() == "idle" {
            stateLine = nil
        } else {
            let ageText: String
            if let linkAge = display.linkAge, !display.isLocal, linkAge > 2.5 {
                ageText = " link \(format(linkAge, 1))s"
            } else if let metrics {
                ageText = " age \(format(metrics.ageSeconds, 1))s"
            } else {
                ageText = ""
            }
            stateLine = fit(" TTDD \(state.uppercased())\(ageText)", width: inner)
        }

        switch options.view {
        case .now:
            let gpu = gaugeLine(
                label: "GPU",
                value: gpuValue(display: display),
                ratio: gpuGauge(display: display),
                inner: inner,
                style: gaugeStyle
            )
            let ane = gaugeLine(
                label: "ANE",
                value: aneValue(display: display, options: options),
                ratio: aneGauge(display: display, options: options),
                inner: inner,
                style: gaugeStyle
            )
            let pcpu = gaugeLine(
                label: "P-CPU",
                value: cpuValue(display: display, keyPath: \.pcpuUsage, power: \.pcpuPower),
                ratio: cpuGauge(display: display, keyPath: \.pcpuUsage),
                inner: inner,
                style: gaugeStyle
            )
            let ecpu = gaugeLine(
                label: "E-CPU",
                value: cpuValue(display: display, keyPath: \.ecpuUsage, power: \.ecpuPower),
                ratio: cpuGauge(display: display, keyPath: \.ecpuUsage),
                inner: inner,
                style: gaugeStyle
            )
            let ram = gaugeLine(
                label: "RAM",
                value: ramGaugeValue(display: display),
                ratio: ramGauge(display: display),
                inner: inner,
                style: gaugeStyle
            )
            let ssd = gaugeLine(
                label: "SSD",
                value: ssdValue(display: display, options: options),
                ratio: ssdGauge(display: display, options: options),
                inner: inner,
                style: gaugeStyle
            )
            let tb4 = gaugeLine(
                label: "TB4Net",
                value: tb4Value(display: display, options: options),
                ratio: tb4Gauge(display: display, options: options),
                inner: inner,
                style: gaugeStyle
            )
            var lower = tokenMetricLines(metrics: metrics, inner: inner)
            lower.append(fit(" " + swapValue(display: display), width: inner))

            var upper: [String] = []
            var optionalGapIndices: [Int] = []
            if let stateLine {
                upper.append(stateLine)
            }
            upper.append(gpu)
            optionalGapIndices.append(upper.count - 1)
            upper.append(ane)
            optionalGapIndices.append(upper.count - 1)
            // P-CPU and E-CPU stay adjacent; E-CPU is followed by a blank
            // before RAM so RAM is visually detached.
            upper.append(pcpu)
            upper.append(ecpu)
            let includeECPUBreak = contentRows >= 12 + (stateLine == nil ? 0 : 1)
            if includeECPUBreak {
                upper.append("")
            }
            upper.append(ram)
            optionalGapIndices.append(upper.count - 1)
            upper.append(ssd)
            optionalGapIndices.append(upper.count - 1)
            upper.append(tb4)

            let targetUpper = max(0, contentRows - lower.count - 1)
            let extra = max(0, targetUpper - upper.count)
            let gapCount = max(1, optionalGapIndices.count)
            var gapExtras: [Int] = []
            for gap in 0..<gapCount {
                let before = extra * gap / gapCount
                let after = extra * (gap + 1) / gapCount
                gapExtras.append(after - before)
            }
            var laidOutUpper: [String] = []
            for (index, line) in upper.enumerated() {
                laidOutUpper.append(line)
                if let gapIndex = optionalGapIndices.firstIndex(of: index) {
                    laidOutUpper.append(
                        contentsOf: Array(repeating: "", count: gapExtras[gapIndex]))
                }
            }
            content = Array(laidOutUpper.prefix(targetUpper))
            content.append("")
            content.append(contentsOf: lower)

        case .history:
            if let stateLine {
                content.append(stateLine)
            }
            content.append(fit(" " + historySummary(display: display, options: options), width: inner))
            let spec = historySpec(
                metric: options.historyMetric, display: display, history: history,
                options: options)
            content.append(textMetricLine(label: spec.label, value: spec.value, inner: inner))
            let reservedRows = 6 + (stateLine == nil ? 0 : 1)
            let chartRows = max(1, contentRows - reservedRows)
            let chartWidth = max(1, inner - 1)
            let charts = Sparkline.renderRows(
                values: spec.history, width: chartWidth, scale: spec.scale, rows: chartRows)
            for chart in charts {
                content.append(fit(" " + chart, width: inner))
            }
            content.append("")
            content.append(contentsOf: tokenMetricLines(metrics: metrics, inner: inner))
            content.append(fit(" " + memoryValue(display: display), width: inner))
        }

        var panel: [String] = [top]
        let visible = Array(content.prefix(contentRows))
        for row in 0..<contentRows {
            let line = row < visible.count ? visible[row] : ""
            panel.append("│" + fit(line, width: inner) + "│")
        }
        panel.append(bottom)
        return panel
    }

    private static func gaugeStyle(for inner: Int) -> GaugeStyle {
        if inner >= 64 {
            return GaugeStyle(cellWidth: 2, labelWidth: 7, valueWidth: 15)
        }
        if inner >= 45 {
            return GaugeStyle(cellWidth: 1, labelWidth: 7, valueWidth: 15)
        }
        return GaugeStyle(
            cellWidth: 1, labelWidth: 7, valueWidth: max(4, inner - 1 - 7 - 22))
    }

    private static func gaugeLine(
        label: String,
        value: String,
        ratio: Double?,
        inner: Int,
        style: GaugeStyle
    ) -> String {
        let clamped = clampRatio(ratio ?? 0.0)
        let filled = Int((clamped * 20.0).rounded())
        let cells = (0..<20).map { index in
            index < filled ? "■" : "□"
        }
        let separator = style.cellWidth > 1 ? " " : ""
        let gauge = "[" + cells.joined(separator: separator) + "]"
        return fit(
            " " + pad(label, style.labelWidth) + pad(value, style.valueWidth) + gauge,
            width: inner)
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
            "GPU " + percent(gpuGauge(display: display)),
            "ANE " + percent(aneGauge(display: display, options: options)),
            "P-CPU " + percent(cpuGauge(display: display, keyPath: \.pcpuUsage)),
            "E-CPU " + percent(cpuGauge(display: display, keyPath: \.ecpuUsage)),
            "RAM " + percent(ramGauge(display: display)),
            "SSD " + percent(ssdGauge(display: display, options: options)),
            "TB4Net " + percent(tb4Gauge(display: display, options: options)),
        ]
        return parts.joined(separator: " ")
    }

    private struct HistorySpec {
        let label: String
        let value: String
        let history: [Double]
        let scale: Double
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
                value: cpuValue(display: display, keyPath: \.pcpuUsage, power: \.pcpuPower),
                history: history.pcpu.values,
                scale: 1.0
            )
        case .ecpu:
            return HistorySpec(
                label: "E-CPU",
                value: cpuValue(display: display, keyPath: \.ecpuUsage, power: \.ecpuPower),
                history: history.ecpu.values,
                scale: 1.0
            )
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
        }
    }

    private static func tokenMetricLines(
        metrics: TTDDMetricsSnapshot?,
        inner: Int
    ) -> [String] {
        func rateText(_ value: Double) -> String {
            let formatted = String(format: "%.1f", value)
            return formatted.hasSuffix(".0") ? String(formatted.dropLast(2)) : formatted
        }
        let prefillRate = metrics.map { rateText($0.file.prefillTokPerSec) } ?? "n/a"
        let decodeRate = metrics.map { rateText($0.file.decodeTokPerSec) } ?? "n/a"
        let rateWidth = max(prefillRate.count, decodeRate.count)
        func line(label: String, rate: String) -> String {
            fit(" " + pad(label, 8) + padLeading(rate, rateWidth) + " tok/s", width: inner)
        }
        return [
            line(label: "PREFILL", rate: prefillRate),
            line(label: "DECODE", rate: decodeRate),
        ]
    }

    private static func textMetricLine(label: String, value: String, inner: Int) -> String {
        let labelWidth = 8
        let valueWidth = 17
        return fit(" " + pad(label, labelWidth) + pad(value, valueWidth), width: inner)
    }

    private static func clampRatio(_ value: Double) -> Double {
        min(1.0, max(0.0, value))
    }

    private static func cpuGauge(
        display: NodeDisplay,
        keyPath: KeyPath<HardwareSample, Double>
    ) -> Double? {
        guard let hardware = display.hardware else {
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
        keyPath: KeyPath<HardwareSample, Double>,
        power: KeyPath<HardwareSample, Double>
    ) -> String {
        guard let hardware = display.hardware else {
            return "n/a"
        }
        let percentage = String(format: "%.0f%%", hardware[keyPath: keyPath] * 100)
        let watts = hardware[keyPath: power]
        return watts > 0.01 ? String(format: "%@ %.2fW", percentage, watts) : percentage
    }

    private static func gpuValue(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.gpuAvailable else {
            return "n/a"
        }
        let percentage = String(format: "%.0f%%", hardware.gpuUtilization * 100)
        return hardware.gpuPower > 0.01
            ? String(format: "%@ %.2fW", percentage, hardware.gpuPower)
            : percentage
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
        let percentage = String(format: "%.0f%%", ratio * 100)
        return hardware.anePower > 0.01
            ? String(format: "%@ %.2fW", percentage, hardware.anePower)
            : percentage
    }

    private static func tb4Value(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.networkAvailable else {
            return "n/a"
        }
        let rate = hardware.tb4TotalBytesPerSecond
        let rateGBs = rate / 1_000_000_000.0
        let ratio = options.tb4MaxBytesPerSecond > 0 ? rate / options.tb4MaxBytesPerSecond : 0
        let rateText = rateGBs >= 9.995
            ? String(format: "%.1fGB/s", rateGBs)
            : String(format: "%.2fGB/s", rateGBs)
        return String(format: "%@ %.1f%%", rateText, ratio * 100)
    }

    private static func ssdValue(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.diskAvailable else {
            return "n/a"
        }
        let rate = hardware.ssdReadBytesPerSecond
        let ratio = options.ssdMaxBytesPerSecond > 0 ? rate / options.ssdMaxBytesPerSecond : 0
        return String(format: "%.2fGB/s %.1f%%", rate / 1_000_000_000.0, ratio * 100)
    }

    private static func ramGauge(display: NodeDisplay) -> Double? {
        guard let hardware = display.hardware, hardware.memoryAvailable, hardware.ramTotal > 0 else {
            return nil
        }
        return clampRatio(Double(hardware.ramUsed) / Double(hardware.ramTotal))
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

    private static func swapValue(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.memoryAvailable else {
            return "SWAP n/a"
        }
        return String(
            format: "SWAP %.1f/%.1fG",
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

    private static func padLeading(_ text: String, _ width: Int) -> String {
        guard text.count < width else {
            return text
        }
        return String(repeating: " ", count: width - text.count) + text
    }

    private static func pad(_ text: String, _ width: Int) -> String {
        fit(text, width: width)
    }

    private static func fit(_ text: String, width: Int) -> String {
        guard width > 0 else {
            return ""
        }
        if text.count >= width {
            return String(text.prefix(width))
        }
        return text + String(repeating: " ", count: width - text.count)
    }

    private static func format(_ value: Double, _ digits: Int) -> String {
        String(format: "%.\(digits)f", value)
    }
}
