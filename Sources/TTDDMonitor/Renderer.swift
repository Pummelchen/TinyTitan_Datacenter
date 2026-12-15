import Foundation

enum MonitorView: String, Sendable {
    case now = "NOW"
    case history = "HISTORY"
}

struct MonitorRenderOptions {
    let tb4MaxBytesPerSecond: Double
    let ssdMaxBytesPerSecond: Double
    let pollIntervalSeconds: Double
    let historySeconds: Double
    let color: Bool
    let view: MonitorView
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
    var tb4: MetricHistory
    var ssd: MetricHistory
    var prefill: MetricHistory
    var decode: MetricHistory

    init(capacity: Int) {
        pcpu = MetricHistory(capacity: capacity)
        ecpu = MetricHistory(capacity: capacity)
        gpu = MetricHistory(capacity: capacity)
        ane = MetricHistory(capacity: capacity)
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
        let width = max(20, columns)
        let gap = 1
        let chromeRows = 4
        let available = max(0, rows - chromeRows)
        let topHeight = max(2, (available + 1) / 2)
        let bottomHeight = max(2, available - topHeight)
        var lines: [String] = []
        lines.append(
            fit(
                "TTDD Monitor \(MonitorVersion.current)  [\(options.view.rawValue)]  node1  TB4 pull  poll \(format(options.pollIntervalSeconds, 1))s  history \(format(options.historySeconds / 60.0, 1))m  TB4 max \(format(options.tb4MaxBytesPerSecond * 8 / 1_000_000_000, 0))Gb/s  SSD max \(format(options.ssdMaxBytesPerSecond / 1_000_000_000, 1))GB/s",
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
        lines.append(
            fit(
                "reporting \(reporting)/4 nodes  |  n NOW  h 5m  r reset  q quit  |  TB4 poll, no WiFi",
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
        let ageText: String
        if let linkAge = display.linkAge, !display.isLocal, linkAge > 2.5 {
            ageText = " link \(format(linkAge, 1))s"
        } else if let metrics {
            ageText = " age \(format(metrics.ageSeconds, 1))s"
        } else {
            ageText = ""
        }
        content.append(fit(" TTDD \(state.uppercased())\(ageText)", width: inner))

        switch options.view {
        case .now:
            content.append(gaugeLine(
                label: "P-CPU",
                value: cpuValue(display: display, keyPath: \.pcpuUsage, power: \.pcpuPower),
                ratio: cpuGauge(display: display, keyPath: \.pcpuUsage),
                inner: inner,
                style: gaugeStyle
            ))
            content.append(gaugeLine(
                label: "E-CPU",
                value: cpuValue(display: display, keyPath: \.ecpuUsage, power: \.ecpuPower),
                ratio: cpuGauge(display: display, keyPath: \.ecpuUsage),
                inner: inner,
                style: gaugeStyle
            ))
            content.append(gaugeLine(
                label: "GPU",
                value: gpuValue(display: display),
                ratio: gpuGauge(display: display),
                inner: inner,
                style: gaugeStyle
            ))
            content.append(textMetricLine(
                label: "ANE", value: aneValue(display: display), inner: inner))
            content.append(textMetricLine(
                label: "PREFILL",
                value: metrics.map { prefillValue(file: $0.file) } ?? "n/a",
                inner: inner
            ))
            content.append(textMetricLine(
                label: "DECODE",
                value: metrics.map { decodeValue(file: $0.file) } ?? "n/a",
                inner: inner
            ))
            content.append(gaugeLine(
                label: "TB4",
                value: tb4Value(display: display, options: options),
                ratio: tb4Gauge(display: display, options: options),
                inner: inner,
                style: gaugeStyle
            ))
            content.append(gaugeLine(
                label: "SSD",
                value: ssdValue(display: display, options: options),
                ratio: ssdGauge(display: display, options: options),
                inner: inner,
                style: gaugeStyle
            ))
            content.append(fit(" " + memoryValue(display: display), width: inner))
            content = spreadRows(content, to: contentRows)

        case .history:
            let extraChartRows = max(0, contentRows - 10)
            var chartRows = Array(repeating: 1, count: 5)
            let priority = [0, 1, 2, 3, 4]
            for index in 0..<extraChartRows {
                chartRows[priority[index % priority.count]] += 1
            }
            content.append(contentsOf: historyMetricRows(
                label: "P-CPU",
                value: cpuValue(display: display, keyPath: \.pcpuUsage, power: \.pcpuPower),
                history: history.pcpu.values,
                scale: 1.0,
                inner: inner,
                chartRows: chartRows[0],
                style: gaugeStyle
            ))
            content.append(contentsOf: historyMetricRows(
                label: "E-CPU",
                value: cpuValue(display: display, keyPath: \.ecpuUsage, power: \.ecpuPower),
                history: history.ecpu.values,
                scale: 1.0,
                inner: inner,
                chartRows: chartRows[1],
                style: gaugeStyle
            ))
            content.append(contentsOf: historyMetricRows(
                label: "GPU",
                value: gpuValue(display: display),
                history: history.gpu.values,
                scale: 1.0,
                inner: inner,
                chartRows: chartRows[2],
                style: gaugeStyle
            ))
            content.append(textMetricLine(
                label: "ANE", value: aneValue(display: display), inner: inner))
            content.append(textMetricLine(
                label: "PREFILL",
                value: metrics.map { prefillValue(file: $0.file) } ?? "n/a",
                inner: inner
            ))
            content.append(textMetricLine(
                label: "DECODE",
                value: metrics.map { decodeValue(file: $0.file) } ?? "n/a",
                inner: inner
            ))
            content.append(contentsOf: historyMetricRows(
                label: "TB4",
                value: tb4Value(display: display, options: options),
                history: history.tb4.values,
                scale: 1.0,
                inner: inner,
                chartRows: chartRows[3],
                style: gaugeStyle
            ))
            content.append(contentsOf: historyMetricRows(
                label: "SSD",
                value: ssdValue(display: display, options: options),
                history: history.ssd.values,
                scale: 1.0,
                inner: inner,
                chartRows: chartRows[4],
                style: gaugeStyle
            ))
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
            return GaugeStyle(cellWidth: 2, labelWidth: 5, valueWidth: 17)
        }
        if inner >= 45 {
            return GaugeStyle(cellWidth: 1, labelWidth: 5, valueWidth: 17)
        }
        return GaugeStyle(
            cellWidth: 1, labelWidth: 5, valueWidth: max(4, inner - 1 - 5 - 22))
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

    private static func historyMetricRows(
        label: String,
        value: String,
        history: [Double],
        scale: Double,
        inner: Int,
        chartRows: Int,
        style: GaugeStyle
    ) -> [String] {
        let rowCount = max(1, chartRows)
        let chartWidth = max(0, inner - 1 - style.labelWidth - style.valueWidth)
        let charts = Sparkline.renderRows(
            values: history, width: chartWidth, scale: scale, rows: rowCount)
        var rows: [String] = []
        for index in 0..<rowCount {
            let prefix = index == 0
                ? " " + pad(label, style.labelWidth) + pad(value, style.valueWidth)
                : " " + pad("", style.labelWidth) + pad("", style.valueWidth)
            let chart = index < charts.count ? charts[index] : ""
            rows.append(fit(prefix + chart, width: inner))
        }
        return rows
    }

    private static func spreadRows(_ content: [String], to target: Int) -> [String] {
        guard target > content.count else {
            return Array(content.prefix(max(0, target)))
        }
        let extra = target - content.count
        let gapCount = max(1, content.count)
        var result: [String] = []
        for (index, line) in content.enumerated() {
            result.append(line)
            let before = extra * index / gapCount
            let after = extra * (index + 1) / gapCount
            if after > before {
                result.append(contentsOf: Array(repeating: "", count: after - before))
            }
        }
        if result.count < target {
            result.append(contentsOf: Array(repeating: "", count: target - result.count))
        }
        return result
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

    private static func aneValue(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.ioReportAvailable else {
            return "n/a"
        }
        return String(format: "%.2fW", hardware.anePower)
    }

    private static func prefillValue(file: TTDDMetricsFile) -> String {
        String(
            format: "%.0f/%.0f %.1f/s",
            Double(file.prefillTokens), Double(file.promptTokens), file.prefillTokPerSec)
    }

    private static func decodeValue(file: TTDDMetricsFile) -> String {
        String(format: "%.0f tok %.1f/s", Double(file.decodeTokens), file.decodeTokPerSec)
    }

    private static func tb4Value(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.networkAvailable else {
            return "n/a"
        }
        let rate = hardware.tb4TotalBytesPerSecond
        let ratio = options.tb4MaxBytesPerSecond > 0 ? rate / options.tb4MaxBytesPerSecond : 0
        return String(format: "%.2fGB/s %.1f%%", rate / 1_000_000_000.0, ratio * 100)
    }

    private static func ssdValue(display: NodeDisplay, options: MonitorRenderOptions) -> String {
        guard let hardware = display.hardware, hardware.diskAvailable else {
            return "n/a"
        }
        let rate = hardware.ssdReadBytesPerSecond
        let ratio = options.ssdMaxBytesPerSecond > 0 ? rate / options.ssdMaxBytesPerSecond : 0
        return String(format: "%.2fGB/s %.1f%%", rate / 1_000_000_000.0, ratio * 100)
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
