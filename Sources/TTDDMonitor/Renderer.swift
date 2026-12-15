import Foundation

struct MonitorRenderOptions {
    let tb4MaxBytesPerSecond: Double
    let ssdMaxBytesPerSecond: Double
    let pollIntervalSeconds: Double
    let historySeconds: Double
    let color: Bool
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
                "TTDD MONITOR  node1  TB4 pull  poll \(format(options.pollIntervalSeconds, 1))s  history \(format(options.historySeconds / 60.0, 1))m  TB4 max \(format(options.tb4MaxBytesPerSecond * 8 / 1_000_000_000, 0))Gb/s  SSD max \(format(options.ssdMaxBytesPerSecond / 1_000_000_000, 1))GB/s",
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
                "reporting \(reporting)/4 nodes  |  q quit  r reset history  |  TB4 poll, no WiFi",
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
        let extraChartRows = max(0, contentRows - 10)
        var chartRows = Array(repeating: 1, count: 8)
        let priority = [0, 1, 2, 5, 6, 7, 3, 4]
        for index in 0..<extraChartRows {
            chartRows[priority[index % priority.count]] += 1
        }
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

        content.append(contentsOf: metricRows(
            label: "P-CPU",
            value: cpuValue(display: display, keyPath: \.pcpuUsage, power: \.pcpuPower),
            history: history.pcpu.values,
            scale: 1.0,
            inner: inner,
            chartRows: chartRows[0]
        ))
        content.append(contentsOf: metricRows(
            label: "E-CPU",
            value: cpuValue(display: display, keyPath: \.ecpuUsage, power: \.ecpuPower),
            history: history.ecpu.values,
            scale: 1.0,
            inner: inner,
            chartRows: chartRows[1]
        ))
        content.append(contentsOf: metricRows(
            label: "GPU",
            value: gpuValue(display: display),
            history: history.gpu.values,
            scale: 1.0,
            inner: inner,
            chartRows: chartRows[2]
        ))
        content.append(contentsOf: metricRows(
            label: "ANE",
            value: aneValue(display: display),
            history: history.ane.values,
            scale: 20.0,
            inner: inner,
            chartRows: chartRows[3]
        ))
        content.append(contentsOf: metricRows(
            label: "PREFILL",
            value: metrics.map { prefillValue(file: $0.file) } ?? "n/a",
            history: history.prefill.values,
            scale: 40.0,
            inner: inner,
            chartRows: chartRows[4]
        ))
        content.append(contentsOf: metricRows(
            label: "DECODE",
            value: metrics.map { decodeValue(file: $0.file) } ?? "n/a",
            history: history.decode.values,
            scale: 20.0,
            inner: inner,
            chartRows: chartRows[5]
        ))
        content.append(contentsOf: metricRows(
            label: "TB4",
            value: tb4Value(display: display, options: options),
            history: history.tb4.values,
            scale: 1.0,
            inner: inner,
            chartRows: chartRows[6]
        ))
        content.append(contentsOf: metricRows(
            label: "SSD",
            value: ssdValue(display: display, options: options),
            history: history.ssd.values,
            scale: 1.0,
            inner: inner,
            chartRows: chartRows[7]
        ))
        content.append(fit(" " + memoryValue(display: display), width: inner))

        var panel: [String] = [top]
        let visible = Array(content.prefix(contentRows))
        for row in 0..<contentRows {
            let line = row < visible.count ? visible[row] : ""
            panel.append("│" + fit(line, width: inner) + "│")
        }
        panel.append(bottom)
        return panel
    }

    private static func metricRows(
        label: String,
        value: String,
        history: [Double],
        scale: Double,
        inner: Int,
        chartRows: Int
    ) -> [String] {
        let rowCount = max(1, chartRows)
        let labelWidth = 8
        let valueWidth = 17
        let chartWidth = max(0, inner - 1 - labelWidth - valueWidth)
        let charts = Sparkline.renderRows(
            values: history, width: chartWidth, scale: scale, rows: rowCount)
        var rows: [String] = []
        for index in 0..<rowCount {
            let prefix = index == 0
                ? " " + pad(label, labelWidth) + pad(value, valueWidth)
                : " " + pad("", labelWidth) + pad("", valueWidth)
            let chart = index < charts.count ? charts[index] : ""
            rows.append(fit(prefix + chart, width: inner))
        }
        return rows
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
