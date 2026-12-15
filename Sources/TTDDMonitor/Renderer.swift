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
        let width = max(60, columns)
        let gap = 1
        let panelWidth = max(28, (width - gap) / 2)
        let panelHeight = 12
        var lines: [String] = []
        lines.append(
            fit(
                "TTDD MONITOR  node1  TB4 pull  poll \(format(options.pollIntervalSeconds, 1))s  history \(format(options.historySeconds / 60.0, 1))m",
                width: width))
        lines.append(String(repeating: "─", count: width))

        var panels: [[String]] = []
        for (index, display) in nodes.enumerated() {
            let history = index < histories.count ? histories[index] : NodeHistory(capacity: 2)
            panels.append(renderPanel(display: display, history: history, width: panelWidth, options: options))
        }
        for pair in stride(from: 0, to: panels.count, by: 2) {
            let left = panels[pair]
            let right = pair + 1 < panels.count
                ? panels[pair + 1]
                : Array(repeating: String(repeating: " ", count: panelWidth), count: panelHeight)
            for rowIndex in 0..<panelHeight {
                let leftLine = rowIndex < left.count ? left[rowIndex] : String(repeating: " ", count: panelWidth)
                let rightLine = rowIndex < right.count ? right[rowIndex] : String(repeating: " ", count: panelWidth)
                lines.append(fit(leftLine, width: panelWidth) + String(repeating: " ", count: gap) + rightLine)
            }
        }

        let reporting = nodes.filter { display in
            display.hardware != nil || display.metrics != nil
        }.count
        lines.append(
            String(repeating: "─", count: width))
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
        options: MonitorRenderOptions
    ) -> [String] {
        let inner = max(1, width - 2)
        let nodeName = "node\(display.rank + 1)"
        let tag = display.isLocal ? "local" : "TB4"
        let title = " \(nodeName) \(tag) "
        let top = "┌─" + title + String(repeating: "─", count: max(0, width - 3 - title.count)) + "┐"
        let bottom = "└" + String(repeating: "─", count: max(0, width - 2)) + "┘"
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
        content.append(fit("TTDD \(state.uppercased())\(ageText)", width: inner))

        if let metrics, metrics.isFresh || !display.isLocal {
            let file = metrics.file
            content.append(
                metricLine(
                    label: "P-CPU",
                    value: cpuValue(display: display, keyPath: \.pcpuUsage, power: \.pcpuPower),
                    history: history.pcpu.values,
                    scale: 1.0,
                    inner: inner
                ))
            content.append(
                metricLine(
                    label: "E-CPU",
                    value: cpuValue(display: display, keyPath: \.ecpuUsage, power: \.ecpuPower),
                    history: history.ecpu.values,
                    scale: 1.0,
                    inner: inner
                ))
            content.append(
                metricLine(
                    label: "GPU",
                    value: gpuValue(display: display),
                    history: history.gpu.values,
                    scale: 1.0,
                    inner: inner
                ))
            content.append(
                metricLine(
                    label: "ANE",
                    value: aneValue(display: display),
                    history: history.ane.values,
                    scale: 20.0,
                    inner: inner
                ))
            content.append(
                metricLine(
                    label: "PREFILL",
                    value: prefillValue(file: file),
                    history: history.prefill.values,
                    scale: 40.0,
                    inner: inner
                ))
            content.append(
                metricLine(
                    label: "DECODE",
                    value: decodeValue(file: file),
                    history: history.decode.values,
                    scale: 20.0,
                    inner: inner
                ))
        } else {
            content.append(fit("P-CPU n/a", width: inner))
            content.append(fit("E-CPU n/a", width: inner))
            content.append(fit("GPU n/a", width: inner))
            content.append(fit("ANE n/a", width: inner))
            content.append(fit("PREFILL n/a", width: inner))
            content.append(fit("DECODE n/a", width: inner))
        }

        content.append(
            metricLine(
                label: "TB4",
                value: tb4Value(display: display, options: options),
                history: history.tb4.values,
                scale: 1.0,
                inner: inner
            ))
        content.append(
            metricLine(
                label: "SSD",
                value: ssdValue(display: display, options: options),
                history: history.ssd.values,
                scale: 1.0,
                inner: inner
            ))
        content.append(fit(memoryValue(display: display), width: inner))

        var panel: [String] = [top]
        for line in content.prefix(10) {
            panel.append("│" + fit(" " + line, width: inner) + "│")
        }
        panel.append(bottom)
        return panel
    }

    private static func metricLine(
        label: String,
        value: String,
        history: [Double],
        scale: Double,
        inner: Int
    ) -> String {
        let labelWidth = 7
        let valueWidth = 18
        let chartWidth = max(0, inner - labelWidth - valueWidth)
        let chart = Sparkline.render(values: history, width: chartWidth, scale: scale)
        return pad(label, labelWidth) + pad(value, valueWidth) + chart
    }

    private static func cpuValue(
        display: NodeDisplay,
        keyPath: KeyPath<HardwareSample, Double>,
        power: KeyPath<HardwareSample, Double>
    ) -> String {
        guard let hardware = display.hardware else {
            return "n/a"
        }
        return String(format: "%.0f%% %.2fW", hardware[keyPath: keyPath] * 100, hardware[keyPath: power])
    }

    private static func gpuValue(display: NodeDisplay) -> String {
        guard let hardware = display.hardware, hardware.gpuAvailable else {
            return "n/a"
        }
        return String(format: "%.0f%% %.2fW", hardware.gpuUtilization * 100, hardware.gpuPower)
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
        String(format: "%.0ftok %.1f/s", Double(file.decodeTokens), file.decodeTokPerSec)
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
