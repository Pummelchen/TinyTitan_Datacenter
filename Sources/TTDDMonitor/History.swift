import Foundation

struct MetricHistory {
    let capacity: Int
    private(set) var values: [Double] = []

    init(capacity: Int) {
        self.capacity = max(2, capacity)
    }

    mutating func append(_ value: Double) {
        values.append(value)
        if values.count > capacity {
            values.removeFirst(values.count - capacity)
        }
    }

    mutating func reset() {
        values.removeAll(keepingCapacity: true)
    }
}

enum Sparkline {
    private static let levels = Array(" ▁▂▃▄▅▆▇█")

    static func render(values: [Double], width: Int, scale: Double?) -> String {
        renderRows(values: values, width: width, scale: scale, rows: 1).first ?? ""
    }

    static func renderRows(
        values: [Double],
        width: Int,
        scale: Double?,
        rows: Int
    ) -> [String] {
        let rowCount = max(1, rows)
        guard width > 0 else {
            return Array(repeating: "", count: rowCount)
        }
        guard !values.isEmpty else {
            return Array(repeating: String(repeating: " ", count: width), count: rowCount)
        }
        let resolvedScale: Double
        if let scale, scale > 0 {
            resolvedScale = scale
        } else {
            resolvedScale = max(0.0001, (values.max() ?? 0) * 1.15)
        }
        let bins: [Double]
        if values.count > width {
            bins = (0..<width).map { column in
                let start = column * values.count / width
                let end = max(start + 1, (column + 1) * values.count / width)
                return values[start..<min(end, values.count)].max() ?? 0
            }
        } else {
            bins = values
        }
        let totalLevels = rowCount * 8
        let leading = String(repeating: " ", count: max(0, width - bins.count))
        let heights: [Int] = bins.map { value in
            let normalized = min(1.0, max(0.0, value / resolvedScale))
            return Int((normalized * Double(totalLevels)).rounded())
        }
        return (0..<rowCount).map { row in
            var result = leading
            let rowBase = (rowCount - 1 - row) * 8
            for height in heights {
                let level = height - rowBase
                if level <= 0 {
                    result.append(" ")
                } else if level >= 8 {
                    result.append(levels[8])
                } else {
                    result.append(levels[level])
                }
            }
            return result
        }
    }
}
