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
        guard width > 0 else {
            return ""
        }
        guard !values.isEmpty else {
            return String(repeating: " ", count: width)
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
        var result = String(repeating: " ", count: max(0, width - bins.count))
        for value in bins {
            let normalized = min(1.0, max(0.0, value / resolvedScale))
            let index = Int((normalized * Double(levels.count - 1)).rounded())
            result.append(levels[min(max(index, 0), levels.count - 1)])
        }
        return result
    }
}
