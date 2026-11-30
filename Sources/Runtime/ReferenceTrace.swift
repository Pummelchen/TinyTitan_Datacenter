import Foundation

public enum ReferenceTraceError: Error, Equatable, Sendable {
    case duplicateEntry(layer: Int, name: String)
    case shapeMismatch(layer: Int, name: String, expected: [Int], actual: [Int])
    case finalLogitShape(expected: Int, actual: Int)
}

public struct ReferenceTrace: Equatable, Codable, Sendable {
    public struct LayerEntry: Equatable, Codable, Sendable {
        public let layer: Int
        public let name: String
        public let shape: [Int]
        public let values: [Float]
        public let routes: [UnshardedRoute]
        public let qsaSelections: [Int]
        public let pleRows: Int?
    }

    public let vocabSize: Int
    public private(set) var layers: [LayerEntry] = []
    public private(set) var finalLogits: [Float] = []

    public init(vocabSize: Int) { self.vocabSize = vocabSize }

    public mutating func record(
        layer: Int,
        name: String,
        values: [Float],
        routes: [UnshardedRoute] = [],
        qsaSelections: [Int] = [],
        pleRows: Int? = nil
    ) throws {
        if let existing = layers.first(where: { $0.layer == layer && $0.name == name }) {
            guard existing.shape == [values.count] else {
                throw ReferenceTraceError.shapeMismatch(
                    layer: layer, name: name, expected: existing.shape, actual: [values.count]
                )
            }
            throw ReferenceTraceError.duplicateEntry(layer: layer, name: name)
        }
        layers.append(LayerEntry(
            layer: layer, name: name, shape: [values.count], values: values,
            routes: routes, qsaSelections: qsaSelections, pleRows: pleRows
        ))
    }

    public mutating func setFinalLogits(_ values: [Float]) throws {
        guard values.count == vocabSize else {
            throw ReferenceTraceError.finalLogitShape(expected: vocabSize, actual: values.count)
        }
        finalLogits = values
    }

    public static func firstDivergence(expected: ReferenceTrace, actual: ReferenceTrace, tolerance: Float = 0) -> String? {
        if expected.layers.count != actual.layers.count {
            return "layer entry count: expected \(expected.layers.count), actual \(actual.layers.count)"
        }
        for (left, right) in zip(expected.layers, actual.layers) {
            let prefix = "layer \(left.layer) \(left.name)"
            guard left.name == right.name, left.layer == right.layer, left.shape == right.shape else {
                return "\(prefix): entry identity or shape differs"
            }
            for (index, (a, b)) in zip(left.values, right.values).enumerated() {
                if a.isNaN || b.isNaN || abs(a - b) > tolerance {
                    return "\(prefix)[\(index)]: expected \(a), actual \(b)"
                }
            }
            if left.routes != right.routes { return "\(prefix): routes differ" }
            if left.qsaSelections != right.qsaSelections { return "\(prefix): QSA selections differ" }
            if left.pleRows != right.pleRows { return "\(prefix): PLE row count differs" }
        }
        if expected.finalLogits != actual.finalLogits {
            guard expected.finalLogits.count == actual.finalLogits.count else { return "final.logits: shape differs" }
            for (index, (a, b)) in zip(expected.finalLogits, actual.finalLogits).enumerated() {
                if a.isNaN || b.isNaN || abs(a - b) > tolerance {
                    return "final.logits[\(index)]: expected \(a), actual \(b)"
                }
            }
        }
        return nil
    }
}
