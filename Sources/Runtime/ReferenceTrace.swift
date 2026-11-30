import Foundation

public enum ReferenceTraceError: Error, Equatable, Sendable {
    case duplicateEntry(layer: Int, name: String)
    case shapeMismatch(layer: Int, name: String, expected: [Int], actual: [Int])
    case invalidEntryShape(layer: Int, name: String)
    case finalLogitShape(expected: Int, actual: Int)
    case invalidVocabSize(expected: Int, actual: Int)
    case missingFinalLogits
    case invalidTolerance
}

public struct ReferenceTrace: Equatable, Codable, Sendable {
    public static let requiredVocabSize = 248320

    public struct LayerEntry: Equatable, Codable, Sendable {
        public let layer: Int
        public let position: Int?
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

    public init(vocabSize: Int = Self.requiredVocabSize) throws {
        guard vocabSize == Self.requiredVocabSize else {
            throw ReferenceTraceError.invalidVocabSize(expected: Self.requiredVocabSize, actual: vocabSize)
        }
        self.vocabSize = vocabSize
    }

    public mutating func record(
        layer: Int,
        position: Int? = nil,
        name: String,
        values: [Float],
        routes: [UnshardedRoute] = [],
        qsaSelections: [Int] = [],
        pleRows: Int? = nil
    ) throws {
        if let existing = layers.first(where: { $0.layer == layer && $0.position == position && $0.name == name }) {
            guard existing.shape == [values.count] else {
                throw ReferenceTraceError.shapeMismatch(
                    layer: layer, name: name, expected: existing.shape, actual: [values.count]
                )
            }
            throw ReferenceTraceError.duplicateEntry(layer: layer, name: name)
        }
        layers.append(LayerEntry(
            layer: layer, position: position, name: name, shape: [values.count], values: values,
            routes: routes, qsaSelections: qsaSelections, pleRows: pleRows
        ))
    }

    public mutating func setFinalLogits(_ values: [Float]) throws {
        guard values.count == vocabSize else {
            throw ReferenceTraceError.finalLogitShape(expected: vocabSize, actual: values.count)
        }
        finalLogits = values
    }

    public static func firstDivergence(
        expected: ReferenceTrace,
        actual: ReferenceTrace,
        tolerance: Float = 0
    ) throws -> String? {
        guard tolerance.isFinite, tolerance >= 0 else { throw ReferenceTraceError.invalidTolerance }
        try validate(expected)
        try validate(actual)
        if expected.layers.count != actual.layers.count {
            return "layer entry count: expected \(expected.layers.count), actual \(actual.layers.count)"
        }
        for (left, right) in zip(expected.layers, actual.layers) {
            let prefix = "layer \(left.layer) \(left.name)"
            guard left.name == right.name, left.layer == right.layer,
                  left.position == right.position, left.shape == right.shape else {
                return "\(prefix): entry identity or shape differs"
            }
            for index in left.values.indices {
                let a = left.values[index]
                let b = right.values[index]
                if a.isNaN || b.isNaN || abs(a - b) > tolerance {
                    return "\(prefix)[\(index)]: expected \(a), actual \(b)"
                }
            }
            if left.routes != right.routes { return "\(prefix): routes differ" }
            if left.qsaSelections != right.qsaSelections { return "\(prefix): QSA selections differ" }
            if left.pleRows != right.pleRows { return "\(prefix): PLE row count differs" }
        }
        for index in expected.finalLogits.indices {
            let a = expected.finalLogits[index]
            let b = actual.finalLogits[index]
            if a.isNaN || b.isNaN || abs(a - b) > tolerance {
                return "final.logits[\(index)]: expected \(a), actual \(b)"
            }
        }
        return nil
    }

    private static func validate(_ trace: ReferenceTrace) throws {
        guard trace.vocabSize == requiredVocabSize else {
            throw ReferenceTraceError.invalidVocabSize(expected: requiredVocabSize, actual: trace.vocabSize)
        }
        guard !trace.finalLogits.isEmpty else { throw ReferenceTraceError.missingFinalLogits }
        guard trace.finalLogits.count == requiredVocabSize else {
            throw ReferenceTraceError.finalLogitShape(expected: requiredVocabSize, actual: trace.finalLogits.count)
        }
        for entry in trace.layers {
            var count = 1
            var valid = !entry.shape.isEmpty
            for dimension in entry.shape {
                guard dimension > 0 else { valid = false; break }
                let result = count.multipliedReportingOverflow(by: dimension)
                guard !result.overflow else { valid = false; break }
                count = result.partialValue
            }
            guard valid, count == entry.values.count else {
                throw ReferenceTraceError.invalidEntryShape(layer: entry.layer, name: entry.name)
            }
        }
    }
}
