import Foundation

public enum ReferenceTraceError: Error, Equatable, Sendable {
    case duplicateEntry(layer: Int, name: String)
    case shapeMismatch(layer: Int, name: String, expected: [Int], actual: [Int])
    case invalidEntryShape(layer: Int, name: String)
    case finalLogitShape(expected: Int, actual: Int)
    case invalidVocabSize(expected: Int, actual: Int)
    case invalidSelectedPosition(Int)
    case missingFinalLogits
    case invalidTolerance
}

public struct ReferenceTrace: Equatable, Codable, Sendable {
    public static let requiredVocabSize = 248320

    public enum RetentionPolicy: Equatable, Codable, Sendable {
        case full
        case bounded(selectedPositions: Set<Int>)
    }

    public struct LayerEntry: Equatable, Codable, Sendable {
        public let layer: Int
        public let position: Int?
        public let name: String
        public let shape: [Int]
        public let values: [Float]
        public let valuesOmitted: Bool
        public let routes: [UnshardedRoute]
        public let qsaSelections: [Int]
        public let pleRows: Int?

        init(
            layer: Int, position: Int?, name: String, shape: [Int], values: [Float], valuesOmitted: Bool,
            routes: [UnshardedRoute], qsaSelections: [Int], pleRows: Int?
        ) {
            self.layer = layer
            self.position = position
            self.name = name
            self.shape = shape
            self.values = values
            self.valuesOmitted = valuesOmitted
            self.routes = routes
            self.qsaSelections = qsaSelections
            self.pleRows = pleRows
        }

        private enum CodingKeys: String, CodingKey {
            case layer, position, name, shape, values, valuesOmitted, routes, qsaSelections, pleRows
        }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            layer = try container.decode(Int.self, forKey: .layer)
            position = try container.decodeIfPresent(Int.self, forKey: .position)
            name = try container.decode(String.self, forKey: .name)
            shape = try container.decode([Int].self, forKey: .shape)
            values = try container.decode([Float].self, forKey: .values)
            valuesOmitted = try container.decodeIfPresent(Bool.self, forKey: .valuesOmitted) ?? false
            routes = try container.decode([UnshardedRoute].self, forKey: .routes)
            qsaSelections = try container.decodeIfPresent([Int].self, forKey: .qsaSelections) ?? []
            pleRows = try container.decodeIfPresent(Int.self, forKey: .pleRows)
        }
    }

    private struct EntryKey: Hashable {
        let layer: Int
        let position: Int?
        let name: String
    }

    private enum CodingKeys: String, CodingKey {
        case vocabSize, policy, layers, finalLogits
    }

    public let vocabSize: Int
    public let policy: RetentionPolicy
    public private(set) var layers: [LayerEntry] = []
    public private(set) var finalLogits: [Float] = []
    private var entryIndex: [EntryKey: Int] = [:]

    public init(vocabSize: Int = Self.requiredVocabSize, policy: RetentionPolicy = .full) throws {
        guard vocabSize == Self.requiredVocabSize else {
            throw ReferenceTraceError.invalidVocabSize(expected: Self.requiredVocabSize, actual: vocabSize)
        }
        if case .bounded(let selectedPositions) = policy, let invalid = selectedPositions.first(where: { $0 < 0 }) {
            throw ReferenceTraceError.invalidSelectedPosition(invalid)
        }
        self.vocabSize = vocabSize
        self.policy = policy
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        vocabSize = try container.decode(Int.self, forKey: .vocabSize)
        policy = try container.decodeIfPresent(RetentionPolicy.self, forKey: .policy) ?? .full
        layers = try container.decode([LayerEntry].self, forKey: .layers)
        finalLogits = try container.decode([Float].self, forKey: .finalLogits)
        if case .bounded(let selectedPositions) = policy, let invalid = selectedPositions.first(where: { $0 < 0 }) {
            throw ReferenceTraceError.invalidSelectedPosition(invalid)
        }
        try rebuildIndex()
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(vocabSize, forKey: .vocabSize)
        try container.encode(policy, forKey: .policy)
        try container.encode(layers, forKey: .layers)
        try container.encode(finalLogits, forKey: .finalLogits)
    }

    public static func == (left: ReferenceTrace, right: ReferenceTrace) -> Bool {
        left.vocabSize == right.vocabSize && left.policy == right.policy
            && left.layers == right.layers && left.finalLogits == right.finalLogits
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
        let key = EntryKey(layer: layer, position: position, name: name)
        if let existingIndex = entryIndex[key] {
            let existing = layers[existingIndex]
            guard existing.shape == [values.count] else {
                throw ReferenceTraceError.shapeMismatch(
                    layer: layer, name: name, expected: existing.shape, actual: [values.count]
                )
            }
            throw ReferenceTraceError.duplicateEntry(layer: layer, name: name)
        }
        guard shouldRecord(layer: layer, position: position, name: name) else { return }
        let omitted = isDiscreteOnly(position: position, name: name)
        entryIndex[key] = layers.count
        layers.append(LayerEntry(
            layer: layer, position: position, name: name, shape: [values.count],
            values: omitted ? [] : values, valuesOmitted: omitted,
            routes: routes, qsaSelections: qsaSelections, pleRows: pleRows
        ))
    }

    public mutating func setFinalLogits(_ values: [Float]) throws {
        guard values.count == vocabSize else {
            throw ReferenceTraceError.finalLogitShape(expected: vocabSize, actual: values.count)
        }
        finalLogits = values
    }

    func shouldRecord(layer: Int, position: Int?, name: String) -> Bool {
        switch policy {
        case .full:
            return true
        case .bounded(let selectedPositions):
            if let position, selectedPositions.contains(position) { return true }
            return isDiscreteName(name)
        }
    }

    func shouldRecordDetail(layer: Int, position: Int?, name: String) -> Bool {
        if case .full = policy, layer > 3 { return false }
        return shouldRecord(layer: layer, position: position, name: name)
    }

    func isDiscreteOnly(position: Int?, name: String) -> Bool {
        guard isDiscreteName(name) else { return false }
        if case .bounded(let selectedPositions) = policy {
            return position.map { !selectedPositions.contains($0) } ?? true
        }
        return false
    }

    private func isDiscreteName(_ name: String) -> Bool {
        name == "router.top10" || name == "qsa.selection" || name == "ple.rows"
    }

    private mutating func rebuildIndex() throws {
        for index in layers.indices {
            let entry = layers[index]
            let key = EntryKey(layer: entry.layer, position: entry.position, name: entry.name)
            guard entryIndex[key] == nil else {
                throw ReferenceTraceError.duplicateEntry(layer: entry.layer, name: entry.name)
            }
            entryIndex[key] = index
        }
    }

    public static func firstDivergence(
        expected: ReferenceTrace,
        actual: ReferenceTrace,
        tolerance: Float = 0
    ) throws -> String? {
        guard tolerance.isFinite, tolerance >= 0 else { throw ReferenceTraceError.invalidTolerance }
        try validate(expected)
        try validate(actual)
        if expected.policy != actual.policy { return "trace retention policy differs" }
        if expected.layers.count != actual.layers.count {
            return "layer entry count: expected \(expected.layers.count), actual \(actual.layers.count)"
        }
        for (left, right) in zip(expected.layers, actual.layers) {
            let prefix = "layer \(left.layer) \(left.name)"
            guard left.name == right.name, left.layer == right.layer,
                  left.position == right.position, left.shape == right.shape,
                  left.valuesOmitted == right.valuesOmitted else {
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
            guard valid, entry.valuesOmitted ? entry.values.isEmpty : count == entry.values.count else {
                throw ReferenceTraceError.invalidEntryShape(layer: entry.layer, name: entry.name)
            }
        }
    }
}
