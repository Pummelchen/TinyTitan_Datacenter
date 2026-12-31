import Foundation

public enum ReferenceTraceError: Error, Equatable, Sendable {
    case duplicateEntry(layer: Int, name: String)
    case shapeMismatch(layer: Int, name: String, expected: [Int], actual: [Int])
    case invalidEntryShape(layer: Int, name: String)
    case finalLogitShape(expected: Int, actual: Int)
    case invalidVocabSize(expected: Int, actual: Int)
    case invalidSelectedPosition(Int)
    case invalidLimits
    case selectedPositionLimitExceeded
    case entryLimitExceeded
    case byteLimitExceeded
    case selectionLimitExceeded
    case missingFinalLogits
    case invalidTolerance
}

public struct ReferenceTrace: Equatable, Codable, Sendable {
    public static let requiredVocabSize = 248320

    public struct TraceLimits: Equatable, Codable, Sendable {
        public let maxEntries: Int
        public let maxBytes: Int
        public let maxSelections: Int
        public let maxSelectedPositions: Int

        public init(maxEntries: Int, maxBytes: Int, maxSelections: Int, maxSelectedPositions: Int) {
            self.maxEntries = maxEntries
            self.maxBytes = maxBytes
            self.maxSelections = maxSelections
            self.maxSelectedPositions = maxSelectedPositions
        }

        public static let `default` = TraceLimits(
            maxEntries: 4096, maxBytes: 64 * 1024 * 1024,
            maxSelections: 65536, maxSelectedPositions: 4
        )
    }

    public struct Usage: Equatable, Sendable {
        public let entryCount: Int
        public let estimatedBytes: Int
        public let selectionCount: Int

        public static let zero = Usage(entryCount: 0, estimatedBytes: 0, selectionCount: 0)

        init(entryCount: Int, estimatedBytes: Int, selectionCount: Int) {
            self.entryCount = entryCount
            self.estimatedBytes = estimatedBytes
            self.selectionCount = selectionCount
        }
    }

    public enum RetentionPolicy: Equatable, Codable, Sendable {
        case full
        case bounded(selectedPositions: Set<Int>, limits: TraceLimits)

        public static func bounded(selectedPositions: Set<Int>) -> RetentionPolicy {
            .bounded(selectedPositions: selectedPositions, limits: .default)
        }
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
        public let pleRowIDs: [UInt32]?

        init(
            layer: Int, position: Int?, name: String, shape: [Int], values: [Float], valuesOmitted: Bool,
            routes: [UnshardedRoute], qsaSelections: [Int], pleRows: Int?, pleRowIDs: [UInt32]?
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
            self.pleRowIDs = pleRowIDs
        }

        private enum CodingKeys: String, CodingKey {
            case layer, position, name, shape, values, valuesOmitted, routes, qsaSelections, pleRows, pleRowIDs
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
            pleRowIDs = try container.decodeIfPresent([UInt32].self, forKey: .pleRowIDs)
            if let pleRowIDs {
                guard name == "ple.rows", !valuesOmitted, pleRows == pleRowIDs.count,
                    shape == [pleRowIDs.count], values == pleRowIDs.map({ Float($0) })
                else { throw ReferenceTraceError.invalidEntryShape(layer: layer, name: name) }
            }
        }

        func exactPLERowIDs() throws -> [UInt32] {
            if let pleRowIDs { return pleRowIDs }
            // Legacy traces stored IDs in binary32. At 2^24 and above
            // different source integers can yield the same recorded value.
            return try values.map { value in
                guard value < 16_777_216, let row = UInt32(exactly: value) else {
                    throw ReferenceCaptureBuilderError.invalidDiscreteValue(
                        position: position ?? -1, name: name)
                }
                return row
            }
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
    public private(set) var usage: Usage = .zero
    private var entryIndex: [EntryKey: Int] = [:]

    public init(vocabSize: Int = Self.requiredVocabSize, policy: RetentionPolicy = .full) throws {
        guard vocabSize == Self.requiredVocabSize else {
            throw ReferenceTraceError.invalidVocabSize(expected: Self.requiredVocabSize, actual: vocabSize)
        }
        try Self.validatePolicy(policy)
        self.vocabSize = vocabSize
        self.policy = policy
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        vocabSize = try container.decode(Int.self, forKey: .vocabSize)
        policy = try container.decodeIfPresent(RetentionPolicy.self, forKey: .policy) ?? .full
        layers = try container.decode([LayerEntry].self, forKey: .layers)
        finalLogits = try container.decode([Float].self, forKey: .finalLogits)
        try Self.validatePolicy(policy)
        try rebuildIndex()
        try validateUsage()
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
            && left.layers == right.layers && left.finalLogits == right.finalLogits && left.usage == right.usage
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
        try append(
            layer: layer, position: position, name: name, values: values,
            routes: routes, qsaSelections: qsaSelections, pleRows: pleRows, pleRowIDs: nil)
    }

    public mutating func recordPLERows(layer: Int, position: Int, rows: [Int]) throws {
        let ids = try rows.map {
            guard let id = UInt32(exactly: $0) else {
                throw ReferenceCaptureBuilderError.invalidDiscreteValue(position: position, name: "ple.rows")
            }
            return id
        }
        try append(
            layer: layer, position: position, name: "ple.rows", values: ids.map { Float($0) },
            routes: [], qsaSelections: [], pleRows: ids.count, pleRowIDs: ids)
    }

    private mutating func append(
        layer: Int, position: Int?, name: String, values: [Float],
        routes: [UnshardedRoute], qsaSelections: [Int], pleRows: Int?, pleRowIDs: [UInt32]?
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
        let storedValues = omitted ? [] : values
        let selections = routes.count + qsaSelections.count + (pleRowIDs?.count ?? 0)
        let bytes =
            Self.entryBytes(
                name: name, shapeCount: 1, valueCount: storedValues.count,
                routeCount: routes.count, qsaSelectionCount: qsaSelections.count,
                hasPosition: position != nil, hasPLERows: pleRows != nil
            ) + (pleRowIDs?.count ?? 0) * MemoryLayout<UInt32>.stride
        try validateAppend(bytes: bytes, selections: selections)
        entryIndex[key] = layers.count
        layers.append(
            LayerEntry(
                layer: layer, position: position, name: name, shape: [values.count],
                values: storedValues, valuesOmitted: omitted,
                routes: routes, qsaSelections: qsaSelections, pleRows: pleRows, pleRowIDs: pleRowIDs
            ))
        usage = Usage(
            entryCount: usage.entryCount + 1, estimatedBytes: usage.estimatedBytes + bytes,
            selectionCount: usage.selectionCount + selections
        )
    }

    public mutating func setFinalLogits(_ values: [Float]) throws {
        guard values.count == vocabSize else {
            throw ReferenceTraceError.finalLogitShape(expected: vocabSize, actual: values.count)
        }
        let bytes =
            usage.estimatedBytes - finalLogits.count * MemoryLayout<Float>.stride
            + values.count * MemoryLayout<Float>.stride
        try validateBytes(bytes)
        finalLogits = values
        usage = Usage(
            entryCount: usage.entryCount, estimatedBytes: bytes, selectionCount: usage.selectionCount
        )
    }

    func shouldRecord(layer: Int, position: Int?, name: String) -> Bool {
        switch policy {
        case .full:
            return true
        case .bounded(let selectedPositions, _):
            if let position, selectedPositions.contains(position) { return true }
            return isDiscreteName(name)
        }
    }

    func shouldRecordDetail(layer: Int, position: Int?, name: String) -> Bool {
        if layer > 3, !["entry", "router.logits", "qsa.selection"].contains(name) { return false }
        return shouldRecord(layer: layer, position: position, name: name)
    }

    func isDiscreteOnly(position: Int?, name: String) -> Bool {
        guard isDiscreteName(name), name != "ple.rows" else { return false }
        if case .bounded(let selectedPositions, _) = policy {
            return position.map { !selectedPositions.contains($0) } ?? true
        }
        return false
    }

    private func isDiscreteName(_ name: String) -> Bool {
        name == "router.top10" || name == "qsa.selection" || name == "ple.rows"
    }

    private static func validatePolicy(_ policy: RetentionPolicy) throws {
        guard case .bounded(let selectedPositions, let limits) = policy else { return }
        if let invalid = selectedPositions.first(where: { $0 < 0 }) {
            throw ReferenceTraceError.invalidSelectedPosition(invalid)
        }
        guard limits.maxEntries >= 0, limits.maxBytes >= 0,
            limits.maxSelections >= 0, limits.maxSelectedPositions >= 0
        else { throw ReferenceTraceError.invalidLimits }
        guard selectedPositions.count <= limits.maxSelectedPositions else {
            throw ReferenceTraceError.selectedPositionLimitExceeded
        }
    }

    private static func entryBytes(
        name: String, shapeCount: Int, valueCount: Int, routeCount: Int,
        qsaSelectionCount: Int, hasPosition: Bool, hasPLERows: Bool
    ) -> Int {
        64 + name.utf8.count + shapeCount * MemoryLayout<Int>.stride
            + valueCount * MemoryLayout<Float>.stride
            + routeCount * (MemoryLayout<Int>.stride + MemoryLayout<Float>.stride)
            + qsaSelectionCount * MemoryLayout<Int>.stride
            + (hasPosition ? MemoryLayout<Int>.stride : 0)
            + (hasPLERows ? MemoryLayout<Int>.stride : 0)
    }

    private func validateAppend(bytes: Int, selections: Int) throws {
        guard case .bounded(_, let limits) = policy else { return }
        guard usage.entryCount < limits.maxEntries else { throw ReferenceTraceError.entryLimitExceeded }
        let added = usage.estimatedBytes.addingReportingOverflow(bytes)
        guard !added.overflow else { throw ReferenceTraceError.byteLimitExceeded }
        try validateBytes(added.partialValue)
        let selected = usage.selectionCount.addingReportingOverflow(selections)
        guard !selected.overflow, selected.partialValue <= limits.maxSelections else {
            throw ReferenceTraceError.selectionLimitExceeded
        }
    }

    private func validateBytes(_ bytes: Int) throws {
        guard case .bounded(_, let limits) = policy else { return }
        guard bytes <= limits.maxBytes else { throw ReferenceTraceError.byteLimitExceeded }
    }

    private func validateUsage() throws {
        guard case .bounded(_, let limits) = policy else { return }
        guard usage.entryCount <= limits.maxEntries else { throw ReferenceTraceError.entryLimitExceeded }
        guard usage.estimatedBytes <= limits.maxBytes else { throw ReferenceTraceError.byteLimitExceeded }
        guard usage.selectionCount <= limits.maxSelections else { throw ReferenceTraceError.selectionLimitExceeded }
    }

    private mutating func rebuildIndex() throws {
        var bytes = finalLogits.count * MemoryLayout<Float>.stride
        var selections = 0
        for index in layers.indices {
            let entry = layers[index]
            let key = EntryKey(layer: entry.layer, position: entry.position, name: entry.name)
            guard entryIndex[key] == nil else {
                throw ReferenceTraceError.duplicateEntry(layer: entry.layer, name: entry.name)
            }
            entryIndex[key] = index
            bytes += Self.entryBytes(
                name: entry.name, shapeCount: entry.shape.count, valueCount: entry.values.count,
                routeCount: entry.routes.count, qsaSelectionCount: entry.qsaSelections.count,
                hasPosition: entry.position != nil, hasPLERows: entry.pleRows != nil
            )
            bytes += (entry.pleRowIDs?.count ?? 0) * MemoryLayout<UInt32>.stride
            selections += entry.routes.count + entry.qsaSelections.count + (entry.pleRowIDs?.count ?? 0)
        }
        usage = Usage(entryCount: layers.count, estimatedBytes: bytes, selectionCount: selections)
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
                left.valuesOmitted == right.valuesOmitted
            else {
                return "\(prefix): entry identity or shape differs"
            }
            if left.name == "ple.rows", try left.exactPLERowIDs() != right.exactPLERowIDs() {
                return "\(prefix): PLE row IDs differ"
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
                guard dimension > 0 else {
                    valid = false
                    break
                }
                let result = count.multipliedReportingOverflow(by: dimension)
                guard !result.overflow else {
                    valid = false
                    break
                }
                count = result.partialValue
            }
            guard valid, entry.valuesOmitted ? entry.values.isEmpty : count == entry.values.count else {
                throw ReferenceTraceError.invalidEntryShape(layer: entry.layer, name: entry.name)
            }
        }
    }
}
