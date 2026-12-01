import Foundation

public struct ReferenceTolerance: Equatable, Codable, Sendable {
    public let absolute: Float
    public let relative: Float

    public init(absolute: Float, relative: Float) throws {
        guard absolute.isFinite, relative.isFinite, absolute >= 0, relative >= 0 else {
            throw ReferenceParityError.invalidTolerance
        }
        self.absolute = absolute
        self.relative = relative
    }

    private init(uncheckedAbsolute: Float, uncheckedRelative: Float) {
        absolute = uncheckedAbsolute
        relative = uncheckedRelative
    }

    public static let fp16 = ReferenceTolerance(
        uncheckedAbsolute: 0.000977, uncheckedRelative: 0.003906
    )
    public static let qsaScore = ReferenceTolerance(
        uncheckedAbsolute: 0.000244, uncheckedRelative: 0.0000153
    )
    public static let fp32 = ReferenceTolerance(
        uncheckedAbsolute: 0.000244, uncheckedRelative: 0.0000153
    )
    public static let logits = ReferenceTolerance(
        uncheckedAbsolute: 0.015625, uncheckedRelative: 0.0078125
    )
}

public enum ReferenceParityError: Error, Equatable, Codable, Sendable {
    case invalidTolerance
    case nonFiniteValue(String)
}

public enum ReferenceQuantity: Equatable, Codable, Sendable {
    case fp16
    case qsaScore
    case fp32
    case logits

    public var tolerance: ReferenceTolerance {
        switch self {
        case .fp16: .fp16
        case .qsaScore: .qsaScore
        case .fp32: .fp32
        case .logits: .logits
        }
    }
}

public struct ReferenceTensor: Equatable, Codable, Sendable {
    public let name: String
    public let quantity: ReferenceQuantity
    public var values: [Float]

    public init(name: String, quantity: ReferenceQuantity, values: [Float]) {
        self.name = name
        self.quantity = quantity
        self.values = values
    }
}

public struct PLEParityDecision: Equatable, Codable, Sendable {
    public let inputTokenID: Int32
    public var rowIDs: [UInt32]

    public init(inputTokenID: Int32, rowIDs: [UInt32]) {
        self.inputTokenID = inputTokenID
        self.rowIDs = rowIDs
    }
}

public struct ReferencePosition: Equatable, Codable, Sendable {
    public let position: Int
    public let inputTokenID: Int32
    public var tensors: [ReferenceTensor]
    public var routes: [Int: [UInt32]]
    public var qsa: [Int: [UInt32]]
    public var ple: PLEParityDecision?

    public init(
        position: Int, inputTokenID: Int32, tensors: [ReferenceTensor],
        routes: [Int: [UInt32]], qsa: [Int: [UInt32]], ple: PLEParityDecision?
    ) {
        self.position = position
        self.inputTokenID = inputTokenID
        self.tensors = tensors
        self.routes = routes
        self.qsa = qsa
        self.ple = ple
    }
}

public struct ReferenceCapture: Equatable, Codable, Sendable {
    public let promptTokenIDs: [Int32]
    public var generatedTokenIDs: [Int32]
    public var positions: [ReferencePosition]

    public init(
        promptTokenIDs: [Int32], generatedTokenIDs: [Int32], positions: [ReferencePosition]
    ) {
        self.promptTokenIDs = promptTokenIDs
        self.generatedTokenIDs = generatedTokenIDs
        self.positions = positions
    }
}

public enum ReferenceParityComparator {
    public static func firstDivergence(
        expected: ReferenceCapture, actual: ReferenceCapture
    ) throws -> String? {
        if expected.promptTokenIDs != actual.promptTokenIDs { return "prompt token IDs differ" }
        if expected.generatedTokenIDs != actual.generatedTokenIDs { return "generated token IDs differ" }
        let expectedPositions = expected.positions.map(\.position)
        let actualPositions = actual.positions.map(\.position)
        if expectedPositions != actualPositions {
            if Set(expectedPositions) != Set(actualPositions) { return "position coverage differs" }
            return "position order differs"
        }
        if expectedPositions.isEmpty { return "no positions captured" }
        for (left, right) in zip(expected.positions, actual.positions) {
            if let difference = try comparePosition(expected: left, actual: right) { return difference }
        }
        return nil
    }

    private static func comparePosition(
        expected: ReferencePosition, actual: ReferencePosition
    ) throws -> String? {
        let prefix = "position \(expected.position)"
        if expected.position != actual.position { return "position identity differs" }
        if expected.inputTokenID != actual.inputTokenID { return "\(prefix) input token differs" }
        let expectedNames = Set(expected.tensors.map(\.name))
        let actualNames = Set(actual.tensors.map(\.name))
        guard expectedNames.count == expected.tensors.count,
              actualNames.count == actual.tensors.count
        else { return "\(prefix) duplicate tensor name" }
        if expectedNames != actualNames {
            let missing = expectedNames.subtracting(actualNames).sorted().joined(separator: ",")
            let unexpected = actualNames.subtracting(expectedNames).sorted().joined(separator: ",")
            return "\(prefix) tensor coverage differs; missing=[\(missing)]; unexpected=[\(unexpected)]"
        }
        let actualByName = Dictionary(uniqueKeysWithValues: actual.tensors.map { ($0.name, $0) })
        for tensor in expected.tensors {
            guard let other = actualByName[tensor.name] else { return "\(prefix) tensor coverage differs" }
            if tensor.quantity != other.quantity {
                return "\(prefix) tensor \(tensor.name) quantity differs"
            }
            if tensor.values.count != other.values.count {
                return "\(prefix) tensor \(tensor.name) shape differs"
            }
            let tolerance = tensor.quantity.tolerance
            for index in tensor.values.indices {
                let expectedValue = tensor.values[index]
                let actualValue = other.values[index]
                let path = "\(prefix) tensor \(tensor.name)[\(index)]"
                guard expectedValue.isFinite, actualValue.isFinite else {
                    throw ReferenceParityError.nonFiniteValue(path)
                }
                let scale = max(abs(expectedValue), abs(actualValue))
                let allowed = tolerance.absolute + tolerance.relative * scale
                guard allowed.isFinite else { throw ReferenceParityError.nonFiniteValue(path) }
                if abs(expectedValue - actualValue) > allowed {
                    return "\(path): expected \(expectedValue), actual \(actualValue)"
                }
            }
        }
        if expected.routes != actual.routes { return "\(prefix) routes differ" }
        if expected.qsa != actual.qsa { return "\(prefix) QSA selections differ" }
        if expected.ple != actual.ple { return "\(prefix) PLE decision differs" }
        return nil
    }
}
