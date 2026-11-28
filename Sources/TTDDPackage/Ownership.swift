import Foundation
import TTDDCore

public struct ExpertOwnership: Sendable {
    public static let layerCount: UInt8 = 48
    public static let expertsPerLayer: UInt16 = 512
    public static let expertsPerRank: UInt16 = 128

    public init() {}

    public func authoritativeRange(for rank: Rank) throws -> Range<UInt16> {
        let lowerBound = UInt16(rank.rawValue) * Self.expertsPerRank
        return lowerBound..<(lowerBound + Self.expertsPerRank)
    }

    public func owner(layer: UInt8, expert: UInt16) throws -> Rank {
        guard layer < Self.layerCount else { throw TTDDPackageError.invalidLayer(layer) }
        guard expert < Self.expertsPerLayer else { throw TTDDPackageError.invalidExpert(expert) }
        return Rank(rawValue: UInt8(expert / Self.expertsPerRank))!
    }
}

public enum PLEAssignment {
    public static let headCount: UInt8 = 16
    public static let headsPerRank: UInt8 = 4

    public static func heads(for rank: Rank) throws -> Range<UInt8> {
        let lowerBound = rank.rawValue * headsPerRank
        return lowerBound..<(lowerBound + headsPerRank)
    }

    public static func owner(ofHead head: UInt8) throws -> Rank {
        guard head < headCount else { throw TTDDPackageError.invalidPLEHead(head) }
        return Rank(rawValue: head / headsPerRank)!
    }
}

public struct QSAKVAssignment: Equatable, Sendable {
    public let kvHead: UInt8

    public var queryHeadStart: UInt8 {
        kvHead == 0 ? 0 : 12
    }

    public var queryHeadEnd: UInt8 {
        kvHead == 0 ? 11 : 23
    }

    public var authoritativeOwner: Rank {
        Rank(rawValue: kvHead == 0 ? 0 : 2)!
    }

    public var physicalReplicas: [Rank] {
        [Rank(rawValue: kvHead == 0 ? 1 : 3)!]
    }

    public var physicalRanks: [Rank] {
        [authoritativeOwner] + physicalReplicas
    }

    public var consumers: [Rank] {
        physicalRanks
    }

    public init(kvHead: UInt8) throws {
        guard kvHead < 2 else { throw TTDDPackageError.invalidQSAHead(kvHead) }
        self.kvHead = kvHead
    }
}

extension QSAKVAssignment: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        try self.init(kvHead: container.decode(UInt8.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(kvHead)
    }
}

public enum QSAPlacement {
    public static func assignment(forKVHead kvHead: UInt8) throws -> QSAKVAssignment {
        try QSAKVAssignment(kvHead: kvHead)
    }

    public static func assignment(forQueryHead queryHead: UInt8) throws -> QSAKVAssignment {
        guard queryHead < 24 else { throw TTDDPackageError.invalidQSAHead(queryHead) }
        return try QSAKVAssignment(kvHead: queryHead < 12 ? 0 : 1)
    }
}

public struct RouteSlot: Codable, Equatable, Sendable {
    public let originalTopKSlot: UInt16
    public let expertID: UInt16
    public let authoritativeRank: Rank

    public init(originalTopKSlot: UInt16, expertID: UInt16, authoritativeRank: Rank) {
        self.originalTopKSlot = originalTopKSlot
        self.expertID = expertID
        self.authoritativeRank = authoritativeRank
    }
}

public struct RoutePlan: Equatable, Sendable {
    public let layer: UInt8
    public let slots: [RouteSlot]

    public init(layer: UInt8, expertIDs: [UInt16]) throws {
        guard layer < ExpertOwnership.layerCount else { throw TTDDPackageError.invalidLayer(layer) }
        let ownership = ExpertOwnership()
        var slots: [RouteSlot] = []
        slots.reserveCapacity(expertIDs.count)
        for (index, expert) in expertIDs.enumerated() {
            guard let slot = UInt16(exactly: index) else { throw TTDDPackageError.invalidRoutePlan }
            slots.append(try RouteSlot(
                originalTopKSlot: slot,
                expertID: expert,
                authoritativeRank: ownership.owner(layer: layer, expert: expert)
            ))
        }
        self.layer = layer
        self.slots = slots
    }
}

extension RoutePlan: Codable {
    private enum CodingKeys: String, CodingKey {
        case layer
        case slots
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let layer = try container.decode(UInt8.self, forKey: .layer)
        let slots = try container.decode([RouteSlot].self, forKey: .slots)
        let expected = try RoutePlan(layer: layer, expertIDs: slots.map(\.expertID))
        guard expected.slots == slots else { throw TTDDPackageError.invalidRoutePlan }
        self = expected
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(layer, forKey: .layer)
        try container.encode(slots, forKey: .slots)
    }
}
