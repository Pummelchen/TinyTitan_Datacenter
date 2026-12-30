import Foundation
import Core

/// Plan V3 4-way group-64 tensor-sliced expert geometry (`192/192/128/128` rotated).
///
/// Every routed and shared SwiGLU expert has `intermediateWidth = 640` (`10` quantization groups of `64`).
/// Splitting those 10 groups as `3, 3, 2, 2` (`192, 192, 128, 128` channels) rotated by `(layer + expert) % 4`
/// (and `layer % 4` for shared experts) cuts strictly on existing group-64 boundaries with zero re-quantization,
/// exact 1/4 total byte balance per node, and 16 KiB-aligned SSD records (`544 KiB` / `816 KiB`).
public struct ExpertSlice: Equatable, Hashable, Sendable, Codable {
    public let rank: Rank
    public let channelStart: UInt16
    public let channelCount: UInt16
    public let alignedRecordBytes: UInt64

    public var channelRange: Range<UInt16> {
        channelStart..<(channelStart + channelCount)
    }

    public var groupCount: UInt16 {
        channelCount / SlicedExpertLayout.quantGroupSize
    }
}

public struct SlicedExpertLayout: Sendable {
    public static let layerCount: UInt8 = 48
    public static let expertsPerLayer: UInt16 = 512
    public static let intermediateWidth: UInt16 = 640
    public static let quantGroupSize: UInt16 = 64
    public static let totalGroups: UInt16 = 10

    /// Exact 16 KiB-aligned 4-bit group-64 SwiGLU slice record sizes (`gate + up + down`, K=2560).
    /// - 128 channels: `3 * 128 * 2560 * 0.5625 = 552,960 B` → `557,056 B` (`544 KiB`, 34 × 16 KiB)
    /// - 192 channels: `3 * 192 * 2560 * 0.5625 = 829,440 B` → `835,584 B` (`816 KiB`, 51 × 16 KiB)
    public static let aligned128ChannelBytes: UInt64 = 557_056
    public static let aligned192ChannelBytes: UInt64 = 835_584

    public init() {}

    /// Returns `true` when `rank` owns a `192`-channel (`816 KiB`) slice for `(layer, expert)`,
    /// and `false` when `rank` owns a `128`-channel (`544 KiB`) slice.
    @inline(__always)
    public static func isWideRoutedSlice(layer: UInt8, expert: UInt16, rank: Rank) -> Bool {
        let rot = UInt8((UInt32(layer) &+ UInt32(expert)) & 3)
        let r = rank.rawValue
        return r == rot || r == ((rot &+ 1) & 3)
    }

    /// Computes exact `(narrowCapacity, wideCapacity)` (`128`-ch `544 KiB` + `192`-ch `816 KiB`)
    /// fitting inside the exact same Metal RAM byte budget as `uniformCapacity * wideStrideBytes`
    /// (`uniformCapacity * 816 KiB = narrow * 544 KiB + wide * 816 KiB` -> `1.20x` total slots!).
    /// Example: `uniformCapacity = 3,800` (`3,026.56 MiB`) -> `(2,280, 2,280) = 4,560` slots (`3,026.56 MiB`).
    public static func dualPoolCapacities(
        forUniformBudgetSlots uniformCapacity: Int,
        narrowStrideBytes: Int = Int(aligned128ChannelBytes),
        wideStrideBytes: Int = Int(aligned192ChannelBytes)
    ) -> (narrow: Int, wide: Int) {
        guard uniformCapacity >= 2, narrowStrideBytes > 0, wideStrideBytes >= narrowStrideBytes else {
            return (narrow: max(0, uniformCapacity / 2), wide: max(0, uniformCapacity - uniformCapacity / 2))
        }
        let budgetBytes = Int64(uniformCapacity) * Int64(wideStrideBytes)
        let pairBytes = Int64(narrowStrideBytes) + Int64(wideStrideBytes)
        let pairs = Int(budgetBytes / pairBytes)
        let remBytes = budgetBytes - Int64(pairs) * pairBytes
        let extraWide = remBytes >= Int64(wideStrideBytes) ? 1 : 0
        let extraNarrow = (extraWide == 0 && remBytes >= Int64(narrowStrideBytes)) ? 1 : 0
        return (narrow: max(1, pairs + extraNarrow), wide: max(1, pairs + extraWide))
    }

    /// Returns the 4 disjoint, contiguous slices (ordered by rank `0..3`) for a routed expert.
    public func routedSlices(layer: UInt8, expert: UInt16) throws -> [ExpertSlice] {
        guard layer < Self.layerCount else { throw PackageError.invalidLayer(layer) }
        guard expert < Self.expertsPerLayer else { throw PackageError.invalidExpert(expert) }
        let rotation = UInt8((UInt32(layer) + UInt32(expert)) & 3)
        return makeSlices(rotation: rotation)
    }

    /// Returns the slice owned by `rank` for a routed expert.
    public func routedSlice(layer: UInt8, expert: UInt16, rank: Rank) throws -> ExpertSlice {
        try routedSlices(layer: layer, expert: expert)[Int(rank.rawValue)]
    }

    /// Returns the 4 disjoint, contiguous slices (ordered by rank `0..3`) for a layer's shared expert.
    public func sharedSlices(layer: UInt8) throws -> [ExpertSlice] {
        guard layer < Self.layerCount else { throw PackageError.invalidLayer(layer) }
        return makeSlices(rotation: layer & 3)
    }

    /// Returns the slice owned by `rank` for a layer's shared expert.
    public func sharedSlice(layer: UInt8, rank: Rank) throws -> ExpertSlice {
        try sharedSlices(layer: layer)[Int(rank.rawValue)]
    }

    private func makeSlices(rotation: UInt8) -> [ExpertSlice] {
        let wideA = rotation
        let wideB = (rotation + 1) & 3
        var offset: UInt16 = 0
        var slices: [ExpertSlice] = []
        slices.reserveCapacity(4)
        for rank in Rank.allCases {
            let rawRank = rank.rawValue
            let isWide = rawRank == wideA || rawRank == wideB
            let count: UInt16 = isWide ? 192 : 128
            let bytes = isWide ? Self.aligned192ChannelBytes : Self.aligned128ChannelBytes
            slices.append(
                ExpertSlice(
                    rank: rank,
                    channelStart: offset,
                    channelCount: count,
                    alignedRecordBytes: bytes
                ))
            offset += count
        }
        return slices
    }
}

/// Configuration for partitioning the per-rank uncompressed Q4 expert cache and `expertSlab`
/// into exact narrow (`128`-ch, `544 KiB`) and wide (`192`-ch, `816 KiB`) pools with zero padding waste.
public struct DualPoolCacheConfiguration: Equatable, Codable, Sendable {
    public let narrowCapacity: Int
    public let wideCapacity: Int

    public var totalCapacity: Int {
        narrowCapacity + wideCapacity
    }

    public init(narrowCapacity: Int, wideCapacity: Int) {
        precondition(narrowCapacity > 0 && wideCapacity > 0, "Dual-pool capacities must be positive")
        self.narrowCapacity = narrowCapacity
        self.wideCapacity = wideCapacity
    }

    /// Converts a uniform `816 KiB`-slot budget (`uniformBudgetSlots * wideStrideBytes`) into exact
    /// `(narrowCapacity, wideCapacity)` fitting inside the exact same Metal RAM byte budget (`1.20x` slots).
    public static func forUniformBudgetSlots(
        _ uniformBudgetSlots: Int,
        narrowStrideBytes: Int = Int(SlicedExpertLayout.aligned128ChannelBytes),
        wideStrideBytes: Int = Int(SlicedExpertLayout.aligned192ChannelBytes)
    ) -> DualPoolCacheConfiguration {
        let caps = SlicedExpertLayout.dualPoolCapacities(
            forUniformBudgetSlots: uniformBudgetSlots,
            narrowStrideBytes: narrowStrideBytes,
            wideStrideBytes: wideStrideBytes
        )
        return DualPoolCacheConfiguration(
            narrowCapacity: max(1, caps.narrow),
            wideCapacity: max(1, caps.wide)
        )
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
        guard head < headCount else { throw PackageError.invalidPLEHead(head) }
        return Rank.allCases[Int(head / headsPerRank)]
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
        kvHead == 0 ? .zero : .two
    }

    public var physicalReplicas: [Rank] {
        [kvHead == 0 ? .one : .three]
    }

    public var physicalRanks: [Rank] {
        [authoritativeOwner] + physicalReplicas
    }

    public var consumers: [Rank] {
        physicalRanks
    }

    public init(kvHead: UInt8) throws {
        guard kvHead < 2 else { throw PackageError.invalidQSAHead(kvHead) }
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
        guard queryHead < 24 else { throw PackageError.invalidQSAHead(queryHead) }
        return try QSAKVAssignment(kvHead: queryHead < 12 ? 0 : 1)
    }
}

/// One routed top-k slot in Plan V3. All 4 ranks evaluate their local `SlicedExpertLayout` slice
/// for every selected expert and combine via a single `10 KiB` bidirectional 2-hop all-reduce.
public struct RouteSlot: Codable, Equatable, Sendable {
    public let originalTopKSlot: UInt16
    public let expertID: UInt16

    public init(originalTopKSlot: UInt16, expertID: UInt16) {
        self.originalTopKSlot = originalTopKSlot
        self.expertID = expertID
    }
}

public struct RoutePlan: Equatable, Sendable {
    public let layer: UInt8
    public let slots: [RouteSlot]

    public init(layer: UInt8, expertIDs: [UInt16]) throws {
        guard layer < SlicedExpertLayout.layerCount else { throw PackageError.invalidLayer(layer) }
        guard !expertIDs.isEmpty else { throw PackageError.invalidRoutePlan }
        var seen = Set<UInt16>()
        seen.reserveCapacity(expertIDs.count)
        var slots: [RouteSlot] = []
        slots.reserveCapacity(expertIDs.count)
        for (index, expert) in expertIDs.enumerated() {
            guard expert < SlicedExpertLayout.expertsPerLayer else {
                throw PackageError.invalidExpert(expert)
            }
            guard seen.insert(expert).inserted else {
                throw PackageError.duplicateRouteExpert(expert)
            }
            guard let slot = UInt16(exactly: index) else { throw PackageError.invalidRoutePlan }
            slots.append(RouteSlot(originalTopKSlot: slot, expertID: expert))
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
        guard expected.slots == slots else { throw PackageError.invalidRoutePlan }
        self = expected
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(layer, forKey: .layer)
        try container.encode(slots, forKey: .slots)
    }
}
