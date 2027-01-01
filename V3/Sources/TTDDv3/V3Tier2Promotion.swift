import Foundation

/// Legacy plan-only `+128 MiB` Tier-2 POSIX to Dynamic-Tier-1 working-set
/// mapping kept for the V2-M5.5 qualification test. It is not referenced by
/// the V3 runtime path and performs no copy or allocation.
public enum V2Tier2Promotion {
    public static let workingSetBytes = 128 * 1024 * 1024
    public static let sliceBytes = V2Constants.hobbitSliceBytes
    public static let workingSetSliceCount = (workingSetBytes + sliceBytes - 1) / sliceBytes // 241
    public static let actualWorkingSetBytes = workingSetSliceCount * sliceBytes

    public enum Error: Swift.Error, Equatable, Sendable, CustomStringConvertible {
        case invalidWorkingSetSize(actual: Int, expected: Int)
        case insufficientTier1Slots(required: Int, available: Int)
        case invalidSourceSlot(Int)
        case invalidDestinationSlot(Int)
        case duplicateSlot(String)

        public var description: String {
            switch self {
            case .invalidWorkingSetSize(let actual, let expected):
                return "working set requires \(expected) slices, got \(actual)"
            case .insufficientTier1Slots(let required, let available):
                return "working set needs \(required) Tier-1 slots, only \(available) available"
            case .invalidSourceSlot(let slot): return "invalid Tier-2 source slot \(slot)"
            case .invalidDestinationSlot(let slot): return "invalid Tier-1 destination slot \(slot)"
            case .duplicateSlot(let kind): return "duplicate \(kind) slot in promotion plan"
            }
        }
    }

    public struct Copy: Equatable, Sendable {
        public let sourceTier2Slot: Int
        public let destinationTier1Slot: Int
        public let sourceOffset: UInt64
        public let destinationArenaOffset: UInt64
        public let byteCount: Int

        public var requiresPayloadVerification: Bool { true }
    }

    /// Maps exactly the 241 slices needed to cover a 128 MiB working set. Source
    /// and destination IDs may be noncontiguous, but each side must be unique.
    /// The caller must synchronize GPU use and verify every copied payload.
    public static func makeWorkingSet(
        sourceTier2Slots: [Int],
        destinationTier1Slots: [Int]
    ) throws -> [Copy] {
        guard sourceTier2Slots.count == workingSetSliceCount else {
            throw Error.invalidWorkingSetSize(actual: sourceTier2Slots.count, expected: workingSetSliceCount)
        }
        guard destinationTier1Slots.count >= workingSetSliceCount else {
            throw Error.insufficientTier1Slots(
                required: workingSetSliceCount, available: destinationTier1Slots.count)
        }
        guard Set(sourceTier2Slots).count == sourceTier2Slots.count else {
            throw Error.duplicateSlot("Tier-2 source")
        }
        guard Set(destinationTier1Slots.prefix(workingSetSliceCount)).count == workingSetSliceCount else {
            throw Error.duplicateSlot("Tier-1 destination")
        }
        for slot in sourceTier2Slots where !(0..<V2Constants.tier2PosixExpertSlots).contains(slot) {
            throw Error.invalidSourceSlot(slot)
        }
        for slot in destinationTier1Slots.prefix(workingSetSliceCount)
        where !(0..<V2Constants.dynamicTier1HobbitSlots).contains(slot) {
            throw Error.invalidDestinationSlot(slot)
        }

        return sourceTier2Slots.enumerated().map { index, source in
            let destination = destinationTier1Slots[index]
            return Copy(
                sourceTier2Slot: source,
                destinationTier1Slot: destination,
                sourceOffset: UInt64(source * sliceBytes),
                destinationArenaOffset: UInt64(V2MemoryArena.dynamicTier1ArenaOffset(destination)),
                byteCount: sliceBytes
            )
        }
    }
}
