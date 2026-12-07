import Foundation

public enum InlineReceiveResult: Equatable, Sendable {
    case enqueued
    case duplicate
    case outOfOrder
    case queueFull
}

public struct InlineReceiveQueue: Sendable {
    public static let defaultCapacity = 32
    private static let duplicateHistoryCount = 32
    private let capacity: Int
    private var frames: [SwiftL2Frame] = []
    private var recentIDs: [UInt32] = []

    public init(capacity: Int = InlineReceiveQueue.defaultCapacity) {
        precondition(capacity > 0)
        self.capacity = capacity
    }

    public var count: Int { frames.count }
    public private(set) var lastCompletedID: UInt32 = 0

    public static func isNext(lastCompletedID: UInt32, candidateID: UInt32) -> Bool {
        var expected = lastCompletedID &+ 1
        if expected == 0 { expected = 1 }
        return candidateID != 0 && candidateID == expected
    }

    public mutating func enqueue(_ frame: SwiftL2Frame) -> InlineReceiveResult {
        if frame.transferID == lastCompletedID || recentIDs.contains(frame.transferID) {
            return .duplicate
        }
        guard Self.isNext(lastCompletedID: lastCompletedID, candidateID: frame.transferID) else {
            return .outOfOrder
        }
        guard frames.count < capacity else { return .queueFull }
        frames.append(frame)
        lastCompletedID = frame.transferID
        recentIDs.append(frame.transferID)
        if recentIDs.count > Self.duplicateHistoryCount {
            recentIDs.removeFirst(recentIDs.count - Self.duplicateHistoryCount)
        }
        return .enqueued
    }

    public mutating func dequeue() -> SwiftL2Frame? {
        frames.isEmpty ? nil : frames.removeFirst()
    }
}
