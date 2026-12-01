import Foundation
import CryptoKit
import Core

public enum BoundedStateJournalError: Error, Equatable, Sendable {
    case invalidLimits(maxEntries: Int, maxTotalBytes: Int)
    case entryExceedsByteBudget(entryBytes: Int, maxTotalBytes: Int)
    case checkpointIdentityMismatch(expected: Core.Digest, actual: Core.Digest)
}

/// A single immutable checkpoint entry with a cryptographically bound identity.
public struct BoundedStateJournalEntry: Equatable, Sendable {
    public let checkpointID: Core.Digest
    public let checkpoint: DistributedModelCheckpoint
    public let byteSize: Int

    public init(checkpoint: DistributedModelCheckpoint) throws {
        self.checkpoint = checkpoint
        self.byteSize = Self.estimatedByteSize(of: checkpoint)
        self.checkpointID = try Self.computeIdentity(for: checkpoint)
    }

    public static func estimatedByteSize(of checkpoint: DistributedModelCheckpoint) -> Int {
        checkpoint.backendState.count
            + checkpoint.layerExecutorState.count
            + checkpoint.residual.count * MemoryLayout<Float16>.stride
            + 256
    }

    public static func computeIdentity(for checkpoint: DistributedModelCheckpoint) throws -> Core.Digest {
        var hasher = SHA256()
        hasher.update(data: Data("ttdd.checkpoint.v1\0".utf8))
        if let rank = checkpoint.backendDescriptor.rank {
            hasher.update(data: Data([rank]))
        }
        if let cluster = checkpoint.backendDescriptor.clusterIdentity {
            hasher.update(data: Data(cluster.utf8))
        }
        hasher.update(data: Data([0]))
        if let model = checkpoint.backendDescriptor.modelIdentity {
            hasher.update(data: Data(model.utf8))
        }
        hasher.update(data: Data([0]))
        if let pkg = checkpoint.backendDescriptor.packageIdentity {
            hasher.update(data: Data(pkg.utf8))
        }
        hasher.update(data: Data([0]))
        var posLE = Int64(checkpoint.nextPosition).littleEndian
        withUnsafeBytes(of: &posLE) { hasher.update(bufferPointer: $0) }
        var tokLE = Int64(checkpoint.lastOutputToken ?? -1).littleEndian
        withUnsafeBytes(of: &tokLE) { hasher.update(bufferPointer: $0) }
        hasher.update(data: Data(checkpoint.phase.rawValue.utf8))
        hasher.update(data: checkpoint.backendState)
        hasher.update(data: checkpoint.layerExecutorState)
        checkpoint.residual.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        let bytes = Data(hasher.finalize())
        return try Core.Digest(bytes: bytes)
    }

    public func verifyIdentity() throws {
        let recomputed = try Self.computeIdentity(for: checkpoint)
        guard recomputed == checkpointID else {
            throw BoundedStateJournalError.checkpointIdentityMismatch(
                expected: checkpointID, actual: recomputed
            )
        }
    }
}

/// Bounded in-memory checkpoint journal that enforces strict entry-count and byte budgets
/// while preserving deterministic checkpoint identities.
public final class BoundedStateJournal {
    public let maxEntries: Int
    public let maxTotalBytes: Int
    private var entries: [BoundedStateJournalEntry] = []
    public private(set) var totalBytes: Int = 0
    public private(set) var evictedCount: Int = 0

    public init(maxEntries: Int = 4, maxTotalBytes: Int = 512 * 1024 * 1024) throws {
        guard maxEntries > 0, maxTotalBytes > 0 else {
            throw BoundedStateJournalError.invalidLimits(
                maxEntries: maxEntries, maxTotalBytes: maxTotalBytes
            )
        }
        self.maxEntries = maxEntries
        self.maxTotalBytes = maxTotalBytes
    }

    public var count: Int { entries.count }

    @discardableResult
    public func record(_ checkpoint: DistributedModelCheckpoint) throws -> BoundedStateJournalEntry {
        let entry = try BoundedStateJournalEntry(checkpoint: checkpoint)
        guard entry.byteSize <= maxTotalBytes else {
            throw BoundedStateJournalError.entryExceedsByteBudget(
                entryBytes: entry.byteSize, maxTotalBytes: maxTotalBytes
            )
        }
        while !entries.isEmpty && (entries.count >= maxEntries || totalBytes + entry.byteSize > maxTotalBytes) {
            let removed = entries.removeFirst()
            totalBytes -= removed.byteSize
            evictedCount += 1
        }
        entries.append(entry)
        totalBytes += entry.byteSize
        return entry
    }

    public func latest() -> BoundedStateJournalEntry? {
        entries.last
    }

    public func entry(forID id: Core.Digest) -> BoundedStateJournalEntry? {
        entries.first(where: { $0.checkpointID == id })
    }

    public func allIdentities() -> [Core.Digest] {
        entries.map(\.checkpointID)
    }
}
