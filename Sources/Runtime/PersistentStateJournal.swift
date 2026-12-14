import Darwin
import Foundation
import Core
import Package

public enum PersistentStateJournalError: Error, Equatable, Sendable {
    case malformedRecord(String)
    case invalidMetadata(String)
    case inconsistentClusterCheckpoint(Core.Digest)
    case ambiguousClusterCheckpoint(position: Int)
    case serializedFileTooLarge(size: Int64, limit: Int)
    case ioFailure(path: String, operation: String, code: Int32)
}

public final class PersistentStateJournal {
    private struct DiskRecord: Codable, Equatable, Sendable {
        let checkpointID: Core.Digest
        let checkpoint: DistributedModelCheckpoint
    }

    private struct DiskContent: Codable, Equatable, Sendable {
        let formatVersion: Int
        let maxEntries: Int
        let maxTotalBytes: Int
        let evictedCount: Int
        let records: [DiskRecord]
    }

    private struct DiskEnvelope: Codable, Equatable, Sendable {
        let content: DiskContent
        let contentDigest: Core.Digest
    }

    private struct OpenDirectory {
        let descriptor: Int32
        let relativePath: String
        let path: String
    }

    private static let formatVersion = 1
    private static let contentDigestDomain = "ttdd.persistent-state-journal.content.v1"

    public let maxEntries: Int
    public let maxTotalBytes: Int
    public private(set) var evictedCount = 0

    let serializedByteLimit: Int
    var beforeLeafOperation: (() throws -> Void)?
    var directorySyncObserver: ((String) -> Void)?

    private let nodeRoot: URL
    private let relativePath: PackagePath
    private let fileURL: URL
    private var journal: BoundedStateJournal

    public init(
        nodeRoot: URL,
        relativePath: String = "state-journal/checkpoints.json",
        maxEntries: Int = 4,
        maxTotalBytes: Int = 512 * 1024 * 1024
    ) throws {
        self.nodeRoot = nodeRoot
        self.relativePath = try PackagePath(rawValue: relativePath)
        self.fileURL = nodeRoot.appendingPathComponent(relativePath, isDirectory: false)
        self.maxEntries = maxEntries
        self.maxTotalBytes = maxTotalBytes
        self.journal = try BoundedStateJournal(
            maxEntries: maxEntries, maxTotalBytes: maxTotalBytes
        )
        let doubled = maxTotalBytes.multipliedReportingOverflow(by: 2)
        let entryOverhead = maxEntries.multipliedReportingOverflow(by: 64 * 1024)
        let withEntries = doubled.partialValue.addingReportingOverflow(entryOverhead.partialValue)
        let withEnvelope = withEntries.partialValue.addingReportingOverflow(64 * 1024)
        guard !doubled.overflow, !entryOverhead.overflow,
            !withEntries.overflow, !withEnvelope.overflow
        else {
            throw PersistentStateJournalError.invalidMetadata("serialized byte limit overflow")
        }
        self.serializedByteLimit = withEnvelope.partialValue
        guard let directories = try openDirectories(createIfMissing: true) else {
            throw PackageError.invalidContainmentRoot(nodeRoot.path)
        }
        defer { Self.closeDirectories(directories) }
        guard let parent = directories.last else { throw PackageError.invalidContainmentRoot(nodeRoot.path) }
        _ = try validateLeaf(in: parent)
    }

    public var count: Int { journal.count }
    public var totalBytes: Int { journal.totalBytes }

    @discardableResult
    public func record(_ checkpoint: DistributedModelCheckpoint) throws -> BoundedStateJournalEntry {
        let candidate = try copyOfCurrentJournal()
        let entry = try candidate.record(checkpoint)
        let (nextEvictedCount, overflow) = evictedCount.addingReportingOverflow(candidate.evictedCount)
        guard !overflow else {
            throw PersistentStateJournalError.invalidMetadata("evictedCount overflow")
        }
        let content = DiskContent(
            formatVersion: Self.formatVersion,
            maxEntries: maxEntries,
            maxTotalBytes: maxTotalBytes,
            evictedCount: nextEvictedCount,
            records: try diskRecords(for: candidate)
        )
        let encoded = try encode(content)
        guard encoded.count <= serializedByteLimit else {
            throw PersistentStateJournalError.serializedFileTooLarge(
                size: Int64(encoded.count), limit: serializedByteLimit
            )
        }
        var didCommit = false
        do {
            try writeAtomically(encoded, didCommit: &didCommit)
        } catch {
            if didCommit {
                journal = candidate
                evictedCount = nextEvictedCount
            }
            throw error
        }
        journal = candidate
        evictedCount = nextEvictedCount
        return entry
    }

    @discardableResult
    public func restore() throws -> BoundedStateJournalEntry? {
        guard let envelope = try readEnvelope() else {
            journal = try BoundedStateJournal(maxEntries: maxEntries, maxTotalBytes: maxTotalBytes)
            evictedCount = 0
            return nil
        }
        let content = envelope.content
        let actualDigest = try contentDigest(for: content)
        guard actualDigest == envelope.contentDigest else {
            throw PersistentStateJournalError.malformedRecord(fileURL.path)
        }
        guard content.formatVersion == Self.formatVersion,
            content.maxEntries == maxEntries,
            content.maxTotalBytes == maxTotalBytes,
            content.evictedCount >= 0,
            content.records.count <= maxEntries
        else {
            throw PersistentStateJournalError.invalidMetadata(fileURL.path)
        }

        let candidate = try BoundedStateJournal(
            maxEntries: maxEntries, maxTotalBytes: maxTotalBytes
        )
        for record in content.records {
            let entry = try candidate.record(record.checkpoint)
            guard entry.checkpointID == record.checkpointID else {
                throw BoundedStateJournalError.checkpointIdentityMismatch(
                    expected: record.checkpointID, actual: entry.checkpointID
                )
            }
        }
        guard candidate.evictedCount == 0, candidate.count == content.records.count else {
            throw PersistentStateJournalError.invalidMetadata(fileURL.path)
        }
        journal = candidate
        evictedCount = content.evictedCount
        return journal.latest()
    }

    public func latest() -> BoundedStateJournalEntry? {
        journal.latest()
    }

    public func entry(forID id: Core.Digest) -> BoundedStateJournalEntry? {
        journal.entry(forID: id)
    }

    public func allIdentities() -> [Core.Digest] {
        journal.allIdentities()
    }

    public static func commonClusterCheckpointHandle(
        perRankSnapshots: [[DistributedModelCheckpoint]]
    ) throws -> Core.Digest? {
        var common: [Core.Digest: Int]?
        for snapshots in perRankSnapshots {
            var rank: [Core.Digest: (position: Int, checkpointID: Core.Digest)] = [:]
            for checkpoint in snapshots {
                let entry = try BoundedStateJournalEntry(checkpoint: checkpoint)
                guard let handle = checkpoint.clusterCheckpointID else { continue }
                let value = (position: checkpoint.nextPosition, checkpointID: entry.checkpointID)
                if let previous = rank[handle], previous != value {
                    throw PersistentStateJournalError.inconsistentClusterCheckpoint(handle)
                }
                rank[handle] = value
            }

            if var current = common {
                for (handle, position) in current {
                    guard let other = rank[handle] else {
                        current.removeValue(forKey: handle)
                        continue
                    }
                    guard other.position == position else {
                        throw PersistentStateJournalError.inconsistentClusterCheckpoint(handle)
                    }
                }
                common = current
            } else {
                common = rank.mapValues(\.position)
            }
            if common?.isEmpty == true { return nil }
        }

        guard let common, let highestPosition = common.values.max() else { return nil }
        let candidates = common.filter { $0.value == highestPosition }
        guard candidates.count == 1, let winner = candidates.first else {
            throw PersistentStateJournalError.ambiguousClusterCheckpoint(position: highestPosition)
        }
        return winner.key
    }

    private func copyOfCurrentJournal() throws -> BoundedStateJournal {
        let copy = try BoundedStateJournal(maxEntries: maxEntries, maxTotalBytes: maxTotalBytes)
        for id in journal.allIdentities() {
            guard let entry = journal.entry(forID: id) else {
                throw PersistentStateJournalError.invalidMetadata("missing in-memory checkpoint")
            }
            _ = try copy.record(entry.checkpoint)
        }
        return copy
    }

    private func diskRecords(for journal: BoundedStateJournal) throws -> [DiskRecord] {
        try journal.allIdentities().map { id in
            guard let entry = journal.entry(forID: id) else {
                throw PersistentStateJournalError.invalidMetadata("missing in-memory checkpoint")
            }
            return DiskRecord(checkpointID: entry.checkpointID, checkpoint: entry.checkpoint)
        }
    }

    private func encode(_ content: DiskContent) throws -> Data {
        try CanonicalJSON.encode(
            DiskEnvelope(content: content, contentDigest: try contentDigest(for: content))
        )
    }

    private func contentDigest(for content: DiskContent) throws -> Core.Digest {
        .sha256(
            domain: Self.contentDigestDomain,
            content: try CanonicalJSON.encode(content)
        )
    }

    private func readEnvelope() throws -> DiskEnvelope? {
        guard let directories = try openDirectories(createIfMissing: false) else { return nil }
        defer { Self.closeDirectories(directories) }
        guard let parent = directories.last else { throw PackageError.invalidContainmentRoot(nodeRoot.path) }
        guard try validateLeaf(in: parent) else { return nil }
        try beforeLeafOperation?()
        let data = try readData(in: parent)
        let envelope: DiskEnvelope
        do {
            envelope = try JSONDecoder().decode(DiskEnvelope.self, from: data)
        } catch {
            throw PersistentStateJournalError.malformedRecord(fileURL.path)
        }
        // The file is written as canonical JSON. Requiring the round trip to
        // reproduce it byte-for-byte is what makes the digest a check on the
        // bytes on disk: a corrupted *key* decodes to its default and would
        // otherwise re-encode to the same content and pass.
        guard let canonical = try? CanonicalJSON.encode(envelope), canonical == data else {
            throw PersistentStateJournalError.malformedRecord(fileURL.path)
        }
        return envelope
    }

    private func writeAtomically(_ data: Data, didCommit: inout Bool) throws {
        guard let directories = try openDirectories(createIfMissing: true) else {
            throw PackageError.invalidContainmentRoot(nodeRoot.path)
        }
        defer { Self.closeDirectories(directories) }
        guard let parent = directories.last else { throw PackageError.invalidContainmentRoot(nodeRoot.path) }
        _ = try validateLeaf(in: parent)
        try beforeLeafOperation?()

        let leaf = fileURL.lastPathComponent
        let temporaryName = ".\(leaf).\(UUID().uuidString).tmp"
        let temporaryPath = parent.path + "/" + temporaryName
        var descriptor = openat(
            parent.descriptor, temporaryName,
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode_t(0o600)
        )
        guard descriptor >= 0 else {
            throw PersistentStateJournalError.ioFailure(
                path: temporaryPath, operation: "openat", code: errno
            )
        }
        defer {
            if descriptor >= 0 { _ = close(descriptor) }
            if !didCommit { _ = unlinkat(parent.descriptor, temporaryName, 0) }
        }

        try writeAll(data, descriptor: descriptor, path: temporaryPath)
        guard fsync(descriptor) == 0 else {
            throw PersistentStateJournalError.ioFailure(
                path: temporaryPath, operation: "fsync", code: errno
            )
        }
        guard close(descriptor) == 0 else {
            let code = errno
            descriptor = -1
            throw PersistentStateJournalError.ioFailure(
                path: temporaryPath, operation: "close", code: code
            )
        }
        descriptor = -1
        guard renameat(parent.descriptor, temporaryName, parent.descriptor, leaf) == 0 else {
            throw PersistentStateJournalError.ioFailure(
                path: fileURL.path, operation: "renameat", code: errno
            )
        }
        didCommit = true
        for index in stride(from: directories.count - 1, through: 0, by: -1) {
            try syncDirectory(directories[index])
        }
    }

    private func openDirectories(createIfMissing: Bool) throws -> [OpenDirectory]? {
        let root = try Self.openRoot(nodeRoot)
        var directories = [root]
        let components = relativePath.rawValue.split(separator: "/").dropLast().map(String.init)
        var relativeComponents: [String] = []

        do {
            for component in components {
                guard let parent = directories.last else { throw PackageError.invalidContainmentRoot(nodeRoot.path) }
                relativeComponents.append(component)
                let relative = relativeComponents.joined(separator: "/")
                let path = parent.path + "/" + component
                do {
                    let descriptor = try Self.openDirectory(at: parent.descriptor, component: component, path: path)
                    directories.append(
                        OpenDirectory(
                            descriptor: descriptor, relativePath: relative, path: path
                        ))
                } catch PackageError.missingContainedFile {
                    guard createIfMissing else {
                        Self.closeDirectories(directories)
                        return nil
                    }
                    guard mkdirat(parent.descriptor, component, mode_t(0o700)) == 0 || errno == EEXIST else {
                        throw PersistentStateJournalError.ioFailure(
                            path: path, operation: "mkdirat", code: errno
                        )
                    }
                    let descriptor = try Self.openDirectory(at: parent.descriptor, component: component, path: path)
                    directories.append(
                        OpenDirectory(
                            descriptor: descriptor, relativePath: relative, path: path
                        ))
                }
            }
            return directories
        } catch {
            Self.closeDirectories(directories)
            throw error
        }
    }

    private static func openRoot(_ root: URL) throws -> OpenDirectory {
        guard let resolvedPointer = realpath(root.path, nil) else {
            throw PackageError.invalidContainmentRoot(root.path)
        }
        defer { free(resolvedPointer) }
        let resolved = String(cString: resolvedPointer)
        let descriptor = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw PackageError.invalidContainmentRoot(root.path)
        }
        var current = descriptor
        var currentPath = ""
        do {
            for component in resolved.split(separator: "/").map(String.init) {
                currentPath += "/" + component
                let next = try openDirectory(at: current, component: component, path: currentPath)
                _ = close(current)
                current = next
            }
            return OpenDirectory(descriptor: current, relativePath: ".", path: resolved)
        } catch {
            _ = close(current)
            throw PackageError.invalidContainmentRoot(root.path)
        }
    }

    private static func openDirectory(at parent: Int32, component: String, path: String) throws -> Int32 {
        let descriptor = openat(
            parent, component, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC
        )
        guard descriptor >= 0 else {
            let code = errno
            switch code {
            case ENOENT:
                throw PackageError.missingContainedFile(path)
            case ELOOP:
                throw PackageError.symlinkNotAllowed(path)
            case ENOTDIR:
                var st = stat()
                if fstatat(parent, component, &st, AT_SYMLINK_NOFOLLOW) == 0,
                    (st.st_mode & S_IFMT) == S_IFLNK
                {
                    throw PackageError.symlinkNotAllowed(path)
                }
                throw PackageError.invalidPath(path)
            default:
                throw PersistentStateJournalError.ioFailure(path: path, operation: "openat-directory", code: code)
            }
        }
        var st = stat()
        guard fstat(descriptor, &st) == 0 else {
            let code = errno
            _ = close(descriptor)
            throw PersistentStateJournalError.ioFailure(path: path, operation: "fstat-directory", code: code)
        }
        guard (st.st_mode & S_IFMT) == S_IFDIR else {
            _ = close(descriptor)
            throw PackageError.invalidPath(path)
        }
        return descriptor
    }

    private static func closeDirectories(_ directories: [OpenDirectory]) {
        for directory in directories { _ = close(directory.descriptor) }
    }

    private func validateLeaf(in parent: OpenDirectory) throws -> Bool {
        var st = stat()
        guard fstatat(parent.descriptor, fileURL.lastPathComponent, &st, AT_SYMLINK_NOFOLLOW) == 0 else {
            if errno == ENOENT { return false }
            throw PersistentStateJournalError.ioFailure(
                path: fileURL.path, operation: "fstatat", code: errno
            )
        }
        let fileType = st.st_mode & S_IFMT
        if fileType == S_IFLNK { throw PackageError.symlinkNotAllowed(fileURL.path) }
        guard fileType == S_IFREG else { throw PackageError.notRegularFile(fileURL.path) }
        return true
    }

    private func readData(in parent: OpenDirectory) throws -> Data {
        let descriptor = openat(
            parent.descriptor, fileURL.lastPathComponent, O_RDONLY | O_NOFOLLOW | O_CLOEXEC
        )
        guard descriptor >= 0 else {
            let code = errno
            if code == ELOOP { throw PackageError.symlinkNotAllowed(fileURL.path) }
            throw PersistentStateJournalError.ioFailure(
                path: fileURL.path, operation: "openat-read", code: code
            )
        }
        defer { _ = close(descriptor) }

        var st = stat()
        guard fstat(descriptor, &st) == 0 else {
            throw PersistentStateJournalError.ioFailure(
                path: fileURL.path, operation: "fstat-read", code: errno
            )
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw PackageError.notRegularFile(fileURL.path)
        }
        guard st.st_size >= 0, st.st_size <= Int64(serializedByteLimit) else {
            throw PersistentStateJournalError.serializedFileTooLarge(
                size: st.st_size, limit: serializedByteLimit
            )
        }

        var data = Data()
        data.reserveCapacity(Int(st.st_size))
        var buffer = [UInt8](repeating: 0, count: 64 * 1024)
        while true {
            let readCount = buffer.withUnsafeMutableBytes { bytes in
                Darwin.read(descriptor, bytes.baseAddress, bytes.count)
            }
            if readCount < 0, errno == EINTR { continue }
            guard readCount >= 0 else {
                throw PersistentStateJournalError.ioFailure(
                    path: fileURL.path, operation: "read", code: errno
                )
            }
            if readCount == 0 { return data }
            guard readCount <= serializedByteLimit - data.count else {
                throw PersistentStateJournalError.serializedFileTooLarge(
                    size: Int64(serializedByteLimit) + 1, limit: serializedByteLimit
                )
            }
            data.append(buffer, count: readCount)
        }
    }

    private func writeAll(_ data: Data, descriptor: Int32, path: String) throws {
        let code = data.withUnsafeBytes { bytes -> Int32? in
            guard let baseAddress = bytes.baseAddress else { return nil }
            var offset = 0
            while offset < bytes.count {
                let written = Darwin.write(
                    descriptor, baseAddress.advanced(by: offset), bytes.count - offset
                )
                if written > 0 {
                    offset += written
                } else if written < 0, errno == EINTR {
                    continue
                } else {
                    return errno
                }
            }
            return nil
        }
        if let code {
            throw PersistentStateJournalError.ioFailure(path: path, operation: "write", code: code)
        }
    }

    private func syncDirectory(_ directory: OpenDirectory) throws {
        directorySyncObserver?(directory.relativePath)
        guard fsync(directory.descriptor) == 0 else {
            throw PersistentStateJournalError.ioFailure(
                path: directory.path, operation: "fsync-directory", code: errno
            )
        }
    }
}
