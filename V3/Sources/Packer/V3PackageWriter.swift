import Darwin
import Foundation
import Core
import Package

final class V3PackageWriter {
    let root: URL
    private var handles: [String: Int32] = [:]
    private var offsets: [String: UInt64] = [:]
    private(set) var placements: [TensorPlacement] = []

    init(root: URL) throws {
        self.root = root
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("payloads"),
            withIntermediateDirectories: true
        )
    }

    deinit {
        for handle in handles.values { close(handle) }
    }

    func closeFiles() throws {
        var failed = false
        for handle in handles.values where close(handle) != 0 { failed = true }
        handles.removeAll()
        if failed { throw V3PackerError.ioFailed("Failed to close staged payload") }
    }

    func write(
        _ data: Data,
        tensor: String,
        shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)?,
        logicalDimension: Int = 0,
        payloadPath: String,
        owner: Rank,
        replicas: [Rank] = [],
        consumers: [Rank] = V3PackageWriter.allRanks
    ) throws {
        let range = try append(data, payloadPath: payloadPath)
        placements.append(
            try TensorPlacement(
                tensor: TensorID(rawValue: tensor),
                shape: TensorShape(dimensions: shape),
                logicalRange: logicalRange.map { try ByteRange(offset: $0.offset, length: $0.length) },
                logicalDimension: logicalDimension,
                payloadPath: PackagePath(rawValue: payloadPath),
                payloadRange: range,
                authoritativeOwner: owner,
                physicalReplicas: replicas,
                consumers: consumers
            ))
    }

    func copy(
        source: URL,
        sourceOffset: UInt64,
        byteCount: UInt64,
        tensor: String,
        shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)? = nil,
        payloadPath: String,
        owner: Rank,
        replicas: [Rank] = []
    ) throws {
        let range = try reserve(byteCount: byteCount, payloadPath: payloadPath)
        let sourceFD = open(source.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard sourceFD >= 0 else { throw V3PackerError.ioFailed("Cannot open \(source.path)") }
        defer { close(sourceFD) }
        var sourceStat = stat()
        guard fstat(sourceFD, &sourceStat) == 0,
            (sourceStat.st_mode & S_IFMT) == S_IFREG,
            sourceStat.st_size >= 0
        else {
            throw V3PackerError.ioFailed("Source is not a regular file: \(source.path)")
        }
        guard let destinationFD = handles[payloadPath] else {
            throw V3PackerError.ioFailed("Missing staged payload descriptor")
        }
        var buffer = [UInt8](repeating: 0, count: Int(min(byteCount, 4 * 1024 * 1024)))
        var moved: UInt64 = 0
        while moved < byteCount {
            let requested = Int(min(UInt64(buffer.count), byteCount - moved))
            let count = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                while true {
                    let result = pread(sourceFD, base, requested, off_t(sourceOffset + moved))
                    if result < 0, errno == EINTR { continue }
                    return result
                }
            }
            guard count > 0 else { throw V3PackerError.ioFailed("Short source read for \(tensor)") }
            try writeBytes(buffer, count: count, to: destinationFD)
            moved += UInt64(count)
        }
        if range.length > byteCount {
            try writeBytes(
                [UInt8](repeating: 0, count: Int(range.length - byteCount)), count: Int(range.length - byteCount), to: destinationFD)
        }
        placements.append(
            try TensorPlacement(
                tensor: TensorID(rawValue: tensor),
                shape: TensorShape(dimensions: shape),
                logicalRange: try logicalRange.map { try ByteRange(offset: $0.offset, length: $0.length) },
                payloadPath: PackagePath(rawValue: payloadPath),
                payloadRange: range,
                authoritativeOwner: owner,
                physicalReplicas: replicas,
                consumers: Self.allRanks
            ))
    }

    private func append(_ data: Data, payloadPath: String) throws -> ByteRange {
        let range = try reserve(byteCount: UInt64(data.count), payloadPath: payloadPath)
        guard let handle = handles[payloadPath] else { throw V3PackerError.ioFailed("Missing payload descriptor") }
        try writeBytes(data, to: handle)
        if range.length > UInt64(data.count) {
            try writeBytes(Data(count: Int(range.length) - data.count), to: handle)
        }
        return range
    }

    private func reserve(byteCount: UInt64, payloadPath: String) throws -> ByteRange {
        guard byteCount > 0 else { throw V3PackerError.ioFailed("Cannot write empty payload record") }
        if handles[payloadPath] == nil {
            let pkgPath: PackagePath
            do {
                pkgPath = try PackagePath(rawValue: payloadPath)
            } catch {
                throw V3PackerError.ioFailed("Invalid payload path \(payloadPath): \(error)")
            }
            let url = try PathContainment.resolveContainedOutputFile(
                root.appendingPathComponent(pkgPath.rawValue), under: root
            )
            let handle = open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard handle >= 0 else { throw V3PackerError.ioFailed("Cannot create \(url.path)") }
            handles[payloadPath] = handle
            offsets[payloadPath] = 0
        }
        let offset = offsets[payloadPath] ?? 0
        let (withPadding, overflow) = byteCount.addingReportingOverflow(16_383)
        guard !overflow else { throw V3PackerError.ioFailed("Payload size overflow") }
        let length = withPadding / 16_384 * 16_384
        let (nextOffset, offsetOverflow) = offset.addingReportingOverflow(length)
        guard !offsetOverflow else { throw V3PackerError.ioFailed("Payload offset overflow") }
        offsets[payloadPath] = nextOffset
        return try ByteRange(offset: offset, length: length)
    }

    private func writeBytes(_ data: Data, to handle: Int32) throws {
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            try writeBytes(base, count: raw.count, to: handle)
        }
    }

    private func writeBytes(_ bytes: [UInt8], count: Int, to handle: Int32) throws {
        try bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            try writeBytes(base, count: count, to: handle)
        }
    }

    private func writeBytes(_ base: UnsafeRawPointer, count: Int, to handle: Int32) throws {
        var moved = 0
        while moved < count {
            let requestSize = min(count - moved, 4 * 1024 * 1024)
            let written = Darwin.write(handle, base.advanced(by: moved), requestSize)
            if written < 0, errno == EINTR { continue }
            guard written > 0 else { throw V3PackerError.ioFailed("Payload write failed: \(errno)") }
            moved += written
        }
    }

    static let allRanks = Rank.allCases
}
