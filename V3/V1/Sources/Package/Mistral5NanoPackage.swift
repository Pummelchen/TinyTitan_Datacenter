import Core
import CryptoKit
import Darwin
import Foundation

public enum Mistral5NanoPackageError: Error, Equatable, Sendable, CustomStringConvertible {
    case directoryNotFound(String)
    case invalidManifest(String)
    case invalidNodeIdentity(String)
    case invalidGeometry(String)
    case invalidFile(String)
    case invalidRange(String)
    case overlappingRange(String)
    case duplicateTensor(String)
    case invalidTensor(String)
    case unsupportedDtype(String)
    case shortRead(String)

    public var description: String {
        switch self {
        case .directoryNotFound(let path):
            return "Mistral package directory not found: \(path)"
        case .invalidManifest(let message):
            return "invalid Mistral package manifest: \(message)"
        case .invalidNodeIdentity(let message):
            return "invalid Mistral node identity: \(message)"
        case .invalidGeometry(let message):
            return "invalid Mistral geometry: \(message)"
        case .invalidFile(let message):
            return "invalid Mistral package file: \(message)"
        case .invalidRange(let message):
            return "invalid Mistral byte range: \(message)"
        case .overlappingRange(let message):
            return "overlapping Mistral byte ranges: \(message)"
        case .duplicateTensor(let name):
            return "duplicate Mistral tensor shard: \(name)"
        case .invalidTensor(let message):
            return "invalid Mistral tensor shard: \(message)"
        case .unsupportedDtype(let dtype):
            return "unsupported Mistral output dtype: \(dtype)"
        case .shortRead(let message):
            return "short Mistral read: \(message)"
        }
    }
}

public enum Mistral5NanoLayout {
    public static let format = "ttdd.mistral5nano.split"
    public static let nodeFormat = "ttdd.mistral5nano.node"
    public static let version = 1
    public static let modelName = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    public static let nodeNames = ["node1", "node2", "node3", "node4"]
    public static let blockCount = 40
    public static let routedExpertBlockCount = 28
    public static let expertCount = 512
    public static let expertIntermediateWidth = 4096
    public static let localExpertWidth = 1024
    public static let expertGroupSize = 32
    public static let expertRecordBytes: UInt64 = 835_584
    public static let expertW1Bytes: UInt64 = 417_792
    public static let expertW2Bytes: UInt64 = 417_792
}

public struct Mistral5NanoFileRecord: Decodable, Equatable, Sendable {
    public let path: String
    public let size: UInt64
    public let sha256: String?

    public init(path: String, size: UInt64, sha256: String? = nil) {
        self.path = path
        self.size = size
        self.sha256 = sha256
    }
}

public struct Mistral5NanoQuantization: Decodable, Equatable, Sendable {
    public let groupSize: Int
    public let scale: String
    public let weight: String
}

public struct Mistral5NanoExpertBlock: Decodable, Equatable, Sendable {
    public let block: Int
    public let file: String
    public let index: Int
    public let kind: String
    public let offset: UInt64
    public let rawSublayer: Int
    public let recordBytes: UInt64
    public let recordCount: Int
}

public struct Mistral5NanoExpertLayout: Decodable, Equatable, Sendable {
    public let blockSize: Int
    public let channelsPerRank: Int
    public let expertsPerBlock: Int
    public let intermediateSize: Int
    public let layout: String
    public let mtpBlocks: [Mistral5NanoExpertBlock]
    public let recordBytes: UInt64
    public let routedBlocks: [Mistral5NanoExpertBlock]
    public let w1Bytes: UInt64
    public let w2Bytes: UInt64
}

public struct Mistral5NanoBlock: Decodable, Equatable, Sendable {
    public let block: Int
    public let mixer: String
    public let ffn: String
    public let sublayers: [Int]
}

public struct Mistral5NanoArchitecture: Decodable, Equatable, Sendable {
    public let blockCount: Int
    public let blocks: [Mistral5NanoBlock]
}

public struct Mistral5NanoSkipped: Decodable, Equatable, Sendable {
    public let mtp: Bool?
    public let vision: Bool?
}

public struct Mistral5NanoClusterManifest: Decodable, Equatable, Sendable {
    public let format: String
    public let version: Int
    public let model: String
    public let profile: String
    public let nodes: [String]
    public let ranks: Int
    public let nodeManifests: [String: String]
    public let expertLayout: Mistral5NanoExpertLayout
    public let architecture: Mistral5NanoArchitecture
    public let skipped: Mistral5NanoSkipped?
}

public struct Mistral5NanoTensorShard: Decodable, Equatable, Sendable {
    public let block: Int?
    public let component: String
    public let file: String
    public let layout: String
    public let length: UInt64
    public let name: String
    public let node: String
    public let offset: UInt64
    public let outputDtype: String
    public let quant: Mistral5NanoQuantization?
    public let rank: Int
    public let replicated: Bool
    public let shape: [Int]
    public let sourceDtype: String
    public let sourceName: String
    public let sourceRange: [Int]?
    public let sourceShape: [Int]
    public let splitDim: Int?
}

public struct Mistral5NanoNodeManifest: Decodable, Equatable, Sendable {
    public let format: String
    public let version: Int
    public let node: String
    public let rank: Int
    public let model: String
    public let profile: String
    public let tensorShards: [Mistral5NanoTensorShard]
    public let expertBlocks: [Mistral5NanoExpertBlock]
    public let mtpExpertBlocks: [Mistral5NanoExpertBlock]
    public let files: [Mistral5NanoFileRecord]
}

public enum Mistral5NanoExpertKind: String, Sendable {
    case routed
    case mtp
}

private final class MappedRegionOwner: @unchecked Sendable {
    let pointer: UnsafeMutableRawPointer
    let length: Int

    init(pointer: UnsafeMutableRawPointer, length: Int) {
        self.pointer = pointer
        self.length = length
    }

    deinit {
        munmap(pointer, length)
    }
}

private final class Mistral5NanoExpertFileReader: @unchecked Sendable {
    private struct BufferEntry {
        let pointer: UnsafeMutableRawPointer
        let capacity: Int
    }

    private let lock = NSLock()
    private var descriptors: [String: Int32] = [:]
    private var buffers: [BufferEntry] = []
    private var mappings: [String: MappedRegionOwner] = [:]
    private let pageSize: Int
    private let maximumBuffers: Int

    init(maximumBuffers: Int = 128) {
        pageSize = Int(getpagesize())
        self.maximumBuffers = max(1, maximumBuffers)
    }

    deinit {
        lock.lock()
        let openDescriptors = Array(descriptors.values)
        let pooledBuffers = buffers
        descriptors.removeAll()
        buffers.removeAll()
        mappings.removeAll()
        lock.unlock()
        for descriptor in openDescriptors {
            close(descriptor)
        }
        for buffer in pooledBuffers {
            free(buffer.pointer)
        }
    }

    func read(
        url: URL, offset: UInt64, length: Int, context: String
    ) throws -> Data {
        guard length >= 0, offset <= UInt64(Int64.max) else {
            throw Mistral5NanoPackageError.invalidRange(context)
        }
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_MMAP_EXPERTS"] == "1" {
            return try mappedRead(
                url: url, offset: offset, length: length, context: context)
        }
        let descriptor = try descriptor(for: url)
        let allocation = max(pageSize, ((length + pageSize - 1) / pageSize) * pageSize)
        let entry = try acquire(capacity: allocation)
        var completed = 0
        while completed < length {
            let result = pread(
                descriptor, entry.pointer.advanced(by: completed),
                length - completed, off_t(offset) + off_t(completed))
            if result < 0 {
                if errno == EINTR { continue }
                recycle(entry.pointer, capacity: entry.capacity)
                throw Mistral5NanoPackageError.shortRead(
                    "\(context): pread failed errno \(errno)")
            }
            if result == 0 { break }
            completed += result
        }
        guard completed == length else {
            recycle(entry.pointer, capacity: entry.capacity)
            throw Mistral5NanoPackageError.shortRead(
                "\(context): expected \(length) bytes, read \(completed)")
        }
        let pointer = entry.pointer
        let capacity = entry.capacity
        return Data(
            bytesNoCopy: pointer, count: length,
            deallocator: .custom { _, _ in
                self.recycle(pointer, capacity: capacity)
            })
    }


    private func mappedRead(
        url: URL, offset: UInt64, length: Int, context: String
    ) throws -> Data {
        let key = url.path
        lock.lock()
        var mapping = mappings[key]
        lock.unlock()
        if mapping == nil {
            let descriptor = try descriptor(for: url)
            var info = stat()
            guard fstat(descriptor, &info) == 0, info.st_size > 0,
                let size = Int(exactly: info.st_size)
            else {
                throw Mistral5NanoPackageError.invalidFile(
                    "\(context): cannot stat expert file")
            }
            guard let pointer = mmap(
                nil, size, PROT_READ, MAP_PRIVATE, descriptor, 0),
                pointer != UnsafeMutableRawPointer(bitPattern: -1)
            else {
                throw Mistral5NanoPackageError.shortRead(
                    "\(context): mmap failed")
            }
            lock.lock()
            if let existing = mappings[key] {
                mapping = existing
                lock.unlock()
                munmap(pointer, size)
            } else {
                let owner = MappedRegionOwner(pointer: pointer, length: size)
                mappings[key] = owner
                mapping = owner
                lock.unlock()
            }
        }
        guard let mapping, offset <= UInt64(mapping.length),
            let start = Int(exactly: offset),
            let end = start.addingReportingOverflow(length).overflow ? nil : Optional(start + length),
            end <= mapping.length
        else {
            throw Mistral5NanoPackageError.shortRead(
                "\(context): mmap read out of range")
        }
        // Retain `mapping` (`MappedRegionOwner`) until this `Data` slice is released so `munmap`
        // cannot fire while a caller still holds an aliased slice after the reader is deallocated.
        return Data(
            bytesNoCopy: mapping.pointer.advanced(by: start), count: length,
            deallocator: .custom { _, _ in
                withExtendedLifetime(mapping) {}
            })
    }

    private func descriptor(for url: URL) throws -> Int32 {
        let name = url.path
        lock.lock()
        if let descriptor = descriptors[name] {
            lock.unlock()
            return descriptor
        }
        lock.unlock()
        let descriptor = open(name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        if descriptor >= 0,
            ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_F_NOCACHE"] == "1"
        {
            _ = fcntl(descriptor, F_NOCACHE, 1)
        }
        if descriptor >= 0,
            let readAhead = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_F_RDAHEAD"]
        {
            _ = fcntl(descriptor, F_RDAHEAD, readAhead == "1" ? 1 : 0)
        }
        guard descriptor >= 0 else {
            throw Mistral5NanoPackageError.invalidFile(
                "cannot open \(name) for expert reads: errno \(errno)")
        }
        lock.lock()
        if let existing = descriptors[name] {
            lock.unlock()
            close(descriptor)
            return existing
        }
        descriptors[name] = descriptor
        lock.unlock()
        return descriptor
    }

    private func acquire(capacity: Int) throws -> BufferEntry {
        lock.lock()
        for index in buffers.indices.reversed() where buffers[index].capacity >= capacity {
            let entry = buffers.remove(at: index)
            lock.unlock()
            return entry
        }
        lock.unlock()
        var pointer: UnsafeMutableRawPointer?
        let status = posix_memalign(&pointer, pageSize, capacity)
        guard status == 0, let pointer else {
            throw Mistral5NanoPackageError.invalidFile(
                "cannot allocate \(capacity) bytes for expert record")
        }
        return BufferEntry(pointer: pointer, capacity: capacity)
    }

    private func recycle(_ pointer: UnsafeMutableRawPointer, capacity: Int) {
        lock.lock()
        if buffers.count < maximumBuffers {
            buffers.append(BufferEntry(pointer: pointer, capacity: capacity))
            lock.unlock()
            return
        }
        lock.unlock()
        free(pointer)
    }
}

/// Strict reader for one four-way Mistral 5 Nano node package.
///
/// The model root contains `cluster.json` and `nodeN/manifest.json`. This
/// reader validates the complete metadata geometry and file ranges before
/// exposing tensor or expert-record reads. It never loads the full package
/// into memory.
public struct Mistral5NanoPackageReader: Sendable {
    public let cluster: Mistral5NanoClusterManifest
    public let node: Mistral5NanoNodeManifest
    public let rootURL: URL
    public let rank: Int
    public let nodeName: String
    public let fileSizes: [String: UInt64]
    public let tensorShards: [String: Mistral5NanoTensorShard]
    /// Stable SHA-256 identity of the cluster + node manifests this reader validated.
    public let manifestDigest: String

    private let fileURLs: [String: URL]
    private let expertFileReader: Mistral5NanoExpertFileReader

    public init(
        rootDirectory: URL,
        rank: Int,
        expectedManifestDigest: String? = ProcessInfo.processInfo.environment["TTDD_MISTRAL_EXPECTED_MANIFEST_SHA256"],
        verifyFileDigests: Bool = true
    ) throws {
        guard Mistral5NanoLayout.nodeNames.indices.contains(rank) else {
            throw Mistral5NanoPackageError.invalidNodeIdentity("rank \(rank) is outside 0...3")
        }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: rootDirectory.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else {
            throw Mistral5NanoPackageError.directoryNotFound(rootDirectory.path)
        }
        let rootURL = rootDirectory.standardizedFileURL
        let nodeName = Mistral5NanoLayout.nodeNames[rank]
        let nodeDirectoryURL = rootURL.appendingPathComponent(nodeName, isDirectory: true)

        let clusterData = try Self.readMetadata(
            relativePath: "cluster.json", under: rootURL, maximumBytes: 16 * 1024 * 1024)
        let cluster: Mistral5NanoClusterManifest
        do {
            cluster = try Self.decoder().decode(
                Mistral5NanoClusterManifest.self, from: clusterData)
        } catch {
            throw Mistral5NanoPackageError.invalidManifest("cluster.json: \(error)")
        }
        try Self.validateCluster(cluster)

        guard let manifestRelativePath = cluster.nodeManifests[nodeName],
            let manifestPath = try? PackagePath(rawValue: manifestRelativePath)
        else {
            throw Mistral5NanoPackageError.invalidManifest(
                "missing node manifest for \(nodeName)")
        }
        guard manifestPath.rawValue == "\(nodeName)/manifest.json" else {
            throw Mistral5NanoPackageError.invalidManifest(
                "unexpected node manifest path \(manifestRelativePath)")
        }
        let nodeData = try Self.readMetadata(
            relativePath: manifestPath.rawValue, under: rootURL, maximumBytes: 128 * 1024 * 1024)
        let node: Mistral5NanoNodeManifest
        do {
            node = try Self.decoder().decode(Mistral5NanoNodeManifest.self, from: nodeData)
        } catch {
            throw Mistral5NanoPackageError.invalidManifest(
                "\(manifestRelativePath): \(error)")
        }
        try Self.validateNodeIdentity(
            node: node, cluster: cluster, rank: rank, nodeName: nodeName)

        var fileSizes: [String: UInt64] = [:]
        var fileURLs: [String: URL] = [:]
        for file in node.files {
            let path = try Self.packagePath(file.path, context: "node file")
            guard fileSizes[file.path] == nil else {
                throw Mistral5NanoPackageError.invalidFile("duplicate file \(file.path)")
            }
            let resolved = try Self.resolveFile(
                path,
                under: nodeDirectoryURL,
                expectedSHA256: verifyFileDigests ? file.sha256 : nil
            )
            guard resolved.size == file.size else {
                throw Mistral5NanoPackageError.invalidFile(
                    "\(file.path) size \(resolved.size) != manifest \(file.size)")
            }
            fileSizes[file.path] = resolved.size
            fileURLs[file.path] = resolved.url
        }

        var tensorShards: [String: Mistral5NanoTensorShard] = [:]
        var rangesByFile: [String: [(offset: UInt64, length: UInt64, name: String)]] = [:]

        for shard in node.tensorShards {
            guard tensorShards[shard.name] == nil else {
                throw Mistral5NanoPackageError.duplicateTensor(shard.name)
            }
            guard let fileSize = fileSizes[shard.file] else {
                throw Mistral5NanoPackageError.invalidTensor(
                    "\(shard.name) references unknown file \(shard.file)")
            }
            guard shard.node == nodeName, shard.rank == rank else {
                throw Mistral5NanoPackageError.invalidNodeIdentity(
                    "\(shard.name) belongs to \(shard.node) rank \(shard.rank)")
            }
            try Self.validateTensorShard(
                shard, profile: cluster.profile, fileSize: fileSize)
            rangesByFile[shard.file, default: []].append(
                (shard.offset, shard.length, shard.name))
            tensorShards[shard.name] = shard
        }

        let routedByBlock = try Self.checkExpertBlocks(
            node.expertBlocks, clusterBlocks: cluster.expertLayout.routedBlocks,
            kind: .routed, node: node, fileSizes: fileSizes)
        let mtpByBlock = try Self.checkExpertBlocks(
            node.mtpExpertBlocks, clusterBlocks: cluster.expertLayout.mtpBlocks,
            kind: .mtp, node: node, fileSizes: fileSizes)
        guard routedByBlock.count == Mistral5NanoLayout.routedExpertBlockCount else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "routed expert block count \(routedByBlock.count)")
        }
        let mtpSkipped = cluster.skipped?.mtp ?? false
        if mtpSkipped {
            guard mtpByBlock.isEmpty else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "MTP blocks present while skipped.mtp is true")
            }
        } else {
            guard mtpByBlock.count == 1 else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "MTP expert block count \(mtpByBlock.count)")
            }
        }

        for block in node.expertBlocks + node.mtpExpertBlocks {
            guard block.recordCount > 0 else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "expert block \(block.block) has non-positive record_count \(block.recordCount)")
            }
            let byteLength = try block.recordBytes.multiplied(
                by: UInt64(block.recordCount), context: "expert block \(block.block)")
            guard let fileSize = fileSizes[block.file] else {
                throw Mistral5NanoPackageError.invalidTensor(
                    "expert block references unknown file \(block.file)")
            }
            guard byteLength > 0 else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "expert block \(block.block) has empty record range")
            }
            _ = try Self.checkedRange(
                offset: block.offset, length: byteLength, fileSize: fileSize,
                context: "expert block \(block.block)")
            rangesByFile[block.file, default: []].append(
                (block.offset, byteLength, "expert-block-\(block.block)"))
        }

        for (file, ranges) in rangesByFile {
            try Self.validateNoOverlap(ranges, file: file)
        }

        var manifestBytes = clusterData
        manifestBytes.append(nodeData)
        let computedManifestDigest = Digest.sha256(
            domain: "TTDD.mistral5nano.node-manifest.v1", content: manifestBytes
        ).hex
        if let pin = expectedManifestDigest?.trimmingCharacters(in: .whitespacesAndNewlines), !pin.isEmpty {
            guard pin.count == 64, computedManifestDigest == pin.lowercased() else {
                throw Mistral5NanoPackageError.invalidManifest(
                    "manifest digest \(computedManifestDigest) != expected \(pin.lowercased())")
            }
        }

        self.cluster = cluster
        self.node = node
        self.rootURL = rootURL
        self.rank = rank
        self.nodeName = nodeName
        self.fileSizes = fileSizes
        self.tensorShards = tensorShards
        self.manifestDigest = computedManifestDigest
        self.fileURLs = fileURLs
        self.expertFileReader = Mistral5NanoExpertFileReader()
    }

    public func readTensorBytes(named name: String) throws -> Data {
        guard let shard = tensorShards[name] else {
            throw Mistral5NanoPackageError.invalidManifest("unknown tensor \(name)")
        }
        guard let url = fileURLs[shard.file] else {
            throw Mistral5NanoPackageError.invalidFile(
                "unknown file \(shard.file) for \(name)")
        }
        return try Self.readRange(
            url: url, offset: shard.offset, length: shard.length, context: name)
    }

    public func tensorLocation(
        named name: String
    ) throws -> (url: URL, offset: UInt64, length: Int, shard: Mistral5NanoTensorShard) {
        guard let shard = tensorShards[name] else {
            throw Mistral5NanoPackageError.invalidManifest("unknown tensor \(name)")
        }
        guard let url = fileURLs[shard.file] else {
            throw Mistral5NanoPackageError.invalidFile(
                "unknown file \(shard.file) for \(name)")
        }
        guard let length = Int(exactly: shard.length) else {
            throw Mistral5NanoPackageError.invalidRange(name)
        }
        return (url, shard.offset, length, shard)
    }

    public func readMetadataFile(
        named name: String, maximumBytes: UInt64 = 16 * 1024 * 1024
    ) throws -> Data {
        let relative = try Self.packagePath(
            "metadata/\(name)", context: "metadata file")
        return try Self.readMetadata(
            relativePath: relative.rawValue, under: rootURL,
            maximumBytes: maximumBytes)
    }

    public func readExpertRecord(
        kind: Mistral5NanoExpertKind, block: Int, expert: Int
    ) throws -> Data {
        let blocks = kind == .routed ? node.expertBlocks : node.mtpExpertBlocks
        guard let blockRecord = blocks.first(where: { $0.block == block }) else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "unknown \(kind.rawValue) expert block \(block)")
        }
        guard expert >= 0, expert < blockRecord.recordCount else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "expert \(expert) outside 0..<\(blockRecord.recordCount)")
        }
        guard let url = fileURLs[blockRecord.file] else {
            throw Mistral5NanoPackageError.invalidFile(
                "unknown file \(blockRecord.file) for expert block \(block)")
        }
        let offset = blockRecord.offset
            + UInt64(expert) * UInt64(blockRecord.recordBytes)
        guard let length = Int(exactly: blockRecord.recordBytes) else {
            throw Mistral5NanoPackageError.invalidRange(
                "\(kind.rawValue) block \(block) expert \(expert)")
        }
        return try expertFileReader.read(
            url: url, offset: offset, length: length,
            context: "\(kind.rawValue) block \(block) expert \(expert)")
    }

    public func expertRecordLocation(
        kind: Mistral5NanoExpertKind = .routed, block: Int, expert: Int
    ) throws -> (url: URL, offset: UInt64, length: Int) {
        let blocks = kind == .routed ? node.expertBlocks : node.mtpExpertBlocks
        guard let blockRecord = blocks.first(where: { $0.block == block }) else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "unknown \(kind.rawValue) expert block \(block)")
        }
        guard expert >= 0, expert < blockRecord.recordCount else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "expert \(expert) outside 0..<\(blockRecord.recordCount) for block \(block)")
        }
        guard let url = fileURLs[blockRecord.file] else {
            throw Mistral5NanoPackageError.invalidFile(
                "unknown file \(blockRecord.file) for expert block \(block)")
        }
        let offset = blockRecord.offset
            + UInt64(expert) * UInt64(blockRecord.recordBytes)
        guard let length = Int(exactly: blockRecord.recordBytes) else {
            throw Mistral5NanoPackageError.invalidRange(
                "\(kind.rawValue) block \(block) expert \(expert)")
        }
        return (url, offset, length)
    }

    private static func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    private static func validateCluster(_ cluster: Mistral5NanoClusterManifest) throws {
        guard cluster.format == Mistral5NanoLayout.format else {
            throw Mistral5NanoPackageError.invalidManifest(
                "unsupported format \(cluster.format)")
        }
        guard cluster.version == Mistral5NanoLayout.version else {
            throw Mistral5NanoPackageError.invalidManifest(
                "unsupported version \(cluster.version)")
        }
        guard cluster.model == Mistral5NanoLayout.modelName else {
            throw Mistral5NanoPackageError.invalidManifest(
                "unsupported model \(cluster.model)")
        }
        guard cluster.profile == "fast" || cluster.profile == "parity" else {
            throw Mistral5NanoPackageError.invalidManifest(
                "unsupported profile \(cluster.profile)")
        }
        guard cluster.ranks == 4, cluster.nodes == Mistral5NanoLayout.nodeNames else {
            throw Mistral5NanoPackageError.invalidManifest(
                "cluster must contain exactly node1...node4")
        }
        guard cluster.nodeManifests.count == 4,
            cluster.nodeManifests.keys.allSatisfy({ Mistral5NanoLayout.nodeNames.contains($0) })
        else {
            throw Mistral5NanoPackageError.invalidManifest(
                "node_manifests must cover node1...node4")
        }
        try validateExpertLayout(cluster.expertLayout)
        try validateArchitecture(
            cluster.architecture, expertLayout: cluster.expertLayout,
            skipped: cluster.skipped)
    }

    private static func validateExpertLayout(
        _ layout: Mistral5NanoExpertLayout
    ) throws {
        guard layout.blockSize == Mistral5NanoLayout.expertGroupSize,
            layout.channelsPerRank == Mistral5NanoLayout.localExpertWidth,
            layout.expertsPerBlock == Mistral5NanoLayout.expertCount,
            layout.intermediateSize == Mistral5NanoLayout.expertIntermediateWidth,
            layout.recordBytes == Mistral5NanoLayout.expertRecordBytes,
            layout.w1Bytes == Mistral5NanoLayout.expertW1Bytes,
            layout.w2Bytes == Mistral5NanoLayout.expertW2Bytes,
            layout.w1Bytes + layout.w2Bytes == layout.recordBytes
        else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "expert record layout is not the four-way group-32 geometry")
        }
        guard layout.routedBlocks.count == Mistral5NanoLayout.routedExpertBlockCount else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "routed expert block count \(layout.routedBlocks.count)")
        }
        try validateExpertBlocks(layout.routedBlocks, kind: .routed)
        try validateExpertBlocks(layout.mtpBlocks, kind: .mtp)
    }

    private static func validateExpertBlocks(
        _ blocks: [Mistral5NanoExpertBlock], kind: Mistral5NanoExpertKind
    ) throws {
        var expectedIndex = 0
        var expectedBlock = 0
        var expectedOffset: UInt64 = 0
        let ordered = blocks.sorted { $0.index < $1.index }
        for block in ordered {
            guard block.kind == kind.rawValue else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "\(kind.rawValue) block has kind \(block.kind)")
            }
            guard block.index == expectedIndex else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "\(kind.rawValue) expert block index \(block.index) != \(expectedIndex)")
            }
            if kind == .routed {
                guard block.recordBytes == Mistral5NanoLayout.expertRecordBytes,
                    block.recordCount == Mistral5NanoLayout.expertCount,
                    block.offset == expectedOffset
                else {
                    throw Mistral5NanoPackageError.invalidGeometry(
                        "routed block \(block.block) has an invalid record range")
                }
            } else {
                guard block.block == expectedBlock,
                    block.recordBytes == Mistral5NanoLayout.expertRecordBytes,
                    block.recordCount == Mistral5NanoLayout.expertCount,
                    block.offset == expectedOffset
                else {
                    throw Mistral5NanoPackageError.invalidGeometry(
                        "MTP block \(block.block) has an invalid record range")
                }
            }
            expectedIndex += 1
            expectedBlock += 1
            expectedOffset += block.recordBytes * UInt64(block.recordCount)
        }
    }

    private static func validateArchitecture(
        _ architecture: Mistral5NanoArchitecture,
        expertLayout: Mistral5NanoExpertLayout,
        skipped: Mistral5NanoSkipped?
    ) throws {
        guard architecture.blockCount == Mistral5NanoLayout.blockCount,
            architecture.blocks.count == Mistral5NanoLayout.blockCount
        else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "decoder block count is not 40")
        }
        var gdp = 0
        var sparse = 0
        var moe = 0
        var dense = 0
        var none = 0
        var sublayerCount = 0
        var moeBlocks = Set<Int>()
        for (index, block) in architecture.blocks.enumerated() {
            guard block.block == index else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "block list is not ordered 0...39")
            }
            switch block.mixer {
            case "gdp": gdp += 1
            case "sparse": sparse += 1
            default:
                throw Mistral5NanoPackageError.invalidGeometry(
                    "block \(index) has unknown mixer \(block.mixer)")
            }
            switch block.ffn {
            case "moe":
                moe += 1
                moeBlocks.insert(index)
            case "dense": dense += 1
            case "none": none += 1
            default:
                throw Mistral5NanoPackageError.invalidGeometry(
                    "block \(index) has unknown FFN \(block.ffn)")
            }
            guard !block.sublayers.isEmpty else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "block \(index) has no sublayers")
            }
            sublayerCount += block.sublayers.count
        }
        guard gdp == 32, sparse == 8, moe == 28, dense == 4, none == 8,
            sublayerCount == 72
        else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "block families are not 32 GDP / 8 sparse / 28 MoE / 4 dense / 8 no-FFN")
        }
        let routedBlocks = Set(expertLayout.routedBlocks.map(\.block))
        guard routedBlocks == moeBlocks else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "routed expert blocks do not match the MoE block set")
        }
        let mtpSkipped = skipped?.mtp ?? false
        if mtpSkipped {
            guard expertLayout.mtpBlocks.isEmpty else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "MTP blocks present while skipped.mtp is true")
            }
        } else {
            guard expertLayout.mtpBlocks.count == 1 else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "MTP block count \(expertLayout.mtpBlocks.count)")
            }
        }
    }

    private static func validateNodeIdentity(
        node: Mistral5NanoNodeManifest,
        cluster: Mistral5NanoClusterManifest,
        rank: Int,
        nodeName: String
    ) throws {
        guard node.format == Mistral5NanoLayout.nodeFormat else {
            throw Mistral5NanoPackageError.invalidNodeIdentity(
                "unsupported node format \(node.format)")
        }
        guard node.version == Mistral5NanoLayout.version else {
            throw Mistral5NanoPackageError.invalidNodeIdentity(
                "unsupported node version \(node.version)")
        }
        guard node.node == nodeName, node.rank == rank else {
            throw Mistral5NanoPackageError.invalidNodeIdentity(
                "manifest is \(node.node) rank \(node.rank), expected \(nodeName) rank \(rank)")
        }
        guard node.model == cluster.model, node.profile == cluster.profile else {
            throw Mistral5NanoPackageError.invalidNodeIdentity(
                "node model/profile does not match cluster")
        }
    }

    private static func validateTensorShard(
        _ shard: Mistral5NanoTensorShard,
        profile: String,
        fileSize: UInt64
    ) throws {
        guard shard.shape.allSatisfy({ $0 > 0 }), !shard.shape.isEmpty else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "\(shard.name) has an invalid shape")
        }
        if let splitDim = shard.splitDim,
            !(0..<shard.shape.count).contains(splitDim)
        {
            throw Mistral5NanoPackageError.invalidGeometry(
                "\(shard.name) has invalid split_dim \(splitDim)")
        }
        if let block = shard.block,
            !(0..<Mistral5NanoLayout.blockCount).contains(block)
        {
            throw Mistral5NanoPackageError.invalidGeometry(
                "\(shard.name) has invalid block \(block)")
        }
        _ = try checkedRange(
            offset: shard.offset, length: shard.length, fileSize: fileSize,
            context: shard.name)
        guard shard.length > 0 else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "\(shard.name) has an empty shard")
        }
        let dtype = shard.outputDtype.uppercased()
        let expectedLength: UInt64
        switch dtype {
        case "BF16", "FP16", "F16":
            guard shard.layout == "row_major", shard.quant == nil else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "\(shard.name) has inconsistent BF16 layout metadata")
            }
            expectedLength = try Self.elementCount(shard.shape)
                .multiplied(by: 2, context: shard.name)
        case "F32":
            guard shard.layout == "row_major", shard.quant == nil else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "\(shard.name) has inconsistent F32 layout metadata")
            }
            expectedLength = try Self.elementCount(shard.shape)
                .multiplied(by: 4, context: shard.name)
        case "MXFP8":
            guard shard.layout == "block32_interleaved",
                let quant = shard.quant,
                quant.groupSize == 32,
                quant.scale == "E8M0",
                quant.weight == "FP8_E4M3",
                shard.shape.count == 2,
                shard.shape[1] % 32 == 0
            else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "\(shard.name) has invalid MXFP8 layout metadata")
            }
            let rowGroups = UInt64(shard.shape[1] / 32)
            let groups = try UInt64(shard.shape[0]).multiplied(by: rowGroups, context: shard.name)
            expectedLength = try groups.multiplied(by: 33, context: shard.name)
        default:
            throw Mistral5NanoPackageError.unsupportedDtype(shard.outputDtype)
        }
        guard shard.length == expectedLength else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "\(shard.name) length \(shard.length) != expected \(expectedLength)")
        }
        if profile == "fast" {
            guard shard.quant == nil, dtype != "MXFP8" else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "\(shard.name) is quantized in the fast profile")
            }
        }
    }

    private static func checkExpertBlocks(
        _ nodeBlocks: [Mistral5NanoExpertBlock],
        clusterBlocks: [Mistral5NanoExpertBlock],
        kind: Mistral5NanoExpertKind,
        node: Mistral5NanoNodeManifest,
        fileSizes: [String: UInt64]
    ) throws -> [Int: Mistral5NanoExpertBlock] {
        guard nodeBlocks.count == clusterBlocks.count else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "\(kind.rawValue) expert block count mismatch \(nodeBlocks.count) vs \(clusterBlocks.count)")
        }
        var nodeByBlock: [Int: Mistral5NanoExpertBlock] = [:]
        for block in nodeBlocks {
            guard nodeByBlock[block.block] == nil else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "duplicate \(kind.rawValue) expert block \(block.block)")
            }
            guard let fileSize = fileSizes[block.file] else {
                throw Mistral5NanoPackageError.invalidFile(
                    "\(kind.rawValue) block \(block.block) references unknown file \(block.file)")
            }
            guard block.recordCount > 0 else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "\(kind.rawValue) block \(block.block) has non-positive record_count \(block.recordCount)")
            }
            let length = try block.recordBytes.multiplied(
                by: UInt64(block.recordCount), context: "\(kind.rawValue) block \(block.block)")
            _ = try checkedRange(
                offset: block.offset, length: length, fileSize: fileSize,
                context: "\(kind.rawValue) block \(block.block)")
            nodeByBlock[block.block] = block
        }
        for clusterBlock in clusterBlocks {
            guard let nodeBlock = nodeByBlock[clusterBlock.block],
                nodeBlock.kind == clusterBlock.kind,
                nodeBlock.file == clusterBlock.file,
                nodeBlock.index == clusterBlock.index,
                nodeBlock.offset == clusterBlock.offset,
                nodeBlock.rawSublayer == clusterBlock.rawSublayer,
                nodeBlock.recordBytes == clusterBlock.recordBytes,
                nodeBlock.recordCount == clusterBlock.recordCount
            else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "node \(node.node) does not match cluster \(kind.rawValue) block \(clusterBlock.block)")
            }
        }
        return nodeByBlock
    }

    private static func validateNoOverlap(
        _ ranges: [(offset: UInt64, length: UInt64, name: String)], file: String
    ) throws {
        let sorted = ranges.sorted { left, right in
            if left.offset == right.offset { return left.length < right.length }
            return left.offset < right.offset
        }
        var previousEnd: UInt64 = 0
        var previousName = ""
        for range in sorted {
            let end = try checkedEnd(
                offset: range.offset, length: range.length, context: range.name)
            if range.offset < previousEnd {
                throw Mistral5NanoPackageError.overlappingRange(
                    "\(file): \(range.name) overlaps \(previousName)")
            }
            previousEnd = end
            previousName = range.name
        }
    }

    private static func elementCount(
        _ shape: [Int]
    ) throws -> UInt64 {
        var result: UInt64 = 1
        for dimension in shape {
            result = try result.multiplied(by: UInt64(dimension), context: "shape")
        }
        return result
    }

    private static func checkedRange(
        offset: UInt64, length: UInt64, fileSize: UInt64, context: String
    ) throws -> UInt64 {
        let end = try checkedEnd(offset: offset, length: length, context: context)
        guard end <= fileSize else {
            throw Mistral5NanoPackageError.invalidRange(
                "\(context): end \(end) exceeds file size \(fileSize)")
        }
        return end
    }

    private static func checkedEnd(
        offset: UInt64, length: UInt64, context: String
    ) throws -> UInt64 {
        let (end, overflow) = offset.addingReportingOverflow(length)
        guard !overflow else {
            throw Mistral5NanoPackageError.invalidRange(
                "\(context): range overflows UInt64")
        }
        return end
    }

    private static func readMetadata(
        relativePath: String, under root: URL, maximumBytes: UInt64
    ) throws -> Data {
        let path = try packagePath(relativePath, context: "metadata path")
        return try PathContainment.withContainedFile(relativePath: path, under: root) { fd, _, size in
            guard size <= maximumBytes, let count = Int(exactly: size) else {
                throw Mistral5NanoPackageError.invalidManifest(
                    "\(relativePath) is too large (\(size) bytes)")
            }
            var data = Data(count: count)
            try data.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                var done = 0
                while done < count {
                    let n = pread(fd, base.advanced(by: done), count - done, off_t(done))
                    if n < 0 {
                        if errno == EINTR { continue }
                        throw Mistral5NanoPackageError.shortRead(
                            "\(relativePath): pread failed errno \(errno)")
                    }
                    if n == 0 { break }
                    done += n
                }
                guard done == count else {
                    throw Mistral5NanoPackageError.shortRead(
                        "\(relativePath): expected \(count) bytes, read \(done)")
                }
            }
            return data
        }
    }

    private static func resolveFile(
        _ path: PackagePath,
        under nodeDirectory: URL,
        expectedSHA256: String? = nil
    ) throws -> (url: URL, size: UInt64) {
        try PathContainment.withContainedFile(relativePath: path, under: nodeDirectory) { fd, url, size in
            if let expected = expectedSHA256?.trimmingCharacters(in: .whitespacesAndNewlines), !expected.isEmpty {
                guard expected.count == 64 else {
                    throw Mistral5NanoPackageError.invalidManifest(
                        "invalid SHA-256 length for \(path.rawValue)")
                }
                var hasher = SHA256()
                var buf = [UInt8](repeating: 0, count: 4 * 1024 * 1024)
                var pos: UInt64 = 0
                while pos < size {
                    let req = Int(min(UInt64(buf.count), size - pos))
                    let n = buf.withUnsafeMutableBytes { raw -> Int in
                        guard let base = raw.baseAddress else { return -1 }
                        while true {
                            let r = pread(fd, base, req, off_t(pos))
                            if r < 0, errno == EINTR { continue }
                            return r
                        }
                    }
                    guard n > 0 else {
                        throw Mistral5NanoPackageError.shortRead(
                            "short read while hashing \(path.rawValue)")
                    }
                    buf.withUnsafeBytes { raw in
                        hasher.update(bufferPointer: UnsafeRawBufferPointer(start: raw.baseAddress, count: n))
                    }
                    pos += UInt64(n)
                }
                let actual = hasher.finalize().map { String(format: "%02x", $0) }.joined()
                guard actual == expected.lowercased() else {
                    throw Mistral5NanoPackageError.invalidFile(
                        "\(path.rawValue) SHA-256 \(actual) != manifest \(expected.lowercased())")
                }
            }
            return (url, size)
        }
    }

    private static func packagePath(
        _ value: String, context: String
    ) throws -> PackagePath {
        do {
            return try PackagePath(rawValue: value)
        } catch {
            throw Mistral5NanoPackageError.invalidFile("\(context) \(value): \(error)")
        }
    }

    private static func readRange(
        url: URL, offset: UInt64, length: UInt64, context: String
    ) throws -> Data {
        guard let count = Int(exactly: length) else {
            throw Mistral5NanoPackageError.invalidRange(
                "\(context): length \(length) exceeds addressable memory")
        }
        if count == 0 { return Data() }
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw Mistral5NanoPackageError.invalidFile(
                "cannot open \(url.path): errno \(errno)")
        }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 0 else {
            throw Mistral5NanoPackageError.invalidFile(
                "\(url.path) is not a regular file")
        }
        let pageSize = Int(getpagesize())
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_MMAP_WEIGHTS"] == "1", count >= 64 * 1024
        {
            let delta = Int(offset % UInt64(pageSize))
            let pageOffset = offset - UInt64(delta)
            let allocation = delta + count
            let mapped = mmap(
                nil, allocation, PROT_READ, MAP_PRIVATE,
                fd, off_t(pageOffset))
            guard let mapped,
                mapped != UnsafeMutableRawPointer(bitPattern: -1)
            else {
                throw Mistral5NanoPackageError.shortRead(
                    "\(context): mmap failed at offset \(offset)")
            }
            let base = mapped
            let mappedLength = allocation
            return Data(
                bytesNoCopy: base.advanced(by: delta), count: count,
                deallocator: .custom { _, _ in
                    munmap(base, mappedLength)
                })
        }
        let allocation = ((count + pageSize - 1) / pageSize) * pageSize
        var raw: UnsafeMutableRawPointer?
        guard posix_memalign(&raw, pageSize, allocation) == 0,
            let pointer = raw
        else {
            throw Mistral5NanoPackageError.shortRead(
                "\(context): cannot allocate page-aligned tensor buffer")
        }
        memset(pointer, 0, allocation)
        var total = 0
        while total < count {
            let read = pread(
                fd,
                pointer.advanced(by: total),
                count - total,
                off_t(offset + UInt64(total)))
            if read < 0 {
                if errno == EINTR { continue }
                free(pointer)
                throw Mistral5NanoPackageError.shortRead(
                    "\(context): pread failed at offset \(offset + UInt64(total))")
            }
            if read == 0 { break }
            total += read
        }
        guard total == count else {
            free(pointer)
            throw Mistral5NanoPackageError.shortRead(
                "\(context): expected \(length) bytes at offset \(offset)")
        }
        return Data(
            bytesNoCopy: pointer, count: count,
            deallocator: .custom { pointer, _ in
                free(pointer)
            }
        )
    }
}

private extension UInt64 {
    func multiplied(by value: UInt64, context: String) throws -> UInt64 {
        let (result, overflow) = multipliedReportingOverflow(by: value)
        guard !overflow else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "\(context): element count overflows UInt64")
        }
        return result
    }
}
