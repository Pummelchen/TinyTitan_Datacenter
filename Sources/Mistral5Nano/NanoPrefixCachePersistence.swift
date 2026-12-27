import Core
import CryptoKit
import Darwin
import Foundation

/// Streaming binary codec and SQLite persistence for `NanoPrefixCacheSnapshot` (ideas #1/#2)
/// plus per-prefix expert warm-preload metadata (idea #3).
enum NanoPrefixCachePersistence {
    private static let magic: [UInt8] = Array("TTDDPX03".utf8)
    /// v3: explicit little-endian arrays, persisted `createdAt`, unchanged header framing.
    private static let formatVersion: UInt32 = 3
    private static let fileAlignment = 16_384
    private static let headerBytes = 20 // magic(8) + version(4) + payloadLength(8)
    private static let digestBytes = 32

    private struct BlockCheckpointConfig {
        let blockTokens: Int
        let denseBlockTokens: Int?
        let denseBlockLimitTokens: Int

        static func resolve(
            from env: [String: String] = ProcessInfo.processInfo.environment
        ) -> BlockCheckpointConfig {
            let rawBlock = env["TTDD_CACHE_BLOCK_TOKENS"] ?? "2048"
            let parsedBlock = max(64, Int(rawBlock) ?? 2_048)
            let resolvedBlock = (parsedBlock / 64) * 64

            let rawLimit = env["TTDD_CACHE_DENSE_LIMIT_TOKENS"] ?? "32768"
            let resolvedLimit = max(64, Int(rawLimit) ?? 32_768)

            let resolvedDense: Int?
            if let rawDense = env["TTDD_CACHE_DENSE_BLOCK_TOKENS"],
                let parsedDense = Int(rawDense), parsedDense >= 64
            {
                let rounded = (parsedDense / 64) * 64
                resolvedDense = (rounded > 0 && rounded < resolvedBlock) ? rounded : nil
            } else {
                resolvedDense = nil
            }
            return BlockCheckpointConfig(
                blockTokens: resolvedBlock,
                denseBlockTokens: resolvedDense,
                denseBlockLimitTokens: resolvedLimit
            )
        }
    }

    private final class ConfigBox: @unchecked Sendable {
        let lock = NSLock()
        var snapshot = BlockCheckpointConfig.resolve()
    }

    private static let configBox = ConfigBox()

    /// Snapshots `TTDD_CACHE_BLOCK_TOKENS`, `TTDD_CACHE_DENSE_BLOCK_TOKENS`, and
    /// `TTDD_CACHE_DENSE_LIMIT_TOKENS` once at backend initialization so lockstep chunk scheduling
    /// never re-reads `ProcessInfo.processInfo.environment` on every prefill chunk.
    static func refreshEnvironmentSnapshot(
        from env: [String: String] = ProcessInfo.processInfo.environment
    ) {
        let resolved = BlockCheckpointConfig.resolve(from: env)
        configBox.lock.lock()
        configBox.snapshot = resolved
        configBox.lock.unlock()
    }

    private static var currentConfig: BlockCheckpointConfig {
        configBox.lock.lock()
        let cfg = configBox.snapshot
        configBox.lock.unlock()
        return cfg
    }

    private final class InFlightKeySet: @unchecked Sendable {
        let condition = NSCondition()
        var active = Set<String>()

        func begin(_ key: String) -> Bool {
            condition.lock()
            defer { condition.unlock() }
            while active.contains(key) {
                condition.wait()
            }
            active.insert(key)
            return true
        }

        func end(_ key: String) {
            condition.lock()
            active.remove(key)
            condition.broadcast()
            condition.unlock()
        }
    }

    private static let inFlightStores = InFlightKeySet()

    struct LoadedSnapshot {
        let snapshot: NanoPrefixCacheSnapshot
        let kind: TTDDCacheKind
        let key: String
    }

    private final class SnapshotWriter {
        let handle: FileHandle
        var hasher = SHA256()
        var payloadBytes: UInt64 = 0
        private var buffer = Data()
        private let flushThreshold = 1_048_576

        init(handle: FileHandle) {
            self.handle = handle
            buffer.reserveCapacity(flushThreshold + 65_536)
        }

        func write(_ data: Data) throws {
            guard !data.isEmpty else { return }
            hasher.update(data: data)
            payloadBytes += UInt64(data.count)
            buffer.append(data)
            if buffer.count >= flushThreshold {
                try flush()
            }
        }

        func appendByte(_ value: UInt8) throws {
            try withUnsafeBytes(of: value) { try write(Data($0)) }
        }

        func flush() throws {
            guard !buffer.isEmpty else { return }
            try handle.write(contentsOf: buffer)
            buffer.removeAll(keepingCapacity: true)
        }

        func finalDigest() throws -> Data {
            try flush()
            return Data(hasher.finalize())
        }
    }

    static var blockTokens: Int {
        currentConfig.blockTokens
    }

    /// Optional denser checkpoint stride for the first `denseBlockLimitTokens`
    /// (off by default; each checkpoint carries ~19 MiB of fixed GDP state).
    static var denseBlockTokens: Int? {
        currentConfig.denseBlockTokens
    }

    static var denseBlockLimitTokens: Int {
        currentConfig.denseBlockLimitTokens
    }

    static func isBlockCheckpointTokenCount(_ count: Int) -> Bool {
        guard count > 0 else { return false }
        if !NanoDistributedBackend.pinnedPrefixMilestones.contains(count) {
            if count % blockTokens == 0 { return true }
            if let dense = denseBlockTokens, count <= denseBlockLimitTokens,
                count % dense == 0
            {
                return true
            }
        }
        return false
    }

    /// Next deterministic checkpoint boundary strictly after `cursor` (identical on every rank).
    static func nextBlockCheckpointBoundary(after cursor: Int, limit: Int) -> Int? {
        let stride = blockTokens
        var nextRegular = ((cursor / stride) + 1) * stride
        while NanoDistributedBackend.pinnedPrefixMilestones.contains(nextRegular) {
            nextRegular += stride
        }
        var best: Int? = nextRegular
        if let dense = denseBlockTokens {
            var nextDense = ((cursor / dense) + 1) * dense
            while nextDense <= denseBlockLimitTokens,
                NanoDistributedBackend.pinnedPrefixMilestones.contains(nextDense)
            {
                nextDense += dense
            }
            if nextDense <= denseBlockLimitTokens,
                nextDense <= limit - 1
            {
                best = best.map { min($0, nextDense) } ?? nextDense
            }
        }
        guard let best, best > cursor, best <= limit - 1,
            best <= NanoDistributedBackend.maxSelfContainedSnapshotTokens
        else { return nil }
        return best
    }

    // MARK: - Streaming binary codec

    private static func writeU8(_ value: UInt8, to writer: SnapshotWriter) throws {
        try writer.appendByte(value)
    }

    private static func writeU32(_ value: UInt32, to writer: SnapshotWriter) throws {
        var v = value.littleEndian
        try withUnsafeBytes(of: &v) { try writer.write(Data($0)) }
    }

    private static func writeI32(_ value: Int, to writer: SnapshotWriter) throws {
        try writeU32(UInt32(bitPattern: Int32(clamping: value)), to: writer)
    }

    private static func writeF64(_ value: Double, to writer: SnapshotWriter) throws {
        var bits = value.bitPattern.littleEndian
        try withUnsafeBytes(of: &bits) { try writer.write(Data($0)) }
    }

    private static func writeU16Array(_ values: [UInt16], to writer: SnapshotWriter) throws {
        try writeU32(UInt32(values.count), to: writer)
        guard !values.isEmpty else { return }
        var data = Data(count: values.count * MemoryLayout<UInt16>.size)
        data.withUnsafeMutableBytes { dst in
            guard let base = dst.baseAddress else { return }
            for idx in 0..<values.count {
                let v = values[idx].littleEndian
                withUnsafeBytes(of: v) { raw in
                    if let rawBase = raw.baseAddress {
                        memcpy(base.advanced(by: idx * 2), rawBase, 2)
                    }
                }
            }
        }
        try writer.write(data)
    }

    private static func writeFloatArray(_ values: [Float], to writer: SnapshotWriter) throws {
        try writeU32(UInt32(values.count), to: writer)
        guard !values.isEmpty else { return }
        var data = Data(count: values.count * MemoryLayout<Float>.size)
        data.withUnsafeMutableBytes { dst in
            guard let base = dst.baseAddress else { return }
            for idx in 0..<values.count {
                let v = values[idx].bitPattern.littleEndian
                withUnsafeBytes(of: v) { raw in
                    if let rawBase = raw.baseAddress {
                        memcpy(base.advanced(by: idx * 4), rawBase, 4)
                    }
                }
            }
        }
        try writer.write(data)
    }

    private static func writeIntArray(_ values: [Int], to writer: SnapshotWriter) throws {
        try writeU32(UInt32(values.count), to: writer)
        guard !values.isEmpty else { return }
        var data = Data(count: values.count * MemoryLayout<Int32>.size)
        data.withUnsafeMutableBytes { dst in
            guard let base = dst.baseAddress else { return }
            for idx in 0..<values.count {
                var v = Int32(clamping: values[idx]).littleEndian
                withUnsafeBytes(of: &v) { raw in
                    if let rawBase = raw.baseAddress {
                        memcpy(base.advanced(by: idx * 4), rawBase, 4)
                    }
                }
            }
        }
        try writer.write(data)
    }

    private static func writeCursor(
        nextPosition: Int, ownedKVRows: Int, replicatedKVRows: Int, indexerRows: Int,
        to writer: SnapshotWriter
    ) throws {
        try writeI32(nextPosition, to: writer)
        try writeI32(ownedKVRows, to: writer)
        try writeI32(replicatedKVRows, to: writer)
        try writeI32(indexerRows, to: writer)
    }

    private static func writeSparse(
        _ sparse: NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot, to writer: SnapshotWriter
    ) throws {
        try writeU16Array(sparse.replicatedK, to: writer)
        try writeU16Array(sparse.replicatedV, to: writer)
        try writeU16Array(sparse.ownedK, to: writer)
        try writeU16Array(sparse.ownedV, to: writer)
        try writeU16Array(sparse.indexerKeys, to: writer)
    }

    private static func writeSnapshot(
        _ snap: NanoPrefixCacheSnapshot, ttlSeconds: Double, to writer: SnapshotWriter
    ) throws {
        try writeIntArray(snap.tokenIDs, to: writer)
        try writeF64(ttlSeconds, to: writer)
        try writeF64(snap.createdAt.timeIntervalSince1970, to: writer)
        try writeU8(snap.isPinned ? 1 : 0, to: writer)
        try writeU16Array(snap.finalWideStreamsBF16, to: writer)

        try writeU32(UInt32(snap.gdpSnapshots.count), to: writer)
        for gdp in snap.gdpSnapshots {
            try writeFloatArray(gdp.qConv, to: writer)
            try writeFloatArray(gdp.kConv, to: writer)
            try writeFloatArray(gdp.vConv, to: writer)
            try writeFloatArray(gdp.recurrent, to: writer)
        }
        try writeIntArray(snap.sparseOwnedCounts, to: writer)
        try writeIntArray(snap.sparseReplicatedCounts, to: writer)

        if let cursor = snap.mtpCursor {
            try writeU8(1, to: writer)
            try writeCursor(
                nextPosition: cursor.nextPosition, ownedKVRows: cursor.ownedKVRows,
                replicatedKVRows: cursor.replicatedKVRows, indexerRows: cursor.indexerRows,
                to: writer)
        } else {
            try writeU8(0, to: writer)
        }

        if let sparseList = snap.selfContainedSparse {
            try writeU8(1, to: writer)
            try writeU32(UInt32(sparseList.count), to: writer)
            for sparse in sparseList {
                try writeSparse(sparse, to: writer)
            }
        } else {
            try writeU8(0, to: writer)
        }

        if let mtp = snap.selfContainedMTP {
            try writeU8(1, to: writer)
            try writeCursor(
                nextPosition: mtp.cursor.nextPosition, ownedKVRows: mtp.cursor.ownedKVRows,
                replicatedKVRows: mtp.cursor.replicatedKVRows, indexerRows: mtp.cursor.indexerRows,
                to: writer)
            try writeSparse(mtp.sparse, to: writer)
            try writeFloatArray(mtp.finalTargetHidden, to: writer)
        } else {
            try writeU8(0, to: writer)
        }
    }

    private struct Reader {
        let base: UnsafeRawPointer
        let count: Int
        var offset = 0

        mutating func u8() -> UInt8? {
            guard offset + 1 <= count else { return nil }
            let value = base.load(fromByteOffset: offset, as: UInt8.self)
            offset += 1
            return value
        }

        mutating func u32() -> UInt32? {
            guard offset + 4 <= count else { return nil }
            let value = base.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
            offset += 4
            return UInt32(littleEndian: value)
        }

        mutating func u64() -> UInt64? {
            guard offset + 8 <= count else { return nil }
            let value = base.loadUnaligned(fromByteOffset: offset, as: UInt64.self)
            offset += 8
            return UInt64(littleEndian: value)
        }

        mutating func i32() -> Int? {
            guard let raw = u32() else { return nil }
            return Int(Int32(bitPattern: raw))
        }

        mutating func f64() -> Double? {
            guard offset + 8 <= count else { return nil }
            let value = base.loadUnaligned(fromByteOffset: offset, as: UInt64.self)
            offset += 8
            return Double(bitPattern: UInt64(littleEndian: value))
        }

        mutating func take(_ byteCount: Int) -> UnsafeRawPointer? {
            guard byteCount >= 0, offset <= count, byteCount <= count - offset else { return nil }
            let pointer = base.advanced(by: offset)
            offset += byteCount
            return pointer
        }

        mutating func u16Array() -> [UInt16]? {
            guard let rawCount = u32(), rawCount <= UInt32(Int32.max) else { return nil }
            let elementCount = Int(rawCount)
            guard elementCount <= (count - offset) / MemoryLayout<UInt16>.size,
                let source = take(elementCount * MemoryLayout<UInt16>.size)
            else { return nil }
            var out = [UInt16](repeating: 0, count: elementCount)
            for idx in 0..<elementCount {
                let value = source.loadUnaligned(fromByteOffset: idx * 2, as: UInt16.self)
                out[idx] = UInt16(littleEndian: value)
            }
            return out
        }

        mutating func floatArray() -> [Float]? {
            guard let rawCount = u32(), rawCount <= UInt32(Int32.max) else { return nil }
            let elementCount = Int(rawCount)
            guard elementCount <= (count - offset) / MemoryLayout<Float>.size,
                let source = take(elementCount * MemoryLayout<Float>.size)
            else { return nil }
            var out = [Float](repeating: 0, count: elementCount)
            for idx in 0..<elementCount {
                let bits = source.loadUnaligned(fromByteOffset: idx * 4, as: UInt32.self)
                out[idx] = Float(bitPattern: UInt32(littleEndian: bits))
            }
            return out
        }

        mutating func intArray() -> [Int]? {
            guard let rawCount = u32(), rawCount <= UInt32(Int32.max) else { return nil }
            let elementCount = Int(rawCount)
            guard elementCount <= (count - offset) / MemoryLayout<Int32>.size,
                let source = take(elementCount * MemoryLayout<Int32>.size)
            else { return nil }
            var out = [Int](repeating: 0, count: elementCount)
            for idx in 0..<elementCount {
                let value = source.loadUnaligned(
                    fromByteOffset: idx * MemoryLayout<Int32>.size, as: Int32.self)
                out[idx] = Int(Int32(littleEndian: value))
            }
            return out
        }

        mutating func cursor() -> NanoMTPDraftEngine.CursorSnapshot? {
            guard let nextPosition = i32(), let ownedKVRows = i32(),
                let replicatedKVRows = i32(), let indexerRows = i32()
            else { return nil }
            guard nextPosition >= 0, ownedKVRows >= 0, replicatedKVRows >= 0, indexerRows >= 0
            else { return nil }
            return NanoMTPDraftEngine.CursorSnapshot(
                nextPosition: nextPosition, ownedKVRows: ownedKVRows,
                replicatedKVRows: replicatedKVRows, indexerRows: indexerRows)
        }

        mutating func sparse() -> NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot? {
            guard let replicatedK = u16Array(), let replicatedV = u16Array(),
                let ownedK = u16Array(), let ownedV = u16Array(),
                let indexerKeys = u16Array()
            else { return nil }
            return NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
                replicatedK: replicatedK, replicatedV: replicatedV,
                ownedK: ownedK, ownedV: ownedV, indexerKeys: indexerKeys)
        }
    }

    static func decode(_ data: Data) -> NanoPrefixCacheSnapshot? {
        data.withUnsafeBytes { raw -> NanoPrefixCacheSnapshot? in
            guard let base = raw.baseAddress, raw.count >= headerBytes + digestBytes else {
                return nil
            }
            var header = Reader(base: base, count: raw.count)
            for byte in magic where header.u8() != byte {
                return nil
            }
            guard let version = header.u32(), version == formatVersion,
                let payloadLengthRaw = header.u64(), payloadLengthRaw <= UInt64(Int32.max)
            else { return nil }
            let payloadLength = Int(payloadLengthRaw)
            let digestOffset = headerBytes + payloadLength
            guard digestOffset >= headerBytes,
                digestOffset + digestBytes <= raw.count
            else { return nil }
            let storedDigest = Data(
                bytes: base.advanced(by: digestOffset), count: digestBytes)
            let payloadPointer = base.advanced(by: headerBytes)
            let payloadData = Data(
                bytesNoCopy: UnsafeMutableRawPointer(mutating: payloadPointer),
                count: payloadLength, deallocator: .none)
            guard Data(SHA256.hash(data: payloadData)) == storedDigest else { return nil }
            if raw.count > digestOffset + digestBytes {
                let tail = UnsafeRawBufferPointer(
                    start: base.advanced(by: digestOffset + digestBytes),
                    count: raw.count - digestOffset - digestBytes)
                guard tail.allSatisfy({ $0 == 0 }) else { return nil }
            }
            var reader = Reader(base: payloadPointer, count: payloadLength)
            guard let tokenIDs = reader.intArray(), tokenIDs.count <= 1_000_000,
                let ttlSeconds = reader.f64(), ttlSeconds.isFinite, ttlSeconds > 0,
                let createdAtRaw = reader.f64(), createdAtRaw.isFinite, createdAtRaw > 0,
                let pinnedFlag = reader.u8(),
                let finalWideStreamsBF16 = reader.u16Array(),
                let gdpCountRaw = reader.u32()
            else { return nil }
            let gdpCount = Int(gdpCountRaw)
            // Each GDP block needs four array length headers (16 bytes) minimum.
            guard gdpCount <= 64, gdpCount <= (payloadLength - reader.offset) / 16 else { return nil }
            var gdpSnapshots: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])] = []
            gdpSnapshots.reserveCapacity(gdpCount)
            for _ in 0..<gdpCount {
                guard let q = reader.floatArray(), let k = reader.floatArray(),
                    let v = reader.floatArray(), let r = reader.floatArray()
                else { return nil }
                gdpSnapshots.append((qConv: q, kConv: k, vConv: v, recurrent: r))
            }
            guard let sparseOwnedCounts = reader.intArray(),
                let sparseReplicatedCounts = reader.intArray(),
                let hasMTPCursor = reader.u8(), hasMTPCursor <= 1
            else { return nil }
            let mtpCursor: NanoMTPDraftEngine.CursorSnapshot?
            if hasMTPCursor != 0 {
                guard let cursor = reader.cursor() else { return nil }
                mtpCursor = cursor
            } else {
                mtpCursor = nil
            }
            guard let hasSparse = reader.u8(), hasSparse <= 1 else { return nil }
            let selfContainedSparse: [NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot]?
            if hasSparse != 0 {
                guard let sparseCountRaw = reader.u32(), sparseCountRaw <= 64 else { return nil }
                // Five array headers (5 x 4 bytes) are required per sparse block; validate before reserving.
                let remaining = payloadLength - reader.offset
                guard Int(sparseCountRaw) <= remaining / 20 else { return nil }
                var sparseList: [NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot] = []
                sparseList.reserveCapacity(Int(sparseCountRaw))
                for _ in 0..<Int(sparseCountRaw) {
                    guard let sparse = reader.sparse() else { return nil }
                    sparseList.append(sparse)
                }
                selfContainedSparse = sparseList
            } else {
                selfContainedSparse = nil
            }
            guard let hasMTP = reader.u8(), hasMTP <= 1 else { return nil }
            let selfContainedMTP: NanoPrefixCacheSnapshot.ShortContextMTPSnapshot?
            if hasMTP != 0 {
                guard let cursor = reader.cursor(),
                    let sparse = reader.sparse(),
                    let finalTargetHidden = reader.floatArray()
                else { return nil }
                selfContainedMTP = NanoPrefixCacheSnapshot.ShortContextMTPSnapshot(
                    cursor: cursor, sparse: sparse, finalTargetHidden: finalTargetHidden)
            } else {
                selfContainedMTP = nil
            }
            guard reader.offset == payloadLength else { return nil }
            return NanoPrefixCacheSnapshot(
                tokenIDs: tokenIDs,
                createdAt: Date(timeIntervalSince1970: createdAtRaw),
                ttlSeconds: ttlSeconds,
                isPinned: pinnedFlag != 0,
                finalWideStreamsBF16: finalWideStreamsBF16,
                gdpSnapshots: gdpSnapshots,
                sparseOwnedCounts: sparseOwnedCounts,
                sparseReplicatedCounts: sparseReplicatedCounts,
                mtpCursor: mtpCursor,
                selfContainedSparse: selfContainedSparse,
                selfContainedMTP: selfContainedMTP)
        }
    }

    static func key(tokenIDs: [Int]) -> String {
        TTDDCacheKey.prefixHash(tokenIDs: tokenIDs)
    }

    static func store(
        _ snap: NanoPrefixCacheSnapshot,
        expertWarmByBlock: [Int: [Int]]? = nil,
        cache: TTDDCacheStore = .shared
    ) {
        guard snap.selfContainedSparse != nil, cache.enabled, cache.operational else { return }
        let kind: TTDDCacheKind = snap.isPinned ? .prefixSnapshot : .prefixTrie
        let key = key(tokenIDs: snap.tokenIDs)
        let ttl = max(1, snap.ttlSeconds)
        // Per-key single-flight guard instead of a global `storeLock`, so serializing, SHA-256 hashing,
        // and `fsync` of a 20–60 MiB snapshot file never block unrelated prefix keys or readers.
        let flightID = "\(cache.directory.standardizedFileURL.path)|\(kind.rawValue)|\(key)"
        _ = inFlightStores.begin(flightID)
        defer { inFlightStores.end(flightID) }
        if cache.contains(kind, key: key) {
            storeWarmMetadata(
                expertWarmByBlock: expertWarmByBlock, key: key, ttl: ttl, cache: cache)
            return
        }
        let tmpURL = cache.temporaryBlobURL()
        let stored: Bool
        do {
            guard FileManager.default.createFile(atPath: tmpURL.path, contents: nil) else {
                return
            }
            let handle = try FileHandle(forWritingTo: tmpURL)
            var handleClosed = false
            defer {
                if !handleClosed { try? handle.close() }
            }
            _ = Darwin.fcntl(handle.fileDescriptor, F_NOCACHE, 1)
            var header = Data()
            header.append(contentsOf: magic)
            var version = formatVersion.littleEndian
            withUnsafeBytes(of: &version) { header.append(contentsOf: $0) }
            var zeroLength: UInt64 = 0
            withUnsafeBytes(of: &zeroLength) { header.append(contentsOf: $0) }
            try handle.write(contentsOf: header)
            let writer = SnapshotWriter(handle: handle)
            try writeSnapshot(snap, ttlSeconds: ttl, to: writer)
            try handle.write(contentsOf: writer.finalDigest())
            let unpadded = headerBytes + Int(writer.payloadBytes) + digestBytes
            let padding = (fileAlignment - (unpadded % fileAlignment)) % fileAlignment
            if padding > 0 {
                try handle.write(contentsOf: Data(count: padding))
            }
            var payloadLength = writer.payloadBytes.littleEndian
            let lengthData = Data(bytes: &payloadLength, count: 8)
            try handle.seek(toOffset: UInt64(headerBytes - 8))
            try handle.write(contentsOf: lengthData)
            try handle.synchronize()
            try handle.close()
            handleClosed = true
            let attributes = try FileManager.default.attributesOfItem(atPath: tmpURL.path)
            let bytes = (attributes[.size] as? NSNumber)?.int64Value ?? 0
            stored = cache.registerFile(
                kind, key: key, fileURL: tmpURL, bytes: bytes,
                ttlSeconds: ttl, tokenIDs: snap.tokenIDs)
        } catch {
            try? FileManager.default.removeItem(at: tmpURL)
            return
        }
        guard stored else {
            try? FileManager.default.removeItem(at: tmpURL)
            return
        }
        storeWarmMetadata(expertWarmByBlock: expertWarmByBlock, key: key, ttl: ttl, cache: cache)
    }

    private static func storeWarmMetadata(
        expertWarmByBlock: [Int: [Int]]?,
        key: String,
        ttl: Double,
        cache: TTDDCacheStore
    ) {
        guard let warm = expertWarmByBlock, !warm.isEmpty,
            let warmData = try? JSONEncoder().encode(warm)
        else { return }
        // Expert-warm metadata shares the snapshot TTL and lifetime; no duplicate token_ids blob.
        _ = cache.putData(
            .expertWarm, key: key, data: warmData,
            ttlSeconds: ttl, tokenIDs: nil, recordEntryMetrics: true)
    }

    static func containsSnapshot(tokenIDs: [Int], isPinned: Bool, cache: TTDDCacheStore = .shared) -> Bool {
        let kind: TTDDCacheKind = isPinned ? .prefixSnapshot : .prefixTrie
        return cache.contains(kind, key: key(tokenIDs: tokenIDs))
    }

    static func loadLongestEntry(
        promptTokens: [Int],
        minTokenCount: Int = 0,
        maxTokenCount: Int? = nil,
        cache: TTDDCacheStore = .shared
    ) -> LoadedSnapshot? {
        let floor = max(1, minTokenCount)
        let cap = maxTokenCount ?? Int.max
        guard cap >= floor else { return nil }
        // `cache.longestPrefixMatch` reads blob files outside `cache.lock`, and `decode(_:)` verifies
        // SHA-256 + parses purely on thread-local `Data` with no global `loadLock` serialization.
        while true {
            guard let match = cache.longestPrefixMatch(
                kinds: [.prefixSnapshot, .prefixTrie], promptTokens: promptTokens,
                minTokenCount: minTokenCount, maxTokenCount: cap)
            else { return nil }
            if let snapshot = decode(match.data) {
                return LoadedSnapshot(snapshot: snapshot, kind: match.kind, key: match.key)
            }
            // Corrupt/incompatible candidate: discard it and continue with the next-best snapshot
            // (same length first, then shorter) instead of failing the whole restore.
            cache.discard(match.kind, key: match.key)
        }
    }

    static func loadLongest(
        promptTokens: [Int],
        minTokenCount: Int = 0,
        maxTokenCount: Int? = nil,
        cache: TTDDCacheStore = .shared
    ) -> NanoPrefixCacheSnapshot? {
        loadLongestEntry(
            promptTokens: promptTokens, minTokenCount: minTokenCount,
            maxTokenCount: maxTokenCount, cache: cache)?.snapshot
    }

    static func discardInvalidEntry(
        kind: TTDDCacheKind,
        key: String,
        cache: TTDDCacheStore = .shared
    ) {
        cache.discard(kind, key: key)
    }

    static func recordRestoreMetric(
        for snap: NanoPrefixCacheSnapshot?,
        kind: TTDDCacheKind? = nil,
        cache: TTDDCacheStore = .shared
    ) {
        guard let snap else {
            // One logical failed restore attempt records one miss (never two correlated misses).
            cache.recordMiss(.prefixSnapshot)
            return
        }
        let resolvedKind = kind ?? (snap.isPinned ? .prefixSnapshot : .prefixTrie)
        cache.recordHit(resolvedKind)
    }

    static func restoreWarmExperts(
        for snap: NanoPrefixCacheSnapshot,
        experts: NanoExpertResidency,
        cache: TTDDCacheStore = .shared
    ) {
        let key = key(tokenIDs: snap.tokenIDs)
        guard let data = cache.fetchData(.expertWarm, key: key) else {
            cache.recordMiss(.expertWarm)
            return
        }
        guard let warm = try? JSONDecoder().decode([String: [Int]].self, from: data) else {
            cache.discard(.expertWarm, key: key)
            cache.recordMiss(.expertWarm)
            return
        }
        var remainingBudget = 32
        var staged = 0
        var alreadyResident = 0
        let numericBlocks = warm.keys.compactMap { Int($0) }.sorted()
        for block in numericBlocks {
            guard let ids = warm[String(block)], !ids.isEmpty else { continue }
            let candidateIDs = Array(ids.prefix(64))
            for eid in candidateIDs where experts.isResidentInL1(block: block, expert: eid) {
                alreadyResident += 1
            }
            guard remainingBudget > 0 else { continue }
            let budgetForBlock = min(remainingBudget, 8)
            let added = experts.enqueueLookaheadPrefetch(
                targetBlock: block,
                predictedIDs: candidateIDs,
                maxCount: budgetForBlock,
                maxL2StageCount: budgetForBlock,
                maxInFlightCap: budgetForBlock)
            staged += added
            remainingBudget -= added
        }
        if staged > 0 || alreadyResident > 0 {
            cache.recordHit(.expertWarm)
        } else {
            cache.recordMiss(.expertWarm)
        }
    }
}
