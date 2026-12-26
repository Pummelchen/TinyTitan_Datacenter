import Core
import Darwin
import Foundation

/// Streaming binary codec and SQLite persistence for `NanoPrefixCacheSnapshot` (ideas #1/#2)
/// plus per-prefix expert warm-preload metadata (idea #3).
enum NanoPrefixCachePersistence {
    private static let magic: [UInt8] = Array("TTDDPX02".utf8)
    private static let loadLock = NSLock()
    private static let storeLock = NSLock()

    static var blockTokens: Int {
        let raw = ProcessInfo.processInfo.environment["TTDD_CACHE_BLOCK_TOKENS"] ?? "2048"
        let parsed = max(64, Int(raw) ?? 2_048)
        return (parsed / 64) * 64
    }

    /// Optional denser checkpoint stride for the first `denseBlockLimitTokens`
    /// (off by default; each checkpoint carries ~19 MiB of fixed GDP state).
    static var denseBlockTokens: Int? {
        let raw = ProcessInfo.processInfo.environment["TTDD_CACHE_DENSE_BLOCK_TOKENS"] ?? "0"
        guard let parsed = Int(raw), parsed >= 64 else { return nil }
        let rounded = (parsed / 64) * 64
        return rounded > 0 && rounded < blockTokens ? rounded : nil
    }

    static var denseBlockLimitTokens: Int {
        let raw = ProcessInfo.processInfo.environment["TTDD_CACHE_DENSE_LIMIT_TOKENS"] ?? "32768"
        return max(64, Int(raw) ?? 32_768)
    }

    static func isBlockCheckpointTokenCount(_ count: Int) -> Bool {
        guard count > 0 else { return false }
        if NanoDistributedBackend.pinnedPrefixMilestones.contains(count) { return false }
        if count % blockTokens == 0 { return true }
        if let dense = denseBlockTokens, count <= denseBlockLimitTokens,
            count % dense == 0
        {
            return true
        }
        return false
    }

    // MARK: - Streaming binary codec

    private static func writeU8(_ value: UInt8, to handle: FileHandle) throws {
        var v = value
        try handle.write(contentsOf: Data(bytes: &v, count: 1))
    }

    private static func writeU32(_ value: UInt32, to handle: FileHandle) throws {
        var v = value.littleEndian
        try handle.write(contentsOf: Data(bytes: &v, count: 4))
    }

    private static func writeI32(_ value: Int, to handle: FileHandle) throws {
        try writeU32(UInt32(bitPattern: Int32(clamping: value)), to: handle)
    }

    private static func writeF64(_ value: Double, to handle: FileHandle) throws {
        var bits = value.bitPattern.littleEndian
        try handle.write(contentsOf: Data(bytes: &bits, count: 8))
    }

    private static func writeU16Array(_ values: [UInt16], to handle: FileHandle) throws {
        try writeU32(UInt32(values.count), to: handle)
        guard !values.isEmpty else { return }
        try values.withUnsafeBufferPointer { buf in
            try handle.write(contentsOf: Data(buffer: buf))
        }
    }

    private static func writeFloatArray(_ values: [Float], to handle: FileHandle) throws {
        try writeU32(UInt32(values.count), to: handle)
        guard !values.isEmpty else { return }
        try values.withUnsafeBufferPointer { buf in
            try handle.write(contentsOf: Data(buffer: buf))
        }
    }

    private static func writeIntArray(_ values: [Int], to handle: FileHandle) throws {
        let converted = values.map { Int32(clamping: $0) }
        try writeU32(UInt32(converted.count), to: handle)
        guard !converted.isEmpty else { return }
        try converted.withUnsafeBufferPointer { buf in
            try handle.write(contentsOf: Data(buffer: buf))
        }
    }

    private static func writeCursor(
        nextPosition: Int, ownedKVRows: Int, replicatedKVRows: Int, indexerRows: Int,
        to handle: FileHandle
    ) throws {
        try writeI32(nextPosition, to: handle)
        try writeI32(ownedKVRows, to: handle)
        try writeI32(replicatedKVRows, to: handle)
        try writeI32(indexerRows, to: handle)
    }

    private static func writeSparse(
        _ sparse: NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot, to handle: FileHandle
    ) throws {
        try writeU16Array(sparse.replicatedK, to: handle)
        try writeU16Array(sparse.replicatedV, to: handle)
        try writeU16Array(sparse.ownedK, to: handle)
        try writeU16Array(sparse.ownedV, to: handle)
        try writeU16Array(sparse.indexerKeys, to: handle)
    }

    private static func writeSnapshot(_ snap: NanoPrefixCacheSnapshot, to handle: FileHandle) throws {
        for byte in magic {
            try writeU8(byte, to: handle)
        }
        try writeU32(1, to: handle)
        try writeIntArray(snap.tokenIDs, to: handle)
        try writeF64(snap.ttlSeconds, to: handle)
        try writeU8(snap.isPinned ? 1 : 0, to: handle)
        try writeU16Array(snap.finalWideStreamsBF16, to: handle)

        try writeU32(UInt32(snap.gdpSnapshots.count), to: handle)
        for gdp in snap.gdpSnapshots {
            try writeFloatArray(gdp.qConv, to: handle)
            try writeFloatArray(gdp.kConv, to: handle)
            try writeFloatArray(gdp.vConv, to: handle)
            try writeFloatArray(gdp.recurrent, to: handle)
        }
        try writeIntArray(snap.sparseOwnedCounts, to: handle)
        try writeIntArray(snap.sparseReplicatedCounts, to: handle)

        if let cursor = snap.mtpCursor {
            try writeU8(1, to: handle)
            try writeCursor(
                nextPosition: cursor.nextPosition, ownedKVRows: cursor.ownedKVRows,
                replicatedKVRows: cursor.replicatedKVRows, indexerRows: cursor.indexerRows,
                to: handle)
        } else {
            try writeU8(0, to: handle)
        }

        if let sparseList = snap.selfContainedSparse {
            try writeU8(1, to: handle)
            try writeU32(UInt32(sparseList.count), to: handle)
            for sparse in sparseList {
                try writeSparse(sparse, to: handle)
            }
        } else {
            try writeU8(0, to: handle)
        }

        if let mtp = snap.selfContainedMTP {
            try writeU8(1, to: handle)
            try writeCursor(
                nextPosition: mtp.cursor.nextPosition, ownedKVRows: mtp.cursor.ownedKVRows,
                replicatedKVRows: mtp.cursor.replicatedKVRows,
                indexerRows: mtp.cursor.indexerRows, to: handle)
            try writeSparse(mtp.sparse, to: handle)
            try writeFloatArray(mtp.finalTargetHidden, to: handle)
        } else {
            try writeU8(0, to: handle)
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
            if elementCount > 0 {
                out.withUnsafeMutableBytes { dst in
                    if let base = dst.baseAddress { memcpy(base, source, dst.count) }
                }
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
            if elementCount > 0 {
                out.withUnsafeMutableBytes { dst in
                    if let base = dst.baseAddress { memcpy(base, source, dst.count) }
                }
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
            guard let base = raw.baseAddress else { return nil }
            var reader = Reader(base: base, count: raw.count)
            for byte in magic where reader.u8() != byte {
                return nil
            }
            guard let version = reader.u32(), version == 1,
                let tokenIDs = reader.intArray(),
                let ttlSeconds = reader.f64(),
                let pinnedFlag = reader.u8(),
                let finalWideStreamsBF16 = reader.u16Array(),
                let gdpCountRaw = reader.u32()
            else { return nil }
            let gdpCount = Int(gdpCountRaw)
            guard gdpCount <= (raw.count - reader.offset) / 16 else { return nil }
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
                let hasMTPCursor = reader.u8()
            else { return nil }
            let mtpCursor: NanoMTPDraftEngine.CursorSnapshot?
            if hasMTPCursor != 0 {
                guard let cursor = reader.cursor() else { return nil }
                mtpCursor = cursor
            } else {
                mtpCursor = nil
            }
            guard let hasSparse = reader.u8() else { return nil }
            let selfContainedSparse: [NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot]?
            if hasSparse != 0 {
                guard let sparseCountRaw = reader.u32(), sparseCountRaw <= UInt32(Int32.max)
                else { return nil }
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
            guard let hasMTP = reader.u8() else { return nil }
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
            guard reader.offset == raw.count else { return nil }
            return NanoPrefixCacheSnapshot(
                tokenIDs: tokenIDs,
                createdAt: Date(),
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
        guard snap.selfContainedSparse != nil, cache.enabled else { return }
        storeLock.lock()
        defer { storeLock.unlock() }
        let kind: TTDDCacheKind = snap.isPinned ? .prefixSnapshot : .prefixTrie
        let key = key(tokenIDs: snap.tokenIDs)
        if cache.contains(kind, key: key) { return }
        let ttl = max(1, snap.ttlSeconds)
        let tmpURL = cache.temporaryBlobURL()
        let stored: Bool
        do {
            guard FileManager.default.createFile(atPath: tmpURL.path, contents: nil) else {
                return
            }
            let handle = try FileHandle(forWritingTo: tmpURL)
            _ = Darwin.fcntl(handle.fileDescriptor, F_NOCACHE, 1)
            try writeSnapshot(snap, to: handle)
            try handle.close()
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
        if let warm = expertWarmByBlock, !warm.isEmpty,
            let warmData = try? JSONEncoder().encode(warm)
        {
            cache.putData(
                .expertWarm, key: key, data: warmData,
                ttlSeconds: snap.isPinned ? max(ttl, 30 * 24 * 3600) : ttl,
                tokenIDs: snap.tokenIDs, recordEntryMetrics: true)
        }
    }

    static func containsSnapshot(tokenIDs: [Int], isPinned: Bool, cache: TTDDCacheStore = .shared) -> Bool {
        let kind: TTDDCacheKind = isPinned ? .prefixSnapshot : .prefixTrie
        return cache.contains(kind, key: key(tokenIDs: tokenIDs))
    }

    static func loadLongest(
        promptTokens: [Int],
        minTokenCount: Int = 0,
        cache: TTDDCacheStore = .shared
    ) -> NanoPrefixCacheSnapshot? {
        loadLock.lock()
        defer { loadLock.unlock() }
        guard let match = cache.longestPrefixMatch(
            kinds: [.prefixSnapshot, .prefixTrie], promptTokens: promptTokens,
            minTokenCount: minTokenCount)
        else { return nil }
        guard let snapshot = decode(match.data) else {
            cache.discard(match.kind, key: match.key)
            return nil
        }
        return snapshot
    }

    static func recordRestoreMetric(
        for snap: NanoPrefixCacheSnapshot?, cache: TTDDCacheStore = .shared
    ) {
        guard let snap else {
            cache.recordMiss(.prefixSnapshot)
            cache.recordMiss(.prefixTrie)
            return
        }
        if snap.isPinned {
            cache.recordHit(.prefixSnapshot)
        } else if snap.selfContainedSparse != nil,
            isBlockCheckpointTokenCount(snap.tokenIDs.count)
        {
            cache.recordHit(.prefixTrie)
        } else {
            cache.recordMiss(.prefixTrie)
        }
    }

    static func restoreWarmExperts(
        for snap: NanoPrefixCacheSnapshot,
        experts: NanoExpertResidency,
        cache: TTDDCacheStore = .shared
    ) {
        let key = key(tokenIDs: snap.tokenIDs)
        guard let data = cache.lookupData(.expertWarm, key: key),
            let warm = try? JSONDecoder().decode([String: [Int]].self, from: data)
        else {
            return
        }
        var remainingBudget = 32
        for (blockString, ids) in warm.sorted(by: { $0.key < $1.key }) {
            guard remainingBudget > 0, let block = Int(blockString) else { continue }
            let take = min(ids.count, 4, remainingBudget)
            guard take > 0 else { continue }
            experts.enqueueLookaheadPrefetch(
                targetBlock: block,
                predictedIDs: Array(ids.prefix(take)),
                maxCount: take,
                maxL2StageCount: 0,
                maxInFlightCap: 16)
            remainingBudget -= take
        }
    }
}
