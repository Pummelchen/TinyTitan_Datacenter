import Core
import Darwin
import Foundation
import Metal
import MetalBackend
import Package

/// Bounded zero-swap DCP sparse-MQA KV store for one sparse decoder block.
///
/// Combines:
/// 1. An `F_NOCACHE` `pread`/`pwrite` per-layer SSD row file (`544 B/row` in default `8`-bit `q8Group64`,
///    `288 B/row` in `4`-bit `q4Group64`, or `1,024 B/row` in `16`-bit `bf16`) so long contexts
///    (`16K` .. `256K` .. `1M`) never grow heap RAM or macOS UBC page cache.
/// 2. A fixed-capacity hot-row ring buffer (`hotCapacity` owned rows/rank, default `4,096` on single-stream
///    and q8 multi-session slots `0..3` [`8,192` with `TTDD_NANO_KV_EXPAND_HOT=1`], covering `16,384`
///    [`32,768`] global tokens across 4 ranks in RAM) with **write-back eviction** so single-token decode
///    performs **zero synchronous `pwrite` syscalls** while rows fit in the hot ring, and flushes coalesced
///    `16`-row runs when evicting older dirty slots.
/// 3. A direct-mapped C3 cold-row working-set cache (`coldCacheCapacity`, default `1,024` rows/store,
///    accounted in `residentMemoryBytes`) so non-promoting `preadEncodedColdRowsParallel`/`preadColdRowsParallel`
///    avoid repeated SSD reads without evicting hot-ring rows.
/// 4. A fixed `2,048`-row GPU-shared `replicatedKV` buffer for the short-context (`<= 2,048`) all-visible
///    fast path that skips cross-rank query/partial gathers.
///
/// ### Thread-Confinement Contract (`NB-127`)
/// Mutating and row-gathering methods are confined to the owning rank's single inference thread
/// (`assertOwnerThread()`). Read-only telemetry properties (`residentMemoryBytes`, `fileURL`, `compressionMode`)
/// depend only on immutable init-time constants and are safe to query from the 2-second KV stats timer.
public final class NanoSparseKVStore: @unchecked Sendable {
    public static let headDim = 256
    public static let halfRowBytes = headDim * 2 // 512 B
    public static let fullRowBytes = halfRowBytes * 2 // 1,024 B
    public static let allVisibleLimit = 2_048
    /// Dedicated backing-file namespace tag for `NanoMTPDraftEngine` so MTP KV files (`nano-kv-mtp-...`)
    /// can never collide with target sparse blocks regardless of future block-count geometry (`NB-130`).
    public static let mtpBackingSlotID = -1
    private static let coalesceFlushRows = 16 // 16-row coalesced write-back run (16 KiB in BF16, 8.5 KiB in q8)

    private final class ActiveBackingFileRegistry: @unchecked Sendable {
        let lock = NSLock()
        var paths = Set<String>()

        func claim(_ path: String) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            if paths.contains(path) { return false }
            paths.insert(path)
            return true
        }

        func release(_ path: String) {
            lock.lock()
            paths.remove(path)
            lock.unlock()
        }
    }

    private static let activeBackingFiles = ActiveBackingFileRegistry()

    public let blockIndex: Int
    public let maximumOwnedRows: Int
    public let hotCapacity: Int
    public let compressionMode: NanoKVCompressionMode
    public let fileURL: URL

    /// Fixed `2,048 x 256` BF16 (`1 MiB`) replicated keys for `position < 2,048`.
    public let replicatedKeysBuffer: MTLBuffer
    /// Fixed `2,048 x 256` BF16 (`1 MiB`) replicated values for `position < 2,048`.
    public let replicatedValuesBuffer: MTLBuffer

    private let fd: Int32
    private var ownedRowCount = 0
    private var flushedRowCount = 0
    private var replicatedRowCount = 0
    private var hotTags: [Int]
    private var hotDirty: [Bool]
    private var hotKeys: [UInt16]
    private var hotValues: [UInt16]
    private var hotCompKeys: [UInt8]
    private var hotCompValues: [UInt8]
    private var writeStaging: [UInt8]
    /// DSA cold-row working-set cache (direct-mapped, native encoded full rows). Ordinary host
    /// heap bytes (not wired MTLBuffers); invalidated on reset/rewind.
    private var coldCacheCapacity: Int = 0
    private var coldCacheTags: [Int] = []
    private var coldCacheData: [UInt8] = []
    private let registeredBackingPath: String
    private let ownerLock = NSLock()
    private var ownerThread: ObjectIdentifier?

    /// Verifies single-inference-thread confinement (`NB-127`).
    internal func assertOwnerThread(function: StaticString = #function) {
        let current = ObjectIdentifier(Thread.current)
        ownerLock.lock()
        if let existing = ownerThread {
            ownerLock.unlock()
            precondition(
                existing == current,
                "NanoSparseKVStore[block=\(blockIndex)] cross-thread mutation in \(function)")
        } else {
            ownerThread = current
            ownerLock.unlock()
        }
    }

    public func unbindOwnerThread() {
        ownerLock.lock()
        ownerThread = nil
        ownerLock.unlock()
    }

    public init(
        device: MTLDevice,
        directory: URL,
        blockIndex: Int,
        rank: Int,
        maximumOwnedRows: Int,
        hotCapacity: Int = 512,
        slotID: Int? = nil,
        compressionMode: NanoKVCompressionMode? = nil,
        context: MetalContext? = nil
    ) throws {
        let diskOnlyKV = ProcessInfo.processInfo.environment["TTDD_NANO_KV_DISK_ONLY"] == "1"
        let effectiveHotCapacity = diskOnlyKV ? 1 : hotCapacity
        guard maximumOwnedRows > 0, effectiveHotCapacity > 0,
              (effectiveHotCapacity & (effectiveHotCapacity - 1)) == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore requires positive maximumOwnedRows and power-of-two hotCapacity")
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let fileName: String
        if let slotID {
            if slotID == Self.mtpBackingSlotID {
                fileName = "nano-kv-mtp-r\(rank)-b\(blockIndex).bin"
            } else {
                fileName = "nano-kv-s\(slotID)-r\(rank)-b\(blockIndex).bin"
            }
        } else {
            fileName = "nano-kv-r\(rank)-b\(blockIndex).bin"
        }
        let url = directory.appendingPathComponent(fileName)
        let canonicalPath = url.standardizedFileURL.path
        guard Self.activeBackingFiles.claim(canonicalPath) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "duplicate active NanoSparseKVStore backing file \(canonicalPath)")
        }
        let opened = Darwin.open(
            url.path,
            O_RDWR | O_CREAT | O_TRUNC,
            S_IRUSR | S_IWUSR
        )
        guard opened >= 0 else {
            Self.activeBackingFiles.release(canonicalPath)
            throw Mistral5NanoMetalError.invalidBuffer(
                "failed to open \(url.path) for NanoSparseKVStore: errno \(errno)")
        }
        _ = Darwin.fcntl(opened, F_NOCACHE, 1)

        let resolvedComp = compressionMode ?? NanoKVCompressionMode.fromEnvironment()
        let repLen = Self.allVisibleLimit * resolvedComp.encodedHalfRowBytes
        let repK: MTLBuffer
        let repV: MTLBuffer
        if let context {
            do {
                repK = try context.makeSharedBuffer(byteCount: repLen, pinResident: false, allowHeap: false)
                repV = try context.makeSharedBuffer(byteCount: repLen, pinResident: false, allowHeap: false)
            } catch {
                Darwin.close(opened)
                try? FileManager.default.removeItem(at: url)
                Self.activeBackingFiles.release(canonicalPath)
                throw error
            }
        } else {
            guard
                let rk = device.makeBuffer(length: repLen, options: .storageModeShared),
                let rv = device.makeBuffer(length: repLen, options: .storageModeShared)
            else {
                Darwin.close(opened)
                try? FileManager.default.removeItem(at: url)
                Self.activeBackingFiles.release(canonicalPath)
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate NanoSparseKVStore replicated all-visible buffers")
            }
            repK = rk
            repV = rv
        }

        self.blockIndex = blockIndex
        self.maximumOwnedRows = maximumOwnedRows
        self.hotCapacity = effectiveHotCapacity
        self.compressionMode = resolvedComp
        self.fileURL = url
        self.registeredBackingPath = canonicalPath
        self.fd = opened
        self.replicatedKeysBuffer = repK
        self.replicatedValuesBuffer = repV
        self.hotTags = [Int](repeating: -1, count: effectiveHotCapacity)
        self.hotDirty = [Bool](repeating: false, count: effectiveHotCapacity)
        if resolvedComp == .bf16 {
            self.hotKeys = [UInt16](repeating: 0, count: effectiveHotCapacity * Self.headDim)
            self.hotValues = [UInt16](repeating: 0, count: effectiveHotCapacity * Self.headDim)
            self.hotCompKeys = []
            self.hotCompValues = []
        } else {
            self.hotKeys = []
            self.hotValues = []
            self.hotCompKeys = [UInt8](repeating: 0, count: effectiveHotCapacity * resolvedComp.encodedHalfRowBytes)
            self.hotCompValues = [UInt8](repeating: 0, count: effectiveHotCapacity * resolvedComp.encodedHalfRowBytes)
        }
        self.writeStaging = [UInt8](repeating: 0, count: 64 * resolvedComp.encodedFullRowBytes)
        let rawCacheRows = Int(
            ProcessInfo.processInfo.environment["TTDD_NANO_KV_COLD_CACHE_ROWS"] ?? "") ?? 1_024
        let requested = diskOnlyKV ? 0 : max(0, min(4_096, rawCacheRows))
        if requested > 0 {
            var cap = 1
            while cap < requested { cap <<= 1 }
            self.coldCacheCapacity = cap
            self.coldCacheTags = [Int](repeating: -1, count: cap)
            self.coldCacheData = [UInt8](
                repeating: 0, count: cap * resolvedComp.encodedFullRowBytes)
        }
    }

    private func invalidateColdRowCache() {
        guard coldCacheCapacity > 0 else { return }
        for i in 0..<coldCacheCapacity { coldCacheTags[i] = -1 }
    }

    @inline(__always)
    private func coldCacheLookup(
        row: Int,
        keyRawDst: UnsafeMutableRawPointer,
        valueRawDst: UnsafeMutableRawPointer
    ) -> Bool {
        guard coldCacheCapacity > 0 else { return false }
        let slot = row & (coldCacheCapacity - 1)
        guard coldCacheTags[slot] == row else { return false }
        let half = encodedHalfRowBytes
        let rowStride = encodedFullRowBytes
        let offset = slot * rowStride
        coldCacheData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(keyRawDst, base.advanced(by: offset), half)
            memcpy(valueRawDst, base.advanced(by: offset + half), half)
        }
        return true
    }

    @inline(__always)
    private func coldCacheInsert(
        row: Int,
        keyRawSrc: UnsafeRawPointer,
        valueRawSrc: UnsafeRawPointer
    ) {
        guard coldCacheCapacity > 0 else { return }
        let slot = row & (coldCacheCapacity - 1)
        let half = encodedHalfRowBytes
        let rowStride = encodedFullRowBytes
        let offset = slot * rowStride
        coldCacheData.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(base.advanced(by: offset), keyRawSrc, half)
            memcpy(base.advanced(by: offset + half), valueRawSrc, half)
        }
        coldCacheTags[slot] = row
    }

    public var encodedHalfRowBytes: Int { compressionMode.encodedHalfRowBytes }
    public var encodedFullRowBytes: Int { compressionMode.encodedFullRowBytes }

    /// Total resident GPU (`replicatedKeys/Values`) + CPU hot-ring + C3 cold-row cache bytes owned by this KV store (`NB-129`).
    public var residentMemoryBytes: Int {
        replicatedKeysBuffer.length
            + replicatedValuesBuffer.length
            + (hotCapacity + coldCacheCapacity) * encodedFullRowBytes
    }

    /// Equivalent 16-bit BF16 resident byte footprint at the same `allVisibleLimit`, `hotCapacity`, and `coldCacheCapacity`.
    public var bf16BaselineMemoryBytes: Int {
        2 * (Self.allVisibleLimit * Self.halfRowBytes) + (hotCapacity + coldCacheCapacity) * Self.fullRowBytes
    }

    @inline(__always)
    private func copyEncodedHotSlot(
        _ slot: Int,
        keyRawDst: UnsafeMutableRawPointer,
        valueRawDst: UnsafeMutableRawPointer
    ) {
        let halfStride = compressionMode.encodedHalfRowBytes
        if compressionMode == .bf16 {
            hotKeys.withUnsafeBufferPointer { hk in
                if let src = hk.baseAddress {
                    memcpy(keyRawDst, src.advanced(by: slot * Self.headDim), Self.halfRowBytes)
                }
            }
            hotValues.withUnsafeBufferPointer { hv in
                if let src = hv.baseAddress {
                    memcpy(valueRawDst, src.advanced(by: slot * Self.headDim), Self.halfRowBytes)
                }
            }
        } else {
            hotCompKeys.withUnsafeBytes { hk in
                if let base = hk.baseAddress {
                    memcpy(keyRawDst, base.advanced(by: slot * halfStride), halfStride)
                }
            }
            hotCompValues.withUnsafeBytes { hv in
                if let base = hv.baseAddress {
                    memcpy(valueRawDst, base.advanced(by: slot * halfStride), halfStride)
                }
            }
        }
    }

    @inline(__always)
    private func storeHotSlot(_ slot: Int, keyBF16: UnsafePointer<UInt16>, valueBF16: UnsafePointer<UInt16>) {
        if compressionMode == .bf16 {
            hotKeys.withUnsafeMutableBufferPointer { hk in
                if let dst = hk.baseAddress {
                    memcpy(dst.advanced(by: slot * Self.headDim), keyBF16, Self.halfRowBytes)
                }
            }
            hotValues.withUnsafeMutableBufferPointer { hv in
                if let dst = hv.baseAddress {
                    memcpy(dst.advanced(by: slot * Self.headDim), valueBF16, Self.halfRowBytes)
                }
            }
        } else {
            let stride = compressionMode.encodedHalfRowBytes
            hotCompKeys.withUnsafeMutableBytes { hk in
                if let base = hk.baseAddress {
                    compressionMode.packHalfRow(fromBF16: keyBF16, into: base.advanced(by: slot * stride))
                }
            }
            hotCompValues.withUnsafeMutableBytes { hv in
                if let base = hv.baseAddress {
                    compressionMode.packHalfRow(fromBF16: valueBF16, into: base.advanced(by: slot * stride))
                }
            }
        }
    }

    @inline(__always)
    private func loadHotSlot(_ slot: Int, keyDst: UnsafeMutablePointer<UInt16>, valueDst: UnsafeMutablePointer<UInt16>) {
        if compressionMode == .bf16 {
            hotKeys.withUnsafeBufferPointer { hk in
                if let src = hk.baseAddress {
                    memcpy(keyDst, src.advanced(by: slot * Self.headDim), Self.halfRowBytes)
                }
            }
            hotValues.withUnsafeBufferPointer { hv in
                if let src = hv.baseAddress {
                    memcpy(valueDst, src.advanced(by: slot * Self.headDim), Self.halfRowBytes)
                }
            }
        } else {
            let stride = compressionMode.encodedHalfRowBytes
            hotCompKeys.withUnsafeBytes { hk in
                if let base = hk.baseAddress {
                    compressionMode.unpackHalfRow(from: base.advanced(by: slot * stride), intoBF16: keyDst)
                }
            }
            hotCompValues.withUnsafeBytes { hv in
                if let base = hv.baseAddress {
                    compressionMode.unpackHalfRow(from: base.advanced(by: slot * stride), intoBF16: valueDst)
                }
            }
        }
    }

    @inline(__always)
    private func copyEncodedHotSlotToDiskStage(_ slot: Int, into dst: UnsafeMutableRawPointer) {
        let halfStride = compressionMode.encodedHalfRowBytes
        if compressionMode == .bf16 {
            hotKeys.withUnsafeBufferPointer { hk in
                if let src = hk.baseAddress {
                    memcpy(dst, src.advanced(by: slot * Self.headDim), Self.halfRowBytes)
                }
            }
            hotValues.withUnsafeBufferPointer { hv in
                if let src = hv.baseAddress {
                    memcpy(dst.advanced(by: Self.halfRowBytes), src.advanced(by: slot * Self.headDim), Self.halfRowBytes)
                }
            }
        } else {
            hotCompKeys.withUnsafeBytes { hk in
                if let src = hk.baseAddress {
                    memcpy(dst, src.advanced(by: slot * halfStride), halfStride)
                }
            }
            hotCompValues.withUnsafeBytes { hv in
                if let src = hv.baseAddress {
                    memcpy(dst.advanced(by: halfStride), src.advanced(by: slot * halfStride), halfStride)
                }
            }
        }
    }

    @inline(__always)
    private func storeEncodedDiskRowAndUnpack(
        from src: UnsafeRawPointer,
        intoHotSlot slot: Int?,
        keyDst: UnsafeMutablePointer<UInt16>,
        valueDst: UnsafeMutablePointer<UInt16>
    ) {
        let halfStride = compressionMode.encodedHalfRowBytes
        compressionMode.unpackHalfRow(from: src, intoBF16: keyDst)
        compressionMode.unpackHalfRow(from: src.advanced(by: halfStride), intoBF16: valueDst)
        if let slot {
            if compressionMode == .bf16 {
                hotKeys.withUnsafeMutableBufferPointer { hk in
                    if let dst = hk.baseAddress {
                        memcpy(dst.advanced(by: slot * Self.headDim), keyDst, Self.halfRowBytes)
                    }
                }
                hotValues.withUnsafeMutableBufferPointer { hv in
                    if let dst = hv.baseAddress {
                        memcpy(dst.advanced(by: slot * Self.headDim), valueDst, Self.halfRowBytes)
                    }
                }
            } else {
                hotCompKeys.withUnsafeMutableBytes { hk in
                    if let dst = hk.baseAddress {
                        memcpy(dst.advanced(by: slot * halfStride), src, halfStride)
                    }
                }
                hotCompValues.withUnsafeMutableBytes { hv in
                    if let dst = hv.baseAddress {
                        memcpy(dst.advanced(by: slot * halfStride), src.advanced(by: halfStride), halfStride)
                    }
                }
            }
        }
    }

    deinit {
        if fd >= 0 {
            Darwin.close(fd)
        }
        try? FileManager.default.removeItem(at: fileURL)
        Self.activeBackingFiles.release(registeredBackingPath)
    }

    public var localCount: Int { ownedRowCount }
    public var allVisibleCount: Int { replicatedRowCount }

    /// Captures the first `replicatedRows` (`<= 2,048`) all-visible K/V rows and `ownedRows` (`<= ownedRowCount`)
    /// local rows into compact native-encoded CPU arrays (`~0.80 MiB/block` at 2K tokens in `8`-bit default).
    /// Supports both hot-ring rows and (`ownedRows > hotCapacity`, mid-chunk `ownedRows < ownedRowCount`, or
    /// cold-promoted `hotTags[slot] != row`) `F_NOCACHE` SSD rows (`NB-126`) so pinned and block-checkpoint
    /// snapshots capture and restore with zero re-quantization drift!
    public func captureShortContextSnapshot(
        ownedRows: Int,
        replicatedRows: Int
    ) -> (replicatedK: [UInt16], replicatedV: [UInt16], ownedK: [UInt16], ownedV: [UInt16])? {
        assertOwnerThread()
        guard ownedRows >= 0, ownedRows <= min(ownedRowCount, maximumOwnedRows),
            replicatedRows >= 0, replicatedRows <= min(replicatedRowCount, Self.allVisibleLimit)
        else {
            return nil
        }
        let halfBytes = compressionMode.encodedHalfRowBytes
        let halfWords = halfBytes / 2
        let rowBytes = compressionMode.encodedFullRowBytes
        let repWords = replicatedRows * halfWords
        var repK = [UInt16](repeating: 0, count: repWords)
        var repV = [UInt16](repeating: 0, count: repWords)
        if replicatedRows > 0 {
            memcpy(&repK, replicatedKeysBuffer.contents(), replicatedRows * halfBytes)
            memcpy(&repV, replicatedValuesBuffer.contents(), replicatedRows * halfBytes)
        }
        if ownedRows == 0 {
            return (repK, repV, [], [])
        }

        let mask = hotCapacity - 1
        var needsDiskRead = false
        for row in 0..<ownedRows where hotTags[row & mask] != row {
            needsDiskRead = true
            break
        }
        if needsDiskRead {
            do {
                try flushAllDirty()
            } catch {
                return nil
            }
        }

        var ownK = [UInt16](repeating: 0, count: ownedRows * halfWords)
        var ownV = [UInt16](repeating: 0, count: ownedRows * halfWords)
        var ok = true
        ownK.withUnsafeMutableBytes { dk in
            ownV.withUnsafeMutableBytes { dv in
                guard let dkBase = dk.baseAddress, let dvBase = dv.baseAddress else {
                    ok = false
                    return
                }
                var diskRanges: [(start: Int, count: Int)] = []
                var row = 0
                while row < ownedRows {
                    let slot = row & mask
                    if hotTags[slot] == row {
                        if compressionMode == .bf16 {
                            hotKeys.withUnsafeBytes { hk in
                                if let src = hk.baseAddress {
                                    memcpy(dkBase.advanced(by: row * halfBytes), src.advanced(by: slot * halfBytes), halfBytes)
                                }
                            }
                            hotValues.withUnsafeBytes { hv in
                                if let src = hv.baseAddress {
                                    memcpy(dvBase.advanced(by: row * halfBytes), src.advanced(by: slot * halfBytes), halfBytes)
                                }
                            }
                        } else {
                            hotCompKeys.withUnsafeBytes { hk in
                                if let src = hk.baseAddress {
                                    memcpy(dkBase.advanced(by: row * halfBytes), src.advanced(by: slot * halfBytes), halfBytes)
                                }
                            }
                            hotCompValues.withUnsafeBytes { hv in
                                if let src = hv.baseAddress {
                                    memcpy(dvBase.advanced(by: row * halfBytes), src.advanced(by: slot * halfBytes), halfBytes)
                                }
                            }
                        }
                        row += 1
                    } else {
                        let runStart = row
                        row += 1
                        while row < ownedRows && hotTags[row & mask] != row {
                            row += 1
                        }
                        diskRanges.append((start: runStart, count: row - runStart))
                    }
                }
                if !diskRanges.isEmpty {
                    let chunkRows = 64
                    var coldStage = [UInt8](repeating: 0, count: chunkRows * rowBytes)
                    for range in diskRanges where ok {
                        guard range.start + range.count <= flushedRowCount else {
                            ok = false
                            break
                        }
                        var rowCursor = range.start
                        let rangeEnd = range.start + range.count
                        while rowCursor < rangeEnd, ok {
                            let nRows = min(chunkRows, rangeEnd - rowCursor)
                            let okChunk = coldStage.withUnsafeMutableBytes { st -> Bool in
                                guard let stageBase = st.baseAddress else { return false }
                                do {
                                    try Self.preadExactStatic(
                                        fd: fd,
                                        destination: stageBase,
                                        byteCount: nRows * rowBytes,
                                        fileOffset: UInt64(rowCursor) * UInt64(rowBytes)
                                    )
                                } catch {
                                    return false
                                }
                                for i in 0..<nRows {
                                    let r = rowCursor + i
                                    let src = stageBase.advanced(by: i * rowBytes)
                                    memcpy(dkBase.advanced(by: r * halfBytes), src, halfBytes)
                                    memcpy(dvBase.advanced(by: r * halfBytes), src.advanced(by: halfBytes), halfBytes)
                                }
                                return true
                            }
                            if !okChunk {
                                ok = false
                                break
                            }
                            rowCursor += nRows
                        }
                    }
                }
            }
        }
        guard ok else { return nil }
        return (repK, repV, ownK, ownV)
    }

    /// Restores a self-contained KV snapshot (hot rows copied in RAM; cold rows written back to the
    /// `F_NOCACHE` SSD file) with zero re-quantization drift!
    public func restoreShortContextSnapshot(
        ownedRows: Int,
        replicatedRows: Int,
        replicatedK: [UInt16],
        replicatedV: [UInt16],
        ownedK: [UInt16],
        ownedV: [UInt16]
    ) throws {
        assertOwnerThread()
        let halfBytes = compressionMode.encodedHalfRowBytes
        let halfWords = halfBytes / 2
        let rowBytes = compressionMode.encodedFullRowBytes
        let isNativeEncoded =
            replicatedK.count == replicatedRows * halfWords
            && replicatedV.count == replicatedRows * halfWords
            && ownedK.count == ownedRows * halfWords
            && ownedV.count == ownedRows * halfWords
        let isLegacyBF16 =
            compressionMode != .bf16
            && replicatedK.count == replicatedRows * Self.headDim
            && replicatedV.count == replicatedRows * Self.headDim
            && ownedK.count == ownedRows * Self.headDim
            && ownedV.count == ownedRows * Self.headDim
        guard ownedRows >= 0, ownedRows <= maximumOwnedRows,
            replicatedRows >= 0, replicatedRows <= Self.allVisibleLimit,
            isNativeEncoded || isLegacyBF16
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid NanoSparseKVStore short-context snapshot")
        }
        reset()
        if replicatedRows > 0 {
            if isNativeEncoded {
                replicatedK.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(replicatedKeysBuffer.contents(), base, replicatedRows * halfBytes)
                    }
                }
                replicatedV.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(replicatedValuesBuffer.contents(), base, replicatedRows * halfBytes)
                    }
                }
            } else {
                let dstK = replicatedKeysBuffer.contents()
                let dstV = replicatedValuesBuffer.contents()
                replicatedK.withUnsafeBufferPointer { rk in
                    replicatedV.withUnsafeBufferPointer { rv in
                        if let kBase = rk.baseAddress, let vBase = rv.baseAddress {
                            for row in 0..<replicatedRows {
                                compressionMode.packHalfRow(
                                    fromBF16: kBase.advanced(by: row * Self.headDim),
                                    into: dstK.advanced(by: row * halfBytes)
                                )
                                compressionMode.packHalfRow(
                                    fromBF16: vBase.advanced(by: row * Self.headDim),
                                    into: dstV.advanced(by: row * halfBytes)
                                )
                            }
                        }
                    }
                }
            }
        }
        replicatedRowCount = replicatedRows
        let mask = hotCapacity - 1
        let hotTailStart = max(0, ownedRows - hotCapacity)
        if isNativeEncoded {
            try ownedK.withUnsafeBytes { ok in
                try ownedV.withUnsafeBytes { ov in
                    guard let okB = ok.baseAddress, let ovB = ov.baseAddress else {
                        throw Mistral5NanoMetalError.invalidBuffer("invalid snapshot owned rows")
                    }
                    if hotTailStart > 0 {
                        let chunkRows = 64
                        var coldStage = [UInt8](repeating: 0, count: min(chunkRows, hotTailStart) * rowBytes)
                        var rowCursor = 0
                        while rowCursor < hotTailStart {
                            let nRows = min(chunkRows, hotTailStart - rowCursor)
                            coldStage.withUnsafeMutableBytes { st in
                                guard let stageBase = st.baseAddress else { return }
                                for i in 0..<nRows {
                                    let row = rowCursor + i
                                    memcpy(
                                        stageBase.advanced(by: i * rowBytes),
                                        okB.advanced(by: row * halfBytes),
                                        halfBytes
                                    )
                                    memcpy(
                                        stageBase.advanced(by: i * rowBytes + halfBytes),
                                        ovB.advanced(by: row * halfBytes),
                                        halfBytes
                                    )
                                }
                            }
                            try pwriteExact(
                                source: coldStage,
                                byteCount: nRows * rowBytes,
                                fileOffset: UInt64(rowCursor) * UInt64(rowBytes)
                            )
                            rowCursor += nRows
                        }
                        flushedRowCount = hotTailStart
                    }
                    for row in hotTailStart..<ownedRows {
                        let slot = row & mask
                        if compressionMode == .bf16 {
                            hotKeys.withUnsafeMutableBytes { hk in
                                if let dst = hk.baseAddress {
                                    memcpy(dst.advanced(by: slot * halfBytes), okB.advanced(by: row * halfBytes), halfBytes)
                                }
                            }
                            hotValues.withUnsafeMutableBytes { hv in
                                if let dst = hv.baseAddress {
                                    memcpy(dst.advanced(by: slot * halfBytes), ovB.advanced(by: row * halfBytes), halfBytes)
                                }
                            }
                        } else {
                            hotCompKeys.withUnsafeMutableBytes { hk in
                                if let dst = hk.baseAddress {
                                    memcpy(dst.advanced(by: slot * halfBytes), okB.advanced(by: row * halfBytes), halfBytes)
                                }
                            }
                            hotCompValues.withUnsafeMutableBytes { hv in
                                if let dst = hv.baseAddress {
                                    memcpy(dst.advanced(by: slot * halfBytes), ovB.advanced(by: row * halfBytes), halfBytes)
                                }
                            }
                        }
                        hotTags[slot] = row
                        hotDirty[slot] = true
                    }
                }
            }
        } else {
            try ownedK.withUnsafeBufferPointer { ok in
                try ownedV.withUnsafeBufferPointer { ov in
                    guard let okB = ok.baseAddress, let ovB = ov.baseAddress else {
                        throw Mistral5NanoMetalError.invalidBuffer("invalid snapshot owned rows")
                    }
                    var rowStage = [UInt8](repeating: 0, count: rowBytes)
                    for row in 0..<hotTailStart {
                        rowStage.withUnsafeMutableBytes { st in
                            guard let sb = st.baseAddress else { return }
                            compressionMode.packHalfRow(
                                fromBF16: okB.advanced(by: row * Self.headDim), into: sb)
                            compressionMode.packHalfRow(
                                fromBF16: ovB.advanced(by: row * Self.headDim), into: sb.advanced(by: halfBytes))
                        }
                        try pwriteExact(
                            source: rowStage,
                            byteCount: rowBytes,
                            fileOffset: UInt64(row) * UInt64(rowBytes)
                        )
                    }
                    flushedRowCount = hotTailStart
                    for row in hotTailStart..<ownedRows {
                        let slot = row & mask
                        storeHotSlot(
                            slot,
                            keyBF16: okB.advanced(by: row * Self.headDim),
                            valueBF16: ovB.advanced(by: row * Self.headDim)
                        )
                        hotTags[slot] = row
                        hotDirty[slot] = true
                    }
                }
            }
        }
        ownedRowCount = ownedRows
    }

    public func reset() {
        assertOwnerThread()
        ownedRowCount = 0
        flushedRowCount = 0
        replicatedRowCount = 0
        invalidateColdRowCache()
        for i in 0..<hotTags.count {
            hotTags[i] = -1
            hotDirty[i] = false
        }
        _ = Darwin.ftruncate(fd, 0)
    }

    /// Truncates the store back to `ownedRows` local rows and `replicatedRows` all-visible rows
    /// (used for O(1) prefix-cache rollback without reallocating files or buffers).
    public func rewind(ownedRows: Int, replicatedRows: Int) throws {
        assertOwnerThread()
        guard ownedRows >= 0, ownedRows <= ownedRowCount,
            replicatedRows >= 0, replicatedRows <= min(replicatedRowCount, Self.allVisibleLimit)
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid NanoSparseKVStore rewind counts")
        }
        invalidateColdRowCache()
        for i in 0..<hotTags.count where hotTags[i] >= ownedRows {
            hotTags[i] = -1
            hotDirty[i] = false
        }
        ownedRowCount = ownedRows
        if flushedRowCount > ownedRows {
            flushedRowCount = ownedRows
            _ = Darwin.ftruncate(fd, off_t(ownedRows * encodedFullRowBytes))
        }
        replicatedRowCount = replicatedRows
    }

    /// Clones the first `ownedRows` (`0..ownedRows`) and `replicatedRows` (`0..replicatedRows`) from `source`
    /// into this slot's KV store (`Phase 2 Milestone M1.2` cross-slot prefix-cache pool):
    /// - Replicated `<= 2,048` rows copy in-memory (`<= 2 MiB`).
    /// - Recent hot-ring rows in `source` copy directly in RAM; any older cold SSD rows below `ownedRows`
    ///   are flushed on `source` and copied via `F_NOCACHE` `pread`/`pwrite` in `64 KiB` chunks!
    public func clonePrefix(
        from source: NanoSparseKVStore,
        ownedRows: Int,
        replicatedRows: Int
    ) throws {
        if source === self {
            try rewind(ownedRows: ownedRows, replicatedRows: replicatedRows)
            return
        }
        guard ownedRows >= 0, ownedRows <= min(maximumOwnedRows, source.ownedRowCount),
            replicatedRows >= 0, replicatedRows <= min(Self.allVisibleLimit, source.replicatedRowCount)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid NanoSparseKVStore clonePrefix counts owned=\(ownedRows) rep=\(replicatedRows)")
        }
        reset()
        if replicatedRows > 0 {
            if source.compressionMode == compressionMode {
                let repBytes = replicatedRows * encodedHalfRowBytes
                memcpy(replicatedKeysBuffer.contents(), source.replicatedKeysBuffer.contents(), repBytes)
                memcpy(replicatedValuesBuffer.contents(), source.replicatedValuesBuffer.contents(), repBytes)
            } else {
                let srcHalf = source.encodedHalfRowBytes
                let dstHalf = encodedHalfRowBytes
                let srcK = UnsafeRawPointer(source.replicatedKeysBuffer.contents())
                let srcV = UnsafeRawPointer(source.replicatedValuesBuffer.contents())
                let dstK = replicatedKeysBuffer.contents()
                let dstV = replicatedValuesBuffer.contents()
                var tmpBF = [UInt16](repeating: 0, count: Self.headDim)
                tmpBF.withUnsafeMutableBufferPointer { tb in
                    guard let tp = tb.baseAddress else { return }
                    for row in 0..<replicatedRows {
                        source.compressionMode.unpackHalfRow(from: srcK.advanced(by: row * srcHalf), intoBF16: tp)
                        compressionMode.packHalfRow(fromBF16: tp, into: dstK.advanced(by: row * dstHalf))
                        source.compressionMode.unpackHalfRow(from: srcV.advanced(by: row * srcHalf), intoBF16: tp)
                        compressionMode.packHalfRow(fromBF16: tp, into: dstV.advanced(by: row * dstHalf))
                    }
                }
            }
        }
        replicatedRowCount = replicatedRows

        if ownedRows == 0 {
            return
        }

        // Flush any dirty rows on `source` if `ownedRows > hotCapacity` or `source.hotCapacity != hotCapacity`,
        // so the SSD backing file up to `ownedRows` is 100% materialized when disk rows are needed!
        let srcMask = source.hotCapacity - 1
        let dstMask = hotCapacity - 1
        let hotTailStart = max(0, ownedRows - hotCapacity)

        if hotTailStart > 0 {
            try source.flushAllDirty()
            if source.compressionMode == compressionMode {
                let rowStride = encodedFullRowBytes
                let chunkRows = 64
                let chunkBytes = chunkRows * rowStride
                if writeStaging.count < chunkBytes {
                    writeStaging = [UInt8](repeating: 0, count: chunkBytes)
                }
                var rowCursor = 0
                try writeStaging.withUnsafeMutableBytes { raw in
                    guard let stage = raw.baseAddress else { return }
                    while rowCursor < hotTailStart {
                        let nRows = min(chunkRows, hotTailStart - rowCursor)
                        let nBytes = nRows * rowStride
                        let fOff = UInt64(rowCursor) * UInt64(rowStride)
                        try Self.preadExactStatic(
                            fd: source.fd,
                            destination: stage,
                            byteCount: nBytes,
                            fileOffset: fOff
                        )
                        var written = 0
                        while written < nBytes {
                            let w = Darwin.pwrite(
                                fd,
                                stage.advanced(by: written),
                                nBytes - written,
                                off_t(fOff) + off_t(written)
                            )
                            if w < 0 {
                                if errno == EINTR { continue }
                                throw Mistral5NanoMetalError.invalidBuffer(
                                    "NanoSparseKVStore clonePrefix pwrite failed: errno \(errno)")
                            }
                            if w == 0 {
                                throw Mistral5NanoMetalError.invalidBuffer(
                                    "NanoSparseKVStore clonePrefix zero-progress pwrite at \(fOff)")
                            }
                            written += w
                        }
                        rowCursor += nRows
                    }
                }
            } else {
                let srcRowBytes = source.encodedFullRowBytes
                let srcHalf = source.encodedHalfRowBytes
                let dstRowBytes = encodedFullRowBytes
                let dstHalf = encodedHalfRowBytes
                var srcStage = [UInt8](repeating: 0, count: srcRowBytes)
                var dstStage = [UInt8](repeating: 0, count: dstRowBytes)
                var tmpK = [UInt16](repeating: 0, count: Self.headDim)
                var tmpV = [UInt16](repeating: 0, count: Self.headDim)
                for rIdx in 0..<hotTailStart {
                    try srcStage.withUnsafeMutableBytes { sRaw in
                        guard let sb = sRaw.baseAddress else { return }
                        try Self.preadExactStatic(
                            fd: source.fd,
                            destination: sb,
                            byteCount: srcRowBytes,
                            fileOffset: UInt64(rIdx) * UInt64(srcRowBytes)
                        )
                        tmpK.withUnsafeMutableBufferPointer { kb in
                            tmpV.withUnsafeMutableBufferPointer { vb in
                                if let kp = kb.baseAddress, let vp = vb.baseAddress {
                                    source.compressionMode.unpackHalfRow(from: sb, intoBF16: kp)
                                    source.compressionMode.unpackHalfRow(from: sb.advanced(by: srcHalf), intoBF16: vp)
                                    dstStage.withUnsafeMutableBytes { dRaw in
                                        if let db = dRaw.baseAddress {
                                            compressionMode.packHalfRow(fromBF16: kp, into: db)
                                            compressionMode.packHalfRow(fromBF16: vp, into: db.advanced(by: dstHalf))
                                        }
                                    }
                                }
                            }
                        }
                    }
                    try pwriteExact(
                        source: dstStage,
                        byteCount: dstRowBytes,
                        fileOffset: UInt64(rIdx) * UInt64(dstRowBytes)
                    )
                }
            }
            flushedRowCount = hotTailStart
        }

        // Populate `[hotTailStart ..< ownedRows]` directly into this slot's RAM hot ring!
        if source.compressionMode == compressionMode {
            let halfStride = encodedHalfRowBytes
            let fullStride = encodedFullRowBytes
            for row in hotTailStart..<ownedRows {
                let dSlot = row & dstMask
                let sSlot = row & srcMask
                if source.hotTags[sSlot] == row {
                    if compressionMode == .bf16 {
                        source.hotKeys.withUnsafeBufferPointer { sk in
                            hotKeys.withUnsafeMutableBufferPointer { dk in
                                if let sp = sk.baseAddress, let dp = dk.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * Self.headDim), sp.advanced(by: sSlot * Self.headDim), Self.halfRowBytes)
                                }
                            }
                        }
                        source.hotValues.withUnsafeBufferPointer { sv in
                            hotValues.withUnsafeMutableBufferPointer { dv in
                                if let sp = sv.baseAddress, let dp = dv.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * Self.headDim), sp.advanced(by: sSlot * Self.headDim), Self.halfRowBytes)
                                }
                            }
                        }
                    } else {
                        source.hotCompKeys.withUnsafeBytes { sk in
                            hotCompKeys.withUnsafeMutableBytes { dk in
                                if let sp = sk.baseAddress, let dp = dk.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * halfStride), sp.advanced(by: sSlot * halfStride), halfStride)
                                }
                            }
                        }
                        source.hotCompValues.withUnsafeBytes { sv in
                            hotCompValues.withUnsafeMutableBytes { dv in
                                if let sp = sv.baseAddress, let dp = dv.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * halfStride), sp.advanced(by: sSlot * halfStride), halfStride)
                                }
                            }
                        }
                    }
                } else {
                    // Row had slipped out of a smaller `source` hot ring: copy raw encoded bytes straight from `source.fd`!
                    try source.flushAllDirty()
                    if writeStaging.count < fullStride {
                        writeStaging = [UInt8](repeating: 0, count: fullStride)
                    }
                    try writeStaging.withUnsafeMutableBytes { raw in
                        guard let stage = raw.baseAddress else { return }
                        try Self.preadExactStatic(
                            fd: source.fd,
                            destination: stage,
                            byteCount: fullStride,
                            fileOffset: UInt64(row) * UInt64(fullStride)
                        )
                        if compressionMode == .bf16 {
                            hotKeys.withUnsafeMutableBufferPointer { dk in
                                if let dp = dk.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * Self.headDim), stage, Self.halfRowBytes)
                                }
                            }
                            hotValues.withUnsafeMutableBufferPointer { dv in
                                if let dp = dv.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * Self.headDim), stage.advanced(by: Self.halfRowBytes), Self.halfRowBytes)
                                }
                            }
                        } else {
                            hotCompKeys.withUnsafeMutableBytes { dk in
                                if let dp = dk.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * halfStride), stage, halfStride)
                                }
                            }
                            hotCompValues.withUnsafeMutableBytes { dv in
                                if let dp = dv.baseAddress {
                                    memcpy(dp.advanced(by: dSlot * halfStride), stage.advanced(by: halfStride), halfStride)
                                }
                            }
                        }
                    }
                }
                hotTags[dSlot] = row
                hotDirty[dSlot] = true
            }
        } else {
            var tmpK = [UInt16](repeating: 0, count: Self.headDim)
            var tmpV = [UInt16](repeating: 0, count: Self.headDim)
            for row in hotTailStart..<ownedRows {
                let dSlot = row & dstMask
                let sSlot = row & srcMask
                if source.hotTags[sSlot] == row {
                    tmpK.withUnsafeMutableBufferPointer { kb in
                        tmpV.withUnsafeMutableBufferPointer { vb in
                            if let kp = kb.baseAddress, let vp = vb.baseAddress {
                                source.loadHotSlot(sSlot, keyDst: kp, valueDst: vp)
                                storeHotSlot(dSlot, keyBF16: kp, valueBF16: vp)
                            }
                        }
                    }
                } else {
                    // Row had slipped out of a smaller `source` hot ring: read straight from `source.fd`!
                    try source.flushAllDirty()
                    let srcRowBytes = source.encodedFullRowBytes
                    let srcHalf = source.encodedHalfRowBytes
                    if writeStaging.count < srcRowBytes {
                        writeStaging = [UInt8](repeating: 0, count: srcRowBytes)
                    }
                    try writeStaging.withUnsafeMutableBytes { raw in
                        guard let stage = raw.baseAddress else { return }
                        try Self.preadExactStatic(
                            fd: source.fd,
                            destination: stage,
                            byteCount: srcRowBytes,
                            fileOffset: UInt64(row) * UInt64(srcRowBytes)
                        )
                        tmpK.withUnsafeMutableBufferPointer { kb in
                            tmpV.withUnsafeMutableBufferPointer { vb in
                                if let kp = kb.baseAddress, let vp = vb.baseAddress {
                                    source.compressionMode.unpackHalfRow(from: stage, intoBF16: kp)
                                    source.compressionMode.unpackHalfRow(from: stage.advanced(by: srcHalf), intoBF16: vp)
                                    storeHotSlot(dSlot, keyBF16: kp, valueBF16: vp)
                                }
                            }
                        }
                    }
                }
                hotTags[dSlot] = row
                hotDirty[dSlot] = true
            }
        }
        ownedRowCount = ownedRows
    }

    /// Appends one owned `[K (256) | V (256)]` row to the hot ring with write-back SSD eviction.
    /// Zero `pwrite` syscalls execute until `hotCapacity` wraps around onto an unflushed dirty slot,
    /// at which point up to 16 contiguous dirty rows (`16 * encodedFullRowBytes`) are flushed in one
    /// `F_NOCACHE` `pwrite` (`NB-123`).
    public func appendOwned(
        keyBF16: UnsafePointer<UInt16>,
        valueBF16: UnsafePointer<UInt16>
    ) throws {
        assertOwnerThread()
        guard ownedRowCount < maximumOwnedRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore block \(blockIndex) exceeded maximumOwnedRows (\(maximumOwnedRows))")
        }
        let row = ownedRowCount
        let mask = hotCapacity - 1
        let slot = row & mask

        if hotDirty[slot], hotTags[slot] >= 0 {
            try flushDirtyRunStarting(atSlot: slot)
        }

        storeHotSlot(slot, keyBF16: keyBF16, valueBF16: valueBF16)
        hotTags[slot] = row
        hotDirty[slot] = true
        ownedRowCount += 1
    }

    /// Flushes a contiguous run of dirty hot-ring rows starting at `startSlot` (up to `coalesceFlushRows` = 16
    /// rows = 16 KiB) to the `F_NOCACHE` SSD backing file in one `pwrite`.
    private func flushDirtyRunStarting(atSlot startSlot: Int) throws {
        let mask = hotCapacity - 1
        let firstRow = hotTags[startSlot]
        guard firstRow >= 0, hotDirty[startSlot] else { return }

        let maxBatch = min(Self.coalesceFlushRows, hotCapacity)
        var runCount = 1
        while runCount < maxBatch {
            let nextRow = firstRow + runCount
            let nextSlot = nextRow & mask
            if hotTags[nextSlot] == nextRow && hotDirty[nextSlot] {
                runCount += 1
            } else {
                break
            }
        }

        let rowStride = encodedFullRowBytes
        let byteCount = runCount * rowStride
        if writeStaging.count < byteCount {
            writeStaging = [UInt8](repeating: 0, count: byteCount)
        }
        writeStaging.withUnsafeMutableBytes { raw in
            guard let dstBase = raw.baseAddress else { return }
            for i in 0..<runCount {
                let s = (firstRow + i) & mask
                copyEncodedHotSlotToDiskStage(s, into: dstBase.advanced(by: i * rowStride))
            }
        }
        try pwriteExact(
            source: writeStaging,
            byteCount: byteCount,
            fileOffset: UInt64(firstRow) * UInt64(rowStride)
        )
        for i in 0..<runCount {
            hotDirty[(firstRow + i) & mask] = false
        }
        if firstRow + runCount > flushedRowCount {
            flushedRowCount = firstRow + runCount
        }
    }

    /// Flushes any pending dirty rows in `[0..<upToRow)` before `appendOwnedBatch` or cold `pread`.
    private func flushAllDirty() throws {
        for slot in 0..<hotCapacity where hotDirty[slot] && hotTags[slot] >= 0 {
            try flushDirtyRunStarting(atSlot: slot)
        }
    }

    /// Appends `count` owned BF16 K and V rows in a single coalesced `pwrite` for chunked prefill.
    public func appendOwnedBatch(
        keysBF16: UnsafePointer<UInt16>,
        valuesBF16: UnsafePointer<UInt16>,
        count: Int
    ) throws {
        assertOwnerThread()
        guard count >= 0 else { return }
        if count == 0 { return }
        guard ownedRowCount + count <= maximumOwnedRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore batch exceeded maximumOwnedRows (\(maximumOwnedRows))")
        }
        let mask = hotCapacity - 1
        // If everything still fits inside the hot ring without wrapping onto dirty rows, keep it in RAM!
        if ownedRowCount + count <= hotCapacity {
            let startRow = ownedRowCount
            for i in 0..<count {
                let row = startRow + i
                let slot = row & mask
                storeHotSlot(
                    slot,
                    keyBF16: keysBF16.advanced(by: i * Self.headDim),
                    valueBF16: valuesBF16.advanced(by: i * Self.headDim)
                )
                hotTags[slot] = row
                hotDirty[slot] = true
            }
            ownedRowCount += count
            return
        }

        // Flush all existing dirty hot-ring rows first, stage and `pwrite` the new batch to disk BEFORE
        // mutating `hotTags`/`hotDirty`/`ownedRowCount`/`flushedRowCount` (`NB-128`), so a failed `pwrite`
        // (ENOSPC/EIO) never marks unwritten rows clean or poisons hot-ring state!
        try flushAllDirty()
        let halfStride = encodedHalfRowBytes
        let rowStride = encodedFullRowBytes
        let neededBytes = count * rowStride
        if writeStaging.count < neededBytes {
            writeStaging = [UInt8](repeating: 0, count: neededBytes)
        }
        let startRow = ownedRowCount
        writeStaging.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            for i in 0..<count {
                let rowDst = base.advanced(by: i * rowStride)
                let kSrc = keysBF16.advanced(by: i * Self.headDim)
                let vSrc = valuesBF16.advanced(by: i * Self.headDim)
                compressionMode.packHalfRow(fromBF16: kSrc, into: rowDst)
                compressionMode.packHalfRow(fromBF16: vSrc, into: rowDst.advanced(by: halfStride))
            }
        }
        try pwriteExact(
            source: writeStaging,
            byteCount: neededBytes,
            fileOffset: UInt64(startRow) * UInt64(rowStride)
        )
        // Only the trailing `min(count, hotCapacity)` rows survive in the direct-mapped hot ring;
        // copy their already-encoded bytes directly from `writeStaging` without re-quantizing!
        let tailOffset = max(0, count - hotCapacity)
        writeStaging.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for i in tailOffset..<count {
                let row = startRow + i
                let slot = row & mask
                let srcRow = base.advanced(by: i * rowStride)
                if compressionMode == .bf16 {
                    hotKeys.withUnsafeMutableBytes { hk in
                        if let dst = hk.baseAddress {
                            memcpy(dst.advanced(by: slot * halfStride), srcRow, halfStride)
                        }
                    }
                    hotValues.withUnsafeMutableBytes { hv in
                        if let dst = hv.baseAddress {
                            memcpy(dst.advanced(by: slot * halfStride), srcRow.advanced(by: halfStride), halfStride)
                        }
                    }
                } else {
                    hotCompKeys.withUnsafeMutableBytes { hk in
                        if let dst = hk.baseAddress {
                            memcpy(dst.advanced(by: slot * halfStride), srcRow, halfStride)
                        }
                    }
                    hotCompValues.withUnsafeMutableBytes { hv in
                        if let dst = hv.baseAddress {
                            memcpy(dst.advanced(by: slot * halfStride), srcRow.advanced(by: halfStride), halfStride)
                        }
                    }
                }
                hotTags[slot] = row
                hotDirty[slot] = false
            }
        }
        ownedRowCount += count
        flushedRowCount = max(flushedRowCount, ownedRowCount)
    }

    /// Appends one K/V row to the fixed `<= 2,048` replicated all-visible GPU buffers in native `compressionMode`
    /// (`512 B` BF16, `272 B` `q8Group64`, or `144 B` `q4Group64` per half-row!).
    public func appendReplicatedIfWithinLimit(
        globalPosition: Int,
        keyBF16: UnsafePointer<UInt16>,
        valueBF16: UnsafePointer<UInt16>
    ) throws {
        guard globalPosition < Self.allVisibleLimit else { return }
        guard globalPosition == replicatedRowCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "replicated KV position \(globalPosition) != expected \(replicatedRowCount)")
        }
        let halfStride = encodedHalfRowBytes
        let kDst = replicatedKeysBuffer.contents().advanced(by: globalPosition * halfStride)
        let vDst = replicatedValuesBuffer.contents().advanced(by: globalPosition * halfStride)
        compressionMode.packHalfRow(fromBF16: keyBF16, into: kDst)
        compressionMode.packHalfRow(fromBF16: valueBF16, into: vDst)
        replicatedRowCount += 1
    }

    /// Advances `replicatedRowCount` by `1` when a GPU kernel (`nano_sparse_round_pack_store_kv[_q8|_q4]`)
    /// writes K/V directly into `replicatedKeysBuffer` / `replicatedValuesBuffer` at `expectedGlobalPosition`.
    public func recordGPUAppendedReplicated(expectedGlobalPosition: Int) throws {
        guard expectedGlobalPosition < Self.allVisibleLimit else { return }
        guard expectedGlobalPosition == replicatedRowCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "GPU replicated KV position \(expectedGlobalPosition) != expected \(replicatedRowCount)")
        }
        replicatedRowCount += 1
    }

    @inline(__always)
    public func applyReplicatedCompressionRoundTripIfNeeded(at globalPosition: Int) {
        _ = globalPosition
    }

    /// Raw compressed gather of `hotCount` hot-ring rows directly into GPU `sparseGatheredK/V` buffers
    /// (`512 B` BF16, `272 B` `q8Group64`, or `144 B` `q4Group64` per half-row — ZERO CPU `unpackHalfRow` loops!):
    public func gatherEncodedHotRowsAndCollectCold(
        localIndices: [Int],
        keysRawDestination: UnsafeMutableRawPointer,
        valuesRawDestination: UnsafeMutableRawPointer,
        coldIndicesOut: inout [Int]
    ) throws -> Int {
        coldIndicesOut.removeAll(keepingCapacity: true)
        if localIndices.isEmpty { return 0 }
        let mask = hotCapacity - 1
        let halfStride = encodedHalfRowBytes
        var hotCount = 0
        for row in localIndices {
            guard row >= 0, row < ownedRowCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "NanoSparseKVStore row \(row) out of range 0..<\(ownedRowCount)")
            }
            let slot = row & mask
            if hotTags[slot] == row {
                copyEncodedHotSlot(
                    slot,
                    keyRawDst: keysRawDestination.advanced(by: hotCount * halfStride),
                    valueRawDst: valuesRawDestination.advanced(by: hotCount * halfStride)
                )
                hotCount += 1
            } else {
                coldIndicesOut.append(row)
            }
        }
        if !coldIndicesOut.isEmpty {
            for row in coldIndicesOut where row >= flushedRowCount {
                try flushAllDirty()
                break
            }
        }
        return hotCount
    }

    /// Parallel `F_NOCACHE` `pread` of cold SSD KV rows directly into GPU `sparseGatheredK/V` buffers
    /// in native `compressionMode` (`272 B` / `144 B` raw `memcpy`, ZERO CPU dequantization!):
    public func preadEncodedColdRowsParallel(
        coldIndices: [Int],
        keysRawDestination: UnsafeMutableRawPointer,
        valuesRawDestination: UnsafeMutableRawPointer
    ) throws {
        if coldIndices.isEmpty { return }
        let halfStride = encodedHalfRowBytes
        let rowStride = encodedFullRowBytes
        var misses: [(dstIdx: Int, row: Int)] = []
        misses.reserveCapacity(coldIndices.count)
        for (idx, row) in coldIndices.enumerated() {
            if coldCacheLookup(
                row: row,
                keyRawDst: keysRawDestination.advanced(by: idx * halfStride),
                valueRawDst: valuesRawDestination.advanced(by: idx * halfStride)
            ) {
                continue
            }
            misses.append((idx, row))
        }
        if misses.isEmpty { return }

        struct ColdSpan: Sendable {
            let dstStartIdx: Int
            let startRow: Int
            let count: Int
        }
        var spans: [ColdSpan] = []
        spans.reserveCapacity(misses.count)
        var cursor = 0
        while cursor < misses.count {
            let startMissIdx = cursor
            let startDstIdx = misses[cursor].dstIdx
            let startRow = misses[cursor].row
            var endRow = startRow
            while cursor + 1 < misses.count,
                misses[cursor + 1].row == endRow + 1,
                misses[cursor + 1].dstIdx == misses[startMissIdx].dstIdx + (cursor + 1 - startMissIdx)
            {
                cursor += 1
                endRow = misses[cursor].row
            }
            spans.append(
                ColdSpan(
                    dstStartIdx: startDstIdx, startRow: startRow,
                    count: endRow - startRow + 1))
            cursor += 1
        }

        let fileDescriptor = self.fd
        if spans.count <= 2 {
            let maxRun = spans.map(\.count).max() ?? 1
            let needed = maxRun * rowStride
            if writeStaging.count < needed {
                writeStaging = [UInt8](repeating: 0, count: needed)
            }
            try writeStaging.withUnsafeMutableBytes { raw in
                guard let stageBase = raw.baseAddress else { return }
                for sp in spans {
                    try Self.preadExactStatic(
                        fd: fileDescriptor,
                        destination: stageBase,
                        byteCount: sp.count * rowStride,
                        fileOffset: UInt64(sp.startRow) * UInt64(rowStride)
                    )
                    for off in 0..<sp.count {
                        let src = stageBase.advanced(by: off * rowStride)
                        let dIdx = sp.dstStartIdx + off
                        memcpy(keysRawDestination.advanced(by: dIdx * halfStride), src, halfStride)
                        memcpy(
                            valuesRawDestination.advanced(by: dIdx * halfStride),
                            src.advanced(by: halfStride),
                            halfStride
                        )
                    }
                }
            }
            for miss in misses {
                coldCacheInsert(
                    row: miss.row,
                    keyRawSrc: keysRawDestination.advanced(by: miss.dstIdx * halfStride),
                    valueRawSrc: valuesRawDestination.advanced(by: miss.dstIdx * halfStride))
            }
            return
        }

        let frozenSpans = spans
        let workerChunks = min(6, frozenSpans.count)
        nonisolated(unsafe) let kDstBase = keysRawDestination
        nonisolated(unsafe) let vDstBase = valuesRawDestination
        nonisolated(unsafe) let errCodes = UnsafeMutablePointer<Int32>.allocate(capacity: workerChunks)
        defer { errCodes.deallocate() }
        for w in 0..<workerChunks { errCodes[w] = 0 }

        Self.runColdPreadChunks(count: workerChunks) { w in
            let lo = (w * frozenSpans.count) / workerChunks
            let hi = ((w + 1) * frozenSpans.count) / workerChunks
            guard lo < hi else { return }
            var maxRun = 1
            for sIdx in lo..<hi where frozenSpans[sIdx].count > maxRun {
                maxRun = frozenSpans[sIdx].count
            }
            let stage = UnsafeMutableRawPointer.allocate(byteCount: maxRun * rowStride, alignment: 64)
            defer { stage.deallocate() }
            for sIdx in lo..<hi {
                let sp = frozenSpans[sIdx]
                let byteLen = sp.count * rowStride
                let fOff = UInt64(sp.startRow) * UInt64(rowStride)
                do {
                    try Self.preadExactStatic(
                        fd: fileDescriptor,
                        destination: stage,
                        byteCount: byteLen,
                        fileOffset: fOff
                    )
                    for off in 0..<sp.count {
                        let src = stage.advanced(by: off * rowStride)
                        let dIdx = sp.dstStartIdx + off
                        memcpy(kDstBase.advanced(by: dIdx * halfStride), src, halfStride)
                        memcpy(
                            vDstBase.advanced(by: dIdx * halfStride),
                            src.advanced(by: halfStride),
                            halfStride
                        )
                    }
                } catch {
                    errCodes[w] = errno != 0 ? errno : EIO
                    return
                }
            }
        }
        for w in 0..<workerChunks where errCodes[w] != 0 {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore parallel encoded cold pread failed on block \(blockIndex): errno \(errCodes[w])")
        }
        for miss in misses {
            coldCacheInsert(
                row: miss.row,
                keyRawSrc: keysRawDestination.advanced(by: miss.dstIdx * halfStride),
                valueRawSrc: valuesRawDestination.advanced(by: miss.dstIdx * halfStride))
        }
    }

    /// Gathers `localIndices` directly in native `compressionMode` (`512 B` BF16, `272 B` `q8Group64`, or `144 B` `q4Group64`)
    /// into GPU `keysRawDestination` and `valuesRawDestination` with ZERO CPU dequantization!
    public func gatherEncodedRows(
        localIndices: [Int],
        keysRawDestination: UnsafeMutableRawPointer,
        valuesRawDestination: UnsafeMutableRawPointer
    ) throws {
        if localIndices.isEmpty { return }
        let mask = hotCapacity - 1
        let halfStride = encodedHalfRowBytes
        let rowStride = encodedFullRowBytes
        var cursor = 0
        while cursor < localIndices.count {
            let row = localIndices[cursor]
            guard row >= 0, row < ownedRowCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "NanoSparseKVStore row \(row) out of range 0..<\(ownedRowCount)")
            }
            let slot = row & mask
            if hotTags[slot] == row {
                copyEncodedHotSlot(
                    slot,
                    keyRawDst: keysRawDestination.advanced(by: cursor * halfStride),
                    valueRawDst: valuesRawDestination.advanced(by: cursor * halfStride)
                )
                cursor += 1
                continue
            }

            let runStartPos = cursor
            let startRow = row
            var endRow = row
            while cursor + 1 < localIndices.count {
                let nextRow = localIndices[cursor + 1]
                guard nextRow >= 0, nextRow < ownedRowCount else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "NanoSparseKVStore row \(nextRow) out of range 0..<\(ownedRowCount)")
                }
                if nextRow == endRow + 1, hotTags[nextRow & mask] != nextRow {
                    cursor += 1
                    endRow = nextRow
                } else {
                    break
                }
            }
            let runCount = endRow - startRow + 1
            for offset in 0..<runCount {
                let victimSlot = (startRow + offset) & mask
                if hotDirty[victimSlot], hotTags[victimSlot] >= 0 {
                    try flushDirtyRunStarting(atSlot: victimSlot)
                }
            }

            let byteCount = runCount * rowStride
            if writeStaging.count < byteCount {
                writeStaging = [UInt8](repeating: 0, count: byteCount)
            }
            try writeStaging.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                try preadExact(
                    destination: base,
                    byteCount: byteCount,
                    fileOffset: UInt64(startRow) * UInt64(rowStride)
                )
                for offset in 0..<runCount {
                    let src = base.advanced(by: offset * rowStride)
                    let dstIdx = runStartPos + offset
                    memcpy(keysRawDestination.advanced(by: dstIdx * halfStride), src, halfStride)
                    memcpy(
                        valuesRawDestination.advanced(by: dstIdx * halfStride),
                        src.advanced(by: halfStride),
                        halfStride
                    )
                    let fetchedRow = startRow + offset
                    let fetchedSlot = fetchedRow & mask
                    if compressionMode == .bf16 {
                        hotKeys.withUnsafeMutableBufferPointer { hk in
                            if let dst = hk.baseAddress {
                                memcpy(dst.advanced(by: fetchedSlot * Self.headDim), src, Self.halfRowBytes)
                            }
                        }
                        hotValues.withUnsafeMutableBufferPointer { hv in
                            if let dst = hv.baseAddress {
                                memcpy(
                                    dst.advanced(by: fetchedSlot * Self.headDim),
                                    src.advanced(by: Self.halfRowBytes),
                                    Self.halfRowBytes
                                )
                            }
                        }
                    } else {
                        hotCompKeys.withUnsafeMutableBytes { hk in
                            if let dst = hk.baseAddress {
                                memcpy(dst.advanced(by: fetchedSlot * halfStride), src, halfStride)
                            }
                        }
                        hotCompValues.withUnsafeMutableBytes { hv in
                            if let dst = hv.baseAddress {
                                memcpy(
                                    dst.advanced(by: fetchedSlot * halfStride),
                                    src.advanced(by: halfStride),
                                    halfStride
                                )
                            }
                        }
                    }
                    hotTags[fetchedSlot] = fetchedRow
                    hotDirty[fetchedSlot] = false
                }
            }
            cursor += 1
        }
    }

    /// Splits `localIndices` (sorted local owned row indices, up to `2,048`) into:
    /// - `hotCount`: rows resident in the `4,096`-row RAM hot ring, copied immediately into
    ///   `keysDestination[0..<hotCount*256]` and `valuesDestination[0..<hotCount*256]` (`0` syscalls!), and
    /// - `coldIndices`: remaining older rows (`localIndices` outside the hot ring) to be read from SSD in parallel
    ///   while the GPU computes `(out_hot, lse_hot)`!
    public func gatherHotRowsAndCollectCold(
        localIndices: [Int],
        keysDestination: UnsafeMutablePointer<UInt16>,
        valuesDestination: UnsafeMutablePointer<UInt16>,
        coldIndicesOut: inout [Int]
    ) throws -> Int {
        coldIndicesOut.removeAll(keepingCapacity: true)
        if localIndices.isEmpty { return 0 }
        let mask = hotCapacity - 1
        var hotCount = 0
        for row in localIndices {
            guard row >= 0, row < ownedRowCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "NanoSparseKVStore row \(row) out of range 0..<\(ownedRowCount)")
            }
            let slot = row & mask
            if hotTags[slot] == row {
                loadHotSlot(
                    slot,
                    keyDst: keysDestination.advanced(by: hotCount * Self.headDim),
                    valueDst: valuesDestination.advanced(by: hotCount * Self.headDim)
                )
                hotCount += 1
            } else {
                coldIndicesOut.append(row)
            }
        }
        if !coldIndicesOut.isEmpty {
            // Ensure any unflushed dirty rows below `ownedRowCount` that happen to overlap on disk are flushed;
            // note that any `row` not currently in `hotTags[row & mask]` has already been evicted and flushed!
            for row in coldIndicesOut where row >= flushedRowCount {
                try flushAllDirty()
                break
            }
        }
        return hotCount
    }

    /// Reads `coldIndices` (sorted ascending local owned row indices) from the `F_NOCACHE` SSD file
    /// (consulting and populating the direct-mapped C3 cold-row cache symmetrically with
    /// `preadEncodedColdRowsParallel`, `NB-132`) directly into BF16 `keysDestination` and
    /// `valuesDestination` **without** evicting or thrashing the recent hot ring!
    public func preadColdRowsParallel(
        coldIndices: [Int],
        keysDestination: UnsafeMutablePointer<UInt16>,
        valuesDestination: UnsafeMutablePointer<UInt16>
    ) throws {
        assertOwnerThread()
        if coldIndices.isEmpty { return }
        let mode = self.compressionMode
        let rowStride = mode.encodedFullRowBytes
        let halfStride = mode.encodedHalfRowBytes
        var misses: [(dstIdx: Int, row: Int)] = []
        misses.reserveCapacity(coldIndices.count)
        if coldCacheCapacity > 0 {
            var kRaw = [UInt8](repeating: 0, count: halfStride)
            var vRaw = [UInt8](repeating: 0, count: halfStride)
            for (idx, row) in coldIndices.enumerated() {
                let hit = kRaw.withUnsafeMutableBytes { kr -> Bool in
                    vRaw.withUnsafeMutableBytes { vr -> Bool in
                        guard let kb = kr.baseAddress, let vb = vr.baseAddress else { return false }
                        guard coldCacheLookup(row: row, keyRawDst: kb, valueRawDst: vb) else {
                            return false
                        }
                        mode.unpackHalfRow(from: kb, intoBF16: keysDestination.advanced(by: idx * Self.headDim))
                        mode.unpackHalfRow(from: vb, intoBF16: valuesDestination.advanced(by: idx * Self.headDim))
                        return true
                    }
                }
                if !hit {
                    misses.append((idx, row))
                }
            }
        } else {
            for (idx, row) in coldIndices.enumerated() {
                misses.append((idx, row))
            }
        }
        if misses.isEmpty { return }

        struct ColdSpan: Sendable {
            let dstStartIdx: Int
            let startRow: Int
            let count: Int
        }
        var spans: [ColdSpan] = []
        spans.reserveCapacity(misses.count)
        var cursor = 0
        while cursor < misses.count {
            let startMissIdx = cursor
            let startDstIdx = misses[cursor].dstIdx
            let startRow = misses[cursor].row
            var endRow = startRow
            while cursor + 1 < misses.count,
                misses[cursor + 1].row == endRow + 1,
                misses[cursor + 1].dstIdx == misses[startMissIdx].dstIdx + (cursor + 1 - startMissIdx)
            {
                cursor += 1
                endRow = misses[cursor].row
            }
            spans.append(ColdSpan(dstStartIdx: startDstIdx, startRow: startRow, count: endRow - startRow + 1))
            cursor += 1
        }

        let fileDescriptor = self.fd
        if spans.count <= 2 {
            let maxRun = spans.map(\.count).max() ?? 1
            let needed = maxRun * rowStride
            if writeStaging.count < needed {
                writeStaging = [UInt8](repeating: 0, count: needed)
            }
            try writeStaging.withUnsafeMutableBytes { raw in
                guard let stageBase = raw.baseAddress else { return }
                for sp in spans {
                    try Self.preadExactStatic(
                        fd: fileDescriptor,
                        destination: stageBase,
                        byteCount: sp.count * rowStride,
                        fileOffset: UInt64(sp.startRow) * UInt64(rowStride)
                    )
                    for off in 0..<sp.count {
                        let src = stageBase.advanced(by: off * rowStride)
                        let dIdx = sp.dstStartIdx + off
                        mode.unpackHalfRow(from: src, intoBF16: keysDestination.advanced(by: dIdx * Self.headDim))
                        mode.unpackHalfRow(
                            from: src.advanced(by: halfStride),
                            intoBF16: valuesDestination.advanced(by: dIdx * Self.headDim)
                        )
                        coldCacheInsert(
                            row: sp.startRow + off,
                            keyRawSrc: src,
                            valueRawSrc: src.advanced(by: halfStride))
                    }
                }
            }
            return
        }

        // Parallel `F_NOCACHE` `pread` across 4-6 worker chunks (`QD >= 4` on ANS2 controller!):
        let frozenSpans = spans
        let totalMissRows = frozenSpans.reduce(0) { $0 + $1.count }
        var spanBufferOffsets: [Int] = []
        spanBufferOffsets.reserveCapacity(frozenSpans.count)
        var runningRows = 0
        for sp in frozenSpans {
            spanBufferOffsets.append(runningRows)
            runningRows += sp.count
        }
        let frozenOffsets = spanBufferOffsets
        let rawReadBuf = UnsafeMutableRawPointer.allocate(
            byteCount: max(1, totalMissRows * rowStride), alignment: 64)
        defer { rawReadBuf.deallocate() }
        let workerChunks = min(6, frozenSpans.count)
        nonisolated(unsafe) let kDstBase = keysDestination
        nonisolated(unsafe) let vDstBase = valuesDestination
        nonisolated(unsafe) let sharedStage = rawReadBuf
        nonisolated(unsafe) let errCodes = UnsafeMutablePointer<Int32>.allocate(capacity: workerChunks)
        defer { errCodes.deallocate() }
        for w in 0..<workerChunks { errCodes[w] = 0 }

        Self.runColdPreadChunks(count: workerChunks) { w in
            let lo = (w * frozenSpans.count) / workerChunks
            let hi = ((w + 1) * frozenSpans.count) / workerChunks
            guard lo < hi else { return }
            for sIdx in lo..<hi {
                let sp = frozenSpans[sIdx]
                let byteLen = sp.count * rowStride
                let fOff = UInt64(sp.startRow) * UInt64(rowStride)
                let stage = sharedStage.advanced(by: frozenOffsets[sIdx] * rowStride)
                do {
                    try Self.preadExactStatic(
                        fd: fileDescriptor,
                        destination: stage,
                        byteCount: byteLen,
                        fileOffset: fOff
                    )
                    for off in 0..<sp.count {
                        let src = stage.advanced(by: off * rowStride)
                        let dIdx = sp.dstStartIdx + off
                        mode.unpackHalfRow(from: src, intoBF16: kDstBase.advanced(by: dIdx * Self.headDim))
                        mode.unpackHalfRow(
                            from: src.advanced(by: halfStride),
                            intoBF16: vDstBase.advanced(by: dIdx * Self.headDim)
                        )
                    }
                } catch {
                    errCodes[w] = errno != 0 ? errno : EIO
                    return
                }
            }
        }
        for w in 0..<workerChunks where errCodes[w] != 0 {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore parallel cold pread failed on block \(blockIndex): errno \(errCodes[w])")
        }
        for (sIdx, sp) in frozenSpans.enumerated() {
            let stage = rawReadBuf.advanced(by: frozenOffsets[sIdx] * rowStride)
            for off in 0..<sp.count {
                let src = stage.advanced(by: off * rowStride)
                coldCacheInsert(
                    row: sp.startRow + off,
                    keyRawSrc: src,
                    valueRawSrc: src.advanced(by: halfStride))
            }
        }
    }

    /// Uses GCD `DispatchQueue.concurrentPerform` for parallel `F_NOCACHE` cold-KV `pread` spans.
    /// Note (`V3-IDEA-69` 4-node M2 `ABBA`): a pinned 4-worker `QOS_CLASS_USER_INTERACTIVE` `pthread` pool
    /// (`affinityTags = 2, 3`) measured `+4.33 ms/step` slower across `node1`–`node4` (`217.14 -> 221.47 ms/step`)
    /// because waking 4 `USER_INTERACTIVE` pthreads on P-cores `2` and `3` `8` times/step preempted M2's
    /// TB4 raw-L2 BPF spin and expert prefetch workers, whereas `concurrentPerform` dispatches blocking
    /// `pread` syscalls cleanly across warm GCD workers (including M2's 4 E-cores) with zero P-core preemption.
    @inline(__always)
    private static func runColdPreadChunks(count: Int, _ body: @Sendable (Int) -> Void) {
        DispatchQueue.concurrentPerform(iterations: count, execute: body)
    }

    private static func preadExactStatic(
        fd: Int32,
        destination: UnsafeMutableRawPointer,
        byteCount: Int,
        fileOffset: UInt64
    ) throws {
        var completed = 0
        while completed < byteCount {
            let n = Darwin.pread(
                fd,
                destination.advanced(by: completed),
                byteCount - completed,
                off_t(fileOffset) + off_t(completed)
            )
            if n < 0 {
                if errno == EINTR { continue }
                throw Mistral5NanoMetalError.invalidBuffer(
                    "NanoSparseKVStore pread failed at \(fileOffset): errno \(errno)")
            }
            if n == 0 { break }
            completed += n
        }
        guard completed == byteCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore short pread at \(fileOffset): expected \(byteCount), got \(completed)")
        }
    }

    /// Gathers `localIndices` (sorted local owned row indices, up to `2,048`) directly into
    /// preallocated GPU-shared `keysDestination` and `valuesDestination` buffers with **zero heap `Data`**.
    /// Hot rows come straight from `hotKeys`/`hotValues`; any cold rows are coalesced into contiguous
    /// `F_NOCACHE` `pread` spans and promoted into the hot ring (flushing any dirty victim slot first).
    public func gatherRows(
        localIndices: [Int],
        keysDestination: UnsafeMutablePointer<UInt16>,
        valuesDestination: UnsafeMutablePointer<UInt16>
    ) throws {
        if localIndices.isEmpty { return }
        let mask = hotCapacity - 1
        var cursor = 0
        while cursor < localIndices.count {
            let row = localIndices[cursor]
            guard row >= 0, row < ownedRowCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "NanoSparseKVStore row \(row) out of range 0..<\(ownedRowCount)")
            }
            let slot = row & mask
            if hotTags[slot] == row {
                loadHotSlot(
                    slot,
                    keyDst: keysDestination.advanced(by: cursor * Self.headDim),
                    valueDst: valuesDestination.advanced(by: cursor * Self.headDim)
                )
                cursor += 1
                continue
            }

            // Coalesce consecutive cold rows into a single pread.
            let runStartPos = cursor
            let startRow = row
            var endRow = row
            while cursor + 1 < localIndices.count {
                let nextRow = localIndices[cursor + 1]
                guard nextRow >= 0, nextRow < ownedRowCount else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "NanoSparseKVStore row \(nextRow) out of range 0..<\(ownedRowCount)")
                }
                if nextRow == endRow + 1, hotTags[nextRow & mask] != nextRow {
                    cursor += 1
                    endRow = nextRow
                } else {
                    break
                }
            }
            let runCount = endRow - startRow + 1
            // Ensure all target victim slots in the hot ring have been flushed before promotion!
            for offset in 0..<runCount {
                let victimSlot = (startRow + offset) & mask
                if hotDirty[victimSlot], hotTags[victimSlot] >= 0 {
                    try flushDirtyRunStarting(atSlot: victimSlot)
                }
            }

            let rowStride = encodedFullRowBytes
            let byteCount = runCount * rowStride
            if writeStaging.count < byteCount {
                writeStaging = [UInt8](repeating: 0, count: byteCount)
            }
            try writeStaging.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                try preadExact(
                    destination: base,
                    byteCount: byteCount,
                    fileOffset: UInt64(startRow) * UInt64(rowStride)
                )
                for offset in 0..<runCount {
                    let src = base.advanced(by: offset * rowStride)
                    let dstIdx = runStartPos + offset
                    let kDst = keysDestination.advanced(by: dstIdx * Self.headDim)
                    let vDst = valuesDestination.advanced(by: dstIdx * Self.headDim)
                    let fetchedRow = startRow + offset
                    let fetchedSlot = fetchedRow & mask
                    storeEncodedDiskRowAndUnpack(
                        from: src,
                        intoHotSlot: fetchedSlot,
                        keyDst: kDst,
                        valueDst: vDst
                    )
                    hotTags[fetchedSlot] = fetchedRow
                    hotDirty[fetchedSlot] = false
                }
            }
            cursor += 1
        }
    }

    internal static func pwriteExactForTesting(
        fd: Int32,
        source: [UInt8],
        byteCount: Int,
        fileOffset: UInt64,
        writer: (Int32, UnsafeRawPointer, Int, off_t) -> Int = { Darwin.pwrite($0, $1, $2, $3) }
    ) throws {
        try source.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var completed = 0
            while completed < byteCount {
                let n = writer(
                    fd,
                    base.advanced(by: completed),
                    byteCount - completed,
                    off_t(fileOffset) + off_t(completed)
                )
                if n < 0 {
                    if errno == EINTR { continue }
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "NanoSparseKVStore pwrite failed at \(fileOffset): errno \(errno)")
                }
                if n == 0 {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "NanoSparseKVStore zero-progress pwrite at \(fileOffset): expected \(byteCount), wrote \(completed)")
                }
                completed += n
            }
        }
    }

    private func pwriteExact(
        source: [UInt8],
        byteCount: Int,
        fileOffset: UInt64
    ) throws {
        try Self.pwriteExactForTesting(
            fd: fd,
            source: source,
            byteCount: byteCount,
            fileOffset: fileOffset
        )
    }

    private func preadExact(
        destination: UnsafeMutableRawPointer,
        byteCount: Int,
        fileOffset: UInt64
    ) throws {
        var completed = 0
        while completed < byteCount {
            let n = Darwin.pread(
                fd,
                destination.advanced(by: completed),
                byteCount - completed,
                off_t(fileOffset) + off_t(completed)
            )
            if n < 0 {
                if errno == EINTR { continue }
                throw Mistral5NanoMetalError.invalidBuffer(
                    "NanoSparseKVStore pread failed at \(fileOffset): errno \(errno)")
            }
            if n == 0 { break }
            completed += n
        }
        guard completed == byteCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore short pread at \(fileOffset): expected \(byteCount), got \(completed)")
        }
    }
}
