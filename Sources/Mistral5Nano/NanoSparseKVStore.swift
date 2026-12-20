import Darwin
import Foundation
import Metal
import MetalBackend
import Package

/// Bounded zero-swap DCP sparse-MQA KV store for one sparse decoder block.
///
/// Combines:
/// 1. An `F_NOCACHE` `pread`/`pwrite` per-layer SSD row file (`1,024 B/row` = `256` BF16 K + `256` BF16 V)
///    so long contexts (`11.5K` .. `256K` .. `1M`) never grow heap RAM or macOS UBC page cache.
/// 2. A fixed-capacity hot-row ring buffer (`hotCapacity` owned rows/rank, default `4,096` = `4 MiB/layer`,
///    covering `16,384` global tokens across 4 ranks in RAM!) so short/medium prompts (including the
///    entire `11,497`-token owner prompt!) hit RAM 100% of the time with zero SSD KV reads during decode.
/// 3. A fixed `2,048`-row (`2 MiB/layer`) GPU-shared `replicatedKV` buffer for the short-context (`<= 2,048`)
///    all-visible fast path that skips cross-rank query/partial gathers.
public final class NanoSparseKVStore: @unchecked Sendable {
    public static let headDim = 256
    public static let halfRowBytes = headDim * 2 // 512 B
    public static let fullRowBytes = halfRowBytes * 2 // 1,024 B
    public static let allVisibleLimit = 2_048

    public let blockIndex: Int
    public let maximumOwnedRows: Int
    public let hotCapacity: Int
    public let fileURL: URL

    /// Fixed `2,048 x 256` BF16 (`1 MiB`) replicated keys for `position < 2,048`.
    public let replicatedKeysBuffer: MTLBuffer
    /// Fixed `2,048 x 256` BF16 (`1 MiB`) replicated values for `position < 2,048`.
    public let replicatedValuesBuffer: MTLBuffer

    private let fd: Int32
    private var ownedRowCount = 0
    private var replicatedRowCount = 0
    private var hotTags: [Int]
    private var hotKeys: [UInt16]
    private var hotValues: [UInt16]
    private var writeStaging: [UInt8]

    public init(
        device: MTLDevice,
        directory: URL,
        blockIndex: Int,
        rank: Int,
        maximumOwnedRows: Int,
        hotCapacity: Int = 4_096
    ) throws {
        guard maximumOwnedRows > 0, hotCapacity > 0, (hotCapacity & (hotCapacity - 1)) == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore requires positive maximumOwnedRows and power-of-two hotCapacity")
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("nano-kv-r\(rank)-b\(blockIndex).bin")
        let opened = Darwin.open(
            url.path,
            O_RDWR | O_CREAT | O_TRUNC,
            S_IRUSR | S_IWUSR
        )
        guard opened >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "failed to open \(url.path) for NanoSparseKVStore: errno \(errno)")
        }
        _ = Darwin.fcntl(opened, F_NOCACHE, 1)

        guard
            let repK = device.makeBuffer(
                length: Self.allVisibleLimit * Self.halfRowBytes,
                options: .storageModeShared),
            let repV = device.makeBuffer(
                length: Self.allVisibleLimit * Self.halfRowBytes,
                options: .storageModeShared)
        else {
            Darwin.close(opened)
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate NanoSparseKVStore replicated all-visible buffers")
        }

        self.blockIndex = blockIndex
        self.maximumOwnedRows = maximumOwnedRows
        self.hotCapacity = hotCapacity
        self.fileURL = url
        self.fd = opened
        self.replicatedKeysBuffer = repK
        self.replicatedValuesBuffer = repV
        self.hotTags = [Int](repeating: -1, count: hotCapacity)
        self.hotKeys = [UInt16](repeating: 0, count: hotCapacity * Self.headDim)
        self.hotValues = [UInt16](repeating: 0, count: hotCapacity * Self.headDim)
        self.writeStaging = [UInt8](repeating: 0, count: 256 * Self.fullRowBytes)
    }

    deinit {
        if fd >= 0 {
            Darwin.close(fd)
        }
        try? FileManager.default.removeItem(at: fileURL)
    }

    public var localCount: Int { ownedRowCount }
    public var allVisibleCount: Int { replicatedRowCount }

    public func reset() {
        ownedRowCount = 0
        replicatedRowCount = 0
        for i in 0..<hotTags.count {
            hotTags[i] = -1
        }
        _ = Darwin.ftruncate(fd, 0)
    }

    /// Truncates the store back to `ownedRows` local rows and `replicatedRows` all-visible rows
    /// (used for O(1) prefix-cache rollback without reallocating files or buffers).
    public func rewind(ownedRows: Int, replicatedRows: Int) throws {
        guard ownedRows >= 0, ownedRows <= ownedRowCount,
            replicatedRows >= 0, replicatedRows <= min(replicatedRowCount, Self.allVisibleLimit)
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid NanoSparseKVStore rewind counts")
        }
        for i in 0..<hotTags.count where hotTags[i] >= ownedRows {
            hotTags[i] = -1
        }
        ownedRowCount = ownedRows
        replicatedRowCount = replicatedRows
        _ = Darwin.ftruncate(fd, off_t(ownedRows * Self.fullRowBytes))
    }

    /// Appends one owned BF16 `[K (256) | V (256)]` row to the hot ring and SSD backing file.
    public func appendOwned(
        keyBF16: UnsafePointer<UInt16>,
        valueBF16: UnsafePointer<UInt16>
    ) throws {
        guard ownedRowCount < maximumOwnedRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore block \(blockIndex) exceeded maximumOwnedRows (\(maximumOwnedRows))")
        }
        let row = ownedRowCount
        let slot = row & (hotCapacity - 1)
        hotKeys.withUnsafeMutableBufferPointer { hk in
            guard let dst = hk.baseAddress else { return }
            memcpy(dst.advanced(by: slot * Self.headDim), keyBF16, Self.halfRowBytes)
        }
        hotValues.withUnsafeMutableBufferPointer { hv in
            guard let dst = hv.baseAddress else { return }
            memcpy(dst.advanced(by: slot * Self.headDim), valueBF16, Self.halfRowBytes)
        }
        hotTags[slot] = row

        writeStaging.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(base, keyBF16, Self.halfRowBytes)
            memcpy(base.advanced(by: Self.halfRowBytes), valueBF16, Self.halfRowBytes)
        }
        try pwriteExact(
            source: writeStaging,
            byteCount: Self.fullRowBytes,
            fileOffset: UInt64(row) * UInt64(Self.fullRowBytes)
        )
        ownedRowCount += 1
    }

    /// Appends `count` owned BF16 K and V rows in a single coalesced `pwrite` for chunked prefill.
    public func appendOwnedBatch(
        keysBF16: UnsafePointer<UInt16>,
        valuesBF16: UnsafePointer<UInt16>,
        count: Int
    ) throws {
        guard count >= 0 else { return }
        if count == 0 { return }
        guard ownedRowCount + count <= maximumOwnedRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "NanoSparseKVStore batch exceeded maximumOwnedRows (\(maximumOwnedRows))")
        }
        let neededBytes = count * Self.fullRowBytes
        if writeStaging.count < neededBytes {
            writeStaging = [UInt8](repeating: 0, count: neededBytes)
        }
        let mask = hotCapacity - 1
        let startRow = ownedRowCount
        hotKeys.withUnsafeMutableBufferPointer { hk in
            hotValues.withUnsafeMutableBufferPointer { hv in
                writeStaging.withUnsafeMutableBytes { raw in
                    guard let hkBase = hk.baseAddress,
                        let hvBase = hv.baseAddress,
                        let base = raw.baseAddress
                    else { return }
                    for i in 0..<count {
                        let row = startRow + i
                        let slot = row & mask
                        let kSrc = keysBF16.advanced(by: i * Self.headDim)
                        let vSrc = valuesBF16.advanced(by: i * Self.headDim)
                        memcpy(hkBase.advanced(by: slot * Self.headDim), kSrc, Self.halfRowBytes)
                        memcpy(hvBase.advanced(by: slot * Self.headDim), vSrc, Self.halfRowBytes)
                        hotTags[slot] = row
                        let dst = base.advanced(by: i * Self.fullRowBytes)
                        memcpy(dst, kSrc, Self.halfRowBytes)
                        memcpy(dst.advanced(by: Self.halfRowBytes), vSrc, Self.halfRowBytes)
                    }
                }
            }
        }
        try pwriteExact(
            source: writeStaging,
            byteCount: neededBytes,
            fileOffset: UInt64(startRow) * UInt64(Self.fullRowBytes)
        )
        ownedRowCount += count
    }

    /// Appends one BF16 K/V row to the fixed `<= 2,048` replicated all-visible GPU buffers.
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
        memcpy(
            replicatedKeysBuffer.contents().advanced(by: globalPosition * Self.halfRowBytes),
            keyBF16,
            Self.halfRowBytes
        )
        memcpy(
            replicatedValuesBuffer.contents().advanced(by: globalPosition * Self.halfRowBytes),
            valueBF16,
            Self.halfRowBytes
        )
        replicatedRowCount += 1
    }

    /// Gathers `localIndices` (sorted local owned row indices, up to `2,048`) directly into
    /// preallocated GPU-shared `keysDestination` and `valuesDestination` buffers with **zero heap `Data`**.
    /// Hot rows come straight from `hotKeys`/`hotValues`; any cold rows are coalesced into contiguous
    /// `F_NOCACHE` `pread` spans and promoted into the hot ring.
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
                hotKeys.withUnsafeBufferPointer { hk in
                    guard let src = hk.baseAddress else { return }
                    memcpy(
                        keysDestination.advanced(by: cursor * Self.headDim),
                        src.advanced(by: slot * Self.headDim),
                        Self.halfRowBytes
                    )
                }
                hotValues.withUnsafeBufferPointer { hv in
                    guard let src = hv.baseAddress else { return }
                    memcpy(
                        valuesDestination.advanced(by: cursor * Self.headDim),
                        src.advanced(by: slot * Self.headDim),
                        Self.halfRowBytes
                    )
                }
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
            let byteCount = runCount * Self.fullRowBytes
            if writeStaging.count < byteCount {
                writeStaging = [UInt8](repeating: 0, count: byteCount)
            }
            try writeStaging.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                try preadExact(
                    destination: base,
                    byteCount: byteCount,
                    fileOffset: UInt64(startRow) * UInt64(Self.fullRowBytes)
                )
                for offset in 0..<runCount {
                    let src = base.advanced(by: offset * Self.fullRowBytes)
                    let dstIdx = runStartPos + offset
                    let kDst = keysDestination.advanced(by: dstIdx * Self.headDim)
                    let vDst = valuesDestination.advanced(by: dstIdx * Self.headDim)
                    memcpy(kDst, src, Self.halfRowBytes)
                    memcpy(vDst, src.advanced(by: Self.halfRowBytes), Self.halfRowBytes)
                    let fetchedRow = startRow + offset
                    let fetchedSlot = fetchedRow & mask
                    hotKeys.withUnsafeMutableBufferPointer { hk in
                        guard let dst = hk.baseAddress else { return }
                        memcpy(dst.advanced(by: fetchedSlot * Self.headDim), kDst, Self.halfRowBytes)
                    }
                    hotValues.withUnsafeMutableBufferPointer { hv in
                        guard let dst = hv.baseAddress else { return }
                        memcpy(dst.advanced(by: fetchedSlot * Self.headDim), vDst, Self.halfRowBytes)
                    }
                    hotTags[fetchedSlot] = fetchedRow
                }
            }
            cursor += 1
        }
    }

    private func pwriteExact(
        source: [UInt8],
        byteCount: Int,
        fileOffset: UInt64
    ) throws {
        try source.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var completed = 0
            while completed < byteCount {
                let n = Darwin.pwrite(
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
                completed += n
            }
        }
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
