import Foundation
import Metal
import MetalBackend
import Package

/// Growable indexer-key cache held in Metal shared buffers.
///
/// Two precisions are supported:
/// - `.bf16` (default): 128 BF16 values = 256 B/row, bit-identical to the original layout.
/// - `.q8` (`TTDD_NANO_INDEXER_BITS=8`, or implied by `TTDD_NANO_SHARED_KV=1`): symmetric
///   per-row INT8 keys (128 B/row) + one FP32 scale (4 B/row) = 132 B/row. Quantization is
///   deterministic: the key is rounded to BF16 first, then `scale = maxAbs / 127` (or `1` for
///   all-zero rows) and `q = clamp(rint(v / scale), -127, 127)`.
///
/// Snapshot/restore interfaces keep the existing `[UInt16]` shape (`rowCount * 128` elements).
/// In `.q8` mode each row is packed exactly as 64 UInt16 key words (128 little-endian INT8 bytes)
/// plus 2 UInt16 words holding the FP32 scale bit pattern (66 words used, remaining 62 zero),
/// so q8 snapshots are bit-exact and cannot be confused with BF16 snapshots (the cache profile tag
/// includes the indexer precision).
///
/// ### Thread-Confinement Contract (`NB-127`)
/// Mutating and row-reading methods (`reserveSlot`, `append*`, `restore*`, `rewind`, `reset*`, `clonePrefix`)
/// are confined to the owning rank's single inference thread (`assertOwnerThread()`). Only `allocatedBytes`
/// is synchronized via `statsLock` for the background 2-second KV telemetry publisher.
public final class Mistral5NanoIndexerKeyStorage: @unchecked Sendable {
    public enum Precision: Int, Sendable, Equatable {
        case bf16 = 16
        case q8 = 8

        public static func resolved(
            environment: [String: String] = ProcessInfo.processInfo.environment
        ) -> Precision {
            if let raw = environment["TTDD_NANO_INDEXER_BITS"], let bits = Int(raw) {
                if bits == 8 { return .q8 }
                if bits == 16 { return .bf16 }
            }
            if environment["TTDD_NANO_SHARED_KV"] == "1" {
                return .q8
            }
            return .bf16
        }
    }

    public let precision: Precision
    private let device: MTLDevice
    private let context: MetalContext?
    public let maximumRows: Int
    private var capacity: Int
    private var buffer: MTLBuffer
    private var scaleBuffer: MTLBuffer?
    public private(set) var count = 0
    private let statsLock = NSLock()
    private var allocatedByteCount: Int = 0
    private var ownerThread: ObjectIdentifier?

    internal func assertOwnerThread(function: StaticString = #function) {
        let current = ObjectIdentifier(Thread.current)
        statsLock.lock()
        if let existing = ownerThread {
            statsLock.unlock()
            precondition(
                existing == current,
                "Mistral5NanoIndexerKeyStorage cross-thread mutation in \(function)")
        } else {
            ownerThread = current
            statsLock.unlock()
        }
    }

    public func unbindOwnerThread() {
        statsLock.lock()
        ownerThread = nil
        statsLock.unlock()
    }

    public static let keyColumns = 128

    public var keysRowBytes: Int { precision == .bf16 ? 256 : 128 }
    public var scaleRowBytes: Int { precision == .q8 ? 4 : 0 }
    public var keysBuffer: MTLBuffer { buffer }
    public var scalesBuffer: MTLBuffer? { scaleBuffer }
    public var allocatedBytes: Int {
        statsLock.lock()
        let value = allocatedByteCount
        statsLock.unlock()
        return value
    }

    /// BF16-only compatibility accessor. All precision-aware paths must use `keysBuffer` /
    /// `scalesBuffer` and the pack/score helpers instead.
    public var bf16Buffer: MTLBuffer {
        precondition(
            precision == .bf16,
            "bf16Buffer is BF16-only; use the precision-aware indexer API")
        return buffer
    }

    public init(
        device: MTLDevice, maximumRows: Int,
        initialCapacity: Int = 1024,
        context: MetalContext? = nil,
        precision: Precision? = nil
    ) throws {
        guard maximumRows > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key capacity must be positive")
        }
        self.device = device
        self.context = context
        let resolvedPrecision = precision ?? Precision.resolved()
        self.precision = resolvedPrecision
        self.maximumRows = maximumRows
        self.capacity = min(max(1, initialCapacity), maximumRows)
        let localKeysRowBytes = resolvedPrecision == .bf16 ? 256 : 128
        let localScaleRowBytes = resolvedPrecision == .q8 ? 4 : 0
        let keysBytes = self.capacity * localKeysRowBytes
        if let context {
            self.buffer = try context.makeSharedBuffer(
                byteCount: keysBytes, pinResident: false, allowHeap: false)
            if self.precision == .q8 {
                self.scaleBuffer = try context.makeSharedBuffer(
                    byteCount: self.capacity * 4, pinResident: false, allowHeap: false)
            } else {
                self.scaleBuffer = nil
            }
        } else {
            guard let keys = device.makeBuffer(
                length: keysBytes, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate indexer key buffer")
            }
            self.buffer = keys
            if self.precision == .q8 {
                guard let scales = device.makeBuffer(
                    length: self.capacity * 4, options: .storageModeShared)
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "cannot allocate indexer key scale buffer")
                }
                self.scaleBuffer = scales
            } else {
                self.scaleBuffer = nil
            }
        }
        if self.precision == .q8, let scales = self.scaleBuffer {
            memset(self.buffer.contents(), 0, keysBytes)
            let scalePtr = scales.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<self.capacity { scalePtr[i] = 1.0 }
        }
        self.allocatedByteCount = self.capacity * (localKeysRowBytes + localScaleRowBytes)
    }

    // MARK: - Buffer growth / allocation

    private func allocateKeys(capacity: Int) throws -> MTLBuffer {
        let byteCount = capacity * keysRowBytes
        if let context {
            return try context.makeSharedBuffer(
                byteCount: byteCount, pinResident: false, allowHeap: false)
        }
        guard let raw = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot grow indexer key buffer")
        }
        return raw
    }

    private func allocateScales(capacity: Int) throws -> MTLBuffer? {
        guard precision == .q8 else { return nil }
        let byteCount = capacity * 4
        if let context {
            return try context.makeSharedBuffer(
                byteCount: byteCount, pinResident: false, allowHeap: false)
        }
        guard let raw = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot grow indexer scale buffer")
        }
        return raw
    }

    private func grow(to newCapacity: Int) throws {
        guard newCapacity > capacity else { return }
        let newKeys = try allocateKeys(capacity: newCapacity)
        let newScales = try allocateScales(capacity: newCapacity)
        if count != 0 {
            memcpy(newKeys.contents(), buffer.contents(), count * keysRowBytes)
            if precision == .q8, let srcScales = scaleBuffer, let dstScales = newScales {
                memcpy(dstScales.contents(), srcScales.contents(), count * 4)
            }
        }
        buffer = newKeys
        scaleBuffer = newScales
        capacity = newCapacity
        statsLock.lock()
        allocatedByteCount = capacity * (keysRowBytes + scaleRowBytes)
        statsLock.unlock()
    }

    private func ensureCapacity(_ target: Int) throws {
        guard target > capacity else { return }
        var next = max(1, capacity)
        while next < target {
            next = min(maximumRows, max(next + 1, next * 2))
        }
        try grow(to: next)
    }

    public func reserveSlot() throws -> Int {
        assertOwnerThread()
        guard count < maximumRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key cache reached its row limit")
        }
        if count == capacity {
            let next = min(maximumRows, max(capacity + 1, capacity * 2))
            try grow(to: next)
        }
        let row = count
        count += 1
        if precision == .q8 {
            // Zero the fresh row and set neutral scale `1.0` so a reserve-only caller never observes uninitialized keys.
            memset(buffer.contents().advanced(by: row * 128), 0, 128)
            if let scales = scaleBuffer {
                scales.contents().advanced(by: row * 4).assumingMemoryBound(to: Float.self).pointee = 1.0
            }
        }
        return row
    }

    /// Pre-grows buffers to `rows` without changing `count` (used by the shared-KV memory
    /// qualification hook so 4×1M indexer RAM can be measured without a 5.9-hour prefill).
    /// Initializes unowned q8 key bytes to `0` and scales to `1.0` (`NB-89`), matching `reserveSlot()`
    /// and `clearAllRows()`.
    public func preallocateRows(_ rows: Int) throws {
        assertOwnerThread()
        let target = min(max(0, rows), maximumRows)
        guard target > 0 else { return }
        if target > capacity {
            try ensureCapacity(target)
        }
        if precision == .q8 {
            let start = min(count, target)
            if target > start {
                memset(
                    buffer.contents().advanced(by: start * 128), 0,
                    (target - start) * 128)
                if let scales = scaleBuffer {
                    let scalePtr = scales.contents().assumingMemoryBound(to: Float.self)
                    for idx in start..<target {
                        scalePtr[idx] = 1.0
                    }
                }
            }
        }
    }

    // MARK: - Quantization helpers (deterministic CPU/GPU parity)

    /// Quantizes one BF16 row into 128 INT8 values plus a symmetric per-row FP32 scale.
    @inline(__always)
    private func quantizeBF16Row(
        _ src: UnsafePointer<UInt16>,
        keysDst: UnsafeMutablePointer<Int8>,
        scaleDst: UnsafeMutablePointer<Float>
    ) {
        var maxAbs: Float = 0
        for i in 0..<Self.keyColumns {
            let v = BF16.toFloat(src[i])
            let a = abs(v)
            if a > maxAbs { maxAbs = a }
        }
        let hasValidScale = maxAbs.isFinite && maxAbs >= Float.leastNormalMagnitude
        let scale: Float = hasValidScale ? maxAbs / 127.0 : 1.0
        let inv: Float = hasValidScale ? 127.0 / maxAbs : 0.0
        for i in 0..<Self.keyColumns {
            let v = BF16.toFloat(src[i])
            let prod = hasValidScale && v.isFinite ? (v * inv) : 0.0
            var q = prod.isFinite ? prod.rounded(.toNearestOrEven) : (prod > 0 ? 127.0 : (prod < 0 ? -127.0 : 0.0))
            if q > 127 { q = 127 }
            if q < -127 { q = -127 }
            keysDst[i] = Int8(clamping: Int(q))
        }
        scaleDst.pointee = scale
    }

    private func quantizeFloatRow(
        _ key: [Float],
        keysDst: UnsafeMutablePointer<Int8>,
        scaleDst: UnsafeMutablePointer<Float>
    ) {
        var rounded = [Float](repeating: 0, count: Self.keyColumns)
        var maxAbs: Float = 0
        for i in 0..<Self.keyColumns {
            let v = BF16.toFloat(BF16.fromFloat(key[i]))
            rounded[i] = v
            let a = abs(v)
            if a > maxAbs { maxAbs = a }
        }
        let hasValidScale = maxAbs.isFinite && maxAbs >= Float.leastNormalMagnitude
        let scale: Float = hasValidScale ? maxAbs / 127.0 : 1.0
        let inv: Float = hasValidScale ? 127.0 / maxAbs : 0.0
        for i in 0..<Self.keyColumns {
            let v = rounded[i]
            let prod = hasValidScale && v.isFinite ? (v * inv) : 0.0
            var q = prod.isFinite ? prod.rounded(.toNearestOrEven) : (prod > 0 ? 127.0 : (prod < 0 ? -127.0 : 0.0))
            if q > 127 { q = 127 }
            if q < -127 { q = -127 }
            keysDst[i] = Int8(clamping: Int(q))
        }
        scaleDst.pointee = scale
    }

    @inline(__always)
    private func writeBF16Row(
        slot: Int,
        src: UnsafePointer<UInt16>
    ) {
        if precision == .bf16 {
            memcpy(
                buffer.contents().advanced(by: slot * 256),
                src, 256)
            return
        }
        let keys = buffer.contents().advanced(by: slot * 128)
            .assumingMemoryBound(to: Int8.self)
        guard let scalesBuf = scaleBuffer else { return }
        let scales = scalesBuf.contents().advanced(by: slot * 4)
            .assumingMemoryBound(to: Float.self)
        quantizeBF16Row(src, keysDst: keys, scaleDst: scales)
    }

    public func append(_ key: [Float]) throws {
        guard key.count == Self.keyColumns else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key must have 128 values")
        }
        if precision == .bf16 {
            let bits = key.map { BF16.fromFloat($0) }
            try bits.withUnsafeBytes { raw in
                try appendBF16(Data(raw))
            }
            return
        }
        let slot = try reserveSlot()
        let keys = buffer.contents().advanced(by: slot * 128)
            .assumingMemoryBound(to: Int8.self)
        guard let scalesBuf = scaleBuffer else {
            throw Mistral5NanoMetalError.invalidBuffer("q8 indexer scale buffer missing")
        }
        let scales = scalesBuf.contents().advanced(by: slot * 4)
            .assumingMemoryBound(to: Float.self)
        quantizeFloatRow(key, keysDst: keys, scaleDst: scales)
    }

    public func appendBF16(_ keyBF16: Data) throws {
        guard keyBF16.count == 256 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key must have 128 BF16 values")
        }
        guard count < maximumRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key cache reached its row limit")
        }
        let slot = try reserveSlot()
        keyBF16.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            writeBF16Row(
                slot: slot,
                src: base.assumingMemoryBound(to: UInt16.self))
        }
    }

    /// Reserves one row and writes it from a BF16 source pointer (CPU write path). Returns the row.
    @discardableResult
    public func appendOwnedRowBF16(_ src: UnsafePointer<UInt16>) throws -> Int {
        let slot = try reserveSlot()
        writeBF16Row(slot: slot, src: src)
        return slot
    }

    /// Compatibility helper for callers that reserve a slot in BF16 mode and write directly through
    /// `bf16Buffer`; in q8 mode this is a precondition failure.
    @inline(__always)
    public func bf16RowOffset(slot: Int) -> Int {
        precondition(precision == .bf16)
        return slot * 256
    }

    // MARK: - Snapshot / restore (exact in both precisions)

    private func packQ8Rows(rowCount: Int) -> [UInt16] {
        var out = [UInt16](
            repeating: 0, count: rowCount * Self.keyColumns)
        guard let scales = scaleBuffer else { return out }
        let keysBase = buffer.contents().assumingMemoryBound(to: Int8.self)
        let scalesBase = scales.contents().assumingMemoryBound(to: Float.self)
        for row in 0..<rowCount {
            let base = row * Self.keyColumns
            let src = keysBase.advanced(by: row * 128)
            for i in 0..<64 {
                let lo = UInt16(UInt8(bitPattern: src[2 * i]))
                let hi = UInt16(UInt8(bitPattern: src[2 * i + 1]))
                out[base + i] = lo | (hi << 8)
            }
            let bits = scalesBase[row].bitPattern
            out[base + 64] = UInt16(bits & 0xFFFF)
            out[base + 65] = UInt16(bits >> 16)
        }
        return out
    }

    private func unpackQ8Rows(_ words: [UInt16], rowCount: Int) {
        guard let scales = scaleBuffer else { return }
        let keysBase = buffer.contents().assumingMemoryBound(to: Int8.self)
        let scalesBase = scales.contents().assumingMemoryBound(to: Float.self)
        for row in 0..<rowCount {
            let base = row * Self.keyColumns
            let dst = keysBase.advanced(by: row * 128)
            for i in 0..<64 {
                let word = words[base + i]
                dst[2 * i] = Int8(bitPattern: UInt8(word & 0xFF))
                dst[2 * i + 1] = Int8(bitPattern: UInt8((word >> 8) & 0xFF))
            }
            let lo = UInt32(words[base + 64])
            let hi = UInt32(words[base + 65])
            scalesBase[row] = Float(bitPattern: lo | (hi << 16))
        }
    }

    public func captureFirstRows(_ rowCount: Int) -> [UInt16]? {
        guard rowCount >= 0, rowCount <= count else { return nil }
        if precision == .q8 {
            return packQ8Rows(rowCount: rowCount)
        }
        let elemCount = rowCount * Self.keyColumns
        let ptr = buffer.contents().bindMemory(to: UInt16.self, capacity: max(1, elemCount))
        return Array(UnsafeBufferPointer(start: ptr, count: elemCount))
    }

    public func restoreFirstRows(_ data: [UInt16], rowCount: Int) throws {
        guard rowCount >= 0, rowCount <= maximumRows,
            data.count == rowCount * Self.keyColumns
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer key first-rows snapshot")
        }
        try ensureCapacity(rowCount)
        self.count = rowCount
        if rowCount == 0 { return }
        if precision == .q8 {
            unpackQ8Rows(data, rowCount: rowCount)
            return
        }
        data.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(buffer.contents(), base, rowCount * 256)
            }
        }
    }

    public func reset() {
        count = 0
    }

    /// Zeros all allocated key rows and resets q8 scales to `1.0` (audit/verification helper).
    public func clearAllRows() {
        memset(buffer.contents(), 0, capacity * keysRowBytes)
        if let scales = scaleBuffer {
            let ptr = scales.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<capacity { ptr[i] = 1.0 }
        }
    }

    /// Truncates `count` in `O(1)` (`0` bytes copied!) for prefix-cache restore and MTP v2 speculative rollback.
    public func rewind(to newCount: Int) throws {
        guard newCount >= 0, newCount <= count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid indexer key rewind count \(newCount) (current \(count))")
        }
        count = newCount
    }

    /// Resets `count = 0` and trims any oversized demand-grown buffers back down to `baselineRows`
    /// (`default 1,024` owned rows/rank = `4,096` global tokens = `256 KiB/block`) when a long-context
    /// session slot closes (`Phase 2 Milestone M1.1`), keeping 4-slot `IOGPU` strictly bounded!
    public func resetAndTrim(baselineRows: Int = 1_024) throws {
        count = 0
        let targetCap = min(max(1, baselineRows), maximumRows)
        guard capacity > targetCap else { return }
        let newKeys = try allocateKeys(capacity: targetCap)
        let newScales = try allocateScales(capacity: targetCap)
        buffer = newKeys
        scaleBuffer = newScales
        capacity = targetCap
        statsLock.lock()
        allocatedByteCount = capacity * (keysRowBytes + scaleRowBytes)
        statsLock.unlock()
    }

    /// Clones the first `rowCount` indexer keys from `source` into this slot's storage (`Phase 2 Milestone M1.2`).
    public func clonePrefix(from source: Mistral5NanoIndexerKeyStorage, rowCount: Int) throws {
        if source === self {
            try rewind(to: rowCount)
            return
        }
        guard rowCount >= 0, rowCount <= min(maximumRows, source.count) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid indexer key clonePrefix count \(rowCount)")
        }
        guard source.precision == precision else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key clonePrefix precision mismatch")
        }
        try ensureCapacity(rowCount)
        if rowCount > 0 {
            memcpy(
                buffer.contents(), source.buffer.contents(),
                rowCount * keysRowBytes)
            if precision == .q8, let dstScales = scaleBuffer,
                let srcScales = source.scaleBuffer
            {
                memcpy(dstScales.contents(), srcScales.contents(), rowCount * 4)
            }
        }
        self.count = rowCount
    }

    public func snapshotRows() -> (data: Data, count: Int) {
        if precision == .q8 {
            let words = packQ8Rows(rowCount: count)
            return (words.withUnsafeBytes { Data($0) }, count)
        }
        return (Data(bytes: buffer.contents(), count: count * 256), count)
    }

    public func restoreRows(_ data: Data, count: Int) throws {
        guard count >= 0, count <= maximumRows,
            data.count == count * 256
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid indexer key snapshot")
        }
        try ensureCapacity(count)
        self.count = count
        if count == 0 { return }
        if precision == .q8 {
            var words = [UInt16](
                repeating: 0, count: count * Self.keyColumns)
            words.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                data.copyBytes(to: base.assumingMemoryBound(to: UInt8.self), count: count * 256)
            }
            unpackQ8Rows(words, rowCount: count)
            return
        }
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(buffer.contents(), base, count * 256)
        }
    }
}
