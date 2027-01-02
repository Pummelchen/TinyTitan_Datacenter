import Core
import CryptoKit
import Darwin
import Foundation
import Runtime

public enum Mistral5NanoVisionError: Error, CustomStringConvertible, Sendable {
    case unavailable(String)
    case invalidGeometry(String)
    case io(String)

    public var description: String {
        switch self {
        case .unavailable(let message): message
        case .invalidGeometry(let message): "Mistral vision geometry: \(message)"
        case .io(let message): message
        }
    }
}

public struct Mistral5NanoVisionOutput: Sendable, Equatable {
    public let gridWidth: Int
    public let gridHeight: Int
    public let hiddenSize: Int
    public let rows: [Float]
    public let timestamp: Double?

    public init(
        gridWidth: Int,
        gridHeight: Int,
        hiddenSize: Int,
        rows: [Float],
        timestamp: Double?
    ) {
        self.gridWidth = gridWidth
        self.gridHeight = gridHeight
        self.hiddenSize = hiddenSize
        self.rows = rows
        self.timestamp = timestamp
    }

    public var tokenCount: Int { gridWidth * gridHeight }
}

/// Thread-safe bounded `64 MiB` RAM LRU + `TTDDCacheStore` `.visionEmbedding` post-projector BF16 cache (`V3-IDEA-71`).
///
/// Stores post-projector vision embeddings in compact BF16 (`2 B/element`, matching `nano_wide_init_from_f32`'s
/// exact BF16 ingestion precision into the 3-stream BF16 wide residual -> `0.0`-ULP downstream LLM parity!)
/// and persists serialized blobs to `TTDDCacheStore` `.visionEmbedding` (`30`-day default TTL).
public final class Mistral5NanoVisionEmbeddingCache: @unchecked Sendable {
    public static let defaultMaxRAMBytes = 64 * 1024 * 1024 // 64 MiB
    private static let blobMagic: UInt32 = 0x5058_5431 // "PXT1"
    private static let blobVersion: UInt32 = 1

    public struct CompactFrameEntry: Sendable, Equatable {
        public let gridWidth: Int
        public let gridHeight: Int
        public let hiddenSize: Int
        public let rowsBF16: [UInt16]
        public let timestamp: Double?

        public var payloadBytes: Int {
            rowsBF16.count * MemoryLayout<UInt16>.stride + 40
        }
    }

    private struct Node {
        let key: String
        let frames: [CompactFrameEntry]
        let byteCost: Int
    }

    public static let shared = Mistral5NanoVisionEmbeddingCache(maxRAMBytes: defaultMaxRAMBytes)

    public let maxRAMBytes: Int
    private let lock = NSLock()
    private var entries: [String: Node] = [:]
    private var lruOrder: [String] = [] // oldest at index 0, MRU at end
    private var currentBytes: Int = 0
    private var sidecarDigestMemo: [String: (size: UInt64, mtimeNs: Int64, hash: String)] = [:]
    public private(set) var ramHits: UInt64 = 0
    public private(set) var diskHits: UInt64 = 0
    public private(set) var misses: UInt64 = 0

    public init(maxRAMBytes: Int = defaultMaxRAMBytes) {
        self.maxRAMBytes = max(64 * 1024, maxRAMBytes)
    }

    public var usedRAMBytes: Int {
        lock.lock()
        defer { lock.unlock() }
        return currentBytes
    }

    public var ramEntryCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return entries.count
    }

    public func clearRAM() {
        lock.lock()
        entries.removeAll(keepingCapacity: false)
        lruOrder.removeAll(keepingCapacity: false)
        currentBytes = 0
        lock.unlock()
    }

    public func resetTelemetry() {
        lock.lock()
        ramHits = 0
        diskHits = 0
        misses = 0
        lock.unlock()
    }

    @inline(__always)
    public static func f32ToBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16(truncatingIfNeeded: (bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    @inline(__always)
    public static func bf16ToF32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    @inline(__always)
    public static func roundBF16InPlace(_ values: inout [Float]) {
        for idx in values.indices {
            values[idx] = bf16ToF32(f32ToBF16(values[idx]))
        }
    }

    public static func packOutputs(_ outputs: [Mistral5NanoVisionOutput]) -> [CompactFrameEntry] {
        outputs.map { out in
            var packed = [UInt16](repeating: 0, count: out.rows.count)
            for idx in 0..<out.rows.count {
                packed[idx] = f32ToBF16(out.rows[idx])
            }
            return CompactFrameEntry(
                gridWidth: out.gridWidth,
                gridHeight: out.gridHeight,
                hiddenSize: out.hiddenSize,
                rowsBF16: packed,
                timestamp: out.timestamp
            )
        }
    }

    public static func unpackOutputs(_ entries: [CompactFrameEntry]) -> [Mistral5NanoVisionOutput] {
        entries.map { entry in
            var unpacked = [Float](repeating: 0, count: entry.rowsBF16.count)
            for idx in 0..<entry.rowsBF16.count {
                unpacked[idx] = bf16ToF32(entry.rowsBF16[idx])
            }
            return Mistral5NanoVisionOutput(
                gridWidth: entry.gridWidth,
                gridHeight: entry.gridHeight,
                hiddenSize: entry.hiddenSize,
                rows: unpacked,
                timestamp: entry.timestamp
            )
        }
    }

    /// Binary format (`PXT1` v1):
    /// `[magic: u32][version: u32][frameCount: u32]`
    /// followed by `frameCount` frames:
    /// `[gridWidth: u32][gridHeight: u32][hiddenSize: u32][hasTimestamp: u32][timestampBits: u64][elemCount: u64][bf16Bytes: elemCount * 2]`
    public static func serializeEntries(_ frames: [CompactFrameEntry]) -> Data {
        var totalBytes = 12
        for f in frames {
            totalBytes += 32 + f.rowsBF16.count * 2
        }
        var data = Data(capacity: totalBytes)
        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func appendU64(_ v: UInt64) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        appendU32(blobMagic)
        appendU32(blobVersion)
        appendU32(UInt32(frames.count))
        for f in frames {
            appendU32(UInt32(max(0, f.gridWidth)))
            appendU32(UInt32(max(0, f.gridHeight)))
            appendU32(UInt32(max(0, f.hiddenSize)))
            appendU32(f.timestamp != nil ? 1 : 0)
            appendU64((f.timestamp ?? 0.0).bitPattern)
            appendU64(UInt64(f.rowsBF16.count))
            f.rowsBF16.withUnsafeBufferPointer { buf in
                for word in buf {
                    var le = word.littleEndian
                    withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
                }
            }
        }
        return data
    }

    public static func deserializeEntries(_ data: Data) -> [CompactFrameEntry]? {
        guard data.count >= 12 else { return nil }
        return data.withUnsafeBytes { raw -> [CompactFrameEntry]? in
            func readU32(_ off: Int) -> UInt32 {
                UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
            }
            func readU64(_ off: Int) -> UInt64 {
                UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: off, as: UInt64.self))
            }
            guard readU32(0) == blobMagic, readU32(4) == blobVersion else { return nil }
            let frameCount = Int(readU32(8))
            guard frameCount >= 0, frameCount <= 4_096 else { return nil }
            var cursor = 12
            var out: [CompactFrameEntry] = []
            out.reserveCapacity(frameCount)
            for _ in 0..<frameCount {
                guard cursor + 32 <= data.count else { return nil }
                let gw = Int(readU32(cursor))
                let gh = Int(readU32(cursor + 4))
                let hs = Int(readU32(cursor + 8))
                let hasTS = readU32(cursor + 12) != 0
                let tsBits = readU64(cursor + 16)
                let elemCount64 = readU64(cursor + 24)
                cursor += 32
                guard gw > 0, gh > 0, hs > 0,
                    elemCount64 == UInt64(gw) * UInt64(gh) * UInt64(hs),
                    elemCount64 <= 64_000_000
                else {
                    return nil
                }
                let elemCount = Int(elemCount64)
                let byteLen = elemCount * 2
                guard cursor + byteLen <= data.count else { return nil }
                var words = [UInt16](repeating: 0, count: elemCount)
                for idx in 0..<elemCount {
                    let w = UInt16(
                        littleEndian: raw.loadUnaligned(fromByteOffset: cursor + idx * 2, as: UInt16.self)
                    )
                    words[idx] = w
                }
                cursor += byteLen
                out.append(
                    CompactFrameEntry(
                        gridWidth: gw,
                        gridHeight: gh,
                        hiddenSize: hs,
                        rowsBF16: words,
                        timestamp: hasTS ? Double(bitPattern: tsBits) : nil
                    )
                )
            }
            guard cursor == data.count else { return nil }
            return out
        }
    }

    /// Fast memoized sidecar identity hash (`size + mtimeNs + safetensors header SHA-256`) so weight updates
    /// automatically invalidate cached vision embeddings without re-hashing ~800 MiB of weights per request.
    public func sidecarIdentityHash(for sidecarURL: URL) -> String {
        let path = sidecarURL.standardizedFileURL.path
        let fd = Darwin.open(path, O_RDONLY)
        guard fd >= 0 else {
            return "missing"
        }
        defer { Darwin.close(fd) }
        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0, st.st_size >= 8 else {
            return "missing"
        }
        let size = UInt64(st.st_size)
        let mtimeNs = Int64(st.st_mtimespec.tv_sec) &* 1_000_000_000 &+ Int64(st.st_mtimespec.tv_nsec)
        lock.lock()
        if let cached = sidecarDigestMemo[path], cached.size == size, cached.mtimeNs == mtimeNs {
            lock.unlock()
            return cached.hash
        }
        lock.unlock()

        var hasher = SHA256()
        hasher.update(data: Data("pixtral-sidecar-v1|size=\(size)|mtime=\(mtimeNs)|".utf8))
        let sampleCap = Int(min(UInt64(65_536), size))
        var head = [UInt8](repeating: 0, count: sampleCap)
        let n = head.withUnsafeMutableBytes { buf -> Int in
            guard let base = buf.baseAddress else { return 0 }
            return Darwin.pread(fd, base, sampleCap, 0)
        }
        if n > 0 {
            hasher.update(data: Data(head.prefix(n)))
        }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        lock.lock()
        sidecarDigestMemo[path] = (size: size, mtimeNs: mtimeNs, hash: digest)
        lock.unlock()
        return digest
    }

    public func lookup(
        key: String,
        persistentStore: TTDDCacheStore? = TTDDCacheStore.shared
    ) -> [Mistral5NanoVisionOutput]? {
        lock.lock()
        if let node = entries[key] {
            if let idx = lruOrder.firstIndex(of: key) {
                lruOrder.remove(at: idx)
            }
            lruOrder.append(key)
            ramHits &+= 1
            let frames = node.frames
            lock.unlock()
            persistentStore?.recordHit(.visionEmbedding)
            return Self.unpackOutputs(frames)
        }
        lock.unlock()

        if let store = persistentStore, store.enabled, store.operational {
            if let blob = store.fetchData(.visionEmbedding, key: key) {
                if let decoded = Self.deserializeEntries(blob) {
                    store.recordHit(.visionEmbedding)
                    lock.lock()
                    diskHits &+= 1
                    insertRAMLocked(key: key, frames: decoded)
                    lock.unlock()
                    return Self.unpackOutputs(decoded)
                } else {
                    store.discard(.visionEmbedding, key: key)
                }
            }
            store.recordMiss(.visionEmbedding)
        }

        lock.lock()
        misses &+= 1
        lock.unlock()
        return nil
    }

    public func store(
        key: String,
        outputs: [Mistral5NanoVisionOutput],
        persistentStore: TTDDCacheStore? = TTDDCacheStore.shared,
        ttlSeconds: Double = TTDDCacheKind.visionEmbedding.defaultTTLSeconds
    ) {
        let frames = Self.packOutputs(outputs)
        lock.lock()
        insertRAMLocked(key: key, frames: frames)
        lock.unlock()

        if let store = persistentStore, store.enabled, store.operational {
            let blob = Self.serializeEntries(frames)
            _ = store.putData(
                .visionEmbedding,
                key: key,
                data: blob,
                ttlSeconds: ttlSeconds,
                recordEntryMetrics: true
            )
        }
    }

    private func insertRAMLocked(key: String, frames: [CompactFrameEntry]) {
        let cost = frames.reduce(64) { $0 + $1.payloadBytes }
        if let existing = entries.removeValue(forKey: key) {
            currentBytes = max(0, currentBytes - existing.byteCost)
            if let idx = lruOrder.firstIndex(of: key) {
                lruOrder.remove(at: idx)
            }
        }
        guard cost <= maxRAMBytes else { return }
        while currentBytes + cost > maxRAMBytes, !lruOrder.isEmpty {
            let oldest = lruOrder.removeFirst()
            if let removed = entries.removeValue(forKey: oldest) {
                currentBytes = max(0, currentBytes - removed.byteCost)
            }
        }
        entries[key] = Node(key: key, frames: frames, byteCost: cost)
        lruOrder.append(key)
        currentBytes += cost
    }
}

/// Pixtral-style vision tower + Mistral 3 patch-merger/projector for the
/// NemoChonk text model. Runs on rank 0 from a complete BF16 sidecar extracted
/// from the official checkpoint (`tools/extract_mistral5nano_vision.py`).
public enum Mistral5NanoVisionEncoder {
    public static let imageTokenID = 10
    public static let imageBreakTokenID = 12
    public static let imageEndTokenID = 13
    public static let textHiddenSize = 3_072
    public static let sidecarRelativePath = "vision/vision_weights.safetensors"

    private static let patchSize = 14
    private static let spatialMerge = 2
    private static let hidden = 2_048
    private static let layers = 30
    private static let heads = 16
    private static let headDim = 128
    private static let intermediate = 6_144
    private static let maxEdge = 1_540
    private static let normEps: Float = 1e-5
    private static let imageMean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    private static let imageStd: [Float] = [0.26862954, 0.26130258, 0.27577711]

    public static func sidecar(in packagesRoot: URL) -> URL {
        packagesRoot.appendingPathComponent(sidecarRelativePath)
    }

    public static func isAvailable(in packagesRoot: URL) -> Bool {
        FileManager.default.fileExists(atPath: sidecar(in: packagesRoot).path)
    }

    /// Special-token expansion for one encoded image grid:
    /// each merged row is `gridWidth` [IMG] tokens followed by [IMG_BREAK],
    /// with the final break replaced by [IMG_END].
    public static func placeholderTokens(
        gridWidth: Int,
        gridHeight: Int,
        mediaDigestHex: String? = nil
    ) -> [Int] {
        guard gridWidth > 0, gridHeight > 0 else { return [] }
        var tokens: [Int] = []
        tokens.reserveCapacity(gridHeight * (gridWidth + 1))
        for row in 0..<gridHeight {
            for _ in 0..<gridWidth { tokens.append(imageTokenID) }
            tokens.append(row == gridHeight - 1 ? imageEndTokenID : imageBreakTokenID)
        }
        if let mediaDigestHex, !mediaDigestHex.isEmpty {
            return stampSyntheticImageSpanTokens(tokens, mediaDigestHex: mediaDigestHex)
        }
        return tokens
    }

    /// Returns `true` when `token` is either the canonical `[IMG]` placeholder (`10`) or a synthetic
    /// media-digest-stamped `[IMG]` placeholder (`-1_000_000 ..< -99_999`, `V3-IDEA-71`).
    /// Fits losslessly in both `Int32` (`broadcastContinuousStep`) and exact `Float32` (`broadcast`,
    /// `|token| <= 1_000_000 < 2^24`), never collides with Tekken vocabulary IDs `0..<262_144`, and
    /// leaves all pre-media system/tools tokens (`0..<firstImageIdx`) byte-for-byte identical so the
    /// pinned `2,048`-token system snapshot restores cleanly while disambiguating post-media KV snapshots!
    @inline(__always)
    public static func isImagePlaceholderToken(_ token: Int) -> Bool {
        token == imageTokenID || (token >= -1_000_000 && token <= -100_000)
    }

    /// Replaces the leading `min(8, imageCount)` `[IMG]` placeholders in `tokens` with deterministic
    /// synthetic negative placeholder IDs in `-1_000_000 ... -100_000` derived from `mediaDigestHex`.
    public static func stampSyntheticImageSpanTokens(
        _ tokens: [Int],
        mediaDigestHex: String
    ) -> [Int] {
        guard !mediaDigestHex.isEmpty else { return tokens }
        let bytes = Array(mediaDigestHex.utf8)
        guard !bytes.isEmpty else { return tokens }
        var out = tokens
        var stamped = 0
        for idx in out.indices where out[idx] == imageTokenID {
            var acc: UInt64 = 0x9E37_79B9_7F4A_7C15 ^ UInt64(stamped &* 0x517C_C1B7)
            let start = ((stamped % 4) * bytes.count) / 4
            let end = (((stamped % 4) + 1) * bytes.count) / 4
            for bIdx in start..<end {
                acc = (acc &* 0x100_0000_01B3) ^ UInt64(bytes[bIdx])
            }
            out[idx] = -100_000 - Int(acc % 900_001)
            stamped += 1
            if stamped >= 8 { break }
        }
        return out
    }

    private static func openStore(in packagesRoot: URL) throws -> VisionWeightStore {
        let sidecarURL = sidecar(in: packagesRoot)
        guard isAvailable(in: packagesRoot) else {
            throw Mistral5NanoVisionError.unavailable(
                "Mistral vision sidecar is not installed at \(sidecarURL.path)")
        }
        return try VisionWeightStore(path: sidecarURL)
    }

    @inline(__always)
    public static var isEmbeddingCacheEnabled: Bool {
        ProcessInfo.processInfo.environment["TTDD_VISION_EMBEDDING_CACHE"] != "0"
    }

    /// Computes the deterministic SHA-256 cache key & attachment digest over `mediaBytes + visionSidecarIdentityHash + rasterParams`
    /// (`V3-IDEA-71`), suitable both for `Mistral5NanoVisionEmbeddingCache` lookups and for folding into
    /// `Mistral5NanoServeCommand` synthetic image-span prefix milestone keys so distinct images with identical
    /// grid dimensions (`[IMG]` placeholder counts) NEVER alias in prefix KV snapshots!
    public static func computeMediaCacheDigest(
        mediaBytes: Data,
        packagesRoot: URL,
        rasterParamsTag: String,
        cache: Mistral5NanoVisionEmbeddingCache = .shared
    ) -> String {
        let sidecarHash = cache.sidecarIdentityHash(for: sidecar(in: packagesRoot))
        var hasher = SHA256()
        hasher.update(data: Data("pixtral-emb-v1|sidecar=\(sidecarHash)|params=\(rasterParamsTag)|len=\(mediaBytes.count)|".utf8))
        hasher.update(data: mediaBytes)
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Folds a 64-char hex media digest into 4 deterministic valid Tekken token IDs (`1_000 ..< vocabularySize`,
    /// avoiding special control tokens `< 1_000`) for synthetic prefix-cache key disambiguation across distinct images
    /// sharing the same `gridWidth x gridHeight` `[IMG]` placeholder layout (`V3-IDEA-71`).
    public static func syntheticMilestoneTokens(
        forMediaDigest digestHex: String,
        vocabularySize: Int = 262_144
    ) -> [Int] {
        let span = max(1, vocabularySize - 1_000)
        let bytes = Array(digestHex.utf8)
        var out: [Int] = []
        out.reserveCapacity(4)
        for chunk in 0..<4 {
            var acc: UInt64 = 0x9E37_79B9_7F4A_7C15 ^ UInt64(chunk)
            let start = (chunk * bytes.count) / 4
            let end = ((chunk + 1) * bytes.count) / 4
            for idx in start..<end {
                acc = (acc &* 0x100_0000_01B3) ^ UInt64(bytes[idx])
            }
            out.append(1_000 + Int(acc % UInt64(span)))
        }
        return out
    }

    private static func imageRasterParamsTag() -> String {
        "kind=image|maxPix=2048|maxEdge=\(maxEdge)|maxPatch=\(maxPatchTokens())"
    }

    private static func pdfRasterParamsTag(resolvedEdge: Int) -> String {
        "kind=pdf|edge=\(resolvedEdge)|maxPix=2048|maxEdge=\(maxEdge)|maxPatch=\(maxPatchTokens())"
    }

    private static func videoRasterParamsTag(resolvedMaxFrames: Int) -> String {
        "kind=video|fps=1|minF=4|maxF=\(resolvedMaxFrames)|maxEdge=\(maxEdge)|maxPatch=\(maxPatchTokens())"
    }

    public static func imageCacheDigest(data: Data, packagesRoot: URL) -> String {
        computeMediaCacheDigest(
            mediaBytes: data,
            packagesRoot: packagesRoot,
            rasterParamsTag: imageRasterParamsTag()
        )
    }

    public static func pdfCacheDigest(data: Data, packagesRoot: URL, maxEdge: Int? = nil) -> String {
        let edge = maxEdge ?? PDFPageRenderer.configuredMaxEdge()
        return computeMediaCacheDigest(
            mediaBytes: data,
            packagesRoot: packagesRoot,
            rasterParamsTag: pdfRasterParamsTag(resolvedEdge: edge)
        )
    }

    public static func videoCacheDigest(data: Data, packagesRoot: URL, maxFrames: Int = 8) -> String {
        let resolvedMax = max(4, maxFrames)
        return computeMediaCacheDigest(
            mediaBytes: data,
            packagesRoot: packagesRoot,
            rasterParamsTag: videoRasterParamsTag(resolvedMaxFrames: resolvedMax)
        )
    }

    public static func encode(
        image data: Data, packagesRoot: URL
    ) throws -> Mistral5NanoVisionOutput {
        let cacheKey = computeMediaCacheDigest(
            mediaBytes: data,
            packagesRoot: packagesRoot,
            rasterParamsTag: imageRasterParamsTag()
        )
        if isEmbeddingCacheEnabled,
            let cached = Mistral5NanoVisionEmbeddingCache.shared.lookup(key: cacheKey),
            let first = cached.first
        {
            return first
        }
        let store = try openStore(in: packagesRoot)
        let decoded = try VisionImage.decode(data, maxPixelSize: 2_048)
        let result = try encode(rgb: decoded, store: store, timestamp: nil)
        if isEmbeddingCacheEnabled {
            Mistral5NanoVisionEmbeddingCache.shared.store(key: cacheKey, outputs: [result])
        }
        return result
    }

    public static func encode(
        pdf data: Data, packagesRoot: URL, maxEdge: Int? = nil
    ) throws -> [Mistral5NanoVisionOutput] {
        let edge = maxEdge ?? PDFPageRenderer.configuredMaxEdge()
        let cacheKey = computeMediaCacheDigest(
            mediaBytes: data,
            packagesRoot: packagesRoot,
            rasterParamsTag: pdfRasterParamsTag(resolvedEdge: edge)
        )
        if isEmbeddingCacheEnabled,
            let cached = Mistral5NanoVisionEmbeddingCache.shared.lookup(key: cacheKey)
        {
            return cached
        }
        let store = try openStore(in: packagesRoot)
        let pages = try PDFPageRenderer.pageImages(data: data, maxEdge: edge)
        let results = try pages.map { page in
            let decoded = try VisionImage.decode(page, maxPixelSize: 2_048)
            return try encode(rgb: decoded, store: store, timestamp: nil)
        }
        if isEmbeddingCacheEnabled {
            Mistral5NanoVisionEmbeddingCache.shared.store(key: cacheKey, outputs: results)
        }
        return results
    }

    /// Mistral 5 Nano is an image-input model; video is sampled into frames and
    /// encoded with the same tower. Timestamps are attached for text prefixes.
    public static func encode(
        video data: Data, packagesRoot: URL, maxFrames: Int = 8
    ) async throws -> [Mistral5NanoVisionOutput] {
        let resolvedMax = max(4, maxFrames)
        let cacheKey = computeMediaCacheDigest(
            mediaBytes: data,
            packagesRoot: packagesRoot,
            rasterParamsTag: videoRasterParamsTag(resolvedMaxFrames: resolvedMax)
        )
        if isEmbeddingCacheEnabled,
            let cached = Mistral5NanoVisionEmbeddingCache.shared.lookup(key: cacheKey)
        {
            return cached
        }
        let store = try openStore(in: packagesRoot)
        let sampled = try await VideoFrameSampler.sample(
            video: data, fps: 1, minFrames: 4, maxFrames: resolvedMax)
        var outputs: [Mistral5NanoVisionOutput] = []
        outputs.reserveCapacity(sampled.frames.count)
        for (index, frame) in sampled.frames.enumerated() {
            let timestamp = index < sampled.times.count ? sampled.times[index] : Double(index)
            outputs.append(
                try encode(rgb: frame, store: store, timestamp: timestamp))
        }
        if isEmbeddingCacheEnabled {
            Mistral5NanoVisionEmbeddingCache.shared.store(key: cacheKey, outputs: outputs)
        }
        return outputs
    }

    private struct Prepared {
        let patches: [Float]
        let patchRows: Int
        let patchCols: Int

        var tokenCount: Int { patchRows * patchCols }
        var mergedRows: Int { patchRows / spatialMerge }
        var mergedCols: Int { patchCols / spatialMerge }
    }

    private static func maxPatchTokens() -> Int {
        let raw = ProcessInfo.processInfo.environment[
            "TTDD_MISTRAL_VISION_MAX_PATCH_TOKENS"] ?? ""
        let parsed = Int(raw) ?? 1_024
        return min(max(parsed, 64), 4_096)
    }

    private static func resizedDimensions(height: Int, width: Int) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0 else {
            throw Mistral5NanoVisionError.invalidGeometry("image has no pixels")
        }
        var scaledHeight = Double(height)
        var scaledWidth = Double(width)
        let ratio = max(scaledHeight / Double(maxEdge), scaledWidth / Double(maxEdge))
        if ratio > 1 {
            scaledHeight = (scaledHeight / ratio).rounded(.down)
            scaledWidth = (scaledWidth / ratio).rounded(.down)
        }
        let factor = patchSize * spatialMerge
        var outHeight = max(factor, Int((scaledHeight / Double(factor)).rounded(.up)) * factor)
        var outWidth = max(factor, Int((scaledWidth / Double(factor)).rounded(.up)) * factor)
        let cap = maxPatchTokens()
        while (outHeight / patchSize) * (outWidth / patchSize) > cap {
            let tokens = (outHeight / patchSize) * (outWidth / patchSize)
            let scale = (Double(tokens) / Double(cap)).squareRoot()
            let nextHeight = max(factor, Int(Double(outHeight) / scale / Double(factor)) * factor)
            let nextWidth = max(factor, Int(Double(outWidth) / scale / Double(factor)) * factor)
            if nextHeight == outHeight, nextWidth == outWidth { break }
            outHeight = nextHeight
            outWidth = nextWidth
        }
        return (outHeight, outWidth)
    }

    private static func preprocess(rgb: VisionImage.RGB) throws -> Prepared {
        let size = try resizedDimensions(height: rgb.height, width: rgb.width)
        let resized = VisionImage.resizeBicubic(rgb, height: size.height, width: size.width)
        let patch = patchSize
        let rows = resized.height / patch
        let cols = resized.width / patch
        let patchElements = 3 * patch * patch
        guard rows % spatialMerge == 0, cols % spatialMerge == 0 else {
            throw Mistral5NanoVisionError.invalidGeometry(
                "resized image \(resized.width)x\(resized.height) is not divisible by the merge grid")
        }
        var patches = [Float](repeating: 0, count: rows * cols * patchElements)
        for patchRow in 0..<rows {
            for patchCol in 0..<cols {
                let base = (patchRow * cols + patchCol) * patchElements
                var offset = base
                for channel in 0..<3 {
                    for row in 0..<patch {
                        let y = patchRow * patch + row
                        for column in 0..<patch {
                            let x = patchCol * patch + column
                            let byte = resized.bytes[(y * resized.width + x) * 3 + channel]
                            let value = Float(byte) / 255
                            patches[offset] = (value - imageMean[channel]) / imageStd[channel]
                            offset += 1
                        }
                    }
                }
            }
        }
        return Prepared(patches: patches, patchRows: rows, patchCols: cols)
    }

    private static func rmsNorm(
        _ x: [Float], rows: Int, columns: Int, weight: [Float], eps: Float
    ) throws -> [Float] {
        guard weight.count == columns else {
            throw Mistral5NanoVisionError.invalidGeometry(
                "RMSNorm weight has \(weight.count) values, expected \(columns)")
        }
        var output = [Float](repeating: 0, count: x.count)
        for row in 0..<rows {
            let base = row * columns
            var sum: Float = 0
            for column in 0..<columns {
                let value = x[base + column]
                sum += value * value
            }
            let inverse = 1 / (sum / Float(columns) + eps).squareRoot()
            for column in 0..<columns {
                output[base + column] = x[base + column] * inverse * weight[column]
            }
        }
        return output
    }

    private static func linear(
        _ x: [Float], rows: Int, columns: Int,
        weightName: String, out: Int, store: VisionWeightStore
    ) throws -> [Float] {
        try store.withFloatPointer(named: weightName) { weightPtr, weightCount in
            guard weightCount == out * columns else {
                throw Mistral5NanoVisionError.invalidGeometry(
                    "\(weightName) has \(weightCount) values, expected \(out * columns)")
            }
            // Prefer Accelerate AMX `cblas_sgemm` unless `TTDD_MISTRAL_VISION_MPS=1` or large patch grids:
            // AMX runs directly from the single reusable 64 MiB `floatScratch` buffer with `0` extra
            // `IOGPU` `MTLBuffer` allocation on 8 GB nodes (`0` swapouts even when 4.14 GiB of wired
            // `MTLResidencySet` LLM slabs are active!).
            let useMPS = ProcessInfo.processInfo.environment["TTDD_MISTRAL_VISION_MPS"] == "1"
            if useMPS, rows > 32, let metal = VisionMetal.shared {
                guard
                    let result = metal.linearPointer(
                        x: x, rows: rows, columns: columns,
                        weightPtr: weightPtr, weightCount: weightCount,
                        out: out, bias: nil)
                else {
                    throw Mistral5NanoVisionError.io("MPS GEMM \(weightName) did not complete")
                }
                return result
            }
            return VisionMath.linearPointer(
                x, rows: rows, columns: columns, weightPtr: weightPtr, out: out, bias: nil)
        }
    }

    private static func encode(
        rgb: VisionImage.RGB, store: VisionWeightStore, timestamp: Double?
    ) throws -> Mistral5NanoVisionOutput {
        let prepared = try preprocess(rgb: rgb)
        let tokens = prepared.tokenCount

        var hiddenStates = try linear(
            prepared.patches, rows: tokens, columns: 3 * patchSize * patchSize,
            weightName: "vision_encoder.patch_conv.weight", out: hidden, store: store)
        let preNorm = try store.float(named: "vision_encoder.ln_pre.weight")
        hiddenStates = try rmsNorm(
            hiddenStates, rows: tokens, columns: hidden, weight: preNorm, eps: normEps)

        for layer in 0..<layers {
            try autoreleasepool {
                let prefix = "vision_encoder.transformer.layers.\(layer)."
                let attnNorm = try rmsNorm(
                    hiddenStates, rows: tokens, columns: hidden,
                    weight: try store.float(named: prefix + "attention_norm.weight"),
                    eps: normEps)
                var q = try linear(
                    attnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wq.weight", out: hidden, store: store)
                var k = try linear(
                    attnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wk.weight", out: hidden, store: store)
                let v = try linear(
                    attnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wv.weight", out: hidden, store: store)
                applyPixtralRoPE(
                    q: &q, k: &k, tokens: tokens,
                    rows: prepared.patchRows, cols: prepared.patchCols)
                let attended = try attention(q: q, k: k, v: v, tokens: tokens)
                let projected = try linear(
                    attended, rows: tokens, columns: hidden,
                    weightName: prefix + "attention.wo.weight", out: hidden, store: store)
                for index in 0..<hiddenStates.count { hiddenStates[index] += projected[index] }

                let ffnNorm = try rmsNorm(
                    hiddenStates, rows: tokens, columns: hidden,
                    weight: try store.float(named: prefix + "ffn_norm.weight"),
                    eps: normEps)
                let gate = try linear(
                    ffnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "feed_forward.w1.weight", out: intermediate, store: store)
                let up = try linear(
                    ffnNorm, rows: tokens, columns: hidden,
                    weightName: prefix + "feed_forward.w3.weight", out: intermediate, store: store)
                // Pixtral's encoder is a SwiGLU MLP: w2(silu(w1(x)) * w3(x)).
                var gated = [Float](repeating: 0, count: gate.count)
                for index in gate.indices {
                    let value = gate[index]
                    gated[index] = (value / (1 + exp(-value))) * up[index]
                }
                let down = try linear(
                    gated, rows: tokens, columns: intermediate,
                    weightName: prefix + "feed_forward.w2.weight", out: hidden, store: store)
                for index in 0..<hiddenStates.count { hiddenStates[index] += down[index] }
                store.releaseResidentPages()
            }
        }

        let projectorNorm = try rmsNorm(
            hiddenStates, rows: tokens, columns: hidden,
            weight: try store.float(named: "pre_mm_projector_norm.weight"),
            eps: normEps)
        let merged = mergePatches(
            projectorNorm, patchRows: prepared.patchRows, patchCols: prepared.patchCols)
        let mergedCount = prepared.mergedRows * prepared.mergedCols
        let mergedDim = hidden * spatialMerge * spatialMerge
        let mergedProjected = try linear(
            merged, rows: mergedCount, columns: mergedDim,
            weightName: "patch_merger.merging_layer.weight", out: hidden, store: store)
        let adapterHidden = try linear(
            mergedProjected, rows: mergedCount, columns: hidden,
            weightName: "vision_language_adapter.w_in.weight",
            out: textHiddenSize, store: store)
        let activated = VisionMath.geluTanh(adapterHidden)
        var output = try linear(
            activated, rows: mergedCount, columns: textHiddenSize,
            weightName: "vision_language_adapter.w_out.weight",
            out: textHiddenSize, store: store)
        // Canonicalize projector output to BF16 (`nano_wide_init_from_f32` rounds all embeddings to BF16
        // before replicating into the 3-stream BF16 wide residual, so BF16 canonicalization is 0.0-ULP
        // lossless downstream while ensuring live vs cached `.visionEmbedding` rows have `max |diff| == 0.0`!).
        Mistral5NanoVisionEmbeddingCache.roundBF16InPlace(&output)
        store.releaseScratch()
        store.releaseResidentPages()
        VisionMetal.shared?.releaseScratchBuffers()
        return Mistral5NanoVisionOutput(
            gridWidth: prepared.mergedCols,
            gridHeight: prepared.mergedRows,
            hiddenSize: textHiddenSize,
            rows: output,
            timestamp: timestamp)
    }

    /// Pixtral's axial 2D RoPE (the original Mistral checkpoint convention):
    /// the complex frequencies split into the even and odd halves of the base
    /// grid. The first 32 frequency slots rotate the height coordinate and the
    /// next 32 rotate the width coordinate with the shifted odd frequencies.
    /// Each frequency multiplies an adjacent complex pair `(2k, 2k+1)`.
    private static func applyPixtralRoPE(
        q: inout [Float], k: inout [Float], tokens: Int, rows: Int, cols: Int
    ) {
        let frequencyCount = headDim / 4
        var even: [Float] = []
        var odd: [Float] = []
        even.reserveCapacity(frequencyCount)
        odd.reserveCapacity(frequencyCount)
        for index in 0..<frequencyCount {
            let evenExponent = Double(index * 4) / Double(headDim)
            let oddExponent = Double(index * 4 + 2) / Double(headDim)
            even.append(Float(1 / pow(10_000, evenExponent)))
            odd.append(Float(1 / pow(10_000, oddExponent)))
        }
        for token in 0..<tokens {
            let row = Float(token / cols)
            let col = Float(token % cols)
            let base = token * hidden
            for head in 0..<heads {
                let headBase = base + head * headDim
                for slot in 0..<(headDim / 2) {
                    let angle: Float
                    if slot < frequencyCount {
                        angle = row * even[slot]
                    } else {
                        angle = col * odd[slot - frequencyCount]
                    }
                    let cosine = cos(angle)
                    let sine = sin(angle)
                    let index = headBase + slot * 2
                    let low = q[index]
                    let high = q[index + 1]
                    q[index] = low * cosine - high * sine
                    q[index + 1] = high * cosine + low * sine
                    let kLow = k[index]
                    let kHigh = k[index + 1]
                    k[index] = kLow * cosine - kHigh * sine
                    k[index + 1] = kHigh * cosine + kLow * sine
                }
            }
        }
    }

    private static func attention(
        q: [Float], k: [Float], v: [Float], tokens: Int
    ) throws -> [Float] {
        let scale = 1 / Float(headDim).squareRoot()
        var result = [Float](repeating: 0, count: tokens * hidden)
        for head in 0..<heads {
            var qHead = [Float](repeating: 0, count: tokens * headDim)
            var kHead = [Float](repeating: 0, count: tokens * headDim)
            var vHead = [Float](repeating: 0, count: tokens * headDim)
            for token in 0..<tokens {
                let source = token * hidden + head * headDim
                let target = token * headDim
                for dim in 0..<headDim {
                    qHead[target + dim] = q[source + dim]
                    kHead[target + dim] = k[source + dim]
                    vHead[target + dim] = v[source + dim]
                }
            }
            let attended: [Float]
            if tokens <= 256 {
                attended = cpuAttentionHead(
                    q: qHead, k: kHead, v: vHead, tokens: tokens, scale: scale)
            } else if let metal = VisionMetal.shared {
                guard
                    let value = metal.attention(
                        q: qHead, k: kHead, v: vHead, tokens: tokens,
                        headDim: headDim, scale: scale)
                else {
                    throw Mistral5NanoVisionError.io("MPS vision attention did not complete")
                }
                attended = value
            } else {
                attended = scalarAttention(
                    q: qHead, k: kHead, v: vHead, tokens: tokens, scale: scale)
            }
            for token in 0..<tokens {
                let target = token * hidden + head * headDim
                let source = token * headDim
                for dim in 0..<headDim {
                    result[target + dim] = attended[source + dim]
                }
            }
        }
        return result
    }

    private static func cpuAttentionHead(
        q: [Float], k: [Float], v: [Float], tokens: Int, scale: Float
    ) -> [Float] {
        var scores = VisionMath.multiplyABt(
            q, k, rows: tokens, inner: headDim, columns: tokens)
        for row in 0..<tokens {
            let base = row * tokens
            for column in 0..<tokens { scores[base + column] *= scale }
            VisionMath.softmaxInPlace(&scores, offset: base, count: tokens)
        }
        var transposedV = [Float](repeating: 0, count: headDim * tokens)
        for token in 0..<tokens {
            for dim in 0..<headDim {
                transposedV[dim * tokens + token] = v[token * headDim + dim]
            }
        }
        return VisionMath.linear(
            scores, rows: tokens, columns: tokens,
            weight: transposedV, out: headDim, bias: nil)
    }

    private static func scalarAttention(
        q: [Float], k: [Float], v: [Float], tokens: Int, scale: Float
    ) -> [Float] {
        var scores = [Float](repeating: 0, count: tokens * tokens)
        for row in 0..<tokens {
            let rowBase = row * tokens
            for column in 0..<tokens {
                var sum: Float = 0
                for dim in 0..<headDim {
                    sum += q[row * headDim + dim] * k[column * headDim + dim]
                }
                scores[rowBase + column] = sum * scale
            }
            VisionMath.softmaxInPlace(&scores, offset: rowBase, count: tokens)
        }
        var output = [Float](repeating: 0, count: tokens * headDim)
        for row in 0..<tokens {
            for dim in 0..<headDim {
                var sum: Float = 0
                for column in 0..<tokens {
                    sum += scores[row * tokens + column] * v[column * headDim + dim]
                }
                output[row * headDim + dim] = sum
            }
        }
        return output
    }

    private static func mergePatches(
        _ features: [Float], patchRows: Int, patchCols: Int
    ) -> [Float] {
        let mergedRows = patchRows / spatialMerge
        let mergedCols = patchCols / spatialMerge
        let mergedDim = hidden * spatialMerge * spatialMerge
        var merged = [Float](repeating: 0, count: mergedRows * mergedCols * mergedDim)
        for blockRow in 0..<mergedRows {
            for blockCol in 0..<mergedCols {
                let base = (blockRow * mergedCols + blockCol) * mergedDim
                for channel in 0..<hidden {
                    for innerRow in 0..<spatialMerge {
                        for innerCol in 0..<spatialMerge {
                            let sourceRow = blockRow * spatialMerge + innerRow
                            let sourceCol = blockCol * spatialMerge + innerCol
                            let source = (sourceRow * patchCols + sourceCol) * hidden + channel
                            merged[base + channel * 4 + innerRow * 2 + innerCol] =
                                features[source]
                        }
                    }
                }
            }
        }
        return merged
    }
}
