import Darwin
import Foundation
import Package

/// Zero-overhead-when-disabled rank-0 router trace & `shortcut_samples_f32.bin` exporter (`V2-M0.1` / `V2-M0.2`).
///
/// Activated exclusively when `TTDD_V2_TRACE_OUT_DIR` is set on **rank 0** (`rank == 0`).
/// In `Mistral5Nano`, both pre-`down_proj` shortcut activations `x_sc[3072]` and the replicated
/// `[512, 3072]` router `gate` + `router_biases[512]` top-10 expert selections are identical across
/// all 4 TP ranks, so recording on rank 0 incurs zero ring overhead and zero overhead when disabled.
///
/// ### Output Files Written Atomically Inside `TTDD_V2_TRACE_OUT_DIR`
/// 1. `v1_router_trace.json`:
///    - Decodes directly as `ZipfProfiler.V2RouterTrace` (`schemaVersion: 2`, `calibrationTokens`,
///      `holdoutTokens`, `blockIndices` [count == 28], `ffnLayers` [count == 28],
///      `calibrationHits` `[28][512]`, `holdoutHits` `[28][512]`), plus supplemental provenance fields
///      (`traceQualified`, `calibrationDomainTokens`, `holdoutDomainTokens`, `shortcutSampleCount`,
///      `updatedAtUnixSeconds`) ignored gracefully by `ZipfProfiler` while giving full audit visibility.
///    - Sets `traceQualified == true` strictly when `calibrationTokens >= 4_096` across `>= 4` distinct
///      calibration domains AND `holdoutTokens >= 1_024`.
/// 2. `shortcut_samples_f32.bin`:
///    - Exact layout expected by `V2ArtifactWriter.packNode` (`V2-M0.2`):
///      `[28 MoE blocks in geometry.moeBlockIndices order][256 sampleTokens][3072 Float32]`
///      = `28 * 256 * 3072 * 4` = **`88,473,600` bytes** (`little-endian` IEEE-754 `Float32`).
///    - Uses per-MoE-block Algorithm-R reservoir sampling over calibration `x_sc[3072]` rows (seeded
///      deterministically per block ordinal so every domain in a multi-request calibration sweep gets
///      uniform statistical representation once `>= 256` tokens have been observed).
///
/// ### Runtime Split / Domain Control Across Multi-Request `ttdd serve` Runs
/// - Reads `TTDD_V2_TRACE_SPLIT` (`calibration` default, or `holdout`) and `TTDD_V2_TRACE_DOMAIN`
///   (default `default`, e.g. `swift_cpp`, `python_rust`, `math_reasoning`, `tool_json`).
/// - Also polls an optional control JSON file `<TTDD_V2_TRACE_OUT_DIR>/v2_trace_control.json`:
///   `{"split": "calibration"|"holdout", "domain": "swift_cpp", "flush": true, "reset": false}`
///   at request/prefill boundaries so `tools/capture_v2_m0_trace.py` can switch domains and splits
///   against a live `ttdd serve` process without restarting the 4-node ring!
public final class V2RouterTraceRecorder: @unchecked Sendable {
    public static let schemaVersion: Int = 2
    public static let moeBlockCount: Int = 28
    public static let expertsPerBlock: Int = 512
    public static let hiddenSize: Int = 3_072
    public static let targetSampleTokens: Int = 256
    public static let minQualifiedCalibrationTokens: Int = 4_096
    public static let minQualifiedCalibrationDomains: Int = 4
    public static let minQualifiedHoldoutTokens: Int = 1_024
    public static let expectedShortcutSampleFileBytes: Int =
        moeBlockCount * targetSampleTokens * hiddenSize * MemoryLayout<Float>.size // 88,473,600 B

    public enum Split: String, Codable, Equatable, Sendable {
        case calibration
        case holdout

        public static func parse(_ raw: String?) -> Split {
            guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                  !trimmed.isEmpty
            else {
                return .calibration
            }
            switch trimmed {
            case "holdout", "eval", "val", "validation", "test":
                return .holdout
            default:
                return .calibration
            }
        }
    }

    public struct ControlFilePayload: Codable, Equatable, Sendable {
        public var split: String?
        public var domain: String?
        public var flushSequence: UInt64?
        public var resetSequence: UInt64?

        public init(
            split: String? = nil,
            domain: String? = nil,
            flushSequence: UInt64? = nil,
            resetSequence: UInt64? = nil
        ) {
            self.split = split
            self.domain = domain
            self.flushSequence = flushSequence
            self.resetSequence = resetSequence
        }
    }

    /// Superset JSON payload written to `v1_router_trace.json` (100% `Codable`-compatible with `ZipfProfiler.V2RouterTrace`).
    public struct TraceJSONPayload: Codable, Equatable, Sendable {
        public let schemaVersion: Int
        public let traceQualified: Bool
        public let calibrationTokens: Int
        public let holdoutTokens: Int
        public let calibrationDomainTokens: [String: Int]
        public let holdoutDomainTokens: [String: Int]
        public let shortcutSampleCount: Int
        public let shortcutSampleBytes: Int
        public let blockIndices: [Int]
        public let ffnLayers: [Int]
        public let calibrationHits: [[UInt32]]
        public let holdoutHits: [[UInt32]]
        public let updatedAtUnixSeconds: Double
    }

    public let outputDirectory: URL
    public let traceJSONURL: URL
    public let shortcutSamplesURL: URL
    public let controlFileURL: URL
    public let blockIndices: [Int]
    public let ffnLayers: [Int]

    private let moeOrdinalByBlock: [Int]
    private var lock = os_unfair_lock_s()

    private var activeSplit: Split
    private var activeDomain: String
    private var lastAppliedFlushSeq: UInt64 = 0
    private var lastAppliedResetSeq: UInt64 = 0
    private var lastControlPollNanoseconds: UInt64 = 0

    // Per-ordinal token observations (block ordinal 0 sets the canonical token count once all 28 blocks advance in lockstep).
    private var calibrationTokensByOrdinal: [Int]
    private var holdoutTokensByOrdinal: [Int]
    private var calibrationDomainTokens: [String: Int] = [:]
    private var holdoutDomainTokens: [String: Int] = [:]

    private var calibrationHits: [[UInt32]]
    private var holdoutHits: [[UInt32]]

    // Flat `[28 * 256 * 3072]` Float32 reservoir buffer (`88,473,600 B`, allocated ONLY when `TTDD_V2_TRACE_OUT_DIR` is active).
    private let sampleReservoir: UnsafeMutablePointer<Float>
    private var reservoirFilledByOrdinal: [Int]
    private var reservoirSeenByOrdinal: [UInt64]
    private var reservoirRNGByOrdinal: [UInt64]

    private var dirtyStepsSinceFlush: Int = 0
    private let autoFlushTokenInterval: Int

    /// Returns a live recorder iff `rank == 0` and `TTDD_V2_TRACE_OUT_DIR` is non-empty; otherwise returns `nil` (`0 B` RAM, `0` runtime branches).
    public static func fromEnvironmentIfEnabled(
        rank: Int,
        geometry: Mistral5NanoModelGeometry,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> V2RouterTraceRecorder? {
        guard rank == 0 else { return nil }
        guard let rawDir = environment["TTDD_V2_TRACE_OUT_DIR"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !rawDir.isEmpty
        else {
            return nil
        }
        let expanded = (rawDir as NSString).expandingTildeInPath
        let outDir = URL(fileURLWithPath: expanded, isDirectory: true)
        let split = Split.parse(environment["TTDD_V2_TRACE_SPLIT"])
        let domainRaw = environment["TTDD_V2_TRACE_DOMAIN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let domain = (domainRaw?.isEmpty == false) ? domainRaw! : "default"
        let flushEvery = max(
            64,
            Int(environment["TTDD_V2_TRACE_FLUSH_TOKENS"] ?? "512") ?? 512
        )
        return try V2RouterTraceRecorder(
            outputDirectory: outDir,
            geometry: geometry,
            initialSplit: split,
            initialDomain: domain,
            autoFlushTokenInterval: flushEvery,
            resumeExistingIfPresent: environment["TTDD_V2_TRACE_FRESH"] != "1"
        )
    }

    public convenience init(
        outputDirectory: URL,
        geometry: Mistral5NanoModelGeometry,
        initialSplit: Split = .calibration,
        initialDomain: String = "default",
        autoFlushTokenInterval: Int = 512,
        resumeExistingIfPresent: Bool = true
    ) throws {
        let moeBlocks = geometry.moeBlockIndices
        guard moeBlocks.count == Self.moeBlockCount else {
            throw NSError(
                domain: "V2RouterTraceRecorder",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "expected 28 MoE blocks, got \(moeBlocks.count)"]
            )
        }
        var ffnList: [Int] = []
        ffnList.reserveCapacity(Self.moeBlockCount)
        for bIdx in moeBlocks {
            guard let blk = geometry.blocks.first(where: { $0.block == bIdx }),
                  let ffnLayer = blk.ffnLayer
            else {
                throw NSError(
                    domain: "V2RouterTraceRecorder",
                    code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "MoE block \(bIdx) missing ffnLayer"]
                )
            }
            ffnList.append(ffnLayer)
        }
        try self.init(
            outputDirectory: outputDirectory,
            blockIndices: moeBlocks,
            ffnLayers: ffnList,
            totalBlockCount: geometry.blocks.count,
            initialSplit: initialSplit,
            initialDomain: initialDomain,
            autoFlushTokenInterval: autoFlushTokenInterval,
            resumeExistingIfPresent: resumeExistingIfPresent
        )
    }

    public init(
        outputDirectory: URL,
        blockIndices moeBlocks: [Int],
        ffnLayers ffnList: [Int],
        totalBlockCount: Int = 40,
        initialSplit: Split = .calibration,
        initialDomain: String = "default",
        autoFlushTokenInterval: Int = 512,
        resumeExistingIfPresent: Bool = true
    ) throws {
        guard moeBlocks.count == Self.moeBlockCount, ffnList.count == Self.moeBlockCount else {
            throw NSError(
                domain: "V2RouterTraceRecorder",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "expected 28 MoE blocks and ffnLayers, got \(moeBlocks.count)/\(ffnList.count)"]
            )
        }
        var ordMap = [Int](repeating: -1, count: max(64, totalBlockCount + 1))
        for (ord, bIdx) in moeBlocks.enumerated() {
            if bIdx >= 0 && bIdx < ordMap.count {
                ordMap[bIdx] = ord
            }
        }

        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        self.outputDirectory = outputDirectory
        self.traceJSONURL = outputDirectory.appendingPathComponent("v1_router_trace.json")
        self.shortcutSamplesURL = outputDirectory.appendingPathComponent("shortcut_samples_f32.bin")
        self.controlFileURL = outputDirectory.appendingPathComponent("v2_trace_control.json")
        self.blockIndices = moeBlocks
        self.ffnLayers = ffnList
        self.moeOrdinalByBlock = ordMap
        self.activeSplit = initialSplit
        self.activeDomain = initialDomain.isEmpty ? "default" : initialDomain
        self.autoFlushTokenInterval = max(1, autoFlushTokenInterval)

        self.calibrationTokensByOrdinal = [Int](repeating: 0, count: Self.moeBlockCount)
        self.holdoutTokensByOrdinal = [Int](repeating: 0, count: Self.moeBlockCount)
        self.calibrationHits = [[UInt32]](
            repeating: [UInt32](repeating: 0, count: Self.expertsPerBlock),
            count: Self.moeBlockCount
        )
        self.holdoutHits = [[UInt32]](
            repeating: [UInt32](repeating: 0, count: Self.expertsPerBlock),
            count: Self.moeBlockCount
        )

        let totalFloats = Self.moeBlockCount * Self.targetSampleTokens * Self.hiddenSize
        let ptr = UnsafeMutablePointer<Float>.allocate(capacity: totalFloats)
        ptr.initialize(repeating: 0, count: totalFloats)
        self.sampleReservoir = ptr
        self.reservoirFilledByOrdinal = [Int](repeating: 0, count: Self.moeBlockCount)
        self.reservoirSeenByOrdinal = [UInt64](repeating: 0, count: Self.moeBlockCount)
        self.reservoirRNGByOrdinal = (0..<Self.moeBlockCount).map { ord in
            0x9E37_79B9_7F4A_7C15 &+ UInt64(ord) &* 0xBF58_476D_1CE4_E5B9
        }

        if resumeExistingIfPresent {
            try? loadExistingStateIfCompatible()
        }
        refreshControlFileLocked(force: true)
    }

    deinit {
        try? flushLockedOrUnlocked()
        let totalFloats = Self.moeBlockCount * Self.targetSampleTokens * Self.hiddenSize
        sampleReservoir.deinitialize(count: totalFloats)
        sampleReservoir.deallocate()
    }

    // MARK: - Split / Domain Configuration & Polling

    public func setContext(split: Split, domain: String) {
        let cleanDomain = domain.trimmingCharacters(in: .whitespacesAndNewlines)
        os_unfair_lock_lock(&lock)
        activeSplit = split
        activeDomain = cleanDomain.isEmpty ? "default" : cleanDomain
        os_unfair_lock_unlock(&lock)
    }

    /// Polls `<outDir>/v2_trace_control.json` at most once every `25 ms` (or immediately when `force == true`).
    public func pollControlIfNeeded(force: Bool = false) {
        os_unfair_lock_lock(&lock)
        let shouldFlush = refreshControlFileLocked(force: force)
        os_unfair_lock_unlock(&lock)
        if shouldFlush {
            try? flush()
        }
    }

    @discardableResult
    private func refreshControlFileLocked(force: Bool) -> Bool {
        let now = DispatchTime.now().uptimeNanoseconds
        if !force && (now &- lastControlPollNanoseconds) < 25_000_000 {
            return false
        }
        lastControlPollNanoseconds = now
        guard FileManager.default.fileExists(atPath: controlFileURL.path),
              let data = try? Data(contentsOf: controlFileURL),
              let ctrl = try? JSONDecoder().decode(ControlFilePayload.self, from: data)
        else {
            return false
        }
        if let rawReset = ctrl.resetSequence, rawReset > lastAppliedResetSeq {
            lastAppliedResetSeq = rawReset
            resetCountersLocked()
        }
        if let s = ctrl.split {
            activeSplit = Split.parse(s)
        }
        if let d = ctrl.domain?.trimmingCharacters(in: .whitespacesAndNewlines), !d.isEmpty {
            activeDomain = d
        }
        if let rawFlush = ctrl.flushSequence, rawFlush > lastAppliedFlushSeq {
            lastAppliedFlushSeq = rawFlush
            return true
        }
        return false
    }

    private func resetCountersLocked() {
        for ord in 0..<Self.moeBlockCount {
            calibrationTokensByOrdinal[ord] = 0
            holdoutTokensByOrdinal[ord] = 0
            for e in 0..<Self.expertsPerBlock {
                calibrationHits[ord][e] = 0
                holdoutHits[ord][e] = 0
            }
            reservoirFilledByOrdinal[ord] = 0
            reservoirSeenByOrdinal[ord] = 0
            reservoirRNGByOrdinal[ord] = 0x9E37_79B9_7F4A_7C15 &+ UInt64(ord) &* 0xBF58_476D_1CE4_E5B9
        }
        calibrationDomainTokens.removeAll()
        holdoutDomainTokens.removeAll()
        let totalFloats = Self.moeBlockCount * Self.targetSampleTokens * Self.hiddenSize
        memset(sampleReservoir, 0, totalFloats * MemoryLayout<Float>.size)
        dirtyStepsSinceFlush = 0
    }

    // MARK: - Recording Hooks (Prefill Batch, Decode Single Token, Speculative Verify, Multi-Slot)

    /// Records `tokenCount` routed tokens for MoE `blockIndex`, optionally sampling pre-`down_proj`
    /// `shortcutPtr` (`[tokenCount, 3072]` `Float32` in `state.shortcutNormedBuf`) into the 256-row reservoir.
    public func recordBatch(
        blockIndex: Int,
        routings: [Mistral5NanoRouterResult],
        shortcutFloat32Ptr: UnsafePointer<Float>?,
        tokenCount: Int
    ) {
        guard tokenCount > 0,
              routings.count >= tokenCount,
              blockIndex >= 0,
              blockIndex < moeOrdinalByBlock.count
        else { return }
        let ord = moeOrdinalByBlock[blockIndex]
        guard ord >= 0 && ord < Self.moeBlockCount else { return }

        var requestAutoFlush = false
        os_unfair_lock_lock(&lock)
        if ord == 0 {
            if refreshControlFileLocked(force: false) {
                requestAutoFlush = true
            }
        }
        let split = activeSplit
        let domain = activeDomain

        switch split {
        case .calibration:
            calibrationTokensByOrdinal[ord] += tokenCount
            if ord == 0 {
                calibrationDomainTokens[domain, default: 0] += tokenCount
            }
            for t in 0..<tokenCount {
                for eid in routings[t].expertIDs where eid >= 0 && eid < Self.expertsPerBlock {
                    calibrationHits[ord][eid] &+= 1
                }
            }
            if let xBase = shortcutFloat32Ptr {
                recordShortcutSamplesLocked(moeOrdinal: ord, xPtr: xBase, tokenCount: tokenCount)
            }
        case .holdout:
            holdoutTokensByOrdinal[ord] += tokenCount
            if ord == 0 {
                holdoutDomainTokens[domain, default: 0] += tokenCount
            }
            for t in 0..<tokenCount {
                for eid in routings[t].expertIDs where eid >= 0 && eid < Self.expertsPerBlock {
                    holdoutHits[ord][eid] &+= 1
                }
            }
            // If calibration hasn't filled all 256 sample rows yet and only holdout/general runs happened,
            // do not pollute calibration samples unless calibration has 0 samples; keep reservoir strictly calibration.
        }

        if ord == Self.moeBlockCount - 1 {
            dirtyStepsSinceFlush += tokenCount
            if dirtyStepsSinceFlush >= autoFlushTokenInterval {
                dirtyStepsSinceFlush = 0
                requestAutoFlush = true
            }
        }
        os_unfair_lock_unlock(&lock)

        if requestAutoFlush {
            try? flush()
        }
    }

    /// Convenience single-token hook for `executeDecodeBlock` (`tokenCount == 1`).
    @inline(__always)
    public func recordSingleToken(
        blockIndex: Int,
        routing: Mistral5NanoRouterResult,
        shortcutFloat32Ptr: UnsafePointer<Float>?
    ) {
        recordBatch(
            blockIndex: blockIndex,
            routings: [routing],
            shortcutFloat32Ptr: shortcutFloat32Ptr,
            tokenCount: 1
        )
    }

    /// Records `x_sc[3072]` rows without altering hit counts (used by block-major super-chunk prefill where
    /// all `M` tokens are routed up front in `gateCB`, while exact `shortcutNormedBuf[0..<N]` is materialized
    /// in sub-chunks `0..<M` or during the `gateCB` loop).
    public func recordShortcutSamplesOnly(
        blockIndex: Int,
        shortcutFloat32Ptr: UnsafePointer<Float>,
        tokenCount: Int
    ) {
        guard tokenCount > 0,
              blockIndex >= 0,
              blockIndex < moeOrdinalByBlock.count
        else { return }
        let ord = moeOrdinalByBlock[blockIndex]
        guard ord >= 0 && ord < Self.moeBlockCount else { return }

        os_unfair_lock_lock(&lock)
        if activeSplit == .calibration {
            recordShortcutSamplesLocked(moeOrdinal: ord, xPtr: shortcutFloat32Ptr, tokenCount: tokenCount)
        }
        os_unfair_lock_unlock(&lock)
    }

    private func recordShortcutSamplesLocked(
        moeOrdinal ord: Int,
        xPtr: UnsafePointer<Float>,
        tokenCount: Int
    ) {
        let H = Self.hiddenSize
        let cap = Self.targetSampleTokens
        let blockBase = sampleReservoir.advanced(by: ord * cap * H)
        var filled = reservoirFilledByOrdinal[ord]
        var seen = reservoirSeenByOrdinal[ord]
        var rng = reservoirRNGByOrdinal[ord]

        for t in 0..<tokenCount {
            let srcRow = xPtr.advanced(by: t * H)
            // Skip degenerate all-zero rows
            if srcRow[0] == 0 && srcRow[1] == 0 && srcRow[H / 2] == 0 && srcRow[H - 1] == 0 {
                var anyNonZero = false
                for c in stride(from: 0, to: H, by: 64) where srcRow[c] != 0 {
                    anyNonZero = true
                    break
                }
                if !anyNonZero { continue }
            }

            seen &+= 1
            if filled < cap {
                let dstRow = blockBase.advanced(by: filled * H)
                memcpy(dstRow, srcRow, H * MemoryLayout<Float>.size)
                filled += 1
            } else {
                // SplitMix64 step for deterministic Algorithm-R reservoir replacement `j in 0..<seen`
                rng &+= 0x9E37_79B9_7F4A_7C15
                var z = rng
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                z = z ^ (z >> 31)
                let j = z % seen
                if j < UInt64(cap) {
                    let dstRow = blockBase.advanced(by: Int(j) * H)
                    memcpy(dstRow, srcRow, H * MemoryLayout<Float>.size)
                }
            }
        }

        reservoirFilledByOrdinal[ord] = filled
        reservoirSeenByOrdinal[ord] = seen
        reservoirRNGByOrdinal[ord] = rng
    }

    // MARK: - Snapshot & Atomic Persistence (`v1_router_trace.json` + `shortcut_samples_f32.bin`)

    public func currentSnapshot() -> TraceJSONPayload {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return makeSnapshotLocked()
    }

    private func makeSnapshotLocked() -> TraceJSONPayload {
        let calTokens = calibrationTokensByOrdinal.min() ?? 0
        let holdTokens = holdoutTokensByOrdinal.min() ?? 0
        let distinctCalDomains = calibrationDomainTokens.values.filter { $0 > 0 }.count
        let minSamplesFilled = reservoirFilledByOrdinal.min() ?? 0
        let qualified = calTokens >= Self.minQualifiedCalibrationTokens
            && distinctCalDomains >= Self.minQualifiedCalibrationDomains
            && holdTokens >= Self.minQualifiedHoldoutTokens
            && minSamplesFilled == Self.targetSampleTokens

        return TraceJSONPayload(
            schemaVersion: Self.schemaVersion,
            traceQualified: qualified,
            calibrationTokens: calTokens,
            holdoutTokens: holdTokens,
            calibrationDomainTokens: calibrationDomainTokens,
            holdoutDomainTokens: holdoutDomainTokens,
            shortcutSampleCount: minSamplesFilled,
            shortcutSampleBytes: minSamplesFilled == Self.targetSampleTokens
                ? Self.expectedShortcutSampleFileBytes
                : (Self.moeBlockCount * minSamplesFilled * Self.hiddenSize * 4),
            blockIndices: blockIndices,
            ffnLayers: ffnLayers,
            calibrationHits: calibrationHits,
            holdoutHits: holdoutHits,
            updatedAtUnixSeconds: Date().timeIntervalSince1970
        )
    }

    /// Atomically flushes both `v1_router_trace.json` and (once all 28 blocks have `> 0` samples)
    /// `shortcut_samples_f32.bin` (`28 * sampleCount * 3072 * 4` bytes; `88,473,600 B` when `sampleCount == 256`).
    public func flush() throws {
        try flushLockedOrUnlocked()
    }

    private func flushLockedOrUnlocked() throws {
        let payload: TraceJSONPayload
        let minFilled: Int
        let sampleCopy: [Float]?

        os_unfair_lock_lock(&lock)
        dirtyStepsSinceFlush = 0
        payload = makeSnapshotLocked()
        minFilled = reservoirFilledByOrdinal.min() ?? 0
        if minFilled > 0 {
            let H = Self.hiddenSize
            let cap = Self.targetSampleTokens
            // Pack `[28][minFilled][3072]` contiguously so `byteCount % (28 * 3072 * 4) == 0` holds at every intermediate flush
            // and equals `28 * 256 * 3072 * 4 = 88,473,600 B` as soon as `minFilled == 256`!
            var packed = [Float](repeating: 0, count: Self.moeBlockCount * minFilled * H)
            packed.withUnsafeMutableBufferPointer { dstBuf in
                guard let dstBase = dstBuf.baseAddress else { return }
                for ord in 0..<Self.moeBlockCount {
                    let srcOrd = sampleReservoir.advanced(by: ord * cap * H)
                    let dstOrd = dstBase.advanced(by: ord * minFilled * H)
                    memcpy(dstOrd, srcOrd, minFilled * H * MemoryLayout<Float>.size)
                }
            }
            sampleCopy = packed
        } else {
            sampleCopy = nil
        }
        os_unfair_lock_unlock(&lock)

        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        if let sampleCopy {
            let tmpSamplesURL = outputDirectory.appendingPathComponent(".shortcut_samples_f32.bin.tmp.\(getpid())")
            let fd = open(tmpSamplesURL.path, O_CREAT | O_TRUNC | O_WRONLY, 0o644)
            guard fd >= 0 else {
                throw NSError(
                    domain: "V2RouterTraceRecorder",
                    code: 3,
                    userInfo: [NSLocalizedDescriptionKey: "cannot open \(tmpSamplesURL.path) errno=\(errno)"]
                )
            }
            _ = fcntl(fd, F_NOCACHE, 1)
            do {
                try sampleCopy.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    var remaining = raw.count
                    var cur = base
                    while remaining > 0 {
                        let w = write(fd, cur, min(4 * 1024 * 1024, remaining))
                        if w < 0 && errno == EINTR { continue }
                        guard w > 0 else {
                            throw NSError(
                                domain: "V2RouterTraceRecorder",
                                code: 4,
                                userInfo: [NSLocalizedDescriptionKey: "short write to \(tmpSamplesURL.path) errno=\(errno)"]
                            )
                        }
                        cur = cur.advanced(by: w)
                        remaining -= w
                    }
                }
                close(fd)
            } catch {
                close(fd)
                try? FileManager.default.removeItem(at: tmpSamplesURL)
                throw error
            }
            if rename(tmpSamplesURL.path, shortcutSamplesURL.path) != 0 {
                let err = errno
                try? FileManager.default.removeItem(at: tmpSamplesURL)
                throw NSError(
                    domain: "V2RouterTraceRecorder",
                    code: 5,
                    userInfo: [NSLocalizedDescriptionKey: "rename shortcut_samples_f32.bin failed errno=\(err)"]
                )
            }
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let jsonData = try encoder.encode(payload)
        try jsonData.write(to: traceJSONURL, options: .atomic)
    }

    private func loadExistingStateIfCompatible() throws {
        guard FileManager.default.fileExists(atPath: traceJSONURL.path) else { return }
        let data = try Data(contentsOf: traceJSONURL)
        let existing = try JSONDecoder().decode(TraceJSONPayload.self, from: data)
        guard existing.schemaVersion == Self.schemaVersion,
              existing.blockIndices == blockIndices,
              existing.ffnLayers == ffnLayers,
              existing.calibrationHits.count == Self.moeBlockCount,
              existing.holdoutHits.count == Self.moeBlockCount,
              existing.calibrationHits.allSatisfy({ $0.count == Self.expertsPerBlock }),
              existing.holdoutHits.allSatisfy({ $0.count == Self.expertsPerBlock })
        else {
            return
        }
        for ord in 0..<Self.moeBlockCount {
            calibrationTokensByOrdinal[ord] = existing.calibrationTokens
            holdoutTokensByOrdinal[ord] = existing.holdoutTokens
        }
        calibrationDomainTokens = existing.calibrationDomainTokens
        holdoutDomainTokens = existing.holdoutDomainTokens
        calibrationHits = existing.calibrationHits
        holdoutHits = existing.holdoutHits

        if FileManager.default.fileExists(atPath: shortcutSamplesURL.path),
           let attrs = try? FileManager.default.attributesOfItem(atPath: shortcutSamplesURL.path),
           let sz = (attrs[.size] as? NSNumber)?.intValue,
           sz > 0,
           sz % (Self.moeBlockCount * Self.hiddenSize * 4) == 0
        {
            let loadedSamples = min(Self.targetSampleTokens, sz / (Self.moeBlockCount * Self.hiddenSize * 4))
            let fd = open(shortcutSamplesURL.path, O_RDONLY)
            if fd >= 0 {
                defer { close(fd) }
                let H = Self.hiddenSize
                let cap = Self.targetSampleTokens
                let fileSampleCount = sz / (Self.moeBlockCount * H * 4)
                for ord in 0..<Self.moeBlockCount {
                    let dstOrd = sampleReservoir.advanced(by: ord * cap * H)
                    let byteCount = loadedSamples * H * 4
                    let fileOff = off_t(ord * fileSampleCount * H * 4)
                    let r = pread(fd, dstOrd, byteCount, fileOff)
                    if r == byteCount {
                        reservoirFilledByOrdinal[ord] = loadedSamples
                        reservoirSeenByOrdinal[ord] = UInt64(max(loadedSamples, existing.calibrationTokens))
                    }
                }
            }
        }
    }
}
