import Darwin
import Foundation
import Synchronization

/// Zero-allocation, preallocated binary causal critical-path event & route-residency profiler (`TTDD_CAUSAL_PROFILE=1`).
///
/// Design invariants:
/// - Zero heap allocations, zero string allocations, zero array resizing, and zero file I/O in the hot path.
/// - Storage is preallocated and page-faulted upfront (`memset`) ONLY when `TTDD_CAUSAL_PROFILE=1`
///   (`0` bytes allocated in normal production runs).
/// - Thread-safe lock-free event append via `Atomic<Int>.wrappingAdd(1, ordering: .relaxed)` (~11 ns/event on M2).
/// - Unified Mach absolute time (`mach_absolute_time() * 125 / 3` ns), identical to `MTLCommandBuffer.gpuStartTime`
///   and `gpuEndTime`, with pre/post ring clock-offset calibration across all 4 ranks.

public enum CausalEventOp: UInt8, Sendable {
    case calibrationPing = 1
    case tokenStep = 2

    // GPU execution
    case gpuAttnEncode = 10
    case gpuAttnSubmit = 11
    case gpuAttnHWExec = 12
    case gpuAttnHostObserved = 13
    case gpuRouterEncode = 14
    case gpuRouterSubmit = 15
    case gpuRouterUsable = 16
    case gpuSharedHWExec = 17
    case gpuResidentSubmit = 18
    case gpuResidentHWExec = 19
    case gpuResidentHostDone = 20
    case gpuMissingEncode = 21
    case gpuMissingSubmit = 22
    case gpuMissingHWExec = 23
    case gpuMissingHostDone = 24
    case gpuSpecSubmit = 25
    case gpuSpecHWExec = 26
    case gpuSpecHostDone = 27
    case gpuPLESubmit = 28
    case gpuPLEHWExec = 29
    case gpuPLEHostDone = 30
    case gpuFinalSubmit = 31
    case gpuFinalHWExec = 32
    case gpuFinalHostDone = 33

    // NVMe execution (demand & speculative)
    case nvmeLookup = 40
    case nvmeQueueInsert = 41
    case nvmeWorkerStart = 42
    case nvmePread = 43
    case nvmeGPUUsable = 44
    case nvmeCancelled = 45
    case nvmeFallbackOrFail = 46
    case nvmePrefetchConsumed = 47
    case nvmePrefetchEvictedUnused = 48

    // Ring execution (`flags & 0x0C`: collective phase: 0=attnAR, 4=moeAR, 8=ple/embed, 12=argmax/ctrl)
    case ringLocalComputeDone = 60
    case ringCollectiveEntry = 61
    case ringSendInit = 62
    case ringHop1RecvPrev = 63
    case ringHop1RecvNext = 64
    case ringRelaySend = 65
    case ringHop2Recv = 66
    case ringReduceDone = 67
    case ringCollectiveReturn = 68

    // CPU execution
    case cpuRouteSelect = 80
    case cpuCacheResolve = 81
    case cpuPrefetchHarvest = 82
    case cpuGPUSubmit = 83
    case cpuSyncWait = 84
    case cpuRingPollWait = 85
}

/// Phase & classification bitfields packed into `CausalEventRecord.flags`.
public enum CausalEventFlags {
    // Low 2 bits: span boundary
    public static let instant: UInt8 = 0
    public static let start: UInt8 = 1
    public static let end: UInt8 = 2

    // Ring phase bits (bits 2..3)
    public static let ringPhaseAttn: UInt8 = 0 << 2
    public static let ringPhaseMoE: UInt8 = 1 << 2
    public static let ringPhaseAux: UInt8 = 2 << 2
    public static let ringPhaseDecision: UInt8 = 3 << 2

    // NVMe classification bits (bits 2..7)
    public static let nvmeWideSlice: UInt8 = 1 << 2       // 816 KiB (192-ch) vs 544 KiB (128-ch)
    public static let nvmeCacheHit: UInt8 = 1 << 3        // already resident in GlobalExpertCache
    public static let nvmePrefetchHit: UInt8 = 1 << 4     // satisfied by completed or claimed prefetch
    public static let nvmeSpeculative: UInt8 = 1 << 5     // speculative background prefetch I/O
    public static let nvmeClaimedWait: UInt8 = 1 << 6     // claimed while still in-flight
}

/// Fixed 24-byte packed binary event record (zero padding).
public struct CausalEventRecord: Sendable {
    public var timestampNs: UInt64
    public var tokenPos: UInt32
    public var auxID: UInt32
    public var cbID: UInt32
    public var rank: UInt8
    public var layer: UInt8
    public var op: UInt8
    public var flags: UInt8

    @inline(__always)
    public init(
        timestampNs: UInt64,
        tokenPos: UInt32,
        auxID: UInt32,
        cbID: UInt32,
        rank: UInt8,
        layer: UInt8,
        op: UInt8,
        flags: UInt8
    ) {
        self.timestampNs = timestampNs
        self.tokenPos = tokenPos
        self.auxID = auxID
        self.cbID = cbID
        self.rank = rank
        self.layer = layer
        self.op = op
        self.flags = flags
    }
}

/// Fixed 4-byte per-(token, layer, topK_slot) route & residency entry for Phase 3 cluster divergence analysis.
public struct CausalRouteSlotRecord: Sendable {
    public var expertID: UInt16
    public var residencyFlags: UInt8
    public var reserved: UInt8

    public static let flagCacheHit: UInt8 = 1 << 0
    public static let flagPrefetchReady: UInt8 = 1 << 1
    public static let flagPrefetchInFlight: UInt8 = 1 << 2
    public static let flagDemandRead: UInt8 = 1 << 3
    public static let flagWideSlice: UInt8 = 1 << 4
}

/// Clock-offset calibration sample from one rank-to-neighbor round-trip ping-pong.
public struct CausalClockLinkSample: Codable, Sendable {
    public let neighborRank: UInt8
    public let rttMinNs: UInt64
    public let rttMedianNs: UInt64
    public let estimatedPeerMinusSelfNs: Int64
    public let halfRttBoundNs: UInt64

    public init(
        neighborRank: UInt8,
        rttMinNs: UInt64,
        rttMedianNs: UInt64,
        estimatedPeerMinusSelfNs: Int64,
        halfRttBoundNs: UInt64
    ) {
        self.neighborRank = neighborRank
        self.rttMinNs = rttMinNs
        self.rttMedianNs = rttMedianNs
        self.estimatedPeerMinusSelfNs = estimatedPeerMinusSelfNs
        self.halfRttBoundNs = halfRttBoundNs
    }
}

public struct CausalProfileMetadata: Codable, Sendable {
    public let schemaVersion: Int
    public let rank: UInt8
    public let timebaseNumer: UInt32
    public let timebaseDenom: UInt32
    public let measuredTimestampCallOverheadNs: Double
    public let eventCapacity: Int
    public let eventsRecorded: Int
    public let eventsDropped: Int
    public let routeMaxTokens: Int
    public let decodeTokensRecorded: Int
    public let preCalibration: [CausalClockLinkSample]
    public let postCalibration: [CausalClockLinkSample]
}

public final class CausalProfiler: @unchecked Sendable {
    public static let isEnabled: Bool =
        ProcessInfo.processInfo.environment["TTDD_CAUSAL_PROFILE"] == "1"

    public static let defaultEventCapacity: Int = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_CAUSAL_MAX_EVENTS"],
           let val = Int(raw), val >= 65_536
        {
            return min(val, 4_194_304)
        }
        return 2_097_152 // 2M * 24 B = 48 MiB
    }()

    public static let defaultMaxRouteTokens: Int = 1_024 // 1024 * 48 * 10 * 4 B = 1.96 MiB
    public static let layersPerToken: Int = 48
    public static let topKPerLayer: Int = 10

    public static let shared = CausalProfiler(
        enabled: CausalProfiler.isEnabled,
        eventCapacity: CausalProfiler.defaultEventCapacity,
        maxRouteTokens: CausalProfiler.defaultMaxRouteTokens
    )

    private static let timebase: (numer: UInt64, denom: UInt64) = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return (UInt64(max(1, info.numer)), UInt64(max(1, info.denom)))
    }()

    public let enabled: Bool
    public let eventCapacity: Int
    public let maxRouteTokens: Int
    public let measuredTimestampOverheadNs: Double

    private let eventsBuffer: UnsafeMutablePointer<CausalEventRecord>?
    private let routesBuffer: UnsafeMutablePointer<CausalRouteSlotRecord>?
    private let writeIndex = Atomic<Int>(0)
    private let cbSequence = Atomic<UInt32>(0)
    private let activeRank = Atomic<UInt8>(0xFF)
    private let activeDecodeToken = Atomic<UInt32>(0xFFFF_FFFF)
    private let activeLayer = Atomic<UInt8>(0xFF)
    private let maxDecodeTokenSeen = Atomic<Int>(-1)

    private let metaLock = NSLock()
    private var preCalib: [CausalClockLinkSample] = []
    private var postCalib: [CausalClockLinkSample] = []

    public init(enabled: Bool, eventCapacity: Int, maxRouteTokens: Int) {
        precondition(MemoryLayout<CausalEventRecord>.stride == 24)
        precondition(MemoryLayout<CausalRouteSlotRecord>.stride == 4)
        self.enabled = enabled
        if enabled {
            self.eventCapacity = max(1024, eventCapacity)
            self.maxRouteTokens = max(16, maxRouteTokens)
            let eBytes = self.eventCapacity * MemoryLayout<CausalEventRecord>.stride
            let rCount = self.maxRouteTokens * Self.layersPerToken * Self.topKPerLayer
            let rBytes = rCount * MemoryLayout<CausalRouteSlotRecord>.stride
            let eRaw = UnsafeMutableRawPointer.allocate(byteCount: eBytes, alignment: 64)
            memset(eRaw, 0, eBytes)
            let rRaw = UnsafeMutableRawPointer.allocate(byteCount: rBytes, alignment: 64)
            memset(rRaw, 0, rBytes)
            self.eventsBuffer = eRaw.assumingMemoryBound(to: CausalEventRecord.self)
            self.routesBuffer = rRaw.assumingMemoryBound(to: CausalRouteSlotRecord.self)
            self.measuredTimestampOverheadNs = Self.measureTimestampOverhead()
        } else {
            self.eventCapacity = 0
            self.maxRouteTokens = 0
            self.eventsBuffer = nil
            self.routesBuffer = nil
            self.measuredTimestampOverheadNs = 0
        }
    }

    deinit {
        if let eventsBuffer {
            UnsafeMutableRawPointer(eventsBuffer).deallocate()
        }
        if let routesBuffer {
            UnsafeMutableRawPointer(routesBuffer).deallocate()
        }
    }

    private static func measureTimestampOverhead() -> Double {
        let iters = 10_000
        var sink: UInt64 = 0
        let t0 = nowNanoseconds()
        for _ in 0..<iters {
            sink &+= nowNanoseconds()
        }
        let t1 = nowNanoseconds()
        if sink == 0 { return 0 }
        return Double(t1 &- t0) / Double(iters)
    }

    @inline(__always)
    public static func nowNanoseconds() -> UInt64 {
        let ticks = mach_absolute_time()
        let tb = timebase
        if tb.numer == 125 && tb.denom == 3 {
            let q = ticks / 3
            let r = ticks % 3
            return q &* 125 &+ (r &* 125) / 3
        }
        return (ticks / tb.denom) &* tb.numer &+ ((ticks % tb.denom) &* tb.numer) / tb.denom
    }

    @inline(__always)
    public static func machSecondsToNanoseconds(_ seconds: Double) -> UInt64 {
        guard seconds > 0, seconds.isFinite else { return 0 }
        return UInt64(seconds * 1_000_000_000.0)
    }

    public func reset(rank: UInt8) {
        guard enabled else { return }
        activeRank.store(rank, ordering: .releasing)
        activeDecodeToken.store(0xFFFF_FFFF, ordering: .releasing)
        activeLayer.store(0xFF, ordering: .releasing)
        writeIndex.store(0, ordering: .releasing)
        cbSequence.store(0, ordering: .releasing)
        maxDecodeTokenSeen.store(-1, ordering: .releasing)
        if let routesBuffer {
            let rBytes = maxRouteTokens * Self.layersPerToken * Self.topKPerLayer * MemoryLayout<CausalRouteSlotRecord>.stride
            memset(routesBuffer, 0, rBytes)
        }
        metaLock.lock()
        preCalib.removeAll(keepingCapacity: true)
        postCalib.removeAll(keepingCapacity: true)
        metaLock.unlock()
    }

    public func recordPreCalibration(_ samples: [CausalClockLinkSample]) {
        guard enabled else { return }
        metaLock.lock()
        preCalib = samples
        metaLock.unlock()
    }

    public func recordPostCalibration(_ samples: [CausalClockLinkSample]) {
        guard enabled else { return }
        metaLock.lock()
        postCalib = samples
        metaLock.unlock()
    }

    @inline(__always)
    public func setCurrentDecodeToken(_ decodeTokenIndex: Int) {
        guard enabled else { return }
        if decodeTokenIndex < 0 {
            activeDecodeToken.store(0xFFFF_FFFF, ordering: .relaxed)
            return
        }
        activeDecodeToken.store(UInt32(truncatingIfNeeded: decodeTokenIndex), ordering: .relaxed)
        var cur = maxDecodeTokenSeen.load(ordering: .relaxed)
        while decodeTokenIndex > cur {
            let (exchanged, latest) = maxDecodeTokenSeen.compareExchange(
                expected: cur, desired: decodeTokenIndex, ordering: .relaxed
            )
            if exchanged { break }
            cur = latest
        }
    }

    @inline(__always)
    public func setCurrentLayer(_ layer: UInt8) {
        guard enabled else { return }
        activeLayer.store(layer, ordering: .relaxed)
    }

    @inline(__always)
    public var currentDecodeToken: UInt32 {
        activeDecodeToken.load(ordering: .relaxed)
    }

    @inline(__always)
    public var currentLayer: UInt8 {
        activeLayer.load(ordering: .relaxed)
    }

    @inline(__always)
    public var currentRank: UInt8 {
        activeRank.load(ordering: .relaxed)
    }

    @inline(__always)
    public func nextCommandBufferID() -> UInt32 {
        guard enabled else { return 0 }
        let prev = cbSequence.wrappingAdd(1, ordering: .relaxed).oldValue
        return prev &+ 1
    }

    @inline(__always)
    public func record(
        op: CausalEventOp,
        flags: UInt8 = CausalEventFlags.instant,
        layer: UInt8? = nil,
        tokenPos: UInt32? = nil,
        auxID: UInt32 = 0,
        cbID: UInt32 = 0,
        timestampNs: UInt64? = nil
    ) {
        guard enabled, let buf = eventsBuffer else { return }
        let tok = tokenPos ?? activeDecodeToken.load(ordering: .relaxed)
        // Skip prefill events unless explicitly stamped (keeps full 2M event capacity for decode critical path)
        if tok == 0xFFFF_FFFF && op != .calibrationPing { return }
        let idx = writeIndex.wrappingAdd(1, ordering: .relaxed).oldValue
        guard idx >= 0 && idx < eventCapacity else { return }
        let ts = timestampNs ?? Self.nowNanoseconds()
        let rk = activeRank.load(ordering: .relaxed)
        let ly = layer ?? activeLayer.load(ordering: .relaxed)
        buf[idx] = CausalEventRecord(
            timestampNs: ts,
            tokenPos: tok,
            auxID: auxID,
            cbID: cbID,
            rank: rk,
            layer: ly,
            op: op.rawValue,
            flags: flags
        )
    }

    @inline(__always)
    public func recordRouteSlot(
        decodeToken: UInt32,
        layer: Int,
        slotIndex: Int,
        expertID: UInt16,
        residencyFlags: UInt8
    ) {
        guard enabled,
              let rBuf = routesBuffer,
              decodeToken < UInt32(maxRouteTokens),
              layer >= 0, layer < Self.layersPerToken,
              slotIndex >= 0, slotIndex < Self.topKPerLayer
        else { return }
        let flat = (Int(decodeToken) * Self.layersPerToken + layer) * Self.topKPerLayer + slotIndex
        rBuf[flat] = CausalRouteSlotRecord(
            expertID: expertID,
            residencyFlags: residencyFlags,
            reserved: 0
        )
    }

    @inline(__always)
    public func updateRouteSlotFlags(
        decodeToken: UInt32,
        layer: Int,
        slotIndex: Int,
        orFlags: UInt8
    ) {
        guard enabled,
              let rBuf = routesBuffer,
              decodeToken < UInt32(maxRouteTokens),
              layer >= 0, layer < Self.layersPerToken,
              slotIndex >= 0, slotIndex < Self.topKPerLayer
        else { return }
        let flat = (Int(decodeToken) * Self.layersPerToken + layer) * Self.topKPerLayer + slotIndex
        rBuf[flat].residencyFlags |= orFlags
    }

    public var recordedEventCount: Int {
        guard enabled else { return 0 }
        return min(eventCapacity, max(0, writeIndex.load(ordering: .acquiring)))
    }

    public func snapshotEvents() -> [CausalEventRecord] {
        guard enabled, let buf = eventsBuffer else { return [] }
        let count = recordedEventCount
        return Array(UnsafeBufferPointer(start: buf, count: count))
    }

    public func snapshotRouteSlot(decodeToken: Int, layer: Int, slotIndex: Int) -> CausalRouteSlotRecord? {
        guard enabled,
              let rBuf = routesBuffer,
              decodeToken >= 0, decodeToken < maxRouteTokens,
              layer >= 0, layer < Self.layersPerToken,
              slotIndex >= 0, slotIndex < Self.topKPerLayer
        else { return nil }
        let flat = (decodeToken * Self.layersPerToken + layer) * Self.topKPerLayer + slotIndex
        return rBuf[flat]
    }

    /// Serializes binary `.events.bin`, `.routes.bin`, and `.meta.json` AFTER generation completes.
    public func serialize(toDirectory directory: URL, tag: String) throws {
        guard enabled, let eBuf = eventsBuffer, let rBuf = routesBuffer else { return }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let rk = activeRank.load(ordering: .acquiring)
        let totalAttempted = max(0, writeIndex.load(ordering: .acquiring))
        let recorded = min(eventCapacity, totalAttempted)
        let dropped = max(0, totalAttempted - recorded)
        let maxTok = maxDecodeTokenSeen.load(ordering: .acquiring)
        let tokCount = max(0, min(maxRouteTokens, maxTok + 1))

        let eventsURL = directory.appendingPathComponent("\(tag)-rank\(rk).events.bin")
        let routesURL = directory.appendingPathComponent("\(tag)-rank\(rk).routes.bin")
        let metaURL = directory.appendingPathComponent("\(tag)-rank\(rk).meta.json")

        let eData = Data(bytes: eBuf, count: recorded * MemoryLayout<CausalEventRecord>.stride)
        try eData.write(to: eventsURL, options: .atomic)

        let rCount = tokCount * Self.layersPerToken * Self.topKPerLayer
        let rData = Data(bytes: rBuf, count: rCount * MemoryLayout<CausalRouteSlotRecord>.stride)
        try rData.write(to: routesURL, options: .atomic)

        metaLock.lock()
        let pre = preCalib
        let post = postCalib
        metaLock.unlock()

        let meta = CausalProfileMetadata(
            schemaVersion: 1,
            rank: rk,
            timebaseNumer: UInt32(Self.timebase.numer),
            timebaseDenom: UInt32(Self.timebase.denom),
            measuredTimestampCallOverheadNs: measuredTimestampOverheadNs,
            eventCapacity: eventCapacity,
            eventsRecorded: recorded,
            eventsDropped: dropped,
            routeMaxTokens: maxRouteTokens,
            decodeTokensRecorded: tokCount,
            preCalibration: pre,
            postCalibration: post
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(meta).write(to: metaURL, options: .atomic)
    }
}
