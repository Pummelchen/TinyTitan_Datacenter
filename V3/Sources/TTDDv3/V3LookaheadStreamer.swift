import Accelerate
import Core
import Darwin
import Foundation
import MetalBackendV2
import TTDDMemoryBandwidth

@_silgen_name("BNNSMatMulWorkspaceSize")
private func bnnsMatMulWorkspaceSize(
    _ transA: Bool,
    _ transB: Bool,
    _ alpha: Float,
    _ inputA: UnsafePointer<BNNSNDArrayDescriptor>,
    _ inputB: UnsafePointer<BNNSNDArrayDescriptor>,
    _ output: UnsafePointer<BNNSNDArrayDescriptor>,
    _ filterParams: OpaquePointer?
) -> Int

@_silgen_name("BNNSMatMul")
private func bnnsMatMul(
    _ transA: Bool,
    _ transB: Bool,
    _ alpha: Float,
    _ inputA: UnsafePointer<BNNSNDArrayDescriptor>,
    _ inputB: UnsafePointer<BNNSNDArrayDescriptor>,
    _ output: UnsafePointer<BNNSNDArrayDescriptor>,
    _ workspace: UnsafeMutableRawPointer?,
    _ filterParams: OpaquePointer?
) -> Int32

/// Borrowed BF16 gate weights `[512, 3072]` and FP32 router bias `[512]`.
/// The caller keeps both allocations alive for the streamer's lifetime.
public struct V2LookaheadGateLayer: @unchecked Sendable {
    public let gateBF16: UnsafePointer<UInt16>
    public let routerBias: UnsafePointer<Float>
    public let shortcutReadLogitBF16: UnsafePointer<UInt16>?
    public let shortcutNormWeightBF16: UnsafePointer<UInt16>?

    public init(
        gateBF16: UnsafePointer<UInt16>,
        routerBias: UnsafePointer<Float>,
        shortcutReadLogitBF16: UnsafePointer<UInt16>? = nil,
        shortcutNormWeightBF16: UnsafePointer<UInt16>? = nil
    ) {
        self.gateBF16 = gateBF16
        self.routerBias = routerBias
        self.shortcutReadLogitBF16 = shortcutReadLogitBF16
        self.shortcutNormWeightBF16 = shortcutNormWeightBF16
    }
}

/// DMA abstraction keeps correctness tests independent of a physical SSD.
/// `V2NVMeReader` conforms and supplies the production two-fd LBA-sorted path.
public protocol V2LookaheadDMA: AnyObject {
    func performBatchLBASortedRead(_ requests: [V2NVMeReader.ReadRequest]) throws
    func performBatchLBASortedRead(
        _ requests: [V2NVMeReader.ReadRequest],
        onRequestCompleted: @escaping @Sendable (Int) -> Void
    ) throws
}

extension V2LookaheadDMA {
    public func performBatchLBASortedRead(
        _ requests: [V2NVMeReader.ReadRequest],
        onRequestCompleted: @escaping @Sendable (Int) -> Void
    ) throws {
        try performBatchLBASortedRead(requests)
        for index in requests.indices { onRequestCompleted(index) }
    }
}

extension V2NVMeReader: V2LookaheadDMA {
    public func performBatchLBASortedRead(_ requests: [V2NVMeReader.ReadRequest]) throws {
        _ = try self.readBatchLBASorted(requests)
    }
    public func performBatchLBASortedRead(
        _ requests: [V2NVMeReader.ReadRequest],
        onRequestCompleted: @escaping @Sendable (Int) -> Void
    ) throws {
        _ = try self.readBatchLBASorted(requests, onRequestCompleted: onRequestCompleted)
    }
}

public struct V2LookaheadColdExpert: Equatable, Sendable {
    public let moeOrdinal: Int
    public let blockIndex: Int
    public let expertID: Int
    public let fileOffset: UInt64

    public init(moeOrdinal: Int, blockIndex: Int, expertID: Int) {
        self.moeOrdinal = moeOrdinal
        self.blockIndex = blockIndex
        self.expertID = expertID
        self.fileOffset = UInt64(moeOrdinal * 512 + expertID) * UInt64(V2Constants.hobbitSliceBytes)
    }
}

public struct V2LookaheadDecision: Equatable, Sendable {
    public let targetMoEOrdinal: Int?
    public let predictedExpertIDs: [Int]
    public let coldExpertIDs: [Int]
    public let lookaheadMicroseconds: Double

    public init(
        targetMoEOrdinal: Int?,
        predictedExpertIDs: [Int],
        coldExpertIDs: [Int],
        lookaheadMicroseconds: Double
    ) {
        self.targetMoEOrdinal = targetMoEOrdinal
        self.predictedExpertIDs = predictedExpertIDs
        self.coldExpertIDs = coldExpertIDs
        self.lookaheadMicroseconds = lookaheadMicroseconds
    }
}

public struct V2ResolvedMoESlots: Equatable, Sendable {
    public let blockIndex: Int
    public let moeOrdinal: Int
    public let descriptors: [BimodalLatentMoEShaders.ExpertSlotDescriptor]
    public let spineColdSkips: UInt64
    public let offSpineColdSkips: UInt64
    public let coldDMAReads: UInt64

    public init(
        blockIndex: Int,
        moeOrdinal: Int,
        descriptors: [BimodalLatentMoEShaders.ExpertSlotDescriptor],
        spineColdSkips: UInt64,
        offSpineColdSkips: UInt64,
        coldDMAReads: UInt64
    ) {
        self.blockIndex = blockIndex
        self.moeOrdinal = moeOrdinal
        self.descriptors = descriptors
        self.spineColdSkips = spineColdSkips
        self.offSpineColdSkips = offSpineColdSkips
        self.coldDMAReads = coldDMAReads
    }
}

public enum V2LookaheadError: Error, Equatable, Sendable {
    case invalidGeometry(String)
    case invalidRoute(String)
    case projectionFailed(Int32)
    case dmaUnavailable
    case cacheUnavailable
    case allocationFailed(Int)

    public var description: String {
        switch self {
        case .invalidGeometry(let message), .invalidRoute(let message): return message
        case .projectionFailed(let status): return "BNNS BF16 lookahead failed: \(status)"
        case .dmaUnavailable: return "cold spine expert requires NVMe DMA, but no reader is configured"
        case .cacheUnavailable: return "cold expert resolution requires the S3-FIFO cache"
        case .allocationFailed(let bytes): return "lookahead allocation failed: \(bytes) B"
        }
    }
}

public typealias V2LookaheadProject = (
    UnsafePointer<UInt16>, Int, V2LookaheadGateLayer, UnsafeMutablePointer<Float>
) -> Void

/// Three-MoE-block residual lookahead, off-spine cold filtering, and exact
/// spine-first slot resolution (`V2-M3.2`).  Prediction never changes the
/// exact top-10 route; it only attempts to have cold experts resident earlier.
public final class V2LookaheadStreamer: @unchecked Sendable {
    public static let hiddenColumns = 3_072
    public static let gateRows = 512
    public static let maxSpineRows = 16
    private static let t2MainNew: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_T2_MAIN_NEW"] == "1"
    private static let lookaheadDualEnabled: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_LOOKAHEAD_DUAL"] == "1"
    private static let lookaheadDualK: Int = max(
        1, min(12, Int(ProcessInfo.processInfo.environment["TTDD_V2_LOOKAHEAD_TOPK_DUAL"] ?? "") ?? 5)
    )
    private static let prefetchT1DirectSetting: String =
        ProcessInfo.processInfo.environment["TTDD_V3_PREFETCH_T1_DIRECT"] ?? "all"
    private static let prefillDirectT1Enabled: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_PREFILL_DIRECT_T1"] != "0"
    private static let predictedExpertsPerRowOverride: Int? = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V2_LOOKAHEAD_TOPK"], let v = Int(raw), v >= 1, v <= 64 {
            return v
        }
        return nil
    }()
    public static let predictedExpertsPerRow: Int = {
        if let v = predictedExpertsPerRowOverride { return v }
        return V3ExactMXFP4Runtime.enabled ? 10 : 12
    }()
    /// Distinct multi-row (S4) sessions have 4x the expert footprint; over-fetching
    /// 10 predictions/row/layer saturates NVMe (measured 227 ms/step). Default
    /// exact-mode multi-row prefetch to 4 experts/row (measured 192 ms/step).
    private static let predictedExpertsPerRowMulti: Int = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V2_LOOKAHEAD_TOPK_MULTI"], let v = Int(raw), v >= 1, v <= 64 {
            return min(12, v)
        }
        if let v = predictedExpertsPerRowOverride { return min(12, v) }
        return V3ExactMXFP4Runtime.enabled ? 8 : predictedExpertsPerRow
    }()
    private static let lookaheadDepthOverride: Int? = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V2_LOOKAHEAD_DEPTH"], let v = Int(raw), v >= 1, v <= 12 {
            return v
        }
        return nil
    }()
    public static let lookaheadDepth: Int = {
        if let v = lookaheadDepthOverride { return v }
        return V3ExactMXFP4Runtime.enabled ? 1 : 3
    }()
    private static func adaptiveLookaheadDepth(spineRowCount: Int) -> Int {
        if let v = lookaheadDepthOverride { return v }
        if V3ExactMXFP4Runtime.enabled {
            // Depth 1 now wins S1 as well after per-slice in-flight prefetch
            // commit + demand join (V3-IDEA-41/58) eliminated duplicate preads.
            return 1
        }
        return 3
    }

    private let moeBlockIndices: [Int]
    private let gateLayers: [V2LookaheadGateLayer]
    private let cache: V2S3FIFOExpertCache?
    private let dma: (any V2LookaheadDMA)?
    private let prefetchDMA: (any V2LookaheadDMA)?
    private let customProject: V2LookaheadProject?
    private let dmaWindowSlices: Int

    private let projectionLock = NSLock()
    private let ioLock = NSLock()
    private let exactLock = NSLock()
    private var workspace: UnsafeMutableRawPointer?
    private var projectionBF16: UnsafeMutablePointer<UInt16>?
    private var logitsScratch: UnsafeMutablePointer<Float>?
    private var streamHiddenScratch: UnsafeMutablePointer<UInt16>?
    private var gateI8Tables: [UnsafeMutablePointer<Int8>] = []
    private var gateScaleTables: [UnsafeMutablePointer<Float>] = []
    private var xI8Scratch: UnsafeMutablePointer<Int8>?
    private var xScaleScratch: UnsafeMutablePointer<Float>?
    private let useQ8SDOTFastPath: Bool
    private var dmaWindow: UnsafeMutableRawPointer?
    private var prefetchWindow: UnsafeMutableRawPointer?

    private var lastLookaheadMicroseconds: Double = 0
    private var prefetchRequests: UInt64 = 0
    private var coldDMAReads: UInt64 = 0
    private var offSpineColdSkips: UInt64 = 0
    private var spineColdSkips: UInt64 = 0
    private var resolveLookupMicroseconds: Double = 0
    private var resolveDMAMicroseconds: Double = 0
    private var resolveInsertMicroseconds: Double = 0
    private var resolveTotalMicroseconds: Double = 0
    private let persistedHotnessSeeds: [Int: [Int]]
    private let recordHotness: (@Sendable (Int, [Int]) -> Void)?
    private static let hotnessExtraExperts: Int = max(
        0, min(24, Int(ProcessInfo.processInfo.environment["TTDD_V3_HOTNESS_EXTRA"] ?? "") ?? 4)
    )

    public init(
        moeBlockIndices: [Int],
        gateLayers: [V2LookaheadGateLayer],
        cache: V2S3FIFOExpertCache? = nil,
        dma: (any V2LookaheadDMA)? = nil,
        prefetchDMA: (any V2LookaheadDMA)? = nil,
        dmaWindowSlices: Int = 32,
        project: V2LookaheadProject? = nil,
        hotnessSeeds: [Int: [Int]] = [:],
        recordHotness: (@Sendable (Int, [Int]) -> Void)? = nil
    ) throws {
        guard !moeBlockIndices.isEmpty,
              moeBlockIndices.count == gateLayers.count,
              moeBlockIndices.allSatisfy({ (0..<40).contains($0) }),
              Set(moeBlockIndices).count == moeBlockIndices.count
        else {
            throw V2LookaheadError.invalidGeometry("expected one gate layer per unique MoE block")
        }
        self.moeBlockIndices = moeBlockIndices
        self.gateLayers = gateLayers
        self.cache = cache
        self.dma = dma
        self.prefetchDMA = prefetchDMA ?? dma
        self.customProject = project
        self.dmaWindowSlices = max(2, dmaWindowSlices)
        self.persistedHotnessSeeds = hotnessSeeds
        self.recordHotness = recordHotness
        self.useQ8SDOTFastPath = ProcessInfo.processInfo.environment["TTDD_V2_LOOKAHEAD_BNNS"] != "1"

        let projection = UnsafeMutablePointer<UInt16>.allocate(
            capacity: Self.maxSpineRows * Self.gateRows
        )
        let logitsBuf = UnsafeMutablePointer<Float>.allocate(
            capacity: Self.maxSpineRows * Self.gateRows
        )
        logitsBuf.initialize(repeating: 0, count: Self.maxSpineRows * Self.gateRows)
        let streamHiddenBuf = UnsafeMutablePointer<UInt16>.allocate(
            capacity: Self.maxSpineRows * Self.hiddenColumns
        )
        streamHiddenBuf.initialize(repeating: 0, count: Self.maxSpineRows * Self.hiddenColumns)
        self.streamHiddenScratch = streamHiddenBuf
        let xI8 = UnsafeMutablePointer<Int8>.allocate(
            capacity: Self.maxSpineRows * Self.hiddenColumns
        )
        xI8.initialize(repeating: 0, count: Self.maxSpineRows * Self.hiddenColumns)
        let xSc = UnsafeMutablePointer<Float>.allocate(capacity: Self.maxSpineRows)
        xSc.initialize(repeating: 0, count: Self.maxSpineRows)

        var q8Tables: [UnsafeMutablePointer<Int8>] = []
        var scTables: [UnsafeMutablePointer<Float>] = []
        var uniqueByBF16Ptr: [UnsafePointer<UInt16>: (UnsafeMutablePointer<Int8>, UnsafeMutablePointer<Float>)] = [:]
        var allocatedQ8Pairs: [(UnsafeMutablePointer<Int8>, UnsafeMutablePointer<Float>)] = []
        var workspacePointer: UnsafeMutableRawPointer?
        var dmaPointer: UnsafeMutableRawPointer?
        var prefetchPointer: UnsafeMutableRawPointer?
        do {
            if project == nil {
                if self.useQ8SDOTFastPath {
                    // Pre-quantize each unique BF16 gate matrix (`[512, 3072]`) into per-row INT8 (`1.5 MiB/unique layer`;
                    // `42 MiB` unwired POSIX across all 28 layers, `12/12` top-12 recall, `33..55 us/layer` via ARMv8.4 `SDOT`!).
                    // Deduplicating identical `gateBF16` pointers also avoids redundant work in unit tests.
                    for gLayer in gateLayers {
                        if let existing = uniqueByBF16Ptr[gLayer.gateBF16] {
                            q8Tables.append(existing.0)
                            scTables.append(existing.1)
                        } else {
                            let i8Ptr = UnsafeMutablePointer<Int8>.allocate(capacity: Self.gateRows * Self.hiddenColumns)
                            let scPtr = UnsafeMutablePointer<Float>.allocate(capacity: Self.gateRows)
                            ttdd_v2_quantize_bf16_to_q8_rows(
                                gLayer.gateBF16,
                                Int32(Self.gateRows),
                                Int32(Self.hiddenColumns),
                                i8Ptr,
                                scPtr
                            )
                            allocatedQ8Pairs.append((i8Ptr, scPtr))
                            uniqueByBF16Ptr[gLayer.gateBF16] = (i8Ptr, scPtr)
                            q8Tables.append(i8Ptr)
                            scTables.append(scPtr)
                        }
                    }
                } else {
                    var a = Self.descriptor(
                        data: nil, layout: BNNSDataLayoutRowMajorMatrix, type: BNNSDataTypeBFloat16,
                        columns: Self.hiddenColumns, rows: Self.maxSpineRows,
                        stride1: Self.hiddenColumns
                    )
                    var b = Self.descriptor(
                        data: nil, layout: BNNSDataLayoutRowMajorMatrix, type: BNNSDataTypeBFloat16,
                        columns: Self.hiddenColumns, rows: Self.gateRows,
                        stride1: Self.hiddenColumns
                    )
                    var out = Self.descriptor(
                        data: nil, layout: BNNSDataLayoutRowMajorMatrix, type: BNNSDataTypeBFloat16,
                        columns: Self.gateRows, rows: Self.maxSpineRows,
                        stride1: Self.gateRows
                    )
                    let workspaceSize = bnnsMatMulWorkspaceSize(
                        false, true, 1.0, &a, &b, &out, nil
                    )
                    guard workspaceSize >= 0 else {
                        throw V2LookaheadError.projectionFailed(Int32(workspaceSize))
                    }
                    if workspaceSize > 0 {
                        workspacePointer = .allocate(byteCount: workspaceSize, alignment: 64)
                    }
                }
            }
            if dma != nil {
                // Direct-T1 prefetch and direct cold-spine DMA never use the
                // `25.5 MiB` bounce window; skip both POSIX windows when both
                // direct paths are active (`V3-IDEA-43/48`: −51 MiB footprint).
                let directPrefetchActive = cache?.supportsDirectPrefetchT1 == true
                    && (Self.prefetchT1DirectSetting == "1" || Self.prefetchT1DirectSetting == "all")
                let directColdDMA = cache?.supportsDirectColdDMA == true && Self.prefillDirectT1Enabled
                if !(directPrefetchActive && directColdDMA) {
                    let bytes = self.dmaWindowSlices * V2Constants.hobbitSliceBytes
                    var raw: UnsafeMutableRawPointer?
                    guard posix_memalign(&raw, V2Constants.pageSize, bytes) == 0, let raw else {
                        throw V2LookaheadError.allocationFailed(bytes)
                    }
                    dmaPointer = raw
                    if !directPrefetchActive {
                        var praw: UnsafeMutableRawPointer?
                        guard posix_memalign(&praw, V2Constants.pageSize, bytes) == 0, let praw else {
                            free(raw)
                            throw V2LookaheadError.allocationFailed(bytes)
                        }
                        prefetchPointer = praw
                    }
                }
            }
        } catch {
            projection.deallocate()
            logitsBuf.deallocate()
            xI8.deallocate()
            xSc.deallocate()
            for pair in allocatedQ8Pairs {
                pair.0.deallocate()
                pair.1.deallocate()
            }
            workspacePointer?.deallocate()
            dmaPointer?.deallocate()
            prefetchPointer?.deallocate()
            throw error
        }
        self.projectionBF16 = projection
        self.logitsScratch = logitsBuf
        self.xI8Scratch = xI8
        self.xScaleScratch = xSc
        self.gateI8Tables = q8Tables
        self.gateScaleTables = scTables
        self.workspace = workspacePointer
        self.dmaWindow = dmaPointer
        self.prefetchWindow = prefetchPointer
    }

    deinit {
        projectionBF16?.deallocate()
        logitsScratch?.deallocate()
        xI8Scratch?.deallocate()
        xScaleScratch?.deallocate()
        var freed: Set<UnsafeMutablePointer<Int8>> = []
        for idx in gateI8Tables.indices {
            let p = gateI8Tables[idx]
            if freed.insert(p).inserted {
                p.deallocate()
                gateScaleTables[idx].deallocate()
            }
        }
        workspace?.deallocate()
        dmaWindow?.deallocate()
        prefetchWindow?.deallocate()
    }

    public var lastLookaheadMicrosecondsValue: Double {
        projectionLock.lock()
        defer { projectionLock.unlock() }
        return lastLookaheadMicroseconds
    }

    public var resolveProfileSnapshot: (lookupUs: Double, dmaUs: Double, insertUs: Double, totalUs: Double) {
        projectionLock.lock()
        defer { projectionLock.unlock() }
        return (
            resolveLookupMicroseconds,
            resolveDMAMicroseconds,
            resolveInsertMicroseconds,
            resolveTotalMicroseconds
        )
    }

    public var prefetchRequestsValue: UInt64 {
        projectionLock.lock()
        defer { projectionLock.unlock() }
        return prefetchRequests
    }

    public var spineColdSkipsValue: UInt64 {
        projectionLock.lock()
        defer { projectionLock.unlock() }
        return spineColdSkips
    }

    public var offSpineColdSkipsValue: UInt64 {
        projectionLock.lock()
        defer { projectionLock.unlock() }
        return offSpineColdSkips
    }

    /// Exact Rev-8 mapping: initial blocks 0...2 prefetch MoE ordinals 0...2;
    /// a current MoE ordinal `o` prefetches `o + 3`.
    public static func targetMoEOrdinal(
        currentBlock: Int,
        moeBlockIndices: [Int],
        depth: Int? = nil
    ) -> Int? {
        if (0...2).contains(currentBlock) {
            return (0..<moeBlockIndices.count).contains(currentBlock) ? currentBlock : nil
        }
        guard let ordinal = moeBlockIndices.firstIndex(of: currentBlock) else { return nil }
        let target = ordinal + (depth ?? Self.lookaheadDepth)
        return target < moeBlockIndices.count ? target : nil
    }

    private static func descriptor(
        data: UnsafeMutableRawPointer?,
        layout: BNNSDataLayout,
        type: BNNSDataType,
        columns: Int,
        rows: Int,
        stride1: Int
    ) -> BNNSNDArrayDescriptor {
        var result = BNNSNDArrayDescriptor()
        result.layout = layout
        result.data = data
        result.data_type = type
        result.size.0 = columns
        result.size.1 = rows
        result.stride.0 = 1
        result.stride.1 = stride1
        return result
    }

    /// Runs the real ARMv8.4 `SDOT` Q8 (`<= 50 us/layer`) or `BNNS` BF16 (`TTDD_V2_LOOKAHEAD_BNNS=1`)
    /// `[S,3072] × [512,3072]^T` projection when no test projector is supplied.
    private func projectLogits(
        targetOrdinal: Int,
        hidden: UnsafePointer<UInt16>,
        rowCount: Int,
        gate: V2LookaheadGateLayer,
        output: UnsafeMutablePointer<Float>
    ) throws {
        if let customProject {
            customProject(hidden, rowCount, gate, output)
            return
        }
        if useQ8SDOTFastPath,
           targetOrdinal < gateI8Tables.count,
           let xI8 = xI8Scratch,
           let xSc = xScaleScratch
        {
            ttdd_v2_project_q8_gate_sdot(
                gateI8Tables[targetOrdinal],
                gateScaleTables[targetOrdinal],
                gate.routerBias,
                hidden,
                Int32(rowCount),
                xI8,
                xSc,
                output
            )
            return
        }
        guard let workspace, let projectionBF16 else {
            throw V2LookaheadError.projectionFailed(-1)
        }
        var a = Self.descriptor(
            data: UnsafeMutableRawPointer(mutating: hidden),
            layout: BNNSDataLayoutRowMajorMatrix, type: BNNSDataTypeBFloat16,
            columns: Self.hiddenColumns, rows: rowCount,
            stride1: Self.hiddenColumns
        )
        var b = Self.descriptor(
            data: UnsafeMutableRawPointer(mutating: gate.gateBF16),
            layout: BNNSDataLayoutRowMajorMatrix, type: BNNSDataTypeBFloat16,
            columns: Self.hiddenColumns, rows: Self.gateRows,
            stride1: Self.hiddenColumns
        )
        var out = Self.descriptor(
            data: UnsafeMutableRawPointer(projectionBF16),
            layout: BNNSDataLayoutRowMajorMatrix, type: BNNSDataTypeBFloat16,
            columns: Self.gateRows, rows: rowCount,
            stride1: Self.gateRows
        )
        var filterParams = BNNSFilterParameters()
        filterParams.flags = BNNSFlags.useClientPointer.rawValue
        filterParams.n_threads = 1
        let status = withUnsafePointer(to: &filterParams) { fpPtr in
            fpPtr.withMemoryRebound(to: UInt8.self, capacity: MemoryLayout<BNNSFilterParameters>.size) { _ in
                bnnsMatMul(false, true, 1.0, &a, &b, &out, workspace, OpaquePointer(fpPtr))
            }
        }
        guard status == 0 else { throw V2LookaheadError.projectionFailed(status) }
        for row in 0..<rowCount {
            let rowBase = row * Self.gateRows
            for column in 0..<Self.gateRows {
                let bits = projectionBF16[rowBase + column]
                let value = Float(bitPattern: UInt32(bits) << 16)
                output[rowBase + column] = 1.0 / (1.0 + expf(-value)) + gate.routerBias[column]
            }
        }
    }

    /// Predicts top-12 experts for each supplied primary-spine row and returns
    /// only cold misses.  Tier-1 and Tier-2 residents are filtered without a
    /// promotion or telemetry side effect.
    public func planLookahead(
        currentBlock: Int,
        hiddenSpineBF16: UnsafePointer<UInt16>,
        spineRowCount: Int,
        depth: Int? = nil,
        hiddenIsStreams: Bool = false,
        targetOrdinalOverride: Int? = nil,
        kTopOverride: Int? = nil
    ) throws -> V2LookaheadDecision {
        guard (1...Self.maxSpineRows).contains(spineRowCount) else {
            throw V2LookaheadError.invalidRoute("spineRowCount must be 1...16")
        }
        let start = DispatchTime.now().uptimeNanoseconds
        let targetOpt: Int?
        if let targetOrdinalOverride {
            targetOpt = (0..<moeBlockIndices.count).contains(targetOrdinalOverride) ? targetOrdinalOverride : nil
        } else {
            targetOpt = Self.targetMoEOrdinal(
                currentBlock: currentBlock, moeBlockIndices: moeBlockIndices, depth: depth
            )
        }
        guard let target = targetOpt else {
            return V2LookaheadDecision(
                targetMoEOrdinal: nil, predictedExpertIDs: [], coldExpertIDs: [],
                lookaheadMicroseconds: 0
            )
        }

        // Zero-heap-alloc in-place partial top-12 selection (`512 * 12` scalar register insertion instead of `Set<Int>` + `Array.contains`!).
        var chosenMask = (UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0))
        @inline(__always)
        func markExpert(_ e: Int) {
            let word = e >> 6
            let bit = UInt64(1) << UInt64(e & 63)
            switch word {
            case 0: chosenMask.0 |= bit
            case 1: chosenMask.1 |= bit
            case 2: chosenMask.2 |= bit
            case 3: chosenMask.3 |= bit
            case 4: chosenMask.4 |= bit
            case 5: chosenMask.5 |= bit
            case 6: chosenMask.6 |= bit
            default: chosenMask.7 |= bit
            }
        }

        projectionLock.lock()
        guard let output = logitsScratch else {
            projectionLock.unlock()
            throw V2LookaheadError.projectionFailed(-2)
        }
        let projectionInput: UnsafePointer<UInt16>
        if hiddenIsStreams,
           let readLogit = gateLayers[target].shortcutReadLogitBF16,
           let normWeight = gateLayers[target].shortcutNormWeightBF16,
           let streamHidden = streamHiddenScratch
        {
            ttddCPUWideReadNormBF16(
                hiddenSpineBF16, readLogit, normWeight, streamHidden,
                Int32(spineRowCount), 1e-5
            )
            projectionInput = UnsafePointer(streamHidden)
        } else {
            projectionInput = hiddenSpineBF16
        }
        do {
            try projectLogits(
                targetOrdinal: target,
                hidden: projectionInput, rowCount: spineRowCount,
                gate: gateLayers[target], output: output
            )
        } catch {
            projectionLock.unlock()
            throw error
        }

        let kTop = kTopOverride ?? (spineRowCount <= 1 ? Self.predictedExpertsPerRow : Self.predictedExpertsPerRowMulti)
        var topVals = (
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity
        )
        var topIDs = (-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)

        withUnsafeMutablePointer(to: &topVals) { vTuplePtr in
            withUnsafeMutablePointer(to: &topIDs) { iTuplePtr in
                let vals = UnsafeMutableRawPointer(vTuplePtr).assumingMemoryBound(to: Float.self)
                let ids = UnsafeMutableRawPointer(iTuplePtr).assumingMemoryBound(to: Int.self)
                for row in 0..<spineRowCount {
                    for i in 0..<kTop {
                        vals[i] = -Float.infinity
                        ids[i] = -1
                    }
                    let rowPtr = output.advanced(by: row * Self.gateRows)
                    for expert in 0..<Self.gateRows {
                        let score = rowPtr[expert]
                        if score > vals[kTop - 1] {
                            var pos = kTop - 1
                            while pos > 0 && score > vals[pos - 1] {
                                vals[pos] = vals[pos - 1]
                                ids[pos] = ids[pos - 1]
                                pos -= 1
                            }
                            vals[pos] = score
                            ids[pos] = expert
                        }
                    }
                    for i in 0..<kTop where ids[i] >= 0 {
                        markExpert(ids[i])
                    }
                }
            }
        }
        projectionLock.unlock()
        if Self.hotnessExtraExperts > 0, !persistedHotnessSeeds.isEmpty,
           let seeds = persistedHotnessSeeds[moeBlockIndices[target]] {
            var added = 0
            for expert in seeds where (0..<Self.gateRows).contains(expert) && added < Self.hotnessExtraExperts {
                let word = expert >> 6
                let bit = UInt64(1) << UInt64(expert & 63)
                let already: Bool
                switch word {
                case 0: already = (chosenMask.0 & bit) != 0
                case 1: already = (chosenMask.1 & bit) != 0
                case 2: already = (chosenMask.2 & bit) != 0
                case 3: already = (chosenMask.3 & bit) != 0
                case 4: already = (chosenMask.4 & bit) != 0
                case 5: already = (chosenMask.5 & bit) != 0
                case 6: already = (chosenMask.6 & bit) != 0
                default: already = (chosenMask.7 & bit) != 0
                }
                if already { continue }
                markExpert(expert)
                added += 1
            }
        }

        var predictedIDs: [Int] = []
        predictedIDs.reserveCapacity(min(Self.gateRows, spineRowCount * kTop))
        let maskWords: [UInt64] = [
            chosenMask.0, chosenMask.1, chosenMask.2, chosenMask.3,
            chosenMask.4, chosenMask.5, chosenMask.6, chosenMask.7
        ]
        for (wIdx, var word) in maskWords.enumerated() {
            while word != 0 {
                let bit = word.trailingZeroBitCount
                predictedIDs.append((wIdx << 6) + bit)
                word &= word &- 1
            }
        }

        var cold: [Int] = []
        cold.reserveCapacity(predictedIDs.count)
        let block = moeBlockIndices[target]
        for expert in predictedIDs {
            let residence = try cache?.residence(forBlock: block, expertID: expert) ?? .cold
            if residence == .cold { cold.append(expert) }
        }
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000.0
        projectionLock.lock()
        lastLookaheadMicroseconds = elapsed
        projectionLock.unlock()
        return V2LookaheadDecision(
            targetMoEOrdinal: target,
            predictedExpertIDs: predictedIDs,
            coldExpertIDs: cold,
            lookaheadMicroseconds: elapsed
        )
    }

    /// Issues cold predicted misses through the two-fd LBA-sorted reader and
    /// inserts completed slices into Tier 2 + Dynamic Tier 1.  Call this on the
    /// P-Core 3 side of the pipeline; `ioLock` prevents window reuse while a
    /// batch is in flight.
    private func mergingAdditionalExperts(
        _ decision: V2LookaheadDecision,
        additionalExperts: [Int],
        additionalOrdinal: Int?
    ) throws -> V2LookaheadDecision {
        guard !additionalExperts.isEmpty,
              let target = decision.targetMoEOrdinal,
              additionalOrdinal == nil || additionalOrdinal == target else { return decision }
        let block = moeBlockIndices[target]
        var seen = Set(decision.coldExpertIDs)
        var mergedCold = decision.coldExpertIDs
        var mergedPredicted = decision.predictedExpertIDs
        for raw in additionalExperts where (0..<512).contains(raw) {
            let e = raw
            if seen.insert(e).inserted {
                mergedPredicted.append(e)
            }
            if (try cache?.residence(forBlock: block, expertID: e) ?? .cold) == .cold,
               !mergedCold.contains(e) {
                mergedCold.append(e)
            }
        }
        return V2LookaheadDecision(
            targetMoEOrdinal: target,
            predictedExpertIDs: mergedPredicted,
            coldExpertIDs: mergedCold,
            lookaheadMicroseconds: decision.lookaheadMicroseconds
        )
    }

    @discardableResult
    public func prefetch(
        currentBlock: Int,
        hiddenSpineBF16: UnsafePointer<UInt16>,
        spineRowCount: Int,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        hiddenIsStreams: Bool = false,
        additionalExperts: [Int] = [],
        additionalOrdinal: Int? = nil,
        kTopOverride: Int? = nil
    ) throws -> V2LookaheadDecision {
        let dual = Self.lookaheadDualEnabled
        let baseDepth = Self.adaptiveLookaheadDepth(spineRowCount: spineRowCount)
        let currentOrdinal = moeBlockIndices.firstIndex(of: currentBlock)
        let currentLayerEpoch = epoch >= 3 ? (epoch &- 3) : epoch
        let baseDecision = try planLookahead(
            currentBlock: currentBlock, hiddenSpineBF16: hiddenSpineBF16,
            spineRowCount: spineRowCount,
            depth: baseDepth,
            hiddenIsStreams: hiddenIsStreams,
            kTopOverride: kTopOverride
        )
        let decision = try mergingAdditionalExperts(
            baseDecision,
            additionalExperts: additionalExperts,
            additionalOrdinal: additionalOrdinal
        )
        if !dual || spineRowCount > 1 {
            return try prefetchDecisions(
                [decision], prefetchEpoch: epoch, cache: cache, prefetchDMA: prefetchDMA,
                window: prefetchWindow ?? dmaWindow, spineRowCount: spineRowCount,
                currentOrdinal: currentOrdinal, currentLayerEpoch: currentLayerEpoch,
                activeGPUEpoch: activeGPUEpoch
            )
        }
        // Also plan the nearest next MoE target with a smaller top-K (higher
        // prediction precision, shorter lead) and prefetch the union in one
        // LBA-sorted batch.
        let currentOrd = moeBlockIndices.firstIndex(of: currentBlock)
        var decisions: [V2LookaheadDecision] = [decision]
        if let currentOrd {
            let nearOrd = currentOrd + 1
            if nearOrd < moeBlockIndices.count && nearOrd != decision.targetMoEOrdinal {
                let dualK = Self.lookaheadDualK
                if let nearRaw = try? planLookahead(
                    currentBlock: currentBlock, hiddenSpineBF16: hiddenSpineBF16,
                    spineRowCount: spineRowCount, depth: baseDepth,
                    hiddenIsStreams: hiddenIsStreams,
                    targetOrdinalOverride: nearOrd, kTopOverride: dualK
                ) {
                    let near = (try? mergingAdditionalExperts(
                        nearRaw,
                        additionalExperts: additionalExperts,
                        additionalOrdinal: additionalOrdinal
                    )) ?? nearRaw
                    decisions.insert(near, at: 0)
                }
            }
        }
        return try prefetchDecisions(
            decisions, prefetchEpoch: epoch, cache: cache, prefetchDMA: prefetchDMA,
            window: prefetchWindow ?? dmaWindow, spineRowCount: spineRowCount,
            currentOrdinal: currentOrdinal, currentLayerEpoch: currentLayerEpoch,
            activeGPUEpoch: activeGPUEpoch
        )
    }

    private func prefetchDecisions(
        _ decisions: [V2LookaheadDecision],
        prefetchEpoch: UInt64,
        cache: V2S3FIFOExpertCache?,
        prefetchDMA: (any V2LookaheadDMA)?,
        window: UnsafeMutableRawPointer?,
        spineRowCount: Int = 1,
        currentOrdinal: Int? = nil,
        currentLayerEpoch: UInt64 = 0,
        activeGPUEpoch: UInt64 = 0
    ) throws -> V2LookaheadDecision {
        var items: [(block: Int, expert: Int, offset: UInt64, pinEpoch: UInt64)] = []
        var totalCold = 0
        for d in decisions {
            guard let target = d.targetMoEOrdinal, !d.coldExpertIDs.isEmpty else { continue }
            let block = moeBlockIndices[target]
            let pinEpoch: UInt64
            if let currentOrdinal, target >= currentOrdinal {
                pinEpoch = currentLayerEpoch &+ UInt64(target - currentOrdinal)
            } else {
                pinEpoch = prefetchEpoch
            }
            for expert in d.coldExpertIDs {
                totalCold += 1
                items.append((
                    block: block,
                    expert: expert,
                    offset: UInt64(target * 512 + expert) * UInt64(V2Constants.hobbitSliceBytes),
                    pinEpoch: pinEpoch
                ))
            }
        }
        guard !items.isEmpty else { return decisions.last ?? decisions[0] }
        guard let cache else { throw V2LookaheadError.cacheUnavailable }
        guard let prefetchDMA else {
            throw V2LookaheadError.dmaUnavailable
        }
        let directSetting = Self.prefetchT1DirectSetting
        let directT1 = cache.supportsDirectPrefetchT1
            && (directSetting == "1" || directSetting == "all"
                || (directSetting == "multi" && spineRowCount > 1))
        let window = prefetchWindow ?? dmaWindow
        if !directT1 && window == nil {
            throw V2LookaheadError.dmaUnavailable
        }
        items.sort { $0.offset < $1.offset }
        ioLock.lock()
        defer { ioLock.unlock() }
        for batchStart in stride(from: 0, to: items.count, by: dmaWindowSlices) {
            let end = min(batchStart + dmaWindowSlices, items.count)
            if directT1 {
                var reserved: [(item: (block: Int, expert: Int, offset: UInt64, pinEpoch: UInt64), res: V2S3FIFOExpertCache.PrefetchT1Reservation)] = []
                reserved.reserveCapacity(end - batchStart)
                var requests: [V2NVMeReader.ReadRequest] = []
                requests.reserveCapacity(end - batchStart)
                do {
                    for index in batchStart..<end {
                        let item = items[index]
                        guard let res = try cache.reservePrefetchT1(
                            blockIdx: item.block, expertID: item.expert,
                            pinEpoch: item.pinEpoch, activeGPUEpoch: activeGPUEpoch
                        ) else { continue }
                        reserved.append((item, res))
                        requests.append(
                            V2NVMeReader.ReadRequest(
                                fileOffset: item.offset, destination: res.destination,
                                byteCount: V2Constants.hobbitSliceBytes
                            )
                        )
                    }
                    if !requests.isEmpty {
                        let reservations = reserved.map { $0.res }
                        let cacheRef = cache
                        try prefetchDMA.performBatchLBASortedRead(requests) { index in
                            guard index >= 0, index < reservations.count else { return }
                            cacheRef.commitPrefetchT1(reservations[index])
                        }
                    }
                    for (_, res) in reserved {
                        cache.commitPrefetchT1(res)
                    }
                } catch {
                    for (_, res) in reserved {
                        cache.cancelPrefetchT1(res)
                    }
                    throw error
                }
                continue
            }
            guard let window else { throw V2LookaheadError.dmaUnavailable }
            var requests: [V2NVMeReader.ReadRequest] = []
            requests.reserveCapacity(end - batchStart)
            for index in batchStart..<end {
                let item = items[index]
                let destination = window.advanced(
                    by: (index - batchStart) * V2Constants.hobbitSliceBytes
                )
                requests.append(
                    V2NVMeReader.ReadRequest(
                        fileOffset: item.offset, destination: destination,
                        byteCount: V2Constants.hobbitSliceBytes
                    )
                )
            }
            try prefetchDMA.performBatchLBASortedRead(requests)
            for (index, request) in requests.enumerated() {
                let item = items[batchStart + index]
                try cache.insertPrefetchWarm(
                    blockIdx: item.block, expertID: item.expert,
                    sliceData: request.destination, epoch: prefetchEpoch,
                    intoMain: Self.t2MainNew || spineRowCount > 1
                )
            }
        }
        projectionLock.lock()
        prefetchRequests &+= UInt64(totalCold)
        projectionLock.unlock()
        return decisions.last ?? decisions[0]
    }

    /// Prefetches a known list of expert IDs (e.g. `.expertWarm` metadata restored
    /// with a persistent prefix snapshot) into Tier-2 without requiring a hidden
    /// activation projection. Runs synchronously on the caller (normally the
    /// background prefetch worker).
    @discardableResult
    public func prefetchKnownExperts(
        blockIndex: Int,
        expertIDs: [Int],
        epoch: UInt64
    ) throws -> Int {
        guard !expertIDs.isEmpty, let cache else { return 0 }
        guard let moeOrdinal = moeBlockIndices.firstIndex(of: blockIndex) else {
            throw V2LookaheadError.invalidRoute("unknown MoE block \(blockIndex)")
        }
        guard let prefetchDMA = self.prefetchDMA else {
            throw V2LookaheadError.dmaUnavailable
        }
        var cold: [Int] = []
        var seen = Set<Int>()
        for expert in expertIDs where (0..<512).contains(expert) && seen.insert(expert).inserted {
            if (try cache.residence(forBlock: blockIndex, expertID: expert)) == .cold {
                cold.append(expert)
            }
        }
        guard !cold.isEmpty else { return 0 }
        let temporaryWindow: UnsafeMutableRawPointer?
        let window: UnsafeMutableRawPointer
        if let existing = prefetchWindow ?? dmaWindow {
            temporaryWindow = nil
            window = existing
        } else {
            let bytes = dmaWindowSlices * V2Constants.hobbitSliceBytes
            guard let allocated = UnsafeMutableRawPointer.allocate(
                byteCount: bytes, alignment: V2Constants.pageSize
            ) as UnsafeMutableRawPointer? else {
                throw V2LookaheadError.allocationFailed(bytes)
            }
            temporaryWindow = allocated
            window = allocated
        }
        defer { temporaryWindow?.deallocate() }
        cold.sort {
            let oa = UInt64(moeOrdinal * 512 + $0)
            let ob = UInt64(moeOrdinal * 512 + $1)
            return oa < ob
        }
        ioLock.lock()
        defer { ioLock.unlock() }
        var enqueued = 0
        for batchStart in stride(from: 0, to: cold.count, by: dmaWindowSlices) {
            let batchEnd = min(batchStart + dmaWindowSlices, cold.count)
            var requests: [V2NVMeReader.ReadRequest] = []
            requests.reserveCapacity(batchEnd - batchStart)
            for index in batchStart..<batchEnd {
                let expert = cold[index]
                let offset = UInt64(moeOrdinal * 512 + expert) * UInt64(V2Constants.hobbitSliceBytes)
                let destination = window.advanced(
                    by: (index - batchStart) * V2Constants.hobbitSliceBytes
                )
                requests.append(
                    V2NVMeReader.ReadRequest(
                        fileOffset: offset,
                        destination: destination,
                        byteCount: V2Constants.hobbitSliceBytes
                    )
                )
            }
            try prefetchDMA.performBatchLBASortedRead(requests)
            for (index, request) in requests.enumerated() {
                let expert = cold[batchStart + index]
                try cache.insertPrefetchWarm(
                    blockIdx: blockIndex,
                    expertID: expert,
                    sliceData: request.destination,
                    epoch: epoch,
                    intoMain: true
                )
                enqueued += 1
            }
        }
        projectionLock.lock()
        prefetchRequests &+= UInt64(enqueued)
        projectionLock.unlock()
        return enqueued
    }

    /// Resolves the exact GPU top-10 route.  A cold expert is skipped only when
    /// no primary-spine row requires it.  Any spine requirement forces a
    /// synchronous priority DMA (batched in `dmaWindowSlices`-wide LBA-sorted
    /// 2-FD parallel reads!) and makes failure fatal rather than zero-filling.
    public func resolveExactSlots(
        blockIndex: Int,
        top10IDs: UnsafePointer<UInt16>,
        isPrimarySpine: UnsafePointer<UInt8>,
        rowCount: Int,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        transientPrefillScan: Bool = false,
        destination: UnsafeMutablePointer<BimodalLatentMoEShaders.ExpertSlotDescriptor>? = nil
    ) throws -> V2ResolvedMoESlots {
        guard (1...32).contains(rowCount),
              let moeOrdinal = moeBlockIndices.firstIndex(of: blockIndex)
        else {
            throw V2LookaheadError.invalidRoute("invalid MoE block or row count")
        }
        // Exact all-MXFP4 mode is the lossless parity/quality path: every tree row
        // (including off-spine branch nodes) must resolve its true top-10 experts.
        // Skipping a cold off-spine expert renormalizes that row's weights and makes
        // Tree-MTP target logits diverge from K0 (and from run to run depending on
        // cache/prefetch state). Load cold experts for all rows in exact mode.
        let requireAllRows = V3ExactMXFP4Runtime.enabled
        // Fixed small arrays avoid per-layer Dictionary allocation/sort on the hot
        // slot-resolve path (`<= 40` assignments for `rowCount <= 4`).
        var uniqueExperts: [Int] = []
        uniqueExperts.reserveCapacity(rowCount * 10)
        var expertSpineReq: [Bool] = []
        expertSpineReq.reserveCapacity(rowCount * 10)
        for row in 0..<rowCount {
            let spine = (isPrimarySpine[row] != 0) || requireAllRows
            for slot in 0..<10 {
                let expert = Int(top10IDs[row * 10 + slot])
                guard (0..<512).contains(expert) else {
                    throw V2LookaheadError.invalidRoute("expert ID out of range: \(expert)")
                }
                if let idx = uniqueExperts.firstIndex(of: expert) {
                    if spine { expertSpineReq[idx] = true }
                } else {
                    uniqueExperts.append(expert)
                    expertSpineReq.append(spine)
                }
            }
        }

        recordHotness?(blockIndex, uniqueExperts)
        let skipDescriptor = BimodalLatentMoEShaders.ExpertSlotDescriptor(
            arenaByteOffset: 0,
            format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatSkipOffSpineCold
        )
        // `V3-IDEA-21`: hot decode callers pass the GPU scratch slot table so we
        // write only the resolved/skipped top-10 entries in place instead of
        // allocating + initializing + memcpying all 512 entries (8 KiB) per layer.
        var descriptors: [BimodalLatentMoEShaders.ExpertSlotDescriptor] =
            destination == nil
            ? [BimodalLatentMoEShaders.ExpertSlotDescriptor](
                repeating: skipDescriptor, count: 512)
            : []
        @inline(__always) func putDescriptor(
            _ expert: Int, _ descriptor: BimodalLatentMoEShaders.ExpertSlotDescriptor
        ) {
            if let destination {
                destination[expert] = descriptor
            } else {
                descriptors[expert] = descriptor
            }
        }
        @inline(__always) func descriptorFormat(_ expert: Int) -> UInt16 {
            if let destination {
                return destination[expert].format
            }
            return descriptors[expert].format
        }
        var localColdReads: UInt64 = 0
        var localOffSpineSkips: UInt64 = 0
        var pendingColdSpineExperts: [V2LookaheadColdExpert] = []
        var pendingInflight: [(expert: Int, spine: Bool)] = []
        let resolveProfileStart = V2Trace.continuousTimeMicroseconds()
        let lookupStart = resolveProfileStart

        // Fast lock-free-of-`ioLock` RAM Tier-1 / Tier-2 hit resolution (`V2S3FIFOExpertCache` has its own `os_unfair_lock`,
        // so background `P-Core 3` prefetch NVMe `pread`s holding `ioLock` NEVER block `P-Core 2` on cache hits!).
        for uIdx in 0..<uniqueExperts.count {
            let expert = uniqueExperts[uIdx]
            let spineRequired = expertSpineReq[uIdx]
            if let cache, cache.isPrefetchInflight(blockIdx: blockIndex, expertID: expert) {
                pendingInflight.append((expert: expert, spine: spineRequired))
                continue
            }
            if let cache,
               let resolved = try cache.lookupOrPromote(
                    blockIdx: blockIndex, expertID: expert,
                    epoch: epoch, activeGPUEpoch: activeGPUEpoch
               ) {
                putDescriptor(expert, Self.makeDescriptor(resolved))
                continue
            }
            if spineRequired {
                guard cache != nil else { throw V2LookaheadError.cacheUnavailable }
                let directCold = cache!.supportsDirectColdDMA
                    && (!transientPrefillScan || Self.prefillDirectT1Enabled)
                guard dma != nil, dmaWindow != nil || directCold else {
                    // Never convert a spine miss into a skip or zero-fill.
                    throw V2LookaheadError.dmaUnavailable
                }
                // The lookup above already checked both tiers (and counted the cold miss);
                // the exact-lock re-check below handles any prefetch race before DMA.
                pendingColdSpineExperts.append(
                    V2LookaheadColdExpert(
                        moeOrdinal: moeOrdinal, blockIndex: blockIndex, expertID: expert
                    )
                )
            } else {
                putDescriptor(expert, skipDescriptor)
                localOffSpineSkips += 1
            }
        }

        // Demand-join any direct-T1 prefetch slices already in flight: wait only for the
        // requested experts instead of blocking on the whole speculative prefetch batch.
        if let cache, !pendingInflight.isEmpty {
            for item in pendingInflight {
                if let resolved = cache.waitForInflightPrefetch(
                    blockIdx: blockIndex, expertID: item.expert,
                    epoch: epoch, activeGPUEpoch: activeGPUEpoch
                ) {
                    putDescriptor(item.expert, Self.makeDescriptor(resolved))
                } else if item.spine {
                    let directCold = cache.supportsDirectColdDMA
                        && (!transientPrefillScan || Self.prefillDirectT1Enabled)
                    guard dma != nil, dmaWindow != nil || directCold else {
                        throw V2LookaheadError.dmaUnavailable
                    }
                    pendingColdSpineExperts.append(
                        V2LookaheadColdExpert(
                            moeOrdinal: moeOrdinal, blockIndex: blockIndex, expertID: item.expert
                        )
                    )
                } else {
                    putDescriptor(item.expert, skipDescriptor)
                    localOffSpineSkips += 1
                }
            }
        }

        let lookupEnd = V2Trace.continuousTimeMicroseconds()
        var dmaMicroseconds = 0.0
        var insertMicroseconds = 0.0
        // V3: exact cold misses use their own lock + DMA window and never wait on
        // the background prefetch reader/window (removes per-layer slot stalls).
        if !pendingColdSpineExperts.isEmpty {
            exactLock.lock()
            defer { exactLock.unlock() }
            guard let cache else { throw V2LookaheadError.cacheUnavailable }
            guard let dma else {
                throw V2LookaheadError.dmaUnavailable
            }
            let useDirectT1DMA = cache.supportsDirectColdDMA
                && (!transientPrefillScan || Self.prefillDirectT1Enabled)
            if !useDirectT1DMA && dmaWindow == nil {
                throw V2LookaheadError.dmaUnavailable
            }
            // Re-check residence under `ioLock` in case an in-flight background prefetch just inserted one of our targets!
            var stillCold: [V2LookaheadColdExpert] = []
            stillCold.reserveCapacity(pendingColdSpineExperts.count)
            for cold in pendingColdSpineExperts {
                if (try cache.residence(forBlock: blockIndex, expertID: cold.expertID)) != .cold,
                   let resolvedAfterPrefetch = try cache.lookupOrPromote(
                       blockIdx: blockIndex, expertID: cold.expertID,
                       epoch: epoch, activeGPUEpoch: activeGPUEpoch
                   )
                {
                    putDescriptor(cold.expertID, Self.makeDescriptor(resolvedAfterPrefetch))
                } else {
                    stillCold.append(cold)
                }
            }
            stillCold.sort { $0.fileOffset < $1.fileOffset }
            for batchStart in stride(from: 0, to: stillCold.count, by: dmaWindowSlices) {
                let batchEnd = min(batchStart + dmaWindowSlices, stillCold.count)
                if useDirectT1DMA {
                    var reservations: [
                        (cold: V2LookaheadColdExpert, res: V2S3FIFOExpertCache.ColdMissReservation)
                    ] = []
                    reservations.reserveCapacity(batchEnd - batchStart)
                    var requests: [V2NVMeReader.ReadRequest] = []
                    requests.reserveCapacity(batchEnd - batchStart)
                    do {
                        for idx in batchStart..<batchEnd {
                            let cold = stillCold[idx]
                            let res = try cache.reserveColdMiss(
                                blockIdx: blockIndex, expertID: cold.expertID,
                                epoch: epoch, activeGPUEpoch: activeGPUEpoch,
                                transientScan: transientPrefillScan
                            )
                            reservations.append((cold, res))
                            if res.needsDMA, let destination = res.destination {
                                requests.append(
                                    V2NVMeReader.ReadRequest(
                                        fileOffset: cold.fileOffset,
                                        destination: destination,
                                        byteCount: V2Constants.hobbitSliceBytes
                                    )
                                )
                            }
                        }
                        let dmaStart = V2Trace.continuousTimeMicroseconds()
                        if !requests.isEmpty {
                            try dma.performBatchLBASortedRead(requests)
                        }
                        let dmaEnd = V2Trace.continuousTimeMicroseconds()
                        dmaMicroseconds += dmaEnd - dmaStart
                    } catch {
                        for item in reservations where item.res.needsDMA {
                            cache.cancelColdMissReservation(item.res)
                        }
                        throw error
                    }
                    let insertStart = V2Trace.continuousTimeMicroseconds()
                    for item in reservations {
                        putDescriptor(item.cold.expertID, Self.makeDescriptor(item.res.resolved))
                        localColdReads += 1
                    }
                    insertMicroseconds += V2Trace.continuousTimeMicroseconds() - insertStart
                    continue
                }
                guard let window = dmaWindow else { throw V2LookaheadError.dmaUnavailable }
                var requests: [V2NVMeReader.ReadRequest] = []
                requests.reserveCapacity(batchEnd - batchStart)
                for idx in batchStart..<batchEnd {
                    let cold = stillCold[idx]
                    let destination = window.advanced(by: (idx - batchStart) * V2Constants.hobbitSliceBytes)
                    requests.append(
                        V2NVMeReader.ReadRequest(
                            fileOffset: cold.fileOffset,
                            destination: destination,
                            byteCount: V2Constants.hobbitSliceBytes
                        )
                    )
                }
                let dmaStart = V2Trace.continuousTimeMicroseconds()
                try dma.performBatchLBASortedRead(requests)
                let dmaEnd = V2Trace.continuousTimeMicroseconds()
                dmaMicroseconds += dmaEnd - dmaStart
                for (localIdx, request) in requests.enumerated() {
                    let cold = stillCold[batchStart + localIdx]
                    let resolved: V2S3FIFOExpertCache.ResolvedSlot
                    if transientPrefillScan {
                        resolved = try cache.insertPrefillScanColdMiss(
                            blockIdx: blockIndex, expertID: cold.expertID,
                            sliceData: request.destination, epoch: epoch,
                            activeGPUEpoch: activeGPUEpoch
                        )
                    } else {
                        resolved = try cache.insertColdMiss(
                            blockIdx: blockIndex, expertID: cold.expertID,
                            sliceData: request.destination, epoch: epoch,
                            activeGPUEpoch: activeGPUEpoch,
                            intoMain: Self.t2MainNew
                        )
                    }
                    putDescriptor(cold.expertID, Self.makeDescriptor(resolved))
                    localColdReads += 1
                }
                insertMicroseconds += V2Trace.continuousTimeMicroseconds() - dmaEnd
            }
        }
        for uIdx in 0..<uniqueExperts.count where expertSpineReq[uIdx] {
            let expert = uniqueExperts[uIdx]
            guard descriptorFormat(expert) !=
                    BimodalLatentMoEShaders.ExpertSlotDescriptor.formatSkipOffSpineCold
            else {
                projectionLock.lock()
                spineColdSkips &+= 1
                projectionLock.unlock()
                throw V2LookaheadError.invalidRoute("spine expert \(expert) was skipped")
            }
        }
        let resolveProfileEnd = V2Trace.continuousTimeMicroseconds()
        projectionLock.lock()
        coldDMAReads &+= localColdReads
        offSpineColdSkips &+= localOffSpineSkips
        resolveLookupMicroseconds += lookupEnd - lookupStart
        resolveDMAMicroseconds += dmaMicroseconds
        resolveInsertMicroseconds += insertMicroseconds
        resolveTotalMicroseconds += resolveProfileEnd - resolveProfileStart
        let result = V2ResolvedMoESlots(
            blockIndex: blockIndex, moeOrdinal: moeOrdinal,
            descriptors: descriptors, spineColdSkips: spineColdSkips,
            offSpineColdSkips: offSpineColdSkips, coldDMAReads: coldDMAReads
        )
        projectionLock.unlock()
        return result
    }

    private static func makeDescriptor(
        _ resolved: V2S3FIFOExpertCache.ResolvedSlot
    ) -> BimodalLatentMoEShaders.ExpertSlotDescriptor {
        let format: UInt16 = resolved.format == .mxfp4
            ? BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
            : BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
        return BimodalLatentMoEShaders.ExpertSlotDescriptor(
            arenaByteOffset: UInt64(resolved.tier1ArenaOffset), format: format
        )
    }
}
