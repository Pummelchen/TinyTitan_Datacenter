import Foundation
import Metal
import Core
import Package
import Transport

public enum DistributedHCPhase: String, Codable, Sendable {
    case attention
    case mlp
}

public enum DistributedReductionPhase: String, Codable, Sendable {
    case attention
    case moe
}

public enum DistributedLayerStep: String, Codable, Sendable {
    case attentionHCRead
    case gdn
    case qsa
    case attentionAllReduce
    case attentionHCWrite
    case mlpHCRead
    case routerTop10
    case cacheResolve
    case cacheLoad
    case routedQ4Partial
    case routedActivationObservation
    case sharedPartial
    case moeAllReduce
    case mlpHCWrite
}

public enum DistributedLayerTraceOutcome: String, Codable, Sendable {
    case succeeded
    case failed
}

public struct DistributedLayerTraceEntry: Equatable, Codable, Sendable {
    public let step: DistributedLayerStep
    public let outcome: DistributedLayerTraceOutcome
    public let durationNanoseconds: UInt64
    public var cacheHits: Int
    public var cacheMisses: Int
    public let failure: String?

    public init(
        step: DistributedLayerStep,
        outcome: DistributedLayerTraceOutcome,
        durationNanoseconds: UInt64,
        cacheHits: Int = 0,
        cacheMisses: Int = 0,
        failure: String? = nil
    ) {
        self.step = step
        self.outcome = outcome
        self.durationNanoseconds = durationNanoseconds
        self.cacheHits = cacheHits
        self.cacheMisses = cacheMisses
        self.failure = failure
    }
}

public enum DistributedLayerError: Error, Equatable, Sendable {
    case invalidLayer(Int)
    case invalidPosition(Int)
    case invalidShape(step: DistributedLayerStep, expected: Int, actual: Int)
    case invalidRouteCount(Int)
    case nonFiniteOutput(DistributedLayerStep)
    case stageFailed(DistributedLayerStep, String)
    case observationUnsupported(DistributedLayerStep)
    case invalidCheckpoint
    case rollbackFailed(String)
}

public struct DistributedHCRead: Equatable, Sendable {
    public let input: [Float]
    public let normalized: [Float]

    public init(input: [Float], normalized: [Float]) {
        self.input = input
        self.normalized = normalized
    }
}

public struct DistributedQSAObservation: Equatable, Sendable {
    public let scores: [Float]
    public let selections: [Int]

    public init(scores: [Float], selections: [Int]) {
        self.scores = scores
        self.selections = selections
    }
}

public struct DistributedPLEObservation: Equatable, Sendable {
    public let rowIDs: [Int]

    public init(rowIDs: [Int]) {
        self.rowIDs = rowIDs
    }
}

public struct DistributedLayerObservation: Equatable, Sendable {
    public let layerEntry: [Float16]
    public let attentionHCReadInput: [Float]
    public let attentionOutput: [Float]
    public let attentionResidual: [Float16]
    public let mlpHCReadInput: [Float]
    public let mlpOutput: [Float]
    public let finalResidual: [Float16]
    public let routes: [UnshardedRoute]
    public let routerLogits: [Float]
    public let qsa: DistributedQSAObservation?
    public let routedActivations: [Float16]?

    public init(
        layerEntry: [Float16], attentionHCReadInput: [Float], attentionOutput: [Float],
        attentionResidual: [Float16], mlpHCReadInput: [Float], mlpOutput: [Float],
        finalResidual: [Float16], routes: [UnshardedRoute], routerLogits: [Float],
        qsa: DistributedQSAObservation?, routedActivations: [Float16]? = nil
    ) {
        self.layerEntry = layerEntry
        self.attentionHCReadInput = attentionHCReadInput
        self.attentionOutput = attentionOutput
        self.attentionResidual = attentionResidual
        self.mlpHCReadInput = mlpHCReadInput
        self.mlpOutput = mlpOutput
        self.finalResidual = finalResidual
        self.routes = routes
        self.routerLogits = routerLogits
        self.qsa = qsa
        self.routedActivations = routedActivations
    }
}

public struct DistributedRoutedSlice: Equatable, Sendable {
    public let route: UnshardedRoute
    public let cache: CacheLookupResult
    public let slice: ExpertSlice

    public init(route: UnshardedRoute, cache: CacheLookupResult, slice: ExpertSlice) {
        self.route = route
        self.cache = cache
        self.slice = slice
    }
}

public struct DistributedLayerResult: Equatable, Sendable {
    public let residual: [Float16]
    public let attentionOutput: [Float]
    public let moeOutput: [Float]
    public let routes: [UnshardedRoute]
    public let trace: [DistributedLayerTraceEntry]
    public let observation: DistributedLayerObservation?

    public init(
        residual: [Float16], attentionOutput: [Float], moeOutput: [Float],
        routes: [UnshardedRoute], trace: [DistributedLayerTraceEntry],
        observation: DistributedLayerObservation? = nil
    ) {
        self.residual = residual
        self.attentionOutput = attentionOutput
        self.moeOutput = moeOutput
        self.routes = routes
        self.trace = trace
        self.observation = observation
    }
}

public protocol DistributedFP32AllReducing {
    func allReduceFP32(
        _ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase
    ) throws
    func allReduceFP32Buffer(
        inPlace ptr: UnsafeMutablePointer<Float>, count: Int,
        layer: UInt8, phase: DistributedReductionPhase
    ) throws
}

extension DistributedFP32AllReducing {
    public func allReduceFP32Buffer(
        inPlace ptr: UnsafeMutablePointer<Float>, count: Int,
        layer: UInt8, phase: DistributedReductionPhase
    ) throws {
        var copy = Array(UnsafeBufferPointer(start: ptr, count: count))
        try allReduceFP32(&copy, layer: layer, phase: phase)
        for i in 0..<count { ptr[i] = copy[i] }
    }
}

extension BidirectionalRingTransport: DistributedFP32AllReducing {
    public func allReduceFP32(
        _ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase
    ) throws {
        try values.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            try allReduceFP32(inPlace: base, count: buffer.count, layer: layer)
        }
    }

    public func allReduceFP32Buffer(
        inPlace ptr: UnsafeMutablePointer<Float>, count: Int,
        layer: UInt8, phase: DistributedReductionPhase
    ) throws {
        try allReduceFP32(inPlace: ptr, count: count, layer: layer)
    }
}

public protocol DistributedRoutedActivationAllGathering {
    func allGatherRoutedActivationsFP16(_ local: [Float16], layer: UInt8) throws -> [Float16]
}

extension BidirectionalRingTransport: DistributedRoutedActivationAllGathering {
    public func allGatherRoutedActivationsFP16(_ local: [Float16], layer: UInt8) throws -> [Float16] {
        let rankValueCount = DistributedLayerExecutor.topK * 192
        guard local.count == rankValueCount else {
            throw DistributedLayerError.invalidShape(
                step: .routedActivationObservation, expected: rankValueCount, actual: local.count
            )
        }
        var output = [Float16](repeating: 0, count: local.count * 4)
        try local.withUnsafeBytes { source in
            try output.withUnsafeMutableBytes { destination in
                try allGather(
                    local: source.baseAddress!, output: destination.baseAddress!,
                    chunkBytes: source.count, layer: layer
                )
            }
        }
        return output
    }
}

public protocol DistributedQSAObserving {
    var lastQSAObservation: DistributedQSAObservation? { get }
}

public protocol DistributedRoutedActivationObserving {
    func localRoutedActivationsFP16(slices: [DistributedRoutedSlice]) throws -> [Float16]
}

public protocol DistributedLayerBackend {
    func hcRead(
        layer: Int, phase: DistributedHCPhase, residual: [Float16]
    ) throws -> DistributedHCRead
    func localGDN(layer: Int, position: Int, input: [Float]) throws -> [Float]
    func localQSA(layer: Int, position: Int, input: [Float]) throws -> [Float]
    func hcWrite(
        layer: Int, phase: DistributedHCPhase, residual: [Float16],
        normalized: [Float], blockOutput: [Float]
    ) throws -> [Float16]
    func routerLogits(layer: Int, input: [Float]) throws -> [Float]
    func loadExpertSlices(_ slices: [DistributedRoutedSlice]) throws
    func routedQ4Partial(
        layer: Int, input: [Float], slices: [DistributedRoutedSlice]
    ) throws -> [Float]
    func sharedPartial(layer: Int, input: [Float], slice: ExpertSlice) throws -> [Float]
    func commitExpertSlices()
    func rollbackExpertSlices()
    func captureFullState() throws -> Data
    func validateFullState(_ data: Data) throws
    func restoreFullState(from data: Data) throws
}

extension DistributedLayerBackend {
    public func commitExpertSlices() {}
    public func rollbackExpertSlices() {}
}

private struct DistributedLayerExecutorState: Codable {
    let backendState: Data?
    let cacheState: SynchronizedGlobalExpertCacheState
    let lastTrace: [DistributedLayerTraceEntry]
}

public final class DistributedLayerExecutor {
    public static let hiddenDim = 2560
    public static let hcStreams = 4
    public static let expertCount = 512
    public static let topK = 10

    public let rank: Rank
    public let cache: SynchronizedGlobalExpertCache
    public private(set) var lastTrace: [DistributedLayerTraceEntry] = []

    private let backend: any DistributedLayerBackend
    private let allReduce: any DistributedFP32AllReducing
    private let layout = SlicedExpertLayout()
    private let prefetcher = PredictivePrefetcher()
    /// Predictive expert prefetch depth (Phase B1). Zero preserves the
    /// measurement-qualified demand-only profile; positive values are an
    /// opt-in experiment and must be validated by paired A/B.
    private let prefetchMax: Int =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_PREFETCH_MAX"] ?? "0") ?? 0)
    public var prefetchDepth: Int { prefetchMax }
    public var prefetchPredictions: Int { prefetcher.prefetchesIssued }
    private let observeRoutedActivations: Bool
    public var isObservingRoutedActivations: Bool { observeRoutedActivations }
    /// Decode-only accumulated time per layer step (host-side attribution:
    /// cache resolve, router, HC writes, ring phases).
    private var accumulatedStepNanoseconds: [DistributedLayerStep: UInt64] = [:]
    private(set) var cacheHitTotal: UInt64 = 0
    private(set) var cacheMissTotal: UInt64 = 0
    private(set) var cacheMissBytesTotal: UInt64 = 0

    public func resetStepDurations() {
        accumulatedStepNanoseconds.removeAll(keepingCapacity: true)
        cacheHitTotal = 0
        cacheMissTotal = 0
        cacheMissBytesTotal = 0
    }

    public var cacheTelemetry: (hits: UInt64, misses: UInt64, missBytes: UInt64) {
        (cacheHitTotal, cacheMissTotal, cacheMissBytesTotal)
    }

    public func stepDurationSnapshot() -> [String: Double] {
        Dictionary(uniqueKeysWithValues: accumulatedStepNanoseconds.map {
            ($0.key.rawValue, Double($0.value) / 1_000_000_000.0)
        })
    }

    public init(
        rank: Rank,
        backend: any DistributedLayerBackend,
        allReduce: any DistributedFP32AllReducing,
        cache: SynchronizedGlobalExpertCache,
        observeRoutedActivations: Bool = false
    ) {
        self.rank = rank
        self.backend = backend
        self.allReduce = allReduce
        self.cache = cache
        self.observeRoutedActivations = observeRoutedActivations
    }

    public convenience init(
        rank: Rank,
        backend: any DistributedLayerBackend,
        allReduce: any DistributedFP32AllReducing,
        cacheCapacity: Int,
        observeRoutedActivations: Bool = false
    ) {
        self.init(
            rank: rank, backend: backend, allReduce: allReduce,
            cache: SynchronizedGlobalExpertCache(capacity: cacheCapacity),
            observeRoutedActivations: observeRoutedActivations
        )
    }

    public func execute(
        layer: Int,
        position: Int,
        kind: Qwen38Geometry.LayerKind,
        residual: [Float16]
    ) throws -> DistributedLayerResult {
        guard layer >= 0 && layer < Int(SlicedExpertLayout.layerCount) else {
            throw DistributedLayerError.invalidLayer(layer)
        }
        guard position >= 0 else { throw DistributedLayerError.invalidPosition(position) }
        let layerID = UInt8(layer)
        var trace: [DistributedLayerTraceEntry] = []
        var cacheReservation: CacheReservation?
        var cacheCommitted = false
        defer {
            lastTrace = trace
            if let cacheReservation, !cacheCommitted {
                cache.rollback(cacheReservation)
                backend.rollbackExpertSlices()
            }
        }

        let attentionRead: DistributedHCRead
        var qsaObservation: DistributedQSAObservation?
        let localAttention: [Float]
        if let concrete = backend as? DistributedBackend {
            let step: DistributedLayerStep = kind == .gdn ? .gdn : .qsa
            let fused = try perform(step, trace: &trace) {
                try requireShape(residual, Self.hcStreams * Self.hiddenDim, step: .attentionHCRead)
                let res = kind == .gdn
                    ? try concrete.hcReadAndGDN(layer: layer, position: position, residual: residual)
                    : try concrete.hcReadAndQSA(layer: layer, position: position, residual: residual)
                try requireHCRead(res.read, step: .attentionHCRead)
                try requireBlock(res.localOutput, step: step)
                return res
            }
            attentionRead = fused.read
            localAttention = fused.localOutput
            if kind == .qsa {
                qsaObservation = concrete.lastQSAObservation
            }
        } else {
            attentionRead = try perform(.attentionHCRead, trace: &trace) {
                try requireShape(residual, Self.hcStreams * Self.hiddenDim, step: .attentionHCRead)
                let read = try backend.hcRead(layer: layer, phase: .attention, residual: residual)
                try requireHCRead(read, step: .attentionHCRead)
                return read
            }
            localAttention = try perform(kind == .gdn ? .gdn : .qsa, trace: &trace) {
                let output = switch kind {
                case .gdn:
                    try backend.localGDN(layer: layer, position: position, input: attentionRead.input)
                case .qsa:
                    try backend.localQSA(layer: layer, position: position, input: attentionRead.input)
                }
                try requireBlock(output, step: kind == .gdn ? .gdn : .qsa)
                return output
            }
            if kind == .qsa {
                qsaObservation = (backend as? DistributedQSAObserving)?.lastQSAObservation
            }
        }
        let attentionOutput = try reduce(
            localAttention, layer: layerID, phase: .attention, trace: &trace
        )
        let attentionResidual: [Float16]
        let mlpRead: DistributedHCRead
        var routerLogits: [Float] = []
        let routes: [UnshardedRoute]
        if let concrete = backend as? DistributedBackend {
            let fused = try perform(.routerTop10, trace: &trace) {
                let res = try concrete.hcWriteReadRouter(
                    layer: layer, residual: residual,
                    attnNormalized: attentionRead.normalized, attnBlockOutput: attentionOutput
                )
                try requireShape(res.attentionResidual, Self.hcStreams * Self.hiddenDim, step: .attentionHCWrite)
                guard res.attentionResidual.allSatisfy(\.isFinite) else {
                    throw DistributedLayerError.nonFiniteOutput(.attentionHCWrite)
                }
                try requireHCRead(res.mlpRead, step: .mlpHCRead)
                try requireShape(res.routerLogits, Self.expertCount, step: .routerTop10)
                let r = try UnshardedMath.route(logits: res.routerLogits, topK: Self.topK)
                guard r.count == Self.topK else {
                    throw DistributedLayerError.invalidRouteCount(r.count)
                }
                return (res.attentionResidual, res.mlpRead, res.routerLogits, r)
            }
            attentionResidual = fused.0
            mlpRead = fused.1
            routerLogits = fused.2
            routes = fused.3
        } else {
            attentionResidual = try perform(.attentionHCWrite, trace: &trace) {
                let output = try backend.hcWrite(
                    layer: layer, phase: .attention, residual: residual,
                    normalized: attentionRead.normalized, blockOutput: attentionOutput
                )
                try requireShape(output, Self.hcStreams * Self.hiddenDim, step: .attentionHCWrite)
                guard output.allSatisfy(\.isFinite) else {
                    throw DistributedLayerError.nonFiniteOutput(.attentionHCWrite)
                }
                return output
            }

            mlpRead = try perform(.mlpHCRead, trace: &trace) {
                let read = try backend.hcRead(layer: layer, phase: .mlp, residual: attentionResidual)
                try requireHCRead(read, step: .mlpHCRead)
                return read
            }
            routes = try perform(.routerTop10, trace: &trace) {
                let logits = try backend.routerLogits(layer: layer, input: mlpRead.input)
                try requireShape(logits, Self.expertCount, step: .routerTop10)
                routerLogits = logits
                let routes = try UnshardedMath.route(logits: logits, topK: Self.topK)
                guard routes.count == Self.topK else {
                    throw DistributedLayerError.invalidRouteCount(routes.count)
                }
                return routes
            }
        }
        let (reservation, routedSlices) = try perform(.cacheResolve, trace: &trace) {
            let plan = try RoutePlan(layer: layerID, expertIDs: routes.map { UInt16($0.expertID) })
            let reservation = cache.reserve(plan: plan)
            cacheReservation = reservation
            let slices = try zip(routes, reservation.lookups).map { route, lookup in
                DistributedRoutedSlice(
                    route: route, cache: lookup,
                    slice: try layout.routedSlice(layer: layerID, expert: UInt16(route.expertID), rank: rank)
                )
            }
            return (reservation, slices)
        }
        let cacheHits = routedSlices.reduce(0) { $0 + ($1.cache.isHit ? 1 : 0) }
        cacheHitTotal &+= UInt64(cacheHits)
        cacheMissTotal &+= UInt64(routedSlices.count - cacheHits)
        for slice in routedSlices where !slice.cache.isHit {
            let channels = Int(slice.slice.channelCount)
            let raw = channels * 2 * (Self.hiddenDim / 64) * 36 + Self.hiddenDim * (channels / 64) * 36
            cacheMissBytesTotal &+= UInt64((raw + 16_383) / 16_384 * 16_384)
        }
        trace[trace.count - 1].cacheHits = cacheHits
        trace[trace.count - 1].cacheMisses = routedSlices.count - cacheHits
        let misses = routedSlices.filter { !$0.cache.isHit }
        let pendingSharedCB: MTLCommandBuffer?
        if !misses.isEmpty, let concrete = backend as? DistributedBackend, !observeRoutedActivations {
            pendingSharedCB = try concrete.beginSharedPartial(
                layer: layer, input: mlpRead.input,
                sharedSlice: try layout.sharedSlice(layer: layerID, rank: rank)
            )
        } else {
            pendingSharedCB = nil
        }
        try perform(.cacheLoad, trace: &trace) {
            if !misses.isEmpty { try backend.loadExpertSlices(misses) }
        }
        if let concrete = backend as? DistributedBackend {
            let predicted = prefetcher.recordAndPredictNext(
                layer: layer, routedExperts: routes.map(\.expertID), maxPrefetch: prefetchMax
            )
            concrete.prefetchExpertKeys(predicted)
        }
        var moePartial: [Float]
        let routedActivations: [Float16]?
        if let concrete = backend as? DistributedBackend, !observeRoutedActivations {
            moePartial = try perform(.routedQ4Partial, trace: &trace) {
                let output: [Float]
                if let pending = pendingSharedCB {
                    output = try concrete.finishRoutedWithPendingShared(
                        layer: layer, slices: routedSlices, pendingShared: pending
                    )
                } else {
                    output = try concrete.routedAndSharedPartial(
                        layer: layer, input: mlpRead.input, slices: routedSlices,
                        sharedSlice: try layout.sharedSlice(layer: layerID, rank: rank)
                    )
                }
                try requireBlock(output, step: .routedQ4Partial)
                return output
            }
            routedActivations = nil
        } else {
            moePartial = try perform(.routedQ4Partial, trace: &trace) {
                let output = try backend.routedQ4Partial(layer: layer, input: mlpRead.input, slices: routedSlices)
                try requireBlock(output, step: .routedQ4Partial)
                return output
            }
            routedActivations = try observeRoutedActivations
                ? perform(.routedActivationObservation, trace: &trace) {
                    try routedActivationObservation(layer: layerID, slices: routedSlices)
                }
                : nil
            let shared = try perform(.sharedPartial, trace: &trace) {
                let output = try backend.sharedPartial(
                    layer: layer, input: mlpRead.input,
                    slice: try layout.sharedSlice(layer: layerID, rank: rank)
                )
                try requireBlock(output, step: .sharedPartial)
                return output
            }
            for column in 0..<Self.hiddenDim {
                moePartial[column] += shared[column]
            }
        }
        let moeOutput = try reduce(moePartial, layer: layerID, phase: .moe, trace: &trace)
        let finalResidual = try perform(.mlpHCWrite, trace: &trace) {
            let output = try backend.hcWrite(
                layer: layer, phase: .mlp, residual: attentionResidual,
                normalized: mlpRead.normalized, blockOutput: moeOutput
            )
            try requireShape(output, Self.hcStreams * Self.hiddenDim, step: .mlpHCWrite)
            guard output.allSatisfy(\.isFinite) else {
                throw DistributedLayerError.nonFiniteOutput(.mlpHCWrite)
            }
            return output
        }
        backend.commitExpertSlices()
        cache.commit(reservation)
        cacheCommitted = true
        return DistributedLayerResult(
            residual: finalResidual, attentionOutput: attentionOutput,
            moeOutput: moeOutput, routes: routes, trace: trace,
            observation: DistributedLayerObservation(
                layerEntry: residual,
                attentionHCReadInput: attentionRead.input,
                attentionOutput: attentionOutput,
                attentionResidual: attentionResidual,
                mlpHCReadInput: mlpRead.input,
                mlpOutput: moeOutput,
                finalResidual: finalResidual,
                routes: routes,
                routerLogits: routerLogits,
                qsa: qsaObservation,
                routedActivations: routedActivations
            )
        )
    }

    public func executeDecodeGPUBuffer(
        layer: Int,
        position: Int,
        kind: Qwen38Geometry.LayerKind,
        pendingMLPWriteLayer: Int?,
        pendingMOEBuf: MTLBuffer?
    ) throws -> MTLBuffer {
        guard layer >= 0 && layer < Int(SlicedExpertLayout.layerCount) else {
            throw DistributedLayerError.invalidLayer(layer)
        }
        guard position >= 0 else { throw DistributedLayerError.invalidPosition(position) }
        guard let concrete = backend as? DistributedBackend else {
            throw DistributedLayerError.observationUnsupported(.gdn)
        }
        let layerID = UInt8(layer)
        var trace: [DistributedLayerTraceEntry] = []
        trace.reserveCapacity(7)
        var cacheReservation: CacheReservation?
        var cacheCommitted = false
        defer {
            lastTrace = trace
            if let cacheReservation, !cacheCommitted {
                cache.rollback(cacheReservation)
                backend.rollbackExpertSlices()
            }
        }
        let attnStep: DistributedLayerStep = kind == .gdn ? .gdn : .qsa
        let attnBuf = try perform(attnStep, trace: &trace) {
            kind == .gdn
                ? try concrete.hcReadAndGDNGPUBuffer(
                    layer: layer, position: position,
                    pendingMLPWriteLayer: pendingMLPWriteLayer, pendingMOEBuf: pendingMOEBuf
                )
                : try concrete.hcReadAndQSAGPUBuffer(
                    layer: layer, position: position,
                    pendingMLPWriteLayer: pendingMLPWriteLayer, pendingMOEBuf: pendingMOEBuf
                )
        }
        try reduceBufferInPlace(attnBuf, count: Self.hiddenDim, layer: layerID, phase: .attention, trace: &trace)
        let routes = try perform(.routerTop10, trace: &trace) {
            let r = try concrete.hcWriteReadRouterRoutesGPU(
                layer: layer, attnOutBuf: attnBuf, topK: Self.topK
            )
            guard r.count == Self.topK else { throw DistributedLayerError.invalidRouteCount(r.count) }
            return r
        }
        let (reservation, routedSlices) = try perform(.cacheResolve, trace: &trace) {
            let plan = try RoutePlan(layer: layerID, expertIDs: routes.map { UInt16($0.expertID) })
            let reservation = cache.reserve(plan: plan)
            cacheReservation = reservation
            let slices = try zip(routes, reservation.lookups).map { route, lookup in
                DistributedRoutedSlice(
                    route: route, cache: lookup,
                    slice: try layout.routedSlice(layer: layerID, expert: UInt16(route.expertID), rank: rank)
                )
            }
            return (reservation, slices)
        }
        var cacheHits = 0
        for s in routedSlices {
            if s.cache.isHit {
                cacheHits += 1
            } else {
                let channels = Int(s.slice.channelCount)
                let raw = channels * 2 * (Self.hiddenDim / 64) * 36 + Self.hiddenDim * (channels / 64) * 36
                cacheMissBytesTotal &+= UInt64((raw + 16_383) / 16_384 * 16_384)
            }
        }
        cacheHitTotal &+= UInt64(cacheHits)
        let missCount = routedSlices.count - cacheHits
        cacheMissTotal &+= UInt64(missCount)
        trace[trace.count - 1].cacheHits = cacheHits
        trace[trace.count - 1].cacheMisses = missCount
        let sharedSlice = try layout.sharedSlice(layer: layerID, rank: rank)
        if prefetchMax > 0 {
            let predicted = prefetcher.recordAndPredictNext(
                layer: layer, routedExperts: routes.map(\.expertID), maxPrefetch: prefetchMax
            )
            concrete.prefetchExpertKeys(predicted)
        }
        let moeBuf: MTLBuffer
        if missCount > 0 {
            moeBuf = try perform(.cacheLoad, trace: &trace) {
                try concrete.executeDecodeMoEWithAsyncMissesGPUBuffer(
                    layer: layer, slices: routedSlices, sharedSlice: sharedSlice
                )
            }
        } else {
            moeBuf = try perform(.routedQ4Partial, trace: &trace) {
                try concrete.routedAndSharedPartialGPUBuffer(
                    layer: layer, slices: routedSlices, sharedSlice: sharedSlice
                )
            }
        }
        try reduceBufferInPlace(moeBuf, count: Self.hiddenDim, layer: layerID, phase: .moe, trace: &trace)
        backend.commitExpertSlices()
        cache.commit(reservation)
        cacheCommitted = true
        return moeBuf
    }

    public func executeDecodeGPU(
        layer: Int,
        position: Int,
        kind: Qwen38Geometry.LayerKind,
        pendingMLPWriteLayer: Int?,
        pendingMOEOutput: [Float]?
    ) throws -> [Float] {
        guard layer >= 0 && layer < Int(SlicedExpertLayout.layerCount) else {
            throw DistributedLayerError.invalidLayer(layer)
        }
        guard position >= 0 else { throw DistributedLayerError.invalidPosition(position) }
        guard let concrete = backend as? DistributedBackend else {
            throw DistributedLayerError.observationUnsupported(.gdn)
        }
        let layerID = UInt8(layer)
        var trace: [DistributedLayerTraceEntry] = []
        var cacheReservation: CacheReservation?
        var cacheCommitted = false
        defer {
            lastTrace = trace
            if let cacheReservation, !cacheCommitted {
                cache.rollback(cacheReservation)
                backend.rollbackExpertSlices()
            }
        }
        let attnStep: DistributedLayerStep = kind == .gdn ? .gdn : .qsa
        let localAttention = try perform(attnStep, trace: &trace) {
            kind == .gdn
                ? try concrete.hcReadAndGDNGPU(
                    layer: layer, position: position,
                    pendingMLPWriteLayer: pendingMLPWriteLayer, pendingMOEOutput: pendingMOEOutput
                )
                : try concrete.hcReadAndQSAGPU(
                    layer: layer, position: position,
                    pendingMLPWriteLayer: pendingMLPWriteLayer, pendingMOEOutput: pendingMOEOutput
                )
        }
        let attentionOutput = try reduce(localAttention, layer: layerID, phase: .attention, trace: &trace)
        let routes = try perform(.routerTop10, trace: &trace) {
            let logits = try concrete.hcWriteReadRouterGPU(layer: layer, attnBlockOutput: attentionOutput)
            let r = try UnshardedMath.route(logits: logits, topK: Self.topK)
            guard r.count == Self.topK else { throw DistributedLayerError.invalidRouteCount(r.count) }
            return r
        }
        let (reservation, routedSlices) = try perform(.cacheResolve, trace: &trace) {
            let plan = try RoutePlan(layer: layerID, expertIDs: routes.map { UInt16($0.expertID) })
            let reservation = cache.reserve(plan: plan)
            cacheReservation = reservation
            let slices = try zip(routes, reservation.lookups).map { route, lookup in
                DistributedRoutedSlice(
                    route: route, cache: lookup,
                    slice: try layout.routedSlice(layer: layerID, expert: UInt16(route.expertID), rank: rank)
                )
            }
            return (reservation, slices)
        }
        let cacheHits = routedSlices.reduce(0) { $0 + ($1.cache.isHit ? 1 : 0) }
        cacheHitTotal &+= UInt64(cacheHits)
        cacheMissTotal &+= UInt64(routedSlices.count - cacheHits)
        for slice in routedSlices where !slice.cache.isHit {
            let channels = Int(slice.slice.channelCount)
            let raw = channels * 2 * (Self.hiddenDim / 64) * 36 + Self.hiddenDim * (channels / 64) * 36
            cacheMissBytesTotal &+= UInt64((raw + 16_383) / 16_384 * 16_384)
        }
        trace[trace.count - 1].cacheHits = cacheHits
        trace[trace.count - 1].cacheMisses = routedSlices.count - cacheHits
        let misses = routedSlices.filter { !$0.cache.isHit }
        let sharedSlice = try layout.sharedSlice(layer: layerID, rank: rank)
        let pendingSharedCB: MTLCommandBuffer?
        if !misses.isEmpty {
            pendingSharedCB = try concrete.beginSharedPartialGPU(layer: layer, sharedSlice: sharedSlice)
        } else {
            pendingSharedCB = nil
        }
        try perform(.cacheLoad, trace: &trace) {
            if !misses.isEmpty { try backend.loadExpertSlices(misses) }
        }
        if prefetchMax > 0 {
            let predicted = prefetcher.recordAndPredictNext(
                layer: layer, routedExperts: routes.map(\.expertID), maxPrefetch: prefetchMax
            )
            concrete.prefetchExpertKeys(predicted)
        }
        let moePartial = try perform(.routedQ4Partial, trace: &trace) {
            if let pending = pendingSharedCB {
                return try concrete.finishRoutedWithPendingSharedGPU(
                    layer: layer, slices: routedSlices, pendingShared: pending
                )
            } else {
                return try concrete.routedAndSharedPartialGPU(
                    layer: layer, slices: routedSlices, sharedSlice: sharedSlice
                )
            }
        }
        let moeOutput = try reduce(moePartial, layer: layerID, phase: .moe, trace: &trace)
        backend.commitExpertSlices()
        cache.commit(reservation)
        cacheCommitted = true
        return moeOutput
    }

    public func checkpointDescriptor() throws -> DistributedCheckpointDescriptor {
        DistributedCheckpointDescriptor(rank: rank.rawValue, cacheCapacity: cache.capacity)
    }

    public func abort() throws {
        guard let transport = allReduce as? DistributedAborting else { return }
        try transport.abortDistributed()
    }

    public func captureFullState() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(DistributedLayerExecutorState(
            backendState: try backend.captureFullState(),
            cacheState: cache.captureFullState(),
            lastTrace: lastTrace
        ))
    }

    public func validateFullState(_ data: Data) throws {
        let saved = try JSONDecoder().decode(DistributedLayerExecutorState.self, from: data)
        guard let backendState = saved.backendState else {
            throw DistributedLayerError.invalidCheckpoint
        }
        try backend.validateFullState(backendState)
        try cache.validateFullState(saved.cacheState)
    }

    public func captureCheckpointState() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(DistributedLayerExecutorState(
            backendState: nil, cacheState: cache.captureFullState(), lastTrace: lastTrace
        ))
    }

    public func validateCheckpointState(_ data: Data) throws {
        let saved = try JSONDecoder().decode(DistributedLayerExecutorState.self, from: data)
        guard saved.backendState == nil else { throw DistributedLayerError.invalidCheckpoint }
        try cache.validateFullState(saved.cacheState)
    }

    public func restoreCheckpointState(from data: Data) throws {
        try validateCheckpointState(data)
        let saved = try JSONDecoder().decode(DistributedLayerExecutorState.self, from: data)
        let savedCacheState = cache.captureFullState()
        do {
            try cache.restoreFullState(from: saved.cacheState)
        } catch {
            try cache.restoreFullState(from: savedCacheState)
            throw error
        }
        lastTrace = saved.lastTrace
    }

    public func restoreFullState(from data: Data) throws {
        try validateFullState(data)
        let saved = try JSONDecoder().decode(DistributedLayerExecutorState.self, from: data)
        guard let backendState = saved.backendState else {
            throw DistributedLayerError.invalidCheckpoint
        }
        let savedBackendState = try backend.captureFullState()
        let savedCacheState = cache.captureFullState()
        do {
            try backend.restoreFullState(from: backendState)
            try cache.restoreFullState(from: saved.cacheState)
        } catch {
            var rollbackErrors: [String] = []
            do { try backend.restoreFullState(from: savedBackendState) } catch {
                rollbackErrors.append("backend=\(error)")
            }
            do { try cache.restoreFullState(from: savedCacheState) } catch {
                rollbackErrors.append("cache=\(error)")
            }
            guard rollbackErrors.isEmpty else {
                throw DistributedLayerError.rollbackFailed(
                    "original=\(error); rollback=\(rollbackErrors.joined(separator: "; "))"
                )
            }
            throw error
        }
        lastTrace = saved.lastTrace
    }

    private func routedActivationObservation(
        layer: UInt8, slices: [DistributedRoutedSlice]
    ) throws -> [Float16] {
        guard let observing = backend as? DistributedRoutedActivationObserving,
              let gathering = allReduce as? DistributedRoutedActivationAllGathering
        else { throw DistributedLayerError.observationUnsupported(.routedActivationObservation) }
        let local = try observing.localRoutedActivationsFP16(slices: slices)
        let localValueCount = slices.reduce(0) { $0 + Int($1.slice.channelCount) }
        try requireShape(local, localValueCount, step: .routedActivationObservation)

        let sliceStride = 192
        let rankValueCount = Self.topK * sliceStride
        var padded = [Float16](repeating: 0, count: rankValueCount)
        var localOffset = 0
        for (routeSlot, routed) in slices.enumerated() {
            let count = Int(routed.slice.channelCount)
            let destination = routeSlot * sliceStride
            padded.replaceSubrange(
                destination..<(destination + count),
                with: local[localOffset..<(localOffset + count)]
            )
            localOffset += count
        }
        let gathered = try gathering.allGatherRoutedActivationsFP16(padded, layer: layer)
        try requireShape(gathered, 4 * rankValueCount, step: .routedActivationObservation)

        let intermediateWidth = Int(SlicedExpertLayout.intermediateWidth)
        var output = [Float16](repeating: 0, count: Self.topK * intermediateWidth)
        for (routeSlot, routed) in slices.enumerated() {
            for sourceRank in UInt8(0)..<4 {
                let slice = try layout.routedSlice(
                    layer: layer, expert: UInt16(routed.route.expertID), rank: Rank(rawValue: sourceRank)!
                )
                let count = Int(slice.channelCount)
                let source = Int(sourceRank) * rankValueCount + routeSlot * sliceStride
                let destination = routeSlot * intermediateWidth + Int(slice.channelStart)
                output.replaceSubrange(
                    destination..<(destination + count),
                    with: gathered[source..<(source + count)]
                )
            }
        }
        return output
    }

    private func reduceBufferInPlace(
        _ buffer: MTLBuffer, count: Int, layer: UInt8,
        phase: DistributedReductionPhase,
        trace: inout [DistributedLayerTraceEntry]
    ) throws {
        let step: DistributedLayerStep = phase == .attention ? .attentionAllReduce : .moeAllReduce
        try perform(step, trace: &trace) {
            let ptr = buffer.contents().assumingMemoryBound(to: Float.self)
            try allReduce.allReduceFP32Buffer(inPlace: ptr, count: count, layer: layer, phase: phase)
            for i in 0..<count where !ptr[i].isFinite {
                throw DistributedLayerError.nonFiniteOutput(step)
            }
        }
    }

    private func reduce(
        _ local: [Float], layer: UInt8,
        phase: DistributedReductionPhase,
        trace: inout [DistributedLayerTraceEntry]
    ) throws -> [Float] {
        let step: DistributedLayerStep = phase == .attention ? .attentionAllReduce : .moeAllReduce
        return try perform(step, trace: &trace) {
            var output = local
            try allReduce.allReduceFP32(&output, layer: layer, phase: phase)
            try requireBlock(output, step: step)
            return output
        }
    }

    private func perform<T>(
        _ step: DistributedLayerStep,
        trace: inout [DistributedLayerTraceEntry],
        operation: () throws -> T
    ) throws -> T {
        let start = DispatchTime.now().uptimeNanoseconds
        do {
            let value = try operation()
            let duration = DispatchTime.now().uptimeNanoseconds &- start
            accumulatedStepNanoseconds[step, default: 0] &+= duration
            let entry = DistributedLayerTraceEntry(
                step: step, outcome: .succeeded, durationNanoseconds: duration
            )
            trace.append(entry)
            return value
        } catch {
            let duration = DispatchTime.now().uptimeNanoseconds &- start
            accumulatedStepNanoseconds[step, default: 0] &+= duration
            trace.append(DistributedLayerTraceEntry(
                step: step, outcome: .failed, durationNanoseconds: duration,
                failure: String(describing: error)
            ))
            if let distributed = error as? DistributedLayerError { throw distributed }
            throw DistributedLayerError.stageFailed(step, String(describing: error))
        }
    }

    private func requireHCRead(_ read: DistributedHCRead, step: DistributedLayerStep) throws {
        try requireShape(read.input, Self.hiddenDim, step: step)
        try requireShape(read.normalized, Self.hcStreams * Self.hiddenDim, step: step)
        guard read.input.allSatisfy(\.isFinite), read.normalized.allSatisfy(\.isFinite) else {
            throw DistributedLayerError.nonFiniteOutput(step)
        }
    }

    private func requireBlock(_ output: [Float], step: DistributedLayerStep) throws {
        try requireShape(output, Self.hiddenDim, step: step)
        guard output.allSatisfy(\.isFinite) else {
            throw DistributedLayerError.nonFiniteOutput(step)
        }
    }

    private func requireShape<T>(
        _ values: [T], _ expected: Int, step: DistributedLayerStep
    ) throws {
        guard values.count == expected else {
            throw DistributedLayerError.invalidShape(step: step, expected: expected, actual: values.count)
        }
    }
}
