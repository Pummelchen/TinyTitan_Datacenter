import Foundation
import Dispatch
import Metal
import Core
import Package
import MetalBackend
import Transport

/// Carries one token-group MoE job to a background GPU worker. The worker
/// only touches the backend/cache/prefetcher; the main thread's ANE caller
/// does not issue GPU work while it runs.
private final class GroupMOETask: @unchecked Sendable {
    let semaphore = DispatchSemaphore(value: 0)
    private let body: () throws -> [Float]
    var result: Result<[Float], Error>?
    var startedAt: UInt64 = 0
    var endedAt: UInt64 = 0

    init(body: @escaping () throws -> [Float]) {
        self.body = body
    }

    func run() {
        startedAt = DispatchTime.now().uptimeNanoseconds
        result = Result { try body() }
        endedAt = DispatchTime.now().uptimeNanoseconds
        semaphore.signal()
    }
}

private final class GroupHCDownTask: @unchecked Sendable {
    let semaphore = DispatchSemaphore(value: 0)
    private let body: () throws -> DistributedBackend.FusedPrefillHCDown
    var result: Result<DistributedBackend.FusedPrefillHCDown, Error>?

    init(body: @escaping () throws -> DistributedBackend.FusedPrefillHCDown) {
        self.body = body
    }

    func run() {
        result = Result { try body() }
        semaphore.signal()
    }
}

private final class GroupGPUHCTask: @unchecked Sendable {
    let semaphore = DispatchSemaphore(value: 0)
    private let body: () throws -> DistributedBackend.FusedPrefillHCGroup
    var result: Result<DistributedBackend.FusedPrefillHCGroup, Error>?

    init(body: @escaping () throws -> DistributedBackend.FusedPrefillHCGroup) {
        self.body = body
    }

    func run() {
        result = Result { try body() }
        semaphore.signal()
    }
}

private final class GroupSharedANETask: @unchecked Sendable {
    let semaphore = DispatchSemaphore(value: 0)
    private let body: () throws -> Void
    var result: Result<Void, Error>?

    init(body: @escaping () throws -> Void) {
        self.body = body
    }

    func run() {
        result = Result { try body() }
        semaphore.signal()
    }
}

private struct TwoGroupPipelineResult {
    let attnResiduals: [[Float16]]
    let mlpReads: [DistributedHCRead]
    let flatMoE: [Float]
}

private struct PrefillMoEProfile {
    let reserveMs: Double
    let loadMs: Double
    let routedMs: Double
    let sharedMs: Double
    let unique: Int
    let hits: Int
    let l2Hits: Int
    let pfHits: Int
    let misses: Int
    let missBytes: Int
}

/// Batched multi-token distributed layer executor for Phase B2 MTP-K verification
/// and batched prefill. Amortizes TB4Net ring collectives (up to 12 tokens per 128 KiB frame)
/// and MoE Q4 expert weight reads across `B` tokens in a single 48-layer pass.
public final class DistributedBatchExecutor {
    public static let hiddenDim = DistributedLayerExecutor.hiddenDim
    public static let hcStreams = DistributedLayerExecutor.hcStreams
    public static let expertCount = DistributedLayerExecutor.expertCount
    public static let topK = DistributedLayerExecutor.topK

    public let backend: DistributedBackend
    private let allReduce: any DistributedFP32AllReducing
    let cache: SynchronizedGlobalExpertCache
    private let layout = SlicedExpertLayout()
    private let prefetcher = PredictivePrefetcher()
    private let prefillRouteRecorder: PrefillRouteRecorder?
    private let prefillRouteOracle: PrefillRouteOracle?
    private let prefillPredictionRecorder: PrefillPredictionRecorder?
    private var oracleBatchIndex = -1
    private var predictionBatchIndex = -1

    public init(
        backend: DistributedBackend,
        allReduce: any DistributedFP32AllReducing,
        cache: SynchronizedGlobalExpertCache
    ) {
        self.backend = backend
        self.allReduce = allReduce
        self.cache = cache
        self.backend.prefillLoadStatsEnabled =
            ProcessInfo.processInfo.environment["TTDD_PREFILL_MOE_PROFILE"] == "1"
        let routeRecordPath = ProcessInfo.processInfo.environment["TTDD_PREFILL_ROUTE_RECORD"]
        if let path = routeRecordPath, !path.isEmpty {
            let root = FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD", directoryHint: .isDirectory)
            self.prefillRouteRecorder = try? PrefillRouteRecorder(
                root: root, path: path, rank: backend.rank)
        } else {
            self.prefillRouteRecorder = nil
        }
        if let oraclePath = ProcessInfo.processInfo.environment["TTDD_PREFILL_ORACLE"],
            !oraclePath.isEmpty
        {
            let root = FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD", directoryHint: .isDirectory)
            self.prefillRouteOracle = try? PrefillRouteOracle(root: root, path: oraclePath)
        } else {
            self.prefillRouteOracle = nil
        }
        if let predictionPath = ProcessInfo.processInfo.environment["TTDD_PREFILL_PRED_DUMP"],
            !predictionPath.isEmpty
        {
            let root = FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD", directoryHint: .isDirectory)
            self.prefillPredictionRecorder = try? PrefillPredictionRecorder(
                root: root, path: predictionPath, rank: backend.rank)
        } else {
            self.prefillPredictionRecorder = nil
        }
    }

    /// Flush buffered prefill route records after a request has completed.
    public func flushPrefillRouteRecord() throws {
        try prefillRouteRecorder?.flush()
    }

    public func flushPrefillPredictionDump() throws {
        try prefillPredictionRecorder?.flush()
    }

    public func executeLayerBatch(
        layer: Int,
        startPosition: Int,
        kind: Qwen38Geometry.LayerKind,
        residuals: [[Float16]]
    ) throws -> [[Float16]] {
        try executeLayerBatch(
            layer: layer, startPosition: startPosition, kind: kind,
            residuals: residuals, onGDNStepComplete: nil
        )
    }

    public func executeLayerBatch(
        layer: Int,
        startPosition: Int,
        kind: Qwen38Geometry.LayerKind,
        residuals: [[Float16]],
        onGDNStepComplete: ((_ tokenIndex: Int) -> Void)?,
        onQSAStepComplete: ((_ tokenIndex: Int) -> Void)? = nil
    ) throws -> [[Float16]] {
        try autoreleasepool {
            try executeLayerBatchImpl(
                layer: layer,
                startPosition: startPosition,
                kind: kind,
                residuals: residuals,
                onGDNStepComplete: onGDNStepComplete,
                onQSAStepComplete: onQSAStepComplete
            )
        }
    }

    /// Run shared + routed MoE for one token group. This is deliberately
    /// independent of the attention/HC stages and performs no collectives, so
    /// the token-pipeline path can run it on a GPU worker while the main
    /// thread computes the ANE HC for the next token group.
    private func runMoEGroup(
        layer: Int,
        inputs: [[Float]],
        allRoutes: [[UnshardedRoute]],
        sharedSlice: ExpertSlice,
        clearPrefetch: Bool,
        sharedUseANE: Bool? = nil,
        overlapSharedANE: Bool = false,
        lookaheadKeys: [ExpertKey] = [],
        lookaheadGeneration: UInt64 = 0,
        profile: ((PrefillMoEProfile) -> Void)? = nil
    ) throws -> [Float] {
        let batchSize = inputs.count
        guard batchSize > 0, batchSize == allRoutes.count,
            batchSize <= DistributedBackend.maxBatchTokens
        else {
            throw DistributedBackendError.invalidShape("runMoEGroup batch")
        }
        if let traceLayer = ProcessInfo.processInfo.environment["TTDD_ROUTE_TRACE_LAYER"]
            .flatMap(Int.init),
            traceLayer == layer, batchSize >= 2
        {
            for (tokenIndex, routes) in allRoutes.enumerated() {
                let encoded = routes.map {
                    "\($0.expertID):\(String(format: "%.5f", $0.weight))"
                }.joined(separator: ",")
                print(
                    "[ROUTE-TRACE layer=\(layer) batch=\(batchSize) token=\(tokenIndex) routes=\(encoded)]"
                )
            }
            fflush(stdout)
        }
        if clearPrefetch {
            backend.clearPrefetchPool()
        }
        let sharedOffloadEnv = ProcessInfo.processInfo.environment["TTDD_ANE_SHARED_OFFLOAD"]
        let effectiveSharedUseANE: Bool? =
            sharedUseANE
            ?? (sharedOffloadEnv == "0" ? false : (sharedOffloadEnv == "1" ? true : nil))
        let overlapShared =
            overlapSharedANE
            && backend.anePrefillActive
            && backend.anePrefillRegistry != nil
            && (effectiveSharedUseANE ?? true)
        var sharedANETask: GroupSharedANETask?
        if overlapShared {
            try backend.prepareSharedANEScratch()
            let task = GroupSharedANETask {
                try self.backend.prepareSharedANEGateUp(layer: layer, inputs: inputs)
            }
            sharedANETask = task
            DispatchQueue.global(qos: .userInitiated).async { task.run() }
        }
        defer { sharedANETask?.semaphore.wait() }
        let pendingSharedCB =
            overlapShared
            ? nil
            : try backend.beginSharedBatchPartial(
                layer: layer, inputs: inputs, sharedSlice: sharedSlice
            )
        let profiling = profile != nil
        let reserveStart = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        var uniqueExpertIDs: [UInt16] = []
        var seenExperts: Set<UInt16> = []
        for routes in allRoutes {
            for r in routes {
                let eid = UInt16(r.expertID)
                if seenExperts.insert(eid).inserted {
                    uniqueExpertIDs.append(eid)
                }
            }
        }
        let batchPlan = try RoutePlan(layer: UInt8(layer), expertIDs: uniqueExpertIDs)
        let usePDScopePrefillBypass =
            ProcessInfo.processInfo.environment["TTDD_PDSCOPE_PREFILL_BYPASS"] != "0"
        let reservation =
            usePDScopePrefillBypass
            ? cache.reservePrefillTail(plan: batchPlan)
            : cache.reserve(plan: batchPlan)
        guard reservation.isAdmitted else {
            if let pending = pendingSharedCB {
                _ = try? backend.finishSharedBatchPartial(
                    batchSize: batchSize, pendingShared: pending)
            }
            throw GlobalExpertCacheError.capacityExhausted
        }
        let uniqueSlices = try zip(uniqueExpertIDs, reservation.lookups).map { eid, lookup in
            DistributedRoutedSlice(
                route: UnshardedRoute(expertID: Int(eid), weight: 1.0),
                cache: lookup,
                slice: try layout.routedSlice(layer: UInt8(layer), expert: eid, rank: backend.rank)
            )
        }
        let misses = uniqueSlices.filter { !$0.cache.isHit }
        let reserveEnd = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        backend.lookaheadStager?.cancelLayersBelow(UInt8(layer))
        if !lookaheadKeys.isEmpty {
            backend.submitLookahead(
                lookaheadKeys, generation: lookaheadGeneration, priority: 0)
        }
        if profiling { backend.resetPrefillLoadStats() }
        let loadStart = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        if !misses.isEmpty { try backend.loadExpertSlices(misses) }
        let loadEnd = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        let loadStats = profiling ? backend.prefillLoadStats : PrefillLoadStats()
        let l1Hits = profiling ? uniqueSlices.filter { $0.cache.isHit }.count : 0
        let routedStart = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        let routedOutputs = try backend.routedQ4BatchPartial(
            layer: layer,
            inputs: inputs,
            allRoutes: allRoutes,
            uniqueSlices: uniqueSlices,
            skipInputCopy: pendingSharedCB != nil
        )
        let routedEnd = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        let sharedStart = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        let sharedOutputs: [[Float]]
        if let task = sharedANETask {
            task.semaphore.wait()
            sharedANETask = nil
            guard let result = task.result else {
                throw DistributedBackendError.invalidShape("shared ANE result missing")
            }
            try result.get()
            sharedOutputs = try backend.sharedBatchPartialPrepared(
                layer: layer, inputs: inputs, sharedSlice: sharedSlice)
        } else if let pending = pendingSharedCB {
            sharedOutputs = try backend.finishSharedBatchPartial(
                batchSize: batchSize, pendingShared: pending)
        } else {
            sharedOutputs = try backend.sharedBatchPartial(
                layer: layer, inputs: inputs, sharedSlice: sharedSlice,
                useANEOverride: effectiveSharedUseANE)
        }
        var flat = [Float](repeating: 0, count: batchSize * Self.hiddenDim)
        for t in 0..<batchSize {
            let routed = routedOutputs[t]
            let shared = sharedOutputs[t]
            let base = t * Self.hiddenDim
            for i in 0..<Self.hiddenDim {
                flat[base + i] = routed[i] + shared[i]
            }
        }
        let sharedEnd = profiling ? DispatchTime.now().uptimeNanoseconds : 0
        backend.commitExpertSlices()
        cache.commit(reservation)
        if let profile {
            profile(PrefillMoEProfile(
                reserveMs: Double(reserveEnd &- reserveStart) / 1_000_000.0,
                loadMs: Double(loadEnd &- loadStart) / 1_000_000.0,
                routedMs: Double(routedEnd &- routedStart) / 1_000_000.0,
                sharedMs: Double(sharedEnd &- sharedStart) / 1_000_000.0,
                unique: uniqueExpertIDs.count,
                hits: l1Hits,
                l2Hits: loadStats.l2Hits,
                pfHits: loadStats.poolHits,
                misses: loadStats.diskReads,
                missBytes: loadStats.diskBytes
            ))
        }
        if let lastRoutes = allRoutes.last {
            let predicted = prefetcher.recordAndPredictNext(
                layer: layer, routedExperts: lastRoutes.map(\.expertID), maxPrefetch: 0
            )
            backend.prefetchExpertKeys(predicted)
        }
        return flat
    }

    /// Two-group true token pipeline. Group 0's ANE prediction overlaps group
    /// 1's GPU HC-down, and group 1's ANE prediction overlaps group 0's GPU
    /// MoE. The groups are equal-sized (batchSize == 2 * groupSize).
    private func runTwoGroupTokenPipeline(
        layer: Int,
        groupSize: Int,
        residuals: [[Float16]],
        attnNormalized: [[Float]],
        attnBlockOutputs: [[Float]],
        sharedSlice: ExpertSlice,
        profile: Bool
    ) throws -> TwoGroupPipelineResult {
        let g = groupSize
        guard g > 0, residuals.count == 2 * g,
            attnNormalized.count == 2 * g, attnBlockOutputs.count == 2 * g
        else {
            throw DistributedBackendError.invalidShape("two-group token pipeline")
        }
        let res0 = Array(residuals[0..<g])
        let res1 = Array(residuals[g..<(2 * g)])
        let norm0 = Array(attnNormalized[0..<g])
        let norm1 = Array(attnNormalized[g..<(2 * g)])
        let block0 = Array(attnBlockOutputs[0..<g])
        let block1 = Array(attnBlockOutputs[g..<(2 * g)])
        let splitMoE = ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_MOE_SPLIT"] == "1"
        var pendingDown: GroupHCDownTask?
        var pendingMoE0: GroupMOETask?
        var pendingMoE1: GroupMOETask?
        do {
            let t0 = DispatchTime.now().uptimeNanoseconds
            let down0 = try backend.beginFusedPrefillHC(
                layer: layer, residuals: res0, attnNormalized: norm0, attnBlockOutputs: block0
            )
            try backend.prepareFusedPrefillHCGroup(layer: layer, count: g)
            let down1Start = DispatchTime.now().uptimeNanoseconds
            let down1Task = GroupHCDownTask {
                try self.backend.beginFusedPrefillHC(
                    layer: layer, residuals: res1, attnNormalized: norm1, attnBlockOutputs: block1
                )
            }
            pendingDown = down1Task
            DispatchQueue.global(qos: .userInitiated).async { down1Task.run() }

            let hc0Start = DispatchTime.now().uptimeNanoseconds
            let hc0 = try backend.executePreparedFusedPrefillHCGroup(layer: layer, count: g)
            let hc0End = DispatchTime.now().uptimeNanoseconds

            var reads0: [DistributedHCRead] = []
            var inputs0: [[Float]] = []
            var routes0: [[UnshardedRoute]] = []
            reads0.reserveCapacity(g)
            inputs0.reserveCapacity(g)
            routes0.reserveCapacity(g)
            for i in 0..<g {
                reads0.append(DistributedHCRead(
                    input: hc0.mlpInputs[i], normalized: down0.normalized[i]
                ))
                inputs0.append(hc0.mlpInputs[i])
                routes0.append(try UnshardedMath.route(
                    logits: hc0.routerLogits[i], topK: Self.topK
                ))
            }

            down1Task.semaphore.wait()
            pendingDown = nil
            guard let down1Result = down1Task.result else {
                throw DistributedBackendError.invalidShape("two-group down result missing")
            }
            let down1 = try down1Result.get()
            let down1End = DispatchTime.now().uptimeNanoseconds

            if layer == 0 {
                backend.clearPrefetchPool()
            }
            var moe0: GroupMOETask?
            if splitMoE {
                let task = GroupMOETask {
                    try autoreleasepool {
                        try self.runMoEGroup(
                            layer: layer, inputs: inputs0, allRoutes: routes0,
                            sharedSlice: sharedSlice, clearPrefetch: false,
                            overlapSharedANE: ProcessInfo.processInfo.environment["TTDD_ANE_OVERLAP_SHARED"] == "1"
                        )
                    }
                }
                pendingMoE0 = task
                moe0 = task
                DispatchQueue.global(qos: .userInitiated).async { task.run() }
            }

            try backend.prepareFusedPrefillHCGroup(layer: layer, count: g)
            let hc1Start = DispatchTime.now().uptimeNanoseconds
            let hc1 = try backend.executePreparedFusedPrefillHCGroup(layer: layer, count: g)
            let hc1End = DispatchTime.now().uptimeNanoseconds

            var reads1: [DistributedHCRead] = []
            var inputs1: [[Float]] = []
            var routes1: [[UnshardedRoute]] = []
            reads1.reserveCapacity(g)
            inputs1.reserveCapacity(g)
            routes1.reserveCapacity(g)
            for i in 0..<g {
                reads1.append(DistributedHCRead(
                    input: hc1.mlpInputs[i], normalized: down1.normalized[i]
                ))
                inputs1.append(hc1.mlpInputs[i])
                routes1.append(try UnshardedMath.route(
                    logits: hc1.routerLogits[i], topK: Self.topK
                ))
            }

            let flat: [Float]
            if splitMoE {
                guard let runningMoE0 = moe0 else {
                    throw DistributedBackendError.invalidShape("two-group MoE0 missing")
                }
                runningMoE0.semaphore.wait()
                pendingMoE0 = nil
                guard let moe0Result = runningMoE0.result else {
                    throw DistributedBackendError.invalidShape("two-group MoE0 result missing")
                }
                let moeOut0 = try moe0Result.get()
                let moe0End = DispatchTime.now().uptimeNanoseconds

                let moe1 = GroupMOETask {
                    try autoreleasepool {
                        try self.runMoEGroup(
                            layer: layer, inputs: inputs1, allRoutes: routes1,
                            sharedSlice: sharedSlice, clearPrefetch: false,
                            overlapSharedANE: ProcessInfo.processInfo.environment["TTDD_ANE_OVERLAP_SHARED"] == "1"
                        )
                    }
                }
                pendingMoE1 = moe1
                DispatchQueue.global(qos: .userInitiated).async { moe1.run() }
                moe1.semaphore.wait()
                pendingMoE1 = nil
                guard let moe1Result = moe1.result else {
                    throw DistributedBackendError.invalidShape("two-group MoE1 result missing")
                }
                let moeOut1 = try moe1Result.get()
                let moe1End = DispatchTime.now().uptimeNanoseconds
                var combined = [Float](repeating: 0, count: 2 * g * Self.hiddenDim)
                combined.replaceSubrange(
                    0..<(g * Self.hiddenDim), with: moeOut0
                )
                combined.replaceSubrange(
                    (g * Self.hiddenDim)..<(2 * g * Self.hiddenDim), with: moeOut1
                )
                flat = combined
                if profile {
                    print(
                        String(
                            format: "[ANE-TOKEN-PIPELINE-TWO layer=%d batch=%d group=%d down0=%.2f hc0=%.2f down1=%.2f moe0=%.2f hc1=%.2f moe1=%.2f total=%.2f]",
                            layer, 2 * g, g,
                            Double(down1Start &- t0) / 1_000_000.0,
                            Double(hc0End &- hc0Start) / 1_000_000.0,
                            Double(down1End &- down1Start) / 1_000_000.0,
                            Double(moe0End &- runningMoE0.startedAt) / 1_000_000.0,
                            Double(hc1End &- hc1Start) / 1_000_000.0,
                            Double(moe1End &- moe1.startedAt) / 1_000_000.0,
                            Double(moe1End &- t0) / 1_000_000.0
                        )
                    )
                    fflush(stdout)
                }
            } else {
                let fullStart = DispatchTime.now().uptimeNanoseconds
                flat = try runMoEGroup(
                    layer: layer,
                    inputs: inputs0 + inputs1,
                    allRoutes: routes0 + routes1,
                    sharedSlice: sharedSlice,
                    clearPrefetch: false,
                    overlapSharedANE: ProcessInfo.processInfo.environment["TTDD_ANE_OVERLAP_SHARED"] == "1"
                )
                let fullEnd = DispatchTime.now().uptimeNanoseconds
                if profile {
                    print(
                        String(
                            format: "[ANE-TOKEN-PIPELINE-DOWN layer=%d batch=%d group=%d down0=%.2f hc0=%.2f down1=%.2f hc1=%.2f moe=%.2f total=%.2f]",
                            layer, 2 * g, g,
                            Double(down1Start &- t0) / 1_000_000.0,
                            Double(hc0End &- hc0Start) / 1_000_000.0,
                            Double(down1End &- down1Start) / 1_000_000.0,
                            Double(hc1End &- hc1Start) / 1_000_000.0,
                            Double(fullEnd &- fullStart) / 1_000_000.0,
                            Double(fullEnd &- t0) / 1_000_000.0
                        )
                    )
                    fflush(stdout)
                }
            }
            return TwoGroupPipelineResult(
                attnResiduals: down0.attentionResiduals + down1.attentionResiduals,
                mlpReads: reads0 + reads1,
                flatMoE: flat
            )
        } catch {
            pendingDown?.semaphore.wait()
            pendingMoE0?.semaphore.wait()
            pendingMoE1?.semaphore.wait()
            throw error
        }
    }

    /// Experimental work split for the stages the compact ANE engine supports.
    /// The first `gpuCount` tokens take the GPU HC-up/read-mix/router path and
    /// the remaining `aneCount` tokens take the ANE path, with both groups
    /// running concurrently after the shared GPU HC-down. The GPU still runs
    /// the full MoE batch, so this is a split of the ANE-eligible HC work, not
    /// a split of the whole prefill.
    private func runGPUFusedHCSharePipeline(
        layer: Int,
        share: Int,
        residuals: [[Float16]],
        attnNormalized: [[Float]],
        attnBlockOutputs: [[Float]],
        sharedSlice: ExpertSlice,
        profile: Bool
    ) throws -> TwoGroupPipelineResult {
        let batchSize = residuals.count
        guard batchSize >= 2,
            residuals.count == attnNormalized.count,
            residuals.count == attnBlockOutputs.count
        else {
            throw DistributedBackendError.invalidShape("HC split pipeline")
        }
        let aneCount = max(1, min(batchSize - 1, (batchSize * share + 50) / 100))
        guard aneCount <= backend.fusedTokenPipelineBatchCapacity else {
            throw ANEPrefillError.invalidInput
        }
        let gpuCount = batchSize - aneCount
        var gpuTask: GroupGPUHCTask?
        do {
            let t0 = DispatchTime.now().uptimeNanoseconds
            let down = try backend.beginFusedPrefillHC(
                layer: layer,
                residuals: residuals,
                attnNormalized: attnNormalized,
                attnBlockOutputs: attnBlockOutputs
            )
            let gpuTaskStarted = DispatchTime.now().uptimeNanoseconds
            let task = GroupGPUHCTask {
                try self.backend.executeGPUFusedHCGroup(layer: layer, count: gpuCount)
            }
            gpuTask = task
            DispatchQueue.global(qos: .userInitiated).async { task.run() }

            let aneStart = DispatchTime.now().uptimeNanoseconds
            let ane = try backend.fusedPrefillHCGroup(
                layer: layer, start: gpuCount, count: aneCount
            )
            let aneEnd = DispatchTime.now().uptimeNanoseconds

            task.semaphore.wait()
            gpuTask = nil
            guard let gpuResult = task.result else {
                throw DistributedBackendError.invalidShape("HC split GPU result missing")
            }
            let gpu = try gpuResult.get()
            let gpuEnd = DispatchTime.now().uptimeNanoseconds

            var reads: [DistributedHCRead] = []
            var inputs: [[Float]] = []
            var routes: [[UnshardedRoute]] = []
            reads.reserveCapacity(batchSize)
            inputs.reserveCapacity(batchSize)
            routes.reserveCapacity(batchSize)
            for i in 0..<gpuCount {
                reads.append(DistributedHCRead(
                    input: gpu.mlpInputs[i], normalized: down.normalized[i]
                ))
                inputs.append(gpu.mlpInputs[i])
                routes.append(try UnshardedMath.route(
                    logits: gpu.routerLogits[i], topK: Self.topK
                ))
            }
            for i in 0..<aneCount {
                let token = gpuCount + i
                reads.append(DistributedHCRead(
                    input: ane.mlpInputs[i], normalized: down.normalized[token]
                ))
                inputs.append(ane.mlpInputs[i])
                routes.append(try UnshardedMath.route(
                    logits: ane.routerLogits[i], topK: Self.topK
                ))
            }
            if layer == 0 {
                backend.clearPrefetchPool()
            }
            let moeStart = DispatchTime.now().uptimeNanoseconds
            let flatMoE: [Float]
            if ProcessInfo.processInfo.environment["TTDD_ANE_WHOLE_TOKEN"] == "1" {
                let gpuFlat = try runMoEGroup(
                    layer: layer,
                    inputs: Array(inputs[0..<gpuCount]),
                    allRoutes: Array(routes[0..<gpuCount]),
                    sharedSlice: sharedSlice,
                    clearPrefetch: false,
                    sharedUseANE: false
                )
                let aneFlat = try runMoEGroup(
                    layer: layer,
                    inputs: Array(inputs[gpuCount..<(gpuCount + aneCount)]),
                    allRoutes: Array(routes[gpuCount..<(gpuCount + aneCount)]),
                    sharedSlice: sharedSlice,
                    clearPrefetch: false,
                    sharedUseANE: true,
                    overlapSharedANE: ProcessInfo.processInfo.environment["TTDD_ANE_OVERLAP_SHARED"] == "1"
                )
                flatMoE = gpuFlat + aneFlat
            } else {
                flatMoE = try runMoEGroup(
                    layer: layer, inputs: inputs, allRoutes: routes,
                    sharedSlice: sharedSlice, clearPrefetch: false,
                    overlapSharedANE: ProcessInfo.processInfo.environment["TTDD_ANE_OVERLAP_SHARED"] == "1"
                )
            }
            let moeEnd = DispatchTime.now().uptimeNanoseconds
            if profile {
                print(
                    String(
                        format: "[ANE-HC-SPLIT layer=%d batch=%d share=%d gpu=%d ane=%d down=%.2f gpu_hc=%.2f ane_hc=%.2f moe=%.2f total=%.2f]",
                        layer, batchSize, share, gpuCount, aneCount,
                        Double(gpuTaskStarted &- t0) / 1_000_000.0,
                        Double(gpuEnd &- gpuTaskStarted) / 1_000_000.0,
                        Double(aneEnd &- aneStart) / 1_000_000.0,
                        Double(moeEnd &- moeStart) / 1_000_000.0,
                        Double(moeEnd &- t0) / 1_000_000.0
                    )
                )
                fflush(stdout)
            }
            return TwoGroupPipelineResult(
                attnResiduals: down.attentionResiduals,
                mlpReads: reads,
                flatMoE: flatMoE
            )
        } catch {
            gpuTask?.semaphore.wait()
            throw error
        }
    }

    private func executeLayerBatchImpl(
        layer: Int,
        startPosition: Int,
        kind: Qwen38Geometry.LayerKind,
        residuals: [[Float16]],
        onGDNStepComplete: ((_ tokenIndex: Int) -> Void)?,
        onQSAStepComplete: ((_ tokenIndex: Int) -> Void)?
    ) throws -> [[Float16]] {
        let batchSize = residuals.count
        guard batchSize > 0, batchSize <= DistributedBackend.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("batchSize \(batchSize) must be 1...\(DistributedBackend.maxBatchTokens)")
        }
        let layerID = UInt8(layer)
        let serialProfile = ProcessInfo.processInfo.environment["TTDD_PREFILL_MOE_PROFILE"] == "1"
        let attnStart = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0

        // 1. Attention HC read + local GDN (batched Q8 GEMMs!) / QSA
        let attnReads: [DistributedHCRead]
        var flatLocalAttn: [Float]
        switch kind {
        case .gdn:
            let batched = try backend.hcReadAndGDNBatch(
                layer: layer,
                startPosition: startPosition,
                residuals: residuals,
                onStepComplete: onGDNStepComplete
            )
            attnReads = batched.reads
            flatLocalAttn = batched.flatLocalOutput
        case .qsa:
            if ProcessInfo.processInfo.environment["TTDD_QSA_BATCH"] != "0" {
                let batched = try backend.hcReadAndQSABatch(
                    layer: layer,
                    startPosition: startPosition,
                    residuals: residuals,
                    onStepComplete: onQSAStepComplete
                )
                attnReads = batched.reads
                flatLocalAttn = batched.flatLocalOutput
            } else {
                var reads: [DistributedHCRead] = []
                reads.reserveCapacity(batchSize)
                var flat = [Float](repeating: 0, count: batchSize * Self.hiddenDim)
                for t in 0..<batchSize {
                    let fused = try backend.hcReadAndQSA(layer: layer, position: startPosition + t, residual: residuals[t])
                    onQSAStepComplete?(t)
                    reads.append(fused.read)
                    flat.replaceSubrange((t * Self.hiddenDim)..<((t + 1) * Self.hiddenDim), with: fused.localOutput)
                }
                attnReads = reads
                flatLocalAttn = flat
            }
        }
        let attnEnd = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0

        // 2. Single batched TB4Net ring AllReduce for all B tokens' attention outputs
        let ar1Start = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0
        try allReduce.allReduceFP32(&flatLocalAttn, layer: layerID, phase: .attention)
        let ar1End = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0

        // 3./4. Fused ANE HC and MoE. With the token pipeline enabled, ANE
        // HC for group N+1 overlaps the GPU MoE for group N; the serial path
        // remains byte-for-byte the existing path.
        let attnOuts = (0..<batchSize).map { t in
            Array(flatLocalAttn[(t * Self.hiddenDim)..<((t + 1) * Self.hiddenDim)])
        }
        var attnResiduals: [[Float16]] = []
        var mlpReads: [DistributedHCRead] = []
        var allRoutes: [[UnshardedRoute]] = []
        var flatMoEPartial = [Float](repeating: 0, count: batchSize * Self.hiddenDim)
        let sharedSlice = try layout.sharedSlice(layer: layerID, rank: backend.rank)
        var hcRouterMs = 0.0
        var moeProfile: PrefillMoEProfile?
        let configuredGroup = Int(ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_GROUP"] ?? "32") ?? 32
        let engineGroupLimit = max(1, backend.fusedTokenPipelineBatchCapacity)
        let groupSize = max(
            1,
            min(configuredGroup, min(engineGroupLimit, max(1, batchSize / 2)))
        )
        let pipelineRequested =
            ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_PIPELINE"] == "1"
            && backend.anePrefillActive
            && backend.canUseFusedTokenPipeline
            && batchSize >= 2
            && batchSize == 2 * groupSize
        let shareValue = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_SHARE"].flatMap(Int.init)
        let splitRequested =
            (shareValue.map { (1..<100).contains($0) } ?? false)
            && backend.anePrefillActive
            && backend.canUseFusedTokenPipeline
            && batchSize >= 2
        if splitRequested, let share = shareValue {
            let splitProfile =
                ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_PIPELINE_PROFILE"] == "1"
            let split = try runGPUFusedHCSharePipeline(
                layer: layer,
                share: share,
                residuals: residuals,
                attnNormalized: attnReads.map(\.normalized),
                attnBlockOutputs: attnOuts,
                sharedSlice: sharedSlice,
                profile: splitProfile
            )
            attnResiduals = split.attnResiduals
            mlpReads = split.mlpReads
            flatMoEPartial = split.flatMoE
        } else if pipelineRequested {
            let pipelineProfile =
                ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_PIPELINE_PROFILE"] == "1"
            let two = try runTwoGroupTokenPipeline(
                layer: layer,
                groupSize: groupSize,
                residuals: residuals,
                attnNormalized: attnReads.map(\.normalized),
                attnBlockOutputs: attnOuts,
                sharedSlice: sharedSlice,
                profile: pipelineProfile
            )
            attnResiduals = two.attnResiduals
            mlpReads = two.mlpReads
            flatMoEPartial = two.flatMoE
        } else {
            let hcStart = DispatchTime.now().uptimeNanoseconds
            let fusedBatch = try backend.hcWriteReadRouterBatch(
                layer: layer,
                residuals: residuals,
                attnNormalized: attnReads.map(\.normalized),
                attnBlockOutputs: attnOuts
            )
            let hcEnd = DispatchTime.now().uptimeNanoseconds
            hcRouterMs = Double(hcEnd &- hcStart) / 1_000_000.0
            attnResiduals.reserveCapacity(batchSize)
            mlpReads.reserveCapacity(batchSize)
            allRoutes.reserveCapacity(batchSize)
            for fused in fusedBatch {
                attnResiduals.append(fused.attentionResidual)
                mlpReads.append(fused.mlpRead)
                let routes = try UnshardedMath.route(logits: fused.routerLogits, topK: Self.topK)
                allRoutes.append(routes)
            }
            prefillRouteRecorder?.record(layer: layer, startPosition: startPosition, routes: allRoutes)
            if prefillRouteOracle != nil, layer == 0 {
                oracleBatchIndex += 1
            }
            if let predictionRecorder = prefillPredictionRecorder, batchSize >= 2 {
                if layer == 0 { predictionBatchIndex += 1 }
                if layer + 1 < 48 {
                    let logits = try backend.prefillLookaheadLogits(
                        targetLayer: layer + 1, batchSize: batchSize)
                    predictionRecorder.record(
                        batchIndex: predictionBatchIndex, layer: layer + 1,
                        startPosition: startPosition, logits: logits)
                }
            }
            let oracleKeys =
                prefillRouteOracle?.union(batchIndex: oracleBatchIndex, layer: layer + 1) ?? []
            let moeStart = DispatchTime.now().uptimeNanoseconds
            flatMoEPartial = try runMoEGroup(
                layer: layer,
                inputs: mlpReads.map(\.input),
                allRoutes: allRoutes,
                sharedSlice: sharedSlice,
                clearPrefetch: layer == 0,
                overlapSharedANE: ProcessInfo.processInfo.environment["TTDD_ANE_OVERLAP_SHARED"] == "1",
                lookaheadKeys: oracleKeys,
                lookaheadGeneration: UInt64(max(0, oracleBatchIndex) + 1),
                profile: serialProfile ? { moeProfile = $0 } : nil
            )
            if serialProfile {
                let moeEnd = DispatchTime.now().uptimeNanoseconds
                print(
                    String(
                        format: "[PREFILL-HC-MOE layer=%d batch=%d hc=%.2f moe=%.2f]",
                        layer, batchSize,
                        Double(hcEnd &- hcStart) / 1_000_000.0,
                        Double(moeEnd &- moeStart) / 1_000_000.0
                    )
                )
                fflush(stdout)
            }
        }

        // 5. Single batched TB4Net ring AllReduce for all B tokens' MoE outputs
        let ar2Start = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0
        try allReduce.allReduceFP32(&flatMoEPartial, layer: layerID, phase: .moe)
        let ar2End = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0

        // 6. MLP HC write (default exact vDSP CPU path; GPU batch gated by TTDD_HCWRITE_BATCH=1)
        let hcWriteStart = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0
        let finalResiduals: [[Float16]]
        if ProcessInfo.processInfo.environment["TTDD_HCWRITE_BATCH"] != "0" {
            finalResiduals = try backend.hcWriteBatch(
                layer: layer,
                phase: .mlp,
                residuals: attnResiduals,
                normalized: mlpReads.map(\.normalized),
                flatBlockOutput: flatMoEPartial
            )
        } else {
            var outs: [[Float16]] = []
            outs.reserveCapacity(batchSize)
            for t in 0..<batchSize {
                let moeOut = Array(flatMoEPartial[(t * Self.hiddenDim)..<((t + 1) * Self.hiddenDim)])
                let out = try backend.hcWrite(
                    layer: layer, phase: .mlp, residual: attnResiduals[t],
                    normalized: mlpReads[t].normalized, blockOutput: moeOut
                )
                outs.append(out)
            }
            finalResiduals = outs
        }
        let hcWriteEnd = serialProfile ? DispatchTime.now().uptimeNanoseconds : 0
        if serialProfile, let p = moeProfile {
            print(
                String(
                    format: "[PREFILL-LAYER layer=%d batch=%d attn=%.2f ar1=%.2f hcRouter=%.2f reserve=%.2f load=%.2f routed=%.2f shared=%.2f ar2=%.2f hcWrite=%.2f uniq=%d hits=%d l2hits=%d pfHits=%d misses=%d missBytes=%d]",
                    layer, batchSize,
                    Double(attnEnd &- attnStart) / 1_000_000.0,
                    Double(ar1End &- ar1Start) / 1_000_000.0,
                    hcRouterMs,
                    p.reserveMs, p.loadMs, p.routedMs, p.sharedMs,
                    Double(ar2End &- ar2Start) / 1_000_000.0,
                    Double(hcWriteEnd &- hcWriteStart) / 1_000_000.0,
                    p.unique, p.hits, p.l2Hits, p.pfHits, p.misses, p.missBytes
                )
            )
            fflush(stdout)
        }
        return finalResiduals
    }
}
