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

    public init(
        backend: DistributedBackend,
        allReduce: any DistributedFP32AllReducing,
        cache: SynchronizedGlobalExpertCache
    ) {
        self.backend = backend
        self.allReduce = allReduce
        self.cache = cache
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
        clearPrefetch: Bool
    ) throws -> [Float] {
        let batchSize = inputs.count
        guard batchSize > 0, batchSize == allRoutes.count,
            batchSize <= DistributedBackend.maxBatchTokens
        else {
            throw DistributedBackendError.invalidShape("runMoEGroup batch")
        }
        if clearPrefetch {
            backend.clearPrefetchPool()
        }
        let pendingSharedCB = try backend.beginSharedBatchPartial(
            layer: layer, inputs: inputs, sharedSlice: sharedSlice
        )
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
        if !misses.isEmpty { try backend.loadExpertSlices(misses) }
        let routedOutputs = try backend.routedQ4BatchPartial(
            layer: layer,
            inputs: inputs,
            allRoutes: allRoutes,
            uniqueSlices: uniqueSlices,
            skipInputCopy: pendingSharedCB != nil
        )
        let sharedOutputs: [[Float]]
        if let pending = pendingSharedCB {
            sharedOutputs = try backend.finishSharedBatchPartial(
                batchSize: batchSize, pendingShared: pending)
        } else {
            sharedOutputs = try backend.sharedBatchPartial(
                layer: layer, inputs: inputs, sharedSlice: sharedSlice)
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
        backend.commitExpertSlices()
        cache.commit(reservation)
        if let lastRoutes = allRoutes.last {
            let predicted = prefetcher.recordAndPredictNext(
                layer: layer, routedExperts: lastRoutes.map(\.expertID), maxPrefetch: 0
            )
            backend.prefetchExpertKeys(predicted)
        }
        return flat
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

        // 2. Single batched TB4Net ring AllReduce for all B tokens' attention outputs
        try allReduce.allReduceFP32(&flatLocalAttn, layer: layerID, phase: .attention)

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
        let pipelineRequested =
            ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_PIPELINE"] == "1"
            && backend.anePrefillActive
            && backend.canUseFusedTokenPipeline
            && batchSize >= 2
        if pipelineRequested {
            let configuredGroup = Int(ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_GROUP"] ?? "32") ?? 32
            let engineGroupLimit = max(1, backend.fusedTokenPipelineBatchCapacity)
            let groupSize = max(
                1,
                min(configuredGroup, min(engineGroupLimit, max(1, batchSize / 2)))
            )
            let pipelineProfile =
                ProcessInfo.processInfo.environment["TTDD_ANE_TOKEN_PIPELINE_PROFILE"] == "1"
            let layerProfileStart = pipelineProfile ? DispatchTime.now().uptimeNanoseconds : 0
            let downStart = DispatchTime.now().uptimeNanoseconds
            let down = try backend.beginFusedPrefillHC(
                layer: layer,
                residuals: residuals,
                attnNormalized: attnReads.map(\.normalized),
                attnBlockOutputs: attnOuts
            )
            let downEnd = DispatchTime.now().uptimeNanoseconds
            attnResiduals = down.attentionResiduals
            if layer == 0 {
                backend.clearPrefetchPool()
            }
            var orderedReads: [DistributedHCRead] = []
            orderedReads.reserveCapacity(batchSize)
            var previous: GroupMOETask?
            var previousStart = 0
            var previousCount = 0
            var groupStart = 0
            var hcIntervals: [(UInt64, UInt64)] = []
            var jobIntervals: [(UInt64, UInt64)] = []
            if pipelineProfile {
                hcIntervals.reserveCapacity(batchSize / groupSize + 1)
                jobIntervals.reserveCapacity(batchSize / groupSize + 1)
            }
            do {
                while groupStart < batchSize {
                    let count = min(groupSize, batchSize - groupStart)
                    let hcStart = DispatchTime.now().uptimeNanoseconds
                    let hc = try backend.fusedPrefillHCGroup(
                        layer: layer, start: groupStart, count: count
                    )
                    let hcEnd = DispatchTime.now().uptimeNanoseconds
                    if pipelineProfile {
                        hcIntervals.append((hcStart, hcEnd))
                    }
                    var groupInputs: [[Float]] = []
                    var groupRoutes: [[UnshardedRoute]] = []
                    groupInputs.reserveCapacity(count)
                    groupRoutes.reserveCapacity(count)
                    for i in 0..<count {
                        let t = groupStart + i
                        let read = DistributedHCRead(
                            input: hc.mlpInputs[i],
                            normalized: down.normalized[t]
                        )
                        orderedReads.append(read)
                        groupInputs.append(hc.mlpInputs[i])
                        let routes = try UnshardedMath.route(
                            logits: hc.routerLogits[i], topK: Self.topK
                        )
                        groupRoutes.append(routes)
                    }
                    if let job = previous {
                        job.semaphore.wait()
                        guard let result = job.result else {
                            throw DistributedBackendError.invalidShape("token-pipeline MoE result missing")
                        }
                        if pipelineProfile {
                            jobIntervals.append((job.startedAt, job.endedAt))
                        }
                        let out = try result.get()
                        flatMoEPartial.replaceSubrange(
                            (previousStart * Self.hiddenDim)..<((previousStart + previousCount) * Self.hiddenDim),
                            with: out
                        )
                        previous = nil
                    }
                    let task = GroupMOETask {
                        try autoreleasepool {
                            try self.runMoEGroup(
                                layer: layer,
                                inputs: groupInputs,
                                allRoutes: groupRoutes,
                                sharedSlice: sharedSlice,
                                clearPrefetch: false
                            )
                        }
                    }
                    DispatchQueue.global(qos: .userInitiated).async { task.run() }
                    previous = task
                    previousStart = groupStart
                    previousCount = count
                    groupStart += count
                }
                if let job = previous {
                    job.semaphore.wait()
                    guard let result = job.result else {
                        throw DistributedBackendError.invalidShape("token-pipeline MoE result missing")
                    }
                    if pipelineProfile {
                        jobIntervals.append((job.startedAt, job.endedAt))
                    }
                    let out = try result.get()
                    flatMoEPartial.replaceSubrange(
                        (previousStart * Self.hiddenDim)..<((previousStart + previousCount) * Self.hiddenDim),
                        with: out
                    )
                    previous = nil
                }
            } catch {
                if let job = previous {
                    job.semaphore.wait()
                }
                throw error
            }
            mlpReads = orderedReads
            if pipelineProfile {
                func relative(_ value: UInt64) -> String {
                    String(format: "%.2f", Double(value &- layerProfileStart) / 1_000_000.0)
                }
                let hcText = hcIntervals.map { "[\(relative($0.0)),\(relative($0.1))]" }.joined()
                let jobText = jobIntervals.map { "[\(relative($0.0)),\(relative($0.1))]" }.joined()
                print(
                    String(
                        format: "[ANE-TOKEN-PIPELINE layer=%d batch=%d group=%d down=%.2f hc=%@ jobs=%@]",
                        layer, batchSize, groupSize,
                        Double(downEnd &- downStart) / 1_000_000.0,
                        hcText, jobText
                    )
                )
                fflush(stdout)
            }
        } else {
            let serialProfile =
                ProcessInfo.processInfo.environment["TTDD_PREFILL_MOE_PROFILE"] == "1"
            let hcStart = DispatchTime.now().uptimeNanoseconds
            let fusedBatch = try backend.hcWriteReadRouterBatch(
                layer: layer,
                residuals: residuals,
                attnNormalized: attnReads.map(\.normalized),
                attnBlockOutputs: attnOuts
            )
            let hcEnd = DispatchTime.now().uptimeNanoseconds
            attnResiduals.reserveCapacity(batchSize)
            mlpReads.reserveCapacity(batchSize)
            allRoutes.reserveCapacity(batchSize)
            for fused in fusedBatch {
                attnResiduals.append(fused.attentionResidual)
                mlpReads.append(fused.mlpRead)
                let routes = try UnshardedMath.route(logits: fused.routerLogits, topK: Self.topK)
                allRoutes.append(routes)
            }
            let moeStart = DispatchTime.now().uptimeNanoseconds
            flatMoEPartial = try runMoEGroup(
                layer: layer,
                inputs: mlpReads.map(\.input),
                allRoutes: allRoutes,
                sharedSlice: sharedSlice,
                clearPrefetch: layer == 0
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
        try allReduce.allReduceFP32(&flatMoEPartial, layer: layerID, phase: .moe)

        // 6. MLP HC write (default exact vDSP CPU path; GPU batch gated by TTDD_HCWRITE_BATCH=1)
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
        return finalResiduals
    }
}
