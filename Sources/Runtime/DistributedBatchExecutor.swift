import Foundation
import Metal
import Core
import Package
import MetalBackend
import Transport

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

        // 3. Single batched Q8 GEMM for attnHCWrite + mlpHCRead + routerLogits across all B tokens
        let attnOuts = (0..<batchSize).map { t in
            Array(flatLocalAttn[(t * Self.hiddenDim)..<((t + 1) * Self.hiddenDim)])
        }
        let fusedBatch = try backend.hcWriteReadRouterBatch(
            layer: layer,
            residuals: residuals,
            attnNormalized: attnReads.map(\.normalized),
            attnBlockOutputs: attnOuts
        )
        var attnResiduals: [[Float16]] = []
        var mlpReads: [DistributedHCRead] = []
        var allRoutes: [[UnshardedRoute]] = []
        attnResiduals.reserveCapacity(batchSize)
        mlpReads.reserveCapacity(batchSize)
        allRoutes.reserveCapacity(batchSize)
        for fused in fusedBatch {
            attnResiduals.append(fused.attentionResidual)
            mlpReads.append(fused.mlpRead)
            let routes = try UnshardedMath.route(logits: fused.routerLogits, topK: Self.topK)
            allRoutes.append(routes)
        }

        // 4. Batched MoE: overlap async GPU shared expert WITH NVMe expert miss loading!
        var flatMoEPartial = [Float](repeating: 0, count: batchSize * Self.hiddenDim)
        let sharedSlice = try layout.sharedSlice(layer: layerID, rank: backend.rank)
        if layer == 0 {
            backend.clearPrefetchPool()
        }
        let pendingSharedCB = try backend.beginSharedBatchPartial(
            layer: layer, inputs: mlpReads.map(\.input), sharedSlice: sharedSlice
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
        let batchPlan = try RoutePlan(layer: layerID, expertIDs: uniqueExpertIDs)
        let usePDScopePrefillBypass = ProcessInfo.processInfo.environment["TTDD_PDSCOPE_PREFILL_BYPASS"] != "0"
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
                slice: try layout.routedSlice(layer: layerID, expert: eid, rank: backend.rank)
            )
        }
        let misses = uniqueSlices.filter { !$0.cache.isHit }
        if !misses.isEmpty { try backend.loadExpertSlices(misses) }
        let routedOutputs = try backend.routedQ4BatchPartial(
            layer: layer,
            inputs: mlpReads.map(\.input),
            allRoutes: allRoutes,
            uniqueSlices: uniqueSlices,
            skipInputCopy: pendingSharedCB != nil
        )
        let sharedOutputs: [[Float]]
        if let pending = pendingSharedCB {
            sharedOutputs = try backend.finishSharedBatchPartial(batchSize: batchSize, pendingShared: pending)
        } else {
            sharedOutputs = try backend.sharedBatchPartial(
                layer: layer, inputs: mlpReads.map(\.input), sharedSlice: sharedSlice
            )
        }
        for t in 0..<batchSize {
            let routed = routedOutputs[t]
            let shared = sharedOutputs[t]
            let base = t * Self.hiddenDim
            for i in 0..<Self.hiddenDim {
                flatMoEPartial[base + i] = routed[i] + shared[i]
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
