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
        let batchSize = residuals.count
        guard batchSize > 0, batchSize <= 12 else {
            throw DistributedBackendError.invalidShape("batchSize \(batchSize) must be 1...12")
        }
        let layerID = UInt8(layer)

        // 1. Attention HC read + local GDN/QSA per token (sequential state update)
        var attnReads: [DistributedHCRead] = []
        attnReads.reserveCapacity(batchSize)
        var flatLocalAttn = [Float](repeating: 0, count: batchSize * Self.hiddenDim)
        for t in 0..<batchSize {
            let read: DistributedHCRead
            let local: [Float]
            switch kind {
            case .gdn:
                let fused = try backend.hcReadAndGDN(layer: layer, position: startPosition + t, residual: residuals[t])
                read = fused.read
                local = fused.localOutput
            case .qsa:
                let fused = try backend.hcReadAndQSA(layer: layer, position: startPosition + t, residual: residuals[t])
                read = fused.read
                local = fused.localOutput
            }
            attnReads.append(read)
            flatLocalAttn.replaceSubrange((t * Self.hiddenDim)..<((t + 1) * Self.hiddenDim), with: local)
        }

        // 2. Single batched TB4Net ring AllReduce for all B tokens' attention outputs
        try allReduce.allReduceFP32(&flatLocalAttn, layer: layerID, phase: .attention)

        // 3. Fused attnHCWrite + mlpHCRead + routerLogits per token
        var attnResiduals: [[Float16]] = []
        var mlpReads: [DistributedHCRead] = []
        var allRoutes: [[UnshardedRoute]] = []
        attnResiduals.reserveCapacity(batchSize)
        mlpReads.reserveCapacity(batchSize)
        allRoutes.reserveCapacity(batchSize)
        for t in 0..<batchSize {
            let attnOut = Array(flatLocalAttn[(t * Self.hiddenDim)..<((t + 1) * Self.hiddenDim)])
            let fused = try backend.hcWriteReadRouter(
                layer: layer,
                residual: residuals[t],
                attnNormalized: attnReads[t].normalized,
                attnBlockOutput: attnOut
            )
            attnResiduals.append(fused.attentionResidual)
            mlpReads.append(fused.mlpRead)
            let routes = try UnshardedMath.route(logits: fused.routerLogits, topK: Self.topK)
            allRoutes.append(routes)
        }

        // 4. Batched MoE: 1 batched Q8 GEMM for shared expert + routed Q4 per token
        var flatMoEPartial = [Float](repeating: 0, count: batchSize * Self.hiddenDim)
        let sharedSlice = try layout.sharedSlice(layer: layerID, rank: backend.rank)
        let sharedOutputs = try backend.sharedBatchPartial(
            layer: layer, inputs: mlpReads.map(\.input), sharedSlice: sharedSlice
        )
        for t in 0..<batchSize {
            let routes = allRoutes[t]
            let plan = try RoutePlan(layer: layerID, expertIDs: routes.map { UInt16($0.expertID) })
            let reservation = cache.reserve(plan: plan)
            let slices = try zip(routes, reservation.lookups).map { route, lookup in
                DistributedRoutedSlice(
                    route: route, cache: lookup,
                    slice: try layout.routedSlice(layer: layerID, expert: UInt16(route.expertID), rank: backend.rank)
                )
            }
            let misses = slices.filter { !$0.cache.isHit }
            if !misses.isEmpty { try backend.loadExpertSlices(misses) }
            let routed = try backend.routedQ4Partial(layer: layer, input: mlpReads[t].input, slices: slices)
            let shared = sharedOutputs[t]
            let base = t * Self.hiddenDim
            for i in 0..<Self.hiddenDim {
                flatMoEPartial[base + i] = routed[i] + shared[i]
            }
            backend.commitExpertSlices()
            cache.commit(reservation)
        }

        if let lastRoutes = allRoutes.last {
            let predicted = prefetcher.recordAndPredictNext(
                layer: layer, routedExperts: lastRoutes.map(\.expertID), maxPrefetch: 6
            )
            backend.prefetchExpertKeys(predicted)
        }

        // 5. Single batched TB4Net ring AllReduce for all B tokens' MoE outputs
        try allReduce.allReduceFP32(&flatMoEPartial, layer: layerID, phase: .moe)

        // 6. MLP HC write per token
        var finalResiduals: [[Float16]] = []
        finalResiduals.reserveCapacity(batchSize)
        for t in 0..<batchSize {
            let moeOut = Array(flatMoEPartial[(t * Self.hiddenDim)..<((t + 1) * Self.hiddenDim)])
            let out = try backend.hcWrite(
                layer: layer, phase: .mlp, residual: attnResiduals[t],
                normalized: mlpReads[t].normalized, blockOutput: moeOut
            )
            finalResiduals.append(out)
        }
        return finalResiduals
    }
}
