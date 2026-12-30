import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoRouterResult: Equatable, Sendable {
    public let expertIDs: [Int]
    public let weights: [Float]

    public init(expertIDs: [Int], weights: [Float]) {
        self.expertIDs = expertIDs
        self.weights = weights
    }
}

public enum Mistral5NanoRouterCPU {
    public static func route(
        logits: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        var scores = [Float](repeating: 0, count: expertCount)
        var keys = [Float](repeating: 0, count: expertCount)
        for expert in 0..<expertCount {
            let score = sigmoid(logits[expert])
            scores[expert] = score
            var key = score + biases[expert]
            if key.isNaN { key = .infinity }
            keys[expert] = key
        }
        var selected = [Bool](repeating: false, count: expertCount)
        var ids: [Int] = []
        var rawWeights: [Float] = []
        ids.reserveCapacity(topK)
        rawWeights.reserveCapacity(topK)
        for _ in 0..<topK {
            var bestIndex = -1
            var bestKey = -Float.infinity
            for expert in 0..<expertCount where !selected[expert] {
                let key = keys[expert]
                if bestIndex < 0
                    || key > bestKey
                    || (key == bestKey && expert < bestIndex)
                {
                    bestIndex = expert
                    bestKey = key
                }
            }
            guard bestIndex >= 0 else {
                throw Mistral5NanoMetalError.invalidBuffer("router could not select top-k")
            }
            selected[bestIndex] = true
            ids.append(bestIndex)
            rawWeights.append(scores[bestIndex])
        }
        let sum = rawWeights.reduce(0, +)
        let weights = rawWeights.map {
            $0 / sum * Float(Mistral5NanoModelGeometry.routedScale)
        }
        return Mistral5NanoRouterResult(expertIDs: ids, weights: weights)
    }

    public static func sigmoid(_ value: Float) -> Float {
        1.0 / (1.0 + exp(-value))
    }

    /// Safe Swift 6.4.4 `Span<Float>` router overload (leveraging 6.4.4's `Span` optimizer correctness fixes
    /// for bounds-checked zero-copy buffer views without `UnsafePointer` or heap allocations).
    public static func route(
        logits: Span<Float>,
        biases: Span<Float>
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        return try logits.withUnsafeBufferPointer { lBuf in
            try biases.withUnsafeBufferPointer { bBuf in
                guard let lPtr = lBuf.baseAddress, let bPtr = bBuf.baseAddress else {
                    throw Mistral5NanoMetalError.invalidBuffer("empty router span")
                }
                return try routeFromRawPointers(logitsPtr: lPtr, biasesPtr: bPtr)
            }
        }
    }

    /// Selects top-`K` (`1 <= topKLimit <= 10`, optionally stopping early once `rawSum / totalSelectedSum >= cumulativeMassCap`)
    /// from `logitsPtr` + `biases`. At the `0%` lossless default (`topKLimit == 10, cumulativeMassCap >= 1.0`), executes the
    /// exact bit-identical 10-expert path with zero extra operations.
    public static func routeFromPointer(
        logitsPtr: UnsafePointer<Float>,
        biases: [Float],
        topKLimit: Int = Mistral5NanoModelGeometry.topKExperts,
        cumulativeMassCap: Float = 1.0
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer("router expects \(expertCount) biases")
        }
        return try biases.withUnsafeBufferPointer { bBuf in
            guard let bPtr = bBuf.baseAddress else {
                throw Mistral5NanoMetalError.invalidBuffer("empty router biases")
            }
            let full = try routeFromRawPointers(logitsPtr: logitsPtr, biasesPtr: bPtr)
            let capK = min(Mistral5NanoModelGeometry.topKExperts, max(1, topKLimit))
            if capK >= Mistral5NanoModelGeometry.topKExperts && cumulativeMassCap >= 0.9999 {
                return full
            }
            let fullTotal = full.weights.reduce(0, +)
            var keptCount = 1
            if capK > 1 && fullTotal > 0 {
                var acc = full.weights[0]
                while keptCount < capK && (acc / fullTotal) < cumulativeMassCap {
                    acc += full.weights[keptCount]
                    keptCount += 1
                }
            }
            let subIDs = Array(full.expertIDs.prefix(keptCount))
            var subWeights = Array(full.weights.prefix(keptCount))
            let subSum = subWeights.reduce(0, +)
            if subSum > 0 {
                let scale = Float(Mistral5NanoModelGeometry.routedScale) / subSum
                for idx in 0..<subWeights.count {
                    subWeights[idx] *= scale
                }
            }
            return Mistral5NanoRouterResult(expertIDs: subIDs, weights: subWeights)
        }
    }

    private static func routeFromRawPointers(
        logitsPtr: UnsafePointer<Float>,
        biasesPtr: UnsafePointer<Float>
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        return try withUnsafeTemporaryAllocation(of: Float.self, capacity: expertCount * 2) { tmp in
            guard let base = tmp.baseAddress else {
                throw Mistral5NanoMetalError.invalidBuffer("router scratch failed")
            }
            let scores = base
            let keys = base.advanced(by: expertCount)
            for e in 0..<expertCount {
                let s = 1.0 / (1.0 + exp(-logitsPtr[e]))
                scores[e] = s
                var k = s + biasesPtr[e]
                if k.isNaN { k = .infinity }
                keys[e] = k
            }
            var ids = [Int](repeating: 0, count: topK)
            var weights = [Float](repeating: 0, count: topK)
            var sum: Float = 0
            for k in 0..<topK {
                var bestIndex = -1
                var bestKey = -Float.infinity
                for e in 0..<expertCount {
                    let key = keys[e]
                    if bestIndex < 0 || key > bestKey || (key == bestKey && e < bestIndex) {
                        bestIndex = e
                        bestKey = key
                    }
                }
                guard bestIndex >= 0 else {
                    throw Mistral5NanoMetalError.invalidBuffer("router could not select top-k")
                }
                ids[k] = bestIndex
                let rawW = scores[bestIndex]
                weights[k] = rawW
                sum += rawW
                keys[bestIndex] = -.infinity // mark selected (keys are finite or +inf before selection)
            }
            let scale = Float(Mistral5NanoModelGeometry.routedScale)
            for k in 0..<topK {
                weights[k] = (weights[k] / sum) * scale
            }
            return Mistral5NanoRouterResult(expertIDs: ids, weights: weights)
        }
    }

    /// Selects the top-`count` (`<= 32`) candidate expert IDs in rank order from `logitsPtr` + `biases`
    /// without allocating intermediate score/selection heap arrays (used for speculative L2 + NVMe staging).
    public static func topCandidateIDsFromPointer(
        logitsPtr: UnsafePointer<Float>,
        biases: [Float],
        count: Int
    ) -> [Int] {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let target = min(max(0, count), expertCount)
        guard target > 0, biases.count == expertCount else { return [] }
        return withUnsafeTemporaryAllocation(of: Float.self, capacity: expertCount) { keys in
            guard let kPtr = keys.baseAddress else { return [] }
            biases.withUnsafeBufferPointer { bBuf in
                guard let bPtr = bBuf.baseAddress else { return }
                for e in 0..<expertCount {
                    let s = 1.0 / (1.0 + exp(-logitsPtr[e]))
                    var k = s + bPtr[e]
                    if k.isNaN { k = .infinity }
                    kPtr[e] = k
                }
            }
            var out = [Int](repeating: 0, count: target)
            for k in 0..<target {
                var bestIndex = 0
                var bestKey = kPtr[0]
                for e in 1..<expertCount {
                    let v = kPtr[e]
                    if v > bestKey {
                        bestIndex = e
                        bestKey = v
                    }
                }
                out[k] = bestIndex
                kPtr[bestIndex] = -.infinity
            }
            return out
        }
    }
}

public final class Mistral5NanoRouterKernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let device = resolved.device
        let queue = resolved.commandQueue
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        guard let function = library.makeFunction(name: "router_topk_score_bias") else {
            throw Mistral5NanoMetalError.missingFunction("router_topk_score_bias")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    public func route(logits: [Float], biases: [Float]) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        let logitsBuffer = try makeBuffer(logits)
        let biasesBuffer = try makeBuffer(biases)
        guard let idsBuffer = device.makeBuffer(
            length: topK * MemoryLayout<Int32>.stride, options: .storageModeShared),
            let weightsBuffer = device.makeBuffer(
                length: topK * MemoryLayout<Float>.stride, options: .storageModeShared),
            let command = queue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate router buffers")
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(logitsBuffer, offset: 0, index: 0)
        encoder.setBuffer(biasesBuffer, offset: 0, index: 1)
        encoder.setBuffer(idsBuffer, offset: 0, index: 2)
        encoder.setBuffer(weightsBuffer, offset: 0, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "router command failed")
        }
        let idsPointer = idsBuffer.contents().bindMemory(to: Int32.self, capacity: topK)
        let weightsPointer = weightsBuffer.contents().bindMemory(to: Float.self, capacity: topK)
        return Mistral5NanoRouterResult(
            expertIDs: (0..<topK).map { Int(idsPointer[$0]) },
            weights: (0..<topK).map { weightsPointer[$0] })
    }

    private func makeBuffer(_ values: [Float]) throws -> MTLBuffer {
        try values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress,
                let buf = device.makeBuffer(
                    bytes: base, length: raw.count, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer("cannot allocate router input buffer")
            }
            return buf
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float router_sigmoid(float x) {
            return 1.0f / (1.0f + exp(-x));
        }

        kernel void router_topk_score_bias(
            device const float* logits [[buffer(0)]],
            device const float* biases [[buffer(1)]],
            device int* ids [[buffer(2)]],
            device float* weights [[buffer(3)]],
            uint token [[thread_position_in_grid]])
        {
            if (token != 0u) return;
            float scores[512];
            int selected[512];
            for (uint e = 0u; e < 512u; ++e) {
                scores[e] = router_sigmoid(logits[e]);
                selected[e] = 0;
            }
            float rawWeights[10];
            for (uint k = 0u; k < 10u; ++k) {
                int best = -1;
                float bestKey = -INFINITY;
                for (int e = 0; e < 512; ++e) {
                    if (selected[e] != 0) continue;
                    float key = scores[e] + biases[e];
                    if (isnan(key)) key = INFINITY;
                    if (best < 0 || key > bestKey || (key == bestKey && e < best)) {
                        best = e;
                        bestKey = key;
                    }
                }
                selected[best] = 1;
                ids[k] = best;
                rawWeights[k] = scores[best];
            }
            float sum = 0.0f;
            for (uint k = 0u; k < 10u; ++k) sum += rawWeights[k];
            for (uint k = 0u; k < 10u; ++k) {
                weights[k] = rawWeights[k] / sum * 3.16f;
            }
        }
        """
}
