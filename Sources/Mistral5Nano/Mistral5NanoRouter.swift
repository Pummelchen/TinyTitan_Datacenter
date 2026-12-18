import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoRouterResult: Equatable, Sendable {
    public let expertIDs: [Int]
    public let weights: [Float]
}

public enum Mistral5NanoRouterCPU {
    public static func route(
        logits: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        var scores = [Float](repeating: 0, count: expertCount)
        for expert in 0..<expertCount {
            scores[expert] = sigmoid(logits[expert])
        }
        return try route(scores: scores, biases: biases)
    }

    public static func route(
        scores: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard scores.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) scores and biases")
        }
        var keys = [Float](repeating: 0, count: expertCount)
        for expert in 0..<expertCount {
            var key = scores[expert] + biases[expert]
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
}

public final class Mistral5NanoRouterKernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let scorePipeline: MTLComputePipelineState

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
        guard let scoreFunction = library.makeFunction(name: "router_scores") else {
            throw Mistral5NanoMetalError.missingFunction("router_scores")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
        self.scorePipeline = try device.makeComputePipelineState(
            function: scoreFunction)
    }

    public func encodeScores(
        logitsBuffer: MTLBuffer, biasesBuffer: MTLBuffer,
        scoresBuffer: MTLBuffer, command: MTLCommandBuffer
    ) throws {
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate router score encoder")
        }
        encoder.setComputePipelineState(scorePipeline)
        encoder.setBuffer(logitsBuffer, offset: 0, index: 0)
        encoder.setBuffer(biasesBuffer, offset: 0, index: 1)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        encoder.endEncoding()
    }

    public func route(logits: [Float], biases: [Float]) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        let logitsBuffer = makeBuffer(logits)
        let biasesBuffer = makeBuffer(biases)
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

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float router_sigmoid(float x) {
            return 1.0f / (1.0f + exp(-x));
        }

        kernel void router_scores(
            device const float* logits [[buffer(0)]],
            device const float* biases [[buffer(1)]],
            device float* scores [[buffer(2)]],
            uint expert [[thread_position_in_threadgroup]])
        {
            scores[expert] = router_sigmoid(logits[expert]);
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
