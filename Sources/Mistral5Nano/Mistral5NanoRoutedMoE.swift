import Darwin
import Accelerate
import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoRoutedMoEWeights: Sendable {
    public let gate: Data
    public let gateFloat: [Float]
    public let routerBiases: [Float]
    public let down: Data
    public let latentNorm: Data
    public let up: Data

    public init(
        gate: Data, routerBiases: [Float], down: Data,
        latentNorm: Data, up: Data
    ) {
        self.gate = gate
        var converted = [Float]()
        converted.reserveCapacity(gate.count / 2)
        gate.withUnsafeBytes { raw in
            let bits = raw.bindMemory(to: UInt16.self)
            for index in 0..<bits.count {
                converted.append(Float(bitPattern: UInt32(bits[index]) << 16))
            }
        }
        self.gateFloat = converted
        self.routerBiases = routerBiases
        self.down = down
        self.latentNorm = latentNorm
        self.up = up
    }
}

public typealias Mistral5NanoExpertRecordProvider = (Int) throws -> Data

/// Routed latent-MoE stages. The expert result is a per-rank channel-sliced
/// latent partial; callers must sum it across the four ranks before
/// `normAndUp`. This is why the stages are exposed separately.
public final class Mistral5NanoRoutedMoE {
    private let context: MetalContext
    private let gate: Mistral5NanoGateKernel
    private let downLinear: Mistral5NanoBF16LinearKernel
    private let upLinear: Mistral5NanoBF16LinearKernel
    private let rmsNorm: Mistral5NanoRMSNormKernel
    private let experts: Mistral5NanoExpertKernel

    public init(context: MetalContext? = nil) throws {
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            resolvedContext = try MetalContext()
        }
        self.context = resolvedContext
        self.gate = try Mistral5NanoGateKernel(context: resolvedContext)
        self.downLinear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
        self.upLinear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
        self.rmsNorm = try Mistral5NanoRMSNormKernel(context: resolvedContext)
        self.experts = try Mistral5NanoExpertKernel(context: resolvedContext)
    }

    public func route(
        weights: Mistral5NanoRoutedMoEWeights, shortcut: [Float]
    ) throws -> Mistral5NanoRouterResult {
        try gate.route(
            weightsBF16: weights.gate, input: shortcut,
            biases: weights.routerBiases)
    }

    public func routeCPU(
        weights: Mistral5NanoRoutedMoEWeights, shortcut: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let rows = Mistral5NanoModelGeometry.routedExperts
        let columns = Mistral5NanoModelGeometry.hiddenSize
        guard shortcut.count == columns, weights.gateFloat.count == rows * columns
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "CPU router gate shape mismatch")
        }
        var logits = [Float](repeating: 0, count: rows)
        shortcut.withUnsafeBufferPointer { x in
            weights.gateFloat.withUnsafeBufferPointer { w in
                guard let xBase = x.baseAddress, let wBase = w.baseAddress else { return }
                for row in 0..<rows {
                    var dot: Float = 0
                    vDSP_dotpr(
                        wBase + row * columns, 1, xBase, 1, &dot,
                        vDSP_Length(columns))
                    logits[row] = dot
                }
            }
        }
        return try Mistral5NanoRouterCPU.route(
            logits: logits, biases: weights.routerBiases)
    }

    public func makeCommandBuffer() throws -> MTLCommandBuffer {
        try gate.makeCommandBuffer()
    }

    public func encodeRouteAndDown(
        weights: Mistral5NanoRoutedMoEWeights, shortcut: [Float],
        command: MTLCommandBuffer
    ) throws -> (gate: MTLBuffer, down: MTLBuffer) {
        try gate.encodeGateAndDown(
            gateWeightsBF16: weights.gate,
            downWeightsBF16: weights.down,
            input: shortcut,
            downRows: Mistral5NanoModelGeometry.expertLatentSize,
            downColumns: Mistral5NanoModelGeometry.hiddenSize,
            command: command)
    }

    public func routing(
        gateBuffer: MTLBuffer, weights: Mistral5NanoRoutedMoEWeights
    ) throws -> Mistral5NanoRouterResult {
        try gate.routeFromGateBuffer(
            gateBuffer, biases: weights.routerBiases)
    }

    public func down(
        weights: Mistral5NanoRoutedMoEWeights, input: [Float]
    ) throws -> [Float] {
        try downLinear.gemv(
            weights: weights.down, input: input,
            rows: Mistral5NanoModelGeometry.expertLatentSize,
            columns: Mistral5NanoModelGeometry.hiddenSize)
    }

    public func encodeDown(
        weights: Mistral5NanoRoutedMoEWeights, input: [Float],
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        let inputBuffer = try downLinear.scratchFloatBuffer(
            "down.input", values: input)
        let outputBuffer = try downLinear.scratchSharedBuffer(
            "down.output",
            length: Mistral5NanoModelGeometry.expertLatentSize
                * MemoryLayout<Float>.stride)
        try downLinear.encodeGEMV(
            weights: weights.down, inputBuffer: inputBuffer,
            outputBuffer: outputBuffer,
            rows: Mistral5NanoModelGeometry.expertLatentSize,
            columns: Mistral5NanoModelGeometry.hiddenSize,
            command: command)
        return outputBuffer
    }

    public func routeAndDown(
        weights: Mistral5NanoRoutedMoEWeights, input: [Float]
    ) throws -> (routing: Mistral5NanoRouterResult, latent: [Float]) {
        let result = try gate.routeAndDown(
            gateWeightsBF16: weights.gate,
            downWeightsBF16: weights.down,
            input: input, biases: weights.routerBiases,
            downRows: Mistral5NanoModelGeometry.expertLatentSize,
            downColumns: Mistral5NanoModelGeometry.hiddenSize)
        return (result.routing, result.down)
    }

    public func routedExperts(
        latent: [Float],
        routing: Mistral5NanoRouterResult,
        recordAt: Mistral5NanoExpertRecordProvider
    ) throws -> [Float] {
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard routing.expertIDs.count == topK, routing.weights.count == topK else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "routed experts require \(topK) ids and weights")
        }
        let records = try routing.expertIDs.map { try recordAt($0) }
        return try experts.forwardTopK(
            records: records, weights: routing.weights, input: latent)
    }

    public func routedExperts(
        latent: [Float], routing: Mistral5NanoRouterResult,
        records: [Data], useEventWait: Bool = true
    ) throws -> [Float] {
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard routing.expertIDs.count == topK,
            records.count == topK,
            routing.weights.count == topK
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "routed experts require \(topK) ids, weights, and records")
        }
        return try experts.forwardTopK(
            records: records, weights: routing.weights, input: latent,
            useEventWait: useEventWait)
    }


    public func normAndUp(
        weights: Mistral5NanoRoutedMoEWeights, latent: [Float]
    ) throws -> [Float] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let command = try upLinear.makeCommandBuffer()
        let normalizedBuffer = try rmsNorm.encodeNorm(
            input: latent, weightBF16: weights.latentNorm,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
            command: command)
        let outputBuffer = try upLinear.scratchSharedBuffer(
            "up.output", length: hidden * MemoryLayout<Float>.stride)
        try upLinear.encodeGEMV(
            weights: weights.up, inputBuffer: normalizedBuffer,
            outputBuffer: outputBuffer, rows: hidden,
            columns: Mistral5NanoModelGeometry.expertLatentSize,
            command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "MoE norm/up command failed")
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: hidden)
        return Array(UnsafeBufferPointer(start: pointer, count: hidden))
    }
}
