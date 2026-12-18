import Foundation
import Accelerate
import Metal
import MetalBackend
import Package

/// BF16 gate projection followed by the exact top-10 router.
public final class Mistral5NanoGateKernel {
    private let linear: Mistral5NanoBF16LinearKernel
    private var cpuGateWeights: (address: Int, count: Int, values: [Float])?

    public init(context: MetalContext? = nil) throws {
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            resolvedContext = try MetalContext()
        }
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
    }

    public func gateLogits(weightsBF16: Data, input: [Float]) throws -> [Float] {
        let rows = Mistral5NanoModelGeometry.routedExperts
        let columns = Mistral5NanoModelGeometry.hiddenSize
        return try linear.gemv(
            weights: weightsBF16, input: input, rows: rows, columns: columns)
    }

    public func route(
        weightsBF16: Data, input: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        if ProcessInfo.processInfo.environment["MISTRAL5NANO_GATE_CPU"] == "1" {
            let logits = try cpuGateLogits(weightsBF16: weightsBF16, input: input)
            return try Mistral5NanoRouterCPU.route(
                logits: logits, biases: biases)
        }
        let logits = try gateLogits(weightsBF16: weightsBF16, input: input)
        return try Mistral5NanoRouterCPU.route(logits: logits, biases: biases)
    }

    private func cpuGateLogits(
        weightsBF16: Data, input: [Float]
    ) throws -> [Float] {
        let rows = Mistral5NanoModelGeometry.routedExperts
        let columns = Mistral5NanoModelGeometry.hiddenSize
        guard input.count == columns,
            weightsBF16.count == rows * columns * MemoryLayout<UInt16>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid CPU gate GEMV shape")
        }
        let address = weightsBF16.withUnsafeBytes {
            $0.baseAddress.map { Int(bitPattern: $0) } ?? 0
        }
        let values: [Float]
        if let cached = cpuGateWeights, cached.address == address,
            cached.count == rows * columns
        {
            values = cached.values
        } else {
            values = [Float](unsafeUninitializedCapacity: rows * columns) {
                buffer, count in
                weightsBF16.withUnsafeBytes { raw in
                    for index in 0..<(rows * columns) {
                        let bits = raw.loadUnaligned(
                            fromByteOffset: index * 2, as: UInt16.self)
                        buffer[index] = Float(bitPattern: UInt32(bits) << 16)
                    }
                }
                count = rows * columns
            }
            cpuGateWeights = (address, rows * columns, values)
        }
        var output = [Float](repeating: 0, count: rows)
        values.withUnsafeBufferPointer { weights in
            input.withUnsafeBufferPointer { x in
                output.withUnsafeMutableBufferPointer { y in
                    for row in 0..<rows {
                        vDSP_dotpr(
                            weights.baseAddress! + row * columns, 1,
                            x.baseAddress!, 1, &y[row],
                            vDSP_Length(columns))
                    }
                }
            }
        }
        return output
    }

    public func makeCommandBuffer() throws -> MTLCommandBuffer {
        try linear.makeCommandBuffer()
    }

    public func encodeGateAndDown(
        gateWeightsBF16: Data, downWeightsBF16: Data, input: [Float],
        downRows: Int, downColumns: Int, command: MTLCommandBuffer
    ) throws -> (gate: MTLBuffer, down: MTLBuffer) {
        guard downColumns == input.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "gate/down input width mismatch")
        }
        let outputs = try linear.encodeGEMVBatch(
            weights: [gateWeightsBF16, downWeightsBF16], input: input,
            rows: [Mistral5NanoModelGeometry.routedExperts, downRows],
            command: command)
        return (outputs[0], outputs[1])
    }

    public func routeFromGateBuffer(
        _ gateBuffer: MTLBuffer, biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let pointer = gateBuffer.contents().bindMemory(
            to: Float.self,
            capacity: Mistral5NanoModelGeometry.routedExperts)
        let logits = Array(UnsafeBufferPointer(
            start: pointer,
            count: Mistral5NanoModelGeometry.routedExperts))
        return try Mistral5NanoRouterCPU.route(logits: logits, biases: biases)
    }

    public func routeAndDown(
        gateWeightsBF16: Data, downWeightsBF16: Data, input: [Float],
        biases: [Float], downRows: Int, downColumns: Int
    ) throws -> (routing: Mistral5NanoRouterResult, down: [Float]) {
        guard downColumns == input.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "gate/down input width mismatch")
        }
        let outputs = try linear.gemvBatch(
            weights: [gateWeightsBF16, downWeightsBF16],
            input: input,
            rows: [Mistral5NanoModelGeometry.routedExperts, downRows])
        let routing = try Mistral5NanoRouterCPU.route(
            logits: outputs[0], biases: biases)
        return (routing, outputs[1])
    }

}
