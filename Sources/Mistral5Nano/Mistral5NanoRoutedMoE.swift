import Darwin
import Foundation
import MetalBackend
import Package

public struct Mistral5NanoRoutedMoEWeights: Sendable {
    public let gate: Data
    public let routerBiases: [Float]
    public let down: Data
    public let latentNorm: Data
    public let up: Data

    public init(
        gate: Data, routerBiases: [Float], down: Data,
        latentNorm: Data, up: Data
    ) {
        self.gate = gate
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
        self.gate = try Mistral5NanoGateKernel(context: resolvedContext)
        self.downLinear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
        self.upLinear = try Mistral5NanoBF16LinearKernel(context: resolvedContext)
        self.rmsNorm = try Mistral5NanoRMSNormKernel()
        self.experts = try Mistral5NanoExpertKernel()
    }

    public func route(
        weights: Mistral5NanoRoutedMoEWeights, shortcut: [Float]
    ) throws -> Mistral5NanoRouterResult {
        try gate.route(
            weightsBF16: weights.gate, input: shortcut,
            biases: weights.routerBiases)
    }

    public func down(
        weights: Mistral5NanoRoutedMoEWeights, input: [Float]
    ) throws -> [Float] {
        try downLinear.gemv(
            weights: weights.down, input: input,
            rows: Mistral5NanoModelGeometry.expertLatentSize,
            columns: Mistral5NanoModelGeometry.hiddenSize)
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
        let table = try recordTable(
            ids: routing.expertIDs, recordAt: recordAt)
        return try experts.forwardTopK(
            records: table, weights: routing.weights, input: latent)
    }

    private func recordTable(
        ids: [Int], recordAt: Mistral5NanoExpertRecordProvider
    ) throws -> Data {
        let recordBytes = Int(Mistral5NanoLayout.expertRecordBytes)
        let count = ids.count * recordBytes
        let pageSize = Int(getpagesize())
        if count % pageSize == 0 {
            var raw: UnsafeMutableRawPointer?
            if posix_memalign(&raw, pageSize, count) == 0, let pointer = raw {
                var offset = 0
                do {
                    for id in ids {
                        let record = try recordAt(id)
                        guard record.count == recordBytes else {
                            throw Mistral5NanoMetalError.invalidBuffer(
                                "expert record has \(record.count) bytes, expected \(recordBytes)")
                        }
                        _ = record.withUnsafeBytes { source in
                            memcpy(
                                pointer.advanced(by: offset),
                                source.baseAddress!, recordBytes)
                        }
                        offset += recordBytes
                    }
                    return Data(
                        bytesNoCopy: pointer, count: count,
                        deallocator: .custom { pointer, _ in free(pointer) })
                } catch {
                    free(pointer)
                    throw error
                }
            }
        }
        var table = Data()
        table.reserveCapacity(count)
        for id in ids {
            let record = try recordAt(id)
            guard record.count == recordBytes else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "expert record has \(record.count) bytes, expected \(recordBytes)")
            }
            table.append(record)
        }
        return table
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
        let outputBuffer = try upLinear.makeSharedBuffer(
            length: hidden * MemoryLayout<Float>.stride)
        try upLinear.encodeGEMV(
            weights: weights.up, inputBuffer: normalizedBuffer,
            outputBuffer: outputBuffer, rows: hidden,
            columns: Mistral5NanoModelGeometry.expertLatentSize,
            command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "MoE norm/up command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: hidden)
        return Array(UnsafeBufferPointer(start: pointer, count: hidden))
    }
}
