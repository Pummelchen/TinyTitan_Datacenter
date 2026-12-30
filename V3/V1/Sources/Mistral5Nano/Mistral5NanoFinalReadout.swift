import Foundation
import Metal
import MetalBackend
import Package

/// Final wide-residual readout followed by the replicated final RMSNorm.
public final class Mistral5NanoFinalReadout {
    private let wide: Mistral5NanoWideResidualKernel
    private let widen: Mistral5NanoBF16WidenKernel

    public init(context: MetalContext? = nil) throws {
        self.wide = try Mistral5NanoWideResidualKernel(context: context)
        self.widen = try Mistral5NanoBF16WidenKernel(context: context)
    }

    public func read(
        streams: Data, readLogit: Data, normWeight: Data
    ) throws -> [Float] {
        let normalized = try wide.read(
            streams: streams, readLogit: readLogit,
            normWeight: normWeight,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps))
        return (0..<(normalized.count / 2)).map { index in
            BF16.toFloat(normalized.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
        }
    }

    public func encodeRead(
        streams: Data, readLogit: Data, normWeight: Data,
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        let normalized = try wide.encodeRead(
            streams: streams, readLogit: readLogit,
            normWeight: normWeight,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
            command: command)
        return try widen.encodeAllocated(
            input: normalized, count: normalized.length / 2,
            command: command)
    }
}
