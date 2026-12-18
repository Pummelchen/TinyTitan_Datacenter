import Foundation
import MetalBackend
import Package

/// Final wide-residual readout followed by the replicated final RMSNorm.
public final class Mistral5NanoFinalReadout {
    private let wide: Mistral5NanoWideResidualKernel

    public init() throws {
        self.wide = try Mistral5NanoWideResidualKernel()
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
}
