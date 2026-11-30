import Foundation

public enum UnshardedModelRunnerError: Error, Equatable, Sendable {
    case blocked([String])
}

public struct UnshardedForwardResult: Equatable, Sendable {
    public let outputToken: Int
    public let finalLogits: [Float]
}

public final class UnshardedModelRunner {
    public static let missingOperators = [
        "embeddingRepeatAndFP16ResidualInitialization",
        "pleHashGatherAndFP16StateComposition",
        "hcReadProjectionAndDownMix",
        "gdnProjectionQKL2And16To48Expansion",
        "gdnExpSoftplusBetaAndOutputProjection",
        "qsaProjectionFP16KVAndSparseAttention",
        "qsaIndexerCompositionAndFP16OutputGate",
        "hcWriteProjectionAndInjection",
        "mlpHCReadProjection",
        "wholeExpertQ4GEMVAndOrderedMoEAccumulation",
        "sharedExpertQ8GEMV",
        "finalHCMixerAndLMHeadGEMV",
    ]

    public let geometry: Qwen38Geometry
    private let weightStore: UnshardedWeightStore?

    public init(geometry: Qwen38Geometry, weightStore: UnshardedWeightStore? = nil) {
        self.geometry = geometry
        self.weightStore = weightStore
    }

    public func forward(
        token: Int,
        position: Int,
        state: UnshardedSessionState,
        trace: inout ReferenceTrace
    ) throws -> UnshardedForwardResult {
        _ = token
        _ = position
        _ = state
        _ = trace
        _ = weightStore
        throw UnshardedModelRunnerError.blocked(Self.missingOperators)
    }
}
