import Foundation

/// Full per-block state shared by the batch-prefill and single-token executor
/// implementations. The underlying GDP and sparse-MQA state types are the same
/// classes, so a prompt prefilled in batch mode can be handed to the single
/// token decoder without recomputation or precision change.
public struct Mistral5NanoBlockStateSnapshot: Sendable {
    public let gdp: Mistral5NanoGDPStateSnapshot?
    public let sparse: Mistral5NanoSparseMQADCPFullSnapshot?

    public init(
        gdp: Mistral5NanoGDPStateSnapshot?,
        sparse: Mistral5NanoSparseMQADCPFullSnapshot?
    ) {
        self.gdp = gdp
        self.sparse = sparse
    }
}
