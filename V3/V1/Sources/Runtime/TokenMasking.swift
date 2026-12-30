import Foundation

/// A per-request constrained-decoding state owned by rank 0.
///
/// The source produces one vocabulary-wide allowed-token bitmask for each
/// generated token and consumes the token chosen by the distributed sampler.
/// It is intentionally non-throwing: a provider failure is represented by an
/// all-zero mask, which makes every rank fail the same sampling collective
/// instead of leaving worker ranks blocked in a ring broadcast.
public protocol DistributedTokenMaskSource: AnyObject, Sendable {
    /// One `UInt32` per 32 vocabulary entries, in token-ID order.
    func nextTokenMask() -> [UInt32]
    /// Advance the grammar/DFA state with the token selected by the sampler.
    func acceptToken(_ token: Int)
}
