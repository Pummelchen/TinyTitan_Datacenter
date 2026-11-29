import Foundation
import TTDDPackage

/// Phase B1 predictive slice prefetcher: tracks recent top-K routing transitions
/// and issues asynchronous NVMe prefetch requests for layer `l + 1` while layer `l` computes.
public final class PredictivePrefetcher: @unchecked Sendable {
    private let lock = NSLock()
    private var lastRoutedByLayer: [[Int]]
    private let layerCount: Int
    public private(set) var prefetchesIssued: Int = 0
    public private(set) var prefetchHits: Int = 0

    public init(layerCount: Int = 48) {
        self.layerCount = layerCount
        self.lastRoutedByLayer = Array(repeating: [], count: layerCount)
    }

    /// Records the actual experts routed at `layer` and returns the predicted expert IDs
    /// for `layer + 1` based on the previous token's routing at `layer + 1` (temporal locality).
    public func recordAndPredictNext(layer: Int, routedExperts: [Int], maxPrefetch: Int = 6) -> [ExpertKey] {
        lock.lock()
        defer { lock.unlock() }
        if layer >= 0 && layer < layerCount {
            let prev = Set(lastRoutedByLayer[layer])
            for e in routedExperts where prev.contains(e) {
                prefetchHits += 1
            }
            lastRoutedByLayer[layer] = routedExperts
        }
        let nextLayer = layer + 1
        guard nextLayer < layerCount else { return [] }
        let candidates = Array(lastRoutedByLayer[nextLayer].prefix(maxPrefetch))
        prefetchesIssued += candidates.count
        return candidates.map { ExpertKey(layer: UInt8(nextLayer), expert: UInt16($0)) }
    }
}
