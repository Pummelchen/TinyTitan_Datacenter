import Foundation
import TTDDMemoryBandwidth

/// Samples aggregate UMA DCS read+write bandwidth through IOReport's AMC
/// counters. Used to keep the ANE/GPU prefill handoff inside the shared memory
/// controller's budget.
final class MemoryBandwidthSampler: @unchecked Sendable {
    private let handle: OpaquePointer

    init?() {
        guard let handle = ttdd_bandwidth_sampler_create() else {
            return nil
        }
        self.handle = handle
    }

    deinit {
        ttdd_bandwidth_sampler_destroy(handle)
    }

    /// Aggregate DCS bandwidth in GB/s since the previous call, or a negative
    /// value when the hardware counters are unavailable.
    func sampleGBs() -> Double {
        ttdd_bandwidth_sampler_sample_gb_s(handle)
    }
}
