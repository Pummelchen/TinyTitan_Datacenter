import XCTest
@testable import Runtime

final class MemoryBandwidthSamplerTests: XCTestCase {
    func testSamplesNonNegativeBandwidthWhenIOReportIsAvailable() throws {
        guard let sampler = MemoryBandwidthSampler() else {
            throw XCTSkip("IOReport DCS counters unavailable")
        }
        Thread.sleep(forTimeInterval: 0.1)
        let sample = sampler.sampleGBs()
        XCTAssertGreaterThanOrEqual(sample, 0)
    }
}
