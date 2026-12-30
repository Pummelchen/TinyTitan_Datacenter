import Foundation
import XCTest
import TTDDv3
import Mistral5Nano
import Package

final class V3QualityGateTests: XCTestCase {
    func testV3Holdout2048QualityGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_QUALITY_GATE"] == "1" else {
            throw XCTSkip("set TTDD_V3_QUALITY_GATE=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )
        let holdoutTokens = try V2TestSupport.realHoldoutTokenSequence(sourcePackagesRoot: srcRoot, rank: rank)
        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()
        let diag = Int(ProcessInfo.processInfo.environment["TTDD_V3_QUALITY_DIAG_COUNT"] ?? "")
        let q = try runner.evaluateHoldoutQualityGate(holdoutTokens: holdoutTokens, diagnosticTokenCount: diag)
        let swapAfter = V2AdaptiveWaveEngine.swapSnapshot()
        let swapDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: swapBefore, after: swapAfter))
        V2Trace.emit([
            "task": "V3-T2.1",
            "rank": rank,
            "holdout_tokens": q.sampleCount,
            "ppl_delta_pct": q.perplexityDeltaPercent,
            "greedy_agreement_pct": q.greedyAgreementPercent,
            "passed": q.passed,
            "swapouts_delta": swapDelta
        ])
        XCTAssertLessThanOrEqual(q.perplexityDeltaPercent, V2QualityGate.maximumPerplexityDeltaPercent)
        XCTAssertGreaterThanOrEqual(q.greedyAgreementPercent, V2QualityGate.minimumGreedyAgreementPercent)
        XCTAssertTrue(q.passed)
        XCTAssertEqual(swapDelta, 0)
    }
}
