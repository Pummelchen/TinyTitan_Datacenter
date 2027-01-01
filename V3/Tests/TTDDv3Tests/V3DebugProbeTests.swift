import Foundation
import XCTest
@testable import TTDDv3

/// Temporary env-gated diagnostic probe (`TTDD_V2_DEBUG_PROBE=1`) for M4.1/M4.3/M3.3 root-cause work.
final class V2DebugProbeTests: XCTestCase {
    private let prompt = [1, 1_045, 2_319, 4_112, 819, 3_709, 5_513, 4_961]

    func testTraceDumpRequiresProbeFlag() throws {
        XCTAssertNoThrow(try V2DistributedModelRunner.validateTraceDumpEnvironment([:]))
        XCTAssertNoThrow(try V2DistributedModelRunner.validateTraceDumpEnvironment(
            ["TTDD_V3_TRACE_DUMP": "/tmp/x", "TTDD_V3_PROBE": "1"]
        ))
        XCTAssertThrowsError(try V2DistributedModelRunner.validateTraceDumpEnvironment(
            ["TTDD_V3_TRACE_DUMP": "/tmp/x"]
        ))
        XCTAssertThrowsError(try V2DistributedModelRunner.validateTraceDumpEnvironment(
            ["TTDD_V3_TRACE_DUMP": "/tmp/x", "TTDD_V3_PROBE": "0"]
        ))
    }

    func testDebugK0ProfileAndTreeMTPFirstSteps() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_DEBUG_PROBE"] == "1" else {
            throw XCTSkip("set TTDD_V2_DEBUG_PROBE=1 across all 4 ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
              (0...3).contains(rank)
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2", directoryHint: .isDirectory)
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )

        // Session 0: prefill + 4 K0 steps.
        let usePrompt = (ProcessInfo.processInfo.environment["TTDD_V2_DEBUG_CANONICAL"] == "1")
            ? try V2TestSupport.canonicalBenchmarkPromptTokens(
                sourcePackagesRoot: home.appending(path: "Downloads/TTDD/models/mistral5nano-fast", directoryHint: .isDirectory),
                rank: rank
            )
            : prompt
        try runner.openSession(0, seed: 0x2026_1229_4300)
        let p0 = try runner.prefillSession(sessionID: 0, promptTokens: usePrompt, captureAlignedPrefixCheckpoint: false)
        print("[DEBUG] rank=\(rank) s0 prefill=\(p0)")
        try runner.openSession(2)
        let p2 = try runner.prefillSession(sessionID: 2, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
        print("[DEBUG] rank=\(rank) s2 prefill=\(p2)")
        try runner.closeSession(2)
        var next0 = p0
        var seq0 = [p0]
        for i in 0..<4 {
            let out = try runner.stepDecodeK0(activeSessions: [(0, next0)])
            next0 = out[0]
            seq0.append(next0)
            print("[DEBUG] rank=\(rank) k0 step \(i)=\(next0)")
        }
        try runner.closeSession(0)

        // Session 1: prefill + 3 Tree-MTP steps (exact M4.3 sequence start).
        try runner.openSession(1, seed: 0x2026_1229_4300)
        let p1 = try runner.prefillSession(sessionID: 1, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
        print("[DEBUG] rank=\(rank) s1 prefill=\(p1)")
        var mtpNext = p1
        for i in 0..<3 {
            let out = try runner.stepDecodeTreeMTP(activeSessions: [
                .init(sessionID: 1, rootTokenID: mtpNext, sampling: V2SamplingParameters(temperature: 0))
            ])
            let res = out.sessionResults[0]
            mtpNext = res.bonusToken
            print("[DEBUG] rank=\(rank) tree step \(i) acc=\(res.acceptedTokens) bonus=\(res.bonusToken) corr=\(res.isCorrection)")
        }
        try runner.closeSession(1)

        // S = 4 K0 profile (4 steps) to compare single vs 4-session exec breakdown.
        for s in 0..<4 { try runner.openSession(s) }
        defer { for s in 0..<4 { try? runner.closeSession(s) } }
        let pS4 = try runner.prefillSession(sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
        try runner.statePool.forkSessionBatch(from: 0, to: [1, 2, 3])
        var cur = [Int](repeating: pS4, count: 4)
        for i in 0..<4 {
            cur = try runner.stepDecodeK0(activeSessions: (0..<4).map { ($0, cur[$0]) })
            print("[DEBUG] rank=\(rank) s4 k0 step \(i)=\(cur)")
        }
    }
}
