import Foundation
import XCTest
import TTDDv3
import Mistral5Nano
import Package

/// Fixed benchmark-gate test injected into the build workspace outside candidate reach.
final class ShinkaGateTests: XCTestCase {
    func testShinkaGateProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_SHINKA_GATE"] == "1" else {
            throw XCTSkip("set TTDD_SHINKA_GATE=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: env["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )
        let prompt = try V2TestSupport.canonicalBenchmarkPromptTokens(sourcePackagesRoot: srcRoot, rank: rank)

        // Timed cold-session prefill of the fixed canonical prompt.
        do {
            try runner.openSession(0)
            defer { try? runner.closeSession(0) }
            let t0 = V2Trace.continuousTimeMicroseconds()
            _ = try runner.prefillSession(sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
            let el = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
            V2Trace.emit([
                "task": "V3-SHINKA-PREFILL",
                "rank": rank,
                "prompt_tokens": prompt.count,
                "prefill_ms": el / 1_000.0,
                "prefill_tok_s": Double(prompt.count) / (el / 1_000_000.0)
            ])
        }

        func measure(sessions: Int, warmup: Int, steps: Int) throws -> (tok: Double, ms: Double, seq: [Int]) {
            for s in 0..<sessions { try runner.openSession(s) }
            defer { for s in 0..<sessions { try? runner.closeSession(s) } }
            var cur = [Int](repeating: 1, count: sessions)
            cur[0] = try runner.prefillSession(sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
            if sessions > 1 {
                try runner.statePool.forkSessionBatch(from: 0, to: Array(1..<sessions))
                for s in 0..<sessions { cur[s] = cur[0] }
            }
            for _ in 0..<warmup {
                cur = try runner.stepDecodeK0(activeSessions: (0..<sessions).map { ($0, cur[$0]) })
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            var seq: [Int] = []
            var stepUs: [Double] = []
            for _ in 0..<steps {
                let ts = V2Trace.continuousTimeMicroseconds()
                cur = try runner.stepDecodeK0(activeSessions: (0..<sessions).map { ($0, cur[$0]) })
                stepUs.append(V2Trace.continuousTimeMicroseconds() - ts)
                seq.append(cur[0])
            }
            V2Trace.emit(["task": "V3-PROBE-SEQ", "rank": rank, "sessions": sessions, "seq": seq])
            V2Trace.emit(["task": "V3-SHINKA-LATENCY", "rank": rank, "sessions": sessions, "step_us": stepUs])
            let el = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
            return (
                Double(sessions * steps) / (el / 1_000_000.0),
                el / 1_000.0 / Double(steps),
                seq
            )
        }

        let warm = Int(env["TTDD_V3_PROBE_WARMUP"] ?? "") ?? 8
        let s1Steps = Int(env["TTDD_V3_PROBE_S1_STEPS"] ?? "") ?? 32
        let s4Steps = Int(env["TTDD_V3_PROBE_S4_STEPS"] ?? "") ?? 16
        let s1 = try measure(sessions: 1, warmup: warm, steps: s1Steps)
        let s4 = try measure(sessions: 4, warmup: warm, steps: s4Steps)
        V2Trace.emit([
            "task": "V3-PROBE",
            "rank": rank,
            "s1_tok_s": Double(String(format: "%.2f", s1.tok)) ?? s1.tok,
            "s1_step_ms": Double(String(format: "%.2f", s1.ms)) ?? s1.ms,
            "s4_tok_s": Double(String(format: "%.2f", s4.tok)) ?? s4.tok,
            "s4_step_ms": Double(String(format: "%.2f", s4.ms)) ?? s4.ms
        ])

        // Four-session distinct prompt streaming (fixed prompt suite).
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: srcRoot, rank: rank,
            expectedManifestDigest: nil, verifyFileDigests: false
        )
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let texts = [
            "difference swift vs c++ in detail in 10 chapters",
            "difference python vs c# in detail in 10 chapters",
            "difference rust vs go in detail in 10 chapters",
            "difference java vs kotlin in detail in 10 chapters"
        ]
        let prompts = texts.map { [1] + tokenizer.encode($0) }
        for s in 0..<4 { try runner.openSession(s) }
        defer { for s in 0..<4 { try? runner.closeSession(s) } }
        var cur = [Int](repeating: 0, count: 4)
        for s in 0..<4 {
            cur[s] = try runner.prefillSession(sessionID: s, promptTokens: prompts[s], captureAlignedPrefixCheckpoint: false)
        }
        let distinctWarm = Int(env["TTDD_V3_PROBE_DISTINCT_WARMUP"] ?? "") ?? 8
        let distinctSteps = Int(env["TTDD_V3_PROBE_DISTINCT_STEPS"] ?? "") ?? 8
        for _ in 0..<distinctWarm {
            cur = try runner.stepDecodeK0(activeSessions: (0..<4).map { ($0, cur[$0]) })
        }
        var seqs = [[Int]](repeating: [], count: 4)
        let td = V2Trace.continuousTimeMicroseconds()
        for _ in 0..<distinctSteps {
            cur = try runner.stepDecodeK0(activeSessions: (0..<4).map { ($0, cur[$0]) })
            for s in 0..<4 { seqs[s].append(cur[s]) }
        }
        let elapsedD = max(1.0, V2Trace.elapsedMicroseconds(since: td))
        V2Trace.emit([
            "task": "V3-PROBE-S4-DISTINCT",
            "rank": rank,
            "steps": distinctSteps,
            "warmup": distinctWarm,
            "s4_step_ms": elapsedD / 1_000.0 / Double(distinctSteps),
            "s4_tok_s": Double(4 * distinctSteps) / (elapsedD / 1_000_000.0),
            "prompt_token_counts": prompts.map { $0.count },
            "seqs_head": seqs
        ])
        for s in 0..<4 { try? runner.closeSession(s) }

        // Tree-MTP speculative decode probes (single-session T2.2b + four-session T3.2).
        func measureTree(sessions: Int, warmup: Int, steps: Int) throws -> (tokS: Double, stepMs: Double, emitted: Int) {
            for s in 0..<sessions { try runner.openSession(s) }
            defer { for s in 0..<sessions { try? runner.closeSession(s) } }
            var cur = [Int](repeating: 1, count: sessions)
            cur[0] = try runner.prefillSession(sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
            if sessions > 1 {
                try runner.statePool.forkSessionBatch(from: 0, to: Array(1..<sessions))
                for s in 0..<sessions { cur[s] = cur[0] }
            }
            func treeStep() throws -> Int {
                let inputs = (0..<sessions).map {
                    V2DistributedModelRunner.TreeDecodeSessionInput(
                        sessionID: $0,
                        rootTokenID: cur[$0],
                        sampling: V2SamplingParameters(temperature: 0)
                    )
                }
                let out = try runner.stepDecodeTreeMTP(activeSessions: inputs)
                for s in 0..<sessions { cur[s] = out.sessionResults[s].bonusToken }
                return out.totalEmittedTokens
            }
            for _ in 0..<warmup { _ = try treeStep() }
            let t0 = V2Trace.continuousTimeMicroseconds()
            var emitted = 0
            for _ in 0..<steps { emitted += try treeStep() }
            let el = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
            return (
                Double(emitted) / (el / 1_000_000.0),
                el / 1_000.0 / Double(max(1, steps)),
                emitted
            )
        }
        let treeWarm = Int(env["TTDD_SHINKA_TREE_WARMUP"] ?? "") ?? 2
        let treeSteps = Int(env["TTDD_SHINKA_TREE_STEPS"] ?? "") ?? 4
        let tree1 = try measureTree(sessions: 1, warmup: treeWarm, steps: treeSteps)
        V2Trace.emit([
            "task": "V3-SHINKA-TREE-MTP",
            "rank": rank,
            "sessions": 1,
            "warmup": treeWarm,
            "steps": treeSteps,
            "emitted": tree1.emitted,
            "tok_s": tree1.tokS,
            "step_ms": tree1.stepMs,
            "accept_per_step": Double(tree1.emitted) / Double(max(1, treeSteps))
        ])
        let tree4 = try measureTree(sessions: 4, warmup: treeWarm, steps: treeSteps)
        V2Trace.emit([
            "task": "V3-SHINKA-TREE-MTP",
            "rank": rank,
            "sessions": 4,
            "warmup": treeWarm,
            "steps": treeSteps,
            "emitted": tree4.emitted,
            "tok_s": tree4.tokS,
            "step_ms": tree4.stepMs,
            "accept_per_step": Double(tree4.emitted) / Double(max(1, treeSteps)) / 4.0
        ])

        // Logit/perplexity drift gate against profile-0 reference on fixed held-out tokens.
        let qualityCount = Int(env["TTDD_SHINKA_QUALITY_TOKENS"] ?? "") ?? 128
        let holdout = try V2TestSupport.realHoldoutTokenSequence(
            sourcePackagesRoot: srcRoot, rank: rank, targetEvalTokens: qualityCount
        )
        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()
        let q = try runner.evaluateHoldoutQualityGate(holdoutTokens: holdout, diagnosticTokenCount: qualityCount)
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
        XCTAssertTrue(q.passed)
        XCTAssertEqual(swapDelta, 0)
    }
}
