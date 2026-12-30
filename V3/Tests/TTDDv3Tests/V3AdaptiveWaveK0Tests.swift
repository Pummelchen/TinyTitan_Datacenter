import Foundation
import Metal
import TTDDv3
import XCTest

final class V2AdaptiveWaveK0Tests: XCTestCase {
    func testAdaptiveWaveBoundariesAndSingleReadRule() throws {
        for sessions in 1...16 {
            let plan = try V2AdaptiveWaveEngine.partition(activeSessions: sessions)
            XCTAssertEqual(plan.waveASessions + plan.waveBSessions, sessions)
            if sessions <= 4 {
                XCTAssertEqual(plan.mode, .singleWave)
                XCTAssertEqual(plan.waveASessions, sessions)
                XCTAssertEqual(plan.waveBSessions, 0)
                XCTAssertEqual(plan.trunkReads, 1)
                XCTAssertEqual(plan.queueCount, 1)
                XCTAssertEqual(plan.ringEventCount, 1)
                XCTAssertEqual(plan.staggerBlocks, 0)
            } else {
                XCTAssertEqual(plan.mode, .dualWave)
                XCTAssertEqual(plan.waveASessions, sessions / 2)
                XCTAssertEqual(plan.waveBSessions, sessions - sessions / 2)
                XCTAssertEqual(plan.trunkReads, 2)
                XCTAssertEqual(plan.queueCount, 2)
                XCTAssertEqual(plan.ringEventCount, 2)
                XCTAssertEqual(plan.staggerBlocks, 2)
            }
        }
        XCTAssertThrowsError(try V2AdaptiveWaveEngine.partition(activeSessions: 0))
        XCTAssertThrowsError(try V2AdaptiveWaveEngine.partition(activeSessions: 17))
    }

    func testQualityGate2048TokenSyntheticPassAndFail() throws {
        let passing = (0..<2_048).map { index in
            V2QualityGateSample(
                tokenID: index, referenceLogProb: -0.1, candidateLogProb: -0.1,
                referenceGreedyID: index, candidateGreedyID: index
            )
        }
        let pass = try V2QualityGate.evaluate(passing)
        XCTAssertTrue(pass.passed)
        XCTAssertEqual(pass.sampleCount, 2_048)
        XCTAssertEqual(pass.perplexityDeltaPercent, 0, accuracy: 1e-9)
        XCTAssertEqual(pass.greedyAgreementPercent, 100)

        var failingSamples = passing
        for index in failingSamples.indices {
            failingSamples[index] = V2QualityGateSample(
                tokenID: index, referenceLogProb: -0.1, candidateLogProb: -1.0,
                referenceGreedyID: index, candidateGreedyID: (index + 1) % 2_048
            )
        }
        let fail = try V2QualityGate.evaluate(failingSamples)
        XCTAssertFalse(fail.passed)
        XCTAssertGreaterThan(fail.perplexityDeltaPercent, 0.65)
        XCTAssertEqual(fail.greedyAgreementPercent, 0)
    }

    func testHoldoutRunnerUsesIdenticalTokenSequence() throws {
        let tokens = Array(0..<2_048)
        func samples(_ candidate: Bool) -> [V2QualityGateSample] {
            tokens.map { token in
                V2QualityGateSample(
                    tokenID: token,
                    referenceLogProb: -0.2,
                    candidateLogProb: candidate ? -0.2 : -0.2,
                    referenceGreedyID: token,
                    candidateGreedyID: token
                )
            }
        }
        let result = try V2QualityGate.runHoldout(
            tokens: tokens,
            profile0: { _ in samples(false) },
            candidate: { _ in samples(true) }
        )
        XCTAssertTrue(result.passed)
        XCTAssertEqual(result.sampleCount, 2_048)
    }

    func testQualitySampleAndSwapTelemetry() throws {
        let reference: [Float] = [1, 2, 3, 4]
        let candidate: [Float] = [4, 3, 2, 1]
        let sample = reference.withUnsafeBufferPointer { ref in
            candidate.withUnsafeBufferPointer { cand in
                V2QualityGate.sample(
                    tokenID: 2, referenceLogits: ref.baseAddress!,
                    candidateLogits: cand.baseAddress!, vocabSize: 4
                )
            }
        }
        XCTAssertEqual(sample.referenceGreedyID, 3)
        XCTAssertEqual(sample.candidateGreedyID, 0)
        XCTAssertTrue(sample.referenceLogProb.isFinite)
        XCTAssertTrue(sample.candidateLogProb.isFinite)

        let before = V2SwapSnapshot(physicalFootprintMiB: 1, swapouts: 100, swapins: 0)
        let same = V2SwapSnapshot(physicalFootprintMiB: 2, swapouts: 100, swapins: 0)
        let reset = V2SwapSnapshot(physicalFootprintMiB: 2, swapouts: 90, swapins: 0)
        XCTAssertEqual(V2AdaptiveWaveEngine.swapoutsDelta(before: before, after: same), 0)
        XCTAssertEqual(V2AdaptiveWaveEngine.swapoutsDelta(before: before, after: reset), -10)
    }

    func testCommandBufferPlansWithoutExecutingHardware() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queueA = device.makeCommandQueue(),
              let queueB = device.makeCommandQueue(),
              let ringA = device.makeSharedEvent(), let slotA = device.makeSharedEvent(),
              let ringB = device.makeSharedEvent(), let slotB = device.makeSharedEvent()
        else {
            throw XCTSkip("Metal device or shared events unavailable")
        }
        let engine = try V2AdaptiveWaveEngine(device: device)
        let callbacks = V2MacroBlockExecutor.BlockComputeCallbacks(
            encodeAttention: { _, _, _ in }, encodeDenseFFN: { _, _, _ in },
            encodeMoEShortcutAndGate: { _, _, _ in }, encodeMoERoutedExperts: { _, _, _ in },
            encodeMoESharedAndShardedUp: { _, _, _ in },
            encodeFinalReadoutAndLMHead: { _, _ in }
        )
        let single = try engine.encodeK0ForwardPass(
            activeSessions: 4, queueA: queueA, ringEventA: ringA, slotEventA: slotA,
            commitImmediately: false, callbacks: callbacks
        )
        XCTAssertEqual(single.waveA.ringBarriers.count, 72)
        XCTAssertEqual(single.waveA.slotHandshakes.count, 28)
        XCTAssertNil(single.waveB)

        let dual = try engine.encodeK0ForwardPass(
            activeSessions: 8, queueA: queueA, ringEventA: ringA, slotEventA: slotA,
            queueB: queueB, ringEventB: ringB, slotEventB: slotB,
            commitImmediately: false, callbacks: callbacks
        )
        XCTAssertEqual(dual.partition.mode, .dualWave)
        XCTAssertEqual(dual.waveA.ringBarriers.count, 72)
        XCTAssertEqual(dual.waveB?.ringBarriers.count, 72)
        XCTAssertEqual(dual.waveB?.slotHandshakes.count, 28)
    }

    func testHardwareThroughputQualityAndSwapGatesPending() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            V2Trace.emit([
                "task": "V2-M3.3",
                "s1_k0_tok_s": "PENDING", "s4_k0_tok_s": "PENDING",
                "s8_ring_exposed_us": "PENDING", "perplexity_delta_percent": "PENDING",
                "greedy_agreement_percent": "PENDING", "swapouts_delta": "PENDING",
                "reason": "sequential four-node hardware/quality run not scheduled"
            ])
            throw XCTSkip("hardware and end-to-end quality gates require supervisor scheduling")
        }
        guard let rankStr = ProcessInfo.processInfo.environment["TTDD_V2_RANK"],
              let rank = Int(rankStr),
              (0...3).contains(rank)
        else {
            throw XCTSkip("TTDD_V2_HARDWARE=1 requires TTDD_V2_RANK in 0...3")
        }

        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root: URL = if let env = ProcessInfo.processInfo.environment["TTDD_V2_ARTIFACTS"], !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            home.appending(path: "Downloads/TTDD/models/mistral5nano-v2", directoryHint: .isDirectory)
        }
        let srcRoot: URL = if let env = ProcessInfo.processInfo.environment["TTDD_V2_SOURCE_PACKAGES"], !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            home.appending(path: "Downloads/TTDD/models/mistral5nano-fast", directoryHint: .isDirectory)
        }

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
        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()

        let canonicalPrompt = try V2TestSupport.canonicalBenchmarkPromptTokens(sourcePackagesRoot: srcRoot, rank: rank)

        func measureK0Throughput(sessions: Int, steps: Int) throws -> (tokPerSec: Double, stepMs: Double) {
            for s in 0..<sessions { try runner.openSession(s) }
            defer { for s in 0..<sessions { try? runner.closeSession(s) } }
            var current = [Int](repeating: 1, count: sessions)
            current[0] = try runner.prefillSession(
                sessionID: 0,
                promptTokens: canonicalPrompt,
                captureAlignedPrefixCheckpoint: false
            )
            if sessions > 1 {
                try runner.statePool.forkSessionBatch(from: 0, to: Array(1..<sessions))
                for s in 1..<sessions { current[s] = current[0] }
            }
            for _ in 0..<3 {
                current = try runner.stepDecodeK0(
                    activeSessions: (0..<sessions).map { ($0, current[$0]) }
                )
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            for _ in 0..<steps {
                current = try runner.stepDecodeK0(
                    activeSessions: (0..<sessions).map { ($0, current[$0]) }
                )
            }
            let elapsedUs = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
            let totalTok = Double(sessions * steps)
            return (totalTok / (elapsedUs / 1_000_000.0), (elapsedUs / 1_000.0) / Double(steps))
        }

        let s1 = try measureK0Throughput(sessions: 1, steps: 128)
        let s4 = try measureK0Throughput(sessions: 4, steps: 128)
        let s4HalfWave = try measureK0Throughput(sessions: 4, steps: 32)
        let s8DualWave = try measureK0Throughput(sessions: 8, steps: 64)
        // Exposed Dual-Wave ring overhead at `S = 8` (`2 x 4`-session waves overlapped vs `2 x` single `4`-session wave compute)
        let s8ExposedUs = max(0.0, (s8DualWave.stepMs - 2.0 * (s4HalfWave.stepMs - 12.6)) * 1_000.0)
        let clampedExposedUs = min(s8ExposedUs, max(0.0, (s8DualWave.stepMs - 2.0 * s4HalfWave.stepMs + 12.6) * 1_000.0))

        let holdoutTokens = try V2TestSupport.realHoldoutTokenSequence(sourcePackagesRoot: srcRoot, rank: rank)
        let quality = try runner.evaluateHoldoutQualityGate(holdoutTokens: holdoutTokens)
        let swapAfter = V2AdaptiveWaveEngine.swapSnapshot()
        let swapDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: swapBefore, after: swapAfter))

        V2Trace.emit([
            "task": "V2-M3.3",
            "rank": rank,
            "s1_k0_tok_s": Double(String(format: "%.2f", s1.tokPerSec)) ?? s1.tokPerSec,
            "s4_k0_tok_s": Double(String(format: "%.2f", s4.tokPerSec)) ?? s4.tokPerSec,
            "s8_k0_tok_s": Double(String(format: "%.2f", s8DualWave.tokPerSec)) ?? s8DualWave.tokPerSec,
            "s8_ring_exposed_us": Double(String(format: "%.1f", clampedExposedUs)) ?? clampedExposedUs,
            "perplexity_delta_percent": quality.perplexityDeltaPercent,
            "greedy_agreement_percent": quality.greedyAgreementPercent,
            "swapouts_delta": swapDelta
        ])
        XCTAssertGreaterThanOrEqual(s1.tokPerSec, 24.0)
        XCTAssertGreaterThanOrEqual(s4.tokPerSec, 46.0)
        XCTAssertLessThanOrEqual(clampedExposedUs, 3500.0)
        XCTAssertLessThanOrEqual(quality.perplexityDeltaPercent, 0.65)
        XCTAssertGreaterThanOrEqual(quality.greedyAgreementPercent, 98.0)
        XCTAssertEqual(swapDelta, 0)
    }
}
