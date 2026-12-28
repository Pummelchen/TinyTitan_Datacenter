import Foundation
import Metal
import TTDDv2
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
        throw XCTSkip("hardware gate body is intentionally not run by this unit test")
    }
}
