import Core
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import Transport
import XCTest

final class V3NanoContinuationProbeTests: XCTestCase {
    func testFourRankContinuationPiggybackParityCancelAndABBA() throws {
        guard ProcessInfo.processInfo.environment["TTDD_NANO_CONT_PROBE"] == "1" else {
            throw XCTSkip("set TTDD_NANO_CONT_PROBE=1 across all four ranks")
        }
        guard let rawRank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""),
            (0...3).contains(rawRank),
            let rank = Rank(rawValue: UInt8(rawRank))
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }

        if ProcessInfo.processInfo.environment["TTDD_RING_FP16_ANY"] == nil {
            setenv("TTDD_RING_FP16_ANY", "1", 1)
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let packageRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: packageRoot,
            rank: rawRank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let digest = Digest.sha256(Data("TTDD-Nano-Cont74-Probe".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: 4 * 1024 * 1024,
            timeoutSeconds: 600,
            forceFP32Wire: false
        )
        defer { ring.close() }
        let collectives = Mistral5NanoRingCollectives(transport: ring)
        let control = Mistral5NanoServeControl(transport: ring, rank: rawRank, worldSize: 4)
        let context = try MetalContext()
        let backend = try NanoDistributedBackend(
            reader: reader,
            collectives: collectives,
            context: context,
            contextLimit: 16_384,
            enableMultiSessionSlots: true
        )

        let prompts: [[Int]] = [
            [1] + tokenizer.encode("difference swift vs c++ in detail in 10 chapters"),
            [1] + tokenizer.encode("difference rust vs go in detail in 10 chapters"),
        ]
        let greedySampling = Mistral5NanoServeSampling(
            temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 42
        )
        let minPSampling = Mistral5NanoServeSampling(
            temperature: 0.7, topK: nil, topP: 1.0, minP: 0.05, seed: 12345
        )
        let vmBefore = MachVMStatsSnapshot.capture()

        // Helper running `steps` steady-state decode steps across `activeSlots` either with legacy per-step
        // `broadcastContinuousStep(.decodeStep(...))` (`usePiggyback == false`) or single initial broadcast +
        // piggybacked `NextStepContinuation` (`usePiggyback == true`).
        func runEpisode(
            slotCount: Int,
            sampling: Mistral5NanoServeSampling,
            steps: Int,
            usePiggyback: Bool,
            cancelSlot1AtStep: Int? = nil
        ) throws -> (seqs: [[Int]], elapsedMs: Double, broadcasts: Int) {
            var activeSlots = Array(0..<slotCount)
            var inTokens = [Int](repeating: 0, count: slotCount)
            var stepIndices = [Int](repeating: 1, count: slotCount)
            var seqs = Array(repeating: [Int](), count: slotCount)
            var broadcasts = 0

            for s in 0..<slotCount {
                if rawRank == 0 {
                    _ = try control.broadcastContinuousStep(
                        .acquireSlot(
                            slotID: s,
                            requestID: 100 + s,
                            eosID: 2,
                            allowPrefixCache: false,
                            constraintActive: false,
                            sampling: sampling
                        ))
                } else {
                    _ = try control.broadcastContinuousStep(nil)
                }
                try backend.acquireSessionSlot(
                    slotID: s,
                    requestID: 100 + s,
                    eosID: 2,
                    allowPrefixCache: false,
                    constraintActive: false,
                    maskSource: nil,
                    sampling: sampling
                )
                if rawRank == 0 {
                    _ = try control.broadcastContinuousStep(
                        .prefillChunk(
                            slotID: s,
                            tokens: prompts[s],
                            isFirstChunk: true,
                            captureSnapshotBeforeLastToken: false,
                            promoteToDecodeLRU: false,
                            hasMedia: false,
                            mediaStartIndex: 0
                        ))
                } else {
                    _ = try control.broadcastContinuousStep(nil)
                }
                try backend.prefillSlotChunk(
                    slotID: s,
                    tokens: prompts[s],
                    isFirstChunk: true,
                    captureSnapshotBeforeLastToken: false,
                    promoteToDecodeLRU: false
                )
                if rawRank == 0 {
                    _ = try control.broadcastContinuousStep(
                        .sampleInitial(slotID: s, stepIndex: 0, cancelSlot: false))
                } else {
                    _ = try control.broadcastContinuousStep(nil)
                }
                let tok0 = try XCTUnwrap(
                    try backend.sampleSlotInitialToken(slotID: s, stepIndex: 0, cancelSlot: false)
                )
                inTokens[s] = tok0
            }

            let t0 = DispatchTime.now().uptimeNanoseconds
            if !usePiggyback {
                for step in 0..<steps {
                    var cancelMask: UInt8 = 0
                    if let cStep = cancelSlot1AtStep, step == cStep, activeSlots.contains(1) {
                        cancelMask |= (1 << 1)
                    }
                    if rawRank == 0 {
                        _ = try control.broadcastContinuousStep(
                            .decodeStep(
                                activeSlots: activeSlots,
                                inputTokens: inTokens,
                                stepIndices: stepIndices,
                                cancelMask: cancelMask,
                                mtpMaxDrafts: 0
                            ))
                    } else {
                        let act = try control.broadcastContinuousStep(nil)
                        guard case let .decodeStep(rSlots, rIn, rSteps, rCancel, _) = act else {
                            XCTFail("unexpected worker action \(act)")
                            break
                        }
                        activeSlots = rSlots
                        inTokens = rIn
                        stepIndices = rSteps
                        cancelMask = rCancel
                    }
                    broadcasts += 1
                    let sampled = try backend.stepMultiSessionDecode(
                        activeSlots: activeSlots,
                        inputTokens: inTokens,
                        stepIndices: stepIndices,
                        cancelMask: cancelMask
                    )
                    var nextActive: [Int] = []
                    var nextIn: [Int] = []
                    var nextSteps: [Int] = []
                    for (lane, sid) in activeSlots.enumerated() {
                        if let tok = sampled[lane] {
                            seqs[sid].append(tok)
                            nextActive.append(sid)
                            nextIn.append(tok)
                            nextSteps.append(stepIndices[lane] + 1)
                        } else {
                            if rawRank == 0 {
                                _ = try control.broadcastContinuousStep(.releaseSlot(slotID: sid))
                            } else {
                                _ = try control.broadcastContinuousStep(nil)
                            }
                            try backend.releaseSessionSlot(slotID: sid)
                        }
                    }
                    activeSlots = nextActive
                    inTokens = nextIn
                    stepIndices = nextSteps
                    if activeSlots.isEmpty { break }
                }
            } else {
                var step = 0
                while step < steps && !activeSlots.isEmpty {
                    var cancelMask: UInt8 = 0
                    if let cStep = cancelSlot1AtStep, step == cStep, activeSlots.contains(1) {
                        cancelMask |= (1 << 1)
                    }
                    if rawRank == 0 {
                        _ = try control.broadcastContinuousStep(
                            .decodeStep(
                                activeSlots: activeSlots,
                                inputTokens: inTokens,
                                stepIndices: stepIndices,
                                cancelMask: cancelMask,
                                mtpMaxDrafts: 0
                            ))
                    } else {
                        let act = try control.broadcastContinuousStep(nil)
                        guard case let .decodeStep(rSlots, rIn, rSteps, rCancel, _) = act else {
                            XCTFail("unexpected worker action \(act)")
                            break
                        }
                        activeSlots = rSlots
                        inTokens = rIn
                        stepIndices = rSteps
                        cancelMask = rCancel
                    }
                    broadcasts += 1

                    while step < steps {
                        var expectedMask: UInt8 = 0
                        for sid in activeSlots { expectedMask |= (1 << sid) }
                        let trailer: Mistral5NanoServeControl.NextStepContinuation
                        if rawRank == 0 {
                            var nextMask: UInt8 = 0
                            if step + 1 < steps {
                                for sid in activeSlots where (cancelMask & (1 << sid)) == 0 {
                                    nextMask |= (1 << sid)
                                }
                            }
                            trailer = .init(
                                continueMask: nextMask,
                                cancelMask: cancelMask,
                                pendingAdmitFlag: 0
                            )
                        } else {
                            trailer = .none
                        }

                        let res = try backend.stepMultiSessionDecodeWithContinuation(
                            activeSlots: activeSlots,
                            inputTokens: inTokens,
                            stepIndices: stepIndices,
                            cancelMask: cancelMask,
                            localContinuation: trailer
                        )
                        step += 1

                        var nextActive: [Int] = []
                        var nextIn: [Int] = []
                        var nextSteps: [Int] = []
                        var cancelledIDs: [Int] = []
                        for (lane, sid) in activeSlots.enumerated() {
                            if let tok = res.tokens[lane] {
                                seqs[sid].append(tok)
                                nextActive.append(sid)
                                nextIn.append(tok)
                                nextSteps.append(stepIndices[lane] + 1)
                            } else {
                                cancelledIDs.append(sid)
                            }
                        }
                        for sid in cancelledIDs {
                            if rawRank == 0 {
                                _ = try control.broadcastContinuousStep(.releaseSlot(slotID: sid))
                            } else {
                                _ = try control.broadcastContinuousStep(nil)
                            }
                            try backend.releaseSessionSlot(slotID: sid)
                        }
                        activeSlots = nextActive
                        inTokens = nextIn
                        stepIndices = nextSteps

                        if !cancelledIDs.isEmpty
                            || !res.continuation.canAdvanceSteadyState(expectedActiveMask: expectedMask)
                        {
                            break
                        }
                        cancelMask = 0
                        if let cStep = cancelSlot1AtStep, step == cStep, activeSlots.contains(1) {
                            cancelMask |= (1 << 1)
                        }
                    }
                }
            }
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
            for sid in activeSlots {
                if rawRank == 0 {
                    _ = try control.broadcastContinuousStep(.releaseSlot(slotID: sid))
                } else {
                    _ = try control.broadcastContinuousStep(nil)
                }
                try backend.releaseSessionSlot(slotID: sid)
            }
            return (seqs, elapsedMs, broadcasts)
        }

        // 1. Mid-burst disconnect cancellation + survivor & stochastic `min_p` lockstep parity gate:
        let cancelLegacy = try runEpisode(
            slotCount: 2, sampling: greedySampling, steps: 12, usePiggyback: false, cancelSlot1AtStep: 5
        )
        let cancelPiggy = try runEpisode(
            slotCount: 2, sampling: greedySampling, steps: 12, usePiggyback: true, cancelSlot1AtStep: 5
        )
        XCTAssertEqual(cancelPiggy.seqs[0], cancelLegacy.seqs[0], "survivor slot 0 must match bit-for-bit after mid-burst slot-1 cancel")
        XCTAssertEqual(cancelPiggy.seqs[1], cancelLegacy.seqs[1], "cancelled slot 1 prefix before step 5 must match bit-for-bit")
        XCTAssertEqual(cancelPiggy.seqs[0].count, 12)
        XCTAssertEqual(cancelPiggy.seqs[1].count, 5)
        XCTAssertEqual(cancelPiggy.broadcasts, 2, "only 2 decodeStep broadcasts expected across 12 steps with mid-stream cancel")

        let minPLegacy = try runEpisode(slotCount: 2, sampling: minPSampling, steps: 10, usePiggyback: false)
        let minPPiggy = try runEpisode(slotCount: 2, sampling: minPSampling, steps: 10, usePiggyback: true)
        XCTAssertEqual(minPPiggy.seqs, minPLegacy.seqs, "stochastic min_p piggyback must match bit-for-bit across all 4 ranks")
        XCTAssertEqual(minPPiggy.broadcasts, 1)

        // 2. Warmup (`32` full steps so L1 expert cache reaches steady-state) + 4-pair interleaved `ABBA, BAAB, ABBA, BAAB`
        //    benchmark at `D = 1` (32 tokens/arm) and `D = 2` (32 steps = 64 tokens/arm):
        _ = try runEpisode(slotCount: 1, sampling: greedySampling, steps: 32, usePiggyback: false)
        _ = try runEpisode(slotCount: 1, sampling: greedySampling, steps: 32, usePiggyback: true)

        let stepsBench = 32
        var d1A: [Double] = []
        var d1B: [Double] = []
        var d1RefSeq: [[Int]]?
        for pair in 0..<4 {
            let order = (pair % 2 == 0) ? [false, true, true, false] : [true, false, false, true]
            for armPiggy in order {
                let r = try runEpisode(slotCount: 1, sampling: greedySampling, steps: stepsBench, usePiggyback: armPiggy)
                if let ref = d1RefSeq {
                    XCTAssertEqual(r.seqs, ref)
                } else {
                    d1RefSeq = r.seqs
                }
                let msPerStep = r.elapsedMs / Double(stepsBench)
                if armPiggy {
                    XCTAssertEqual(r.broadcasts, 1)
                    d1B.append(msPerStep)
                } else {
                    XCTAssertEqual(r.broadcasts, stepsBench)
                    d1A.append(msPerStep)
                }
            }
        }

        _ = try runEpisode(slotCount: 2, sampling: greedySampling, steps: 32, usePiggyback: false)
        _ = try runEpisode(slotCount: 2, sampling: greedySampling, steps: 32, usePiggyback: true)
        var d2A: [Double] = []
        var d2B: [Double] = []
        var d2RefSeq: [[Int]]?
        for pair in 0..<4 {
            let order = (pair % 2 == 0) ? [false, true, true, false] : [true, false, false, true]
            for armPiggy in order {
                let r = try runEpisode(slotCount: 2, sampling: greedySampling, steps: stepsBench, usePiggyback: armPiggy)
                if let ref = d2RefSeq {
                    XCTAssertEqual(r.seqs, ref)
                } else {
                    d2RefSeq = r.seqs
                }
                let msPerStep = r.elapsedMs / Double(stepsBench)
                if armPiggy {
                    XCTAssertEqual(r.broadcasts, 1)
                    d2B.append(msPerStep)
                } else {
                    XCTAssertEqual(r.broadcasts, stepsBench)
                    d2A.append(msPerStep)
                }
            }
        }

        let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmBefore)
        XCTAssertEqual(vmDelta.swapouts, 0, "rank \(rawRank) recorded swapouts=\(vmDelta.swapouts)")

        let d1AMean = d1A.reduce(0, +) / Double(d1A.count)
        let d1BMean = d1B.reduce(0, +) / Double(d1B.count)
        let d2AMean = d2A.reduce(0, +) / Double(d2A.count)
        let d2BMean = d2B.reduce(0, +) / Double(d2B.count)
        var d1Wins = 0
        var d2Wins = 0
        for i in 0..<d1A.count {
            if d1B[i] < d1A[i] { d1Wins += 1 }
            if d2B[i] < d2A[i] { d2Wins += 1 }
        }
        let d1AStr = d1A.map { String(format: "%.3f", $0) }.joined(separator: ",")
        let d1BStr = d1B.map { String(format: "%.3f", $0) }.joined(separator: ",")
        let d2AStr = d2A.map { String(format: "%.3f", $0) }.joined(separator: ",")
        let d2BStr = d2B.map { String(format: "%.3f", $0) }.joined(separator: ",")
        let line = String(
            format: "V3_IDEA_74_ABBA rank=%d swapouts=%llu D1_legacy=[%@](mean=%.3f) D1_piggy=[%@](mean=%.3f,delta=%.3f,wins=%d/%d) D2_legacy=[%@](mean=%.3f) D2_piggy=[%@](mean=%.3f,delta=%.3f,wins=%d/%d)\n",
            rawRank,
            vmDelta.swapouts,
            d1AStr, d1AMean,
            d1BStr, d1BMean, d1BMean - d1AMean, d1Wins, d1A.count,
            d2AStr, d2AMean,
            d2BStr, d2BMean, d2BMean - d2AMean, d2Wins, d2A.count
        )
        FileHandle.standardError.write(Data(line.utf8))
    }
}
