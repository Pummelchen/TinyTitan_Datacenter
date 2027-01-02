import Foundation
import XCTest
@testable import TTDDv3

final class V2TreeRejectionSamplerTests: XCTestCase {
    private let greedy = V2SamplingParameters(temperature: 0)

    private func row(vocabulary: Int, argmax: Int) -> [Float] {
        var result = [Float](repeating: -8, count: vocabulary)
        for index in result.indices {
            result[index] = Float((index * 7 + 3) % 11) * 0.01
        }
        result[argmax] = 20
        return result
    }

    private func logits(from probabilities: [Float]) -> [Float] {
        probabilities.map { $0 > 0 ? log($0) : -Float.infinity }
    }

    /// Root has two leaf children. This keeps the empirical first emitted token
    /// independent of any later eclipse/bonus sampling at a deeper node.
    private func twoLeafTree() -> V2TreeTemplate {
        V2TreeTemplate(
            activeSessionRange: 1...1,
            treeWidthV: 3,
            draftHopsK: 1,
            nodeNames: ["t0", "d1a", "d1b"],
            parentIdx: [-1, 0, 0],
            depthOffset: [0, 1, 1],
            isPrimarySpine: [true, true, false],
            anc1: [-1, 0, 0],
            anc2: [-2, -1, -1],
            anc3: [-3, -2, -2]
        )
    }

    private func sampleDraftPair(
        from proposal: [Float],
        seed: UInt64
    ) throws -> (first: Int, second: Int) {
        var draftRNG = V2TreeRejectionSampler(seed: seed)
        let first = try draftRNG.sampleToken(from: proposal)
        let secondProposal = try V2TreeRejectionSampler.conditionedWithoutReplacement(
            proposal, excludingTokens: [first]
        )
        let second = try draftRNG.sampleToken(from: secondProposal)
        return (first, second)
    }

    func testGreedyFollowsEitherSymmetricBranchAndKeepsCorrectContext() throws {
        let tree = V2SpeculativeTree.multiSessionV5
        let draftTokens = [10, 20, 30, 40, 50]
        // Root selects d1b (node 2), then d2b (node 4), then emits a leaf bonus.
        let targetLogits = [
            row(vocabulary: 64, argmax: 30),
            row(vocabulary: 64, argmax: 40),
            row(vocabulary: 64, argmax: 50),
            row(vocabulary: 64, argmax: 20),
            row(vocabulary: 64, argmax: 60)
        ]
        var sampler = V2TreeRejectionSampler(seed: 0x1234)
        let result = try sampler.verify(
            tree: tree,
            draftTokens: draftTokens,
            targetLogits: targetLogits,
            parameters: greedy
        )

        XCTAssertEqual(result.acceptedNodes, [2, 4])
        XCTAssertEqual(result.acceptedDraftTokens, [30, 50])
        XCTAssertEqual(result.bonusToken, 60)
        XCTAssertEqual(result.acceptedTokens, [30, 50, 60])
        XCTAssertEqual(result.committedContextNodes, [0, 2, 4])
        XCTAssertEqual(result.committedContextTokens, [10, 30, 50])
        XCTAssertEqual(result.acceptedCount, 3)
        XCTAssertFalse(result.isCorrection)
        XCTAssertEqual(result.rngStateAfter, sampler.rng.state)

        // A root mismatch emits only the exact target correction and retains only t0.
        var correcting = V2TreeRejectionSampler(seed: 0x1234)
        let correction = try correcting.verify(
            tree: tree,
            draftTokens: draftTokens,
            targetLogits: [
                row(vocabulary: 64, argmax: 61),
                row(vocabulary: 64, argmax: 40),
                row(vocabulary: 64, argmax: 10),
                row(vocabulary: 64, argmax: 20),
                row(vocabulary: 64, argmax: 60)
            ],
            parameters: greedy
        )
        XCTAssertTrue(correction.isCorrection)
        XCTAssertEqual(correction.acceptedNodes, [])
        XCTAssertEqual(correction.acceptedTokens, [61])
        XCTAssertEqual(correction.committedContextNodes, [0])
        XCTAssertEqual(correction.committedContextTokens, [10])
    }

    /// Synthetic K=0 reference: a deterministic next-token function, not a model
    /// quality claim. Four independent rank-state samplers must still be identical.
    func testSyntheticGreedyParity512TokensAcrossFourRankStates() throws {
        let vocabulary = 32
        func referenceLogits(token: Int) -> [Float] {
            var logits = [Float](repeating: -20, count: vocabulary)
            for index in 0..<vocabulary {
                logits[index] = Float((index * 13 + token * 7 + index / 3) % 17) * 0.1
            }
            let peak = (token * 11 + 3) % vocabulary
            logits[peak] += 5
            return logits
        }
        func referenceArgmax(token: Int) -> Int {
            let logits = referenceLogits(token: token)
            return logits.indices.max { logits[$0] < logits[$1] }!
        }

        var reference: [Int] = []
        var referenceCurrent = 7
        // Three extra reference tokens let the final speculative step overshoot 512
        // without making the per-step expected range invalid.
        while reference.count < 515 {
            let next = referenceArgmax(token: referenceCurrent)
            reference.append(next)
            referenceCurrent = next
        }

        let tree = V2SpeculativeTree.multiSessionV5
        var emitted: [Int] = []
        var current = 7
        var steps = 0
        while emitted.count < 512 {
            let draftTokens = [
                current,
                (current + 1) % vocabulary,
                (current + 2) % vocabulary,
                (current * 3 + 1) % vocabulary,
                (current * 3 + 2) % vocabulary
            ]
            let targetLogits = draftTokens.map { referenceLogits(token: $0) }
            let prepared = try V2TreeRejectionSampler.prepare(
                tree: tree,
                draftTokens: draftTokens,
                targetLogits: targetLogits,
                parameters: greedy
            )
            var rankSamplers = (0..<4).map { _ in V2TreeRejectionSampler(seed: 0xABCDEF) }
            var results: [V2TreeVerifyResult] = []
            for rank in 0..<4 {
                results.append(try rankSamplers[rank].verify(prepared))
            }
            for rank in 1..<4 {
                XCTAssertEqual(results[rank], results[0], "rank \(rank), step \(steps)")
            }
            let result = results[0]
            let expectedStart = emitted.count
            let expectedPrefix = reference[expectedStart..<(expectedStart + result.acceptedCount)]
            XCTAssertEqual(result.acceptedTokens, Array(expectedPrefix), "step \(steps)")
            emitted.append(contentsOf: result.acceptedTokens)
            current = result.bonusToken
            steps += 1
        }
        XCTAssertEqual(Array(emitted.prefix(512)), Array(reference.prefix(512)))
        XCTAssertEqual(steps > 0, true)
        V2Trace.emit([
            "task": "V2-M4.3",
            "greedy_tokens": 512,
            "greedy_parity": true,
            "rank_states": 4,
            "synthetic_reference": true
        ])
    }

    func testStochasticMultiBranchResidualTVDAndRankDeterminism() throws {
        let target = [Float]([0.35, 0.25, 0.20, 0.12, 0.08])
        let proposal = [Float]([0.30, 0.25, 0.20, 0.15, 0.10])
        let parameters = V2SamplingParameters(temperature: 1, minP: 0.005)
        let targetLogits = logits(from: target)
        let proposalLogits = logits(from: proposal)
        let expected = try V2TreeRejectionSampler.normalizedDistribution(
            logits: targetLogits,
            parameters: parameters
        )
        let draftDistribution = try V2TreeRejectionSampler.normalizedDistribution(
            logits: proposalLogits,
            parameters: parameters
        )
        let tree = twoLeafTree()
        let trials = 100_000
        var counts = [Int](repeating: 0, count: target.count)

        for trial in 0..<trials {
            let seed = UInt64(trial) &* 0x9E37_79B9_7F4A_7C15 &+ 17
            let pair = try sampleDraftPair(from: draftDistribution, seed: seed)
            let draftTokens = [0, pair.first, pair.second]
            let targetRows = [targetLogits, targetLogits, targetLogits]
            let draftRows = [proposalLogits, proposalLogits, proposalLogits]
            let prepared = try V2TreeRejectionSampler.prepare(
                tree: tree,
                draftTokens: draftTokens,
                targetLogits: targetRows,
                draftLogits: draftRows,
                parameters: parameters
            )
            var seedDerivation = V2SplitMix64(seed: seed)
            let verificationSeed = seedDerivation.next()
            var verifier = V2TreeRejectionSampler(seed: verificationSeed)
            let result = try verifier.verify(prepared)
            counts[result.acceptedTokens[0]] += 1

            if trial == 0 {
                var rankSamplers = (0..<4).map { _ in
                    V2TreeRejectionSampler(seed: verificationSeed)
                }
                var rankResults: [V2TreeVerifyResult] = []
                for rank in 0..<4 {
                    rankResults.append(try rankSamplers[rank].verify(prepared))
                }
                for rank in 1..<4 {
                    XCTAssertEqual(rankResults[rank], rankResults[0])
                    XCTAssertEqual(rankResults[rank].rngStateAfter, rankResults[0].rngStateAfter)
                }
            }
        }

        var tvd = 0.0
        for token in target.indices {
            let empirical = Double(counts[token]) / Double(trials)
            tvd += abs(empirical - Double(expected[token]))
        }
        tvd *= 0.5
        XCTAssertLessThan(tvd, 0.008, "empirical TVD=\(tvd), counts=\(counts)")
        V2Trace.emit([
            "task": "V2-M4.3",
            "stochastic_trials": trials,
            "tvd": tvd,
            "temperature": 1.0,
            "min_p": 0.005,
            "rank_states": 4,
            "synthetic_distribution": true
        ])
    }

    func testCommitUsesCommittedInputsAndValidatesBeforeMutation() throws {
        let tree = V2SpeculativeTree.multiSessionV5
        let draftTokens = [10, 20, 30, 40, 50]
        let targetLogits = [
            row(vocabulary: 64, argmax: 30),
            row(vocabulary: 64, argmax: 40),
            row(vocabulary: 64, argmax: 50),
            row(vocabulary: 64, argmax: 20),
            row(vocabulary: 64, argmax: 60)
        ]
        var resultSampler = V2TreeRejectionSampler(seed: 1)
        let result = try resultSampler.verify(
            tree: tree,
            draftTokens: draftTokens,
            targetLogits: targetLogits,
            parameters: greedy
        )
        let state = V2TreeCommitState(
            sessionID: 2,
            spineGDPSlot: 7,
            scratchGDPSlots: [20, 21, 22, 23],
            initialHistory: [99, 98, 97, 96],
            initialTokenPosition: 100
        )
        let telemetry = try state.commit(result)
        XCTAssertEqual(telemetry.spineGDPSlotBefore, 7)
        XCTAssertEqual(telemetry.spineGDPSlotAfter, 23)
        XCTAssertEqual(state.scratchGDPSlots, [20, 21, 22, 7])
        XCTAssertTrue(telemetry.gdpSlotSwapped)
        // [t0, d1b, d2b] = [10, 30, 50], not the emitted bonus [30, 50, 60].
        XCTAssertEqual(state.conv1DHistory, [50, 30, 10])
        XCTAssertEqual(telemetry.conv1DHistoryAfter, [50, 30, 10])
        XCTAssertEqual(state.tailTokenPosition, 103)
        XCTAssertEqual(state.committedTokenCount, 103)
        XCTAssertEqual(state.emittedTokenCount, 3)
        XCTAssertEqual(telemetry.kvBytesCopied, 0)

        let invalid = V2TreeVerifyResult(
            treeWidthV: result.treeWidthV,
            acceptedNodes: result.acceptedNodes,
            acceptedDraftTokens: result.acceptedDraftTokens,
            bonusToken: result.bonusToken,
            committedContextTokens: [10, 30, 51],
            isCorrection: result.isCorrection,
            rngStateAfter: result.rngStateAfter
        )
        XCTAssertThrowsError(try state.commit(invalid)) { error in
            XCTAssertEqual(error as? V2TreeSamplingError, .invalidVerifyResult)
        }
        XCTAssertEqual(state.tailTokenPosition, 103)
        XCTAssertEqual(state.spineGDPSlot, 23)
    }

    func testSafeCompactionCallbackAndBoundedKVRows() throws {
        let tree = V2SpeculativeTree.multiSessionV5
        let draftTokens = [10, 20, 30, 40, 50]
        let targetLogits = [
            row(vocabulary: 64, argmax: 30),
            row(vocabulary: 64, argmax: 40),
            row(vocabulary: 64, argmax: 50),
            row(vocabulary: 64, argmax: 20),
            row(vocabulary: 64, argmax: 60)
        ]
        var resultSampler = V2TreeRejectionSampler(seed: 1)
        let result = try resultSampler.verify(
            tree: tree,
            draftTokens: draftTokens,
            targetLogits: targetLogits,
            parameters: greedy
        )
        let state = V2TreeCommitState(
            sessionID: 0,
            spineGDPSlot: 7,
            scratchGDPSlots: [20, 21, 22, 23]
        )
        var callbackSawResult = false
        let telemetry = try state.commit(result) { verified in
            callbackSawResult = verified == result
            return 123
        }
        XCTAssertTrue(callbackSawResult)
        XCTAssertEqual(telemetry.kvBytesCopied, 123)
        XCTAssertEqual(state.kvBytesCopiedTotal, 123)

        let rowBytes = V2TreeKVCompactor.nodeRowBytes
        let stride = rowBytes + 16
        var source = [UInt8](repeating: 0, count: 5 * stride)
        for node in 0..<5 {
            for byte in 0..<rowBytes {
                source[node * stride + byte] = UInt8((node * 31 + byte) % 251)
            }
        }
        var destination = [UInt8](repeating: 0xEE, count: 4 * rowBytes)
        var copied = 0
        try source.withUnsafeBytes { sourceBuffer in
            try destination.withUnsafeMutableBytes { destinationBuffer in
                copied = try state.compactAcceptedKVRows(
                    result: result,
                    sourceNodeRows: sourceBuffer.baseAddress,
                    sourceNodeStrideBytes: stride,
                    destinationTailPage: destinationBuffer.baseAddress,
                    destinationTokenOffset: 1,
                    pageCapacityTokens: 4
                )
            }
        }
        XCTAssertEqual(copied, 3 * rowBytes)
        XCTAssertEqual(state.kvBytesCopiedTotal, UInt64(123 + copied))
        for (slot, node) in result.committedContextNodes.enumerated() {
            for byte in 0..<rowBytes {
                XCTAssertEqual(
                    destination[(slot + 1) * rowBytes + byte],
                    source[node * stride + byte],
                    "slot=\(slot), node=\(node), byte=\(byte)"
                )
            }
        }
        XCTAssertTrue(destination.prefix(rowBytes).allSatisfy { $0 == 0xEE })

        XCTAssertThrowsError(try state.compactAcceptedKVRows(
            result: result,
            sourceNodeRows: nil,
            destinationTailPage: nil
        ))

        // Destination row 2 overlaps source node 2. Staging must preserve the original
        // source rows even though the first destination write overwrites that source.
        var overlapping = [UInt8](repeating: 0, count: 5 * rowBytes)
        for node in 0..<5 {
            for byte in 0..<rowBytes {
                overlapping[node * rowBytes + byte] = UInt8((node * 17 + byte) % 239)
            }
        }
        let original0 = Array(overlapping.prefix(rowBytes))
        let original2 = Array(overlapping[rowBytes * 2..<rowBytes * 3])
        let original4 = Array(overlapping[rowBytes * 4..<rowBytes * 5])
        try overlapping.withUnsafeMutableBytes { buffer in
            _ = try V2TreeKVCompactor.copyAcceptedRows(
                result: result,
                sourceNodeRows: buffer.baseAddress,
                destinationTailPage: buffer.baseAddress,
                destinationTokenOffset: 2,
                pageCapacityTokens: 5
            )
        }
        XCTAssertEqual(Array(overlapping[rowBytes * 2..<rowBytes * 3]), original0)
        XCTAssertEqual(Array(overlapping[rowBytes * 3..<rowBytes * 4]), original2)
        XCTAssertEqual(Array(overlapping[rowBytes * 4..<rowBytes * 5]), original4)

        // A callback may use the state compactor itself. NSRecursiveLock permits this path,
        // and the nested byte count must be added exactly once by the outer commit.
        let nestedState = V2TreeCommitState(
            sessionID: 0,
            spineGDPSlot: 7,
            scratchGDPSlots: [20, 21, 22, 23]
        )
        var nestedBytes = 0
        try source.withUnsafeBytes { sourceBuffer in
            try destination.withUnsafeMutableBytes { destinationBuffer in
                let nestedTelemetry = try nestedState.commit(result) { verified in
                    try nestedState.compactAcceptedKVRows(
                        result: verified,
                        sourceNodeRows: sourceBuffer.baseAddress,
                        sourceNodeStrideBytes: stride,
                        destinationTailPage: destinationBuffer.baseAddress
                    )
                }
                nestedBytes = nestedTelemetry.kvBytesCopied
            }
        }
        XCTAssertEqual(nestedBytes, 3 * rowBytes)
        XCTAssertEqual(nestedState.kvBytesCopiedTotal, UInt64(nestedBytes))
    }

    func testDistributionValidationAndZeroProposalDraftAreFailClosed() throws {
        let tree = twoLeafTree()
        let target = [Float]([0.5, 0.3, 0.2])
        let proposal = [Float]([0.6, 0.4, 0.0])
        let parameters = V2SamplingParameters(temperature: 1)
        XCTAssertThrowsError(try V2TreeRejectionSampler.prepare(
            tree: tree,
            draftTokens: [0, 2, 1],
            targetLogits: [logits(from: target), logits(from: target), logits(from: target)],
            draftLogits: [logits(from: proposal), logits(from: proposal), logits(from: proposal)],
            parameters: parameters
        ))
        var invalidSampler = V2TreeRejectionSampler(seed: 1)
        XCTAssertThrowsError(try invalidSampler.sampleToken(from: [0, -1, 2]))
        let masked = try V2TreeRejectionSampler.normalizedDistribution(
            logits: [1, 3, 2],
            parameters: V2SamplingParameters(temperature: 0, grammarMask: [true, false, true])
        )
        XCTAssertEqual(masked, [0, 0, 1])
    }

    /// Real 4-Rank 512-Token `stepDecodeTreeMTP` (`V = 6`) vs `stepDecodeK0` (`100%` Greedy Bit-Exact Token Sequence Parity!) Hardware Gate (`V2-M4.3`).
    func testHardwareFourRank512TokenRealModelGreedyParityGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 across all 4 ranks to run real-model 512-token Tree-MTP vs K=0 greedy parity gate")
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

        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )

        let prompt = [1, 1_045, 2_319, 4_112, 819, 3_709, 5_513, 4_961]
        let targetTokens = 512

        // 1. Reference 512-token greedy sequence via `stepDecodeK0`
        try runner.openSession(0, seed: 0x2026_1229_4300)
        var k0Next = try runner.prefillSession(sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
        var k0Seq: [Int] = [k0Next]
        while k0Seq.count < targetTokens {
            let out = try runner.stepDecodeK0(activeSessions: [(0, k0Next)])
            k0Next = out[0]
            k0Seq.append(k0Next)
        }
        try runner.closeSession(0)

        // 2. Speculative `Tree-MTP v3` (`V = 6`) 512-token greedy sequence via `stepDecodeTreeMTP`
        try runner.openSession(1, seed: 0x2026_1229_4300)
        var mtpNext = try runner.prefillSession(sessionID: 1, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
        var mtpSeq: [Int] = [mtpNext]
        while mtpSeq.count < targetTokens {
            let stepOut = try runner.stepDecodeTreeMTP(
                activeSessions: [.init(sessionID: 1, rootTokenID: mtpNext, sampling: greedy)]
            )
            let res = stepOut.sessionResults[0]
            mtpSeq.append(contentsOf: res.acceptedTokens)
            mtpNext = res.bonusToken
        }
        try runner.closeSession(1)

        let ref512 = Array(k0Seq.prefix(targetTokens))
        let cand512 = Array(mtpSeq.prefix(targetTokens))
        let exactParity = (ref512 == cand512)

        V2Trace.emit([
            "task": "V2-M4.3",
            "rank": rank,
            "greedy_tokens": targetTokens,
            "greedy_parity": exactParity,
            "synthetic_reference": false
        ])
        XCTAssertEqual(cand512, ref512, "Real-model 512-token Tree-MTP v3 greedy sequence diverged from K=0!")
    }

    func testMinPPruneMatchesUnprunedDistributionBitExact() throws {
        var rng: UInt32 = 0x1234_9876
        func nextF() -> Float {
            rng = rng &* 1_664_525 &+ 1_013_904_223
            return Float(Int(rng >> 16) % 4001 - 2000) / 200.0
        }
        let vocab = 2_048
        var logits = [Float](repeating: 0, count: vocab)
        for i in logits.indices { logits[i] = nextF() }
        logits[17] = 9.5
        logits[900] = 9.0
        for minP: Float in [0.0, 0.005, 0.1, 0.5] {
            let got = try V2TreeRejectionSampler.normalizedDistribution(
                logits: logits,
                parameters: V2SamplingParameters(temperature: 1.0, minP: minP)
            )
            // Reference: full unpruned double math.
            let invT = 1.0
            let maximum = logits.max()!
            var weights = [Double](repeating: 0, count: vocab)
            var maxWeight = 0.0
            for i in logits.indices {
                let w = exp((Double(logits[i]) - Double(maximum)) * invT)
                if w.isFinite, w > 0 {
                    weights[i] = w
                    if w > maxWeight { maxWeight = w }
                }
            }
            let threshold = maxWeight * Double(minP)
            var total = 0.0
            for i in weights.indices {
                if weights[i] < threshold { weights[i] = 0 } else { total += weights[i] }
            }
            var expected = [Float](repeating: 0, count: vocab)
            for i in expected.indices where weights[i] > 0 {
                expected[i] = Float(weights[i] * (1.0 / total))
            }
            XCTAssertEqual(got, expected, "min_p prune mismatch at minP=\(minP)")
        }
    }

    func testPrepareReusesScratchAcrossNodesBitExact() throws {
        let tree = twoLeafTree()
        let vocab = 96
        var rng: UInt32 = 0x55AA_1234
        func nextF() -> Float {
            rng = rng &* 1_664_525 &+ 1_013_904_223
            return Float(Int(rng >> 16) % 4001 - 2000) / 200.0
        }
        var targetLogits: [[Float]] = []
        for node in 0..<3 {
            var row = [Float](repeating: 0, count: vocab)
            for i in row.indices { row[i] = nextF() - Float(node * 2) }
            row[node * 7 + 3] = Float(10 - node * 3)
            targetLogits.append(row)
        }
        var proposalLogits: [[Float]] = []
        for node in 0..<3 {
            var row = [Float](repeating: 0, count: vocab)
            for i in row.indices { row[i] = nextF() }
            row[11 + node] = 8
            proposalLogits.append(row)
        }
        let params = V2SamplingParameters(temperature: 1.0, minP: 0.005)
        let proposal0 = try V2TreeRejectionSampler.normalizedDistribution(
            logits: proposalLogits[0], parameters: params
        )
        let proposal1 = try V2TreeRejectionSampler.normalizedDistribution(
            logits: proposalLogits[1], parameters: params
        )
        let draftTokens = [0, 11, 12]
        let prepared = try V2TreeRejectionSampler.prepare(
            tree: tree,
            draftTokens: draftTokens,
            targetLogits: targetLogits,
            proposalDistributions: [1: proposal0, 2: proposal1],
            parameters: params
        )
        for node in 0..<3 {
            let expected = try V2TreeRejectionSampler.normalizedDistribution(
                logits: targetLogits[node], parameters: params
            )
            XCTAssertEqual(prepared.targetProbabilities[node], expected, "node \(node) distribution mismatch")
        }
    }

    func testStreamingLastChildResidualSamplingMatchesReferenceBitExact() throws {
        let tree = twoLeafTree()
        let vocab = 48
        var target: [[Float]] = []
        for rowIdx in 0..<3 {
            var row = [Float](repeating: -100, count: vocab)
            row[7 + rowIdx] = 10
            target.append(row)
        }
        var p1 = [Float](repeating: 0, count: vocab)
        p1[5] = 1
        var p2 = [Float](repeating: 0, count: vocab)
        p2[6] = 1
        let params = V2SamplingParameters(temperature: 1.0, minP: 0.005)
        let seed: UInt64 = 0xCAFE_5300
        var sampler = V2TreeRejectionSampler(seed: seed)
        let result = try sampler.verify(
            tree: tree,
            draftTokens: [0, 5, 6],
            targetLogits: target,
            proposalDistributions: [1: p1, 2: p2],
            parameters: params
        )
        // Reference: explicit residualDistribution + sampleToken path.
        let prepared = try V2TreeRejectionSampler.prepare(
            tree: tree,
            draftTokens: [0, 5, 6],
            targetLogits: target,
            proposalDistributions: [1: p1, 2: p2],
            parameters: params
        )
        var ref = V2TreeRejectionSampler(seed: seed)
        let q1 = prepared.proposalProbabilities[1]!
        let q2 = prepared.proposalProbabilities[2]!
        let p0 = prepared.targetProbabilities[0]
        _ = ref.rng.nextFloat01() // child 1 reject draw
        let r1 = try V2TreeRejectionSampler.residualDistribution(target: p0, proposal: q1, childNode: 1)
        _ = ref.rng.nextFloat01() // child 2 reject draw
        let r2 = try V2TreeRejectionSampler.residualDistribution(target: r1, proposal: q2, childNode: 2)
        let bonus = try ref.sampleToken(from: r2)
        XCTAssertTrue(result.isCorrection)
        XCTAssertEqual(result.acceptedDraftTokens, [])
        XCTAssertEqual(result.bonusToken, bonus)
        XCTAssertEqual(result.rngStateAfter, ref.rng.state)
    }
}
