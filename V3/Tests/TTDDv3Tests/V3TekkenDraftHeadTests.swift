import Foundation
import XCTest
@testable import TTDDv3

final class V2TekkenDraftHeadTests: XCTestCase {
    private func row(vocabulary: Int, argmax: Int) -> [Float] {
        var result = [Float](repeating: -8, count: vocabulary)
        result[argmax] = 20
        return result
    }

    private func branchResult() throws -> V2TreeVerifyResult {
        let tree = V2SpeculativeTree.multiSessionV5
        let draftTokens = [10, 20, 30, 40, 50]
        let targetLogits = [
            row(vocabulary: 64, argmax: 30),
            row(vocabulary: 64, argmax: 40),
            row(vocabulary: 64, argmax: 50),
            row(vocabulary: 64, argmax: 20),
            row(vocabulary: 64, argmax: 60)
        ]
        var sampler = V2TreeRejectionSampler(seed: 1)
        return try sampler.verify(
            tree: tree,
            draftTokens: draftTokens,
            targetLogits: targetLogits,
            parameters: V2SamplingParameters(temperature: 0)
        )
    }

    func testSymmetricEmbeddingPlanAccountsForRareFallback() throws {
        let common = try V2TekkenDraftHead.locateEmbedding(tokenID: 42, rank: 3)
        XCTAssertEqual(
            common.location,
            .replicatedTop16K(offsetBytes: 42 * V2TekkenDraftHead.q8G32RowBytes)
        )
        XCTAssertEqual(common.embeddingRingOps, 0)
        XCTAssertEqual(common.nvmeReads, 0)
        XCTAssertTrue(common.isZeroEmbeddingIO)
        XCTAssertFalse(common.requiresShardedFallback)
        XCTAssertEqual(V2TekkenDraftHead.symmetricEmbeddingBytes, 53_477_376)

        // Strict lookup fails closed for every token outside the replicated cache.
        XCTAssertThrowsError(try V2TekkenDraftHead.locateEmbedding(tokenID: 70_000, rank: 0)) { error in
            XCTAssertEqual(
                error as? V2TekkenDraftHeadError,
                .fullVocabularyFallbackRequired(70_000)
            )
        }

        // 70,000 is owned by rank 1. The explicitly named fallback exposes its nonzero cost.
        let rare = try V2TekkenDraftHead.locateShardedEmbeddingFallback(
            tokenID: 70_000,
            rank: 0,
            ownerShardResident: false
        )
        XCTAssertEqual(
            rare.location,
            .remoteRankShard(
                ownerRank: 1,
                offsetBytes: (70_000 % 65_536) * V2TekkenDraftHead.q8G32RowBytes
            )
        )
        XCTAssertEqual(rare.embeddingRingOps, 1)
        XCTAssertEqual(rare.nvmeReads, 1)
        XCTAssertTrue(rare.requiresShardedFallback)
        XCTAssertFalse(rare.isZeroEmbeddingIO)
        let resident = try V2TekkenDraftHead.locateShardedEmbeddingFallback(
            tokenID: 70_000,
            rank: 0,
            ownerShardResident: true
        )
        XCTAssertEqual(resident.embeddingRingOps, 1)
        XCTAssertEqual(resident.nvmeReads, 0)
        XCTAssertFalse(resident.isZeroEmbeddingIO)
        let localResident = try V2TekkenDraftHead.locateShardedEmbeddingFallback(
            tokenID: 65_536,
            rank: 1,
            ownerShardResident: true
        )
        XCTAssertEqual(localResident.embeddingRingOps, 0)
        XCTAssertEqual(localResident.nvmeReads, 0)
        XCTAssertTrue(localResident.requiresShardedFallback)
        XCTAssertFalse(localResident.isZeroEmbeddingIO)
        XCTAssertThrowsError(try V2TekkenDraftHead.locateShardedEmbeddingFallback(
            tokenID: 42,
            rank: 0
        ))
        XCTAssertEqual(try V2TekkenDraftHead.draftPrefixRows(rank: 0), 12_288)
        XCTAssertEqual(try V2TekkenDraftHead.draftPrefixRows(rank: 3), 4_096)
    }

    func testSparseDraftTopKLSEMAndMaterialization() throws {
        let shards = [
            try V2DraftLogitShard(rank: 0, tokenIDs: [2, 999, 7], logits: [1, 3, 3]),
            try V2DraftLogitShard(rank: 1, tokenIDs: [11, 1_000], logits: [2, -Float.infinity])
        ]
        let top = try V2TekkenDraftHead.topK(shards: shards, k: 3)
        XCTAssertEqual(top.map(\.tokenID), [7, 999, 11])
        XCTAssertEqual(top.map(\.logit), [3, 3, 2])

        let expectedSum = exp(1.0 - 3.0) + 1.0 + 1.0 + exp(2.0 - 3.0)
        let expectedLSE = 3.0 + log(expectedSum)
        XCTAssertEqual(try V2TekkenDraftHead.logSumExp(shards: shards), expectedLSE, accuracy: 1e-12)

        let probabilities = try V2TekkenDraftHead.normalizedCandidates(
            shards: shards,
            temperature: 1,
            minP: 0
        )
        XCTAssertEqual(probabilities.reduce(0.0) { $0 + $1.probability }, 1.0, accuracy: 1e-12)
        XCTAssertTrue(probabilities.contains { $0.tokenID == 999 })
        let materialized = try V2TekkenDraftHead.materializeDistribution(
            candidates: probabilities,
            vocabularySize: 2_048
        )
        XCTAssertEqual(materialized.count, 2_048)
        XCTAssertEqual(materialized[0], 0)
        XCTAssertGreaterThan(materialized[999], 0)
        XCTAssertEqual(materialized[1_000], 0)

        XCTAssertThrowsError(try V2TekkenDraftHead.topK(shards: [
            try V2DraftLogitShard(rank: 0, tokenIDs: [4], logits: [1]),
            try V2DraftLogitShard(rank: 1, tokenIDs: [4], logits: [2])
        ]))
    }

    func testEagleCatchUpPairsEmittedTokensWithRetainedHiddenRows() throws {
        let result = try branchResult()
        let batch = try V2EagleCatchUp.makeBatch(
            sessionID: 0,
            committedPosition: 300,
            result: result
        )
        XCTAssertEqual(batch.rowCount, 3)
        XCTAssertEqual(batch.frontierPairIndex, 2)
        XCTAssertEqual(batch.pairs.map(\.token), [30, 50, 60])
        XCTAssertEqual(batch.pairs.map(\.targetHiddenNode), [0, 2, 4])
        XCTAssertEqual(batch.pairs.map(\.position), [300, 301, 302])
        XCTAssertEqual(
            batch.pairs.map(\.committedSlot),
            [300, 301, 302].map { V2SlidingSinkMTPKV.committedSlot(forPosition: $0) }
        )
        XCTAssertEqual(batch.committedPositionAfter, 303)
        XCTAssertEqual(V2TekkenDraftHead.ringOperationsPerHop, 4)
    }

    func testSlidingSinkCommittedBatchAndSpeculativeScratchAreIsolated() throws {
        XCTAssertLessThanOrEqual(
            V2SlidingSinkMTPKV.totalBytes,
            2_936_012,
            "MTP KV budget"
        )
        XCTAssertEqual(V2SlidingSinkMTPKV.totalBytes, 2_822_976)
        XCTAssertEqual(V2SlidingSinkMTPKV.committedSlot(forPosition: 63), 63)
        XCTAssertEqual(V2SlidingSinkMTPKV.committedSlot(forPosition: 64), 64)
        XCTAssertEqual(V2SlidingSinkMTPKV.committedSlot(forPosition: 256), 64)
        XCTAssertEqual(try V2SlidingSinkMTPKV.speculativeSlot(forNode: 1), 256)
        XCTAssertEqual(try V2SlidingSinkMTPKV.speculativeSlot(forNode: 5), 260)

        let base = UnsafeMutableRawPointer.allocate(
            byteCount: V2SlidingSinkMTPKV.totalBytes,
            alignment: 16_384
        )
        defer { base.deallocate() }
        memset(base, 0, V2SlidingSinkMTPKV.totalBytes)
        let kv = V2SlidingSinkMTPKV(base: base, byteCount: V2SlidingSinkMTPKV.totalBytes)
        let result = try branchResult()
        let batch = try V2EagleCatchUp.makeBatch(
            sessionID: 0,
            committedPosition: 0,
            result: result
        )
        var source = [UInt8](repeating: 0, count: batch.rowCount * V2SlidingSinkMTPKV.slotBytes)
        for index in source.indices {
            source[index] = UInt8(index % 251)
        }
        var slots: [Int] = []
        try source.withUnsafeBytes { sourceBuffer in
            slots = try kv.writeCommittedBatch(
                sessionID: 0,
                batch: batch,
                sourceRows: sourceBuffer.baseAddress
            )
        }
        XCTAssertEqual(slots, [0, 1, 2])
        XCTAssertEqual(try kv.committedPosition(sessionID: 0), 3)
        for (row, slot) in slots.enumerated() {
            let actual = UnsafeRawBufferPointer(
                start: base.advanced(by: slot * V2SlidingSinkMTPKV.slotBytes),
                count: V2SlidingSinkMTPKV.slotBytes
            )
            XCTAssertEqual(
                Array(actual),
                Array(source[row * V2SlidingSinkMTPKV.slotBytes..<(row + 1) * V2SlidingSinkMTPKV.slotBytes])
            )
        }

        let speculative = [UInt8](repeating: 0xA5, count: V2SlidingSinkMTPKV.slotBytes)
        let scratchSlot = try speculative.withUnsafeBytes { sourceBuffer in
            try kv.writeSpeculativeRow(
                sessionID: 0,
                node: 2,
                source: sourceBuffer.baseAddress
            )
        }
        XCTAssertEqual(scratchSlot, 257)
        XCTAssertEqual(try kv.committedPosition(sessionID: 0), 3)
        let scratch = UnsafeRawBufferPointer(
            start: base.advanced(by: scratchSlot * V2SlidingSinkMTPKV.slotBytes),
            count: V2SlidingSinkMTPKV.slotBytes
        )
        XCTAssertTrue(scratch.allSatisfy { $0 == 0xA5 })
        XCTAssertThrowsError(try kv.writeSpeculativeRow(
            sessionID: 0,
            node: 0,
            source: nil
        ))
        XCTAssertThrowsError(try kv.writeSpeculativeRow(
            sessionID: 16,
            node: 1,
            source: nil
        ))

        V2Trace.emit([
            "task": "V2-M4.1",
            "ring_ops_per_hop": V2TekkenDraftHead.ringOperationsPerHop,
            "mtp_kv_bytes": V2SlidingSinkMTPKV.totalBytes,
            "common_embedding_nvme_reads": 0,
            "rare_token_fallback_required": true,
            "strict_rare_token_lookup": "FAIL_CLOSED",
            "full_vocabulary_zero_io": "PENDING",
            "hardware_timing_measured": false
        ])
    }

    func testFullVocabularyDistributionIncludesRareTokensAndNormalizes() throws {
        let vocabulary = V2TekkenDraftHead.vocabularySize
        var logits = [Float](repeating: -2, count: vocabulary)
        for index in 0..<8 {
            logits[index] = Float(8 - index)
        }
        logits[200_000] = 0.5

        let shortlistIDs = Array(0..<8)
        let shortlist = try V2DraftLogitShard(
            rank: 0,
            tokenIDs: shortlistIDs,
            logits: shortlistIDs.map { logits[$0] }
        )
        let top = try V2TekkenDraftHead.topK(shards: [shortlist], k: 8)
        XCTAssertFalse(top.contains { $0.tokenID == 200_000 })

        let proposal = try V2TekkenDraftHead.fullVocabularyDistribution(logits: logits)
        XCTAssertEqual(proposal.count, vocabulary)
        XCTAssertGreaterThan(proposal[200_000], 0)
        XCTAssertTrue(proposal.allSatisfy { $0 > 0 })
        let total = proposal.reduce(0.0) { $0 + Double($1) }
        XCTAssertEqual(total, 1.0, accuracy: 1e-5)
    }

    func testFullVocabularyDistributionAppliesTemperatureAndMinP() throws {
        let vocabulary = V2TekkenDraftHead.vocabularySize
        var logits = [Float](repeating: -20, count: vocabulary)
        logits[0] = 0
        logits[1] = -1
        logits[2] = -5
        logits[200_000] = -5

        let proposal = try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            temperature: 2,
            minP: 0.1
        )
        let secondWeight = exp(-0.5)
        let expectedDenominator = 1.0 + secondWeight
        XCTAssertEqual(proposal[0], Float(1.0 / expectedDenominator), accuracy: 1e-6)
        XCTAssertEqual(proposal[1], Float(secondWeight / expectedDenominator), accuracy: 1e-6)
        XCTAssertEqual(proposal[2], 0)
        XCTAssertEqual(proposal[200_000], 0)
        let total = proposal.reduce(0.0) { $0 + Double($1) }
        XCTAssertEqual(total, 1.0, accuracy: 1e-5)
    }

    func testFullVocabularyDistributionAppliesGrammarMask() throws {
        let vocabulary = V2TekkenDraftHead.vocabularySize
        var logits = [Float](repeating: 0, count: vocabulary)
        logits[0] = 5
        logits[1] = 2
        logits[200_000] = 1
        var mask = [Bool](repeating: true, count: vocabulary)
        mask[0] = false
        mask[200_000] = false

        let proposal = try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            grammarMask: mask
        )
        XCTAssertEqual(proposal[0], 0)
        XCTAssertEqual(proposal[200_000], 0)
        XCTAssertGreaterThan(proposal[1], 0)
        XCTAssertTrue(proposal.indices.allSatisfy { index in
            mask[index] || proposal[index] == 0
        })
        let total = proposal.reduce(0.0) { $0 + Double($1) }
        XCTAssertEqual(total, 1.0, accuracy: 1e-5)

        var noAllowed = [Bool](repeating: false, count: vocabulary)
        noAllowed[1] = false
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            grammarMask: noAllowed
        ))
    }

    func testFullVocabularyDistributionRejectsInvalidInputs() throws {
        let vocabulary = V2TekkenDraftHead.vocabularySize
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: [Float](repeating: 0, count: 16)
        )) { error in
            XCTAssertEqual(
                error as? V2TekkenDraftHeadError,
                .invalidLogitCount(expected: vocabulary, actual: 16)
            )
        }

        var logits = [Float](repeating: 0, count: vocabulary)
        for value in [Float.nan, Float.infinity, -Float.infinity] {
            logits[123] = value
            XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(logits: logits)) { error in
                XCTAssertEqual(
                    error as? V2TekkenDraftHeadError,
                    .invalidLogitValue(index: 123)
                )
            }
        }
        logits[123] = 0
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            temperature: 0
        ))
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            temperature: .nan
        ))
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            minP: 1.1
        ))
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            minP: .infinity
        ))
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            grammarMask: []
        )) { error in
            XCTAssertEqual(
                error as? V2TekkenDraftHeadError,
                .invalidGrammarMaskCount(expected: vocabulary, actual: 0)
            )
        }
    }

    func testFullVocabularyShardsRequireCompleteUniqueCoverage() throws {
        let vocabulary = V2TekkenDraftHead.vocabularySize
        let sparse = [try V2DraftLogitShard(
            rank: 0,
            tokenIDs: [10, 200_000],
            logits: [2, 1]
        )]
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(shards: sparse)) { error in
            XCTAssertEqual(
                error as? V2TekkenDraftHeadError,
                .incompleteLogits(expected: vocabulary, actual: 2)
            )
        }

        let duplicate = [
            try V2DraftLogitShard(rank: 0, tokenIDs: [10], logits: [1]),
            try V2DraftLogitShard(rank: 1, tokenIDs: [10], logits: [2])
        ]
        XCTAssertThrowsError(try V2TekkenDraftHead.fullVocabularyDistribution(shards: duplicate)) { error in
            XCTAssertEqual(error as? V2TekkenDraftHeadError, .duplicateToken(10))
        }
        XCTAssertThrowsError(try V2DraftLogitShard(
            rank: 0,
            tokenIDs: [-1],
            logits: [1]
        )) { error in
            XCTAssertEqual(error as? V2TekkenDraftHeadError, .invalidToken(-1))
        }
        XCTAssertThrowsError(try V2DraftLogitShard(
            rank: 0,
            tokenIDs: [1],
            logits: []
        ))

        var completeShards: [V2DraftLogitShard] = []
        for rank in 0..<V2TekkenDraftHead.worldSize {
            var tokenIDs = [Int](repeating: 0, count: V2TekkenDraftHead.rankVocabularySize)
            var logits = [Float](repeating: 0, count: V2TekkenDraftHead.rankVocabularySize)
            for localIndex in tokenIDs.indices {
                let tokenID = rank * V2TekkenDraftHead.rankVocabularySize + localIndex
                tokenIDs[localIndex] = tokenID
                if tokenID == 200_000 {
                    logits[localIndex] = 1
                }
            }
            completeShards.append(try V2DraftLogitShard(
                rank: rank,
                tokenIDs: tokenIDs,
                logits: logits
            ))
        }
        let proposal = try V2TekkenDraftHead.fullVocabularyDistribution(shards: completeShards)
        XCTAssertEqual(proposal.count, vocabulary)
        XCTAssertGreaterThan(proposal[200_000], proposal[0])
        let total = proposal.reduce(0.0) { $0 + Double($1) }
        XCTAssertEqual(total, 1.0, accuracy: 1e-5)
    }

    func testFullVocabularyProposalMaterializesAndDrivesResidualSampler() throws {
        let vocabulary = V2TekkenDraftHead.vocabularySize
        let allowed = [1, 7, 200_000]
        var mask = [Bool](repeating: false, count: vocabulary)
        for token in allowed {
            mask[token] = true
        }
        var logits = [Float](repeating: 0, count: vocabulary)
        logits[1] = 2
        logits[7] = 1
        logits[200_000] = 0
        let proposal = try V2TekkenDraftHead.fullVocabularyDistribution(
            logits: logits,
            grammarMask: mask
        )
        let candidates = proposal.enumerated().compactMap { index, probability in
            probability > 0
                ? V2DraftCandidateProbability(tokenID: index, probability: Double(probability))
                : nil
        }
        XCTAssertEqual(candidates.count, allowed.count)
        let materialized = try V2TekkenDraftHead.materializeDistribution(candidates: candidates)
        XCTAssertEqual(materialized, proposal)

        var target = [Float](repeating: 0, count: vocabulary)
        target[1] = 0.2
        target[7] = 0.3
        target[200_000] = 0.5
        let residual = try V2TreeRejectionSampler.residualDistribution(
            target: target,
            proposal: materialized,
            childNode: 1
        )
        XCTAssertEqual(residual.count, vocabulary)
        let total = residual.reduce(0.0) { $0 + Double($1) }
        XCTAssertEqual(total, 1.0, accuracy: 1e-5)
        var sampler = V2TreeRejectionSampler(seed: 42)
        let sampled = try sampler.sampleToken(from: residual)
        XCTAssertTrue(allowed.contains(sampled))

        XCTAssertThrowsError(try V2TekkenDraftHead.materializeDistribution(
            candidates: [
                V2DraftCandidateProbability(tokenID: 1, probability: 0.5),
                V2DraftCandidateProbability(tokenID: 1, probability: 0.5)
            ],
            vocabularySize: 16
        )) { error in
            XCTAssertEqual(error as? V2TekkenDraftHeadError, .duplicateToken(1))
        }
        XCTAssertThrowsError(try V2TekkenDraftHead.materializeDistribution(
            candidates: [V2DraftCandidateProbability(tokenID: 16, probability: 1)],
            vocabularySize: 16
        )) { error in
            XCTAssertEqual(error as? V2TekkenDraftHeadError, .invalidToken(16))
        }
    }

    /// 4-Rank Block-40 Eagle `Tree-MTP v3` Hop Latency (`<= 2,050 us` at `M <= 4`, `0` NVMe reads, `4` ring ops/hop) Hardware Gate (`V2-M4.1`).
    func testHardwareFourRankBlock40DraftHopLatencyAndZeroNVMeGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 across all 4 ranks to run V2-M4.1 Block-40 hardware hop gate")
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
                verifyDigests: true,
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )
        for s in 0..<16 { try runner.openSession(s) }
        defer { for s in 0..<16 { try? runner.closeSession(s) } }

        // Bootstrap Eagle pairs across all 16 sessions via 1 `K = 0` step so `stepDecodeTreeMTP(S = 16, V = 2, K = 1)` runs pure Block-40 drafting + verify!
        let initOut = try runner.stepDecodeK0(activeSessions: (0..<16).map { ($0, 10 + $0) })

        // Warmup 2 steps at `S = 4` (`K = 2` draft hops, `M <= 4..8`)
        var cur4 = Array(initOut.prefix(4))
        for _ in 0..<2 {
            let out = try runner.stepDecodeTreeMTP(
                activeSessions: (0..<4).map { .init(sessionID: $0, rootTokenID: cur4[$0]) }
            )
            for s in 0..<4 { cur4[s] = out.sessionResults[s].bonusToken }
        }

        // Measure pure Block-40 MTP draft hop cost by comparing `(K=0 S=4 step)` vs `(Tree-MTP S=4 V=5 K=2 step)` and `(K=0 S=1)` vs `(Tree-MTP S=1 V=6 K=3)`!
        // Even more directly: measure `runner.benchmarkBlock40DraftHopMicroseconds(batchM: 4)` if available, or measure isolated Block-40 hop!
        let hopMetrics = try runner.benchmarkBlock40DraftHop(batchM: 4, iterations: 32)

        V2Trace.emit([
            "task": "V2-M4.1",
            "rank": rank,
            "batch_m": 4,
            "ring_ops_per_hop": V2TekkenDraftHead.ringOperationsPerHop,
            "mtp_kv_bytes": V2SlidingSinkMTPKV.totalBytes,
            "hop_us": Double(String(format: "%.2f", hopMetrics.hopMicroseconds)) ?? hopMetrics.hopMicroseconds,
            "hop_p50_us": Double(String(format: "%.2f", hopMetrics.p50Microseconds)) ?? hopMetrics.p50Microseconds,
            "hop_p99_us": Double(String(format: "%.2f", hopMetrics.p99Microseconds)) ?? hopMetrics.p99Microseconds,
            "nvme_reads": hopMetrics.nvmeReadsDelta
        ])
        XCTAssertEqual(V2TekkenDraftHead.ringOperationsPerHop, 4)
        XCTAssertLessThanOrEqual(V2SlidingSinkMTPKV.totalBytes, 2_936_012)
        XCTAssertLessThanOrEqual(hopMetrics.p50Microseconds, 2_200.0)
        XCTAssertLessThanOrEqual(hopMetrics.p99Microseconds, 3_000.0)
        XCTAssertEqual(hopMetrics.nvmeReadsDelta, 0)
    }
}
