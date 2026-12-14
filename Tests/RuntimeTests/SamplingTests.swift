import XCTest
@testable import Runtime

final class SamplingTests: XCTestCase {
    private func candidates(_ logits: [(Float, UInt32)]) -> [SamplingCandidate] {
        logits.map { SamplingCandidate(logit: $0.0, token: $0.1) }
    }

    func testLocalTopKKeepsTheLargestWithAbsoluteTokenIDs() throws {
        let logits: [Float] = [0.5, 9.0, -1.0, 3.0, 7.5]
        let top = try logits.withUnsafeBufferPointer {
            try TokenSampler.localTopK(
                logits: XCTUnwrap($0.baseAddress), count: $0.count, idOffset: 100, k: 3)
        }
        XCTAssertEqual(top.map(\.token), [101, 104, 103])
        XCTAssertEqual(top.map(\.logit), [9.0, 7.5, 3.0])
    }

    func testLocalTopKIsBoundedByKAndTheShard() throws {
        let logits: [Float] = (0..<50).map { Float($0) }
        let top = try logits.withUnsafeBufferPointer {
            try TokenSampler.localTopK(logits: XCTUnwrap($0.baseAddress), count: $0.count, idOffset: 0, k: 4)
        }
        XCTAssertEqual(top.count, 4)
        XCTAssertEqual(top.map(\.token), [49, 48, 47, 46])
    }

    func testMergeIsDeterministicForTiedLogits() {
        let merged = TokenSampler.merge(
            candidates([(1.0, 9), (1.0, 4), (2.0, 7)]), k: 2)
        XCTAssertEqual(merged.map(\.token), [7, 4])
    }

    func testGreedyPicksTheLargestAndIgnoresTheSeed() {
        let pool = candidates([(1.0, 10), (5.0, 11), (2.0, 12)])
        let greedy = SamplingConfiguration(temperature: 0, topP: 1, topK: 0, seed: 7)
        for draw in 0..<8 {
            XCTAssertEqual(TokenSampler.pick(pool, configuration: greedy, draw: UInt64(draw))?.token, 11)
        }
    }

    func testTopKExcludesLowerCandidates() {
        let pool = candidates([(10.0, 1), (9.0, 2), (-30.0, 3)])
        let configuration = SamplingConfiguration(temperature: 1, topP: 1, topK: 2, seed: 42)
        for draw in 0..<200 {
            let picked = TokenSampler.pick(pool, configuration: configuration, draw: UInt64(draw))
            XCTAssertNotEqual(picked?.token, 3, "top_k must drop the tail")
        }
    }

    func testTopPNucleusKeepsOnlyTheLeadingToken() {
        let pool = candidates([(20.0, 1), (0.0, 2), (0.0, 3)])
        let configuration = SamplingConfiguration(temperature: 1, topP: 0.5, topK: 0, seed: 5)
        for draw in 0..<100 {
            XCTAssertEqual(TokenSampler.pick(pool, configuration: configuration, draw: UInt64(draw))?.token, 1)
        }
    }

    func testSeededSamplingIsReproducibleAndVariesAcrossDraws() {
        let pool = candidates([(2.0, 1), (2.0, 2), (2.0, 3), (2.0, 4)])
        let configuration = SamplingConfiguration(temperature: 1, topP: 1, topK: 0, seed: 99)
        let first = (0..<64).compactMap {
            TokenSampler.pick(pool, configuration: configuration, draw: UInt64($0))?.token
        }
        let second = (0..<64).compactMap {
            TokenSampler.pick(pool, configuration: configuration, draw: UInt64($0))?.token
        }
        XCTAssertEqual(first, second, "same seed and draw must reproduce")
        XCTAssertGreaterThan(Set(first).count, 1, "equal logits should not collapse")
    }

    func testUniformIsDeterministicAndInRange() {
        var values: [Double] = []
        for draw in 0..<1000 {
            let value = TokenSampler.uniform(seed: 1234, draw: UInt64(draw))
            XCTAssertGreaterThanOrEqual(value, 0)
            XCTAssertLessThan(value, 1)
            values.append(value)
        }
        XCTAssertEqual(values.first, TokenSampler.uniform(seed: 1234, draw: 0))
        XCTAssertGreaterThan(Set(values).count, 990)
    }

    func testInfiniteCandidatesAreIgnored() {
        let pool = candidates([(-.infinity, 1), (1.0, 2), (-.infinity, 3)])
        let configuration = SamplingConfiguration(temperature: 1, topP: 1, topK: 0, seed: 3)
        for draw in 0..<32 {
            XCTAssertEqual(TokenSampler.pick(pool, configuration: configuration, draw: UInt64(draw))?.token, 2)
        }
        XCTAssertNil(
            TokenSampler.pick(
                candidates([(-.infinity, 1)]), configuration: configuration, draw: 0))
    }

    func testMinPDropsEverythingBelowThePeak() {
        // One dominant candidate; min_p 0.5 must leave only it.
        let pool = candidates([(6.0, 1), (0.0, 2), (0.0, 3)])
        let configuration = SamplingConfiguration(
            temperature: 1, topP: 1, topK: 0, minP: 0.5, seed: 1)
        for draw in 0..<100 {
            XCTAssertEqual(TokenSampler.pick(pool, configuration: configuration, draw: UInt64(draw))?.token, 1)
        }
        // min_p 0 keeps the tail.
        let openPool = SamplingConfiguration(temperature: 1, topP: 1, topK: 0, minP: 0, seed: 1)
        var seen = Set<UInt32>()
        for draw in 0..<400 {
            if let token = TokenSampler.pick(pool, configuration: openPool, draw: UInt64(draw))?.token {
                seen.insert(token)
            }
        }
        XCTAssertGreaterThan(seen.count, 1)
    }

    func testPenaltiesAreNoOpsAtTheirDefaults() {
        let configuration = SamplingConfiguration.greedy
        XCTAssertEqual(TokenSampler.penalize(2.5, seen: true, configuration: configuration), 2.5)
        XCTAssertEqual(TokenSampler.penalize(-1.5, seen: true, configuration: configuration), -1.5)
        XCTAssertTrue(configuration.isGreedy)
        XCTAssertFalse(configuration.appliesPenalties)
    }

    func testPresencePenaltyIsAdditive() {
        let configuration = SamplingConfiguration(
            temperature: 1, topP: 1, topK: 0, presencePenalty: 0.5)
        XCTAssertEqual(
            TokenSampler.penalize(1.0, seen: true, configuration: configuration), 0.5)
        XCTAssertEqual(
            TokenSampler.penalize(1.0, seen: false, configuration: configuration), 1.0)
        XCTAssertFalse(configuration.isGreedy, "a penalty keeps the sampler on")
    }

    func testRepetitionPenaltyIsMultiplicative() {
        let configuration = SamplingConfiguration(
            temperature: 1, topP: 1, topK: 0, repetitionPenalty: 2)
        XCTAssertEqual(
            TokenSampler.penalize(2.0, seen: true, configuration: configuration), 1.0)
        XCTAssertEqual(
            TokenSampler.penalize(-2.0, seen: true, configuration: configuration), -4.0)
    }

    func testPenaltyCanChangeWhichTokenWins() throws {
        var logits: [Float] = [1.0, 2.0, 0.0]
        let configuration = SamplingConfiguration(repetitionPenalty: 3)
        // The seen token 1 normally wins; a 3x penalty drops it below token 0.
        logits[1] = TokenSampler.penalize(logits[1], seen: true, configuration: configuration)
        let top = try logits.withUnsafeBufferPointer {
            try TokenSampler.localTopK(logits: XCTUnwrap($0.baseAddress), count: $0.count, idOffset: 0, k: 1)
        }
        XCTAssertEqual(top.first?.token, 0)
    }

    func testEffectiveTopKBoundsTheGatherPayload() {
        XCTAssertEqual(
            SamplingConfiguration(temperature: 1, topP: 1, topK: 0).effectiveLocalTopK,
            SamplingConfiguration.defaultCandidates)
        XCTAssertEqual(
            SamplingConfiguration(temperature: 1, topP: 1, topK: 500).effectiveLocalTopK,
            SamplingConfiguration.maxCandidates)
        XCTAssertEqual(
            SamplingConfiguration(temperature: 1, topP: 1, topK: 5).effectiveLocalTopK, 5)
    }

    func testZeroTemperatureWithPenaltiesOrMinPPicksDeterministicTopCandidate() {
        let pool = candidates([(1.5, 10), (3.0, 11), (3.0, 9), (0.2, 12)])
        let penalizedGreedy = SamplingConfiguration(
            temperature: 0, topP: 0.9, topK: 0, minP: 0.25,
            presencePenalty: 0.5, frequencyPenalty: 0.25, logitBias: [9: 0.5], seed: 42)
        XCTAssertFalse(penalizedGreedy.isGreedy)
        for draw in 0..<16 {
            // Ties break on lower token ID (9 beats 11), without NaN 0.0/0.0 division.
            XCTAssertEqual(
                TokenSampler.pick(pool, configuration: penalizedGreedy, draw: UInt64(draw))?.token,
                9)
        }
    }
}
