import XCTest
@testable import Runtime

final class MTPK1TransactionTests: XCTestCase {
    func testTargetArgmaxAcceptCommitsDraftAndRetainsAdvancedState() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)
        try transaction.draft { try Self.draft(state: state, token: 7, vocabularySize: 8) }

        XCTAssertEqual(try transaction.verify(targetLogits: Self.logits(vocabularySize: 8, token: 7)), 7)
        XCTAssertTrue(transaction.accepted)
        XCTAssertEqual(try transaction.commit(), 7)
        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.qsa.keys, [1])
    }

    func testTargetArgmaxRejectEmitsTargetAndRollsBackWholeDraft() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)
        try transaction.draft { try Self.draft(state: state, token: 7, vocabularySize: 100) }

        XCTAssertEqual(try transaction.verify(targetLogits: Self.logits(vocabularySize: 100, token: 99)), 99)
        XCTAssertFalse(transaction.accepted)
        XCTAssertEqual(try transaction.commit(), 99)
        XCTAssertEqual(state.nextPosition, 0)
        XCTAssertEqual(state.vocabularySize, 0)
        XCTAssertEqual(state.residual, [Float](repeating: 0, count: 10_240))
        XCTAssertEqual(state.multiHidden, [])
        XCTAssertEqual(state.sampleHidden, [])
        XCTAssertEqual(state.qsa.keys, [])
        XCTAssertEqual(state.qsa.values, [])
        XCTAssertEqual(state.qsa.indexerKeys, [])
    }

    func testRejectRestoresNonemptyCheckpointExactly() throws {
        let state = MTPDraftState()
        let checkpointDraft = MTPK1Transaction(state: state)
        try checkpointDraft.draft { try Self.draft(state: state, token: 7, vocabularySize: 100) }
        _ = try checkpointDraft.verify(targetLogits: Self.logits(vocabularySize: 100, token: 7))
        _ = try checkpointDraft.commit()
        let residual = state.residual
        let multiHidden = state.multiHidden
        let sampleHidden = state.sampleHidden
        XCTAssertFalse(residual.allSatisfy { $0 == 0 })
        XCTAssertEqual(state.qsa.keys, [1])

        let rejected = MTPK1Transaction(state: state)
        try rejected.draft { try Self.draft(state: state, token: 8, vocabularySize: 100) }
        XCTAssertEqual(try rejected.verify(targetLogits: Self.logits(vocabularySize: 100, token: 99)), 99)
        XCTAssertEqual(try rejected.commit(), 99)

        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.vocabularySize, 100)
        XCTAssertEqual(state.residual, residual)
        XCTAssertEqual(state.multiHidden, multiHidden)
        XCTAssertEqual(state.sampleHidden, sampleHidden)
        XCTAssertEqual(state.qsa.keys, [1])
        XCTAssertEqual(state.qsa.values, [2])
        XCTAssertEqual(state.qsa.indexerKeys, [3])
    }

    func testRetryAfterRejectStartsFromRestoredCheckpoint() throws {
        let state = MTPDraftState()
        let rejected = MTPK1Transaction(state: state)
        try rejected.draft { try Self.draft(state: state, token: 7, vocabularySize: 100) }
        _ = try rejected.verify(targetLogits: Self.logits(vocabularySize: 100, token: 99))
        _ = try rejected.commit()

        let retry = MTPK1Transaction(state: state)
        try retry.draft { try Self.draft(state: state, token: 8, vocabularySize: 100) }
        XCTAssertEqual(try retry.verify(targetLogits: Self.logits(vocabularySize: 100, token: 8)), 8)
        XCTAssertEqual(try retry.commit(), 8)
        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.qsa.keys, [1])
    }

    func testInfiniteDraftLogitsFailClosedAndRollBack() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)

        XCTAssertThrowsError(
            try transaction.draft {
                try Self.draft(state: state, token: 0, vocabularySize: 2, logits: [.infinity, 0])
            })
        XCTAssertEqual(state.nextPosition, 0)
        XCTAssertEqual(state.residual, [Float](repeating: 0, count: 10_240))
        XCTAssertEqual(state.qsa.keys, [])
        XCTAssertThrowsError(try transaction.commit())
    }

    func testMalformedAndNonfiniteTargetLogitsRollBackAndCannotCommit() throws {
        let invalidTargets: [[Float]] = [
            [], [0, 1], [0, 0, 0, 0, 0, 0, 0, .nan],
            [0, 0, 0, 0, 0, 0, 0, .infinity],
            [0, 0, 0, 0, 0, 0, 0, -.infinity]
        ]
        for targetLogits in invalidTargets {
            let state = MTPDraftState()
            let transaction = MTPK1Transaction(state: state)
            try transaction.draft { try Self.draft(state: state, token: 7, vocabularySize: 8) }

            XCTAssertThrowsError(try transaction.verify(targetLogits: targetLogits))
            XCTAssertThrowsError(try transaction.commit())
            XCTAssertEqual(state.nextPosition, 0)
            XCTAssertEqual(state.vocabularySize, 0)
            XCTAssertEqual(state.residual, [Float](repeating: 0, count: 10_240))
            XCTAssertEqual(state.qsa.keys, [])
        }
    }

    func testDraftResultThatDidNotAdvanceStateIsRejected() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)
        let fabricated = MTPDraftResult(
            residual: [Float](repeating: 0, count: 10_240),
            multiHidden: [Float](repeating: 0, count: 2_560),
            sampleHidden: [Float](repeating: 0, count: 2_560),
            logits: [0, 1], token: 1
        )

        XCTAssertThrowsError(try transaction.draft { fabricated })
        XCTAssertThrowsError(try transaction.commit())
        XCTAssertEqual(state.nextPosition, 0)
        XCTAssertEqual(state.revision, 0)
    }

    func testDraftFailureAfterExecutionRestoresCheckpoint() throws {
        enum Failure: Error { case forced }
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)

        XCTAssertThrowsError(
            try transaction.draft {
                _ = try Self.draft(state: state, token: 7, vocabularySize: 8)
                throw Failure.forced
            })
        XCTAssertEqual(state.nextPosition, 0)
        XCTAssertEqual(state.residual, [Float](repeating: 0, count: 10_240))
        XCTAssertEqual(state.qsa.keys, [])
        XCTAssertThrowsError(try transaction.commit())
    }

    func testStaleDraftStateCannotVerifyOrCommit() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)
        try transaction.draft { try Self.draft(state: state, token: 7, vocabularySize: 8) }
        _ = try Self.draft(state: state, token: 8, vocabularySize: 9)

        XCTAssertThrowsError(try transaction.verify(targetLogits: Self.logits(vocabularySize: 8, token: 7))) {
            XCTAssertEqual($0 as? MTPError, .staleState(expected: 1, actual: 2))
        }
        XCTAssertThrowsError(try transaction.commit()) {
            XCTAssertEqual($0 as? MTPError, .staleState(expected: 1, actual: 2))
        }
    }

    private static func draft(
        state: MTPDraftState, token: Int, vocabularySize: Int, logits: [Float]? = nil
    ) throws -> MTPDraftResult {
        let operations = MTPDraftLayerOperations(
            mixerRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            attentionRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            qsa: { input, _, qsaState in
                try qsaState.append(keys: [1], values: [2], indexerKeys: [3])
                return input
            },
            attentionWrite: { residual, _, _ in residual.map { $0 + 0.25 } },
            mlpRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            moe: { $0 },
            mlpWrite: { residual, _, _ in residual },
            lmHead: { _ in logits ?? Self.logits(vocabularySize: vocabularySize, token: token) }
        )
        return try MTPDraftExecutor.run(
            hidden: [Float](repeating: 0, count: 10_240),
            embedding: [Float](repeating: 0, count: 2_560),
            hiddenNorm: [Float](repeating: 1, count: 10_240),
            embeddingNorm: [Float](repeating: 1, count: 2_560),
            fcHidden: { _ in [Float](repeating: 0, count: 2_560) },
            fcEmbedding: { _ in [Float](repeating: 0, count: 2_560) },
            operations: operations, state: state
        )
    }

    private static func logits(vocabularySize: Int, token: Int) -> [Float] {
        var logits = [Float](repeating: 0, count: vocabularySize)
        logits[token] = 1
        return logits
    }
}
