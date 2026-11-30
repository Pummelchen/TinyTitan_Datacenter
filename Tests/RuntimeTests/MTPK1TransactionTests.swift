import XCTest
@testable import Runtime

final class MTPK1TransactionTests: XCTestCase {
    func testForcedAcceptCommitsDraftAndRetainsAdvancedState() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)
        try transaction.draft { try Self.draft(state: state, token: 7).token }

        XCTAssertEqual(try transaction.verify(targetToken: 7), 7)
        XCTAssertTrue(transaction.accepted)
        XCTAssertEqual(try transaction.commit(), 7)
        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.qsa.keys, [1])
    }

    func testForcedRejectEmitsTargetAndRollsBackWholeDraft() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)
        try transaction.draft { try Self.draft(state: state, token: 7).token }

        XCTAssertEqual(try transaction.verify(targetToken: 99), 99)
        XCTAssertFalse(transaction.accepted)
        XCTAssertEqual(try transaction.commit(), 99)
        XCTAssertEqual(state.nextPosition, 0)
        XCTAssertEqual(state.residual, [Float](repeating: 0, count: 10_240))
        XCTAssertEqual(state.multiHidden, [])
        XCTAssertEqual(state.sampleHidden, [])
        XCTAssertEqual(state.qsa.keys, [])
        XCTAssertEqual(state.qsa.values, [])
        XCTAssertEqual(state.qsa.indexerKeys, [])
    }

    func testForcedRejectRestoresNonemptyCheckpointExactly() throws {
        let state = MTPDraftState()
        let checkpointDraft = MTPK1Transaction(state: state)
        try checkpointDraft.draft { try Self.draft(state: state, token: 7).token }
        _ = try checkpointDraft.verify(targetToken: 7)
        _ = try checkpointDraft.commit()
        let residual = state.residual
        let multiHidden = state.multiHidden
        let sampleHidden = state.sampleHidden
        XCTAssertFalse(residual.allSatisfy { $0 == 0 })
        XCTAssertEqual(state.qsa.keys, [1])

        let rejected = MTPK1Transaction(state: state)
        try rejected.draft { try Self.draft(state: state, token: 8).token }
        XCTAssertEqual(try rejected.verify(targetToken: 99), 99)
        XCTAssertEqual(try rejected.commit(), 99)

        XCTAssertEqual(state.nextPosition, 1)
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
        try rejected.draft { try Self.draft(state: state, token: 7).token }
        _ = try rejected.verify(targetToken: 99)
        _ = try rejected.commit()

        let retry = MTPK1Transaction(state: state)
        try retry.draft { try Self.draft(state: state, token: 8).token }
        XCTAssertEqual(try retry.verify(targetToken: 8), 8)
        XCTAssertEqual(try retry.commit(), 8)
        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.qsa.keys, [1])
    }

    func testStaleDraftStateCannotVerifyOrCommit() throws {
        let state = MTPDraftState()
        let transaction = MTPK1Transaction(state: state)
        try transaction.draft { try Self.draft(state: state, token: 7).token }
        _ = try Self.draft(state: state, token: 8)

        XCTAssertThrowsError(try transaction.verify(targetToken: 7)) {
            XCTAssertEqual($0 as? MTPError, .staleState(expected: 1, actual: 2))
        }
        XCTAssertThrowsError(try transaction.commit()) {
            XCTAssertEqual($0 as? MTPError, .staleState(expected: 1, actual: 2))
        }
    }

    private static func draft(state: MTPDraftState, token: Int) throws -> MTPDraftResult {
        let operations = MTPDraftLayerOperations(
            mixerRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            attentionRead: { MTPHCRead(input: $0, normalized: [Float](repeating: 0, count: 10_240)) },
            qsa: { input, _, qsaState in
                try qsaState.append(keys: [1], values: [2], indexerKeys: [3])
                return input
            },
            attentionWrite: { residual, _, _ in residual.map { $0 + 0.25 } },
            mlpRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            moe: { $0 },
            mlpWrite: { residual, _, _ in residual },
            sampleNorm: { multiHidden, _ in multiHidden },
            lmHead: { _ in [Float](repeating: 0, count: token) + [1] }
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
}
