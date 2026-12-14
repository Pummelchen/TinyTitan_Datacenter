import XCTest
@testable import CLI
@testable import Runtime

final class MTPVerificationStateTests: XCTestCase {
    func testFullRejectionRestoresPreProposalCheckpoint() throws {
        let state = MTPDraftState()
        try Self.advance(state: state, token: 3, qsaMarker: 1)
        let preProposal = MTPDraftStateSnapshot(state: state)
        try Self.advance(state: state, token: 4, qsaMarker: 2)
        let rejectedProposal = MTPDraftStateSnapshot(state: state)

        RunModelCommand.restoreMTPStateAfterVerification(
            state: state,
            preProposal: preProposal,
            proposals: [rejectedProposal],
            accepted: 0
        )

        try assert(state, matches: preProposal)
        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.qsa.keys, [1])
    }

    func testPartialRejectionRestoresLastAcceptedProposalCheckpoint() throws {
        let state = MTPDraftState()
        try Self.advance(state: state, token: 3, qsaMarker: 1)
        let preProposal = MTPDraftStateSnapshot(state: state)
        try Self.advance(state: state, token: 4, qsaMarker: 2)
        let acceptedProposal = MTPDraftStateSnapshot(state: state)
        try Self.advance(state: state, token: 5, qsaMarker: 3)
        let rejectedProposal = MTPDraftStateSnapshot(state: state)

        RunModelCommand.restoreMTPStateAfterVerification(
            state: state,
            preProposal: preProposal,
            proposals: [acceptedProposal, rejectedProposal],
            accepted: 1
        )

        try assert(state, matches: acceptedProposal)
        XCTAssertEqual(state.nextPosition, 2)
        XCTAssertEqual(state.qsa.keys, [1, 2])
    }

    func testFullAcceptanceRetainsLastProposalCheckpoint() throws {
        let state = MTPDraftState()
        try Self.advance(state: state, token: 3, qsaMarker: 1)
        let preProposal = MTPDraftStateSnapshot(state: state)
        try Self.advance(state: state, token: 4, qsaMarker: 2)
        let acceptedProposal = MTPDraftStateSnapshot(state: state)

        RunModelCommand.restoreMTPStateAfterVerification(
            state: state,
            preProposal: preProposal,
            proposals: [acceptedProposal],
            accepted: 1
        )

        try assert(state, matches: acceptedProposal)
        XCTAssertEqual(state.revision, acceptedProposal.revision)
    }

    func testNoHeadCommitAdvancesLayerStateOnceWithoutMixerOrHead() throws {
        let state = MTPDraftState()
        var events: [String] = []
        var observedPosition: Int?
        let operations = MTPDraftLayerOperations(
            mixerRead: { residual in
                events.append("mixer")
                return MTPHCRead(input: Array(residual.prefix(2_560)), normalized: residual)
            },
            attentionRead: { residual in
                events.append("attentionRead")
                return MTPHCRead(input: [Float](repeating: 1, count: 2_560), normalized: residual)
            },
            qsa: { input, position, qsaState in
                events.append("qsa")
                observedPosition = position
                try qsaState.append(keys: [7], values: [8], indexerKeys: [9])
                return input
            },
            attentionWrite: { residual, _, _ in
                events.append("attentionWrite")
                return residual.map { $0 + 0.25 }
            },
            mlpRead: { residual in
                events.append("mlpRead")
                return MTPHCRead(input: Array(residual.prefix(2_560)), normalized: residual)
            },
            moe: { input in
                events.append("moe")
                return input.map { $0 * 2 }
            },
            mlpWrite: { residual, _, output in
                events.append("mlpWrite")
                return (0..<4).flatMap { _ in output.map { $0 + residual[0] } }
            },
            lmHead: { _ in
                events.append("lmHead")
                return [0]
            }
        )

        try MTPDraftExecutor.commit(
            hidden: [Float](repeating: 0, count: 10_240),
            embedding: [Float](repeating: 0, count: 2_560),
            hiddenNorm: [Float](repeating: 1, count: 10_240),
            embeddingNorm: [Float](repeating: 1, count: 2_560),
            fcHidden: { _ in [Float](repeating: 0, count: 2_560) },
            fcEmbedding: { _ in [Float](repeating: 0, count: 2_560) },
            operations: operations,
            state: state
        )

        XCTAssertEqual(
            events,
            [
                "attentionRead", "qsa", "attentionWrite", "mlpRead", "moe", "mlpWrite"
            ])
        XCTAssertEqual(observedPosition, 0)
        XCTAssertEqual(state.residual, [Float](repeating: 0.75, count: 10_240))
        XCTAssertEqual(state.multiHidden, [Float](repeating: 0.5, count: 2_560))
        XCTAssertEqual(state.sampleHidden, [])
        XCTAssertEqual(state.vocabularySize, 0)
        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.revision, 1)
        XCTAssertEqual(state.qsa.keys, [7])
        XCTAssertEqual(state.qsa.values, [8])
        XCTAssertEqual(state.qsa.indexerKeys, [9])
    }

    func testFailedNoHeadCommitRestoresCheckpoint() throws {
        enum Failure: Error { case forced }
        let state = MTPDraftState()
        try Self.advance(state: state, token: 3, qsaMarker: 1)
        let checkpoint = MTPDraftStateSnapshot(state: state)
        let operations = MTPDraftLayerOperations(
            mixerRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            attentionRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            qsa: { input, _, qsaState in
                try qsaState.append(keys: [2], values: [3], indexerKeys: [4])
                return input
            },
            attentionWrite: { residual, _, _ in residual },
            mlpRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            moe: { _ in throw Failure.forced },
            mlpWrite: { residual, _, _ in residual },
            lmHead: { _ in [0] }
        )

        XCTAssertThrowsError(
            try MTPDraftExecutor.commit(
                hidden: [Float](repeating: 0, count: 10_240),
                embedding: [Float](repeating: 0, count: 2_560),
                hiddenNorm: [Float](repeating: 1, count: 10_240),
                embeddingNorm: [Float](repeating: 1, count: 2_560),
                fcHidden: { _ in [Float](repeating: 0, count: 2_560) },
                fcEmbedding: { _ in [Float](repeating: 0, count: 2_560) },
                operations: operations,
                state: state
            )
        ) { XCTAssertEqual($0 as? Failure, .forced) }

        try assert(state, matches: checkpoint)
        XCTAssertEqual(state.revision, checkpoint.revision + 1)
    }

    func testAcceptedK1CommitUsesBoundaryVerificationRowAndAcceptedToken() throws {
        let verificationRows: [[Float16]] = [[11, 12], [21, 22]]
        let commitResidual = DistributedModelRunner<DistributedProductionRunnerBackend>.acceptedSpeculativeResidual(
            residuals: verificationRows,
            acceptedResultCount: 2
        )
        let emitted = [
            DistributedModelStepResult(outputToken: 41, position: 5, shouldStop: false),
            DistributedModelStepResult(outputToken: 42, position: 6, shouldStop: false)
        ]

        let commit = try XCTUnwrap(
            RunModelCommand.acceptedK1Commit(
                emitted: emitted,
                proposalCount: 1,
                residual: commitResidual
            ))

        XCTAssertEqual(commit.token, 41)
        XCTAssertEqual(commit.hidden, [11, 12])
        XCTAssertNil(
            DistributedModelRunner<DistributedProductionRunnerBackend>.acceptedSpeculativeResidual(
                residuals: verificationRows,
                acceptedResultCount: 1
            ))
    }

    func testTerminalDraftAcceptanceUsesTokenMatchNotBonusCount() throws {
        let draft = 248_044
        let matching = DistributedModelStepResult(
            outputToken: draft, position: 7, shouldStop: true
        )
        XCTAssertEqual(
            RunModelCommand.acceptedMTPDraftCount(drafts: [draft], emitted: [matching]), 1
        )

        let otherStop = DistributedModelStepResult(
            outputToken: 248_046, position: 7, shouldStop: true
        )
        XCTAssertEqual(
            RunModelCommand.acceptedMTPDraftCount(drafts: [draft], emitted: [otherStop]), 0
        )
    }

    private static func advance(state: MTPDraftState, token: Int, qsaMarker: Float) throws {
        let operations = MTPDraftLayerOperations(
            mixerRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            attentionRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            qsa: { input, _, qsaState in
                try qsaState.append(
                    keys: [qsaMarker], values: [qsaMarker + 0.25], indexerKeys: [qsaMarker + 0.5]
                )
                return input
            },
            attentionWrite: { residual, _, _ in residual.map { $0 + 0.25 } },
            mlpRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            moe: { $0 },
            mlpWrite: { residual, _, _ in residual },
            lmHead: { _ in
                var logits = [Float](repeating: 0, count: 16)
                logits[token] = 1
                return logits
            }
        )
        _ = try MTPDraftExecutor.run(
            hidden: [Float](repeating: Float(token), count: 10_240),
            embedding: [Float](repeating: Float(token), count: 2_560),
            hiddenNorm: [Float](repeating: 1, count: 10_240),
            embeddingNorm: [Float](repeating: 1, count: 2_560),
            fcHidden: { _ in [Float](repeating: 0, count: 2_560) },
            fcEmbedding: { _ in [Float](repeating: 0, count: 2_560) },
            operations: operations,
            state: state
        )
    }

    private func assert(
        _ state: MTPDraftState,
        matches checkpoint: MTPDraftStateSnapshot,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        XCTAssertEqual(state.residual, checkpoint.residual, file: file, line: line)
        XCTAssertEqual(state.multiHidden, checkpoint.multiHidden, file: file, line: line)
        XCTAssertEqual(state.sampleHidden, checkpoint.sampleHidden, file: file, line: line)
        XCTAssertEqual(state.vocabularySize, checkpoint.vocabularySize, file: file, line: line)
        XCTAssertEqual(state.nextPosition, checkpoint.nextPosition, file: file, line: line)
        XCTAssertEqual(state.qsa.keys, checkpoint.qsa.keys, file: file, line: line)
        XCTAssertEqual(state.qsa.values, checkpoint.qsa.values, file: file, line: line)
        XCTAssertEqual(state.qsa.indexerKeys, checkpoint.qsa.indexerKeys, file: file, line: line)
    }
}
