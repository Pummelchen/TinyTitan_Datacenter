import Foundation

public final class MTPK1Transaction {
    private let state: MTPDraftState
    private let checkpoint: MTPDraftStateSnapshot
    private var draftResult: MTPDraftResult?
    private var expectedRevision: Int
    private var verified = false
    private var failed = false
    private var emittedToken: Int?
    public private(set) var accepted = false

    public init(state: MTPDraftState) {
        self.state = state
        checkpoint = MTPDraftStateSnapshot(state: state)
        expectedRevision = state.revision
    }

    public func draft(_ body: () throws -> MTPDraftResult) throws {
        guard draftResult == nil, !verified, !failed else {
            throw MTPError.invalidTransaction("draft already recorded")
        }
        guard state.revision == checkpoint.revision else {
            throw MTPError.staleState(expected: checkpoint.revision, actual: state.revision)
        }
        do {
            let result = try body()
            let expectedToken = try MTPBF16.greedyArgmax(result.logits)
            let expectedPosition = checkpoint.nextPosition + 1
            guard state.revision == checkpoint.revision + 1,
                  state.nextPosition == expectedPosition,
                  state.vocabularySize == result.logits.count,
                  state.residual == result.residual,
                  state.multiHidden == result.multiHidden,
                  state.sampleHidden == result.sampleHidden,
                  result.token == expectedToken
            else { throw MTPError.invalidTransaction("draft result does not match advanced state") }
            draftResult = result
            expectedRevision = state.revision
        } catch {
            state.restore(checkpoint, advanceRevision: false)
            expectedRevision = state.revision
            failed = true
            throw error
        }
    }

    public func verify(targetLogits: [Float]) throws -> Int {
        guard let draftResult, !verified, !failed else {
            throw MTPError.invalidTransaction("draft not ready")
        }
        try checkRevision()
        do {
            guard targetLogits.count == draftResult.logits.count else {
                throw MTPError.invalidShape("MTP target logits")
            }
            let targetToken = try MTPBF16.greedyArgmax(targetLogits)
            emittedToken = targetToken
            accepted = draftResult.token == targetToken
            if !accepted {
                state.restore(checkpoint)
                expectedRevision = state.revision
            }
            verified = true
            return targetToken
        } catch {
            state.restore(checkpoint)
            expectedRevision = state.revision
            verified = true
            accepted = false
            emittedToken = nil
            throw error
        }
    }

    public func commit() throws -> Int {
        try checkRevision()
        guard verified, !failed, let emittedToken else {
            throw MTPError.invalidTransaction("draft not verified")
        }
        return emittedToken
    }

    private func checkRevision() throws {
        guard state.revision == expectedRevision else {
            throw MTPError.staleState(expected: expectedRevision, actual: state.revision)
        }
    }
}
