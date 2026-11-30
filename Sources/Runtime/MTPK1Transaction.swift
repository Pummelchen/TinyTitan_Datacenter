import Foundation

public final class MTPK1Transaction {
    private let state: MTPDraftState
    private let checkpoint: MTPDraftStateSnapshot
    private var draftToken: Int?
    private var expectedRevision: Int
    private var verified = false
    private var emittedToken: Int?
    public private(set) var accepted = false

    public init(state: MTPDraftState) {
        self.state = state
        checkpoint = MTPDraftStateSnapshot(state: state)
        expectedRevision = state.revision
    }

    public func draft(_ body: () throws -> Int) throws {
        guard draftToken == nil, !verified else { throw MTPError.invalidTransaction("draft already recorded") }
        guard state.revision == checkpoint.revision else {
            throw MTPError.staleState(expected: checkpoint.revision, actual: state.revision)
        }
        let token = try body()
        expectedRevision = checkpoint.revision + 1
        guard state.revision == expectedRevision else {
            throw MTPError.staleState(expected: expectedRevision, actual: state.revision)
        }
        draftToken = token
    }

    public func verify(targetToken: Int) throws -> Int {
        guard let draftToken, !verified else { throw MTPError.invalidTransaction("draft not ready") }
        try checkRevision()
        emittedToken = targetToken
        accepted = draftToken == targetToken
        if !accepted {
            state.restore(checkpoint)
            expectedRevision = state.revision
        }
        verified = true
        return accepted ? draftToken : targetToken
    }

    public func commit() throws -> Int {
        try checkRevision()
        guard verified, let emittedToken else { throw MTPError.invalidTransaction("draft not verified") }
        return emittedToken
    }

    private func checkRevision() throws {
        guard state.revision == expectedRevision else {
            throw MTPError.staleState(expected: expectedRevision, actual: state.revision)
        }
    }
}
