import Foundation

/// One M4.4 qualification cell. This type describes work; it does not imply that a backend has
/// executed it or that any throughput/quality target has passed.
public struct V2QualificationCell: Equatable, Sendable {
    public let sessions: Int
    /// `0` = lossless Profile 0, `1` = default V2 profile.
    public let profile: Int
    public let generatedTokensPerSession: Int

    public init(
        sessions: Int,
        profile: Int = 1,
        generatedTokensPerSession: Int = 1_024
    ) {
        self.sessions = sessions
        self.profile = profile
        self.generatedTokensPerSession = generatedTokensPerSession
    }
}

public struct V2QualificationMeasurement: Equatable, Sendable {
    public let cell: V2QualificationCell
    public let rank: Int
    /// `nil` means not measured and must remain a PENDING gate.
    public let decodeTokS: Double?
    public let pplDeltaPct: Double?
    public let swapoutsDelta: Int?

    public init(
        cell: V2QualificationCell,
        rank: Int,
        decodeTokS: Double? = nil,
        pplDeltaPct: Double? = nil,
        swapoutsDelta: Int? = nil
    ) {
        self.cell = cell
        self.rank = rank
        self.decodeTokS = decodeTokS
        self.pplDeltaPct = pplDeltaPct
        self.swapoutsDelta = swapoutsDelta
    }
}

/// Backend boundary for the M4.4 orchestrator. Implementations must perform real work and return
/// measurements; a mock used by unit tests is not a distributed qualification result.
public protocol V2QualificationBackend: Sendable {
    func measure(
        cell: V2QualificationCell,
        rank: Int
    ) throws -> V2QualificationMeasurement
}

public enum V2EngineError: Error, Equatable, CustomStringConvertible, Sendable {
    case unavailable(String)
    case invalidRanks
    case invalidCell(V2QualificationCell)
    case invalidMeasurement

    public var description: String {
        switch self {
        case .unavailable(let reason):
            return "V2 qualification backend unavailable: \(reason)"
        case .invalidRanks:
            return "qualification ranks must be nonempty, unique, and within 0...3"
        case .invalidCell(let cell):
            return "invalid qualification cell: sessions=\(cell.sessions), profile=\(cell.profile), tokens=\(cell.generatedTokensPerSession)"
        case .invalidMeasurement:
            return "backend returned a measurement for a different cell or rank"
        }
    }
}

/// Sequential M4.4 orchestration boundary (`V2-M4.4`).
///
/// `V2Engine.unavailable()` is the production-default fail-closed path. Tests and future engine
/// integrations may inject a real backend; no backend call is made concurrently and no timing,
/// quality, or swap result is synthesized when a measurement is absent.
public struct V2Engine: Sendable {
    public let backend: any V2QualificationBackend

    /// Zero-argument construction is fail-closed: no distributed backend is installed by default.
    public init() {
        self.backend = UnavailableBackend()
    }

    public init(backend: any V2QualificationBackend) {
        self.backend = backend
    }

    public static func unavailable() -> V2Engine {
        V2Engine()
    }

    /// Exact task-card matrix, including the separate S=1 Profile 0 cell.
    public static var qualificationCells: [V2QualificationCell] {
        [
            V2QualificationCell(sessions: 1, profile: 1, generatedTokensPerSession: 1_024),
            V2QualificationCell(sessions: 1, profile: 0, generatedTokensPerSession: 1_024),
            V2QualificationCell(sessions: 2, profile: 1, generatedTokensPerSession: 1_024),
            V2QualificationCell(sessions: 4, profile: 1, generatedTokensPerSession: 1_024),
            V2QualificationCell(sessions: 8, profile: 1, generatedTokensPerSession: 512),
            V2QualificationCell(sessions: 16, profile: 1, generatedTokensPerSession: 512)
        ]
    }

    /// Runs cells sequentially, then ranks sequentially. A backend error aborts immediately;
    /// there are no retries, sleeps, parallel workers, or fallback measurements.
    @discardableResult
    public func runQualification(ranks: [Int] = [0, 1, 2, 3]) throws -> [V2QualificationMeasurement] {
        guard !ranks.isEmpty,
              Set(ranks).count == ranks.count,
              ranks.allSatisfy({ (0...3).contains($0) })
        else {
            throw V2EngineError.invalidRanks
        }

        var measurements: [V2QualificationMeasurement] = []
        measurements.reserveCapacity(Self.qualificationCells.count * ranks.count)
        for cell in Self.qualificationCells {
            guard (1...16).contains(cell.sessions),
                  cell.profile == 0 || cell.profile == 1,
                  cell.generatedTokensPerSession > 0
            else {
                throw V2EngineError.invalidCell(cell)
            }
            for rank in ranks {
                let measurement = try backend.measure(cell: cell, rank: rank)
                guard measurement.cell == cell, measurement.rank == rank else {
                    throw V2EngineError.invalidMeasurement
                }
                measurements.append(measurement)
            }
        }
        return measurements
    }
}

private struct UnavailableBackend: V2QualificationBackend {
    func measure(
        cell: V2QualificationCell,
        rank: Int
    ) throws -> V2QualificationMeasurement {
        throw V2EngineError.unavailable(
            "distributed V2 backend is not installed (cell S=\(cell.sessions), rank=\(rank))"
        )
    }
}
