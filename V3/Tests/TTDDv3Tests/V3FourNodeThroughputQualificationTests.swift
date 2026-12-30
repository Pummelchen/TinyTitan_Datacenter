import Foundation
import XCTest
@testable import TTDDv3

private final class MockQualificationBackend: V2QualificationBackend, @unchecked Sendable {
    private var lock = NSLock()
    private var cells: [V2QualificationCell] = []
    private var ranks: [Int] = []

    var requestedCells: [V2QualificationCell] {
        lock.lock()
        defer { lock.unlock() }
        return cells
    }

    var requestedRanks: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return ranks
    }

    func measure(
        cell: V2QualificationCell,
        rank: Int
    ) throws -> V2QualificationMeasurement {
        lock.lock()
        cells.append(cell)
        ranks.append(rank)
        lock.unlock()
        // Nil metrics are intentional: this is a mock correctness test, not a hardware result.
        return V2QualificationMeasurement(cell: cell, rank: rank)
    }
}

final class V2FourNodeThroughputQualificationTests: XCTestCase {
    func testQualificationMatrixMatchesTaskCard() {
        let cells = V2Engine.qualificationCells
        XCTAssertEqual(cells.map(\.sessions), [1, 1, 2, 4, 8, 16])
        XCTAssertEqual(cells.map(\.profile), [1, 0, 1, 1, 1, 1])
        XCTAssertEqual(cells.map(\.generatedTokensPerSession), [1_024, 1_024, 1_024, 1_024, 512, 512])
    }

    func testUnavailableEngineFailsClosed() {
        let engine = V2Engine()
        XCTAssertThrowsError(try engine.runQualification(ranks: [0])) { error in
            XCTAssertEqual(
                error as? V2EngineError,
                .unavailable("distributed V2 backend is not installed (cell S=1, rank=0)")
            )
        }
    }

    func testInvalidRanksFailBeforeBackendCall() {
        let backend = MockQualificationBackend()
        let engine = V2Engine(backend: backend)
        XCTAssertThrowsError(try engine.runQualification(ranks: [0, 0]))
        XCTAssertEqual(backend.requestedRanks, [])
    }

    func testSequentialMockMatrixLeavesHardwareGatesPending() throws {
        let backend = MockQualificationBackend()
        let engine = V2Engine(backend: backend)
        let ranks = [0, 2]
        let measurements = try engine.runQualification(ranks: ranks)
        let cells = V2Engine.qualificationCells

        XCTAssertEqual(measurements.count, cells.count * ranks.count)
        XCTAssertEqual(
            backend.requestedRanks,
            cells.flatMap { _ in ranks }
        )
        XCTAssertEqual(
            backend.requestedCells,
            cells.flatMap { cell in Array(repeating: cell, count: ranks.count) }
        )
        for measurement in measurements {
            XCTAssertNil(measurement.decodeTokS)
            XCTAssertNil(measurement.pplDeltaPct)
            XCTAssertNil(measurement.swapoutsDelta)
        }

        V2Trace.emit([
            "task": "V2-M4.4",
            "status": "PENDING",
            "engine_backend": "mock",
            "distributed_benchmark": false,
            "timing_gate": "PENDING",
            "real_model_gate": "PENDING",
            "swap_gate": "PENDING"
        ])
    }

    func testPhysicalFourNodeThroughputAndQualityQualificationGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_QUALIFICATION"] == "1" else {
            throw XCTSkip("Set TTDD_V2_QUALIFICATION=1 simultaneously on all 4 nodes to execute V2-M4.4 hardware qualification.")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root: URL = if let env = ProcessInfo.processInfo.environment["TTDD_V2_ARTIFACTS"], !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            home.appending(path: "Downloads/TTDD/models/mistral5nano-v2", directoryHint: .isDirectory)
        }
        let srcRoot: URL = if let env = ProcessInfo.processInfo.environment["TTDD_V2_SOURCE_PACKAGES"], !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            home.appending(path: "Downloads/TTDD/models/mistral5nano-fast", directoryHint: .isDirectory)
        }
        guard let rankStr = ProcessInfo.processInfo.environment["TTDD_V2_RANK"],
              let rank = Int(rankStr),
              (0...3).contains(rank)
        else {
            XCTFail("TTDD_V2_QUALIFICATION=1 requires TTDD_V2_RANK in 0...3")
            return
        }
        let useShifted = ProcessInfo.processInfo.environment["TTDD_V2_ARENA_PROFILE"] == "shifted-4160"
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: useShifted ? .shifted4160 : .baseline4032
            )
        )
        let engine = V2Engine(backend: runner)
        let measurements = try engine.runQualification(ranks: [rank])
        XCTAssertEqual(measurements.count, V2Engine.qualificationCells.count)

        for m in measurements {
            guard let tokS = m.decodeTokS, let swapDelta = m.swapoutsDelta else {
                XCTFail("missing real measurement for cell \(m.cell)")
                continue
            }
            XCTAssertEqual(swapDelta, 0, "Zero-swap law violated on cell S=\(m.cell.sessions) profile=\(m.cell.profile)")
            switch (m.cell.sessions, m.cell.profile) {
            case (1, 1):
                XCTAssertGreaterThanOrEqual(tokS, 28.5, "S=1 Profile 1 Tree-MTP v3 missed >= 28.5 tok/s floor")
            case (1, 0):
                XCTAssertGreaterThanOrEqual(tokS, 26.0, "S=1 Profile 0 lossless MXFP4 missed >= 26.0 tok/s floor")
            case (4, 1):
                XCTAssertGreaterThanOrEqual(tokS, 90.3, "S=4 Profile 1 Tree-MTP v3 missed >= 90.3 tok/s floor")
            case (8, 1), (16, 1):
                XCTAssertGreaterThanOrEqual(tokS, 110.0, "S=\(m.cell.sessions) Dual-Wave missed >= 110.0 tok/s floor")
            default:
                break
            }
            V2Trace.emit([
                "task": "V2-M4.4",
                "rank": rank,
                "sessions": m.cell.sessions,
                "profile": m.cell.profile,
                "decode_tok_s": tokS,
                "swapouts_delta": swapDelta
            ])
        }

        // Optional 2,048-token holdout perplexity & greedy top-1 agreement gate (`<= +0.65%` ppl delta, `>= 98.0%` top-1)
        if ProcessInfo.processInfo.environment["TTDD_V2_RUN_QUALITY_GATE"] == "1" {
            let holdoutTokens = try V2TestSupport.realHoldoutTokenSequence(sourcePackagesRoot: srcRoot, rank: rank)
            let q = try runner.evaluateHoldoutQualityGate(holdoutTokens: holdoutTokens)
            XCTAssertLessThanOrEqual(q.perplexityDeltaPercent, V2QualityGate.maximumPerplexityDeltaPercent)
            XCTAssertGreaterThanOrEqual(q.greedyAgreementPercent, V2QualityGate.minimumGreedyAgreementPercent)
            XCTAssertTrue(q.passed)
            V2Trace.emit([
                "task": "V2-M4.4",
                "gate": "holdout_2048_quality",
                "rank": rank,
                "ppl_delta_pct": q.perplexityDeltaPercent,
                "greedy_agreement_pct": q.greedyAgreementPercent,
                "passed": q.passed
            ])
        }
    }
}
