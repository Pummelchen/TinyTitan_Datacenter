import Foundation
import XCTest
@testable import TTDDv2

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
}
