import Foundation
import XCTest
import Core
import Transport
@testable import TB4Net

final class TB4NetRingBenchmarkTests: XCTestCase {
    func testRealFourRankLoopbackBenchmarkReportsExactTrafficAndLatency() throws {
        let topology = RingTopology.loopback(basePort: 48_700)
        let digest = Digest.sha256(Data("tb4net-ring-benchmark".utf8))
        let results = SyncResultArray<TB4NetRingBenchmarkReport>(count: 4)
        let group = DispatchGroup()
        for rank in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                results.set(
                    rank,
                    Result {
                        try TB4NetRingBenchmark.run(
                            configuration: TB4NetRingBenchmarkConfiguration(
                                rank: XCTUnwrap(Rank(rawValue: UInt8(rank))),
                                topology: topology,
                                clusterDigest: digest,
                                rounds: 3,
                                payloadSizeBytes: 256,
                                warmupRounds: 1,
                                timeoutSeconds: 3
                            )
                        )
                    })
                group.leave()
            }
        }
        guard group.wait(timeout: .now() + 30) == .success else {
            throw POSIXError(.ETIMEDOUT)
        }
        let reports = try results.getAll()

        XCTAssertEqual(reports.map(\.rank.rawValue), [0, 1, 2, 3])
        for report in reports {
            XCTAssertEqual(report.rounds, 3)
            XCTAssertEqual(report.warmupRounds, 1)
            XCTAssertEqual(report.payloadSizeBytes, 256)
            for operation in [report.allReduce, report.allGather] {
                XCTAssertEqual(operation.warmup.sampleCount, 1)
                XCTAssertEqual(operation.measured.sampleCount, 3)
                let warmup = try XCTUnwrap(operation.warmup.p50Microseconds)
                XCTAssertGreaterThanOrEqual(warmup, 0)
                let p50 = try XCTUnwrap(operation.measured.p50Microseconds)
                let p95 = try XCTUnwrap(operation.measured.p95Microseconds)
                let p99 = try XCTUnwrap(operation.measured.p99Microseconds)
                XCTAssertGreaterThanOrEqual(p50, 0)
                XCTAssertLessThanOrEqual(p50, p95)
                XCTAssertLessThanOrEqual(p95, p99)
            }
            XCTAssertEqual(Set(report.links.map(\.link)), [.next, .previous])
            let next = try XCTUnwrap(report.links.first { $0.link == .next })
            let previous = try XCTUnwrap(report.links.first { $0.link == .previous })
            let expectedOperations = UInt64(2 * (3 + 1))
            XCTAssertEqual(next.messagesSent, 2 * expectedOperations)
            XCTAssertEqual(next.messagesReceived, expectedOperations)
            XCTAssertEqual(previous.messagesSent, expectedOperations)
            XCTAssertEqual(previous.messagesReceived, 2 * expectedOperations)
            for link in report.links {
                XCTAssertEqual(link.retransmissions, 0)
                XCTAssertEqual(link.fecRecovered, 0)
                XCTAssertEqual(link.windowCredits, 0)
                XCTAssertEqual(link.errors, 0)
            }
        }
    }

    func testAllReduceVerificationRejectsWrongFloatBitPattern() throws {
        let expected = Float(2.5)
        let actual = Float(2.75)
        XCTAssertThrowsError(
            try TB4NetRingBenchmark.verifyAllReduce([1, actual], expected: [1, expected], round: 4)
        ) { error in
            XCTAssertEqual(
                error as? TB4NetRingBenchmarkError,
                .allReduceMismatch(
                    round: 4,
                    index: 1,
                    expectedBitPattern: expected.bitPattern,
                    actualBitPattern: actual.bitPattern
                )
            )
        }
    }

    func testAllGatherVerificationRejectsWrongByte() throws {
        XCTAssertThrowsError(
            try TB4NetRingBenchmark.verifyAllGather([10, 20, 30], expected: [10, 99, 30], round: 8)
        ) { error in
            XCTAssertEqual(
                error as? TB4NetRingBenchmarkError,
                .allGatherMismatch(round: 8, index: 1, expected: 99, actual: 20)
            )
        }
    }

    func testThroughputUsesAllMeasuredPayloadBytesAndElapsedTime() throws {
        let throughput = try XCTUnwrap(
            TB4NetRingBenchmark.throughputMBPerSecond(
                payloadSizeBytes: 100,
                samplesMicroseconds: [10, 20]
            )
        )
        XCTAssertEqual(throughput, 200.0 / 0.00003 / 1_000_000, accuracy: 0.000001)
        XCTAssertNil(
            TB4NetRingBenchmark.throughputMBPerSecond(
                payloadSizeBytes: 100,
                samplesMicroseconds: []
            ))
    }

    func testLatencySummaryUsesNearestRankPercentiles() throws {
        let summary = TB4NetRingBenchmark.latencySummary(samples: [40, 10, 30, 20])
        XCTAssertEqual(summary.sampleCount, 4)
        XCTAssertEqual(summary.p50Microseconds, 20)
        XCTAssertEqual(summary.p95Microseconds, 40)
        XCTAssertEqual(summary.p99Microseconds, 40)

        let empty = TB4NetRingBenchmark.latencySummary(samples: [])
        XCTAssertEqual(empty.sampleCount, 0)
        XCTAssertNil(empty.p50Microseconds)
        XCTAssertNil(empty.p95Microseconds)
        XCTAssertNil(empty.p99Microseconds)
    }
}

private final class SyncResultArray<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Result<T, Error>?]

    init(count: Int) {
        values = Array(repeating: nil, count: count)
    }

    func set(_ index: Int, _ value: Result<T, Error>) {
        lock.lock()
        values[index] = value
        lock.unlock()
    }

    func getAll() throws -> [T] {
        lock.lock()
        let snapshot = values
        lock.unlock()
        return try snapshot.map { result in
            guard let result else { throw POSIXError(.ETIMEDOUT) }
            return try result.get()
        }
    }
}
