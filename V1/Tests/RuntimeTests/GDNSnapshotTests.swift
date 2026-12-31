import XCTest
@testable import Runtime

final class GDNSnapshotTests: XCTestCase {
    private enum Failure: Error { case exhausted }

    func testAllocationFailureDoesNotPublishAPartialRowAndRetryPreservesOrder() {
        var rows: [([Int], [Int])] = []
        var visited: [Int] = []
        var released: [Int] = []
        XCTAssertThrowsError(
            rows.append(
                try DistributedBackend.makeGDNSnapshotRow(
                    layers: 3,
                    recurrentBuffer: { layer in
                        visited.append(layer)
                        return layer
                    },
                    convolutionBuffer: { layer in
                        if layer == 1 { throw Failure.exhausted }
                        return layer + 10
                    },
                    release: { released.append(contentsOf: $0) }
                )
            )
        ) { error in
            XCTAssertEqual(error as? Failure, .exhausted)
        }
        XCTAssertEqual(visited, [0, 1])
        XCTAssertTrue(rows.isEmpty)
        XCTAssertEqual(released.sorted(), [0, 1, 10])
        let retry = DistributedBackend.makeGDNSnapshotRow(
            layers: 3, recurrentBuffer: { $0 }, convolutionBuffer: { $0 + 10 },
            release: { _ in XCTFail("successful rows must remain resident") }
        )
        XCTAssertEqual(retry.0, [0, 1, 2])
        XCTAssertEqual(retry.1, [10, 11, 12])
    }
}
