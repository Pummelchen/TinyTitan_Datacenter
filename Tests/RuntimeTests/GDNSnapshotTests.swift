import XCTest
@testable import Runtime

final class GDNSnapshotTests: XCTestCase {
    private enum Failure: Error { case exhausted }

    func testAllocationFailureDoesNotPublishAPartialRowAndRetryPreservesOrder() {
        var rows: [([Int], [Int])] = []
        var visited: [Int] = []
        XCTAssertThrowsError(
            rows.append(
                try DistributedBackend.makeGDNSnapshotRow(layers: 3) { layer in
                    visited.append(layer)
                    if layer == 1 { throw Failure.exhausted }
                    return (layer, layer + 10)
                }
            )
        ) { error in
            XCTAssertEqual(error as? Failure, .exhausted)
        }
        XCTAssertEqual(visited, [0, 1])
        XCTAssertTrue(rows.isEmpty)
        let retry = DistributedBackend.makeGDNSnapshotRow(layers: 3) { ($0, $0 + 10) }
        XCTAssertEqual(retry.0, [0, 1, 2])
        XCTAssertEqual(retry.1, [10, 11, 12])
    }
}
