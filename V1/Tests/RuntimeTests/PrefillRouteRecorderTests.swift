import XCTest
import Core
import Package
@testable import Runtime

final class PrefillRouteRecorderTests: XCTestCase {
    func testRoundTripAndRankGate() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "ttdd-route-record-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let rankOne = try XCTUnwrap(Rank(rawValue: UInt8(1)))
        XCTAssertNil(
            try PrefillRouteRecorder(
                root: root, path: "route.jsonl", rank: rankOne, requestID: "rank-one"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appending(path: "route.jsonl").path))

        let rankZero = try XCTUnwrap(Rank.zero)
        let recorder = try XCTUnwrap(
            try PrefillRouteRecorder(
                root: root, path: "nested/route.jsonl", rank: rankZero, requestID: "request-a"))
        let layer0: [[UnshardedRoute]] = [
            [UnshardedRoute(expertID: 3, weight: 0.5), UnshardedRoute(expertID: 4, weight: 0.5)],
            [UnshardedRoute(expertID: 4, weight: 1.0)],
        ]
        let layer1: [[UnshardedRoute]] = [
            [UnshardedRoute(expertID: 9, weight: 1.0)],
            [UnshardedRoute(expertID: 7, weight: 0.25), UnshardedRoute(expertID: 8, weight: 0.75)],
        ]
        recorder.record(layer: 0, startPosition: 0, routes: layer0)
        recorder.record(layer: 1, startPosition: 0, routes: layer1)
        try recorder.flush()
        let output = root.appending(path: "nested/route.jsonl")
        let data = try Data(contentsOf: output)
        let lines = data.split(separator: 0x0A)
        XCTAssertEqual(lines.count, 2)
        let decoder = JSONDecoder()
        let records = try lines.map { try decoder.decode(PrefillRouteRecord.self, from: Data($0)) }
        XCTAssertEqual(records[0], PrefillRouteRecord(
            request: "request-a", batchIndex: 0, layer: 0, startPosition: 0,
            tokens: [[3, 4], [4]], weights: [[0.5, 0.5], [1.0]]))
        XCTAssertEqual(records[1], PrefillRouteRecord(
            request: "request-a", batchIndex: 0, layer: 1, startPosition: 0,
            tokens: [[9], [7, 8]], weights: [[1.0], [0.25, 0.75]]))
        let oracle = try PrefillRouteOracle(root: root, path: "nested/route.jsonl")
        XCTAssertEqual(
            oracle.union(batchIndex: 0, layer: 1),
            [
                ExpertKey(layer: 1, expert: 7),
                ExpertKey(layer: 1, expert: 8),
                ExpertKey(layer: 1, expert: 9),
            ])
        XCTAssertEqual(oracle.union(batchIndex: 0, layer: 2), [])
    }
}
