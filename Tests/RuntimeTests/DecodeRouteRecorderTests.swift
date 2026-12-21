import Foundation
import XCTest
import Core
@testable import Runtime

final class DecodeRouteRecorderTests: XCTestCase {
    func testRoundTripAndOracleUnion() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "ttdd-decode-route-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let rankOne = try XCTUnwrap(Rank(rawValue: UInt8(1)))
        XCTAssertNil(
            try DecodeRouteRecorder(root: root, path: "decode.jsonl", rank: rankOne))
        let recorder = try XCTUnwrap(
            try DecodeRouteRecorder(root: root, path: "decode.jsonl", rank: .zero))
        for layer in 0..<48 {
            let routes = [
                UnshardedRoute(expertID: layer, weight: 1),
                UnshardedRoute(expertID: layer + 100, weight: 0.5),
            ]
            recorder.record(layer: layer, position: 64, routes: routes)
        }
        for layer in 0..<48 {
            recorder.record(
                layer: layer, position: 65,
                routes: [UnshardedRoute(expertID: layer + 1, weight: 1)])
        }
        let data = try Data(contentsOf: root.appending(path: "decode.jsonl"))
        let lines = data.split(separator: 0x0A)
        XCTAssertEqual(lines.count, 2)
        let first = try JSONDecoder().decode(
            DecodeRouteRecord.self, from: Data(lines[0]))
        XCTAssertEqual(first.position, 64)
        XCTAssertEqual(first.layers.count, 48)
        XCTAssertEqual(first.layers[2], [2, 102])
        let oracle = try DecodeRouteOracle(root: root, path: "decode.jsonl")
        XCTAssertEqual(
            oracle.union(position: 64, layer: 2),
            [
                ExpertKey(layer: 2, expert: 2),
                ExpertKey(layer: 2, expert: 102),
            ])
        XCTAssertEqual(oracle.union(position: 64, layer: 48), [])
    }
}
