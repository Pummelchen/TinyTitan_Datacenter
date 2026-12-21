import XCTest
import Core
@testable import Runtime

final class PrefillPredictionRecorderTests: XCTestCase {
    func testRoundTripAndRankGate() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "ttdd-pred-dump-\\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let rankOne = try XCTUnwrap(Rank(rawValue: UInt8(1)))
        XCTAssertNil(
            try PrefillPredictionRecorder(
                root: root, path: "pred.jsonl", rank: rankOne))
        let rankZero = Rank.zero
        let recorder = try XCTUnwrap(
            try PrefillPredictionRecorder(root: root, path: "pred.jsonl", rank: rankZero))
        let logits: [[Float]] = [[0.5, 1.5], [2.5, 3.5]]
        recorder.record(batchIndex: 0, layer: 1, startPosition: 0, logits: logits)
        try recorder.flush()
        let data = try Data(contentsOf: root.appending(path: "pred.jsonl"))
        let lines = data.split(separator: 0x0A)
        XCTAssertEqual(lines.count, 1)
        let record = try JSONDecoder().decode(
            PrefillPredictionRecord.self, from: Data(lines[0]))
        XCTAssertEqual(record, PrefillPredictionRecord(
            batchIndex: 0, layer: 1, startPosition: 0, logits: logits))
    }
}
