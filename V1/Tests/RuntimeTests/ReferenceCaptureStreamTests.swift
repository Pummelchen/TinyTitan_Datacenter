import Foundation
import XCTest
@testable import Runtime

final class ReferenceCaptureStreamTests: XCTestCase {
    func testAtomicRoundTripStreamsOnePositionAtATime() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("capture.jsonl")
        let writer = try ReferenceCaptureStreamWriter(
            url: url, promptTokenIDs: [10, 11],
            probePlan: .bounded(selectedPositions: [1]))
        let positions = Self.positions()
        try writer.append(positions[0])
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
        try writer.append(positions[1])
        try writer.append(positions[2])
        let writtenSummary = try writer.finish(generatedTokenIDs: [12, 13])
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))

        let reader = try ReferenceCaptureStreamReader(url: url)
        XCTAssertEqual(reader.header.promptTokenIDs, [10, 11])
        XCTAssertEqual(reader.header.probePlan, .bounded(selectedPositions: [1]))
        XCTAssertEqual(reader.header.schemaVersion, 1)
        for expected in positions {
            XCTAssertEqual(try reader.nextPosition(), expected)
        }
        XCTAssertNil(try reader.nextPosition())
        XCTAssertEqual(reader.summary, writtenSummary)
        XCTAssertEqual(reader.summary?.generatedTokenIDs, [12, 13])
        XCTAssertEqual(reader.summary?.positionCount, 3)
    }

    func testStreamTotalByteLimitRejectsOtherwiseValidMultiLineCapture() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("complete.jsonl")
        let writer = try ReferenceCaptureStreamWriter(url: url, promptTokenIDs: [10])
        try writer.append(Self.position(0, token: 10))
        try writer.finish(generatedTokenIDs: [])
        let limits = ReferenceCaptureStreamLimits(
            maxLineBytes: 16_384, maxPositions: 1, maxTotalBytes: try Data(contentsOf: url).count - 1)
        XCTAssertThrowsError(try ReferenceCaptureStreamReader(url: url, limits: limits))
        let limitedURL = directory.appendingPathComponent("limited.jsonl")
        let limited = try ReferenceCaptureStreamWriter(url: limitedURL, promptTokenIDs: [10], limits: limits)
        try limited.append(Self.position(0, token: 10))
        XCTAssertThrowsError(try limited.finish(generatedTokenIDs: []))
        XCTAssertFalse(FileManager.default.fileExists(atPath: limitedURL.path))
    }

    func testBuildsBoundedPositionsWithoutKeepingPreviousTraceEntries() throws {
        let probes = ReferenceTrace.RetentionPolicy.bounded(selectedPositions: [1])
        let logits = [Float](repeating: 0, count: ReferenceTrace.requiredVocabSize)
        for position in 0...1 {
            var trace = try ReferenceTrace(policy: probes)
            try trace.recordPLERows(layer: 1, position: position, rows: [50_000_001])
            try trace.record(layer: 2, position: position, name: "entry", values: [0.25])
            try trace.setFinalLogits(logits)
            let capture = try ReferencePosition(trace: trace, position: position, tokenID: 100, finalPromptPosition: 1)
            XCTAssertEqual(capture.ple?.rowIDs, [50_000_001])
            XCTAssertEqual(capture.tensors.map(\.name), position == 0 ? [] : ["layer2.entry", "final.logits"])
        }
    }

    func testWriterRejectsDuplicateAndNoncontiguousPositions() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let writer = try ReferenceCaptureStreamWriter(
            url: directory.appendingPathComponent("capture.jsonl"), promptTokenIDs: [10])
        try writer.append(Self.position(0, token: 10))
        XCTAssertThrowsError(try writer.append(Self.position(0, token: 10))) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .duplicatePosition(0))
        }
        XCTAssertThrowsError(try writer.append(Self.position(2, token: 10))) {
            XCTAssertEqual(
                $0 as? ReferenceCaptureStreamError,
                .nonContiguousPosition(expected: 1, actual: 2))
        }
    }

    func testWriterRejectsDuplicateAndNonfiniteTensors() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let duplicateWriter = try ReferenceCaptureStreamWriter(
            url: directory.appendingPathComponent("duplicate.jsonl"), promptTokenIDs: [10])
        var duplicate = Self.position(0, token: 10)
        duplicate.tensors = [
            ReferenceTensor(name: "activation", quantity: .fp16, values: [1]),
            ReferenceTensor(name: "activation", quantity: .fp16, values: [2])
        ]
        XCTAssertThrowsError(try duplicateWriter.append(duplicate)) {
            XCTAssertEqual(
                $0 as? ReferenceCaptureStreamError,
                .duplicateTensor(position: 0, name: "activation"))
        }

        let nonfiniteWriter = try ReferenceCaptureStreamWriter(
            url: directory.appendingPathComponent("nonfinite.jsonl"), promptTokenIDs: [10])
        var nonfinite = Self.position(0, token: 10)
        nonfinite.tensors[0].values = [.nan]
        XCTAssertThrowsError(try nonfiniteWriter.append(nonfinite)) {
            XCTAssertEqual(
                $0 as? ReferenceCaptureStreamError,
                .nonFiniteValue(position: 0, tensor: "activation", index: 0))
        }
    }

    func testFinishRejectsMissingPositionsAndWrongExecutedTokens() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let missing = try ReferenceCaptureStreamWriter(
            url: directory.appendingPathComponent("missing.jsonl"), promptTokenIDs: [10, 11])
        try missing.append(Self.position(0, token: 10))
        XCTAssertThrowsError(try missing.finish(generatedTokenIDs: [12])) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .tokenCoverage)
        }
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("missing.jsonl").path))

        let wrongToken = try ReferenceCaptureStreamWriter(
            url: directory.appendingPathComponent("wrong.jsonl"), promptTokenIDs: [10])
        try wrongToken.append(Self.position(0, token: 99))
        XCTAssertThrowsError(try wrongToken.finish(generatedTokenIDs: [])) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .tokenCoverage)
        }
    }

    func testReaderRejectsMalformedUnsupportedAndIncompleteStreams() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let malformed = directory.appendingPathComponent("malformed.jsonl")
        try Data("not-json\n".utf8).write(to: malformed)
        XCTAssertThrowsError(try ReferenceCaptureStreamReader(url: malformed)) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .malformedRecord(line: 1))
        }

        let unsupported = directory.appendingPathComponent("unsupported.jsonl")
        try writeCapture(to: unsupported, generatedTokenIDs: [], positions: [Self.position(0, token: 10)])
        var text = try String(contentsOf: unsupported, encoding: .utf8)
        text = text.replacingOccurrences(of: "\"schemaVersion\":1", with: "\"schemaVersion\":2")
        try Data(text.utf8).write(to: unsupported)
        XCTAssertThrowsError(try ReferenceCaptureStreamReader(url: unsupported)) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .unsupportedSchemaVersion(2))
        }

        let incomplete = directory.appendingPathComponent("incomplete.jsonl")
        try writeCapture(to: incomplete, generatedTokenIDs: [], positions: [Self.position(0, token: 10)])
        let lines = try String(contentsOf: incomplete, encoding: .utf8)
            .split(separator: "\n").dropLast()
        try Data((lines.joined(separator: "\n") + "\n").utf8).write(to: incomplete)
        let reader = try ReferenceCaptureStreamReader(url: incomplete)
        _ = try reader.nextPosition()
        XCTAssertThrowsError(try reader.nextPosition()) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .missingSummary)
        }
    }

    func testReaderRejectsDuplicatePositionAndTensorRecords() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let duplicatePosition = directory.appendingPathComponent("duplicate-position.jsonl")
        try writeCapture(to: duplicatePosition, generatedTokenIDs: [], positions: [Self.position(0, token: 10)])
        var lines = try String(contentsOf: duplicatePosition, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        lines.insert(lines[1], at: 2)
        try Data((lines.joined(separator: "\n") + "\n").utf8).write(to: duplicatePosition)
        let positionReader = try ReferenceCaptureStreamReader(url: duplicatePosition)
        _ = try positionReader.nextPosition()
        XCTAssertThrowsError(try positionReader.nextPosition()) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .duplicatePosition(0))
        }

        let duplicateTensor = directory.appendingPathComponent("duplicate-tensor.jsonl")
        try writeCapture(to: duplicateTensor, generatedTokenIDs: [], positions: [Self.position(0, token: 10)])
        var duplicate = Self.position(0, token: 10)
        duplicate.tensors.append(
            ReferenceTensor(name: "activation", quantity: .fp16, values: [2]))
        let encoded = try JSONEncoder().encode(duplicate)
        var tensorLines = try String(contentsOf: duplicateTensor, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        tensorLines[1] = "{\"kind\":\"position\",\"position\":\(String(decoding: encoded, as: UTF8.self))}"
        try Data((tensorLines.joined(separator: "\n") + "\n").utf8).write(to: duplicateTensor)
        let tensorReader = try ReferenceCaptureStreamReader(url: duplicateTensor)
        XCTAssertThrowsError(try tensorReader.nextPosition()) {
            XCTAssertEqual(
                $0 as? ReferenceCaptureStreamError,
                .duplicateTensor(position: 0, name: "activation"))
        }
    }

    func testOversizeRecordsAndPositionLimitAreRejected() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("capture.jsonl")
        let writer = try ReferenceCaptureStreamWriter(
            url: url, promptTokenIDs: [10],
            limits: ReferenceCaptureStreamLimits(maxLineBytes: 128, maxPositions: 1))
        var large = Self.position(0, token: 10)
        large.tensors[0].values = Array(repeating: 1, count: 100)
        XCTAssertThrowsError(try writer.append(large)) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .oversizedRecord(limit: 128))
        }

        try writeCapture(to: url, generatedTokenIDs: [], positions: [Self.position(0, token: 10)])
        XCTAssertThrowsError(
            try ReferenceCaptureStreamReader(
                url: url, limits: ReferenceCaptureStreamLimits(maxLineBytes: 16, maxPositions: 1))
        ) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .oversizedRecord(limit: 16))
        }

        let limited = try ReferenceCaptureStreamWriter(
            url: directory.appendingPathComponent("limited.jsonl"), promptTokenIDs: [10],
            limits: ReferenceCaptureStreamLimits(maxLineBytes: 4096, maxPositions: 0))
        XCTAssertThrowsError(try limited.append(Self.position(0, token: 10))) {
            XCTAssertEqual($0 as? ReferenceCaptureStreamError, .positionLimitExceeded)
        }
    }

    func testStreamingComparatorUsesReferenceParitySemantics() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let expectedURL = directory.appendingPathComponent("expected.jsonl")
        let actualURL = directory.appendingPathComponent("actual.jsonl")
        try writeCapture(to: expectedURL, generatedTokenIDs: [12, 13], positions: Self.positions())
        var withinTolerance = Self.positions()
        withinTolerance[1].tensors[0].values[0] = 1.0005
        try writeCapture(to: actualURL, generatedTokenIDs: [12, 13], positions: withinTolerance)
        XCTAssertNil(try Self.divergence(expected: expectedURL, actual: actualURL))

        withinTolerance[1].tensors[0].values[0] = 1.02
        try writeCapture(to: actualURL, generatedTokenIDs: [12, 13], positions: withinTolerance)
        XCTAssertEqual(
            try Self.divergence(expected: expectedURL, actual: actualURL),
            "position 1 tensor activation[0]: expected 1.0, actual 1.02")
        try writeCapture(to: actualURL, generatedTokenIDs: [12, 99], positions: Self.positions())
        XCTAssertEqual(
            try Self.divergence(expected: expectedURL, actual: actualURL),
            "generated token IDs differ")
    }

    private static func divergence(expected: URL, actual: URL) throws -> String? {
        try ReferenceParityComparator.firstDivergence(
            expected: ReferenceCaptureStreamReader(url: expected),
            actual: ReferenceCaptureStreamReader(url: actual))
    }

    private static func positions() -> [ReferencePosition] {
        [
            position(0, token: 10),
            ReferencePosition(
                position: 1, inputTokenID: 11,
                tensors: [
                    ReferenceTensor(name: "activation", quantity: .fp16, values: [1, 2]),
                    ReferenceTensor(name: "logits", quantity: .logits, values: [1, 3])
                ],
                routes: [2: [0, 1]], qsa: [3: [2, 4]],
                ple: PLEParityDecision(inputTokenID: 11, rowIDs: [4, 8])),
            position(2, token: 12)
        ]
    }

    private static func position(_ position: Int, token: Int32) -> ReferencePosition {
        ReferencePosition(
            position: position, inputTokenID: token,
            tensors: [ReferenceTensor(name: "activation", quantity: .fp16, values: [1])],
            routes: [:], qsa: [:], ple: nil)
    }

    private func writeCapture(
        to url: URL, generatedTokenIDs: [Int32], positions: [ReferencePosition]
    ) throws {
        if FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.removeItem(at: url)
        }
        let prompt: [Int32] = positions.count == 1 ? [10] : [10, 11]
        let writer = try ReferenceCaptureStreamWriter(
            url: url, promptTokenIDs: prompt, probePlan: .full)
        for position in positions { try writer.append(position) }
        _ = try writer.finish(generatedTokenIDs: generatedTokenIDs)
    }

    private func makeDirectory() throws -> URL {
        let base =
            ProcessInfo.processInfo.environment["TTDD_TEST_ROOT"].map {
                URL(fileURLWithPath: $0, isDirectory: true)
            } ?? FileManager.default.temporaryDirectory
        let url = base.appendingPathComponent(
            "ttdd-capture-stream-tests/\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
