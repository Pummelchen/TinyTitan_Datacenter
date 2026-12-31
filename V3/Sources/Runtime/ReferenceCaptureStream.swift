import Darwin
import Foundation

public struct ReferenceCaptureStreamLimits: Equatable, Sendable {
    public let maxLineBytes: Int
    public let maxPositions: Int
    public let maxTotalBytes: Int

    public init(maxLineBytes: Int, maxPositions: Int, maxTotalBytes: Int = .max) {
        self.maxLineBytes = maxLineBytes
        self.maxPositions = maxPositions
        self.maxTotalBytes = maxTotalBytes
    }

    public static let `default` = ReferenceCaptureStreamLimits(
        maxLineBytes: 64 * 1024 * 1024, maxPositions: 1_000_000)
}

public struct ReferenceCaptureStreamHeader: Equatable, Codable, Sendable {
    public let schemaVersion: Int
    public let promptTokenIDs: [Int32]
    public let probePlan: ReferenceTrace.RetentionPolicy

    public init(promptTokenIDs: [Int32], probePlan: ReferenceTrace.RetentionPolicy) {
        schemaVersion = 1
        self.promptTokenIDs = promptTokenIDs
        self.probePlan = probePlan
    }
}

public struct ReferenceCaptureStreamSummary: Equatable, Codable, Sendable {
    public let generatedTokenIDs: [Int32]
    public let positionCount: Int

    public init(generatedTokenIDs: [Int32], positionCount: Int) {
        self.generatedTokenIDs = generatedTokenIDs
        self.positionCount = positionCount
    }
}

public enum ReferenceCaptureStreamError: Error, Equatable, Sendable {
    case invalidLimits
    case invalidHeader(String)
    case invalidSummary(String)
    case invalidProbePlan
    case unsupportedSchemaVersion(Int)
    case malformedRecord(line: Int)
    case oversizedRecord(limit: Int)
    case unexpectedRecord(String)
    case missingSummary
    case duplicatePosition(Int)
    case nonContiguousPosition(expected: Int, actual: Int)
    case totalByteLimitExceeded
    case positionLimitExceeded
    case tokenCoverage
    case duplicateTensor(position: Int, name: String)
    case nonFiniteValue(position: Int, tensor: String, index: Int)
    case destinationExists(String)
    case writerFinished
    case directorySyncFailed(String)
}

public final class ReferenceCaptureStreamWriter {
    public let url: URL
    public let header: ReferenceCaptureStreamHeader
    public let limits: ReferenceCaptureStreamLimits

    private let temporaryURL: URL
    private let handle: FileHandle
    private var inputTokenIDs: [Int32] = []
    private var nextExpectedPosition = 0
    private var bytesWritten = 0
    private var finished = false
    private var closed = false

    public init(
        url: URL, promptTokenIDs: [Int32],
        probePlan: ReferenceTrace.RetentionPolicy = .full,
        limits: ReferenceCaptureStreamLimits = .default
    ) throws {
        guard limits.maxLineBytes > 0, limits.maxPositions >= 0, limits.maxTotalBytes > 0 else {
            throw ReferenceCaptureStreamError.invalidLimits
        }
        let header = ReferenceCaptureStreamHeader(
            promptTokenIDs: promptTokenIDs, probePlan: probePlan)
        try ReferenceCaptureStreamValidation.header(header)
        guard !FileManager.default.fileExists(atPath: url.path) else {
            throw ReferenceCaptureStreamError.destinationExists(url.path)
        }
        self.url = url
        self.header = header
        self.limits = limits
        temporaryURL = url.deletingLastPathComponent().appendingPathComponent(
            ".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard FileManager.default.createFile(atPath: temporaryURL.path, contents: nil) else {
            throw ReferenceCaptureStreamError.malformedRecord(line: 0)
        }
        do {
            handle = try FileHandle(forWritingTo: temporaryURL)
            try write(
                ReferenceCaptureStreamHeaderRecord(
                    kind: ReferenceCaptureStreamRecordKind.header, header: header))
        } catch {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw error
        }
    }

    deinit {
        if !closed { try? handle.close() }
        if !finished { try? FileManager.default.removeItem(at: temporaryURL) }
    }

    public func append(_ position: ReferencePosition) throws {
        guard !finished else { throw ReferenceCaptureStreamError.writerFinished }
        guard nextExpectedPosition < limits.maxPositions else {
            throw ReferenceCaptureStreamError.positionLimitExceeded
        }
        if position.position < nextExpectedPosition {
            throw ReferenceCaptureStreamError.duplicatePosition(position.position)
        }
        guard position.position == nextExpectedPosition else {
            throw ReferenceCaptureStreamError.nonContiguousPosition(
                expected: nextExpectedPosition, actual: position.position)
        }
        try ReferenceCaptureStreamValidation.position(position)
        try write(
            ReferenceCaptureStreamPositionRecord(
                kind: ReferenceCaptureStreamRecordKind.position, position: position))
        inputTokenIDs.append(position.inputTokenID)
        nextExpectedPosition += 1
    }

    @discardableResult
    public func finish(
        generatedTokenIDs: [Int32]
    ) throws -> ReferenceCaptureStreamSummary {
        guard !finished else { throw ReferenceCaptureStreamError.writerFinished }
        guard generatedTokenIDs.allSatisfy({ $0 >= 0 }) else {
            throw ReferenceCaptureStreamError.invalidSummary("generated token IDs")
        }
        let expectedTokens = header.promptTokenIDs + generatedTokenIDs.dropLast()
        guard inputTokenIDs == expectedTokens else {
            throw ReferenceCaptureStreamError.tokenCoverage
        }
        try ReferenceCaptureStreamValidation.probeCoverage(
            header.probePlan, positionCount: expectedTokens.count)
        let summary = ReferenceCaptureStreamSummary(
            generatedTokenIDs: generatedTokenIDs, positionCount: nextExpectedPosition)
        try write(
            ReferenceCaptureStreamSummaryRecord(
                kind: ReferenceCaptureStreamRecordKind.summary, summary: summary))
        try handle.synchronize()
        try handle.close()
        closed = true
        try FileManager.default.moveItem(at: temporaryURL, to: url)
        try syncDirectory(url.deletingLastPathComponent())
        finished = true
        return summary
    }

    private func syncDirectory(_ directory: URL) throws {
        let descriptor = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw ReferenceCaptureStreamError.directorySyncFailed(directory.path)
        }
        defer { Darwin.close(descriptor) }
        guard Darwin.fsync(descriptor) == 0 else {
            throw ReferenceCaptureStreamError.directorySyncFailed(directory.path)
        }
    }

    private func write<Value: Encodable>(_ value: Value) throws {
        let line = try ReferenceCaptureStreamCoding.line(value, limit: limits.maxLineBytes)
        guard line.count <= limits.maxTotalBytes - bytesWritten else {
            throw ReferenceCaptureStreamError.totalByteLimitExceeded
        }
        try handle.write(contentsOf: line)
        bytesWritten += line.count
    }
}

public protocol ReferencePositionReading: AnyObject {
    var header: ReferenceCaptureStreamHeader { get }
    var summary: ReferenceCaptureStreamSummary? { get }
    func nextPosition() throws -> ReferencePosition?
}

public final class ReferenceCaptureStreamReader: ReferencePositionReading {
    public let header: ReferenceCaptureStreamHeader
    public let limits: ReferenceCaptureStreamLimits
    public private(set) var summary: ReferenceCaptureStreamSummary?

    private let handle: FileHandle
    private var buffer = Data()
    private var reachedEOF = false
    private var lineNumber = 1
    private var nextExpectedPosition = 0
    private var inputTokenIDs: [Int32] = []
    private var closed = false

    public init(
        url: URL, limits: ReferenceCaptureStreamLimits = .default
    ) throws {
        guard limits.maxLineBytes > 0, limits.maxPositions >= 0, limits.maxTotalBytes > 0 else {
            throw ReferenceCaptureStreamError.invalidLimits
        }
        let handle = try FileHandle(forReadingFrom: url)
        var buffer = Data()
        var reachedEOF = false
        do {
            guard try handle.seekToEnd() <= UInt64(limits.maxTotalBytes) else {
                throw ReferenceCaptureStreamError.totalByteLimitExceeded
            }
            try handle.seek(toOffset: 0)
            guard
                let line = try Self.readLine(
                    handle: handle, buffer: &buffer, reachedEOF: &reachedEOF, limits: limits)
            else { throw ReferenceCaptureStreamError.malformedRecord(line: 1) }
            let kind = try Self.kind(line, line: 1)
            guard kind == ReferenceCaptureStreamRecordKind.header else {
                throw ReferenceCaptureStreamError.unexpectedRecord(kind)
            }
            let record = try Self.decode(ReferenceCaptureStreamHeaderRecord.self, from: line, line: 1)
            guard record.header.schemaVersion == 1 else {
                throw ReferenceCaptureStreamError.unsupportedSchemaVersion(record.header.schemaVersion)
            }
            try ReferenceCaptureStreamValidation.header(record.header)
            header = record.header
            self.handle = handle
            self.limits = limits
            self.buffer = buffer
            self.reachedEOF = reachedEOF
            lineNumber = 2
        } catch {
            try? handle.close()
            throw error
        }
    }

    deinit {
        if !closed { try? handle.close() }
    }

    public func nextPosition() throws -> ReferencePosition? {
        guard summary == nil else { return nil }
        guard let line = try readLine() else {
            throw ReferenceCaptureStreamError.missingSummary
        }
        let currentLine = lineNumber
        lineNumber += 1
        let kind = try Self.kind(line, line: currentLine)
        switch kind {
        case ReferenceCaptureStreamRecordKind.position:
            guard nextExpectedPosition < limits.maxPositions else {
                throw ReferenceCaptureStreamError.positionLimitExceeded
            }
            let record = try Self.decode(
                ReferenceCaptureStreamPositionRecord.self, from: line, line: currentLine)
            let position = record.position
            if position.position < nextExpectedPosition {
                throw ReferenceCaptureStreamError.duplicatePosition(position.position)
            }
            guard position.position == nextExpectedPosition else {
                throw ReferenceCaptureStreamError.nonContiguousPosition(
                    expected: nextExpectedPosition, actual: position.position)
            }
            try ReferenceCaptureStreamValidation.position(position)
            inputTokenIDs.append(position.inputTokenID)
            nextExpectedPosition += 1
            return position
        case ReferenceCaptureStreamRecordKind.summary:
            let record = try Self.decode(
                ReferenceCaptureStreamSummaryRecord.self, from: line, line: currentLine)
            let summary = record.summary
            guard summary.positionCount == nextExpectedPosition,
                summary.generatedTokenIDs.allSatisfy({ $0 >= 0 })
            else { throw ReferenceCaptureStreamError.invalidSummary("position count or generated token IDs") }
            let expectedTokens = header.promptTokenIDs + summary.generatedTokenIDs.dropLast()
            guard inputTokenIDs == expectedTokens else {
                throw ReferenceCaptureStreamError.tokenCoverage
            }
            try ReferenceCaptureStreamValidation.probeCoverage(
                header.probePlan, positionCount: expectedTokens.count)
            guard try readLine() == nil else {
                throw ReferenceCaptureStreamError.unexpectedRecord("trailing")
            }
            self.summary = summary
            try handle.close()
            closed = true
            return nil
        default:
            throw ReferenceCaptureStreamError.unexpectedRecord(kind)
        }
    }

    private static func kind(_ line: Data, line lineNumber: Int) throws -> String {
        try decode(ReferenceCaptureStreamKindRecord.self, from: line, line: lineNumber).kind
    }

    private static func decode<Value: Decodable>(
        _ type: Value.Type, from line: Data, line lineNumber: Int
    ) throws -> Value {
        do {
            return try JSONDecoder().decode(type, from: line)
        } catch {
            throw ReferenceCaptureStreamError.malformedRecord(line: lineNumber)
        }
    }

    private func readLine() throws -> Data? {
        try Self.readLine(
            handle: handle, buffer: &buffer, reachedEOF: &reachedEOF, limits: limits)
    }

    private static func readLine(
        handle: FileHandle, buffer: inout Data, reachedEOF: inout Bool,
        limits: ReferenceCaptureStreamLimits
    ) throws -> Data? {
        while true {
            if let newline = buffer.firstIndex(of: 0x0a) {
                let line = Data(buffer[..<newline])
                buffer.removeSubrange(...newline)
                guard line.count <= limits.maxLineBytes else {
                    throw ReferenceCaptureStreamError.oversizedRecord(limit: limits.maxLineBytes)
                }
                return line
            }
            if reachedEOF {
                guard !buffer.isEmpty else { return nil }
                let line = buffer
                buffer.removeAll(keepingCapacity: false)
                guard line.count <= limits.maxLineBytes else {
                    throw ReferenceCaptureStreamError.oversizedRecord(limit: limits.maxLineBytes)
                }
                return line
            }
            let chunk = try handle.read(upToCount: 32 * 1024) ?? Data()
            if chunk.isEmpty {
                reachedEOF = true
            } else {
                buffer.append(chunk)
                if buffer.count > limits.maxLineBytes,
                    !buffer.contains(0x0a)
                {
                    throw ReferenceCaptureStreamError.oversizedRecord(limit: limits.maxLineBytes)
                }
            }
        }
    }
}

public extension ReferenceParityComparator {
    static func firstDivergence(
        expected: any ReferencePositionReading, actual: any ReferencePositionReading
    ) throws -> String? {
        if expected.header.promptTokenIDs != actual.header.promptTokenIDs {
            return "prompt token IDs differ"
        }
        while true {
            let expectedPosition = try expected.nextPosition()
            let actualPosition = try actual.nextPosition()
            switch (expectedPosition, actualPosition) {
            case let (left?, right?):
                let expectedCapture = ReferenceCapture(
                    promptTokenIDs: expected.header.promptTokenIDs,
                    generatedTokenIDs: [], positions: [left])
                let actualCapture = ReferenceCapture(
                    promptTokenIDs: expected.header.promptTokenIDs,
                    generatedTokenIDs: [], positions: [right])
                if let difference = try firstDivergence(
                    expected: expectedCapture, actual: actualCapture)
                {
                    return difference
                }
            case (nil, nil):
                return expected.summary?.generatedTokenIDs == actual.summary?.generatedTokenIDs
                    ? nil : "generated token IDs differ"
            default:
                return "position coverage differs"
            }
        }
    }
}

private enum ReferenceCaptureStreamRecordKind {
    static let header = "header"
    static let position = "position"
    static let summary = "summary"
}

private struct ReferenceCaptureStreamKindRecord: Decodable {
    let kind: String
}

private struct ReferenceCaptureStreamHeaderRecord: Codable {
    let kind: String
    let header: ReferenceCaptureStreamHeader
}

private struct ReferenceCaptureStreamPositionRecord: Codable {
    let kind: String
    let position: ReferencePosition
}

private struct ReferenceCaptureStreamSummaryRecord: Codable {
    let kind: String
    let summary: ReferenceCaptureStreamSummary
}

private enum ReferenceCaptureStreamCoding {
    static func line<Value: Encodable>(_ value: Value, limit: Int) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var data = try encoder.encode(value)
        guard data.count <= limit else {
            throw ReferenceCaptureStreamError.oversizedRecord(limit: limit)
        }
        data.append(0x0a)
        return data
    }
}

private enum ReferenceCaptureStreamValidation {
    static func header(_ header: ReferenceCaptureStreamHeader) throws {
        guard !header.promptTokenIDs.isEmpty,
            header.promptTokenIDs.allSatisfy({ $0 >= 0 })
        else { throw ReferenceCaptureStreamError.invalidHeader("prompt token IDs") }
        if case let .bounded(selectedPositions, limits) = header.probePlan {
            guard selectedPositions.allSatisfy({ $0 >= 0 }),
                limits.maxEntries > 0, limits.maxBytes > 0,
                limits.maxSelections > 0, limits.maxSelectedPositions > 0,
                selectedPositions.count <= limits.maxSelectedPositions
            else { throw ReferenceCaptureStreamError.invalidProbePlan }
        }
    }

    static func position(_ position: ReferencePosition) throws {
        guard position.inputTokenID >= 0 else {
            throw ReferenceCaptureStreamError.tokenCoverage
        }
        var names = Set<String>()
        for tensor in position.tensors {
            guard names.insert(tensor.name).inserted else {
                throw ReferenceCaptureStreamError.duplicateTensor(
                    position: position.position, name: tensor.name)
            }
            for (index, value) in tensor.values.enumerated() where !value.isFinite {
                throw ReferenceCaptureStreamError.nonFiniteValue(
                    position: position.position, tensor: tensor.name, index: index)
            }
        }
    }

    static func probeCoverage(
        _ plan: ReferenceTrace.RetentionPolicy, positionCount: Int
    ) throws {
        if case let .bounded(selectedPositions, _) = plan,
            selectedPositions.contains(where: { $0 >= positionCount })
        {
            throw ReferenceCaptureStreamError.invalidProbePlan
        }
    }
}
