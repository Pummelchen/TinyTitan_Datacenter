import Foundation

public enum ReferenceCaptureInput {
    public static func open(_ url: URL, scratchDirectory: URL) throws -> any ReferencePositionReading {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            throw TinyTitanCaptureLoaderError.invalidArtifact(url.path)
        }
        if isDirectory.boolValue {
            return try TinyTitanCaptureStreamLoader.open(root: url, scratchDirectory: scratchDirectory)
        }
        if url.pathExtension.lowercased() == "jsonl" {
            return try ReferenceCaptureStreamReader(url: url)
        }
        return try MaterializedCaptureReader(capture: load(url))
    }

    public static func load(_ url: URL) throws -> ReferenceCapture {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            throw TinyTitanCaptureLoaderError.invalidArtifact(url.path)
        }
        if isDirectory.boolValue { return try TinyTitanCaptureLoader.load(root: url) }
        return try JSONDecoder().decode(ReferenceCapture.self, from: Data(contentsOf: url))
    }
}

private final class MaterializedCaptureReader: ReferencePositionReading {
    let header: ReferenceCaptureStreamHeader
    let summary: ReferenceCaptureStreamSummary?
    private var positions: ArraySlice<ReferencePosition>

    init(capture: ReferenceCapture) throws {
        let inputs = capture.promptTokenIDs + capture.generatedTokenIDs.dropLast()
        guard !inputs.isEmpty, inputs.count == capture.positions.count else {
            throw ReferenceCaptureStreamError.tokenCoverage
        }
        for (index, position) in capture.positions.enumerated() {
            guard position.position == index, position.inputTokenID == inputs[index] else {
                throw ReferenceCaptureStreamError.tokenCoverage
            }
        }
        header = ReferenceCaptureStreamHeader(promptTokenIDs: capture.promptTokenIDs, probePlan: .full)
        summary = ReferenceCaptureStreamSummary(
            generatedTokenIDs: capture.generatedTokenIDs, positionCount: capture.positions.count)
        positions = capture.positions[...]
    }

    func nextPosition() -> ReferencePosition? { positions.popFirst() }
}
