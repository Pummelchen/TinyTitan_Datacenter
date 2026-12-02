import Foundation

private enum TensorWindowTestError: Error {
    case mismatchedBytes(String)
    case unexpectedIdentity
    case invalidPlanAccepted
}

@main
private struct TensorWindowTests {
    private final class MappedFixture {
        let bytes: [UInt8]

        init(bytes: [UInt8]) {
            self.bytes = bytes
        }
    }

    private static func window(
        fileOffset: UInt64,
        sizeBytes: UInt64,
        scaleOffset: UInt64 = 0,
        scaleSize: UInt64 = 0,
        biasOffset: UInt64 = 0,
        biasSize: UInt64 = 0
    ) throws -> ResidentTensorWindow {
        try ResidentTensorWindow.make(
            fileOffset: fileOffset, sizeBytes: sizeBytes,
            scaleOffset: scaleOffset, scaleSize: scaleSize,
            biasOffset: biasOffset, biasSize: biasSize,
            regionStart: 4096, regionSize: 12_288,
            pageSize: 4096, maxBufferLength: 65_536
        )
    }

    private static func assertBytes(
        _ actual: [UInt8], offset: UInt64, count: UInt64,
        original: [UInt8], sourceOffset: UInt64, label: String
    ) throws {
        for index in 0..<Int(count) {
            guard actual[Int(offset) + index] == original[Int(sourceOffset) + index] else {
                throw TensorWindowTestError.mismatchedBytes("\(label) at \(index)")
            }
        }
    }

    private static func verify(
        _ plan: ResidentTensorWindow, mapped: MappedFixture, original: [UInt8],
        fileOffset: UInt64, sizeBytes: UInt64,
        scaleOffset: UInt64, scaleSize: UInt64,
        biasOffset: UInt64, biasSize: UInt64
    ) throws {
        try assertBytes(
            mapped.bytes, offset: plan.fileRelativeOffset, count: sizeBytes,
            original: original, sourceOffset: fileOffset, label: "tensor"
        )
        try assertBytes(
            mapped.bytes, offset: plan.scaleRelativeOffset, count: scaleSize,
            original: original, sourceOffset: scaleOffset, label: "scale"
        )
        try assertBytes(
            mapped.bytes, offset: plan.biasRelativeOffset, count: biasSize,
            original: original, sourceOffset: biasOffset, label: "bias"
        )
    }

    static func main() throws {
        let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let original = (0..<16_384).map { UInt8($0 % 251) }
        let file = root.appendingPathComponent("weights.bin")
        try Data(original).write(to: file)
        let persisted = try Data(contentsOf: file).withUnsafeBytes { Array($0) }
        let cache = ResidentTensorWindowCache<MappedFixture>()
        var mappings = 0

        let first = try window(
            fileOffset: 4100, sizeBytes: 4,
            scaleOffset: 8192, scaleSize: 2,
            biasOffset: 9000, biasSize: 2
        )
        guard first.key.fileOffset == 4096, first.key.length == 8192,
              first.fileRelativeOffset == 4,
              first.scaleRelativeOffset == 4096,
              first.biasRelativeOffset == 4904
        else { throw TensorWindowTestError.invalidPlanAccepted }

        let overlapping = try window(
            fileOffset: 4200, sizeBytes: 8,
            scaleOffset: 8192, scaleSize: 2,
            biasOffset: 9000, biasSize: 2
        )
        guard overlapping.key == first.key,
              overlapping.fileRelativeOffset == 104
        else { throw TensorWindowTestError.invalidPlanAccepted }

        func mapped(_ plan: ResidentTensorWindow) throws -> MappedFixture {
            cache.value(for: plan) {
                mappings += 1
                let lower = Int(plan.key.fileOffset)
                let upper = lower + Int(plan.key.length)
                return MappedFixture(bytes: Array(persisted[lower..<upper]))
            }
        }

        let firstMapping = try mapped(first)
        let overlappingMapping = try mapped(overlapping)
        guard firstMapping === overlappingMapping, mappings == 1 else {
            throw TensorWindowTestError.unexpectedIdentity
        }
        for _ in 0..<3 {
            try verify(
                first, mapped: mapped(first), original: persisted,
                fileOffset: 4100, sizeBytes: 4,
                scaleOffset: 8192, scaleSize: 2, biasOffset: 9000, biasSize: 2
            )
            try verify(
                overlapping, mapped: mapped(overlapping), original: persisted,
                fileOffset: 4200, sizeBytes: 8,
                scaleOffset: 8192, scaleSize: 2, biasOffset: 9000, biasSize: 2
            )
        }
        guard mappings == 1 else { throw TensorWindowTestError.unexpectedIdentity }

        let disjoint = try window(fileOffset: 13_000, sizeBytes: 16)
        guard disjoint.key.fileOffset == 12_288, disjoint.key.length == 4096,
              disjoint.fileRelativeOffset == 712
        else { throw TensorWindowTestError.invalidPlanAccepted }
        let disjointMapping = try mapped(disjoint)
        guard disjointMapping !== firstMapping, mappings == 2 else {
            throw TensorWindowTestError.unexpectedIdentity
        }
        try assertBytes(
            disjointMapping.bytes, offset: disjoint.fileRelativeOffset, count: 16,
            original: persisted, sourceOffset: 13_000, label: "disjoint"
        )

        do {
            _ = try window(fileOffset: 4095, sizeBytes: 1)
            throw TensorWindowTestError.invalidPlanAccepted
        } catch ResidentTensorWindowError.spanOutsideResidentRegion {
        } catch { throw error }
        do {
            _ = try window(fileOffset: 4100, sizeBytes: 0)
            throw TensorWindowTestError.invalidPlanAccepted
        } catch ResidentTensorWindowError.emptyTensor {
        } catch { throw error }

        print("TensorWindowTests: overlapping identity, byte fidelity, offsets, and disjoint windows passed")
    }
}
