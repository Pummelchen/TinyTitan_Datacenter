import Foundation
import Metal
import TinyTitanCore

private enum ResidentBufferTestError: Error {
    case wrongBytes(String)
    case wrongIdentity
    case wrongOffset
}

@main
private struct ResidentBufferTests {
    private static func entry(
        fileOffset: UInt64, sizeBytes: UInt64,
        scaleOffset: UInt64 = 0, scaleSize: UInt64 = 0,
        biasOffset: UInt64 = 0, biasSize: UInt64 = 0
    ) -> ResidentIndexEntry {
        ResidentIndexEntry(
            fileOffset: fileOffset, sizeBytes: sizeBytes,
            scaleOffset: scaleOffset, scaleSize: scaleSize,
            biasOffset: biasOffset, biasSize: biasSize
        )
    }

    private static func verify(
        _ view: TensorView, offset: UInt64, count: UInt64,
        original: [UInt8], sourceOffset: UInt64, label: String
    ) throws {
        let pointer = view.buffer.contents().advanced(
            by: Int(offset)
        ).assumingMemoryBound(to: UInt8.self)
        for index in 0..<Int(count) {
            guard pointer[index] == original[Int(sourceOffset) + index] else {
                throw ResidentBufferTestError.wrongBytes("\(label) at \(index)")
            }
        }
    }

    static func main() throws {
        let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let page = UInt64(getpagesize())
        let original = (0..<(Int(page) * 4)).map { UInt8($0 % 251) }
        let firstOffset = page + 4
        let overlapOffset = page + 104
        let scaleOffset = page * 2
        let biasOffset = page * 2 + 808
        let disjointOffset = page * 3 + 712
        let file = root.appendingPathComponent("weights.bin")
        try Data(original).write(to: file)
        let persisted = try Data(contentsOf: file).withUnsafeBytes { Array($0) }
        let device = try XCTUnwrapMetalDevice()
        let resident = try ResidentBuffer(
            fileURL: file, fileOffset: page, residentSize: page * 3, device: device
        )

        let firstEntry = entry(
            fileOffset: firstOffset, sizeBytes: 4,
            scaleOffset: scaleOffset, scaleSize: 2, biasOffset: biasOffset, biasSize: 2
        )
        let overlapEntry = entry(
            fileOffset: overlapOffset, sizeBytes: 8,
            scaleOffset: scaleOffset, scaleSize: 2, biasOffset: biasOffset, biasSize: 2
        )
        let first = try resident.view(firstEntry)
        let overlap = try resident.view(overlapEntry)
        guard first.buffer === overlap.buffer else {
            throw ResidentBufferTestError.wrongIdentity
        }
        guard first.offset == 4, first.scaleOffset == page, first.biasOffset == page + 808,
              overlap.offset == 104
        else { throw ResidentBufferTestError.wrongOffset }

        for _ in 0..<3 {
            let firstRead = try resident.view(firstEntry)
            let overlapRead = try resident.view(overlapEntry)
            try verify(
                firstRead, offset: firstRead.offset, count: 4,
                original: persisted, sourceOffset: firstOffset, label: "first tensor"
            )
            try verify(
                firstRead, offset: firstRead.scaleOffset, count: 2,
                original: persisted, sourceOffset: scaleOffset, label: "first scale"
            )
            try verify(
                firstRead, offset: firstRead.biasOffset, count: 2,
                original: persisted, sourceOffset: biasOffset, label: "first bias"
            )
            try verify(
                overlapRead, offset: overlapRead.offset, count: 8,
                original: persisted, sourceOffset: overlapOffset, label: "overlap tensor"
            )
            try verify(
                overlapRead, offset: overlapRead.scaleOffset, count: 2,
                original: persisted, sourceOffset: scaleOffset, label: "overlap scale"
            )
            try verify(
                overlapRead, offset: overlapRead.biasOffset, count: 2,
                original: persisted, sourceOffset: biasOffset, label: "overlap bias"
            )
        }

        let disjoint = try resident.view(entry(fileOffset: disjointOffset, sizeBytes: 16))
        guard disjoint.buffer !== first.buffer, disjoint.offset == 712 else {
            throw ResidentBufferTestError.wrongIdentity
        }
        try verify(
            disjoint, offset: disjoint.offset, count: 16,
            original: persisted, sourceOffset: disjointOffset, label: "disjoint tensor"
        )
        print("ResidentBufferTests: real mmap/Metal reads match every original source byte")
    }
}

private func XCTUnwrapMetalDevice() throws -> MTLDevice {
    guard let device = MTLCreateSystemDefaultDevice() else {
        throw ResidentBufferTestError.wrongIdentity
    }
    return device
}
