import Foundation
import XCTest
import Core
@testable import Runtime

final class LookaheadStagerTests: XCTestCase {
    func testDirectWriteReservationIsInvisibleUntilCommitAndAbort() throws {
        let l2 = try XCTUnwrap(
            POSIXExpertVictimCache(
                narrowCapacity: 2, wideCapacity: 2,
                narrowByteStride: 4096, wideByteStride: 8192,
                pretouchPages: false))
        let key = ExpertKey(layer: 0, expert: 0)
        let pointer = try XCTUnwrap(l2.reserveForDirectWrite(key: key, byteCount: 4096))
        XCTAssertFalse(l2.contains(key))
        pointer.assumingMemoryBound(to: UInt8.self).initialize(repeating: 0xAB, count: 4096)
        l2.commitDirectWrite(key: key)
        XCTAssertTrue(l2.contains(key))

        var output = [UInt8](repeating: 0, count: 4096)
        let taken = output.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return l2.tryTakeAndCopy(key: key, destination: base, expectedBytes: 4096)
        }
        XCTAssertTrue(taken)
        XCTAssertTrue(output.allSatisfy { $0 == 0xAB })

        _ = try XCTUnwrap(l2.reserveForDirectWrite(key: key, byteCount: 4096))
        l2.abortDirectWrite(key: key)
        XCTAssertFalse(l2.contains(key))
    }

    func testStagerReadsIntoL2AndDeduplicates() throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(path: "ttdd-lookahead-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appending(path: "experts.bin")
        try Data(repeating: 0x5A, count: 65_536).write(to: file)
        let reader = try NVMeSliceReader(
            fileURL: file, workerCount: 1, useNoCache: true,
            enableLZMESHDecompression: false)
        let l2 = try XCTUnwrap(
            POSIXExpertVictimCache(
                narrowCapacity: 1, wideCapacity: 1,
                narrowByteStride: 16_384, wideByteStride: 16_384,
                pretouchPages: false))
        let key = ExpertKey(layer: 1, expert: 0)
        let plan = StagedReadPlan(
            reader: reader, fileOffset: 0, logicalSlotBytes: 16_384,
            physReadBytes: 16_384, lzmeshCompressedBytes: 0, lzmeshRawOutputBytes: 0)
        let stager = LookaheadStager(
            l2: l2,
            readerFor: { _ in plan },
            isResident: { l2.contains($0) },
            workers: 1, maxQueued: 4, maxInflight: 1)
        stager.submit(
            [LookaheadRequest(key: key, priority: 0), LookaheadRequest(key: key, priority: 0)],
            generation: 1)
        let deadline = DispatchTime.now().uptimeNanoseconds + 10_000_000_000
        while !l2.contains(key), DispatchTime.now().uptimeNanoseconds < deadline {
            Thread.sleep(forTimeInterval: 0.0005)
        }
        XCTAssertTrue(l2.contains(key))
        XCTAssertTrue(stager.contains(key))
        XCTAssertEqual(stager.stats.submitted, 2)
        XCTAssertEqual(stager.stats.deduped, 1)
        XCTAssertEqual(stager.stats.read, 1)
        XCTAssertEqual(stager.stats.bytes, 16_384)

        var output = [UInt8](repeating: 0, count: 16_384)
        let taken = output.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return l2.tryTakeAndCopy(key: key, destination: base, expectedBytes: 16_384)
        }
        XCTAssertTrue(taken)
        XCTAssertTrue(output.allSatisfy { $0 == 0x5A })
        stager.noteConsumed(key)
        XCTAssertEqual(stager.stats.consumed, 1)
        XCTAssertFalse(stager.contains(key))
    }
}
