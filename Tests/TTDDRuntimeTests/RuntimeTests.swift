import Foundation
import XCTest
import TTDDCore
import TTDDPackage
import TTDDMetal
@testable import TTDDRuntime

final class RuntimeTests: XCTestCase {
    func testSynchronizedGlobalExpertCacheHasZeroDriftAcrossFourRanks() throws {
        let caches = (0..<4).map { _ in SynchronizedGlobalExpertCache(capacity: 32) }
        for step in 0..<25 {
            let layer = UInt8(step % 48)
            let base = UInt16((step * 7) % 500)
            let experts: [UInt16] = (0..<10).map { (base + UInt16($0)) % 512 }
            let plan = try RoutePlan(layer: layer, expertIDs: experts)
            let results = caches.map { $0.resolve(plan: plan) }
            for r in 1..<4 {
                XCTAssertEqual(results[r], results[0], "Rank \(r) cache drifted at step \(step)")
                XCTAssertEqual(caches[r].snapshot, caches[0].snapshot)
            }
        }
        XCTAssertGreaterThan(caches[0].hits + caches[0].misses, 0)
    }

    func testNVMeSliceReaderReadsAlignedRecordsInParallelIntoMetalBuffers() throws {
        let ctx = try MetalContext()
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-nvme-test-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        let recSize = 16 * 1024 // 16 KiB-aligned
        let count = 8
        var fileData = Data(capacity: recSize * count)
        for i in 0..<count {
            fileData.append(Data(repeating: UInt8(0x20 + i), count: recSize))
        }
        try fileData.write(to: tempURL)

        let reader = try NVMeSliceReader(fileURL: tempURL, workerCount: 4)
        defer { reader.close() }

        let bufs = try (0..<count).map { _ in try ctx.makeSharedBuffer(byteCount: recSize) }
        let requests = (0..<count).map { i in
            SliceReadRequest(
                fileOffset: UInt64(i * recSize),
                byteCount: recSize,
                destination: bufs[i].contents()
            )
        }
        try reader.readBatch(requests)

        for i in 0..<count {
            let expected = UInt8(0x20 + i)
            let ptr = bufs[i].contents().assumingMemoryBound(to: UInt8.self)
            XCTAssertEqual(ptr[0], expected)
            XCTAssertEqual(ptr[recSize - 1], expected)
        }
    }
}
