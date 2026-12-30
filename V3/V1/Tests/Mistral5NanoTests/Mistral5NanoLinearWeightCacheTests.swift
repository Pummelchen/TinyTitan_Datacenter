import Darwin
import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoLinearWeightCacheTests: XCTestCase {
    func testPageAlignedWeightsUseNoCopyPath() throws {
        let context = try MetalContext()
        let linear = try Mistral5NanoBF16LinearKernel(context: context)
        let rows = 64
        let columns = 256
        let byteCount = rows * columns * 2
        let pageSize = Int(getpagesize())
        XCTAssertEqual(byteCount % pageSize, 0)
        let bits = (0..<(rows * columns)).map { index in
            BF16.fromFloat(Float((index * 13) % 101 - 50) / 100)
        }
        let normal = bits.withUnsafeBytes { Data($0) }
        var raw: UnsafeMutableRawPointer?
        XCTAssertEqual(posix_memalign(&raw, pageSize, byteCount), 0)
        let pointer = try XCTUnwrap(raw)
        _ = bits.withUnsafeBytes { source in
            memcpy(pointer, source.baseAddress!, byteCount)
        }
        let aligned = Data(
            bytesNoCopy: pointer, count: byteCount,
            deallocator: .custom { pointer, _ in free(pointer) })
        let input = (0..<columns).map { index in
            Float((index * 17) % 31 - 15) / 13
        }
        let fromAligned = try linear.gemv(
            weights: aligned, input: input, rows: rows, columns: columns)
        let fromAlignedAgain = try linear.gemv(
            weights: aligned, input: input, rows: rows, columns: columns)
        let fromNormal = try linear.gemv(
            weights: normal, input: input, rows: rows, columns: columns)
        for index in 0..<rows {
            XCTAssertEqual(
                fromAligned[index], fromNormal[index], accuracy: 1e-5)
            XCTAssertEqual(
                fromAlignedAgain[index], fromAligned[index], accuracy: 1e-5)
        }
    }

    func testBatchedGemvMatchesIndividualCalls() throws {
        let context = try MetalContext()
        let linear = try Mistral5NanoBF16LinearKernel(context: context)
        let rows = [64, 32, 16]
        let columns = 256
        let input = (0..<columns).map {
            Float(($0 * 17) % 31 - 15) / 13
        }
        var weights: [Data] = []
        for (index, rowCount) in rows.enumerated() {
            let bits = (0..<(rowCount * columns)).map { element in
                BF16.fromFloat(
                    Float((element * (11 + index) + index * 7) % 101 - 50) / 100)
            }
            weights.append(bits.withUnsafeBytes { Data($0) })
        }
        let batch = try linear.gemvBatch(
            weights: weights, input: input, rows: rows)
        for index in 0..<rows.count {
            let individual = try linear.gemv(
                weights: weights[index], input: input,
                rows: rows[index], columns: columns)
            XCTAssertEqual(batch[index], individual)
        }
    }
}
