import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoIndexerKeyStorageTests: XCTestCase {
    func testGrowableBufferMatchesDataScoring() throws {
        let context = try MetalContext()
        let indexer = try Mistral5NanoIndexer(context: context)
        let storage = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: 5, initialCapacity: 2)
        var keyData = Data()
        let query = (0..<512).map { Float(($0 * 11) % 41) / 37 }
        let weights = (0..<4).map { Float($0 + 1) / 5 }
        for row in 0..<5 {
            let key = (0..<128).map { Float(($0 * 7 + row * 13) % 53) / 31 }
            try storage.append(key)
            let bits = key.map { BF16.fromFloat($0) }
            keyData.append(bits.withUnsafeBytes { Data($0) })
        }
        XCTAssertEqual(storage.count, 5)
        XCTAssertThrowsError(try storage.append([Float](repeating: 0, count: 128)))
        XCTAssertThrowsError(try storage.append([Float](repeating: 0, count: 127)))

        let viaData = try indexer.scores(
            query: query, weights: weights,
            keyCacheBF16: keyData, keyCount: 5)
        let viaBuffer = try indexer.scores(
            query: query, weights: weights,
            keyBuffer: storage.bf16Buffer, keyCount: 5)
        for index in 0..<5 {
            XCTAssertEqual(viaBuffer[index], viaData[index], accuracy: 1e-5)
        }
        let candidatesFromData = try indexer.localCandidates(
            query: query, weights: weights, keyCacheBF16: keyData,
            keyCount: 5, topK: 3, rank: 0, worldSize: 4)
        let candidatesFromBuffer = try indexer.localCandidates(
            query: query, weights: weights, keyBuffer: storage.bf16Buffer,
            keyCount: 5, topK: 3, rank: 0, worldSize: 4)
        XCTAssertEqual(candidatesFromData, candidatesFromBuffer)
    }
}
