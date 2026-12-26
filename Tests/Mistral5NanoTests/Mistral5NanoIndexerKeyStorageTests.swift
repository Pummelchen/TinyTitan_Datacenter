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

final class Mistral5NanoIndexerKeyStorageQ8Tests: XCTestCase {
    private func makeKey(row: Int) -> [Float] {
        (0..<128).map { col in
            Float((col * 7 + row * 13) % 53 - 26) / 31.0
        }
    }

    func testQ8CPUAndGPUPackParityAndScoreTolerance() throws {
        let context = try MetalContext()
        let indexer = try Mistral5NanoIndexer(context: context)
        let maximumRows = 8
        let cpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: maximumRows,
            initialCapacity: 2, context: context, precision: .q8)
        let gpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: maximumRows,
            initialCapacity: 2, context: context, precision: .q8)
        XCTAssertEqual(cpu.keysRowBytes, 128)
        XCTAssertEqual(cpu.scaleRowBytes, 4)
        XCTAssertEqual(cpu.allocatedBytes, 2 * 132)

        let query = (0..<512).map { Float(($0 * 11) % 41) / 37.0 }
        let weights = (0..<4).map { Float($0 + 1) / 5.0 }
        var bf16Data = Data()
        for row in 0..<5 {
            let key = makeKey(row: row)
            try cpu.append(key)
            let bits = key.map { BF16.fromFloat($0) }
            bf16Data.append(bits.withUnsafeBytes { Data($0) })
            guard let keyBuffer = context.device.makeBuffer(
                bytes: key, length: key.count * MemoryLayout<Float>.stride,
                options: .storageModeShared),
                let command = context.commandQueue.makeCommandBuffer()
            else {
                XCTFail("cannot allocate q8 GPU pack buffers")
                return
            }
            let slot = try gpu.reserveSlot()
            try indexer.encodePackQ8(
                input: keyBuffer, keyStorage: gpu, row: slot, command: command)
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
        }
        XCTAssertEqual(cpu.captureFirstRows(5), gpu.captureFirstRows(5))
        XCTAssertEqual(cpu.snapshotRows().data, gpu.snapshotRows().data)

        let oracle = try indexer.scores(
            query: query, weights: weights,
            keyCacheBF16: bf16Data, keyCount: 5)
        let q8Scores = try indexer.scoresQ8(
            query: query, weights: weights,
            keyStorage: cpu, keyCount: 5)
        for i in 0..<5 {
            XCTAssertEqual(q8Scores[i], oracle[i], accuracy: 0.05)
        }

        // Exact snapshot restore round-trip and clone.
        let snapshot = cpu.snapshotRows()
        let restored = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: maximumRows,
            initialCapacity: 1, context: context, precision: .q8)
        try restored.restoreRows(snapshot.data, count: snapshot.count)
        XCTAssertEqual(restored.snapshotRows().data, snapshot.data)
        let cloned = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: maximumRows,
            initialCapacity: 1, context: context, precision: .q8)
        try cloned.clonePrefix(from: restored, rowCount: 5)
        XCTAssertEqual(cloned.snapshotRows().data, snapshot.data)

        // Trim and preallocate capacity management.
        try restored.resetAndTrim(baselineRows: 1)
        XCTAssertEqual(restored.count, 0)
        XCTAssertEqual(restored.allocatedBytes, 132)
        try restored.preallocateRows(8)
        XCTAssertEqual(restored.allocatedBytes, 8 * 132)
        try restored.rewind(to: 0)
    }
}
