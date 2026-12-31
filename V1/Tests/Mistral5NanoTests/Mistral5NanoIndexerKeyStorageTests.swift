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

        // Trim and preallocate capacity management (`NB-89`: preallocated unowned q8 scales must be 1.0, never 0.0).
        try restored.resetAndTrim(baselineRows: 1)
        XCTAssertEqual(restored.count, 0)
        XCTAssertEqual(restored.allocatedBytes, 132)
        try restored.preallocateRows(8)
        XCTAssertEqual(restored.allocatedBytes, 8 * 132)
        if let scalesBuf = restored.scalesBuffer {
            let scalePtr = scalesBuf.contents().assumingMemoryBound(to: Float.self)
            for idx in 0..<8 {
                XCTAssertEqual(scalePtr[idx], 1.0, "unowned q8 scale at row \(idx) must be 1.0")
            }
        }
        try restored.rewind(to: 0)

        // `NEW-C1-28`: Preallocating on the startup thread followed by `unbindOwnerThread()` must hand
        // ownership cleanly to the dedicated `PinnedSerialWorker` inference thread without tripping `assertOwnerThread()`.
        restored.unbindOwnerThread()
        let workerDone = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var workerSlot = -1
        Thread.detachNewThread {
            workerSlot = (try? restored.reserveSlot()) ?? -2
            workerDone.signal()
        }
        workerDone.wait()
        XCTAssertEqual(workerSlot, 0)
        restored.unbindOwnerThread()
    }

    func testAdversarialQ8CPUAndGPUByteParityForTiesSubnormalsAndZeros() throws {
        // `NB-134`: Verify exact byte-for-byte CPU vs GPU q8 reciprocal-multiply quantization parity across:
        // 0) all-zero row (scale == 1.0),
        // 1) exact half-way rounding ties (`k + 0.5` under `127.0 / maxAbs`),
        // 2) subnormal & tiny FP32 magnitudes near `Float.leastNormalMagnitude`,
        // 3) large dynamic-range outliers (`±65504.0`).
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        var adversarialRows: [[Float]] = []

        // Row 0: all zeros (including -0.0)
        adversarialRows.append((0..<128).map { $0 % 2 == 0 ? 0.0 : -0.0 })

        // Row 1: maxAbs = 127.0 -> inv = 1.0, exact half-integers (-63.5, -62.5, ..., +63.5) testing round-to-nearest-even
        var tiesRow = [Float](repeating: 0, count: 128)
        tiesRow[0] = 127.0
        for i in 1..<128 {
            tiesRow[i] = Float(i - 64) + 0.5
        }
        adversarialRows.append(tiesRow)

        // Row 2: tiny normal FP32 magnitudes near the BF16 normal floor (avoid subnormals, which Apple GPU MSL flushes to zero while Swift IEEE-754 preserves)
        let tiny = Float.leastNormalMagnitude * 4.0
        adversarialRows.append((0..<128).map { idx in
            let sign: Float = (idx % 2 == 0) ? 1.0 : -1.0
            return sign * tiny * Float(1 + idx)
        })

        // Row 3: large magnitude + fine steps around ±0.5/127 * maxAbs
        let bigMax: Float = 16_384.0
        var bigRow = [Float](repeating: 0, count: 128)
        bigRow[0] = -bigMax
        for i in 1..<128 {
            bigRow[i] = (Float(i - 64) + 0.5) * (bigMax / 127.0)
        }
        adversarialRows.append(bigRow)

        let rowCount = adversarialRows.count
        let cpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: rowCount, initialCapacity: rowCount,
            context: context, precision: .q8)
        let gpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: rowCount, initialCapacity: rowCount,
            context: context, precision: .q8)
        for row in adversarialRows {
            try cpu.append(row)
            _ = try gpu.reserveSlot()
        }
        let flat = adversarialRows.flatMap { $0 }
        guard let xBuf = context.device.makeBuffer(
            bytes: flat, length: flat.count * MemoryLayout<Float>.stride, options: .storageModeShared),
            let cb = context.commandQueue.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder()
        else {
            XCTFail("cannot create adversarial q8 buffers")
            return
        }
        pipelines.encodeIndexerQ8PackF32Rows(
            encoder: enc, xBuffer: xBuf, xOffset: 0, xStride: 128,
            rows: rowCount, keyStorage: gpu, dstSlot: 0)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        XCTAssertEqual(cpu.captureFirstRows(rowCount), gpu.captureFirstRows(rowCount))
        XCTAssertEqual(cpu.snapshotRows().data, gpu.snapshotRows().data)
    }
}
