import Foundation
import Metal
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class NanoSharedKVTests: XCTestCase {
    func testIndexerPrecisionResolutionAndCacheTag() {
        XCTAssertEqual(Mistral5NanoIndexerKeyStorage.Precision.resolved(environment: [:]), .bf16)
        XCTAssertEqual(
            Mistral5NanoIndexerKeyStorage.Precision.resolved(
                environment: ["TTDD_NANO_SHARED_KV": "1"]), .q8)
        XCTAssertEqual(
            Mistral5NanoIndexerKeyStorage.Precision.resolved(
                environment: [
                    "TTDD_NANO_SHARED_KV": "1", "TTDD_NANO_INDEXER_BITS": "16",
                ]), .bf16)
        XCTAssertEqual(
            Mistral5NanoIndexerKeyStorage.Precision.resolved(
                environment: ["TTDD_NANO_INDEXER_BITS": "8"]), .q8)
        let profile = NanoQualityLossProfile.fromEnvironment([:])
        let bf16Tag = profile.canonicalCacheTag(
            shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false)
        let q8Tag = profile.canonicalCacheTag(
            shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false,
            indexerBits: 8)
        XCTAssertNotEqual(bf16Tag, q8Tag)
        XCTAssertTrue(q8Tag.contains("|idx=8"))
        XCTAssertFalse(bf16Tag.contains("|idx="))
    }

    func testNanoMetalPipelinesQ8IndexerPackAndScores() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        XCTAssertNotNil(pipelines.indexerScoresQ8PSO)
        XCTAssertNotNil(pipelines.indexerQ8PackF32RowsPSO)
        let key = (0..<128).map { Float(($0 * 7 + 3) % 53 - 26) / 31.0 }
        let query = (0..<512).map { Float(($0 * 11) % 41) / 37.0 }
        let weights = (0..<4).map { Float($0 + 1) / 5.0 }
        let cpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: 4, initialCapacity: 1,
            context: context, precision: .q8)
        try cpu.append(key)
        let gpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: 4, initialCapacity: 1,
            context: context, precision: .q8)
        guard let xBuffer = context.device.makeBuffer(
                bytes: key, length: key.count * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let qBuffer = context.device.makeBuffer(
                bytes: query, length: query.count * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let wBuffer = context.device.makeBuffer(
                bytes: weights, length: 4 * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let scoreBuffer = context.device.makeBuffer(
                length: MemoryLayout<Float>.stride, options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            XCTFail("cannot allocate q8 pipeline test buffers")
            return
        }
        _ = try gpu.reserveSlot()
        pipelines.encodeIndexerQ8PackF32Rows(
            encoder: encoder, xBuffer: xBuffer, xOffset: 0, xStride: 128,
            rows: 1, keyStorage: gpu, dstSlot: 0)
        pipelines.encodeIndexerScores(
            encoder: encoder, queryBuffer: qBuffer, queryOffset: 0,
            weightsBuffer: wBuffer, weightsOffset: 0, keyStorage: gpu,
            keyCount: 1, scoresBuffer: scoreBuffer, scoresOffset: 0)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertEqual(gpu.captureFirstRows(1), cpu.captureFirstRows(1))
        let gpuScore = scoreBuffer.contents().bindMemory(
            to: Float.self, capacity: 1).pointee
        let indexer = try Mistral5NanoIndexer(context: context)
        let cpuScores = try indexer.scoresQ8(
            query: query, weights: weights, keyStorage: cpu, keyCount: 1)
        XCTAssertEqual(gpuScore, cpuScores[0], accuracy: 1e-4)
    }

    func testNanoOneMillionContextSharedKVCapacity() {
        let context = NanoSharedKV.maxContextTokens
        XCTAssertEqual(context, 1_048_576)
        XCTAssertEqual(NanoSharedKV.localRows(contextLimit: context), 262_144)
        XCTAssertEqual(
            NanoSharedKV.kvBytesCluster(
                contextLimit: context, rowBytes: 544),
            18_253_611_008)
        XCTAssertEqual(
            NanoSharedKV.kvBytesPerNode(
                contextLimit: context, rowBytes: 544),
            4_563_402_752)
        XCTAssertEqual(
            NanoSharedKV.kvBytesPerNode(
                contextLimit: context, rowBytes: 288),
            2_415_919_104)
        XCTAssertEqual(
            NanoSharedKV.indexerBytesPerNode(
                contextLimit: context, precision: .bf16),
            2_147_483_648)
        XCTAssertEqual(
            NanoSharedKV.indexerBytesPerNode(
                contextLimit: context, precision: .q8),
            1_107_296_256)
    }
}
